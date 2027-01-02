//! `_csv.writer`: formats records and hands each line to the target's `write()`.
//!
//! Formatting is a port of CPython's `join_append_data`, so quoting and escaping decisions
//! match. A file target yields the host write (one `OsCall` per `writerow`, and one combined
//! write per `writerows`); any other target's `write`, bound at construction, runs as a
//! Python call.

use std::{
    fmt::{self, Write},
    sync::Arc,
};

use monty_types::ResourceTracker;
use serde::{Deserialize, Serialize};

use crate::{
    args::ArgValues,
    bytecode::{CallResult, VM},
    defer_drop,
    exception_private::{ExcType, ExcTypeExt, RunResult},
    fstring::FormatFloat,
    heap::{ContainsHeap, DropGuard, DropWithContext, HeapData, HeapId, HeapRead},
    intern::StaticStrings,
    os_dispatch::{PendingEffect, PostConversionEffect},
    resource_checks::check_estimated_size,
    string_builder::StringBuilder,
    types::{
        CsvObject, PyTrait, Type, TypeRef,
        csv::dialect::{Dialect, Quoting},
        instance,
        io::{is_memory_stream, is_native_stream},
        iter::collect_owned_iterable,
        sequence::SequenceItems,
        str::PyStr,
    },
    value::{VALUE_SIZE, Value},
};

/// A `_csv.writer`: the target, its `write` callable and the dialect.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Writer {
    /// The `csvfile` argument. Owned.
    target: Value,
    /// `csvfile.write`, bound at construction as CPython does, so rebinding the attribute
    /// later does not redirect writes. `None` for a file or io stream target, whose `write`
    /// is called by name through `target`. Owned.
    write: Value,
    /// Shared with each record written, so a row costs no copy of the dialect's strings.
    pub(crate) dialect: Arc<Dialect>,
}

impl Writer {
    pub(crate) fn new(target: Value, write: Value, dialect: Dialect) -> Self {
        Self {
            target,
            write,
            dialect: Arc::new(dialect),
        }
    }

    /// Whether the target is an `open()` file, whose `write()` yields a host call.
    pub(crate) fn targets_file(&self, vm: &VM<'_>) -> bool {
        is_file(&self.target, vm)
    }

    /// Owned clones of the target and its bound `write` (`None` for a file or io stream).
    pub(crate) fn target_and_write(&self, heap: &impl ContainsHeap) -> (Value, Value) {
        (self.target.clone_with_heap(heap), self.write.clone_with_heap(heap))
    }

    /// Invokes `on_child` for each heap id this writer owns (GC trace hook).
    pub(crate) fn for_each_child_id(&self, mut on_child: impl FnMut(HeapId)) {
        for value in [&self.target, &self.write] {
            if let Value::Ref(id) = value {
                on_child(*id);
            }
        }
    }

    /// Releases the owned references (mirrors `for_each_child_id`).
    pub(crate) fn py_dec_ref_ids(&mut self, stack: &mut Vec<HeapId>) {
        self.target.py_dec_ref_ids(stack);
        self.write.py_dec_ref_ids(stack);
    }
}

/// `target.write`, looked up once at construction and required to be callable as CPython
/// does: `Some(Value::None)` for a file target (its write is a host call), `None` when
/// `target` cannot back a writer. The caller owns the returned callable.
pub(crate) fn write_method(target: &Value, vm: &mut VM<'_>) -> RunResult<Option<Value>> {
    if is_native_stream(target, vm.heap) {
        return Ok(Some(Value::None));
    }
    let name = PyStr::Interned(vm.interns.intern_static(StaticStrings::Write));
    match target.py_getattr(&name, vm) {
        Ok(CallResult::Value(method)) if method.is_callable(vm) => Ok(Some(method)),
        Ok(result) => {
            result.drop_with(vm);
            Ok(None)
        }
        Err(err) if err.is_catchable(ExcType::AttributeError) => {
            err.drop_with(vm);
            Ok(None)
        }
        Err(err) => Err(err),
    }
}

/// `writer.writerow(row)`: formats `row` and returns whatever the target's `write()` returns.
pub(super) fn writerow<'h>(obj: &HeapRead<'h, CsvObject>, args: ArgValues, vm: &mut VM<'h>) -> RunResult<CallResult> {
    let row = args.get_one_arg("writer.writerow", vm.heap)?;
    defer_drop!(row, vm);
    let items = row_items(row, vm)?;
    defer_drop!(items, vm);
    write_fields(obj, items, vm)
}

/// Formats `items` as one record and writes it, returning whatever `write()` returns: the
/// tail of `writerow`, and of the `DictWriter` methods once they have flattened their dict.
pub(super) fn write_fields<'h>(
    obj: &HeapRead<'h, CsvObject>,
    items: &[Value],
    vm: &mut VM<'h>,
) -> RunResult<CallResult> {
    // Fast path: when every item is a primitive or native string under a standard ASCII
    // dialect, borrow `&writer.dialect` directly under `&VM` without cloning `Arc<Dialect>`
    // (eliminating atomic refcount traffic on every `writerow` call).
    let can_borrow_dialect = {
        let CsvObject::Writer(writer) = obj.get(vm.heap) else {
            unreachable!("dispatched on CsvObject::Writer")
        };
        let dialect = &writer.dialect;
        let standard_ascii = dialect.escapechar.is_none()
            && dialect.delimiter.is_ascii()
            && dialect.quotechar.is_none_or(|c| c.is_ascii());
        if standard_ascii {
            let delim = dialect.delimiter as u8;
            let quote = dialect.quotechar.map_or(delim, |c| c as u8);
            let matcher = TerminatorMatcher::from_lineterminator(&dialect.lineterminator);
            let float_direct = !float_needs_scan(delim, quote, &matcher);
            if items.iter().all(|item| is_fast_writer_item(item, float_direct, vm)) {
                let cap = items.len().saturating_mul(12).clamp(32, 256);
                let mut line = StringBuilder::with_capacity(cap, vm.heap.tracker())?;
                format_row_fast(dialect, &matcher, items, &mut line, vm)?;
                Some(line.finish(vm.heap)?)
            } else {
                None
            }
        } else {
            None
        }
    };
    if let Some(line) = can_borrow_dialect {
        let (target, write) = target_and_write(obj, vm);
        defer_drop!(target, vm);
        defer_drop!(write, vm);
        return write_line(target, write, line, vm);
    }

    let (target, write, dialect) = parts(obj, vm);
    defer_drop!(target, vm);
    defer_drop!(write, vm);
    let matcher = TerminatorMatcher::from_lineterminator(&dialect.lineterminator);
    let cap = items.len().saturating_mul(12).clamp(32, 256);
    let mut line = StringBuilder::with_capacity(cap, vm.heap.tracker())?;
    format_row(&dialect, &matcher, items, &mut line, vm)?;
    let line = line.finish(vm.heap)?;
    write_line(target, write, line, vm)
}

/// `writer.writerows(rows)`: writes every row and returns `None`.
///
/// A file target receives all the lines in one host write, since a Rust loop cannot suspend
/// once per row; any other target's `write()` is called synchronously as each row arrives.
pub(super) fn writerows<'h>(obj: &HeapRead<'h, CsvObject>, args: ArgValues, vm: &mut VM<'h>) -> RunResult<CallResult> {
    let rows = args.get_one_arg("writer.writerows", vm.heap)?;
    defer_drop!(rows, vm);
    let (target, write, dialect) = parts(obj, vm);
    defer_drop!(target, vm);
    defer_drop!(write, vm);
    let matcher = TerminatorMatcher::from_lineterminator(&dialect.lineterminator);
    if is_file(target, vm) {
        let rows: Vec<Value> = collect_owned_iterable(rows.clone_with_heap(vm.heap), vm)?;
        defer_drop!(rows, vm);
        let is_empty = rows.is_empty();
        let mut lines = StringBuilder::new(vm.heap.tracker());
        {
            let mut items_buf = DropGuard::new(Vec::new(), vm);
            for row in rows {
                let (items, vm) = items_buf.as_parts_mut();
                row_items_into(row, items, vm)?;
                format_row(&dialect, &matcher, items, &mut lines, vm)?;
                clear_values(items, vm);
            }
        }
        if is_empty {
            Ok(CallResult::Value(Value::None))
        } else {
            let lines = lines.finish(vm.heap)?;
            write_line(target, write, lines, vm).map(discard_write_result)
        }
    } else {
        let iterator = rows.py_iter(vm)?.require_synchronous(vm)?;
        defer_drop!(iterator, vm);
        // One line buffer and one row buffer serve every row so per-row formatting
        // does not allocate and free temporary vectors.
        let mut line = StringBuilder::new(vm.heap.tracker());
        // One view across the loop: its step count is what polls the time limit.
        let mut rows = iterator.read(vm);
        let mut items_buf: Vec<Value> = Vec::new();
        while let Some(row) = rows.py_next(vm)? {
            defer_drop!(row, vm);
            let mut items_guard = DropGuard::new(items_buf, vm);
            let (items, vm) = items_guard.as_parts_mut();
            row_items_into(row, items, vm)?;
            writerow_now(target, write, &dialect, &matcher, items, &mut line, vm)?;
            clear_values(items, vm);
            let (items, _vm) = items_guard.into_parts();
            items_buf = items;
        }
        Ok(CallResult::Value(Value::None))
    }
}

/// Formats `items` through `line` and runs the target's `write` to completion; the per-row step
/// of `writerows` and `DictWriter.writerows` on a target that is not a file.
pub(super) fn writerow_now(
    target: &Value,
    write: &Value,
    dialect: &Dialect,
    matcher: &TerminatorMatcher,
    items: &[Value],
    line: &mut StringBuilder<'_>,
    vm: &mut VM<'_>,
) -> RunResult<()> {
    line.clear();
    format_row(dialect, matcher, items, line, vm)?;
    check_estimated_size(line.len(), vm.heap.tracker())?;
    let line = Value::from_str(line.as_str(), vm.heap);
    let written = if is_memory_stream(target, vm.heap) {
        let name = vm.interns.intern_static(StaticStrings::Write);
        vm.call_attr(target.clone_with_heap(vm.heap), name, ArgValues::One(line))?
            .require_synchronous(vm)?
    } else {
        vm.evaluate_function(write, ArgValues::One(line))?
    };
    written.drop_with(vm);
    Ok(())
}

/// Drops every element in `buf` through `ctx` and clears it while retaining capacity.
pub(super) fn clear_values(buf: &mut Vec<Value>, ctx: &mut impl ContainsHeap) {
    for value in buf.drain(..) {
        value.drop_with(ctx);
    }
}

/// Preprocessed line terminator character set avoiding per-call `Vec<char>` sorting
/// for standard `\r\n`/`\n` and short ASCII terminators.
pub(super) enum TerminatorMatcher {
    /// Every character in `lineterminator` is `\r` or `\n`, already checked unconditionally.
    CrNlOnly,
    /// Short ASCII terminator (`<= 4` bytes), stored inline without heap allocation.
    InlineAscii { buf: [u8; 4], len: u8 },
    /// Arbitrary Unicode or longer terminator, sorted and deduplicated for binary search.
    Heap(Vec<char>),
}

impl TerminatorMatcher {
    pub(super) fn from_lineterminator(lineterminator: &str) -> Self {
        if lineterminator.bytes().all(|b| b == b'\r' || b == b'\n') {
            return Self::CrNlOnly;
        }
        if lineterminator.is_ascii() && lineterminator.len() <= 4 {
            let mut buf = [0u8; 4];
            buf[..lineterminator.len()].copy_from_slice(lineterminator.as_bytes());
            return Self::InlineAscii {
                buf,
                len: u8::try_from(lineterminator.len()).expect("len <= 4"),
            };
        }
        let mut chars: Vec<char> = lineterminator.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        Self::Heap(chars)
    }

    /// Whether `c` is in the terminator set.
    #[inline]
    fn matches_char(&self, c: char) -> bool {
        match self {
            Self::CrNlOnly => c == '\r' || c == '\n',
            Self::InlineAscii { buf, len } => c.is_ascii() && buf[..usize::from(*len)].contains(&(c as u8)),
            Self::Heap(chars) => chars.binary_search(&c).is_ok(),
        }
    }
}

/// Returns a non-zero high bit in any byte lane of `word` equal to `target`.
#[inline]
const fn has_zero_byte(word: u64) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    word.wrapping_sub(LO) & !word & HI
}

/// Finds the first byte in `slice` matching any of four ASCII target bytes.
#[inline]
fn find_byte4(slice: &[u8], first: u8, second: u8, third: u8, fourth: u8) -> Option<usize> {
    if slice.len() < 16 {
        return slice
            .iter()
            .position(|&x| x == first || x == second || x == third || x == fourth);
    }
    let mask0 = u64::from_le_bytes([first; 8]);
    let mask1 = u64::from_le_bytes([second; 8]);
    let mask2 = u64::from_le_bytes([third; 8]);
    let mask3 = u64::from_le_bytes([fourth; 8]);
    let mut pos = 0;
    while pos + 8 <= slice.len() {
        let word = u64::from_le_bytes(slice[pos..pos + 8].try_into().expect("slice is 8 bytes"));
        let hits = has_zero_byte(word ^ mask0)
            | has_zero_byte(word ^ mask1)
            | has_zero_byte(word ^ mask2)
            | has_zero_byte(word ^ mask3);
        if hits != 0 {
            let lane = (hits.trailing_zeros() / 8) as usize;
            return Some(pos + lane);
        }
        pos += 8;
    }
    slice[pos..]
        .iter()
        .position(|&x| x == first || x == second || x == third || x == fourth)
        .map(|off| pos + off)
}

/// Scans an ASCII string for the first byte requiring quoting or escaping under a
/// standard dialect (`escapechar == None`, ASCII delimiter and quotechar).
#[inline]
fn find_special_ascii(slice: &[u8], delim: u8, quote: u8, matcher: &TerminatorMatcher) -> Option<usize> {
    match matcher {
        TerminatorMatcher::CrNlOnly => find_byte4(slice, delim, quote, b'\r', b'\n'),
        TerminatorMatcher::InlineAscii { buf, len } => {
            let extra = &buf[..usize::from(*len)];
            slice
                .iter()
                .position(|&b| b == delim || b == quote || b == b'\r' || b == b'\n' || extra.contains(&b))
        }
        TerminatorMatcher::Heap(chars) => {
            if chars.first().is_some_and(|&c| (c as u32) >= 0x80) {
                find_byte4(slice, delim, quote, b'\r', b'\n')
            } else {
                slice.iter().position(|&b| {
                    b == delim || b == quote || b == b'\r' || b == b'\n' || chars.binary_search(&(b as char)).is_ok()
                })
            }
        }
    }
}

/// Stack-backed float formatting buffer avoiding heap allocation on every numeric field.
enum StackFloatBuf {
    Inline { buf: [u8; 32], len: usize },
    Heap(String),
}

impl StackFloatBuf {
    #[inline]
    const fn new() -> Self {
        Self::Inline { buf: [0; 32], len: 0 }
    }

    #[inline]
    fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => str::from_utf8(&buf[..*len]).expect("FormatFloat writes ASCII"),
            Self::Heap(s) => s.as_str(),
        }
    }
}

impl Write for StackFloatBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        match self {
            Self::Inline { buf, len } => {
                if *len + s.len() <= buf.len() {
                    buf[*len..*len + s.len()].copy_from_slice(s.as_bytes());
                    *len += s.len();
                    Ok(())
                } else {
                    let mut heap = String::with_capacity(*len + s.len());
                    heap.push_str(str::from_utf8(&buf[..*len]).expect("FormatFloat writes ASCII"));
                    heap.push_str(s);
                    *self = Self::Heap(heap);
                    Ok(())
                }
            }
            Self::Heap(heap) => heap.write_str(s),
        }
    }
}

/// Whether a finite float's ASCII representation (`0-9`, `.`, `-`, `+`, `e`, `E`) could
/// trigger quoting or escaping under a standard dialect.
#[inline]
fn float_needs_scan(delim: u8, quote: u8, matcher: &TerminatorMatcher) -> bool {
    matches!(delim, b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E')
        || matches!(quote, b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E')
        || matches!(matcher, TerminatorMatcher::InlineAscii { .. })
        || matches!(matcher, TerminatorMatcher::Heap(chars) if chars.first().is_some_and(|&c| c.is_ascii()))
}

/// Returns `true` when `item` can be formatted under `&VM` by [`format_row_fast`] without
/// executing Python `__str__` or falling back to `append_field_data`.
#[inline]
fn is_fast_writer_item(item: &Value, float_direct: bool, vm: &VM<'_>) -> bool {
    match item {
        Value::None | Value::Bool(_) | Value::Int(_) | Value::InternString(_) | Value::InlineString(_) => true,
        Value::Float(v) => float_direct && v.is_finite(),
        Value::Ref(id) => matches!(vm.heap.get(*id), HeapData::Str(_)),
        _ => false,
    }
}

/// Formats a record whose items are all native strings/primitives under a standard ASCII
/// dialect while borrowing `&Dialect` directly from the heap object (no `Arc::clone`).
fn format_row_fast(
    dialect: &Dialect,
    matcher: &TerminatorMatcher,
    items: &[Value],
    out: &mut StringBuilder<'_>,
    vm: &VM<'_>,
) -> RunResult<()> {
    let start = out.len();
    let delim = dialect.delimiter as u8;
    let quote = dialect.quotechar.map_or(delim, |c| c as u8);
    let tracker = vm.heap.tracker();
    for (index, item) in items.iter().enumerate() {
        tracker.check_time_every(index)?;
        let quoted = match dialect.quoting {
            Quoting::Nonnumeric => !is_number(item, vm),
            Quoting::All => true,
            Quoting::Strings => item.is_str(vm.heap),
            Quoting::Notnull => !matches!(item, Value::None),
            Quoting::Minimal | Quoting::None => false,
        };
        match item {
            Value::None => {
                if index > 0 {
                    out.push(dialect.delimiter)?;
                }
                if quoted {
                    let q = dialect.quotechar.expect("quoting requires a quotechar");
                    out.push(q)?;
                    out.push(q)?;
                }
            }
            Value::Bool(b) => {
                append_field(dialect, if *b { "True" } else { "False" }, quoted, index > 0, out)?;
            }
            Value::Int(v) => {
                let mut digits = itoa::Buffer::new();
                append_field(dialect, digits.format(*v), quoted, index > 0, out)?;
            }
            Value::Float(v) => {
                let mut fbuf = StackFloatBuf::new();
                write!(fbuf, "{}", FormatFloat(*v))?;
                append_field(dialect, fbuf.as_str(), quoted, index > 0, out)?;
            }
            _ => {
                let text = item.as_str(vm).expect("checked fast writer string");
                format_standard_field(dialect, matcher, delim, quote, text, quoted, index > 0, out, tracker)?;
            }
        }
    }
    if items.len() == 1 && out.len() == start {
        if matches!(dialect.quoting, Quoting::None | Quoting::Strings | Quoting::Notnull) {
            return Err(ExcType::csv_error("single empty field record must be quoted"));
        }
        append_field(dialect, "", true, false, out)?;
    }
    Ok(out.push_str(&dialect.lineterminator)?)
}

/// Owned clones of just `target` and `write` (skipping `Arc::clone` of `dialect`).
fn target_and_write<'h>(obj: &HeapRead<'h, CsvObject>, vm: &VM<'h>) -> (Value, Value) {
    let CsvObject::Writer(writer) = obj.get(vm.heap) else {
        unreachable!("dispatched on CsvObject::Writer")
    };
    writer.target_and_write(vm.heap)
}

/// Appends an escaped record, including its line terminator.
fn format_row(
    dialect: &Dialect,
    matcher: &TerminatorMatcher,
    items: &[Value],
    out: &mut StringBuilder<'_>,
    vm: &mut VM<'_>,
) -> RunResult<()> {
    let start = out.len();
    // Standard dialects (`escapechar == None`, ASCII delimiter/quote) write directly into
    // `out` without allocating or double-copying through an intermediate `field_buffer`.
    let standard_ascii =
        dialect.escapechar.is_none() && dialect.delimiter.is_ascii() && dialect.quotechar.is_none_or(|c| c.is_ascii());
    let standard_delim = dialect.delimiter as u8;
    let standard_quote = dialect.quotechar.map_or(standard_delim, |c| c as u8);
    let float_direct = standard_ascii && !float_needs_scan(standard_delim, standard_quote, matcher);

    let mut lazy_field_buffer: Option<StringBuilder<'_>> = None;

    for (index, item) in items.iter().enumerate() {
        // A `None` field skips the polled character loop, so poll per field as well.
        vm.heap.tracker().check_time_every(index)?;
        let quoted = match dialect.quoting {
            Quoting::Nonnumeric => !is_number(item, vm),
            Quoting::All => true,
            Quoting::Strings => item.is_str(vm.heap),
            Quoting::Notnull => !matches!(item, Value::None),
            Quoting::Minimal | Quoting::None => false,
        };
        match item {
            Value::None => {
                if index > 0 {
                    out.push(dialect.delimiter)?;
                }
                if quoted {
                    let q = dialect.quotechar.expect("quoting requires a quotechar");
                    out.push(q)?;
                    out.push(q)?;
                }
            }
            Value::Bool(b) => {
                append_field(dialect, if *b { "True" } else { "False" }, quoted, index > 0, out)?;
            }
            // `str()` of an int or finite float never contains CSV special bytes under standard dialects.
            Value::Int(v) => {
                let mut digits = itoa::Buffer::new();
                append_field(dialect, digits.format(*v), quoted, index > 0, out)?;
            }
            Value::Float(v) if float_direct && v.is_finite() => {
                let mut fbuf = StackFloatBuf::new();
                write!(fbuf, "{}", FormatFloat(*v))?;
                append_field(dialect, fbuf.as_str(), quoted, index > 0, out)?;
            }
            _ => {
                // Borrow native strings directly without allocating a temporary `Value` via `py_str`.
                let owned_str = match item {
                    Value::InternString(_) | Value::InlineString(_) => None,
                    Value::Ref(id) if matches!(vm.heap.get(*id), HeapData::Str(_)) => None,
                    _ => Some(item.py_str(vm)?),
                };
                defer_drop!(owned_str, vm);
                let text = match owned_str {
                    Some(s) => s.as_str(vm).expect("py_str returns str"),
                    None => item.as_str(vm).expect("matched string value"),
                };

                if standard_ascii {
                    let tracker = vm.heap.tracker();
                    format_standard_field(
                        dialect,
                        matcher,
                        standard_delim,
                        standard_quote,
                        text,
                        quoted,
                        index > 0,
                        out,
                        tracker,
                    )?;
                } else {
                    let tracker = vm.heap.tracker();
                    let buf = lazy_field_buffer.get_or_insert_with(|| StringBuilder::new(tracker));
                    buf.clear();
                    let mut quoted = quoted;
                    append_field_data(dialect, matcher, text, &mut quoted, buf, tracker)?;
                    append_field(dialect, buf.as_str(), quoted, index > 0, out)?;
                }
            }
        }
    }
    // A lone empty field would write as an empty line, which reads back as no record at all.
    if items.len() == 1 && out.len() == start {
        if matches!(dialect.quoting, Quoting::None | Quoting::Strings | Quoting::Notnull) {
            return Err(ExcType::csv_error("single empty field record must be quoted"));
        }
        append_field(dialect, "", true, false, out)?;
    }
    Ok(out.push_str(&dialect.lineterminator)?)
}

/// Fast path for a string field under a standard ASCII dialect (`escapechar == None`).
/// Writes directly to `out` with zero intermediate `field_buffer` copy.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot-path field formatter passes precomputed dialect flags to avoid recomputation"
)]
fn format_standard_field(
    dialect: &Dialect,
    matcher: &TerminatorMatcher,
    delim: u8,
    quote: u8,
    text: &str,
    quoted: bool,
    delimited: bool,
    out: &mut StringBuilder<'_>,
    tracker: &ResourceTracker,
) -> RunResult<()> {
    if dialect.quoting == Quoting::None {
        if text.is_ascii() && find_special_ascii(text.as_bytes(), delim, quote, matcher).is_none() {
            return append_field(dialect, text, false, delimited, out);
        }
        let mut buf = StringBuilder::new(tracker);
        let mut q = false;
        append_field_data(dialect, matcher, text, &mut q, &mut buf, tracker)?;
        return append_field(dialect, buf.as_str(), q, delimited, out);
    }

    let quotechar = dialect.quotechar.expect("quoting requires a quotechar");
    if !text.is_ascii() && !matcher_allows_non_ascii_fast(matcher, quotechar) {
        let mut buf = StringBuilder::new(tracker);
        let mut q = quoted;
        append_field_data(dialect, matcher, text, &mut q, &mut buf, tracker)?;
        return append_field(dialect, buf.as_str(), q, delimited, out);
    }

    let bytes = text.as_bytes();
    if find_special_ascii(bytes, delim, quote, matcher).is_none() {
        return append_field(dialect, text, quoted, delimited, out);
    }

    if !dialect.doublequote {
        // A quotechar with `doublequote=False` and `escapechar=None` must error identically.
        let mut buf = StringBuilder::new(tracker);
        let mut q = quoted;
        append_field_data(dialect, matcher, text, &mut q, &mut buf, tracker)?;
        return append_field(dialect, buf.as_str(), q, delimited, out);
    }

    // At least one special byte is present, so quoting is guaranteed and the only escaped
    // character is `quotechar`, which doubles in place directly into `out`.
    append_quoted_doubling(dialect, quotechar, quote, text, delimited, out, tracker)
}

/// Returns `true` when non-ASCII characters in `text` cannot match any special character
/// under `matcher` (because `quotechar` is ASCII and `matcher` has no non-ASCII chars).
#[inline]
fn matcher_allows_non_ascii_fast(matcher: &TerminatorMatcher, quotechar: char) -> bool {
    if !quotechar.is_ascii() {
        return false;
    }
    match matcher {
        TerminatorMatcher::CrNlOnly | TerminatorMatcher::InlineAscii { .. } => true,
        TerminatorMatcher::Heap(chars) => chars.last().is_none_or(|&c| (c as u32) < 0x80),
    }
}

/// Writes a quoted field directly into `out`, doubling every occurrence of `quotechar`.
fn append_quoted_doubling(
    dialect: &Dialect,
    quotechar: char,
    quote_byte: u8,
    text: &str,
    delimited: bool,
    out: &mut StringBuilder<'_>,
    tracker: &ResourceTracker,
) -> RunResult<()> {
    if delimited {
        out.push(dialect.delimiter)?;
    }
    out.push(quotechar)?;
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut pos = 0;
    let mut polls = 0usize;
    while pos < bytes.len() {
        tracker.check_time_every(polls)?;
        polls += 1;
        let limit = pos.saturating_add(FIELD_SCAN_CHUNK).min(bytes.len());
        let next_q = memchr::memchr(quote_byte, &bytes[pos..limit]).map_or(limit, |off| pos + off);
        if next_q > start {
            out.push_str(&text[start..next_q])?;
        }
        if next_q < limit && bytes[next_q] == quote_byte {
            out.push(quotechar)?;
            out.push(quotechar)?;
            pos = next_q + 1;
            start = pos;
        } else {
            pos = next_q;
            start = next_q;
        }
    }
    out.push(quotechar)?;
    Ok(())
}

/// Longest stretch of a field scanned between clock polls: a field with no special
/// character is otherwise one run, however long, and never reaches the poll.
const FIELD_SCAN_CHUNK: usize = 64 * 1024;

/// Escapes one field, setting `quoted` when required by the dialect.
fn append_field_data(
    dialect: &Dialect,
    matcher: &TerminatorMatcher,
    text: &str,
    quoted: &mut bool,
    buffer: &mut StringBuilder<'_>,
    tracker: &ResourceTracker,
) -> RunResult<()> {
    let is_special = |c: char| {
        c == dialect.delimiter
            || Some(c) == dialect.escapechar
            || Some(c) == dialect.quotechar
            || c == '\n'
            || c == '\r'
            || matcher.matches_char(c)
    };
    buffer.reserve(text.len())?;
    let mut rest = text;
    let mut polls = 0usize;
    while !rest.is_empty() {
        tracker.check_time_every(polls)?;
        polls += 1;
        // Everything up to the next special character is copied as one run, scanning at
        // most a chunk at a time so a long ordinary field still reaches the poll above.
        let window = &rest[..rest.floor_char_boundary(FIELD_SCAN_CHUNK)];
        let Some(run) = window.find(is_special) else {
            buffer.push_str(window)?;
            rest = &rest[window.len()..];
            continue;
        };
        buffer.push_str(&rest[..run])?;
        rest = &rest[run..];
        let Some(c) = rest.chars().next() else {
            break;
        };
        rest = &rest[c.len_utf8()..];
        let mut want_escape = dialect.quoting == Quoting::None;
        if !want_escape {
            if Some(c) == dialect.quotechar {
                if dialect.doublequote {
                    buffer.push(c)?;
                } else {
                    want_escape = true;
                }
            } else if Some(c) == dialect.escapechar {
                want_escape = true;
            }
            if !want_escape {
                *quoted = true;
            }
        }
        if want_escape {
            let Some(escapechar) = dialect.escapechar else {
                return Err(ExcType::csv_error("need to escape, but no escapechar set"));
            };
            buffer.push(escapechar)?;
        }
        buffer.push(c)?;
    }
    Ok(())
}

/// Appends a field with its delimiter and quotes, if needed.
fn append_field(
    dialect: &Dialect,
    text: &str,
    quoted: bool,
    delimited: bool,
    out: &mut StringBuilder<'_>,
) -> RunResult<()> {
    if delimited {
        out.push(dialect.delimiter)?;
    }
    if quoted {
        let quotechar = dialect.quotechar.expect("quoting requires a quotechar");
        out.push(quotechar)?;
        out.push_str(text)?;
        out.push(quotechar)?;
    } else {
        out.push_str(text)?;
    }
    Ok(())
}

/// `PyNumber_Check`: built-in numbers and instances with `__int__`, `__float__`, or `__index__`, without conversions.
fn is_number(value: &Value, vm: &VM<'_>) -> bool {
    match value.py_type(vm) {
        TypeRef::Native(Type::Int | Type::Float | Type::Bool | Type::Complex) => true,
        TypeRef::Class(class_id) => ["__int__", "__float__", "__index__"]
            .iter()
            .any(|dunder| instance::class_defines(class_id, dunder, vm)),
        TypeRef::Native(_) => false,
    }
}

/// Whether `value` is an `open()` file, whose `write()` yields a host call.
fn is_file(value: &Value, vm: &VM<'_>) -> bool {
    matches!(value, Value::Ref(id) if matches!(vm.heap.get(*id), HeapData::OpenFile(_)))
}

/// Copies the row before field formatting can call Python. A non-iterable row raises `_csv.Error`.
fn row_items(row: &Value, vm: &mut VM<'_>) -> RunResult<Vec<Value>> {
    let mut fields = DropGuard::new(Vec::new(), vm);
    let (output, vm) = fields.as_parts_mut();
    row_items_into(row, output, vm)?;
    Ok(fields.into_inner())
}

/// Populates `output` with owned clones of `row`'s items, reusing `output`'s capacity across
/// rows in `writerows` when `row` is a sequence.
pub(super) fn row_items_into(row: &Value, output: &mut Vec<Value>, vm: &mut VM<'_>) -> RunResult<()> {
    if let Some(items) = SequenceItems::from_value(row, vm.heap) {
        vm.heap
            .tracker()
            .check_allocation(items.len().saturating_mul(VALUE_SIZE))?;
        output.reserve(items.len());
        items.extend_cloned(output, vm.heap)?;
        return Ok(());
    }
    let iterator = match row.py_iter(vm).and_then(|call| call.require_synchronous(vm)) {
        Ok(iterator) => iterator,
        Err(err) if err.is_catchable(ExcType::TypeError) => {
            err.drop_with(vm);
            return Err(ExcType::csv_error(format!(
                "iterable expected, not {}",
                row.py_type_name(vm)
            )));
        }
        Err(err) => return Err(err),
    };
    let mut collected = DropGuard::new(collect_owned_iterable(iterator, vm)?, vm);
    let (collected, _vm) = collected.as_parts_mut();
    output.append(collected);
    Ok(())
}

/// `write(line)`: called by name on a file or io stream target, otherwise the bound `write`.
fn write_line(target: &Value, write: &Value, line: Value, vm: &mut VM<'_>) -> RunResult<CallResult> {
    if is_native_stream(target, vm.heap) {
        let name = vm.interns.intern_static(StaticStrings::Write);
        vm.call_attr(target.clone_with_heap(vm.heap), name, ArgValues::One(line))
    } else {
        vm.call_function(write, ArgValues::One(line))
    }
}

/// Marks a file write's pending result as `None`, which `writerows` returns.
fn discard_write_result(mut result: CallResult) -> CallResult {
    if let CallResult::OsCallWithEffect {
        effect: PendingEffect::Post(PostConversionEffect::WritePosition { result_none, .. }),
        ..
    } = &mut result
    {
        *result_none = true;
    }
    result
}

/// The owned target, its `write` and the dialect of a writer object, read under a short borrow.
fn parts<'h>(obj: &HeapRead<'h, CsvObject>, vm: &VM<'h>) -> (Value, Value, Arc<Dialect>) {
    let CsvObject::Writer(writer) = obj.get(vm.heap) else {
        unreachable!("dispatched on CsvObject::Writer")
    };
    (
        writer.target.clone_with_heap(vm.heap),
        writer.write.clone_with_heap(vm.heap),
        Arc::clone(&writer.dialect),
    )
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use monty_types::{CompileOptions, PrintWriter, ResourceLimits, ResourceTracker};

    use super::*;

    #[test]
    fn terminator_matcher_and_float_stack_buffer_handle_edge_cases() {
        let crnl = TerminatorMatcher::from_lineterminator("\r\n");
        assert!(crnl.matches_char('\r'));
        assert!(crnl.matches_char('\n'));
        assert!(!crnl.matches_char(';'));

        let short = TerminatorMatcher::from_lineterminator("END");
        assert!(short.matches_char('E'));
        assert!(short.matches_char('D'));
        assert!(!short.matches_char('X'));

        let long = TerminatorMatcher::from_lineterminator("€\r\n—");
        assert!(long.matches_char('€'));
        assert!(long.matches_char('—'));
        assert!(long.matches_char('\n'));
        assert!(!long.matches_char('a'));

        // Overflowing the 32-byte inline float buffer promotes cleanly to heap.
        let mut fbuf = StackFloatBuf::new();
        write!(fbuf, "{:.40}", PI).unwrap();
        assert!(fbuf.as_str().starts_with("3.141592653589793"));
        assert_eq!(fbuf.as_str().len(), 42);
    }

    #[test]
    fn csv_reader_writer_and_dict_edge_cases_match_semantics() {
        let code = r#"
import csv

class Sink:
    def __init__(self):
        self.lines = []
    def write(self, s):
        self.lines.append(s)

# Exercise custom non-ASCII terminator matching in writer.
rows = [
    ['plain', 'Springfield, IL', 'café, "quoted"\nline2', 123],
    ['emoji 😀', 'a""b', '', -0.5],
]
sink_custom = Sink()
csv.writer(sink_custom, lineterminator='§', quoting=csv.QUOTE_MINIMAL).writerows(rows)
assert all(line.endswith('§') for line in sink_custom.lines)
assert '123§' in sink_custom.lines[0]
assert '-0.5§' in sink_custom.lines[1]

# Exercise multi-line quoted fields, doubled quotes, and Unicode round-trip.
sink = Sink()
csv.writer(sink, lineterminator='\n', quoting=csv.QUOTE_MINIMAL).writerows(rows)
parsed = list(csv.reader(sink.lines))
assert len(parsed) == 2
assert parsed[0] == ['plain', 'Springfield, IL', 'café, "quoted"\nline2', '123']
assert parsed[1] == ['emoji 😀', 'a""b', '', '-0.5']

# Exercise DictReader cache invalidation when fieldnames is mutated in place.
dr = csv.DictReader(['1,2', '3,4'], fieldnames=['a', 'b'])
assert next(dr) == {'a': '1', 'b': '2'}
dr.fieldnames[0] = 'x'
assert next(dr) == {'x': '3', 'b': '4'}

# Exercise DictWriter pigeonhole fast path with unique fieldnames and extra keys.
sink2 = Sink()
dw = csv.DictWriter(sink2, fieldnames=['a', 'b'])
dw.writerows([{'a': 1, 'b': 2}, {'b': 3}])
assert sink2.lines == ['1,2\r\n', ',3\r\n']

try:
    dw.writerow({'a': 1, 'b': 2, 'extra': 9})
    assert False, 'expected ValueError'
except ValueError as exc:
    assert 'extra' in str(exc)
"#;
        let mut ex = crate::MontyRun::new(code.to_owned(), "csv_test.py", vec![], CompileOptions::default()).unwrap();
        ex.run(
            vec![],
            ResourceTracker::new(ResourceLimits::default()),
            PrintWriter::Stdout,
        )
        .unwrap();
    }
}
