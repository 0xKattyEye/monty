//! `_csv.reader`: parses records from an iterator of lines.
//!
//! The parser is a port of CPython's `parse_process_char` state machine, so quoting,
//! escaping, `skipinitialspace`, `strict` and the `QUOTE_*` conversions behave identically.
//! A record may span several source lines (a quoted field containing newlines), so one
//! `__next__` pulls lines until the machine returns to `StartRecord`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{
    bytecode::VM,
    defer_drop,
    exception_private::{ExcType, ExcTypeExt, RunError, RunResult},
    heap::{DropGuard, HeapId, HeapReadMut, HeapReader},
    types::{
        CsvObject, List,
        csv::dialect::{Dialect, Quoting},
        r#type::parse_f64_from_str,
    },
    value::{VALUE_SIZE, Value},
};

/// CPython's default `csv.field_size_limit()`; Monty does not let it change.
pub(crate) const FIELD_SIZE_LIMIT: usize = 131_072;

/// A `_csv.reader`: the source iterator, the dialect, and the lines consumed so far.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Reader {
    /// The iterator lines come from (`iter(csvfile)` at construction). Owned.
    source: Value,
    /// Shared with each record read, so a row costs no copy of the dialect's strings.
    pub(crate) dialect: Arc<Dialect>,
    /// Source lines consumed, including those a multi-line record spans.
    pub(crate) line_num: u64,
    /// Fields in the last record: the capacity the next record's vector starts at, since
    /// records of one source are nearly always the same width.
    #[serde(skip)]
    field_hint: usize,
}

impl Reader {
    pub(crate) fn new(source: Value, dialect: Dialect) -> Self {
        Self {
            source,
            dialect: Arc::new(dialect),
            line_num: 0,
            field_hint: 0,
        }
    }

    /// Invokes `on_child` for each heap id this reader owns (GC trace hook).
    pub(crate) fn for_each_child_id(&self, mut on_child: impl FnMut(HeapId)) {
        if let Value::Ref(id) = &self.source {
            on_child(*id);
        }
    }

    /// Releases the source reference (mirrors `for_each_child_id`).
    pub(crate) fn py_dec_ref_ids(&mut self, stack: &mut Vec<HeapId>) {
        self.source.py_dec_ref_ids(stack);
    }
}

/// One record as a `list` of fields, or `None` once the source is exhausted.
pub(super) fn next<'h>(obj: &HeapReadMut<'h, CsvObject>, vm: &mut VM<'h>) -> RunResult<Option<Value>> {
    let fields = next_fields(obj, vm)?;
    Ok(fields.map(|(fields, _)| List::allocate(fields, vm.heap)))
}

/// The fields of the next record, or `None` once the source is exhausted.
pub(super) fn next_fields<'h>(
    obj: &HeapReadMut<'h, CsvObject>,
    vm: &mut VM<'h>,
) -> RunResult<Option<(Vec<Value>, u64)>> {
    let (source, field_hint) = {
        let CsvObject::Reader(reader) = obj.get(vm.heap) else {
            unreachable!("dispatched on CsvObject::Reader")
        };
        (reader.source.clone_with_heap(vm.heap), reader.field_hint)
    };
    defer_drop!(source, vm);
    vm.heap.tracker().check_allocation(field_hint * VALUE_SIZE)?;
    let mut fields_guard = DropGuard::new(Vec::with_capacity(field_hint), vm);
    let (fields, vm) = fields_guard.as_parts_mut();
    let mut parser = Parser::new();

    // Native loops over source lines and their bytes: poll the tracker so time
    // limits still bite on one enormous line.
    let mut polls = 0usize;
    loop {
        vm.heap.tracker().check_time_every(polls)?;
        polls += 1;
        let line = {
            let mut guard = vm.recursion_guard()?;
            let vm = &mut *guard;
            source.read(vm).py_next(vm)?
        };
        let Some(line) = line else {
            // End of input mid-record: strict mode rejects it, otherwise the partial field closes the record.
            if parser.field_len != 0 || parser.state == State::InQuotedField {
                let heap: &HeapReader<'_> = vm.heap;
                let CsvObject::Reader(reader) = obj.get(heap) else {
                    unreachable!("dispatched on CsvObject::Reader")
                };
                let dialect = &reader.dialect;
                if dialect.strict {
                    return Err(ExcType::csv_error("unexpected end of data"));
                }
                parser.save_field(dialect, None, fields, heap)?;
                break;
            }
            return Ok(None);
        };
        defer_drop!(line, vm);
        if !line.is_str(vm.heap) {
            return Err(ExcType::csv_error(format!(
                "iterator should return strings, not {} (the file should be opened in text mode)",
                line.py_type_name(vm)
            )));
        }
        {
            let CsvObject::Reader(reader) = obj.get_mut(vm.heap) else {
                unreachable!("dispatched on CsvObject::Reader")
            };
            reader.line_num += 1;
        }
        // The parser only allocates, so the line and reader dialect are both borrowed in place
        // under `&HeapReader` with zero refcount bumps or atomic operations.
        let heap: &HeapReader<'_> = vm.heap;
        let CsvObject::Reader(reader) = obj.get(heap) else {
            unreachable!("dispatched on CsvObject::Reader")
        };
        let dialect = &reader.dialect;
        let line_str = line
            .as_str_heap(heap, vm.interns)
            .expect("reader line type checked above");
        let bytes = line_str.as_bytes();
        let mut pos = 0;
        while pos < bytes.len() {
            heap.tracker().check_time_every(polls)?;
            polls += 1;
            // Inside a field with ASCII delimiters, scan forward with SIMD byte search
            // and borrow the slice directly from `line_str` without copying into `Parser::field`.
            if let Some(run_end) = parser.scan_run_ascii(dialect, bytes, pos)
                && run_end > pos
            {
                parser.add_run_slice(line_str, pos, run_end)?;
                pos = run_end;
                if pos >= bytes.len() {
                    break;
                }
            }
            let byte = bytes[pos];
            if byte < 0x80 {
                pos += 1;
                // Fused closing-quote lookahead: handles the common `"field",`, `"field""..."`,
                // and `"field"\n` transitions directly without re-entering `scan_run_ascii` + `process_char`.
                if parser.state == State::InQuotedField
                    && dialect.quoting != Quoting::None
                    && dialect.quotechar == Some(byte as char)
                {
                    if let Some(&next_byte) = bytes.get(pos) {
                        if dialect.delimiter.is_ascii() && next_byte == (dialect.delimiter as u8) {
                            pos += 1;
                            parser.save_field(dialect, Some(line_str), fields, heap)?;
                            parser.state = State::StartField;
                            continue;
                        }
                        if next_byte == byte && dialect.doublequote {
                            pos += 1;
                            parser.add_char(byte as char, line_str)?;
                            parser.state = State::InQuotedField;
                            continue;
                        }
                        if next_byte == b'\r' || next_byte == b'\n' {
                            pos += 1;
                            parser.save_field(dialect, Some(line_str), fields, heap)?;
                            parser.state = State::EatCrNl;
                            continue;
                        }
                    } else {
                        parser.save_field(dialect, Some(line_str), fields, heap)?;
                        parser.state = State::StartRecord;
                        break;
                    }
                }
                parser.process_char(dialect, Some(byte as char), Some(line_str), fields, heap)?;
            } else {
                let c = line_str[pos..].chars().next().expect("pos is on a UTF-8 boundary");
                pos += c.len_utf8();
                parser.process_char(dialect, Some(c), Some(line_str), fields, heap)?;
            }
        }
        parser.end_line(dialect, line_str, fields, heap)?;
        if parser.state == State::StartRecord {
            break;
        }
    }
    let (fields, vm) = fields_guard.into_parts();
    let line_num = {
        let CsvObject::Reader(reader) = obj.get_mut(vm.heap) else {
            unreachable!("dispatched on CsvObject::Reader")
        };
        reader.field_hint = fields.len();
        reader.line_num
    };
    Ok(Some((fields, line_num)))
}

/// The parser states of CPython's `_csv.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    StartRecord,
    StartField,
    EscapedChar,
    InField,
    InQuotedField,
    EscapeInQuotedField,
    QuoteInQuotedField,
    EatCrNl,
    AfterEscapedCrNl,
}

/// Maximum byte window scanned per `memchr`/SWAR call before returning to the outer loop
/// so `ResourceTracker::check_time_every` still fires on giant unbroken fields.
const MAX_SCAN_CHUNK: usize = 64 * 1024;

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

/// Per-record parse state. Completed fields go to the caller's guarded `Vec`, so the
/// parser itself holds no heap references or dialect borrows across lines.
struct Parser {
    state: State,
    /// Materialized buffer used only when a field spans lines, contains escapes,
    /// or contains doubled quotes; ordinary single-line fields borrow directly
    /// from the source line via `borrowed`.
    field: String,
    /// Byte range in the current source line when the current field has not been materialized.
    borrowed: Option<(usize, usize)>,
    /// Characters in the current field (or `1` as a non-empty sentinel when `field_len_exact`
    /// is `false`), checked against [`FIELD_SIZE_LIMIT`].
    field_len: usize,
    /// `false` when a single-run field `<= FIELD_SIZE_LIMIT` bytes skipped character counting
    /// and stored `field_len = 1`; exact counting runs lazily only if a second chunk or char
    /// is appended to the same field.
    field_len_exact: bool,
    /// Whether the current field started without a quote: drives the `QUOTE_NONNUMERIC`,
    /// `QUOTE_STRINGS` and `QUOTE_NOTNULL` conversions.
    unquoted_field: bool,
}

impl Parser {
    fn new() -> Self {
        Self {
            state: State::StartRecord,
            field: String::new(),
            borrowed: None,
            field_len: 0,
            field_len_exact: true,
            unquoted_field: false,
        }
    }

    /// Ensures `self.field_len` holds the exact character count of the current field before
    /// appending more data or checking against [`FIELD_SIZE_LIMIT`].
    #[inline]
    fn ensure_exact_field_len(&mut self) {
        if !self.field_len_exact {
            self.field_len = self.field.chars().count();
            self.field_len_exact = true;
        }
    }

    /// Copies any currently borrowed slice from `line` into `self.field`.
    #[inline]
    fn materialize_borrowed(&mut self, line: &str) {
        if let Some((start, end)) = self.borrowed.take() {
            self.field.push_str(&line[start..end]);
        }
    }

    /// Scans forward from `pos` in `bytes` for the next ASCII special byte in `InField` /
    /// `InQuotedField`, bounded by [`MAX_SCAN_CHUNK`] so time-limit polling stays responsive.
    #[inline]
    fn scan_run_ascii(&self, dialect: &Dialect, bytes: &[u8], pos: usize) -> Option<usize> {
        if !dialect.delimiter.is_ascii()
            || dialect.escapechar.is_some_and(|c| !c.is_ascii())
            || dialect.quotechar.is_some_and(|c| !c.is_ascii())
        {
            return None;
        }
        let limit = pos.saturating_add(MAX_SCAN_CHUNK).min(bytes.len());
        let slice = &bytes[pos..limit];
        let delim = dialect.delimiter as u8;
        let escape = dialect.escapechar.map(|c| c as u8);
        let quote = (dialect.quoting != Quoting::None)
            .then(|| dialect.quotechar.map(|c| c as u8))
            .flatten();
        match self.state {
            State::InField => {
                let off = match escape {
                    None => memchr::memchr3(delim, b'\r', b'\n', slice),
                    Some(esc) => find_byte4(slice, delim, b'\r', b'\n', esc),
                };
                Some(off.map_or(limit, |o| pos + o))
            }
            State::InQuotedField => {
                let off = match (quote, escape) {
                    (Some(q), None) => memchr::memchr(q, slice),
                    (Some(q), Some(esc)) => memchr::memchr2(q, esc, slice),
                    (None, Some(esc)) => memchr::memchr(esc, slice),
                    (None, None) => return None,
                };
                Some(off.map_or(limit, |o| pos + o))
            }
            _ => None,
        }
    }

    /// Handles the end of a source line, flushing any borrowed field slice so it survives
    /// onto the next line for multi-line records.
    #[inline]
    fn end_line(
        &mut self,
        dialect: &Dialect,
        line: &str,
        fields: &mut Vec<Value>,
        heap: &HeapReader<'_>,
    ) -> RunResult<()> {
        self.process_char(dialect, None, Some(line), fields, heap)?;
        self.materialize_borrowed(line);
        Ok(())
    }

    /// Feeds one character, or `None` for the end of a source line.
    fn process_char(
        &mut self,
        d: &Dialect,
        c: Option<char>,
        line: Option<&str>,
        fields: &mut Vec<Value>,
        heap: &HeapReader<'_>,
    ) -> RunResult<()> {
        // The state a line break leads to: the record is complete at end of line,
        // otherwise the rest of the terminator is swallowed.
        let after_break = |c: Option<char>| {
            if c.is_none() {
                State::StartRecord
            } else {
                State::EatCrNl
            }
        };

        match self.state {
            State::StartRecord => match c {
                // An empty line is an empty record.
                None => {}
                Some('\n' | '\r') => self.state = State::EatCrNl,
                Some(_) => {
                    self.state = State::StartField;
                    return self.process_char(d, c, line, fields, heap);
                }
            },
            State::StartField => {
                self.unquoted_field = true;
                match c {
                    None | Some('\n' | '\r') => {
                        self.save_field(d, line, fields, heap)?;
                        self.state = after_break(c);
                    }
                    Some(ch) if is_quote_char(d, ch) => {
                        self.unquoted_field = false;
                        self.state = State::InQuotedField;
                    }
                    Some(ch) if Some(ch) == d.escapechar => self.state = State::EscapedChar,
                    // Leading spaces are skipped.
                    Some(' ') if d.skipinitialspace => {}
                    Some(ch) if ch == d.delimiter => self.save_field(d, line, fields, heap)?,
                    Some(ch) => {
                        if let Some(line) = line {
                            self.add_char(ch, line)?;
                        }
                        self.state = State::InField;
                    }
                }
            }
            State::EscapedChar => {
                if let Some(ch @ ('\n' | '\r')) = c {
                    if let Some(line) = line {
                        self.add_char(ch, line)?;
                    }
                    self.state = State::AfterEscapedCrNl;
                } else {
                    if let Some(line) = line {
                        self.add_char(c.unwrap_or('\n'), line)?;
                    }
                    self.state = State::InField;
                }
            }
            State::AfterEscapedCrNl => {
                if c.is_some() {
                    self.state = State::InField;
                    return self.process_char(d, c, line, fields, heap);
                }
            }
            State::InField => match c {
                None | Some('\n' | '\r') => {
                    self.save_field(d, line, fields, heap)?;
                    self.state = after_break(c);
                }
                Some(ch) if Some(ch) == d.escapechar => self.state = State::EscapedChar,
                Some(ch) if ch == d.delimiter => {
                    self.save_field(d, line, fields, heap)?;
                    self.state = State::StartField;
                }
                Some(ch) => {
                    if let Some(line) = line {
                        self.add_char(ch, line)?;
                    }
                }
            },
            State::InQuotedField => match c {
                // The record continues on the next source line.
                None => {}
                Some(ch) if Some(ch) == d.escapechar => self.state = State::EscapeInQuotedField,
                Some(ch) if is_quote_char(d, ch) => {
                    self.state = if d.doublequote {
                        State::QuoteInQuotedField
                    } else {
                        State::InField
                    };
                }
                Some(ch) => {
                    if let Some(line) = line {
                        self.add_char(ch, line)?;
                    }
                }
            },
            State::EscapeInQuotedField => {
                if let Some(line) = line {
                    self.add_char(c.unwrap_or('\n'), line)?;
                }
                self.state = State::InQuotedField;
            }
            State::QuoteInQuotedField => match c {
                Some(ch) if is_quote_char(d, ch) => {
                    if let Some(line) = line {
                        self.add_char(ch, line)?;
                    }
                    self.state = State::InQuotedField;
                }
                Some(ch) if ch == d.delimiter => {
                    self.save_field(d, line, fields, heap)?;
                    self.state = State::StartField;
                }
                None | Some('\n' | '\r') => {
                    self.save_field(d, line, fields, heap)?;
                    self.state = after_break(c);
                }
                Some(_) if d.strict => {
                    return Err(ExcType::csv_error(format!(
                        "'{}' expected after '{}'",
                        d.delimiter,
                        d.quotechar.expect("quoting is enabled")
                    )));
                }
                Some(ch) => {
                    if let Some(line) = line {
                        self.add_char(ch, line)?;
                    }
                    self.state = State::InField;
                }
            },
            State::EatCrNl => match c {
                // The rest of a `\r\n` terminator.
                Some('\n' | '\r') => {}
                None => self.state = State::StartRecord,
                Some(_) => {
                    return Err(ExcType::csv_error(
                        "new-line character seen in unquoted field - do you need to open the file with newline=''?",
                    ));
                }
            },
        }
        Ok(())
    }

    /// Records or appends a run of ordinary characters from `line[start..end]`, staying
    /// zero-copy on `line` whenever the field has not been materialized into `self.field`.
    #[inline]
    fn add_run_slice(&mut self, line: &str, start: usize, end: usize) -> RunResult<()> {
        let run = &line[start..end];
        if self.field_len == 0 && self.borrowed.is_none() && self.field.is_empty() {
            if run.len() > FIELD_SIZE_LIMIT {
                let count = if run.is_ascii() { run.len() } else { run.chars().count() };
                if count > FIELD_SIZE_LIMIT {
                    return Err(field_limit_error());
                }
                self.field.push_str(run);
                self.field_len = count;
                self.field_len_exact = true;
                return Ok(());
            }
            if run.is_empty() {
                return Ok(());
            }
            // Single-run field within `FIELD_SIZE_LIMIT` bytes: `chars <= bytes <= FIELD_SIZE_LIMIT`
            // holds for all valid UTF-8, so skip character counting altogether.
            self.borrowed = Some((start, end));
            self.field_len = 1;
            self.field_len_exact = false;
            return Ok(());
        }

        self.materialize_borrowed(line);
        self.ensure_exact_field_len();
        let count = if run.is_ascii() { run.len() } else { run.chars().count() };
        if self.field_len + count > FIELD_SIZE_LIMIT {
            return Err(field_limit_error());
        }
        self.field.push_str(run);
        self.field_len += count;
        Ok(())
    }

    /// Appends a character to the current field, within the field size limit.
    #[inline]
    fn add_char(&mut self, c: char, line: &str) -> RunResult<()> {
        self.materialize_borrowed(line);
        self.ensure_exact_field_len();
        if self.field_len >= FIELD_SIZE_LIMIT {
            Err(field_limit_error())
        } else {
            self.field.push(c);
            self.field_len += 1;
            Ok(())
        }
    }

    /// Closes the current field: an unquoted empty field is `None` under `QUOTE_NOTNULL` /
    /// `QUOTE_STRINGS`, an unquoted non-empty one a `float` under `QUOTE_NONNUMERIC` / `QUOTE_STRINGS`.
    fn save_field(
        &mut self,
        dialect: &Dialect,
        line: Option<&str>,
        fields: &mut Vec<Value>,
        heap: &HeapReader<'_>,
    ) -> RunResult<()> {
        let text: &str = if let Some((start, end)) = self.borrowed.take() {
            &line.expect("borrowed field belongs to current line")[start..end]
        } else {
            self.field.as_str()
        };
        let quoting = dialect.quoting;
        let unquoted = self.unquoted_field;
        let numeric = unquoted && self.field_len != 0 && matches!(quoting, Quoting::Nonnumeric | Quoting::Strings);
        let number = numeric.then(|| parse_f64_from_str(text)).transpose()?;
        heap.tracker()
            .check_growth(fields.len(), fields.capacity(), VALUE_SIZE)?;
        let value = if let Some(number) = number {
            Value::Float(number)
        } else if unquoted && self.field_len == 0 && matches!(quoting, Quoting::Notnull | Quoting::Strings) {
            Value::None
        } else {
            Value::from_str(text, heap)
        };
        self.field.clear();
        self.field_len = 0;
        self.field_len_exact = true;
        self.unquoted_field = false;
        fields.push(value);
        Ok(())
    }
}

/// Whether `c` opens or closes a quoted field under `dialect`.
#[inline]
fn is_quote_char(dialect: &Dialect, c: char) -> bool {
    Some(c) == dialect.quotechar && dialect.quoting != Quoting::None
}

/// The `_csv.Error` for a field past [`FIELD_SIZE_LIMIT`].
fn field_limit_error() -> RunError {
    ExcType::csv_error(format!("field larger than field limit ({FIELD_SIZE_LIMIT})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_byte4_matches_scalar_scan_for_every_byte_and_lane() {
        let targets = (b',', b'"', b'\r', b'\n');
        for lane in 0..8usize {
            for byte in 0u8..=u8::MAX {
                let mut chunk = [b'a'; 8];
                chunk[lane] = byte;
                let got = find_byte4(&chunk, targets.0, targets.1, targets.2, targets.3);
                let expected = matches!(byte, b',' | b'"' | b'\r' | b'\n').then_some(lane);
                assert_eq!(got, expected, "8-byte mismatch for lane={lane}, byte=0x{byte:02x}");
            }
        }
        // Long slice (>= 16 bytes) exercising both SWAR loop and tail.
        let mut long = vec![b'x'; 37];
        assert_eq!(find_byte4(&long, b',', b'"', b'\r', b'\n'), None);
        for pos in 0..long.len() {
            long[pos] = b'\n';
            assert_eq!(find_byte4(&long, b',', b'"', b'\r', b'\n'), Some(pos));
            long[pos] = b'x';
        }
    }
}
