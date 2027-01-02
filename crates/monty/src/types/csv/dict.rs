//! `csv.DictReader` and `csv.DictWriter`: the pure-Python wrappers of CPython's `csv.py`,
//! mapping rows to and from dicts keyed by `fieldnames`.

use std::{mem, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    args::ArgValues,
    bytecode::{CallResult, VM},
    defer_drop, defer_drop_mut,
    exception_private::{ExcType, ExcTypeExt, RunError, RunResult, SimpleException},
    heap::{ContainsHeap, DropGuard, DropWithContext, HeapData, HeapId, HeapObjectRead, HeapRead, HeapReadMut},
    string_builder::StringBuilder,
    types::{
        CsvObject, Dict, List, PyTrait, Set,
        csv::{
            Dialect,
            writer::{TerminatorMatcher, clear_values, writerow_now},
        },
        iter::collect_iterable,
    },
    value::{VALUE_SIZE, Value},
};

/// A `csv.DictReader`: a `_csv.reader` plus the header handling around it.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct DictReader {
    /// The underlying `_csv.reader`. Owned.
    pub(crate) reader: Value,
    /// `None` until the header row is read (or `fieldnames` is assigned). Owned.
    pub(crate) fieldnames: Option<Value>,
    /// Key for the surplus fields of a long row. Owned.
    pub(crate) restkey: Value,
    /// Value for the missing fields of a short row. Owned.
    pub(crate) restval: Value,
    /// The `dialect` argument as passed, which is what `.dialect` reports. Owned.
    pub(crate) dialect: Value,
    pub(crate) line_num: u64,
    /// Keys in the last row's dict: the capacity the next one starts at. Below the header
    /// width when a name repeats, since the repeat overwrites its slot; zero before any row.
    #[serde(skip)]
    dict_hint: usize,
    /// Cached owned field names to avoid re-reading and reallocating `Vec<Value>` on every row.
    #[serde(skip)]
    pub(super) fieldnames_cache: Option<FieldnamesCache>,
}

/// Cached owned copy of `DictReader.fieldnames`, verified against the live attribute before use.
#[derive(Debug)]
pub(super) struct FieldnamesCache {
    source: Value,
    names: Vec<Value>,
}

impl<C: ContainsHeap> DropWithContext<C> for FieldnamesCache {
    fn drop_with(self, ctx: &mut C) {
        self.source.drop_with(ctx);
        self.names.drop_with(ctx);
    }
}

impl FieldnamesCache {
    fn for_each_child_id(&self, mut on_child: impl FnMut(HeapId)) {
        if let Value::Ref(id) = &self.source {
            on_child(*id);
        }
        for name in &self.names {
            if let Value::Ref(id) = name {
                on_child(*id);
            }
        }
    }

    fn py_dec_ref_ids(&mut self, stack: &mut Vec<HeapId>) {
        self.source.py_dec_ref_ids(stack);
        for name in &mut self.names {
            name.py_dec_ref_ids(stack);
        }
    }

    fn is_current(&self, fieldnames: &Value, vm: &VM<'_>) -> bool {
        self.source.is(fieldnames)
            && match fieldnames {
                Value::Ref(id) => match vm.heap.get(*id) {
                    HeapData::List(list) => {
                        let items = list.items();
                        items.len() == self.names.len()
                            && self
                                .names
                                .iter()
                                .enumerate()
                                .all(|(i, name)| items.map_item(i, |item| item.is(name)))
                    }
                    HeapData::Tuple(_)
                    | HeapData::Str(_)
                    | HeapData::Bytes(_)
                    | HeapData::Range(_)
                    | HeapData::FrozenSet(_) => true,
                    _ => false,
                },
                _ => true,
            }
    }
}

impl DictReader {
    pub(crate) fn new(
        reader: Value,
        fieldnames: Option<Value>,
        restkey: Value,
        restval: Value,
        dialect: Value,
    ) -> Self {
        Self {
            reader,
            fieldnames,
            restkey,
            restval,
            dialect,
            line_num: 0,
            dict_hint: 0,
            fieldnames_cache: None,
        }
    }

    /// Invokes `on_child` for each heap id this reader owns (GC trace hook).
    pub(crate) fn for_each_child_id(&self, mut on_child: impl FnMut(HeapId)) {
        for value in [
            Some(&self.reader),
            self.fieldnames.as_ref(),
            Some(&self.restkey),
            Some(&self.restval),
            Some(&self.dialect),
        ]
        .into_iter()
        .flatten()
        {
            if let Value::Ref(id) = value {
                on_child(*id);
            }
        }
        if let Some(cache) = &self.fieldnames_cache {
            cache.for_each_child_id(on_child);
        }
    }

    /// Releases every owned reference (mirrors `for_each_child_id`).
    pub(crate) fn py_dec_ref_ids(&mut self, stack: &mut Vec<HeapId>) {
        self.reader.py_dec_ref_ids(stack);
        if let Some(fieldnames) = &mut self.fieldnames {
            fieldnames.py_dec_ref_ids(stack);
        }
        self.restkey.py_dec_ref_ids(stack);
        self.restval.py_dec_ref_ids(stack);
        self.dialect.py_dec_ref_ids(stack);
        if let Some(cache) = &mut self.fieldnames_cache {
            cache.py_dec_ref_ids(stack);
        }
    }
}

/// Local row-building state held in a single `DropGuard` so `dict`, `items`, and `cache`
/// can be borrowed disjointly alongside `&mut VM` without leaking on error.
struct RowBuildState {
    cache: FieldnamesCache,
    items: Vec<Value>,
    dict: Dict,
}

impl<C: ContainsHeap> DropWithContext<C> for RowBuildState {
    fn drop_with(self, ctx: &mut C) {
        self.cache.drop_with(ctx);
        self.items.drop_with(ctx);
        self.dict.drop_with(ctx);
    }
}

/// A `csv.DictWriter`: a `_csv.writer` plus the field order a row dict is flattened in.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct DictWriter {
    /// The underlying `_csv.writer`. Owned.
    pub(crate) writer: Value,
    /// Any iterable of keys, as passed. Owned.
    pub(crate) fieldnames: Value,
    /// Value written for a key the row dict lacks. Owned.
    pub(crate) restval: Value,
    /// The `extrasaction` argument, lower-cased at construction; a key outside `fieldnames`
    /// raises when it is `'raise'` at the time of the write. Owned.
    pub(crate) extrasaction: Value,
}

impl DictWriter {
    pub(crate) fn new(writer: Value, fieldnames: Value, restval: Value, extrasaction: Value) -> Self {
        Self {
            writer,
            fieldnames,
            restval,
            extrasaction,
        }
    }

    /// Invokes `on_child` for each heap id this writer owns (GC trace hook).
    pub(crate) fn for_each_child_id(&self, mut on_child: impl FnMut(HeapId)) {
        for value in [&self.writer, &self.fieldnames, &self.restval, &self.extrasaction] {
            if let Value::Ref(id) = value {
                on_child(*id);
            }
        }
    }

    /// Releases every owned reference (mirrors `for_each_child_id`).
    pub(crate) fn py_dec_ref_ids(&mut self, stack: &mut Vec<HeapId>) {
        self.writer.py_dec_ref_ids(stack);
        self.fieldnames.py_dec_ref_ids(stack);
        self.restval.py_dec_ref_ids(stack);
        self.extrasaction.py_dec_ref_ids(stack);
    }
}

/// `DictReader.fieldnames`: reads the header row on first access, then reports the names
/// (`None` for an empty source). The caller owns the returned reference.
pub(super) fn reader_fieldnames<'h>(obj: &HeapReadMut<'h, CsvObject>, vm: &mut VM<'h>) -> RunResult<Value> {
    let (reader, unset) = {
        let CsvObject::DictReader(dict_reader) = obj.get(vm.heap) else {
            unreachable!("dispatched on CsvObject::DictReader")
        };
        (
            dict_reader.reader.clone_with_heap(vm.heap),
            dict_reader.fieldnames.is_none(),
        )
    };
    defer_drop!(reader, vm);
    if unset && let Some((header, _)) = next_row(reader, vm)? {
        let header = List::allocate(header, vm.heap);
        let CsvObject::DictReader(dict_reader) = obj.get_mut(vm.heap) else {
            unreachable!("dispatched on CsvObject::DictReader")
        };
        // The source iterator may have assigned fieldnames while yielding the header.
        let old_header = dict_reader.fieldnames.replace(header);
        let old_cache = dict_reader.fieldnames_cache.take();
        old_header.drop_with(vm);
        old_cache.drop_with(vm);
    }
    let line_num = reader_line_num(reader, vm);
    if let CsvObject::DictReader(dict_reader) = obj.get_mut(vm.heap) {
        dict_reader.line_num = line_num;
    }
    let CsvObject::DictReader(dict_reader) = obj.get(vm.heap) else {
        unreachable!("dispatched on CsvObject::DictReader")
    };
    Ok(dict_reader
        .fieldnames
        .as_ref()
        .map_or(Value::None, |names| names.clone_with_heap(vm.heap)))
}

/// `DictReader.__next__`: the next non-empty row as a dict, with `restkey` / `restval`
/// covering a length mismatch against `fieldnames`.
pub(super) fn reader_next<'h>(obj: &HeapReadMut<'h, CsvObject>, vm: &mut VM<'h>) -> RunResult<Option<Value>> {
    let first = matches!(obj.get(vm.heap), CsvObject::DictReader(dict_reader) if dict_reader.line_num == 0);
    if first {
        // Used only for its side effect of reading the header, as in CPython.
        reader_fieldnames(obj, vm)?.drop_with(vm);
    }
    let (reader, dict_hint) = {
        let CsvObject::DictReader(dict_reader) = obj.get(vm.heap) else {
            unreachable!("dispatched on CsvObject::DictReader")
        };
        (dict_reader.reader.clone_with_heap(vm.heap), dict_reader.dict_hint)
    };
    defer_drop!(reader, vm);

    let Some((items, mut line_num)) = next_row(reader, vm)? else {
        return Ok(None);
    };
    let (items, vm) = {
        let mut items_guard = DropGuard::new(items, vm);
        let (items, vm) = items_guard.as_parts_mut();
        // Blank lines yield empty rows, which CPython skips here. A native loop over the
        // source, so it polls the clock: an endless run of blank lines must still time out.
        let mut skipped = 0usize;
        while items.is_empty() {
            vm.heap.tracker().check_time_every(skipped)?;
            skipped += 1;
            let Some((next, next_line_num)) = next_row(reader, vm)? else {
                return Ok(None);
            };
            line_num = next_line_num;
            mem::replace(items, next).drop_with(vm);
        }
        items_guard.into_parts()
    };

    // Refresh `fieldnames_cache` only if `self.fieldnames` was reassigned or mutated,
    // update `line_num`, and move the cache out into a local guard so `dict.set(..., vm)`
    // can run without holding a borrow on `vm.heap`.
    let cache_current = {
        let CsvObject::DictReader(dict_reader) = obj.get(vm.heap) else {
            unreachable!("dispatched on CsvObject::DictReader")
        };
        matches!(
            (&dict_reader.fieldnames, &dict_reader.fieldnames_cache),
            (Some(names), Some(cache)) if cache.is_current(names, vm)
        )
    };
    let existing_cache = {
        let CsvObject::DictReader(dict_reader) = obj.get_mut(vm.heap) else {
            unreachable!("dispatched on CsvObject::DictReader")
        };
        dict_reader.line_num = line_num;
        if cache_current {
            dict_reader.fieldnames_cache.take()
        } else {
            None
        }
    };
    let cache = if let Some(cache) = existing_cache {
        cache
    } else {
        let fieldnames = match obj.get(vm.heap) {
            CsvObject::DictReader(dict_reader) => dict_reader
                .fieldnames
                .as_ref()
                .map_or(Value::None, |names| names.clone_with_heap(vm.heap)),
            _ => unreachable!("dispatched on CsvObject::DictReader"),
        };
        defer_drop!(fieldnames, vm);
        let names = fieldnames_items(fieldnames, vm)?;
        let mut names_guard = DropGuard::new(names, vm);
        let (names, vm) = names_guard.as_parts_mut();
        FieldnamesCache {
            source: fieldnames.clone_with_heap(vm.heap),
            names: mem::take(names),
        }
    };

    let (name_count, item_count) = (cache.names.len(), items.len());
    // The last row's key count predicts this one's; the first row assumes distinct names.
    let capacity = if dict_hint == 0 { name_count } else { dict_hint };
    // The table is sized up front from a width the caller controls, so charge it as a
    // dict copy does before it exists.
    vm.heap
        .tracker()
        .check_allocation(capacity.saturating_mul(2 * VALUE_SIZE))?;
    let mut build_guard = DropGuard::new(
        RowBuildState {
            cache,
            items,
            dict: Dict::with_capacity(capacity),
        },
        vm,
    );
    let (state, vm) = build_guard.as_parts_mut();
    // `dict(zip(fieldnames, row))`: the surplus of the longer side stays behind.
    let paired = name_count.min(item_count);
    {
        let items_iter = state.items.drain(..paired);
        defer_drop_mut!(items_iter, vm);
        for (index, item) in items_iter.enumerate() {
            let key = state.cache.names[index].clone_with_heap(vm.heap);
            if let Some(old) = state.dict.set(key, item, vm)? {
                old.drop_with(vm);
            }
        }
    }
    if name_count < item_count {
        let restkey = match obj.get(vm.heap) {
            CsvObject::DictReader(dict_reader) => dict_reader.restkey.clone_with_heap(vm.heap),
            _ => unreachable!("dispatched on CsvObject::DictReader"),
        };
        let extra = List::allocate(mem::take(&mut state.items), vm.heap);
        if let Some(old) = state.dict.set(restkey, extra, vm)? {
            old.drop_with(vm);
        }
    } else if name_count > item_count {
        let restval = match obj.get(vm.heap) {
            CsvObject::DictReader(dict_reader) => dict_reader.restval.clone_with_heap(vm.heap),
            _ => unreachable!("dispatched on CsvObject::DictReader"),
        };
        defer_drop!(restval, vm);
        for name in &state.cache.names[paired..] {
            let key = name.clone_with_heap(vm.heap);
            let val = restval.clone_with_heap(vm.heap);
            if let Some(old) = state.dict.set(key, val, vm)? {
                old.drop_with(vm);
            }
        }
    }
    let (RowBuildState { cache, items, dict }, vm) = build_guard.into_parts();
    debug_assert!(items.is_empty());
    let key_count = dict.len();
    if let CsvObject::DictReader(dict_reader) = obj.get_mut(vm.heap) {
        dict_reader.dict_hint = key_count;
        let old_cache = dict_reader.fieldnames_cache.replace(cache);
        old_cache.drop_with(vm);
    } else {
        cache.drop_with(vm);
    }
    Ok(Some(Value::allocate(dict, vm.heap)))
}

/// `DictWriter.writerow(rowdict)`: flattens the dict in `fieldnames` order and writes it.
pub(super) fn writer_writerow<'h>(
    obj: &HeapRead<'h, CsvObject>,
    args: ArgValues,
    vm: &mut VM<'h>,
) -> RunResult<CallResult> {
    let rowdict = args.get_one_arg("DictWriter.writerow", vm.heap)?;
    defer_drop!(rowdict, vm);
    let spec: Option<RowSpec> = None;
    defer_drop_mut!(spec, vm);
    let items = dict_to_list(obj, spec, rowdict, vm)?;
    defer_drop!(items, vm);
    write_items(obj, items, vm)
}

/// `DictWriter.writeheader()`: `self.writerow(dict(zip(self.fieldnames, self.fieldnames)))`,
/// returning what `write()` did. The dict is what rejects an unhashable name, and a repeated
/// name collapses in it, so the row goes through it as in CPython.
pub(super) fn writer_writeheader<'h>(
    obj: &HeapRead<'h, CsvObject>,
    args: ArgValues,
    vm: &mut VM<'h>,
) -> RunResult<CallResult> {
    args.check_zero_args("DictWriter.writeheader", vm.heap)?;
    let fieldnames = dict_writer_part(obj, vm, |writer| writer.fieldnames.clone_with_heap(vm.heap));
    defer_drop!(fieldnames, vm);
    let names = fieldnames_items(fieldnames, vm)?;
    defer_drop!(names, vm);
    let mut header_guard = DropGuard::new(Dict::with_capacity(names.len()), vm);
    let (header, vm) = header_guard.as_parts_mut();
    for name in names {
        if let Some(old) = header.set(name.clone_with_heap(vm.heap), name.clone_with_heap(vm.heap), vm)? {
            old.drop_with(vm);
        }
    }
    let (header, vm) = header_guard.into_parts();
    let header = Value::allocate(header, vm.heap);
    defer_drop!(header, vm);
    let spec: Option<RowSpec> = None;
    defer_drop_mut!(spec, vm);
    let items = dict_to_list(obj, spec, header, vm)?;
    defer_drop!(items, vm);
    write_items(obj, items, vm)
}

/// `DictWriter.writerows(rowdicts)`: flattens and writes each dict.
///
/// A file target gets every row in one host write, so the dicts are all flattened first;
/// any other target is written synchronously as each dict arrives.
pub(super) fn writer_writerows<'h>(
    obj: &HeapRead<'h, CsvObject>,
    args: ArgValues,
    vm: &mut VM<'h>,
) -> RunResult<CallResult> {
    let rowdicts = args.get_one_arg("DictWriter.writerows", vm.heap)?;
    defer_drop!(rowdicts, vm);
    let writer = dict_writer_part(obj, vm, |writer| writer.writer.clone_with_heap(vm.heap));
    defer_drop!(writer, vm);
    let Some((targets_file, target, write, dialect)) = writer_parts(writer, vm) else {
        return Err(RunError::internal("DictWriter: writer is not a _csv.writer"));
    };
    defer_drop!(target, vm);
    defer_drop!(write, vm);
    // Filled by the first row and refreshed whenever an attribute changes between rows.
    let spec: Option<RowSpec> = None;
    defer_drop_mut!(spec, vm);
    if targets_file {
        let rows = collect_iterable(rowdicts, vm)?;
        defer_drop!(rows, vm);
        let mut lists_guard = DropGuard::new(Vec::with_capacity(rows.len()), vm);
        let (flattened, vm) = lists_guard.as_parts_mut();
        for rowdict in rows {
            let items = dict_to_list(obj, spec, rowdict, vm)?;
            flattened.push(List::allocate(items, vm.heap));
        }
        let (lists, vm) = lists_guard.into_parts();
        let rows = List::allocate(lists, vm.heap);
        defer_drop!(rows, vm);
        with_writer(writer, vm, |writer_obj, vm| {
            let rows = rows.clone_with_heap(vm.heap);
            super::writer::writerows(writer_obj, ArgValues::One(rows), vm)
        })
    } else {
        let iterator = rowdicts.py_iter(vm)?.require_synchronous(vm)?;
        defer_drop!(iterator, vm);
        let matcher = TerminatorMatcher::from_lineterminator(&dialect.lineterminator);
        let mut line = StringBuilder::new(vm.heap.tracker());
        // One view across the loop: its step count is what polls the time limit.
        let mut rows = iterator.read(vm);
        let mut items_buf: Vec<Value> = Vec::new();
        while let Some(rowdict) = rows.py_next(vm)? {
            defer_drop!(rowdict, vm);
            let mut items_guard = DropGuard::new(items_buf, vm);
            let (items, vm) = items_guard.as_parts_mut();
            dict_to_list_into(obj, spec, rowdict, items, vm)?;
            writerow_now(target, write, &dialect, &matcher, items, &mut line, vm)?;
            clear_values(items, vm);
            let (items, _vm) = items_guard.into_parts();
            items_buf = items;
        }
        Ok(CallResult::Value(Value::None))
    }
}

/// What flattening a row needs: `fieldnames` as a list, the set CPython subtracts them
/// through under `extrasaction='raise'` (`None` under `'ignore'`), and `restval`.
///
/// CPython reads the attributes for every row, so a `writerows` call keeps one of these
/// and rebuilds it when [`RowSpec::is_current`] sees an attribute change between rows.
struct RowSpec {
    /// The attribute objects the spec was read from, kept to detect reassignment.
    fieldnames: Value,
    restval: Value,
    extrasaction: Value,
    names: Vec<Value>,
    known: Option<Value>,
    /// Number of distinct keys in `known` (equals `names.len()` when fieldnames are unique).
    known_len: usize,
    /// `true` when every fieldname is a built-in hashable primitive (no custom `__hash__`/`__eq__`),
    /// enabling the exact subset check during the `dict_get` pass without extra allocations.
    all_primitive_keys: bool,
}

impl<C: ContainsHeap> DropWithContext<C> for RowSpec {
    fn drop_with(self, ctx: &mut C) {
        self.fieldnames.drop_with(ctx);
        self.restval.drop_with(ctx);
        self.extrasaction.drop_with(ctx);
        self.names.drop_with(ctx);
        self.known.drop_with(ctx);
    }
}

impl RowSpec {
    /// Reads the spec off the writer for `rowdict`. Under `'raise'` CPython reaches
    /// `rowdict.keys()` before it hashes the names, so a row that is not a dict fails here
    /// first; under `'ignore'` it iterates `fieldnames` before `rowdict.get()`.
    fn read<'h>(obj: &HeapRead<'h, CsvObject>, rowdict: &Value, vm: &mut VM<'h>) -> RunResult<Self> {
        let (fieldnames, restval, extrasaction) = dict_writer_part(obj, vm, |writer| {
            (
                writer.fieldnames.clone_with_heap(vm.heap),
                writer.restval.clone_with_heap(vm.heap),
                writer.extrasaction.clone_with_heap(vm.heap),
            )
        });
        defer_drop!(fieldnames, vm);
        defer_drop!(restval, vm);
        defer_drop!(extrasaction, vm);
        let raise_on_extra = extrasaction.as_str(vm) == Some("raise");
        if raise_on_extra && row_dict(rowdict, vm).is_none() {
            return Err(dict_method_missing(rowdict, raise_on_extra, vm));
        }
        let mut names_guard = DropGuard::new(fieldnames_items(fieldnames, vm)?, vm);
        let (names, vm) = names_guard.as_parts_mut();
        let (known, known_len) = if raise_on_extra {
            let (set, len) = known_names(names, vm)?;
            (Some(set), len)
        } else {
            (None, 0)
        };
        let all_primitive_keys = names.iter().all(|name| is_primitive_key(name, vm));
        let (names, vm) = names_guard.into_parts();
        Ok(Self {
            fieldnames: fieldnames.clone_with_heap(vm.heap),
            restval: restval.clone_with_heap(vm.heap),
            extrasaction: extrasaction.clone_with_heap(vm.heap),
            names,
            known,
            known_len,
            all_primitive_keys,
        })
    }

    /// Whether the attributes still describe this spec: the same three objects, and for a
    /// `fieldnames` list the same items, since the list can be mutated in place between
    /// rows. A mutable iterable of any other kind (a set, a dict view) is reread per row.
    fn is_current(&self, fieldnames: &Value, restval: &Value, extrasaction: &Value, vm: &VM<'_>) -> bool {
        self.fieldnames.is(fieldnames)
            && self.restval.is(restval)
            && self.extrasaction.is(extrasaction)
            && match fieldnames {
                Value::Ref(id) => match vm.heap.get(*id) {
                    HeapData::List(list) => {
                        let items = list.items();
                        items.len() == self.names.len()
                            && self
                                .names
                                .iter()
                                .enumerate()
                                .all(|(i, name)| items.map_item(i, |item| item.is(name)))
                    }
                    HeapData::Tuple(_)
                    | HeapData::Str(_)
                    | HeapData::Bytes(_)
                    | HeapData::Range(_)
                    | HeapData::FrozenSet(_) => true,
                    _ => false,
                },
                _ => true,
            }
    }
}

/// Returns `true` when `value` is a built-in hashable primitive whose hash/equality cannot
/// execute user Python code or raise.
#[inline]
fn is_primitive_key(value: &Value, vm: &VM<'_>) -> bool {
    match value {
        Value::None
        | Value::Bool(_)
        | Value::Int(_)
        | Value::Float(_)
        | Value::InternString(_)
        | Value::InlineString(_)
        | Value::InternLongInt(_) => true,
        Value::Ref(id) => matches!(
            vm.heap.get(*id),
            HeapData::Str(_) | HeapData::LongInt(_) | HeapData::Bytes(_)
        ),
        _ => false,
    }
}

/// `set(fieldnames)`, returning the allocated set and its distinct element count so the
/// `'raise'` check can verify uniqueness and hashability as CPython does.
fn known_names(names: &[Value], vm: &mut VM<'_>) -> RunResult<(Value, usize)> {
    let mut known_guard = DropGuard::new(Set::new(), vm);
    let (known, vm) = known_guard.as_parts_mut();
    for name in names {
        known.add(name.clone_with_heap(vm.heap), vm)?;
    }
    let len = known.len();
    let (known, vm) = known_guard.into_parts();
    Ok((Value::allocate(known, vm.heap), len))
}

/// `DictWriter._dict_to_list`: `rowdict.get(key, restval)` for each field name, after the
/// `extrasaction='raise'` check for keys outside `fieldnames`.
///
/// `spec` is the caller's cache across rows, filled or refreshed here when the
/// attributes it was read from changed; the attributes are untouched until a row arrives.
fn dict_to_list<'h>(
    obj: &HeapRead<'h, CsvObject>,
    spec: &mut Option<RowSpec>,
    rowdict: &Value,
    vm: &mut VM<'h>,
) -> RunResult<Vec<Value>> {
    let mut items_guard = DropGuard::new(Vec::new(), vm);
    let (items, vm) = items_guard.as_parts_mut();
    dict_to_list_into(obj, spec, rowdict, items, vm)?;
    Ok(items_guard.into_inner())
}

/// Populates `items` with the row's values in `fieldnames` order, reusing `items`'s buffer.
fn dict_to_list_into<'h>(
    obj: &HeapRead<'h, CsvObject>,
    spec: &mut Option<RowSpec>,
    rowdict: &Value,
    items: &mut Vec<Value>,
    vm: &mut VM<'h>,
) -> RunResult<()> {
    let current = dict_writer_part(obj, vm, |writer| {
        spec.as_ref()
            .is_some_and(|spec| spec.is_current(&writer.fieldnames, &writer.restval, &writer.extrasaction, vm))
    });
    if !current {
        if let Some(stale) = spec.take() {
            stale.drop_with(vm);
        }
        *spec = Some(RowSpec::read(obj, rowdict, vm)?);
    }
    let Some(spec) = spec else { unreachable!("filled above") };
    let raise_on_extra = spec.known.is_some();
    let Some(dict) = row_dict(rowdict, vm) else {
        return Err(dict_method_missing(rowdict, raise_on_extra, vm));
    };
    let dict_len = dict.get(vm.heap).len();
    let defer_extra_check = spec.all_primitive_keys && spec.known_len == spec.names.len();
    if !defer_extra_check && let Some(known) = &spec.known {
        check_extra_keys(&dict, known, vm)?;
    }
    // One list per row when called from `writerow`; reused capacity in `writerows`.
    vm.heap.tracker().check_allocation(spec.names.len() * VALUE_SIZE)?;
    items.reserve(spec.names.len());
    let mut found = 0usize;
    for name in &spec.names {
        let value = match dict.dict_get(name, vm)? {
            Some(value) => {
                found += 1;
                value
            }
            None => spec.restval.clone_with_heap(vm.heap),
        };
        items.push(value);
    }
    // When `fieldnames` are unique primitive keys, `found == dict_len` proves every key in
    // `rowdict` is in `fieldnames` without allocating a key snapshot or re-hashing into `known`.
    if defer_extra_check
        && found != dict_len
        && let Some(known) = &spec.known
    {
        check_extra_keys(&dict, known, vm)?;
    }
    Ok(())
}

/// The row as a dict, or `None` when it is anything else (see [`dict_method_missing`]).
fn row_dict<'h>(rowdict: &Value, vm: &VM<'h>) -> Option<HeapObjectRead<'h, Dict>> {
    rowdict.read_as::<Dict>(vm.heap)
}

/// The `AttributeError` CPython raises for a row that is not a mapping: `.keys()` is
/// what the `raise` check touches first, `.get()` otherwise.
fn dict_method_missing(rowdict: &Value, raise_on_extra: bool, vm: &VM<'_>) -> RunError {
    let method = if raise_on_extra { "keys" } else { "get" };
    ExcType::attribute_error(rowdict.py_type_name(vm), method)
}

/// `rowdict.keys() - self.fieldnames`: the `ValueError` for keys outside `known`, the set
/// [`known_names`] built.
fn check_extra_keys<'h>(dict: &HeapRead<'h, Dict>, known: &Value, vm: &mut VM<'h>) -> RunResult<()> {
    let Some(known) = known.read_as::<Set>(vm.heap) else {
        unreachable!("known_names allocates a set")
    };
    let keys = dict_keys(dict, vm)?;
    defer_drop!(keys, vm);
    let tracker = vm.heap.tracker();
    let mut wrong = StringBuilder::new(tracker);
    for (i, key) in keys.iter().enumerate() {
        tracker.check_memory_time_every(i)?;
        if !known.contains(key, vm)? {
            let repr = key.py_repr(vm)?;
            defer_drop!(repr, vm);
            if wrong.is_empty() {
                wrong.push_str("dict contains fields not in fieldnames: ")?;
            } else {
                wrong.push_str(", ")?;
            }
            wrong.push_str(repr.as_str(vm).expect("py_repr returns str"))?;
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        // The worker copies the message into its error event, then encodes it into a frame.
        tracker.check_allocation(wrong.len())?;
        Err(SimpleException::new(ExcType::ValueError, Some(wrong.finish_raw()?)).into())
    }
}

/// Owned clones of a dict's keys, in insertion order: a bulk copy, preflighted as one.
fn dict_keys<'h>(dict: &HeapRead<'h, Dict>, vm: &VM<'h>) -> RunResult<Vec<Value>> {
    let dict = dict.get(vm.heap);
    vm.heap
        .tracker()
        .check_allocation(dict.len().saturating_mul(VALUE_SIZE))?;
    Ok(dict.iter().map(|(key, _)| key.clone_with_heap(vm.heap)).collect())
}

/// Formats `items` and writes them through the wrapped `_csv.writer`.
fn write_items<'h>(obj: &HeapRead<'h, CsvObject>, items: &[Value], vm: &mut VM<'h>) -> RunResult<CallResult> {
    let writer = dict_writer_part(obj, vm, |writer| writer.writer.clone_with_heap(vm.heap));
    defer_drop!(writer, vm);
    with_writer(writer, vm, |writer_obj, vm| {
        super::writer::write_fields(writer_obj, items, vm)
    })
}

/// Runs `call` on the wrapped `_csv.writer`, an internal error if `writer` is not one (the
/// constructor always stores one).
fn with_writer<'h, T>(
    writer: &Value,
    vm: &mut VM<'h>,
    call: impl FnOnce(&HeapRead<'h, CsvObject>, &mut VM<'h>) -> RunResult<T>,
) -> RunResult<T> {
    let Some(mut writer_obj) = writer.read_as::<CsvObject>(vm.heap) else {
        return Err(RunError::internal("DictWriter: writer is not a _csv.writer"));
    };
    call(&mut writer_obj, vm)
}

/// Whether the wrapped `_csv.writer` targets a file, with its target, bound `write` and
/// dialect; `None` if `writer` is not one.
fn writer_parts(writer: &Value, vm: &VM<'_>) -> Option<(bool, Value, Value, Arc<Dialect>)> {
    let CsvObject::Writer(writer) = writer.get_as::<CsvObject>(vm.heap)? else {
        return None;
    };
    let (target, write) = writer.target_and_write(vm.heap);
    Some((writer.targets_file(vm), target, write, Arc::clone(&writer.dialect)))
}

/// Reads one field of the `DictWriter` under a short borrow.
fn dict_writer_part<'h, T>(obj: &HeapRead<'h, CsvObject>, vm: &VM<'h>, part: impl FnOnce(&DictWriter) -> T) -> T {
    let CsvObject::DictWriter(writer) = obj.get(vm.heap) else {
        unreachable!("dispatched on CsvObject::DictWriter")
    };
    part(writer)
}

/// The next record's fields and updated `line_num` from the wrapped `_csv.reader`,
/// taken directly without allocating an intermediate list.
fn next_row(reader: &Value, vm: &mut VM<'_>) -> RunResult<Option<(Vec<Value>, u64)>> {
    let Some(reader_obj) = reader.read_as::<CsvObject>(vm.heap) else {
        return Err(RunError::internal("DictReader: reader is not a _csv.reader"));
    };
    super::reader::next_fields(&reader_obj, vm)
}

/// `fieldnames` as owned values: a `list` (what a header read produces) is copied directly,
/// preflighted as a bulk copy; any other iterable is iterated as `zip` or `list()` would.
fn fieldnames_items(fieldnames: &Value, vm: &mut VM<'_>) -> RunResult<Vec<Value>> {
    if let Some(list) = fieldnames.get_as::<List>(vm.heap) {
        return list.items().to_vec(vm.heap);
    }
    collect_iterable(fieldnames, vm)
}

/// The wrapped reader's `line_num`.
fn reader_line_num(reader: &Value, vm: &VM<'_>) -> u64 {
    match reader.get_as::<CsvObject>(vm.heap) {
        Some(CsvObject::Reader(reader)) => reader.line_num,
        _ => 0,
    }
}
