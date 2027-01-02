//! JSON serialization support for `json.dumps()` and `json.dump()`.
//!
//! This module owns encoder keyword parsing, CPython-compatible string/float
//! formatting, and recursive serialization of Monty values. `dump` encodes
//! the whole document first and hands it to the file object in one write
//! (see [`FileTarget`]).

use std::{borrow::Cow, fmt::Write, mem::ManuallyDrop, str};

use smallvec::SmallVec;

use super::fp::FileTarget;
use crate::{
    args::{ArgValues, FromArgs},
    bytecode::{CallResult, ContainsVM, VM},
    defer_drop, defer_drop_mut,
    exception_private::{ExcType, ExcTypeExt, RunError, RunResult},
    fstring::FormatFloat,
    heap::{ContainsHeap, DropGuard, DropWithContext, Heap, HeapData, HeapId, HeapRead, HeapReader},
    py_value::PyValue,
    sorting::{apply_permutation, sort_indices},
    string_builder::StringBuilder,
    types::{Dict, LongInt, PyTrait, TypeRef, hash_table::TableScan, long_int::PyInt, sequence::SequenceItems},
    value::Value,
};

/// Serializer configuration derived from `json.dumps()` keyword arguments.
///
/// The struct stores only the subset of encoder configuration that this module
/// actually uses while serializing. Unsupported or not-yet-implemented kwargs
/// still raise during parsing so call sites do not silently lose behavior.
struct JsonDumpsConfig {
    indent: Option<String>,
    item_separator: Cow<'static, str>,
    key_separator: Cow<'static, str>,
    flags: u8,
    deferred_flags: bool,
}

impl Default for JsonDumpsConfig {
    /// Returns the CPython default `json.dumps()` configuration.
    ///
    /// Compact output uses `", "` between items and `": "` between keys and
    /// values, ASCII escaping is enabled, NaN and infinity are emitted as
    /// `NaN`/`Infinity`, and invalid dict keys raise immediately.
    fn default() -> Self {
        Self {
            indent: None,
            item_separator: Cow::Borrowed(", "),
            key_separator: Cow::Borrowed(": "),
            flags: Self::ENSURE_ASCII | Self::ALLOW_NAN,
            deferred_flags: false,
        }
    }
}

impl JsonDumpsConfig {
    /// Bit flag storing the `sort_keys` option.
    const SORT_KEYS: u8 = 1 << 0;
    /// Bit flag storing the `ensure_ascii` option.
    const ENSURE_ASCII: u8 = 1 << 1;
    /// Bit flag storing the `allow_nan` option.
    const ALLOW_NAN: u8 = 1 << 2;
    /// Bit flag storing the `skipkeys` option.
    const SKIPKEYS: u8 = 1 << 3;

    /// Returns whether `sort_keys=True` is enabled.
    fn sort_keys(&self) -> bool {
        self.flags & Self::SORT_KEYS != 0
    }

    /// Returns whether non-ASCII characters must be escaped.
    fn ensure_ascii(&self) -> bool {
        self.flags & Self::ENSURE_ASCII != 0
    }

    /// Returns whether NaN and infinity may be emitted as JSON tokens.
    fn allow_nan(&self) -> bool {
        self.flags & Self::ALLOW_NAN != 0
    }

    /// Returns whether unsupported dict keys should be skipped.
    fn skipkeys(&self) -> bool {
        self.flags & Self::SKIPKEYS != 0
    }

    /// Builds the encoder config from the bound keyword arguments.
    ///
    /// The `FromArgs` structs already bound the arguments and rejected unknown
    /// keywords. This translates the raw values into encoder options, raising in
    /// CPython's order, starting with the default-encoder predicate.
    /// `dump()` defers the remaining flags to the encoder's use sites.
    fn from_kwargs(kwargs: &EncoderKwargs, obj: &Value, dump: bool, vm: &mut VM<'_>) -> RunResult<Self> {
        let mut config = Self::default();
        if !kwargs.skipkeys.py_bool_sync(vm)?
            && kwargs.ensure_ascii.py_bool_sync(vm)?
            && kwargs.allow_nan.py_bool_sync(vm)?
            && matches!(kwargs.indent, Value::None)
            && matches!(kwargs.separators, Value::None)
            && matches!(kwargs.default_fn, Value::None)
            && !kwargs.sort_keys.py_bool_sync(vm)?
        {
            return Ok(config);
        }

        let checks = EncoderChecks::for_call(obj, dump, vm);
        let separators_were_set = check_separators_shape(&kwargs.separators, vm)?;
        config.flags = apply_bool_flag(config.flags, Self::ENSURE_ASCII, &kwargs.ensure_ascii, vm)?;
        if checks != EncoderChecks::Unpack {
            config.indent = parse_indent_value(&kwargs.indent, vm)?;
        }
        // `separators=None` means the indent-aware defaults below.
        if checks == EncoderChecks::All
            && let Some((item, key)) = parse_separators_value(&kwargs.separators, vm)?
        {
            config.item_separator = Cow::Owned(item);
            config.key_separator = Cow::Owned(key);
        }

        if dump {
            config.deferred_flags = true;
        } else if checks == EncoderChecks::All {
            config.flags = apply_bool_flag(config.flags, Self::SORT_KEYS, &kwargs.sort_keys, vm)?;
            config.flags = apply_bool_flag(config.flags, Self::SKIPKEYS, &kwargs.skipkeys, vm)?;
            config.flags = apply_bool_flag(config.flags, Self::ALLOW_NAN, &kwargs.allow_nan, vm)?;
        }

        if config.indent.is_some() && !separators_were_set {
            config.item_separator = Cow::Borrowed(",");
            config.key_separator = Cow::Borrowed(": ");
        }

        Ok(config)
    }
}

/// How far a call gets through CPython's encoder setup before encoding, which
/// decides the keyword errors it can raise.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EncoderChecks {
    /// `json.dumps` of a `str` returns before building an encoder.
    Unpack,
    /// `json.dump` of a `str`: the pure-Python encoder builds `' ' * indent`
    /// but never uses the separators.
    Indent,
    /// Every other call: the separators must be `str`.
    All,
}

impl EncoderChecks {
    /// The checks `json.dumps` (`dump = false`) or `json.dump` makes for `obj`.
    fn for_call(obj: &Value, dump: bool, vm: &VM<'_>) -> Self {
        match (obj.is_str(vm.heap), dump) {
            (false, _) => Self::All,
            (true, false) => Self::Unpack,
            (true, true) => Self::Indent,
        }
    }
}

/// The encoder keyword arguments as bound by [`JsonDumpsArgs`] / [`JsonDumpArgs`],
/// before [`JsonDumpsConfig::from_kwargs`] coerces them. Callers hold it under
/// `defer_drop!` so a coercion error part-way through releases every field.
struct EncoderKwargs {
    indent: Value,
    sort_keys: Value,
    ensure_ascii: Value,
    allow_nan: Value,
    separators: Value,
    skipkeys: Value,
    /// The `default` callable, or `None`; it is called, never validated, as in CPython.
    default_fn: Value,
}

impl<C: ContainsHeap> DropWithContext<C> for EncoderKwargs {
    fn drop_with(self, ctx: &mut C) {
        self.indent.drop_with(ctx);
        self.sort_keys.drop_with(ctx);
        self.ensure_ascii.drop_with(ctx);
        self.allow_nan.drop_with(ctx);
        self.separators.drop_with(ctx);
        self.skipkeys.drop_with(ctx);
        self.default_fn.drop_with(ctx);
    }
}

/// Implements `json.dumps(obj, **kwargs)`.
///
/// Only the first argument may be positional. Supported keyword arguments mirror
/// the high-value subset of CPython's encoder configuration: `indent`,
/// `sort_keys`, `ensure_ascii`, `allow_nan`, `separators`, `skipkeys` and `default`.
///
/// CPython kwargs `cls` and `check_circular` are intentionally unsupported and
/// will raise `TypeError` if passed.
pub(super) fn call_dumps(vm: &mut VM<'_>, args: ArgValues) -> RunResult<Value> {
    let JsonDumpsArgs {
        obj,
        indent,
        sort_keys,
        ensure_ascii,
        allow_nan,
        separators,
        skipkeys,
        default_fn,
    } = JsonDumpsArgs::from_args(args, vm)?;
    // `obj` outlives kwarg processing: an early error below must not leak it.
    defer_drop!(obj, vm);
    let kwargs = EncoderKwargs {
        indent,
        sort_keys,
        ensure_ascii,
        allow_nan,
        separators,
        skipkeys,
        default_fn,
    };
    defer_drop!(kwargs, vm);
    let config = JsonDumpsConfig::from_kwargs(kwargs, obj, false, vm)?;
    // Fast-path trivial top-level values when no `default` callback can run.
    if matches!(kwargs.default_fn, Value::None) {
        match obj {
            Value::None => return Ok(Value::from_str("null", vm.heap)),
            Value::Bool(true) => return Ok(Value::from_str("true", vm.heap)),
            Value::Bool(false) => return Ok(Value::from_str("false", vm.heap)),
            Value::Int(i) => {
                let mut buf = itoa::Buffer::new();
                return Ok(Value::from_str(buf.format(*i), vm.heap));
            }
            Value::Ref(heap_id) => {
                let empty_literal = match vm.heap.get(*heap_id) {
                    HeapData::Dict(d) if d.is_empty() => Some("{}"),
                    HeapData::List(l) if l.items().len() == 0 => Some("[]"),
                    HeapData::Tuple(t) if t.as_slice().is_empty() => Some("[]"),
                    HeapData::NamedTuple(t) if t.items().is_empty() => Some("[]"),
                    _ => None,
                };
                if let Some(literal) = empty_literal {
                    return Ok(Value::from_str(literal, vm.heap));
                }
            }
            _ => {}
        }
    }
    let output = encode(obj, &config, kwargs, vm)?;
    Ok(Value::from_str(output, vm.heap))
}

/// Implements `json.dump(obj, fp, **kwargs)` with the same keyword subset as
/// [`call_dumps`]: the document is encoded in full, then written to `fp` as
/// one `write()` call, and the function evaluates to `None`.
///
/// An `open()` handle takes the one-shot host write (the call suspends like
/// `fp.write` would); any other object has its `write` attribute called
/// synchronously. CPython streams chunks instead, so it reaches `fp.write`
/// before a bad element deep in a container raises, but after a scalar that
/// cannot be encoded; the file object is checked first or last to match.
pub(super) fn call_dump(vm: &mut VM<'_>, args: ArgValues) -> RunResult<CallResult> {
    let JsonDumpArgs {
        obj,
        fp,
        indent,
        sort_keys,
        ensure_ascii,
        allow_nan,
        separators,
        skipkeys,
        default_fn,
    } = JsonDumpArgs::from_args(args, vm)?;
    defer_drop!(obj, vm);
    defer_drop!(fp, vm);
    let kwargs = EncoderKwargs {
        indent,
        sort_keys,
        ensure_ascii,
        allow_nan,
        separators,
        skipkeys,
        default_fn,
    };
    defer_drop!(kwargs, vm);
    let config = JsonDumpsConfig::from_kwargs(kwargs, obj, true, vm)?;

    let early_target = if is_container(obj, vm) {
        Some(FileTarget::writer(fp, vm)?)
    } else {
        None
    };
    // Released if encoding fails, otherwise taken back to write to.
    let mut early_target = DropGuard::new(early_target, vm);
    let output = encode(obj, &config, kwargs, early_target.ctx())?;
    let (early_target, vm) = early_target.into_parts();
    let target = match early_target {
        Some(target) => target,
        None => FileTarget::writer(fp, vm)?,
    };
    target.write(output, vm)
}

/// Returns a small initial output capacity for a non-empty container, avoiding
/// early `0 -> 8 -> 16 -> 32 -> 64` reallocations without over-allocating for
/// tiny inputs.
fn initial_container_capacity(obj: &Value, vm: &VM<'_>) -> usize {
    match obj {
        Value::Ref(heap_id) => match vm.heap.get(*heap_id) {
            HeapData::Dict(d) => {
                let len = d.len();
                if len == 0 {
                    0
                } else if len >= 4 {
                    128
                } else {
                    64
                }
            }
            HeapData::List(l) => {
                let len = l.items().len();
                if len == 0 {
                    0
                } else if len >= 32 {
                    256
                } else {
                    64
                }
            }
            HeapData::Tuple(t) => {
                let len = t.as_slice().len();
                if len == 0 {
                    0
                } else if len >= 4 {
                    128
                } else {
                    64
                }
            }
            HeapData::NamedTuple(t) => {
                if t.items().is_empty() {
                    0
                } else {
                    64
                }
            }
            _ => 0,
        },
        _ => 0,
    }
}

/// Zero-copy JSON encoder used when no guest Python code can execute during
/// serialization (`!deferred_flags && !sort_keys && default_fn.is_none()`).
///
/// Because the heap cannot mutate while encoding, containers are walked in place
/// using index/`TableScan` cursors without allocating entry vectors or bumping
/// element refcounts, while preserving exact `VM::recursion_depth` accounting.
struct BorrowedEncoder<'a, 'h> {
    out: StringBuilder<'h>,
    config: &'a JsonDumpsConfig,
    active_containers: SmallVec<[HeapId; 16]>,
}

impl<'h> BorrowedEncoder<'_, 'h> {
    fn serialize_value(&mut self, value: &Value, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        match value {
            Value::None => Ok(self.out.push_str("null")?),
            Value::Bool(true) => Ok(self.out.push_str("true")?),
            Value::Bool(false) => Ok(self.out.push_str("false")?),
            Value::Int(i) => {
                let mut buf = itoa::Buffer::new();
                Ok(self.out.push_str(buf.format(*i))?)
            }
            Value::Float(v) => self.serialize_float(*v),
            Value::InternString(id) => self.write_json_string_with_suffix(vm.interns.get_str(*id), ""),
            Value::InlineString(s) => self.write_json_string_with_suffix(s.as_str(), ""),
            Value::Ref(heap_id) => self.serialize_heap_id(*heap_id, depth, vm),
            Value::InternLongInt(id) => PyInt::Interned(*id).write_decimal(&mut self.out, vm),
            _ => Err(not_serializable(value, vm)),
        }
    }

    fn serialize_float(&mut self, value: f64) -> RunResult<()> {
        let (token, name) = if value.is_nan() {
            ("NaN", "nan")
        } else if value == f64::INFINITY {
            ("Infinity", "inf")
        } else if value == f64::NEG_INFINITY {
            ("-Infinity", "-inf")
        } else {
            return self.out.push_fmt(format_args!("{}", FormatFloat(value)));
        };
        if self.config.allow_nan() {
            Ok(self.out.push_str(token)?)
        } else {
            Err(ExcType::json_nan_error(name))
        }
    }

    #[inline]
    fn enter_container(&mut self, heap_id: HeapId) -> RunResult<()> {
        if self.active_containers.contains(&heap_id) {
            return Err(ExcType::json_circular_reference_error());
        }
        self.active_containers.push(heap_id);
        Ok(())
    }

    #[inline]
    fn leave_container(&mut self) {
        self.active_containers
            .pop()
            .expect("entered container missing from JSON serialization stack");
    }

    fn serialize_heap_id(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        match vm.heap.get(id) {
            HeapData::Str(s) => self.write_json_string_with_suffix(s.as_str(), ""),
            HeapData::LongInt(li) => write_long_int(li, &mut self.out),
            HeapData::List(_) => self.serialize_list_id(id, depth, vm),
            HeapData::Tuple(_) => self.serialize_tuple_id(id, depth, vm),
            HeapData::NamedTuple(_) => self.serialize_named_tuple_id(id, depth, vm),
            HeapData::Dict(_) => self.serialize_dict_id(id, depth, vm),
            _ => {
                // Borrowed view of `id`: `ManuallyDrop` suppresses `Value::drop`'s
                // ownership check because this handle does not own a refcount.
                let val = ManuallyDrop::new(Value::Ref(id));
                Err(not_serializable(&val, vm))
            }
        }
    }

    fn serialize_list_id(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        self.enter_container(id)?;
        let result = self.serialize_list_body(id, depth, vm);
        self.leave_container();
        result
    }

    fn serialize_list_body(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let len = match vm.heap.get(id) {
            HeapData::List(list) => list.items().len(),
            _ => unreachable!(),
        };
        if len == 0 {
            return Ok(self.out.push_str("[]")?);
        }
        vm.incr_recursion()?;
        let result = self.serialize_list_items(id, len, depth, vm);
        vm.decr_recursion();
        result
    }

    fn serialize_list_items(&mut self, id: HeapId, len: usize, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let indent = self.config.indent.as_deref();
        let item_sep = self.config.item_separator.as_ref();
        let next_depth = depth + 1;
        self.out.push('[')?;
        let mut index = 0;
        if let Some(indent) = indent {
            while index < len {
                let child_id = {
                    vm.heap.tracker().check_time_every(index)?;
                    let HeapData::List(list) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let items = list.items();
                    let mut pending = None;
                    while index < len {
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        self.write_indent(indent, next_depth)?;
                        let res = items.map_item(index, |item| self.serialize_primitive_or_container(item, vm))?;
                        index += 1;
                        if let Some(cid) = res {
                            pending = Some(cid);
                            break;
                        }
                    }
                    pending
                };
                if let Some(child_id) = child_id {
                    self.serialize_heap_id(child_id, next_depth, vm)?;
                }
            }
            self.write_indent(indent, depth)?;
        } else {
            while index < len {
                let child_id = {
                    vm.heap.tracker().check_time_every(index)?;
                    let HeapData::List(list) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let items = list.items();
                    let mut pending = None;
                    while index < len {
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        let res = items.map_item(index, |item| self.serialize_primitive_or_container(item, vm))?;
                        index += 1;
                        if let Some(cid) = res {
                            pending = Some(cid);
                            break;
                        }
                    }
                    pending
                };
                if let Some(child_id) = child_id {
                    self.serialize_heap_id(child_id, next_depth, vm)?;
                }
            }
        }
        Ok(self.out.push(']')?)
    }

    fn serialize_tuple_id(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        self.enter_container(id)?;
        let result = self.serialize_tuple_body(id, depth, vm);
        self.leave_container();
        result
    }

    fn serialize_tuple_body(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let len = match vm.heap.get(id) {
            HeapData::Tuple(tuple) => tuple.as_slice().len(),
            _ => unreachable!(),
        };
        if len == 0 {
            return Ok(self.out.push_str("[]")?);
        }
        vm.incr_recursion()?;
        let result = self.serialize_tuple_items(id, len, depth, vm);
        vm.decr_recursion();
        result
    }

    fn serialize_tuple_items(&mut self, id: HeapId, len: usize, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let indent = self.config.indent.as_deref();
        let item_sep = self.config.item_separator.as_ref();
        let next_depth = depth + 1;
        self.out.push('[')?;
        let mut index = 0;
        if let Some(indent) = indent {
            while index < len {
                let child_id = {
                    vm.heap.tracker().check_time_every(index)?;
                    let HeapData::Tuple(tuple) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let items = tuple.as_slice();
                    let mut pending = None;
                    while index < len {
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        self.write_indent(indent, next_depth)?;
                        let res = self.serialize_primitive_or_container(&items[index], vm)?;
                        index += 1;
                        if let Some(cid) = res {
                            pending = Some(cid);
                            break;
                        }
                    }
                    pending
                };
                if let Some(child_id) = child_id {
                    self.serialize_heap_id(child_id, next_depth, vm)?;
                }
            }
            self.write_indent(indent, depth)?;
        } else {
            while index < len {
                let child_id = {
                    vm.heap.tracker().check_time_every(index)?;
                    let HeapData::Tuple(tuple) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let items = tuple.as_slice();
                    let mut pending = None;
                    while index < len {
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        let res = self.serialize_primitive_or_container(&items[index], vm)?;
                        index += 1;
                        if let Some(cid) = res {
                            pending = Some(cid);
                            break;
                        }
                    }
                    pending
                };
                if let Some(child_id) = child_id {
                    self.serialize_heap_id(child_id, next_depth, vm)?;
                }
            }
        }
        Ok(self.out.push(']')?)
    }

    fn serialize_named_tuple_id(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        self.enter_container(id)?;
        let result = self.serialize_named_tuple_body(id, depth, vm);
        self.leave_container();
        result
    }

    fn serialize_named_tuple_body(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let len = match vm.heap.get(id) {
            HeapData::NamedTuple(tuple) => tuple.items().len(),
            _ => unreachable!(),
        };
        if len == 0 {
            return Ok(self.out.push_str("[]")?);
        }
        vm.incr_recursion()?;
        let result = self.serialize_named_tuple_items(id, len, depth, vm);
        vm.decr_recursion();
        result
    }

    fn serialize_named_tuple_items(&mut self, id: HeapId, len: usize, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let indent = self.config.indent.as_deref();
        let item_sep = self.config.item_separator.as_ref();
        let next_depth = depth + 1;
        self.out.push('[')?;
        let mut index = 0;
        if let Some(indent) = indent {
            while index < len {
                let child_id = {
                    vm.heap.tracker().check_time_every(index)?;
                    let HeapData::NamedTuple(tuple) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let items = tuple.items();
                    let mut pending = None;
                    while index < len {
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        self.write_indent(indent, next_depth)?;
                        let res = self.serialize_primitive_or_container(&items[index], vm)?;
                        index += 1;
                        if let Some(cid) = res {
                            pending = Some(cid);
                            break;
                        }
                    }
                    pending
                };
                if let Some(child_id) = child_id {
                    self.serialize_heap_id(child_id, next_depth, vm)?;
                }
            }
            self.write_indent(indent, depth)?;
        } else {
            while index < len {
                let child_id = {
                    vm.heap.tracker().check_time_every(index)?;
                    let HeapData::NamedTuple(tuple) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let items = tuple.items();
                    let mut pending = None;
                    while index < len {
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        let res = self.serialize_primitive_or_container(&items[index], vm)?;
                        index += 1;
                        if let Some(cid) = res {
                            pending = Some(cid);
                            break;
                        }
                    }
                    pending
                };
                if let Some(child_id) = child_id {
                    self.serialize_heap_id(child_id, next_depth, vm)?;
                }
            }
        }
        Ok(self.out.push(']')?)
    }

    fn serialize_dict_id(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        self.enter_container(id)?;
        let result = self.serialize_dict_body(id, depth, vm);
        self.leave_container();
        result
    }

    fn serialize_dict_body(&mut self, id: HeapId, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let skipkeys = self.config.skipkeys();
        let is_empty = match vm.heap.get(id) {
            HeapData::Dict(dict) => dict.is_empty(),
            _ => unreachable!(),
        };
        if is_empty {
            return Ok(self.out.push_str("{}")?);
        }
        vm.incr_recursion()?;
        let result = self.serialize_dict_scan(id, skipkeys, depth, vm);
        vm.decr_recursion();
        result
    }

    fn serialize_dict_scan(&mut self, id: HeapId, skipkeys: bool, depth: usize, vm: &mut VM<'h>) -> RunResult<()> {
        let indent = self.config.indent.as_deref();
        let item_sep = self.config.item_separator.as_ref();
        let key_sep = self.config.key_separator.as_ref();
        let next_depth = depth + 1;
        let mut scan = TableScan::default();
        let mut index = 0usize;
        self.out.push('{')?;
        if let Some(indent) = indent {
            loop {
                let step: Option<RunResult<Option<HeapId>>> = {
                    let HeapData::Dict(dict) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let mut pending = None;
                    while let Some((key, value)) = dict.scan_next(&mut scan) {
                        vm.heap.tracker().check_time_every(index)?;
                        if skipkeys && !is_json_key_allowed(key, vm) {
                            continue;
                        }
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        self.write_indent(indent, next_depth)?;
                        self.write_json_key_with_suffix(key, key_sep, vm)?;
                        index += 1;
                        if let Some(child_id) = self.serialize_primitive_or_container(value, vm)? {
                            pending = Some(child_id);
                            break;
                        }
                    }
                    if pending.is_some() { Some(Ok(pending)) } else { None }
                };
                let Some(Ok(Some(child_id))) = step else {
                    if let Some(Err(err)) = step {
                        return Err(err);
                    }
                    break;
                };
                self.serialize_heap_id(child_id, next_depth, vm)?;
            }
            if index != 0 {
                self.write_indent(indent, depth)?;
            }
        } else {
            loop {
                let step: Option<RunResult<Option<HeapId>>> = {
                    let HeapData::Dict(dict) = vm.heap.get(id) else {
                        unreachable!()
                    };
                    let mut pending = None;
                    while let Some((key, value)) = dict.scan_next(&mut scan) {
                        vm.heap.tracker().check_time_every(index)?;
                        if skipkeys && !is_json_key_allowed(key, vm) {
                            continue;
                        }
                        if index != 0 {
                            self.out.push_str(item_sep)?;
                        }
                        self.write_json_key_with_suffix(key, key_sep, vm)?;
                        index += 1;
                        if let Some(child_id) = self.serialize_primitive_or_container(value, vm)? {
                            pending = Some(child_id);
                            break;
                        }
                    }
                    if pending.is_some() { Some(Ok(pending)) } else { None }
                };
                let Some(Ok(Some(child_id))) = step else {
                    if let Some(Err(err)) = step {
                        return Err(err);
                    }
                    break;
                };
                self.serialize_heap_id(child_id, next_depth, vm)?;
            }
        }
        Ok(self.out.push('}')?)
    }

    /// Serializes any JSON-native primitive directly while `vm` is borrowed,
    /// returning `Some(child_id)` when `value` is a heap container or
    /// unserializable object that must be handled after the borrow ends.
    #[inline]
    fn serialize_primitive_or_container(&mut self, value: &Value, vm: &VM<'h>) -> RunResult<Option<HeapId>> {
        match value {
            Value::None => {
                self.out.push_str("null")?;
                Ok(None)
            }
            Value::Bool(true) => {
                self.out.push_str("true")?;
                Ok(None)
            }
            Value::Bool(false) => {
                self.out.push_str("false")?;
                Ok(None)
            }
            Value::Int(i) => {
                let mut buf = itoa::Buffer::new();
                self.out.push_str(buf.format(*i))?;
                Ok(None)
            }
            Value::Float(v) => {
                self.serialize_float(*v)?;
                Ok(None)
            }
            Value::InternString(id) => {
                self.write_json_string_with_suffix(vm.interns.get_str(*id), "")?;
                Ok(None)
            }
            Value::InlineString(s) => {
                self.write_json_string_with_suffix(s.as_str(), "")?;
                Ok(None)
            }
            Value::InternLongInt(id) => {
                PyInt::Interned(*id).write_decimal(&mut self.out, vm)?;
                Ok(None)
            }
            Value::Ref(heap_id) => match vm.heap.get(*heap_id) {
                HeapData::Str(s) => {
                    self.write_json_string_with_suffix(s.as_str(), "")?;
                    Ok(None)
                }
                HeapData::LongInt(li) => {
                    write_long_int(li, &mut self.out)?;
                    Ok(None)
                }
                _ => Ok(Some(*heap_id)),
            },
            _ => Err(not_serializable(value, vm)),
        }
    }

    fn write_indent(&mut self, indent: &str, depth: usize) -> RunResult<()> {
        self.out.push('\n')?;
        for _ in 0..depth {
            self.out.push_str(indent)?;
        }
        Ok(())
    }

    fn write_json_key_with_suffix(&mut self, key: &Value, suffix: &str, vm: &VM<'h>) -> RunResult<()> {
        match key {
            Value::InternString(id) => {
                return self.write_json_string_with_suffix(vm.interns.get_str(*id), suffix);
            }
            Value::InlineString(s) => {
                return self.write_json_string_with_suffix(s.as_str(), suffix);
            }
            Value::Ref(heap_id) => {
                if let HeapData::Str(s) = vm.heap.get(*heap_id) {
                    return self.write_json_string_with_suffix(s.as_str(), suffix);
                }
            }
            _ => {}
        }

        match key.py_value(vm) {
            PyValue::Str(value) => self.write_json_string_with_suffix(value.as_str(vm), suffix),
            PyValue::None => Ok(self.out.push_str_parts(["\"null\"", suffix])?),
            PyValue::Bool(true) => Ok(self.out.push_str_parts(["\"true\"", suffix])?),
            PyValue::Bool(false) => Ok(self.out.push_str_parts(["\"false\"", suffix])?),
            PyValue::Int(integer) => {
                self.out.push('"')?;
                integer.write_decimal(&mut self.out, vm)?;
                Ok(self.out.push_str_parts(["\"", suffix])?)
            }
            PyValue::Float(value) => {
                self.out.push('"')?;
                self.serialize_float(value)?;
                Ok(self.out.push_str_parts(["\"", suffix])?)
            }
            _ => Err(ExcType::json_invalid_key_error(&key.py_type_name(vm))),
        }
    }

    #[inline]
    fn write_json_string_with_suffix(&mut self, value: &str, suffix: &str) -> RunResult<()> {
        if self.config.ensure_ascii() {
            write_json_string_with_suffix::<true>(value, &mut self.out, suffix)
        } else {
            write_json_string_with_suffix::<false>(value, &mut self.out, suffix)
        }
    }
}

/// Writes a heap [`LongInt`](crate::types::LongInt) in decimal after checking `int_max_str_digits`.
#[inline]
fn write_long_int(li: &LongInt, out: &mut StringBuilder<'_>) -> RunResult<()> {
    li.check_str_digits_limit()?;
    Ok(write!(out, "{}", li.inner())?)
}

/// Serializes `obj` to JSON text under `config`, calling `default` (when not
/// `None`) for values no JSON type covers.
fn encode(obj: &Value, config: &JsonDumpsConfig, kwargs: &EncoderKwargs, vm: &mut VM<'_>) -> RunResult<String> {
    let can_borrow = !config.deferred_flags && !config.sort_keys() && matches!(kwargs.default_fn, Value::None);
    let initial_cap = initial_container_capacity(obj, vm);
    let out = if initial_cap > 0 {
        StringBuilder::with_capacity(initial_cap, vm.heap.tracker())?
    } else {
        StringBuilder::new(vm.heap.tracker())
    };

    if can_borrow {
        let mut encoder = BorrowedEncoder {
            out,
            config,
            active_containers: SmallVec::new(),
        };
        let result = encoder.serialize_value(obj, 0, vm);
        let output = encoder.out.finish_raw()?;
        result?;
        return Ok(output);
    }

    let mut encoder = Encoder {
        out,
        config,
        kwargs,
        active_containers: SmallVec::new(),
        vm,
    };
    let result = encoder.serialize_value(obj, 0);
    let output = encoder.out.finish_raw()?;
    result?;
    Ok(output)
    // drop-lint: ignore drop std::result::Result<(), exception_private::RunError> -- TODO: triage
}

/// Whether CPython's encoder would yield a chunk of `value` (its opening
/// bracket) before any of its elements could fail to encode.
fn is_container(value: &Value, vm: &VM<'_>) -> bool {
    match value {
        Value::Ref(heap_id) => matches!(
            vm.heap.get(*heap_id),
            HeapData::List(_) | HeapData::Tuple(_) | HeapData::NamedTuple(_) | HeapData::Dict(_)
        ),
        _ => false,
    }
}

/// Argument shape for `json.dumps(obj, *, indent=None, sort_keys=False,
/// ensure_ascii=True, allow_nan=True, separators=None, skipkeys=False, default=None)`.
///
/// Arity and missing-arg errors use the `dumps()` descriptor with `style =
/// def` wording (CPython's `json.dumps` is a pure-Python `def`), but the
/// unknown-kwarg error uses `JSONEncoder.__init__()` — CPython's `json.dumps`
/// forwards unknown kwargs straight to the encoder constructor, which is what
/// surfaces in the error. `kwarg_error_name` overrides the function name used
/// in the unexpected-keyword message without affecting other error paths.
/// Every field is a raw `Value` so the encoder can apply its own truth-test
/// (`py_bool_sync`) or shape coercion (`parse_indent_value` /
/// `parse_separators_value`) on the way through.
#[derive(FromArgs)]
#[from_args(name = "dumps", style = def, kwarg_error_name = "JSONEncoder.__init__")]
struct JsonDumpsArgs {
    obj: Value,
    #[from_args(kw_only, default = Value::None)]
    indent: Value,
    #[from_args(kw_only, default = Value::Bool(false))]
    sort_keys: Value,
    #[from_args(kw_only, default = Value::Bool(true))]
    ensure_ascii: Value,
    #[from_args(kw_only, default = Value::Bool(true))]
    allow_nan: Value,
    #[from_args(kw_only, default = Value::None)]
    separators: Value,
    #[from_args(kw_only, default = Value::Bool(false))]
    skipkeys: Value,
    #[from_args(kw_only, static_string = "Default", default = Value::None)]
    default_fn: Value,
}

/// Argument shape for `json.dump(obj, fp, *, …)`: [`JsonDumpsArgs`] with the
/// file object as second positional, under the `dump()` descriptor.
#[derive(FromArgs)]
#[from_args(name = "dump", style = def, kwarg_error_name = "JSONEncoder.__init__")]
struct JsonDumpArgs {
    obj: Value,
    fp: Value,
    #[from_args(kw_only, default = Value::None)]
    indent: Value,
    #[from_args(kw_only, default = Value::Bool(false))]
    sort_keys: Value,
    #[from_args(kw_only, default = Value::Bool(true))]
    ensure_ascii: Value,
    #[from_args(kw_only, default = Value::Bool(true))]
    allow_nan: Value,
    #[from_args(kw_only, default = Value::None)]
    separators: Value,
    #[from_args(kw_only, default = Value::Bool(false))]
    skipkeys: Value,
    #[from_args(kw_only, static_string = "Default", default = Value::None)]
    default_fn: Value,
}

/// Sets `bit` in `flags` when `value` is truthy, clearing it otherwise. Used by the json.dumps kwarg pipeline so each
/// boolean-style flag is handled with a single line.
fn apply_bool_flag(flags: u8, bit: u8, value: &Value, vm: &mut VM<'_>) -> RunResult<u8> {
    if value.py_bool_sync(vm)? {
        Ok(flags | bit)
    } else {
        Ok(flags & !bit)
    }
}

/// Parses the `indent=` value for `json.dumps()`.
///
/// `None` keeps compact mode, a string is repeated once per depth level, and
/// any other value becomes CPython's `' ' * indent`: integers give that many
/// spaces (none when zero or negative) and other types raise its `TypeError`.
fn parse_indent_value(value: &Value, vm: &mut VM<'_>) -> RunResult<Option<String>> {
    match value.py_value(vm) {
        PyValue::None => Ok(None),
        PyValue::Bool(value) => spaces_from_indent_count(i64::from(value), vm),
        PyValue::Int(integer) => {
            spaces_from_indent_count(integer.to_i64(vm).ok_or_else(ExcType::overflow_index_sized_int)?, vm)
        }
        PyValue::Str(value) => Ok(Some(value.as_str(vm).to_owned())),
        _ => Err(ExcType::type_error_sequence_repeat(value.py_type_name(vm))),
    }
}

/// Builds the `' ' * count` indent string.
fn spaces_from_indent_count(count: i64, vm: &VM<'_>) -> RunResult<Option<String>> {
    // CPython repeats a negative count to the empty string.
    let count = if count < 0 {
        0
    } else {
        usize::try_from(count).map_err(|_| ExcType::overflow_index_sized_int())?
    };
    let mut builder = StringBuilder::with_capacity(count, vm.heap.tracker())?;
    builder.push_repeated(' ', count)?;
    Ok(Some(builder.finish_raw()?))
}

/// Raises the unpacking errors `JSONEncoder.__init__` gives `separators`,
/// returning whether a pair was passed.
fn check_separators_shape(value: &Value, vm: &VM<'_>) -> RunResult<bool> {
    if matches!(value, Value::None) {
        return Ok(false);
    }
    let items = SequenceItems::from_value(value, vm.heap).ok_or_else(|| separators_not_iterable(value, vm))?;
    check_separators_length(items.len())?;
    Ok(true)
}

/// CPython's error unpacking a non-iterable `separators` value.
fn separators_not_iterable(value: &Value, vm: &VM<'_>) -> RunError {
    ExcType::type_error(format!("cannot unpack non-iterable {} object", value.py_type_name(vm)))
}

/// Converts the `separators=` pair for the encoder, after
/// [`check_separators_shape`] has accepted it; `None` keeps the defaults.
fn parse_separators_value(value: &Value, vm: &VM<'_>) -> RunResult<Option<(String, String)>> {
    let Some(items) = SequenceItems::from_value(value, vm.heap) else {
        return Ok(None);
    };
    Ok(Some((
        items.map_item(0, |item| json_separator_to_string(item, "item_separator", vm))?,
        items.map_item(1, |item| json_separator_to_string(item, "key_separator", vm))?,
    )))
}

/// Validates that the separators sequence has exactly two elements.
///
/// Raises `ValueError` with the same unpacking-style message as CPython when
/// the length does not match the expected two elements.
fn check_separators_length(len: usize) -> RunResult<()> {
    if len == 2 {
        Ok(())
    } else {
        Err(ExcType::unpack_size_error(2, len))
    }
}

/// Converts a Monty value to a string for use as a JSON separator.
///
/// CPython's C encoder validates separators as strings and refers to them by
/// their positional argument index in `make_encoder()`. The `role` parameter
/// selects the matching CPython argument number (6 for `item_separator`,
/// 5 for `key_separator`) so the error message matches CPython exactly.
fn json_separator_to_string(value: &Value, role: &str, vm: &VM<'_>) -> RunResult<String> {
    let arg_num = if role == "item_separator" { 6 } else { 5 };
    value.try_as_str(vm).map(str::to_owned).map_err(|_| {
        ExcType::type_error(format!(
            "make_encoder() argument {arg_num} must be str, not {}",
            value.py_type_name(vm)
        ))
        // drop-lint: ignore drop RunError -- TODO: triage
    })
}

/// Mutable serialization context shared across the recursive `serialize_*`
/// methods.
///
/// Groups the per-call state that every recursive level needs — the JSON output
/// buffer, the encoder configuration, the `default` callable, the cycle-detection
/// stack, and the VM (heap + interns) — so the recursive methods can be invoked
/// as `encoder.serialize_value(value, depth)` rather than threading six separate
/// parameters through every signature.
///
/// `depth` is intentionally **not** a field of this struct: every recursive
/// call needs to bump it by one for the descent and restore it on return,
/// which is exactly what a stack-passed parameter does for free.
struct Encoder<'a, 'h> {
    out: StringBuilder<'h>,
    config: &'a JsonDumpsConfig,
    kwargs: &'a EncoderKwargs,
    active_containers: SmallVec<[HeapId; 16]>,
    vm: &'a mut VM<'h>,
}

/// Lets the encoder participate in the `DropGuard` / [`defer_drop_mut!`]
/// pattern: passing the encoder as the "heap" argument re-borrows the whole
/// encoder (including its `vm`) into the guard, which is exactly what we need
/// so the rebound iter and the rebound encoder share a lifetime.
impl ContainsHeap for Encoder<'_, '_> {
    fn heap(&self) -> &Heap {
        self.vm.heap()
    }

    fn dec_ref(&mut self, id: HeapId) {
        self.vm.heap.dec_ref(id);
    }

    fn with_reader<R>(&mut self, f: impl FnOnce(&mut HeapReader<'_>) -> R) -> R {
        f(self.vm.heap)
    }
}

/// Lets a [`RecursionToken`](crate::bytecode::RecursionToken) (and the container
/// iterators that hold one) be released through the encoder via `defer_drop!`,
/// reaching the VM-side recursion counter while the encoder itself stays borrowable.
impl<'h> ContainsVM<'h> for Encoder<'_, 'h> {
    fn vm(&mut self) -> &mut VM<'h> {
        self.vm
    }
}

impl<'h> Encoder<'_, 'h> {
    /// Serializes a Monty value into JSON text.
    ///
    /// Handles immediate primitives directly and delegates to type-specific
    /// helpers for strings, long integers, lists, tuples, and dicts.
    fn serialize_value(&mut self, value: &Value, depth: usize) -> RunResult<()> {
        let view = value.py_value(self.vm);
        match view {
            PyValue::None => Ok(self.out.push_str("null")?),
            PyValue::Bool(true) => Ok(self.out.push_str("true")?),
            PyValue::Bool(false) => Ok(self.out.push_str("false")?),
            PyValue::Int(integer) => integer.write_decimal(&mut self.out, self.vm),
            PyValue::Float(value) => self.serialize_float(value),
            PyValue::Str(string) => {
                if self.config.ensure_ascii() {
                    write_json_string_with_suffix::<true>(string.as_str(self.vm), &mut self.out, "")
                } else {
                    write_json_string_with_suffix::<false>(string.as_str(self.vm), &mut self.out, "")
                }
            }
            PyValue::List(list) => self.with_entered_container(list.id(), |enc| {
                let iter = list.iter(enc.vm)?;
                defer_drop_mut!(iter, enc);
                enc.serialize_array(depth, |enc, depth, index| {
                    if let Some(item) = iter.next(enc.vm)? {
                        enc.serialize_array_item(item, depth, index)?;
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                })
            }),
            PyValue::Tuple(tuple) => self.with_entered_container(tuple.id(), |enc| {
                let iter = tuple.iter(enc.vm)?;
                defer_drop_mut!(iter, enc);
                enc.serialize_array(depth, |enc, depth, index| {
                    if let Some(item) = iter.next(enc.vm)? {
                        enc.serialize_array_item(item, depth, index)?;
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                })
            }),
            PyValue::NamedTuple(tuple) => self.with_entered_container(tuple.id(), |enc| {
                let iter = tuple.iter(enc.vm)?;
                defer_drop_mut!(iter, enc);
                enc.serialize_array(depth, |enc, depth, index| {
                    if let Some(item) = iter.next(enc.vm)? {
                        enc.serialize_array_item(item, depth, index)?;
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                })
            }),
            PyValue::Dict(dict) => {
                let sort_keys = if self.config.deferred_flags {
                    !dict.get(self.vm.heap).is_empty() && self.kwargs.sort_keys.py_bool_sync(self.vm)?
                } else {
                    self.config.sort_keys()
                };
                let entries = self.collect_dict_entries(&dict);
                let this = self;
                defer_drop_mut!(entries, this);
                // Need to explicitly acquire a recursion token for the dict as we don't go
                // via the default dict iterator.
                let token = this.vm.recursion_token()?;
                defer_drop!(token, this);
                this.with_entered_container(dict.id(), |enc| enc.serialize_dict(entries, depth, sort_keys))
            }
            _ => self.serialize_fallback(value, depth),
        }
    }

    /// Encodes a value no JSON type covers through `default(value)`, or raises
    /// CPython's `TypeError` when no `default` was given. The value is marked
    /// before `default` runs and stays marked while its replacement encodes, so a
    /// revisit raises `Circular reference detected` without calling `default` again.
    fn serialize_fallback(&mut self, value: &Value, depth: usize) -> RunResult<()> {
        match (&self.kwargs.default_fn, value) {
            (Value::None, _) => Err(not_serializable(value, self.vm)),
            (_, Value::Ref(id)) => self.with_entered_container(*id, |enc| enc.serialize_default(value, depth)),
            // Immediates (a builtin function, say) have no heap identity to mark.
            _ => self.serialize_default(value, depth),
        }
    }

    /// Calls `default(value)` and encodes what it returns.
    fn serialize_default(&mut self, value: &Value, depth: usize) -> RunResult<()> {
        let argument = value.clone_with_heap(self.vm);
        let replacement = self
            .vm
            .evaluate_function(&self.kwargs.default_fn, ArgValues::One(argument))?;
        let this = self;
        defer_drop!(replacement, this);
        // A `default` that keeps returning fresh unserializable values recurses
        // without ever repeating a container, so the recursion limit bounds it.
        let token = this.vm.recursion_token()?;
        defer_drop!(token, this);
        this.serialize_value(replacement, depth)
    }

    /// Streams items from a list, tuple or named tuple into a JSON array, formatting
    /// separators and indentation between calls to `write_next`.
    ///
    /// `write_next` is invoked once per item slot and should write the JSON
    /// for the next item, returning `Ok(true)` if it wrote one or `Ok(false)`
    /// when the underlying iterator is exhausted. This shape lets the caller
    /// plug in a [`ListIter`](crate::types::list::ListIter),
    /// [`TupleIter`](crate::types::tuple::TupleIter) or
    /// [`NamedTupleIter`](crate::types::namedtuple::NamedTupleIter) without
    /// having to unify their lending-iterator types.
    ///
    /// Circular-reference tracking still happens at the container level (via
    /// [`with_entered_container`](Self::with_entered_container)) before this
    /// helper is called; the recursion-depth bound is enforced by the
    /// iterator's `RecursionToken`.
    fn serialize_array(
        &mut self,
        depth: usize,
        mut write_next: impl FnMut(&mut Self, usize, usize) -> RunResult<bool>,
    ) -> RunResult<()> {
        self.out.push('[')?;
        let mut index = 0;
        while write_next(self, depth + 1, index)? {
            index += 1;
        }
        if index != 0 {
            self.write_indent(depth)?;
        }
        Ok(self.out.push(']')?)
    }

    fn serialize_array_item(&mut self, item: &Value, depth: usize, index: usize) -> RunResult<()> {
        self.write_item_prefix(depth, index)?;
        self.serialize_value(item, depth)
    }

    fn write_item_prefix(&mut self, depth: usize, index: usize) -> RunResult<()> {
        if index != 0 {
            self.out.push_str(&self.config.item_separator)?;
        }
        self.write_indent(depth)
    }

    /// Writes a newline and indentation in pretty-print mode.
    fn write_indent(&mut self, depth: usize) -> RunResult<()> {
        if let Some(indent) = &self.config.indent {
            self.out.push('\n')?;
            for _ in 0..depth {
                self.out.push_str(indent)?;
            }
        }
        Ok(())
    }

    /// Copies a dict's `(key, value)` pairs into an owned `Vec` via
    /// [`DictIter`](crate::types::dict::DictIter), so subsequent passes
    /// (`skipkeys`, `sort_keys`) can mutate the buffer in place. The
    /// `DictIter`'s recursion token is acquired and released during the
    /// copy, bounding the depth of the *enclosing* `serialize_value` call.
    fn collect_dict_entries(&mut self, dict: &HeapRead<'h, Dict>) -> Vec<(Value, Value)> {
        dict.get(self.vm.heap)
            .iter()
            .map(|(k, v)| (k.clone_with_heap(self.vm.heap), v.clone_with_heap(self.vm.heap)))
            .collect::<Vec<_>>()
    }

    /// Serializes a dict as a JSON object.
    ///
    /// Dict keys are validated and optionally skipped before serialization.
    /// When `sort_keys=True`, entries are sorted using Python comparison
    /// semantics on the original keys so mixed incomparable key types raise
    /// the same style of `TypeError` as CPython.
    fn serialize_dict(&mut self, entries: &mut Vec<(Value, Value)>, depth: usize, sort_keys: bool) -> RunResult<()> {
        if !self.config.deferred_flags {
            if self.config.skipkeys() {
                skip_disallowed_dict_keys(entries, self.vm);
            } else if let Some((key, _)) = entries.iter().find(|(key, _)| !is_json_key_allowed(key, self.vm)) {
                return Err(ExcType::json_invalid_key_error(&key.py_type_name(self.vm)));
            }
        }
        if sort_keys {
            sort_dict_entries(entries, self.vm)?;
        }

        self.out.push('{')?;
        let mut index = 0;
        for (key, value) in entries.iter() {
            if self.config.deferred_flags
                && !is_json_key_allowed(key, self.vm)
                && self.kwargs.skipkeys.py_bool_sync(self.vm)?
            {
                continue;
            }
            self.write_item_prefix(depth + 1, index)?;
            self.write_json_key(key)?;
            self.serialize_value(value, depth + 1)?;
            index += 1;
        }
        if index != 0 {
            self.write_indent(depth)?;
        }
        Ok(self.out.push('}')?)
    }

    /// Serializes a dict key by applying CPython's JSON key coercions.
    fn write_json_key(&mut self, key: &Value) -> RunResult<()> {
        let key_sep = self.config.key_separator.as_ref();
        let ensure_ascii = self.config.ensure_ascii();
        let write_str = |s: &str, out: &mut StringBuilder<'_>| {
            if ensure_ascii {
                write_json_string_with_suffix::<true>(s, out, key_sep)
            } else {
                write_json_string_with_suffix::<false>(s, out, key_sep)
            }
        };
        match key {
            Value::InternString(id) => {
                return write_str(self.vm.interns.get_str(*id), &mut self.out);
            }
            Value::InlineString(s) => {
                return write_str(s.as_str(), &mut self.out);
            }
            Value::Ref(heap_id) => {
                if let HeapData::Str(s) = self.vm.heap.get(*heap_id) {
                    return write_str(s.as_str(), &mut self.out);
                }
            }
            _ => {}
        }

        let value = key.py_value(self.vm);
        if let PyValue::Str(value) = value {
            return write_str(value.as_str(self.vm), &mut self.out);
        }

        self.out.push('"')?;
        match value {
            PyValue::None => self.out.push_str("null")?,
            PyValue::Bool(true) => self.out.push_str("true")?,
            PyValue::Bool(false) => self.out.push_str("false")?,
            PyValue::Int(integer) => integer.write_decimal(&mut self.out, self.vm)?,
            PyValue::Float(value) => self.serialize_float(value)?,
            _ => return Err(ExcType::json_invalid_key_error(&key.py_type_name(self.vm))),
        }
        Ok(self.out.push_str_parts(["\"", key_sep])?)
    }

    /// The Python encoder looks at `allow_nan` only for non-finite floats.
    fn serialize_float(&mut self, value: f64) -> RunResult<()> {
        let (token, name) = if value.is_nan() {
            ("NaN", "nan")
        } else if value == f64::INFINITY {
            ("Infinity", "inf")
        } else if value == f64::NEG_INFINITY {
            ("-Infinity", "-inf")
        } else {
            return self.out.push_fmt(format_args!("{}", FormatFloat(value)));
        };
        let allow_nan = if self.config.deferred_flags {
            self.kwargs.allow_nan.py_bool_sync(self.vm)?
        } else {
            self.config.allow_nan()
        };
        if allow_nan {
            Ok(self.out.push_str(token)?)
        } else {
            Err(ExcType::json_nan_error(name))
        }
    }

    /// Runs `f` while `heap_id` is marked active for cycle detection.
    ///
    /// Centralizes the push/pop bookkeeping so every serialization path pops
    /// the container again regardless of whether recursive serialization
    /// succeeds or returns early with an error.
    fn with_entered_container<T>(
        &mut self,
        heap_id: HeapId,
        f: impl FnOnce(&mut Self) -> RunResult<T>,
    ) -> RunResult<T> {
        if self.active_containers.contains(&heap_id) {
            return Err(ExcType::json_circular_reference_error());
        }
        self.active_containers.push(heap_id);
        let result = f(self);
        self.active_containers
            .pop()
            .expect("entered container missing from JSON serialization stack");
        result
    }
}

/// CPython's `Object of type X is not JSON serializable`, naming the class by
/// `__name__`: `Decimal`, not `decimal.Decimal`. A user class's name is its
/// `__name__` already, dots and all.
fn not_serializable(value: &Value, vm: &VM<'_>) -> RunError {
    let type_name = value.py_type_name(vm);
    let bare = if matches!(value.py_type(vm), TypeRef::Class(_)) {
        &*type_name
    } else {
        type_name.rsplit_once('.').map_or(&*type_name, |(_, bare)| bare)
    };
    ExcType::json_not_serializable_error(bare)
}

/// Maximum string key length eligible for Rust's direct `sort_by` fast path,
/// matching `sorting::MAX_FAST_STR_LEN` so long keys still go through
/// time-polled `sort_indices`.
const MAX_FAST_SORT_KEY_LEN: usize = 256;

/// Returns the byte length of `value` when it is a short string key (`<= 256` bytes).
#[inline]
fn short_str_len(value: &Value, vm: &VM<'_>) -> Option<usize> {
    match value {
        Value::InternString(id) => {
            let s = vm.interns.get_str(*id);
            (s.len() <= MAX_FAST_SORT_KEY_LEN).then_some(s.len())
        }
        Value::InlineString(s) => Some(s.as_str().len()),
        Value::Ref(heap_id) => match vm.heap.get(*heap_id) {
            HeapData::Str(s) => {
                let s = s.as_str();
                (s.len() <= MAX_FAST_SORT_KEY_LEN).then_some(s.len())
            }
            _ => None,
        },
        _ => None,
    }
}

/// Returns `&str` for a value previously accepted by [`short_str_len`].
#[inline]
fn short_str<'a>(value: &'a Value, vm: &'a VM<'_>) -> Option<&'a str> {
    match value {
        Value::InternString(id) => Some(vm.interns.get_str(*id)),
        Value::InlineString(s) => Some(s.as_str()),
        Value::Ref(heap_id) => match vm.heap.get(*heap_id) {
            HeapData::Str(s) => Some(s.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// Sorts dict entries in-place using Python comparison semantics on the keys.
///
/// The implementation mirrors the error style used by `sorted()` and
/// `list.sort()`: when two keys are not orderable, it raises
/// `TypeError: '<' not supported between instances of ...`.
fn sort_dict_entries(entries: &mut Vec<(Value, Value)>, vm: &mut VM<'_>) -> RunResult<()> {
    if entries.iter().all(|(key, _)| short_str_len(key, vm).is_some()) {
        let vm: &VM<'_> = vm;
        entries.sort_by(|(a, _), (b, _)| {
            short_str(a, vm)
                .expect("checked short string key")
                .cmp(short_str(b, vm).expect("checked short string key"))
        });
        return Ok(());
    }
    let mut indices: Vec<usize> = (0..entries.len()).collect();
    let compare_values: Vec<Value> = entries.iter().map(|(key, _)| key.clone_with_heap(vm)).collect();
    defer_drop!(compare_values, vm);
    sort_indices(&mut indices, compare_values.as_slice(), false, vm)?;
    apply_permutation(entries.as_mut_slice(), &mut indices);
    Ok(())
}

/// Removes dict entries whose keys are not JSON-serializable, preserving order.
fn skip_disallowed_dict_keys(entries: &mut Vec<(Value, Value)>, vm: &mut VM<'_>) {
    // Use two pointers to preserve relative order
    let mut write = 0;
    for read in 0..entries.len() {
        if is_json_key_allowed(&entries[read].0, vm) {
            if write != read {
                entries.swap(write, read);
            }
            write += 1;
        }
    }

    // Drain the disallowed entries
    entries.drain(write..).drop_with(vm);
}

/// Returns whether a value is an allowed JSON object key type.
///
/// CPython accepts strings, integers, floats, booleans, and `None`, then
/// coerces the non-string cases to JSON strings during output.
#[inline]
fn is_json_key_allowed(value: &Value, vm: &VM<'_>) -> bool {
    match value {
        Value::None
        | Value::Bool(_)
        | Value::Int(_)
        | Value::Float(_)
        | Value::InternString(_)
        | Value::InlineString(_) => true,
        Value::Ref(heap_id) => matches!(vm.heap.get(*heap_id), HeapData::Str(_) | HeapData::LongInt(_)),
        Value::InternLongInt(_) => true,
        _ => false,
    }
}

#[rustfmt::skip]
static HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Returns a non-zero high bit in any byte lane whose input byte was zero.
#[inline]
const fn has_zero_byte(word: u64) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    word.wrapping_sub(LO) & !word
}

/// Returns `true` if any byte in `word` requires JSON escaping under `ENSURE_ASCII`.
#[inline]
const fn swar_needs_escape<const ENSURE_ASCII: bool>(word: u64) -> bool {
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL_SUB: u64 = 0x2020_2020_2020_2020;
    const QUOTE: u64 = 0x2222_2222_2222_2222;
    const BACKSLASH: u64 = 0x5c5c_5c5c_5c5c_5c5c;
    let ctrl = word.wrapping_sub(CTRL_SUB) & !word;
    let q = has_zero_byte(word ^ QUOTE);
    let b = has_zero_byte(word ^ BACKSLASH);
    if ENSURE_ASCII {
        const DEL: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        let d = has_zero_byte(word ^ DEL);
        (ctrl | word | q | b | d) & HI != 0
    } else {
        (ctrl | q | b) & HI != 0
    }
}

/// Formats `code` as a 4-digit lowercase hex `\uXXXX` sequence into `dst[offset..offset + 6]`.
#[inline]
fn write_hex_u16(dst: &mut [u8], offset: usize, code: u32) {
    dst[offset] = b'\\';
    dst[offset + 1] = b'u';
    dst[offset + 2] = HEX_DIGITS[((code >> 12) & 0xf) as usize];
    dst[offset + 3] = HEX_DIGITS[((code >> 8) & 0xf) as usize];
    dst[offset + 4] = HEX_DIGITS[((code >> 4) & 0xf) as usize];
    dst[offset + 5] = HEX_DIGITS[(code & 0xf) as usize];
}

/// Writes a Rust string as a JSON string token, appending `suffix` (e.g. `": "`)
/// in the same capacity check when the string ends without an escape.
///
/// Scans safe ASCII runs 8 bytes at a time via SWAR before falling back to the
/// 256-entry lookup table, and formats `\uXXXX` escapes into a stack buffer
/// instead of routing through `core::fmt`.
#[inline]
fn write_json_string_with_suffix<const ENSURE_ASCII: bool>(
    value: &str,
    out: &mut StringBuilder<'_>,
    suffix: &str,
) -> RunResult<()> {
    let escapes = &ESCAPE_TABLES[usize::from(ENSURE_ASCII)];
    let bytes = value.as_bytes();
    let len = bytes.len();
    let mut start = 0;
    let mut i = 0;

    while i < len {
        // Fast-scan 8 bytes at a time while aligned chunks remain.
        while i + 8 <= len {
            let word = u64::from_le_bytes(bytes[i..i + 8].try_into().expect("slice is 8 bytes"));
            if swar_needs_escape::<ENSURE_ASCII>(word) {
                break;
            }
            i += 8;
        }

        while i < len {
            let byte = bytes[i];
            let escape = escapes[byte as usize];
            if escape == 0 {
                i += 1;
                continue;
            }

            if start == 0 {
                out.push_str_parts(["\"", &value[..i]])?;
            } else if start < i {
                out.push_str(&value[start..i])?;
            }

            if escape == b'U' {
                let ch = value[i..].chars().next().expect("valid UTF-8");
                write_json_escape_for_non_ascii(ch, out)?;
                i += ch.len_utf8();
            } else {
                match escape {
                    b'b' => out.push_str("\\b")?,
                    b't' => out.push_str("\\t")?,
                    b'n' => out.push_str("\\n")?,
                    b'f' => out.push_str("\\f")?,
                    b'r' => out.push_str("\\r")?,
                    b'"' => out.push_str("\\\"")?,
                    b'\\' => out.push_str("\\\\")?,
                    b'u' => {
                        let mut buf = [0u8; 6];
                        write_hex_u16(&mut buf, 0, u32::from(byte));
                        let s = str::from_utf8(&buf).expect("hex escape is valid ASCII");
                        out.push_str(s)?;
                    }
                    _ => unreachable!(),
                }
                i += 1;
            }
            start = i;
            break;
        }
    }

    if start == 0 {
        if suffix.is_empty() {
            Ok(out.push_str_parts(["\"", value, "\""])?)
        } else {
            Ok(out.push_str_parts(["\"", value, "\"", suffix])?)
        }
    } else if suffix.is_empty() {
        Ok(out.push_str_parts([&value[start..], "\""])?)
    } else {
        Ok(out.push_str_parts([&value[start..], "\"", suffix])?)
    }
}

/// Byte lookup tables for JSON string escaping, indexed by `ensure_ascii`.
///
/// Each entry is either 0 (byte is safe, no escaping needed) or a shorthand
/// character that indicates which escape to emit:
/// - `b'"'`  → `\"`
/// - `b'\\'` → `\\`
/// - `b'b'`  → `\b` (backspace, 0x08)
/// - `b't'`  → `\t` (tab, 0x09)
/// - `b'n'`  → `\n` (newline, 0x0A)
/// - `b'f'`  → `\f` (form feed, 0x0C)
/// - `b'r'`  → `\r` (carriage return, 0x0D)
/// - `b'u'`  → `\u00XX` for a single byte
/// - `b'U'`  → decode a non-ASCII code point and emit its `\u` escape(s)
#[rustfmt::skip]
static ESCAPE_TABLES: [[u8; 256]; 2] = {
    let mut table = [0u8; 256];
    // Control characters 0x00–0x1F default to \u00XX escapes.
    let mut i = 0;
    while i < 0x20 {
        table[i] = b'u';
        i += 1;
    }
    // Override the named escapes.
    table[0x08] = b'b';  // backspace
    table[0x09] = b't';  // tab
    table[0x0A] = b'n';  // newline
    table[0x0C] = b'f';  // form feed
    table[0x0D] = b'r';  // carriage return
    table[0x22] = b'"';  // quote
    table[0x5C] = b'\\'; // backslash

    let mut ascii = table;
    ascii[0x7F] = b'u';  // DEL
    let mut i = 0x80;
    while i < 256 {
        ascii[i] = b'U';
        i += 1;
    }
    [table, ascii]
};

/// Writes a non-ASCII character using JSON `\uXXXX` escapes.
///
/// Code points above `U+FFFF` are encoded as UTF-16 surrogate pairs to match
/// CPython's `ensure_ascii=True` behavior.
fn write_json_escape_for_non_ascii(ch: char, out: &mut StringBuilder<'_>) -> RunResult<()> {
    let code = ch as u32;
    if code <= 0xFFFF {
        let mut buf = [0u8; 6];
        write_hex_u16(&mut buf, 0, code);
        let s = str::from_utf8(&buf).expect("hex escape is valid ASCII");
        Ok(out.push_str(s)?)
    } else {
        let code = code - 0x1_0000;
        let high = 0xD800 + (code >> 10);
        let low = 0xDC00 + (code & 0x3FF);
        let mut buf = [0u8; 12];
        write_hex_u16(&mut buf, 0, high);
        write_hex_u16(&mut buf, 6, low);
        let s = str::from_utf8(&buf).expect("surrogate escape is valid ASCII");
        Ok(out.push_str(s)?)
    }
}

#[cfg(test)]
mod tests {
    use monty_types::{CompileOptions, MontyObject, PrintWriter, ResourceLimits, ResourceTracker};

    use super::*;

    /// Reference scalar predicate mirroring `ESCAPE_TABLES` for every single byte.
    fn byte_needs_escape_ref(byte: u8, ensure_ascii: bool) -> bool {
        ESCAPE_TABLES[usize::from(ensure_ascii)][byte as usize] != 0
    }

    #[test]
    fn swar_matches_lookup_table_for_every_byte_and_lane() {
        for ensure_ascii in [false, true] {
            let escapes = &ESCAPE_TABLES[usize::from(ensure_ascii)];
            for lane in 0..8usize {
                for byte in 0u8..=u8::MAX {
                    let mut chunk = [b'a'; 8];
                    chunk[lane] = byte;
                    let word = u64::from_le_bytes(chunk);
                    let swar = if ensure_ascii {
                        swar_needs_escape::<true>(word)
                    } else {
                        swar_needs_escape::<false>(word)
                    };
                    let expected = escapes[byte as usize] != 0;
                    assert_eq!(
                        swar, expected,
                        "mismatch for ensure_ascii={ensure_ascii}, lane={lane}, byte=0x{byte:02x}"
                    );
                    assert_eq!(swar, byte_needs_escape_ref(byte, ensure_ascii));
                }
            }
            // All-safe 8-byte word must return false.
            let safe = u64::from_le_bytes(*b"abcdefgh");
            assert!(!if ensure_ascii {
                swar_needs_escape::<true>(safe)
            } else {
                swar_needs_escape::<false>(safe)
            });
            // Pair combinations of special and ordinary bytes across lanes.
            let samples = [
                0x00u8, 0x08, 0x09, 0x0a, 0x1f, 0x20, b'"', b'\\', 0x7e, 0x7f, 0x80, 0xff,
            ];
            for &a in &samples {
                for &b in &samples {
                    let mut chunk = [b'x'; 8];
                    chunk[0] = a;
                    chunk[7] = b;
                    let word = u64::from_le_bytes(chunk);
                    let swar = if ensure_ascii {
                        swar_needs_escape::<true>(word)
                    } else {
                        swar_needs_escape::<false>(word)
                    };
                    let expected = escapes[a as usize] != 0 || escapes[b as usize] != 0;
                    assert_eq!(swar, expected);
                }
            }
        }
    }

    #[test]
    fn write_json_string_matches_table_across_lengths_and_unicode() {
        let mut corpus = vec![
            String::new(),
            "a".to_owned(),
            "abcdefgh".to_owned(),
            "abcdefghi".to_owned(),
            "0123456789abcdef0123456789abcdef".to_owned(),
            "\x00\x08\x09\x0a\x0c\x0d\x1f\"\\\x7f".to_owned(),
            "prefix\tmiddle\n\"quoted\"\\slash\x00suffix".to_owned(),
            "café naïve résumé 日本語 €".to_owned(),
            "emoji 😀 and clef 𝄞 after 16 ascii bytes!".to_owned(),
        ];
        for len in 0..=20 {
            let mut s = "a".repeat(len);
            s.insert(len / 2, '"');
            corpus.push(s);
            let mut s2 = "z".repeat(len);
            s2.push('😀');
            corpus.push(s2);
        }

        let tracker = ResourceTracker::new(ResourceLimits::default());
        for ensure_ascii in [true, false] {
            for suffix in ["", ": "] {
                for input in &corpus {
                    let mut fast = StringBuilder::new(&tracker);
                    if ensure_ascii {
                        write_json_string_with_suffix::<true>(input, &mut fast, suffix).unwrap();
                    } else {
                        write_json_string_with_suffix::<false>(input, &mut fast, suffix).unwrap();
                    }
                    let fast = fast.finish_raw().unwrap();

                    // Reference scalar implementation built directly from `ESCAPE_TABLES`.
                    let mut expected = String::from("\"");
                    let escapes = &ESCAPE_TABLES[usize::from(ensure_ascii)];
                    let mut i = 0;
                    while i < input.len() {
                        let b = input.as_bytes()[i];
                        match escapes[b as usize] {
                            0 => {
                                let ch = input[i..].chars().next().unwrap();
                                expected.push(ch);
                                i += ch.len_utf8();
                            }
                            b'b' => {
                                expected.push_str("\\b");
                                i += 1;
                            }
                            b't' => {
                                expected.push_str("\\t");
                                i += 1;
                            }
                            b'n' => {
                                expected.push_str("\\n");
                                i += 1;
                            }
                            b'f' => {
                                expected.push_str("\\f");
                                i += 1;
                            }
                            b'r' => {
                                expected.push_str("\\r");
                                i += 1;
                            }
                            b'"' => {
                                expected.push_str("\\\"");
                                i += 1;
                            }
                            b'\\' => {
                                expected.push_str("\\\\");
                                i += 1;
                            }
                            b'u' => {
                                write!(expected, "\\u{b:04x}").unwrap();
                                i += 1;
                            }
                            b'U' => {
                                let ch = input[i..].chars().next().unwrap();
                                let mut code = ch as u32;
                                if code <= 0xFFFF {
                                    write!(expected, "\\u{code:04x}").unwrap();
                                } else {
                                    code -= 0x1_0000;
                                    write!(
                                        expected,
                                        "\\u{:04x}\\u{:04x}",
                                        0xD800 + (code >> 10),
                                        0xDC00 + (code & 0x3FF)
                                    )
                                    .unwrap();
                                }
                                i += ch.len_utf8();
                            }
                            _ => unreachable!(),
                        }
                    }
                    expected.push('"');
                    expected.push_str(suffix);
                    assert_eq!(fast, expected, "input={input:?}, ensure_ascii={ensure_ascii}");
                }
            }
        }
    }

    #[test]
    fn borrowed_and_fallback_encoders_agree_on_nested_and_edge_inputs() {
        let code = r#"
from collections import namedtuple
import json

Pt = namedtuple('Pt', ['x', 'y'])
big = 10**30
nested = {
    'nums': [0, -1, 42, 3.5, big, True, False, None],
    'text': ['plain', 'quote"here', 'line1\nline2', 'café', '😀'],
    'tuple': (1, 'two', (3, 4)),
    'pt': Pt(7, 8),
    'empty_dict': {},
    'empty_list': [],
    'empty_tuple': (),
}
fast = json.dumps(nested)
sorted_out = json.dumps(nested, sort_keys=True)
non_ascii = json.dumps(nested, ensure_ascii=False)
sorted_non_ascii = json.dumps(nested, sort_keys=True, ensure_ascii=False)
indented = json.dumps(nested, indent=2)
sorted_indented = json.dumps(nested, indent=2, sort_keys=True)
default_out = json.dumps(nested, default=lambda x: str(x))

assert fast == default_out
assert fast != sorted_out
assert sorted_out.startswith('{"empty_dict":')
assert sorted_non_ascii.startswith('{"empty_dict":')
assert json.loads(fast) == nested
assert json.loads(sorted_out) == nested
assert json.loads(non_ascii) == nested
assert json.loads(sorted_non_ascii) == nested
assert json.loads(indented) == nested
assert json.loads(sorted_indented) == nested
assert json.dumps(json.loads(sorted_out), sort_keys=True) == sorted_out
assert json.dumps(json.loads(sorted_non_ascii), sort_keys=True, ensure_ascii=False) == sorted_non_ascii
"#;
        let mut ex = crate::MontyRun::new(code.to_owned(), "test.py", vec![], CompileOptions::default()).unwrap();
        ex.run(
            vec![],
            ResourceTracker::new(ResourceLimits::default()),
            PrintWriter::Stdout,
        )
        .unwrap();

        // Exercise circular reference and tight memory budget rejection paths.
        let mut circ = crate::MontyRun::new(
            "import json\na = []\na.append(a)\njson.dumps(a)\n".to_owned(),
            "circ.py",
            vec![],
            CompileOptions::default(),
        )
        .unwrap();
        assert!(circ.run_no_limits(vec![]).is_err());

        let mut circ_sorted = crate::MontyRun::new(
            "import json\na = []\na.append(a)\njson.dumps(a, sort_keys=True)\n".to_owned(),
            "circ_sorted.py",
            vec![],
            CompileOptions::default(),
        )
        .unwrap();
        assert!(circ_sorted.run_no_limits(vec![]).is_err());

        // Tight memory limit must fail cleanly when initial reservation exceeds budget.
        let tight_limits = ResourceLimits::default().max_memory(64);
        let mut tight = crate::MontyRun::new(
            "import json\njson.dumps({'a': 1, 'b': 2, 'c': 3, 'd': 4})\n".to_owned(),
            "tight.py",
            vec![],
            CompileOptions::default(),
        )
        .unwrap();
        assert!(
            tight
                .run(vec![], ResourceTracker::new(tight_limits), PrintWriter::Stdout)
                .is_err()
        );
        let _ = MontyObject::none();
    }
}
