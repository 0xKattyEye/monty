//! Python `strptime` parsing without Jiff's hour and leap-second normalization.

use ahash::AHashSet;
use jiff::{
    Span,
    civil::{Date as CivilDate, DateTime as CivilDateTime, Time as CivilTime, Weekday},
    fmt::strtime::BrokenDownTime,
};
use monty_types::{OsPolicy, ResourceTracker};

use crate::{
    exception_private::{ExcType, ExcTypeExt, RunError, RunResult},
    types::{date, str::StringRepr, timezone::tzname_string},
};

/// Parsed clock fields, retaining seconds 60 and 61 for `time.struct_time`.
/// `wall` caps those seconds at 59; datetime callers must reject them instead.
pub(crate) struct ParsedTime {
    pub wall: CivilDateTime,
    /// Weekday supplied by a format directive, if any.
    pub weekday: Option<Weekday>,
    pub second: i8,
    pub offset_seconds: Option<i32>,
}

/// Parses with Python's defaults, zone names and trailing-input diagnostics.
/// The field search is superlinear in the worst case, so it polls `tracker`'s clock.
pub(crate) fn parse(input: &str, format: &str, policy: &OsPolicy, tracker: &ResourceTracker) -> RunResult<ParsedTime> {
    let mismatch = || format_mismatch(input, format);
    let expanded = expand_format(format)?;
    let zones = if expanded.contains("%Z") {
        policy
            .timezone
            .constants(policy.datetime.read().map(|utc| i32::from(utc.year())))
    } else {
        None
    };
    let names = zones.map(|zones| {
        [zones.standard, zones.daylight_zone].map(|zone| tzname_string(zone.offset_seconds, zone.name.as_deref()))
    });
    let matched = match_fields(input, &expanded, names.as_ref(), tracker)?.ok_or_else(mismatch)?;
    if !matched.remaining.is_empty() {
        if matched.colon_offset && !matched.remaining.starts_with(':') {
            return Err(ExcType::value_error(format_args!(
                "Missing colon in %:z before '{}', got '{}'",
                matched.remaining, input
            )));
        }
        return Err(ExcType::value_error(format_args!(
            "unconverted data remains: {}",
            matched.remaining
        )));
    }
    if let Some(offset) = matched.inconsistent_offset {
        return Err(ExcType::value_error(format_args!("Inconsistent use of : in {offset}")));
    }
    let parsed = BrokenDownTime::parse(&matched.format, &matched.input).map_err(|_| mismatch())?;
    let hour = match matched.hour {
        Some(ClockHour::TwentyFour(hour)) => hour,
        Some(ClockHour::Twelve(hour)) => hour % 12 + if matched.pm { 12 } else { 0 },
        None => parsed.hour().unwrap_or(0),
    };
    let second = matched.second.or(parsed.second()).unwrap_or(0);
    let time = CivilTime::new(
        hour,
        matched.minute.or(parsed.minute()).unwrap_or(0),
        second.min(59),
        matched.nanosecond.or(parsed.subsec_nanosecond()).unwrap_or(0),
    )
    .expect("parser validates clock components");
    let weekday = parsed.weekday();
    let year = matched
        .year
        .or(matched.iso_week_year)
        .or_else(|| parsed.year())
        .unwrap_or(1900);
    Ok(ParsedTime {
        wall: parsed_date(parsed, year, matched.iso_week_year)
            .ok_or_else(mismatch)??
            .to_datetime(time),
        weekday,
        second,
        offset_seconds: matched.offset_seconds,
    })
}

/// A format match with normalized literals in place of independently parsed fields.
#[derive(Default)]
struct MatchedFields<'a> {
    format: String,
    input: String,
    remaining: &'a str,
    year: Option<i16>,
    iso_week_year: Option<i16>,
    hour: Option<ClockHour>,
    pm: bool,
    minute: Option<i8>,
    second: Option<i8>,
    /// `%f`, matched here because Jiff's fraction accepts nine digits to CPython's six.
    nanosecond: Option<i32>,
    offset_seconds: Option<i32>,
    colon_offset: bool,
    inconsistent_offset: Option<&'a str>,
}

/// The last hour directive wins; only a 12-hour value reads the meridiem.
enum ClockHour {
    TwentyFour(i8),
    Twelve(i8),
}

/// A tentative field match and the shorter numeric choice it can retry.
struct FieldMatch<'f> {
    before: &'f str,
    after: &'f str,
    field: char,
    input_start: usize,
    field_start: usize,
    len: usize,
    shorter: Option<usize>,
}

/// Matches raw clock and zone fields before Jiff normalizes their values.
/// Failed suffixes are memoized so ambiguous numeric fields cannot cause exponential retries;
/// the remaining search is still quadratic, so each step polls the clock.
fn match_fields<'a>(
    input: &'a str,
    mut format: &str,
    zones: Option<&[String; 2]>,
    tracker: &ResourceTracker,
) -> RunResult<Option<MatchedFields<'a>>> {
    let mut fields = Vec::new();
    let mut failed = AHashSet::default();
    let mut at = 0;
    for step in 0.. {
        tracker.check_time_every(step)?;
        if !failed.contains(&(format.len(), at)) {
            if let Some((before, field, after)) = split_field(format) {
                if let Some(consumed) = match_literal_segment(before, &input[at..])
                    && let Some((len, shorter)) = field_lengths(&input[at + consumed..], field, zones)
                {
                    fields.push(FieldMatch {
                        before,
                        after,
                        field,
                        input_start: at,
                        field_start: at + consumed,
                        len,
                        shorter,
                    });
                    at += consumed + len;
                    format = after;
                    continue;
                }
            } else if let Some(consumed) = match_literal_segment(format, &input[at..]) {
                return Ok(collect_fields(input, &fields, format, at, consumed));
            }
        }
        failed.insert((format.len(), at));
        let Some(next) = retry_field(&mut fields, &mut failed) else {
            return Ok(None);
        };
        (at, format) = next;
    }
    unreachable!("the search ends before `usize::MAX` steps")
}

/// Retries the nearest shorter field without recursion or copying partial buffers.
fn retry_field<'f>(
    fields: &mut Vec<FieldMatch<'f>>,
    failed: &mut AHashSet<(usize, usize)>,
) -> Option<(usize, &'f str)> {
    while let Some(mut field) = fields.pop() {
        if let Some(shorter) = field.shorter.take() {
            field.len = shorter;
            field.shorter = match field.field {
                'f' if shorter > 1 => Some(shorter - 1),
                'z' | 'q' if shorter > 0 => Some(0),
                _ => None,
            };
            let next = (field.field_start + shorter, field.after);
            fields.push(field);
            return Some(next);
        }
        failed.insert((field.before.len() + 2 + field.after.len(), field.input_start));
    }
    None
}

/// Returns the greedy token length and the first shorter numeric alternative.
fn field_lengths(input: &str, field: char, zones: Option<&[String; 2]>) -> Option<(usize, Option<usize>)> {
    let len = match field {
        // CPython's `%Y` and `%G` require exactly four ASCII digits.
        'Y' | 'G' => {
            let bytes = input.as_bytes();
            return (bytes.len() >= 4 && bytes[..4].iter().all(u8::is_ascii_digit)).then_some((4, None));
        }
        'H' | 'I' | 'M' | 'S' => {
            let (_, len) = clock_number(input, field)?;
            let shorter = input
                .get(..1)
                .and_then(|prefix| clock_number(prefix, field))
                .map(|(_, shorter)| shorter)
                .filter(|shorter| *shorter < len);
            return Some((len, shorter));
        }
        'p' => {
            let meridiem = input.get(..2)?;
            if !meridiem.eq_ignore_ascii_case("am") && !meridiem.eq_ignore_ascii_case("pm") {
                return None;
            }
            2
        }
        // Up to six digits, retried one shorter at a time like CPython's regex.
        'f' => {
            let digits = input.bytes().take(6).take_while(u8::is_ascii_digit).count();
            return (digits > 0).then(|| (digits, (digits > 1).then(|| digits - 1)));
        }
        'Z' => zone_length(input, zones)?,
        'z' | 'q' => {
            let Some(token) = offset_at(input, field == 'q') else {
                return Some((0, None));
            };
            return Some((token.len, token.without_seconds.or(Some(0))));
        }
        _ => unreachable!("split_field only returns supported clock and zone fields"),
    };
    Some((len, None))
}

/// Builds normalized buffers only after the complete format has matched.
/// Literal placeholders keep neighboring fields and whitespace separate.
fn collect_fields<'a>(
    input: &'a str,
    fields: &[FieldMatch<'_>],
    tail: &str,
    at: usize,
    consumed: usize,
) -> Option<MatchedFields<'a>> {
    let mut matched = MatchedFields::default();
    for field in fields {
        push_normalized_segment(
            &mut matched.format,
            &mut matched.input,
            field.before,
            &input[field.input_start..field.field_start],
        )?;
        let token = &input[field.field_start..field.field_start + field.len];
        match field.field {
            'Y' => matched.year = Some(token.parse().ok()?),
            'G' => matched.iso_week_year = Some(token.parse().ok()?),
            'H' | 'I' | 'M' | 'S' => {
                let (value, _) = clock_number(token, field.field)?;
                match field.field {
                    'H' => matched.hour = Some(ClockHour::TwentyFour(value)),
                    'I' => matched.hour = Some(ClockHour::Twelve(value)),
                    'M' => matched.minute = Some(value),
                    _ => matched.second = Some(value),
                }
            }
            'p' => matched.pm = token.eq_ignore_ascii_case("pm"),
            // Scale the one to six fraction digits to nanoseconds.
            'f' => {
                let digits: i32 = token.parse().ok()?;
                let scale = 10_i32.pow(u32::try_from(9 - token.len()).ok()?);
                matched.nanosecond = Some(digits * scale);
            }
            'Z' => {}
            'z' | 'q' => {
                if let Some(offset) = offset_at(token, field.field == 'q') {
                    matched.colon_offset |= field.field == 'q';
                    matched.offset_seconds = Some(offset.offset_seconds);
                    if !offset.colons_agree {
                        matched.inconsistent_offset = Some(token);
                    }
                }
            }
            _ => unreachable!("split_field only returns supported clock and zone fields"),
        }
        matched.format.push('@');
        matched.input.push('@');
    }
    push_normalized_segment(&mut matched.format, &mut matched.input, tail, &input[at..at + consumed])?;
    matched.remaining = &input[at + consumed..];
    Some(matched)
}

/// Appends a segment already validated by [`match_literal_segment`] into the Jiff buffers
/// in lockstep, normalizing Unicode whitespace runs to ASCII spaces and dropping `%t`/`%n`.
fn push_normalized_segment(
    format_out: &mut String,
    input_out: &mut String,
    mut fmt: &str,
    mut input: &str,
) -> Option<()> {
    while !fmt.is_empty() {
        if let Some(rest) = fmt.strip_prefix('%') {
            if let Some(after_pct) = rest.strip_prefix('%') {
                format_out.push_str("%%");
                input_out.push('%');
                input = input.strip_prefix('%')?;
                fmt = after_pct;
            } else if rest.starts_with('t') || rest.starts_with('n') {
                input = input.trim_start_matches(char::is_whitespace);
                fmt = &rest[1..];
            } else {
                let (end, _) = strptime_directive(fmt);
                let (_, consumed) = BrokenDownTime::parse_prefix(&fmt[..end], input).ok()?;
                format_out.push_str(&fmt[..end]);
                input_out.push_str(&input[..consumed]);
                input = &input[consumed..];
                fmt = &fmt[end..];
            }
        } else if fmt.chars().next().is_some_and(char::is_whitespace) {
            format_out.push(' ');
            input_out.push(' ');
            input = input.trim_start_matches(char::is_whitespace);
            fmt = fmt.trim_start_matches(char::is_whitespace);
        } else {
            let c = fmt.chars().next()?;
            input = input.strip_prefix(c)?;
            format_out.push(c);
            input_out.push(c);
            fmt = &fmt[c.len_utf8()..];
        }
    }
    Some(())
}

/// Matches a format segment containing literals, whitespace runs, `%t`/`%n`, `%%`,
/// and Jiff-parsed directives (`%m`, `%d`, `%a`, `%b`, `%j`, etc.).
///
/// Unlike Jiff's `BrokenDownTime::parse_prefix`, literal runs of whitespace require
/// at least one Unicode whitespace character in the input, matching CPython's `\s+`.
fn match_literal_segment(mut fmt: &str, mut input: &str) -> Option<usize> {
    let start_len = input.len();
    while !fmt.is_empty() {
        if let Some(rest) = fmt.strip_prefix('%') {
            if let Some(after_pct) = rest.strip_prefix('%') {
                input = input.strip_prefix('%')?;
                fmt = after_pct;
            } else if rest.starts_with('t') || rest.starts_with('n') {
                input = input.trim_start_matches(char::is_whitespace);
                fmt = &rest[1..];
            } else {
                let (end, key) = strptime_directive(fmt);
                // Jiff's `parse_prefix` skips leading whitespace before numeric directives,
                // whereas CPython only allows a single leading space for `%d` and `%e`
                // (`%H` and `%I` are handled independently in `clock_number`).
                if input.chars().next().is_some_and(char::is_whitespace) {
                    let single_space_before_digit = matches!(key, "d" | "e")
                        && input.starts_with(' ')
                        && input.as_bytes().get(1).is_some_and(u8::is_ascii_digit);
                    if !single_space_before_digit {
                        return None;
                    }
                }
                let (_, consumed) = BrokenDownTime::parse_prefix(&fmt[..end], input).ok()?;
                input = &input[consumed..];
                fmt = &fmt[end..];
            }
        } else if fmt.chars().next().is_some_and(char::is_whitespace) {
            let mut ws = input.chars();
            let first = ws.next()?;
            if !first.is_whitespace() {
                return None;
            }
            let mut consumed = first.len_utf8();
            for c in ws {
                if !c.is_whitespace() {
                    break;
                }
                consumed += c.len_utf8();
            }
            input = &input[consumed..];
            fmt = fmt.trim_start_matches(char::is_whitespace);
        } else {
            let c = fmt.chars().next()?;
            input = input.strip_prefix(c)?;
            fmt = &fmt[c.len_utf8()..];
        }
    }
    Some(start_len - input.len())
}

/// Finds the next independently parsed directive, skipping escaped percents.
fn split_field(format: &str) -> Option<(&str, char, &str)> {
    let mut chars = format.char_indices();
    while let Some((at, c)) = chars.next() {
        if c == '%' {
            let (_, field) = chars.next()?;
            if matches!(field, 'H' | 'I' | 'M' | 'S' | 'f' | 'p' | 'z' | 'q' | 'Z' | 'Y' | 'G') {
                return Some((&format[..at], field, &format[at + 2..]));
            }
        }
    }
    None
}

/// Matches a clock field greedily; only hours allow a space-padded single digit.
fn clock_number(input: &str, field: char) -> Option<(i8, usize)> {
    let (low, high) = match field {
        'H' => (0, 23),
        'I' => (1, 12),
        'M' => (0, 59),
        _ => (0, 61),
    };
    let padded = matches!(field, 'H' | 'I') && input.starts_with(' ');
    let digits = &input[usize::from(padded)..];
    let first = i8::try_from(digits.as_bytes().first()?.checked_sub(b'0')?).ok()?;
    if first > 9 {
        return None;
    }
    if !padded && let Some(second) = digits.as_bytes().get(1).filter(|c| c.is_ascii_digit()) {
        let value = first * 10 + i8::try_from(second - b'0').ok()?;
        if (low..=high).contains(&value) {
            return Some((value, 2));
        }
    }
    (low..=high)
        .contains(&first)
        .then_some((first, 1 + usize::from(padded)))
}

/// Matches UTC/GMT or a session zone abbreviation without consuming a following literal.
fn zone_length(input: &str, zones: Option<&[String; 2]>) -> Option<usize> {
    [
        Some("UTC"),
        Some("GMT"),
        zones.map(|names| names[0].as_str()),
        zones.map(|names| names[1].as_str()),
    ]
    .into_iter()
    .flatten()
    .filter(|name| {
        !name.is_empty()
            && input
                .get(..name.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(name))
    })
    .map(str::len)
    .max()
}

/// Expands clock aliases so their seconds and meridiem also use Python semantics.
/// Rejects directives outside CPython's `_strptime` table before passing them to Jiff.
fn expand_format(format: &str) -> RunResult<String> {
    let mut out = String::with_capacity(format.len());
    let mut rest = format;
    let mut has_year = false;
    let mut has_day = false;
    while let Some(at) = rest.find('%') {
        let (literal, directive) = rest.split_at(at);
        out.push_str(literal);
        let (end, key) = strptime_directive(directive);
        has_year |= matches!(key, "Y" | "y" | "G");
        has_day |= key == "d";
        match key {
            "" => return Err(ExcType::strptime_stray_percent(format)),
            "c" => out.push_str("%a %b %e %H:%M:%S %Y"),
            "D" | "x" => out.push_str("%m/%d/%y"),
            "F" => out.push_str("%Y-%m-%d"),
            ":z" => out.push_str("%q"),
            "X" | "T" => out.push_str("%H:%M:%S"),
            "r" => out.push_str("%I:%M:%S %p"),
            "R" => out.push_str("%H:%M"),
            _ if is_strptime_directive(key) => {
                out.push('%');
                out.push_str(key);
            }
            _ => return Err(ExcType::strptime_bad_directive(key, format)),
        }
        rest = &directive[end..];
    }
    if has_day && !has_year {
        return Err(ExcType::value_error(
            "Day of month directive '%d' may not be used without a year directive. Parsing dates involving a day of \
             month without a year is ambiguous and fails to parse leap day. Add a year to the input and format. See \
             https://github.com/python/cpython/issues/70647.",
        ));
    }
    out.push_str(rest);
    Ok(out)
}

/// Splits a `%` directive per CPython's `%[-_0^#]*[0-9]*([OE]?.?)`, returning its byte
/// length and the `[OE]?.?` key CPython looks up; a whitespace conversion is left out.
fn strptime_directive(directive: &str) -> (usize, &str) {
    let flags = directive[1..]
        .find(|c: char| !matches!(c, '-' | '_' | '0' | '^' | '#') && !c.is_ascii_digit())
        .map_or(directive.len(), |at| 1 + at);
    let key = &directive[flags..];
    if key.starts_with(":z") {
        return (flags + 2, &directive[1..flags + 2]);
    }
    let modifier = usize::from(key.starts_with(['O', 'E']));
    let conversion = key[modifier..]
        .chars()
        .next()
        .filter(|c| !c.is_whitespace())
        .map_or(0, char::len_utf8);
    let end = flags + modifier + conversion;
    (end, &directive[1..end])
}

/// Whether CPython's `_strptime` table has `key`, including its `O` locale forms.
fn is_strptime_directive(key: &str) -> bool {
    let mut chars = key.chars();
    match (chars.next(), chars.next(), chars.next()) {
        (Some(c), None, _) => "%ABGHIMPRSTUVWXYZabcdefjklmnprtuwxyz".contains(c),
        (Some('O'), Some(c), None) => "CHIMSdempwy".contains(c),
        _ => false,
    }
}

/// Python's generic error for an input whose format did not match.
fn format_mismatch(input: &str, format: &str) -> RunError {
    ExcType::value_error(format_args!(
        "time data {} does not match format {}",
        StringRepr(input),
        StringRepr(format)
    ))
}

/// Supplies missing date fields without masking ordinal or week dates.
/// As in CPython, `%j` wins over month and day and counts on past the year's end.
fn parsed_date(mut parsed: BrokenDownTime, year: i16, iso_week_year: Option<i16>) -> Option<RunResult<CivilDate>> {
    let has_week_date = iso_week_year.is_some()
        || parsed.iso_week_year().is_some()
        || (parsed.weekday().is_some()
            && (parsed.sunday_based_week().is_some() || parsed.monday_based_week().is_some()));
    if let Some(day) = parsed.day_of_year() {
        if (1..=9999).contains(&year) {
            let first = CivilDate::new(year, 1, 1).ok()?;
            Some(Ok(first.checked_add(Span::new().days(day - 1)).ok()?))
        } else {
            Some(date::from_ymd(i32::from(year), 1, 1).map(|date| date.0))
        }
    } else if has_week_date {
        if let Some(iso_year) = iso_week_year {
            parsed.set_iso_week_year(Some(iso_year)).ok()?;
        } else {
            parsed.set_year(Some(year)).ok()?;
        }
        if let Ok(date) = parsed.to_date() {
            Some(Ok(date))
        } else {
            let err_year = iso_week_year.unwrap_or(year);
            Some(date::from_ymd(i32::from(err_year), 1, 1).map(|date| date.0))
        }
    } else {
        Some(
            // drop-lint: ignore call std::result::Result<types::date::Date, exception_private::RunError> --
            // TODO: triage
            date::from_ymd(
                i32::from(year),
                i32::from(parsed.month().unwrap_or(1)),
                i32::from(parsed.day().unwrap_or(1)),
            )
            .map(|date| date.0),
        )
    }
}

/// A `%z` token, with separator validation deferred until the entire input matches.
struct ZoneToken {
    offset_seconds: i32,
    len: usize,
    colons_agree: bool,
    /// Shorter match to retry when the suffix needs the optional seconds.
    without_seconds: Option<usize>,
}

/// Matches whole-second offsets; fractional offsets remain unsupported.
fn offset_at(input: &str, require_colons: bool) -> Option<ZoneToken> {
    let bytes = input.as_bytes();
    if bytes.first() == Some(&b'Z') {
        return Some(ZoneToken {
            offset_seconds: 0,
            len: 1,
            colons_agree: true,
            without_seconds: None,
        });
    }
    let sign = match bytes.first()? {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let (hours, at) = two_digits(bytes, 1)?;
    let minute_colon = bytes.get(at) == Some(&b':');
    if require_colons && !minute_colon {
        return None;
    }
    let (minutes, minute_end) = colon_pair(bytes, at)?;
    if minutes > 59 {
        return None;
    }
    let second_colon = bytes.get(minute_end) == Some(&b':');
    let (seconds, len, colons_agree) = match colon_pair(bytes, minute_end) {
        Some((seconds, next)) if seconds <= 59 && (!require_colons || second_colon) => {
            (seconds, next, second_colon == minute_colon)
        }
        _ => (0, minute_end, true),
    };
    Some(ZoneToken {
        offset_seconds: sign * i32::try_from(hours * 3600 + minutes * 60 + seconds).ok()?,
        len,
        colons_agree,
        without_seconds: (len != minute_end).then_some(minute_end),
    })
}

/// Reads two ASCII decimal digits and the index just past them.
fn two_digits(bytes: &[u8], at: usize) -> Option<(u32, usize)> {
    let pair = bytes.get(at..at.checked_add(2)?)?;
    pair.iter()
        .all(u8::is_ascii_digit)
        .then(|| (u32::from(pair[0] - b'0') * 10 + u32::from(pair[1] - b'0'), at + 2))
}

/// Reads the optional colon and digit pair separating offset components.
fn colon_pair(bytes: &[u8], at: usize) -> Option<(u32, usize)> {
    two_digits(bytes, if bytes.get(at) == Some(&b':') { at + 1 } else { at })
}
