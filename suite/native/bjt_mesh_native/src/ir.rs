//! Optional IR parsing primitives. No file I/O, job decisions or retained pointers.
//! A declined call tells Python to run the original parser on the same bytes.

use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

const MAX_INPUT: usize = 32 * 1024 * 1024;
const MAX_WORDS: usize = 262_144;
const MAX_LINE: usize = 65_536;
const DECLINED: i32 = -1;

#[no_mangle]
pub extern "C" fn bjt_ir_abi_version() -> u32 {
    u32::from(cfg!(all(target_endian = "little", target_pointer_width = "64")))
}

fn digits(bytes: &[u8]) -> Option<u64> {
    let mut value = 0;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value * 10 + u64::from(byte - b'0');
    }
    Some(value)
}

fn timestamp(raw: &[u8]) -> Option<u64> {
    // Only the two exact, zero-padded ASCII formats and 1..=6 fractional
    // digits. Python datetime still validates the calendar and time ranges.
    if !matches!(raw.len(), 19 | 21..=26)
        || raw[10] != b' ' || raw[13] != b':' || raw[16] != b':' {
        return None;
    }
    let (year, month, day) = if raw[2] == b'/' && raw[5] == b'/' {
        (digits(&raw[6..10])?, digits(&raw[..2])?, digits(&raw[3..5])?)
    } else if raw[4] == b'-' && raw[7] == b'-' {
        (digits(&raw[..4])?, digits(&raw[5..7])?, digits(&raw[8..10])?)
    } else {
        return None;
    };
    let hour = digits(&raw[11..13])?;
    let minute = digits(&raw[14..16])?;
    let second = digits(&raw[17..19])?;
    let micros = if raw.len() == 19 {
        0
    } else if raw[19] == b'.' {
        digits(&raw[20..])? * 10_u64.pow((26 - raw.len()) as u32)
    } else {
        return None;
    };
    // Reject out-of-range values before packing: no carry into another field.
    if year == 0 || !(1..=12).contains(&month) || !(1..=31).contains(&day)
        || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    Some(year << 46 | month << 42 | day << 37 | hour << 32
        | minute << 26 | second << 20 | micros)
}

/// Return packed fields or zero to request Python's full strptime semantics.
///
/// # Safety
/// The caller must keep len bytes in one readable, immutable allocation alive
/// for the call. Interior NUL bytes do not terminate the input.
#[no_mangle]
pub unsafe extern "C" fn bjt_ir_record_time(input: *const u8, len: usize) -> u64 {
    if input.is_null() || !(19..=26).contains(&len)
        || (input as usize).checked_add(len).is_none() {
        return 0;
    }
    catch_unwind(|| timestamp(unsafe { slice::from_raw_parts(input, len) }))
        .ok().flatten().unwrap_or(0)
}

fn scan<const LOG: bool>(data: &[u8], out: &mut [u32]) -> Option<i32> {
    let (mut start, mut used) = (0, 0);
    let (mut auto, mut quoted) = (false, false);
    for (index, &byte) in data.iter().enumerate() {
        // Decline the entire scan, even for a late violation. Python must
        // still expose an earlier disabled sensor row before any later error.
        if index - start > MAX_LINE {
            return None;
        }
        if LOG {
            if byte == b'A' && data[index..].starts_with(b"AUTO") {
                auto = true;
            }
        } else if byte == b'"' {
            quoted = !quoted;
        }
        if byte != b'\n' || quoted {
            continue;
        }
        if !LOG || auto {
            if LOG {
                *out.get_mut(used)? = start as u32;
                used += 1;
            }
            *out.get_mut(used)? = index as u32;
            used += 1;
        }
        start = index + 1;
        auto = false;
    }
    if LOG && data.len() - start > MAX_LINE {
        return None;
    }
    Some(used as i32)
}

unsafe fn checked_scan<const LOG: bool>(
    input: *const u8, len: usize, output: *mut u32, capacity: usize,
) -> i32 {
    if input.is_null() || output.is_null() || len > MAX_INPUT || capacity > MAX_WORDS
        || (output as usize) % align_of::<u32>() != 0 {
        return DECLINED;
    }
    // The caps bound slice lengths below isize::MAX and indices below u32::MAX.
    let Some(bytes) = capacity.checked_mul(size_of::<u32>()) else { return DECLINED; };
    let Some(end) = (input as usize).checked_add(len) else { return DECLINED; };
    let Some(out_end) = (output as usize).checked_add(bytes) else { return DECLINED; };
    if (input as usize) < out_end && (output as usize) < end {
        return DECLINED;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe {
        scan::<LOG>(slice::from_raw_parts(input, len), slice::from_raw_parts_mut(output, capacity))
    })).ok().flatten().unwrap_or(DECLINED)
}

/// Emit pairs of [start, newline) offsets for complete lines containing AUTO.
/// Returns word count, or -1 to discard all output and use Python.
///
/// # Safety
/// Input must be len immutable readable bytes. Output must be capacity
/// initialized, exclusively writable u32s. Keep both disjoint allocations alive.
#[no_mangle]
pub unsafe extern "C" fn bjt_ir_log_spans(
    input: *const u8, len: usize, output: *mut u32, capacity: usize,
) -> i32 {
    unsafe { checked_scan::<true>(input, len, output, capacity) }
}

/// Emit newline offsets outside double quotes. Same return contract as logs.
///
/// # Safety
/// The input/output allocation and exclusivity requirements of bjt_ir_log_spans apply.
#[no_mangle]
pub unsafe extern "C" fn bjt_ir_csv_ends(
    input: *const u8, len: usize, output: *mut u32, capacity: usize,
) -> i32 {
    unsafe { checked_scan::<false>(input, len, output, capacity) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_fields_and_declines() {
        let fields = (2024 << 46) | (2 << 42) | (29 << 37) | (23 << 32)
            | (59 << 26) | (58 << 20);
        assert_eq!(timestamp(b"02/29/2024 23:59:58"), Some(fields));
        assert_eq!(timestamp(b"2024-02-29 23:59:58.1"), Some(fields | 100_000));
        assert_eq!(timestamp(b"02/29/2024 23:59:58.000001"), Some(fields | 1));
        for bad in ["", "2/29/2024 23:59:58", "2024-02-29T23:59:58", "2024-02-29 23:59:58.",
            "2024-02-29 23:59:58.1234567", "2024-02-29 23:59:99", "2024-19-29 23:59:58",
            "2024-02-29 99:59:58", "2024-02-29 23:99:58", "2024-02-29 23:59:58.\0"] {
            assert_eq!(timestamp(bad.as_bytes()), None);
        }
    }

    #[test]
    fn log_offsets_skip_incomplete_and_unrelated_lines() {
        let mut out = [0; 4];
        assert_eq!(scan::<true>(b"\nAU\nTO\nAUTO\r\nzAUTO\nAUTO", &mut out), Some(4));
        assert_eq!(out, [7, 12, 13, 18]);
        assert_eq!(scan::<true>(b"AUTO\nAUTO\n", &mut out[..3]), None);
    }

    #[test]
    fn csv_quoted_newlines_and_limits() {
        let mut out = [0; 2];
        assert_eq!(scan::<false>(b"a\n\"x\"\"\ny\"\r\n\"z\n", &mut out), Some(2));
        assert_eq!(out, [1, 10]);
        assert_eq!(scan::<false>(b"\n\n\n", &mut out), None);
        assert_eq!(scan::<false>(&vec![b'x'; MAX_LINE + 1], &mut out), Some(0));
        assert_eq!(scan::<false>(&vec![b'x'; MAX_LINE + 2], &mut out), None);
    }

    #[test]
    fn enforce_every_log_length_including_partial_and_non_auto() {
        let mut out = [0; 2];
        let mut data = vec![b'x'; MAX_LINE];
        assert_eq!(scan::<true>(&data, &mut out), Some(0));
        data.push(b'x');
        assert_eq!(scan::<true>(&data, &mut out), None);
        data.push(b'\n');
        assert_eq!(scan::<true>(&data, &mut out), None);
        data.remove(0);
        assert_eq!(scan::<true>(&data, &mut out), Some(0));
    }

    #[test]
    fn ffi_rejects_invalid_buffers_before_access() {
        let mut out = [0_u32; 8];
        let ptr = out.as_mut_ptr();
        let data = b"x\n".as_ptr();
        unsafe {
            assert_eq!(bjt_ir_record_time(std::ptr::null(), 19), 0);
            assert_eq!(bjt_ir_record_time(usize::MAX as *const u8, 19), 0);
            assert_eq!(bjt_ir_log_spans(data, usize::MAX, ptr, 8), DECLINED);
            assert_eq!(bjt_ir_csv_ends(data, 2, ptr, usize::MAX), DECLINED);
            assert_eq!(bjt_ir_log_spans(data, 2, std::ptr::null_mut(), 8), DECLINED);
            assert_eq!(bjt_ir_csv_ends(ptr.cast(), 2, ptr, 8), DECLINED);
            assert_eq!(bjt_ir_log_spans(data, 2, ptr.cast::<u8>().add(1).cast(), 1), DECLINED);
            assert_eq!(bjt_ir_csv_ends(data, 2, ptr, 8), 1);
            assert_eq!(out[0], 1);
        }
    }
}
