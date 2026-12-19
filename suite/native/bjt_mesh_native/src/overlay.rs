//! Streaming grayscale reduction. One borrowed source plane per call, with
//! the first plane copied into a private accumulator by the caller.

use super::{bjt_mesh_platform_supported, CAPACITY, LENGTH, NULL_POINTER, OK, OVERLAP, PANIC, PLATFORM};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

const BAD_MODE: i32 = 10;

#[no_mangle]
pub extern "C" fn bjt_overlay_abi_version() -> u32 {
    1
}

fn combine(
    src: &[u8], dst: &mut [u8], mode: u32, threshold: u8, background: u8, material: u8,
) {
    // Outside the loop so each contiguous zip can be vectorized independently.
    let pairs = dst.iter_mut().zip(src);
    match mode {
        0 => pairs.for_each(|(out, &v)| *out = (*out).max(v)),
        1 => pairs.for_each(|(out, &v)| *out = (*out).min(v)),
        2 => pairs.for_each(|(out, &v)| *out = out.saturating_add(v)),
        // For binary union the caller folds max (white) or min (black)
        // until the final plane. Never threshold an already recolored pixel.
        3 => pairs.for_each(|(out, &v)| {
            *out = if (*out).max(v) >= threshold { material } else { background };
        }),
        4 => pairs.for_each(|(out, &v)| {
            *out = if (*out).min(v) <= threshold { material } else { background };
        }),
        _ => unreachable!(),
    }
}

/// Reduce one equally sized 8-bit plane. Modes 0/1/2 are max/min/saturating
/// add. Modes 3/4 finalize a white/black binary union on the last plane.
///
/// # Safety
/// For the whole call, input must reference len immutable initialized bytes,
/// and output must reference capacity initialized exclusively writable bytes.
/// Both regions must be disjoint contiguous allocations. No pointer is kept.
#[no_mangle]
pub unsafe extern "C" fn bjt_overlay_reduce_u8(
    input: *const u8, len: usize, output: *mut u8, capacity: usize, mode: u32,
    threshold: u8, background: u8, material: u8,
) -> i32 {
    if bjt_mesh_platform_supported() == 0 {
        return PLATFORM;
    }
    if input.is_null() || output.is_null() {
        return NULL_POINTER;
    }
    if len == 0 || len > isize::MAX as usize {
        return LENGTH;
    }
    if len != capacity {
        return CAPACITY;
    }
    if mode > 4 {
        return BAD_MODE;
    }
    let Some(end) = (input as usize).checked_add(len) else { return LENGTH; };
    let Some(out_end) = (output as usize).checked_add(capacity) else { return LENGTH; };
    if (input as usize) < out_end && (output as usize) < end {
        return OVERLAP;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        combine(slice::from_raw_parts(input, len), slice::from_raw_parts_mut(output, capacity),
                mode, threshold, background, material);
    })) {
        Ok(()) => OK,
        Err(_) => PANIC,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_u8_pairs_and_both_threshold_equalities() {
        let left: Vec<_> = (0..=255).flat_map(|x| std::iter::repeat_n(x, 256)).collect();
        let right: Vec<_> = (0..=255).cycle().take(65_536).collect();
        for mode in 0..=4 {
            let mut dst = left.clone();
            let status = unsafe {
                bjt_overlay_reduce_u8(right.as_ptr(), right.len(), dst.as_mut_ptr(), dst.len(),
                                      mode, 127, 205, 17)
            };
            assert_eq!(status, OK);
            for ((&x, &y), value) in left.iter().zip(&right).zip(dst) {
                let expected = match mode {
                    0 => x.max(y),
                    1 => x.min(y),
                    2 => (u16::from(x) + u16::from(y)).min(255) as u8,
                    3 => if x >= 127 || y >= 127 { 17 } else { 205 },
                    _ => if x <= 127 || y <= 127 { 17 } else { 205 },
                };
                assert_eq!(value, expected);
            }
        }
    }

    #[test]
    fn reject_invalid_arguments_without_writes() {
        let input = [8_u8; 16];
        let mut out = [3_u8; 16];
        let ptr = out.as_mut_ptr();
        let call = |src, n, dst, capacity, mode| unsafe {
            bjt_overlay_reduce_u8(src, n, dst, capacity, mode, 0, 0, 255)
        };
        assert_eq!(call(std::ptr::null(), 16, ptr, 16, 0), NULL_POINTER);
        assert_eq!(call(input.as_ptr(), 16, std::ptr::null_mut(), 16, 0), NULL_POINTER);
        assert_eq!(call(input.as_ptr(), 0, ptr, 0, 0), LENGTH);
        assert_eq!(call(input.as_ptr(), usize::MAX, ptr, usize::MAX, 0), LENGTH);
        assert_eq!(call(usize::MAX as *const u8, 16, ptr, 16, 0), LENGTH);
        assert_eq!(call(input.as_ptr(), 16, usize::MAX as *mut u8, 16, 0), LENGTH);
        assert_eq!(call(input.as_ptr(), 16, ptr, 15, 0), CAPACITY);
        assert_eq!(call(input.as_ptr(), 16, ptr, 16, 5), BAD_MODE);
        assert_eq!(call(ptr, 15, ptr.wrapping_add(1), 15, 0), OVERLAP);
        assert_eq!(out, [3; 16]);
    }
}
