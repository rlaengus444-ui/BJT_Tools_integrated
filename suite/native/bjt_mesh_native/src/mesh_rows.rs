//! Construct exactly the rows and bucket IDs used by _bjt_edges_and_buckets.
//! Input words are STL vertex bits after the caller normalizes signed zero.

use super::{bjt_mesh_platform_supported, EdgeRow, ALIGNMENT, CAPACITY, LENGTH, NULL_POINTER,
            OK, OVERLAP, PANIC, PLATFORM};
use std::mem::{align_of, size_of, MaybeUninit};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

type Triangle = [[u32; 3]; 3];
const BAD_MASK: i32 = 11;

#[no_mangle]
pub extern "C" fn bjt_mesh_edge_rows_abi_version() -> u32 {
    1
}

fn contact(u: [f64; 3], v: [f64; 3], w: [f64; 3]) -> i32 {
    // Original triangle order matters. Only the key uses sorted endpoints.
    let d = [v[0] - u[0], v[1] - u[1], v[2] - u[2]];
    let t = [w[0] - u[0], w[1] - u[1], w[2] - u[2]];
    let mut axis = None;
    for (k, &value) in d.iter().enumerate() {
        if value != 0.0 {
            if axis.is_some() {
                return 0;
            }
            axis = Some(k);
        }
    }
    let Some(axis) = axis else { return 0; };
    let mut ray = None;
    for (k, &value) in t.iter().enumerate() {
        if k != axis && value != 0.0 {
            if ray.is_some() {
                return 0;
            }
            ray = Some(k);
        }
    }
    let Some(ray) = ray else { return 0; };
    // Only this component of np.cross(d, t) enters the contact code.
    let normal_axis = 3 - axis - ray;
    let i = (normal_axis + 1) % 3;
    let j = (normal_axis + 2) % 3;
    let product = t[ray] * (d[i] * t[j] - d[j] * t[i]);
    if product == 0.0 {
        return 0;
    }
    let code = 2 * ray as i32 + if t[ray] > 0.0 { 1 } else { 2 };
    if product > 0.0 { code } else { -code }
}

fn bucket(lo: [u32; 3], hi: [u32; 3], mask: u32) -> u16 {
    let mut h = 1_469_598_103_934_665_603_u64;
    for word in lo.into_iter().chain(hi) {
        h = (h ^ u64::from(word)).wrapping_mul(1_099_511_628_211);
    }
    h ^= h >> 32;
    h = h.wrapping_mul(0xd6e8_feb8_6659_fd93);
    h ^= h >> 32;
    (h & u64::from(mask)) as u16
}

fn build(
    triangles: &[Triangle], rows: &mut [MaybeUninit<EdgeRow>],
    buckets: &mut [MaybeUninit<u16>], mask: u32,
) {
    for (i, triangle) in triangles.iter().enumerate() {
        let xyz = triangle.map(|point| point.map(|v| f64::from(f32::from_bits(v))));
        for edge in 0..3 {
            let next = (edge + 1) % 3;
            let (a, b) = (triangle[edge], triangle[next]);
            let (lo, hi, direction) = if a < b { (a, b, 1) } else { (b, a, -1) };
            let code = contact(xyz[edge], xyz[next], xyz[(edge + 2) % 3]);
            let index = 3 * i + edge;
            rows[index].write(EdgeRow {
                p0: lo[0], p1: lo[1], p2: lo[2], p3: hi[0], p4: hi[1], p5: hi[2],
                direction, contact: code,
            });
            buckets[index].write(bucket(lo, hi, mask));
        }
    }
}

fn region<T>(ptr: *const T, count: usize) -> Result<(usize, usize), i32> {
    if ptr.is_null() {
        return Err(NULL_POINTER);
    }
    let start = ptr as usize;
    if start % align_of::<T>() != 0 {
        return Err(ALIGNMENT);
    }
    let bytes = count.checked_mul(size_of::<T>()).ok_or(LENGTH)?;
    if bytes > isize::MAX as usize {
        return Err(LENGTH);
    }
    Ok((start, start.checked_add(bytes).ok_or(LENGTH)?))
}

fn overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Build one EdgeRow and one bucket ID per directed edge.
///
/// # Safety
/// Input must be count initialized immutable triangles. Output capacities are
/// in elements, with three elements per triangle. Both output buffers must be
/// exclusively writable and may be uninitialized. Keep all three disjoint,
/// contiguous allocations alive for the call. Only consume output on success.
#[no_mangle]
pub unsafe extern "C" fn bjt_mesh_build_edge_rows(
    input: *const Triangle, count: usize, rows: *mut MaybeUninit<EdgeRow>,
    row_count: usize, buckets: *mut MaybeUninit<u16>, bucket_count: usize, mask: u32,
) -> i32 {
    if bjt_mesh_platform_supported() == 0 {
        return PLATFORM;
    }
    if mask > 255 {
        return BAD_MASK;
    }
    let Some(needed) = count.checked_mul(3) else { return LENGTH; };
    if count == 0 || row_count != needed || bucket_count != needed {
        return CAPACITY;
    }
    let ranges = (region(input, count), region(rows.cast_const(), needed),
                  region(buckets.cast_const(), needed));
    let (a, b, c) = match ranges {
        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => return e,
    };
    if overlap(a, b) || overlap(a, c) || overlap(b, c) {
        return OVERLAP;
    }
    match catch_unwind(AssertUnwindSafe(|| unsafe {
        build(slice::from_raw_parts(input, count), slice::from_raw_parts_mut(rows, needed),
              slice::from_raw_parts_mut(buckets, needed), mask);
    })) {
        Ok(()) => OK,
        Err(_) => PANIC,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_orientation_and_special_hash_seed() {
        let x = [1.0f32.to_bits(), 0, 0];
        let y = [0, 1.0f32.to_bits(), 0];
        let data = [[[0; 3], x, y], [x, [0; 3], y], [[0; 3]; 3]];
        let mut rows = [MaybeUninit::uninit(); 9];
        let mut ids = [MaybeUninit::uninit(); 9];
        unsafe {
            assert_eq!(bjt_mesh_build_edge_rows(data.as_ptr(), 3, rows.as_mut_ptr(), 9,
                                                ids.as_mut_ptr(), 9, 255), OK);
            let a = rows[0].assume_init();
            let b = rows[3].assume_init();
            let c = rows[6].assume_init();
            assert_eq!((a.p3, a.direction, a.contact), (x[0], 1, 3));
            assert_eq!((b.p3, b.direction, b.contact), (x[0], -1, -3));
            assert_eq!((c.direction, c.contact), (-1, 0));
            assert_eq!((ids[0].assume_init(), ids[3].assume_init()), (155, 155));
        }
    }

    #[test]
    fn invalid_alignment_capacities_and_overlaps() {
        let input = [[0_u32; 3]; 3];
        let src = &input as *const Triangle;
        let mut out = [MaybeUninit::uninit(); 3];
        let mut ids = [MaybeUninit::new(123_u16); 3];
        let (rows, buckets) = (out.as_mut_ptr(), ids.as_mut_ptr());
        unsafe {
            let call = |ptr, n, r, rc, b, bc, mask| bjt_mesh_build_edge_rows(ptr, n, r, rc, b, bc, mask);
            assert_eq!(call(src, 1, rows, 3, buckets, 3, 256), BAD_MASK);
            assert_eq!(call(src, usize::MAX, rows, 3, buckets, 3, 0), LENGTH);
            assert_eq!(call(src, 1, rows, 2, buckets, 3, 0), CAPACITY);
            assert_eq!(call(src, 1, rows, 3, buckets, 2, 0), CAPACITY);
            assert_eq!(call(std::ptr::null(), 1, rows, 3, buckets, 3, 0), NULL_POINTER);
            assert_eq!(call(src, 1, std::ptr::null_mut(), 3, buckets, 3, 0), NULL_POINTER);
            assert_eq!(call(src, 1, rows, 3, std::ptr::null_mut(), 3, 0), NULL_POINTER);
            assert_eq!(call(src, 1, rows, 3, rows.cast(), 3, 0), OVERLAP);
            assert_eq!(call(rows.cast(), 1, rows, 3, buckets, 3, 0), OVERLAP);
            assert_eq!(call(src, 1, rows, 3, src.cast_mut().cast(), 3, 0), OVERLAP);
            assert_eq!(call(src, 1, rows.cast::<u8>().add(1).cast(), 3, buckets, 3, 0), ALIGNMENT);
            assert_eq!(call(src, 1, rows, 3, buckets.cast::<u8>().add(1).cast(), 3, 0), ALIGNMENT);
            assert_eq!(ids[0].assume_init(), 123);
        }
    }
}
