//! IR slice ABI v1. Immutable encoded scanlines and half-open ROI spans.
//! PNG data is already inflated, including one filter byte per row.
//! BMP starts at the first stored row. No host pointers survive a call.
use std::{panic::catch_unwind, slice};

#[no_mangle]
pub extern "C" fn bjt_slice_abi_version() -> u32 {
    u32::from(cfg!(all(target_endian = "little", target_pointer_width = "64")))
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let da = b as i32 - c as i32;
    let db = a as i32 - c as i32;
    let dc = (da + db).abs();
    if da.abs() <= db.abs().min(dc) { a } else if db.abs() <= dc { b } else { c }
}

fn restore(filter: u8, row: &mut [u8], prev: &[u8], step: usize) -> Option<()> {
    match filter {
        0 => (),
        1 => for i in step..row.len() { row[i] = row[i].wrapping_add(row[i-step]); },
        2 => for (v, &b) in row.iter_mut().zip(prev) { *v = v.wrapping_add(b); },
        3 | 4 => for i in 0..row.len() {
            let (a, c) = if i < step { (0, 0) } else { (row[i-step], prev[i-step]) };
            let b = prev[i];
            let dx = if filter == 3 { ((u16::from(a) + u16::from(b)) >> 1) as u8 }
                     else { paeth(a, b, c) };
            row[i] = row[i].wrapping_add(dx);
        },
        _ => return None,
    }
    Some(())
}

#[inline]
fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((19595 * r as u32 + 38470 * g as u32 + 7471 * b as u32 + 32768) >> 16) as u8
}

// [whole above threshold, central above threshold, central sum, central pixel count]
fn aggregate(data: &[u8], spans: &[u32], w: usize, h: usize, mode: u32,
             flip: bool, invert: bool, threshold: u8) -> Option<[u64; 4]> {
    if w == 0 || h == 0 || w.checked_mul(h)? > 120_000_000 || h > 1_000_000
        || spans.len() != h*2 { return None; }
    // PNG: 1 L, 2 LA, 3 RGB, 4 RGBA, 5 1-bit. BMP: 11 L, 13 BGR,
    // 14 BGRX, 15 1-bit. 21 is a tightly packed grayscale plane.
    let channels = match mode {
        1 | 5 | 11 | 15 | 21 => 1, 2 => 2, 3 | 13 => 3, 4 | 14 => 4, _ => return None,
    };
    let png = mode <= 5;
    let bytes = if matches!(mode, 5 | 15) { w.div_ceil(8) } else { w * channels };
    let stride = if png { bytes+1 } else if mode == 21 { bytes } else { bytes.div_ceil(4)*4 };
    if data.len() != h.checked_mul(stride)? || bytes > 16*1024*1024 { return None; }
    let mut cur = vec![0; if png {bytes} else {0}];
    let mut prev = vec![0; cur.len()];
    let mut out = [0u64;4];
    let xor = if invert {255} else {0};
    for (i, src) in data.chunks_exact(stride).enumerate() {
        let y = if flip { h-1-i } else { i };
        let (left,right) = (spans[2*y] as usize, spans[2*y+1] as usize);
        if left > right || right > w { return None; }
        out[3] += (right-left) as u64;
        let row = if png {
            cur.copy_from_slice(&src[1..]);
            restore(src[0], &mut cur, &prev, channels)?;
            std::mem::swap(&mut prev, &mut cur);
            &prev[..]
        } else { &src[..bytes] };
        // Splitting the three disjoint spans keeps the L path vectorizable.
        if matches!(mode, 1 | 11 | 21) {
            let count = |s: &[u8]| s.iter().map(|&v| u64::from((v ^ xor) > threshold)).sum::<u64>();
            let (mut hits,mut sum) = (0u64,0u64);
            for &v in &row[left..right] {
                let value = v ^ xor;
                hits += u64::from(value > threshold);
                sum += value as u64;
            }
            out[0] += count(&row[..left]) + hits + count(&row[right..]);
            out[1] += hits;
            out[2] += sum;
            continue;
        }
        for x in 0..w {
            let j = x * channels;
            let value = match mode {
                2 => row[j],
                3 | 4 => luma(row[j], row[j+1], row[j+2]),
                13 | 14 => luma(row[j+2], row[j+1], row[j]),
                5 | 15 => if row[x/8] & (128 >> (x%8)) == 0 {0} else {255},
                _ => return None,
            } ^ xor;
            let value = if mode == 2 || mode == 4 {
                (value as u16 * row[j+channels-1] as u16 / 255) as u8
            } else { value };
            let hit = u64::from(value > threshold);
            out[0] += hit;
            if x >= left && x < right {
                out[1] += hit;
                out[2] += value as u64;
            }
        }
    }
    Some(out)
}

/// # Safety
/// Caller owns readable data and span buffers (two u32 per row), and a
/// separate aligned writable output of four u64, for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn bjt_slice_measure(input: *const u8, len: usize,
        spans: *const u32, n: usize, width: u32, height: u32, mode: u32,
        flip: u8, invert: u8, threshold: u8, result: *mut u64) -> i32 {
    if bjt_slice_abi_version() != 1 || len == 0 || len > 256*1024*1024
        || n == 0 || n > 2_000_000 || n != height as usize * 2
        || input.is_null() || spans.is_null() || result.is_null()
        || spans as usize % 4 != 0 || result as usize % 8 != 0
        || flip > 1 || invert > 1 || threshold == 255 { return -1; }
    let dst = result as usize;
    let Some(end) = dst.checked_add(32) else {return -1;};
    for (ptr, size) in [(input as usize, len), (spans as usize, n*4)] {
        let Some(limit) = ptr.checked_add(size) else {return -1;};
        if ptr < end && dst < limit {return -1;}
    }
    let measured = catch_unwind(|| aggregate(unsafe {slice::from_raw_parts(input,len)},
        unsafe {slice::from_raw_parts(spans,n)}, width as usize, height as usize,
        mode, flip != 0, invert != 0, threshold));
    if let Ok(Some(values)) = measured {
        unsafe {result.copy_from_nonoverlapping(values.as_ptr(),4);}
        0
    } else { -1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_filters_and_threshold() {
        for (f,encoded) in [(0,[15,40]), (1,[15,25]), (2,[5,20]), (3,[10,23]), (4,[5,20])] {
            let data = [0,10,20,f,encoded[0],encoded[1]];
            assert_eq!(aggregate(&data,&[0,1,1,2],2,2,1,false,false,15),Some([2,1,50,2]));
        }
        assert!(aggregate(&[5,42],&[0,1],1,1,1,false,false,0).is_none());
    }
    #[test]
    fn bmp_and_alpha() {
        assert_eq!(aggregate(&[0,0,255,0, 0,255,0,0],&[0,1,0,0],1,2,13,true,false,76),
            Some([1,1,150,1]));
        assert_eq!(aggregate(&[0,255,0,0,128],&[0,1],1,1,4,false,true,89),Some([0,0,89,1]));
        assert_eq!(aggregate(&[0,0xa0],&[1,3],3,1,5,false,false,0),Some([2,1,255,2]));
    }
    #[test]
    fn rejects_invalid_buffers() {
        let mut out = [42u64;4];
        let spans = [0u32,2];
        let data = [0u8,12];
        unsafe {
            assert_eq!(bjt_slice_measure(data.as_ptr(),2,spans.as_ptr(),2,1,1,1,0,0,0,out.as_mut_ptr()),-1);
            assert_eq!(bjt_slice_measure(std::ptr::null(),2,spans.as_ptr(),2,1,1,1,0,0,0,out.as_mut_ptr()),-1);
            assert_eq!(bjt_slice_measure(data.as_ptr(),2,spans.as_ptr(),2,1,1,1,0,0,0,data.as_ptr() as *mut u64),-1);
        }
        assert_eq!(out,[42;4]);
    }
}
