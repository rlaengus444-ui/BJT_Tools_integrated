//! Windows x64, rustc 1.99.1. Run build_sem_grid.ps1 from any directory.
//! No allocator, OS imports or dynamic runtime dependencies.
#![no_std]

// MSVC floating point marker for DLLs with no C runtime.
#[no_mangle]
pub static _fltused: i32 = 0x9875;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { loop { core::hint::spin_loop() } }

#[no_mangle]
pub extern "C" fn sem_grid_abi() -> u32 { 7 }

/// # Safety
/// Both pointers must identify 256 readable, aligned f64 elements until return.
/// Positive result packs two ordered bin indices as hi-byte / lo-byte.
/// A negative code requests the original Python loop (including numeric ties).
#[no_mangle]
pub unsafe extern "C" fn sem_otsu256(cdf: *const f64, moment: *const f64, len: usize) -> i32 {
    if len != 256 || cdf.is_null() || moment.is_null()
        || !cdf.is_aligned() || !moment.is_aligned() { return -1; }
    let w = unsafe { &*(cdf as *const [f64; 256]) };
    let m = unsafe { &*(moment as *const [f64; 256]) };
    let total = m[255];
    let mut best = -1.0;
    let mut second = -1.0;
    let mut pair = -1;
    const MIN: f64 = 1e-5;
    for a in 1..254 {
        if w[a] <= MIN { continue; }
        // Identical plateaus have identical scores. Visit only the first bin.
        if a > 1 && w[a] == w[a-1] && m[a] == m[a-1] { continue; }
        let d0 = m[a] / w[a] - total;
        let first = w[a] * (d0*d0);
        for b in a+1..255 {
            let w1 = w[b] - w[a];
            let w2 = 1.0 - w[b];
            if w1 <= MIN || w2 <= MIN { continue; }
            if w[b] == w[b-1] && m[b] == m[b-1] { continue; }
            let d1 = (m[b] - m[a]) / w1 - total;
            let d2 = (total - m[b]) / w2 - total;
            let score = first + w1 * (d1*d1) + w2 * (d2*d2);
            if score > best {
                second = best;
                best = score;
                pair = (a*256+b) as i32;
            } else if score > second {
                second = score;
            }
        }
    }
    if best-second < 1e-8 { return -2; }
    pair
}

// Calculate all five NLM strengths together on one 128 by 48 tile.
// The source includes a 10-pixel reflected halo on each side. Every
// unordered pair of centers has just one SSD and contributes to both sums.
use core::arch::x86_64::*;

const W: usize = 128;
const H: usize = 48;
const P: usize = W + 20;
const S: usize = W + 14;
const MUL: u32 = 2147483647 / (225 * 255);

/// # Safety
/// AVX2 is required. All buffers are distinct and fully owned by the caller.
/// src: (68,148) u8, lut: (768,8) i32, sums: (62,142,2,8) i32, zeroed,
/// dst: (5,48,128) u8. The checked Python wrapper fixes all four shapes.
#[target_feature(enable="avx2")]
#[no_mangle]
pub unsafe extern "C" fn sem_nlm5(src: *const u8, lut: *const i32, sums: *mut i32, dst: *mut u8) -> i32 {
    if src.is_null() || lut.is_null() || sums.is_null() || dst.is_null()
        || !lut.is_aligned() || !sums.is_aligned() {return -1;}
    // Each offset initializes n+6 entries before the first read, with n+6 <= P.
    let mut store = core::mem::MaybeUninit::<[i32; P]>::uninit();
    let columns = store.as_mut_ptr().cast::<i32>();
    for dy in 0..=7usize {
        for d in (if dy == 0 {8} else {0})..=14usize {
            // The second center is (dx,dy) away with dx = d - 7.
            // Position numbers in src are 3 greater than in the sums buffer.
            let step = dy * P + d - 7;
            let jump = dy * S + d - 7;
            let left = 14 - d.max(7);
            let n = W + d.abs_diff(7);
            // Include the three columns on each side of the 7x7 patch.
            for y in (7-dy)..(7+H) {
                let top = y*P + left;
                if y == 7-dy {
                    for j in 0..n+6 {
                        let mut all = 0i32;
                        for k in 0..7 {
                            let a = top + k*P + j;
                            let v = *src.add(a) as i32 - *src.add(a+step) as i32;
                            all += v*v;
                        }
                        *columns.add(j) = all;
                    }
                } else {
                    for j in 0..n+6 {
                        let a = top - P + j;
                        let b = a + 7*P;
                        let old = *src.add(a) as i32 - *src.add(a+step) as i32;
                        let new = *src.add(b) as i32 - *src.add(b+step) as i32;
                        *columns.add(j) += new*new - old*old;
                    }
                }
                let mut window = *columns+*columns.add(1)+*columns.add(2)+*columns.add(3)+*columns.add(4)+*columns.add(5);
                for j in 0..n {
                    window += *columns.add(j+6);
                    let bin = (window as usize) >> 6;
                    window -= *columns.add(j);
                    if bin >= 768 { continue; }
                    let weights = _mm256_loadu_si256(lut.add(bin*8).cast());
                    let pixel = top+3*P+3+j;
                    let first = sums.add((y*S+left+j)*16);
                    let second = first.add(jump*16);
                    let v1 = _mm256_set1_epi32(*src.add(pixel+step) as i32);
                    let v2 = _mm256_set1_epi32(*src.add(pixel) as i32);
                    for (p, value) in [(first,v1),(second,v2)] {
                        let total = _mm256_add_epi32(_mm256_loadu_si256(p.cast()),weights);
                        let scaled = _mm256_mullo_epi32(value,weights);
                        let numer = _mm256_add_epi32(_mm256_loadu_si256(p.add(8).cast()),scaled);
                        _mm256_storeu_si256(p.cast(),total);
                        _mm256_storeu_si256(p.add(8).cast(),numer);
                    }
                }
            }
        }
    }
    // Center weight is constant. Nonnegative sums at all 225 offsets fit i32.
    for y in 0..H {
        for x in 0..W {
            let center = *src.add((y+10)*P+x+10) as u32;
            let p = sums.add(((y+7)*S+x+7)*16);
            for k in 0..5 {
                let total = (*p.add(k) as u32).wrapping_add(MUL);
                if total == 0 {return -1;}
                let value = (*p.add(8+k) as u32).wrapping_add(center*MUL);
                *dst.add((k*H+y)*W+x) = (value.wrapping_add(total/2) / total) as u8;
            }
        }
    }
    1
}

/// # Safety
/// All four input planes are finite contiguous f32 slices of length n.
/// Lower and upper bounds are guide extrema in [0,255]. dst is an exclusive
/// n-byte output. AVX2 is required. Multiplication and addition must not fuse.
#[target_feature(enable="avx2")]
#[no_mangle]
pub unsafe extern "C" fn sem_render(base:*const f32, delta:*const f32, low:*const f32, high:*const f32,
        dst:*mut u8,n:usize,amount:f32)->i32 {
    if n==0 || n>12_000_000 || n%8!=0 || base.is_null() || delta.is_null() ||
       low.is_null() || high.is_null() || dst.is_null(){return -1;}
    let coeff=_mm256_set1_ps(amount);
    let mut i=0;
    while i<n {
        let scaled=_mm256_mul_ps(_mm256_loadu_ps(delta.add(i)),coeff);
        let v=_mm256_add_ps(_mm256_loadu_ps(base.add(i)),scaled);
        let clipped=_mm256_min_ps(_mm256_max_ps(v,_mm256_loadu_ps(low.add(i))),_mm256_loadu_ps(high.add(i)));
        let iv=_mm256_cvtps_epi32(clipped);
        let halves=_mm_packs_epi32(_mm256_castsi256_si128(iv),_mm256_extracti128_si256::<1>(iv));
        let bytes=_mm_packus_epi16(halves,halves);
        _mm_storel_epi64(dst.add(i).cast(),bytes);
        i+=8;
    }
    1
}

/// Render the six sharpening levels with one read of the four planes.
/// # Safety
/// As for sem_render, but dst must point to 6*n exclusive bytes in level order.
/// The coefficient order is part of ABI 3. Rust does not contract mul + add.
#[target_feature(enable="avx2")]
#[no_mangle]
pub unsafe extern "C" fn sem_render6(base:*const f32, delta:*const f32, low:*const f32,
        high:*const f32, dst:*mut u8, n:usize) -> i32 {
    if n==0 || n>2_000_000 || n%16!=0 || base.is_null() || delta.is_null()
        || low.is_null() || high.is_null() || dst.is_null() {return -1;}
    let mut i=0;
    while i<n {
        let b0=_mm256_loadu_ps(base.add(i));
        let b1=_mm256_loadu_ps(base.add(i+8));
        let d0=_mm256_loadu_ps(delta.add(i));
        let d1=_mm256_loadu_ps(delta.add(i+8));
        let l0=_mm256_loadu_ps(low.add(i));
        let l1=_mm256_loadu_ps(low.add(i+8));
        let h0=_mm256_loadu_ps(high.add(i));
        let h1=_mm256_loadu_ps(high.add(i+8));
        macro_rules! level {
            ($off:expr,$f:expr) => {{
                let coeff=_mm256_set1_ps($f);
                let x=_mm256_add_ps(b0,_mm256_mul_ps(d0,coeff));
                let y=_mm256_add_ps(b1,_mm256_mul_ps(d1,coeff));
                let a=_mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(x,l0),h0));
                let b=_mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(y,l1),h1));
                let halves=_mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(a,b));
                let bytes=_mm_packus_epi16(_mm256_castsi256_si128(halves),_mm256_extracti128_si256::<1>(halves));
                _mm_storeu_si128(dst.add(i+$off*n).cast(),bytes);
            }}
        }
        level!(0,0.0);
        level!(1,0.2);
        level!(2,0.4);
        level!(3,0.6);
        level!(4,0.8);
        level!(5,1.0);
        i+=16;
    }
    1
}

/// Compute both unscaled Sobel numerators in one traversal. Match OpenCV
// Eight adjacent derivative pairs. Rows a, b and c include a one-pixel halo.
#[inline(always)]
unsafe fn eight_sobel(a:*const f32,b:*const f32,c:*const f32,x:*mut f32,y:*mut f32) {
    let scale=_mm256_set1_ps(0.125);
    let al=_mm256_loadu_ps(a.sub(1));
    let am=_mm256_loadu_ps(a);
    let ar=_mm256_loadu_ps(a.add(1));
    let bl=_mm256_loadu_ps(b.sub(1));
    let br=_mm256_loadu_ps(b.add(1));
    let cl=_mm256_loadu_ps(c.sub(1));
    let cm=_mm256_loadu_ps(c);
    let cr=_mm256_loadu_ps(c.add(1));
    let sides=_mm256_add_ps(_mm256_sub_ps(ar,al),_mm256_sub_ps(cr,cl));
    let md=_mm256_sub_ps(br,bl);
    let gx=_mm256_add_ps(sides,_mm256_add_ps(md,md));
    let up=_mm256_add_ps(_mm256_add_ps(al,ar),_mm256_add_ps(am,am));
    let down=_mm256_add_ps(_mm256_add_ps(cl,cr),_mm256_add_ps(cm,cm));
    _mm256_storeu_ps(x,_mm256_mul_ps(gx,scale));
    _mm256_storeu_ps(y,_mm256_mul_ps(_mm256_sub_ps(down,up),scale));
}

/// CV_32F, ksize=3, scale=1/8, BORDER_REFLECT_101. Preserve rounding by
/// adding symmetric neighbours first. Magnitude stays on the full OpenCV grid.
/// # Safety
/// src, dx and dy must be aligned, disjoint planes of h*w f32 elements.
#[target_feature(enable="avx2")]
#[no_mangle]
pub unsafe extern "C" fn sem_sobel(src:*const f32, dx:*mut f32, dy:*mut f32,
        h:usize,w:usize) -> i32 {
    if h<3 || w<10 || h>2_000_000 || w>2_000_000 || h*w>2_000_000 ||
       src.is_null() || dx.is_null() || dy.is_null() ||
       !src.is_aligned() || !dx.is_aligned() || !dy.is_aligned() {return -1;}
    let mut i=0;
    while i<h {
        let a=src.add(if i==0 {w} else {(i-1)*w});
        let b=src.add(i*w);
        let c=src.add(if i==h-1 {(i-1)*w} else {(i+1)*w});
        let x=dx.add(i*w);
        let y=dy.add(i*w);
        // Left and right columns see the same neighbour on both sides.
        *x=0.0;
        *y=((*c.add(1)+*c)-(*a.add(1)+*a))*0.25;
        *x.add(w-1)=0.0;
        *y.add(w-1)=((*c.add(w-2)+*c.add(w-1))-(*a.add(w-2)+*a.add(w-1)))*0.25;
        let mut j=1;
        loop {
            eight_sobel(a.add(j),b.add(j),c.add(j),x.add(j),y.add(j));
            if j==w-9 {break;}
            j=(j+8).min(w-9);
        }
        i+=1;
    }
    1
}


/// Process complete eight-lane groups. An elementary vector containing
/// (0, 0) can switch the magnitude implementation for its neighbours.
/// # Safety
/// src is h*w f32. index is count usize. dx and dy are distinct output
/// areas of count*8 floats each. All buffers are aligned and disjoint.
/// The caller checks AVX2 availability and the active Sobel backend.
#[target_feature(enable="avx2")]
#[no_mangle]
pub unsafe extern "C" fn sem_site_groups(src: *const f32, index: *const usize,
        dx: *mut f32, dy: *mut f32, h: usize, w: usize, count: usize) -> i32 {
    if h < 3 || w < 10 || h > 2_000_000 || w > 2_000_000 || h*w > 2_000_000
        || count == 0 || count > h*w/8 || src.is_null() || index.is_null()
        || dx.is_null() || dy.is_null() || !src.is_aligned() || !index.is_aligned()
        || !dx.is_aligned() || !dy.is_aligned() { return -1; }
    let mut start = 0usize;
    let mut end = w;
    let n = h*w;
    for k in 0..count {
        let j=*index.add(k);
        if j > n-8 {return -1;}
        if j >= end || j < start {
            start = (j / w)*w;
            end = start+w;
        }
        if j > start && j+8 < end {
            let a = if j < w {j+w} else {j-w};
            let c = if j >= n-w {j-w} else {j+w};
            eight_sobel(src.add(a),src.add(j),src.add(c),dx.add(k*8),dy.add(k*8));
            continue;
        }
        // Edge of a row, or a group spanning two rows.
        for t in 0..8 {
            let i = j+t;
            let a = if i < w {i+w} else {i-w};
            let c = if i >= n-w {i-w} else {i+w};
            let (l,r) = if i == start || i == end {(i+1,i+1)}
                else if i+1 == end {(i-1,i-1)} else {(i-1,i+1)};
            let al = *src.add(a+l-i);
            let ar = *src.add(a+r-i);
            let cl = *src.add(c+l-i);
            let cr = *src.add(c+r-i);
            let mid = *src.add(r)-*src.add(l);
            *dx.add(k*8+t) = ((ar-al)+(cr-cl)+(mid+mid))*0.125;
            let up = (al+ar)+2.0*(*src.add(a));
            let down = (cl+cr)+2.0*(*src.add(c));
            *dy.add(k*8+t) = (down-up)*0.125;
        }
    }
    1
}

/// Gather intensities in their original order, so NumPy retains the exact
/// float32 reduction tree for the two means. Count two cuts in the same pass.
/// # Safety
/// src contains n bytes, indices contains count usize elements, and out has
/// room for count f32. All are aligned and disjoint. Indices are range checked.
#[no_mangle]
pub unsafe extern "C" fn sem_gather(src:*const u8, indices:*const usize,
        out:*mut f32, n:usize, count:usize, offset:u32, a:u32, b:u32) -> i64 {
    if n>12_000_000 || count>n || offset>255 || a>256 || b>256 ||
        src.is_null() || indices.is_null() || out.is_null() ||
        !indices.is_aligned() || !out.is_aligned() {return -1;}
    let mut x=0i64;
    let mut y=0i64;
    for j in 0..count {
        let i=*indices.add(j);
        if i>=n {return -1;}
        let value=(*src.add(i) as u32)+offset;
        *out.add(j)=value as f32;
        x+=(value<a) as i64;
        y+=(value<b) as i64;
    }
    (x<<32)|y
}

/// Counts the six correct classifications, two central classifications,
/// and three middle-phase checks for each supported crossing. No scores are
/// compared or rounded here. Python retains the original weighting.
/// # Safety
/// src contains n bytes, indices contains 6*rows aligned usize entries, and
/// out is a disjoint writable array of three u32 values. The caller provides
/// correctly sized slices. Validate indices before dereferencing src.
#[no_mangle]
pub unsafe extern "C" fn sem_crossings(
    src: *const u8, indices: *const usize, out: *mut u32, n: usize, rows: usize,
    lo: u32, hi: u32, upper: u32,
) -> i32 {
    if src.is_null() || indices.is_null() || out.is_null() ||
        !indices.is_aligned() || !out.is_aligned() ||
        n == 0 || n > 12_000_000 || rows == 0 || rows > 131_072 ||
        lo == 0 || hi <= lo || hi > 255 || upper > 1 {
        return 0;
    }
    let mut all = 0u32;
    let mut near = 0u32;
    let mut mid = 0u32;
    let cut = if upper == 0 {lo} else {hi};
    for row in 0..rows {
        let p = indices.add(6*row);
        for j in 0..3 {
            let i = *p.add(j);
            let k = *p.add(j+3);
            if i >= n || k >= n { return 0; }
            let x = *src.add(i) as u32;
            let y = *src.add(k) as u32;
            let left = (x < cut) as u32;
            let right = (y >= cut) as u32;
            all += left + right;
            near += ((j == 2) as u32) * left + ((j == 0) as u32) * right;
            let value = if upper == 0 {y} else {x};
            mid += ((value >= lo) & (value < hi)) as u32;
        }
    }
    *out = all;
    *out.add(1) = near;
    *out.add(2) = mid;
    1
}


// One byte selects the increasing lane offsets within eight contiguous pixels.
// Lane 8 marks the inactive suffix. It is invalidated for both count reductions.
const fn make_lanes() -> [[u8; 8]; 256] {
    let mut all = [[8; 8]; 256];
    let mut i = 0;
    while i < 256 {
        let mut j = 0;
        let mut n = 0;
        while j < 8 {
            if (i & (1 << j)) != 0 {
                all[i][n] = j as u8;
                n += 1;
            }
            j += 1;
        }
        i += 1;
    }
    all
}
static COMPACT_LANES: [[u8; 8]; 256] = make_lanes();

/// Pack a dense core in exactly the same order as flatnonzero, using
/// one selection byte per eight input pixels instead of reading usize indices.
/// # Safety
/// AVX2 is required. src and out are distinct arrays of n u8 and n f32.
/// bits contains n/8 little-endian selection bytes disjoint from out.
/// out is scratch. The caller only uses its first count elements on success.
#[target_feature(enable="avx2")]
#[no_mangle]
pub unsafe extern "C" fn sem_compact(src:*const u8, bits:*const u8, out:*mut f32,
        n:usize, count:usize, offset:u32, a:u32, b:u32) -> i64 {
    if n==0 || n%8!=0 || n>2_000_000 || count>n || offset>255 || a>256 || b>256 ||
        src.is_null() || bits.is_null() || out.is_null() || !out.is_aligned() {return -1;}
    let mut pos=0usize;
    let shift=_mm256_set1_epi32(offset as i32);
    let left=_mm256_set1_epi32(a as i32);
    let right=_mm256_set1_epi32(b as i32);
    let mut low=_mm256_setzero_si256();
    let mut high=low;
    for block in 0..(n/8) {
        let code=*bits.add(block);
        if code==0 {continue;}
        let plain=_mm256_cvtepu8_epi32(_mm_loadl_epi64(src.add(block*8).cast()));
        let indices=COMPACT_LANES[code as usize].as_ptr();
        let shuffle=_mm256_cvtepu8_epi32(_mm_loadl_epi64(indices.cast()));
        let active=_mm256_cmpgt_epi32(_mm256_set1_epi32(8),shuffle);
        let colors=_mm256_permutevar8x32_epi32(_mm256_add_epi32(plain,shift),shuffle);
        low=_mm256_sub_epi32(low,_mm256_and_si256(active,_mm256_cmpgt_epi32(left,colors)));
        high=_mm256_sub_epi32(high,_mm256_and_si256(active,_mm256_cmpgt_epi32(right,colors)));
        // pos <= block*8, so even the last vector fits. The next write
        // overwrites the unused suffix and never touches any accepted pixel.
        _mm256_storeu_ps(out.add(pos),_mm256_cvtepi32_ps(colors));
        pos+=code.count_ones() as usize;
    }
    if pos!=count {return -1;}
    let pair=_mm256_hadd_epi32(low,high);
    let sums=_mm256_hadd_epi32(pair,pair);
    let total=_mm_add_epi32(_mm256_castsi256_si128(sums),_mm256_extracti128_si256::<1>(sums));
    ((_mm_cvtsi128_si32(total) as i64)<<32) | (_mm_extract_epi32::<1>(total) as i64)
}


/// Called before binding any operation that requires FMA in addition to AVX2.
#[no_mangle]
pub extern "C" fn sem_has_fma() -> u32 {
    (__cpuid(1).ecx >> 12) & 1
}

/// Gaussian 5x5 for precision scoring. The five-row window is in worker-local
/// scratch. Carry the full floating-point values between passes. Preserve
/// the different horizontal and vertical FMA order of the tested backend.
/// # Safety
/// src is h*w u8 samples, scratch and dst each have h*w aligned f32 elements.
/// coeff holds three f32 weights (center first). The buffers must be disjoint.
#[target_feature(enable="avx2,fma")]
#[no_mangle]
pub unsafe extern "C" fn sem_gauss5(src: *const u8, scratch: *mut f32, dst: *mut f32,
    coeff: *const f32, h: usize, w: usize, shift: i32) -> i32 {
    if h < 8 || w < 32 || h > 2_000_000 || w > 2_000_000 || h*w > 2_000_000
        || w % 8 != 0 || shift < 0 || shift > 255 || src.is_null() || scratch.is_null()
        || dst.is_null() || coeff.is_null() || !scratch.is_aligned() || !dst.is_aligned()
        || !coeff.is_aligned() { return -1; }
    let k0 = _mm256_set1_ps(*coeff);
    let k1 = _mm256_set1_ps(*coeff.add(1));
    let k2 = _mm256_set1_ps(*coeff.add(2));
    let offset = _mm256_set1_ps(shift as f32);
    let line = scratch.add(w*5 + 2);
    for row in 0..h+4 {
        // REFLECT_101: 2 1 | 0 1 2 ... h-1 | h-2 h-3
        let y = if row < 2 {2-row} else if row >= h+2 {2*h-row} else {row-2};
        let input = src.add(y*w);
        let out = scratch.add((row%5)*w);
        let mut x = 0usize;
        while x < w {
            let u = _mm_loadl_epi64(input.add(x).cast());
            let v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u));
            _mm256_storeu_ps(line.add(x), _mm256_add_ps(v, offset));
            x += 8;
        }
        *line.sub(1) = *line.add(1);
        *line.sub(2) = *line.add(2);
        *line.add(w) = *line.add(w-2);
        *line.add(w+1) = *line.add(w-3);
        x = 0;
        while x < w {
            let p = line.add(x);
            let c = _mm256_loadu_ps(p);
            let near = _mm256_add_ps(_mm256_loadu_ps(p.sub(1)), _mm256_loadu_ps(p.add(1)));
            let far = _mm256_add_ps(_mm256_loadu_ps(p.sub(2)), _mm256_loadu_ps(p.add(2)));
            let b = _mm256_fmadd_ps(c, k0, _mm256_mul_ps(near,k1));
            _mm256_storeu_ps(out.add(x), _mm256_fmadd_ps(far,k2,b));
            x += 8;
        }
        if row < 4 { continue; }
        let a = scratch.add(((row-4)%5)*w);
        let b = scratch.add(((row-3)%5)*w);
        let c = scratch.add(((row-2)%5)*w);
        let d = scratch.add(((row-1)%5)*w);
        let z = dst.add((row-4)*w);
        x = 0;
        while x < w {
            let center = _mm256_mul_ps(_mm256_loadu_ps(c.add(x)), k0);
            let near = _mm256_add_ps(_mm256_loadu_ps(b.add(x)),_mm256_loadu_ps(d.add(x)));
            let far = _mm256_add_ps(_mm256_loadu_ps(a.add(x)),_mm256_loadu_ps(out.add(x)));
            let tmp = _mm256_fmadd_ps(near, k1, center);
            _mm256_storeu_ps(z.add(x), _mm256_fmadd_ps(far,k2,tmp));
            x += 8;
        }
    }
    1
}

