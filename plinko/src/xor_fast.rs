//! Runtime-dispatched SIMD XOR kernels for parity accumulation and server answering.
//!
//! Dispatches to:
//! - `x86_64` + `avx512f` (little-endian): 4x unrolled 512-bit `vpxorq` (256 B/iter)
//! - `x86_64` + `avx2` (little-endian): 4x unrolled 256-bit `vpxor` (128 B/iter)
//! - `aarch64` (NEON, little-endian): 4x unrolled 128-bit `veorq_u8` (64 B/iter)
//! - portable scalar `u64` fallback (`wasm32`, older CPUs, big-endian)

/// XORs `src` into `dst` (matching byte-for-byte `*d ^= u64::from_le_bytes(...)`
/// on every full 8-byte chunk and zero-padded trailing bytes).
#[inline]
pub(crate) fn xor_bytes_into_words(dst: &mut [u64], src: &[u8]) {
    assert!(
        dst.len() >= src.len().div_ceil(8),
        "xor_bytes_into_words destination too short: {} words for {} bytes",
        dst.len(),
        src.len()
    );
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if src.len() >= 64 && std::is_x86_feature_detected!("avx512f") {
            // SAFETY: dst has at least src.len() bytes (rounded up to u64);
            // avx512f feature verified above; little-endian matches u64::from_le_bytes.
            unsafe {
                x86_avx512::xor_bytes_raw(dst.as_mut_ptr() as *mut u8, src.as_ptr(), src.len());
            }
            return;
        }
        if src.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: dst has at least src.len() bytes; avx2 verified above.
            unsafe {
                x86_avx2::xor_bytes_raw(dst.as_mut_ptr() as *mut u8, src.as_ptr(), src.len());
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if src.len() >= 16 {
            // SAFETY: dst has at least src.len() bytes; NEON is baseline on aarch64.
            unsafe {
                aarch64_neon::xor_bytes_raw(dst.as_mut_ptr() as *mut u8, src.as_ptr(), src.len());
            }
            return;
        }
    }
    xor_bytes_into_words_scalar(dst, src);
}

/// XORs `src` into `dst` in place (`dst.len() == src.len()`).
#[inline]
pub(crate) fn xor_bytes_in_place(dst: &mut [u8], src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "xor_bytes_in_place slice length mismatch"
    );
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        let len: usize = dst.len();
        if len >= 64 && std::is_x86_feature_detected!("avx512f") {
            // SAFETY: dst and src are disjoint non-overlapping slices of length `len`.
            unsafe {
                x86_avx512::xor_bytes_raw(dst.as_mut_ptr(), src.as_ptr(), len);
            }
            return;
        }
        if len >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: dst and src are disjoint non-overlapping slices of length `len`.
            unsafe {
                x86_avx2::xor_bytes_raw(dst.as_mut_ptr(), src.as_ptr(), len);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let len: usize = dst.len();
        if len >= 16 {
            // SAFETY: dst and src are disjoint non-overlapping slices of length `len`.
            unsafe {
                aarch64_neon::xor_bytes_raw(dst.as_mut_ptr(), src.as_ptr(), len);
            }
            return;
        }
    }
    xor_bytes_in_place_scalar(dst, src);
}

#[inline]
fn xor_bytes_into_words_scalar(dst: &mut [u64], src: &[u8]) {
    let full: usize = src.len() / 8;
    for (d, c) in dst[..full].iter_mut().zip(src[..full * 8].chunks_exact(8)) {
        *d ^= u64::from_le_bytes(c.try_into().expect("8-byte chunk"));
    }
    let rem: usize = src.len() % 8;
    if rem > 0 {
        let mut tail: [u8; 8] = [0u8; 8];
        tail[..rem].copy_from_slice(&src[full * 8..]);
        dst[full] ^= u64::from_le_bytes(tail);
    }
}

#[inline]
fn xor_bytes_in_place_scalar(dst: &mut [u8], src: &[u8]) {
    let mut dst_chunks = dst.chunks_exact_mut(8);
    let mut src_chunks = src.chunks_exact(8);
    for (d, s) in dst_chunks.by_ref().zip(src_chunks.by_ref()) {
        let dw: u64 = u64::from_ne_bytes(d.try_into().expect("8-byte chunk"));
        let sw: u64 = u64::from_ne_bytes(s.try_into().expect("8-byte chunk"));
        d.copy_from_slice(&(dw ^ sw).to_ne_bytes());
    }
    for (d, s) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(src_chunks.remainder())
    {
        *d ^= *s;
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86_avx512 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn xor_bytes_raw(dst: *mut u8, src: *const u8, len: usize) {
        let mut i: usize = 0;
        while i + 256 <= len {
            let d0 = _mm512_loadu_si512(dst.add(i) as *const __m512i);
            let d1 = _mm512_loadu_si512(dst.add(i + 64) as *const __m512i);
            let d2 = _mm512_loadu_si512(dst.add(i + 128) as *const __m512i);
            let d3 = _mm512_loadu_si512(dst.add(i + 192) as *const __m512i);
            let s0 = _mm512_loadu_si512(src.add(i) as *const __m512i);
            let s1 = _mm512_loadu_si512(src.add(i + 64) as *const __m512i);
            let s2 = _mm512_loadu_si512(src.add(i + 128) as *const __m512i);
            let s3 = _mm512_loadu_si512(src.add(i + 192) as *const __m512i);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, _mm512_xor_si512(d0, s0));
            _mm512_storeu_si512(dst.add(i + 64) as *mut __m512i, _mm512_xor_si512(d1, s1));
            _mm512_storeu_si512(dst.add(i + 128) as *mut __m512i, _mm512_xor_si512(d2, s2));
            _mm512_storeu_si512(dst.add(i + 192) as *mut __m512i, _mm512_xor_si512(d3, s3));
            i += 256;
        }
        while i + 64 <= len {
            let d = _mm512_loadu_si512(dst.add(i) as *const __m512i);
            let s = _mm512_loadu_si512(src.add(i) as *const __m512i);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, _mm512_xor_si512(d, s));
            i += 64;
        }
        while i + 8 <= len {
            let dv: u64 = (dst.add(i) as *const u64).read_unaligned();
            let sv: u64 = (src.add(i) as *const u64).read_unaligned();
            (dst.add(i) as *mut u64).write_unaligned(dv ^ sv);
            i += 8;
        }
        while i < len {
            *dst.add(i) ^= *src.add(i);
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86_avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn xor_bytes_raw(dst: *mut u8, src: *const u8, len: usize) {
        let mut i: usize = 0;
        while i + 128 <= len {
            let d0 = _mm256_loadu_si256(dst.add(i) as *const __m256i);
            let d1 = _mm256_loadu_si256(dst.add(i + 32) as *const __m256i);
            let d2 = _mm256_loadu_si256(dst.add(i + 64) as *const __m256i);
            let d3 = _mm256_loadu_si256(dst.add(i + 96) as *const __m256i);
            let s0 = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let s1 = _mm256_loadu_si256(src.add(i + 32) as *const __m256i);
            let s2 = _mm256_loadu_si256(src.add(i + 64) as *const __m256i);
            let s3 = _mm256_loadu_si256(src.add(i + 96) as *const __m256i);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_xor_si256(d0, s0));
            _mm256_storeu_si256(dst.add(i + 32) as *mut __m256i, _mm256_xor_si256(d1, s1));
            _mm256_storeu_si256(dst.add(i + 64) as *mut __m256i, _mm256_xor_si256(d2, s2));
            _mm256_storeu_si256(dst.add(i + 96) as *mut __m256i, _mm256_xor_si256(d3, s3));
            i += 128;
        }
        while i + 32 <= len {
            let d = _mm256_loadu_si256(dst.add(i) as *const __m256i);
            let s = _mm256_loadu_si256(src.add(i) as *const __m256i);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_xor_si256(d, s));
            i += 32;
        }
        while i + 8 <= len {
            let dv: u64 = (dst.add(i) as *const u64).read_unaligned();
            let sv: u64 = (src.add(i) as *const u64).read_unaligned();
            (dst.add(i) as *mut u64).write_unaligned(dv ^ sv);
            i += 8;
        }
        while i < len {
            *dst.add(i) ^= *src.add(i);
            i += 1;
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64_neon {
    use std::arch::aarch64::*;

    pub(super) unsafe fn xor_bytes_raw(dst: *mut u8, src: *const u8, len: usize) {
        let mut i: usize = 0;
        while i + 64 <= len {
            let d0 = vld1q_u8(dst.add(i));
            let d1 = vld1q_u8(dst.add(i + 16));
            let d2 = vld1q_u8(dst.add(i + 32));
            let d3 = vld1q_u8(dst.add(i + 48));
            let s0 = vld1q_u8(src.add(i));
            let s1 = vld1q_u8(src.add(i + 16));
            let s2 = vld1q_u8(src.add(i + 32));
            let s3 = vld1q_u8(src.add(i + 48));
            vst1q_u8(dst.add(i), veorq_u8(d0, s0));
            vst1q_u8(dst.add(i + 16), veorq_u8(d1, s1));
            vst1q_u8(dst.add(i + 32), veorq_u8(d2, s2));
            vst1q_u8(dst.add(i + 48), veorq_u8(d3, s3));
            i += 64;
        }
        while i + 16 <= len {
            let d = vld1q_u8(dst.add(i));
            let s = vld1q_u8(src.add(i));
            vst1q_u8(dst.add(i), veorq_u8(d, s));
            i += 16;
        }
        while i + 8 <= len {
            let dv: u64 = (dst.add(i) as *const u64).read_unaligned();
            let sv: u64 = (src.add(i) as *const u64).read_unaligned();
            (dst.add(i) as *mut u64).write_unaligned(dv ^ sv);
            i += 8;
        }
        while i < len {
            *dst.add(i) ^= *src.add(i);
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xor_kernels_match_scalar_across_lengths_and_alignments() {
        for len in [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 63, 64, 65, 127, 128, 129, 255, 256,
            257, 519, 4331, 8623,
        ] {
            let src: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            let init_words: Vec<u64> = (0..len.div_ceil(8))
                .map(|i| (i as u64).wrapping_mul(0x0123_4567_89ab_cdef) ^ 0x55aa_55aa_55aa_55aa)
                .collect();
            let mut got_words: Vec<u64> = init_words.clone();
            let mut exp_words: Vec<u64> = init_words;
            xor_bytes_into_words(&mut got_words, &src);
            xor_bytes_into_words_scalar(&mut exp_words, &src);
            assert_eq!(got_words, exp_words, "words mismatch at len={len}");

            let init_bytes: Vec<u8> = (0..len).map(|i| ((i * 41 + 7) & 0xff) as u8).collect();
            let mut got_bytes: Vec<u8> = init_bytes.clone();
            let mut exp_bytes: Vec<u8> = init_bytes;
            xor_bytes_in_place(&mut got_bytes, &src);
            xor_bytes_in_place_scalar(&mut exp_bytes, &src);
            assert_eq!(got_bytes, exp_bytes, "bytes mismatch at len={len}");
        }
    }

    #[test]
    fn xor_kernels_handle_unaligned_offsets_and_preserve_sentinels() {
        const SRC_PAD_LEFT: usize = 1;
        const DST_BYTES_PAD_LEFT: usize = 3;
        const DST_WORDS_PAD_LEFT: usize = 1;
        const SENTINEL_BYTE: u8 = 0xa5;
        const SENTINEL_WORD: u64 = 0xa5a5_5a5a_dead_beef;

        for len in [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 63, 64, 65, 127, 128, 129, 255, 256,
            257, 519,
        ] {
            let mut src_buf: Vec<u8> = vec![0x3c; SRC_PAD_LEFT + len + 5];
            for i in 0..len {
                src_buf[SRC_PAD_LEFT + i] = ((i * 73 + 19) & 0xff) as u8;
            }
            let src: &[u8] = &src_buf[SRC_PAD_LEFT..SRC_PAD_LEFT + len];

            let words_len: usize = len.div_ceil(8);
            let mut got_words_buf: Vec<u64> =
                vec![SENTINEL_WORD; DST_WORDS_PAD_LEFT + words_len + 2];
            for i in 0..words_len {
                got_words_buf[DST_WORDS_PAD_LEFT + i] =
                    (i as u64).wrapping_mul(0x0123_4567_89ab_cdef) ^ 0x55aa_55aa_55aa_55aa;
            }
            let mut exp_words_buf: Vec<u64> = got_words_buf.clone();
            xor_bytes_into_words(
                &mut got_words_buf[DST_WORDS_PAD_LEFT..DST_WORDS_PAD_LEFT + words_len],
                src,
            );
            xor_bytes_into_words_scalar(
                &mut exp_words_buf[DST_WORDS_PAD_LEFT..DST_WORDS_PAD_LEFT + words_len],
                src,
            );
            assert_eq!(
                got_words_buf, exp_words_buf,
                "offset words mismatch at len={len}"
            );
            assert!(
                got_words_buf[..DST_WORDS_PAD_LEFT]
                    .iter()
                    .all(|&w| w == SENTINEL_WORD),
                "leading word sentinel corrupted at len={len}"
            );
            assert!(
                got_words_buf[DST_WORDS_PAD_LEFT + words_len..]
                    .iter()
                    .all(|&w| w == SENTINEL_WORD),
                "trailing word sentinel corrupted at len={len}"
            );

            let mut got_bytes_buf: Vec<u8> = vec![SENTINEL_BYTE; DST_BYTES_PAD_LEFT + len + 7];
            for i in 0..len {
                got_bytes_buf[DST_BYTES_PAD_LEFT + i] = ((i * 41 + 7) & 0xff) as u8;
            }
            let mut exp_bytes_buf: Vec<u8> = got_bytes_buf.clone();
            xor_bytes_in_place(
                &mut got_bytes_buf[DST_BYTES_PAD_LEFT..DST_BYTES_PAD_LEFT + len],
                src,
            );
            xor_bytes_in_place_scalar(
                &mut exp_bytes_buf[DST_BYTES_PAD_LEFT..DST_BYTES_PAD_LEFT + len],
                src,
            );
            assert_eq!(
                got_bytes_buf, exp_bytes_buf,
                "offset bytes mismatch at len={len}"
            );
            assert!(
                got_bytes_buf[..DST_BYTES_PAD_LEFT]
                    .iter()
                    .all(|&b| b == SENTINEL_BYTE),
                "leading byte sentinel corrupted at len={len}"
            );
            assert!(
                got_bytes_buf[DST_BYTES_PAD_LEFT + len..]
                    .iter()
                    .all(|&b| b == SENTINEL_BYTE),
                "trailing byte sentinel corrupted at len={len}"
            );
        }
    }
}
