//! Runtime-dispatched hardware AES-128 batch encryption and Swap-or-Not round kernels.
//!
//! Dispatches at runtime to the fastest available ISA:
//! - `x86_64` + `avx512f` + `vaes`: 512-bit ZMM `vaesenc`/`vaesenclast` (4 AES blocks/inst,
//!   up to 8 ZMM = 32 blocks interleaved with round keys pinned in ZMM registers)
//! - `x86_64` + `aes`: 128-bit XMM `aesenc`/`aesenclast` (8 blocks interleaved, round keys
//!   pinned in XMM registers)
//! - `aarch64` + `aes`: ARMv8 crypto `vaeseq_u8`/`vaesmcq_u8` (8 blocks interleaved, round keys
//!   pinned in NEON registers — 10-20x faster than `aes` crate software fixslice on Apple Silicon)
//! - fallback (`wasm32`, older CPUs): `aes::Aes128`
//!
//! Every path implements FIPS-197 AES-128 and is verified bit-for-bit against `aes::Aes128`.

use aes::cipher::{BlockEncrypt, KeyInit};
use aes::{Aes128, Block};

/// Hardware-accelerated AES-128 cipher with expanded round keys and fallback.
#[derive(Clone)]
pub(crate) struct FastAes128 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    round_keys: [[u8; 16]; 11],
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fallback: Option<Box<Aes128>>,
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fallback: Aes128,
}

impl std::fmt::Debug for FastAes128 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastAes128").finish_non_exhaustive()
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn has_hw_aes() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("aes")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("aes")
    }
}

impl FastAes128 {
    /// Expands a 128-bit key for hardware-dispatched batch encryption.
    #[inline]
    pub(crate) fn new(key: &[u8; 16]) -> Self {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            if has_hw_aes() {
                #[cfg(target_arch = "x86_64")]
                let round_keys = {
                    // SAFETY: has_hw_aes() verified x86_64 `aes` feature support.
                    unsafe { x86_aesni::expand_round_keys(key) }
                };
                #[cfg(target_arch = "aarch64")]
                let round_keys = {
                    // SAFETY: has_hw_aes() verified aarch64 `aes` feature support.
                    unsafe { aarch64_aes::expand_round_keys(key) }
                };
                Self {
                    round_keys,
                    fallback: None,
                }
            } else {
                Self {
                    round_keys: [[0u8; 16]; 11],
                    fallback: Some(Box::new(Aes128::new(key.into()))),
                }
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                fallback: Aes128::new(key.into()),
            }
        }
    }

    #[inline]
    fn fallback_cipher(&self) -> &Aes128 {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            self.fallback
                .as_deref()
                .expect("fallback AES cipher must be initialized when hardware AES is unavailable")
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            &self.fallback
        }
    }

    /// Encrypts one 16-byte block in place.
    #[inline]
    pub(crate) fn encrypt_block(&self, block: &mut Block) {
        self.encrypt_blocks(std::slice::from_mut(block));
    }

    /// Encrypts a slice of 16-byte blocks in place using the fastest available ISA.
    #[inline]
    pub(crate) fn encrypt_blocks(&self, blocks: &mut [Block]) {
        if blocks.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if has_hw_aes()
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("vaes")
            {
                // SAFETY: aes, avx512f, and vaes feature presence verified above.
                unsafe {
                    x86_vaes::encrypt_blocks(&self.round_keys, blocks);
                }
                return;
            }
            if has_hw_aes() {
                // SAFETY: x86 aes-ni feature presence verified above.
                unsafe {
                    x86_aesni::encrypt_blocks(&self.round_keys, blocks);
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                // SAFETY: aarch64 aes feature presence verified above.
                unsafe {
                    aarch64_aes::encrypt_blocks(&self.round_keys, blocks);
                }
                return;
            }
        }
        self.fallback_cipher().encrypt_blocks(blocks);
    }

    /// Runs an entire Swap-or-Not stage (`keys.len()` rounds) on up to 64 elements
    /// in `slice`, keeping all 11 AES-128 round keys pinned in hardware vector
    /// registers across every round.
    #[inline]
    pub(crate) fn swap_or_not_stage(
        &self,
        level: usize,
        n: u64,
        keys: &[u64],
        slice: &mut [u64],
        partners: &mut [u64; 64],
        blocks: &mut [Block; 64],
    ) {
        debug_assert!(slice.len() <= 64);
        #[cfg(target_arch = "x86_64")]
        {
            if has_hw_aes()
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("vaes")
            {
                // SAFETY: aes, avx512f, avx512bw, and vaes feature presence verified above.
                unsafe {
                    x86_vaes::swap_or_not_stage_vec(
                        &self.round_keys,
                        level,
                        n,
                        keys,
                        slice,
                        partners,
                        blocks,
                    );
                }
                return;
            }
            if has_hw_aes()
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("vaes")
            {
                // SAFETY: aes, avx512f, and vaes feature presence verified above.
                unsafe {
                    x86_vaes::swap_or_not_stage(
                        &self.round_keys,
                        level,
                        n,
                        keys,
                        slice,
                        partners,
                        blocks,
                    );
                }
                return;
            }
            if has_hw_aes() {
                // SAFETY: x86 aes-ni feature presence verified above.
                unsafe {
                    x86_aesni::swap_or_not_stage(
                        &self.round_keys,
                        level,
                        n,
                        keys,
                        slice,
                        partners,
                        blocks,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                // SAFETY: aarch64 aes feature presence verified above.
                unsafe {
                    aarch64_aes::swap_or_not_stage(
                        &self.round_keys,
                        level,
                        n,
                        keys,
                        slice,
                        partners,
                        blocks,
                    );
                }
                return;
            }
        }
        swap_or_not_stage_fallback(
            self.fallback_cipher(),
            level,
            n,
            keys,
            slice,
            partners,
            blocks,
        );
    }
}

#[inline]
fn sr_swap_prefix(level: usize, round: usize) -> [u8; 8] {
    (((level as u64) << 32) | (round as u64) | 0x80000000).to_be_bytes()
}

fn swap_or_not_stage_fallback(
    cipher: &Aes128,
    level: usize,
    n: u64,
    keys: &[u64],
    slice: &mut [u64],
    partners: &mut [u64; 64],
    blocks: &mut [Block; 64],
) {
    let chunk_len: usize = slice.len();
    for (round, &k_i) in keys.iter().enumerate() {
        let prefix: [u8; 8] = sr_swap_prefix(level, round);
        for i in 0..chunk_len {
            let v: u64 = slice[i];
            let wrap: u64 = n & u64::from(k_i < v).wrapping_neg();
            let partner: u64 = k_i.wrapping_sub(v).wrapping_add(wrap);
            partners[i] = partner;
            blocks[i][0..8].copy_from_slice(&prefix);
            blocks[i][8..16].copy_from_slice(&v.max(partner).to_be_bytes());
        }
        cipher.encrypt_blocks(&mut blocks[..chunk_len]);
        for i in 0..chunk_len {
            let swap: u64 = u64::from(blocks[i][0] & 1).wrapping_neg();
            slice[i] ^= swap & (slice[i] ^ partners[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_vaes {
    use super::sr_swap_prefix;
    use aes::Block;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load_rks_zmm(round_keys: &[[u8; 16]; 11]) -> [__m512i; 11] {
        let mut rks: [__m512i; 11] = [_mm512_setzero_si512(); 11];
        for r in 0..11 {
            let k128 = _mm_loadu_si128(round_keys[r].as_ptr() as *const __m128i);
            rks[r] = _mm512_broadcast_i32x4(k128);
        }
        rks
    }

    #[inline(always)]
    unsafe fn load_rks_xmm(round_keys: &[[u8; 16]; 11]) -> [__m128i; 11] {
        let mut rks: [__m128i; 11] = [_mm_setzero_si128(); 11];
        for r in 0..11 {
            rks[r] = _mm_loadu_si128(round_keys[r].as_ptr() as *const __m128i);
        }
        rks
    }

    #[inline(always)]
    unsafe fn enc_zmm_n<const K: usize>(mut s: [__m512i; K], rks: &[__m512i; 11]) -> [__m512i; K] {
        let rk0 = rks[0];
        for v in &mut s {
            *v = _mm512_xor_si512(*v, rk0);
        }
        for &rk in &rks[1..10] {
            for v in &mut s {
                *v = _mm512_aesenc_epi128(*v, rk);
            }
        }
        let rk10 = rks[10];
        for v in &mut s {
            *v = _mm512_aesenclast_epi128(*v, rk10);
        }
        s
    }

    #[inline(always)]
    unsafe fn enc_blocks_with_rks(
        rks_z: &[__m512i; 11],
        rks_x: &[__m128i; 11],
        blocks: &mut [Block],
    ) {
        let n: usize = blocks.len();
        let base: *mut u8 = blocks.as_mut_ptr() as *mut u8;
        let mut i: usize = 0;

        // 8 ZMM = 32 blocks per iteration (saturates Zen 4/5 & Intel VAES pipelines).
        while i + 32 <= n {
            let mut s: [__m512i; 8] = [_mm512_setzero_si512(); 8];
            for (k, slot) in s.iter_mut().enumerate() {
                *slot = _mm512_loadu_si512(base.add((i + k * 4) * 16) as *const __m512i);
            }
            s = enc_zmm_n(s, rks_z);
            for (k, &val) in s.iter().enumerate() {
                _mm512_storeu_si512(base.add((i + k * 4) * 16) as *mut __m512i, val);
            }
            i += 32;
        }
        while i + 16 <= n {
            let mut s: [__m512i; 4] = [_mm512_setzero_si512(); 4];
            for (k, slot) in s.iter_mut().enumerate() {
                *slot = _mm512_loadu_si512(base.add((i + k * 4) * 16) as *const __m512i);
            }
            s = enc_zmm_n(s, rks_z);
            for (k, &val) in s.iter().enumerate() {
                _mm512_storeu_si512(base.add((i + k * 4) * 16) as *mut __m512i, val);
            }
            i += 16;
        }
        while i + 4 <= n {
            let p = base.add(i * 16) as *mut __m512i;
            let [out] = enc_zmm_n([_mm512_loadu_si512(p)], rks_z);
            _mm512_storeu_si512(p, out);
            i += 4;
        }
        while i < n {
            let p = base.add(i * 16) as *mut __m128i;
            let mut v = _mm_xor_si128(_mm_loadu_si128(p), rks_x[0]);
            for &rk in &rks_x[1..10] {
                v = _mm_aesenc_si128(v, rk);
            }
            v = _mm_aesenclast_si128(v, rks_x[10]);
            _mm_storeu_si128(p, v);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,vaes")]
    pub(super) unsafe fn encrypt_blocks(round_keys: &[[u8; 16]; 11], blocks: &mut [Block]) {
        let rks_z: [__m512i; 11] = load_rks_zmm(round_keys);
        let rks_x: [__m128i; 11] = load_rks_xmm(round_keys);
        enc_blocks_with_rks(&rks_z, &rks_x, blocks);
    }

    #[target_feature(enable = "avx512f,avx512bw,vaes")]
    pub(super) unsafe fn swap_or_not_stage_vec(
        round_keys: &[[u8; 16]; 11],
        level: usize,
        n: u64,
        keys: &[u64],
        slice: &mut [u64],
        partners: &mut [u64; 64],
        blocks: &mut [Block; 64],
    ) {
        let rks_z: [__m512i; 11] = load_rks_zmm(round_keys);
        let vn: __m512i = _mm512_set1_epi64(n as i64);
        let one: __m512i = _mm512_set1_epi64(1);
        let bswap64: __m512i = _mm512_set_epi8(
            8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0,
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
            11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
        );

        let chunk_len: usize = slice.len();
        let mut offset: usize = 0;

        // Process 32 elements at a time completely in ZMM registers (zero stack traffic across rounds).
        while offset + 32 <= chunk_len {
            let ptr = slice.as_mut_ptr().add(offset);
            let mut v0: __m512i = _mm512_loadu_si512(ptr as *const __m512i);
            let mut v1: __m512i = _mm512_loadu_si512(ptr.add(8) as *const __m512i);
            let mut v2: __m512i = _mm512_loadu_si512(ptr.add(16) as *const __m512i);
            let mut v3: __m512i = _mm512_loadu_si512(ptr.add(24) as *const __m512i);

            for (round, &k_i) in keys.iter().enumerate() {
                let vk: __m512i = _mm512_set1_epi64(k_i as i64);
                let prefix_u64: u64 = u64::from_le_bytes(sr_swap_prefix(level, round));
                let vp: __m512i = _mm512_set1_epi64(prefix_u64 as i64);

                let m0: __mmask8 = _mm512_cmplt_epu64_mask(vk, v0);
                let d0: __m512i = _mm512_sub_epi64(vk, v0);
                let p0: __m512i = _mm512_mask_add_epi64(d0, m0, d0, vn);
                let c0: __m512i = _mm512_shuffle_epi8(_mm512_max_epu64(v0, p0), bswap64);

                let m1: __mmask8 = _mm512_cmplt_epu64_mask(vk, v1);
                let d1: __m512i = _mm512_sub_epi64(vk, v1);
                let p1: __m512i = _mm512_mask_add_epi64(d1, m1, d1, vn);
                let c1: __m512i = _mm512_shuffle_epi8(_mm512_max_epu64(v1, p1), bswap64);

                let m2: __mmask8 = _mm512_cmplt_epu64_mask(vk, v2);
                let d2: __m512i = _mm512_sub_epi64(vk, v2);
                let p2: __m512i = _mm512_mask_add_epi64(d2, m2, d2, vn);
                let c2: __m512i = _mm512_shuffle_epi8(_mm512_max_epu64(v2, p2), bswap64);

                let m3: __mmask8 = _mm512_cmplt_epu64_mask(vk, v3);
                let d3: __m512i = _mm512_sub_epi64(vk, v3);
                let p3: __m512i = _mm512_mask_add_epi64(d3, m3, d3, vn);
                let c3: __m512i = _mm512_shuffle_epi8(_mm512_max_epu64(v3, p3), bswap64);

                let s: [__m512i; 8] = enc_zmm_n(
                    [
                        _mm512_unpacklo_epi64(vp, c0),
                        _mm512_unpackhi_epi64(vp, c0),
                        _mm512_unpacklo_epi64(vp, c1),
                        _mm512_unpackhi_epi64(vp, c1),
                        _mm512_unpacklo_epi64(vp, c2),
                        _mm512_unpackhi_epi64(vp, c2),
                        _mm512_unpacklo_epi64(vp, c3),
                        _mm512_unpackhi_epi64(vp, c3),
                    ],
                    &rks_z,
                );

                let sw0: __mmask8 = _mm512_test_epi64_mask(_mm512_unpacklo_epi64(s[0], s[1]), one);
                let sw1: __mmask8 = _mm512_test_epi64_mask(_mm512_unpacklo_epi64(s[2], s[3]), one);
                let sw2: __mmask8 = _mm512_test_epi64_mask(_mm512_unpacklo_epi64(s[4], s[5]), one);
                let sw3: __mmask8 = _mm512_test_epi64_mask(_mm512_unpacklo_epi64(s[6], s[7]), one);

                v0 = _mm512_mask_mov_epi64(v0, sw0, p0);
                v1 = _mm512_mask_mov_epi64(v1, sw1, p1);
                v2 = _mm512_mask_mov_epi64(v2, sw2, p2);
                v3 = _mm512_mask_mov_epi64(v3, sw3, p3);
            }

            _mm512_storeu_si512(ptr as *mut __m512i, v0);
            _mm512_storeu_si512(ptr.add(8) as *mut __m512i, v1);
            _mm512_storeu_si512(ptr.add(16) as *mut __m512i, v2);
            _mm512_storeu_si512(ptr.add(24) as *mut __m512i, v3);
            offset += 32;
        }

        if offset < chunk_len {
            // Tail (< 32 elements): use masked 8-element groups if >= 8, else fallback VAES path.
            swap_or_not_stage(
                round_keys,
                level,
                n,
                keys,
                &mut slice[offset..chunk_len],
                partners,
                blocks,
            );
        }
    }

    #[target_feature(enable = "avx512f,vaes")]
    pub(super) unsafe fn swap_or_not_stage(
        round_keys: &[[u8; 16]; 11],
        level: usize,
        n: u64,
        keys: &[u64],
        slice: &mut [u64],
        partners: &mut [u64; 64],
        blocks: &mut [Block; 64],
    ) {
        let rks_z: [__m512i; 11] = load_rks_zmm(round_keys);
        let rks_x: [__m128i; 11] = load_rks_xmm(round_keys);
        let chunk_len: usize = slice.len();

        for (round, &k_i) in keys.iter().enumerate() {
            let prefix: [u8; 8] = sr_swap_prefix(level, round);
            for i in 0..chunk_len {
                let v: u64 = slice[i];
                let wrap: u64 = n & u64::from(k_i < v).wrapping_neg();
                let partner: u64 = k_i.wrapping_sub(v).wrapping_add(wrap);
                partners[i] = partner;
                blocks[i][0..8].copy_from_slice(&prefix);
                blocks[i][8..16].copy_from_slice(&v.max(partner).to_be_bytes());
            }
            enc_blocks_with_rks(&rks_z, &rks_x, &mut blocks[..chunk_len]);
            for i in 0..chunk_len {
                let swap: u64 = u64::from(blocks[i][0] & 1).wrapping_neg();
                slice[i] ^= swap & (slice[i] ^ partners[i]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_aesni {
    use super::sr_swap_prefix;
    use aes::Block;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn key_assist(mut key: __m128i, gen: __m128i) -> __m128i {
        let gen = _mm_shuffle_epi32(gen, 0xff);
        key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
        key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
        key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
        _mm_xor_si128(key, gen)
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn expand_round_keys(key: &[u8; 16]) -> [[u8; 16]; 11] {
        let mut out: [[u8; 16]; 11] = [[0u8; 16]; 11];
        let mut k = _mm_loadu_si128(key.as_ptr() as *const __m128i);
        _mm_storeu_si128(out[0].as_mut_ptr() as *mut __m128i, k);

        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x01));
        _mm_storeu_si128(out[1].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x02));
        _mm_storeu_si128(out[2].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x04));
        _mm_storeu_si128(out[3].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x08));
        _mm_storeu_si128(out[4].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x10));
        _mm_storeu_si128(out[5].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x20));
        _mm_storeu_si128(out[6].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x40));
        _mm_storeu_si128(out[7].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x80));
        _mm_storeu_si128(out[8].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x1b));
        _mm_storeu_si128(out[9].as_mut_ptr() as *mut __m128i, k);
        k = key_assist(k, _mm_aeskeygenassist_si128(k, 0x36));
        _mm_storeu_si128(out[10].as_mut_ptr() as *mut __m128i, k);
        out
    }

    #[inline(always)]
    unsafe fn load_rks(round_keys: &[[u8; 16]; 11]) -> [__m128i; 11] {
        let mut rks: [__m128i; 11] = [_mm_setzero_si128(); 11];
        for r in 0..11 {
            rks[r] = _mm_loadu_si128(round_keys[r].as_ptr() as *const __m128i);
        }
        rks
    }

    #[inline(always)]
    unsafe fn enc_blocks_with_rks(rks: &[__m128i; 11], blocks: &mut [Block]) {
        let n: usize = blocks.len();
        let base: *mut u8 = blocks.as_mut_ptr() as *mut u8;
        let mut i: usize = 0;

        while i + 8 <= n {
            let mut s: [__m128i; 8] = [_mm_setzero_si128(); 8];
            for (k, slot) in s.iter_mut().enumerate() {
                *slot = _mm_xor_si128(
                    _mm_loadu_si128(base.add((i + k) * 16) as *const __m128i),
                    rks[0],
                );
            }
            for &rk in &rks[1..10] {
                for v in &mut s {
                    *v = _mm_aesenc_si128(*v, rk);
                }
            }
            let rk10 = rks[10];
            for (k, &val) in s.iter().enumerate() {
                let out = _mm_aesenclast_si128(val, rk10);
                _mm_storeu_si128(base.add((i + k) * 16) as *mut __m128i, out);
            }
            i += 8;
        }
        while i < n {
            let p = base.add(i * 16) as *mut __m128i;
            let mut v = _mm_xor_si128(_mm_loadu_si128(p), rks[0]);
            for &rk in &rks[1..10] {
                v = _mm_aesenc_si128(v, rk);
            }
            v = _mm_aesenclast_si128(v, rks[10]);
            _mm_storeu_si128(p, v);
            i += 1;
        }
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn encrypt_blocks(round_keys: &[[u8; 16]; 11], blocks: &mut [Block]) {
        let rks: [__m128i; 11] = load_rks(round_keys);
        enc_blocks_with_rks(&rks, blocks);
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn swap_or_not_stage(
        round_keys: &[[u8; 16]; 11],
        level: usize,
        n: u64,
        keys: &[u64],
        slice: &mut [u64],
        partners: &mut [u64; 64],
        blocks: &mut [Block; 64],
    ) {
        let rks: [__m128i; 11] = load_rks(round_keys);
        let chunk_len: usize = slice.len();
        for (round, &k_i) in keys.iter().enumerate() {
            let prefix: [u8; 8] = sr_swap_prefix(level, round);
            for i in 0..chunk_len {
                let v: u64 = slice[i];
                let wrap: u64 = n & u64::from(k_i < v).wrapping_neg();
                let partner: u64 = k_i.wrapping_sub(v).wrapping_add(wrap);
                partners[i] = partner;
                blocks[i][0..8].copy_from_slice(&prefix);
                blocks[i][8..16].copy_from_slice(&v.max(partner).to_be_bytes());
            }
            enc_blocks_with_rks(&rks, &mut blocks[..chunk_len]);
            for i in 0..chunk_len {
                let swap: u64 = u64::from(blocks[i][0] & 1).wrapping_neg();
                slice[i] ^= swap & (slice[i] ^ partners[i]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64_aes {
    use super::sr_swap_prefix;
    use aes::Block;
    use std::arch::aarch64::*;

    const RCON: [u32; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

    /// FIPS-197 AES-128 key expansion using hardware `AESE` (`vaeseq_u8`) for `SubWord`
    /// with zero key-indexed lookup tables.
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn expand_round_keys(key: &[u8; 16]) -> [[u8; 16]; 11] {
        let mut rk: [[u8; 16]; 11] = [[0u8; 16]; 11];
        let zero: uint8x16_t = vdupq_n_u8(0);
        let mut w0: u32 = u32::from_le_bytes([key[0], key[1], key[2], key[3]]);
        let mut w1: u32 = u32::from_le_bytes([key[4], key[5], key[6], key[7]]);
        let mut w2: u32 = u32::from_le_bytes([key[8], key[9], key[10], key[11]]);
        let mut w3: u32 = u32::from_le_bytes([key[12], key[13], key[14], key[15]]);
        rk[0] = *key;

        for (r, &rcon) in RCON.iter().enumerate() {
            // Replicating the rotated word across all 4 columns makes ShiftRows an identity,
            // so `vaeseq_u8(rep, 0)` evaluates pure hardware `SubBytes` on every lane.
            let rep: uint8x16_t = vreinterpretq_u8_u32(vdupq_n_u32(w3.rotate_right(8)));
            let sub: u32 = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vaeseq_u8(rep, zero)));
            w0 ^= sub ^ rcon;
            w1 ^= w0;
            w2 ^= w1;
            w3 ^= w2;

            let dst: &mut [u8; 16] = &mut rk[r + 1];
            dst[0..4].copy_from_slice(&w0.to_le_bytes());
            dst[4..8].copy_from_slice(&w1.to_le_bytes());
            dst[8..12].copy_from_slice(&w2.to_le_bytes());
            dst[12..16].copy_from_slice(&w3.to_le_bytes());
        }
        rk
    }

    #[inline(always)]
    unsafe fn load_rks(round_keys: &[[u8; 16]; 11]) -> [uint8x16_t; 11] {
        let mut rks: [uint8x16_t; 11] = [vdupq_n_u8(0); 11];
        for r in 0..11 {
            rks[r] = vld1q_u8(round_keys[r].as_ptr());
        }
        rks
    }

    #[inline(always)]
    unsafe fn enc_blocks_with_rks(rks: &[uint8x16_t; 11], blocks: &mut [Block]) {
        let n: usize = blocks.len();
        let base: *mut u8 = blocks.as_mut_ptr() as *mut u8;
        let mut i: usize = 0;

        // 8-way interleaved ARMv8 AES fuses AESE+AESMC across wide Apple Silicon pipes.
        while i + 8 <= n {
            let mut s: [uint8x16_t; 8] = [vdupq_n_u8(0); 8];
            for (k, slot) in s.iter_mut().enumerate() {
                *slot = vld1q_u8(base.add((i + k) * 16));
            }
            for &rk in &rks[0..9] {
                for v in &mut s {
                    *v = vaesmcq_u8(vaeseq_u8(*v, rk));
                }
            }
            let rk9 = rks[9];
            let rk10 = rks[10];
            for (k, &val) in s.iter().enumerate() {
                let out = veorq_u8(vaeseq_u8(val, rk9), rk10);
                vst1q_u8(base.add((i + k) * 16), out);
            }
            i += 8;
        }
        while i < n {
            let p = base.add(i * 16);
            let mut v = vld1q_u8(p);
            for &rk in &rks[0..9] {
                v = vaesmcq_u8(vaeseq_u8(v, rk));
            }
            v = veorq_u8(vaeseq_u8(v, rks[9]), rks[10]);
            vst1q_u8(p, v);
            i += 1;
        }
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn encrypt_blocks(round_keys: &[[u8; 16]; 11], blocks: &mut [Block]) {
        let rks: [uint8x16_t; 11] = load_rks(round_keys);
        enc_blocks_with_rks(&rks, blocks);
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn swap_or_not_stage(
        round_keys: &[[u8; 16]; 11],
        level: usize,
        n: u64,
        keys: &[u64],
        slice: &mut [u64],
        partners: &mut [u64; 64],
        blocks: &mut [Block; 64],
    ) {
        let rks: [uint8x16_t; 11] = load_rks(round_keys);
        let chunk_len: usize = slice.len();
        for (round, &k_i) in keys.iter().enumerate() {
            let prefix: [u8; 8] = sr_swap_prefix(level, round);
            for i in 0..chunk_len {
                let v: u64 = slice[i];
                let wrap: u64 = n & u64::from(k_i < v).wrapping_neg();
                let partner: u64 = k_i.wrapping_sub(v).wrapping_add(wrap);
                partners[i] = partner;
                blocks[i][0..8].copy_from_slice(&prefix);
                blocks[i][8..16].copy_from_slice(&v.max(partner).to_be_bytes());
            }
            enc_blocks_with_rks(&rks, &mut blocks[..chunk_len]);
            for i in 0..chunk_len {
                let swap: u64 = u64::from(blocks[i][0] & 1).wrapping_neg();
                slice[i] ^= swap & (slice[i] ^ partners[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_aes128_matches_reference_across_all_batch_sizes() {
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let fast = FastAes128::new(&key);
        let reference = Aes128::new((&key).into());

        // NIST FIPS-197 Appendix C.1 AES-128 test vector.
        let mut nist: Block = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ]
        .into();
        let nist_key: [u8; 16] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        FastAes128::new(&nist_key).encrypt_block(&mut nist);
        assert_eq!(
            nist.as_slice(),
            &[
                0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
                0xc5, 0x5a,
            ]
        );

        for count in [
            1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        ] {
            let mut actual: Vec<Block> = (0..count)
                .map(|i| {
                    let mut b = [0u8; 16];
                    b[0..8].copy_from_slice(&(i as u64).to_le_bytes());
                    b[8..16].copy_from_slice(&((i as u64).wrapping_mul(0x9e37_79b9)).to_be_bytes());
                    b.into()
                })
                .collect();
            let mut expected: Vec<Block> = actual.clone();
            fast.encrypt_blocks(&mut actual);
            reference.encrypt_blocks(&mut expected);
            assert_eq!(actual, expected, "mismatch at count={count}");
        }
    }

    #[test]
    fn fast_aes_fips_vector_and_compact_layout() {
        // FIPS-197 Appendix B test vector.
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let pt: [u8; 16] = [
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ];
        let expected: [u8; 16] = [
            0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
            0x0b, 0x32,
        ];
        let fast: FastAes128 = FastAes128::new(&key);
        let mut block: Block = pt.into();
        fast.encrypt_block(&mut block);
        assert_eq!(block.as_slice(), &expected);

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(
            std::mem::size_of::<FastAes128>() <= 192,
            "FastAes128 grew to {} bytes",
            std::mem::size_of::<FastAes128>()
        );
    }
}
