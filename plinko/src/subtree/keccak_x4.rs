//! Hardware-accelerated lane-parallel Keccak-256 (64-byte pair hashing) for fixed-depth SMT folding.
//!
//! Dispatches at runtime to the fastest available ISA:
//! - `x86_64` + `avx512f`: 8-way 512-bit (`__m512i`, `vpternlogq` + `vprolq`, zero spills in 32 `zmm` regs)
//! - `x86_64` + `avx2`: 4-way 256-bit (`__m256i`)
//! - `aarch64` + `sha3`: 2-way 128-bit (`uint64x2_t` with `veor3q_u64`, `vrax1q_u64`, `vxarq_u64`, `vbcaxq_u64`)
//! - portable fallback (`wasm32`, `aarch64` without `sha3`, older CPUs): 1-way scalar Keccak-f[1600]
//!
//! Every path is verified against `tiny_keccak::Keccak::v256` and produces
//! bit-identical 256-bit SMT roots.

use super::{bit_at, Keccak256Smt, SmtHasher};

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const KECCAK_DOMAIN_SEP: u64 = 0x0000_0000_0000_0001;
const KECCAK_PAD_FINAL: u64 = 0x8000_0000_0000_0000;

/// Scalar 1-way Keccak-f[1600] permutation.
#[inline]
fn keccak_f1600_x1(a: &mut [u64; 25]) {
    for &rc in &RC {
        let c0: u64 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        let c1: u64 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        let c2: u64 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        let c3: u64 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        let c4: u64 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

        let d0: u64 = c4 ^ c1.rotate_left(1);
        let d1: u64 = c0 ^ c2.rotate_left(1);
        let d2: u64 = c1 ^ c3.rotate_left(1);
        let d3: u64 = c2 ^ c4.rotate_left(1);
        let d4: u64 = c3 ^ c0.rotate_left(1);

        let b0: u64 = a[0] ^ d0;
        let b10: u64 = (a[1] ^ d1).rotate_left(1);
        let b7: u64 = (a[10] ^ d0).rotate_left(3);
        let b11: u64 = (a[7] ^ d2).rotate_left(6);
        let b17: u64 = (a[11] ^ d1).rotate_left(10);
        let b18: u64 = (a[17] ^ d2).rotate_left(15);
        let b3: u64 = (a[18] ^ d3).rotate_left(21);
        let b5: u64 = (a[3] ^ d3).rotate_left(28);
        let b16: u64 = (a[5] ^ d0).rotate_left(36);
        let b8: u64 = (a[16] ^ d1).rotate_left(45);
        let b21: u64 = (a[8] ^ d3).rotate_left(55);
        let b24: u64 = (a[21] ^ d1).rotate_left(2);
        let b4: u64 = (a[24] ^ d4).rotate_left(14);
        let b15: u64 = (a[4] ^ d4).rotate_left(27);
        let b23: u64 = (a[15] ^ d0).rotate_left(41);
        let b19: u64 = (a[23] ^ d3).rotate_left(56);
        let b13: u64 = (a[19] ^ d4).rotate_left(8);
        let b12: u64 = (a[13] ^ d3).rotate_left(25);
        let b2: u64 = (a[12] ^ d2).rotate_left(43);
        let b20: u64 = (a[2] ^ d2).rotate_left(62);
        let b14: u64 = (a[20] ^ d0).rotate_left(18);
        let b22: u64 = (a[14] ^ d4).rotate_left(39);
        let b9: u64 = (a[22] ^ d2).rotate_left(61);
        let b6: u64 = (a[9] ^ d4).rotate_left(20);
        let b1: u64 = (a[6] ^ d1).rotate_left(44);

        a[0] = (b0 ^ (!b1 & b2)) ^ rc;
        a[1] = b1 ^ (!b2 & b3);
        a[2] = b2 ^ (!b3 & b4);
        a[3] = b3 ^ (!b4 & b0);
        a[4] = b4 ^ (!b0 & b1);

        a[5] = b5 ^ (!b6 & b7);
        a[6] = b6 ^ (!b7 & b8);
        a[7] = b7 ^ (!b8 & b9);
        a[8] = b8 ^ (!b9 & b5);
        a[9] = b9 ^ (!b5 & b6);

        a[10] = b10 ^ (!b11 & b12);
        a[11] = b11 ^ (!b12 & b13);
        a[12] = b12 ^ (!b13 & b14);
        a[13] = b13 ^ (!b14 & b10);
        a[14] = b14 ^ (!b10 & b11);

        a[15] = b15 ^ (!b16 & b17);
        a[16] = b16 ^ (!b17 & b18);
        a[17] = b17 ^ (!b18 & b19);
        a[18] = b18 ^ (!b19 & b15);
        a[19] = b19 ^ (!b15 & b16);

        a[20] = b20 ^ (!b21 & b22);
        a[21] = b21 ^ (!b22 & b23);
        a[22] = b22 ^ (!b23 & b24);
        a[23] = b23 ^ (!b24 & b20);
        a[24] = b24 ^ (!b20 & b21);
    }
}

#[inline(always)]
pub(super) fn bytes_to_u64x4(b: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes(b[0..8].try_into().expect("8B")),
        u64::from_le_bytes(b[8..16].try_into().expect("8B")),
        u64::from_le_bytes(b[16..24].try_into().expect("8B")),
        u64::from_le_bytes(b[24..32].try_into().expect("8B")),
    ]
}

#[inline(always)]
fn u64x4_to_bytes(w: &[u64; 4]) -> [u8; 32] {
    let mut out: [u8; 32] = [0u8; 32];
    out[0..8].copy_from_slice(&w[0].to_le_bytes());
    out[8..16].copy_from_slice(&w[1].to_le_bytes());
    out[16..24].copy_from_slice(&w[2].to_le_bytes());
    out[24..32].copy_from_slice(&w[3].to_le_bytes());
    out
}

/// Fast 64-byte Keccak-256 over two 32-byte nodes (bit-identical to `tiny_keccak::Keccak::v256`).
#[inline]
pub(super) fn keccak256_pair_fast(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let l: [u64; 4] = bytes_to_u64x4(left);
    let r: [u64; 4] = bytes_to_u64x4(right);
    let mut state: [u64; 25] = [0u64; 25];
    state[0] = l[0];
    state[1] = l[1];
    state[2] = l[2];
    state[3] = l[3];
    state[4] = r[0];
    state[5] = r[1];
    state[6] = r[2];
    state[7] = r[3];
    state[8] = KECCAK_DOMAIN_SEP;
    state[16] = KECCAK_PAD_FINAL;
    keccak_f1600_x1(&mut state);
    u64x4_to_bytes(&[state[0], state[1], state[2], state[3]])
}

#[inline]
fn hash_solo_scalar(
    key: &[u8; 32],
    mut cur: [u64; 4],
    from_depth_exclusive: usize,
    to_depth: usize,
    empty_words: &[[u64; 4]; 257],
) -> [u64; 4] {
    for d in (to_depth..from_depth_exclusive).rev() {
        let empty: [u64; 4] = empty_words[d + 1];
        let mask: u64 = u64::from(bit_at(key, d)).wrapping_neg();
        let mut state: [u64; 25] = [0u64; 25];
        for w in 0..4 {
            state[w] = (cur[w] & !mask) | (empty[w] & mask);
            state[4 + w] = (empty[w] & !mask) | (cur[w] & mask);
        }
        state[8] = KECCAK_DOMAIN_SEP;
        state[16] = KECCAK_PAD_FINAL;
        keccak_f1600_x1(&mut state);
        cur = [state[0], state[1], state[2], state[3]];
    }
    cur
}

// ---------------------------------------------------------------------------
// x86_64 AVX-512 (8-way 512-bit zmm, vpternlogq + vprolq)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x86_avx512 {
    use super::*;
    use core::arch::x86_64::*;

    #[inline(never)]
    #[target_feature(enable = "avx512f")]
    unsafe fn keccak_f1600_x8(a: &mut [__m512i; 25]) {
        // 0x96 = a ^ b ^ c; 0xD2 = a ^ (!b & c)
        for &rc in &RC {
            let c0 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[0], a[5], a[10], 0x96),
                a[15],
                a[20],
                0x96,
            );
            let c1 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[1], a[6], a[11], 0x96),
                a[16],
                a[21],
                0x96,
            );
            let c2 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[2], a[7], a[12], 0x96),
                a[17],
                a[22],
                0x96,
            );
            let c3 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[3], a[8], a[13], 0x96),
                a[18],
                a[23],
                0x96,
            );
            let c4 = _mm512_ternarylogic_epi64(
                _mm512_ternarylogic_epi64(a[4], a[9], a[14], 0x96),
                a[19],
                a[24],
                0x96,
            );

            let d0 = _mm512_xor_si512(c4, _mm512_rol_epi64(c1, 1));
            let d1 = _mm512_xor_si512(c0, _mm512_rol_epi64(c2, 1));
            let d2 = _mm512_xor_si512(c1, _mm512_rol_epi64(c3, 1));
            let d3 = _mm512_xor_si512(c2, _mm512_rol_epi64(c4, 1));
            let d4 = _mm512_xor_si512(c3, _mm512_rol_epi64(c0, 1));

            let b0 = _mm512_xor_si512(a[0], d0);
            let b10 = _mm512_rol_epi64(_mm512_xor_si512(a[1], d1), 1);
            let b7 = _mm512_rol_epi64(_mm512_xor_si512(a[10], d0), 3);
            let b11 = _mm512_rol_epi64(_mm512_xor_si512(a[7], d2), 6);
            let b17 = _mm512_rol_epi64(_mm512_xor_si512(a[11], d1), 10);
            let b18 = _mm512_rol_epi64(_mm512_xor_si512(a[17], d2), 15);
            let b3 = _mm512_rol_epi64(_mm512_xor_si512(a[18], d3), 21);
            let b5 = _mm512_rol_epi64(_mm512_xor_si512(a[3], d3), 28);
            let b16 = _mm512_rol_epi64(_mm512_xor_si512(a[5], d0), 36);
            let b8 = _mm512_rol_epi64(_mm512_xor_si512(a[16], d1), 45);
            let b21 = _mm512_rol_epi64(_mm512_xor_si512(a[8], d3), 55);
            let b24 = _mm512_rol_epi64(_mm512_xor_si512(a[21], d1), 2);
            let b4 = _mm512_rol_epi64(_mm512_xor_si512(a[24], d4), 14);
            let b15 = _mm512_rol_epi64(_mm512_xor_si512(a[4], d4), 27);
            let b23 = _mm512_rol_epi64(_mm512_xor_si512(a[15], d0), 41);
            let b19 = _mm512_rol_epi64(_mm512_xor_si512(a[23], d3), 56);
            let b13 = _mm512_rol_epi64(_mm512_xor_si512(a[19], d4), 8);
            let b12 = _mm512_rol_epi64(_mm512_xor_si512(a[13], d3), 25);
            let b2 = _mm512_rol_epi64(_mm512_xor_si512(a[12], d2), 43);
            let b20 = _mm512_rol_epi64(_mm512_xor_si512(a[2], d2), 62);
            let b14 = _mm512_rol_epi64(_mm512_xor_si512(a[20], d0), 18);
            let b22 = _mm512_rol_epi64(_mm512_xor_si512(a[14], d4), 39);
            let b9 = _mm512_rol_epi64(_mm512_xor_si512(a[22], d2), 61);
            let b6 = _mm512_rol_epi64(_mm512_xor_si512(a[9], d4), 20);
            let b1 = _mm512_rol_epi64(_mm512_xor_si512(a[6], d1), 44);

            a[0] = _mm512_xor_si512(
                _mm512_ternarylogic_epi64(b0, b1, b2, 0xD2),
                _mm512_set1_epi64(rc as i64),
            );
            a[1] = _mm512_ternarylogic_epi64(b1, b2, b3, 0xD2);
            a[2] = _mm512_ternarylogic_epi64(b2, b3, b4, 0xD2);
            a[3] = _mm512_ternarylogic_epi64(b3, b4, b0, 0xD2);
            a[4] = _mm512_ternarylogic_epi64(b4, b0, b1, 0xD2);

            a[5] = _mm512_ternarylogic_epi64(b5, b6, b7, 0xD2);
            a[6] = _mm512_ternarylogic_epi64(b6, b7, b8, 0xD2);
            a[7] = _mm512_ternarylogic_epi64(b7, b8, b9, 0xD2);
            a[8] = _mm512_ternarylogic_epi64(b8, b9, b5, 0xD2);
            a[9] = _mm512_ternarylogic_epi64(b9, b5, b6, 0xD2);

            a[10] = _mm512_ternarylogic_epi64(b10, b11, b12, 0xD2);
            a[11] = _mm512_ternarylogic_epi64(b11, b12, b13, 0xD2);
            a[12] = _mm512_ternarylogic_epi64(b12, b13, b14, 0xD2);
            a[13] = _mm512_ternarylogic_epi64(b13, b14, b10, 0xD2);
            a[14] = _mm512_ternarylogic_epi64(b14, b10, b11, 0xD2);

            a[15] = _mm512_ternarylogic_epi64(b15, b16, b17, 0xD2);
            a[16] = _mm512_ternarylogic_epi64(b16, b17, b18, 0xD2);
            a[17] = _mm512_ternarylogic_epi64(b17, b18, b19, 0xD2);
            a[18] = _mm512_ternarylogic_epi64(b18, b19, b15, 0xD2);
            a[19] = _mm512_ternarylogic_epi64(b19, b15, b16, 0xD2);

            a[20] = _mm512_ternarylogic_epi64(b20, b21, b22, 0xD2);
            a[21] = _mm512_ternarylogic_epi64(b21, b22, b23, 0xD2);
            a[22] = _mm512_ternarylogic_epi64(b22, b23, b24, 0xD2);
            a[23] = _mm512_ternarylogic_epi64(b23, b24, b20, 0xD2);
            a[24] = _mm512_ternarylogic_epi64(b24, b20, b21, 0xD2);
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn fold_solo_ordered(
        leaves: &mut [([u8; 32], [u8; 32])],
        solo_tops: &[usize],
        order: &[usize],
        empty_words: &[[u64; 4]; 257],
    ) {
        let zero = _mm512_setzero_si512();
        let dom = _mm512_set1_epi64(KECCAK_DOMAIN_SEP as i64);
        let pad = _mm512_set1_epi64(KECCAK_PAD_FINAL as i64);

        let n: usize = order.len();
        let mut i: usize = 0;
        while i < n {
            let rem: usize = n - i;
            if rem == 1 {
                let idx: usize = order[i];
                let words: [u64; 4] = hash_solo_scalar(
                    &leaves[idx].0,
                    bytes_to_u64x4(&leaves[idx].1),
                    256,
                    solo_tops[idx],
                    empty_words,
                );
                leaves[idx].1 = u64x4_to_bytes(&words);
                break;
            }

            let lanes: usize = rem.min(8);
            let mut top_max: usize = 0;
            let mut keys_buf: [[u8; 32]; 8] = [[0u8; 32]; 8];
            let mut init_words: [[u64; 8]; 4] = [[0u64; 8]; 4];
            for l in 0..lanes {
                let idx: usize = order[i + l];
                top_max = top_max.max(solo_tops[idx]);
                keys_buf[l] = leaves[idx].0;
                let hw: [u64; 4] = bytes_to_u64x4(&leaves[idx].1);
                for w in 0..4 {
                    init_words[w][l] = hw[w];
                }
            }
            let mut cur: [__m512i; 4] = [
                _mm512_loadu_si512(init_words[0].as_ptr().cast()),
                _mm512_loadu_si512(init_words[1].as_ptr().cast()),
                _mm512_loadu_si512(init_words[2].as_ptr().cast()),
                _mm512_loadu_si512(init_words[3].as_ptr().cast()),
            ];

            for d in (top_max..256).rev() {
                let empty: [u64; 4] = empty_words[d + 1];
                let mut bitmask: u8 = 0;
                for (l, key) in keys_buf.iter().enumerate().take(lanes) {
                    bitmask |= bit_at(key, d) << l;
                }
                let mut state: [__m512i; 25] = [zero; 25];
                for w in 0..4 {
                    let ew = _mm512_set1_epi64(empty[w] as i64);
                    // bit == 0 => left = cur, right = empty; bit == 1 => left = empty, right = cur
                    state[w] = _mm512_mask_blend_epi64(bitmask, cur[w], ew);
                    state[4 + w] = _mm512_mask_blend_epi64(bitmask, ew, cur[w]);
                }
                state[8] = dom;
                state[16] = pad;
                keccak_f1600_x8(&mut state);
                cur = [state[0], state[1], state[2], state[3]];
            }

            let mut out_words: [[u64; 8]; 4] = [[0u64; 8]; 4];
            for w in 0..4 {
                _mm512_storeu_si512(out_words[w].as_mut_ptr().cast(), cur[w]);
            }
            for l in 0..lanes {
                let idx: usize = order[i + l];
                let mut lane_words: [u64; 4] = [
                    out_words[0][l],
                    out_words[1][l],
                    out_words[2][l],
                    out_words[3][l],
                ];
                let target_top: usize = solo_tops[idx];
                if target_top < top_max {
                    lane_words = hash_solo_scalar(
                        &keys_buf[l],
                        lane_words,
                        top_max,
                        target_top,
                        empty_words,
                    );
                }
                leaves[idx].1 = u64x4_to_bytes(&lane_words);
            }
            i += lanes;
        }
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 (4-way 256-bit ymm)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x86_avx2 {
    use super::*;
    use core::arch::x86_64::*;

    macro_rules! rotl256 {
        ($v:expr, $l:literal, $r:literal) => {{
            let v = $v;
            _mm256_or_si256(_mm256_slli_epi64::<$l>(v), _mm256_srli_epi64::<$r>(v))
        }};
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn chi256(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        _mm256_xor_si256(a, _mm256_andnot_si256(b, c))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn keccak_f1600_x4(a: &mut [__m256i; 25]) {
        for &rc in &RC {
            let c0 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[0], a[5]), _mm256_xor_si256(a[10], a[15])),
                a[20],
            );
            let c1 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[1], a[6]), _mm256_xor_si256(a[11], a[16])),
                a[21],
            );
            let c2 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[2], a[7]), _mm256_xor_si256(a[12], a[17])),
                a[22],
            );
            let c3 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[3], a[8]), _mm256_xor_si256(a[13], a[18])),
                a[23],
            );
            let c4 = _mm256_xor_si256(
                _mm256_xor_si256(_mm256_xor_si256(a[4], a[9]), _mm256_xor_si256(a[14], a[19])),
                a[24],
            );

            let d0 = _mm256_xor_si256(c4, rotl256!(c1, 1, 63));
            let d1 = _mm256_xor_si256(c0, rotl256!(c2, 1, 63));
            let d2 = _mm256_xor_si256(c1, rotl256!(c3, 1, 63));
            let d3 = _mm256_xor_si256(c2, rotl256!(c4, 1, 63));
            let d4 = _mm256_xor_si256(c3, rotl256!(c0, 1, 63));

            let b0 = _mm256_xor_si256(a[0], d0);
            let b10 = rotl256!(_mm256_xor_si256(a[1], d1), 1, 63);
            let b7 = rotl256!(_mm256_xor_si256(a[10], d0), 3, 61);
            let b11 = rotl256!(_mm256_xor_si256(a[7], d2), 6, 58);
            let b17 = rotl256!(_mm256_xor_si256(a[11], d1), 10, 54);
            let b18 = rotl256!(_mm256_xor_si256(a[17], d2), 15, 49);
            let b3 = rotl256!(_mm256_xor_si256(a[18], d3), 21, 43);
            let b5 = rotl256!(_mm256_xor_si256(a[3], d3), 28, 36);
            let b16 = rotl256!(_mm256_xor_si256(a[5], d0), 36, 28);
            let b8 = rotl256!(_mm256_xor_si256(a[16], d1), 45, 19);
            let b21 = rotl256!(_mm256_xor_si256(a[8], d3), 55, 9);
            let b24 = rotl256!(_mm256_xor_si256(a[21], d1), 2, 62);
            let b4 = rotl256!(_mm256_xor_si256(a[24], d4), 14, 50);
            let b15 = rotl256!(_mm256_xor_si256(a[4], d4), 27, 37);
            let b23 = rotl256!(_mm256_xor_si256(a[15], d0), 41, 23);
            let b19 = rotl256!(_mm256_xor_si256(a[23], d3), 56, 8);
            let b13 = rotl256!(_mm256_xor_si256(a[19], d4), 8, 56);
            let b12 = rotl256!(_mm256_xor_si256(a[13], d3), 25, 39);
            let b2 = rotl256!(_mm256_xor_si256(a[12], d2), 43, 21);
            let b20 = rotl256!(_mm256_xor_si256(a[2], d2), 62, 2);
            let b14 = rotl256!(_mm256_xor_si256(a[20], d0), 18, 46);
            let b22 = rotl256!(_mm256_xor_si256(a[14], d4), 39, 25);
            let b9 = rotl256!(_mm256_xor_si256(a[22], d2), 61, 3);
            let b6 = rotl256!(_mm256_xor_si256(a[9], d4), 20, 44);
            let b1 = rotl256!(_mm256_xor_si256(a[6], d1), 44, 20);

            a[0] = _mm256_xor_si256(chi256(b0, b1, b2), _mm256_set1_epi64x(rc as i64));
            a[1] = chi256(b1, b2, b3);
            a[2] = chi256(b2, b3, b4);
            a[3] = chi256(b3, b4, b0);
            a[4] = chi256(b4, b0, b1);

            a[5] = chi256(b5, b6, b7);
            a[6] = chi256(b6, b7, b8);
            a[7] = chi256(b7, b8, b9);
            a[8] = chi256(b8, b9, b5);
            a[9] = chi256(b9, b5, b6);

            a[10] = chi256(b10, b11, b12);
            a[11] = chi256(b11, b12, b13);
            a[12] = chi256(b12, b13, b14);
            a[13] = chi256(b13, b14, b10);
            a[14] = chi256(b14, b10, b11);

            a[15] = chi256(b15, b16, b17);
            a[16] = chi256(b16, b17, b18);
            a[17] = chi256(b17, b18, b19);
            a[18] = chi256(b18, b19, b15);
            a[19] = chi256(b19, b15, b16);

            a[20] = chi256(b20, b21, b22);
            a[21] = chi256(b21, b22, b23);
            a[22] = chi256(b22, b23, b24);
            a[23] = chi256(b23, b24, b20);
            a[24] = chi256(b24, b20, b21);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn fold_solo_ordered(
        leaves: &mut [([u8; 32], [u8; 32])],
        solo_tops: &[usize],
        order: &[usize],
        empty_words: &[[u64; 4]; 257],
    ) {
        let zero = _mm256_setzero_si256();
        let dom = _mm256_set1_epi64x(KECCAK_DOMAIN_SEP as i64);
        let pad = _mm256_set1_epi64x(KECCAK_PAD_FINAL as i64);

        let n: usize = order.len();
        let mut i: usize = 0;
        while i < n {
            let rem: usize = n - i;
            if rem == 1 {
                let idx: usize = order[i];
                let words: [u64; 4] = hash_solo_scalar(
                    &leaves[idx].0,
                    bytes_to_u64x4(&leaves[idx].1),
                    256,
                    solo_tops[idx],
                    empty_words,
                );
                leaves[idx].1 = u64x4_to_bytes(&words);
                break;
            }

            let lanes: usize = rem.min(4);
            let mut top_max: usize = 0;
            let mut keys_buf: [[u8; 32]; 4] = [[0u8; 32]; 4];
            let mut init_words: [[u64; 4]; 4] = [[0u64; 4]; 4];
            for l in 0..lanes {
                let idx: usize = order[i + l];
                top_max = top_max.max(solo_tops[idx]);
                keys_buf[l] = leaves[idx].0;
                let hw: [u64; 4] = bytes_to_u64x4(&leaves[idx].1);
                for w in 0..4 {
                    init_words[w][l] = hw[w];
                }
            }
            let mut cur: [__m256i; 4] = [
                _mm256_loadu_si256(init_words[0].as_ptr().cast()),
                _mm256_loadu_si256(init_words[1].as_ptr().cast()),
                _mm256_loadu_si256(init_words[2].as_ptr().cast()),
                _mm256_loadu_si256(init_words[3].as_ptr().cast()),
            ];

            for d in (top_max..256).rev() {
                let empty: [u64; 4] = empty_words[d + 1];
                let mut mask_arr: [i64; 4] = [0i64; 4];
                for (slot, key) in mask_arr.iter_mut().zip(&keys_buf).take(lanes) {
                    *slot = u64::from(bit_at(key, d)).wrapping_neg() as i64;
                }
                let mask = _mm256_loadu_si256(mask_arr.as_ptr().cast());
                let mut state: [__m256i; 25] = [zero; 25];
                for w in 0..4 {
                    let ew = _mm256_set1_epi64x(empty[w] as i64);
                    state[w] = _mm256_blendv_epi8(cur[w], ew, mask);
                    state[4 + w] = _mm256_blendv_epi8(ew, cur[w], mask);
                }
                state[8] = dom;
                state[16] = pad;
                keccak_f1600_x4(&mut state);
                cur = [state[0], state[1], state[2], state[3]];
            }

            let mut out_words: [[u64; 4]; 4] = [[0u64; 4]; 4];
            for w in 0..4 {
                _mm256_storeu_si256(out_words[w].as_mut_ptr().cast(), cur[w]);
            }
            for l in 0..lanes {
                let idx: usize = order[i + l];
                let mut lane_words: [u64; 4] = [
                    out_words[0][l],
                    out_words[1][l],
                    out_words[2][l],
                    out_words[3][l],
                ];
                let target_top: usize = solo_tops[idx];
                if target_top < top_max {
                    lane_words = hash_solo_scalar(
                        &keys_buf[l],
                        lane_words,
                        top_max,
                        target_top,
                        empty_words,
                    );
                }
                leaves[idx].1 = u64x4_to_bytes(&lane_words);
            }
            i += lanes;
        }
    }
}

// ---------------------------------------------------------------------------
// aarch64 ARMv8.2-SHA3 (2-way 128-bit uint64x2_t: eor3, rax1, xar, bcax)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod arm_sha3 {
    use super::*;
    use core::arch::aarch64::*;

    #[inline(never)]
    #[target_feature(enable = "sha3")]
    unsafe fn keccak_f1600_x2_sha3(a: &mut [uint64x2_t; 25]) {
        for &rc in &RC {
            let c0 = veor3q_u64(veor3q_u64(a[0], a[5], a[10]), a[15], a[20]);
            let c1 = veor3q_u64(veor3q_u64(a[1], a[6], a[11]), a[16], a[21]);
            let c2 = veor3q_u64(veor3q_u64(a[2], a[7], a[12]), a[17], a[22]);
            let c3 = veor3q_u64(veor3q_u64(a[3], a[8], a[13]), a[18], a[23]);
            let c4 = veor3q_u64(veor3q_u64(a[4], a[9], a[14]), a[19], a[24]);

            // vrax1q_u64(x, y) = x ^ rotl(y, 1)
            let d0 = vrax1q_u64(c4, c1);
            let d1 = vrax1q_u64(c0, c2);
            let d2 = vrax1q_u64(c1, c3);
            let d3 = vrax1q_u64(c2, c4);
            let d4 = vrax1q_u64(c3, c0);

            // vxarq_u64::<R>(x, y) = rotr(x ^ y, R) = rotl(x ^ y, 64 - R)
            let b0 = veorq_u64(a[0], d0);
            let b10 = vxarq_u64::<63>(a[1], d1);
            let b7 = vxarq_u64::<61>(a[10], d0);
            let b11 = vxarq_u64::<58>(a[7], d2);
            let b17 = vxarq_u64::<54>(a[11], d1);
            let b18 = vxarq_u64::<49>(a[17], d2);
            let b3 = vxarq_u64::<43>(a[18], d3);
            let b5 = vxarq_u64::<36>(a[3], d3);
            let b16 = vxarq_u64::<28>(a[5], d0);
            let b8 = vxarq_u64::<19>(a[16], d1);
            let b21 = vxarq_u64::<9>(a[8], d3);
            let b24 = vxarq_u64::<62>(a[21], d1);
            let b4 = vxarq_u64::<50>(a[24], d4);
            let b15 = vxarq_u64::<37>(a[4], d4);
            let b23 = vxarq_u64::<23>(a[15], d0);
            let b19 = vxarq_u64::<8>(a[23], d3);
            let b13 = vxarq_u64::<56>(a[19], d4);
            let b12 = vxarq_u64::<39>(a[13], d3);
            let b2 = vxarq_u64::<21>(a[12], d2);
            let b20 = vxarq_u64::<2>(a[2], d2);
            let b14 = vxarq_u64::<46>(a[20], d0);
            let b22 = vxarq_u64::<25>(a[14], d4);
            let b9 = vxarq_u64::<3>(a[22], d2);
            let b6 = vxarq_u64::<44>(a[9], d4);
            let b1 = vxarq_u64::<20>(a[6], d1);

            // vbcaxq_u64(a, c, b) = a ^ (c & !b)
            a[0] = veorq_u64(vbcaxq_u64(b0, b2, b1), vdupq_n_u64(rc));
            a[1] = vbcaxq_u64(b1, b3, b2);
            a[2] = vbcaxq_u64(b2, b4, b3);
            a[3] = vbcaxq_u64(b3, b0, b4);
            a[4] = vbcaxq_u64(b4, b1, b0);

            a[5] = vbcaxq_u64(b5, b7, b6);
            a[6] = vbcaxq_u64(b6, b8, b7);
            a[7] = vbcaxq_u64(b7, b9, b8);
            a[8] = vbcaxq_u64(b8, b5, b9);
            a[9] = vbcaxq_u64(b9, b6, b5);

            a[10] = vbcaxq_u64(b10, b12, b11);
            a[11] = vbcaxq_u64(b11, b13, b12);
            a[12] = vbcaxq_u64(b12, b14, b13);
            a[13] = vbcaxq_u64(b13, b10, b14);
            a[14] = vbcaxq_u64(b14, b11, b10);

            a[15] = vbcaxq_u64(b15, b17, b16);
            a[16] = vbcaxq_u64(b16, b18, b17);
            a[17] = vbcaxq_u64(b17, b19, b18);
            a[18] = vbcaxq_u64(b18, b15, b19);
            a[19] = vbcaxq_u64(b19, b16, b15);

            a[20] = vbcaxq_u64(b20, b22, b21);
            a[21] = vbcaxq_u64(b21, b23, b22);
            a[22] = vbcaxq_u64(b22, b24, b23);
            a[23] = vbcaxq_u64(b23, b20, b24);
            a[24] = vbcaxq_u64(b24, b21, b20);
        }
    }

    #[target_feature(enable = "sha3")]
    pub(super) unsafe fn fold_solo_ordered(
        leaves: &mut [([u8; 32], [u8; 32])],
        solo_tops: &[usize],
        order: &[usize],
        empty_words: &[[u64; 4]; 257],
    ) {
        let zero = vdupq_n_u64(0);
        let dom = vdupq_n_u64(KECCAK_DOMAIN_SEP);
        let pad = vdupq_n_u64(KECCAK_PAD_FINAL);

        let n: usize = order.len();
        let mut i: usize = 0;
        while i + 2 <= n {
            let idx0: usize = order[i];
            let idx1: usize = order[i + 1];
            let top_max: usize = solo_tops[idx0].max(solo_tops[idx1]);
            let k0: [u8; 32] = leaves[idx0].0;
            let k1: [u8; 32] = leaves[idx1].0;
            let h0: [u64; 4] = bytes_to_u64x4(&leaves[idx0].1);
            let h1: [u64; 4] = bytes_to_u64x4(&leaves[idx1].1);

            let mut cur: [uint64x2_t; 4] = [
                vld1q_u64([h0[0], h1[0]].as_ptr()),
                vld1q_u64([h0[1], h1[1]].as_ptr()),
                vld1q_u64([h0[2], h1[2]].as_ptr()),
                vld1q_u64([h0[3], h1[3]].as_ptr()),
            ];

            for d in (top_max..256).rev() {
                let empty: [u64; 4] = empty_words[d + 1];
                let mask_arr: [u64; 2] = [
                    u64::from(bit_at(&k0, d)).wrapping_neg(),
                    u64::from(bit_at(&k1, d)).wrapping_neg(),
                ];
                let mask = vld1q_u64(mask_arr.as_ptr());
                let mut state: [uint64x2_t; 25] = [zero; 25];
                for w in 0..4 {
                    let ew = vdupq_n_u64(empty[w]);
                    // vbslq_u64(mask, if_1, if_0)
                    state[w] = vbslq_u64(mask, ew, cur[w]);
                    state[4 + w] = vbslq_u64(mask, cur[w], ew);
                }
                state[8] = dom;
                state[16] = pad;
                keccak_f1600_x2_sha3(&mut state);
                cur = [state[0], state[1], state[2], state[3]];
            }

            let mut out_words: [[u64; 2]; 4] = [[0u64; 2]; 4];
            for w in 0..4 {
                vst1q_u64(out_words[w].as_mut_ptr(), cur[w]);
            }
            for (l, (idx, key)) in [(idx0, &k0), (idx1, &k1)].into_iter().enumerate() {
                let mut lane_words: [u64; 4] = [
                    out_words[0][l],
                    out_words[1][l],
                    out_words[2][l],
                    out_words[3][l],
                ];
                let target_top: usize = solo_tops[idx];
                if target_top < top_max {
                    lane_words =
                        hash_solo_scalar(key, lane_words, top_max, target_top, empty_words);
                }
                leaves[idx].1 = u64x4_to_bytes(&lane_words);
            }
            i += 2;
        }

        while i < n {
            let idx: usize = order[i];
            let words: [u64; 4] = hash_solo_scalar(
                &leaves[idx].0,
                bytes_to_u64x4(&leaves[idx].1),
                256,
                solo_tops[idx],
                empty_words,
            );
            leaves[idx].1 = u64x4_to_bytes(&words);
            i += 1;
        }
    }
}

fn fold_solo_scalar_ordered(
    leaves: &mut [([u8; 32], [u8; 32])],
    solo_tops: &[usize],
    order: &[usize],
    empty_words: &[[u64; 4]; 257],
) {
    for &idx in order {
        let words: [u64; 4] = hash_solo_scalar(
            &leaves[idx].0,
            bytes_to_u64x4(&leaves[idx].1),
            256,
            solo_tops[idx],
            empty_words,
        );
        leaves[idx].1 = u64x4_to_bytes(&words);
    }
}

/// Number of shared MSB bits of two distinct 256-bit keys (`0..=255`).
#[inline]
fn lcp_bits(a: &[u8; 32], b: &[u8; 32]) -> usize {
    for chunk in 0..4 {
        let off: usize = chunk * 8;
        let wa: u64 = u64::from_be_bytes(a[off..off + 8].try_into().expect("8B"));
        let wb: u64 = u64::from_be_bytes(b[off..off + 8].try_into().expect("8B"));
        let diff: u64 = wa ^ wb;
        if diff != 0 {
            return chunk * 64 + diff.leading_zeros() as usize;
        }
    }
    256
}

fn fold_prefolded(
    hasher: &Keccak256Smt,
    leaves: &[([u8; 32], [u8; 32])],
    solo_tops: &[usize],
    depth: usize,
) -> [u8; 32] {
    if leaves.is_empty() {
        return hasher.empty_node(depth);
    }
    if leaves.len() == 1 {
        debug_assert_eq!(depth, solo_tops[0]);
        return leaves[0].1;
    }
    debug_assert!(depth < 256, "duplicate SMT keys passed to fold_prefolded");
    let split: usize = leaves.partition_point(|(k, _)| bit_at(k, depth) == 0);
    let left: [u8; 32] = fold_prefolded(hasher, &leaves[..split], &solo_tops[..split], depth + 1);
    let right: [u8; 32] = fold_prefolded(hasher, &leaves[split..], &solo_tops[split..], depth + 1);
    keccak256_pair_fast(&left, &right)
}

fn dispatch_fold_solo_ordered(
    leaves: &mut [([u8; 32], [u8; 32])],
    solo_tops: &[usize],
    order: &[usize],
    empty_words: &[[u64; 4]; 257],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: CPU feature `avx512f` checked immediately above.
            unsafe {
                x86_avx512::fold_solo_ordered(leaves, solo_tops, order, empty_words);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature `avx2` checked immediately above.
            unsafe {
                x86_avx2::fold_solo_ordered(leaves, solo_tops, order, empty_words);
            }
            return;
        }
        fold_solo_scalar_ordered(leaves, solo_tops, order, empty_words);
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            // SAFETY: CPU feature `sha3` checked immediately above.
            unsafe {
                arm_sha3::fold_solo_ordered(leaves, solo_tops, order, empty_words);
            }
            return;
        }
        fold_solo_scalar_ordered(leaves, solo_tops, order, empty_words);
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        fold_solo_scalar_ordered(leaves, solo_tops, order, empty_words);
    }
}

/// Folds multiple buckets' strictly sorted `(smt_key, leaf_hash)` slices up to
/// `cut_depth` in one cross-bucket SIMD batch, grouping leaves by solo-suffix
/// height (`solo_top`) so vector lanes stay full and aligned across buckets.
///
/// Keys within each bucket must be strictly sorted and share their first
/// `cut_depth` bits (different buckets may have different prefixes).
pub(super) fn fold_keccak_buckets_batch(
    hasher: &Keccak256Smt,
    empty_words: &[[u64; 4]; 257],
    buckets: &[&[([u8; 32], [u8; 32])]],
    cut_depth: usize,
    out: &mut [[u8; 32]],
) {
    assert_eq!(buckets.len(), out.len());
    let empty_cut: [u8; 32] = hasher.empty_node(cut_depth);
    let total_leaves: usize = buckets.iter().map(|b| b.len()).sum();
    if total_leaves == 0 {
        out.fill(empty_cut);
        return;
    }
    if total_leaves == 1 {
        for (leaves, dst) in buckets.iter().zip(out.iter_mut()) {
            if leaves.is_empty() {
                *dst = empty_cut;
            } else {
                let cur: [u64; 4] = hash_solo_scalar(
                    &leaves[0].0,
                    bytes_to_u64x4(&leaves[0].1),
                    256,
                    cut_depth,
                    empty_words,
                );
                *dst = u64x4_to_bytes(&cur);
            }
        }
        return;
    }

    let mut flat_leaves: Vec<([u8; 32], [u8; 32])> = Vec::with_capacity(total_leaves);
    let mut solo_tops: Vec<usize> = Vec::with_capacity(total_leaves);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(buckets.len());

    for &leaves in buckets {
        let start: usize = flat_leaves.len();
        let n: usize = leaves.len();
        flat_leaves.extend_from_slice(leaves);
        if n == 1 {
            solo_tops.push(cut_depth);
        } else if n > 1 {
            for i in 0..n {
                let left_lcp: usize = if i > 0 {
                    lcp_bits(&leaves[i - 1].0, &leaves[i].0)
                } else {
                    0
                };
                let right_lcp: usize = if i + 1 < n {
                    lcp_bits(&leaves[i].0, &leaves[i + 1].0)
                } else {
                    0
                };
                solo_tops.push((left_lcp.max(right_lcp) + 1).max(cut_depth));
            }
        }
        ranges.push((start, n));
    }

    // Exact O(total_leaves) counting sort by solo_top so consecutive SIMD lanes
    // share the same solo-suffix height with minimal scalar tail work.
    let mut counts: [usize; 257] = [0; 257];
    for &top in &solo_tops {
        counts[top] += 1;
    }
    let mut offsets: [usize; 257] = [0; 257];
    let mut acc: usize = 0;
    for t in 0..=256 {
        offsets[t] = acc;
        acc += counts[t];
    }
    let mut order: Vec<usize> = vec![0; total_leaves];
    for (idx, &top) in solo_tops.iter().enumerate() {
        order[offsets[top]] = idx;
        offsets[top] += 1;
    }

    dispatch_fold_solo_ordered(&mut flat_leaves, &solo_tops, &order, empty_words);

    for (dst, (start, len)) in out.iter_mut().zip(ranges) {
        *dst = match len {
            0 => empty_cut,
            1 => flat_leaves[start].1,
            _ => fold_prefolded(
                hasher,
                &flat_leaves[start..start + len],
                &solo_tops[start..start + len],
                cut_depth,
            ),
        };
    }
}

/// Folds a strictly sorted slice of `(smt_key, leaf_hash)` pairs sharing the
/// top `cut_depth` bits into their Keccak-256 SMT subtree root using
/// runtime-dispatched SIMD Keccak-f[1600] over all leaves' independent solo
/// suffixes.
pub(super) fn fold_keccak_bucket_leaves(
    hasher: &Keccak256Smt,
    empty_words: &[[u64; 4]; 257],
    sorted_leaves: &[([u8; 32], [u8; 32])],
    cut_depth: usize,
) -> [u8; 32] {
    let mut root: [u8; 32] = [0u8; 32];
    fold_keccak_buckets_batch(
        hasher,
        empty_words,
        &[sorted_leaves],
        cut_depth,
        std::slice::from_mut(&mut root),
    );
    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtree::fold_sorted_subtree;
    use tiny_keccak::{Hasher as _, Keccak};

    fn ref_keccak256_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        let mut keccak = Keccak::v256();
        keccak.update(left);
        keccak.update(right);
        let mut out = [0u8; 32];
        keccak.finalize(&mut out);
        out
    }

    #[test]
    fn keccak256_pair_fast_matches_tiny_keccak() {
        for seed in 0u64..64 {
            let l: [u8; 32] = *blake3::hash(&seed.to_le_bytes()).as_bytes();
            let r: [u8; 32] = *blake3::hash(&(seed ^ 0xA5A5_5A5A).to_le_bytes()).as_bytes();
            assert_eq!(keccak256_pair_fast(&l, &r), ref_keccak256_pair(&l, &r));
        }
        assert_eq!(
            keccak256_pair_fast(&[0u8; 32], &[0u8; 32]),
            ref_keccak256_pair(&[0u8; 32], &[0u8; 32])
        );
        assert_eq!(
            keccak256_pair_fast(&[0xFFu8; 32], &[0xAAu8; 32]),
            ref_keccak256_pair(&[0xFFu8; 32], &[0xAAu8; 32])
        );
    }

    #[test]
    fn fold_keccak_bucket_leaves_matches_reference_across_sizes_and_edge_cases() {
        let smt: Keccak256Smt = Keccak256Smt::new();

        for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 37] {
            let mut leaves: Vec<([u8; 32], [u8; 32])> = (0..count)
                .map(|i| {
                    let mut key: [u8; 32] =
                        *blake3::hash(&(i as u64 + count as u64 * 1000).to_le_bytes()).as_bytes();
                    key[0] = 0xAB;
                    key[1] = 0xCD;
                    let val: [u8; 32] = *blake3::hash(&(i as u64 + 99999).to_le_bytes()).as_bytes();
                    (key, val)
                })
                .collect();
            leaves.sort_unstable_by_key(|(k, _)| *k);

            let expected: [u8; 32] = fold_sorted_subtree(&smt, &leaves, 16);
            let actual: [u8; 32] = smt.fold_bucket_leaves(&leaves, 16);
            assert_eq!(actual, expected, "mismatch for count={count}");
        }

        // Edge case: two keys differing ONLY at bit 255 (the very last bit).
        let mut k0 = [0u8; 32];
        k0[0] = 0x12;
        k0[1] = 0x34;
        let mut k1 = k0;
        k1[31] = 1;
        let mut k2 = k0;
        k2[2] = 0x80;
        let mut k3 = k0;
        k3[2] = 0x80;
        k3[15] = 0x01;
        let mut k4 = k0;
        k4[2] = 0xC0;

        let mut edge_leaves: Vec<([u8; 32], [u8; 32])> = [k0, k1, k2, k3, k4]
            .iter()
            .enumerate()
            .map(|(idx, &k)| (k, [idx as u8 + 1; 32]))
            .collect();
        edge_leaves.sort_unstable_by_key(|(k, _)| *k);

        let expected: [u8; 32] = fold_sorted_subtree(&smt, &edge_leaves, 16);
        let actual: [u8; 32] = smt.fold_bucket_leaves(&edge_leaves, 16);
        assert_eq!(actual, expected, "mismatch on bit-255 edge case");

        // Explicitly exercise the AVX2 path even on AVX-512 CPUs and the scalar path everywhere.
        let mut solo_tops: Vec<usize> = Vec::with_capacity(edge_leaves.len());
        for i in 0..edge_leaves.len() {
            let l: usize = if i > 0 {
                lcp_bits(&edge_leaves[i - 1].0, &edge_leaves[i].0)
            } else {
                0
            };
            let r: usize = if i + 1 < edge_leaves.len() {
                lcp_bits(&edge_leaves[i].0, &edge_leaves[i + 1].0)
            } else {
                0
            };
            solo_tops.push((l.max(r) + 1).max(16));
        }
        let mut scalar_folded: Vec<([u8; 32], [u8; 32])> = edge_leaves.clone();
        let identity_order: Vec<usize> = (0..edge_leaves.len()).collect();
        fold_solo_scalar_ordered(
            &mut scalar_folded,
            &solo_tops,
            &identity_order,
            &super::super::keccak_empty_tables().u64s,
        );
        assert_eq!(
            fold_prefolded(&smt, &scalar_folded, &solo_tops, 16),
            expected,
            "scalar fallback mismatch"
        );
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut avx2_folded: Vec<([u8; 32], [u8; 32])> = edge_leaves.clone();
            unsafe {
                x86_avx2::fold_solo_ordered(
                    &mut avx2_folded,
                    &solo_tops,
                    &identity_order,
                    &super::super::keccak_empty_tables().u64s,
                );
            }
            assert_eq!(
                fold_prefolded(&smt, &avx2_folded, &solo_tops, 16),
                expected,
                "avx2 path mismatch (edge leaves)"
            );

            // Exercise the 4-way AVX2 vector permutation loop with deep solo suffixes
            // (keys sharing the 16-bit bucket prefix and differing at bit 16 => solo_top = 17).
            let deep_leaves: Vec<([u8; 32], [u8; 32])> = (0u8..4)
                .map(|idx| {
                    let mut k: [u8; 32] = [0x12; 32];
                    k[0] = 0xAA;
                    k[1] = 0x55;
                    k[2] = idx << 6;
                    let mut v: [u8; 32] = [0u8; 32];
                    v[0] = idx.wrapping_add(1);
                    (k, Keccak256Smt::hash_bytes(&v))
                })
                .collect();
            let deep_tops: Vec<usize> = (0..deep_leaves.len())
                .map(|i| {
                    let l: usize = if i > 0 {
                        lcp_bits(&deep_leaves[i - 1].0, &deep_leaves[i].0)
                    } else {
                        0
                    };
                    let r: usize = if i + 1 < deep_leaves.len() {
                        lcp_bits(&deep_leaves[i].0, &deep_leaves[i + 1].0)
                    } else {
                        0
                    };
                    (l.max(r) + 1).max(16)
                })
                .collect();
            assert!(deep_tops.iter().all(|&t| t < 256));
            let deep_expected: [u8; 32] = fold_sorted_subtree(&smt, &deep_leaves, 16);
            let mut avx2_deep: Vec<([u8; 32], [u8; 32])> = deep_leaves.clone();
            let deep_order: Vec<usize> = (0..deep_leaves.len()).collect();
            unsafe {
                x86_avx2::fold_solo_ordered(
                    &mut avx2_deep,
                    &deep_tops,
                    &deep_order,
                    &super::super::keccak_empty_tables().u64s,
                );
            }
            assert_eq!(
                fold_prefolded(&smt, &avx2_deep, &deep_tops, 16),
                deep_expected,
                "avx2 path mismatch (deep solo suffixes)"
            );
        }
    }

    #[test]
    fn fold_keccak_buckets_batch_matches_reference_across_mixed_buckets() {
        let smt: Keccak256Smt = Keccak256Smt::new();
        let cut_depth: usize = 6;
        // Mix of empty, 1-leaf, 2-leaf, 3-leaf, 5-leaf, 8-leaf, 9-leaf, and 13-leaf buckets.
        let sizes: [usize; 12] = [0, 1, 0, 1, 2, 1, 3, 5, 8, 9, 1, 13];
        let mut buckets_owned: Vec<Vec<([u8; 32], [u8; 32])>> = Vec::with_capacity(sizes.len());
        for (b_idx, &cnt) in sizes.iter().enumerate() {
            let mut leaves: Vec<([u8; 32], [u8; 32])> = (0..cnt)
                .map(|i| {
                    let mut key: [u8; 32] =
                        *blake3::hash(&((b_idx as u64) * 10_000 + i as u64).to_le_bytes())
                            .as_bytes();
                    key[0] = ((b_idx as u8) << 2) | (key[0] & 0x03);
                    let val: [u8; 32] =
                        *blake3::hash(&((b_idx as u64) * 99_991 + i as u64 + 7).to_le_bytes())
                            .as_bytes();
                    (key, val)
                })
                .collect();
            leaves.sort_unstable_by_key(|(k, _)| *k);
            buckets_owned.push(leaves);
        }

        let bucket_refs: Vec<&[([u8; 32], [u8; 32])]> =
            buckets_owned.iter().map(Vec::as_slice).collect();
        let mut batch_out: Vec<[u8; 32]> = vec![[0u8; 32]; bucket_refs.len()];
        Keccak256Smt::fold_leaves_batch(&bucket_refs, cut_depth, &mut batch_out);

        for (b_idx, (leaves, &actual)) in buckets_owned.iter().zip(batch_out.iter()).enumerate() {
            let expected: [u8; 32] = fold_sorted_subtree(&smt, leaves, cut_depth);
            assert_eq!(
                actual,
                expected,
                "batch root mismatch for bucket {b_idx} (len={})",
                leaves.len()
            );
        }

        // Edge case: all-empty batch and single-leaf total batch.
        let empty_refs: [&[([u8; 32], [u8; 32])]; 3] = [&[], &[], &[]];
        let mut empty_out: [[u8; 32]; 3] = [[0xFF; 32]; 3];
        Keccak256Smt::fold_leaves_batch(&empty_refs, cut_depth, &mut empty_out);
        assert!(empty_out.iter().all(|r| *r == smt.empty_node(cut_depth)));

        let single_refs: [&[([u8; 32], [u8; 32])]; 3] = [&[], &buckets_owned[1], &[]];
        let mut single_out: [[u8; 32]; 3] = [[0xFF; 32]; 3];
        Keccak256Smt::fold_leaves_batch(&single_refs, cut_depth, &mut single_out);
        assert_eq!(single_out[0], smt.empty_node(cut_depth));
        assert_eq!(
            single_out[1],
            fold_sorted_subtree(&smt, &buckets_owned[1], cut_depth)
        );
        assert_eq!(single_out[2], smt.empty_node(cut_depth));
    }
}
