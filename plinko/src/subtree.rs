//! Subtree-Cut Verifiable Index PIR (`plinko::subtree`).
//!
//! Partitions a 256-bit Sparse Merkle Tree (SMT) at cut depth `D` into
//! `M = 2^D` fixed-size prefix buckets stored as one index PIR database, paired
//! with a compact public top-`D` Merkle cap (`TopCap`, `2^D * 32` bytes).
//!
//! Each key lookup issues **1** index PIR query for bucket index
//! `p = prefix_D(smt_key)` (via [`crate::keyword::IndexPirClient`], supporting
//! both [`crate::multilevel::MultiLevelClient`] and [`crate::protocol::Client`]),
//! locally folds the decoded bucket leaves (plus any overflow entries for `p`)
//! into a subtree root, and verifies it against `top_cap[p]`.
//!
//! Because `TopCap` folds up to the full 256-bit SMT root, both membership and
//! non-membership are cryptographically verified against an externally trusted
//! 32-byte root (such as a signed block state root) without trusting the PIR
//! server, snapshot CDN, or delta relay.
//!
//! See `docs/subtree_verifiable_pir.md` for the full specification, parameter
//! sizing, and selective-failure privacy rules.

pub mod client;
mod keccak_x4;
pub mod wire;

use crate::multilevel::{
    MultiLevelClient, MultiLevelError, MultiLevelHintBuilder, MultiLevelParams,
};
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fmt;
use std::sync::OnceLock;
use tiny_keccak::{Hasher as _, Keccak};

pub use client::{
    PendingSubtreeLookup, SubtreeClient, SubtreeClientError, SubtreeLookupAnswer,
    SubtreeLookupPlan, SubtreeLookupQuery, VerifiableIndexPirClient, MAX_SUBTREE_CHECKPOINT_BYTES,
    SUBTREE_CHECKPOINT_MAGIC, SUBTREE_CHECKPOINT_VERSION,
};

/// Maximum total expanded dense delta bytes permitted in a single
/// [`SubtreeTable::apply_batch`] / [`SubtreeClient::apply_epoch_update`] call
/// (`256 MiB`).
///
/// Enforced identically on the server (`apply_batch`) and the client
/// (`apply_epoch_update`) so the server never commits an epoch update that
/// clients would reject for exceeding the decode budget. Larger transitions
/// must be split into smaller batches or served via a fresh authenticated
/// snapshot.
pub const MAX_SUBTREE_UPDATE_EXPANDED_BYTES: usize = 256 * 1024 * 1024;

/// Minimum supported SMT cut depth (`2^1 = 2` buckets).
pub const MIN_CUT_DEPTH: u8 = 1;

/// Maximum supported SMT cut depth (`2^20 = 1,048,576` buckets; `32 MiB` top cap).
pub const MAX_CUT_DEPTH: u8 = 20;

/// Byte length of the per-bucket active-slot counter (`u16` little-endian).
pub const BUCKET_HEADER_BYTES: usize = 2;

/// Maximum slots per bucket (`u16::MAX` fits in the 2-byte bucket header).
pub const MAX_BUCKET_CAPACITY: usize = u16::MAX as usize;

/// Decoded `(smt_key, value)` pair stored in a bucket or overflow map.
pub type BucketEntry = ([u8; 32], Vec<u8>);

pub(crate) type OverflowKeysByBucket = HashMap<usize, Vec<[u8; 32]>>;

/// How a bucket slot encodes the 32-byte SMT key alongside the fixed-size value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKeyMode {
    /// Each slot stores `[smt_key: 32 B | value: value_size B]`.
    StoredKey,
    /// Each slot stores `[value: value_size B]` only, and [`SmtHasher::derive_key`]
    /// reconstructs the 32-byte SMT key directly from `value` (for example,
    /// hashing a 20-byte address prefix embedded at the start of an account record).
    DerivedKey,
}

impl SlotKeyMode {
    pub(crate) fn to_byte(self) -> u8 {
        match self {
            Self::StoredKey => 0,
            Self::DerivedKey => 1,
        }
    }

    pub(crate) fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::StoredKey),
            1 => Some(Self::DerivedKey),
            _ => None,
        }
    }
}

/// Errors returned by [`SubtreeTableSpec`], [`SubtreeTable`], [`TopCap`], and
/// [`VerifiedSubtreeHintBuilder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubtreeError {
    /// Parameter or geometry validation failed.
    InvalidParams(&'static str),
    /// A value slice did not match `spec.value_size`.
    ValueLengthMismatch {
        /// Expected byte length from `SubtreeTableSpec`.
        expected: usize,
        /// Actual byte length supplied.
        actual: usize,
    },
    /// A bucket index exceeded `0..2^cut_depth`.
    BucketOutOfRange {
        /// Out-of-range bucket index.
        bucket_idx: usize,
        /// Number of buckets (`2^cut_depth`).
        num_buckets: usize,
    },
    /// A decoded or supplied bucket record had the wrong byte length.
    BucketLengthMismatch {
        /// Expected record size in bytes.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// A bucket's encoded bytes violated structural invariants (count > capacity,
    /// non-zero trailing padding, wrong key prefix, duplicate keys, or key derivation error).
    MalformedBucket {
        /// Bucket index that failed decoding.
        bucket_idx: usize,
        /// Static description of the structural error.
        reason: &'static str,
    },
    /// In `DerivedKey` mode, the supplied SMT key did not equal `hasher.derive_key(value)`.
    DerivedKeyMismatch,
    /// Duplicate SMT key detected in build input or between a bucket and overflow.
    DuplicateKey([u8; 32]),
    /// A bucket or top-level SMT root did not match the expected trusted root.
    RootMismatch {
        /// Expected 32-byte Merkle root.
        expected: [u8; 32],
        /// Recomputed 32-byte Merkle root.
        computed: [u8; 32],
    },
    /// Streamed snapshot bytes did not match the expected authenticated BLAKE3 digest.
    SnapshotDigestMismatch {
        /// Expected 32-byte BLAKE3 digest of `database.bin`.
        expected: [u8; 32],
        /// Actual 32-byte BLAKE3 digest computed over the streamed bytes.
        computed: [u8; 32],
    },
    /// A sparse bucket delta had invalid offset, overlapping runs, or out-of-bounds range.
    InvalidDelta(&'static str),
    /// Underlying [`MultiLevelClient`] / [`MultiLevelHintBuilder`] error.
    MultiLevel(MultiLevelError),
}

impl fmt::Display for SubtreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParams(msg) => write!(f, "invalid subtree PIR params: {msg}"),
            Self::ValueLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "value length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::BucketOutOfRange {
                bucket_idx,
                num_buckets,
            } => write!(
                f,
                "bucket index {bucket_idx} out of range (num_buckets={num_buckets})"
            ),
            Self::BucketLengthMismatch { expected, actual } => write!(
                f,
                "bucket byte length mismatch: expected {expected}, got {actual}"
            ),
            Self::MalformedBucket { bucket_idx, reason } => {
                write!(f, "malformed bucket {bucket_idx}: {reason}")
            }
            Self::DerivedKeyMismatch => {
                write!(
                    f,
                    "supplied SMT key does not match hasher.derive_key(value)"
                )
            }
            Self::DuplicateKey(key) => {
                write!(f, "duplicate SMT key {:02x?}", &key[..4])
            }
            Self::RootMismatch { expected, computed } => write!(
                f,
                "SMT root mismatch: expected {:02x?}, computed {:02x?}",
                &expected[..4],
                &computed[..4]
            ),
            Self::SnapshotDigestMismatch { expected, computed } => write!(
                f,
                "snapshot BLAKE3 digest mismatch: expected {:02x?}, computed {:02x?}",
                &expected[..4],
                &computed[..4]
            ),
            Self::InvalidDelta(msg) => write!(f, "invalid sparse bucket delta: {msg}"),
            Self::MultiLevel(err) => write!(f, "multilevel PIR error: {err}"),
        }
    }
}

impl Error for SubtreeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MultiLevel(err) => Some(err),
            _ => None,
        }
    }
}

impl From<MultiLevelError> for SubtreeError {
    fn from(err: MultiLevelError) -> Self {
        Self::MultiLevel(err)
    }
}

/// Cryptographic hash rules for a fixed-depth 256-bit Sparse Merkle Tree (SMT)
/// partitioned at cut depth `D`.
///
/// Bit `0` of an SMT key is the most significant bit of byte `0` (MSB-first),
/// selecting left (`0`) or right (`1`) at depth `0`.
pub trait SmtHasher: Clone + Sync {
    /// Returns the empty subtree hash at `depth` (`0..=256`), where `depth = 0`
    /// is the full tree root and `depth = 256` is an empty leaf.
    fn empty_node(&self, depth: usize) -> [u8; 32];

    /// Combines left and right child hashes into their parent node at `depth`
    /// (`0..256`).
    fn hash_node(&self, depth: usize, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32];

    /// Computes the 32-byte SMT leaf hash stored at depth 256 for `(smt_key, value)`.
    fn hash_leaf(&self, smt_key: &[u8; 32], value: &[u8]) -> [u8; 32];

    /// Reconstructs the 32-byte SMT key from a stored `value` when using
    /// [`SlotKeyMode::DerivedKey`].
    ///
    /// Returns `None` if this hasher does not support key derivation or `value`
    /// is too short.
    fn derive_key(&self, _value: &[u8]) -> Option<[u8; 32]> {
        None
    }

    /// Folds a strictly sorted, duplicate-free slice of `(smt_key, leaf_hash)`
    /// pairs inside one bucket at `cut_depth` into its 32-byte subtree root.
    ///
    /// Defaults to a standard 256-level uncompressed SMT fold
    /// ([`fold_sorted_subtree`]). Compressed radix/Patricia SMT hashers such as
    /// [`Blake3CompactSmt`] override this to perform `2 * len - 1` hashes per
    /// bucket instead of `~240 * len`.
    fn fold_bucket_leaves(
        &self,
        sorted_leaves: &[([u8; 32], [u8; 32])],
        cut_depth: usize,
    ) -> [u8; 32] {
        fold_sorted_subtree(self, sorted_leaves, cut_depth)
    }

    /// Folds multiple buckets' strictly sorted, duplicate-free `(smt_key, leaf_hash)`
    /// slices at `cut_depth` into their 32-byte subtree roots, writing one root per
    /// bucket into `out`.
    ///
    /// # Panics
    /// Panics if `buckets.len() != out.len()`.
    ///
    /// Defaults to calling [`Self::fold_bucket_leaves`] per bucket. SIMD hashers
    /// such as [`Keccak256Smt`] override this to pack leaves across buckets into
    /// full vector lanes grouped by solo-suffix height.
    fn fold_buckets_batch(
        &self,
        buckets: &[&[([u8; 32], [u8; 32])]],
        cut_depth: usize,
        out: &mut [[u8; 32]],
    ) {
        assert_eq!(buckets.len(), out.len());
        for (leaves, dst) in buckets.iter().zip(out.iter_mut()) {
            *dst = self.fold_bucket_leaves(leaves, cut_depth);
        }
    }

    /// Returns a 32-byte domain-separated fingerprint uniquely identifying this
    /// hasher implementation and all of its configuration options (leaf hash
    /// mode, derived-key prefix length, empty-node table, and bucket folding
    /// rule).
    ///
    /// Stored in `PLNKSMTV` checkpoint headers so restoring with a different
    /// hasher or mismatched options fails immediately. Custom `SmtHasher`
    /// implementations must include every configuration parameter in this
    /// digest so distinct configurations cannot collide.
    fn hasher_id(&self) -> [u8; 32];
}

fn builtin_hasher_id(
    tag: &[u8],
    leaf_mode: LeafHashMode,
    derived_key_prefix_len: Option<usize>,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"plinko-smt-builtin-hasher-v1");
    h.update(tag);
    h.update(&[match leaf_mode {
        LeafHashMode::ValueOnly => 0u8,
        LeafHashMode::KeyAndValue => 1u8,
    }]);
    match derived_key_prefix_len {
        Some(len) => {
            h.update(&[1u8]);
            h.update(&(len as u64).to_le_bytes());
        }
        None => {
            h.update(&[0u8]);
        }
    }
    *h.finalize().as_bytes()
}

/// Controls whether a built-in [`SmtHasher`] hashes only `value` or `smt_key || value`
/// when computing the 32-byte leaf digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafHashMode {
    /// `leaf = H(value)` (matches trees whose serialized record already commits
    /// to its own identifier, such as `2d`'s `account_leaf`).
    ValueOnly,
    /// `leaf = H(smt_key || value)`.
    KeyAndValue,
}

struct KeccakEmptyTables {
    bytes: [[u8; 32]; 257],
    u64s: [[u64; 4]; 257],
}

fn keccak_empty_tables() -> &'static KeccakEmptyTables {
    static TABLES: OnceLock<KeccakEmptyTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut bytes: [[u8; 32]; 257] = [[0u8; 32]; 257];
        let mut u64s: [[u64; 4]; 257] = [[0u64; 4]; 257];
        for d in (0..256).rev() {
            let child: [u8; 32] = bytes[d + 1];
            let node: [u8; 32] = keccak256_pair(&child, &child);
            bytes[d] = node;
            u64s[d] = keccak_x4::bytes_to_u64x4(&node);
        }
        KeccakEmptyTables { bytes, u64s }
    })
}

/// Fixed-depth 256-bit Keccak-256 Sparse Merkle Tree hasher.
///
/// Uses `empty_node(256) = [0; 32]`, `empty_node(d) = keccak256(e(d+1) || e(d+1))`,
/// and `hash_node(_, left, right) = keccak256(left || right)`, matching the
/// repository-defined 2D fixed-depth Keccak-256 SMT commitment.
///
/// Note: this is **not** Ethereum's Merkle Patricia Trie (`stateRoot`); an
/// Ethereum execution block `stateRoot` is not a valid input to root checks.
#[derive(Debug, Clone)]
pub struct Keccak256Smt {
    leaf_mode: LeafHashMode,
    derived_key_prefix_len: Option<usize>,
}

impl Keccak256Smt {
    /// Creates a Keccak-256 SMT hasher for [`SlotKeyMode::StoredKey`] tables
    /// (`leaf = keccak256(smt_key || value)`).
    pub fn new() -> Self {
        Self::with_options(LeafHashMode::KeyAndValue, None)
    }

    /// Creates a Keccak-256 SMT hasher for [`SlotKeyMode::DerivedKey`] tables
    /// where `smt_key = keccak256(&value[..prefix_len])` and `leaf = keccak256(value)`.
    ///
    /// For example, `Keccak256Smt::with_derived_key_prefix(20)` matches an
    /// account record whose first 20 bytes are the account address.
    pub fn with_derived_key_prefix(prefix_len: usize) -> Self {
        Self::with_options(LeafHashMode::ValueOnly, Some(prefix_len))
    }

    /// Creates a Keccak-256 SMT hasher with explicit leaf-hashing and optional
    /// key-derivation prefix length.
    pub fn with_options(leaf_mode: LeafHashMode, derived_key_prefix_len: Option<usize>) -> Self {
        let _ = keccak_empty_tables();
        Self {
            leaf_mode,
            derived_key_prefix_len,
        }
    }

    /// Computes `keccak256(bytes)`.
    pub fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
        let mut keccak = Keccak::v256();
        keccak.update(bytes);
        let mut out = [0u8; 32];
        keccak.finalize(&mut out);
        out
    }

    /// Returns the canonical Keccak-256 SMT empty-subtree root at `depth` (`0..=256`).
    #[inline]
    pub fn empty_node_at(depth: usize) -> [u8; 32] {
        keccak_empty_tables().bytes[depth]
    }

    /// Computes `keccak256(left || right)` using the fast 64-byte single-block permutation.
    #[inline]
    pub fn hash_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        keccak256_pair(left, right)
    }

    /// Folds sorted bucket `(smt_key, leaf_hash)` pairs up to `cut_depth` using
    /// runtime-dispatched SIMD Keccak-256 (`AVX-512` 8-way, `AVX2` 4-way,
    /// `aarch64` `sha3` 2-way, scalar fallback).
    ///
    /// Custom [`SmtHasher`] implementations that share the canonical Keccak-256
    /// internal node rule (`keccak256(left || right)` and zero leaf empty root)
    /// and only override [`SmtHasher::hash_leaf`] or [`SmtHasher::derive_key`]
    /// can delegate [`SmtHasher::fold_bucket_leaves`] directly to this helper.
    ///
    /// # Input Contract
    /// - `sorted_leaves` must be strictly increasing by `smt_key` with no duplicate keys.
    /// - Every `smt_key` in `sorted_leaves` must share its first `cut_depth` bits.
    /// - `cut_depth` must be in `0..=256`.
    pub fn fold_leaves(sorted_leaves: &[([u8; 32], [u8; 32])], cut_depth: usize) -> [u8; 32] {
        let tables: &KeccakEmptyTables = keccak_empty_tables();
        let hasher: Keccak256Smt = Self::new();
        keccak_x4::fold_keccak_bucket_leaves(&hasher, &tables.u64s, sorted_leaves, cut_depth)
    }

    /// Folds multiple buckets' sorted `(smt_key, leaf_hash)` slices up to
    /// `cut_depth` in one cross-bucket SIMD batch, grouping leaves by solo-suffix
    /// height so vector lanes stay full across sparse or uneven buckets.
    ///
    /// Custom [`SmtHasher`] implementations can delegate [`SmtHasher::fold_buckets_batch`]
    /// directly to this helper only when they share all three canonical rules:
    /// - internal node rule `keccak256(left || right)`,
    /// - canonical empty-node table (zero empty leaf `[0u8; 32]`), and
    /// - the same uncompressed bucket fold.
    ///
    /// Custom hashers with different rules (including a nonzero empty leaf) should
    /// keep the trait default so their empty-leaf and fold semantics are preserved.
    ///
    /// # Input Contract
    /// - `buckets.len() == out.len()`.
    /// - Each bucket slice must be strictly increasing by `smt_key` with no duplicate keys.
    /// - Every `smt_key` within a given bucket must share its first `cut_depth` bits
    ///   (different buckets in the same batch may have different `cut_depth`-bit prefixes).
    /// - `cut_depth` must be in `0..=256`.
    pub fn fold_leaves_batch(
        buckets: &[&[([u8; 32], [u8; 32])]],
        cut_depth: usize,
        out: &mut [[u8; 32]],
    ) {
        let tables: &KeccakEmptyTables = keccak_empty_tables();
        let hasher: Keccak256Smt = Self::new();
        keccak_x4::fold_keccak_buckets_batch(&hasher, &tables.u64s, buckets, cut_depth, out);
    }
}

impl Default for Keccak256Smt {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn keccak256_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    keccak_x4::keccak256_pair_fast(left, right)
}

impl SmtHasher for Keccak256Smt {
    #[inline]
    fn empty_node(&self, depth: usize) -> [u8; 32] {
        Self::empty_node_at(depth)
    }

    #[inline]
    fn hash_node(&self, _depth: usize, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        Self::hash_pair(left, right)
    }

    fn hash_leaf(&self, smt_key: &[u8; 32], value: &[u8]) -> [u8; 32] {
        let mut keccak = Keccak::v256();
        if self.leaf_mode == LeafHashMode::KeyAndValue {
            keccak.update(smt_key);
        }
        keccak.update(value);
        let mut out = [0u8; 32];
        keccak.finalize(&mut out);
        out
    }

    fn derive_key(&self, value: &[u8]) -> Option<[u8; 32]> {
        let prefix_len: usize = self.derived_key_prefix_len?;
        if value.len() < prefix_len {
            return None;
        }
        Some(Self::hash_bytes(&value[..prefix_len]))
    }

    fn fold_bucket_leaves(
        &self,
        sorted_leaves: &[([u8; 32], [u8; 32])],
        cut_depth: usize,
    ) -> [u8; 32] {
        Self::fold_leaves(sorted_leaves, cut_depth)
    }

    fn fold_buckets_batch(
        &self,
        buckets: &[&[([u8; 32], [u8; 32])]],
        cut_depth: usize,
        out: &mut [[u8; 32]],
    ) {
        Self::fold_leaves_batch(buckets, cut_depth, out);
    }

    fn hasher_id(&self) -> [u8; 32] {
        builtin_hasher_id(
            b"keccak256-smt",
            self.leaf_mode,
            self.derived_key_prefix_len,
        )
    }
}

/// Fixed-depth 256-bit domain-separated BLAKE3 Sparse Merkle Tree hasher.
///
/// Fast general-purpose SMT hasher (`empty_node(256) = [0; 32]`, internal nodes
/// hashed with `"plinko-smt-node-v1"` prefix, leaves with `"plinko-smt-leaf-v1"`).
#[derive(Debug, Clone)]
pub struct Blake3Smt {
    empty_nodes: Box<[[u8; 32]; 257]>,
    leaf_mode: LeafHashMode,
    derived_key_prefix_len: Option<usize>,
}

impl Blake3Smt {
    /// Creates a BLAKE3 SMT hasher for [`SlotKeyMode::StoredKey`] tables.
    pub fn new() -> Self {
        Self::with_options(LeafHashMode::KeyAndValue, None)
    }

    /// Creates a BLAKE3 SMT hasher for [`SlotKeyMode::DerivedKey`] tables where
    /// `smt_key = blake3(&value[..prefix_len])` and `leaf = blake3("plinko-smt-leaf-v1" || value)`.
    pub fn with_derived_key_prefix(prefix_len: usize) -> Self {
        Self::with_options(LeafHashMode::ValueOnly, Some(prefix_len))
    }

    /// Creates a BLAKE3 SMT hasher with explicit leaf-hashing and optional
    /// key-derivation prefix length.
    pub fn with_options(leaf_mode: LeafHashMode, derived_key_prefix_len: Option<usize>) -> Self {
        let mut empty_nodes: Box<[[u8; 32]; 257]> = Box::new([[0u8; 32]; 257]);
        for d in (0..256).rev() {
            let child: [u8; 32] = empty_nodes[d + 1];
            empty_nodes[d] = blake3_node(&child, &child);
        }
        Self {
            empty_nodes,
            leaf_mode,
            derived_key_prefix_len,
        }
    }

    /// Computes `blake3(bytes)`.
    pub fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
        *blake3::hash(bytes).as_bytes()
    }
}

impl Default for Blake3Smt {
    fn default() -> Self {
        Self::new()
    }
}

fn blake3_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"plinko-smt-node-v1");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

impl SmtHasher for Blake3Smt {
    #[inline]
    fn empty_node(&self, depth: usize) -> [u8; 32] {
        self.empty_nodes[depth]
    }

    #[inline]
    fn hash_node(&self, _depth: usize, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        blake3_node(left, right)
    }

    fn hash_leaf(&self, smt_key: &[u8; 32], value: &[u8]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"plinko-smt-leaf-v1");
        if self.leaf_mode == LeafHashMode::KeyAndValue {
            h.update(smt_key);
        }
        h.update(value);
        *h.finalize().as_bytes()
    }

    fn derive_key(&self, value: &[u8]) -> Option<[u8; 32]> {
        let prefix_len: usize = self.derived_key_prefix_len?;
        if value.len() < prefix_len {
            return None;
        }
        Some(Self::hash_bytes(&value[..prefix_len]))
    }

    fn hasher_id(&self) -> [u8; 32] {
        builtin_hasher_id(b"blake3-smt", self.leaf_mode, self.derived_key_prefix_len)
    }
}

/// Compressed radix-Merkle BLAKE3 SMT hasher (`2 * B - 1` hashes per bucket).
///
/// Above `cut_depth`, `TopCap` is a standard `2^cut_depth`-leaf binary Merkle
/// tree using `blake3("plinko-csmt-node-v1" || left || right)`. Inside each
/// bucket at `cut_depth`, empty buckets hash to `empty_node(cut_depth)`, single
/// leaves hash once via `blake3("plinko-csmt-leaf-v1" || smt_key || leaf_hash)`,
/// and multi-leaf subtrees split at the first diverging bit `d` and hash
/// `blake3("plinko-csmt-branch-v1" || d_u16_le || left || right)`.
///
/// Compared to an uncompressed 256-level SMT, this avoids ~240 empty-sibling
/// hashes per leaf (~100x faster verification and streaming `HintInit`,
/// including single-threaded `wasm32`).
#[derive(Debug, Clone)]
pub struct Blake3CompactSmt {
    empty_nodes: Box<[[u8; 32]; 257]>,
    leaf_mode: LeafHashMode,
    derived_key_prefix_len: Option<usize>,
}

impl Blake3CompactSmt {
    /// Creates a compressed BLAKE3 SMT hasher for [`SlotKeyMode::StoredKey`] tables.
    pub fn new() -> Self {
        Self::with_options(LeafHashMode::KeyAndValue, None)
    }

    /// Creates a compressed BLAKE3 SMT hasher for [`SlotKeyMode::DerivedKey`]
    /// tables where `smt_key = blake3(&value[..prefix_len])`.
    pub fn with_derived_key_prefix(prefix_len: usize) -> Self {
        Self::with_options(LeafHashMode::ValueOnly, Some(prefix_len))
    }

    /// Creates a compressed BLAKE3 SMT hasher with explicit leaf-hashing and
    /// optional key-derivation prefix length.
    pub fn with_options(leaf_mode: LeafHashMode, derived_key_prefix_len: Option<usize>) -> Self {
        let mut empty_nodes: Box<[[u8; 32]; 257]> = Box::new([[0u8; 32]; 257]);
        for d in (0..256).rev() {
            let child: [u8; 32] = empty_nodes[d + 1];
            empty_nodes[d] = blake3_compact_node(&child, &child);
        }
        Self {
            empty_nodes,
            leaf_mode,
            derived_key_prefix_len,
        }
    }
}

impl Default for Blake3CompactSmt {
    fn default() -> Self {
        Self::new()
    }
}

fn blake3_compact_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"plinko-csmt-node-v1");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

fn first_diff_bit(a: &[u8; 32], b: &[u8; 32], start_depth: usize) -> usize {
    let mut byte_idx: usize = start_depth >> 3;
    let first_mask: u8 = 0xFFu8 >> (start_depth & 7);
    let first_xor: u8 = (a[byte_idx] ^ b[byte_idx]) & first_mask;
    if first_xor != 0 {
        return (byte_idx << 3) + (first_xor.leading_zeros() as usize);
    }
    byte_idx += 1;
    while byte_idx < 32 {
        let x: u8 = a[byte_idx] ^ b[byte_idx];
        if x != 0 {
            return (byte_idx << 3) + (x.leading_zeros() as usize);
        }
        byte_idx += 1;
    }
    256
}

fn fold_compact_radix(sorted_leaves: &[([u8; 32], [u8; 32])], min_depth: usize) -> [u8; 32] {
    if sorted_leaves.is_empty() {
        return [0u8; 32];
    }
    if sorted_leaves.len() == 1 {
        let (key, leaf_hash) = sorted_leaves[0];
        let mut h = blake3::Hasher::new();
        h.update(b"plinko-csmt-leaf-v1");
        h.update(&key);
        h.update(&leaf_hash);
        return *h.finalize().as_bytes();
    }
    let first_k: &[u8; 32] = &sorted_leaves[0].0;
    let last_k: &[u8; 32] = &sorted_leaves[sorted_leaves.len() - 1].0;
    let split_bit: usize = first_diff_bit(first_k, last_k, min_depth);
    debug_assert!(
        split_bit < 256,
        "duplicate SMT keys passed to fold_compact_radix"
    );
    let split: usize = sorted_leaves.partition_point(|(k, _)| bit_at(k, split_bit) == 0);
    let left: [u8; 32] = fold_compact_radix(&sorted_leaves[..split], split_bit + 1);
    let right: [u8; 32] = fold_compact_radix(&sorted_leaves[split..], split_bit + 1);
    let mut h = blake3::Hasher::new();
    h.update(b"plinko-csmt-branch-v1");
    h.update(&(split_bit as u16).to_le_bytes());
    h.update(&left);
    h.update(&right);
    *h.finalize().as_bytes()
}

impl SmtHasher for Blake3CompactSmt {
    #[inline]
    fn empty_node(&self, depth: usize) -> [u8; 32] {
        self.empty_nodes[depth]
    }

    #[inline]
    fn hash_node(&self, _depth: usize, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        blake3_compact_node(left, right)
    }

    fn hash_leaf(&self, smt_key: &[u8; 32], value: &[u8]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"plinko-csmt-val-v1");
        if self.leaf_mode == LeafHashMode::KeyAndValue {
            h.update(smt_key);
        }
        h.update(value);
        *h.finalize().as_bytes()
    }

    fn derive_key(&self, value: &[u8]) -> Option<[u8; 32]> {
        let prefix_len: usize = self.derived_key_prefix_len?;
        if value.len() < prefix_len {
            return None;
        }
        Some(Blake3Smt::hash_bytes(&value[..prefix_len]))
    }

    fn fold_bucket_leaves(
        &self,
        sorted_leaves: &[([u8; 32], [u8; 32])],
        cut_depth: usize,
    ) -> [u8; 32] {
        if sorted_leaves.is_empty() {
            return self.empty_nodes[cut_depth];
        }
        fold_compact_radix(sorted_leaves, cut_depth)
    }

    fn hasher_id(&self) -> [u8; 32] {
        builtin_hasher_id(
            b"blake3-compact-smt",
            self.leaf_mode,
            self.derived_key_prefix_len,
        )
    }
}

/// Returns bit `bit_idx` (`0..256`, MSB-first) of `key`.
#[inline]
pub fn bit_at(key: &[u8; 32], bit_idx: usize) -> u8 {
    debug_assert!(bit_idx < 256);
    (key[bit_idx >> 3] >> (7 - (bit_idx & 7))) & 1
}

/// Extracts the MSB-first `cut_depth`-bit prefix of `smt_key` as a bucket index
/// in `0..(1 << cut_depth)`.
#[inline]
pub fn prefix_of(smt_key: &[u8; 32], cut_depth: u8) -> usize {
    debug_assert!((MIN_CUT_DEPTH..=MAX_CUT_DEPTH).contains(&cut_depth));
    let top32: u32 = u32::from_be_bytes([smt_key[0], smt_key[1], smt_key[2], smt_key[3]]);
    (top32 >> (32 - u32::from(cut_depth))) as usize
}

/// Recommends a per-bucket slot capacity `B` for `num_keys` uniform 256-bit keys
/// across `2^cut_depth` buckets such that an upper bound on the expected number
/// of overflowing buckets across the whole table is at most
/// `max_expected_overflows` (for example `0.05` for ~95% zero-overflow builds).
///
/// Searches upward from `start_b = max(ceil(lambda), 1)` where
/// `lambda = num_keys / 2^cut_depth`, using the log-space geometric upper bound
/// `P(Poisson(lambda) > B) <= P(Poisson(lambda) = B + 1) / (1 - lambda / (B + 2))`
/// (conservative by at most 1 slot on very small inputs). Note that
/// `max_expected_overflows` bounds the expected number of **overflowing
/// buckets**, not the total number of spilled entries when a bucket overflows.
pub fn recommended_bucket_capacity(
    num_keys: usize,
    cut_depth: u8,
    max_expected_overflows: f64,
) -> Result<usize, SubtreeError> {
    if !(MIN_CUT_DEPTH..=MAX_CUT_DEPTH).contains(&cut_depth) {
        return Err(SubtreeError::InvalidParams(
            "cut_depth must be in MIN_CUT_DEPTH..=MAX_CUT_DEPTH",
        ));
    }
    if !max_expected_overflows.is_finite() || max_expected_overflows <= 0.0 {
        return Err(SubtreeError::InvalidParams(
            "max_expected_overflows must be finite and > 0",
        ));
    }
    let num_buckets: usize = 1usize << cut_depth;
    if num_keys == 0 {
        return Ok(1);
    }
    let lambda: f64 = num_keys as f64 / num_buckets as f64;
    let target_tail: f64 = (max_expected_overflows / num_buckets as f64).min(0.5);

    // Find smallest B >= ceil(lambda) such that P(Poisson(lambda) > B) <= target_tail.
    let start_b: usize = (lambda.ceil() as usize).max(1);
    if start_b > MAX_BUCKET_CAPACITY {
        return Err(SubtreeError::InvalidParams(
            "required bucket capacity exceeds MAX_BUCKET_CAPACITY (u16::MAX); increase cut_depth",
        ));
    }
    let ln_lambda: f64 = lambda.ln();

    // Precompute log(k!) iteratively up to start_b.
    let mut ln_fact: f64 = 0.0;
    for k in 1..=start_b {
        ln_fact += (k as f64).ln();
    }

    // Upper tail bound: for k > lambda, P(X > B) <= P(X = B + 1) / (1 - lambda / (B + 2))
    // which is tight and monotone for B + 1 > lambda.
    for b in start_b..=MAX_BUCKET_CAPACITY {
        let next_k: usize = b + 1;
        ln_fact += (next_k as f64).ln();
        let ln_p_next: f64 = (next_k as f64) * ln_lambda - lambda - ln_fact;
        let ratio: f64 = lambda / ((next_k + 1) as f64);
        let tail_upper: f64 = if ratio < 1.0 {
            ln_p_next.exp() / (1.0 - ratio)
        } else {
            1.0
        };
        if tail_upper <= target_tail {
            return Ok(b);
        }
    }
    Err(SubtreeError::InvalidParams(
        "required bucket capacity exceeds MAX_BUCKET_CAPACITY (u16::MAX); increase cut_depth",
    ))
}

/// Folds a strictly sorted slice of `(smt_key, leaf_hash)` pairs sharing the top
/// `depth` bits into their SMT subtree root at `depth` (`0..=256`).
///
/// Callers must ensure `sorted_leaves` is sorted in strictly ascending order of
/// `smt_key` with no duplicates.
pub fn fold_sorted_subtree<H: SmtHasher>(
    hasher: &H,
    sorted_leaves: &[([u8; 32], [u8; 32])],
    depth: usize,
) -> [u8; 32] {
    if sorted_leaves.is_empty() {
        return hasher.empty_node(depth);
    }
    if sorted_leaves.len() == 1 {
        let (key, mut hash) = sorted_leaves[0];
        for d in (depth..256).rev() {
            let empty_sib: [u8; 32] = hasher.empty_node(d + 1);
            hash = if bit_at(&key, d) == 0 {
                hasher.hash_node(d, &hash, &empty_sib)
            } else {
                hasher.hash_node(d, &empty_sib, &hash)
            };
        }
        return hash;
    }
    debug_assert!(
        depth < 256,
        "duplicate SMT keys passed to fold_sorted_subtree"
    );

    // Partition sorted_leaves by bit_at(key, depth) using binary search.
    let split: usize = sorted_leaves.partition_point(|(k, _)| bit_at(k, depth) == 0);
    let left: [u8; 32] = fold_sorted_subtree(hasher, &sorted_leaves[..split], depth + 1);
    let right: [u8; 32] = fold_sorted_subtree(hasher, &sorted_leaves[split..], depth + 1);
    hasher.hash_node(depth, &left, &right)
}

/// Public geometry specification for a Subtree-Cut Verifiable PIR table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtreeTableSpec {
    /// Cut depth `D` in `1..=20` (`num_buckets = 2^D`).
    pub cut_depth: u8,
    /// Fixed number of slots `B` per bucket (`1..=65535`).
    pub bucket_capacity: usize,
    /// Fixed byte length of each stored value (`>= 1`).
    pub value_size: usize,
    /// Whether each slot stores the 32-byte SMT key explicitly or derives it from `value`.
    pub key_mode: SlotKeyMode,
    /// Major geometry epoch (increments on `cut_depth` / `bucket_capacity` / `value_size` change).
    pub table_epoch: u64,
}

impl SubtreeTableSpec {
    /// Creates and validates a [`SubtreeTableSpec`].
    pub fn new(
        cut_depth: u8,
        bucket_capacity: usize,
        value_size: usize,
        key_mode: SlotKeyMode,
        table_epoch: u64,
    ) -> Result<Self, SubtreeError> {
        let spec = Self {
            cut_depth,
            bucket_capacity,
            value_size,
            key_mode,
            table_epoch,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates all geometry invariants and overflow bounds.
    pub fn validate(&self) -> Result<(), SubtreeError> {
        if !(MIN_CUT_DEPTH..=MAX_CUT_DEPTH).contains(&self.cut_depth) {
            return Err(SubtreeError::InvalidParams(
                "cut_depth must be in MIN_CUT_DEPTH..=MAX_CUT_DEPTH",
            ));
        }
        if self.bucket_capacity == 0 || self.bucket_capacity > MAX_BUCKET_CAPACITY {
            return Err(SubtreeError::InvalidParams(
                "bucket_capacity must be in 1..=u16::MAX",
            ));
        }
        if self.value_size == 0 {
            return Err(SubtreeError::InvalidParams("value_size must be > 0"));
        }
        let slot_size: usize = self.slot_size_checked()?;
        let payload: usize = self
            .bucket_capacity
            .checked_mul(slot_size)
            .ok_or(SubtreeError::InvalidParams("bucket record_size overflow"))?;
        let record_size: usize = BUCKET_HEADER_BYTES
            .checked_add(payload)
            .ok_or(SubtreeError::InvalidParams("bucket record_size overflow"))?;
        if record_size > u32::MAX as usize {
            return Err(SubtreeError::InvalidParams(
                "bucket record_size exceeds u32::MAX",
            ));
        }
        let db_bytes: usize = self
            .num_buckets()
            .checked_mul(record_size)
            .ok_or(SubtreeError::InvalidParams("database size overflow"))?;
        if db_bytes > isize::MAX as usize {
            return Err(SubtreeError::InvalidParams(
                "database size exceeds isize::MAX",
            ));
        }
        Ok(())
    }

    /// Number of prefix buckets (`2^cut_depth`).
    #[inline]
    pub fn num_buckets(&self) -> usize {
        1usize << self.cut_depth
    }

    /// Byte length of one slot inside a bucket.
    #[inline]
    pub fn slot_size(&self) -> usize {
        match self.key_mode {
            SlotKeyMode::StoredKey => 32 + self.value_size,
            SlotKeyMode::DerivedKey => self.value_size,
        }
    }

    fn slot_size_checked(&self) -> Result<usize, SubtreeError> {
        match self.key_mode {
            SlotKeyMode::StoredKey => 32usize
                .checked_add(self.value_size)
                .ok_or(SubtreeError::InvalidParams("slot_size overflow")),
            SlotKeyMode::DerivedKey => Ok(self.value_size),
        }
    }

    /// Fixed PIR record size in bytes (`2 + bucket_capacity * slot_size`).
    #[inline]
    pub fn record_size(&self) -> usize {
        BUCKET_HEADER_BYTES + self.bucket_capacity * self.slot_size()
    }

    /// Total database size in bytes (`num_buckets * record_size`).
    #[inline]
    pub fn database_bytes(&self) -> usize {
        self.num_buckets() * self.record_size()
    }

    /// Byte size of the public top-`D` Merkle cap leaves (`num_buckets * 32`).
    #[inline]
    pub fn top_cap_leaf_bytes(&self) -> usize {
        self.num_buckets() * 32
    }

    /// Byte offset of slot `slot_idx` inside a bucket record.
    #[inline]
    pub fn slot_offset(&self, slot_idx: usize) -> usize {
        BUCKET_HEADER_BYTES + slot_idx * self.slot_size()
    }
}

/// Complete binary Merkle tree over the top `cut_depth` levels of a 256-bit SMT.
///
/// Stored as a 1-indexed binary heap of length `2 * 2^D`:
/// - `nodes[1]` is the full 256-bit SMT root (`depth = 0`).
/// - `nodes[M + p]` (`M = 2^D`, `p in 0..M`) is the subtree root for prefix `p`
///   (`depth = D`).
///
/// Updating `k` subtree roots takes `O(k * D)` hashes and immediately yields the
/// updated 256-bit SMT root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopCap {
    cut_depth: u8,
    nodes: Vec<[u8; 32]>,
}

impl TopCap {
    /// Creates an empty `TopCap` at `cut_depth` where every subtree is empty.
    pub fn empty<H: SmtHasher>(cut_depth: u8, hasher: &H) -> Result<Self, SubtreeError> {
        if !(MIN_CUT_DEPTH..=MAX_CUT_DEPTH).contains(&cut_depth) {
            return Err(SubtreeError::InvalidParams(
                "cut_depth must be in MIN_CUT_DEPTH..=MAX_CUT_DEPTH",
            ));
        }
        let m: usize = 1usize << cut_depth;
        let mut nodes: Vec<[u8; 32]> = vec![[0u8; 32]; 2 * m];
        for level in 0..=usize::from(cut_depth) {
            let start: usize = 1usize << level;
            let end: usize = start << 1;
            let empty_h: [u8; 32] = hasher.empty_node(level);
            for node in &mut nodes[start..end] {
                *node = empty_h;
            }
        }
        Ok(Self { cut_depth, nodes })
    }

    /// Builds a `TopCap` from all `2^cut_depth` subtree roots at depth `cut_depth`.
    pub fn from_subtree_roots<H: SmtHasher>(
        cut_depth: u8,
        subtree_roots: &[[u8; 32]],
        hasher: &H,
    ) -> Result<Self, SubtreeError> {
        if !(MIN_CUT_DEPTH..=MAX_CUT_DEPTH).contains(&cut_depth) {
            return Err(SubtreeError::InvalidParams(
                "cut_depth must be in MIN_CUT_DEPTH..=MAX_CUT_DEPTH",
            ));
        }
        let m: usize = 1usize << cut_depth;
        if subtree_roots.len() != m {
            return Err(SubtreeError::InvalidParams(
                "subtree_roots length must equal 2^cut_depth",
            ));
        }
        let mut nodes: Vec<[u8; 32]> = vec![[0u8; 32]; 2 * m];
        nodes[m..2 * m].copy_from_slice(subtree_roots);
        for level in (0..usize::from(cut_depth)).rev() {
            let start: usize = 1usize << level;
            let end: usize = start << 1;
            for idx in start..end {
                nodes[idx] = hasher.hash_node(level, &nodes[idx << 1], &nodes[(idx << 1) | 1]);
            }
        }
        Ok(Self { cut_depth, nodes })
    }

    /// Cut depth `D`.
    #[inline]
    pub fn cut_depth(&self) -> u8 {
        self.cut_depth
    }

    /// Number of prefix buckets (`2^D`).
    #[inline]
    pub fn num_buckets(&self) -> usize {
        1usize << self.cut_depth
    }

    /// Full 256-bit SMT root (`depth = 0`).
    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.nodes[1]
    }

    /// Slice of all `2^D` subtree roots at depth `D`.
    #[inline]
    pub fn subtree_roots(&self) -> &[[u8; 32]] {
        let m: usize = self.num_buckets();
        &self.nodes[m..2 * m]
    }

    /// Subtree root for bucket prefix `bucket_idx` (`0..2^D`).
    #[inline]
    pub fn subtree_root(&self, bucket_idx: usize) -> Result<[u8; 32], SubtreeError> {
        let m: usize = self.num_buckets();
        if bucket_idx >= m {
            return Err(SubtreeError::BucketOutOfRange {
                bucket_idx,
                num_buckets: m,
            });
        }
        Ok(self.nodes[m + bucket_idx])
    }

    /// Updates a batch of `(bucket_idx, new_subtree_root)` pairs and recomputes
    /// only the affected ancestors up to the root (`nodes[1]`).
    ///
    /// Rejects duplicate or out-of-range bucket indices before mutating `self`.
    pub fn apply_updates<H: SmtHasher>(
        &mut self,
        updates: &[(usize, [u8; 32])],
        hasher: &H,
    ) -> Result<[u8; 32], SubtreeError> {
        let m: usize = self.num_buckets();
        let mut seen: Vec<usize> = Vec::with_capacity(updates.len());
        for &(bucket_idx, _) in updates {
            if bucket_idx >= m {
                return Err(SubtreeError::BucketOutOfRange {
                    bucket_idx,
                    num_buckets: m,
                });
            }
            seen.push(bucket_idx);
        }
        seen.sort_unstable();
        if seen.windows(2).any(|w| w[0] == w[1]) {
            return Err(SubtreeError::InvalidParams(
                "duplicate bucket_idx in TopCap updates",
            ));
        }

        if updates.is_empty() {
            return Ok(self.root());
        }

        let mut dirty: Vec<usize> = Vec::with_capacity(updates.len());
        for &(bucket_idx, new_hash) in updates {
            let leaf_node: usize = m + bucket_idx;
            self.nodes[leaf_node] = new_hash;
            dirty.push(leaf_node >> 1);
        }

        for level in (0..usize::from(self.cut_depth)).rev() {
            dirty.sort_unstable();
            dirty.dedup();
            for &node_idx in &dirty {
                self.nodes[node_idx] = hasher.hash_node(
                    level,
                    &self.nodes[node_idx << 1],
                    &self.nodes[(node_idx << 1) | 1],
                );
            }
            if level > 0 {
                for node_idx in &mut dirty {
                    *node_idx >>= 1;
                }
            }
        }

        Ok(self.root())
    }
}

/// Decodes a fixed-size bucket record into its `(smt_key, value)` pairs and
/// validates all structural invariants:
///
/// - `record.len() == spec.record_size()`
/// - `count <= spec.bucket_capacity`
/// - unused slots `count..bucket_capacity` are all-zero
/// - every decoded key maps to `bucket_idx` under `prefix_of(key, cut_depth)`
/// - all keys inside the bucket are distinct
pub fn decode_and_validate_bucket<H: SmtHasher>(
    spec: &SubtreeTableSpec,
    bucket_idx: usize,
    record: &[u8],
    hasher: &H,
) -> Result<Vec<BucketEntry>, SubtreeError> {
    if bucket_idx >= spec.num_buckets() {
        return Err(SubtreeError::BucketOutOfRange {
            bucket_idx,
            num_buckets: spec.num_buckets(),
        });
    }
    let expected_len: usize = spec.record_size();
    if record.len() != expected_len {
        return Err(SubtreeError::BucketLengthMismatch {
            expected: expected_len,
            actual: record.len(),
        });
    }

    let count: usize = u16::from_le_bytes([record[0], record[1]]) as usize;
    if count > spec.bucket_capacity {
        return Err(SubtreeError::MalformedBucket {
            bucket_idx,
            reason: "bucket slot count exceeds bucket_capacity",
        });
    }

    let slot_size: usize = spec.slot_size();
    let active_end: usize = BUCKET_HEADER_BYTES + count * slot_size;
    if record[active_end..].iter().any(|&b| b != 0) {
        return Err(SubtreeError::MalformedBucket {
            bucket_idx,
            reason: "non-zero trailing bytes in unused bucket slots",
        });
    }

    let mut entries: Vec<([u8; 32], Vec<u8>)> = Vec::with_capacity(count);
    for slot_idx in 0..count {
        let off: usize = BUCKET_HEADER_BYTES + slot_idx * slot_size;
        let slot: &[u8] = &record[off..off + slot_size];
        let (smt_key, value): ([u8; 32], Vec<u8>) = match spec.key_mode {
            SlotKeyMode::StoredKey => {
                let mut key = [0u8; 32];
                key.copy_from_slice(&slot[..32]);
                (key, slot[32..].to_vec())
            }
            SlotKeyMode::DerivedKey => {
                let key: [u8; 32] =
                    hasher
                        .derive_key(slot)
                        .ok_or(SubtreeError::MalformedBucket {
                            bucket_idx,
                            reason: "hasher failed to derive SMT key from slot value",
                        })?;
                (key, slot.to_vec())
            }
        };
        if prefix_of(&smt_key, spec.cut_depth) != bucket_idx {
            return Err(SubtreeError::MalformedBucket {
                bucket_idx,
                reason: "slot SMT key prefix does not match bucket_idx",
            });
        }
        entries.push((smt_key, value));
    }

    // Check uniqueness inside bucket by sorting a key list (B is small).
    if entries.len() > 1 {
        let mut keys: Vec<[u8; 32]> = entries.iter().map(|(k, _)| *k).collect();
        keys.sort_unstable();
        if let Some(dup) = keys.windows(2).find(|w| w[0] == w[1]) {
            return Err(SubtreeError::DuplicateKey(dup[0]));
        }
    }

    Ok(entries)
}

/// Verifies a decoded bucket's entries together with any overflow entries for
/// `bucket_idx` by folding their SMT subtree root at `spec.cut_depth`.
///
/// Rejects duplicate keys between bucket and overflow.
pub fn compute_bucket_subtree_root<H: SmtHasher>(
    spec: &SubtreeTableSpec,
    bucket_idx: usize,
    bucket_entries: &[BucketEntry],
    overflow_keys: &[[u8; 32]],
    overflow_map: &BTreeMap<[u8; 32], Vec<u8>>,
    hasher: &H,
) -> Result<[u8; 32], SubtreeError> {
    let total: usize = bucket_entries.len() + overflow_keys.len();
    if total == 0 {
        return Ok(hasher.empty_node(usize::from(spec.cut_depth)));
    }
    let mut leaves: Vec<([u8; 32], [u8; 32])> = Vec::with_capacity(total);
    for (k, v) in bucket_entries {
        leaves.push((*k, hasher.hash_leaf(k, v)));
    }
    for k in overflow_keys {
        if prefix_of(k, spec.cut_depth) != bucket_idx {
            return Err(SubtreeError::MalformedBucket {
                bucket_idx,
                reason: "overflow SMT key prefix does not match bucket_idx",
            });
        }
        let v: &[u8] = overflow_map.get(k).ok_or(SubtreeError::MalformedBucket {
            bucket_idx,
            reason: "overflow key missing from overflow map",
        })?;
        leaves.push((*k, hasher.hash_leaf(k, v)));
    }
    leaves.sort_unstable_by_key(|(k, _)| *k);
    if let Some(dup) = leaves.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(SubtreeError::DuplicateKey(dup[0].0));
    }
    Ok(hasher.fold_bucket_leaves(&leaves, usize::from(spec.cut_depth)))
}

/// Compact sparse XOR diff for one bucket record.
///
/// Instead of transmitting an entire `record_size`-byte XOR mask when only a
/// single slot changes, `runs` stores sorted, non-overlapping `(offset, xor_bytes)`
/// segments containing non-zero XOR bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseBucketDelta {
    /// Target bucket index (`0..2^cut_depth`).
    pub bucket_idx: usize,
    /// Non-overlapping `(byte_offset, xor_bytes)` patches within `0..record_size`.
    pub runs: Vec<(u32, Vec<u8>)>,
}

impl SparseBucketDelta {
    /// Compresses a pair of equal-length bucket slices `(old, new)` into minimal
    /// non-zero XOR runs (coalescing gaps smaller than `8` bytes so run headers
    /// stay compact).
    pub fn from_before_after(bucket_idx: usize, old: &[u8], new: &[u8]) -> Option<Self> {
        debug_assert_eq!(old.len(), new.len());
        const MERGE_GAP: usize = 8;
        let len: usize = old.len();
        let mut runs: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut i: usize = 0;

        while i < len {
            if old[i] == new[i] {
                i += 1;
                continue;
            }
            let start: usize = i;
            let mut end: usize = i + 1;
            let mut zero_run: usize = 0;
            i += 1;
            while i < len {
                if old[i] != new[i] {
                    end = i + 1;
                    zero_run = 0;
                } else {
                    zero_run += 1;
                    if zero_run >= MERGE_GAP {
                        break;
                    }
                }
                i += 1;
            }
            let mut xor_bytes: Vec<u8> = Vec::with_capacity(end - start);
            for pos in start..end {
                xor_bytes.push(old[pos] ^ new[pos]);
            }
            runs.push((start as u32, xor_bytes));
        }

        if runs.is_empty() {
            None
        } else {
            Some(Self { bucket_idx, runs })
        }
    }

    /// Approximate serialized byte length of this sparse patch on the wire.
    pub fn wire_bytes(&self) -> usize {
        // 4 B bucket_idx + 2 B run count + sum(4 B offset + 2 B len + bytes)
        6 + self.runs.iter().map(|(_, b)| 6 + b.len()).sum::<usize>()
    }

    /// Validates all runs against `record_size` and expands them into a full
    /// `record_size`-byte XOR delta suitable for [`crate::keyword::IndexPirClient::prepare_index_deltas`].
    pub fn expand(&self, record_size: usize) -> Result<Vec<u8>, SubtreeError> {
        if self.runs.is_empty() {
            return Err(SubtreeError::InvalidDelta(
                "sparse bucket delta must contain at least one run",
            ));
        }
        let mut out: Vec<u8> = vec![0u8; record_size];
        let mut prev_end: usize = 0;
        for (offset_u32, bytes) in &self.runs {
            if bytes.is_empty() {
                return Err(SubtreeError::InvalidDelta("empty XOR run"));
            }
            let offset: usize = *offset_u32 as usize;
            if offset < prev_end {
                return Err(SubtreeError::InvalidDelta(
                    "unsorted or overlapping XOR runs",
                ));
            }
            let end: usize = offset
                .checked_add(bytes.len())
                .ok_or(SubtreeError::InvalidDelta("XOR run offset overflow"))?;
            if end > record_size {
                return Err(SubtreeError::InvalidDelta(
                    "XOR run exceeds bucket record_size",
                ));
            }
            out[offset..end].copy_from_slice(bytes);
            prev_end = end;
        }
        Ok(out)
    }
}

/// Public overflow state transition carried inside a [`SubtreeEpochUpdate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverflowOp {
    /// Insert or update `(smt_key, value)` in the public overflow map.
    Upsert {
        /// 32-byte SMT key.
        smt_key: [u8; 32],
        /// Fixed-size value bytes (`value_size`).
        value: Vec<u8>,
    },
    /// Remove `smt_key` from the public overflow map.
    Remove {
        /// 32-byte SMT key to remove.
        smt_key: [u8; 32],
    },
}

/// Mutation submitted to [`SubtreeTable::apply_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubtreeMutation {
    /// Insert a new `(smt_key, value)` or overwrite an existing `smt_key`.
    Upsert {
        /// 32-byte SMT key.
        smt_key: [u8; 32],
        /// Fixed-size value bytes (`value_size`).
        value: Vec<u8>,
    },
    /// Delete `smt_key` if present.
    Delete {
        /// 32-byte SMT key to delete.
        smt_key: [u8; 32],
    },
}

/// Atomic per-block / per-epoch delta published by a [`SubtreeTable`] server
/// and applied by [`SubtreeClient::apply_epoch_update`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtreeEpochUpdate {
    /// Major geometry epoch this update targets.
    pub table_epoch: u64,
    /// Client's required starting `state_epoch`.
    pub from_state_epoch: u64,
    /// Resulting `state_epoch` (`> from_state_epoch`).
    pub to_state_epoch: u64,
    /// Client's required starting PIR backend snapshot epoch.
    pub from_backend_epoch: u64,
    /// Resulting PIR backend snapshot epoch (`from_backend_epoch + 1` when
    /// `bucket_patches` is non-empty, else `from_backend_epoch`).
    pub to_backend_epoch: u64,
    /// New full 256-bit SMT root after applying `cap_updates`.
    pub new_root: [u8; 32],
    /// Updated `(bucket_idx, new_subtree_root)` entries for [`TopCap`].
    pub cap_updates: Vec<(usize, [u8; 32])>,
    /// Sparse XOR patches for modified PIR buckets.
    pub bucket_patches: Vec<SparseBucketDelta>,
    /// Public overflow updates (normally empty unless a bucket exceeded `bucket_capacity`).
    pub overflow_ops: Vec<OverflowOp>,
}

impl SubtreeEpochUpdate {
    /// Approximate serialized byte length of the full epoch update on the wire.
    pub fn wire_bytes(&self) -> usize {
        // Header: 5*8 (epochs) + 32 (new_root) + counts (12) = 84 B
        let cap_bytes: usize = self.cap_updates.len() * (4 + 32);
        let patch_bytes: usize = self.bucket_patches.iter().map(|p| p.wire_bytes()).sum();
        let overflow_bytes: usize = self
            .overflow_ops
            .iter()
            .map(|op| match op {
                OverflowOp::Upsert { value, .. } => 1 + 32 + 4 + value.len(),
                OverflowOp::Remove { .. } => 1 + 32,
            })
            .sum();
        84 + cap_bytes + patch_bytes + overflow_bytes
    }
}

/// Build-time statistics reported by [`SubtreeTable::build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubtreeBuildStats {
    /// Total entries inserted into the table (buckets + overflow).
    pub num_entries: usize,
    /// Number of non-empty buckets.
    pub non_empty_buckets: usize,
    /// Maximum occupancy observed across all `2^cut_depth` buckets (before overflow cap).
    pub max_bucket_load: usize,
    /// Number of entries spilled into the public overflow map.
    pub overflow_entries: usize,
    /// Number of buckets that had at least one overflow entry.
    pub overflow_buckets: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyLocation {
    Bucket { bucket_idx: usize, slot_idx: usize },
    Overflow { bucket_idx: usize },
}

/// Server-side Subtree-Cut Verifiable PIR table maintaining:
///
/// - `database`: contiguous `2^cut_depth * record_size` bytes ready for PIR answers
///   and `HintInit` streaming,
/// - `top_cap`: public top-`D` Merkle cap folding directly to the 256-bit SMT root,
/// - `overflow`: public overflow map for rare buckets exceeding `bucket_capacity`,
/// - an O(1) key-location index for fast live updates, inserts, and deletes.
#[derive(Debug, Clone)]
pub struct SubtreeTable<H: SmtHasher> {
    spec: SubtreeTableSpec,
    hasher: H,
    state_epoch: u64,
    backend_epoch: u64,
    database: Vec<u8>,
    counts: Vec<u16>,
    top_cap: TopCap,
    overflow: BTreeMap<[u8; 32], Vec<u8>>,
    overflow_by_bucket: HashMap<usize, Vec<[u8; 32]>>,
    key_index: HashMap<[u8; 32], KeyLocation>,
}

impl<H: SmtHasher> SubtreeTable<H> {
    /// Creates an empty [`SubtreeTable`] at `state_epoch = 0`, `backend_epoch = 0`.
    pub fn empty(spec: SubtreeTableSpec, hasher: H) -> Result<Self, SubtreeError> {
        spec.validate()?;
        let num_buckets: usize = spec.num_buckets();
        let top_cap: TopCap = TopCap::empty(spec.cut_depth, &hasher)?;
        Ok(Self {
            database: vec![0u8; spec.database_bytes()],
            counts: vec![0u16; num_buckets],
            spec,
            hasher,
            state_epoch: 0,
            backend_epoch: 0,
            top_cap,
            overflow: BTreeMap::new(),
            overflow_by_bucket: HashMap::new(),
            key_index: HashMap::new(),
        })
    }

    /// Builds a [`SubtreeTable`] from an iterator of `(smt_key, value)` pairs
    /// using a single thread.
    ///
    /// Rejects duplicate keys, wrong value sizes, and `DerivedKey` mismatches.
    pub fn build<I>(
        spec: SubtreeTableSpec,
        hasher: H,
        entries: I,
    ) -> Result<(Self, SubtreeBuildStats), SubtreeError>
    where
        I: IntoIterator<Item = ([u8; 32], Vec<u8>)>,
    {
        Self::build_with_threads(spec, hasher, entries, 1)
    }

    /// Builds a [`SubtreeTable`] from an iterator of `(smt_key, value)` pairs,
    /// folding the `2^cut_depth` bucket subtrees across up to `threads` workers
    /// on native targets (`wasm32` always runs single-threaded).
    pub fn build_with_threads<I>(
        spec: SubtreeTableSpec,
        hasher: H,
        entries: I,
        threads: usize,
    ) -> Result<(Self, SubtreeBuildStats), SubtreeError>
    where
        I: IntoIterator<Item = ([u8; 32], Vec<u8>)>,
    {
        spec.validate()?;
        let num_buckets: usize = spec.num_buckets();
        let record_size: usize = spec.record_size();
        let slot_size: usize = spec.slot_size();

        let mut database: Vec<u8> = vec![0u8; spec.database_bytes()];
        let mut counts: Vec<u16> = vec![0u16; num_buckets];
        let mut overflow: BTreeMap<[u8; 32], Vec<u8>> = BTreeMap::new();
        let mut overflow_by_bucket: HashMap<usize, Vec<[u8; 32]>> = HashMap::new();
        let mut key_index: HashMap<[u8; 32], KeyLocation> = HashMap::new();

        // Collect per-bucket leaf hashes so we fold each bucket once at the end.
        let mut per_bucket_leaves: Vec<Vec<([u8; 32], [u8; 32])>> = vec![Vec::new(); num_buckets];

        for (smt_key, value) in entries {
            if value.len() != spec.value_size {
                return Err(SubtreeError::ValueLengthMismatch {
                    expected: spec.value_size,
                    actual: value.len(),
                });
            }
            if spec.key_mode == SlotKeyMode::DerivedKey {
                let derived: [u8; 32] = hasher
                    .derive_key(&value)
                    .ok_or(SubtreeError::DerivedKeyMismatch)?;
                if derived != smt_key {
                    return Err(SubtreeError::DerivedKeyMismatch);
                }
            }
            if key_index.contains_key(&smt_key) {
                return Err(SubtreeError::DuplicateKey(smt_key));
            }

            let bucket_idx: usize = prefix_of(&smt_key, spec.cut_depth);
            let leaf_hash: [u8; 32] = hasher.hash_leaf(&smt_key, &value);
            per_bucket_leaves[bucket_idx].push((smt_key, leaf_hash));

            let count: usize = usize::from(counts[bucket_idx]);
            if count < spec.bucket_capacity {
                let rec_off: usize = bucket_idx * record_size;
                let slot_off: usize = rec_off + BUCKET_HEADER_BYTES + count * slot_size;
                write_slot(
                    spec.key_mode,
                    &mut database[slot_off..slot_off + slot_size],
                    &smt_key,
                    &value,
                );
                let new_count: u16 = (count + 1) as u16;
                counts[bucket_idx] = new_count;
                database[rec_off..rec_off + 2].copy_from_slice(&new_count.to_le_bytes());
                key_index.insert(
                    smt_key,
                    KeyLocation::Bucket {
                        bucket_idx,
                        slot_idx: count,
                    },
                );
            } else {
                overflow.insert(smt_key, value);
                overflow_by_bucket
                    .entry(bucket_idx)
                    .or_default()
                    .push(smt_key);
                key_index.insert(smt_key, KeyLocation::Overflow { bucket_idx });
            }
        }

        let mut non_empty_buckets: usize = 0;
        let mut max_bucket_load: usize = 0;
        for leaves in &per_bucket_leaves {
            let load: usize = leaves.len();
            if load > 0 {
                non_empty_buckets += 1;
                if load > max_bucket_load {
                    max_bucket_load = load;
                }
            }
        }

        let subtree_roots: Vec<[u8; 32]> = fold_all_buckets_parallel(
            &hasher,
            &mut per_bucket_leaves,
            usize::from(spec.cut_depth),
            threads,
        );

        let top_cap: TopCap = TopCap::from_subtree_roots(spec.cut_depth, &subtree_roots, &hasher)?;
        let stats = SubtreeBuildStats {
            num_entries: key_index.len(),
            non_empty_buckets,
            max_bucket_load,
            overflow_entries: overflow.len(),
            overflow_buckets: overflow_by_bucket.len(),
        };

        Ok((
            Self {
                spec,
                hasher,
                state_epoch: 0,
                backend_epoch: 0,
                database,
                counts,
                top_cap,
                overflow,
                overflow_by_bucket,
                key_index,
            },
            stats,
        ))
    }

    /// Public table specification.
    #[inline]
    pub fn spec(&self) -> &SubtreeTableSpec {
        &self.spec
    }

    /// Reference to the SMT hasher.
    #[inline]
    pub fn hasher(&self) -> &H {
        &self.hasher
    }

    /// Current logical state epoch (incremented on every `apply_batch` call).
    #[inline]
    pub fn state_epoch(&self) -> u64 {
        self.state_epoch
    }

    /// Current PIR backend snapshot epoch (incremented only when `apply_batch`
    /// modifies at least one PIR bucket, matching `MultiLevelClient::epoch()`
    /// and `protocol::Client::database_version()`).
    #[inline]
    pub fn backend_epoch(&self) -> u64 {
        self.backend_epoch
    }

    /// Full 256-bit SMT root (`top_cap.root()`).
    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.top_cap.root()
    }

    /// BLAKE3 digest of the exact serving `database()` bytes (authenticating
    /// the server's unordered slot layout for fresh `HintInit` clients).
    pub fn snapshot_digest(&self) -> [u8; 32] {
        *blake3::hash(&self.database).as_bytes()
    }

    /// Public top-`D` Merkle cap.
    #[inline]
    pub fn top_cap(&self) -> &TopCap {
        &self.top_cap
    }

    /// Flat PIR database bytes (`2^cut_depth * record_size`).
    #[inline]
    pub fn database(&self) -> &[u8] {
        &self.database
    }

    /// Public overflow map (`smt_key -> value`).
    #[inline]
    pub fn overflow(&self) -> &BTreeMap<[u8; 32], Vec<u8>> {
        &self.overflow
    }

    /// Total number of live entries stored in buckets + overflow.
    #[inline]
    pub fn len(&self) -> usize {
        self.key_index.len()
    }

    /// Returns `true` when the table has no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.key_index.is_empty()
    }

    /// Plaintext O(1) lookup by `smt_key`.
    pub fn get(&self, smt_key: &[u8; 32]) -> Option<Vec<u8>> {
        match *self.key_index.get(smt_key)? {
            KeyLocation::Bucket {
                bucket_idx,
                slot_idx,
            } => {
                let off: usize =
                    bucket_idx * self.spec.record_size() + self.spec.slot_offset(slot_idx);
                let slot: &[u8] = &self.database[off..off + self.spec.slot_size()];
                match self.spec.key_mode {
                    SlotKeyMode::StoredKey => Some(slot[32..].to_vec()),
                    SlotKeyMode::DerivedKey => Some(slot.to_vec()),
                }
            }
            KeyLocation::Overflow { .. } => self.overflow.get(smt_key).cloned(),
        }
    }

    /// Applies an atomic batch of upserts/deletes, advances `state_epoch` by 1,
    /// updates affected buckets and `TopCap`, and returns the minimal
    /// [`SubtreeEpochUpdate`] with sparse XOR patches.
    ///
    /// Enforces [`MAX_SUBTREE_UPDATE_EXPANDED_BYTES`] before mutating `self`
    /// (matching [`SubtreeClient::apply_epoch_update`]) so the server never
    /// commits an epoch whose live update clients would reject. Batches larger
    /// than that budget must be split across epochs or served via a fresh
    /// authenticated snapshot.
    pub fn apply_batch(
        &mut self,
        mutations: &[SubtreeMutation],
    ) -> Result<SubtreeEpochUpdate, SubtreeError> {
        let record_size: usize = self.spec.record_size();
        // Validate every mutation and the expanded-delta budget up front so
        // `self` is never partially mutated on error.
        let mut distinct_buckets: std::collections::HashSet<usize> =
            std::collections::HashSet::with_capacity(mutations.len().min(self.spec.num_buckets()));
        for m in mutations {
            match m {
                SubtreeMutation::Upsert { smt_key, value } => {
                    if value.len() != self.spec.value_size {
                        return Err(SubtreeError::ValueLengthMismatch {
                            expected: self.spec.value_size,
                            actual: value.len(),
                        });
                    }
                    if self.spec.key_mode == SlotKeyMode::DerivedKey {
                        let derived: [u8; 32] = self
                            .hasher
                            .derive_key(value)
                            .ok_or(SubtreeError::DerivedKeyMismatch)?;
                        if derived != *smt_key {
                            return Err(SubtreeError::DerivedKeyMismatch);
                        }
                    }
                    distinct_buckets.insert(prefix_of(smt_key, self.spec.cut_depth));
                }
                SubtreeMutation::Delete { smt_key } => {
                    distinct_buckets.insert(prefix_of(smt_key, self.spec.cut_depth));
                }
            }
        }
        let max_expanded_bytes: usize =
            distinct_buckets
                .len()
                .checked_mul(record_size)
                .ok_or(SubtreeError::InvalidDelta(
                    "batch expanded bucket patches exceed MAX_SUBTREE_UPDATE_EXPANDED_BYTES",
                ))?;
        if max_expanded_bytes > MAX_SUBTREE_UPDATE_EXPANDED_BYTES {
            return Err(SubtreeError::InvalidDelta(
                "batch expanded bucket patches exceed MAX_SUBTREE_UPDATE_EXPANDED_BYTES",
            ));
        }

        let from_state_epoch: u64 = self.state_epoch;
        let to_state_epoch: u64 = from_state_epoch
            .checked_add(1)
            .ok_or(SubtreeError::InvalidParams("state_epoch overflow"))?;
        let from_backend_epoch: u64 = self.backend_epoch;
        if !distinct_buckets.is_empty() && from_backend_epoch == u64::MAX {
            return Err(SubtreeError::InvalidParams("backend_epoch overflow"));
        }

        let slot_size: usize = self.spec.slot_size();

        // Snapshot original bytes of every touched bucket before mutating so we
        // emit one coalesced SparseBucketDelta per bucket.
        let mut before_buckets: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut overflow_ops_map: BTreeMap<[u8; 32], OverflowOp> = BTreeMap::new();

        for m in mutations {
            match m {
                SubtreeMutation::Upsert { smt_key, value } => {
                    let bucket_idx: usize = prefix_of(smt_key, self.spec.cut_depth);
                    before_buckets.entry(bucket_idx).or_insert_with(|| {
                        let off: usize = bucket_idx * record_size;
                        self.database[off..off + record_size].to_vec()
                    });

                    match self.key_index.get(smt_key).copied() {
                        Some(KeyLocation::Bucket {
                            bucket_idx: b,
                            slot_idx,
                        }) => {
                            let off: usize = b * record_size + self.spec.slot_offset(slot_idx);
                            write_slot(
                                self.spec.key_mode,
                                &mut self.database[off..off + slot_size],
                                smt_key,
                                value,
                            );
                        }
                        Some(KeyLocation::Overflow { .. }) => {
                            self.overflow.insert(*smt_key, value.clone());
                            overflow_ops_map.insert(
                                *smt_key,
                                OverflowOp::Upsert {
                                    smt_key: *smt_key,
                                    value: value.clone(),
                                },
                            );
                        }
                        None => {
                            let count: usize = usize::from(self.counts[bucket_idx]);
                            if count < self.spec.bucket_capacity {
                                let rec_off: usize = bucket_idx * record_size;
                                let slot_off: usize = rec_off + self.spec.slot_offset(count);
                                write_slot(
                                    self.spec.key_mode,
                                    &mut self.database[slot_off..slot_off + slot_size],
                                    smt_key,
                                    value,
                                );
                                let new_count: u16 = (count + 1) as u16;
                                self.counts[bucket_idx] = new_count;
                                self.database[rec_off..rec_off + 2]
                                    .copy_from_slice(&new_count.to_le_bytes());
                                self.key_index.insert(
                                    *smt_key,
                                    KeyLocation::Bucket {
                                        bucket_idx,
                                        slot_idx: count,
                                    },
                                );
                            } else {
                                self.overflow.insert(*smt_key, value.clone());
                                self.overflow_by_bucket
                                    .entry(bucket_idx)
                                    .or_default()
                                    .push(*smt_key);
                                self.key_index
                                    .insert(*smt_key, KeyLocation::Overflow { bucket_idx });
                                overflow_ops_map.insert(
                                    *smt_key,
                                    OverflowOp::Upsert {
                                        smt_key: *smt_key,
                                        value: value.clone(),
                                    },
                                );
                            }
                        }
                    }
                }
                SubtreeMutation::Delete { smt_key } => {
                    let Some(loc) = self.key_index.remove(smt_key) else {
                        continue;
                    };
                    match loc {
                        KeyLocation::Bucket {
                            bucket_idx,
                            slot_idx,
                        } => {
                            before_buckets.entry(bucket_idx).or_insert_with(|| {
                                let off: usize = bucket_idx * record_size;
                                self.database[off..off + record_size].to_vec()
                            });

                            // If an overflow entry exists for this bucket, promote it into
                            // the freed slot to keep overflow minimal; otherwise swap-remove.
                            let promoted: Option<([u8; 32], Vec<u8>)> = self
                                .overflow_by_bucket
                                .get_mut(&bucket_idx)
                                .and_then(|keys| keys.pop())
                                .and_then(|k| self.overflow.remove(&k).map(|v| (k, v)));
                            if let Some(keys) = self.overflow_by_bucket.get(&bucket_idx) {
                                if keys.is_empty() {
                                    self.overflow_by_bucket.remove(&bucket_idx);
                                }
                            }

                            let rec_off: usize = bucket_idx * record_size;
                            if let Some((prom_key, prom_val)) = promoted {
                                let slot_off: usize = rec_off + self.spec.slot_offset(slot_idx);
                                write_slot(
                                    self.spec.key_mode,
                                    &mut self.database[slot_off..slot_off + slot_size],
                                    &prom_key,
                                    &prom_val,
                                );
                                self.key_index.insert(
                                    prom_key,
                                    KeyLocation::Bucket {
                                        bucket_idx,
                                        slot_idx,
                                    },
                                );
                                overflow_ops_map
                                    .insert(prom_key, OverflowOp::Remove { smt_key: prom_key });
                            } else {
                                let count: usize = usize::from(self.counts[bucket_idx]);
                                let last_idx: usize = count - 1;
                                if slot_idx != last_idx {
                                    let last_off: usize = rec_off + self.spec.slot_offset(last_idx);
                                    let dst_off: usize = rec_off + self.spec.slot_offset(slot_idx);
                                    let moved_slot: Vec<u8> =
                                        self.database[last_off..last_off + slot_size].to_vec();
                                    let moved_key: [u8; 32] =
                                        extract_slot_key(&self.spec, &self.hasher, &moved_slot);
                                    self.database[dst_off..dst_off + slot_size]
                                        .copy_from_slice(&moved_slot);
                                    self.key_index.insert(
                                        moved_key,
                                        KeyLocation::Bucket {
                                            bucket_idx,
                                            slot_idx,
                                        },
                                    );
                                }
                                let last_off: usize = rec_off + self.spec.slot_offset(last_idx);
                                self.database[last_off..last_off + slot_size].fill(0);
                                let new_count: u16 = last_idx as u16;
                                self.counts[bucket_idx] = new_count;
                                self.database[rec_off..rec_off + 2]
                                    .copy_from_slice(&new_count.to_le_bytes());
                            }
                        }
                        KeyLocation::Overflow { bucket_idx } => {
                            before_buckets.entry(bucket_idx).or_insert_with(|| {
                                let off: usize = bucket_idx * record_size;
                                self.database[off..off + record_size].to_vec()
                            });
                            self.overflow.remove(smt_key);
                            if let Some(keys) = self.overflow_by_bucket.get_mut(&bucket_idx) {
                                keys.retain(|k| k != smt_key);
                                if keys.is_empty() {
                                    self.overflow_by_bucket.remove(&bucket_idx);
                                }
                            }
                            overflow_ops_map
                                .insert(*smt_key, OverflowOp::Remove { smt_key: *smt_key });
                        }
                    }
                }
            }
        }

        let mut cap_updates: Vec<(usize, [u8; 32])> = Vec::with_capacity(before_buckets.len());
        let mut bucket_patches: Vec<SparseBucketDelta> = Vec::with_capacity(before_buckets.len());

        for (bucket_idx, old_bytes) in &before_buckets {
            let off: usize = bucket_idx * record_size;
            let new_bytes: &[u8] = &self.database[off..off + record_size];
            if let Some(patch) =
                SparseBucketDelta::from_before_after(*bucket_idx, old_bytes, new_bytes)
            {
                bucket_patches.push(patch);
            }
            let new_subroot: [u8; 32] = self.recompute_bucket_root(*bucket_idx);
            if new_subroot != self.top_cap.subtree_root(*bucket_idx)? {
                cap_updates.push((*bucket_idx, new_subroot));
            }
        }

        let new_root: [u8; 32] = self.top_cap.apply_updates(&cap_updates, &self.hasher)?;
        self.state_epoch = to_state_epoch;
        let to_backend_epoch: u64 = if !bucket_patches.is_empty() {
            let next_be: u64 = from_backend_epoch
                .checked_add(1)
                .ok_or(SubtreeError::InvalidParams("backend_epoch overflow"))?;
            self.backend_epoch = next_be;
            next_be
        } else {
            from_backend_epoch
        };

        Ok(SubtreeEpochUpdate {
            table_epoch: self.spec.table_epoch,
            from_state_epoch,
            to_state_epoch,
            from_backend_epoch,
            to_backend_epoch,
            new_root,
            cap_updates,
            bucket_patches,
            overflow_ops: overflow_ops_map.into_values().collect(),
        })
    }

    fn recompute_bucket_root(&self, bucket_idx: usize) -> [u8; 32] {
        let count: usize = usize::from(self.counts[bucket_idx]);
        let ov_keys: Option<&Vec<[u8; 32]>> = self.overflow_by_bucket.get(&bucket_idx);
        let ov_len: usize = ov_keys.map_or(0, Vec::len);
        if count + ov_len == 0 {
            return self.hasher.empty_node(usize::from(self.spec.cut_depth));
        }
        let rec_off: usize = bucket_idx * self.spec.record_size();
        let slot_size: usize = self.spec.slot_size();
        let mut leaves: Vec<([u8; 32], [u8; 32])> = Vec::with_capacity(count + ov_len);

        for slot_idx in 0..count {
            let off: usize = rec_off + self.spec.slot_offset(slot_idx);
            let slot: &[u8] = &self.database[off..off + slot_size];
            let (k, v): ([u8; 32], &[u8]) = match self.spec.key_mode {
                SlotKeyMode::StoredKey => {
                    let mut key = [0u8; 32];
                    key.copy_from_slice(&slot[..32]);
                    (key, &slot[32..])
                }
                SlotKeyMode::DerivedKey => {
                    let key: [u8; 32] = self
                        .hasher
                        .derive_key(slot)
                        .expect("table invariant: valid derived key");
                    (key, slot)
                }
            };
            leaves.push((k, self.hasher.hash_leaf(&k, v)));
        }
        if let Some(keys) = ov_keys {
            for k in keys {
                let v: &[u8] = self
                    .overflow
                    .get(k)
                    .expect("table invariant: overflow key present");
                leaves.push((*k, self.hasher.hash_leaf(k, v)));
            }
        }
        leaves.sort_unstable_by_key(|(k, _)| *k);
        self.hasher
            .fold_bucket_leaves(&leaves, usize::from(self.spec.cut_depth))
    }
}

fn effective_worker_threads(requested: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = requested;
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        requested.max(1)
    }
}

const FOLD_BATCH_BUCKETS: usize = 64;
const FOLD_BATCH_MAX_LEAVES: usize = 4096;

fn fold_bucket_chunk<H: SmtHasher>(
    hasher: &H,
    cut_depth: usize,
    out_chunk: &mut [[u8; 32]],
    leaves_chunk: &mut [Vec<([u8; 32], [u8; 32])>],
) {
    let mut pos: usize = 0;
    while pos < out_chunk.len() {
        let max_take: usize = (out_chunk.len() - pos).min(FOLD_BATCH_BUCKETS);
        let mut take: usize = 0;
        let mut batch_leaves: usize = 0;
        while take < max_take {
            let n: usize = leaves_chunk[pos + take].len();
            if take > 0 && batch_leaves.saturating_add(n) > FOLD_BATCH_MAX_LEAVES {
                break;
            }
            batch_leaves = batch_leaves.saturating_add(n);
            take += 1;
            if batch_leaves >= FOLD_BATCH_MAX_LEAVES {
                break;
            }
        }
        for leaves in &mut leaves_chunk[pos..pos + take] {
            if !leaves.is_empty() {
                leaves.sort_unstable_by_key(|(k, _)| *k);
            }
        }
        let mut slices: [&[([u8; 32], [u8; 32])]; FOLD_BATCH_BUCKETS] = [&[]; FOLD_BATCH_BUCKETS];
        for (dst, src) in slices[..take]
            .iter_mut()
            .zip(&leaves_chunk[pos..pos + take])
        {
            *dst = src.as_slice();
        }
        hasher.fold_buckets_batch(&slices[..take], cut_depth, &mut out_chunk[pos..pos + take]);
        pos += take;
    }
}

fn fold_all_buckets_parallel<H: SmtHasher>(
    hasher: &H,
    per_bucket_leaves: &mut [Vec<([u8; 32], [u8; 32])>],
    cut_depth: usize,
    threads: usize,
) -> Vec<[u8; 32]> {
    let num_buckets: usize = per_bucket_leaves.len();
    let mut roots: Vec<[u8; 32]> = vec![[0u8; 32]; num_buckets];

    #[cfg(not(target_arch = "wasm32"))]
    {
        let workers: usize = effective_worker_threads(threads).min(num_buckets);
        if workers > 1 && num_buckets >= 16 {
            let chunk_len: usize = num_buckets.div_ceil(workers);
            let chunks: Vec<_> = roots
                .chunks_mut(chunk_len)
                .zip(per_bucket_leaves.chunks_mut(chunk_len))
                .collect();
            let queue = std::sync::Mutex::new(chunks);
            let drain = || loop {
                let item = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
                let Some((out_chunk, leaves_chunk)) = item else {
                    break;
                };
                fold_bucket_chunk(hasher, cut_depth, out_chunk, leaves_chunk);
            };
            std::thread::scope(|scope| {
                // Spawn up to `workers - 1` helper threads fallibly; the caller
                // thread drains alongside them (or drains everything inline if
                // the OS refuses thread creation).
                for _ in 1..workers {
                    let _ = std::thread::Builder::new().spawn_scoped(scope, drain);
                }
                drain();
            });
            return roots;
        }
    }

    #[cfg(target_arch = "wasm32")]
    let _ = threads;

    fold_bucket_chunk(hasher, cut_depth, &mut roots, per_bucket_leaves);
    roots
}

fn write_slot(mode: SlotKeyMode, dst: &mut [u8], smt_key: &[u8; 32], value: &[u8]) {
    match mode {
        SlotKeyMode::StoredKey => {
            dst[..32].copy_from_slice(smt_key);
            dst[32..].copy_from_slice(value);
        }
        SlotKeyMode::DerivedKey => {
            dst.copy_from_slice(value);
        }
    }
}

fn extract_slot_key<H: SmtHasher>(spec: &SubtreeTableSpec, hasher: &H, slot: &[u8]) -> [u8; 32] {
    match spec.key_mode {
        SlotKeyMode::StoredKey => {
            let mut key = [0u8; 32];
            key.copy_from_slice(&slot[..32]);
            key
        }
        SlotKeyMode::DerivedKey => hasher
            .derive_key(slot)
            .expect("table invariant: valid derived key"),
    }
}

/// Single-pass streaming `HintInit` builder that verifies every bucket against
/// an externally trusted 32-byte SMT root while constructing a [`MultiLevelClient`].
///
/// Works on both native targets and `wasm32-unknown-unknown` with zero host
/// imports: callers push arbitrary byte slices from an untrusted snapshot stream
/// via [`Self::push_bytes`], and [`Self::finish`] returns a verified
/// [`SubtreeClient<MultiLevelClient, H>`] only if the folded `TopCap` root equals
/// `trusted_root`.
pub struct VerifiedSubtreeHintBuilder<H: SmtHasher> {
    spec: SubtreeTableSpec,
    hasher: H,
    trusted_root: [u8; 32],
    expected_snapshot_digest: Option<[u8; 32]>,
    snapshot_hasher: blake3::Hasher,
    state_epoch: u64,
    backend_epoch: u64,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    threads: usize,
    overflow: BTreeMap<[u8; 32], Vec<u8>>,
    overflow_by_bucket: OverflowKeysByBucket,
    hint_builder: MultiLevelHintBuilder,
    subtree_roots: Vec<[u8; 32]>,
    pending_bucket: Vec<u8>,
    buckets_verified: usize,
}

impl<H: SmtHasher> VerifiedSubtreeHintBuilder<H> {
    /// Creates a new single-pass verified streaming `HintInit` builder.
    ///
    /// - `trusted_root` authenticates the logical 256-bit SMT state.
    /// - `expected_snapshot_digest` (when `Some`) authenticates the exact
    ///   serving byte layout (`SubtreeTable::snapshot_digest()`) so an
    ///   untrusted mirror cannot permute unordered slots inside a bucket and
    ///   desynchronize hints from the PIR server.
    /// - `backend_epoch` initializes the resulting [`MultiLevelClient`]'s
    ///   snapshot epoch so fresh clients and delta-updated clients agree on
    ///   the server's `MultiLevelAnswer::snapshot_epoch`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spec: SubtreeTableSpec,
        params: MultiLevelParams,
        seed: &[u8; 32],
        threads: usize,
        hasher: H,
        trusted_root: [u8; 32],
        expected_snapshot_digest: Option<[u8; 32]>,
        state_epoch: u64,
        backend_epoch: u64,
        overflow: BTreeMap<[u8; 32], Vec<u8>>,
    ) -> Result<Self, SubtreeError> {
        spec.validate()?;
        if params.num_entries != spec.num_buckets() || params.record_size != spec.record_size() {
            return Err(SubtreeError::InvalidParams(
                "MultiLevelParams geometry does not match SubtreeTableSpec",
            ));
        }

        let mut overflow_by_bucket: OverflowKeysByBucket = HashMap::new();
        for (k, v) in &overflow {
            if v.len() != spec.value_size {
                return Err(SubtreeError::ValueLengthMismatch {
                    expected: spec.value_size,
                    actual: v.len(),
                });
            }
            if spec.key_mode == SlotKeyMode::DerivedKey {
                let derived: [u8; 32] = hasher
                    .derive_key(v)
                    .ok_or(SubtreeError::DerivedKeyMismatch)?;
                if derived != *k {
                    return Err(SubtreeError::DerivedKeyMismatch);
                }
            }
            let b: usize = prefix_of(k, spec.cut_depth);
            overflow_by_bucket.entry(b).or_default().push(*k);
        }

        let eff_threads: usize = effective_worker_threads(threads);
        let hint_builder: MultiLevelHintBuilder =
            MultiLevelHintBuilder::new(params, seed, eff_threads)?;
        let num_buckets: usize = spec.num_buckets();
        Ok(Self {
            spec,
            hasher,
            trusted_root,
            expected_snapshot_digest,
            snapshot_hasher: blake3::Hasher::new(),
            state_epoch,
            backend_epoch,
            threads: eff_threads,
            overflow,
            overflow_by_bucket,
            hint_builder,
            subtree_roots: Vec::with_capacity(num_buckets),
            pending_bucket: Vec::new(),
            buckets_verified: 0,
        })
    }

    /// Streams arbitrary snapshot bytes, verifying every completed bucket
    /// before committing the bytes into [`MultiLevelHintBuilder`].
    pub fn push_bytes(&mut self, data: &[u8]) -> Result<(), SubtreeError> {
        let record_size: usize = self.spec.record_size();
        let expected_bytes: usize = self.spec.database_bytes();
        let already: usize = self.buckets_verified * record_size + self.pending_bucket.len();
        let new_total: usize = already
            .checked_add(data.len())
            .ok_or(SubtreeError::MultiLevel(
                MultiLevelError::DatabaseLengthMismatch {
                    expected: expected_bytes,
                    actual: usize::MAX,
                },
            ))?;
        if new_total > expected_bytes {
            return Err(SubtreeError::MultiLevel(
                MultiLevelError::DatabaseLengthMismatch {
                    expected: expected_bytes,
                    actual: new_total,
                },
            ));
        }

        // Verify all completed buckets in `data` BEFORE mutating `self` or feeding `hint_builder`.
        let mut cursor: &[u8] = data;
        let mut next_bucket: usize = self.buckets_verified;
        let mut new_roots: Vec<[u8; 32]> = Vec::new();
        let mut next_pending: Vec<u8> = Vec::new();
        let mut completed_pending: bool = false;

        if !self.pending_bucket.is_empty() && !cursor.is_empty() {
            let need: usize = record_size - self.pending_bucket.len();
            if cursor.len() >= need {
                let mut full: Vec<u8> = Vec::with_capacity(record_size);
                full.extend_from_slice(&self.pending_bucket);
                full.extend_from_slice(&cursor[..need]);
                let root: [u8; 32] = self.verify_one_bucket(next_bucket, &full)?;
                new_roots.push(root);
                next_bucket += 1;
                cursor = &cursor[need..];
                completed_pending = true;
            } else {
                // Still incomplete; no full bucket to verify yet.
                self.hint_builder.push_bytes(data)?;
                self.snapshot_hasher.update(data);
                self.pending_bucket.extend_from_slice(cursor);
                return Ok(());
            }
        }

        let full_buckets: usize = cursor.len() / record_size;
        if full_buckets > 0 {
            let aligned_bytes: usize = full_buckets * record_size;
            let chunk_roots: Vec<[u8; 32]> =
                self.verify_aligned_buckets(next_bucket, &cursor[..aligned_bytes])?;
            new_roots.extend_from_slice(&chunk_roots);
            next_bucket += full_buckets;
            cursor = &cursor[aligned_bytes..];
        }

        if !cursor.is_empty() {
            next_pending.extend_from_slice(cursor);
        }

        // All buckets verified; commit to hint_builder and local state atomically.
        self.hint_builder.push_bytes(data)?;
        self.snapshot_hasher.update(data);
        if completed_pending {
            self.pending_bucket.clear();
        }
        if !next_pending.is_empty() {
            self.pending_bucket = next_pending;
        }
        self.subtree_roots.extend_from_slice(&new_roots);
        self.buckets_verified = next_bucket;
        Ok(())
    }

    fn verify_aligned_buckets(
        &self,
        start_bucket: usize,
        aligned_data: &[u8],
    ) -> Result<Vec<[u8; 32]>, SubtreeError> {
        let record_size: usize = self.spec.record_size();
        let count: usize = aligned_data.len() / record_size;
        let mut roots: Vec<[u8; 32]> = vec![[0u8; 32]; count];

        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers: usize = self.threads.min(count);
            if workers > 1 && count >= 16 {
                let chunk_len: usize = count.div_ceil(workers);
                let chunks: Vec<_> = roots
                    .chunks_mut(chunk_len)
                    .enumerate()
                    .map(|(t, slice)| (t * chunk_len, slice))
                    .collect();
                let queue = std::sync::Mutex::new(chunks);
                let first_err: std::sync::Mutex<Option<SubtreeError>> = std::sync::Mutex::new(None);
                let this = self;
                let drain = || loop {
                    if first_err
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_some()
                    {
                        break;
                    }
                    let item = queue.lock().unwrap_or_else(|e| e.into_inner()).pop();
                    let Some((lo, out_slice)) = item else {
                        break;
                    };
                    let hi: usize = lo + out_slice.len();
                    let slice_bytes: &[u8] = &aligned_data[lo * record_size..hi * record_size];
                    if let Err(err) =
                        this.verify_bucket_slice(start_bucket + lo, slice_bytes, out_slice)
                    {
                        let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if slot.is_none() {
                            *slot = Some(err);
                        }
                        return;
                    }
                };
                std::thread::scope(|scope| {
                    for _ in 1..workers {
                        let _ = std::thread::Builder::new().spawn_scoped(scope, drain);
                    }
                    drain();
                });
                if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(err);
                }
                return Ok(roots);
            }
        }

        self.verify_bucket_slice(start_bucket, aligned_data, &mut roots)?;
        Ok(roots)
    }

    fn verify_bucket_slice(
        &self,
        start_bucket: usize,
        slice_bytes: &[u8],
        out_roots: &mut [[u8; 32]],
    ) -> Result<(), SubtreeError> {
        let record_size: usize = self.spec.record_size();
        let cut_depth: usize = usize::from(self.spec.cut_depth);
        let count: usize = out_roots.len();
        let mut flat_leaves: Vec<([u8; 32], [u8; 32])> = Vec::new();
        let mut ranges: [(usize, usize); FOLD_BATCH_BUCKETS] = [(0, 0); FOLD_BATCH_BUCKETS];
        let mut pos: usize = 0;

        while pos < count {
            let max_take: usize = (count - pos).min(FOLD_BATCH_BUCKETS);
            flat_leaves.clear();
            let mut take: usize = 0;
            for (j, range) in ranges.iter_mut().enumerate().take(max_take) {
                let idx: usize = pos + j;
                let rec: &[u8] = &slice_bytes[idx * record_size..(idx + 1) * record_size];
                let slot_count: usize = u16::from_le_bytes([rec[0], rec[1]]) as usize;
                let ov_count: usize = self
                    .overflow_by_bucket
                    .get(&(start_bucket + idx))
                    .map_or(0, Vec::len);
                let est_leaves: usize = slot_count.saturating_add(ov_count);
                if take > 0 && flat_leaves.len().saturating_add(est_leaves) > FOLD_BATCH_MAX_LEAVES
                {
                    break;
                }
                let start: usize = flat_leaves.len();
                self.parse_bucket_leaves(start_bucket + idx, rec, &mut flat_leaves)?;
                *range = (start, flat_leaves.len());
                take += 1;
            }
            let mut slices: [&[([u8; 32], [u8; 32])]; FOLD_BATCH_BUCKETS] =
                [&[]; FOLD_BATCH_BUCKETS];
            for (dst, &(s, e)) in slices[..take].iter_mut().zip(&ranges[..take]) {
                *dst = &flat_leaves[s..e];
            }
            self.hasher.fold_buckets_batch(
                &slices[..take],
                cut_depth,
                &mut out_roots[pos..pos + take],
            );
            pos += take;
        }
        Ok(())
    }

    fn verify_one_bucket(
        &self,
        bucket_idx: usize,
        record: &[u8],
    ) -> Result<[u8; 32], SubtreeError> {
        let mut leaves: Vec<([u8; 32], [u8; 32])> = Vec::new();
        self.parse_bucket_leaves(bucket_idx, record, &mut leaves)?;
        Ok(self
            .hasher
            .fold_bucket_leaves(&leaves, usize::from(self.spec.cut_depth)))
    }

    fn parse_bucket_leaves(
        &self,
        bucket_idx: usize,
        record: &[u8],
        out: &mut Vec<([u8; 32], [u8; 32])>,
    ) -> Result<(), SubtreeError> {
        if bucket_idx >= self.spec.num_buckets() {
            return Err(SubtreeError::BucketOutOfRange {
                bucket_idx,
                num_buckets: self.spec.num_buckets(),
            });
        }
        let expected_len: usize = self.spec.record_size();
        if record.len() != expected_len {
            return Err(SubtreeError::BucketLengthMismatch {
                expected: expected_len,
                actual: record.len(),
            });
        }

        let count: usize = u16::from_le_bytes([record[0], record[1]]) as usize;
        if count > self.spec.bucket_capacity {
            return Err(SubtreeError::MalformedBucket {
                bucket_idx,
                reason: "bucket slot count exceeds bucket_capacity",
            });
        }

        let slot_size: usize = self.spec.slot_size();
        let active_end: usize = BUCKET_HEADER_BYTES + count * slot_size;
        if record[active_end..].iter().any(|&b| b != 0) {
            return Err(SubtreeError::MalformedBucket {
                bucket_idx,
                reason: "non-zero trailing bytes in unused bucket slots",
            });
        }

        let ov_keys: &[[u8; 32]] = self
            .overflow_by_bucket
            .get(&bucket_idx)
            .map_or(&[], Vec::as_slice);
        let total: usize = count + ov_keys.len();
        if total == 0 {
            return Ok(());
        }

        let start: usize = out.len();
        out.reserve(total);

        for slot_idx in 0..count {
            let off: usize = BUCKET_HEADER_BYTES + slot_idx * slot_size;
            let slot: &[u8] = &record[off..off + slot_size];
            let (smt_key, value): ([u8; 32], &[u8]) = match self.spec.key_mode {
                SlotKeyMode::StoredKey => {
                    let mut key = [0u8; 32];
                    key.copy_from_slice(&slot[..32]);
                    (key, &slot[32..])
                }
                SlotKeyMode::DerivedKey => {
                    let key: [u8; 32] =
                        self.hasher
                            .derive_key(slot)
                            .ok_or(SubtreeError::MalformedBucket {
                                bucket_idx,
                                reason: "hasher failed to derive SMT key from slot value",
                            })?;
                    (key, slot)
                }
            };
            if prefix_of(&smt_key, self.spec.cut_depth) != bucket_idx {
                return Err(SubtreeError::MalformedBucket {
                    bucket_idx,
                    reason: "slot SMT key prefix does not match bucket_idx",
                });
            }
            out.push((smt_key, self.hasher.hash_leaf(&smt_key, value)));
        }

        for k in ov_keys {
            if prefix_of(k, self.spec.cut_depth) != bucket_idx {
                return Err(SubtreeError::MalformedBucket {
                    bucket_idx,
                    reason: "overflow SMT key prefix does not match bucket_idx",
                });
            }
            let v: &[u8] = self.overflow.get(k).ok_or(SubtreeError::MalformedBucket {
                bucket_idx,
                reason: "overflow key missing from overflow map",
            })?;
            out.push((*k, self.hasher.hash_leaf(k, v)));
        }

        let bucket_leaves = &mut out[start..];
        bucket_leaves.sort_unstable_by_key(|(k, _)| *k);
        if let Some(dup) = bucket_leaves.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(SubtreeError::DuplicateKey(dup[0].0));
        }

        Ok(())
    }

    /// Completes `HintInit`, folds the verified subtree roots into [`TopCap`],
    /// checks `top_cap.root() == trusted_root` (and `expected_snapshot_digest`
    /// if provided), and returns a ready [`SubtreeClient<MultiLevelClient, H>`].
    pub fn finish(self) -> Result<SubtreeClient<MultiLevelClient, H>, SubtreeError> {
        if !self.pending_bucket.is_empty() || self.buckets_verified != self.spec.num_buckets() {
            return Err(SubtreeError::BucketLengthMismatch {
                expected: self.spec.database_bytes(),
                actual: self.buckets_verified * self.spec.record_size() + self.pending_bucket.len(),
            });
        }
        if let Some(expected_digest) = self.expected_snapshot_digest {
            let computed_digest: [u8; 32] = *self.snapshot_hasher.finalize().as_bytes();
            if computed_digest != expected_digest {
                return Err(SubtreeError::SnapshotDigestMismatch {
                    expected: expected_digest,
                    computed: computed_digest,
                });
            }
        }
        let top_cap: TopCap =
            TopCap::from_subtree_roots(self.spec.cut_depth, &self.subtree_roots, &self.hasher)?;
        if top_cap.root() != self.trusted_root {
            return Err(SubtreeError::RootMismatch {
                expected: self.trusted_root,
                computed: top_cap.root(),
            });
        }
        let backend: MultiLevelClient = self.hint_builder.finish_at_epoch(self.backend_epoch)?;
        SubtreeClient::new(
            self.spec,
            backend,
            self.hasher,
            top_cap,
            self.state_epoch,
            self.overflow,
        )
        .map_err(|e| match e {
            SubtreeClientError::Subtree(se) => se,
            _ => SubtreeError::InvalidParams("failed to construct SubtreeClient"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(seed: u64) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"subtree-unit-key");
        h.update(&seed.to_le_bytes());
        *h.finalize().as_bytes()
    }

    #[test]
    fn top_cap_matches_full_smt_root_keccak256_and_blake3() {
        let keccak = Keccak256Smt::new();
        let b3 = Blake3Smt::new();
        let spec = SubtreeTableSpec::new(6, 8, 16, SlotKeyMode::StoredKey, 0).unwrap();

        let entries: Vec<([u8; 32], Vec<u8>)> = (0..200u64)
            .map(|i| {
                let k = test_key(i);
                let mut v = vec![0u8; 16];
                v[..8].copy_from_slice(&i.to_le_bytes());
                v[8..].copy_from_slice(&(i * 7).to_le_bytes());
                (k, v)
            })
            .collect();

        // Keccak256Smt
        let (table_k, stats_k) =
            SubtreeTable::build(spec.clone(), keccak.clone(), entries.clone()).unwrap();
        assert_eq!(stats_k.num_entries, 200);
        let mut full_leaves_k: Vec<([u8; 32], [u8; 32])> = entries
            .iter()
            .map(|(k, v)| (*k, keccak.hash_leaf(k, v)))
            .collect();
        full_leaves_k.sort_unstable_by_key(|(k, _)| *k);
        let direct_root_k = fold_sorted_subtree(&keccak, &full_leaves_k, 0);
        assert_eq!(table_k.root(), direct_root_k);

        // Blake3Smt
        let (table_b, _) = SubtreeTable::build(spec, b3.clone(), entries.clone()).unwrap();
        let mut full_leaves_b: Vec<([u8; 32], [u8; 32])> = entries
            .iter()
            .map(|(k, v)| (*k, b3.hash_leaf(k, v)))
            .collect();
        full_leaves_b.sort_unstable_by_key(|(k, _)| *k);
        let direct_root_b = fold_sorted_subtree(&b3, &full_leaves_b, 0);
        assert_eq!(table_b.root(), direct_root_b);
    }

    #[test]
    fn derived_key_mode_and_overflow_mutations_preserve_smt_root() {
        let hasher = Keccak256Smt::with_derived_key_prefix(20);
        // Deliberately small capacity = 2 at cut_depth = 3 (8 buckets) to force heavy overflow.
        let spec = SubtreeTableSpec::new(3, 2, 32, SlotKeyMode::DerivedKey, 1).unwrap();

        let make_entry = |id: u64, bal: u64| -> ([u8; 32], Vec<u8>) {
            let mut val = vec![0u8; 32];
            val[..8].copy_from_slice(&id.to_le_bytes());
            val[8..16].copy_from_slice(&0x2D2D_u64.to_le_bytes());
            val[20..28].copy_from_slice(&bal.to_le_bytes());
            let k = hasher.derive_key(&val).unwrap();
            (k, val)
        };

        let mut model: BTreeMap<[u8; 32], Vec<u8>> = BTreeMap::new();
        let initial: Vec<_> = (0..40u64).map(|i| make_entry(i, i * 100)).collect();
        for (k, v) in &initial {
            model.insert(*k, v.clone());
        }

        let (mut table, stats) = SubtreeTable::build(spec, hasher.clone(), initial).unwrap();
        assert!(stats.overflow_entries > 0, "expected overflow with cap=2");

        // Verify root matches full SMT after build.
        let check_root = |tbl: &SubtreeTable<Keccak256Smt>, m: &BTreeMap<[u8; 32], Vec<u8>>| {
            let mut leaves: Vec<([u8; 32], [u8; 32])> = m
                .iter()
                .map(|(k, v)| (*k, hasher.hash_leaf(k, v)))
                .collect();
            leaves.sort_unstable_by_key(|(k, _)| *k);
            assert_eq!(tbl.root(), fold_sorted_subtree(&hasher, &leaves, 0));
            for (k, v) in m {
                assert_eq!(tbl.get(k).as_deref(), Some(v.as_slice()));
            }
        };
        check_root(&table, &model);

        // Apply mixed updates, inserts, and deletes (including promoting from overflow).
        let mut batch = Vec::new();
        for i in 0..10u64 {
            let (k, v) = make_entry(i, 9999 + i);
            model.insert(k, v.clone());
            batch.push(SubtreeMutation::Upsert {
                smt_key: k,
                value: v,
            });
        }
        for i in 10..20u64 {
            let (k, _) = make_entry(i, 0);
            model.remove(&k);
            batch.push(SubtreeMutation::Delete { smt_key: k });
        }
        for i in 40..50u64 {
            let (k, v) = make_entry(i, i * 5);
            model.insert(k, v.clone());
            batch.push(SubtreeMutation::Upsert {
                smt_key: k,
                value: v,
            });
        }

        let upd = table.apply_batch(&batch).unwrap();
        assert_eq!(upd.from_state_epoch, 0);
        assert_eq!(upd.to_state_epoch, 1);
        check_root(&table, &model);
    }

    #[test]
    fn recommended_bucket_capacity_gives_sensible_bounds() {
        let b_100k = recommended_bucket_capacity(100_000, 14, 1e-3).unwrap();
        assert!((20..=30).contains(&b_100k), "got {b_100k}");
        let b_1m = recommended_bucket_capacity(1_000_000, 16, 1e-3).unwrap();
        assert!((35..=48).contains(&b_1m), "got {b_1m}");
    }

    #[test]
    fn fold_bucket_chunk_enforces_leaf_budget_and_isolates_oversized_buckets() {
        use std::sync::{Arc, Mutex};

        #[derive(Clone)]
        struct RecordingHasher {
            inner: Keccak256Smt,
            batches: Arc<Mutex<Vec<(usize, usize)>>>,
        }

        impl SmtHasher for RecordingHasher {
            fn hash_leaf(&self, smt_key: &[u8; 32], value: &[u8]) -> [u8; 32] {
                self.inner.hash_leaf(smt_key, value)
            }
            fn hash_node(&self, depth: usize, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
                self.inner.hash_node(depth, left, right)
            }
            fn empty_node(&self, depth: usize) -> [u8; 32] {
                self.inner.empty_node(depth)
            }
            fn hasher_id(&self) -> [u8; 32] {
                self.inner.hasher_id()
            }
            fn fold_buckets_batch(
                &self,
                buckets: &[&[([u8; 32], [u8; 32])]],
                cut_depth: usize,
                out: &mut [[u8; 32]],
            ) {
                let total_leaves: usize = buckets.iter().map(|b| b.len()).sum();
                self.batches
                    .lock()
                    .unwrap()
                    .push((buckets.len(), total_leaves));
                self.inner.fold_buckets_batch(buckets, cut_depth, out);
            }
        }

        let make_bucket = |bucket_idx: usize, count: usize| -> Vec<([u8; 32], [u8; 32])> {
            (0..count)
                .map(|i| {
                    let mut k = [0u8; 32];
                    k[0] = bucket_idx as u8;
                    k[24..32].copy_from_slice(&(i as u64).to_be_bytes());
                    let mut v = [0u8; 32];
                    v[0..8].copy_from_slice(&(i as u64).to_le_bytes());
                    (k, v)
                })
                .collect()
        };

        // Mix sparse buckets, dense buckets near the budget, and one oversized bucket.
        let mut leaves: Vec<Vec<([u8; 32], [u8; 32])>> = vec![
            make_bucket(0, 100),
            make_bucket(1, 2000),
            make_bucket(2, 2000), // 100 + 2000 + 2000 = 4100 > 4096 -> split before bucket 2
            make_bucket(3, 5000), // oversized -> must fold alone
            make_bucket(4, 0),    // must not be attached to bucket 3
            make_bucket(5, 50),
        ];
        let mut out: Vec<[u8; 32]> = vec![[0u8; 32]; leaves.len()];
        let spy = RecordingHasher {
            inner: Keccak256Smt::new(),
            batches: Arc::new(Mutex::new(Vec::new())),
        };

        fold_bucket_chunk(&spy, 8, &mut out, &mut leaves);

        let batches: Vec<(usize, usize)> = spy.batches.lock().unwrap().clone();
        assert_eq!(
            batches,
            vec![(2, 2100), (1, 2000), (1, 5000), (2, 50)],
            "unexpected batch partitioning: {batches:?}"
        );
    }
}
