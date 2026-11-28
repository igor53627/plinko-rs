//! Sans-I/O Subtree-Cut Verifiable PIR client (`SubtreeClient<B, H>`),
//! cryptographic answer/delta verification, WAL hint retirement, and
//! `PLNKSMTV` checkpoint serialization.
//!
//! Works over any [`IndexPirClient`] (both [`crate::multilevel::MultiLevelClient`]
//! and [`crate::protocol::Client`]) on native targets and `wasm32-unknown-unknown`.

use super::{
    compute_bucket_subtree_root, decode_and_validate_bucket, prefix_of, BucketEntry,
    OverflowKeysByBucket, OverflowOp, SlotKeyMode, SmtHasher, SubtreeEpochUpdate, SubtreeError,
    SubtreeTableSpec, TopCap, MAX_SUBTREE_UPDATE_EXPANDED_BYTES,
};
use crate::checked_io::{u32_at, u64_at, HashingReader, HashingWriter, TrailerError};
use crate::keyword::{CachePolicy, IndexPirClient};
use crate::multilevel::{MultiLevelClient, MultiLevelError};
use crate::protocol::{hashmap_table_bytes, Client as ProtocolClient, ProtocolError};
use rand::Rng;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};

/// Extension of [`IndexPirClient`] exposing the wire-queried record inside a
/// staged [`IndexPirClient::FinishPlan`].
///
/// Implemented for [`MultiLevelClient`] and [`crate::protocol::Client`]. Kept
/// as a subtrait rather than a new required method on [`IndexPirClient`] so
/// external [`IndexPirClient`] implementors remain source-compatible.
pub trait VerifiableIndexPirClient: IndexPirClient {
    /// Returns the reconstructed bytes for the wire-queried index
    /// (`Self::pending_queried_index(&pendings[idx])`) staged inside `plan`.
    ///
    /// Differs from [`IndexPirClient::plan_finish_values`] when a backend
    /// answers a cached requested index locally and issues an internal decoy
    /// query on the wire (as [`crate::protocol::Client`] does); [`SubtreeClient`]
    /// verifies this slice against `TopCap[pending_queried_index]` before
    /// calling [`IndexPirClient::commit_finish_batch`].
    fn plan_finish_queried_value(plan: &Self::FinishPlan, idx: usize) -> &[u8];
}

impl VerifiableIndexPirClient for MultiLevelClient {
    fn plan_finish_queried_value(plan: &Self::FinishPlan, idx: usize) -> &[u8] {
        &plan.values()[idx]
    }
}

impl VerifiableIndexPirClient for ProtocolClient {
    fn plan_finish_queried_value(plan: &Self::FinishPlan, idx: usize) -> &[u8] {
        plan.queried_value(idx)
    }
}

/// Magic bytes prefixing a serialized [`SubtreeClient`] checkpoint.
pub const SUBTREE_CHECKPOINT_MAGIC: [u8; 8] = *b"PLNKSMTV";

/// Binary format version of a serialized [`SubtreeClient`] checkpoint.
pub const SUBTREE_CHECKPOINT_VERSION: u32 = 1;

/// Default maximum decoded byte budget accepted when loading a [`SubtreeClient`]
/// checkpoint (`512 MiB`, matching [`MultiLevelClient::read_hints`]).
pub const MAX_SUBTREE_CHECKPOINT_BYTES: usize = 512 * 1024 * 1024;

static NEXT_SUBTREE_SESSION_ID: AtomicU64 = AtomicU64::new(1);

fn next_subtree_session_id() -> u64 {
    let id: u64 = NEXT_SUBTREE_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_SUBTREE_SESSION_ID.fetch_add(1, Ordering::Relaxed)
    } else {
        id
    }
}

/// Errors returned by [`SubtreeClient`] operations.
#[derive(Debug)]
pub enum SubtreeClientError<E> {
    /// Error from SMT hashing, bucket decoding, or delta validation.
    Subtree(SubtreeError),
    /// Error from the underlying index PIR backend.
    Backend(E),
    /// Underlying backend geometry does not match `SubtreeTableSpec`.
    BackendGeometryMismatch {
        /// Expected `(num_buckets, record_size)`.
        expected: (usize, usize),
        /// Observed `(num_entries, record_size)`.
        actual: (usize, usize),
    },
    /// Answer or update `table_epoch` does not match `SubtreeTableSpec`.
    TableEpochMismatch {
        /// Client's current `table_epoch`.
        expected: u64,
        /// Received `table_epoch`.
        got: u64,
    },
    /// Answer, pending handle, or update `state_epoch` does not match the client.
    StateEpochMismatch {
        /// Client's current `state_epoch`.
        expected: u64,
        /// Received `state_epoch`.
        got: u64,
    },
    /// Update `backend_epoch` does not match the client's current or expected backend epoch.
    BackendEpochMismatch {
        /// Expected PIR backend snapshot epoch.
        expected: u64,
        /// Observed or planned PIR backend snapshot epoch.
        got: u64,
    },
    /// Pending handle belongs to another [`SubtreeClient`] instance or reloaded session.
    SessionMismatch,
    /// Pending handle was already completed, aborted, or cancelled.
    PendingConsumed,
    /// Reconstructed bucket did not hash to the trusted [`TopCap`] subtree root.
    ///
    /// The client has retired the spent hint without promoting the unverified
    /// record and marked itself poisoned. Per `docs/integrity.md`, callers must
    /// not signal this failure to the untrusted PIR server and must re-run
    /// `HintInit` with a fresh master seed out-of-band.
    SubtreeRootMismatch {
        /// Bucket prefix index whose reconstructed contents failed verification.
        bucket_idx: usize,
        /// Trusted subtree root from `TopCap`.
        expected: [u8; 32],
        /// Subtree root computed from the reconstructed bucket + overflow.
        computed: [u8; 32],
    },
    /// Client previously detected a tampered answer/delta and must re-initialize
    /// with a fresh master seed.
    ClientPoisoned,
    /// Cannot checkpoint or apply an epoch update while queries are in flight.
    QueryInFlight,
    /// No free decoy bucket index is available for `CachePolicy::ConstantTraffic`.
    NoDecoyIndexAvailable,
    /// Epoch update failed structural or trusted-root validation.
    InvalidEpochUpdate(&'static str),
    /// Checkpoint serialization or deserialization failed.
    Checkpoint(&'static str),
    /// I/O error during checkpoint serialization or deserialization.
    Io(io::Error),
}

impl<E: fmt::Display> fmt::Display for SubtreeClientError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Subtree(err) => write!(f, "{err}"),
            Self::Backend(err) => write!(f, "PIR backend error: {err}"),
            Self::BackendGeometryMismatch { expected, actual } => write!(
                f,
                "backend geometry mismatch: expected (entries={}, record_size={}), got (entries={}, record_size={})",
                expected.0, expected.1, actual.0, actual.1
            ),
            Self::TableEpochMismatch { expected, got } => {
                write!(f, "table epoch mismatch: expected {expected}, got {got}")
            }
            Self::StateEpochMismatch { expected, got } => {
                write!(f, "state epoch mismatch: expected {expected}, got {got}")
            }
            Self::BackendEpochMismatch { expected, got } => {
                write!(f, "backend epoch mismatch: expected {expected}, got {got}")
            }
            Self::SessionMismatch => {
                write!(f, "pending lookup belongs to another SubtreeClient session")
            }
            Self::PendingConsumed => {
                write!(
                    f,
                    "pending lookup was already completed, aborted, or cancelled"
                )
            }
            Self::SubtreeRootMismatch {
                bucket_idx,
                expected,
                computed,
            } => write!(
                f,
                "subtree root mismatch for bucket {bucket_idx}: expected {:02x?}, computed {:02x?}",
                &expected[..4],
                &computed[..4]
            ),
            Self::ClientPoisoned => write!(
                f,
                "SubtreeClient is poisoned after an integrity failure; re-run HintInit with a fresh seed"
            ),
            Self::QueryInFlight => write!(f, "operation forbidden while queries are in flight"),
            Self::NoDecoyIndexAvailable => {
                write!(f, "no free decoy bucket index available")
            }
            Self::InvalidEpochUpdate(msg) => write!(f, "invalid subtree epoch update: {msg}"),
            Self::Checkpoint(msg) => write!(f, "subtree checkpoint error: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl<E: Error + 'static> Error for SubtreeClientError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Subtree(err) => Some(err),
            Self::Backend(err) => Some(err),
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl<E> From<SubtreeError> for SubtreeClientError<E> {
    fn from(err: SubtreeError) -> Self {
        Self::Subtree(err)
    }
}

impl<E> From<io::Error> for SubtreeClientError<E> {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Wire query for a single verifiable subtree lookup.
///
/// Omits local `session_id` and `query_id` fields so requests can be routed
/// through an OHTTP relay (RFC 9458) without carrying client session identifiers.
#[derive(Debug, Clone)]
pub struct SubtreeLookupQuery<Q> {
    /// Major table geometry epoch.
    pub table_epoch: u64,
    /// Logical state epoch (e.g. block number).
    pub state_epoch: u64,
    /// Underlying single index PIR query targeting `bucket_idx = prefix_D(smt_key)`.
    pub query: Q,
}

/// Wire answer returned by the PIR server for a [`SubtreeLookupQuery`].
#[derive(Debug, Clone)]
pub struct SubtreeLookupAnswer<A> {
    /// Major table geometry epoch answered against.
    pub table_epoch: u64,
    /// Logical state epoch answered against.
    pub state_epoch: u64,
    /// Underlying index PIR answer.
    pub answer: A,
}

/// Result of [`SubtreeClient::prepare_lookup`].
pub enum SubtreeLookupPlan<B: IndexPirClient> {
    /// Answered locally from an already-verified bucket cached at the current
    /// `state_epoch` under [`CachePolicy::LocalHit`] (zero network traffic).
    Local(Option<Vec<u8>>),
    /// Requires 1 index PIR round-trip to the server.
    Query {
        /// Wire query to send to the PIR server (or through an OHTTP relay).
        query: SubtreeLookupQuery<B::Query>,
        /// Client-side handle retained until [`SubtreeClient::finish_lookup`],
        /// [`SubtreeClient::abort_lookup`], or [`SubtreeClient::cancel_unsent_lookup`].
        pending: PendingSubtreeLookup<B>,
    },
}

/// Client-side handle for one in-flight verifiable lookup.
///
/// Borrowed mutably by [`SubtreeClient::finish_lookup`], [`SubtreeClient::abort_lookup`],
/// and [`SubtreeClient::cancel_unsent_lookup`] so retryable epoch or transport
/// errors leave the handle intact instead of burning the hint.
pub struct PendingSubtreeLookup<B: IndexPirClient> {
    session_id: u64,
    table_epoch: u64,
    state_epoch: u64,
    smt_key: [u8; 32],
    bucket_idx: usize,
    /// If `Some`, the lookup already matched a verified cached bucket at `state_epoch`.
    cached_result: Option<Option<Vec<u8>>>,
    /// Underlying index PIR pending query (`None` once consumed).
    backend_pending: Option<B::Pending>,
    /// True when `backend_pending` is a decoy query (`ConstantTraffic` cache hit).
    is_decoy: bool,
}

impl<B: IndexPirClient> PendingSubtreeLookup<B> {
    /// Returns the WAL hint identifier to persist durably **before** sending
    /// the query on the wire (`None` once consumed).
    pub fn hint_id(&self) -> Option<B::HintId> {
        self.backend_pending.as_ref().map(B::pending_hint_id)
    }

    /// Target bucket index (`prefix_D(smt_key)`).
    pub fn bucket_idx(&self) -> usize {
        self.bucket_idx
    }

    /// Logical state epoch at which this lookup was prepared.
    pub fn state_epoch(&self) -> u64 {
        self.state_epoch
    }

    /// Returns `true` if this handle is still active (not yet finished, aborted, or cancelled).
    pub fn is_active(&self) -> bool {
        self.backend_pending.is_some()
    }
}

/// Sans-I/O Subtree-Cut Verifiable Index PIR client.
///
/// Pairs a single [`IndexPirClient`] over the `2^cut_depth` prefix buckets with
/// the public [`TopCap`] and `overflow` map. Every PIR answer (including decoys
/// under [`CachePolicy::ConstantTraffic`] and internal decoys emitted by
/// [`ProtocolClient`]) is verified against `TopCap` before committing hint
/// promotion.
pub struct SubtreeClient<B: IndexPirClient, H: SmtHasher> {
    spec: SubtreeTableSpec,
    backend: B,
    hasher: H,
    top_cap: TopCap,
    state_epoch: u64,
    overflow: BTreeMap<[u8; 32], Vec<u8>>,
    overflow_by_bucket: OverflowKeysByBucket,
    cache_policy: CachePolicy,
    /// Verified decoded buckets cached at the current `state_epoch` (`bucket_idx -> entries`).
    verified_cache: HashMap<usize, BTreeMap<[u8; 32], Vec<u8>>>,
    session_id: u64,
    poisoned: bool,
}

impl<B: IndexPirClient, H: SmtHasher> SubtreeClient<B, H> {
    /// Creates a [`SubtreeClient`] from an already-initialized backend and
    /// verified [`TopCap`].
    pub fn new(
        spec: SubtreeTableSpec,
        backend: B,
        hasher: H,
        top_cap: TopCap,
        state_epoch: u64,
        overflow: BTreeMap<[u8; 32], Vec<u8>>,
    ) -> Result<Self, SubtreeClientError<B::Error>> {
        spec.validate()?;
        if top_cap.cut_depth() != spec.cut_depth {
            return Err(SubtreeError::InvalidParams(
                "TopCap cut_depth does not match SubtreeTableSpec",
            )
            .into());
        }
        let expected_geom: (usize, usize) = (spec.num_buckets(), spec.record_size());
        let actual_geom: (usize, usize) = (backend.num_entries(), backend.record_size());
        if actual_geom != expected_geom {
            return Err(SubtreeClientError::BackendGeometryMismatch {
                expected: expected_geom,
                actual: actual_geom,
            });
        }

        let overflow_by_bucket: OverflowKeysByBucket =
            build_overflow_index(&spec, &hasher, &overflow)?;

        Ok(Self {
            spec,
            backend,
            hasher,
            top_cap,
            state_epoch,
            overflow,
            overflow_by_bucket,
            cache_policy: CachePolicy::Off,
            verified_cache: HashMap::new(),
            session_id: next_subtree_session_id(),
            poisoned: false,
        })
    }

    /// Public table specification.
    #[inline]
    pub fn spec(&self) -> &SubtreeTableSpec {
        &self.spec
    }

    /// Underlying index PIR backend.
    #[inline]
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Public top-`D` Merkle cap.
    #[inline]
    pub fn top_cap(&self) -> &TopCap {
        &self.top_cap
    }

    /// Current full 256-bit SMT root (`top_cap.root()`).
    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.top_cap.root()
    }

    /// Current logical state epoch.
    #[inline]
    pub fn state_epoch(&self) -> u64 {
        self.state_epoch
    }

    /// Underlying index PIR backend epoch.
    #[inline]
    pub fn backend_epoch(&self) -> u64 {
        self.backend.epoch()
    }

    /// Public overflow map (`smt_key -> value`).
    #[inline]
    pub fn overflow(&self) -> &BTreeMap<[u8; 32], Vec<u8>> {
        &self.overflow
    }

    /// Active client caching policy.
    #[inline]
    pub fn cache_policy(&self) -> CachePolicy {
        self.cache_policy
    }

    /// Sets the client caching policy (`Off`, `LocalHit`, or `ConstantTraffic`).
    pub fn set_cache_policy(&mut self, policy: CachePolicy) {
        self.cache_policy = policy;
        if policy == CachePolicy::Off {
            self.verified_cache.clear();
        }
    }

    /// Remaining backup-hint budget minus queries in flight.
    ///
    /// This count does not guarantee that [`Self::prepare_lookup`] can prepare
    /// another query: `prepare_lookup` can still return `NoDecoyIndexAvailable`
    /// (directly or via the backend) when every bucket index is cached or in
    /// flight.
    #[inline]
    pub fn remaining_queries(&self) -> usize {
        self.backend.remaining_queries()
    }

    /// Number of queries currently in flight.
    #[inline]
    pub fn queries_in_flight(&self) -> usize {
        self.backend.queries_in_flight()
    }

    /// Returns `true` if a previous verification failed and this client must be
    /// discarded and re-initialized with a fresh master seed.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Prepares a single verifiable lookup for `smt_key`.
    ///
    /// Overflow entries are never returned unverified: only a bucket already
    /// verified against `TopCap` at the current `state_epoch` can hit the local
    /// cache under [`CachePolicy::LocalHit`] or [`CachePolicy::ConstantTraffic`].
    pub fn prepare_lookup<R: Rng + ?Sized>(
        &mut self,
        smt_key: &[u8; 32],
        rng: &mut R,
    ) -> Result<SubtreeLookupPlan<B>, SubtreeClientError<B::Error>> {
        if self.poisoned {
            return Err(SubtreeClientError::ClientPoisoned);
        }
        let bucket_idx: usize = prefix_of(smt_key, self.spec.cut_depth);

        if self.cache_policy != CachePolicy::Off {
            if let Some(verified_map) = self.verified_cache.get(&bucket_idx) {
                let value: Option<Vec<u8>> = verified_map.get(smt_key).cloned();
                match self.cache_policy {
                    CachePolicy::LocalHit => {
                        return Ok(SubtreeLookupPlan::Local(value));
                    }
                    CachePolicy::ConstantTraffic => {
                        let decoy_idx: usize = self.pick_decoy_bucket(rng)?;
                        let bp: B::Pending = self
                            .backend
                            .prepare_index_query(decoy_idx, rng)
                            .map_err(SubtreeClientError::Backend)?;
                        let query = SubtreeLookupQuery {
                            table_epoch: self.spec.table_epoch,
                            state_epoch: self.state_epoch,
                            query: B::pending_query(&bp).clone(),
                        };
                        return Ok(SubtreeLookupPlan::Query {
                            query,
                            pending: PendingSubtreeLookup {
                                session_id: self.session_id,
                                table_epoch: self.spec.table_epoch,
                                state_epoch: self.state_epoch,
                                smt_key: *smt_key,
                                bucket_idx,
                                cached_result: Some(value),
                                backend_pending: Some(bp),
                                is_decoy: true,
                            },
                        });
                    }
                    CachePolicy::Off => unreachable!(),
                }
            }
        }

        let bp: B::Pending = self
            .backend
            .prepare_index_query(bucket_idx, rng)
            .map_err(SubtreeClientError::Backend)?;
        let query = SubtreeLookupQuery {
            table_epoch: self.spec.table_epoch,
            state_epoch: self.state_epoch,
            query: B::pending_query(&bp).clone(),
        };
        Ok(SubtreeLookupPlan::Query {
            query,
            pending: PendingSubtreeLookup {
                session_id: self.session_id,
                table_epoch: self.spec.table_epoch,
                state_epoch: self.state_epoch,
                smt_key: *smt_key,
                bucket_idx,
                cached_result: None,
                backend_pending: Some(bp),
                is_decoy: false,
            },
        })
    }

    /// Verifies a server answer against [`TopCap`], commits the hint refresh
    /// only if verification succeeds, and returns the verified value (`Some`
    /// for membership, `None` for proven non-membership).
    ///
    /// - Errors before hint promotion (`TableEpochMismatch`, `StateEpochMismatch`,
    ///   `Backend`, `SessionMismatch`) leave `pending` intact so the caller can
    ///   retry transient failures against an up-to-date server or call
    ///   [`Self::abort_lookup`]. If `Backend(err)` reports backup-hint
    ///   exhaustion (such as `MultiLevelError::BackupExhausted` or
    ///   `ProtocolError::NoBackupHintsLeft`), a retry of the same query may
    ///   fail again or succeed on a later random draw; call
    ///   [`Self::abort_lookup`] and re-run `HintInit`.
    /// - Cryptographic verification failures (`SubtreeRootMismatch` or
    ///   `MalformedBucket`) consume and abort `pending` without promoting the
    ///   corrupt answer and mark the client poisoned.
    pub fn finish_lookup<R: Rng + ?Sized>(
        &mut self,
        pending: &mut PendingSubtreeLookup<B>,
        answer: SubtreeLookupAnswer<B::Answer>,
        rng: &mut R,
    ) -> Result<Option<Vec<u8>>, SubtreeClientError<B::Error>>
    where
        B: VerifiableIndexPirClient,
    {
        if pending.session_id != self.session_id {
            return Err(SubtreeClientError::SessionMismatch);
        }
        if !pending.is_active() {
            return Err(SubtreeClientError::PendingConsumed);
        }
        if self.poisoned {
            return Err(SubtreeClientError::ClientPoisoned);
        }
        if pending.table_epoch != self.spec.table_epoch {
            return Err(SubtreeClientError::TableEpochMismatch {
                expected: self.spec.table_epoch,
                got: pending.table_epoch,
            });
        }
        if answer.table_epoch != self.spec.table_epoch {
            return Err(SubtreeClientError::TableEpochMismatch {
                expected: self.spec.table_epoch,
                got: answer.table_epoch,
            });
        }
        if pending.state_epoch != self.state_epoch {
            return Err(SubtreeClientError::StateEpochMismatch {
                expected: self.state_epoch,
                got: pending.state_epoch,
            });
        }
        if answer.state_epoch != self.state_epoch {
            return Err(SubtreeClientError::StateEpochMismatch {
                expected: self.state_epoch,
                got: answer.state_epoch,
            });
        }

        let bp_ref: &B::Pending = pending
            .backend_pending
            .as_ref()
            .expect("checked active above");
        let queried_bucket: usize = B::pending_queried_index(bp_ref);
        let plan: B::FinishPlan = self
            .backend
            .plan_finish_batch(&[bp_ref], &[answer.answer], rng)
            .map_err(|e| SubtreeClientError::Backend(B::sanitize_unverified_error(e)))?;

        // Always verify the wire-queried bucket BEFORE committing hint promotion
        // (covers both normal lookups, ConstantTraffic decoys, and ProtocolClient
        // internal cache decoys).
        let queried_record: &[u8] = B::plan_finish_queried_value(&plan, 0);
        let verified_queried: Result<Vec<BucketEntry>, SubtreeClientError<B::Error>> =
            self.verify_reconstructed_bucket(queried_bucket, queried_record);

        // When a backend answered `pending.bucket_idx` from its own internal cache
        // while issuing an internal decoy for `queried_bucket != pending.bucket_idx`,
        // also verify the requested bucket record from `plan_finish_values` against
        // `TopCap[pending.bucket_idx]`.
        let verified_requested: Result<Option<Vec<BucketEntry>>, SubtreeClientError<B::Error>> =
            match &verified_queried {
                Ok(_) if !pending.is_decoy && queried_bucket != pending.bucket_idx => {
                    let req_record: &[u8] = &B::plan_finish_values(&plan)[0];
                    self.verify_reconstructed_bucket(pending.bucket_idx, req_record)
                        .map(Some)
                }
                Ok(_) => Ok(None),
                Err(_) => Ok(None),
            };

        match (verified_queried, verified_requested) {
            (Ok(queried_entries), Ok(maybe_req_entries)) => {
                // Consume pending handle and commit hint promotion infallibly.
                let _ = pending.backend_pending.take();
                let _ = self.backend.commit_finish_batch(plan);

                let result: Option<Vec<u8>> = if pending.is_decoy {
                    pending
                        .cached_result
                        .clone()
                        .expect("decoy has cached_result")
                } else if let Some(ref req_entries) = maybe_req_entries {
                    self.find_key_in_verified(pending.bucket_idx, req_entries, &pending.smt_key)
                } else {
                    self.find_key_in_verified(queried_bucket, &queried_entries, &pending.smt_key)
                };

                if self.cache_policy != CachePolicy::Off {
                    self.insert_verified_cache(queried_bucket, queried_entries);
                    if let Some(req_entries) = maybe_req_entries {
                        self.insert_verified_cache(pending.bucket_idx, req_entries);
                    }
                }

                Ok(result)
            }
            (Err(err), _) | (_, Err(err)) => {
                // Do NOT commit `plan` (never promote a corrupt record into a backup hint).
                if let Some(bp) = pending.backend_pending.take() {
                    let _ = self.backend.abort_index_query(bp);
                }
                self.poisoned = true;
                self.verified_cache.clear();
                Err(err)
            }
        }
    }

    fn find_key_in_verified(
        &self,
        bucket_idx: usize,
        bucket_entries: &[BucketEntry],
        smt_key: &[u8; 32],
    ) -> Option<Vec<u8>> {
        if let Some((_, v)) = bucket_entries.iter().find(|(k, _)| k == smt_key) {
            return Some(v.clone());
        }
        if let Some(ov_keys) = self.overflow_by_bucket.get(&bucket_idx) {
            if ov_keys.iter().any(|k| k == smt_key) {
                return self.overflow.get(smt_key).cloned();
            }
        }
        None
    }

    fn insert_verified_cache(&mut self, bucket_idx: usize, bucket_entries: Vec<BucketEntry>) {
        let mut combined: BTreeMap<[u8; 32], Vec<u8>> = BTreeMap::new();
        for (k, v) in bucket_entries {
            combined.insert(k, v);
        }
        if let Some(ov_keys) = self.overflow_by_bucket.get(&bucket_idx) {
            for k in ov_keys {
                if let Some(v) = self.overflow.get(k) {
                    combined.insert(*k, v.clone());
                }
            }
        }
        self.verified_cache.insert(bucket_idx, combined);
    }

    fn verify_reconstructed_bucket(
        &self,
        bucket_idx: usize,
        record: &[u8],
    ) -> Result<Vec<BucketEntry>, SubtreeClientError<B::Error>> {
        let entries: Vec<BucketEntry> =
            decode_and_validate_bucket(&self.spec, bucket_idx, record, &self.hasher)?;
        let ov_keys: &[[u8; 32]] = self
            .overflow_by_bucket
            .get(&bucket_idx)
            .map_or(&[], Vec::as_slice);
        let computed: [u8; 32] = compute_bucket_subtree_root(
            &self.spec,
            bucket_idx,
            &entries,
            ov_keys,
            &self.overflow,
            &self.hasher,
        )?;
        let expected: [u8; 32] = self.top_cap.subtree_root(bucket_idx)?;
        if computed != expected {
            return Err(SubtreeClientError::SubtreeRootMismatch {
                bucket_idx,
                expected,
                computed,
            });
        }
        Ok(entries)
    }

    /// Aborts a potentially transmitted lookup, permanently retiring its hint.
    pub fn abort_lookup(
        &mut self,
        pending: &mut PendingSubtreeLookup<B>,
    ) -> Result<(), SubtreeClientError<B::Error>> {
        if pending.session_id != self.session_id {
            return Err(SubtreeClientError::SessionMismatch);
        }
        let bp: B::Pending = pending
            .backend_pending
            .take()
            .ok_or(SubtreeClientError::PendingConsumed)?;
        self.backend
            .abort_index_query(bp)
            .map_err(SubtreeClientError::Backend)?;
        Ok(())
    }

    /// Cancels an unsent lookup without retiring its hint.
    pub fn cancel_unsent_lookup(
        &mut self,
        pending: &mut PendingSubtreeLookup<B>,
    ) -> Result<(), SubtreeClientError<B::Error>> {
        if pending.session_id != self.session_id {
            return Err(SubtreeClientError::SessionMismatch);
        }
        let bp: B::Pending = pending
            .backend_pending
            .take()
            .ok_or(SubtreeClientError::PendingConsumed)?;
        self.backend
            .cancel_unsent_index_query(bp)
            .map_err(SubtreeClientError::Backend)?;
        Ok(())
    }

    /// Retires WAL-logged hint identifiers after restoring from a checkpoint.
    pub fn retire_hints(
        &mut self,
        hints: &[B::HintId],
    ) -> Result<(), SubtreeClientError<B::Error>> {
        self.backend
            .validate_retire_hints(hints)
            .map_err(SubtreeClientError::Backend)?;
        self.backend
            .retire_index_hints(hints)
            .map_err(SubtreeClientError::Backend)?;
        Ok(())
    }

    /// Atomically validates and applies a [`SubtreeEpochUpdate`] against an
    /// externally authenticated `(trusted_state_epoch, trusted_backend_epoch, trusted_root)`
    /// tuple (for example, from a signed header or authenticated snapshot metadata).
    ///
    /// Verifies `update.to_state_epoch == trusted_state_epoch`, verifies that
    /// `update.from_backend_epoch == self.backend.epoch()` and that the planned
    /// post-update backend epoch (`self.backend.epoch() + !bucket_patches.is_empty()`)
    /// equals `trusted_backend_epoch` (preventing empty-vs-nonempty
    /// `bucket_patches` from desynchronizing `backend_epoch` while allowing
    /// pure overflow-only transitions), checks that applying `cap_updates` to
    /// [`TopCap`] produces `trusted_root` (and equals `update.new_root`),
    /// validates all sparse bucket patches and overflow transitions, and stages
    /// `IndexPirClient` deltas **before** mutating any state.
    ///
    /// Note that individual `bucket_patches` come from the untrusted server and
    /// are not directly authenticated by `TopCap` at delta-apply time: omitting
    /// or tampering a single bucket patch within a non-empty batch leaves
    /// unchanged buckets valid and is detected on the first lookup touching an
    /// affected hint (`SubtreeRootMismatch` or `MalformedBucket`, which poisons
    /// the client).
    pub fn apply_epoch_update(
        &mut self,
        update: &SubtreeEpochUpdate,
        trusted_state_epoch: u64,
        trusted_backend_epoch: u64,
        trusted_root: [u8; 32],
        threads: usize,
    ) -> Result<(), SubtreeClientError<B::Error>> {
        if self.poisoned {
            return Err(SubtreeClientError::ClientPoisoned);
        }
        if self.queries_in_flight() > 0 {
            return Err(SubtreeClientError::QueryInFlight);
        }
        if update.table_epoch != self.spec.table_epoch {
            return Err(SubtreeClientError::TableEpochMismatch {
                expected: self.spec.table_epoch,
                got: update.table_epoch,
            });
        }
        if update.from_state_epoch != self.state_epoch {
            return Err(SubtreeClientError::StateEpochMismatch {
                expected: self.state_epoch,
                got: update.from_state_epoch,
            });
        }
        if update.to_state_epoch != trusted_state_epoch {
            return Err(SubtreeClientError::StateEpochMismatch {
                expected: trusted_state_epoch,
                got: update.to_state_epoch,
            });
        }
        if update.to_state_epoch <= update.from_state_epoch {
            return Err(SubtreeClientError::InvalidEpochUpdate(
                "to_state_epoch must be strictly greater than from_state_epoch",
            ));
        }
        let current_backend_epoch: u64 = self.backend.epoch();
        if update.from_backend_epoch != current_backend_epoch {
            return Err(SubtreeClientError::BackendEpochMismatch {
                expected: current_backend_epoch,
                got: update.from_backend_epoch,
            });
        }
        if update.to_backend_epoch != trusted_backend_epoch {
            return Err(SubtreeClientError::BackendEpochMismatch {
                expected: trusted_backend_epoch,
                got: update.to_backend_epoch,
            });
        }
        let planned_backend_epoch: u64 = current_backend_epoch
            .checked_add(u64::from(!update.bucket_patches.is_empty()))
            .ok_or(SubtreeClientError::InvalidEpochUpdate(
                "backend_epoch overflow",
            ))?;
        if planned_backend_epoch != trusted_backend_epoch {
            return Err(SubtreeClientError::BackendEpochMismatch {
                expected: trusted_backend_epoch,
                got: planned_backend_epoch,
            });
        }

        // 1. Validate TopCap updates on a staged clone and check both update.new_root and trusted_root.
        let mut next_cap: TopCap = self.top_cap.clone();
        let computed_root: [u8; 32] = next_cap.apply_updates(&update.cap_updates, &self.hasher)?;
        if computed_root != update.new_root {
            return Err(SubtreeError::RootMismatch {
                expected: update.new_root,
                computed: computed_root,
            }
            .into());
        }
        if computed_root != trusted_root {
            return Err(SubtreeError::RootMismatch {
                expected: trusted_root,
                computed: computed_root,
            }
            .into());
        }

        // 2. Validate sparse bucket deltas and enforce expanded-delta memory budget
        //    BEFORE allocating dense records.
        let record_size: usize = self.spec.record_size();
        let num_buckets: usize = self.spec.num_buckets();
        let expanded_total_bytes: usize =
            update.bucket_patches.len().checked_mul(record_size).ok_or(
                SubtreeClientError::InvalidEpochUpdate(
                    "expanded bucket patches byte count overflow",
                ),
            )?;
        if expanded_total_bytes > MAX_SUBTREE_UPDATE_EXPANDED_BYTES {
            return Err(SubtreeClientError::InvalidEpochUpdate(
                "expanded bucket patches exceed decode budget",
            ));
        }

        // 3. Validate overflow ops on a staged clone and collect touched buckets.
        let mut next_overflow: BTreeMap<[u8; 32], Vec<u8>> = self.overflow.clone();
        let mut overflow_touched_buckets: HashSet<usize> = HashSet::new();
        for op in &update.overflow_ops {
            match op {
                OverflowOp::Upsert { smt_key, value } => {
                    if value.len() != self.spec.value_size {
                        return Err(SubtreeError::ValueLengthMismatch {
                            expected: self.spec.value_size,
                            actual: value.len(),
                        }
                        .into());
                    }
                    if self.spec.key_mode == SlotKeyMode::DerivedKey {
                        let derived: [u8; 32] = self
                            .hasher
                            .derive_key(value)
                            .ok_or(SubtreeError::DerivedKeyMismatch)?;
                        if derived != *smt_key {
                            return Err(SubtreeError::DerivedKeyMismatch.into());
                        }
                    }
                    overflow_touched_buckets.insert(prefix_of(smt_key, self.spec.cut_depth));
                    next_overflow.insert(*smt_key, value.clone());
                }
                OverflowOp::Remove { smt_key } => {
                    overflow_touched_buckets.insert(prefix_of(smt_key, self.spec.cut_depth));
                    next_overflow.remove(smt_key);
                }
            }
        }
        let next_overflow_by_bucket: OverflowKeysByBucket =
            build_overflow_index(&self.spec, &self.hasher, &next_overflow)?;

        // 4. Expand sparse bucket deltas, reject duplicate bucket indices, and
        //    verify every TopCap-modified bucket is backed by either a bucket
        //    patch or an overflow op (so a bucket-changing transition cannot
        //    omit bucket_patches and desynchronize backend_epoch).
        let mut seen_patch_buckets: HashSet<usize> =
            HashSet::with_capacity(update.bucket_patches.len());
        let mut expanded_deltas: Vec<(usize, Vec<u8>)> =
            Vec::with_capacity(update.bucket_patches.len());
        for patch in &update.bucket_patches {
            if patch.bucket_idx >= num_buckets {
                return Err(SubtreeError::BucketOutOfRange {
                    bucket_idx: patch.bucket_idx,
                    num_buckets,
                }
                .into());
            }
            if !seen_patch_buckets.insert(patch.bucket_idx) {
                return Err(SubtreeClientError::InvalidEpochUpdate(
                    "duplicate bucket_idx in bucket_patches",
                ));
            }
            expanded_deltas.push((patch.bucket_idx, patch.expand(record_size)?));
        }
        for &(b, new_hash) in &update.cap_updates {
            if self.top_cap.subtree_root(b)? != new_hash
                && !seen_patch_buckets.contains(&b)
                && !overflow_touched_buckets.contains(&b)
            {
                return Err(SubtreeClientError::InvalidEpochUpdate(
                    "cap_updates modified a bucket without a matching bucket_patch or overflow_op",
                ));
            }
        }

        let mut touched_buckets: HashSet<usize> =
            HashSet::with_capacity(update.cap_updates.len() + seen_patch_buckets.len());
        for &(b, _) in &update.cap_updates {
            touched_buckets.insert(b);
        }
        for &b in &seen_patch_buckets {
            touched_buckets.insert(b);
        }
        for &b in &overflow_touched_buckets {
            touched_buckets.insert(b);
        }

        let delta_plan: B::DeltaPlan = self
            .backend
            .prepare_index_deltas_owned(expanded_deltas)
            .map_err(SubtreeClientError::Backend)?;

        // 5. Commit all staged state infallibly.
        self.backend.commit_index_deltas(delta_plan, threads);
        self.top_cap = next_cap;
        self.overflow = next_overflow;
        self.overflow_by_bucket = next_overflow_by_bucket;
        for b in touched_buckets {
            self.verified_cache.remove(&b);
        }
        self.state_epoch = update.to_state_epoch;
        Ok(())
    }

    /// Selects a uniformly random bucket index not cached or in flight on `self.backend`.
    ///
    /// Uses fast rejection sampling followed by exact reservoir sampling over
    /// all eligible indices (matching `KeywordClient::pick_decoy_index`).
    fn pick_decoy_bucket<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
    ) -> Result<usize, SubtreeClientError<B::Error>> {
        let m: usize = self.spec.num_buckets();
        for _ in 0..64 {
            let cand: usize = rng.gen_range(0..m);
            if !self.backend.is_index_cached(cand) && !self.backend.is_index_in_flight(cand) {
                return Ok(cand);
            }
        }
        let mut chosen: Option<usize> = None;
        let mut seen: usize = 0;
        for cand in 0..m {
            if !self.backend.is_index_cached(cand) && !self.backend.is_index_in_flight(cand) {
                seen += 1;
                if rng.gen_range(0..seen) == 0 {
                    chosen = Some(cand);
                }
            }
        }
        chosen.ok_or(SubtreeClientError::NoDecoyIndexAvailable)
    }
}

fn build_overflow_index<H: SmtHasher>(
    spec: &SubtreeTableSpec,
    hasher: &H,
    overflow: &BTreeMap<[u8; 32], Vec<u8>>,
) -> Result<OverflowKeysByBucket, SubtreeError> {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for (k, v) in overflow {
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
        *counts.entry(b).or_insert(0) += 1;
    }
    // Pre-size each bucket Vec to its exact count (no 4x RawVec over-allocation).
    let mut by_bucket: OverflowKeysByBucket = HashMap::with_capacity(counts.len());
    for (b, cnt) in counts {
        by_bucket.insert(b, Vec::with_capacity(cnt));
    }
    for k in overflow.keys() {
        let b: usize = prefix_of(k, spec.cut_depth);
        by_bucket.get_mut(&b).expect("pre-allocated").push(*k);
    }
    Ok(by_bucket)
}

// --- PLNKSMTV Checkpoint Serialization ---

fn write_checkpoint_body<W: Write, H: SmtHasher, B: IndexPirClient>(
    client: &SubtreeClient<B, H>,
    writer: W,
    backend_bytes: &[u8],
) -> Result<(), SubtreeClientError<B::Error>> {
    if client.poisoned {
        return Err(SubtreeClientError::ClientPoisoned);
    }
    if client.queries_in_flight() > 0 {
        return Err(SubtreeClientError::QueryInFlight);
    }
    let mut hw = HashingWriter::new(writer);

    // Header: magic (8) + version (4) + cut_depth (1) + key_mode (1) + cache_policy (1) + reserved (1)
    //       + bucket_capacity (4) + value_size (4) + table_epoch (8) + state_epoch (8)
    //       + overflow_count (4) + backend_len (8) + hasher_id (32) = 84 bytes
    let mut header = [0u8; 84];
    header[0..8].copy_from_slice(&SUBTREE_CHECKPOINT_MAGIC);
    header[8..12].copy_from_slice(&SUBTREE_CHECKPOINT_VERSION.to_le_bytes());
    header[12] = client.spec.cut_depth;
    header[13] = client.spec.key_mode.to_byte();
    header[14] = match client.cache_policy {
        CachePolicy::Off => 0,
        CachePolicy::LocalHit => 1,
        CachePolicy::ConstantTraffic => 2,
    };
    header[15] = 0;
    let bucket_cap_u32: u32 = u32::try_from(client.spec.bucket_capacity)
        .map_err(|_| SubtreeClientError::Checkpoint("bucket_capacity exceeds u32"))?;
    let value_size_u32: u32 = u32::try_from(client.spec.value_size)
        .map_err(|_| SubtreeClientError::Checkpoint("value_size exceeds u32"))?;
    let ov_count_u32: u32 = u32::try_from(client.overflow.len())
        .map_err(|_| SubtreeClientError::Checkpoint("overflow count exceeds u32"))?;
    let backend_len_u64: u64 = u64::try_from(backend_bytes.len())
        .map_err(|_| SubtreeClientError::Checkpoint("backend bytes length exceeds u64"))?;
    header[16..20].copy_from_slice(&bucket_cap_u32.to_le_bytes());
    header[20..24].copy_from_slice(&value_size_u32.to_le_bytes());
    header[24..32].copy_from_slice(&client.spec.table_epoch.to_le_bytes());
    header[32..40].copy_from_slice(&client.state_epoch.to_le_bytes());
    header[40..44].copy_from_slice(&ov_count_u32.to_le_bytes());
    header[44..52].copy_from_slice(&backend_len_u64.to_le_bytes());
    header[52..84].copy_from_slice(&client.hasher.hasher_id());
    hw.write_hashed(&header)?;

    for root in client.top_cap.subtree_roots() {
        hw.write_hashed(root)?;
    }

    for (k, v) in &client.overflow {
        hw.write_hashed(k)?;
        hw.write_hashed(v)?;
    }

    hw.write_hashed(backend_bytes)?;
    hw.finish()?;
    Ok(())
}

struct DecodedCheckpoint<H: SmtHasher> {
    spec: SubtreeTableSpec,
    top_cap: TopCap,
    state_epoch: u64,
    cache_policy: CachePolicy,
    overflow: BTreeMap<[u8; 32], Vec<u8>>,
    backend_bytes: Vec<u8>,
    hasher: H,
    /// Exact peak bytes already charged against `max_bytes` (including live `backend_bytes`).
    charged_bytes: usize,
}

fn read_checkpoint_body<R: Read, H: SmtHasher, E>(
    reader: R,
    hasher: H,
    max_bytes: usize,
) -> Result<DecodedCheckpoint<H>, SubtreeClientError<E>> {
    let mut hr = HashingReader::new(reader);
    let mut header = [0u8; 84];
    hr.read_hashed(&mut header)?;
    if header[0..8] != SUBTREE_CHECKPOINT_MAGIC {
        return Err(SubtreeClientError::Checkpoint("invalid checkpoint magic"));
    }
    let version: u32 = u32_at(&header, 8);
    if version != SUBTREE_CHECKPOINT_VERSION {
        return Err(SubtreeClientError::Checkpoint(
            "unsupported checkpoint version",
        ));
    }
    let expected_hasher_id: [u8; 32] = hasher.hasher_id();
    if header[52..84] != expected_hasher_id {
        return Err(SubtreeClientError::Checkpoint(
            "checkpoint hasher mismatch: supplied SmtHasher does not match checkpoint",
        ));
    }
    let cut_depth: u8 = header[12];
    let key_mode: SlotKeyMode = SlotKeyMode::from_byte(header[13])
        .ok_or(SubtreeClientError::Checkpoint("invalid slot key mode"))?;
    let cache_policy: CachePolicy = match header[14] {
        0 => CachePolicy::Off,
        1 => CachePolicy::LocalHit,
        2 => CachePolicy::ConstantTraffic,
        _ => return Err(SubtreeClientError::Checkpoint("invalid cache policy")),
    };
    if header[15] != 0 {
        return Err(SubtreeClientError::Checkpoint(
            "non-zero reserved header byte",
        ));
    }
    let bucket_capacity: usize = u32_at(&header, 16) as usize;
    let value_size: usize = u32_at(&header, 20) as usize;
    let table_epoch: u64 = u64_at(&header, 24);
    let state_epoch: u64 = u64_at(&header, 32);
    let overflow_count: usize = u32_at(&header, 40) as usize;
    let backend_len: usize = usize::try_from(u64_at(&header, 44))
        .map_err(|_| SubtreeClientError::Checkpoint("backend length exceeds usize"))?;

    let spec: SubtreeTableSpec = SubtreeTableSpec::new(
        cut_depth,
        bucket_capacity,
        value_size,
        key_mode,
        table_epoch,
    )?;

    // Account for peak decoded memory BEFORE allocating:
    // - `subtree_roots` (32 * M) + `TopCap::nodes` (64 * M) coexist during TopCap::from_subtree_roots (96 * M peak)
    // - `overflow` BTreeMap entries + values + `overflow_by_bucket` HashMap table + key Vecs
    // - `backend_bytes` raw buffer (stays live while backend decodes)
    let num_buckets: usize = spec.num_buckets();
    let peak_top_cap_mem: usize = num_buckets
        .checked_mul(96)
        .ok_or(SubtreeClientError::Checkpoint("TopCap memory overflow"))?;
    let ov_entry_mem: usize = std::mem::size_of::<[u8; 32]>()
        .checked_add(std::mem::size_of::<Vec<u8>>())
        .and_then(|s| s.checked_add(value_size))
        // BTreeMap node metadata (~64B/entry) + exact 32B key in overflow_by_bucket Vec
        .and_then(|s| s.checked_add(96))
        .ok_or(SubtreeClientError::Checkpoint(
            "overflow entry size overflow",
        ))?;
    let ov_buckets_bound: usize = overflow_count.min(num_buckets);
    let ov_table_mem: usize = if ov_buckets_bound > 0 {
        let map_bytes: usize = hashmap_table_bytes::<usize, Vec<[u8; 32]>>(ov_buckets_bound)
            .ok_or(SubtreeClientError::Checkpoint(
                "overflow map table overflow",
            ))?;
        // Transient `counts: HashMap<usize, usize>` inside `build_overflow_index`.
        let counts_bytes: usize = hashmap_table_bytes::<usize, usize>(ov_buckets_bound).ok_or(
            SubtreeClientError::Checkpoint("overflow map table overflow"),
        )?;
        map_bytes
            .checked_add(counts_bytes)
            .ok_or(SubtreeClientError::Checkpoint(
                "overflow map table overflow",
            ))?
    } else {
        0
    };
    let ov_mem: usize = overflow_count
        .checked_mul(ov_entry_mem)
        .and_then(|s| s.checked_add(ov_table_mem))
        .ok_or(SubtreeClientError::Checkpoint("overflow memory overflow"))?;
    let peak_before_backend: usize = peak_top_cap_mem
        .checked_add(ov_mem)
        .and_then(|s| s.checked_add(backend_len))
        .ok_or(SubtreeClientError::Checkpoint("checkpoint budget overflow"))?;
    if peak_before_backend > max_bytes {
        return Err(SubtreeClientError::Checkpoint(
            "checkpoint exceeds max_bytes decode budget",
        ));
    }

    let mut subtree_roots: Vec<[u8; 32]> = vec![[0u8; 32]; num_buckets];
    for root in &mut subtree_roots {
        hr.read_hashed(root)?;
    }

    let mut overflow: BTreeMap<[u8; 32], Vec<u8>> = BTreeMap::new();
    for _ in 0..overflow_count {
        let mut k = [0u8; 32];
        hr.read_hashed(&mut k)?;
        let mut v = vec![0u8; value_size];
        hr.read_hashed(&mut v)?;
        if overflow.insert(k, v).is_some() {
            return Err(SubtreeClientError::Checkpoint(
                "duplicate overflow key in checkpoint",
            ));
        }
    }

    let mut backend_bytes: Vec<u8> = vec![0u8; backend_len];
    hr.read_hashed(&mut backend_bytes)?;

    match hr.finish() {
        Ok(()) => {}
        Err(TrailerError::Io(e)) => return Err(SubtreeClientError::Io(e)),
        Err(TrailerError::ChecksumMismatch) => {
            return Err(SubtreeClientError::Checkpoint(
                "checkpoint checksum mismatch",
            ))
        }
        Err(TrailerError::TrailingData) => {
            return Err(SubtreeClientError::Checkpoint(
                "trailing bytes after checkpoint checksum",
            ))
        }
    }

    let top_cap: TopCap = TopCap::from_subtree_roots(cut_depth, &subtree_roots, &hasher)?;
    drop(subtree_roots);

    // Retained memory held live during backend decode (TopCap::nodes 64*M + overflow + backend_bytes).
    let retained_top_cap: usize = num_buckets * 64;
    let charged_bytes: usize = retained_top_cap
        .saturating_add(ov_mem)
        .saturating_add(backend_len);

    Ok(DecodedCheckpoint {
        spec,
        top_cap,
        state_epoch,
        cache_policy,
        overflow,
        backend_bytes,
        hasher,
        charged_bytes,
    })
}

impl<H: SmtHasher> SubtreeClient<MultiLevelClient, H> {
    /// Serializes this client checkpoint (`PLNKSMTV`) to `writer`.
    pub fn write_checkpoint<W: Write>(
        &self,
        writer: W,
    ) -> Result<(), SubtreeClientError<MultiLevelError>> {
        let backend_bytes: Vec<u8> = self
            .backend
            .to_bytes()
            .map_err(SubtreeClientError::Backend)?;
        write_checkpoint_body(self, writer, &backend_bytes)
    }

    /// Serializes this client checkpoint (`PLNKSMTV`) into a byte vector.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SubtreeClientError<MultiLevelError>> {
        let mut buf: Vec<u8> = Vec::new();
        self.write_checkpoint(&mut buf)?;
        Ok(buf)
    }

    /// Restores a checkpoint using the default [`MAX_SUBTREE_CHECKPOINT_BYTES`] budget.
    pub fn read_checkpoint<R: Read>(
        reader: R,
        seed: &[u8; 32],
        hasher: H,
    ) -> Result<Self, SubtreeClientError<MultiLevelError>> {
        Self::read_checkpoint_with_limit(reader, seed, hasher, MAX_SUBTREE_CHECKPOINT_BYTES)
    }

    /// Restores a checkpoint enforcing a `max_bytes` peak decoded memory budget.
    pub fn read_checkpoint_with_limit<R: Read>(
        reader: R,
        seed: &[u8; 32],
        hasher: H,
        max_bytes: usize,
    ) -> Result<Self, SubtreeClientError<MultiLevelError>> {
        let dec = read_checkpoint_body(reader, hasher, max_bytes)?;
        let remaining: usize = max_bytes.saturating_sub(dec.charged_bytes);
        let (backend, _retained): (MultiLevelClient, usize) =
            MultiLevelClient::from_bytes_with_limit_accounted(&dec.backend_bytes, seed, remaining)
                .map_err(SubtreeClientError::Backend)?;
        let mut client = Self::new(
            dec.spec,
            backend,
            dec.hasher,
            dec.top_cap,
            dec.state_epoch,
            dec.overflow,
        )?;
        client.set_cache_policy(dec.cache_policy);
        Ok(client)
    }

    /// Restores a checkpoint from an in-memory byte slice.
    pub fn from_bytes(
        bytes: &[u8],
        seed: &[u8; 32],
        hasher: H,
    ) -> Result<Self, SubtreeClientError<MultiLevelError>> {
        Self::read_checkpoint(bytes, seed, hasher)
    }

    /// Restores a checkpoint from an in-memory byte slice with a custom memory budget.
    pub fn from_bytes_with_limit(
        bytes: &[u8],
        seed: &[u8; 32],
        hasher: H,
        max_bytes: usize,
    ) -> Result<Self, SubtreeClientError<MultiLevelError>> {
        Self::read_checkpoint_with_limit(bytes, seed, hasher, max_bytes)
    }
}

impl<H: SmtHasher> SubtreeClient<ProtocolClient, H> {
    /// Serializes this 1-level Plinko client checkpoint (`PLNKSMTV`) to `writer`.
    pub fn write_checkpoint<W: Write>(
        &self,
        writer: W,
    ) -> Result<(), SubtreeClientError<ProtocolError>> {
        let mut backend_bytes: Vec<u8> = Vec::new();
        self.backend.write_state(&mut backend_bytes).map_err(|_| {
            SubtreeClientError::Checkpoint("failed to serialize protocol client state")
        })?;
        write_checkpoint_body(self, writer, &backend_bytes)
    }

    /// Serializes this 1-level Plinko client checkpoint (`PLNKSMTV`) into bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, SubtreeClientError<ProtocolError>> {
        let mut buf: Vec<u8> = Vec::new();
        self.write_checkpoint(&mut buf)?;
        Ok(buf)
    }

    /// Restores a 1-level Plinko checkpoint using [`MAX_SUBTREE_CHECKPOINT_BYTES`].
    pub fn read_checkpoint<R: Read>(
        reader: R,
        master_seed: [u8; 32],
        query_rng_seed: [u8; 32],
        hasher: H,
    ) -> Result<Self, SubtreeClientError<ProtocolError>> {
        Self::read_checkpoint_with_limit(
            reader,
            master_seed,
            query_rng_seed,
            hasher,
            MAX_SUBTREE_CHECKPOINT_BYTES,
        )
    }

    /// Restores a 1-level Plinko checkpoint enforcing `max_bytes`.
    pub fn read_checkpoint_with_limit<R: Read>(
        reader: R,
        master_seed: [u8; 32],
        query_rng_seed: [u8; 32],
        hasher: H,
        max_bytes: usize,
    ) -> Result<Self, SubtreeClientError<ProtocolError>> {
        let dec = read_checkpoint_body(reader, hasher, max_bytes)?;
        let remaining: usize = max_bytes.saturating_sub(dec.charged_bytes);
        let (backend, in_flight, _): (ProtocolClient, _, usize) =
            ProtocolClient::read_state_with_limit(
                master_seed,
                query_rng_seed,
                dec.backend_bytes.as_slice(),
                remaining,
            )
            .map_err(|_| {
                SubtreeClientError::Checkpoint("failed to restore protocol client state")
            })?;
        if !in_flight.is_empty() {
            return Err(SubtreeClientError::Checkpoint(
                "protocol checkpoint must not contain in-flight queries",
            ));
        }
        let mut client = Self::new(
            dec.spec,
            backend,
            dec.hasher,
            dec.top_cap,
            dec.state_epoch,
            dec.overflow,
        )?;
        client.set_cache_policy(dec.cache_policy);
        Ok(client)
    }

    /// Restores a 1-level Plinko checkpoint from an in-memory byte slice.
    pub fn from_bytes(
        bytes: &[u8],
        master_seed: [u8; 32],
        query_rng_seed: [u8; 32],
        hasher: H,
    ) -> Result<Self, SubtreeClientError<ProtocolError>> {
        Self::read_checkpoint(bytes, master_seed, query_rng_seed, hasher)
    }

    /// Restores a 1-level Plinko checkpoint from an in-memory byte slice with a custom budget.
    pub fn from_bytes_with_limit(
        bytes: &[u8],
        master_seed: [u8; 32],
        query_rng_seed: [u8; 32],
        hasher: H,
        max_bytes: usize,
    ) -> Result<Self, SubtreeClientError<ProtocolError>> {
        Self::read_checkpoint_with_limit(bytes, master_seed, query_rng_seed, hasher, max_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multilevel::{BackendVariant, MultiLevelAnswer, MultiLevelParams, MultiLevelServer};
    use crate::subtree::{
        Blake3CompactSmt, Blake3Smt, Keccak256Smt, SubtreeMutation, SubtreeTable,
        VerifiedSubtreeHintBuilder,
    };
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn synth_account(id: u64, bal: u64, nonce: u64) -> ([u8; 32], Vec<u8>) {
        // 48-byte DerivedKey record: [20 B address | 8 B balance | 8 B nonce | 12 B quota]
        let mut val = vec![0u8; 48];
        let addr_hash = Keccak256Smt::hash_bytes(&id.to_le_bytes());
        val[..20].copy_from_slice(&addr_hash[..20]);
        val[20..28].copy_from_slice(&bal.to_le_bytes());
        val[28..36].copy_from_slice(&nonce.to_le_bytes());
        let key = Keccak256Smt::hash_bytes(&val[..20]);
        (key, val)
    }

    #[test]
    fn streaming_verified_hint_init_and_online_lookups_with_overflow_and_deltas() {
        let hasher = Keccak256Smt::with_derived_key_prefix(20);
        // D = 8 (256 buckets), cap = 3 -> forces overflow across 600 keys.
        let spec = SubtreeTableSpec::new(8, 3, 48, SlotKeyMode::DerivedKey, 7).unwrap();
        let initial: Vec<_> = (0..600u64).map(|i| synth_account(i, i * 10, i)).collect();
        let (mut table, stats) =
            SubtreeTable::build(spec.clone(), hasher.clone(), initial.clone()).unwrap();
        assert!(stats.overflow_entries > 0);

        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            64,
            BackendVariant::FlatB,
        )
        .unwrap();
        let seed = [0x42u8; 32];

        // Stream database.bin in awkward unaligned chunks into VerifiedSubtreeHintBuilder.
        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params.clone(),
            &seed,
            1,
            hasher.clone(),
            table.root(),
            Some(table.snapshot_digest()),
            table.state_epoch(),
            table.backend_epoch(),
            table.overflow().clone(),
        )
        .unwrap();
        for chunk in table.database().chunks(137) {
            builder.push_bytes(chunk).unwrap();
        }
        let mut client = builder.finish().unwrap();
        assert_eq!(client.root(), table.root());

        let mut rng = ChaCha20Rng::seed_from_u64(1);
        let mut server_backend_epoch: u64 = 0;

        // Verify membership (both in-bucket and overflow keys) AND non-membership.
        for i in [0u64, 5, 17, 199, 599, 10_000, 10_001] {
            let (k, _) = synth_account(i, 0, 0);
            let SubtreeLookupPlan::Query { query, mut pending } =
                client.prepare_lookup(&k, &mut rng).unwrap()
            else {
                panic!("expected query under CachePolicy::Off");
            };
            let ans = MultiLevelServer::answer(
                table.database(),
                &params,
                &query.query,
                server_backend_epoch,
            )
            .unwrap();
            // Retryable epoch mismatch must NOT consume pending or burn the hint.
            assert!(matches!(
                client.finish_lookup(
                    &mut pending,
                    SubtreeLookupAnswer {
                        table_epoch: spec.table_epoch,
                        state_epoch: table.state_epoch() + 99,
                        answer: ans.clone(),
                    },
                    &mut rng,
                ),
                Err(SubtreeClientError::StateEpochMismatch {
                    expected: 0,
                    got: 99
                })
            ));
            assert!(pending.is_active());

            let got = client
                .finish_lookup(
                    &mut pending,
                    SubtreeLookupAnswer {
                        table_epoch: spec.table_epoch,
                        state_epoch: table.state_epoch(),
                        answer: ans,
                    },
                    &mut rng,
                )
                .unwrap();
            assert!(!pending.is_active());
            assert_eq!(got, table.get(&k), "mismatch for id={i}");
        }

        // Apply live mutations (updates, deletes, inserts) and verify post-delta lookups.
        let mut batch = Vec::new();
        for i in 0..15u64 {
            let (k, v) = synth_account(i, 999_000 + i, 50 + i);
            batch.push(SubtreeMutation::Upsert {
                smt_key: k,
                value: v,
            });
        }
        for i in 15..25u64 {
            let (k, _) = synth_account(i, 0, 0);
            batch.push(SubtreeMutation::Delete { smt_key: k });
        }
        for i in 600..620u64 {
            let (k, v) = synth_account(i, i * 100, 1);
            batch.push(SubtreeMutation::Upsert {
                smt_key: k,
                value: v,
            });
        }

        let update = table.apply_batch(&batch).unwrap();
        if !update.bucket_patches.is_empty() {
            server_backend_epoch += 1;
        }

        // Reject wrong trusted_root atomically before mutating client.
        let mut bad_root = table.root();
        bad_root[0] ^= 0xFF;
        assert!(matches!(
            client.apply_epoch_update(
                &update,
                table.state_epoch(),
                table.backend_epoch(),
                bad_root,
                1,
            ),
            Err(SubtreeClientError::Subtree(
                SubtreeError::RootMismatch { .. }
            ))
        ));
        assert_eq!(client.state_epoch(), 0);

        // Reject forged to_state_epoch != trusted_state_epoch atomically.
        assert!(matches!(
            client.apply_epoch_update(
                &update,
                table.state_epoch() + 1,
                table.backend_epoch(),
                table.root(),
                1,
            ),
            Err(SubtreeClientError::StateEpochMismatch {
                expected: 2,
                got: 1,
            })
        ));
        assert_eq!(client.state_epoch(), 0);

        // Apply with true trusted_state_epoch, trusted_backend_epoch, and trusted_root.
        client
            .apply_epoch_update(
                &update,
                table.state_epoch(),
                table.backend_epoch(),
                table.root(),
                1,
            )
            .unwrap();
        assert_eq!(client.state_epoch(), 1);
        assert_eq!(client.backend().epoch(), table.backend_epoch());
        assert_eq!(client.root(), table.root());

        for i in [0u64, 14, 15, 24, 600, 619, 9999] {
            let (k, _) = synth_account(i, 0, 0);
            let SubtreeLookupPlan::Query { query, mut pending } =
                client.prepare_lookup(&k, &mut rng).unwrap()
            else {
                panic!("expected query");
            };
            let ans = MultiLevelServer::answer(
                table.database(),
                &params,
                &query.query,
                server_backend_epoch,
            )
            .unwrap();
            let got = client
                .finish_lookup(
                    &mut pending,
                    SubtreeLookupAnswer {
                        table_epoch: spec.table_epoch,
                        state_epoch: table.state_epoch(),
                        answer: ans,
                    },
                    &mut rng,
                )
                .unwrap();
            assert_eq!(got, table.get(&k), "post-delta mismatch for id={i}");
        }
    }

    #[test]
    fn tampered_answer_is_detected_and_poisons_client_without_promoting_hint() {
        let hasher = Blake3Smt::new();
        let spec = SubtreeTableSpec::new(8, 4, 24, SlotKeyMode::StoredKey, 0).unwrap();
        let initial: Vec<_> = (0..100u64)
            .map(|i| {
                let k = Blake3Smt::hash_bytes(&i.to_le_bytes());
                let mut v = vec![0u8; 24];
                v[..8].copy_from_slice(&i.to_le_bytes());
                (k, v)
            })
            .collect();
        let (table, _) =
            SubtreeTable::build(spec.clone(), hasher.clone(), initial.clone()).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();

        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params.clone(),
            &[0x11u8; 32],
            1,
            hasher.clone(),
            table.root(),
            Some(table.snapshot_digest()),
            0,
            0,
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(table.database()).unwrap();
        let mut client = builder.finish().unwrap();

        let mut rng = ChaCha20Rng::seed_from_u64(99);
        let target_key = initial[0].0;
        let SubtreeLookupPlan::Query { query, mut pending } =
            client.prepare_lookup(&target_key, &mut rng).unwrap()
        else {
            panic!("expected query");
        };
        let mut ans: MultiLevelAnswer =
            MultiLevelServer::answer(table.database(), &params, &query.query, 0).unwrap();

        // Flip 1 bit in BOTH parities so whichever parity the client selects is corrupted.
        ans.parity_0[2] ^= 0x01;
        ans.parity_1[2] ^= 0x01;

        let err = client
            .finish_lookup(
                &mut pending,
                SubtreeLookupAnswer {
                    table_epoch: 0,
                    state_epoch: 0,
                    answer: ans,
                },
                &mut rng,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                SubtreeClientError::SubtreeRootMismatch { .. }
                    | SubtreeClientError::Subtree(SubtreeError::MalformedBucket { .. })
            ),
            "unexpected error: {err}"
        );
        assert!(client.is_poisoned());
        assert_eq!(client.queries_in_flight(), 0);
        assert!(!pending.is_active());

        // Subsequent queries must be refused until client re-runs HintInit.
        assert!(matches!(
            client.prepare_lookup(&target_key, &mut rng),
            Err(SubtreeClientError::ClientPoisoned)
        ));
    }

    #[test]
    fn tampered_snapshot_during_streaming_hint_init_is_rejected() {
        let hasher = Blake3Smt::new();
        let spec = SubtreeTableSpec::new(8, 4, 16, SlotKeyMode::StoredKey, 0).unwrap();
        let initial: Vec<_> = (0..50u64)
            .map(|i| (Blake3Smt::hash_bytes(&i.to_le_bytes()), vec![i as u8; 16]))
            .collect();
        let (table, _) = SubtreeTable::build(spec.clone(), hasher.clone(), initial).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            16,
            BackendVariant::FlatB,
        )
        .unwrap();

        let mut bad_db = table.database().to_vec();
        let mut flipped = false;
        for b in 0..spec.num_buckets() {
            let off = b * spec.record_size();
            let cnt = u16::from_le_bytes([bad_db[off], bad_db[off + 1]]);
            if cnt > 0 {
                bad_db[off + 2 + 32] ^= 0x01;
                flipped = true;
                break;
            }
        }
        assert!(flipped);

        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec,
            params,
            &[0x22u8; 32],
            1,
            hasher,
            table.root(),
            None,
            0,
            0,
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(&bad_db).unwrap();
        assert!(matches!(
            builder.finish(),
            Err(SubtreeError::RootMismatch { .. })
        ));
    }

    #[test]
    fn checkpoint_roundtrip_budget_and_wal_hint_retirement() {
        let hasher = Blake3Smt::new();
        let spec = SubtreeTableSpec::new(8, 4, 16, SlotKeyMode::StoredKey, 2).unwrap();
        let initial: Vec<_> = (0..120u64)
            .map(|i| {
                (
                    Blake3Smt::hash_bytes(&i.to_le_bytes()),
                    vec![(i % 251) as u8; 16],
                )
            })
            .collect();
        let (table, _) =
            SubtreeTable::build(spec.clone(), hasher.clone(), initial.clone()).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();

        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params.clone(),
            &[0x33u8; 32],
            1,
            hasher.clone(),
            table.root(),
            Some(table.snapshot_digest()),
            0,
            0,
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(table.database()).unwrap();
        let mut client = builder.finish().unwrap();
        client.set_cache_policy(CachePolicy::ConstantTraffic);

        let bytes = client.to_bytes().unwrap();

        // Tight budget (less than TopCap + backend blob + decoded hints) must fail.
        assert!(SubtreeClient::<MultiLevelClient, _>::from_bytes_with_limit(
            &bytes,
            &[0x33u8; 32],
            hasher.clone(),
            bytes.len(),
        )
        .is_err());

        // Simulate sending a query and crashing after WAL-logging hint_id.
        let mut rng = ChaCha20Rng::seed_from_u64(7);
        let SubtreeLookupPlan::Query { pending, .. } =
            client.prepare_lookup(&initial[0].0, &mut rng).unwrap()
        else {
            panic!("expected query");
        };
        let wal_hint = pending.hint_id().unwrap();

        // Restore from checkpoint and retire the WAL hint before issuing new queries.
        let mut restored =
            SubtreeClient::<MultiLevelClient, _>::from_bytes(&bytes, &[0x33u8; 32], hasher)
                .unwrap();
        assert_eq!(restored.root(), table.root());
        assert_eq!(restored.cache_policy(), CachePolicy::ConstantTraffic);
        restored.retire_hints(&[wal_hint]).unwrap();

        let SubtreeLookupPlan::Query {
            query: next_q,
            pending: mut next_pending,
        } = restored.prepare_lookup(&initial[0].0, &mut rng).unwrap()
        else {
            panic!("expected query");
        };
        assert_ne!(next_pending.hint_id().unwrap(), wal_hint);
        let ans = MultiLevelServer::answer(table.database(), &params, &next_q.query, 0).unwrap();
        let got = restored
            .finish_lookup(
                &mut next_pending,
                SubtreeLookupAnswer {
                    table_epoch: 2,
                    state_epoch: 0,
                    answer: ans,
                },
                &mut rng,
            )
            .unwrap();
        assert_eq!(got.as_deref(), Some(initial[0].1.as_slice()));
    }

    #[test]
    fn compact_blake3_tampered_delta_and_cache_policies_work_end_to_end() {
        let hasher = Blake3CompactSmt::with_derived_key_prefix(20);
        let spec = SubtreeTableSpec::new(8, 4, 32, SlotKeyMode::DerivedKey, 0).unwrap();
        let make = |id: u64, v_tag: u8| -> ([u8; 32], Vec<u8>) {
            let mut val = vec![v_tag; 32];
            let h = Blake3Smt::hash_bytes(&id.to_le_bytes());
            val[..20].copy_from_slice(&h[..20]);
            let key = hasher.derive_key(&val).unwrap();
            (key, val)
        };

        let initial: Vec<_> = (0..150u64).map(|i| make(i, 1)).collect();
        let (mut table, _) =
            SubtreeTable::build_with_threads(spec.clone(), hasher.clone(), initial.clone(), 4)
                .unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            64,
            BackendVariant::FlatB,
        )
        .unwrap();

        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params.clone(),
            &[0x77u8; 32],
            4,
            hasher.clone(),
            table.root(),
            Some(table.snapshot_digest()),
            0,
            0,
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(table.database()).unwrap();
        let mut client = builder.finish().unwrap();
        client.set_cache_policy(CachePolicy::LocalHit);

        let mut rng = ChaCha20Rng::seed_from_u64(55);
        let k0 = initial[0].0;

        // First lookup populates verified bucket cache.
        let SubtreeLookupPlan::Query {
            query: lq1,
            pending: mut p1,
        } = client.prepare_lookup(&k0, &mut rng).unwrap()
        else {
            panic!("expected query");
        };
        let a1 = MultiLevelServer::answer(table.database(), &params, &lq1.query, 0).unwrap();
        let v1 = client
            .finish_lookup(
                &mut p1,
                SubtreeLookupAnswer {
                    table_epoch: 0,
                    state_epoch: 0,
                    answer: a1,
                },
                &mut rng,
            )
            .unwrap();
        assert_eq!(v1.as_deref(), Some(initial[0].1.as_slice()));

        // Second lookup hits verified local cache without spending a query.
        let rem_before = client.remaining_queries();
        match client.prepare_lookup(&k0, &mut rng).unwrap() {
            SubtreeLookupPlan::Local(v2) => {
                assert_eq!(v2.as_deref(), Some(initial[0].1.as_slice()))
            }
            SubtreeLookupPlan::Query { .. } => panic!("expected LocalHit"),
        }
        assert_eq!(client.remaining_queries(), rem_before);

        // Under ConstantTraffic, a cached hit emits a decoy query whose answer is ALSO verified.
        client.set_cache_policy(CachePolicy::ConstantTraffic);
        let SubtreeLookupPlan::Query {
            query: lq_d,
            pending: mut p_decoy,
        } = client.prepare_lookup(&k0, &mut rng).unwrap()
        else {
            panic!("expected decoy query");
        };
        let a_d = MultiLevelServer::answer(table.database(), &params, &lq_d.query, 0).unwrap();
        let v_d = client
            .finish_lookup(
                &mut p_decoy,
                SubtreeLookupAnswer {
                    table_epoch: 0,
                    state_epoch: 0,
                    answer: a_d,
                },
                &mut rng,
            )
            .unwrap();
        assert_eq!(v_d.as_deref(), Some(initial[0].1.as_slice()));

        // Apply a delta with a VALID TopCap root, but 1 bit tampered in bucket_patches:
        // subsequent lookup MUST detect the corrupted bucket and poison the client!
        let (k0_new, v0_new) = make(0, 99);
        assert_eq!(k0_new, k0);
        let mut bad_update = table
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k0,
                value: v0_new,
            }])
            .unwrap();
        bad_update.bucket_patches[0].runs[0].1[0] ^= 0x80;

        client
            .apply_epoch_update(
                &bad_update,
                table.state_epoch(),
                table.backend_epoch(),
                table.root(),
                1,
            )
            .unwrap();
        // Cache for touched bucket must have been invalidated.
        let SubtreeLookupPlan::Query {
            query: lq_after,
            pending: mut p_after,
        } = client.prepare_lookup(&k0, &mut rng).unwrap()
        else {
            panic!("expected cache invalidation");
        };
        let a_after =
            MultiLevelServer::answer(table.database(), &params, &lq_after.query, 1).unwrap();
        let err = client
            .finish_lookup(
                &mut p_after,
                SubtreeLookupAnswer {
                    table_epoch: 0,
                    state_epoch: 1,
                    answer: a_after,
                },
                &mut rng,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                SubtreeClientError::SubtreeRootMismatch { .. }
                    | SubtreeClientError::Subtree(SubtreeError::MalformedBucket { .. })
            ),
            "expected tamper detection on bad delta, got {err}"
        );
        assert!(client.is_poisoned());
    }

    #[test]
    fn verified_hint_init_rejects_permuted_slots_via_snapshot_digest() {
        let hasher = Blake3CompactSmt::new();
        let spec = SubtreeTableSpec::new(8, 8, 24, SlotKeyMode::StoredKey, 0).unwrap();
        let initial: Vec<_> = (0..600u64)
            .map(|i| {
                (
                    Blake3Smt::hash_bytes(&i.to_le_bytes()),
                    vec![(i % 251) as u8; 24],
                )
            })
            .collect();
        let (table, _) = SubtreeTable::build(spec.clone(), hasher.clone(), initial).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();

        // Permute two occupied slots inside one bucket: the logical SMT root is
        // unchanged, but the serving byte layout differs from the server's DB.
        let mut permuted_db = table.database().to_vec();
        let rec_size = spec.record_size();
        let slot_size = spec.slot_size();
        let mut swapped = false;
        for b in 0..spec.num_buckets() {
            let off = b * rec_size;
            let count = u16::from_le_bytes([permuted_db[off], permuted_db[off + 1]]) as usize;
            if count >= 2 {
                let s0 = off + crate::subtree::BUCKET_HEADER_BYTES;
                let s1 = s0 + slot_size;
                let tmp0 = permuted_db[s0..s0 + slot_size].to_vec();
                let tmp1 = permuted_db[s1..s1 + slot_size].to_vec();
                permuted_db[s0..s0 + slot_size].copy_from_slice(&tmp1);
                permuted_db[s1..s1 + slot_size].copy_from_slice(&tmp0);
                swapped = true;
                break;
            }
        }
        assert!(swapped, "expected a bucket with >= 2 entries");

        // Without snapshot_digest, logical root still matches (showing why digest matters).
        let mut b_no_digest = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params.clone(),
            &[0x44u8; 32],
            1,
            hasher.clone(),
            table.root(),
            None,
            table.state_epoch(),
            table.backend_epoch(),
            table.overflow().clone(),
        )
        .unwrap();
        b_no_digest.push_bytes(&permuted_db).unwrap();
        assert_eq!(b_no_digest.finish().unwrap().root(), table.root());

        // With expected_snapshot_digest, the permuted stream is rejected.
        let mut b_with_digest = VerifiedSubtreeHintBuilder::new(
            spec,
            params,
            &[0x44u8; 32],
            1,
            hasher,
            table.root(),
            Some(table.snapshot_digest()),
            table.state_epoch(),
            table.backend_epoch(),
            table.overflow().clone(),
        )
        .unwrap();
        b_with_digest.push_bytes(&permuted_db).unwrap();
        assert!(matches!(
            b_with_digest.finish(),
            Err(SubtreeError::SnapshotDigestMismatch { .. })
        ));
    }

    #[test]
    fn fresh_client_at_nonzero_backend_epoch_agrees_with_delta_updated_server() {
        let hasher = Blake3CompactSmt::new();
        let spec = SubtreeTableSpec::new(8, 8, 24, SlotKeyMode::StoredKey, 0).unwrap();
        let initial: Vec<_> = (0..200u64)
            .map(|i| {
                (
                    Blake3Smt::hash_bytes(&i.to_le_bytes()),
                    vec![(i % 251) as u8; 24],
                )
            })
            .collect();
        let (mut table, _) =
            SubtreeTable::build(spec.clone(), hasher.clone(), initial.clone()).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();

        // Advance the live server through two bucket-mutating epochs.
        for step in 1u8..=2 {
            let k = initial[step as usize].0;
            let _ = table
                .apply_batch(&[SubtreeMutation::Upsert {
                    smt_key: k,
                    value: vec![0xA0 + step; 24],
                }])
                .unwrap();
        }
        assert_eq!(table.state_epoch(), 2);
        assert_eq!(table.backend_epoch(), 2);

        // Fresh client joins directly at (state_epoch=2, backend_epoch=2).
        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params.clone(),
            &[0x55u8; 32],
            1,
            hasher,
            table.root(),
            Some(table.snapshot_digest()),
            table.state_epoch(),
            table.backend_epoch(),
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(table.database()).unwrap();
        let mut client = builder.finish().unwrap();
        assert_eq!(client.state_epoch(), 2);
        assert_eq!(client.backend().epoch(), 2);

        let mut rng = ChaCha20Rng::seed_from_u64(777);
        let k = initial[2].0;
        let SubtreeLookupPlan::Query { query, mut pending } =
            client.prepare_lookup(&k, &mut rng).unwrap()
        else {
            panic!("expected query");
        };
        let ans = MultiLevelServer::answer(
            table.database(),
            &params,
            &query.query,
            table.backend_epoch(),
        )
        .unwrap();
        let got = client
            .finish_lookup(
                &mut pending,
                SubtreeLookupAnswer {
                    table_epoch: spec.table_epoch,
                    state_epoch: table.state_epoch(),
                    answer: ans,
                },
                &mut rng,
            )
            .unwrap();
        assert_eq!(got, Some(vec![0xA2; 24]));
    }

    #[test]
    fn omitted_bucket_patch_rejected_and_backup_exhausted_strips_unverified_bytes() {
        let hasher = Blake3CompactSmt::new();
        let spec = SubtreeTableSpec::new(8, 8, 24, SlotKeyMode::StoredKey, 0).unwrap();
        let initial: Vec<_> = (0..100u64)
            .map(|i| {
                (
                    Blake3Smt::hash_bytes(&i.to_le_bytes()),
                    vec![(i % 251) as u8; 24],
                )
            })
            .collect();
        let (mut table, _) =
            SubtreeTable::build(spec.clone(), hasher.clone(), initial.clone()).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();

        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params,
            &[0x66u8; 32],
            1,
            hasher,
            table.root(),
            Some(table.snapshot_digest()),
            table.state_epoch(),
            table.backend_epoch(),
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(table.database()).unwrap();
        let mut client = builder.finish().unwrap();

        let update = table
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: initial[0].0,
                value: vec![0xEE; 24],
            }])
            .unwrap();
        assert!(!update.bucket_patches.is_empty());

        // Stripping bucket_patches while keeping valid cap_updates + trusted_root must be rejected.
        let mut stripped = update.clone();
        stripped.bucket_patches.clear();
        assert!(matches!(
            client.apply_epoch_update(
                &stripped,
                table.state_epoch(),
                table.backend_epoch(),
                table.root(),
                1,
            ),
            Err(SubtreeClientError::BackendEpochMismatch {
                expected: 1,
                got: 0,
            })
        ));
        assert_eq!(client.state_epoch(), 0);
        assert_eq!(client.backend().epoch(), 0);

        // Unverified recovered bytes on MultiLevelError::BackupExhausted must be stripped.
        let raw_err = MultiLevelError::BackupExhausted {
            level: 0,
            recovered: Some(vec![0xDE, 0xAD, 0xBE, 0xEF]),
        };
        let sanitized = <MultiLevelClient as IndexPirClient>::sanitize_unverified_error(raw_err);
        assert!(matches!(
            sanitized,
            MultiLevelError::BackupExhausted {
                level: 0,
                recovered: None
            }
        ));
    }

    #[test]
    fn mixed_resident_and_overflow_update_rejects_stripped_patch_while_pure_overflow_succeeds() {
        let hasher = Blake3CompactSmt::new();
        // Small capacity B=1 so forcing two keys into bucket 0 puts one resident and one in overflow.
        let spec = SubtreeTableSpec::new(8, 1, 16, SlotKeyMode::StoredKey, 0).unwrap();
        let mut k_resident = [0u8; 32];
        k_resident[31] = 1;
        let mut k_overflow = [0u8; 32];
        k_overflow[31] = 2;
        assert_eq!(prefix_of(&k_resident, 8), 0);
        assert_eq!(prefix_of(&k_overflow, 8), 0);

        let (mut table, stats) = SubtreeTable::build(
            spec.clone(),
            hasher.clone(),
            vec![(k_resident, vec![0x11; 16]), (k_overflow, vec![0x22; 16])],
        )
        .unwrap();
        assert_eq!(stats.overflow_entries, 1);
        assert!(table.overflow().contains_key(&k_overflow));

        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();
        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec.clone(),
            params.clone(),
            &[0x88u8; 32],
            1,
            hasher.clone(),
            table.root(),
            Some(table.snapshot_digest()),
            table.state_epoch(),
            table.backend_epoch(),
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(table.database()).unwrap();
        let mut client = builder.finish().unwrap();

        // 1. Pure overflow-only update: backend_epoch does NOT advance, empty bucket_patches succeeds.
        let ov_only = table
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k_overflow,
                value: vec![0x23; 16],
            }])
            .unwrap();
        assert!(ov_only.bucket_patches.is_empty());
        assert_eq!(table.state_epoch(), 1);
        assert_eq!(table.backend_epoch(), 0);
        client
            .apply_epoch_update(
                &ov_only,
                table.state_epoch(),
                table.backend_epoch(),
                table.root(),
                1,
            )
            .unwrap();
        assert_eq!(client.state_epoch(), 1);
        assert_eq!(client.backend().epoch(), 0);

        // 2. Mixed update touching BOTH resident and overflow entries in bucket 0:
        //    backend_epoch advances to 1; stripping bucket_patches MUST be rejected!
        let mixed = table
            .apply_batch(&[
                SubtreeMutation::Upsert {
                    smt_key: k_resident,
                    value: vec![0x12; 16],
                },
                SubtreeMutation::Upsert {
                    smt_key: k_overflow,
                    value: vec![0x24; 16],
                },
            ])
            .unwrap();
        assert_eq!(mixed.bucket_patches.len(), 1);
        assert_eq!(table.state_epoch(), 2);
        assert_eq!(table.backend_epoch(), 1);

        let mut stripped_mixed = mixed.clone();
        stripped_mixed.bucket_patches.clear();
        assert!(matches!(
            client.apply_epoch_update(
                &stripped_mixed,
                table.state_epoch(),
                table.backend_epoch(),
                table.root(),
                1,
            ),
            Err(SubtreeClientError::BackendEpochMismatch {
                expected: 1,
                got: 0,
            })
        ));
        assert_eq!(client.state_epoch(), 1);
        assert_eq!(client.backend().epoch(), 0);

        // Unmodified mixed update applies cleanly and serves both updated keys.
        client
            .apply_epoch_update(
                &mixed,
                table.state_epoch(),
                table.backend_epoch(),
                table.root(),
                1,
            )
            .unwrap();
        assert_eq!(client.state_epoch(), 2);
        assert_eq!(client.backend().epoch(), 1);

        let mut rng = ChaCha20Rng::seed_from_u64(4242);
        for (k, expected) in [(k_resident, vec![0x12; 16]), (k_overflow, vec![0x24; 16])] {
            let SubtreeLookupPlan::Query { query, mut pending } =
                client.prepare_lookup(&k, &mut rng).unwrap()
            else {
                panic!("expected query");
            };
            let ans = MultiLevelServer::answer(
                table.database(),
                &params,
                &query.query,
                table.backend_epoch(),
            )
            .unwrap();
            let got = client
                .finish_lookup(
                    &mut pending,
                    SubtreeLookupAnswer {
                        table_epoch: spec.table_epoch,
                        state_epoch: table.state_epoch(),
                        answer: ans,
                    },
                    &mut rng,
                )
                .unwrap();
            assert_eq!(got, Some(expected));
        }
    }

    #[test]
    fn checkpoint_rejects_mismatched_hasher_type_and_options() {
        let hasher = Keccak256Smt::with_derived_key_prefix(20);
        let spec = SubtreeTableSpec::new(8, 4, 24, SlotKeyMode::DerivedKey, 0).unwrap();
        let initial: Vec<_> = (0..32u64)
            .map(|i| {
                let mut val = vec![0u8; 24];
                val[..8].copy_from_slice(&i.to_le_bytes());
                let k = hasher.derive_key(&val).unwrap();
                (k, val)
            })
            .collect();
        let (table, _) = SubtreeTable::build(spec.clone(), hasher.clone(), initial).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();
        let mut builder = VerifiedSubtreeHintBuilder::new(
            spec,
            params,
            &[0x99u8; 32],
            1,
            hasher.clone(),
            table.root(),
            Some(table.snapshot_digest()),
            table.state_epoch(),
            table.backend_epoch(),
            table.overflow().clone(),
        )
        .unwrap();
        builder.push_bytes(table.database()).unwrap();
        let client = builder.finish().unwrap();
        let bytes = client.to_bytes().unwrap();

        // Different hasher type (Blake3Smt) must be rejected before rebuilding TopCap.
        assert!(matches!(
            SubtreeClient::<MultiLevelClient, Blake3Smt>::from_bytes(
                &bytes,
                &[0x99u8; 32],
                Blake3Smt::with_derived_key_prefix(20),
            ),
            Err(SubtreeClientError::Checkpoint(_))
        ));

        // Same hasher type with different derived-key prefix length must be rejected.
        assert!(matches!(
            SubtreeClient::<MultiLevelClient, Keccak256Smt>::from_bytes(
                &bytes,
                &[0x99u8; 32],
                Keccak256Smt::with_derived_key_prefix(16),
            ),
            Err(SubtreeClientError::Checkpoint(_))
        ));

        // Matching hasher + options succeeds and preserves root.
        let restored = SubtreeClient::<MultiLevelClient, Keccak256Smt>::from_bytes(
            &bytes,
            &[0x99u8; 32],
            hasher,
        )
        .unwrap();
        assert_eq!(restored.root(), table.root());
    }
}
