//! Thread-safe table storage, copy-on-write paged snapshots, delta retention,
//! and zero-copy recent-epoch query answering for `plinko-rpc`.

use plinko::multilevel::{MultiLevelAnswer, MultiLevelParams, MultiLevelQuery, MultiLevelServer};
use plinko::subtree::wire::{
    encode_delta_stream, validate_table_name, SubtreeSnapshotHeader, TableManifestEntry, WireError,
    MAX_WIRE_DELTA_STREAM_BYTES, MAX_WIRE_DELTA_STREAM_FRAMES, MAX_WIRE_SNAPSHOT_HEADER_BYTES,
};
use plinko::subtree::{
    OverflowOp, SmtHasher, SubtreeEpochUpdate, SubtreeError, SubtreeLookupAnswer,
    SubtreeLookupQuery, SubtreeMutation, SubtreeTable,
};
use std::collections::{BTreeSet, VecDeque};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, RwLock};

/// Fixed page size (`256 KiB`) used for copy-on-write snapshot storage and
/// streaming HTTP responses. Sparse updates copy only touched pages.
pub const SNAPSHOT_PAGE_SIZE: usize = 256 * 1024;

/// Retention policy for one table served by `plinko-rpc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetentionConfig {
    /// Maximum number of per-epoch [`SubtreeEpochUpdate`] frames retained for
    /// `GET /pir/v1/tables/{name}/{table_epoch}/deltas/{from}..{to}`.
    pub max_delta_epochs: usize,
    /// Maximum number of epoch transitions behind head still served by
    /// `POST /pir/v1/tables/{name}/query` via XOR undo of retained deltas.
    /// Effective window is `min(max_query_window_epochs, max_delta_epochs)`.
    pub max_query_window_epochs: usize,
    /// Maximum number of historical immutable snapshots retained alongside the
    /// current snapshot so concurrent bootstrap downloads crossing a block
    /// boundary still succeed. Unchanged pages are shared via `Arc<[u8]>`.
    pub max_retained_snapshots: usize,
}

impl Default for RetentionConfig {
    fn default() -> Self {
        Self {
            max_delta_epochs: 256,
            max_query_window_epochs: 8,
            max_retained_snapshots: 2,
        }
    }
}

/// Errors returned while creating or mutating a [`TableHandle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// Invalid table name or wire-encoding validation failure.
    Wire(WireError),
    /// Underlying `plinko::subtree` error.
    Subtree(SubtreeError),
    /// `MultiLevelParams` did not match `SubtreeTableSpec`.
    GeometryMismatch(&'static str),
    /// `rebuild` attempted to reuse or decrease `table_epoch`, which would
    /// break CDN immutability for `/snapshots/{state_epoch}` and `/deltas/{from}..{to}`.
    TableEpochNotAdvanced {
        /// Previous `table_epoch`.
        previous: u64,
        /// Supplied `table_epoch`.
        got: u64,
    },
    /// Attempted to register a duplicate table name in `PlinkoRpcServer`.
    DuplicateTable(String),
    /// Attempted to register more than `MAX_MANIFEST_TABLES` distinct tables in `PlinkoRpcServer`.
    TooManyTables {
        /// Maximum number of distinct tables permitted in one manifest.
        max_tables: usize,
    },
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(err) => write!(f, "wire error: {err}"),
            Self::Subtree(err) => write!(f, "subtree error: {err}"),
            Self::GeometryMismatch(msg) => write!(f, "geometry mismatch: {msg}"),
            Self::TableEpochNotAdvanced { previous, got } => write!(
                f,
                "rebuild must strictly advance table_epoch (previous {previous}, got {got})"
            ),
            Self::DuplicateTable(name) => write!(f, "table '{name}' is already registered"),
            Self::TooManyTables { max_tables } => write!(
                f,
                "cannot register more than {max_tables} distinct tables in one manifest"
            ),
        }
    }
}

impl Error for StoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Wire(err) => Some(err),
            Self::Subtree(err) => Some(err),
            _ => None,
        }
    }
}

impl From<WireError> for StoreError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<SubtreeError> for StoreError {
    fn from(err: SubtreeError) -> Self {
        Self::Subtree(err)
    }
}

/// Immutable, self-describing snapshot payload served at
/// `GET /pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}`.
///
/// The wire response is `header` (`PSS1`) followed immediately by `pages`
/// concatenated in order (`database.bin`). Unchanged `256 KiB` pages are shared
/// across epochs and concurrent downloads via reference counting.
#[derive(Debug, Clone)]
pub struct SnapshotPayload {
    /// Encoded [`SubtreeSnapshotHeader`] (`PSS1`).
    pub header: Arc<[u8]>,
    /// Ordered `256 KiB` copy-on-write pages composing `database.bin`.
    pub pages: Arc<[Arc<[u8]>]>,
    /// Total byte length of `database.bin`.
    pub database_len: usize,
    /// BLAKE3 digest of `database.bin`.
    pub snapshot_digest: [u8; 32],
}

/// Errors returned when serving `GET /pir/v1/tables/{name}/{table_epoch}/deltas/{from}..{to}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaLookupError {
    /// Requested `table_epoch` was retired by a table rebuild (`410 Gone`).
    TableEpochRetired {
        /// Current active `table_epoch`.
        current_table_epoch: u64,
        /// Current active `state_epoch`.
        current_state_epoch: u64,
    },
    /// Requested `table_epoch` has not been published (`404 Not Found`).
    TableEpochNotFound,
    /// `from > to`.
    InvalidRange,
    /// `to` exceeds the server's latest committed `state_epoch`.
    NotYetAvailable {
        /// Latest committed `state_epoch`.
        latest_state_epoch: u64,
    },
    /// `from` fell out of the server's delta retention window (`410 Gone`).
    Evicted {
        /// Earliest `from_state_epoch` still retained.
        oldest_delta_from_epoch: u64,
    },
    /// `from` or `to` did not align with a committed epoch boundary in the window.
    BoundaryNotFound,
    /// Requested range exceeds `MAX_WIRE_DELTA_STREAM_FRAMES`.
    TooManyFrames,
    /// Encoded `PSD1` response would exceed the configured byte budget
    /// (at most `MAX_WIRE_DELTA_STREAM_BYTES`); callers should request smaller
    /// ranges at committed epoch boundaries.
    ResponseTooLarge {
        /// Enforced maximum encoded `PSD1` byte length.
        max_bytes: usize,
    },
    /// Wire encoding failure.
    Wire(WireError),
}

/// Errors returned when answering `POST /pir/v1/tables/{name}/query`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryWindowError {
    /// Query targeted a different `table_epoch` (`410 Gone`).
    TableEpochMismatch {
        /// Current active `table_epoch`.
        current_table_epoch: u64,
        /// Current active `state_epoch`.
        current_state_epoch: u64,
    },
    /// Query targeted a `state_epoch` newer than the server's head (`409 Conflict`).
    AheadOfServer {
        /// Current active `state_epoch`.
        current_state_epoch: u64,
    },
    /// Query targeted a `state_epoch` older than the recent-epoch query window (`410 Gone`).
    WindowExpired {
        /// Current active `table_epoch`.
        current_table_epoch: u64,
        /// Current active `state_epoch`.
        current_state_epoch: u64,
    },
    /// Query geometry or indices were invalid (`400 Bad Request`).
    InvalidQuery(String),
}

/// Object-safe table interface served by [`crate::PlinkoRpcServer`].
pub trait ServedTable: Send + Sync {
    /// Table route name (`[a-zA-Z0-9_-]{1,64}`).
    fn name(&self) -> &str;
    /// Current manifest entry for this table (omits SMT root by design).
    fn manifest_entry(&self) -> TableManifestEntry;
    /// Looks up an immutable snapshot for `(table_epoch, state_epoch)`.
    fn snapshot(&self, table_epoch: u64, state_epoch: u64) -> Option<SnapshotPayload>;
    /// Encodes an ordered contiguous `PSD1` delta stream covering `from_epoch..to_epoch`.
    fn deltas_wire(
        &self,
        table_epoch: u64,
        from_epoch: u64,
        to_epoch: u64,
    ) -> Result<Vec<u8>, DeltaLookupError>;
    /// Answers one PIR query for the current epoch or any epoch inside the
    /// configured recent-epoch query window.
    fn answer_query(
        &self,
        query: &SubtreeLookupQuery<MultiLevelQuery>,
    ) -> Result<SubtreeLookupAnswer<MultiLevelAnswer>, QueryWindowError>;
}

#[derive(Clone)]
struct RetainedSnapshot {
    table_epoch: u64,
    state_epoch: u64,
    payload: SnapshotPayload,
}

#[derive(Clone)]
struct RetainedDelta {
    update: SubtreeEpochUpdate,
    encoded_len: usize,
}

struct ManagedTable<H: SmtHasher> {
    table: SubtreeTable<H>,
    params: MultiLevelParams,
    retention: RetentionConfig,
    max_snapshot_header_bytes: usize,
    max_delta_stream_bytes: usize,
    current_snapshot: SnapshotPayload,
    retained_snapshots: VecDeque<RetainedSnapshot>,
    deltas: VecDeque<RetainedDelta>,
}

impl<H: SmtHasher> ManagedTable<H> {
    fn oldest_delta_from_epoch(&self) -> u64 {
        self.deltas
            .front()
            .map_or(self.table.state_epoch(), |d| d.update.from_state_epoch)
    }

    fn effective_query_window(&self) -> usize {
        self.retention
            .max_query_window_epochs
            .min(self.retention.max_delta_epochs)
    }

    fn build_full_snapshot_payload(
        table: &SubtreeTable<H>,
        params: &MultiLevelParams,
        max_header_bytes: usize,
    ) -> Result<SnapshotPayload, StoreError> {
        let db: &[u8] = table.database();
        let pages: Vec<Arc<[u8]>> = db
            .chunks(SNAPSHOT_PAGE_SIZE)
            .map(Arc::<[u8]>::from)
            .collect();
        Self::finish_snapshot_payload(table, params, Arc::from(pages), db.len(), max_header_bytes)
    }

    fn build_cow_snapshot_payload(
        table: &SubtreeTable<H>,
        params: &MultiLevelParams,
        prev_pages: &[Arc<[u8]>],
        update: &SubtreeEpochUpdate,
        max_header_bytes: usize,
    ) -> Result<SnapshotPayload, StoreError> {
        let db: &[u8] = table.database();
        let record_size: usize = table.spec().record_size();
        let mut pages: Vec<Arc<[u8]>> = prev_pages.to_vec();

        if !update.bucket_patches.is_empty() {
            let mut touched_pages: BTreeSet<usize> = BTreeSet::new();
            for patch in &update.bucket_patches {
                let rec_start: usize = patch.bucket_idx * record_size;
                let rec_end: usize = rec_start + record_size;
                let first_page: usize = rec_start / SNAPSHOT_PAGE_SIZE;
                let last_page: usize = (rec_end - 1) / SNAPSHOT_PAGE_SIZE;
                for p in first_page..=last_page {
                    touched_pages.insert(p);
                }
            }
            for page_idx in touched_pages {
                let start: usize = page_idx * SNAPSHOT_PAGE_SIZE;
                let end: usize = (start + SNAPSHOT_PAGE_SIZE).min(db.len());
                pages[page_idx] = Arc::from(&db[start..end]);
            }
        }

        Self::finish_snapshot_payload(table, params, Arc::from(pages), db.len(), max_header_bytes)
    }

    fn finish_snapshot_payload(
        table: &SubtreeTable<H>,
        params: &MultiLevelParams,
        pages: Arc<[Arc<[u8]>]>,
        database_len: usize,
        max_header_bytes: usize,
    ) -> Result<SnapshotPayload, StoreError> {
        let digest: [u8; 32] = table.snapshot_digest();
        let header = SubtreeSnapshotHeader {
            spec: table.spec().clone(),
            params: params.clone(),
            hasher_id: table.hasher().hasher_id(),
            state_epoch: table.state_epoch(),
            backend_epoch: table.backend_epoch(),
            snapshot_digest: digest,
            overflow: table.overflow().clone(),
        };
        let header_bytes: Vec<u8> = header.encode_with_limit(max_header_bytes)?;
        debug_assert_eq!(
            snapshot_header_wire_len(
                params.levels.len(),
                table.spec().value_size,
                table.overflow().len(),
            ),
            Some(header_bytes.len())
        );
        debug_assert_eq!(database_len, table.database().len());
        Ok(SnapshotPayload {
            header: Arc::from(header_bytes),
            pages,
            database_len,
            snapshot_digest: digest,
        })
    }

    fn debug_assert_invariants(&self) {
        debug_assert!(self.deltas.len() <= self.retention.max_delta_epochs);
        debug_assert!(self.retained_snapshots.len() <= self.retention.max_retained_snapshots);
        debug_assert_eq!(
            self.current_snapshot.database_len,
            self.table.database().len()
        );
        debug_assert!(self.max_snapshot_header_bytes <= MAX_WIRE_SNAPSHOT_HEADER_BYTES);
        debug_assert!(self.max_delta_stream_bytes <= MAX_WIRE_DELTA_STREAM_BYTES);
        let cur_table_epoch: u64 = self.table.spec().table_epoch;
        for pair in self.deltas.iter().zip(self.deltas.iter().skip(1)) {
            debug_assert_eq!(pair.0.update.table_epoch, cur_table_epoch);
            debug_assert_eq!(pair.1.update.table_epoch, cur_table_epoch);
            debug_assert_eq!(pair.0.update.to_state_epoch, pair.1.update.from_state_epoch);
            debug_assert_eq!(
                pair.0.update.to_backend_epoch,
                pair.1.update.from_backend_epoch
            );
        }
        if let Some(last) = self.deltas.back() {
            debug_assert_eq!(last.update.table_epoch, cur_table_epoch);
            debug_assert_eq!(last.update.to_state_epoch, self.table.state_epoch());
            debug_assert_eq!(last.update.to_backend_epoch, self.table.backend_epoch());
        }
    }

    fn push_retained_snapshot(
        &mut self,
        table_epoch: u64,
        state_epoch: u64,
        payload: SnapshotPayload,
    ) {
        if self.retention.max_retained_snapshots == 0 {
            return;
        }
        self.retained_snapshots.push_back(RetainedSnapshot {
            table_epoch,
            state_epoch,
            payload,
        });
        while self.retained_snapshots.len() > self.retention.max_retained_snapshots {
            self.retained_snapshots.pop_front();
        }
    }
}

/// Thread-safe handle to one [`SubtreeTable`] registered with a [`crate::PlinkoRpcServer`].
///
/// Cloning a `TableHandle` shares the underlying locked table state so the
/// application can call [`TableHandle::apply_batch`] or [`TableHandle::rebuild`]
/// while the HTTP server concurrently answers queries.
pub struct TableHandle<H: SmtHasher> {
    name: Arc<str>,
    inner: Arc<RwLock<ManagedTable<H>>>,
}

impl<H: SmtHasher> Clone for TableHandle<H> {
    fn clone(&self) -> Self {
        Self {
            name: Arc::clone(&self.name),
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<H: SmtHasher> TableHandle<H> {
    /// Creates a new [`TableHandle`] after validating `name` and verifying that
    /// `params` matches `table.spec()`.
    pub fn new(
        name: impl Into<String>,
        table: SubtreeTable<H>,
        params: MultiLevelParams,
        retention: RetentionConfig,
    ) -> Result<Self, StoreError> {
        let name_str: String = name.into();
        validate_table_name(&name_str)?;
        validate_params_against_table(&table, &params)?;
        let current_snapshot: SnapshotPayload = ManagedTable::build_full_snapshot_payload(
            &table,
            &params,
            MAX_WIRE_SNAPSHOT_HEADER_BYTES,
        )?;
        Ok(Self {
            name: Arc::from(name_str),
            inner: Arc::new(RwLock::new(ManagedTable {
                table,
                params,
                retention,
                max_snapshot_header_bytes: MAX_WIRE_SNAPSHOT_HEADER_BYTES,
                max_delta_stream_bytes: MAX_WIRE_DELTA_STREAM_BYTES,
                current_snapshot,
                retained_snapshots: VecDeque::new(),
                deltas: VecDeque::new(),
            })),
        })
    }

    /// Sets a tighter per-table `PSS1` snapshot header byte cap (clamped to
    /// [`MAX_WIRE_SNAPSHOT_HEADER_BYTES`]).
    pub fn with_max_snapshot_header_bytes(self, max_bytes: usize) -> Self {
        let mut guard = self.inner.write().expect("table lock poisoned");
        guard.max_snapshot_header_bytes = max_bytes.min(MAX_WIRE_SNAPSHOT_HEADER_BYTES);
        drop(guard);
        self
    }

    /// Sets a tighter per-table `PSD1` delta stream response byte cap (clamped
    /// to [`MAX_WIRE_DELTA_STREAM_BYTES`]).
    pub fn with_max_delta_stream_bytes(self, max_bytes: usize) -> Self {
        let mut guard = self.inner.write().expect("table lock poisoned");
        guard.max_delta_stream_bytes = max_bytes.min(MAX_WIRE_DELTA_STREAM_BYTES);
        drop(guard);
        self
    }

    /// Returns the route name of this table.
    pub fn table_name(&self) -> &str {
        &self.name
    }

    /// Returns the current 256-bit SMT root of this table.
    pub fn current_root(&self) -> [u8; 32] {
        self.inner.read().expect("table lock poisoned").table.root()
    }

    /// Returns the current logical `state_epoch`.
    pub fn state_epoch(&self) -> u64 {
        self.inner
            .read()
            .expect("table lock poisoned")
            .table
            .state_epoch()
    }

    /// Returns the current PIR `backend_epoch`.
    pub fn backend_epoch(&self) -> u64 {
        self.inner
            .read()
            .expect("table lock poisoned")
            .table
            .backend_epoch()
    }

    /// Returns the current `table_epoch`.
    pub fn table_epoch(&self) -> u64 {
        self.inner
            .read()
            .expect("table lock poisoned")
            .table
            .spec()
            .table_epoch
    }

    /// Returns the BLAKE3 digest of the current `database.bin`.
    pub fn snapshot_digest(&self) -> [u8; 32] {
        self.inner
            .read()
            .expect("table lock poisoned")
            .current_snapshot
            .snapshot_digest
    }

    /// Atomically applies a batch of mutations, advances `state_epoch`, retains
    /// the resulting [`SubtreeEpochUpdate`] (bounded by `max_delta_epochs`),
    /// and updates the copy-on-write snapshot by cloning only pages touched by
    /// `bucket_patches`.
    ///
    /// If snapshot header encoding would exceed the configured byte budget (for
    /// example when overflow entries push `PSS1` past 16 MiB), the batch fails
    /// cleanly and leaves the prior epoch, table, snapshot, and delta window
    /// untouched.
    pub fn apply_batch(
        &self,
        mutations: &[SubtreeMutation],
    ) -> Result<SubtreeEpochUpdate, StoreError> {
        let mut guard = self.inner.write().expect("table lock poisoned");
        let prev_table_epoch: u64 = guard.table.spec().table_epoch;
        let prev_state_epoch: u64 = guard.table.state_epoch();
        let prev_snapshot: SnapshotPayload = guard.current_snapshot.clone();
        let max_header_bytes: usize = guard.max_snapshot_header_bytes;

        // Check a conservative upper bound on the post-batch PSS1 header size.
        // Only when an upsert could push the header past the limit do we stage
        // the mutation on a cloned SubtreeTable so failure leaves the live table
        // untouched; steady-state updates mutate in place with zero extra copy.
        let upsert_count: usize = mutations
            .iter()
            .filter(|m| matches!(m, SubtreeMutation::Upsert { .. }))
            .count();
        let max_overflow_len: usize = guard.table.overflow().len().saturating_add(upsert_count);
        let upper_bound_header_len: Option<usize> = snapshot_header_wire_len(
            guard.params.levels.len(),
            guard.table.spec().value_size,
            max_overflow_len,
        );
        let needs_staging: bool = upper_bound_header_len.is_none_or(|n| n > max_header_bytes);

        let (update, next_snapshot): (SubtreeEpochUpdate, SnapshotPayload) = if needs_staging {
            let mut staged_table: SubtreeTable<H> = guard.table.clone();
            let upd: SubtreeEpochUpdate = staged_table.apply_batch(mutations)?;
            let snap: SnapshotPayload = ManagedTable::build_cow_snapshot_payload(
                &staged_table,
                &guard.params,
                &prev_snapshot.pages,
                &upd,
                max_header_bytes,
            )?;
            guard.table = staged_table;
            (upd, snap)
        } else {
            let upd: SubtreeEpochUpdate = guard.table.apply_batch(mutations)?;
            let snap: SnapshotPayload = ManagedTable::build_cow_snapshot_payload(
                &guard.table,
                &guard.params,
                &prev_snapshot.pages,
                &upd,
                max_header_bytes,
            )?;
            (upd, snap)
        };

        let encoded_len: usize = epoch_update_encoded_len(&update).unwrap_or(usize::MAX);

        guard.push_retained_snapshot(prev_table_epoch, prev_state_epoch, prev_snapshot);
        guard.current_snapshot = next_snapshot;

        if guard.retention.max_delta_epochs > 0 {
            guard.deltas.push_back(RetainedDelta {
                update: update.clone(),
                encoded_len,
            });
            while guard.deltas.len() > guard.retention.max_delta_epochs {
                guard.deltas.pop_front();
            }
        }
        guard.debug_assert_invariants();
        Ok(update)
    }

    /// Replaces the table with a freshly built [`SubtreeTable`] and
    /// [`MultiLevelParams`].
    ///
    /// Strictly enforces `new_table.spec().table_epoch > previous_table_epoch`
    /// even when the table geometry is unchanged, preserving permanent CDN
    /// immutability of `/snapshots/{state_epoch}` and `/deltas/{from}..{to}`.
    pub fn rebuild(
        &self,
        new_table: SubtreeTable<H>,
        new_params: MultiLevelParams,
    ) -> Result<(), StoreError> {
        validate_params_against_table(&new_table, &new_params)?;
        let max_header_bytes: usize = self
            .inner
            .read()
            .expect("table lock poisoned")
            .max_snapshot_header_bytes;
        let next_snapshot: SnapshotPayload =
            ManagedTable::build_full_snapshot_payload(&new_table, &new_params, max_header_bytes)?;

        let mut guard = self.inner.write().expect("table lock poisoned");
        let prev_table_epoch: u64 = guard.table.spec().table_epoch;
        let next_table_epoch: u64 = new_table.spec().table_epoch;
        if next_table_epoch <= prev_table_epoch {
            return Err(StoreError::TableEpochNotAdvanced {
                previous: prev_table_epoch,
                got: next_table_epoch,
            });
        }
        if next_snapshot.header.len() > guard.max_snapshot_header_bytes {
            return Err(StoreError::Wire(WireError::BudgetExceeded(
                "snapshot header exceeds max_bytes",
            )));
        }

        let prev_state_epoch: u64 = guard.table.state_epoch();
        let prev_snapshot: SnapshotPayload = guard.current_snapshot.clone();
        guard.push_retained_snapshot(prev_table_epoch, prev_state_epoch, prev_snapshot);

        guard.table = new_table;
        guard.params = new_params;
        guard.current_snapshot = next_snapshot;
        guard.deltas.clear();
        guard.debug_assert_invariants();
        Ok(())
    }
}

impl<H: SmtHasher + Send + Sync + 'static> ServedTable for TableHandle<H> {
    fn name(&self) -> &str {
        &self.name
    }

    fn manifest_entry(&self) -> TableManifestEntry {
        let guard = self.inner.read().expect("table lock poisoned");
        TableManifestEntry {
            name: self.name.to_string(),
            spec: guard.table.spec().clone(),
            params: guard.params.clone(),
            hasher_id: guard.table.hasher().hasher_id(),
            state_epoch: guard.table.state_epoch(),
            backend_epoch: guard.table.backend_epoch(),
            oldest_delta_from_epoch: guard.oldest_delta_from_epoch(),
            snapshot_digest: guard.current_snapshot.snapshot_digest,
        }
    }

    fn snapshot(&self, table_epoch: u64, state_epoch: u64) -> Option<SnapshotPayload> {
        let guard = self.inner.read().expect("table lock poisoned");
        if guard.table.spec().table_epoch == table_epoch && guard.table.state_epoch() == state_epoch
        {
            return Some(guard.current_snapshot.clone());
        }
        guard
            .retained_snapshots
            .iter()
            .rev()
            .find(|snap| snap.table_epoch == table_epoch && snap.state_epoch == state_epoch)
            .map(|snap| snap.payload.clone())
    }

    fn deltas_wire(
        &self,
        table_epoch: u64,
        from_epoch: u64,
        to_epoch: u64,
    ) -> Result<Vec<u8>, DeltaLookupError> {
        let guard = self.inner.read().expect("table lock poisoned");
        let cur_table_epoch: u64 = guard.table.spec().table_epoch;
        let latest: u64 = guard.table.state_epoch();
        if table_epoch < cur_table_epoch {
            return Err(DeltaLookupError::TableEpochRetired {
                current_table_epoch: cur_table_epoch,
                current_state_epoch: latest,
            });
        }
        if table_epoch > cur_table_epoch {
            return Err(DeltaLookupError::TableEpochNotFound);
        }
        if from_epoch > to_epoch {
            return Err(DeltaLookupError::InvalidRange);
        }
        if to_epoch > latest {
            return Err(DeltaLookupError::NotYetAvailable {
                latest_state_epoch: latest,
            });
        }
        let oldest: u64 = guard.oldest_delta_from_epoch();
        if from_epoch < oldest {
            return Err(DeltaLookupError::Evicted {
                oldest_delta_from_epoch: oldest,
            });
        }
        if from_epoch == to_epoch {
            let max_bytes: usize = guard.max_delta_stream_bytes;
            // Fixed empty PSD1 frame size: magic (4) + version (2) + frame_count (4) = 10 bytes.
            if 10 > max_bytes {
                return Err(DeltaLookupError::ResponseTooLarge { max_bytes });
            }
            return encode_delta_stream(&[]).map_err(DeltaLookupError::Wire);
        }

        let (slice, total_bytes): (Vec<SubtreeEpochUpdate>, usize) = select_delta_slice(
            &guard.deltas,
            from_epoch,
            to_epoch,
            guard.max_delta_stream_bytes,
        )?;
        let encoded: Vec<u8> = encode_delta_stream(&slice).map_err(DeltaLookupError::Wire)?;
        debug_assert_eq!(encoded.len(), total_bytes);
        Ok(encoded)
    }

    fn answer_query(
        &self,
        query: &SubtreeLookupQuery<MultiLevelQuery>,
    ) -> Result<SubtreeLookupAnswer<MultiLevelAnswer>, QueryWindowError> {
        let guard = self.inner.read().expect("table lock poisoned");
        let cur_table_epoch: u64 = guard.table.spec().table_epoch;
        let cur_state_epoch: u64 = guard.table.state_epoch();
        if query.table_epoch != cur_table_epoch {
            return Err(QueryWindowError::TableEpochMismatch {
                current_table_epoch: cur_table_epoch,
                current_state_epoch: cur_state_epoch,
            });
        }
        if query.state_epoch > cur_state_epoch {
            return Err(QueryWindowError::AheadOfServer {
                current_state_epoch: cur_state_epoch,
            });
        }

        if query.state_epoch == cur_state_epoch {
            let answer: MultiLevelAnswer = MultiLevelServer::answer(
                guard.table.database(),
                &guard.params,
                &query.query,
                guard.table.backend_epoch(),
            )
            .map_err(|e| QueryWindowError::InvalidQuery(e.to_string()))?;
            return Ok(SubtreeLookupAnswer {
                table_epoch: cur_table_epoch,
                state_epoch: cur_state_epoch,
                answer,
            });
        }

        // Serve a recent historical state_epoch via exact XOR undo over retained deltas.
        let window: usize = guard.effective_query_window();
        let start_idx: usize = guard
            .deltas
            .iter()
            .position(|d| d.update.from_state_epoch == query.state_epoch)
            .ok_or(QueryWindowError::WindowExpired {
                current_table_epoch: cur_table_epoch,
                current_state_epoch: cur_state_epoch,
            })?;
        let steps_behind: usize = guard.deltas.len() - start_idx;
        if steps_behind > window {
            return Err(QueryWindowError::WindowExpired {
                current_table_epoch: cur_table_epoch,
                current_state_epoch: cur_state_epoch,
            });
        }

        let target_backend_epoch: u64 = guard.deltas[start_idx].update.from_backend_epoch;
        let mut answer: MultiLevelAnswer = MultiLevelServer::answer(
            guard.table.database(),
            &guard.params,
            &query.query,
            target_backend_epoch,
        )
        .map_err(|e| QueryWindowError::InvalidQuery(e.to_string()))?;
        let block_size: usize = guard.params.levels[query.query.level].block_size;
        apply_xor_undo_deltas(
            &mut answer,
            &query.query,
            block_size,
            guard.deltas.iter().skip(start_idx),
        );

        Ok(SubtreeLookupAnswer {
            table_epoch: cur_table_epoch,
            state_epoch: query.state_epoch,
            answer,
        })
    }
}

fn select_delta_slice(
    deltas: &VecDeque<RetainedDelta>,
    from_epoch: u64,
    to_epoch: u64,
    max_bytes: usize,
) -> Result<(Vec<SubtreeEpochUpdate>, usize), DeltaLookupError> {
    let start_idx: usize = deltas
        .iter()
        .position(|d| d.update.from_state_epoch == from_epoch)
        .ok_or(DeltaLookupError::BoundaryNotFound)?;
    let end_idx: usize = deltas
        .iter()
        .position(|d| d.update.to_state_epoch == to_epoch)
        .ok_or(DeltaLookupError::BoundaryNotFound)?;
    if end_idx < start_idx {
        return Err(DeltaLookupError::BoundaryNotFound);
    }
    let count: usize = end_idx - start_idx + 1;
    if count > MAX_WIRE_DELTA_STREAM_FRAMES {
        return Err(DeltaLookupError::TooManyFrames);
    }
    // Pre-check exact PSD1 encoded byte length before cloning or serializing.
    // Framing: magic (4) + version (2) + frame_count (4) + sum_i (frame_len (4) + frame_i).
    let mut total_bytes: usize = 10;
    for d in deltas.iter().skip(start_idx).take(count) {
        total_bytes = total_bytes
            .checked_add(4)
            .and_then(|n| n.checked_add(d.encoded_len))
            .ok_or(DeltaLookupError::ResponseTooLarge { max_bytes })?;
        if total_bytes > max_bytes {
            return Err(DeltaLookupError::ResponseTooLarge { max_bytes });
        }
    }
    let slice: Vec<SubtreeEpochUpdate> = deltas
        .iter()
        .skip(start_idx)
        .take(count)
        .map(|d| d.update.clone())
        .collect();
    Ok((slice, total_bytes))
}

fn apply_xor_undo_deltas<'a>(
    answer: &mut MultiLevelAnswer,
    query: &MultiLevelQuery,
    block_size: usize,
    retained_deltas: impl Iterator<Item = &'a RetainedDelta>,
) {
    debug_assert!(block_size > 0);
    for retained in retained_deltas {
        for patch in &retained.update.bucket_patches {
            let idx: usize = patch.bucket_idx;
            let blk: usize = idx / block_size;
            let off: usize = idx % block_size;
            if blk < query.offsets.len() && query.offsets[blk] as usize == off {
                let target: &mut [u8] = if query.colors[blk] == 0 {
                    &mut answer.parity_0
                } else {
                    &mut answer.parity_1
                };
                for (run_off, run_bytes) in &patch.runs {
                    let start: usize = *run_off as usize;
                    let end: usize = start + run_bytes.len();
                    if let Some(dst) = target.get_mut(start..end) {
                        for (d, &b) in dst.iter_mut().zip(run_bytes.iter()) {
                            *d ^= b;
                        }
                    }
                }
            }
        }
    }
}

fn validate_params_against_table<H: SmtHasher>(
    table: &SubtreeTable<H>,
    params: &MultiLevelParams,
) -> Result<(), StoreError> {
    let spec = table.spec();
    if params.num_entries != spec.num_buckets() || params.record_size != spec.record_size() {
        return Err(StoreError::GeometryMismatch(
            "MultiLevelParams num_entries/record_size must match SubtreeTableSpec",
        ));
    }
    Ok(())
}

/// Computes the exact `PSS1` wire frame byte length for a snapshot header.
fn snapshot_header_wire_len(
    num_levels: usize,
    value_size: usize,
    overflow_len: usize,
) -> Option<usize> {
    let levels_bytes: usize = num_levels.checked_mul(17)?;
    let ov_entry_bytes: usize = 32usize.checked_add(value_size)?;
    let ov_bytes: usize = overflow_len.checked_mul(ov_entry_bytes)?;
    // 10 (prefix) + 18 (spec) + 13 (params header) + 32 (hasher_id) + 8 + 8 + 32 + 4 = 125.
    125usize.checked_add(levels_bytes)?.checked_add(ov_bytes)
}

/// Computes the exact `PSU1` wire frame byte length of one [`SubtreeEpochUpdate`]
/// without allocating.
fn epoch_update_encoded_len(update: &SubtreeEpochUpdate) -> Option<usize> {
    // 4 (magic) + 2 (ver) + 5*8 (epochs) + 32 (new_root) = 78.
    let mut len: usize = 78;
    // cap_updates: 4 + len * (4 + 32).
    len = len
        .checked_add(4)?
        .checked_add(update.cap_updates.len().checked_mul(36)?)?;
    // bucket_patches: 4 + sum_p (4 + 4 + sum_r (4 + 4 + data.len())).
    len = len.checked_add(4)?;
    for patch in &update.bucket_patches {
        len = len.checked_add(8)?;
        for (_, data) in &patch.runs {
            len = len.checked_add(8)?.checked_add(data.len())?;
        }
    }
    // overflow_ops: 4 + sum_op (Remove => 33, Upsert => 37 + value.len()).
    len = len.checked_add(4)?;
    for op in &update.overflow_ops {
        match op {
            OverflowOp::Remove { .. } => {
                len = len.checked_add(33)?;
            }
            OverflowOp::Upsert { value, .. } => {
                len = len.checked_add(37)?.checked_add(value.len())?;
            }
        }
    }
    Some(len)
}
