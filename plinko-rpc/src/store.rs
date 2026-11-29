//! Thread-safe table storage, copy-on-write paged snapshots, delta retention,
//! and zero-copy recent-epoch query answering for `plinko-rpc`.

use plinko::multilevel::{MultiLevelAnswer, MultiLevelParams, MultiLevelQuery, MultiLevelServer};
use plinko::subtree::wire::{
    encode_delta_stream, validate_table_name, SubtreeSnapshotHeader, TableManifestEntry, WireError,
    MAX_WIRE_DELTA_STREAM_FRAMES,
};
use plinko::subtree::{
    SmtHasher, SubtreeEpochUpdate, SubtreeError, SubtreeLookupAnswer, SubtreeLookupQuery,
    SubtreeMutation, SubtreeTable,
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

struct ManagedTable<H: SmtHasher> {
    table: SubtreeTable<H>,
    params: MultiLevelParams,
    retention: RetentionConfig,
    current_snapshot: SnapshotPayload,
    retained_snapshots: VecDeque<RetainedSnapshot>,
    deltas: VecDeque<SubtreeEpochUpdate>,
}

impl<H: SmtHasher> ManagedTable<H> {
    fn oldest_delta_from_epoch(&self) -> u64 {
        self.deltas
            .front()
            .map_or(self.table.state_epoch(), |u| u.from_state_epoch)
    }

    fn effective_query_window(&self) -> usize {
        self.retention
            .max_query_window_epochs
            .min(self.retention.max_delta_epochs)
    }

    fn build_full_snapshot_payload(
        table: &SubtreeTable<H>,
        params: &MultiLevelParams,
    ) -> Result<SnapshotPayload, StoreError> {
        let db: &[u8] = table.database();
        let pages: Vec<Arc<[u8]>> = db
            .chunks(SNAPSHOT_PAGE_SIZE)
            .map(Arc::<[u8]>::from)
            .collect();
        Self::finish_snapshot_payload(table, params, Arc::from(pages), db.len())
    }

    fn build_cow_snapshot_payload(
        table: &SubtreeTable<H>,
        params: &MultiLevelParams,
        prev_pages: &[Arc<[u8]>],
        update: &SubtreeEpochUpdate,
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

        Self::finish_snapshot_payload(table, params, Arc::from(pages), db.len())
    }

    fn finish_snapshot_payload(
        table: &SubtreeTable<H>,
        params: &MultiLevelParams,
        pages: Arc<[Arc<[u8]>]>,
        database_len: usize,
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
        let header_bytes: Vec<u8> = header.encode()?;
        Ok(SnapshotPayload {
            header: Arc::from(header_bytes),
            pages,
            database_len,
            snapshot_digest: digest,
        })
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
        let current_snapshot: SnapshotPayload =
            ManagedTable::build_full_snapshot_payload(&table, &params)?;
        Ok(Self {
            name: Arc::from(name_str),
            inner: Arc::new(RwLock::new(ManagedTable {
                table,
                params,
                retention,
                current_snapshot,
                retained_snapshots: VecDeque::new(),
                deltas: VecDeque::new(),
            })),
        })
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
    pub fn apply_batch(
        &self,
        mutations: &[SubtreeMutation],
    ) -> Result<SubtreeEpochUpdate, StoreError> {
        let mut guard = self.inner.write().expect("table lock poisoned");
        let prev_table_epoch: u64 = guard.table.spec().table_epoch;
        let prev_state_epoch: u64 = guard.table.state_epoch();
        let prev_snapshot: SnapshotPayload = guard.current_snapshot.clone();

        let update: SubtreeEpochUpdate = guard.table.apply_batch(mutations)?;
        let next_snapshot: SnapshotPayload = ManagedTable::build_cow_snapshot_payload(
            &guard.table,
            &guard.params,
            &prev_snapshot.pages,
            &update,
        )?;

        guard.push_retained_snapshot(prev_table_epoch, prev_state_epoch, prev_snapshot);
        guard.current_snapshot = next_snapshot;

        if guard.retention.max_delta_epochs > 0 {
            guard.deltas.push_back(update.clone());
            while guard.deltas.len() > guard.retention.max_delta_epochs {
                guard.deltas.pop_front();
            }
        }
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
        let next_snapshot: SnapshotPayload =
            ManagedTable::build_full_snapshot_payload(&new_table, &new_params)?;

        let mut guard = self.inner.write().expect("table lock poisoned");
        let prev_table_epoch: u64 = guard.table.spec().table_epoch;
        let next_table_epoch: u64 = new_table.spec().table_epoch;
        if next_table_epoch <= prev_table_epoch {
            return Err(StoreError::TableEpochNotAdvanced {
                previous: prev_table_epoch,
                got: next_table_epoch,
            });
        }

        let prev_state_epoch: u64 = guard.table.state_epoch();
        let prev_snapshot: SnapshotPayload = guard.current_snapshot.clone();
        guard.push_retained_snapshot(prev_table_epoch, prev_state_epoch, prev_snapshot);

        guard.table = new_table;
        guard.params = new_params;
        guard.current_snapshot = next_snapshot;
        guard.deltas.clear();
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
            return encode_delta_stream(&[]).map_err(DeltaLookupError::Wire);
        }

        let start_idx: usize = guard
            .deltas
            .iter()
            .position(|u| u.from_state_epoch == from_epoch)
            .ok_or(DeltaLookupError::BoundaryNotFound)?;
        let end_idx: usize = guard
            .deltas
            .iter()
            .position(|u| u.to_state_epoch == to_epoch)
            .ok_or(DeltaLookupError::BoundaryNotFound)?;
        if end_idx < start_idx {
            return Err(DeltaLookupError::BoundaryNotFound);
        }
        let count: usize = end_idx - start_idx + 1;
        if count > MAX_WIRE_DELTA_STREAM_FRAMES {
            return Err(DeltaLookupError::TooManyFrames);
        }
        let slice: Vec<SubtreeEpochUpdate> = guard
            .deltas
            .iter()
            .skip(start_idx)
            .take(count)
            .cloned()
            .collect();
        encode_delta_stream(&slice).map_err(DeltaLookupError::Wire)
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
            .position(|u| u.from_state_epoch == query.state_epoch)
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

        let target_backend_epoch: u64 = guard.deltas[start_idx].from_backend_epoch;
        let mut answer: MultiLevelAnswer = MultiLevelServer::answer(
            guard.table.database(),
            &guard.params,
            &query.query,
            target_backend_epoch,
        )
        .map_err(|e| QueryWindowError::InvalidQuery(e.to_string()))?;

        // MultiLevelServer::answer already validated `query.query.level`, `colors`, and `offsets`.
        let block_size: usize = guard.params.levels[query.query.level].block_size;
        for upd in guard.deltas.iter().skip(start_idx) {
            for patch in &upd.bucket_patches {
                let idx: usize = patch.bucket_idx;
                let blk: usize = idx / block_size;
                let off: usize = idx % block_size;
                if blk < query.query.offsets.len() && query.query.offsets[blk] as usize == off {
                    let target: &mut [u8] = if query.query.colors[blk] == 0 {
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

        Ok(SubtreeLookupAnswer {
            table_epoch: cur_table_epoch,
            state_epoch: query.state_epoch,
            answer,
        })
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
