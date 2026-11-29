//! TigerStyle VOPR / Swarm deterministic simulation, paired-oracle invariant
//! checker, positive/negative-space boundary suite, and wire/BHTTP mutation
//! fuzzer for `plinko-rpc` (GitHub Issue #25, `TASK-41`,
//! `docs/plinko_rpc_tigerstyle.md`).
//!
//! Reproduce any seed deterministically:
//!
//! ```bash
//! PLINKO_VOPR_SEED=424242 cargo test --manifest-path plinko-rpc/Cargo.toml --test vopr_sim -- --nocapture
//! ```

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::header::{ACCEPT, CONTENT_TYPE, LOCATION};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use plinko::multilevel::{
    LevelBackend, LevelSpec, MultiLevelClient, MultiLevelError, MultiLevelParams,
    DEFAULT_STREAM_CHUNK_BYTES,
};
use plinko::subtree::wire::{
    decode_delta_stream, decode_epoch_update, decode_multilevel_answer, decode_multilevel_query,
    decode_subtree_answer, decode_subtree_query, decode_table_spec, encode_delta_stream,
    encode_epoch_update, encode_multilevel_answer, encode_multilevel_query, encode_subtree_answer,
    encode_subtree_query, encode_table_spec, RpcManifest, SubtreeSnapshotHeader, WireError,
};
use plinko::subtree::{
    decode_and_validate_bucket, Blake3CompactSmt, SlotKeyMode, SubtreeClient, SubtreeClientError,
    SubtreeMutation, SubtreeTable, SubtreeTableSpec, VerifiedSubtreeHintBuilder,
};
use plinko_rpc::{
    decode_and_sanitize_bhttp_request, encode_minimal_bhttp_query_request, ClientConfig,
    ClientError, OhttpGateway, PlinkoRpcClient, PlinkoRpcServer, RetentionConfig, ServedTable,
    StoreError, TableHandle, TrustedMirrorAnchor, TrustedStateAnchor, MEDIA_TYPE_OHTTP_REQ,
    MEDIA_TYPE_OHTTP_RES, PATH_OHTTP_GATEWAY,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::Notify;

const VALUE_SIZE: usize = 24;
const CUT_DEPTH: u8 = 8; // 256 buckets: fast 2-level HintInit with multi-bucket + overflow churn
const BUCKET_CAPACITY: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwarmProfile {
    Balanced,
    ChurnHeavy,
    FaultHeavy,
}

impl SwarmProfile {
    fn weights(self) -> [u32; 7] {
        // [apply_batch, query, sync_deltas, rebuild, fault_cancel, fault_307_or_trunc, fault_poison]
        match self {
            Self::Balanced => [30, 35, 16, 7, 4, 4, 4],
            Self::ChurnHeavy => [42, 20, 14, 14, 3, 4, 3],
            Self::FaultHeavy => [22, 24, 14, 8, 11, 11, 10],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaultMode {
    None,
    TamperNextAnswer,
    Redirect307NextQuery,
    StallNextQuery,
    TruncateNextSnapshot,
}

#[derive(Clone)]
struct FaultProxyState {
    inner: PlinkoRpcServer,
    fault: Arc<Mutex<FaultMode>>,
    stall_entered: Arc<Notify>,
    snapshot_hits: Arc<AtomicUsize>,
    delta_hits: Arc<AtomicUsize>,
    query_hits: Arc<AtomicUsize>,
    redirect_trap_hits: Arc<AtomicUsize>,
}

impl FaultProxyState {
    fn set_fault(&self, mode: FaultMode) {
        *self.fault.lock().expect("fault lock poisoned") = mode;
    }

    fn take_fault_if(&self, expected: FaultMode) -> bool {
        let mut guard = self.fault.lock().expect("fault lock poisoned");
        if *guard == expected {
            *guard = FaultMode::None;
            true
        } else {
            false
        }
    }
}

async fn spawn_router(router: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    addr
}

fn make_table_with_cut_depth(
    cut_depth: u8,
    table_epoch: u64,
    entries: Vec<([u8; 32], Vec<u8>)>,
) -> (SubtreeTable<Blake3CompactSmt>, MultiLevelParams) {
    let spec = SubtreeTableSpec::new(
        cut_depth,
        BUCKET_CAPACITY,
        VALUE_SIZE,
        SlotKeyMode::StoredKey,
        table_epoch,
    )
    .unwrap();
    let n: usize = spec.num_buckets();
    let params = MultiLevelParams::custom(
        n,
        spec.record_size(),
        vec![
            LevelSpec {
                block_size: 16,
                num_blocks: n.div_ceil(16),
                num_primary: 512,
                num_backup: 64,
                backend: LevelBackend::FlatAes,
            },
            LevelSpec {
                block_size: 32,
                num_blocks: n.div_ceil(32),
                num_primary: 512,
                num_backup: 64,
                backend: LevelBackend::FlatAes,
            },
        ],
    )
    .unwrap();
    let (table, _) = SubtreeTable::build(spec, Blake3CompactSmt::new(), entries).unwrap();
    (table, params)
}

fn make_table(
    table_epoch: u64,
    entries: Vec<([u8; 32], Vec<u8>)>,
) -> (SubtreeTable<Blake3CompactSmt>, MultiLevelParams) {
    make_table_with_cut_depth(CUT_DEPTH, table_epoch, entries)
}

/// Decodes the complete committed snapshot (`PSS1` header + every bucket in
/// copy-on-write database pages + `header.overflow`), rejects duplicate keys
/// across buckets and overflow, and asserts exact KV map equality against the
/// paired oracle.
fn assert_committed_kv_matches_oracle(
    handle: &TableHandle<Blake3CompactSmt>,
    expected_kv: &BTreeMap<[u8; 32], Vec<u8>>,
    table_epoch: u64,
    state_epoch: u64,
    ctx: &str,
) {
    let snap = handle
        .snapshot(table_epoch, state_epoch)
        .unwrap_or_else(|| {
            panic!("{ctx}: missing committed snapshot ({table_epoch}, {state_epoch})")
        });
    let header = SubtreeSnapshotHeader::decode(&snap.header)
        .unwrap_or_else(|e| panic!("{ctx}: invalid PSS1 header: {e}"));
    let mut db_bytes = Vec::with_capacity(snap.database_len);
    for page in snap.pages.iter() {
        db_bytes.extend_from_slice(page);
    }
    assert_eq!(
        db_bytes.len(),
        snap.database_len,
        "{ctx}: page concat len mismatch"
    );

    let record_size = header.spec.record_size();
    let num_buckets = header.spec.num_buckets();
    assert_eq!(
        db_bytes.len(),
        num_buckets * record_size,
        "{ctx}: database byte len mismatch"
    );
    let hasher = Blake3CompactSmt::new();
    let mut actual_kv: BTreeMap<[u8; 32], Vec<u8>> = BTreeMap::new();
    for bucket_idx in 0..num_buckets {
        let start = bucket_idx * record_size;
        let entries = decode_and_validate_bucket(
            &header.spec,
            bucket_idx,
            &db_bytes[start..start + record_size],
            &hasher,
        )
        .unwrap_or_else(|e| panic!("{ctx}: invalid bucket {bucket_idx}: {e}"));
        for (k, v) in entries {
            assert!(
                actual_kv.insert(k, v).is_none(),
                "{ctx}: duplicate key {k:02x?} across buckets"
            );
        }
    }
    for (k, v) in &header.overflow {
        assert!(
            actual_kv.insert(*k, v.clone()).is_none(),
            "{ctx}: duplicate key {k:02x?} in both bucket and overflow"
        );
    }
    assert_eq!(
        &actual_kv, expected_kv,
        "{ctx}: committed snapshot KV map mismatch against oracle"
    );
}

fn build_key_universe() -> Vec<[u8; 32]> {
    let mut keys = Vec::new();
    // 10 hot keys sharing bucket prefix 0 -> forces frequent overflow spills and retractions.
    for i in 0u8..10 {
        let mut k = [0u8; 32];
        k[31] = i + 1;
        keys.push(k);
    }
    // 16 keys spread across distinct buckets.
    for i in 0u8..16 {
        let mut k = [0u8; 32];
        k[0] = (i + 1) << 2;
        k[31] = i + 1;
        keys.push(k);
    }
    // 6 probe keys kept absent or sparsely toggled for non-membership checks.
    for i in 0u8..6 {
        let mut k = [0u8; 32];
        k[0] = 0xC0 | (i << 2);
        k[31] = 0x90 + i;
        keys.push(k);
    }
    keys
}

struct EpochSnapshotOracle {
    kv: BTreeMap<[u8; 32], Vec<u8>>,
    root: [u8; 32],
    backend_epoch: u64,
    snapshot_digest: [u8; 32],
}

/// Independent paired KV + epoch history oracle verified against `plinko-rpc`.
struct PairedOracle {
    current_table_epoch: u64,
    current_state_epoch: u64,
    current_kv: BTreeMap<[u8; 32], Vec<u8>>,
    history: BTreeMap<(u64, u64), EpochSnapshotOracle>,
}

impl PairedOracle {
    fn new(
        table_epoch: u64,
        kv: BTreeMap<[u8; 32], Vec<u8>>,
        root: [u8; 32],
        backend_epoch: u64,
        snapshot_digest: [u8; 32],
    ) -> Self {
        let mut history = BTreeMap::new();
        history.insert(
            (table_epoch, 0),
            EpochSnapshotOracle {
                kv: kv.clone(),
                root,
                backend_epoch,
                snapshot_digest,
            },
        );
        Self {
            current_table_epoch: table_epoch,
            current_state_epoch: 0,
            current_kv: kv,
            history,
        }
    }

    fn record_batch(
        &mut self,
        mutations: &[SubtreeMutation],
        new_state_epoch: u64,
        new_backend_epoch: u64,
        new_root: [u8; 32],
        new_digest: [u8; 32],
    ) {
        assert_eq!(new_state_epoch, self.current_state_epoch + 1);
        for m in mutations {
            match m {
                SubtreeMutation::Upsert { smt_key, value } => {
                    self.current_kv.insert(*smt_key, value.clone());
                }
                SubtreeMutation::Delete { smt_key } => {
                    self.current_kv.remove(smt_key);
                }
            }
        }
        self.current_state_epoch = new_state_epoch;
        self.history.insert(
            (self.current_table_epoch, new_state_epoch),
            EpochSnapshotOracle {
                kv: self.current_kv.clone(),
                root: new_root,
                backend_epoch: new_backend_epoch,
                snapshot_digest: new_digest,
            },
        );
    }

    fn record_rebuild(
        &mut self,
        new_table_epoch: u64,
        kv: BTreeMap<[u8; 32], Vec<u8>>,
        root: [u8; 32],
        backend_epoch: u64,
        snapshot_digest: [u8; 32],
    ) {
        assert!(new_table_epoch > self.current_table_epoch);
        self.current_table_epoch = new_table_epoch;
        self.current_state_epoch = 0;
        self.current_kv = kv.clone();
        self.history.insert(
            (new_table_epoch, 0),
            EpochSnapshotOracle {
                kv,
                root,
                backend_epoch,
                snapshot_digest,
            },
        );
    }

    fn at(&self, table_epoch: u64, state_epoch: u64) -> &EpochSnapshotOracle {
        self.history
            .get(&(table_epoch, state_epoch))
            .expect("oracle missing committed epoch")
    }
}

async fn proxy_manifest(State(st): State<FaultProxyState>) -> Response {
    let req = axum::http::Request::builder()
        .uri("/pir/v1/manifest")
        .body(axum::body::Body::empty())
        .unwrap();
    use tower::ServiceExt as _;
    st.inner.router().oneshot(req).await.unwrap()
}

async fn proxy_snapshot(
    State(st): State<FaultProxyState>,
    Path((name, table_epoch, state_epoch)): Path<(String, u64, u64)>,
) -> Response {
    st.snapshot_hits.fetch_add(1, Ordering::SeqCst);
    let url_path = format!("/pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}");
    let req = axum::http::Request::builder()
        .uri(&url_path)
        .body(axum::body::Body::empty())
        .unwrap();
    use tower::ServiceExt as _;
    let resp = st.inner.router().oneshot(req).await.unwrap();
    if resp.status() == StatusCode::OK && st.take_fault_if(FaultMode::TruncateNextSnapshot) {
        use http_body_util::BodyExt as _;
        let mut bytes = resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        let new_len = bytes.len().saturating_sub(17);
        bytes.truncate(new_len);
        return (StatusCode::OK, bytes).into_response();
    }
    resp
}

async fn proxy_deltas(
    State(st): State<FaultProxyState>,
    Path((name, table_epoch, range)): Path<(String, u64, String)>,
) -> Response {
    st.delta_hits.fetch_add(1, Ordering::SeqCst);
    let url_path = format!("/pir/v1/tables/{name}/{table_epoch}/deltas/{range}");
    let req = axum::http::Request::builder()
        .uri(&url_path)
        .body(axum::body::Body::empty())
        .unwrap();
    use tower::ServiceExt as _;
    st.inner.router().oneshot(req).await.unwrap()
}

async fn proxy_query(
    State(st): State<FaultProxyState>,
    Path(name): Path<String>,
    body: Bytes,
) -> Response {
    st.query_hits.fetch_add(1, Ordering::SeqCst);
    if st.take_fault_if(FaultMode::Redirect307NextQuery) {
        let mut h = HeaderMap::new();
        h.insert(LOCATION, HeaderValue::from_static("/redirect-trap"));
        return (StatusCode::TEMPORARY_REDIRECT, h).into_response();
    }
    if st.take_fault_if(FaultMode::StallNextQuery) {
        st.stall_entered.notify_waiters();
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    let (status, headers, resp_body) = st.inner.dispatch_query_bytes(&name, &body);
    if status == StatusCode::OK && st.take_fault_if(FaultMode::TamperNextAnswer) {
        let mut ans = decode_subtree_answer(&resp_body).unwrap();
        ans.answer.parity_0[2] ^= 0x01;
        ans.answer.parity_1[2] ^= 0x01;
        let tampered = encode_subtree_answer(&ans).unwrap();
        return (StatusCode::OK, headers, tampered).into_response();
    }
    (status, headers, resp_body).into_response()
}

async fn proxy_ohttp_gateway(
    State(st): State<FaultProxyState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req = axum::http::Request::builder()
        .method("POST")
        .uri(PATH_OHTTP_GATEWAY)
        .header(
            CONTENT_TYPE,
            headers
                .get(CONTENT_TYPE)
                .cloned()
                .unwrap_or_else(|| HeaderValue::from_static(MEDIA_TYPE_OHTTP_REQ)),
        )
        .body(axum::body::Body::from(body))
        .unwrap();
    use tower::ServiceExt as _;
    st.inner.router().oneshot(req).await.unwrap()
}

async fn handle_redirect_trap(State(st): State<FaultProxyState>) -> StatusCode {
    st.redirect_trap_hits.fetch_add(1, Ordering::SeqCst);
    StatusCode::OK
}

#[derive(Clone)]
struct SimRelayState {
    gateway_url: String,
    http: reqwest::Client,
    relay_hits: Arc<AtomicUsize>,
    fault: Arc<Mutex<FaultMode>>,
}

async fn handle_sim_relay(
    State(st): State<SimRelayState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ct = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert_eq!(ct, MEDIA_TYPE_OHTTP_REQ);
    assert!(!body.windows(4).any(|w| w == b"PSQ1"));
    assert!(!body.windows(8).any(|w| w == b"accounts"));
    st.relay_hits.fetch_add(1, Ordering::SeqCst);

    let redirect = {
        let mut guard = st.fault.lock().expect("fault lock poisoned");
        if *guard == FaultMode::Redirect307NextQuery {
            *guard = FaultMode::None;
            true
        } else {
            false
        }
    };
    if redirect {
        let mut h = HeaderMap::new();
        h.insert(LOCATION, HeaderValue::from_static("/redirect-trap"));
        return (StatusCode::TEMPORARY_REDIRECT, h).into_response();
    }

    let resp = st
        .http
        .post(&st.gateway_url)
        .header(CONTENT_TYPE, MEDIA_TYPE_OHTTP_REQ)
        .header(ACCEPT, MEDIA_TYPE_OHTTP_RES)
        .body(body.to_vec())
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let out_bytes = resp.bytes().await.unwrap();
    let mut out_headers = HeaderMap::new();
    out_headers.insert(CONTENT_TYPE, HeaderValue::from_static(MEDIA_TYPE_OHTTP_RES));
    (status, out_headers, out_bytes).into_response()
}

fn pick_weighted(rng: &mut ChaCha20Rng, weights: &[u32; 7]) -> usize {
    let total: u32 = weights.iter().sum();
    let mut draw: u32 = rng.gen_range(0..total);
    for (idx, &w) in weights.iter().enumerate() {
        if draw < w {
            return idx;
        }
        draw -= w;
    }
    weights.len() - 1
}

fn random_mutations(rng: &mut ChaCha20Rng, keys: &[[u8; 32]]) -> Vec<SubtreeMutation> {
    let count: usize = rng.gen_range(0..=5);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let key = keys[rng.gen_range(0..26)]; // keep last 6 keys mostly absent
        if rng.gen_bool(0.75) {
            let mut val = vec![0u8; VALUE_SIZE];
            rng.fill(&mut val[..]);
            out.push(SubtreeMutation::Upsert {
                smt_key: key,
                value: val,
            });
        } else {
            out.push(SubtreeMutation::Delete { smt_key: key });
        }
    }
    out
}

async fn bootstrap_fresh(
    rpc_client: &PlinkoRpcClient,
    oracle: &PairedOracle,
    seed_counter: &mut u64,
    pin_digest: bool,
) -> SubtreeClient<MultiLevelClient, Blake3CompactSmt> {
    *seed_counter = seed_counter.wrapping_add(1);
    let mut seed = [0u8; 32];
    seed[..8].copy_from_slice(&seed_counter.to_le_bytes());
    let snap = oracle.at(oracle.current_table_epoch, oracle.current_state_epoch);
    rpc_client
        .bootstrap_table(
            "accounts",
            oracle.current_table_epoch,
            TrustedStateAnchor {
                state_epoch: oracle.current_state_epoch,
                root: snap.root,
            },
            TrustedMirrorAnchor {
                backend_epoch: snap.backend_epoch,
                snapshot_digest: pin_digest.then_some(snap.snapshot_digest),
            },
            Blake3CompactSmt::new(),
            &seed,
            1,
        )
        .await
        .unwrap()
}

async fn run_vopr_simulation(seed: u64, profile: SwarmProfile, steps: usize) {
    let mut rng = ChaCha20Rng::seed_from_u64(
        seed ^ ((profile as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );
    let keys = build_key_universe();

    // Seed initial table with 6 keys in bucket 0 (forces overflow from epoch 0) + 4 other keys.
    let mut initial_kv = BTreeMap::new();
    for (i, &k) in keys
        .iter()
        .take(6)
        .chain(keys.iter().skip(10).take(4))
        .enumerate()
    {
        initial_kv.insert(k, vec![(i as u8).wrapping_add(0x11); VALUE_SIZE]);
    }
    let initial_entries: Vec<([u8; 32], Vec<u8>)> =
        initial_kv.iter().map(|(k, v)| (*k, v.clone())).collect();
    let (table, params) = make_table(1, initial_entries);
    let mut oracle = PairedOracle::new(
        1,
        initial_kv,
        table.root(),
        table.backend_epoch(),
        table.snapshot_digest(),
    );

    let retention = RetentionConfig {
        max_delta_epochs: 5,
        max_query_window_epochs: 3,
        max_retained_snapshots: 2,
    };
    let handle = TableHandle::new("accounts", table, params, retention).unwrap();
    let gateway = OhttpGateway::derive(7, &[0x5Eu8; 32]).unwrap();
    let pinned_keys = gateway.encoded_key_configs().to_vec();
    let inner_server = PlinkoRpcServer::new().with_ohttp(gateway);
    inner_server.register_table(handle.clone()).unwrap();

    let fault = Arc::new(Mutex::new(FaultMode::None));
    let stall_entered = Arc::new(Notify::new());
    let snapshot_hits = Arc::new(AtomicUsize::new(0));
    let delta_hits = Arc::new(AtomicUsize::new(0));
    let query_hits = Arc::new(AtomicUsize::new(0));
    let redirect_trap_hits = Arc::new(AtomicUsize::new(0));
    let relay_hits = Arc::new(AtomicUsize::new(0));

    let proxy_state = FaultProxyState {
        inner: inner_server,
        fault: Arc::clone(&fault),
        stall_entered: Arc::clone(&stall_entered),
        snapshot_hits: Arc::clone(&snapshot_hits),
        delta_hits: Arc::clone(&delta_hits),
        query_hits: Arc::clone(&query_hits),
        redirect_trap_hits: Arc::clone(&redirect_trap_hits),
    };
    let origin_router = Router::new()
        .route("/pir/v1/manifest", get(proxy_manifest))
        .route(
            "/pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}",
            get(proxy_snapshot),
        )
        .route(
            "/pir/v1/tables/{name}/{table_epoch}/deltas/{range}",
            get(proxy_deltas),
        )
        .route("/pir/v1/tables/{name}/query", post(proxy_query))
        .route(PATH_OHTTP_GATEWAY, post(proxy_ohttp_gateway))
        .route("/redirect-trap", post(handle_redirect_trap))
        .with_state(proxy_state.clone());
    let origin_addr = spawn_router(origin_router).await;
    let origin_url = format!("http://{origin_addr}");

    let relay_router = Router::new()
        .route("/relay", post(handle_sim_relay))
        .route(
            "/redirect-trap",
            post({
                let hits = Arc::clone(&redirect_trap_hits);
                move || {
                    let hits = Arc::clone(&hits);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        StatusCode::OK
                    }
                }
            }),
        )
        .with_state(SimRelayState {
            gateway_url: format!("{origin_url}{PATH_OHTTP_GATEWAY}"),
            http: reqwest::Client::new(),
            relay_hits: Arc::clone(&relay_hits),
            fault: Arc::clone(&fault),
        });
    let relay_addr = spawn_router(relay_router).await;
    let relay_url = format!("http://{relay_addr}/relay");

    let direct_rpc = PlinkoRpcClient::new(ClientConfig::direct(&origin_url)).unwrap();
    let ohttp_rpc = PlinkoRpcClient::new(
        ClientConfig::with_pinned_ohttp(&origin_url, &relay_url, pinned_keys)
            .with_insecure_http_relay_for_tests(true),
    )
    .unwrap();

    let mut seed_counter: u64 = seed.wrapping_mul(31);
    let mut pir = bootstrap_fresh(&ohttp_rpc, &oracle, &mut seed_counter, true).await;
    let weights = profile.weights();

    for step in 0..steps {
        let action = pick_weighted(&mut rng, &weights);
        let ctx = format!("seed={seed} profile={profile:?} step={step} action={action}");
        match action {
            0 => {
                // apply_batch and verify independent from-scratch SMT root parity
                // against the paired KV oracle before recording the committed epoch.
                let muts = random_mutations(&mut rng, &keys);
                let mut expected_kv = oracle.current_kv.clone();
                for m in &muts {
                    match m {
                        SubtreeMutation::Upsert { smt_key, value } => {
                            expected_kv.insert(*smt_key, value.clone());
                        }
                        SubtreeMutation::Delete { smt_key } => {
                            expected_kv.remove(smt_key);
                        }
                    }
                }
                let expected_entries: Vec<([u8; 32], Vec<u8>)> =
                    expected_kv.iter().map(|(k, v)| (*k, v.clone())).collect();
                let (ref_table, _) = make_table(oracle.current_table_epoch, expected_entries);
                let expected_root = ref_table.root();

                let upd = handle.apply_batch(&muts).expect(&ctx);
                assert_eq!(handle.current_root(), expected_root, "{ctx}: root mismatch");
                oracle.record_batch(
                    &muts,
                    upd.to_state_epoch,
                    upd.to_backend_epoch,
                    expected_root,
                    handle.snapshot_digest(),
                );
                assert_eq!(handle.state_epoch(), oracle.current_state_epoch, "{ctx}");
                assert_eq!(handle.table_epoch(), oracle.current_table_epoch, "{ctx}");
                assert_committed_kv_matches_oracle(
                    &handle,
                    &oracle.current_kv,
                    oracle.current_table_epoch,
                    oracle.current_state_epoch,
                    &ctx,
                );
            }
            1 => {
                // Online PIR query (randomly Direct or OHTTP) checked against paired oracle
                // at `pir.state_epoch()`, including lagged epochs inside query window.
                let key = keys[rng.gen_range(0..keys.len())];
                let use_ohttp = rng.gen_bool(0.5);
                let rpc = if use_ohttp { &ohttp_rpc } else { &direct_rpc };
                let client_te = pir.spec().table_epoch;
                let client_se = pir.state_epoch();
                let in_window = client_te == oracle.current_table_epoch
                    && oracle.current_state_epoch >= client_se
                    && (oracle.current_state_epoch - client_se)
                        <= retention.max_query_window_epochs as u64;

                let res = rpc.query_key(&mut pir, "accounts", &key, &mut rng).await;
                assert_eq!(
                    pir.queries_in_flight(),
                    0,
                    "{ctx}: leaked QueryInFlight after query_key"
                );
                if in_window {
                    let expected = oracle.at(client_te, client_se).kv.get(&key).cloned();
                    match res {
                        Ok(got) => assert_eq!(got, expected, "{ctx} key={key:02x?}"),
                        Err(ClientError::SubtreeClient(SubtreeClientError::Backend(
                            MultiLevelError::BackupExhausted { .. },
                        ))) => {
                            // Backup hints exhausted after many queries: re-bootstrap cleanly.
                            pir = bootstrap_fresh(rpc, &oracle, &mut seed_counter, true).await;
                        }
                        Err(other) => panic!("{ctx}: unexpected in-window query error: {other}"),
                    }
                } else {
                    assert!(
                        matches!(res, Err(ClientError::QueryEpochExpired { .. })),
                        "{ctx}: expected QueryEpochExpired, got {res:?}"
                    );
                }
            }
            2 => {
                // Delta sync (or 410 Gone eviction -> re-bootstrap).
                let client_te = pir.spec().table_epoch;
                let client_se = pir.state_epoch();
                if client_te == oracle.current_table_epoch
                    && client_se == oracle.current_state_epoch
                {
                    let empty = direct_rpc
                        .fetch_deltas("accounts", client_te, client_se, client_se)
                        .await
                        .expect(&ctx);
                    assert!(empty.is_empty(), "{ctx}");
                    continue;
                }
                let oldest = oracle
                    .current_state_epoch
                    .saturating_sub(retention.max_delta_epochs as u64);
                let can_sync = client_te == oracle.current_table_epoch && client_se >= oldest;
                if can_sync {
                    let steps_vec: Vec<(TrustedStateAnchor, u64)> = ((client_se + 1)
                        ..=oracle.current_state_epoch)
                        .map(|ep| {
                            let snap = oracle.at(client_te, ep);
                            (
                                TrustedStateAnchor {
                                    state_epoch: ep,
                                    root: snap.root,
                                },
                                snap.backend_epoch,
                            )
                        })
                        .collect();
                    // Occasionally probe tampered out-of-band root rejection first.
                    if rng.gen_bool(0.25) {
                        let mut bad_steps = steps_vec.clone();
                        bad_steps[0].0.root[0] ^= 0xFF;
                        let bad_res = direct_rpc
                            .sync_deltas(&mut pir, "accounts", &bad_steps, 1)
                            .await;
                        assert!(bad_res.is_err(), "{ctx}: tampered root must fail");
                        assert_eq!(pir.state_epoch(), client_se, "{ctx}: state mutated on err");
                    }
                    let applied = direct_rpc
                        .sync_deltas(&mut pir, "accounts", &steps_vec, 1)
                        .await
                        .expect(&ctx);
                    assert_eq!(applied, steps_vec.len(), "{ctx}");
                    assert_eq!(pir.state_epoch(), oracle.current_state_epoch, "{ctx}");
                    assert_eq!(
                        pir.root(),
                        oracle
                            .at(oracle.current_table_epoch, oracle.current_state_epoch)
                            .root,
                        "{ctx}"
                    );
                } else {
                    let evicted = direct_rpc
                        .fetch_deltas(
                            "accounts",
                            client_te,
                            client_se,
                            oracle.current_state_epoch.max(client_se + 1),
                        )
                        .await;
                    assert!(
                        matches!(evicted, Err(ClientError::DeltaWindowEvicted { .. })),
                        "{ctx}: expected DeltaWindowEvicted, got {evicted:?}"
                    );
                    pir = bootstrap_fresh(&ohttp_rpc, &oracle, &mut seed_counter, true).await;
                }
            }
            3 => {
                // Rebuild with strict table_epoch monotonicity check (also test negative reuse).
                let same_te = oracle.current_table_epoch;
                let (bad_t, bad_p) = make_table(same_te, vec![]);
                assert_eq!(
                    handle.rebuild(bad_t, bad_p).unwrap_err(),
                    StoreError::TableEpochNotAdvanced {
                        previous: same_te,
                        got: same_te,
                    },
                    "{ctx}"
                );

                let next_te = same_te + 1;
                let mut new_kv = BTreeMap::new();
                for &k in &keys[..16] {
                    if rng.gen_bool(0.5) {
                        let mut v = vec![0u8; VALUE_SIZE];
                        rng.fill(&mut v[..]);
                        new_kv.insert(k, v);
                    }
                }
                let entries: Vec<([u8; 32], Vec<u8>)> =
                    new_kv.iter().map(|(k, v)| (*k, v.clone())).collect();
                let (new_t, new_p) = make_table(next_te, entries);
                let new_root = new_t.root();
                let new_be = new_t.backend_epoch();
                let new_digest = new_t.snapshot_digest();
                handle.rebuild(new_t, new_p).expect(&ctx);
                oracle.record_rebuild(next_te, new_kv, new_root, new_be, new_digest);
                assert_committed_kv_matches_oracle(
                    &handle,
                    &oracle.current_kv,
                    oracle.current_table_epoch,
                    oracle.current_state_epoch,
                    &ctx,
                );
            }
            4 => {
                // Fault: mid-flight cancellation AFTER proxy acknowledges entering stall.
                // Must leave NO stuck QueryInFlight reservation; checkpoint and follow-up
                // lookup on the SAME client must succeed cleanly.
                let mut cancel_pir =
                    bootstrap_fresh(&direct_rpc, &oracle, &mut seed_counter, true).await;
                let key = keys[rng.gen_range(0..keys.len())];
                let entered = stall_entered.notified();
                tokio::pin!(entered);
                entered.as_mut().enable();
                proxy_state.set_fault(FaultMode::StallNextQuery);

                {
                    let query_fut =
                        direct_rpc.query_key(&mut cancel_pir, "accounts", &key, &mut rng);
                    tokio::pin!(query_fut);
                    tokio::select! {
                        res = &mut query_fut => {
                            panic!("{ctx}: stalled query unexpectedly completed before cancel: {res:?}");
                        }
                        ack = tokio::time::timeout(Duration::from_secs(2), entered.as_mut()) => {
                            assert!(ack.is_ok(), "{ctx}: proxy never entered stall before cancel");
                        }
                    }
                }
                proxy_state.set_fault(FaultMode::None);

                assert_eq!(
                    cancel_pir.queries_in_flight(),
                    0,
                    "{ctx}: leaked QueryInFlight after mid-flight cancel"
                );
                assert!(
                    cancel_pir.to_bytes().is_ok(),
                    "{ctx}: checkpoint failed after cancel (leaked QueryInFlight)"
                );
                let got = direct_rpc
                    .query_key(&mut cancel_pir, "accounts", &key, &mut rng)
                    .await
                    .unwrap_or_else(|e| {
                        panic!("{ctx}: post-cancel query failed on same client: {e}")
                    });
                assert_eq!(
                    cancel_pir.queries_in_flight(),
                    0,
                    "{ctx}: leaked QueryInFlight after post-cancel lookup"
                );
                let exp = oracle
                    .at(oracle.current_table_epoch, oracle.current_state_epoch)
                    .kv
                    .get(&key)
                    .cloned();
                assert_eq!(got, exp, "{ctx}: post-cancel query mismatch");
            }
            5 => {
                // Fault: either 307 redirect (must strictly observe 307 and never follow)
                // or truncated snapshot stream.
                if rng.gen_bool(0.5) {
                    let mut redir_pir =
                        bootstrap_fresh(&direct_rpc, &oracle, &mut seed_counter, true).await;
                    proxy_state.set_fault(FaultMode::Redirect307NextQuery);
                    let key = keys[rng.gen_range(0..keys.len())];
                    let rpc = if rng.gen_bool(0.5) {
                        &ohttp_rpc
                    } else {
                        &direct_rpc
                    };
                    let err = rpc
                        .query_key(&mut redir_pir, "accounts", &key, &mut rng)
                        .await
                        .unwrap_err();
                    assert!(
                        matches!(err, ClientError::HttpStatus { status: 307, .. }),
                        "{ctx}: expected HTTP 307, got {err:?}"
                    );
                    assert_eq!(
                        redir_pir.queries_in_flight(),
                        0,
                        "{ctx}: leaked QueryInFlight after HTTP 307"
                    );
                    assert_eq!(
                        redirect_trap_hits.load(Ordering::SeqCst),
                        0,
                        "{ctx}: query client followed 307 redirect!"
                    );
                    proxy_state.set_fault(FaultMode::None);
                } else {
                    proxy_state.set_fault(FaultMode::TruncateNextSnapshot);
                    let snap = oracle.at(oracle.current_table_epoch, oracle.current_state_epoch);
                    let trunc_res = direct_rpc
                        .bootstrap_table(
                            "accounts",
                            oracle.current_table_epoch,
                            TrustedStateAnchor {
                                state_epoch: oracle.current_state_epoch,
                                root: snap.root,
                            },
                            TrustedMirrorAnchor {
                                backend_epoch: snap.backend_epoch,
                                snapshot_digest: Some(snap.snapshot_digest),
                            },
                            Blake3CompactSmt::new(),
                            &[0xEEu8; 32],
                            1,
                        )
                        .await;
                    assert!(
                        matches!(trunc_res, Err(ClientError::MirrorMismatch(_))),
                        "{ctx}: truncated snapshot must fail with MirrorMismatch"
                    );
                    proxy_state.set_fault(FaultMode::None);
                }
            }
            6 => {
                // Fault: bit-flipped answer -> ClientPoisoned invariant check:
                // 0 auto-retries, 0 auto-re-HintInit, 0 network calls after poison.
                // Ensure the client is in-window AND holds a full fresh backup budget
                // (64 per level, well above worst-case `1 + containing.len()` PromoteOut
                // refresh cost) before arming the tampering fault so every poison trial
                // reaches bucket verification and asserts `PoisonedVerification`.
                if pir.spec().table_epoch != oracle.current_table_epoch
                    || oracle.current_state_epoch.saturating_sub(pir.state_epoch())
                        > retention.max_query_window_epochs as u64
                    || pir.remaining_queries() < 64
                {
                    pir = bootstrap_fresh(&direct_rpc, &oracle, &mut seed_counter, true).await;
                }
                assert_eq!(
                    pir.remaining_queries(),
                    64,
                    "{ctx}: poison trial requires full fresh backup budget"
                );
                let q_before = query_hits.load(Ordering::SeqCst);
                let s_before = snapshot_hits.load(Ordering::SeqCst);
                let d_before = delta_hits.load(Ordering::SeqCst);
                proxy_state.set_fault(FaultMode::TamperNextAnswer);
                let key = keys[rng.gen_range(0..keys.len())];
                let res = direct_rpc
                    .query_key(&mut pir, "accounts", &key, &mut rng)
                    .await;
                proxy_state.set_fault(FaultMode::None);
                assert!(
                    matches!(res, Err(ClientError::PoisonedVerification(_))),
                    "{ctx}: expected PoisonedVerification, got {res:?}"
                );
                assert_eq!(
                    pir.queries_in_flight(),
                    0,
                    "{ctx}: leaked QueryInFlight after poison"
                );
                assert!(pir.is_poisoned(), "{ctx}");
                assert_eq!(query_hits.load(Ordering::SeqCst), q_before + 1, "{ctx}");
                assert_eq!(snapshot_hits.load(Ordering::SeqCst), s_before, "{ctx}");

                // Follow-up query and delta sync MUST fail locally with zero network I/O.
                assert!(matches!(
                    direct_rpc
                        .query_key(&mut pir, "accounts", &key, &mut rng)
                        .await,
                    Err(ClientError::Poisoned)
                ));
                let next_ep = pir.state_epoch() + 1;
                assert!(matches!(
                    direct_rpc
                        .sync_deltas(
                            &mut pir,
                            "accounts",
                            &[(
                                TrustedStateAnchor {
                                    state_epoch: next_ep,
                                    root: [0u8; 32],
                                },
                                1,
                            )],
                            1,
                        )
                        .await,
                    Err(ClientError::Poisoned)
                ));
                assert_eq!(pir.queries_in_flight(), 0, "{ctx}");
                assert_eq!(query_hits.load(Ordering::SeqCst), q_before + 1, "{ctx}");
                assert_eq!(snapshot_hits.load(Ordering::SeqCst), s_before, "{ctx}");
                assert_eq!(delta_hits.load(Ordering::SeqCst), d_before, "{ctx}");

                // Explicit operator recovery with rotated seed.
                pir = bootstrap_fresh(&ohttp_rpc, &oracle, &mut seed_counter, true).await;
                assert!(!pir.is_poisoned(), "{ctx}");
            }
            _ => unreachable!(),
        }

        // Cross-check manifest stays encodable and omits SMT roots.
        if step % 15 == 0 {
            let manifest = direct_rpc.fetch_manifest().await.expect(&ctx);
            assert_eq!(manifest.tables.len(), 1, "{ctx}");
            assert_eq!(
                manifest.tables[0].spec.table_epoch, oracle.current_table_epoch,
                "{ctx}"
            );
            assert_eq!(
                manifest.tables[0].state_epoch, oracle.current_state_epoch,
                "{ctx}"
            );
        }
    }

    assert_eq!(redirect_trap_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn vopr_swarm_deterministic_simulation() {
    let seeds: Vec<u64> = match std::env::var("PLINKO_VOPR_SEED") {
        Ok(raw) => vec![raw.parse::<u64>().expect("PLINKO_VOPR_SEED must be u64")],
        Err(_) => vec![0x2026_1129, 0xCAFE_BABE, 0xDEAD_BEEF],
    };
    let profiles = [
        SwarmProfile::Balanced,
        SwarmProfile::ChurnHeavy,
        SwarmProfile::FaultHeavy,
    ];
    for &seed in &seeds {
        for profile in profiles {
            run_vopr_simulation(seed, profile, 40).await;
        }
    }
}

#[test]
fn vopr_multipage_cow_page_sharing() {
    // cut_depth = 12 => 4096 buckets * 226 B = 925,696 B => 4 CoW pages of 256 KiB.
    const MULTIPAGE_CUT_DEPTH: u8 = 12;
    let mut rng = ChaCha20Rng::seed_from_u64(0xC0FF_EE01);

    let mut page0_keys = Vec::new();
    for i in 0u8..8 {
        let mut k = [0u8; 32];
        k[0] = 0x00;
        k[1] = i << 4;
        k[31] = i + 1;
        page0_keys.push(k);
    }
    let mut high_page_keys = Vec::new();
    for i in 0u8..8 {
        let mut k = [0u8; 32];
        k[0] = 0xF0;
        k[1] = i << 4;
        k[31] = 0x80 + i;
        high_page_keys.push(k);
    }

    let mut expected_kv = BTreeMap::new();
    for &k in page0_keys.iter().chain(high_page_keys.iter()) {
        let mut v = vec![0u8; VALUE_SIZE];
        rng.fill(&mut v[..]);
        expected_kv.insert(k, v);
    }
    let init_entries: Vec<([u8; 32], Vec<u8>)> =
        expected_kv.iter().map(|(k, v)| (*k, v.clone())).collect();
    let (table, params) = make_table_with_cut_depth(MULTIPAGE_CUT_DEPTH, 1, init_entries);
    let handle = TableHandle::new(
        "multipage",
        table,
        params,
        RetentionConfig {
            max_delta_epochs: 16,
            max_query_window_epochs: 8,
            max_retained_snapshots: 8,
        },
    )
    .unwrap();

    let initial_snap = handle.snapshot(1, 0).unwrap();
    assert!(
        initial_snap.pages.len() >= 2,
        "multipage fixture must span at least 2 CoW pages, got {}",
        initial_snap.pages.len()
    );

    for step in 0..10 {
        let prev = handle.snapshot(1, step).unwrap();
        let target_key = page0_keys[rng.gen_range(0..page0_keys.len())];
        let mutation = if rng.gen_bool(0.25) {
            expected_kv.remove(&target_key);
            SubtreeMutation::Delete {
                smt_key: target_key,
            }
        } else {
            let mut v = vec![0u8; VALUE_SIZE];
            rng.fill(&mut v[..]);
            expected_kv.insert(target_key, v.clone());
            SubtreeMutation::Upsert {
                smt_key: target_key,
                value: v,
            }
        };
        let upd = handle.apply_batch(&[mutation]).unwrap();
        let next = handle.snapshot(1, upd.to_state_epoch).unwrap();

        assert_eq!(prev.pages.len(), next.pages.len());
        assert!(
            !Arc::ptr_eq(&prev.pages[0], &next.pages[0]),
            "step={step}: modified page 0 must be copy-on-write replaced"
        );
        for page_idx in 1..prev.pages.len() {
            assert!(
                Arc::ptr_eq(&prev.pages[page_idx], &next.pages[page_idx]),
                "step={step}: untouched page {page_idx} must share Arc across sparse page-0 update"
            );
        }
        assert_committed_kv_matches_oracle(
            &handle,
            &expected_kv,
            1,
            upd.to_state_epoch,
            &format!("multipage step={step}"),
        );
    }
}

#[tokio::test]
async fn negative_space_exact_boundaries() {
    // 1. Empty PSD1 byte cap boundary: 9 (fail), 10 (pass), 11 (pass).
    let (table0, params0) = make_table(1, vec![]);
    let h9 = TableHandle::new(
        "b",
        table0.clone(),
        params0.clone(),
        RetentionConfig::default(),
    )
    .unwrap()
    .with_max_delta_stream_bytes(9);
    assert!(matches!(
        h9.deltas_wire(1, 0, 0),
        Err(plinko_rpc::DeltaLookupError::ResponseTooLarge { max_bytes: 9 })
    ));
    let h10 = TableHandle::new(
        "b",
        table0.clone(),
        params0.clone(),
        RetentionConfig::default(),
    )
    .unwrap()
    .with_max_delta_stream_bytes(10);
    assert_eq!(h10.deltas_wire(1, 0, 0).unwrap().len(), 10);
    let h11 = TableHandle::new("b", table0, params0, RetentionConfig::default())
        .unwrap()
        .with_max_delta_stream_bytes(11);
    assert_eq!(h11.deltas_wire(1, 0, 0).unwrap().len(), 10);

    // 2. Non-empty PSD1 exact byte cap boundary: exact - 1 (fail), exact (pass), exact + 1 (pass).
    let mut k0 = [0u8; 32];
    k0[31] = 1;
    let (t_delta, p_delta) = make_table(1, vec![(k0, vec![0x11; VALUE_SIZE])]);
    let h_delta = TableHandle::new("d", t_delta, p_delta, RetentionConfig::default()).unwrap();
    h_delta
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0x22; VALUE_SIZE],
        }])
        .unwrap();
    let exact_len = h_delta.deltas_wire(1, 0, 1).unwrap().len();

    let h_delta_minus = h_delta.clone().with_max_delta_stream_bytes(exact_len - 1);
    assert!(matches!(
        h_delta_minus.deltas_wire(1, 0, 1),
        Err(plinko_rpc::DeltaLookupError::ResponseTooLarge { .. })
    ));
    let h_delta_exact = h_delta.clone().with_max_delta_stream_bytes(exact_len);
    assert_eq!(h_delta_exact.deltas_wire(1, 0, 1).unwrap().len(), exact_len);
    let h_delta_plus = h_delta.with_max_delta_stream_bytes(exact_len + 1);
    assert_eq!(h_delta_plus.deltas_wire(1, 0, 1).unwrap().len(), exact_len);

    // 3. Snapshot header exact byte boundary on apply_batch and rebuild using
    //    isolated fixtures: L - 1 (atomic reject), L (pass), L + 1 (pass).
    let mut fill_entries = Vec::new();
    for i in 0u8..4 {
        let mut k = [0u8; 32];
        k[31] = i + 1;
        fill_entries.push((k, vec![0x30 + i; VALUE_SIZE]));
    }
    let (t_base, p_base) = make_table(1, fill_entries.clone());
    let base_hdr_len = TableHandle::new("ov", t_base, p_base, RetentionConfig::default())
        .unwrap()
        .snapshot(1, 0)
        .unwrap()
        .header
        .len();
    let exact_1_ov_hdr_len = base_hdr_len + 32 + VALUE_SIZE;
    let mut k_ov = [0u8; 32];
    k_ov[31] = 5;
    let mut ov_entries = fill_entries.clone();
    ov_entries.push((k_ov, vec![0x99; VALUE_SIZE]));

    for (cap, should_accept) in [
        (exact_1_ov_hdr_len - 1, false),
        (exact_1_ov_hdr_len, true),
        (exact_1_ov_hdr_len + 1, true),
    ] {
        // Isolated apply_batch fixture.
        let (t_b, p_b) = make_table(1, fill_entries.clone());
        let h_b = TableHandle::new("ov_batch", t_b, p_b, RetentionConfig::default())
            .unwrap()
            .with_max_snapshot_header_bytes(cap);
        let batch_res = h_b.apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k_ov,
            value: vec![0x99; VALUE_SIZE],
        }]);
        if should_accept {
            batch_res.unwrap_or_else(|e| panic!("apply_batch cap={cap} should pass: {e:?}"));
            assert_eq!(h_b.state_epoch(), 1);
            assert_eq!(h_b.snapshot(1, 1).unwrap().header.len(), exact_1_ov_hdr_len);
        } else {
            assert!(matches!(
                batch_res,
                Err(StoreError::Wire(WireError::BudgetExceeded(_)))
            ));
            assert_eq!(h_b.state_epoch(), 0);
        }

        // Isolated rebuild fixture.
        let (t_r0, p_r0) = make_table(1, fill_entries.clone());
        let h_r = TableHandle::new("ov_rebuild", t_r0, p_r0, RetentionConfig::default())
            .unwrap()
            .with_max_snapshot_header_bytes(cap);
        let (t_r1, p_r1) = make_table(2, ov_entries.clone());
        let reb_res = h_r.rebuild(t_r1, p_r1);
        if should_accept {
            reb_res.unwrap_or_else(|e| panic!("rebuild cap={cap} should pass: {e:?}"));
            assert_eq!(h_r.table_epoch(), 2);
            assert_eq!(h_r.snapshot(2, 0).unwrap().header.len(), exact_1_ov_hdr_len);
        } else {
            assert!(matches!(
                reb_res,
                Err(StoreError::Wire(WireError::BudgetExceeded(_)))
            ));
            assert_eq!(h_r.table_epoch(), 1);
        }
    }

    // 4. Query window and delta retention exact boundaries (window = 2, delta = 3),
    //    covering limit - 1, limit, and limit + 1 for both.
    let (t_win, p_win) = make_table(1, vec![(k0, vec![0x01; VALUE_SIZE])]);
    let root0 = t_win.root();
    let digest0 = t_win.snapshot_digest();
    let h_win = TableHandle::new(
        "win",
        t_win,
        p_win.clone(),
        RetentionConfig {
            max_delta_epochs: 3,
            max_query_window_epochs: 2,
            max_retained_snapshots: 2,
        },
    )
    .unwrap();
    let srv = PlinkoRpcServer::new();
    srv.register_table(h_win.clone()).unwrap();
    let addr = spawn_router(srv.router()).await;
    let url = format!("http://{addr}");
    let rpc = PlinkoRpcClient::new(ClientConfig::direct(&url)).unwrap();
    let mut pir0 = rpc
        .bootstrap_table(
            "win",
            1,
            TrustedStateAnchor {
                state_epoch: 0,
                root: root0,
            },
            TrustedMirrorAnchor {
                backend_epoch: 0,
                snapshot_digest: Some(digest0),
            },
            Blake3CompactSmt::new(),
            &[0x12u8; 32],
            0, // also exercises threads == 0 == threads == 1 equivalence!
        )
        .await
        .unwrap();

    // Advance 1 epoch -> lag 1 (window - 1 = 1/2) -> succeeds.
    let mut rng = ChaCha20Rng::seed_from_u64(0x9999);
    h_win
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0x02; VALUE_SIZE],
        }])
        .unwrap();
    assert_eq!(
        rpc.query_key(&mut pir0, "win", &k0, &mut rng)
            .await
            .unwrap(),
        Some(vec![0x01; VALUE_SIZE])
    );

    // Advance 2nd epoch -> lag 2 (exact window boundary 2/2) -> succeeds.
    h_win
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0x03; VALUE_SIZE],
        }])
        .unwrap();
    assert_eq!(
        rpc.query_key(&mut pir0, "win", &k0, &mut rng)
            .await
            .unwrap(),
        Some(vec![0x01; VALUE_SIZE])
    );

    // Advance 3rd epoch -> lag 3 (window + 1) -> 410 Gone, while delta spans
    // 2 (delta_window - 1) and 3 (exact delta_window) at head epoch 3 both succeed.
    h_win
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0x04; VALUE_SIZE],
        }])
        .unwrap();
    assert!(matches!(
        rpc.query_key(&mut pir0, "win", &k0, &mut rng).await,
        Err(ClientError::QueryEpochExpired {
            current_table_epoch: Some(1),
            current_state_epoch: Some(3),
        })
    ));
    assert_eq!(pir0.queries_in_flight(), 0);
    assert_eq!(rpc.fetch_deltas("win", 1, 1, 3).await.unwrap().len(), 2);
    assert_eq!(rpc.fetch_deltas("win", 1, 0, 3).await.unwrap().len(), 3);

    // Advance 4th epoch -> span 4 (delta_window + 1) evicted -> 410 Gone.
    h_win
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0x05; VALUE_SIZE],
        }])
        .unwrap();
    assert!(matches!(
        rpc.fetch_deltas("win", 1, 0, 4).await,
        Err(ClientError::DeltaWindowEvicted {
            oldest_delta_from_epoch: Some(1),
            ..
        })
    ));
    assert_eq!(rpc.fetch_deltas("win", 1, 1, 4).await.unwrap().len(), 3);

    // 5. HintInit memory budget exact threshold for threads=0 vs threads=1:
    //    compute independent 1-worker peak L from `p_win` and require reject at L - 1
    //    and accept at both L and L + 1 for each worker count (and reject for threads=2 at L).
    let max_block = p_win.levels.iter().map(|s| s.block_size).max().unwrap();
    let superblock_bytes = max_block * p_win.record_size;
    let pending_buf_bytes =
        ((DEFAULT_STREAM_CHUNK_BYTES / superblock_bytes).max(1)) * superblock_bytes;
    let word_bytes = p_win.record_size.div_ceil(8) * 8;
    let level_total: usize = p_win
        .levels
        .iter()
        .map(|s| {
            let slots = s.num_primary + 2 * s.num_backup;
            let accum = slots * word_bytes;
            let final_parities = slots * p_win.record_size;
            let meta = s.num_primary * 9 + s.num_backup * 4;
            accum + final_parities + meta
        })
        .sum();
    let hint_threshold_l = p_win.num_entries * 32 + pending_buf_bytes + level_total;

    let anchor_state = TrustedStateAnchor {
        state_epoch: 4,
        root: h_win.current_root(),
    };
    let anchor_mirror = TrustedMirrorAnchor {
        backend_epoch: h_win.backend_epoch(),
        snapshot_digest: Some(h_win.snapshot_digest()),
    };

    for threads in [0usize, 1usize] {
        for (budget, should_accept) in [
            (hint_threshold_l - 1, false),
            (hint_threshold_l, true),
            (hint_threshold_l + 1, true),
        ] {
            let budgeted_rpc =
                PlinkoRpcClient::new(ClientConfig::direct(&url).with_max_hint_init_bytes(budget))
                    .unwrap();
            let res = budgeted_rpc
                .bootstrap_table(
                    "win",
                    1,
                    anchor_state,
                    anchor_mirror,
                    Blake3CompactSmt::new(),
                    &[0x34u8; 32],
                    threads,
                )
                .await;
            if should_accept {
                let c = res.unwrap_or_else(|e| {
                    panic!("threads={threads} budget={budget} should pass: {e}")
                });
                assert_eq!(c.state_epoch(), 4);
            } else {
                let err = res
                    .err()
                    .unwrap_or_else(|| panic!("threads={threads} budget={budget} must reject"));
                assert!(matches!(
                    err,
                    ClientError::Wire(WireError::BudgetExceeded(_))
                ));
            }
        }
    }

    // Sanity check: 2 workers allocate extra per-worker accumulators and MUST reject at L.
    let two_worker_rpc =
        PlinkoRpcClient::new(ClientConfig::direct(&url).with_max_hint_init_bytes(hint_threshold_l))
            .unwrap();
    let two_worker_err = two_worker_rpc
        .bootstrap_table(
            "win",
            1,
            anchor_state,
            anchor_mirror,
            Blake3CompactSmt::new(),
            &[0x34u8; 32],
            2,
        )
        .await
        .err()
        .expect("threads=2 must exceed 1-worker threshold L");
    assert!(matches!(
        two_worker_err,
        ClientError::Wire(WireError::BudgetExceeded(_))
    ));
}

#[test]
fn wire_and_bhttp_mutation_never_panics() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xF00D_CAFE_1234_5678);
    let mut k0 = [0u8; 32];
    k0[31] = 1;
    let (table, params) = make_table(1, vec![(k0, vec![0xAA; VALUE_SIZE])]);
    let spec_bytes = encode_table_spec(table.spec()).unwrap();
    let handle = TableHandle::new(
        "accounts",
        table,
        params.clone(),
        RetentionConfig::default(),
    )
    .unwrap();
    let upd = handle
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0xBB; VALUE_SIZE],
        }])
        .unwrap();
    let upd_bytes = encode_epoch_update(&upd).unwrap();
    let stream_bytes = encode_delta_stream(std::slice::from_ref(&upd)).unwrap();
    let snap = handle.snapshot(1, 1).unwrap();
    let hdr_bytes = snap.header.to_vec();

    let server = PlinkoRpcServer::new();
    server.register_table(handle.clone()).unwrap();
    let manifest_bytes = server
        .manifest("/pir/v1/ohttp-keys", "/pir/v1/ohttp")
        .encode()
        .unwrap();

    // Build a valid query + answer pair for mutation testing.
    let decoded_hdr = SubtreeSnapshotHeader::decode(&hdr_bytes).unwrap();
    let mut db = Vec::with_capacity(snap.database_len);
    for p in snap.pages.iter() {
        db.extend_from_slice(p);
    }
    let mut builder = VerifiedSubtreeHintBuilder::new(
        decoded_hdr.spec.clone(),
        params.clone(),
        &[0x42u8; 32],
        1,
        Blake3CompactSmt::new(),
        handle.current_root(),
        Some(handle.snapshot_digest()),
        1,
        handle.backend_epoch(),
        BTreeMap::new(),
    )
    .unwrap();
    builder.push_bytes(&db).unwrap();
    let mut pir = builder.finish().unwrap();
    let (q, mut pending) = match pir.prepare_lookup(&k0, &mut rng).unwrap() {
        plinko::subtree::SubtreeLookupPlan::Query { query, pending } => (query, pending),
        plinko::subtree::SubtreeLookupPlan::Local(_) => panic!("expected query"),
    };
    let ans = handle.answer_query(&q).unwrap();
    pir.cancel_unsent_lookup(&mut pending).unwrap();

    let mlq_bytes = encode_multilevel_query(&q.query).unwrap();
    let mla_bytes = encode_multilevel_answer(&ans.answer).unwrap();
    let sq_bytes = encode_subtree_query(&q).unwrap();
    let sa_bytes = encode_subtree_answer(&ans).unwrap();
    let bhttp_bytes = encode_minimal_bhttp_query_request("accounts", &sq_bytes).unwrap();
    let gateway = OhttpGateway::derive(1, &[0x11u8; 32]).unwrap();

    // Canonical roundtrip checks.
    assert_eq!(decode_table_spec(&spec_bytes).unwrap(), decoded_hdr.spec);
    assert_eq!(decode_epoch_update(&upd_bytes).unwrap(), upd);
    assert_eq!(decode_delta_stream(&stream_bytes).unwrap(), vec![upd]);
    assert_eq!(
        RpcManifest::decode(&manifest_bytes).unwrap().tables.len(),
        1
    );
    assert_eq!(
        encode_multilevel_query(&decode_multilevel_query(&mlq_bytes).unwrap()).unwrap(),
        mlq_bytes
    );
    assert_eq!(
        encode_multilevel_answer(&decode_multilevel_answer(&mla_bytes).unwrap()).unwrap(),
        mla_bytes
    );
    assert_eq!(
        encode_subtree_query(&decode_subtree_query(&sq_bytes).unwrap()).unwrap(),
        sq_bytes
    );
    assert_eq!(
        encode_subtree_answer(&decode_subtree_answer(&sa_bytes).unwrap()).unwrap(),
        sa_bytes
    );
    assert!(decode_and_sanitize_bhttp_request(&bhttp_bytes).is_ok());

    let corpus: [&[u8]; 10] = [
        &spec_bytes,
        &upd_bytes,
        &stream_bytes,
        &hdr_bytes,
        &manifest_bytes,
        &mlq_bytes,
        &mla_bytes,
        &sq_bytes,
        &sa_bytes,
        &bhttp_bytes,
    ];

    // 1. Every strict prefix truncation of every fixed-format wire frame MUST be
    //    rejected by its matching decoder, and cross-decoder/BHTTP prefixes must never panic.
    type RejectCheck = fn(&[u8]) -> bool;
    let typed_decoders: [(&str, &[u8], RejectCheck); 9] = [
        ("PTS1", &spec_bytes, |b| decode_table_spec(b).is_err()),
        ("PSU1", &upd_bytes, |b| decode_epoch_update(b).is_err()),
        ("PSD1", &stream_bytes, |b| decode_delta_stream(b).is_err()),
        ("PSS1", &hdr_bytes, |b| {
            SubtreeSnapshotHeader::decode(b).is_err()
        }),
        ("PSM1", &manifest_bytes, |b| RpcManifest::decode(b).is_err()),
        ("PMQ1", &mlq_bytes, |b| decode_multilevel_query(b).is_err()),
        ("PMA1", &mla_bytes, |b| decode_multilevel_answer(b).is_err()),
        ("PSQ1", &sq_bytes, |b| decode_subtree_query(b).is_err()),
        ("PSA1", &sa_bytes, |b| decode_subtree_answer(b).is_err()),
    ];
    for (tag, sample, is_rejected) in typed_decoders {
        for cut in 0..sample.len() {
            let prefix = &sample[..cut];
            assert!(
                is_rejected(prefix),
                "{tag} decoder accepted strict prefix of length {cut}/{}",
                sample.len()
            );
            let _ = decode_table_spec(prefix);
            let _ = decode_epoch_update(prefix);
            let _ = decode_delta_stream(prefix);
            let _ = SubtreeSnapshotHeader::decode(prefix);
            let _ = RpcManifest::decode(prefix);
            let _ = decode_multilevel_query(prefix);
            let _ = decode_multilevel_answer(prefix);
            let _ = decode_subtree_query(prefix);
            let _ = decode_subtree_answer(prefix);
            let _ = decode_and_sanitize_bhttp_request(prefix);
        }
    }
    for cut in 0..bhttp_bytes.len() {
        let prefix = &bhttp_bytes[..cut];
        let _ = decode_and_sanitize_bhttp_request(prefix);
    }

    // 2. 300 seeded bit-flip / length-corrupted / random garbage payloads across all entrypoints.
    for iter in 0..300usize {
        let mut buf: Vec<u8> = if iter < 200 {
            let base = corpus[iter % corpus.len()];
            let mut mutated = base.to_vec();
            let flips = rng.gen_range(1..=4);
            for _ in 0..flips {
                if !mutated.is_empty() {
                    let pos = rng.gen_range(0..mutated.len());
                    mutated[pos] ^= 1u8 << rng.gen_range(0..8);
                }
            }
            if rng.gen_bool(0.3) && !mutated.is_empty() {
                let new_len = rng.gen_range(0..mutated.len());
                mutated.truncate(new_len);
            }
            mutated
        } else {
            let len = rng.gen_range(0..=1024);
            let mut garbage = vec![0u8; len];
            rng.fill(&mut garbage[..]);
            garbage
        };
        if iter % 50 == 0 {
            buf.extend_from_slice(&[0xFF; 8]);
        }

        let _ = decode_table_spec(&buf);
        let _ = decode_epoch_update(&buf);
        let _ = decode_delta_stream(&buf);
        let _ = SubtreeSnapshotHeader::decode(&buf);
        let _ = RpcManifest::decode(&buf);
        let _ = decode_multilevel_query(&buf);
        let _ = decode_multilevel_answer(&buf);
        let _ = decode_subtree_query(&buf);
        let _ = decode_subtree_answer(&buf);
        let _ = decode_and_sanitize_bhttp_request(&buf);
        let _ = server.dispatch_query_bytes("accounts", &buf);
        let _ = gateway.handle_encapsulated_request(&server, &buf);
    }
}
