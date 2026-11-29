//! End-to-end integration tests for `plinko-rpc` covering direct HTTP,
//! RFC 9458 OHTTP via a separate relay, streaming verified HintInit,
//! cross-block-tick query window, out-of-band delta sync, 410 Gone eviction,
//! table_epoch rebuilds, and strict non-retry / non-re-HintInit poisoning.

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, LOCATION};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use plinko::multilevel::{BackendVariant, LevelBackend, LevelSpec, MultiLevelParams};
use plinko::subtree::wire::{
    decode_subtree_answer, encode_delta_stream, encode_subtree_answer, SubtreeSnapshotHeader,
    WireError,
};
use plinko::subtree::{
    Blake3CompactSmt, SlotKeyMode, SmtHasher, SubtreeMutation, SubtreeTable, SubtreeTableSpec,
};
use plinko_rpc::{
    ClientConfig, ClientError, OhttpError, OhttpGateway, OhttpKeySource, PlinkoRpcClient,
    PlinkoRpcServer, QueryTransport, RetentionConfig, TableHandle, TrustedMirrorAnchor,
    TrustedStateAnchor, DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_HINT_INIT_BYTES, DEFAULT_READ_TIMEOUT,
    MEDIA_TYPE_OHTTP_REQ, MEDIA_TYPE_OHTTP_RES, PATH_OHTTP_GATEWAY, PATH_OHTTP_KEYS,
};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;

async fn spawn_router(router: Router) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    addr
}

fn make_table(
    table_epoch: u64,
    entries: Vec<([u8; 32], Vec<u8>)>,
) -> (SubtreeTable<Blake3CompactSmt>, MultiLevelParams) {
    let spec = SubtreeTableSpec::new(8, 4, 24, SlotKeyMode::StoredKey, table_epoch).unwrap();
    let params = MultiLevelParams::two_level(
        spec.num_buckets(),
        spec.record_size(),
        4,
        32,
        BackendVariant::FlatB,
    )
    .unwrap();
    let (table, _) = SubtreeTable::build(spec, Blake3CompactSmt::new(), entries).unwrap();
    (table, params)
}

#[derive(Clone)]
struct RelayState {
    gateway_url: String,
    http: reqwest::Client,
    relayed_requests: Arc<AtomicUsize>,
}

async fn handle_relay(
    State(state): State<RelayState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ct = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert_eq!(ct, MEDIA_TYPE_OHTTP_REQ);
    // Relay must see only HPKE ciphertext, never plaintext table route or PSQ1 magic.
    assert!(!body.windows(4).any(|w| w == b"PSQ1"));
    assert!(!body.windows(8).any(|w| w == b"accounts"));
    state.relayed_requests.fetch_add(1, Ordering::SeqCst);

    let resp = state
        .http
        .post(&state.gateway_url)
        .header(CONTENT_TYPE, MEDIA_TYPE_OHTTP_REQ)
        .header(ACCEPT, MEDIA_TYPE_OHTTP_RES)
        .body(body.to_vec())
        .send()
        .await
        .unwrap();
    let status = resp.status();
    let out_ct = resp
        .headers()
        .get(CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static(MEDIA_TYPE_OHTTP_RES));
    let out_bytes = resp.bytes().await.unwrap();
    let mut out_headers = HeaderMap::new();
    out_headers.insert(CONTENT_TYPE, out_ct);
    (status, out_headers, out_bytes).into_response()
}

#[tokio::test]
async fn ohttp_and_direct_e2e_bootstrap_query_window_deltas_and_eviction() {
    // Seed 5 keys in bucket 0 so 1 spills into public overflow (`bucket_capacity = 4`),
    // plus 1 key in another bucket and 1 absent key.
    let mut entries = Vec::new();
    for i in 0u8..5 {
        let mut k = [0u8; 32];
        k[31] = i + 1;
        entries.push((k, vec![0x10 + i; 24]));
    }
    let k0 = entries[0].0;
    let k_ov = entries[4].0;
    let mut k1 = [0u8; 32];
    k1[0] = 0x55;
    k1[31] = 1;
    entries.push((k1, vec![0x77; 24]));
    let mut k_absent = [0u8; 32];
    k_absent[0] = 0xCC;
    k_absent[31] = 9;

    let (table, params) = make_table(1, entries);
    let root0 = table.root();
    let digest0 = table.snapshot_digest();
    let handle = TableHandle::new(
        "accounts",
        table,
        params,
        RetentionConfig {
            max_delta_epochs: 3,
            max_query_window_epochs: 2,
            max_retained_snapshots: 2,
        },
    )
    .unwrap();

    let gateway = OhttpGateway::derive(42, &[0xABu8; 32]).unwrap();
    let pinned_keys = gateway.encoded_key_configs().to_vec();
    let pinned_keys_blake3: [u8; 32] = *blake3::hash(&pinned_keys).as_bytes();
    let server = PlinkoRpcServer::new().with_ohttp(gateway);
    server.register_table(handle.clone()).unwrap();
    let origin_addr = spawn_router(server.router()).await;
    let origin_url = format!("http://{origin_addr}");

    // Spawn an independent OHTTP relay that forwards ciphertext to the gateway.
    let relayed_requests = Arc::new(AtomicUsize::new(0));
    let relay_router = Router::new()
        .route("/relay", post(handle_relay))
        .with_state(RelayState {
            gateway_url: format!("{origin_url}{PATH_OHTTP_GATEWAY}"),
            http: reqwest::Client::new(),
            relayed_requests: Arc::clone(&relayed_requests),
        });
    let relay_addr = spawn_router(relay_router).await;
    let relay_url = format!("http://{relay_addr}/relay");

    // 1. Pinned-key OHTTP client fetches manifest and bootstraps via streaming snapshot.
    let ohttp_client = PlinkoRpcClient::new(
        ClientConfig::with_pinned_ohttp(&origin_url, &relay_url, pinned_keys)
            .with_insecure_http_relay_for_tests(true),
    )
    .unwrap();
    let manifest = ohttp_client.fetch_manifest().await.unwrap();
    assert_eq!(manifest.ohttp_keys_path, PATH_OHTTP_KEYS);
    assert_eq!(manifest.ohttp_gateway_path, PATH_OHTTP_GATEWAY);
    assert_eq!(manifest.tables.len(), 1);
    assert_eq!(manifest.tables[0].snapshot_digest, digest0);

    // Wrong out-of-band consensus root must fail bootstrap immediately.
    let mut wrong_root = root0;
    wrong_root[0] ^= 0xFF;
    let err = ohttp_client
        .bootstrap_table(
            "accounts",
            1,
            TrustedStateAnchor {
                state_epoch: 0,
                root: wrong_root,
            },
            TrustedMirrorAnchor {
                backend_epoch: 0,
                snapshot_digest: Some(digest0),
            },
            Blake3CompactSmt::new(),
            &[0x11u8; 32],
            1,
        )
        .await
        .err()
        .expect("expected bootstrap failure on wrong root");
    assert!(matches!(err, ClientError::Subtree(_)));

    // Wrong mirror snapshot_digest must fail bootstrap before HintInit finishes.
    let mut wrong_digest = digest0;
    wrong_digest[0] ^= 0x01;
    let err = ohttp_client
        .bootstrap_table(
            "accounts",
            1,
            TrustedStateAnchor {
                state_epoch: 0,
                root: root0,
            },
            TrustedMirrorAnchor {
                backend_epoch: 0,
                snapshot_digest: Some(wrong_digest),
            },
            Blake3CompactSmt::new(),
            &[0x11u8; 32],
            1,
        )
        .await
        .err()
        .expect("expected bootstrap failure on wrong snapshot_digest");
    assert!(matches!(err, ClientError::MirrorMismatch(_)));

    // Valid streaming bootstrap with out-of-band TrustedStateAnchor + TrustedMirrorAnchor.
    let mut pir = ohttp_client
        .bootstrap_table(
            "accounts",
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
            &[0x11u8; 32],
            1,
        )
        .await
        .unwrap();

    // 2. Server advances 2 epochs while client stays at epoch 0; OHTTP query still succeeds
    //    within max_query_window_epochs = 2 and returns epoch-0 state.
    let u1 = handle
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0xA1; 24],
        }])
        .unwrap();
    let root1 = handle.current_root();
    let u2 = handle
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k1,
            value: vec![0xB2; 24],
        }])
        .unwrap();
    let root2 = handle.current_root();

    let mut rng = ChaCha20Rng::from_seed([0x7Cu8; 32]);
    let got_k0_e0 = ohttp_client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap();
    assert_eq!(got_k0_e0, Some(vec![0x10; 24]));
    assert_eq!(relayed_requests.load(Ordering::SeqCst), 1);

    // 3. Delta sync rejects tampered out-of-band root without mutating client state.
    let mut bad_root1 = root1;
    bad_root1[31] ^= 0x01;
    let bad_sync = ohttp_client
        .sync_deltas(
            &mut pir,
            "accounts",
            &[
                (
                    TrustedStateAnchor {
                        state_epoch: 1,
                        root: bad_root1,
                    },
                    u1.to_backend_epoch,
                ),
                (
                    TrustedStateAnchor {
                        state_epoch: 2,
                        root: root2,
                    },
                    u2.to_backend_epoch,
                ),
            ],
            1,
        )
        .await;
    assert!(bad_sync.is_err());
    assert_eq!(pir.state_epoch(), 0);

    // Valid out-of-band delta sync advances client from epoch 0 -> 2.
    let applied = ohttp_client
        .sync_deltas(
            &mut pir,
            "accounts",
            &[
                (
                    TrustedStateAnchor {
                        state_epoch: 1,
                        root: root1,
                    },
                    u1.to_backend_epoch,
                ),
                (
                    TrustedStateAnchor {
                        state_epoch: 2,
                        root: root2,
                    },
                    u2.to_backend_epoch,
                ),
            ],
            1,
        )
        .await
        .unwrap();
    assert_eq!(applied, 2);
    assert_eq!(pir.state_epoch(), 2);
    assert_eq!(pir.root(), root2);

    // Verify updated k0, updated k1, overflow key k_ov, and non-membership k_absent over OHTTP.
    assert_eq!(
        ohttp_client
            .query_key(&mut pir, "accounts", &k0, &mut rng)
            .await
            .unwrap(),
        Some(vec![0xA1; 24])
    );
    assert_eq!(
        ohttp_client
            .query_key(&mut pir, "accounts", &k1, &mut rng)
            .await
            .unwrap(),
        Some(vec![0xB2; 24])
    );
    assert_eq!(
        ohttp_client
            .query_key(&mut pir, "accounts", &k_ov, &mut rng)
            .await
            .unwrap(),
        Some(vec![0x14; 24])
    );
    assert_eq!(
        ohttp_client
            .query_key(&mut pir, "accounts", &k_absent, &mut rng)
            .await
            .unwrap(),
        None
    );
    assert_eq!(relayed_requests.load(Ordering::SeqCst), 5);

    // 4. Also exercise digest-verified FetchFromPath OHTTP key discovery (including
    //    RFC 9458 key-consistency rejection on digest mismatch) + Direct HTTP transport.
    let mut wrong_keys_digest = pinned_keys_blake3;
    wrong_keys_digest[0] ^= 0xFF;
    let bad_key_client = PlinkoRpcClient::new(ClientConfig {
        origin_url: origin_url.clone(),
        query_transport: QueryTransport::Ohttp {
            relay_url: relay_url.clone(),
            key_source: OhttpKeySource::FetchFromPath {
                path: manifest.ohttp_keys_path.clone(),
                expected_blake3: wrong_keys_digest,
            },
        },
        http_client: None,
        connect_timeout: Some(DEFAULT_CONNECT_TIMEOUT),
        read_timeout: Some(DEFAULT_READ_TIMEOUT),
        max_hint_init_bytes: DEFAULT_MAX_HINT_INIT_BYTES,
        allow_insecure_http_relay_for_tests: true,
    })
    .unwrap();
    let relay_before = relayed_requests.load(Ordering::SeqCst);
    let key_err = bad_key_client
        .query_key(&mut pir, "accounts", &k1, &mut rng)
        .await
        .unwrap_err();
    assert!(matches!(
        key_err,
        ClientError::Ohttp(OhttpError::KeyDigestMismatch { .. })
    ));
    // Must fail closed before sending any encapsulated query to the relay.
    assert_eq!(relayed_requests.load(Ordering::SeqCst), relay_before);

    let fetch_ohttp_client = PlinkoRpcClient::new(ClientConfig {
        origin_url: origin_url.clone(),
        query_transport: QueryTransport::Ohttp {
            relay_url: relay_url.clone(),
            key_source: OhttpKeySource::FetchFromPath {
                path: manifest.ohttp_keys_path.clone(),
                expected_blake3: pinned_keys_blake3,
            },
        },
        http_client: None,
        connect_timeout: Some(DEFAULT_CONNECT_TIMEOUT),
        read_timeout: Some(DEFAULT_READ_TIMEOUT),
        max_hint_init_bytes: DEFAULT_MAX_HINT_INIT_BYTES,
        allow_insecure_http_relay_for_tests: true,
    })
    .unwrap();
    assert_eq!(
        fetch_ohttp_client
            .query_key(&mut pir, "accounts", &k1, &mut rng)
            .await
            .unwrap(),
        Some(vec![0xB2; 24])
    );

    let direct_client = PlinkoRpcClient::new(ClientConfig::direct(&origin_url)).unwrap();
    assert_eq!(
        direct_client
            .query_key(&mut pir, "accounts", &k0, &mut rng)
            .await
            .unwrap(),
        Some(vec![0xA1; 24])
    );

    // 5. Advance 4 more epochs so epoch 2 falls out of both query window and delta window.
    for step in 0u8..4 {
        handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k1,
                value: vec![0xC0 + step; 24],
            }])
            .unwrap();
    }
    let query_err = ohttp_client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap_err();
    assert!(matches!(
        query_err,
        ClientError::QueryEpochExpired {
            current_table_epoch: Some(1),
            current_state_epoch: Some(6),
        }
    ));

    let delta_err = ohttp_client
        .fetch_deltas("accounts", 1, 2, 6)
        .await
        .unwrap_err();
    assert!(matches!(
        delta_err,
        ClientError::DeltaWindowEvicted {
            oldest_delta_from_epoch: Some(3),
            ..
        }
    ));

    // 6. Rebuild advances table_epoch to 2; old table_epoch deltas return DeltaWindowEvicted,
    //    and fresh bootstrap on table_epoch 2 succeeds.
    let (new_table, new_params) = make_table(2, vec![(k0, vec![0xEE; 24])]);
    let new_root = new_table.root();
    let new_digest = new_table.snapshot_digest();
    handle.rebuild(new_table, new_params).unwrap();

    let retired_err = ohttp_client
        .fetch_deltas("accounts", 1, 3, 6)
        .await
        .unwrap_err();
    assert!(matches!(
        retired_err,
        ClientError::DeltaWindowEvicted {
            current_table_epoch: Some(2),
            ..
        }
    ));

    let mut pir2 = ohttp_client
        .bootstrap_table(
            "accounts",
            2,
            TrustedStateAnchor {
                state_epoch: 0,
                root: new_root,
            },
            TrustedMirrorAnchor {
                backend_epoch: 0,
                snapshot_digest: Some(new_digest),
            },
            Blake3CompactSmt::new(),
            &[0x22u8; 32],
            1,
        )
        .await
        .unwrap();
    assert_eq!(
        ohttp_client
            .query_key(&mut pir2, "accounts", &k0, &mut rng)
            .await
            .unwrap(),
        Some(vec![0xEE; 24])
    );
}

#[derive(Clone)]
struct TamperingProxyState {
    inner: PlinkoRpcServer,
    snapshot_hits: Arc<AtomicUsize>,
    delta_hits: Arc<AtomicUsize>,
    query_hits: Arc<AtomicUsize>,
}

async fn proxy_snapshot(
    State(st): State<TamperingProxyState>,
    Path((name, table_epoch, state_epoch)): Path<(String, u64, u64)>,
) -> Response {
    st.snapshot_hits.fetch_add(1, Ordering::SeqCst);
    // Delegate directly to inner server's snapshot bytes.
    let url_path = format!("/pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}");
    let req = axum::http::Request::builder()
        .uri(&url_path)
        .body(axum::body::Body::empty())
        .unwrap();
    let svc = st.inner.router();
    use tower::ServiceExt as _;
    svc.oneshot(req).await.unwrap()
}

async fn proxy_deltas(
    State(st): State<TamperingProxyState>,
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

async fn proxy_tampered_query(
    State(st): State<TamperingProxyState>,
    Path(name): Path<String>,
    body: Bytes,
) -> Response {
    st.query_hits.fetch_add(1, Ordering::SeqCst);
    let (status, headers, resp_body) = st.inner.dispatch_query_bytes(&name, &body);
    if status != StatusCode::OK {
        return (status, headers, resp_body).into_response();
    }
    // Flip 1 bit in both parities so whichever color the client reconstructs fails SMT root check.
    let mut ans = decode_subtree_answer(&resp_body).unwrap();
    ans.answer.parity_0[2] ^= 0x01;
    ans.answer.parity_1[2] ^= 0x01;
    let tampered = encode_subtree_answer(&ans).unwrap();
    (StatusCode::OK, headers, tampered).into_response()
}

#[tokio::test]
async fn tampered_answer_poisons_client_with_zero_auto_retry_and_zero_re_hint_init() {
    let mut k0 = [0u8; 32];
    k0[31] = 1;
    let (table, params) = make_table(1, vec![(k0, vec![0x42; 24])]);
    let root0 = table.root();
    let digest0 = table.snapshot_digest();
    let handle = TableHandle::new("accounts", table, params, RetentionConfig::default()).unwrap();
    let inner = PlinkoRpcServer::new();
    inner.register_table(handle.clone()).unwrap();

    let snapshot_hits = Arc::new(AtomicUsize::new(0));
    let delta_hits = Arc::new(AtomicUsize::new(0));
    let query_hits = Arc::new(AtomicUsize::new(0));
    let state = TamperingProxyState {
        inner,
        snapshot_hits: Arc::clone(&snapshot_hits),
        delta_hits: Arc::clone(&delta_hits),
        query_hits: Arc::clone(&query_hits),
    };

    let router = Router::new()
        .route(
            "/pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}",
            get(proxy_snapshot),
        )
        .route(
            "/pir/v1/tables/{name}/{table_epoch}/deltas/{range}",
            get(proxy_deltas),
        )
        .route("/pir/v1/tables/{name}/query", post(proxy_tampered_query))
        .with_state(state);

    let addr = spawn_router(router).await;
    let client = PlinkoRpcClient::new(ClientConfig::direct(format!("http://{addr}"))).unwrap();

    let mut pir = client
        .bootstrap_table(
            "accounts",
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
            &[0x33u8; 32],
            1,
        )
        .await
        .unwrap();
    assert_eq!(snapshot_hits.load(Ordering::SeqCst), 1);

    let mut rng = ChaCha20Rng::from_seed([0x88u8; 32]);
    let err = client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap_err();
    assert!(matches!(err, ClientError::PoisonedVerification(_)));
    assert!(pir.is_poisoned());
    // Exactly 1 query sent (no auto-retry) and still 1 snapshot fetched (no auto-re-HintInit).
    assert_eq!(query_hits.load(Ordering::SeqCst), 1);
    assert_eq!(snapshot_hits.load(Ordering::SeqCst), 1);

    // Subsequent queries and delta syncs must be refused locally with 0 additional HTTP requests.
    let err2 = client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap_err();
    assert!(matches!(err2, ClientError::Poisoned));

    let err3 = client
        .sync_deltas(
            &mut pir,
            "accounts",
            &[(
                TrustedStateAnchor {
                    state_epoch: 1,
                    root: root0,
                },
                1,
            )],
            1,
        )
        .await
        .unwrap_err();
    assert!(matches!(err3, ClientError::Poisoned));
    assert_eq!(query_hits.load(Ordering::SeqCst), 1);
    assert_eq!(delta_hits.load(Ordering::SeqCst), 0);
    assert_eq!(snapshot_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn ohttp_disabled_returns_404_and_wrong_media_type_returns_415() {
    let http = reqwest::Client::new();

    // Server without OHTTP returns 404 with Cache-Control: no-store.
    let plain_server = PlinkoRpcServer::new();
    let plain_addr = spawn_router(plain_server.router()).await;
    let r_keys = http
        .get(format!("http://{plain_addr}{PATH_OHTTP_KEYS}"))
        .send()
        .await
        .unwrap();
    assert_eq!(r_keys.status(), StatusCode::NOT_FOUND);
    assert_eq!(r_keys.headers().get("cache-control").unwrap(), "no-store");

    let r_gw = http
        .post(format!("http://{plain_addr}{PATH_OHTTP_GATEWAY}"))
        .header(CONTENT_TYPE, MEDIA_TYPE_OHTTP_REQ)
        .body(vec![0u8; 16])
        .send()
        .await
        .unwrap();
    assert_eq!(r_gw.status(), StatusCode::NOT_FOUND);

    // Server with OHTTP rejects wrong Content-Type with 415 Unsupported Media Type.
    let ohttp_server = PlinkoRpcServer::new().with_ohttp(OhttpGateway::generate(1).unwrap());
    let ohttp_addr = spawn_router(ohttp_server.router()).await;
    let r_415 = http
        .post(format!("http://{ohttp_addr}{PATH_OHTTP_GATEWAY}"))
        .header(CONTENT_TYPE, "application/octet-stream")
        .body(vec![0u8; 16])
        .send()
        .await
        .unwrap();
    assert_eq!(r_415.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(r_415.headers().get("cache-control").unwrap(), "no-store");
}

#[tokio::test]
async fn ohttp_relay_requires_https_and_never_receives_origin_authorization_header() {
    let mut k0 = [0u8; 32];
    k0[31] = 1;
    let (table, params) = make_table(1, vec![(k0, vec![0x55; 24])]);
    let root0 = table.root();
    let digest0 = table.snapshot_digest();
    let handle = TableHandle::new("accounts", table, params, RetentionConfig::default()).unwrap();
    let gateway = OhttpGateway::derive(11, &[0xCDu8; 32]).unwrap();
    let pinned_keys = gateway.encoded_key_configs().to_vec();
    let server = PlinkoRpcServer::new().with_ohttp(gateway);
    server.register_table(handle.clone()).unwrap();

    // Reject plaintext http:// relay by default, even on loopback.
    assert!(matches!(
        PlinkoRpcClient::new(ClientConfig::with_pinned_ohttp(
            "http://127.0.0.1:9",
            "http://127.0.0.1:9/relay",
            pinned_keys.clone(),
        )),
        Err(ClientError::Ohttp(OhttpError::InvalidMessage(_)))
    ));
    // Reject non-loopback http:// relay EVEN with test opt-in enabled.
    assert!(matches!(
        PlinkoRpcClient::new(
            ClientConfig::with_pinned_ohttp(
                "https://origin.example",
                "http://relay.example/relay",
                pinned_keys.clone(),
            )
            .with_insecure_http_relay_for_tests(true),
        ),
        Err(ClientError::Ohttp(OhttpError::InvalidMessage(_)))
    ));
    // Accept https:// relay URL without test opt-in.
    assert!(PlinkoRpcClient::new(ClientConfig::with_pinned_ohttp(
        "https://origin.example",
        "https://relay.example/relay",
        pinned_keys.clone(),
    ))
    .is_ok());

    // Origin requires Authorization header on GET /manifest and GET /snapshots;
    // relay verifies Authorization header is NEVER sent on outer OHTTP POST.
    let origin_saw_auth = Arc::new(AtomicBool::new(false));
    let relay_saw_auth = Arc::new(AtomicBool::new(false));
    let inner_router = server.router();
    let origin_auth_flag = Arc::clone(&origin_saw_auth);
    let auth_origin =
        Router::new().fallback(move |headers: HeaderMap, req: axum::extract::Request| {
            let router = inner_router.clone();
            let saw_auth = Arc::clone(&origin_auth_flag);
            async move {
                if req.uri().path() != PATH_OHTTP_GATEWAY {
                    assert_eq!(
                        headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()),
                        Some("Bearer origin-secret")
                    );
                    saw_auth.store(true, Ordering::SeqCst);
                }
                use tower::ServiceExt as _;
                router.oneshot(req).await.unwrap()
            }
        });
    let origin_addr = spawn_router(auth_origin).await;
    let origin_url = format!("http://{origin_addr}");

    let gw_url = format!("{origin_url}{PATH_OHTTP_GATEWAY}");
    let relay_auth_flag = Arc::clone(&relay_saw_auth);
    let relay_router = Router::new().route(
        "/relay",
        post(move |headers: HeaderMap, body: Bytes| {
            let gw_url = gw_url.clone();
            let relay_auth_flag = Arc::clone(&relay_auth_flag);
            async move {
                if headers.contains_key(AUTHORIZATION) {
                    relay_auth_flag.store(true, Ordering::SeqCst);
                }
                let resp = reqwest::Client::new()
                    .post(&gw_url)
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
        }),
    );
    let relay_addr = spawn_router(relay_router).await;
    let relay_url = format!("http://{relay_addr}/relay");

    let mut default_headers = reqwest::header::HeaderMap::new();
    default_headers.insert(
        AUTHORIZATION,
        reqwest::header::HeaderValue::from_static("Bearer origin-secret"),
    );
    let authed_origin_http = reqwest::Client::builder()
        .default_headers(default_headers)
        .build()
        .unwrap();

    let client = PlinkoRpcClient::new(
        ClientConfig::with_pinned_ohttp(&origin_url, &relay_url, pinned_keys)
            .with_http_client(authed_origin_http)
            .with_insecure_http_relay_for_tests(true),
    )
    .unwrap();

    let manifest = client.fetch_manifest().await.unwrap();
    assert_eq!(manifest.tables.len(), 1);
    assert!(origin_saw_auth.load(Ordering::SeqCst));

    let mut pir = client
        .bootstrap_table(
            "accounts",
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
            &[0x44u8; 32],
            1,
        )
        .await
        .unwrap();

    let mut rng = ChaCha20Rng::from_seed([0x21u8; 32]);
    let got = client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap();
    assert_eq!(got, Some(vec![0x55; 24]));
    assert!(!relay_saw_auth.load(Ordering::SeqCst));
}

#[tokio::test]
async fn query_key_does_not_follow_307_redirect_while_download_client_follows_cdn_redirect() {
    let mut k0 = [0u8; 32];
    k0[31] = 1;
    let (table, params) = make_table(1, vec![(k0, vec![0x66; 24])]);
    let root0 = table.root();
    let digest0 = table.snapshot_digest();
    let handle = TableHandle::new("accounts", table, params, RetentionConfig::default()).unwrap();
    let server = PlinkoRpcServer::new();
    server.register_table(handle).unwrap();
    let inner_router = server.router();

    let redirect_target_hits = Arc::new(AtomicUsize::new(0));
    let target_hits_clone = Arc::clone(&redirect_target_hits);
    let inner_for_manifest = inner_router.clone();
    let inner_for_snap = inner_router.clone();

    let router = Router::new()
        .route(
            "/pir/v1/manifest",
            get(|| async {
                let mut h = HeaderMap::new();
                h.insert(LOCATION, HeaderValue::from_static("/cdn/manifest"));
                (StatusCode::TEMPORARY_REDIRECT, h).into_response()
            }),
        )
        .route(
            "/cdn/manifest",
            get(move || {
                let router = inner_for_manifest.clone();
                async move {
                    let req = axum::http::Request::builder()
                        .uri("/pir/v1/manifest")
                        .body(axum::body::Body::empty())
                        .unwrap();
                    use tower::ServiceExt as _;
                    router.oneshot(req).await.unwrap()
                }
            }),
        )
        .route(
            "/pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}",
            get(move |mut req: axum::extract::Request| {
                let router = inner_for_snap.clone();
                async move {
                    req.extensions_mut().clear();
                    use tower::ServiceExt as _;
                    router.oneshot(req).await.unwrap()
                }
            }),
        )
        .route(
            "/pir/v1/tables/{name}/query",
            post(|| async {
                let mut h = HeaderMap::new();
                h.insert(LOCATION, HeaderValue::from_static("/redirected-query"));
                (StatusCode::TEMPORARY_REDIRECT, h).into_response()
            }),
        )
        .route(
            "/redirected-query",
            post(move || {
                let hits = Arc::clone(&target_hits_clone);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    StatusCode::OK
                }
            }),
        );

    let addr = spawn_router(router).await;
    // Supply a custom redirect-following download client; query_key must STILL refuse redirects.
    let custom_download = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()
        .unwrap();
    let client = PlinkoRpcClient::new(
        ClientConfig::direct(format!("http://{addr}")).with_http_client(custom_download),
    )
    .unwrap();

    // CDN redirect works for GET /manifest.
    let manifest = client.fetch_manifest().await.unwrap();
    assert_eq!(manifest.tables.len(), 1);

    let mut pir = client
        .bootstrap_table(
            "accounts",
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
            &[0x51u8; 32],
            1,
        )
        .await
        .unwrap();

    // POST /query receiving 307 MUST NOT resend to /redirected-query.
    let mut rng = ChaCha20Rng::from_seed([0x52u8; 32]);
    let err = client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap_err();
    assert!(matches!(err, ClientError::HttpStatus { status: 307, .. }));
    assert_eq!(redirect_target_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn query_key_cancellation_and_read_timeout_release_pending_reservation() {
    let mut k0 = [0u8; 32];
    k0[31] = 1;
    let (table, params) = make_table(1, vec![(k0, vec![0x77; 24])]);
    let root0 = table.root();
    let digest0 = table.snapshot_digest();
    let handle = TableHandle::new("accounts", table, params, RetentionConfig::default()).unwrap();
    let server = PlinkoRpcServer::new();
    server.register_table(handle.clone()).unwrap();
    let inner_router = server.router();

    let stall_queries = Arc::new(AtomicBool::new(true));
    let stall_flag = Arc::clone(&stall_queries);
    let inner_for_fallback = inner_router.clone();
    let inner_for_query = inner_router.clone();

    let router = Router::new()
        .route(
            "/pir/v1/tables/{name}/query",
            post(move |mut req: axum::extract::Request| {
                let stall = Arc::clone(&stall_flag);
                let router = inner_for_query.clone();
                async move {
                    if stall.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_secs(30)).await;
                    }
                    req.extensions_mut().clear();
                    use tower::ServiceExt as _;
                    router.oneshot(req).await.unwrap()
                }
            }),
        )
        .fallback(move |mut req: axum::extract::Request| {
            let router = inner_for_fallback.clone();
            async move {
                req.extensions_mut().clear();
                use tower::ServiceExt as _;
                router.oneshot(req).await.unwrap()
            }
        });

    let addr = spawn_router(router).await;
    let base_url = format!("http://{addr}");
    // Use normal timeouts for setup, delta sync, and final query so slow CI runners
    // cannot flake; apply the tight 150 ms read timeout only to the deliberately stalled query.
    let normal_client = PlinkoRpcClient::new(ClientConfig::direct(&base_url)).unwrap();
    let short_timeout_client = PlinkoRpcClient::new(
        ClientConfig::direct(&base_url).with_read_timeout(Some(Duration::from_millis(150))),
    )
    .unwrap();

    let mut pir = normal_client
        .bootstrap_table(
            "accounts",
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
            &[0x61u8; 32],
            1,
        )
        .await
        .unwrap();

    let mut rng = ChaCha20Rng::from_seed([0x62u8; 32]);

    // 1. Caller cancels query_key mid-flight via tokio::time::timeout -> guard retires pending lookup.
    let timed_out = tokio::time::timeout(
        Duration::from_millis(40),
        normal_client.query_key(&mut pir, "accounts", &k0, &mut rng),
    )
    .await;
    assert!(timed_out.is_err());

    // 2. Next query hits configured 150 ms read_timeout cleanly and also leaves no stuck reservation.
    let err = short_timeout_client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap_err();
    assert!(matches!(err, ClientError::Transport(_)));

    // 3. Delta sync and subsequent normal query both succeed (no QueryInFlight stuck state).
    let u1 = handle
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0x88; 24],
        }])
        .unwrap();
    let root1 = handle.current_root();
    let applied = normal_client
        .sync_deltas(
            &mut pir,
            "accounts",
            &[(
                TrustedStateAnchor {
                    state_epoch: 1,
                    root: root1,
                },
                u1.to_backend_epoch,
            )],
            1,
        )
        .await
        .unwrap();
    assert_eq!(applied, 1);

    stall_queries.store(false, Ordering::SeqCst);
    let got = normal_client
        .query_key(&mut pir, "accounts", &k0, &mut rng)
        .await
        .unwrap();
    assert_eq!(got, Some(vec![0x88; 24]));
}

#[tokio::test]
async fn bootstrap_rejects_inflated_hint_allocation_and_fetch_deltas_validates_endpoints() {
    let mut k0 = [0u8; 32];
    k0[31] = 1;
    let (table, params) = make_table(1, vec![(k0, vec![0x12; 24])]);
    let root0 = table.root();
    let digest0 = table.snapshot_digest();
    let spec = table.spec().clone();
    let db_bytes = table.database().to_vec();

    // Craft an adversarial PSS1 header with valid geometry/epochs/digest but huge num_primary
    // that would exhaust client memory if passed straight to VerifiedSubtreeHintBuilder::new.
    let huge_params = MultiLevelParams::custom(
        spec.num_buckets(),
        spec.record_size(),
        vec![LevelSpec {
            block_size: 16,
            num_blocks: spec.num_buckets().div_ceil(16),
            num_primary: 10_000_000,
            num_backup: 10_000_000,
            backend: LevelBackend::FlatAes,
        }],
    )
    .unwrap();
    let adversarial_hdr = SubtreeSnapshotHeader {
        spec: spec.clone(),
        params: huge_params,
        hasher_id: Blake3CompactSmt::new().hasher_id(),
        state_epoch: 0,
        backend_epoch: 0,
        snapshot_digest: digest0,
        overflow: BTreeMap::new(),
    }
    .encode()
    .unwrap();
    let mut adversarial_snap = adversarial_hdr;
    adversarial_snap.extend_from_slice(&db_bytes);

    let handle = TableHandle::new("accounts", table, params, RetentionConfig::default()).unwrap();
    let u1 = handle
        .apply_batch(&[SubtreeMutation::Upsert {
            smt_key: k0,
            value: vec![0x34; 24],
        }])
        .unwrap();
    let empty_psd1 = encode_delta_stream(&[]).unwrap();
    let single_u1_psd1 = encode_delta_stream(std::slice::from_ref(&u1)).unwrap();

    let adv_snap_arc = Arc::new(adversarial_snap);
    let empty_psd1_arc = Arc::new(empty_psd1);
    let single_u1_arc = Arc::new(single_u1_psd1);

    let router = Router::new()
        .route(
            "/pir/v1/tables/accounts/1/snapshots/0",
            get({
                let snap = Arc::clone(&adv_snap_arc);
                move || {
                    let snap = Arc::clone(&snap);
                    async move { (StatusCode::OK, snap.as_ref().clone()) }
                }
            }),
        )
        .route(
            "/pir/v1/tables/accounts/1/deltas/0..0",
            get({
                let empty = Arc::clone(&empty_psd1_arc);
                move || {
                    let empty = Arc::clone(&empty);
                    async move { (StatusCode::OK, empty.as_ref().clone()) }
                }
            }),
        )
        .route(
            "/pir/v1/tables/accounts/1/deltas/0..1",
            get({
                // Maliciously returns empty PSD1 for non-empty 0..1 range.
                let empty = Arc::clone(&empty_psd1_arc);
                move || {
                    let empty = Arc::clone(&empty);
                    async move { (StatusCode::OK, empty.as_ref().clone()) }
                }
            }),
        )
        .route(
            "/pir/v1/tables/accounts/1/deltas/0..2",
            get({
                // Returns only 0..1 for requested 0..2 range.
                let single = Arc::clone(&single_u1_arc);
                move || {
                    let single = Arc::clone(&single);
                    async move { (StatusCode::OK, single.as_ref().clone()) }
                }
            }),
        )
        .route(
            "/pir/v1/tables/accounts/1/deltas/1..1",
            get({
                // Maliciously returns non-empty PSD1 for empty 1..1 range.
                let single = Arc::clone(&single_u1_arc);
                move || {
                    let single = Arc::clone(&single);
                    async move { (StatusCode::OK, single.as_ref().clone()) }
                }
            }),
        )
        .route(
            "/pir/v1/tables/accounts/2/deltas/0..1",
            get({
                // Returns table_epoch=1 delta for requested table_epoch=2.
                let single = Arc::clone(&single_u1_arc);
                move || {
                    let single = Arc::clone(&single);
                    async move { (StatusCode::OK, single.as_ref().clone()) }
                }
            }),
        );

    let addr = spawn_router(router).await;
    let client = PlinkoRpcClient::new(
        ClientConfig::direct(format!("http://{addr}")).with_max_hint_init_bytes(8 * 1024 * 1024),
    )
    .unwrap();

    // Adversarial inflated hint params rejected BEFORE allocating hint buffers.
    let err = client
        .bootstrap_table(
            "accounts",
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
            &[0x71u8; 32],
            1,
        )
        .await
        .err()
        .expect("expected hint allocation budget failure");
    assert!(matches!(
        err,
        ClientError::Wire(WireError::BudgetExceeded(_))
    ));

    // fetch_deltas endpoint checks:
    assert!(client
        .fetch_deltas("accounts", 1, 0, 0)
        .await
        .unwrap()
        .is_empty());
    assert!(matches!(
        client.fetch_deltas("accounts", 1, 2, 1).await.unwrap_err(),
        ClientError::Wire(WireError::InvalidValue(_))
    ));
    assert!(matches!(
        client.fetch_deltas("accounts", 1, 0, 1).await.unwrap_err(),
        ClientError::MirrorMismatch(_)
    ));
    assert!(matches!(
        client.fetch_deltas("accounts", 1, 0, 2).await.unwrap_err(),
        ClientError::MirrorMismatch(_)
    ));
    assert!(matches!(
        client.fetch_deltas("accounts", 1, 1, 1).await.unwrap_err(),
        ClientError::MirrorMismatch(_)
    ));
    assert!(matches!(
        client.fetch_deltas("accounts", 2, 0, 1).await.unwrap_err(),
        ClientError::MirrorMismatch(_)
    ));
}
