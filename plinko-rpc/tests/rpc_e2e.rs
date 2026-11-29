//! End-to-end integration tests for `plinko-rpc` covering direct HTTP,
//! RFC 9458 OHTTP via a separate relay, streaming verified HintInit,
//! cross-block-tick query window, out-of-band delta sync, 410 Gone eviction,
//! table_epoch rebuilds, and strict non-retry / non-re-HintInit poisoning.

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::header::{ACCEPT, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use plinko::multilevel::{BackendVariant, MultiLevelParams};
use plinko::subtree::wire::{decode_subtree_answer, encode_subtree_answer};
use plinko::subtree::{
    Blake3CompactSmt, SlotKeyMode, SubtreeMutation, SubtreeTable, SubtreeTableSpec,
};
use plinko_rpc::{
    ClientConfig, ClientError, OhttpError, OhttpGateway, OhttpKeySource, PlinkoRpcClient,
    PlinkoRpcServer, QueryTransport, RetentionConfig, TableHandle, TrustedMirrorAnchor,
    TrustedStateAnchor, MEDIA_TYPE_OHTTP_REQ, MEDIA_TYPE_OHTTP_RES, PATH_OHTTP_GATEWAY,
    PATH_OHTTP_KEYS,
};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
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
    let ohttp_client = PlinkoRpcClient::new(ClientConfig::with_pinned_ohttp(
        &origin_url,
        &relay_url,
        pinned_keys,
    ))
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
