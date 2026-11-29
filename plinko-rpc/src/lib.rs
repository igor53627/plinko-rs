//! Chain-agnostic HTTP and RFC 9458 OHTTP transport for `plinko::subtree`
//! Verifiable PIR (`TASK-40` / `decision-3`).
//!
//! `plinko-rpc` lives in an excluded standalone Cargo workspace so it depends
//! only on `plinko` (`default-features = false`) and pure-Rust HTTP/OHTTP
//! crates without inheriting chain-specific dependencies from the root
//! workspace.

pub mod client;
pub mod ohttp;
pub mod server;
pub mod store;

pub use client::{
    ClientConfig, ClientError, OhttpKeySource, PlinkoRpcClient, QueryTransport,
    TrustedMirrorAnchor, TrustedStateAnchor, DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_HINT_INIT_BYTES,
    DEFAULT_READ_TIMEOUT, MAX_OHTTP_KEYS_BYTES, MAX_OHTTP_RESPONSE_BYTES,
};
pub use ohttp::{
    decapsulate_query_response, decode_and_sanitize_bhttp_request, encapsulate_query_request,
    encode_minimal_bhttp_query_request, DecapsulatedQueryResponse, OhttpError, OhttpGateway,
    SanitizedBhttpRequest, DEFAULT_BHTTP_AUTHORITY, MAX_OHTTP_REQUEST_BYTES, MEDIA_TYPE_OHTTP_KEYS,
    MEDIA_TYPE_OHTTP_REQ, MEDIA_TYPE_OHTTP_RES, PATH_OHTTP_GATEWAY, PATH_OHTTP_KEYS,
};
pub use server::{
    PlinkoRpcServer, HEADER_CURRENT_STATE_EPOCH, HEADER_CURRENT_TABLE_EPOCH,
    HEADER_OLDEST_DELTA_EPOCH, HEADER_SNAPSHOT_DIGEST,
};
pub use store::{
    DeltaLookupError, QueryWindowError, RetentionConfig, ServedTable, SnapshotPayload, StoreError,
    TableHandle, SNAPSHOT_PAGE_SIZE,
};

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::Request;
    use hyper_util::rt::TokioIo;
    use plinko::multilevel::{BackendVariant, MultiLevelParams};
    use plinko::subtree::wire::{
        decode_delta_stream, decode_subtree_answer, encode_subtree_query, RpcManifest,
        SubtreeSnapshotHeader, MAX_WIRE_SNAPSHOT_HEADER_BYTES,
    };
    use plinko::subtree::{
        Blake3CompactSmt, SlotKeyMode, SubtreeMutation, SubtreeTable, SubtreeTableSpec,
        VerifiedSubtreeHintBuilder,
    };
    use std::net::SocketAddr;
    use tokio::net::{TcpListener, TcpStream};

    async fn spawn_server(server: PlinkoRpcServer) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = server.router();
        tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        addr
    }

    async fn send_http(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Vec<u8>,
    ) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
        let stream = TcpStream::connect(addr).await.unwrap();
        let io = TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = Request::builder()
            .method(method)
            .uri(path)
            .header("host", addr.to_string())
            .body(Full::new(Bytes::from(body)))
            .unwrap();
        let resp = sender.send_request(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec();
        (status, headers, bytes)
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

    #[tokio::test]
    async fn http_manifest_snapshot_deltas_query_window_eviction_and_rebuild() {
        let mut k0 = [0u8; 32];
        k0[31] = 1;
        let mut k1 = [0u8; 32];
        k1[0] = 0x42;
        k1[31] = 2;
        let mut k_absent = [0u8; 32];
        k_absent[0] = 0x77;
        k_absent[31] = 9;

        let (table, params) = make_table(1, vec![(k0, vec![0x11; 24]), (k1, vec![0x22; 24])]);
        let initial_root = table.root();
        let retention = RetentionConfig {
            max_delta_epochs: 3,
            max_query_window_epochs: 2,
            max_retained_snapshots: 2,
        };
        let handle = TableHandle::new("accounts", table, params, retention).unwrap();
        let server = PlinkoRpcServer::new();
        server.register_table(handle.clone()).unwrap();
        // Duplicate table name rejected.
        assert!(matches!(
            server.register_table(handle.clone()),
            Err(StoreError::DuplicateTable(_))
        ));

        let addr = spawn_server(server).await;

        // 1. GET /pir/v1/manifest
        let (status, headers, body) = send_http(addr, "GET", "/pir/v1/manifest", vec![]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get("cache-control").unwrap(), "no-store");
        let manifest = RpcManifest::decode(&body).unwrap();
        assert_eq!(manifest.tables.len(), 1);
        let entry = &manifest.tables[0];
        assert_eq!(entry.name, "accounts");
        assert_eq!(entry.spec.table_epoch, 1);
        assert_eq!(entry.state_epoch, 0);
        assert_eq!(entry.oldest_delta_from_epoch, 0);

        // 2. GET /pir/v1/tables/accounts/1/snapshots/0 -> streaming VerifiedSubtreeHintBuilder
        let (status, headers, snap_bytes) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/snapshots/0", vec![]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get("cache-control").unwrap(), "public, max-age=300");
        assert!(headers.get("etag").is_some());
        assert!(headers.get(HEADER_SNAPSHOT_DIGEST).is_some());

        let mut cursor: &[u8] = &snap_bytes;
        let hdr =
            SubtreeSnapshotHeader::read_from(&mut cursor, MAX_WIRE_SNAPSHOT_HEADER_BYTES).unwrap();
        let mut builder = VerifiedSubtreeHintBuilder::new(
            hdr.spec,
            hdr.params,
            &[0x99u8; 32],
            1,
            Blake3CompactSmt::new(),
            initial_root,
            Some(entry.snapshot_digest),
            hdr.state_epoch,
            hdr.backend_epoch,
            hdr.overflow,
        )
        .unwrap();
        builder.push_bytes(cursor).unwrap();
        let mut client = builder.finish().unwrap();

        // 3. Server advances 2 epochs BEFORE client sends an in-flight query for state_epoch 0!
        //    Because max_query_window_epochs = 2, the server must answer state_epoch 0 accurately
        //    using XOR undo without burning the client's backup hints.
        let u1 = handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k0,
                value: vec![0x33; 24],
            }])
            .unwrap();
        let u2 = handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k0,
                value: vec![0x44; 24],
            }])
            .unwrap();

        let mut rng = <rand_chacha::ChaCha20Rng as rand::SeedableRng>::from_seed([0x5Au8; 32]);
        let (query, mut pending) = match client.prepare_lookup(&k0, &mut rng).unwrap() {
            plinko::subtree::SubtreeLookupPlan::Query { query, pending } => (query, pending),
            plinko::subtree::SubtreeLookupPlan::Local(_) => panic!("expected PIR query"),
        };
        let q_bytes = encode_subtree_query(&query).unwrap();
        let (status, _, a_bytes) =
            send_http(addr, "POST", "/pir/v1/tables/accounts/query", q_bytes).await;
        assert_eq!(status, StatusCode::OK);
        let ans = decode_subtree_answer(&a_bytes).unwrap();
        assert_eq!(ans.state_epoch, 0);
        let val_at_epoch_0 = client.finish_lookup(&mut pending, ans, &mut rng).unwrap();
        // Client at epoch 0 MUST observe the epoch-0 value (0x11), NOT epoch-2 value (0x44)!
        assert_eq!(val_at_epoch_0, Some(vec![0x11; 24]));

        // Also check retained historical snapshot 0 is still downloadable while server is at epoch 2.
        let (status, _, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/snapshots/0", vec![]).await;
        assert_eq!(status, StatusCode::OK);

        // 4. Advance 2 more epochs (to state_epoch = 4; max_delta_epochs = 3 -> oldest = 1).
        let u3 = handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k1,
                value: vec![0x55; 24],
            }])
            .unwrap();
        let u4 = handle
            .apply_batch(&[SubtreeMutation::Delete { smt_key: k1 }])
            .unwrap();

        // Query for state_epoch 0 is now outside max_query_window_epochs -> 410 Gone.
        let (q_expired, mut pending_expired) =
            match client.prepare_lookup(&k_absent, &mut rng).unwrap() {
                plinko::subtree::SubtreeLookupPlan::Query { query, pending } => (query, pending),
                plinko::subtree::SubtreeLookupPlan::Local(_) => panic!("expected PIR query"),
            };
        let (status, headers, _) = send_http(
            addr,
            "POST",
            "/pir/v1/tables/accounts/query",
            encode_subtree_query(&q_expired).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::GONE);
        assert_eq!(headers.get(HEADER_CURRENT_TABLE_EPOCH).unwrap(), "1");
        assert_eq!(headers.get(HEADER_CURRENT_STATE_EPOCH).unwrap(), "4");
        client.abort_lookup(&mut pending_expired).unwrap();

        // Delta range 0..4 fell out of retention window -> 410 Gone with X-Plinko-Oldest-Delta-Epoch = 1.
        let (status, headers, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/deltas/0..4", vec![]).await;
        assert_eq!(status, StatusCode::GONE);
        assert_eq!(headers.get(HEADER_OLDEST_DELTA_EPOCH).unwrap(), "1");

        // Delta range 1..4 succeeds with default bounded caching + ETag and decodes to [u2, u3, u4].
        let (status, headers, delta_bytes) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/deltas/1..4", vec![]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get("cache-control").unwrap(), "public, max-age=300");
        assert!(headers.get("etag").is_some());
        let decoded_deltas = decode_delta_stream(&delta_bytes).unwrap();
        assert_eq!(decoded_deltas, vec![u2, u3, u4]);
        let _ = u1;

        // 5. Rebuild MUST strictly advance table_epoch (reusing table_epoch = 1 is rejected).
        let (same_epoch_table, same_params) = make_table(1, vec![(k0, vec![0x99; 24])]);
        assert_eq!(
            handle.rebuild(same_epoch_table, same_params).unwrap_err(),
            StoreError::TableEpochNotAdvanced {
                previous: 1,
                got: 1
            }
        );

        let (next_epoch_table, next_params) = make_table(2, vec![(k0, vec![0x99; 24])]);
        handle.rebuild(next_epoch_table, next_params).unwrap();
        assert_eq!(handle.table_epoch(), 2);
        assert_eq!(handle.state_epoch(), 0);

        // Old snapshot (table_epoch=1, state_epoch=4) stays servable in retained cache,
        // and new snapshot (table_epoch=2, state_epoch=0) is servable immediately.
        let (status, _, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/snapshots/4", vec![]).await;
        assert_eq!(status, StatusCode::OK);
        let (status, _, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/2/snapshots/0", vec![]).await;
        assert_eq!(status, StatusCode::OK);

        // Unpublished snapshot/delta 404 responses carry Cache-Control: no-store.
        let (status, headers, _) = send_http(
            addr,
            "GET",
            "/pir/v1/tables/accounts/2/snapshots/99",
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(headers.get("cache-control").unwrap(), "no-store");

        let (status, headers, _) = send_http(
            addr,
            "GET",
            "/pir/v1/tables/accounts/99/deltas/0..1",
            vec![],
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(headers.get("cache-control").unwrap(), "no-store");

        // Deltas for retired table_epoch=1 return 410 Gone (not 404).
        let (status, headers, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/deltas/1..4", vec![]).await;
        assert_eq!(status, StatusCode::GONE);
        assert_eq!(headers.get("cache-control").unwrap(), "no-store");
        assert_eq!(headers.get(HEADER_CURRENT_TABLE_EPOCH).unwrap(), "2");
        assert_eq!(headers.get(HEADER_CURRENT_STATE_EPOCH).unwrap(), "0");
    }

    #[test]
    fn cow_snapshot_shares_unchanged_pages_across_sparse_updates() {
        // Choose cut_depth=12 (4096 buckets * 226 B = 925,696 B -> 4 pages of 256 KiB).
        let spec = SubtreeTableSpec::new(12, 4, 24, SlotKeyMode::StoredKey, 1).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();
        let (table, _) = SubtreeTable::build(spec, Blake3CompactSmt::new(), []).unwrap();
        let handle = TableHandle::new("paged", table, params, RetentionConfig::default()).unwrap();
        let snap0 = handle.snapshot(1, 0).unwrap();
        assert!(snap0.pages.len() >= 3);

        // Mutate a key in bucket 0 (only page 0 is touched).
        let mut k0 = [0u8; 32];
        k0[31] = 7;
        handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k0,
                value: vec![0xAA; 24],
            }])
            .unwrap();
        let snap1 = handle.snapshot(1, 1).unwrap();
        assert_eq!(snap0.pages.len(), snap1.pages.len());
        assert!(!std::sync::Arc::ptr_eq(&snap0.pages[0], &snap1.pages[0]));
        for p in 1..snap0.pages.len() {
            assert!(
                std::sync::Arc::ptr_eq(&snap0.pages[p], &snap1.pages[p]),
                "unchanged page {p} must be shared via Arc"
            );
        }
    }

    #[tokio::test]
    async fn server_rejects_257th_table_and_preserves_manifest_for_256_tables() {
        let server = PlinkoRpcServer::new();
        for i in 0..plinko::subtree::wire::MAX_MANIFEST_TABLES {
            let (table, params) = make_table(1, vec![]);
            let handle =
                TableHandle::new(format!("t{i}"), table, params, RetentionConfig::default())
                    .unwrap();
            server.register_table(handle).unwrap();
        }
        let (extra_table, extra_params) = make_table(1, vec![]);
        let extra = TableHandle::new(
            "t_extra",
            extra_table,
            extra_params,
            RetentionConfig::default(),
        )
        .unwrap();
        assert_eq!(
            server.register_table(extra).unwrap_err(),
            StoreError::TooManyTables {
                max_tables: plinko::subtree::wire::MAX_MANIFEST_TABLES
            }
        );

        let addr = spawn_server(server).await;
        let (status, _, body) = send_http(addr, "GET", "/pir/v1/manifest", vec![]).await;
        assert_eq!(status, StatusCode::OK);
        let manifest = RpcManifest::decode(&body).unwrap();
        assert_eq!(
            manifest.tables.len(),
            plinko::subtree::wire::MAX_MANIFEST_TABLES
        );
    }

    #[tokio::test]
    async fn immutable_cache_headers_opt_in_and_delta_payload_too_large() {
        let mut k0 = [0u8; 32];
        k0[31] = 1;
        let (table, params) = make_table(1, vec![(k0, vec![0x11; 24])]);
        let handle = TableHandle::new("accounts", table, params, RetentionConfig::default())
            .unwrap()
            .with_max_delta_stream_bytes(300);
        let server = PlinkoRpcServer::new().with_immutable_cache_headers(true);
        server.register_table(handle.clone()).unwrap();

        handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k0,
                value: vec![0x22; 24],
            }])
            .unwrap();
        handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k0,
                value: vec![0x33; 24],
            }])
            .unwrap();

        let addr = spawn_server(server).await;

        // Opt-in immutable cache headers on snapshot and single-epoch in-budget delta.
        let (status, headers, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/snapshots/2", vec![]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get("cache-control").unwrap(),
            "public, max-age=31536000, immutable"
        );
        assert!(headers.get("etag").is_some());

        let (status, headers, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/deltas/0..1", vec![]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers.get("cache-control").unwrap(),
            "public, max-age=31536000, immutable"
        );
        assert!(headers.get("etag").is_some());

        // Combined 0..2 range exceeds the 300-byte PSD1 cap -> 413 Payload Too Large (no-store).
        let (status, headers, _) =
            send_http(addr, "GET", "/pir/v1/tables/accounts/1/deltas/0..2", vec![]).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(headers.get("cache-control").unwrap(), "no-store");
    }

    #[test]
    fn apply_batch_is_atomic_when_snapshot_header_exceeds_limit() {
        // Fill bucket 0 to capacity (4 entries) so a 5th key spills into overflow.
        let mut entries = Vec::new();
        for i in 0u8..4 {
            let mut k = [0u8; 32];
            k[31] = i + 1;
            entries.push((k, vec![0x10 + i; 24]));
        }
        let (table, params) = make_table(1, entries);
        let initial_root = table.root();
        let initial_handle =
            TableHandle::new("accounts", table, params, RetentionConfig::default()).unwrap();
        let snap0 = initial_handle.snapshot(1, 0).unwrap();
        // Set cap strictly above header-with-0-overflow but below header-with-1-overflow (+56 B).
        let handle = initial_handle.with_max_snapshot_header_bytes(snap0.header.len() + 10);

        let mut k_overflow = [0u8; 32];
        k_overflow[31] = 99;
        let err = handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k_overflow,
                value: vec![0xFF; 24],
            }])
            .unwrap_err();
        assert!(matches!(
            err,
            StoreError::Wire(plinko::subtree::wire::WireError::BudgetExceeded(_))
        ));

        // Live table, epoch, root, snapshot, and delta window must remain untouched at epoch 0.
        assert_eq!(handle.state_epoch(), 0);
        assert_eq!(handle.current_root(), initial_root);
        assert_eq!(
            handle.snapshot(1, 0).unwrap().snapshot_digest,
            snap0.snapshot_digest
        );
        assert!(handle.snapshot(1, 1).is_none());

        // An in-budget non-overflow update still succeeds cleanly after the rejected batch.
        let mut k_other_bucket = [0u8; 32];
        k_other_bucket[0] = 0x55;
        let upd = handle
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k_other_bucket,
                value: vec![0x77; 24],
            }])
            .unwrap();
        assert_eq!(upd.from_state_epoch, 0);
        assert_eq!(upd.to_state_epoch, 1);
        assert_eq!(handle.state_epoch(), 1);
    }
}
