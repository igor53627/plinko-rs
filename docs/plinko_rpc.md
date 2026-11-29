# `plinko-rpc`: HTTP and RFC 9458 OHTTP Transport for Verifiable PIR

`plinko-rpc` provides a chain-agnostic binary wire protocol and HTTP / RFC 9458
Oblivious HTTP (OHTTP) transport for `plinko::subtree` Verifiable Index PIR
(`docs/subtree_verifiable_pir.md`, `decision-3`, `TASK-40`).

Chain-specific record layouts, SMT hashers, and block-header verifiers stay in
consumer repositories. `plinko-rs` owns only the generic wire codecs
(`plinko::subtree::wire`) and the standalone `plinko-rpc/` transport crate.

## Crate Layout

| Path | Role | Dependencies |
|------|------|--------------|
| `plinko/src/subtree/wire.rs` | Sans-I/O versioned binary wire codecs (`WIRE_VERSION = 1`) | `plinko --no-default-features`, zero-import `wasm32-unknown-unknown` |
| `plinko-rpc/` | Excluded standalone Cargo workspace (`exclude = ["plinko-rpc"]` in root `Cargo.toml`) | `plinko` (`default-features = false`), `axum`, `tokio`, `reqwest` (`rustls-tls`), `ohttp` (`rust-hpke`), `bhttp` |

`plinko-rpc/` has its own `[workspace]` and `Cargo.lock` so it does not inherit
the root extractor's `reth` Git dependencies and does not add HTTP or OHTTP
dependencies to `plinko`.

```text
+--------------------+     GET /manifest, /snapshots, /deltas     +---------------------+
|  Consumer App /    | -----------------------------------------> |  CDN / Origin       |
|  PlinkoRpcClient   | <----------------------------------------- |  (PlinkoRpcServer)  |
|  + SubtreeClient   |                                            +---------------------+
+---------+----------+                                                       ^
          |                                                                  |
          | POST message/ohttp-req (BHTTP POST /tables/{name}/query)         |
          v                                                                  |
+--------------------+     forwards ciphertext (no client IP)                |
|  Independent       | ------------------------------------------------------+
|  OHTTP Relay       |     POST /pir/v1/ohttp -> OhttpGateway -> dispatch_query_bytes
+--------------------+
```

## Binary Wire Framing (`plinko::subtree::wire`)

Every top-level wire frame begins with a 4-byte ASCII magic tag followed by a
2-byte little-endian `WIRE_VERSION` (`1`). Decoders validate all declared counts
and byte lengths against explicit decode budgets before allocating memory, and
reject trailing bytes on slice decode.

| Magic | Type | Default Budget | Notes |
|-------|------|----------------|-------|
| `PTS1` | `SubtreeTableSpec` | exact frame | Validates `cut_depth`, `bucket_capacity`, `value_size`, `key_mode` |
| `PMP1` | `MultiLevelParams` | exact frame | Validates level count `1..=16`, backends, power-of-two block sizes |
| `PMQ1` | `MultiLevelQuery` | `4 MiB` | Bit-packed colors LSB-first; unused high padding bits must be `0` |
| `PMA1` | `MultiLevelAnswer` | `16 MiB` | Carries `snapshot_epoch`, `record_size`, `parity_0`, `parity_1` |
| `PSQ1` | `SubtreeLookupQuery<MultiLevelQuery>` | `4 MiB` | `table_epoch`, `state_epoch`, embedded `MultiLevelQuery` body |
| `PSA1` | `SubtreeLookupAnswer<MultiLevelAnswer>` | `16 MiB` | `table_epoch`, `state_epoch`, embedded `MultiLevelAnswer` body |
| `PSU1` | `SubtreeEpochUpdate` | `32 MiB` | Enforces `to_state_epoch > from_state_epoch`, `to_backend_epoch == from_backend_epoch + (!bucket_patches.is_empty())`, non-empty sorted non-overlapping sparse runs, `MAX_SUBTREE_UPDATE_EXPANDED_BYTES` |
| `PSD1` | `Vec<SubtreeEpochUpdate>` | `64 MiB`, `<= 4096` frames | Ordered contiguous chain (`table_epoch`, `state_epoch`, `backend_epoch` contiguous) |
| `PSS1` | `SubtreeSnapshotHeader` | `16 MiB` | Self-delimiting (`magic`, `ver`, `u32 payload_len`, `payload`) prepended directly before raw `database.bin`; strictly sorted canonical `overflow` keys |
| `PSM1` | `RpcManifest` | `1 MiB`, `<= 256` tables | Lists tables and OHTTP paths; intentionally omits any SMT root |

## HTTP and RFC 9458 OHTTP Routes

### `GET /pir/v1/manifest`

- Response: `200 OK`, `Content-Type: application/octet-stream` (`PSM1`), `Cache-Control: no-store`.
- Publishes `ohttp_keys_path`, `ohttp_gateway_path` (empty strings when OHTTP is disabled), and sorted `TableManifestEntry` items (`name`, `spec`, `params`, `hasher_id`, `state_epoch`, `backend_epoch`, `oldest_delta_from_epoch`, `snapshot_digest`).
- Never includes an SMT `root` field.

### `GET /pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}`

- Response: `200 OK`, `Content-Type: application/octet-stream`, strong `ETag`, `X-Plinko-Snapshot-Digest: <64-hex>`, and `Cache-Control: public, max-age=300` by default.
- Operators who guarantee durably monotonic `table_epoch` allocation across restarts under the same origin may opt into `Cache-Control: public, max-age=31536000, immutable` via `PlinkoRpcServer::with_immutable_cache_headers(true)`.
- Body: `PSS1` `SubtreeSnapshotHeader` immediately followed by raw `database.bin` bytes (`spec.database_bytes()`).
- Server storage uses `256 KiB` copy-on-write pages (`SNAPSHOT_PAGE_SIZE`) so sparse updates copy only touched pages and unchanged pages remain shared across retained snapshots and concurrent downloads.
- Misses (`404 Not Found`) always include `Cache-Control: no-store` so CDNs do not cache negative responses for unpublished epochs.
- **CDN Immutability Invariant:** Every `TableHandle::rebuild` (including rebuilds with unchanged geometry) must strictly advance `table_epoch` (`new_table_epoch > previous_table_epoch`). Reusing `table_epoch` is rejected with `StoreError::TableEpochNotAdvanced`.

### `GET /pir/v1/tables/{name}/{table_epoch}/deltas/{from}..{to}`

- Response: `200 OK`, `Content-Type: application/octet-stream` (`PSD1`).
- Caching: `Cache-Control: public, max-age=300` plus strong `ETag` when `from < to` (or `public, max-age=31536000, immutable` when `with_immutable_cache_headers(true)` is enabled); `Cache-Control: no-store` when `from == to` or on any error response.
- Status codes:
  - `400 Bad Request`: invalid table name, malformed range, `from > to`, or range exceeding `MAX_WIRE_DELTA_STREAM_FRAMES`.
  - `404 Not Found`: unknown table, unpublished `table_epoch > current_table_epoch`, `to > latest_state_epoch`, or non-boundary epoch.
  - `410 Gone`: `from < oldest_delta_from_epoch` (with `X-Plinko-Oldest-Delta-Epoch`), or retired `table_epoch < current_table_epoch` (with `X-Plinko-Current-Table-Epoch` and `X-Plinko-Current-State-Epoch`). Clients must re-bootstrap from a fresh snapshot.
  - `413 Payload Too Large`: encoded `PSD1` stream for the requested range exceeds the server's byte cap (default `MAX_WIRE_DELTA_STREAM_BYTES = 64 MiB`). Callers should split multi-transition ranges at committed epoch boundaries; if a single committed transition alone returns `413` (`sync_deltas` applies nothing), callers must bootstrap from a fresh authenticated snapshot at or after that transition.

### `POST /pir/v1/tables/{name}/query`

- Request: `Content-Type: application/octet-stream`, `PSQ1` frame (max `MAX_WIRE_QUERY_BYTES = 4 MiB`).
- Response: `200 OK`, `Content-Type: application/octet-stream` (`PSA1`), `Cache-Control: no-store`.
- Dispatch runs off the Tokio async worker via `tokio::task::spawn_blocking`.
- **Recent-Epoch Query Window:** If `query.state_epoch` is behind the server's current `state_epoch` by at most `min(max_query_window_epochs, max_delta_epochs)` retained delta steps, the server answers against the current database and applies exact XOR undo from the retained sparse `bucket_patches` to compute the bit-identical parity at `query.state_epoch` with zero extra database copies. This prevents in-flight queries crossing a block tick from burning client backup hints.
- Status codes:
  - `409 Conflict`: `query.state_epoch > current_state_epoch` (`X-Plinko-Current-State-Epoch`).
  - `410 Gone`: `query.table_epoch != current_table_epoch` or `query.state_epoch` outside the recent-epoch query window (`X-Plinko-Current-Table-Epoch`, `X-Plinko-Current-State-Epoch`).

### `GET /pir/v1/ohttp-keys` and `POST /pir/v1/ohttp`

Enabled when `PlinkoRpcServer::with_ohttp(OhttpGateway)` is configured (returns `404 Not Found` with `Cache-Control: no-store` when disabled).

- `GET /pir/v1/ohttp-keys`: `200 OK`, `Content-Type: application/ohttp-keys`, `Cache-Control: public, max-age=3600`. Serves the RFC 9458 key configuration list (`X25519Sha256`, `HKDF-SHA256`, `AES-128-GCM` / `ChaCha20Poly1305`). Clients must authenticate the key configuration out-of-band via `OhttpKeySource::Pinned` or `OhttpKeySource::FetchFromPath { path, expected_blake3 }` so a malicious gateway cannot serve per-IP distinct keys to link relayed queries back to client IP addresses (RFC 9458 Section 6.5.2 key-consistency threat, in addition to MITM/relay key substitution). Mismatched digests fail closed with `OhttpError::KeyDigestMismatch` before any query is encapsulated or transmitted.
- `POST /pir/v1/ohttp`: requires `Content-Type: message/ohttp-req` (`415 Unsupported Media Type` otherwise), body limit `MAX_OHTTP_REQUEST_BYTES` (`4 MiB + 64 KiB`), responds `200 OK` with `Content-Type: message/ohttp-res` and `Cache-Control: no-store`.
- Inner RFC 9292 BHTTP rules:
  - `PlinkoRpcClient` requires an `https://` `relay_url` per RFC 9458 (plaintext loopback is permitted only via `ClientConfig::with_insecure_http_relay_for_tests(true)`), sends queries over a dedicated credential-free no-redirect HTTP client (so origin `Authorization` headers never leak to the relay and `307` redirects cannot resend a POST or downgrade TLS), and emits only `content-type: application/octet-stream` and a constant canonical `:authority` (`"plinko-rpc"`).
  - `OhttpGateway` parses the inner BHTTP message, rejects any `Expect` header with an encapsulated `417 Expectation Failed` per RFC 9458 Section 5.1, strips every other request header outside the strict allowlist (`content-type`), and dispatches only `POST /pir/v1/tables/{name}/query` (returning inner `405` for non-POST and inner `404` for any other route).

## Trust Boundaries and Selective-Failure Rules

1. **Out-of-Band Consensus Root (`TrustedStateAnchor`):** Callers must supply `(state_epoch, root)` from an independently verified consensus source (light client, signed header, or state-root oracle). `PlinkoRpcClient::bootstrap_table` and `sync_deltas` never read `trusted_root` from `/manifest` or `SubtreeEpochUpdate.new_root`.
2. **Independent Mirror Authentication (`TrustedMirrorAnchor`):** `backend_epoch` and optional `snapshot_digest` (BLAKE3 of `database.bin`) are checked separately from the consensus root during streaming `VerifiedSubtreeHintBuilder` `HintInit`. Pinning `snapshot_digest` prevents bucket-slot permutation attacks that preserve the SMT root while changing bucket bytes.
3. **No Auto-Retry or Auto-Re-`HintInit` on `ClientPoisoned`:** If an online PIR answer fails SMT subtree verification (`SubtreeRootMismatch` or `MalformedBucket`), `SubtreeClient` transitions to `poisoned = true` and `PlinkoRpcClient::query_key` returns `ClientError::PoisonedVerification` immediately without retrying or fetching a new snapshot. Subsequent calls to `query_key` or `sync_deltas` return `ClientError::Poisoned` with zero network I/O. Per `docs/integrity.md` and `docs/subtree_verifiable_pir.md`, automatic retries or automatic re-`HintInit` would turn answer tampering into a selective-failure oracle that leaks the queried bucket index. Recovery requires explicit operator or user action (switch PIR provider/mirror, rotate seed, and re-bootstrap).

## Generic Pattern for Binding a Component Root to a Block Header

Applications with multiple verifiable state tables (for example, an accounts
tree and a secondary tree) should keep `plinko-rpc` generic by binding each
table's 32-byte SMT root into a domain-separated commitment inside their signed
block header:

```text
state_root = Hash("app-state-v1" || table_a_root || table_b_root || ...)
```

1. The light client verifies the block header's consensus signature and obtains
   the trusted `state_root` (or the individual component roots carried in the
   header, or a short sibling proof from `table_k_root` to `state_root`).
2. For each `plinko::subtree` table `k`, the consumer constructs
   `TrustedStateAnchor { state_epoch: header.height, root: table_k_root }`.
3. The consumer passes that `TrustedStateAnchor` and a separately obtained
   `TrustedMirrorAnchor` to `PlinkoRpcClient::bootstrap_table` and
   `sync_deltas`, and queries keys via `PlinkoRpcClient::query_key`.

## Build and Verification

See `docs/plinko_rpc_tigerstyle.md` for the full TigerStyle profile, resource-limits
table, and VOPR deterministic simulation suite.

```bash
# Native HTTP + RFC 9458 OHTTP unit, E2E, and VOPR simulation tests
cargo test --manifest-path plinko-rpc/Cargo.toml
cargo clippy --manifest-path plinko-rpc/Cargo.toml --lib -- -D warnings -D clippy::too_many_lines
cargo clippy --manifest-path plinko-rpc/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path plinko-rpc/Cargo.toml -- --check

# Core wire codec tests (--no-default-features) and zero-import WASM smoke test
cargo test --manifest-path plinko/Cargo.toml --no-default-features --lib subtree
./scripts/test_wasm_subtree.sh
```
