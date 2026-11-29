# TigerStyle Profile for `plinko-rpc`

This file is the project TigerStyle profile for `plinko-rpc/` and its wire codecs
in `plinko/src/subtree/wire.rs` (GitHub Issue #25, `TASK-41`). It specifies the
invariants, resource limits, enforcement gates, and VOPR simulation methodology
for the HTTP and RFC 9458 OHTTP transport layer.

## 1. Scope and Threat Model

| Block | In force | Reason |
|-------|----------|--------|
| Security: Cryptography | yes | RFC 9458 HPKE/OHTTP encapsulation, BLAKE3 snapshot/key digests, SMT subtree verification |
| Security: Own protocol | yes | Versioned binary framing (`PTS1`..`PSM1`, `WIRE_VERSION = 1`) and BHTTP allowlist |
| Concurrency | yes | `TableHandle` `RwLock`, `spawn_blocking` dispatch, async `query_key` future cancellation |
| Bounded memory | yes | Pre-allocation decode budgets, CoW snapshot paging, `max_hint_init_bytes` peak cap |
| Selective-failure safety | yes | One-shot `query_http` (no redirects, no retries), strict non-retry / non-re-`HintInit` on `ClientPoisoned` |

## 2. Profile Decisions

### 2.1 Assertions and Boundary Rule

- **Untrusted input never panics.** Every HTTP path parameter, header, body,
  BHTTP frame, OHTTP ciphertext, snapshot header, delta stream, and PIR answer
  returns `Result::Err` or an HTTP `4xx` response. Panicking on external input is
  a remote denial-of-service bug.
- **Internal invariants use `debug_assert!` / `debug_assert_eq!` with one
  condition per assertion.** Key internal invariant checks:
  - `ManagedTable::finish_snapshot_payload`: `snapshot_header_wire_len(...) == Some(header_bytes.len())` and `database_len == table.database().len()`.
  - `ManagedTable::debug_assert_invariants` (called after `apply_batch` and `rebuild`): `deltas.len() <= max_delta_epochs`, `retained_snapshots.len() <= max_retained_snapshots`, `max_snapshot_header_bytes <= MAX_WIRE_SNAPSHOT_HEADER_BYTES`, `max_delta_stream_bytes <= MAX_WIRE_DELTA_STREAM_BYTES`, strict delta chain contiguity (`table_epoch`, `state_epoch`, `backend_epoch`), and alignment with live `table` head.
  - `TableHandle::deltas_wire`: `encoded.len() == total_bytes` against the pre-computed `PSD1` byte length.
  - `SnapshotStreamState::push_chunk`: `fed_db_bytes <= expected_db_bytes`.
- **Never continue on suspect cryptographic state.** If `finish_lookup` poisons
  `SubtreeClient` (`SubtreeRootMismatch` or `MalformedBucket`), `query_key`
  returns `ClientError::PoisonedVerification` immediately with zero retries and
  zero snapshot re-fetches; all subsequent calls fail closed with
  `ClientError::Poisoned` and zero network I/O.

### 2.2 Function Length and Tooling Gate

- **Limit:** Every production function in `plinko-rpc/src/` is at most **70 lines**,
  configured in `plinko-rpc/clippy.toml` (`too-many-lines-threshold = 70`).
- **CI gate (`.github/workflows/ci.yml`):**
  - `cargo fmt --manifest-path plinko-rpc/Cargo.toml -- --check`
  - `cargo clippy --manifest-path plinko-rpc/Cargo.toml --lib -- -D warnings -D clippy::too_many_lines`
  - `cargo clippy --manifest-path plinko-rpc/Cargo.toml --all-targets -- -D warnings`
  - `cargo doc --manifest-path plinko-rpc/Cargo.toml --no-deps`
  - `cargo test --manifest-path plinko-rpc/Cargo.toml`
- **Arithmetic:** All untrusted lengths, counts, and memory estimates use checked
  arithmetic (`checked_add`, `checked_mul`, `u32::try_from`) with zero floats in
  budget or protocol paths.

### 2.3 Concurrency and Async Safety

- **Blocking CPU work off async workers:** Manifest encoding, snapshot lookup,
  delta encoding plus `ETag` BLAKE3 hashing, PIR query answering, and OHTTP HPKE
  decapsulation/encapsulation all run inside `tokio::task::spawn_blocking`.
- **Atomic mutation publication:** `TableHandle::apply_batch` checks a
  conservative upper bound on the post-batch `PSS1` header length and stages on
  a cloned `SubtreeTable` when near the cap, publishing `table`,
  `current_snapshot`, and `deltas` together only after encoding succeeds.
  `TableHandle::rebuild` re-checks `max_snapshot_header_bytes` under the write
  lock before mutating state.
- **Cancel-safe async lookups:** `PlinkoRpcClient::query_key` wraps
  `PendingSubtreeLookup` in an RAII `PendingLookupGuard` that calls
  `cancel_unsent_lookup` if dropped before network transmission and
  `abort_lookup` if dropped after transmission begins.
- **Isolated HTTP clients:** `download_http` handles origin/CDN `GET` requests
  (preserving caller auth headers and CDN redirects), while `query_http` is
  always internally built with `redirect::Policy::none()`, `retry::never()`,
  connect/read timeouts, and zero inherited default headers.

## 3. Resource Limits

Every external input and retained in-memory collection has an explicit upper bound:

| Limit | Value and Unit | Scope | Checked At | On Excess |
|-------|----------------|-------|------------|-----------|
| Table route name | `1..=64` ASCII `[a-zA-Z0-9_-]` | Per table / route | `plinko::subtree::wire::validate_table_name` | `WireError::InvalidValue` / HTTP `400` |
| Manifest tables | `MAX_MANIFEST_TABLES = 256` | Per `PlinkoRpcServer` | `PlinkoRpcServer::register_table` (under write lock), `RpcManifest::encode/decode` | `StoreError::TooManyTables` / `WireError::BudgetExceeded` |
| Manifest wire frame (`PSM1`) | `MAX_WIRE_MANIFEST_BYTES = 1 MiB` | Per response | `PlinkoRpcClient::fetch_manifest`, `RpcManifest::decode` | `WireError::BudgetExceeded` |
| OHTTP keys response | `MAX_OHTTP_KEYS_BYTES = 64 KiB` | Per `GET /ohttp-keys` | `PlinkoRpcClient::fetch_ohttp_keys` | `WireError::BudgetExceeded` |
| Query wire frame (`PSQ1`) | `MAX_WIRE_QUERY_BYTES = 4 MiB` | Per `POST /query` | Axum `DefaultBodyLimit`, `decode_subtree_query` | HTTP `413` / `400` |
| OHTTP request body | `MAX_OHTTP_REQUEST_BYTES = 4 MiB + 64 KiB` | Per `POST /ohttp` | Axum `DefaultBodyLimit`, `OhttpGateway::handle_encapsulated_request` | HTTP `413` / `400` |
| Answer wire frame (`PSA1`) | `MAX_WIRE_ANSWER_BYTES = 16 MiB` | Per query answer | `PlinkoRpcClient::send_direct_query_once`, `decode_subtree_answer_with_limit` | `WireError::BudgetExceeded` |
| OHTTP response body | `MAX_OHTTP_RESPONSE_BYTES = 16 MiB + 64 KiB` | Per `POST /ohttp` reply | `PlinkoRpcClient::send_ohttp_once` | `WireError::BudgetExceeded` |
| Snapshot header (`PSS1`) | `MAX_WIRE_SNAPSHOT_HEADER_BYTES = 16 MiB` (or tighter per-table cap) | Per snapshot | `ManagedTable::finish_snapshot_payload`, `TableHandle::apply_batch`, `TableHandle::rebuild`, `PlinkoRpcClient::bootstrap_table` | `StoreError::Wire(BudgetExceeded)` / `ClientError::Wire(BudgetExceeded)` |
| Snapshot CoW page size | `SNAPSHOT_PAGE_SIZE = 256 KiB` | Per page | `ManagedTable::build_full_snapshot_payload`, `build_cow_snapshot_payload` | Fixed chunk size |
| Single epoch update (`PSU1`) | `MAX_WIRE_UPDATE_BYTES = 32 MiB`, expanded `MAX_SUBTREE_UPDATE_EXPANDED_BYTES` | Per epoch transition | `encode_epoch_update`, `decode_epoch_update_with_limit` | `WireError::BudgetExceeded` |
| Delta stream (`PSD1`) | `MAX_WIRE_DELTA_STREAM_FRAMES = 4,096` frames, `MAX_WIRE_DELTA_STREAM_BYTES = 64 MiB` (or tighter per-table cap) | Per `GET /deltas/{from}..{to}` | `TableHandle::deltas_wire` (pre-checked before clone/encode), `PlinkoRpcClient::fetch_deltas` | `DeltaLookupError::TooManyFrames` (`400`), `ResponseTooLarge` (`413`) |
| Retained deltas / snapshots / query window | `RetentionConfig` defaults: `256` deltas, `2` historical snapshots, `8`-epoch query window | Per `TableHandle` | `TableHandle::apply_batch`, `TableHandle::rebuild`, `TableHandle::answer_query` | Oldest evicted; out-of-window returns HTTP `410 Gone` |
| Client `HintInit` peak memory | `DEFAULT_MAX_HINT_INIT_BYTES = 512 MiB` (configurable via `ClientConfig::max_hint_init_bytes`) | Per `bootstrap_table` | `validate_hint_init_budget` (before `VerifiedSubtreeHintBuilder::new`) | `ClientError::Wire(BudgetExceeded)` |
| Client HTTP timeouts | `DEFAULT_CONNECT_TIMEOUT = 10 s`, `DEFAULT_READ_TIMEOUT = 30 s` (configurable) | Per socket connect / read | `build_http_client` | `ClientError::Transport` |
| Client error body read | `4,096` bytes | Per non-200 HTTP response | `read_error_text` | Truncated cleanly |

## 4. VOPR / Swarm Deterministic Simulation and Boundary Suite

`plinko-rpc/tests/vopr_sim.rs` implements TigerStyle simulation testing:

- **Seeded Swarm Simulation (`PLINKO_VOPR_SEED`):** Runs deterministic multi-step
  state-machine simulations across swarm weight profiles (`Balanced`,
  `ChurnHeavy`, `FaultHeavy`) with a paired independent KV reference oracle per
  committed `(table_epoch, state_epoch)`.
- **Fault Injection:** Exercises mid-flight future cancellation, `307` redirects,
  `409`/`410`/`413` responses, truncated snapshot streams, digest/root
  mismatches, and bit-flipped answers causing `ClientPoisoned` (asserting zero
  retries, zero re-`HintInit`, and zero network requests after poisoning).
- **Positive and Negative Space Boundaries:** Hammers `limit - 1`, `limit`, and
  `limit + 1` on `MAX_MANIFEST_TABLES`, `max_delta_stream_bytes` (including the
  10-byte empty `PSD1` frame), `max_snapshot_header_bytes`,
  `max_hint_init_bytes` (including `threads = 0` vs `threads = 1` equivalence),
  `max_query_window_epochs`, `max_delta_epochs`, and randomized wire frame
  truncation/mutation.

```bash
# Run the full suite including VOPR and boundary tests
cargo test --manifest-path plinko-rpc/Cargo.toml

# Reproduce a specific VOPR seed
PLINKO_VOPR_SEED=424242 cargo test --manifest-path plinko-rpc/Cargo.toml --test vopr_sim -- --nocapture
```
