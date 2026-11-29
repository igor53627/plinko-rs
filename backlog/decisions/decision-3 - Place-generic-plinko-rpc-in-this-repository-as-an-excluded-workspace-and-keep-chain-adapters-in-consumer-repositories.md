---
updated_date: '2026-11-29T04:10:02Z'
title: >-
  Place generic plinko-rpc in this repository as an excluded workspace and keep
  chain adapters in consumer repositories
id: decision-3
date: '2026-11-29T03:12:51Z'
status: accepted
---
## Context

<!-- SECTION:CONTEXT:BEGIN -->
The `plinko` crate (`plinko/`) is a sans-I/O cryptographic library with a CI-enforced zero-import `wasm32-unknown-unknown` build (`--no-default-features`). With `plinko::keyword` (`TASK-22`) and `plinko::subtree` (`TASK-39`) merged, applications (starting with the `2d` POA network) need binary wire codecs and an HTTP + RFC 9458 OHTTP transport (`TASK-40`) to serve verifiable snapshots, sparse block deltas, and unlinkable online PIR queries.

Four packaging and architecture constraints govern placement:
- Putting async networking and HTTP/OHTTP dependencies (`tokio`, `axum`/`hyper`, `ohttp`/`hpke`) into `plinko` expands its dependency graph and compromises the zero-import WASM surface.
- Root `Cargo.toml` in `plinko-rs` is a non-virtual workspace whose root package (`plinko-rs`) pulls four Paradigm Reth git crates (`reth-*` at `v1.8.1`), pinning transitive `tokio`/`hyper`/`tower`/`rustls`/`ring`/`rand_core` versions in the root `Cargo.lock`. Adding `plinko-rpc` to root `[workspace] members` would couple `plinko-rpc` dependency resolution and `Cargo.lock` to Reth and unify `plinko` default `cli` features unless carefully avoided.
- Creating a separate Git repository for `plinko-rpc` before the wire format stabilizes doubles PR and version-pinning overhead while `plinko::subtree` and wire codecs evolve toward `0.5.0`.
- Putting `2d`-specific record layouts (`Chain.StateRoot.account_leaf/4` at 201/233 B, `confidential_balance_leaf/1` at 173..215 B, height-gated `v17_active?` 18-component `state_root` preimage, verifier/Postgres feeder) inside `plinko-rs` violates `decision-1` (keep `plinko-rs` a general PIR library for fixed-size records) and lets `2d` encoding drift from `2d` CI.
<!-- SECTION:CONTEXT:END -->

## Decision

<!-- SECTION:DECISION:BEGIN -->
Split responsibilities across three strict boundaries:

1. **Sans-I/O wire codecs in `plinko/`:** add versioned binary wire codecs directly in `plinko` for `plinko::subtree` transport messages (`SubtreeTableSpec`, `MultiLevelParams`, manifest/snapshot header including `overflow`, `SubtreeEpochUpdate`, `SubtreeLookupQuery`, `SubtreeLookupAnswer`, `MultiLevelQuery`, `MultiLevelAnswer`; 1-level `protocol::Query`/`Response` and non-verifiable `plinko::keyword` wire codecs stay out of `TASK-40` scope). All codecs compile under `--no-default-features` and `wasm32-unknown-unknown` with zero host imports and bounded decode budgets.
2. **Generic transport in `plinko-rpc/` as an excluded standalone workspace inside `plinko-rs`:** place `plinko-rpc/` in this repository with `exclude = ["plinko-rpc"]` in root `Cargo.toml` and its own `[workspace]` and `Cargo.lock` in `plinko-rpc/Cargo.toml` (matching `scripts/wasm_*_smoke/Cargo.toml`). `plinko-rpc` depends on `plinko = { path = "../plinko", default-features = false }`, never depends on root `plinko-rs`, and is built, linted, formatted, and tested explicitly in `.github/workflows/ci.yml` via `--manifest-path plinko-rpc/Cargo.toml`. It provides chain-agnostic HTTP + RFC 9458 OHTTP (BHTTP + HPKE) server/client transport:
   - `GET /pir/v1/manifest` (server-authenticated table list, latest `table_epoch`, `state_epoch`, `backend_epoch`, `snapshot_digest`, and `application/ohttp-keys` location/config)
   - `GET /pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}` (immutable, CDN-cacheable self-describing snapshot header with `spec`, `params`, `state_epoch`, `backend_epoch`, `snapshot_digest`, and `overflow` followed by `database.bin` bytes; `{table_epoch}` prevents CDN URL collisions when a table is rebuilt from `state_epoch = 0` with new geometry)
   - `GET /pir/v1/tables/{name}/{table_epoch}/deltas/{from}..{to}` (ordered per-epoch `SubtreeEpochUpdate` frames for a single `table_epoch`; `410 Gone` when `from` fell out of the retention window)
   - `POST /pir/v1/tables/{name}/query` (encapsulated via RFC 9458 OHTTP `message/ohttp-req` / `message/ohttp-res` over a gateway endpoint with pinned/fetched `application/ohttp-keys` and stripped identifying BHTTP headers; server retains a bounded recent-epoch window to serve in-flight queries across block ticks without burning backup hints)
   - Trust & selective-failure contract: callers must supply `(trusted_state_epoch, trusted_root)` out-of-band from an authenticated header source (never from `/manifest` or `SubtreeEpochUpdate.new_root`); `snapshot_digest` and `backend_epoch` are authenticated by the PIR server TLS/signature against untrusted CDN/relay tampering; on `ClientPoisoned` (`SubtreeRootMismatch` or `MalformedBucket`), `plinko-rpc` clients never auto-retry or directly re-fetch snapshots (`docs/integrity.md`).
3. **Chain/application adapters in consumer repositories:** keep `2d`-specific code (`PoaAccountSmt`, `PoaConfidentialSmt` with canonical fixed-size padding validation, 18-component `StateRoot` bundle emitted from Elixir alongside signed `blocks.state_root`, and verifier/Postgres feeder) inside `~/pse/2d` (for example under `~/pse/2d/native/`), depending on `plinko` and `plinko-rpc` by pinned commit or release tag, with a `2d`-side cross-language golden/NIF test verifying Rust `PoaAccountSmt`/`PoaConfidentialSmt` against `Chain.StateRoot` (including `v17_active?` transitions).

Decided by the owner (igor53627) on 2026-11-29 (`TASK-40`).
<!-- SECTION:DECISION:END -->

## Consequences

<!-- SECTION:CONSEQUENCES:BEGIN -->
- `plinko` keeps zero networking/runtime dependencies and its CI-enforced zero-import `wasm32-unknown-unknown` build; browser/WASM clients can encode and decode `plinko` wire frames directly over `fetch`/OHTTP without importing native `plinko-rpc` server crates.
- `plinko-rpc/` has an independent `Cargo.lock` completely decoupled from Reth, while `plinko-rs` CI validates `plinko` wire codecs, `plinko-rpc` HTTP/OHTTP E2E tests, clippy, and formatting atomically in one PR.
- `2d` owns `PoaAccountSmt`, `PoaConfidentialSmt`, and 18-root `StateRoot` emission inside `~/pse/2d`, catching any `account_leaf/4`, `confidential_balance_leaf/1`, or `v17_active?` change in `2d` CI via a Rust-vs-Elixir cross-test with zero consensus changes required for PIR.
- `plinko-rpc/` remains trivially extractable into a standalone repository once the wire protocol and release cadence stabilize.
<!-- SECTION:CONSEQUENCES:END -->

## Alternatives

<!-- SECTION:ALTERNATIVES:BEGIN -->
- **Feature-gated HTTP/OHTTP inside `plinko`:** adds async runtime and server crates directly to `plinko/Cargo.toml`, expanding the core crate dependency tree and complicating zero-import WASM audits.
- **Add `plinko-rpc` to root `[workspace] members`:** couples `plinko-rpc` `Cargo.lock` resolution and transitive versions (`tokio`, `hyper`, `tower`, `rustls`, `ring`, `rand_core`) to `reth v1.8.1` git dependencies.
- **Separate `plinko-rpc` Git repository from day one:** requires synchronized cross-repo PRs and commit bumps for every wire-format change before `0.5.0` stabilizes. As an excluded standalone workspace with its own `Cargo.toml` and `Cargo.lock`, `plinko-rpc/` can be extracted into a separate repository later with no code redesign.
- **Host the `2d` POA adapter inside `plinko-rs`:** violates `decision-1` scope and separates `PoaAccountSmt`/`PoaConfidentialSmt` from `2d` consensus tests.
<!-- SECTION:ALTERNATIVES:END -->

