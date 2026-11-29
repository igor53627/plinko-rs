---
id: TASK-40
title: >-
  Design and implement plinko-rpc (wire codec + HTTP/OHTTP transport for
  verifiable PIR)
status: To Do
assignee: []
created_date: '2026-11-28T19:03:56Z'
updated_date: '2026-11-29T04:10:02Z'
labels: []
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add versioned sans-I/O binary wire codecs in plinko for plinko::subtree messages (zero-import wasm32-compatible) and an excluded standalone plinko-rpc/ workspace crate (decision-3) providing chain-agnostic HTTP + RFC 9458 OHTTP transport for verifiable PIR snapshots, sparse deltas, and unlinkable online queries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Versioned sans-I/O binary wire codecs in plinko (--no-default-features, zero-import wasm32) for SubtreeTableSpec, MultiLevelParams, snapshot/manifest headers (including overflow), SubtreeEpochUpdate, SubtreeLookupQuery, SubtreeLookupAnswer, MultiLevelQuery, and MultiLevelAnswer with strict decode budgets and roundtrip/corruption tests (1-level protocol and non-verifiable plinko::keyword codecs out of scope for this task)
- [ ] #2 Excluded standalone plinko-rpc/ workspace crate (exclude = ["plinko-rpc"] in root Cargo.toml, plinko default-features = false, CI jobs via --manifest-path plinko-rpc/Cargo.toml) implementing GET /pir/v1/manifest, immutable self-describing GET /pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch} (with overflow header), ordered per-epoch GET /pir/v1/tables/{name}/{table_epoch}/deltas/{from}..{to} (410 Gone on eviction), bounded recent-epoch query window on POST /pir/v1/tables/{name}/query, and RFC 9458 OHTTP gateway/client support (application/ohttp-keys, message/ohttp-req/res, stripped identifying BHTTP headers)
- [ ] #3 Trust & privacy enforcement plus E2E tests: plinko-rpc client requires caller-supplied (trusted_state_epoch, trusted_root) out-of-band (never from /manifest or update.new_root), authenticates mirror (snapshot_digest, backend_epoch) separately, never auto-retries or auto-re-HintInits on ClientPoisoned (SubtreeRootMismatch/MalformedBucket), and passes native HTTP+OHTTP E2E tests plus zero-import WASM wire-codec + SubtreeClient smoke verification
- [ ] #4 Generic plinko-rpc specification doc in docs/ covering wire framing, HTTP/OHTTP routes, trust boundaries, selective-failure recovery rules, and the generic pattern for binding a subtree root to an application block header (chain-specific PoaAccountSmt/PoaConfidentialSmt adapters live in ~/pse/2d per decision-3)
<!-- AC:END -->
