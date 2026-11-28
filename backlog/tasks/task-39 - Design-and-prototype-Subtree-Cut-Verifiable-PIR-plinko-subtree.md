---
id: TASK-39
title: Design and prototype Subtree-Cut Verifiable PIR (plinko::subtree)
status: Done
assignee: []
created_date: '2026-11-28T16:48:31Z'
updated_date: '2026-11-28T17:34:30Z'
labels: []
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Design, specify, implement, and benchmark a generic Subtree-Cut Verifiable Index PIR module (plinko::subtree) over fixed-depth 256-bit Sparse Merkle Trees, reusing IndexPirClient (MultiLevelClient and protocol::Client) with streaming HintInit verification, sparse XOR deltas, overflow soundness, and WASM support.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Canonical design specification in docs/subtree_verifiable_pir.md covering protocol, SMT folding, TopCap updates, overflow soundness, selective-failure leakage rules, and measured benchmarks
- [x] #2 Generic plinko::subtree module (SmtHasher, Keccak256Smt, Blake3Smt, SubtreeTable, TopCap, SubtreeClient<B, H>, VerifiedSubtreeHintBuilder, sparse bucket deltas, PLNKSMTV checkpoint format) compiling cleanly on wasm32-unknown-unknown --no-default-features
- [x] #3 CLI benchmark bench_subtree measuring 100k, 1M, and 10M scales (including 2d-style DerivedKey accounts) against plinko::multilevel FlatB
- [x] #4 Unit and end-to-end tests covering membership, non-membership, overflow soundness, live deltas, tampered answer/delta detection, checkpoint round-trip, and WAL hint retirement
<!-- AC:END -->
