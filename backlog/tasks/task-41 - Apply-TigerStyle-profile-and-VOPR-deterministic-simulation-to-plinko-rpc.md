---
id: TASK-41
title: Apply TigerStyle profile and VOPR deterministic simulation to plinko-rpc
status: Done
assignee: []
created_date: '2026-11-29T10:47:54Z'
updated_date: '2026-11-29T10:55:35Z'
labels:
  - tigerstyle
  - plinko-rpc
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track GitHub Issue #25: enforce <= 70-line production functions with clippy.toml + CI gate, document resource limits profile, and add seeded VOPR/Swarm simulation + negative-space boundary suite for plinko-rpc.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All production functions in plinko-rpc/src/ are <= 70 lines with clippy::too_many_lines enforced in CI
- [x] #2 docs/plinko_rpc_tigerstyle.md documents TigerStyle profile, assertion rules, and full resource-limits table
- [x] #3 Seeded VOPR/Swarm deterministic simulation verifies paired-oracle KV equivalence, epoch monotonicity, cancel safety, and ClientPoisoned invariants across fault injection
- [x] #4 Positive/negative-space boundary suite tests limit-1, limit, limit+1 across store, server, and client caps
<!-- AC:END -->
