# Subtree-Cut Verifiable PIR (`plinko::subtree`)

Status: prototype implemented in `plinko::subtree` (`plinko/src/subtree.rs`,
`plinko/src/subtree/client.rs`), benchmarked by `bench_subtree`, and tested in
unit tests (`TASK-39`).

This document specifies **Subtree-Cut Verifiable Index PIR**: a general
key-value PIR layer over `plinko::multilevel` (and `plinko::protocol`) that
cryptographically verifies **both membership and non-membership** of every
lookup against a single externally trusted 32-byte Sparse Merkle Tree (SMT)
root, using **1 index PIR query per lookup** (1 RTT).

Core index PIR (`plinko::protocol` and `plinko::multilevel`) remains unchanged
and provides no integrity on its own ([integrity.md](integrity.md),
`backlog/decisions/decision-2`). `plinko::subtree` sits strictly above
`IndexPirClient` by placing each prefix subtree inside one fixed-size PIR
record.

## Problem And Motivation

`plinko::keyword` (`KV-SCF`) hides the queried key from the server using 2
index PIR queries per lookup, but a malicious server can return a forged value
or tampered XOR delta without detection. Standard Merkle integrity overlays
listed in [integrity.md](integrity.md#mechanisms-that-were-not-selected) suffer
from steep costs:

- Storing a Merkle proof in each record causes one changed leaf to rewrite
  every record's delta.
- Traversing a Merkle path through PIR requires `O(log N)` PIR queries per
  lookup and consumes `O(log N)` backup hints.

When keys are uniform 256-bit hashes (such as `keccak256(address)` or
`blake3(key)`) committed in a 256-bit SMT, cutting the tree at depth `D` avoids
both problems:

```text
Depth 0  :               [ 32-byte trusted SMT root ]
                         /                          \
             ... top D levels = public TopCap (2^D * 32 B) ...
                       /                              \
Depth D  :   [ subroot 0 ]  [ subroot 1 ]  ...  [ subroot 2^D - 1 ]
                  |              |                       |
                  v              v                       v
PIR DB   :   [ bucket 0 ]   [ bucket 1 ]   ...   [ bucket 2^D - 1 ]
             (1 fixed-size PIR record per D-bit prefix; 1 query/lookup)
```

1. **Direct index addressing (1 PIR query, no Cuckoo hashing):** bucket index
   `p = prefix_D(smt_key)` is the MSB-first `D` bits of the 256-bit SMT key.
   There is no `table_seed`, no Cuckoo eviction chain, and no adversarial seed
   collision DoS.
2. **Full membership and non-membership verification:** the client retrieves
   all leaves under prefix `p`, folds them (plus any public overflow entries
   for `p`) into a 32-byte subtree root, and checks
   `computed_root == top_cap[p]` before committing hint promotion.
3. **O(1) sparse deltas per leaf mutation:** updating, inserting, or deleting
   one leaf changes only 1 bucket (`slot_size` bytes in an unordered bucket)
   and 1 `TopCap` leaf hash (32 bytes), propagating `D` hashes up `TopCap` to
   verify against the next signed root.
4. **Zero-trust streaming `HintInit`:** `VerifiedSubtreeHintBuilder` streams
   `database.bin` once, folds every bucket `0..2^D` into `TopCap`, checks
   `top_cap.root() == trusted_root`, stamps the table's `backend_epoch` onto
   `MultiLevelClient`, and feeds the same bytes into `MultiLevelHintBuilder`.
   Because slots inside each bucket are unordered, `trusted_root` authenticates
   the logical set of entries rather than their physical slot order; when
   streaming from an untrusted CDN or mirror, callers **must** pass
   `expected_snapshot_digest: Some(digest)` (the authenticated BLAKE3 digest
   from `SubtreeTable::snapshot_digest()`) so the mirror cannot permute slots
   and desynchronize client hints from the PIR server. Passing `None` is safe
   only when another trusted mechanism guarantees the exact serving bytes.

## Parameters And Geometry

A table is defined by `SubtreeTableSpec`:

| Parameter | Symbol | Range / Notes |
|---|---|---|
| Cut depth | `D` | `1..=20` (`M = 2^D` buckets); typical `12..=18` |
| Bucket capacity | `B` | `1..=65535` slots per bucket; chosen via `recommended_bucket_capacity(N, D, max_expected_overflows)` |
| Value size | `v` | Fixed byte length (`>= 1`) per table |
| Key mode | `SlotKeyMode` | `StoredKey` (`slot = 32 + v`) or `DerivedKey` (`slot = v`, key derived from `value` via `SmtHasher::derive_key`) |
| Table epoch | `table_epoch` | Major geometry epoch (increments on `D`, `B`, or `v` change; requires fresh `HintInit`) |

Derived sizes:

- `M = 2^D` buckets (`num_entries` for `IndexPirClient`)
- `record_size = 2 + B * slot_size` bytes (2-byte little-endian active slot
  count `u16` + `B` fixed-size slots; unused slots `count..B` must be zero)
- `database_bytes = M * record_size`
- `top_cap_leaf_bytes = M * 32` (in-memory `TopCap` binary heap uses `2 * M * 32`
  bytes so `apply_updates` recomputes the full root in `O(k * D)` hashes)

### Choosing `D` And `B`

With uniform 256-bit SMT keys, bucket occupancy follows `Poisson(lambda)` where
`lambda = N / 2^D`. `recommended_bucket_capacity(N, D, max_expected_overflows)`
searches upward from `max(ceil(lambda), 1)` for the smallest `B` whose
geometric Poisson-tail upper bound
`M * P(Poisson(lambda) = B + 1) / (1 - lambda / (B + 2))` is at most
`max_expected_overflows` (conservative by at most 1 slot on very small inputs).
Note that `max_expected_overflows` bounds the expected number of **overflowing
buckets** (not total spilled entries when a bucket overflows); for example
`0.05` yields zero overflow buckets in ~95% of builds:

- **Padding factor `B / lambda`** decreases as `lambda` grows (`3.28x` at
  `lambda = 6.1`, `2.43x` at `lambda = 15.3`, `1.92x` at `lambda = 38.1`).
- **2-level `MultiLevelParams::two_level` constraint:** `w_0 = next_power_of_two(max(2, ceil(sqrt(M)) / 2))`
  requires `next_power_of_two(kappa) <= w_0 / 2`:
  - `D = 14` (`16,384` buckets, `TopCap = 512 KiB`): supports `kappa <= 32`
  - `D = 16` (`65,536` buckets, `TopCap = 2 MiB`): supports `kappa <= 64`
  - `D = 18` (`262,144` buckets, `TopCap = 8 MiB`): supports `kappa <= 100` (`ratio = 128`)

## Bucket Layout And Unordered Sparse Deltas

```text
bucket[p] = count (u16 LE) | slot[0] | ... | slot[count - 1] | 0x00...0x00
  StoredKey  : slot = smt_key (32 B) | value (v B)
  DerivedKey : slot = value (v B), with smt_key = hasher.derive_key(value)
```

Slots inside a bucket are **unordered** (insert appends at `count`; update
overwrites `slot[j]` in place; delete promotes an overflow entry for `p` if one
exists, otherwise swap-removes `slot[count - 1]` and zeroes the vacated slot).

- **Wire delta savings:** updating one field (e.g. an 8-byte balance and
  8-byte nonce) in a 4 KiB bucket changes only ~16 bytes. `SparseBucketDelta`
  encodes sorted, non-overlapping `(offset_u32, xor_bytes)` runs (coalescing
  zero gaps `< 8` bytes), shrinking per-block wire deltas by **24x-87x** vs
  dense `record_size` XOR buffers.
- **Canonical verification:** on decode (`decode_and_validate_bucket`), the
  client rejects `count > B`, non-zero trailing padding, keys whose `prefix_D`
  does not equal `p`, `DerivedKey` failures, and duplicate keys; it then sorts
  the `<= B` decoded leaves + any overflow entries for `p` by `smt_key` before
  folding the subtree root.

## SMT Hashers (`SmtHasher`)

`plinko::subtree` is hash-agnostic through the `SmtHasher` trait and ships
three implementations:

1. **`Keccak256Smt` (uncompressed 256-level SMT):** `empty_node(256) = [0; 32]`,
   `empty_node(d) = keccak256(e(d+1) || e(d+1))`, `hash_node = keccak256(L || R)`.
   Bit-identical to the repository-defined 2D fixed-depth Keccak-256 Sparse
   Merkle Tree (supports `LeafHashMode::ValueOnly` + `DerivedKey` on a 20-byte
   address prefix). Note: this is **not** Ethereum's Merkle Patricia Trie
   (`stateRoot`), so an Ethereum execution block `stateRoot` is not a valid
   input to root checks.
2. **`Blake3Smt` (uncompressed 256-level SMT):** domain-separated BLAKE3
   (`"plinko-smt-node-v1"` / `"plinko-smt-leaf-v1"`).
3. **`Blake3CompactSmt` (compressed radix-Merkle SMT):** `TopCap` above `D` is
   a standard `2^D`-leaf binary Merkle tree (`"plinko-csmt-node-v1"`). Leaf
   values are hashed with `"plinko-csmt-val-v1"`; inside each bucket at depth
   `D`, empty buckets use `empty_node(D)`, single leaves hash once
   (`blake3("plinko-csmt-leaf-v1" || smt_key || leaf_hash)`), and multi-leaf
   subtrees split at the first diverging bit `split_bit` and hash
   `blake3("plinko-csmt-branch-v1" || split_bit_u16_le || left || right)`.
   Performs `2 * len - 1` hashes per bucket instead of `~240 * len`, giving
   ~50x-100x faster verification and streaming `HintInit` (including on
   single-threaded `wasm32`). Note: unlike `Keccak256Smt` and `Blake3Smt`,
   `Blake3CompactSmt`'s root depends on `cut_depth` `D`.

## Overflow Soundness

If a bucket `p` receives more than `B` live keys (for example before a major
`table_epoch` cutover from `D` to `D + 1`), excess entries live in the public
`overflow: BTreeMap<[u8; 32], Vec<u8>>` map.

- **Never trusted standalone:** `SubtreeClient` never returns an `overflow`
  entry without verifying `bucket[p] U overflow[p]` against `top_cap[p]`. A
  malicious server cannot forge an entry by injecting it into `overflow`.
- **Duplicate rejection:** `compute_bucket_subtree_root` rejects any key that
  appears in both `bucket[p]` and `overflow[p]`.
- **Local cache (`CachePolicy`):** under `LocalHit` or `ConstantTraffic`,
  `SubtreeClient` caches only **already-verified** bucket maps at the current
  `state_epoch` and invalidates bucket `p` whenever `cap_updates`,
  `bucket_patches`, or `overflow_ops` touch `p`. Under `ConstantTraffic`,
  decoy PIR answers are **also** verified against `top_cap[decoy_bucket]`
  before committing backup hint promotion.

## Integrity, Deltas, And Selective-Failure Privacy

1. **Pre-commit answer verification:** `SubtreeClient::finish_lookup` borrows
   `&mut PendingSubtreeLookup` (leaving `pending` intact on retryable
   epoch/backend errors), stages reconstruction via
   `IndexPirClient::plan_finish_batch`, and verifies
   `VerifiableIndexPirClient::plan_finish_queried_value` against
   `top_cap[queried_bucket]` (plus `plan_finish_values` against
   `top_cap[pending.bucket_idx]` whenever a backend such as `protocol::Client`
   answers a cached bucket via an internal decoy) **before** calling
   `commit_finish_batch`. A corrupt answer or decoy is never XORed into a
   promoted backup hint.
2. **Delta verification:**
   - `apply_epoch_update(update, trusted_state_epoch, trusted_backend_epoch, trusted_root, threads)`
     requires an externally authenticated
     `(trusted_state_epoch, trusted_backend_epoch, trusted_root)` tuple,
     verifies `update.to_state_epoch == trusted_state_epoch` and that the
     planned post-update backend epoch matches `trusted_backend_epoch`
     (preventing empty-vs-nonempty `bucket_patches` from desynchronizing
     `backend_epoch` while allowing pure overflow-only transitions), stages
     `TopCap` updates on a clone, checks
     `computed_root == update.new_root == trusted_root`, enforces
     `MAX_SUBTREE_UPDATE_EXPANDED_BYTES` (256 MiB, matched by
     `SubtreeTable::apply_batch`), validates all sparse bucket patches and
     overflow ops, and stages `prepare_index_deltas_owned` before committing
     anything.
   - If a malicious server pairs valid `TopCap` updates (matching `trusted_root`)
     with a tampered `SparseBucketDelta` (or omits an individual bucket patch
     inside a non-empty batch), `TopCap` holds the true subtree root, so the
     first lookup touching an affected hint reconstructs a corrupt or stale
     bucket. The lookup then fails with `SubtreeRootMismatch`, or with
     `MalformedBucket` when the corrupt bucket fails structural decoding (for
     example, a slot count above `bucket_capacity`). Both errors poison the
     client; callers should check `is_poisoned()` rather than match a single
     error variant.
3. **Poisoning and selective-failure leakage ([integrity.md](integrity.md#effect-of-a-wrong-answer)):**
   - On `SubtreeRootMismatch` or `MalformedBucket`, `finish_lookup` aborts the
     spent hint without promoting the record and sets `poisoned = true`,
     refusing further `prepare_lookup` calls (`ClientPoisoned`).
   - **Operational rule:** an active malicious server can flip 1 bit in only
     one of the two answer parities (`parity_0` or `parity_1`) to test whether
     the client aborts; if the client immediately alerts the server, retries,
     or triggers `HintInit` on the same identifiable session, the server learns
     which parity held the real subset. Callers **must not** expose
     verification failures to the untrusted PIR server; route online queries
     through OHTTP (`SubtreeLookupQuery` omits `session_id` and `query_id`) and
     re-run `HintInit` with a fresh master seed out-of-band or against another
     mirror.

## Checkpointing (`PLNKSMTV`) And WAL Recovery

`SubtreeClient::write_checkpoint` / `read_checkpoint_with_limit` persists:

- 84-byte header (`PLNKSMTV`, version `1`, `SubtreeTableSpec`, `state_epoch`,
  `cache_policy`, `overflow_count`, `backend_len`, 32-byte `SmtHasher::hasher_id`),
- `2^D` `TopCap` subtree roots (`2^D * 32` bytes),
- `overflow` entries,
- serialized backend state (`PLNKMLH1` or 1-level `protocol::Client` state;
  secret master seeds are never written to checkpoints),
- trailing 32-byte BLAKE3 checksum.

Restoring enforces `max_bytes` (default `512 MiB`) before allocating. Crash
recovery follows the same WAL contract as `KeywordClient`: checkpoint at idle
boundaries (`queries_in_flight() == 0`), durably log `pending.hint_id()` before
transmitting a query, and call `SubtreeClient::retire_hints` on restore before
issuing any new lookup.

## Measured Benchmarks (`bench_subtree`, Apple M3 Ultra)

Measured on Apple M3 Ultra (32 cores, `RUSTFLAGS="--cfg aes_armv8"`, release
build) with `DerivedKey` (20-byte address prefix), `Q = 1,024`,
`max_expected_overflows = 0.05`, and 100-account live block deltas. Every run
verified `HintInit` against the SMT root, 100 online lookups (50 hits / 50
misses), and a post-delta lookup.

Reproduce:

```bash
RUSTFLAGS="--cfg aes_armv8" cargo build --release -p plinko --bin bench_subtree
./target/release/bench_subtree --num-keys 1000000 --cut-depth 16 --value-size 117 \
  --key-mode derived --hasher keccak256 --kappa 64 --query-budget 1024
```

```text
+-----------------------------------+-------------------+-------------------+-------------------+-------------------+-------------------+
| Metric (DerivedKey, Q=1024, 32T)  | 100k 2D-acct      | 1M 2D-acct        | 1M compact        | 1M compact        | 10M compact       |
|                                   | val=117B, D=14    | val=117B, D=16    | val=32B, D=16     | val=32B, D=16     | val=32B, D=18     |
|                                   | keccak256, k=32   | keccak256, k=64   | keccak256, k=64   | compact-b3, k=64  | compact-b3, k=64  |
+-----------------------------------+-------------------+-------------------+-------------------+-------------------+-------------------+
| Buckets M / capacity B (max load) | 16,384 / 20 (17)  | 65,536 / 37 (32)  | 65,536 / 37 (32)  | 65,536 / 37 (33)  | 262,144 / 73 (70) |
| Overflow entries                  | 0                 | 0                 | 0                 | 0                 | 0                 |
| Record size / database.bin        | 2.29 KiB / 36.6M  | 4.23 KiB / 270.7M | 1.16 KiB / 74.1M  | 1.16 KiB / 74.1M  | 2.28 KiB / 584.5M |
| Padding ratio vs raw slots        | 3.28x             | 2.43x             | 2.43x             | 2.43x             | 1.92x             |
| TopCap (leaves) / Hint RAM        | 512 KiB / 16.0M   | 2.0 MiB / 33.4M   | 2.0 MiB / 9.14M   | 2.0 MiB / 9.14M   | 8.0 MiB / 21.0M   |
| Build + full SMT fold (32T)       | 237.5 ms          | 2.46 s            | 2.46 s            | 445.1 ms          | 5.09 s            |
| Verified HintInit (32T)           | 249.8 ms          | 2.19 s            | 1.80 s            | 98.8 ms           | 498.6 ms          |
| Online prep / server / verify     | 28 / 75 / 292 us  | 71 / 264 / 683 us | 74 / 139 / 717 us | 34 / 85 / 9.9 us  | 152 / 694 / 68 us |
| Online L0 upload / reply          | 224 B / 4.57 KiB  | 512 B / 8.46 KiB  | 512 B / 2.32 KiB  | 512 B / 2.32 KiB  | 1.12 KiB / 4.57K  |
| 100-upsert delta wire (vs dense)  | 4.85 KiB (47.1x)  | 4.85 KiB (87.2x)  | 4.85 KiB (23.9x)  | 4.85 KiB (23.9x)  | 4.85 KiB (47.1x)  |
| 100-upsert UpdateHint (32T)       | 2.66 ms           | 4.92 ms           | 2.27 ms           | 2.33 ms           | 2.56 ms           |
+-----------------------------------+-------------------+-------------------+-------------------+-------------------+-------------------+
```

Additional 1M reference point (`val = 117 B`, `DerivedKey`, `D = 16`, `compact-blake3`, `kappa = 64`):
- `Verified HintInit (32T)` = `443.5 ms`, `finish + SMT verify` = `13.7 us`, `100-upsert UpdateHint (32T)` = `4.64 ms`.

### Comparison With `plinko::keyword` (`KV-SCF`) At 1M Keys (`val = 32 B`, `kappa = 64`)

| Property | `plinko::keyword` (`KV-SCF`) | `plinko::subtree` (`compact-b3`, `DerivedKey`) | `plinko::subtree` (`keccak256`, `DerivedKey`) |
|---|---|---|---|
| Queries / RTT | 2 queries / 1 RTT | **1 query** / 1 RTT | **1 query** / 1 RTT |
| Cryptographic integrity | None (server trusted) | **Full SMT (membership + non-membership)** | **Full 2D fixed-depth Keccak-256 SMT** |
| `database.bin` | **42.4 MiB** | 74.1 MiB | 74.1 MiB |
| Hint estimate + `TopCap` heap | **2.89 MiB** | 13.14 MiB (`9.14 hint est. + 4.0 TopCap`) | 13.14 MiB (`9.14 hint est. + 4.0 TopCap`) |
| `HintInit` (32T) | **53.4 ms** | 98.8 ms (verified!) | 1.80 s (verified!) |
| Online L0 upload | 1.19 KiB | **512 B** (2.3x smaller) | **512 B** (2.3x smaller) |
| Online reply | **640 B** | 2.32 KiB | 2.32 KiB |
| Seed-collision DoS | Possible with public seed | **Immune** (hash-addressed SMT) | **Immune** (hash-addressed SMT) |

**Rule of thumb:**
- Use **`plinko::subtree`** for SMT-backed hot state tables (10k to 10M keys)
  where clients need cryptographic verification against a signed state root and
  minimal query upload.
- Use **`plinko::keyword` (`KV-SCF`)** for non-SMT tables, large-payload
  self-verifying directories (e.g. PQ public keys verified against a hash
  fetched from `plinko::subtree`), rolling recent-history rings, or >10M tables
  where minimum `HintInit` download and client RAM dominate.

## WebAssembly (`wasm32-unknown-unknown`)

`plinko::subtree` compiles with `--no-default-features --target wasm32-unknown-unknown`
with zero host imports, clamping `VerifiedSubtreeHintBuilder` and
`SubtreeTable::build_with_threads` worker counts to `1`. The CI-enforced
zero-import WASM E2E smoke test runs via `./scripts/test_wasm_subtree.sh`
(`scripts/wasm_subtree_smoke/`), exercising both `MultiLevelClient`
(`Blake3CompactSmt`) and 1-level `protocol::Client` (`Keccak256Smt`).
