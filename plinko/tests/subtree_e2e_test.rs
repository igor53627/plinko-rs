//! End-to-end tests for `plinko::subtree` over 1-level `plinko::protocol::Client`
//! (both through the `plinko_hints` binary and via `ProtocolClient::offline_init`).
//!
//! Exercises:
//! 1. `plinko_hints` -> `HintSet` -> `SubtreeClient<ProtocolClient, Keccak256Smt>`
//!    with `DerivedKey`, overflow buckets, repeat lookups hitting `ProtocolClient`'s
//!    internal cache (emitting internal decoys), live `SubtreeEpochUpdate` deltas,
//!    retryable epoch errors, `PLNKSMTV` + `PLNKSTAT` checkpoints, tight decode
//!    budgets, and WAL `retire_hints`.
//! 2. Tampered internal decoy answer detection on `SubtreeClient<ProtocolClient, _>`
//!    (even when both the cached bucket and decoy bucket would otherwise decode).

use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use plinko::hints::HintSet;
use plinko::keyword::CachePolicy;
use plinko::protocol::{
    Client as ProtocolClient, ProtocolParams, Response as ProtocolResponse,
    Server as ProtocolServer,
};
use plinko::subtree::{
    Blake3CompactSmt, Keccak256Smt, SlotKeyMode, SubtreeClient, SubtreeClientError, SubtreeError,
    SubtreeLookupAnswer, SubtreeLookupPlan, SubtreeMutation, SubtreeTable, SubtreeTableSpec,
};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

fn work_dir(name: &str) -> PathBuf {
    let dir: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("subtree_e2e_{name}_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("create work dir");
    dir
}

fn remove_work_dir(dir: &Path) {
    let _ = fs::remove_dir_all(dir);
}

fn run_plinko_hints(
    db_path: &Path,
    seed: &[u8; 32],
    record_size: usize,
    entries_per_block: usize,
    lambda: usize,
    hint_path: &Path,
    seed_path: &Path,
) -> HintSet {
    let seed_hex: String = seed.iter().map(|b| format!("{b:02x}")).collect();
    fs::write(seed_path, format!("{seed_hex}\n")).expect("write seed file");

    let output: Output = Command::new(env!("CARGO_BIN_EXE_plinko_hints"))
        .arg("--db-path")
        .arg(db_path)
        .arg("--record-size")
        .arg(record_size.to_string())
        .arg("--entries-per-block")
        .arg(entries_per_block.to_string())
        .arg("--lambda")
        .arg(lambda.to_string())
        .arg("--seed-file")
        .arg(seed_path)
        .arg("--threads")
        .arg("2")
        .arg("--output")
        .arg(hint_path)
        .output()
        .expect("run plinko_hints");

    assert!(
        output.status.success(),
        "plinko_hints failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let file: File = File::open(hint_path).expect("open hint file");
    HintSet::read_from(BufReader::new(file)).expect("read HintSet")
}

fn synth_2d_account(id: u64, balance: u64, nonce: u64) -> ([u8; 32], Vec<u8>) {
    let mut val: Vec<u8> = vec![0u8; 48];
    let addr = Keccak256Smt::hash_bytes(&id.to_le_bytes());
    val[..20].copy_from_slice(&addr[..20]);
    val[20..28].copy_from_slice(&balance.to_le_bytes());
    val[28..36].copy_from_slice(&nonce.to_le_bytes());
    let key: [u8; 32] = Keccak256Smt::hash_bytes(&val[..20]);
    (key, val)
}

#[test]
fn subtree_over_plinko_hints_and_protocol_client_repeat_lookups_deltas_and_checkpoints() {
    let dir: PathBuf = work_dir("protocol_e2e");
    let hasher = Keccak256Smt::with_derived_key_prefix(20);
    // D = 5 (32 buckets), cap = 3 -> forces overflow across 120 accounts.
    let spec: SubtreeTableSpec =
        SubtreeTableSpec::new(5, 3, 48, SlotKeyMode::DerivedKey, 3).expect("spec");
    let initial: Vec<([u8; 32], Vec<u8>)> = (0..120u64)
        .map(|i| synth_2d_account(i, i * 1_000_000, i))
        .collect();
    let (mut table, stats) =
        SubtreeTable::build_with_threads(spec.clone(), hasher.clone(), initial.clone(), 2)
            .expect("build table");
    assert!(stats.overflow_entries > 0, "expected overflow entries");

    let db_path: PathBuf = dir.join("subtree_db.bin");
    fs::write(&db_path, table.database()).expect("write db");

    let lambda: usize = 16;
    let params: ProtocolParams =
        ProtocolParams::new(spec.num_buckets(), spec.record_size(), None, lambda, None)
            .expect("ProtocolParams");
    let master_seed: [u8; 32] = [0x5Au8; 32];
    let query_seed: [u8; 32] = [0xA5u8; 32];

    let hint_set: HintSet = run_plinko_hints(
        &db_path,
        &master_seed,
        spec.record_size(),
        params.block_size,
        lambda,
        &dir.join("hints.bin"),
        &dir.join("seed.hex"),
    );

    let proto_client: ProtocolClient =
        ProtocolClient::from_hints(params.clone(), master_seed, query_seed, hint_set)
            .expect("ProtocolClient::from_hints");
    let mut proto_server: ProtocolServer =
        ProtocolServer::new(params.clone(), 0, table.database()).expect("ProtocolServer::new");

    let mut client: SubtreeClient<ProtocolClient, Keccak256Smt> = SubtreeClient::new(
        spec.clone(),
        proto_client,
        hasher.clone(),
        table.top_cap().clone(),
        table.state_epoch(),
        table.overflow().clone(),
    )
    .expect("SubtreeClient::new");

    let mut rng = ChaCha20Rng::seed_from_u64(0x2D_0001);

    // 1. First lookup (cold) + immediate repeat lookup of the SAME key under CachePolicy::Off:
    // the second lookup hits ProtocolClient's internal cache and issues an internal decoy for d != p.
    // Both must succeed and verify against TopCap without false poisoning.
    let target_key: [u8; 32] = initial[0].0;
    for pass in 0..2 {
        let SubtreeLookupPlan::Query { query, mut pending } = client
            .prepare_lookup(&target_key, &mut rng)
            .expect("prepare_lookup")
        else {
            panic!("expected Query under CachePolicy::Off");
        };
        let resp: ProtocolResponse = proto_server.answer(&query.query).expect("server answer");
        let got: Option<Vec<u8>> = client
            .finish_lookup(
                &mut pending,
                SubtreeLookupAnswer {
                    table_epoch: spec.table_epoch,
                    state_epoch: table.state_epoch(),
                    answer: resp,
                },
                &mut rng,
            )
            .unwrap_or_else(|e| panic!("pass {pass} failed: {e}"));
        assert_eq!(got, table.get(&target_key));
    }

    // Also verify proven non-membership.
    let (missing_key, _) = synth_2d_account(999_999, 0, 0);
    let SubtreeLookupPlan::Query {
        query: mq,
        pending: mut mp,
    } = client
        .prepare_lookup(&missing_key, &mut rng)
        .expect("prepare miss")
    else {
        panic!("expected query");
    };
    let mresp: ProtocolResponse = proto_server.answer(&mq.query).expect("miss answer");
    assert_eq!(
        client
            .finish_lookup(
                &mut mp,
                SubtreeLookupAnswer {
                    table_epoch: spec.table_epoch,
                    state_epoch: table.state_epoch(),
                    answer: mresp,
                },
                &mut rng,
            )
            .expect("finish miss"),
        None
    );

    // 2. Apply live mutations (including updating target_key already in ProtocolClient.cache!).
    let mut batch: Vec<SubtreeMutation> = Vec::new();
    for i in 0..6u64 {
        let (k, v) = synth_2d_account(i, 777_000_000 + i, 99 + i);
        batch.push(SubtreeMutation::Upsert {
            smt_key: k,
            value: v,
        });
    }
    let (del_key, _) = synth_2d_account(10, 0, 0);
    batch.push(SubtreeMutation::Delete { smt_key: del_key });
    let (ins_key, ins_val) = synth_2d_account(500, 42_000_000, 1);
    batch.push(SubtreeMutation::Upsert {
        smt_key: ins_key,
        value: ins_val,
    });

    let update = table.apply_batch(&batch).expect("apply_batch");
    if !update.bucket_patches.is_empty() {
        proto_server = ProtocolServer::new(
            params.clone(),
            proto_server.database_version() + 1,
            table.database(),
        )
        .expect("updated ProtocolServer");
    }

    client
        .apply_epoch_update(
            &update,
            table.state_epoch(),
            table.backend_epoch(),
            table.root(),
            2,
        )
        .expect("client apply_epoch_update");
    assert_eq!(client.root(), table.root());

    // Re-query updated target_key (still in ProtocolClient.cache, updated by delta),
    // deleted key, and newly inserted key.
    for key in [target_key, del_key, ins_key] {
        let SubtreeLookupPlan::Query { query, mut pending } = client
            .prepare_lookup(&key, &mut rng)
            .expect("post-delta prepare")
        else {
            panic!("expected query");
        };
        let resp: ProtocolResponse = proto_server
            .answer(&query.query)
            .expect("post-delta answer");
        let got: Option<Vec<u8>> = client
            .finish_lookup(
                &mut pending,
                SubtreeLookupAnswer {
                    table_epoch: spec.table_epoch,
                    state_epoch: table.state_epoch(),
                    answer: resp,
                },
                &mut rng,
            )
            .expect("post-delta finish");
        assert_eq!(got, table.get(&key));
    }

    // 3. PLNKSMTV + PLNKSTAT checkpoint round-trip, tight budget rejection, and WAL retire_hints.
    client.set_cache_policy(CachePolicy::ConstantTraffic);
    let ckpt_bytes: Vec<u8> = client.to_bytes().expect("to_bytes");
    assert!(
        SubtreeClient::<ProtocolClient, _>::from_bytes_with_limit(
            &ckpt_bytes,
            master_seed,
            [0x11u8; 32],
            hasher.clone(),
            ckpt_bytes.len(),
        )
        .is_err(),
        "tight budget must reject"
    );

    let SubtreeLookupPlan::Query { mut pending, .. } = client
        .prepare_lookup(&initial[1].0, &mut rng)
        .expect("prepare before crash")
    else {
        panic!("expected query");
    };
    let wal_hint: usize = pending.hint_id().expect("hint_id");
    client.abort_lookup(&mut pending).expect("abort");

    let mut restored: SubtreeClient<ProtocolClient, Keccak256Smt> =
        SubtreeClient::<ProtocolClient, _>::from_bytes(
            &ckpt_bytes,
            master_seed,
            [0x99u8; 32],
            hasher,
        )
        .expect("restore protocol checkpoint");
    assert_eq!(restored.root(), table.root());
    assert_eq!(restored.state_epoch(), table.state_epoch());
    restored.retire_hints(&[wal_hint]).expect("retire_hints");

    // Repeat lookup on restored client (hits restored ProtocolClient.cache via internal decoy).
    let SubtreeLookupPlan::Query {
        query: rq,
        pending: mut rp,
    } = restored
        .prepare_lookup(&target_key, &mut rng)
        .expect("restored prepare")
    else {
        panic!("expected query");
    };
    assert_ne!(rp.hint_id().expect("hint_id"), wal_hint);
    let rresp: ProtocolResponse = proto_server.answer(&rq.query).expect("restored answer");
    let rgot = restored
        .finish_lookup(
            &mut rp,
            SubtreeLookupAnswer {
                table_epoch: spec.table_epoch,
                state_epoch: table.state_epoch(),
                answer: rresp,
            },
            &mut rng,
        )
        .expect("restored finish");
    assert_eq!(rgot, table.get(&target_key));

    remove_work_dir(&dir);
}

#[test]
fn protocol_client_tampered_internal_decoy_is_detected_and_poisons_client() {
    let hasher = Blake3CompactSmt::new();
    // Mostly empty table (D = 5 -> 32 buckets, only 4 keys) so both cached bucket p
    // and internal decoy bucket d are frequently empty — proving that even an empty-bucket
    // tampered internal decoy is caught before commit_finish_batch.
    let spec = SubtreeTableSpec::new(5, 2, 16, SlotKeyMode::StoredKey, 0).expect("spec");
    let entries: Vec<([u8; 32], Vec<u8>)> = (0..4u64)
        .map(|i| {
            (
                *blake3::hash(&i.to_le_bytes()).as_bytes(),
                vec![i as u8; 16],
            )
        })
        .collect();
    let (table, _) = SubtreeTable::build(spec.clone(), hasher.clone(), entries).expect("build");

    let params = ProtocolParams::new(spec.num_buckets(), spec.record_size(), None, 16, None)
        .expect("ProtocolParams");
    let server = ProtocolServer::new(params.clone(), 0, table.database()).expect("server");
    let proto = ProtocolClient::offline_init(params, [0x12; 32], [0x34; 32], 0, table.database())
        .expect("offline_init");
    let mut client = SubtreeClient::new(
        spec,
        proto,
        hasher,
        table.top_cap().clone(),
        0,
        table.overflow().clone(),
    )
    .expect("SubtreeClient::new");

    let mut rng = ChaCha20Rng::seed_from_u64(77);
    let missing_key: [u8; 32] = *blake3::hash(b"definitely-empty-bucket").as_bytes();

    // First lookup populates ProtocolClient.cache for bucket(missing_key).
    let SubtreeLookupPlan::Query {
        query: q1,
        pending: mut p1,
    } = client.prepare_lookup(&missing_key, &mut rng).unwrap()
    else {
        panic!("expected query");
    };
    let r1 = server.answer(&q1.query).unwrap();
    assert_eq!(
        client
            .finish_lookup(
                &mut p1,
                SubtreeLookupAnswer {
                    table_epoch: 0,
                    state_epoch: 0,
                    answer: r1,
                },
                &mut rng,
            )
            .unwrap(),
        None
    );

    // Second lookup of missing_key triggers ProtocolClient internal decoy d != p.
    // Tamper with BOTH parities so the decoy bucket record is corrupted.
    let SubtreeLookupPlan::Query {
        query: q2,
        pending: mut p2,
    } = client.prepare_lookup(&missing_key, &mut rng).unwrap()
    else {
        panic!("expected query");
    };
    let mut r2 = server.answer(&q2.query).unwrap();
    r2.parity_0[2] ^= 0x55;
    r2.parity_1[2] ^= 0x55;

    let err = client
        .finish_lookup(
            &mut p2,
            SubtreeLookupAnswer {
                table_epoch: 0,
                state_epoch: 0,
                answer: r2,
            },
            &mut rng,
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            SubtreeClientError::Subtree(SubtreeError::MalformedBucket { .. })
        ),
        "byte-2 tamper on StoredKey decoy must trigger structural rejection, got: {err}"
    );
    assert!(client.is_poisoned());
    assert_eq!(client.queries_in_flight(), 0);
}

/// Separate tampered internal decoy E2E test that targets a nonempty decoy
/// bucket and flips a value byte at offset `34` (`2 + 32`, preserving slot 0's
/// key and bucket structure) so structural decoding succeeds and the failure
/// MUST come from `SubtreeClientError::SubtreeRootMismatch`.
#[test]
fn protocol_client_tampered_internal_decoy_value_triggers_subtree_root_mismatch() {
    let hasher = Blake3CompactSmt::new();
    let spec = SubtreeTableSpec::new(5, 2, 16, SlotKeyMode::StoredKey, 0).expect("spec");

    // Populate every single bucket (0..32) with at least 1 entry so ANY
    // internal decoy bucket chosen by ProtocolClient is guaranteed nonempty.
    let mut initial: Vec<([u8; 32], Vec<u8>)> = Vec::with_capacity(32);
    for b in 0u8..32 {
        let mut key = [0u8; 32];
        key[0] = b << 3;
        key[31] = b.wrapping_add(1);
        initial.push((key, vec![0xA0u8.wrapping_add(b); 16]));
    }
    let (table, _) = SubtreeTable::build(spec.clone(), hasher.clone(), initial.clone()).unwrap();

    let params = ProtocolParams::new(spec.num_buckets(), spec.record_size(), None, 16, None)
        .expect("ProtocolParams");
    let server = ProtocolServer::new(params.clone(), 0, table.database()).expect("server");
    let proto =
        ProtocolClient::offline_init(params, [0x6Bu8; 32], [0x7Cu8; 32], 0, table.database())
            .expect("offline_init");
    let mut client = SubtreeClient::new(
        spec,
        proto,
        hasher,
        table.top_cap().clone(),
        0,
        table.overflow().clone(),
    )
    .expect("SubtreeClient::new");

    let mut rng = ChaCha20Rng::seed_from_u64(314159);
    let target_key = initial[0].0;

    // First lookup caches bucket 0 inside ProtocolClient.
    let SubtreeLookupPlan::Query {
        query: q1,
        pending: mut p1,
    } = client.prepare_lookup(&target_key, &mut rng).unwrap()
    else {
        panic!("expected query");
    };
    let r1 = server.answer(&q1.query).unwrap();
    assert_eq!(
        client
            .finish_lookup(
                &mut p1,
                SubtreeLookupAnswer {
                    table_epoch: 0,
                    state_epoch: 0,
                    answer: r1,
                },
                &mut rng,
            )
            .unwrap(),
        Some(initial[0].1.clone())
    );

    // Second lookup hits ProtocolClient's internal cache for bucket 0 and
    // issues an internal decoy for some bucket d != 0 (guaranteed nonempty).
    // Flip slot 0's first value byte at offset 34 (2B header + 32B StoredKey):
    // bucket decoding succeeds, so only the SMT root check can reject it.
    let SubtreeLookupPlan::Query {
        query: q2,
        pending: mut p2,
    } = client.prepare_lookup(&target_key, &mut rng).unwrap()
    else {
        panic!("expected query");
    };
    let mut r2 = server.answer(&q2.query).unwrap();
    r2.parity_0[34] ^= 0x01;
    r2.parity_1[34] ^= 0x01;

    let err = client
        .finish_lookup(
            &mut p2,
            SubtreeLookupAnswer {
                table_epoch: 0,
                state_epoch: 0,
                answer: r2,
            },
            &mut rng,
        )
        .unwrap_err();
    assert!(
        matches!(err, SubtreeClientError::SubtreeRootMismatch { .. }),
        "value-byte tamper on nonempty internal decoy must fail SubtreeRootMismatch, got: {err}"
    );
    assert!(client.is_poisoned());
    assert_eq!(client.queries_in_flight(), 0);
}
