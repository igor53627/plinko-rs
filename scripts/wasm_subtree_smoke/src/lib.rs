//! Standalone zero-import WebAssembly smoke test for `plinko::subtree`
//! covering `Blake3CompactSmt` (`MultiLevelClient` + `VerifiedSubtreeHintBuilder`,
//! membership/non-membership, `LocalHit`, `ConstantTraffic`, sparse deltas,
//! `PLNKSMTV` checkpointing, corruption/budget rejection, WAL `retire_hints`,
//! and tamper detection) and `Keccak256Smt` (`protocol::Client` repeat lookups
//! with internal decoys + `PLNKSMTV`/`PLNKSTAT` checkpoint round-trip).
//!
//! Build and run via `scripts/test_wasm_subtree.sh`.

use plinko::keyword::CachePolicy;
use plinko::multilevel::{BackendVariant, MultiLevelClient, MultiLevelParams, MultiLevelServer};
use plinko::protocol::{
    Client as ProtocolClient, ProtocolParams, Response as ProtocolResponse,
    Server as ProtocolServer,
};
use plinko::subtree::wire::{
    decode_delta_stream, decode_epoch_update, decode_multilevel_params, decode_subtree_answer,
    decode_subtree_query, decode_table_spec, encode_delta_stream, encode_epoch_update,
    encode_multilevel_params, encode_subtree_answer, encode_subtree_query, encode_table_spec,
    RpcManifest, SubtreeSnapshotHeader, TableManifestEntry, MAX_WIRE_SNAPSHOT_HEADER_BYTES,
};
use plinko::subtree::{
    Blake3CompactSmt, Blake3Smt, Keccak256Smt, SlotKeyMode, SmtHasher, SubtreeClient,
    SubtreeClientError, SubtreeError, SubtreeLookupAnswer, SubtreeLookupPlan, SubtreeMutation,
    SubtreeTable, SubtreeTableSpec, VerifiedSubtreeHintBuilder,
};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

fn make_derived_account_b3(id: u64, bal: u64) -> ([u8; 32], Vec<u8>) {
    let mut val = vec![0u8; 32];
    let addr = Blake3Smt::hash_bytes(&id.to_le_bytes());
    val[..20].copy_from_slice(&addr[..20]);
    val[20..28].copy_from_slice(&bal.to_le_bytes());
    let key = Blake3Smt::hash_bytes(&val[..20]);
    (key, val)
}

fn make_derived_account_keccak(id: u64, bal: u64) -> ([u8; 32], Vec<u8>) {
    let mut val = vec![0u8; 40];
    let addr = Keccak256Smt::hash_bytes(&id.to_le_bytes());
    val[..20].copy_from_slice(&addr[..20]);
    val[20..28].copy_from_slice(&bal.to_le_bytes());
    let key = Keccak256Smt::hash_bytes(&val[..20]);
    (key, val)
}

fn run_multilevel_subtree_smoke() -> Result<(), i32> {
    let hasher = Blake3CompactSmt::with_derived_key_prefix(20);
    // D = 8 (256 buckets), cap = 3 -> exercises both in-bucket and overflow paths.
    let spec = SubtreeTableSpec::new(8, 3, 32, SlotKeyMode::DerivedKey, 1).map_err(|_| -2)?;
    let initial: Vec<([u8; 32], Vec<u8>)> = (0..640u64)
        .map(|i| make_derived_account_b3(i, i * 100))
        .collect();
    let (mut table, stats) =
        SubtreeTable::build_with_threads(spec.clone(), hasher.clone(), initial.clone(), 4)
            .map_err(|_| -3)?;
    if stats.overflow_entries == 0 {
        return Err(-4);
    }

    let ml_params = MultiLevelParams::two_level(
        spec.num_buckets(),
        spec.record_size(),
        4,
        64,
        BackendVariant::FlatB,
    )
    .map_err(|_| -5)?;
    let seed = [0x42u8; 32];

    // 1. Streaming verified HintInit via PSS1 SubtreeSnapshotHeader + unaligned chunks
    //    inside zero-import WASM, plus standalone spec/params/manifest wire round-trips.
    let spec_wire = encode_table_spec(&spec).map_err(|_| -60)?;
    if decode_table_spec(&spec_wire).map_err(|_| -61)? != spec {
        return Err(-62);
    }
    let params_wire = encode_multilevel_params(&ml_params).map_err(|_| -63)?;
    if decode_multilevel_params(&params_wire).map_err(|_| -64)? != ml_params {
        return Err(-65);
    }
    let manifest = RpcManifest {
        ohttp_keys_path: "/pir/v1/ohttp-keys".to_owned(),
        ohttp_gateway_path: "/pir/v1/ohttp".to_owned(),
        tables: vec![TableManifestEntry {
            name: "accounts".to_owned(),
            spec: spec.clone(),
            params: ml_params.clone(),
            hasher_id: hasher.hasher_id(),
            state_epoch: table.state_epoch(),
            backend_epoch: table.backend_epoch(),
            oldest_delta_from_epoch: 0,
            snapshot_digest: table.snapshot_digest(),
        }],
    };
    let manifest_wire = manifest.encode().map_err(|_| -66)?;
    if RpcManifest::decode(&manifest_wire).map_err(|_| -67)? != manifest {
        return Err(-68);
    }

    let snap_header = SubtreeSnapshotHeader {
        spec: spec.clone(),
        params: ml_params.clone(),
        hasher_id: hasher.hasher_id(),
        state_epoch: table.state_epoch(),
        backend_epoch: table.backend_epoch(),
        snapshot_digest: table.snapshot_digest(),
        overflow: table.overflow().clone(),
    };
    let mut snap_stream = snap_header.encode().map_err(|_| -69)?;
    snap_stream.extend_from_slice(table.database());
    let mut snap_cursor: &[u8] = &snap_stream;
    let decoded_hdr =
        SubtreeSnapshotHeader::read_from(&mut snap_cursor, MAX_WIRE_SNAPSHOT_HEADER_BYTES)
            .map_err(|_| -70)?;
    if decoded_hdr != snap_header {
        return Err(-71);
    }

    let mut builder = VerifiedSubtreeHintBuilder::new(
        decoded_hdr.spec,
        decoded_hdr.params,
        &seed,
        4,
        hasher.clone(),
        table.root(),
        Some(decoded_hdr.snapshot_digest),
        decoded_hdr.state_epoch,
        decoded_hdr.backend_epoch,
        decoded_hdr.overflow,
    )
    .map_err(|_| -6)?;
    for chunk in snap_cursor.chunks(251) {
        builder.push_bytes(chunk).map_err(|_| -7)?;
    }
    let mut client: SubtreeClient<MultiLevelClient, Blake3CompactSmt> =
        builder.finish().map_err(|_| -8)?;
    if client.root() != table.root() {
        return Err(-9);
    }

    client.set_cache_policy(CachePolicy::LocalHit);
    let mut rng = ChaCha20Rng::seed_from_u64(0x2026_5370);
    let mut srv_epoch: u64 = 0;

    // 2. Cold hit (through PSQ1/PSA1 binary wire codecs) + LocalHit repeat + proven non-membership.
    let k0 = initial[0].0;
    let SubtreeLookupPlan::Query {
        query: q0,
        pending: mut p0,
    } = client.prepare_lookup(&k0, &mut rng).map_err(|_| -10)?
    else {
        return Err(-10);
    };
    let q0_wire = encode_subtree_query(&q0).map_err(|_| -72)?;
    let q0_dec = decode_subtree_query(&q0_wire).map_err(|_| -73)?;
    let a0 = MultiLevelServer::answer(table.database(), &ml_params, &q0_dec.query, srv_epoch)
        .map_err(|_| -11)?;
    let a0_wire = encode_subtree_answer(&SubtreeLookupAnswer {
        table_epoch: spec.table_epoch,
        state_epoch: table.state_epoch(),
        answer: a0,
    })
    .map_err(|_| -74)?;
    let a0_dec = decode_subtree_answer(&a0_wire).map_err(|_| -75)?;
    let got0 = client
        .finish_lookup(&mut p0, a0_dec, &mut rng)
        .map_err(|_| -12)?;
    if got0.as_deref() != Some(initial[0].1.as_slice()) {
        return Err(-13);
    }

    match client.prepare_lookup(&k0, &mut rng).map_err(|_| -14)? {
        SubtreeLookupPlan::Local(Some(v)) if v == initial[0].1 => {}
        _ => return Err(-15),
    }

    let (miss_k, _) = make_derived_account_b3(999_999, 0);
    let SubtreeLookupPlan::Query {
        query: mq,
        pending: mut mp,
    } = client.prepare_lookup(&miss_k, &mut rng).map_err(|_| -16)?
    else {
        return Err(-16);
    };
    let ma = MultiLevelServer::answer(table.database(), &ml_params, &mq.query, srv_epoch)
        .map_err(|_| -17)?;
    if client
        .finish_lookup(
            &mut mp,
            SubtreeLookupAnswer {
                table_epoch: spec.table_epoch,
                state_epoch: table.state_epoch(),
                answer: ma,
            },
            &mut rng,
        )
        .map_err(|_| -18)?
        .is_some()
    {
        return Err(-19);
    }

    // 3. Live mutations + sparse delta apply_epoch_update + post-delta verification.
    let (k0_upd, v0_upd) = make_derived_account_b3(0, 777_777);
    let (k_del, _) = make_derived_account_b3(5, 0);
    let (k_ins, v_ins) = make_derived_account_b3(2_000, 12_345);
    let update = table
        .apply_batch(&[
            SubtreeMutation::Upsert {
                smt_key: k0_upd,
                value: v0_upd.clone(),
            },
            SubtreeMutation::Delete { smt_key: k_del },
            SubtreeMutation::Upsert {
                smt_key: k_ins,
                value: v_ins.clone(),
            },
        ])
        .map_err(|_| -20)?;
    if !update.bucket_patches.is_empty() {
        srv_epoch += 1;
    }

    // Round-trip update through PSU1 and PSD1 wire codecs before applying.
    let upd_wire = encode_epoch_update(&update).map_err(|_| -76)?;
    let upd_dec = decode_epoch_update(&upd_wire).map_err(|_| -77)?;
    let stream_wire = encode_delta_stream(&[upd_dec]).map_err(|_| -78)?;
    let stream_dec = decode_delta_stream(&stream_wire).map_err(|_| -79)?;
    if stream_dec.len() != 1 || stream_dec[0] != update {
        return Err(-80);
    }

    client
        .apply_epoch_update(
            &stream_dec[0],
            table.state_epoch(),
            table.backend_epoch(),
            table.root(),
            1,
        )
        .map_err(|_| -21)?;

    for (k, expected) in [
        (k0_upd, Some(v0_upd.as_slice())),
        (k_del, None),
        (k_ins, Some(v_ins.as_slice())),
    ] {
        let SubtreeLookupPlan::Query { query, mut pending } =
            client.prepare_lookup(&k, &mut rng).map_err(|_| -22)?
        else {
            return Err(-22);
        };
        let ans = MultiLevelServer::answer(table.database(), &ml_params, &query.query, srv_epoch)
            .map_err(|_| -23)?;
        let got = client
            .finish_lookup(
                &mut pending,
                SubtreeLookupAnswer {
                    table_epoch: spec.table_epoch,
                    state_epoch: table.state_epoch(),
                    answer: ans,
                },
                &mut rng,
            )
            .map_err(|_| -24)?;
        if got.as_deref() != expected {
            return Err(-25);
        }
    }

    // 4. PLNKSMTV checkpoint round-trip, corruption rejection, tight budget, WAL retire_hints.
    client.set_cache_policy(CachePolicy::ConstantTraffic);
    let ckpt = client.to_bytes().map_err(|_| -26)?;
    let mut bad_ckpt = ckpt.clone();
    bad_ckpt[ckpt.len() / 2] ^= 0x01;
    if !matches!(
        SubtreeClient::<MultiLevelClient, _>::from_bytes(&bad_ckpt, &seed, hasher.clone()),
        Err(SubtreeClientError::Checkpoint(_))
    ) {
        return Err(-27);
    }
    if SubtreeClient::<MultiLevelClient, _>::from_bytes_with_limit(
        &ckpt,
        &seed,
        hasher.clone(),
        ckpt.len(),
    )
    .is_ok()
    {
        return Err(-28);
    }

    let SubtreeLookupPlan::Query { mut pending, .. } = client
        .prepare_lookup(&initial[9].0, &mut rng)
        .map_err(|_| -29)?
    else {
        return Err(-29);
    };
    let wal_hint = pending.hint_id().ok_or(-30)?;
    client.abort_lookup(&mut pending).map_err(|_| -31)?;

    let mut reloaded =
        SubtreeClient::<MultiLevelClient, _>::from_bytes(&ckpt, &seed, hasher).map_err(|_| -32)?;
    reloaded.retire_hints(&[wal_hint]).map_err(|_| -33)?;

    // 5. Tampered answer must fail verification and poison the client.
    let SubtreeLookupPlan::Query {
        query: tq,
        pending: mut tp,
    } = reloaded
        .prepare_lookup(&initial[10].0, &mut rng)
        .map_err(|_| -34)?
    else {
        return Err(-34);
    };
    let mut tans = MultiLevelServer::answer(table.database(), &ml_params, &tq.query, srv_epoch)
        .map_err(|_| -35)?;
    tans.parity_0[2] ^= 0x01;
    tans.parity_1[2] ^= 0x01;
    match reloaded.finish_lookup(
        &mut tp,
        SubtreeLookupAnswer {
            table_epoch: spec.table_epoch,
            state_epoch: table.state_epoch(),
            answer: tans,
        },
        &mut rng,
    ) {
        Err(SubtreeClientError::SubtreeRootMismatch { .. })
        | Err(SubtreeClientError::Subtree(SubtreeError::MalformedBucket { .. })) => {}
        _ => return Err(-36),
    }
    if !reloaded.is_poisoned() {
        return Err(-37);
    }

    Ok(())
}

fn run_protocol_subtree_smoke() -> Result<(), i32> {
    let hasher = Keccak256Smt::with_derived_key_prefix(20);
    let spec = SubtreeTableSpec::new(5, 3, 40, SlotKeyMode::DerivedKey, 0).map_err(|_| -41)?;
    let entries: Vec<([u8; 32], Vec<u8>)> = (0..40u64)
        .map(|i| make_derived_account_keccak(i, i * 50))
        .collect();
    let (table, _) =
        SubtreeTable::build(spec.clone(), hasher.clone(), entries.clone()).map_err(|_| -42)?;

    let params = ProtocolParams::new(spec.num_buckets(), spec.record_size(), None, 24, None)
        .map_err(|_| -43)?;
    let master_seed = [0x61u8; 32];
    let query_seed = [0x72u8; 32];
    let server = ProtocolServer::new(params.clone(), 0, table.database()).map_err(|_| -44)?;
    let proto = ProtocolClient::offline_init(params, master_seed, query_seed, 0, table.database())
        .map_err(|_| -45)?;
    let mut client = SubtreeClient::new(
        spec,
        proto,
        hasher.clone(),
        table.top_cap().clone(),
        0,
        table.overflow().clone(),
    )
    .map_err(|_| -46)?;
    let mut rng = ChaCha20Rng::seed_from_u64(0x9001);

    // Query same key twice (second query exercises ProtocolClient internal cache decoy).
    for _ in 0..2 {
        let SubtreeLookupPlan::Query { query, mut pending } = client
            .prepare_lookup(&entries[0].0, &mut rng)
            .map_err(|_| -47)?
        else {
            return Err(-47);
        };
        let resp: ProtocolResponse = server.answer(&query.query).map_err(|_| -48)?;
        let got = client
            .finish_lookup(
                &mut pending,
                SubtreeLookupAnswer {
                    table_epoch: 0,
                    state_epoch: 0,
                    answer: resp,
                },
                &mut rng,
            )
            .map_err(|_| -49)?;
        if got.as_deref() != Some(entries[0].1.as_slice()) {
            return Err(-50);
        }
    }

    let ckpt = client.to_bytes().map_err(|_| -51)?;
    let mut restored =
        SubtreeClient::<ProtocolClient, _>::from_bytes(&ckpt, master_seed, [0x88u8; 32], hasher)
            .map_err(|_| -52)?;
    let SubtreeLookupPlan::Query {
        query: q2,
        pending: mut p2,
    } = restored
        .prepare_lookup(&entries[1].0, &mut rng)
        .map_err(|_| -53)?
    else {
        return Err(-53);
    };
    let resp2 = server.answer(&q2.query).map_err(|_| -54)?;
    let got2 = restored
        .finish_lookup(
            &mut p2,
            SubtreeLookupAnswer {
                table_epoch: 0,
                state_epoch: 0,
                answer: resp2,
            },
            &mut rng,
        )
        .map_err(|_| -55)?;
    if got2.as_deref() != Some(entries[1].1.as_slice()) {
        return Err(-56);
    }

    Ok(())
}

/// Runs the full `plinko::subtree` WASM smoke suite (`MultiLevelClient` +
/// `Blake3CompactSmt` and `protocol::Client` + `Keccak256Smt`) with zero host imports.
///
/// Returns `0` on success, or a negative step code on failure.
#[no_mangle]
pub extern "C" fn run_subtree_verifiable_smoke() -> i32 {
    if let Err(code) = run_multilevel_subtree_smoke() {
        return code;
    }
    if let Err(code) = run_protocol_subtree_smoke() {
        return code;
    }
    0
}
