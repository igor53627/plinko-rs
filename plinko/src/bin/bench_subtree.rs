//! Benchmark for `plinko::subtree` (Subtree-Cut Verifiable Index PIR):
//! SMT build, TopCap size, live batch mutations + sparse XOR delta wire sizes,
//! single-pass verified streaming `HintInit`, online 1-query PIR + SMT
//! verification latency, and `UpdateHint` latency.

use clap::{Parser, ValueEnum};
use plinko::multilevel::{BackendVariant, MultiLevelParams, MultiLevelServer};
use plinko::subtree::{
    recommended_bucket_capacity, Blake3CompactSmt, Blake3Smt, Keccak256Smt, SlotKeyMode, SmtHasher,
    SubtreeLookupAnswer, SubtreeLookupPlan, SubtreeMutation, SubtreeTable, SubtreeTableSpec,
    VerifiedSubtreeHintBuilder,
};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum HasherChoice {
    Keccak256,
    Blake3,
    CompactBlake3,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum KeyModeChoice {
    Stored,
    Derived,
}

#[derive(Parser, Debug)]
#[command(
    about = "Benchmark Subtree-Cut Verifiable Index PIR (plinko::subtree) over plinko::multilevel"
)]
struct Args {
    /// Number of key-value records to build (default: 1,000,000).
    #[arg(long, default_value_t = 1_000_000)]
    num_keys: usize,

    /// SMT cut depth D (num_buckets = 2^D; default: 16 -> 65,536 buckets).
    #[arg(long, default_value_t = 16)]
    cut_depth: u8,

    /// Fixed value size in bytes (default: 117 for 2d-style verifiable account; use 32 for compact).
    #[arg(long, default_value_t = 117)]
    value_size: usize,

    /// Fixed slot capacity B per bucket (default: auto via Poisson tail bound).
    #[arg(long)]
    bucket_capacity: Option<usize>,

    /// Expected max overflow buckets for auto bucket_capacity (default: 0.05).
    #[arg(long, default_value_t = 0.05)]
    max_expected_overflows: f64,

    /// Slot key mode: derived (key = H(value[0..20])) or stored (32B key + value).
    #[arg(long, value_enum, default_value_t = KeyModeChoice::Derived)]
    key_mode: KeyModeChoice,

    /// SMT hash function: keccak256 (2d-compatible), blake3, or compact-blake3.
    #[arg(long, value_enum, default_value_t = HasherChoice::Keccak256)]
    hasher: HasherChoice,

    /// Security parameter kappa for 2-level FlatB PIR (default: 64 for D>=16, else auto-capped).
    #[arg(long, default_value_t = 64)]
    kappa: usize,

    /// Query budget Q for 2-level FlatB PIR (default: 1024).
    #[arg(long, default_value_t = 1_024)]
    query_budget: usize,

    /// Number of updates in the live block batch (default: 100).
    #[arg(long, default_value_t = 100)]
    block_updates: usize,

    /// Number of online verified PIR lookups to average (default: 100).
    #[arg(long, default_value_t = 100)]
    online_queries: usize,

    /// Worker threads for HintInit and UpdateHint (default: available parallelism).
    #[arg(long)]
    threads: Option<usize>,
}

fn fmt_bytes(bytes: usize) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b: f64 = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.2} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn fmt_duration(d: Duration) -> String {
    let us: f64 = d.as_secs_f64() * 1e6;
    if us < 1_000.0 {
        format!("{us:.1} us")
    } else if us < 1_000_000.0 {
        format!("{:.2} ms", us / 1_000.0)
    } else {
        format!("{:.2} s", d.as_secs_f64())
    }
}

fn synth_record<H: SmtHasher>(
    id: u64,
    nonce: u64,
    value_size: usize,
    key_mode: SlotKeyMode,
    hasher: &H,
) -> ([u8; 32], Vec<u8>) {
    let mut value: Vec<u8> = vec![0u8; value_size];
    let mut h = blake3::Hasher::new();
    h.update(b"bench-subtree-addr");
    h.update(&id.to_le_bytes());
    let digest = h.finalize();
    let prefix_len: usize = 20.min(value_size);
    value[..prefix_len].copy_from_slice(&digest.as_bytes()[..prefix_len]);
    if value_size >= 28 {
        value[20..28].copy_from_slice(&(id.wrapping_mul(1_000_000)).to_le_bytes());
    }
    match key_mode {
        SlotKeyMode::DerivedKey => {
            // Preserve value[0..20] (the derived-key address prefix) so upserts
            // with a new nonce mutate the same SMT key.
            if value_size >= 36 {
                value[28..36].copy_from_slice(&nonce.to_le_bytes());
            } else if value_size >= 28 {
                value[20..28].copy_from_slice(&nonce.to_le_bytes());
            } else if value_size > 20 {
                let tail_len: usize = value_size - 20;
                value[20..value_size].copy_from_slice(&nonce.to_le_bytes()[..tail_len]);
            }
        }
        SlotKeyMode::StoredKey => {
            if value_size >= 36 {
                value[28..36].copy_from_slice(&nonce.to_le_bytes());
            } else {
                let n: usize = value_size.min(8);
                let start: usize = value_size - n;
                value[start..].copy_from_slice(&nonce.to_le_bytes()[..n]);
            }
        }
    }
    let key: [u8; 32] = match key_mode {
        SlotKeyMode::DerivedKey => hasher
            .derive_key(&value)
            .expect("value_size >= 20 for DerivedKey"),
        SlotKeyMode::StoredKey => *digest.as_bytes(),
    };
    (key, value)
}

fn run_bench<H: SmtHasher>(args: &Args, hasher: H, hasher_label: &str) {
    let key_mode: SlotKeyMode = match args.key_mode {
        KeyModeChoice::Stored => SlotKeyMode::StoredKey,
        KeyModeChoice::Derived => SlotKeyMode::DerivedKey,
    };
    if key_mode == SlotKeyMode::DerivedKey && args.value_size < 20 {
        panic!("--key-mode derived requires --value-size >= 20");
    }
    if key_mode == SlotKeyMode::DerivedKey && args.value_size == 20 && args.block_updates > 0 {
        panic!(
            "--key-mode derived with --value-size 20 has no mutable bytes outside the 20-byte \
             derived-key prefix; pass --value-size >= 21 or --block-updates 0"
        );
    }
    if args.cut_depth < 7 {
        panic!(
            "--cut-depth must be >= 7 for two-level MultiLevelParams (got {})",
            args.cut_depth
        );
    }

    let bucket_capacity: usize = args.bucket_capacity.unwrap_or_else(|| {
        recommended_bucket_capacity(args.num_keys, args.cut_depth, args.max_expected_overflows)
            .expect("valid bucket capacity")
    });
    let spec: SubtreeTableSpec = SubtreeTableSpec::new(
        args.cut_depth,
        bucket_capacity,
        args.value_size,
        key_mode,
        0,
    )
    .expect("valid SubtreeTableSpec");

    let threads: usize = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });

    // Cap kappa automatically if 2^D is too small for the requested 2-level ratio.
    let sqrt_m: usize = (spec.num_buckets() as f64).sqrt().ceil() as usize;
    let w0: usize = (sqrt_m / 2).max(2).next_power_of_two();
    let max_kappa: usize = (w0 / 2).max(4);
    let eff_kappa: usize = args.kappa.min(max_kappa);

    let params: MultiLevelParams = MultiLevelParams::two_level(
        spec.num_buckets(),
        spec.record_size(),
        eff_kappa,
        args.query_budget,
        BackendVariant::FlatB,
    )
    .expect("valid MultiLevelParams");

    let lambda: f64 = args.num_keys as f64 / spec.num_buckets() as f64;
    let raw_bytes: usize = args.num_keys * spec.slot_size();
    println!("=== bench_subtree (Subtree-Cut Verifiable PIR) ===");
    println!(
        "keys={} | D={} (M={} buckets, lambda={:.2}) | B={} | value={} B ({:?}) | hasher={}",
        args.num_keys,
        spec.cut_depth,
        spec.num_buckets(),
        lambda,
        spec.bucket_capacity,
        spec.value_size,
        spec.key_mode,
        hasher_label,
    );
    println!(
        "record_size={} | raw={} | database.bin={} ({:.2}x) | TopCap={} (leaves) | kappa={} | Q={} | threads={}",
        fmt_bytes(spec.record_size()),
        fmt_bytes(raw_bytes),
        fmt_bytes(spec.database_bytes()),
        spec.database_bytes() as f64 / raw_bytes.max(1) as f64,
        fmt_bytes(spec.top_cap_leaf_bytes()),
        eff_kappa,
        args.query_budget,
        threads,
    );

    let t_gen = Instant::now();
    let entries: Vec<([u8; 32], Vec<u8>)> = (0..args.num_keys as u64)
        .map(|i| synth_record(i, 1, args.value_size, key_mode, &hasher))
        .collect();
    let sample_keys: Vec<[u8; 32]> = entries
        .iter()
        .take(args.online_queries.max(args.block_updates))
        .map(|(k, _)| *k)
        .collect();
    let gen_elapsed = t_gen.elapsed();

    let t_build = Instant::now();
    let (mut table, stats) =
        SubtreeTable::build_with_threads(spec.clone(), hasher.clone(), entries, threads)
            .expect("build table");
    let build_elapsed = t_build.elapsed();
    println!(
        "Build + full SMT fold : {} (synth={}) | max_load={}/{} | overflow={} entries ({} buckets)",
        fmt_duration(build_elapsed),
        fmt_duration(gen_elapsed),
        stats.max_bucket_load,
        spec.bucket_capacity,
        stats.overflow_entries,
        stats.overflow_buckets,
    );

    // Verified single-pass streaming HintInit.
    let seed = [0xA5u8; 32];
    let t_init = Instant::now();
    let mut builder = VerifiedSubtreeHintBuilder::new(
        spec.clone(),
        params.clone(),
        &seed,
        threads,
        hasher.clone(),
        table.root(),
        Some(table.snapshot_digest()),
        table.state_epoch(),
        table.backend_epoch(),
        table.overflow().clone(),
    )
    .expect("VerifiedSubtreeHintBuilder::new");
    builder
        .push_bytes(table.database())
        .expect("VerifiedSubtreeHintBuilder::push_bytes");
    let mut client = builder
        .finish()
        .expect("VerifiedSubtreeHintBuilder::finish");
    let init_elapsed = t_init.elapsed();

    let hint_bytes: usize = client.backend().hint_memory_bytes();
    let ckpt_bytes: usize = client.to_bytes().expect("checkpoint").len();
    println!(
        "Verified HintInit ({threads}T): {} | hint_mem={} | checkpoint={}",
        fmt_duration(init_elapsed),
        fmt_bytes(hint_bytes),
        fmt_bytes(ckpt_bytes),
    );

    // Online verified PIR queries (half hits, half misses).
    let mut rng = ChaCha20Rng::seed_from_u64(42);
    let mut prep_total = Duration::ZERO;
    let mut srv_total = Duration::ZERO;
    let mut fin_total = Duration::ZERO;
    let l0_upload_bytes: usize = params.levels[0].query_upload_bytes();

    let n_q: usize = args.online_queries.min(sample_keys.len());
    for (i, &sample_key) in sample_keys.iter().enumerate().take(n_q) {
        let query_key: [u8; 32] = if i % 2 == 0 {
            sample_key
        } else {
            synth_record(
                (args.num_keys + i + 10_000) as u64,
                0,
                args.value_size,
                key_mode,
                &hasher,
            )
            .0
        };

        let t0 = Instant::now();
        let SubtreeLookupPlan::Query {
            query: lq,
            mut pending,
        } = client
            .prepare_lookup(&query_key, &mut rng)
            .expect("prepare_lookup")
        else {
            panic!("unexpected local hit under CachePolicy::Off");
        };
        prep_total += t0.elapsed();

        let t1 = Instant::now();
        let ans = MultiLevelServer::answer(table.database(), &params, &lq.query, 0)
            .expect("MultiLevelServer::answer");
        srv_total += t1.elapsed();

        let t2 = Instant::now();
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
            .expect("finish_lookup verified");
        fin_total += t2.elapsed();

        assert_eq!(got, table.get(&query_key));
    }
    println!(
        "Online verified PIR ({n_q}q): prep={} | server={} | finish+SMT_verify={} | L0_upload={} | reply={}",
        fmt_duration(prep_total / n_q.max(1) as u32),
        fmt_duration(srv_total / n_q.max(1) as u32),
        fmt_duration(fin_total / n_q.max(1) as u32),
        fmt_bytes(l0_upload_bytes),
        fmt_bytes(2 * spec.record_size()),
    );

    // Live block mutation batch + sparse delta wire size + UpdateHint.
    let n_upd: usize = args.block_updates.min(args.num_keys);
    let mutations: Vec<SubtreeMutation> = (0..n_upd as u64)
        .map(|i| {
            let (k, v) = synth_record(i, 2, args.value_size, key_mode, &hasher);
            SubtreeMutation::Upsert {
                smt_key: k,
                value: v,
            }
        })
        .collect();
    let t_mut = Instant::now();
    let update = table.apply_batch(&mutations).expect("apply_batch");
    let mut_elapsed = t_mut.elapsed();

    let dense_delta_bytes: usize = update.bucket_patches.len() * spec.record_size();
    let sparse_wire_bytes: usize = update.wire_bytes();

    let t_upd = Instant::now();
    client
        .apply_epoch_update(
            &update,
            table.state_epoch(),
            table.backend_epoch(),
            table.root(),
            threads,
        )
        .expect("apply_epoch_update");
    let upd_elapsed = t_upd.elapsed();
    assert_eq!(client.root(), table.root());

    // Post-delta verified lookup check on an updated key (when table is non-empty).
    if let Some(&check_key) = sample_keys.first() {
        let SubtreeLookupPlan::Query {
            query: lq,
            mut pending,
        } = client
            .prepare_lookup(&check_key, &mut rng)
            .expect("post-delta prepare")
        else {
            panic!("unexpected local hit under CachePolicy::Off");
        };
        let ans =
            MultiLevelServer::answer(table.database(), &params, &lq.query, table.backend_epoch())
                .expect("post-delta answer");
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
            .expect("post-delta verified lookup");
        assert_eq!(got, table.get(&check_key));
    }

    println!(
        "Block delta ({n_upd} upserts, {} buckets): server={} | wire={} (vs {} dense, {:.1}x smaller) | UpdateHint ({threads}T)={}",
        update.bucket_patches.len(),
        fmt_duration(mut_elapsed),
        fmt_bytes(sparse_wire_bytes),
        fmt_bytes(dense_delta_bytes),
        dense_delta_bytes.max(1) as f64 / sparse_wire_bytes.max(1) as f64,
        fmt_duration(upd_elapsed),
    );
}

fn main() {
    let args = Args::parse();
    match args.hasher {
        HasherChoice::Keccak256 => {
            let h = match args.key_mode {
                KeyModeChoice::Derived => Keccak256Smt::with_derived_key_prefix(20),
                KeyModeChoice::Stored => Keccak256Smt::new(),
            };
            run_bench(&args, h, "keccak256");
        }
        HasherChoice::Blake3 => {
            let h = match args.key_mode {
                KeyModeChoice::Derived => Blake3Smt::with_derived_key_prefix(20),
                KeyModeChoice::Stored => Blake3Smt::new(),
            };
            run_bench(&args, h, "blake3");
        }
        HasherChoice::CompactBlake3 => {
            let h = match args.key_mode {
                KeyModeChoice::Derived => Blake3CompactSmt::with_derived_key_prefix(20),
                KeyModeChoice::Stored => Blake3CompactSmt::new(),
            };
            run_bench(&args, h, "compact-blake3");
        }
    }
}
