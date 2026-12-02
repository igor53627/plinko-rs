//! HintInit (Plinko Fig. 7): the cutoffs and the parities of a hint set.
//!
//! HintInit has two phases, and both run on worker threads:
//!
//! 1. [`hint_cutoffs`] computes the cutoff of the block subset of each hint
//!    (see [`crate::subsets`]).
//! 2. [`fill_parities`] reads the database once. For the record at offset
//!    `beta` of block `alpha` it computes the iPRF inverse of `beta` with the
//!    key of block `alpha`, and XORs the record into the parities of the hints
//!    that the inverse gives.
//!
//! `plinko_hints` and [`crate::protocol::compute_hints`] call these functions,
//! so a hint file and a hint set of the protocol client come from one
//! implementation. The result does not depend on the thread count.
//!
//! With the `tee` feature, `hint_cutoffs_ct` and `fill_parities_ct` are the
//! experimental constant-time forms of the two phases. They are not part of
//! the trust model (`docs/trust_model.md`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::hints::{HintGeometry, HintSet};
use crate::iprf::{Iprf, IprfTable, SrForwardKeys};
use crate::subsets::{backup_subset_size, regular_subset_size, SubsetPrf, INVALID_CUTOFF};

#[cfg(feature = "tee")]
mod tee;
#[cfg(test)]
mod tests;

#[cfg(feature = "tee")]
pub use tee::{fill_parities_ct, hint_cutoffs_ct};

/// Entries between two progress reports of one worker.
#[cfg(feature = "tee")]
const PROGRESS_STEP: usize = 1024;

/// Return type of [`hint_cutoffs`]: `(regular_cutoffs, backup_cutoffs)`.
pub type HintCutoffs = (Vec<u32>, Vec<u32>);

/// Returns the number of available cores, or 1 if the system does not tell.
///
/// On `wasm32` targets this always returns 1.
pub fn available_threads() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    }
}

/// Computes the cutoff of the block subset of each hint on `threads` workers.
///
/// Regular hint `j` has hint ID `j` and a subset of `c/2 + 1` of the
/// `num_blocks` blocks. Backup hint `b` has hint ID `num_regular + b` and a
/// subset of `c/2` blocks. A `threads` value of 0 counts as 1. The cutoffs do
/// not depend on the thread count.
///
/// # Examples
///
/// ```
/// use plinko::hint_init::hint_cutoffs;
/// use plinko::subsets::SubsetPrf;
///
/// let prf: SubsetPrf = SubsetPrf::new(&[7u8; 32]);
/// let (regular, backup) = hint_cutoffs(&prf, 10, 6, 3, 4);
/// assert_eq!((regular.len(), backup.len()), (6, 3));
/// assert_eq!((regular, backup), hint_cutoffs(&prf, 10, 6, 3, 1));
/// ```
pub fn hint_cutoffs(
    subset_prf: &SubsetPrf,
    num_blocks: usize,
    num_regular: usize,
    num_backup: usize,
    threads: usize,
) -> HintCutoffs {
    hint_cutoffs_with(
        SubsetPrf::cutoff,
        subset_prf,
        num_blocks,
        num_regular,
        num_backup,
        threads,
    )
}

/// Function that computes the cutoff of one hint: [`SubsetPrf::cutoff`] or
/// its constant-time form.
type CutoffFn = fn(&SubsetPrf, u64, usize, usize, &mut Vec<u32>) -> u32;

/// [`hint_cutoffs`] with the given cutoff function.
fn hint_cutoffs_with(
    cutoff_of: CutoffFn,
    subset_prf: &SubsetPrf,
    num_blocks: usize,
    num_regular: usize,
    num_backup: usize,
    threads: usize,
) -> HintCutoffs {
    let mut regular: Vec<u32> = vec![INVALID_CUTOFF; num_regular];
    let mut backup: Vec<u32> = vec![INVALID_CUTOFF; num_backup];
    cutoffs_into(
        cutoff_of,
        subset_prf,
        num_blocks,
        regular_subset_size(num_blocks),
        0,
        &mut regular,
        threads,
    );
    cutoffs_into(
        cutoff_of,
        subset_prf,
        num_blocks,
        backup_subset_size(num_blocks),
        num_regular as u64,
        &mut backup,
        threads,
    );
    (regular, backup)
}

/// Writes the cutoffs of the hints `first_hint_id..` to `cutoffs`.
///
/// Each worker takes one contiguous part of `cutoffs` and writes only to it;
/// which hints a worker gets depends only on the hint count and on `threads`.
fn cutoffs_into(
    cutoff_of: CutoffFn,
    subset_prf: &SubsetPrf,
    num_blocks: usize,
    subset_size: usize,
    first_hint_id: u64,
    cutoffs: &mut [u32],
    threads: usize,
) {
    if cutoffs.is_empty() {
        return;
    }
    let workers: usize = if cfg!(target_arch = "wasm32") {
        1
    } else {
        threads.clamp(1, cutoffs.len())
    };
    if workers == 1 {
        let mut scratch: Vec<u32> = Vec::with_capacity(num_blocks);
        for (k, cutoff) in cutoffs.iter_mut().enumerate() {
            *cutoff = cutoff_of(
                subset_prf,
                first_hint_id + k as u64,
                num_blocks,
                subset_size,
                &mut scratch,
            );
        }
        return;
    }
    let part_len: usize = cutoffs.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for (part_idx, part) in cutoffs.chunks_mut(part_len).enumerate() {
            scope.spawn(move || {
                let mut scratch: Vec<u32> = Vec::with_capacity(num_blocks);
                let part_first_id: u64 = first_hint_id + (part_idx * part_len) as u64;
                for (k, cutoff) in part.iter_mut().enumerate() {
                    *cutoff = cutoff_of(
                        subset_prf,
                        part_first_id + k as u64,
                        num_blocks,
                        subset_size,
                        &mut scratch,
                    );
                }
            });
        }
    });
}

/// Geometry of one run, taken from the hint set.
struct Layout {
    record_size: usize,
    num_entries: usize,
    block_size: usize,
    num_blocks: usize,
    num_regular: usize,
    num_backup: usize,
}

impl Layout {
    /// # Panics
    /// Panics if `database` or `num_block_iprfs` does not fit the geometry of
    /// `hints`, or if the blocks of the geometry hold fewer than `num_entries` records.
    fn new(hints: &HintSet, database: &[u8], num_block_iprfs: usize) -> Self {
        let geometry: HintGeometry = hints.geometry();
        let record_size: usize = hints.record_size();
        assert_eq!(
            database.len() as u64,
            geometry.num_entries.saturating_mul(record_size as u64),
            "the database must hold num_entries records of the record size of the hint set"
        );
        assert_eq!(
            num_block_iprfs as u64, geometry.num_blocks,
            "one iPRF is necessary for each block"
        );
        assert!(
            geometry
                .num_blocks
                .checked_mul(geometry.block_size)
                .is_some_and(|capacity| capacity >= geometry.num_entries),
            "the blocks must hold num_entries records"
        );
        Self {
            record_size,
            // The database is in memory, so these values fit in `usize`.
            num_entries: database.len() / record_size,
            block_size: geometry.block_size as usize,
            num_blocks: num_block_iprfs,
            num_regular: hints.num_regular(),
            num_backup: hints.num_backup(),
        }
    }
}

/// Returns record `index` of a database of `record_size`-byte records.
#[inline]
fn record_at(database: &[u8], record_size: usize, index: usize) -> &[u8] {
    &database[index * record_size..(index + 1) * record_size]
}

/// 64-bit words that hold one record.
fn words_per_record(record_size: usize) -> usize {
    record_size.div_ceil(8)
}

/// Writes `entry` to `words` in little-endian order; see [`SharedParities`].
#[cfg(any(feature = "tee", test))]
fn fill_entry_words(entry: &[u8], words: &mut [u64]) {
    debug_assert_eq!(words.len(), words_per_record(entry.len()));
    for (word, bytes) in words.iter_mut().zip(entry.chunks(8)) {
        let mut word_bytes = [0u8; 8];
        word_bytes[..bytes.len()].copy_from_slice(bytes);
        *word = u64::from_le_bytes(word_bytes);
    }
}

/// Parities that several threads update without a lock.
///
/// XOR is commutative and associative, so the final value of a parity does
/// not depend on the order of the updates.
///
/// A parity takes `words_per_record(record_size)` 64-bit words. The bytes of a
/// record fill the words in little-endian order; the unused bytes of the last
/// word stay zero.
struct SharedParities {
    words: Vec<AtomicU64>,
    words_per_parity: usize,
}

impl SharedParities {
    fn new(count: usize, record_size: usize) -> Self {
        let words_per_parity: usize = words_per_record(record_size);
        Self {
            words: (0..count * words_per_parity)
                .map(|_| AtomicU64::new(0))
                .collect(),
            words_per_parity,
        }
    }

    fn slot(&self, index: usize) -> &[AtomicU64] {
        &self.words[index * self.words_per_parity..(index + 1) * self.words_per_parity]
    }

    #[cfg(test)]
    fn xor(&self, index: usize, entry: &[u64]) {
        debug_assert_eq!(entry.len(), self.words_per_parity);
        for (word, &value) in self.slot(index).iter().zip(entry) {
            word.fetch_xor(value, Ordering::Relaxed);
        }
    }

    fn xor_record_bytes(&self, index: usize, record: &[u8]) {
        let slot: &[AtomicU64] = self.slot(index);
        let full: usize = record.len() / 8;
        for (word, chunk) in slot[..full].iter().zip(record[..full * 8].chunks_exact(8)) {
            word.fetch_xor(
                u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")),
                Ordering::Relaxed,
            );
        }
        let rem: usize = record.len() % 8;
        if rem > 0 {
            let mut tail: [u8; 8] = [0u8; 8];
            tail[..rem].copy_from_slice(&record[full * 8..]);
            slot[full].fetch_xor(u64::from_le_bytes(tail), Ordering::Relaxed);
        }
    }

    /// XORs `entry` into parity `index` if `mask` is 1, and XORs zero if it is 0.
    ///
    /// The same words are read and written for both values of `mask`.
    #[cfg(feature = "tee")]
    fn xor_masked(&self, index: usize, entry: &[u64], mask: u64) {
        debug_assert_eq!(entry.len(), self.words_per_parity);
        debug_assert!(mask <= 1);
        let word_mask: u64 = mask.wrapping_neg();
        for (word, &value) in self.slot(index).iter().zip(entry) {
            word.fetch_xor(value & word_mask, Ordering::Relaxed);
        }
    }

    /// Writes parity `index` to `parity`, which has the record size.
    fn copy_to(&self, index: usize, parity: &mut [u8]) {
        debug_assert_eq!(words_per_record(parity.len()), self.words_per_parity);
        for (bytes, word) in parity.chunks_mut(8).zip(self.slot(index)) {
            let word_bytes: [u8; 8] = word.load(Ordering::Relaxed).to_le_bytes();
            bytes.copy_from_slice(&word_bytes[..bytes.len()]);
        }
    }
}

/// Accumulators of one run. They take the record size, rounded up to 8 bytes,
/// per regular hint and two times that per backup hint.
struct Accumulators {
    regular: SharedParities,
    backup_in: SharedParities,
    backup_out: SharedParities,
}

impl Accumulators {
    fn new(layout: &Layout) -> Self {
        Self {
            regular: SharedParities::new(layout.num_regular, layout.record_size),
            backup_in: SharedParities::new(layout.num_backup, layout.record_size),
            backup_out: SharedParities::new(layout.num_backup, layout.record_size),
        }
    }

    /// Overwrites the parities of `hints` with the accumulators.
    fn store(&self, hints: &mut HintSet) {
        for j in 0..hints.num_regular() {
            self.regular.copy_to(j, hints.regular_parity_mut(j));
        }
        for b in 0..hints.num_backup() {
            self.backup_in.copy_to(b, hints.backup_parity_in_mut(b));
            self.backup_out.copy_to(b, hints.backup_parity_out_mut(b));
        }
    }
}

/// Runs `process_block(block, report)` for each block on `threads` workers.
///
/// The workers take the blocks from a shared counter. `report(n)` tells that
/// `n` more entries are done; `progress_callback` then receives the total.
#[cfg(feature = "tee")]
fn for_each_block<P, B>(num_blocks: usize, threads: usize, progress_callback: P, process_block: B)
where
    P: Fn(usize) + Sync,
    B: Fn(usize, &dyn Fn(usize)) + Sync,
{
    let workers: usize = if cfg!(target_arch = "wasm32") {
        1
    } else {
        threads.clamp(1, num_blocks.max(1))
    };
    let done = AtomicUsize::new(0);
    let report = |entries: usize| {
        progress_callback(done.fetch_add(entries, Ordering::Relaxed) + entries);
    };

    if workers == 1 {
        for block in 0..num_blocks {
            process_block(block, &report);
        }
        return;
    }

    let next_block = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let block: usize = next_block.fetch_add(1, Ordering::Relaxed);
                if block >= num_blocks {
                    break;
                }
                process_block(block, &report);
            });
        }
    });
}

/// Maximum active hints buffered per worker batch in `fill_parities`.
///
/// Caps per-worker scratch memory to ~128 KiB regardless of total hint count,
/// while keeping batches large enough that SwapOrNotSr round-key overhead is
/// below 0.05%.
const FORWARD_HINT_BATCH: usize = 4096;

/// Reusable scratch buffers for forward-filtered per-block hint accumulation.
struct BlockScratch {
    select_vals: [u32; 256],
    active_hints: Vec<u64>,
    backup_in_flags: Vec<bool>,
    offsets: Vec<u64>,
    sr_keys: SrForwardKeys,
}

impl BlockScratch {
    fn new() -> Self {
        Self {
            select_vals: [0u32; 256],
            active_hints: Vec::with_capacity(FORWARD_HINT_BATCH),
            backup_in_flags: Vec::with_capacity(FORWARD_HINT_BATCH),
            offsets: Vec::with_capacity(FORWARD_HINT_BATCH),
            sr_keys: SrForwardKeys::new(),
        }
    }

    /// Streams active hints of `block` in bounded batches of at most
    /// [`FORWARD_HINT_BATCH`], evaluating their offsets via `table` and
    /// invoking `on_reg(j, offset)` / `on_bak(b, in_subset, offset)`.
    #[allow(clippy::too_many_arguments)]
    fn for_each_active_offset(
        &mut self,
        layout: &Layout,
        regular_cutoffs: &[u32],
        backup_cutoffs: &[u32],
        subset_prf: &SubsetPrf,
        iprf: &Iprf,
        block: usize,
        mut on_reg: impl FnMut(usize, usize),
        mut on_bak: impl FnMut(usize, bool, usize),
    ) {
        let table: IprfTable<'_> = iprf.table();
        table.prepare_forward_keys(&mut self.sr_keys);
        let domain: usize = usize::try_from(iprf.domain()).unwrap_or(usize::MAX);
        let reg_limit: usize = layout.num_regular.min(domain);
        let bak_limit: usize = layout
            .num_backup
            .min(domain.saturating_sub(layout.num_regular));

        self.active_hints.clear();
        let mut start: usize = 0;
        while start < reg_limit {
            let rem_batch: usize = FORWARD_HINT_BATCH - self.active_hints.len();
            let chunk_len: usize = self.select_vals.len().min(reg_limit - start).min(rem_batch);
            subset_prf.select_batch_for_block(
                start as u64,
                block,
                &mut self.select_vals[..chunk_len],
            );
            for i in 0..chunk_len {
                let j: usize = start + i;
                let cutoff: u32 = regular_cutoffs[j];
                if cutoff != INVALID_CUTOFF && self.select_vals[i] < cutoff {
                    self.active_hints.push(j as u64);
                }
            }
            start += chunk_len;

            if (self.active_hints.len() == FORWARD_HINT_BATCH || start == reg_limit)
                && !self.active_hints.is_empty()
            {
                debug_assert!(self.active_hints.len() <= FORWARD_HINT_BATCH);
                table.forward_batch_with_keys(
                    &self.active_hints,
                    &mut self.sr_keys,
                    &mut self.offsets,
                );
                for (&hint_id, &off) in self.active_hints.iter().zip(self.offsets.iter()) {
                    on_reg(hint_id as usize, off as usize);
                }
                self.active_hints.clear();
            }
        }

        self.active_hints.clear();
        self.backup_in_flags.clear();
        let mut b_start: usize = 0;
        while b_start < bak_limit {
            let rem_batch: usize = FORWARD_HINT_BATCH - self.active_hints.len();
            let chunk_len: usize = self
                .select_vals
                .len()
                .min(bak_limit - b_start)
                .min(rem_batch);
            let hint_base: u64 = (layout.num_regular + b_start) as u64;
            subset_prf.select_batch_for_block(hint_base, block, &mut self.select_vals[..chunk_len]);
            for i in 0..chunk_len {
                let b: usize = b_start + i;
                let cutoff: u32 = backup_cutoffs[b];
                if cutoff == INVALID_CUTOFF {
                    continue;
                }
                self.active_hints.push(hint_base + i as u64);
                self.backup_in_flags.push(self.select_vals[i] < cutoff);
            }
            b_start += chunk_len;

            if (self.active_hints.len() == FORWARD_HINT_BATCH || b_start == bak_limit)
                && !self.active_hints.is_empty()
            {
                debug_assert!(self.active_hints.len() <= FORWARD_HINT_BATCH);
                debug_assert_eq!(self.active_hints.len(), self.backup_in_flags.len());
                table.forward_batch_with_keys(
                    &self.active_hints,
                    &mut self.sr_keys,
                    &mut self.offsets,
                );
                for ((&hint_id, &in_sub), &off) in self
                    .active_hints
                    .iter()
                    .zip(self.backup_in_flags.iter())
                    .zip(self.offsets.iter())
                {
                    on_bak(hint_id as usize - layout.num_regular, in_sub, off as usize);
                }
                self.active_hints.clear();
                self.backup_in_flags.clear();
            }
        }
    }
}

#[inline]
fn xor_bytes_in_place(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    let full: usize = dst.len() / 8;
    for (d, s) in dst[..full * 8]
        .chunks_exact_mut(8)
        .zip(src[..full * 8].chunks_exact(8))
    {
        let dv: u64 = u64::from_le_bytes(d.try_into().expect("8-byte chunk"));
        let sv: u64 = u64::from_le_bytes(s.try_into().expect("8-byte chunk"));
        d.copy_from_slice(&(dv ^ sv).to_le_bytes());
    }
    for (d, &s) in dst[full * 8..].iter_mut().zip(&src[full * 8..]) {
        *d ^= s;
    }
}

/// Computes the parities of `hints` from `database` (the streaming phase).
///
/// `hints` holds the geometry and the cutoffs; the function overwrites its
/// parities. `database` holds the `num_entries` records of the geometry one
/// after another. `block_iprfs[alpha]` is the iPRF of block `alpha`, with the
/// total hint count as its domain and the block size as its range.
/// `subset_prf` is the PRF that gave the cutoffs.
///
/// A record at an index of `num_entries` or above is a padding record. It is
/// zero and changes no parity, so the function does no iPRF inverse for it.
/// A hint with [`INVALID_CUTOFF`] gets no record.
///
/// `threads` workers process the blocks; 0 counts as 1, and more workers than
/// blocks are not started. The parities are equal for every thread count.
/// When running with more than one worker, shared atomic accumulators take
/// the record size, rounded up to 8 bytes, per regular hint and two times
/// that per backup hint, in addition to `hints`. Single-worker runs XOR
/// directly into `hints` without extra parity buffers.
///
/// `progress_callback` receives the number of entries that are done; calls
/// from different workers can arrive out of order.
///
/// # Panics
/// Panics if `database` does not have `num_entries` records of the record
/// size of `hints`, if `block_iprfs` does not have one iPRF for each block,
/// or if `num_blocks * block_size` of the geometry is below `num_entries`
/// (the records after the last block would get no hint).
pub fn fill_parities(
    hints: &mut HintSet,
    database: &[u8],
    block_iprfs: &[Iprf],
    subset_prf: &SubsetPrf,
    threads: usize,
    progress_callback: impl Fn(usize) + Sync,
) {
    let layout: Layout = Layout::new(hints, database, block_iprfs.len());
    let workers: usize = if cfg!(target_arch = "wasm32") {
        1
    } else {
        threads.clamp(1, layout.num_blocks.max(1))
    };

    if workers == 1 {
        let (regular_cutoffs, backup_cutoffs, regular_parities, backup_parities) =
            hints.clear_and_split_parities_mut();
        let r: usize = layout.record_size;
        let mut scratch: BlockScratch = BlockScratch::new();
        let mut done: usize = 0;

        for (block, iprf) in block_iprfs.iter().enumerate().take(layout.num_blocks) {
            let base_entry: usize = block * layout.block_size;
            let valid_offsets: usize = layout
                .num_entries
                .saturating_sub(base_entry)
                .min(layout.block_size);

            if valid_offsets == 0 {
                done += layout.block_size;
                progress_callback(done);
                continue;
            }

            if valid_offsets * 2 < layout.block_size {
                let table: IprfTable<'_> = iprf.table();
                for offset in 0..valid_offsets {
                    let rec: &[u8] = record_at(database, r, base_entry + offset);
                    for hint_id in table.inverse(offset as u64) {
                        let j: usize = hint_id as usize;
                        if j < layout.num_regular {
                            if subset_prf.contains(hint_id, block, regular_cutoffs[j]) {
                                xor_bytes_in_place(&mut regular_parities[j * r..(j + 1) * r], rec);
                            }
                        } else if j - layout.num_regular < layout.num_backup {
                            let b: usize = j - layout.num_regular;
                            let cutoff: u32 = backup_cutoffs[b];
                            if cutoff == INVALID_CUTOFF {
                                continue;
                            }
                            let dst: &mut [u8] = if subset_prf.contains(hint_id, block, cutoff) {
                                &mut backup_parities[2 * b * r..(2 * b + 1) * r]
                            } else {
                                &mut backup_parities[(2 * b + 1) * r..(2 * b + 2) * r]
                            };
                            xor_bytes_in_place(dst, rec);
                        }
                    }
                }
            } else {
                scratch.for_each_active_offset(
                    &layout,
                    regular_cutoffs,
                    backup_cutoffs,
                    subset_prf,
                    iprf,
                    block,
                    |j, off| {
                        if off < valid_offsets {
                            let rec: &[u8] = record_at(database, r, base_entry + off);
                            xor_bytes_in_place(&mut regular_parities[j * r..(j + 1) * r], rec);
                        }
                    },
                    |b, in_sub, off| {
                        if off < valid_offsets {
                            let rec: &[u8] = record_at(database, r, base_entry + off);
                            let dst: &mut [u8] = if in_sub {
                                &mut backup_parities[2 * b * r..(2 * b + 1) * r]
                            } else {
                                &mut backup_parities[(2 * b + 1) * r..(2 * b + 2) * r]
                            };
                            xor_bytes_in_place(dst, rec);
                        }
                    },
                );
            }

            done += layout.block_size;
            progress_callback(done);
        }
        return;
    }

    let accumulators: Accumulators = Accumulators::new(&layout);
    let regular_cutoffs: &[u32] = hints.regular_cutoffs();
    let backup_cutoffs: &[u32] = hints.backup_cutoffs();
    let r: usize = layout.record_size;

    let done = AtomicUsize::new(0);
    let next_block = AtomicUsize::new(0);
    let report = |entries: usize| {
        progress_callback(done.fetch_add(entries, Ordering::Relaxed) + entries);
    };

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut scratch: BlockScratch = BlockScratch::new();
                loop {
                    let block: usize = next_block.fetch_add(1, Ordering::Relaxed);
                    if block >= layout.num_blocks {
                        break;
                    }
                    let base_entry: usize = block * layout.block_size;
                    let valid_offsets: usize = layout
                        .num_entries
                        .saturating_sub(base_entry)
                        .min(layout.block_size);

                    if valid_offsets == 0 {
                        report(layout.block_size);
                        continue;
                    }

                    if valid_offsets * 2 < layout.block_size {
                        let table: IprfTable<'_> = block_iprfs[block].table();
                        for offset in 0..valid_offsets {
                            let rec: &[u8] = record_at(database, r, base_entry + offset);
                            for hint_id in table.inverse(offset as u64) {
                                let j: usize = hint_id as usize;
                                if j < layout.num_regular {
                                    if subset_prf.contains(hint_id, block, regular_cutoffs[j]) {
                                        accumulators.regular.xor_record_bytes(j, rec);
                                    }
                                } else if j - layout.num_regular < layout.num_backup {
                                    let b: usize = j - layout.num_regular;
                                    let cutoff: u32 = backup_cutoffs[b];
                                    if cutoff == INVALID_CUTOFF {
                                        continue;
                                    }
                                    if subset_prf.contains(hint_id, block, cutoff) {
                                        accumulators.backup_in.xor_record_bytes(b, rec);
                                    } else {
                                        accumulators.backup_out.xor_record_bytes(b, rec);
                                    }
                                }
                            }
                        }
                    } else {
                        scratch.for_each_active_offset(
                            &layout,
                            regular_cutoffs,
                            backup_cutoffs,
                            subset_prf,
                            &block_iprfs[block],
                            block,
                            |j, off| {
                                if off < valid_offsets {
                                    let rec: &[u8] = record_at(database, r, base_entry + off);
                                    accumulators.regular.xor_record_bytes(j, rec);
                                }
                            },
                            |b, in_sub, off| {
                                if off < valid_offsets {
                                    let rec: &[u8] = record_at(database, r, base_entry + off);
                                    if in_sub {
                                        accumulators.backup_in.xor_record_bytes(b, rec);
                                    } else {
                                        accumulators.backup_out.xor_record_bytes(b, rec);
                                    }
                                }
                            },
                        );
                    }

                    report(layout.block_size);
                }
            });
        }
    });

    accumulators.store(hints);
}
