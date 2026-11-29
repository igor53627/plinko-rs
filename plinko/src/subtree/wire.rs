//! Versioned, sans-I/O binary wire codecs for `plinko::subtree` and
//! `plinko::multilevel` transport messages (`TASK-40` / `decision-3`).
//!
//! Designed for both native `plinko-rpc` servers/clients and zero-import
//! `wasm32-unknown-unknown` builds (`--no-default-features`):
//!
//! - Every top-level frame begins with a 4-byte ASCII magic tag and a 2-byte
//!   little-endian wire version (`WIRE_VERSION = 1`).
//! - All counts and lengths are checked against explicit byte budgets **before**
//!   allocating memory.
//! - Encodings are canonical (strictly sorted `overflow` keys, non-overlapping
//!   positive-length `SparseBucketDelta` runs, zeroed unused padding bits in
//!   bit-packed query colors, and trailing-byte rejection on slice decode).
//! - [`RpcManifest`] intentionally omits any SMT `root` field so callers cannot
//!   accidentally source `trusted_root` from an unauthenticated manifest
//!   instead of an out-of-band verified block header.

use super::{
    OverflowOp, SlotKeyMode, SparseBucketDelta, SubtreeEpochUpdate, SubtreeError,
    SubtreeLookupAnswer, SubtreeLookupQuery, SubtreeTableSpec, MAX_SUBTREE_UPDATE_EXPANDED_BYTES,
};
use crate::multilevel::{
    LevelBackend, LevelSpec, MultiLevelAnswer, MultiLevelError, MultiLevelParams, MultiLevelQuery,
    MAX_LEVELS,
};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::io::{self, Read};

/// Current wire framing version for all codecs in this module.
pub const WIRE_VERSION: u16 = 1;

/// 4-byte magic tag for [`encode_table_spec`] / [`decode_table_spec`].
pub const MAGIC_TABLE_SPEC: [u8; 4] = *b"PTS1";
/// 4-byte magic tag for [`encode_multilevel_params`] / [`decode_multilevel_params`].
pub const MAGIC_MULTILEVEL_PARAMS: [u8; 4] = *b"PMP1";
/// 4-byte magic tag for [`encode_subtree_query`] / [`decode_subtree_query`].
pub const MAGIC_SUBTREE_QUERY: [u8; 4] = *b"PSQ1";
/// 4-byte magic tag for [`encode_subtree_answer`] / [`decode_subtree_answer`].
pub const MAGIC_SUBTREE_ANSWER: [u8; 4] = *b"PSA1";
/// 4-byte magic tag for [`encode_multilevel_query`] / [`decode_multilevel_query`].
pub const MAGIC_MULTILEVEL_QUERY: [u8; 4] = *b"PMQ1";
/// 4-byte magic tag for [`encode_multilevel_answer`] / [`decode_multilevel_answer`].
pub const MAGIC_MULTILEVEL_ANSWER: [u8; 4] = *b"PMA1";
/// 4-byte magic tag for [`encode_epoch_update`] / [`decode_epoch_update`].
pub const MAGIC_EPOCH_UPDATE: [u8; 4] = *b"PSU1";
/// 4-byte magic tag for [`encode_delta_stream`] / [`decode_delta_stream`].
pub const MAGIC_DELTA_STREAM: [u8; 4] = *b"PSD1";
/// 4-byte magic tag for [`SubtreeSnapshotHeader`].
pub const MAGIC_SNAPSHOT_HEADER: [u8; 4] = *b"PSS1";
/// 4-byte magic tag for [`RpcManifest`].
pub const MAGIC_MANIFEST: [u8; 4] = *b"PSM1";

/// Default maximum encoded byte budget for a query frame (`4 MiB`).
pub const MAX_WIRE_QUERY_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum encoded byte budget for an answer frame (`16 MiB`).
pub const MAX_WIRE_ANSWER_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum encoded byte budget for one `SubtreeEpochUpdate` frame (`32 MiB`).
pub const MAX_WIRE_UPDATE_BYTES: usize = 32 * 1024 * 1024;
/// Default maximum encoded byte budget for an ordered delta stream (`64 MiB`).
pub const MAX_WIRE_DELTA_STREAM_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of per-epoch update frames allowed in one delta stream response.
pub const MAX_WIRE_DELTA_STREAM_FRAMES: usize = 4096;
/// Default maximum encoded byte budget for a [`SubtreeSnapshotHeader`] (`16 MiB`).
pub const MAX_WIRE_SNAPSHOT_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum encoded byte budget for an [`RpcManifest`] (`1 MiB`).
pub const MAX_WIRE_MANIFEST_BYTES: usize = 1024 * 1024;

/// Maximum UTF-8 byte length of a table name in [`TableManifestEntry`].
pub const MAX_TABLE_NAME_LEN: usize = 64;
/// Maximum UTF-8 byte length of an HTTP path in [`RpcManifest`].
pub const MAX_MANIFEST_PATH_LEN: usize = 256;
/// Maximum number of tables listed in an [`RpcManifest`].
pub const MAX_MANIFEST_TABLES: usize = 256;

/// Errors returned by `plinko::subtree::wire` encoders and decoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    /// Leading 4-byte frame magic did not match the expected message type.
    InvalidMagic {
        /// Expected 4-byte magic tag.
        expected: [u8; 4],
        /// Observed 4-byte magic tag.
        got: [u8; 4],
    },
    /// Wire version is not supported by this decoder.
    UnsupportedVersion(u16),
    /// Input ended before the frame was complete.
    UnexpectedEof,
    /// Extra unread bytes remained after decoding a complete frame.
    TrailingBytes,
    /// Input or declared length exceeded the configured decode/encode budget.
    BudgetExceeded(&'static str),
    /// Semantic or canonical-encoding violation.
    InvalidValue(&'static str),
    /// Validation error from `plinko::subtree`.
    Subtree(SubtreeError),
    /// Validation error from `plinko::multilevel`.
    MultiLevel(MultiLevelError),
    /// Underlying I/O failure while reading from a stream.
    Io(String),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic { expected, got } => {
                write!(f, "invalid wire magic: expected {expected:?}, got {got:?}")
            }
            Self::UnsupportedVersion(v) => write!(f, "unsupported wire version: {v}"),
            Self::UnexpectedEof => write!(f, "unexpected end of wire frame"),
            Self::TrailingBytes => write!(f, "trailing bytes after wire frame"),
            Self::BudgetExceeded(msg) => write!(f, "wire budget exceeded: {msg}"),
            Self::InvalidValue(msg) => write!(f, "invalid wire value: {msg}"),
            Self::Subtree(err) => write!(f, "subtree validation error: {err}"),
            Self::MultiLevel(err) => write!(f, "multilevel validation error: {err}"),
            Self::Io(msg) => write!(f, "wire I/O error: {msg}"),
        }
    }
}

impl Error for WireError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Subtree(err) => Some(err),
            Self::MultiLevel(err) => Some(err),
            _ => None,
        }
    }
}

impl From<SubtreeError> for WireError {
    fn from(err: SubtreeError) -> Self {
        Self::Subtree(err)
    }
}

impl From<MultiLevelError> for WireError {
    fn from(err: MultiLevelError) -> Self {
        Self::MultiLevel(err)
    }
}

/// Validates a table name used in HTTP routes and [`TableManifestEntry`].
///
/// Must be 1..=64 ASCII bytes matching `[a-zA-Z0-9_-]`.
pub fn validate_table_name(name: &str) -> Result<(), WireError> {
    if name.is_empty() || name.len() > MAX_TABLE_NAME_LEN {
        return Err(WireError::InvalidValue(
            "table name length must be in 1..=64",
        ));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(WireError::InvalidValue(
            "table name must contain only ASCII [a-zA-Z0-9_-]",
        ));
    }
    Ok(())
}

fn validate_manifest_path(path: &str) -> Result<(), WireError> {
    if !path.starts_with('/') || path.starts_with("//") {
        return Err(WireError::InvalidValue(
            "manifest OHTTP path must start with a single '/'",
        ));
    }
    if !path
        .bytes()
        .all(|b| b.is_ascii_graphic() && b != b'?' && b != b'#')
    {
        return Err(WireError::InvalidValue(
            "manifest OHTTP path must be printable ASCII without whitespace, query, or fragment",
        ));
    }
    Ok(())
}

/// Self-describing header prepended before raw `database.bin` bytes in an
/// immutable snapshot response (`GET /pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}`).
///
/// Allows a streaming client to construct [`crate::subtree::VerifiedSubtreeHintBuilder`]
/// directly from the snapshot stream before feeding `database.bin` bytes.
/// Callers must still verify the resulting SMT root against an externally
/// authenticated `(trusted_state_epoch, trusted_root)` from a signed header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubtreeSnapshotHeader {
    /// Subtree table geometry and `table_epoch`.
    pub spec: SubtreeTableSpec,
    /// Multi-level PIR geometry (must match `spec.num_buckets()` and `spec.record_size()`).
    pub params: MultiLevelParams,
    /// 32-byte [`crate::subtree::SmtHasher::hasher_id`] identifying the SMT hasher.
    pub hasher_id: [u8; 32],
    /// Logical state epoch of this snapshot (for example block number).
    pub state_epoch: u64,
    /// PIR backend snapshot epoch (`MultiLevelClient::epoch()`).
    pub backend_epoch: u64,
    /// BLAKE3 digest of the exact `database.bin` bytes following this header.
    pub snapshot_digest: [u8; 32],
    /// Public overflow entries at `state_epoch` (sorted by `smt_key`).
    pub overflow: BTreeMap<[u8; 32], Vec<u8>>,
}

impl SubtreeSnapshotHeader {
    /// Validates internal consistency between `spec`, `params`, and `overflow`.
    pub fn validate(&self) -> Result<(), WireError> {
        self.spec.validate()?;
        let _ = MultiLevelParams::custom(
            self.params.num_entries,
            self.params.record_size,
            self.params.levels.clone(),
        )?;
        if self.params.num_entries != self.spec.num_buckets()
            || self.params.record_size != self.spec.record_size()
        {
            return Err(WireError::InvalidValue(
                "MultiLevelParams geometry does not match SubtreeTableSpec",
            ));
        }
        for v in self.overflow.values() {
            if v.len() != self.spec.value_size {
                return Err(WireError::InvalidValue(
                    "overflow entry length does not match spec.value_size",
                ));
            }
        }
        Ok(())
    }

    /// Encodes this snapshot header as a self-delimiting binary frame (`PSS1`).
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        self.encode_with_limit(MAX_WIRE_SNAPSHOT_HEADER_BYTES)
    }

    /// Encodes this snapshot header as a self-delimiting binary frame (`PSS1`),
    /// failing with [`WireError::BudgetExceeded`] before allocation if the
    /// complete frame exceeds `max_bytes`.
    pub fn encode_with_limit(&self, max_bytes: usize) -> Result<Vec<u8>, WireError> {
        self.validate()?;
        // Exact frame size:
        //   10 (magic+ver+payload_len)
        // + 18 (table spec: 1+1+4+4+8)
        // + 13 + 17*levels (multilevel params: 8+4+1 + levels*(4+4+4+4+1))
        // + 32 (hasher_id) + 8 (state_epoch) + 8 (backend_epoch) + 32 (snapshot_digest) + 4 (ov_count)
        // + overflow.len() * (32 + value_size)
        let levels_bytes: usize = self
            .params
            .levels
            .len()
            .checked_mul(17)
            .ok_or(WireError::BudgetExceeded("params wire bytes overflow"))?;
        let ov_entry_bytes: usize = 32usize
            .checked_add(self.spec.value_size)
            .ok_or(WireError::BudgetExceeded("overflow entry bytes overflow"))?;
        let ov_bytes: usize = self
            .overflow
            .len()
            .checked_mul(ov_entry_bytes)
            .ok_or(WireError::BudgetExceeded("overflow wire bytes overflow"))?;
        let payload_len_exact: usize = (18usize + 13 + 32 + 8 + 8 + 32 + 4)
            .checked_add(levels_bytes)
            .and_then(|n| n.checked_add(ov_bytes))
            .ok_or(WireError::BudgetExceeded("snapshot header size overflow"))?;
        let total_len: usize = 10usize
            .checked_add(payload_len_exact)
            .ok_or(WireError::BudgetExceeded("snapshot header size overflow"))?;
        if total_len > max_bytes {
            return Err(WireError::BudgetExceeded(
                "snapshot header exceeds max_bytes",
            ));
        }
        let payload_len_u32: u32 = u32::try_from(payload_len_exact)
            .map_err(|_| WireError::BudgetExceeded("snapshot header exceeds u32"))?;

        let mut payload = Vec::with_capacity(payload_len_exact);
        write_table_spec(&mut payload, &self.spec)?;
        write_multilevel_params(&mut payload, &self.params)?;
        payload.extend_from_slice(&self.hasher_id);
        payload.extend_from_slice(&self.state_epoch.to_le_bytes());
        payload.extend_from_slice(&self.backend_epoch.to_le_bytes());
        payload.extend_from_slice(&self.snapshot_digest);
        let ov_count: u32 = u32::try_from(self.overflow.len())
            .map_err(|_| WireError::BudgetExceeded("overflow entry count exceeds u32"))?;
        payload.extend_from_slice(&ov_count.to_le_bytes());
        for (k, v) in &self.overflow {
            payload.extend_from_slice(k);
            payload.extend_from_slice(v);
        }
        debug_assert_eq!(payload.len(), payload_len_exact);
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&MAGIC_SNAPSHOT_HEADER);
        out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
        out.extend_from_slice(&payload_len_u32.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decodes a [`SubtreeSnapshotHeader`] from an exact byte slice using
    /// [`MAX_WIRE_SNAPSHOT_HEADER_BYTES`].
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        Self::decode_with_limit(bytes, MAX_WIRE_SNAPSHOT_HEADER_BYTES)
    }

    /// Decodes a [`SubtreeSnapshotHeader`] from an exact byte slice enforcing
    /// `max_bytes` before allocation.
    pub fn decode_with_limit(bytes: &[u8], max_bytes: usize) -> Result<Self, WireError> {
        if bytes.len() > max_bytes {
            return Err(WireError::BudgetExceeded(
                "snapshot header exceeds max_bytes",
            ));
        }
        let mut cursor: &[u8] = bytes;
        let header = Self::read_from(&mut cursor, max_bytes)?;
        if !cursor.is_empty() {
            return Err(WireError::TrailingBytes);
        }
        Ok(header)
    }

    /// Reads a self-delimiting [`SubtreeSnapshotHeader`] from `reader`, leaving
    /// `reader` positioned immediately at byte 0 of `database.bin`.
    pub fn read_from<R: Read>(reader: &mut R, max_bytes: usize) -> Result<Self, WireError> {
        let mut prefix = [0u8; 10];
        read_exact_wire(reader, &mut prefix)?;
        let magic: [u8; 4] = prefix[0..4].try_into().expect("4 bytes");
        if magic != MAGIC_SNAPSHOT_HEADER {
            return Err(WireError::InvalidMagic {
                expected: MAGIC_SNAPSHOT_HEADER,
                got: magic,
            });
        }
        let version = u16::from_le_bytes([prefix[4], prefix[5]]);
        if version != WIRE_VERSION {
            return Err(WireError::UnsupportedVersion(version));
        }
        let payload_len: usize = u32::from_le_bytes(prefix[6..10].try_into().expect("4")) as usize;
        let total_len: usize = 10usize
            .checked_add(payload_len)
            .ok_or(WireError::BudgetExceeded("snapshot header length overflow"))?;
        if total_len > max_bytes {
            return Err(WireError::BudgetExceeded(
                "snapshot header payload exceeds max_bytes",
            ));
        }
        let mut payload = vec![0u8; payload_len];
        read_exact_wire(reader, &mut payload)?;

        let mut dec = Decoder::new(&payload);
        let spec = read_table_spec(&mut dec)?;
        let params = read_multilevel_params(&mut dec)?;
        let hasher_id = dec.read_array_32()?;
        let state_epoch = dec.read_u64()?;
        let backend_epoch = dec.read_u64()?;
        let snapshot_digest = dec.read_array_32()?;
        let ov_count = dec.read_u32()? as usize;
        let ov_entry_wire: usize = 32usize
            .checked_add(spec.value_size)
            .ok_or(WireError::BudgetExceeded("overflow wire entry overflow"))?;
        let ov_bytes_needed: usize = ov_count
            .checked_mul(ov_entry_wire)
            .ok_or(WireError::BudgetExceeded("overflow wire bytes overflow"))?;
        if ov_bytes_needed > dec.remaining() {
            return Err(WireError::UnexpectedEof);
        }
        let mut overflow = BTreeMap::new();
        let mut prev_key: Option<[u8; 32]> = None;
        for _ in 0..ov_count {
            let k = dec.read_array_32()?;
            if let Some(prev) = prev_key {
                if k <= prev {
                    return Err(WireError::InvalidValue(
                        "snapshot header overflow keys must be strictly sorted",
                    ));
                }
            }
            prev_key = Some(k);
            let v = dec.read_bytes(spec.value_size)?.to_vec();
            overflow.insert(k, v);
        }
        dec.finish()?;

        let header = Self {
            spec,
            params,
            hasher_id,
            state_epoch,
            backend_epoch,
            snapshot_digest,
            overflow,
        };
        header.validate()?;
        Ok(header)
    }
}

/// Metadata for one published table inside [`RpcManifest`].
///
/// Intentionally omits any SMT root so clients must obtain `trusted_root`
/// out-of-band from an authenticated block header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableManifestEntry {
    /// Table identifier used in HTTP routes (`[a-zA-Z0-9_-]{1,64}`).
    pub name: String,
    /// Current table specification (including `table_epoch`).
    pub spec: SubtreeTableSpec,
    /// Multi-level PIR parameters for this table.
    pub params: MultiLevelParams,
    /// 32-byte [`crate::subtree::SmtHasher::hasher_id`].
    pub hasher_id: [u8; 32],
    /// Latest committed logical `state_epoch`.
    pub state_epoch: u64,
    /// Latest committed PIR `backend_epoch`.
    pub backend_epoch: u64,
    /// Earliest `from_state_epoch` still retained in the server's delta window
    /// for `spec.table_epoch` (equals `state_epoch` when no deltas are cached).
    pub oldest_delta_from_epoch: u64,
    /// BLAKE3 digest of the serving `database.bin` bytes at `state_epoch`.
    pub snapshot_digest: [u8; 32],
}

/// Server-published manifest served at `GET /pir/v1/manifest` (`PSM1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcManifest {
    /// Path serving RFC 9458 `application/ohttp-keys` (empty if OHTTP is not configured).
    pub ohttp_keys_path: String,
    /// Path serving RFC 9458 OHTTP gateway `POST` requests (empty if OHTTP is not configured).
    pub ohttp_gateway_path: String,
    /// Tables served by this `plinko-rpc` instance.
    pub tables: Vec<TableManifestEntry>,
}

impl RpcManifest {
    /// Validates manifest paths, table names, and table geometries.
    pub fn validate(&self) -> Result<(), WireError> {
        if self.ohttp_keys_path.len() > MAX_MANIFEST_PATH_LEN
            || self.ohttp_gateway_path.len() > MAX_MANIFEST_PATH_LEN
        {
            return Err(WireError::BudgetExceeded("manifest OHTTP path too long"));
        }
        if self.ohttp_keys_path.is_empty() != self.ohttp_gateway_path.is_empty() {
            return Err(WireError::InvalidValue(
                "ohttp_keys_path and ohttp_gateway_path must both be set or both be empty",
            ));
        }
        if !self.ohttp_keys_path.is_empty() {
            validate_manifest_path(&self.ohttp_keys_path)?;
            validate_manifest_path(&self.ohttp_gateway_path)?;
        }
        if self.tables.len() > MAX_MANIFEST_TABLES {
            return Err(WireError::BudgetExceeded(
                "manifest exceeds MAX_MANIFEST_TABLES",
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(self.tables.len());
        for entry in &self.tables {
            validate_table_name(&entry.name)?;
            if !seen.insert(entry.name.as_str()) {
                return Err(WireError::InvalidValue("duplicate table name in manifest"));
            }
            entry.spec.validate()?;
            let _ = MultiLevelParams::custom(
                entry.params.num_entries,
                entry.params.record_size,
                entry.params.levels.clone(),
            )?;
            if entry.params.num_entries != entry.spec.num_buckets()
                || entry.params.record_size != entry.spec.record_size()
            {
                return Err(WireError::InvalidValue(
                    "manifest MultiLevelParams does not match SubtreeTableSpec",
                ));
            }
            if entry.oldest_delta_from_epoch > entry.state_epoch {
                return Err(WireError::InvalidValue(
                    "manifest oldest_delta_from_epoch exceeds state_epoch",
                ));
            }
        }
        Ok(())
    }

    /// Encodes this manifest as a binary frame (`PSM1`).
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        self.validate()?;
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC_MANIFEST);
        out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
        write_str_u16(&mut out, &self.ohttp_keys_path)?;
        write_str_u16(&mut out, &self.ohttp_gateway_path)?;
        let count: u32 = u32::try_from(self.tables.len())
            .map_err(|_| WireError::BudgetExceeded("manifest table count exceeds u32"))?;
        out.extend_from_slice(&count.to_le_bytes());
        for entry in &self.tables {
            write_str_u16(&mut out, &entry.name)?;
            write_table_spec(&mut out, &entry.spec)?;
            write_multilevel_params(&mut out, &entry.params)?;
            out.extend_from_slice(&entry.hasher_id);
            out.extend_from_slice(&entry.state_epoch.to_le_bytes());
            out.extend_from_slice(&entry.backend_epoch.to_le_bytes());
            out.extend_from_slice(&entry.oldest_delta_from_epoch.to_le_bytes());
            out.extend_from_slice(&entry.snapshot_digest);
        }
        Ok(out)
    }

    /// Decodes an [`RpcManifest`] using [`MAX_WIRE_MANIFEST_BYTES`].
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        Self::decode_with_limit(bytes, MAX_WIRE_MANIFEST_BYTES)
    }

    /// Decodes an [`RpcManifest`] enforcing `max_bytes`.
    pub fn decode_with_limit(bytes: &[u8], max_bytes: usize) -> Result<Self, WireError> {
        if bytes.len() > max_bytes {
            return Err(WireError::BudgetExceeded("manifest exceeds max_bytes"));
        }
        let mut dec = Decoder::new(bytes);
        dec.expect_header(MAGIC_MANIFEST)?;
        let ohttp_keys_path = read_str_u16(&mut dec, MAX_MANIFEST_PATH_LEN)?;
        let ohttp_gateway_path = read_str_u16(&mut dec, MAX_MANIFEST_PATH_LEN)?;
        let count = dec.read_u32()? as usize;
        if count > MAX_MANIFEST_TABLES {
            return Err(WireError::BudgetExceeded(
                "manifest exceeds MAX_MANIFEST_TABLES",
            ));
        }
        let mut tables = Vec::with_capacity(count);
        for _ in 0..count {
            let name = read_str_u16(&mut dec, MAX_TABLE_NAME_LEN)?;
            let spec = read_table_spec(&mut dec)?;
            let params = read_multilevel_params(&mut dec)?;
            let hasher_id = dec.read_array_32()?;
            let state_epoch = dec.read_u64()?;
            let backend_epoch = dec.read_u64()?;
            let oldest_delta_from_epoch = dec.read_u64()?;
            let snapshot_digest = dec.read_array_32()?;
            tables.push(TableManifestEntry {
                name,
                spec,
                params,
                hasher_id,
                state_epoch,
                backend_epoch,
                oldest_delta_from_epoch,
                snapshot_digest,
            });
        }
        dec.finish()?;
        let manifest = Self {
            ohttp_keys_path,
            ohttp_gateway_path,
            tables,
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

/// Encodes a [`SubtreeTableSpec`] as a standalone binary frame (`PTS1`).
pub fn encode_table_spec(spec: &SubtreeTableSpec) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::with_capacity(24);
    out.extend_from_slice(&MAGIC_TABLE_SPEC);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    write_table_spec(&mut out, spec)?;
    Ok(out)
}

/// Decodes a standalone [`SubtreeTableSpec`] frame (`PTS1`).
pub fn decode_table_spec(bytes: &[u8]) -> Result<SubtreeTableSpec, WireError> {
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_TABLE_SPEC)?;
    let spec = read_table_spec(&mut dec)?;
    dec.finish()?;
    Ok(spec)
}

/// Encodes a [`MultiLevelParams`] as a standalone binary frame (`PMP1`).
pub fn encode_multilevel_params(params: &MultiLevelParams) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::with_capacity(32 + params.levels.len() * 17);
    out.extend_from_slice(&MAGIC_MULTILEVEL_PARAMS);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    write_multilevel_params(&mut out, params)?;
    Ok(out)
}

/// Decodes a standalone [`MultiLevelParams`] frame (`PMP1`).
pub fn decode_multilevel_params(bytes: &[u8]) -> Result<MultiLevelParams, WireError> {
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_MULTILEVEL_PARAMS)?;
    let params = read_multilevel_params(&mut dec)?;
    dec.finish()?;
    Ok(params)
}

/// Encodes a [`MultiLevelQuery`] as a standalone binary frame (`PMQ1`).
pub fn encode_multilevel_query(query: &MultiLevelQuery) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC_MULTILEVEL_QUERY);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    write_multilevel_query_body(&mut out, query)?;
    Ok(out)
}

/// Decodes a [`MultiLevelQuery`] using [`MAX_WIRE_QUERY_BYTES`].
pub fn decode_multilevel_query(bytes: &[u8]) -> Result<MultiLevelQuery, WireError> {
    decode_multilevel_query_with_limit(bytes, MAX_WIRE_QUERY_BYTES)
}

/// Decodes a [`MultiLevelQuery`] enforcing `max_bytes`.
pub fn decode_multilevel_query_with_limit(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<MultiLevelQuery, WireError> {
    if bytes.len() > max_bytes {
        return Err(WireError::BudgetExceeded(
            "multilevel query exceeds max_bytes",
        ));
    }
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_MULTILEVEL_QUERY)?;
    let query = read_multilevel_query_body(&mut dec)?;
    dec.finish()?;
    Ok(query)
}

/// Encodes a [`MultiLevelAnswer`] as a standalone binary frame (`PMA1`).
pub fn encode_multilevel_answer(answer: &MultiLevelAnswer) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC_MULTILEVEL_ANSWER);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    write_multilevel_answer_body(&mut out, answer)?;
    Ok(out)
}

/// Decodes a [`MultiLevelAnswer`] using [`MAX_WIRE_ANSWER_BYTES`].
pub fn decode_multilevel_answer(bytes: &[u8]) -> Result<MultiLevelAnswer, WireError> {
    decode_multilevel_answer_with_limit(bytes, MAX_WIRE_ANSWER_BYTES)
}

/// Decodes a [`MultiLevelAnswer`] enforcing `max_bytes`.
pub fn decode_multilevel_answer_with_limit(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<MultiLevelAnswer, WireError> {
    if bytes.len() > max_bytes {
        return Err(WireError::BudgetExceeded(
            "multilevel answer exceeds max_bytes",
        ));
    }
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_MULTILEVEL_ANSWER)?;
    let answer = read_multilevel_answer_body(&mut dec)?;
    dec.finish()?;
    Ok(answer)
}

/// Encodes a [`SubtreeLookupQuery<MultiLevelQuery>`] (`PSQ1`).
pub fn encode_subtree_query(
    query: &SubtreeLookupQuery<MultiLevelQuery>,
) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC_SUBTREE_QUERY);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    out.extend_from_slice(&query.table_epoch.to_le_bytes());
    out.extend_from_slice(&query.state_epoch.to_le_bytes());
    write_multilevel_query_body(&mut out, &query.query)?;
    Ok(out)
}

/// Decodes a [`SubtreeLookupQuery<MultiLevelQuery>`] using [`MAX_WIRE_QUERY_BYTES`].
pub fn decode_subtree_query(
    bytes: &[u8],
) -> Result<SubtreeLookupQuery<MultiLevelQuery>, WireError> {
    decode_subtree_query_with_limit(bytes, MAX_WIRE_QUERY_BYTES)
}

/// Decodes a [`SubtreeLookupQuery<MultiLevelQuery>`] enforcing `max_bytes`.
pub fn decode_subtree_query_with_limit(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<SubtreeLookupQuery<MultiLevelQuery>, WireError> {
    if bytes.len() > max_bytes {
        return Err(WireError::BudgetExceeded("subtree query exceeds max_bytes"));
    }
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_SUBTREE_QUERY)?;
    let table_epoch = dec.read_u64()?;
    let state_epoch = dec.read_u64()?;
    let query = read_multilevel_query_body(&mut dec)?;
    dec.finish()?;
    Ok(SubtreeLookupQuery {
        table_epoch,
        state_epoch,
        query,
    })
}

/// Encodes a [`SubtreeLookupAnswer<MultiLevelAnswer>`] (`PSA1`).
pub fn encode_subtree_answer(
    answer: &SubtreeLookupAnswer<MultiLevelAnswer>,
) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC_SUBTREE_ANSWER);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    out.extend_from_slice(&answer.table_epoch.to_le_bytes());
    out.extend_from_slice(&answer.state_epoch.to_le_bytes());
    write_multilevel_answer_body(&mut out, &answer.answer)?;
    Ok(out)
}

/// Decodes a [`SubtreeLookupAnswer<MultiLevelAnswer>`] using [`MAX_WIRE_ANSWER_BYTES`].
pub fn decode_subtree_answer(
    bytes: &[u8],
) -> Result<SubtreeLookupAnswer<MultiLevelAnswer>, WireError> {
    decode_subtree_answer_with_limit(bytes, MAX_WIRE_ANSWER_BYTES)
}

/// Decodes a [`SubtreeLookupAnswer<MultiLevelAnswer>`] enforcing `max_bytes`.
pub fn decode_subtree_answer_with_limit(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<SubtreeLookupAnswer<MultiLevelAnswer>, WireError> {
    if bytes.len() > max_bytes {
        return Err(WireError::BudgetExceeded(
            "subtree answer exceeds max_bytes",
        ));
    }
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_SUBTREE_ANSWER)?;
    let table_epoch = dec.read_u64()?;
    let state_epoch = dec.read_u64()?;
    let answer = read_multilevel_answer_body(&mut dec)?;
    dec.finish()?;
    Ok(SubtreeLookupAnswer {
        table_epoch,
        state_epoch,
        answer,
    })
}

/// Encodes a [`SubtreeEpochUpdate`] as a binary frame (`PSU1`).
pub fn encode_epoch_update(update: &SubtreeEpochUpdate) -> Result<Vec<u8>, WireError> {
    if update.to_state_epoch <= update.from_state_epoch {
        return Err(WireError::InvalidValue(
            "to_state_epoch must be strictly greater than from_state_epoch",
        ));
    }
    let expected_backend_epoch = update
        .from_backend_epoch
        .checked_add(u64::from(!update.bucket_patches.is_empty()))
        .ok_or(WireError::InvalidValue("backend_epoch overflow"))?;
    if update.to_backend_epoch != expected_backend_epoch {
        return Err(WireError::InvalidValue(
            "to_backend_epoch does not match bucket_patches presence",
        ));
    }
    let mut out = Vec::with_capacity(update.wire_bytes());
    out.extend_from_slice(&MAGIC_EPOCH_UPDATE);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    out.extend_from_slice(&update.table_epoch.to_le_bytes());
    out.extend_from_slice(&update.from_state_epoch.to_le_bytes());
    out.extend_from_slice(&update.to_state_epoch.to_le_bytes());
    out.extend_from_slice(&update.from_backend_epoch.to_le_bytes());
    out.extend_from_slice(&update.to_backend_epoch.to_le_bytes());
    out.extend_from_slice(&update.new_root);

    let cap_count: u32 = u32::try_from(update.cap_updates.len())
        .map_err(|_| WireError::BudgetExceeded("cap_updates count exceeds u32"))?;
    out.extend_from_slice(&cap_count.to_le_bytes());
    for &(bucket_idx, root) in &update.cap_updates {
        let b_u32: u32 = u32::try_from(bucket_idx)
            .map_err(|_| WireError::InvalidValue("cap_updates bucket_idx exceeds u32"))?;
        out.extend_from_slice(&b_u32.to_le_bytes());
        out.extend_from_slice(&root);
    }

    let patch_count: u32 = u32::try_from(update.bucket_patches.len())
        .map_err(|_| WireError::BudgetExceeded("bucket_patches count exceeds u32"))?;
    out.extend_from_slice(&patch_count.to_le_bytes());
    for patch in &update.bucket_patches {
        if patch.runs.is_empty() {
            return Err(WireError::InvalidValue(
                "sparse bucket delta must contain at least one run",
            ));
        }
        let b_u32: u32 = u32::try_from(patch.bucket_idx)
            .map_err(|_| WireError::InvalidValue("patch bucket_idx exceeds u32"))?;
        let run_count: u32 = u32::try_from(patch.runs.len())
            .map_err(|_| WireError::BudgetExceeded("patch run count exceeds u32"))?;
        out.extend_from_slice(&b_u32.to_le_bytes());
        out.extend_from_slice(&run_count.to_le_bytes());
        let mut cursor: usize = 0;
        for (off, data) in &patch.runs {
            if data.is_empty() {
                return Err(WireError::InvalidValue(
                    "sparse bucket delta run must be non-empty",
                ));
            }
            let start: usize = *off as usize;
            if start < cursor {
                return Err(WireError::InvalidValue(
                    "sparse bucket delta runs must be sorted and non-overlapping",
                ));
            }
            cursor = start
                .checked_add(data.len())
                .ok_or(WireError::InvalidValue("sparse delta run offset overflow"))?;
            let len_u32: u32 = u32::try_from(data.len())
                .map_err(|_| WireError::BudgetExceeded("sparse delta run length exceeds u32"))?;
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&len_u32.to_le_bytes());
            out.extend_from_slice(data);
        }
    }

    let ov_count: u32 = u32::try_from(update.overflow_ops.len())
        .map_err(|_| WireError::BudgetExceeded("overflow_ops count exceeds u32"))?;
    out.extend_from_slice(&ov_count.to_le_bytes());
    for op in &update.overflow_ops {
        match op {
            OverflowOp::Remove { smt_key } => {
                out.push(0);
                out.extend_from_slice(smt_key);
            }
            OverflowOp::Upsert { smt_key, value } => {
                if value.is_empty() {
                    return Err(WireError::InvalidValue(
                        "overflow upsert value must be non-empty",
                    ));
                }
                let vlen: u32 = u32::try_from(value.len())
                    .map_err(|_| WireError::BudgetExceeded("overflow value exceeds u32"))?;
                out.push(1);
                out.extend_from_slice(smt_key);
                out.extend_from_slice(&vlen.to_le_bytes());
                out.extend_from_slice(value);
            }
        }
    }

    Ok(out)
}

/// Decodes a [`SubtreeEpochUpdate`] using [`MAX_WIRE_UPDATE_BYTES`].
pub fn decode_epoch_update(bytes: &[u8]) -> Result<SubtreeEpochUpdate, WireError> {
    decode_epoch_update_with_limit(bytes, MAX_WIRE_UPDATE_BYTES)
}

/// Decodes a [`SubtreeEpochUpdate`] enforcing `max_bytes`.
pub fn decode_epoch_update_with_limit(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<SubtreeEpochUpdate, WireError> {
    if bytes.len() > max_bytes {
        return Err(WireError::BudgetExceeded("epoch update exceeds max_bytes"));
    }
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_EPOCH_UPDATE)?;
    let table_epoch = dec.read_u64()?;
    let from_state_epoch = dec.read_u64()?;
    let to_state_epoch = dec.read_u64()?;
    let from_backend_epoch = dec.read_u64()?;
    let to_backend_epoch = dec.read_u64()?;
    let new_root = dec.read_array_32()?;

    if to_state_epoch <= from_state_epoch {
        return Err(WireError::InvalidValue(
            "to_state_epoch must be strictly greater than from_state_epoch",
        ));
    }

    let cap_count = dec.read_u32()? as usize;
    let cap_wire_bytes = cap_count
        .checked_mul(36)
        .ok_or(WireError::BudgetExceeded("cap_updates byte count overflow"))?;
    if cap_wire_bytes > dec.remaining() {
        return Err(WireError::UnexpectedEof);
    }
    let mut cap_updates = Vec::with_capacity(cap_count);
    for _ in 0..cap_count {
        let bucket_idx = dec.read_u32()? as usize;
        let root = dec.read_array_32()?;
        cap_updates.push((bucket_idx, root));
    }

    let patch_count = dec.read_u32()? as usize;
    let patch_min_wire = patch_count
        .checked_mul(8)
        .ok_or(WireError::BudgetExceeded("patch count overflow"))?;
    if patch_min_wire > dec.remaining() {
        return Err(WireError::UnexpectedEof);
    }
    let mut bucket_patches = Vec::with_capacity(patch_count);
    let mut total_run_bytes: usize = 0;
    for _ in 0..patch_count {
        let bucket_idx = dec.read_u32()? as usize;
        let run_count = dec.read_u32()? as usize;
        if run_count == 0 {
            return Err(WireError::InvalidValue(
                "sparse bucket delta must contain at least one run",
            ));
        }
        let run_min_wire = run_count
            .checked_mul(9)
            .ok_or(WireError::BudgetExceeded("patch run count overflow"))?;
        if run_min_wire > dec.remaining() {
            return Err(WireError::UnexpectedEof);
        }
        let mut runs = Vec::with_capacity(run_count);
        let mut cursor: usize = 0;
        for _ in 0..run_count {
            let off = dec.read_u32()?;
            let len = dec.read_u32()? as usize;
            if len == 0 {
                return Err(WireError::InvalidValue(
                    "sparse bucket delta run must be non-empty",
                ));
            }
            let start = off as usize;
            if start < cursor {
                return Err(WireError::InvalidValue(
                    "sparse bucket delta runs must be sorted and non-overlapping",
                ));
            }
            cursor = start
                .checked_add(len)
                .ok_or(WireError::InvalidValue("sparse delta run offset overflow"))?;
            total_run_bytes = total_run_bytes
                .checked_add(len)
                .ok_or(WireError::BudgetExceeded("sparse delta run bytes overflow"))?;
            if total_run_bytes > MAX_SUBTREE_UPDATE_EXPANDED_BYTES {
                return Err(WireError::BudgetExceeded(
                    "sparse delta payload exceeds expanded update budget",
                ));
            }
            let data = dec.read_bytes(len)?.to_vec();
            runs.push((off, data));
        }
        bucket_patches.push(SparseBucketDelta { bucket_idx, runs });
    }

    let ov_count = dec.read_u32()? as usize;
    let ov_min_wire = ov_count
        .checked_mul(33)
        .ok_or(WireError::BudgetExceeded("overflow_ops count overflow"))?;
    if ov_min_wire > dec.remaining() {
        return Err(WireError::UnexpectedEof);
    }
    let mut overflow_ops = Vec::with_capacity(ov_count);
    for _ in 0..ov_count {
        let tag = dec.read_u8()?;
        let smt_key = dec.read_array_32()?;
        match tag {
            0 => overflow_ops.push(OverflowOp::Remove { smt_key }),
            1 => {
                let vlen = dec.read_u32()? as usize;
                if vlen == 0 {
                    return Err(WireError::InvalidValue(
                        "overflow upsert value must be non-empty",
                    ));
                }
                let value = dec.read_bytes(vlen)?.to_vec();
                overflow_ops.push(OverflowOp::Upsert { smt_key, value });
            }
            _ => {
                return Err(WireError::InvalidValue("unknown overflow op tag"));
            }
        }
    }

    dec.finish()?;
    let expected_backend_epoch = from_backend_epoch
        .checked_add(u64::from(!bucket_patches.is_empty()))
        .ok_or(WireError::InvalidValue("backend_epoch overflow"))?;
    if to_backend_epoch != expected_backend_epoch {
        return Err(WireError::InvalidValue(
            "to_backend_epoch does not match bucket_patches presence",
        ));
    }
    Ok(SubtreeEpochUpdate {
        table_epoch,
        from_state_epoch,
        to_state_epoch,
        from_backend_epoch,
        to_backend_epoch,
        new_root,
        cap_updates,
        bucket_patches,
        overflow_ops,
    })
}

/// Encodes an ordered contiguous sequence of per-epoch [`SubtreeEpochUpdate`]
/// frames for `GET /pir/v1/tables/{name}/{table_epoch}/deltas/{from}..{to}` (`PSD1`).
pub fn encode_delta_stream(updates: &[SubtreeEpochUpdate]) -> Result<Vec<u8>, WireError> {
    if updates.len() > MAX_WIRE_DELTA_STREAM_FRAMES {
        return Err(WireError::BudgetExceeded(
            "delta stream exceeds MAX_WIRE_DELTA_STREAM_FRAMES",
        ));
    }
    validate_delta_chain(updates)?;
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC_DELTA_STREAM);
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    let count: u32 = u32::try_from(updates.len())
        .map_err(|_| WireError::BudgetExceeded("delta stream count exceeds u32"))?;
    out.extend_from_slice(&count.to_le_bytes());
    for upd in updates {
        let frame = encode_epoch_update(upd)?;
        let flen: u32 = u32::try_from(frame.len())
            .map_err(|_| WireError::BudgetExceeded("delta stream frame exceeds u32"))?;
        out.extend_from_slice(&flen.to_le_bytes());
        out.extend_from_slice(&frame);
    }
    Ok(out)
}

/// Decodes an ordered contiguous sequence of [`SubtreeEpochUpdate`] frames
/// using [`MAX_WIRE_DELTA_STREAM_BYTES`].
pub fn decode_delta_stream(bytes: &[u8]) -> Result<Vec<SubtreeEpochUpdate>, WireError> {
    decode_delta_stream_with_limit(bytes, MAX_WIRE_DELTA_STREAM_BYTES)
}

/// Decodes an ordered contiguous sequence of [`SubtreeEpochUpdate`] frames
/// enforcing `max_bytes`.
pub fn decode_delta_stream_with_limit(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<Vec<SubtreeEpochUpdate>, WireError> {
    if bytes.len() > max_bytes {
        return Err(WireError::BudgetExceeded("delta stream exceeds max_bytes"));
    }
    let mut dec = Decoder::new(bytes);
    dec.expect_header(MAGIC_DELTA_STREAM)?;
    let count = dec.read_u32()? as usize;
    if count > MAX_WIRE_DELTA_STREAM_FRAMES {
        return Err(WireError::BudgetExceeded(
            "delta stream exceeds MAX_WIRE_DELTA_STREAM_FRAMES",
        ));
    }
    let min_wire = count
        .checked_mul(4)
        .ok_or(WireError::BudgetExceeded("delta stream count overflow"))?;
    if min_wire > dec.remaining() {
        return Err(WireError::UnexpectedEof);
    }
    let mut updates = Vec::with_capacity(count);
    for _ in 0..count {
        let flen = dec.read_u32()? as usize;
        let frame = dec.read_bytes(flen)?;
        updates.push(decode_epoch_update_with_limit(frame, max_bytes)?);
    }
    dec.finish()?;
    validate_delta_chain(&updates)?;
    Ok(updates)
}

fn validate_delta_chain(updates: &[SubtreeEpochUpdate]) -> Result<(), WireError> {
    for pair in updates.windows(2) {
        let prev = &pair[0];
        let next = &pair[1];
        if prev.table_epoch != next.table_epoch {
            return Err(WireError::InvalidValue(
                "delta stream mixes different table_epoch values",
            ));
        }
        if prev.to_state_epoch != next.from_state_epoch {
            return Err(WireError::InvalidValue(
                "delta stream state_epoch values are not contiguous",
            ));
        }
        if prev.to_backend_epoch != next.from_backend_epoch {
            return Err(WireError::InvalidValue(
                "delta stream backend_epoch values are not contiguous",
            ));
        }
    }
    Ok(())
}

// --- Shared sub-record encoders / decoders ---

fn write_table_spec(out: &mut Vec<u8>, spec: &SubtreeTableSpec) -> Result<(), WireError> {
    spec.validate()?;
    let b_u32: u32 = u32::try_from(spec.bucket_capacity)
        .map_err(|_| WireError::InvalidValue("bucket_capacity exceeds u32"))?;
    let v_u32: u32 = u32::try_from(spec.value_size)
        .map_err(|_| WireError::InvalidValue("value_size exceeds u32"))?;
    out.push(spec.cut_depth);
    out.push(spec.key_mode.to_byte());
    out.extend_from_slice(&b_u32.to_le_bytes());
    out.extend_from_slice(&v_u32.to_le_bytes());
    out.extend_from_slice(&spec.table_epoch.to_le_bytes());
    Ok(())
}

fn read_table_spec(dec: &mut Decoder<'_>) -> Result<SubtreeTableSpec, WireError> {
    let cut_depth = dec.read_u8()?;
    let key_mode = SlotKeyMode::from_byte(dec.read_u8()?)
        .ok_or(WireError::InvalidValue("invalid slot key mode"))?;
    let bucket_capacity = dec.read_u32()? as usize;
    let value_size = dec.read_u32()? as usize;
    let table_epoch = dec.read_u64()?;
    Ok(SubtreeTableSpec::new(
        cut_depth,
        bucket_capacity,
        value_size,
        key_mode,
        table_epoch,
    )?)
}

fn write_multilevel_params(out: &mut Vec<u8>, params: &MultiLevelParams) -> Result<(), WireError> {
    let _ = MultiLevelParams::custom(
        params.num_entries,
        params.record_size,
        params.levels.clone(),
    )?;
    let n_u64: u64 = u64::try_from(params.num_entries)
        .map_err(|_| WireError::InvalidValue("num_entries exceeds u64"))?;
    let r_u32: u32 = u32::try_from(params.record_size)
        .map_err(|_| WireError::InvalidValue("record_size exceeds u32"))?;
    let l_u8: u8 = u8::try_from(params.levels.len())
        .map_err(|_| WireError::InvalidValue("levels count exceeds u8"))?;
    out.extend_from_slice(&n_u64.to_le_bytes());
    out.extend_from_slice(&r_u32.to_le_bytes());
    out.push(l_u8);
    for lvl in &params.levels {
        let bs = u32::try_from(lvl.block_size)
            .map_err(|_| WireError::InvalidValue("level block_size exceeds u32"))?;
        let nb = u32::try_from(lvl.num_blocks)
            .map_err(|_| WireError::InvalidValue("level num_blocks exceeds u32"))?;
        let np = u32::try_from(lvl.num_primary)
            .map_err(|_| WireError::InvalidValue("level num_primary exceeds u32"))?;
        let nq = u32::try_from(lvl.num_backup)
            .map_err(|_| WireError::InvalidValue("level num_backup exceeds u32"))?;
        let backend_tag: u8 = match lvl.backend {
            LevelBackend::Iprf => 0,
            LevelBackend::FlatAes => 1,
        };
        out.extend_from_slice(&bs.to_le_bytes());
        out.extend_from_slice(&nb.to_le_bytes());
        out.extend_from_slice(&np.to_le_bytes());
        out.extend_from_slice(&nq.to_le_bytes());
        out.push(backend_tag);
    }
    Ok(())
}

fn read_multilevel_params(dec: &mut Decoder<'_>) -> Result<MultiLevelParams, WireError> {
    let num_entries: usize = usize::try_from(dec.read_u64()?)
        .map_err(|_| WireError::BudgetExceeded("num_entries exceeds usize"))?;
    let record_size: usize = dec.read_u32()? as usize;
    let level_count: usize = dec.read_u8()? as usize;
    if level_count == 0 || level_count > MAX_LEVELS {
        return Err(WireError::InvalidValue(
            "multilevel params level_count out of bounds",
        ));
    }
    let mut levels = Vec::with_capacity(level_count);
    for _ in 0..level_count {
        let block_size = dec.read_u32()? as usize;
        let num_blocks = dec.read_u32()? as usize;
        let num_primary = dec.read_u32()? as usize;
        let num_backup = dec.read_u32()? as usize;
        let backend = match dec.read_u8()? {
            0 => LevelBackend::Iprf,
            1 => LevelBackend::FlatAes,
            _ => return Err(WireError::InvalidValue("invalid level backend tag")),
        };
        levels.push(LevelSpec {
            block_size,
            num_blocks,
            num_primary,
            num_backup,
            backend,
        });
    }
    Ok(MultiLevelParams::custom(num_entries, record_size, levels)?)
}

fn write_multilevel_query_body(out: &mut Vec<u8>, q: &MultiLevelQuery) -> Result<(), WireError> {
    if q.level >= MAX_LEVELS {
        return Err(WireError::InvalidValue("query level exceeds MAX_LEVELS"));
    }
    if q.colors.len() != q.offsets.len() || q.colors.is_empty() {
        return Err(WireError::InvalidValue(
            "query colors and offsets must have identical non-zero length",
        ));
    }
    let level_u16: u16 =
        u16::try_from(q.level).map_err(|_| WireError::InvalidValue("query level exceeds u16"))?;
    let num_blocks: u32 = u32::try_from(q.colors.len())
        .map_err(|_| WireError::BudgetExceeded("query num_blocks exceeds u32"))?;
    out.extend_from_slice(&level_u16.to_le_bytes());
    out.extend_from_slice(&num_blocks.to_le_bytes());

    // Bit-pack colors LSB-first (1 bit per chunk, unused trailing bits = 0).
    let packed_len: usize = q.colors.len().div_ceil(8);
    let start_packed: usize = out.len();
    out.resize(start_packed + packed_len, 0u8);
    for (i, &c) in q.colors.iter().enumerate() {
        if c > 1 {
            return Err(WireError::InvalidValue("query color bit must be 0 or 1"));
        }
        if c == 1 {
            out[start_packed + (i >> 3)] |= 1u8 << (i & 7);
        }
    }
    for &off in &q.offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    Ok(())
}

fn read_multilevel_query_body(dec: &mut Decoder<'_>) -> Result<MultiLevelQuery, WireError> {
    let level = dec.read_u16()? as usize;
    if level >= MAX_LEVELS {
        return Err(WireError::InvalidValue("query level exceeds MAX_LEVELS"));
    }
    let num_blocks = dec.read_u32()? as usize;
    if num_blocks == 0 {
        return Err(WireError::InvalidValue("query num_blocks must be > 0"));
    }
    let packed_len = num_blocks.div_ceil(8);
    let offsets_bytes = num_blocks
        .checked_mul(4)
        .ok_or(WireError::BudgetExceeded("query offsets byte overflow"))?;
    let body_bytes = packed_len
        .checked_add(offsets_bytes)
        .ok_or(WireError::BudgetExceeded("query body byte overflow"))?;
    if body_bytes > dec.remaining() {
        return Err(WireError::UnexpectedEof);
    }
    let packed = dec.read_bytes(packed_len)?;
    let rem_bits = num_blocks & 7;
    if rem_bits != 0 {
        let unused_mask: u8 = !((1u8 << rem_bits) - 1);
        if packed[packed_len - 1] & unused_mask != 0 {
            return Err(WireError::InvalidValue(
                "non-zero padding bits in packed query colors",
            ));
        }
    }
    let mut colors = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        colors.push((packed[i >> 3] >> (i & 7)) & 1);
    }
    let mut offsets = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        offsets.push(dec.read_u32()?);
    }
    Ok(MultiLevelQuery {
        level,
        colors,
        offsets,
    })
}

fn write_multilevel_answer_body(out: &mut Vec<u8>, a: &MultiLevelAnswer) -> Result<(), WireError> {
    if a.parity_0.is_empty() || a.parity_0.len() != a.parity_1.len() {
        return Err(WireError::InvalidValue(
            "answer parity_0 and parity_1 must have identical non-zero length",
        ));
    }
    let rec_len: u32 = u32::try_from(a.parity_0.len())
        .map_err(|_| WireError::BudgetExceeded("answer record_size exceeds u32"))?;
    out.extend_from_slice(&a.snapshot_epoch.to_le_bytes());
    out.extend_from_slice(&rec_len.to_le_bytes());
    out.extend_from_slice(&a.parity_0);
    out.extend_from_slice(&a.parity_1);
    Ok(())
}

fn read_multilevel_answer_body(dec: &mut Decoder<'_>) -> Result<MultiLevelAnswer, WireError> {
    let snapshot_epoch = dec.read_u64()?;
    let rec_len = dec.read_u32()? as usize;
    if rec_len == 0 {
        return Err(WireError::InvalidValue("answer record_size must be > 0"));
    }
    let needed = rec_len
        .checked_mul(2)
        .ok_or(WireError::BudgetExceeded("answer parities byte overflow"))?;
    if needed > dec.remaining() {
        return Err(WireError::UnexpectedEof);
    }
    let parity_0 = dec.read_bytes(rec_len)?.to_vec();
    let parity_1 = dec.read_bytes(rec_len)?.to_vec();
    Ok(MultiLevelAnswer {
        snapshot_epoch,
        parity_0,
        parity_1,
    })
}

fn write_str_u16(out: &mut Vec<u8>, s: &str) -> Result<(), WireError> {
    let len: u16 =
        u16::try_from(s.len()).map_err(|_| WireError::BudgetExceeded("wire string exceeds u16"))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn read_str_u16(dec: &mut Decoder<'_>, max_len: usize) -> Result<String, WireError> {
    let len = dec.read_u16()? as usize;
    if len > max_len {
        return Err(WireError::BudgetExceeded("wire string exceeds max_len"));
    }
    let raw = dec.read_bytes(len)?;
    std::str::from_utf8(raw)
        .map(str::to_owned)
        .map_err(|_| WireError::InvalidValue("wire string is not valid UTF-8"))
}

fn read_exact_wire<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<(), WireError> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Err(WireError::UnexpectedEof),
        Err(e) => Err(WireError::Io(e.to_string())),
    }
}

struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn expect_header(&mut self, expected: [u8; 4]) -> Result<(), WireError> {
        let got: [u8; 4] = self.read_bytes(4)?.try_into().expect("4 bytes");
        if got != expected {
            return Err(WireError::InvalidMagic { expected, got });
        }
        let version = self.read_u16()?;
        if version != WIRE_VERSION {
            return Err(WireError::UnsupportedVersion(version));
        }
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(WireError::BudgetExceeded("decoder position overflow"))?;
        if end > self.buf.len() {
            return Err(WireError::UnexpectedEof);
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, WireError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, WireError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, WireError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, WireError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_array_32(&mut self) -> Result<[u8; 32], WireError> {
        let b = self.read_bytes(32)?;
        Ok(b.try_into().expect("32 bytes"))
    }

    fn finish(self) -> Result<(), WireError> {
        if self.pos != self.buf.len() {
            return Err(WireError::TrailingBytes);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multilevel::BackendVariant;
    use crate::subtree::{
        Blake3CompactSmt, SmtHasher, SubtreeMutation, SubtreeTable, VerifiedSubtreeHintBuilder,
    };

    fn sample_spec_and_params() -> (SubtreeTableSpec, MultiLevelParams) {
        let spec = SubtreeTableSpec::new(8, 4, 24, SlotKeyMode::StoredKey, 3).unwrap();
        let params = MultiLevelParams::two_level(
            spec.num_buckets(),
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();
        (spec, params)
    }

    #[test]
    fn query_and_answer_roundtrip_and_reject_corruption() {
        let ml_q = MultiLevelQuery {
            level: 0,
            colors: vec![1, 0, 1, 1, 0, 0, 1, 0, 1], // 9 bits -> 2 packed bytes, 7 unused bits
            offsets: vec![3, 1, 4, 1, 5, 9, 2, 6, 5],
        };
        let encoded_ml = encode_multilevel_query(&ml_q).unwrap();
        let decoded_ml = decode_multilevel_query(&encoded_ml).unwrap();
        assert_eq!(decoded_ml.level, ml_q.level);
        assert_eq!(decoded_ml.colors, ml_q.colors);
        assert_eq!(decoded_ml.offsets, ml_q.offsets);

        // Non-zero unused high bit in packed colors byte must be rejected.
        let mut bad_pad = encoded_ml.clone();
        bad_pad[13] |= 0x80;
        assert_eq!(
            decode_multilevel_query(&bad_pad).unwrap_err(),
            WireError::InvalidValue("non-zero padding bits in packed query colors")
        );

        let sq = SubtreeLookupQuery {
            table_epoch: 7,
            state_epoch: 42,
            query: ml_q,
        };
        let sq_bytes = encode_subtree_query(&sq).unwrap();
        let sq_dec = decode_subtree_query(&sq_bytes).unwrap();
        assert_eq!(sq_dec.table_epoch, 7);
        assert_eq!(sq_dec.state_epoch, 42);
        assert_eq!(sq_dec.query.offsets, sq.query.offsets);

        // Truncation at every prefix fails cleanly.
        for cut in 0..sq_bytes.len() {
            assert!(decode_subtree_query(&sq_bytes[..cut]).is_err());
        }
        // Trailing byte fails cleanly.
        let mut trailing = sq_bytes.clone();
        trailing.push(0);
        assert_eq!(
            decode_subtree_query(&trailing).unwrap_err(),
            WireError::TrailingBytes
        );

        let sa = SubtreeLookupAnswer {
            table_epoch: 7,
            state_epoch: 42,
            answer: MultiLevelAnswer {
                snapshot_epoch: 11,
                parity_0: vec![0xAA; 64],
                parity_1: vec![0x55; 64],
            },
        };
        let sa_bytes = encode_subtree_answer(&sa).unwrap();
        let sa_dec = decode_subtree_answer(&sa_bytes).unwrap();
        assert_eq!(sa_dec.table_epoch, 7);
        assert_eq!(sa_dec.state_epoch, 42);
        assert_eq!(sa_dec.answer.snapshot_epoch, 11);
        assert_eq!(sa_dec.answer.parity_0, vec![0xAA; 64]);
        assert_eq!(sa_dec.answer.parity_1, vec![0x55; 64]);

        // Wrong magic rejected.
        assert!(matches!(
            decode_subtree_answer(&sq_bytes),
            Err(WireError::InvalidMagic { .. })
        ));
        // Budget exceeded rejected before allocation.
        assert!(matches!(
            decode_subtree_answer_with_limit(&sa_bytes, 16),
            Err(WireError::BudgetExceeded(_))
        ));
    }

    #[test]
    fn snapshot_header_streaming_read_feeds_verified_hint_builder() {
        let hasher = Blake3CompactSmt::new();
        let (spec, params) = sample_spec_and_params();
        let mut entries = Vec::new();
        // Force 1 overflow key in bucket 0 (`bucket_capacity = 4`, insert 5 keys in bucket 0).
        for i in 0u8..5 {
            let mut k = [0u8; 32];
            k[31] = i + 1;
            entries.push((k, vec![0x20 + i; 24]));
        }
        let (table, stats) = SubtreeTable::build(spec.clone(), hasher.clone(), entries).unwrap();
        assert_eq!(stats.overflow_entries, 1);

        let header = SubtreeSnapshotHeader {
            spec: spec.clone(),
            params: params.clone(),
            hasher_id: hasher.hasher_id(),
            state_epoch: table.state_epoch(),
            backend_epoch: table.backend_epoch(),
            snapshot_digest: table.snapshot_digest(),
            overflow: table.overflow().clone(),
        };
        let mut stream = header.encode().unwrap();
        stream.extend_from_slice(table.database());

        // Stream header first, then stream remaining database.bin directly into VerifiedSubtreeHintBuilder.
        let mut cursor: &[u8] = &stream;
        let decoded =
            SubtreeSnapshotHeader::read_from(&mut cursor, MAX_WIRE_SNAPSHOT_HEADER_BYTES).unwrap();
        assert_eq!(decoded, header);
        assert_eq!(cursor.len(), spec.database_bytes());

        let mut builder = VerifiedSubtreeHintBuilder::new(
            decoded.spec,
            decoded.params,
            &[0x33u8; 32],
            1,
            hasher,
            table.root(),
            Some(decoded.snapshot_digest),
            decoded.state_epoch,
            decoded.backend_epoch,
            decoded.overflow,
        )
        .unwrap();
        builder.push_bytes(cursor).unwrap();
        let client = builder.finish().unwrap();
        assert_eq!(client.root(), table.root());
    }

    #[test]
    fn epoch_update_delta_stream_and_manifest_roundtrip_and_validate() {
        let hasher = Blake3CompactSmt::new();
        let (spec, params) = sample_spec_and_params();
        let mut k0 = [0u8; 32];
        k0[31] = 1;
        let mut k1 = [0u8; 32];
        k1[0] = 0x10;
        k1[31] = 2;
        let (mut table, _) = SubtreeTable::build(
            spec.clone(),
            hasher.clone(),
            vec![(k0, vec![0x11; 24]), (k1, vec![0x22; 24])],
        )
        .unwrap();

        let u1 = table
            .apply_batch(&[SubtreeMutation::Upsert {
                smt_key: k0,
                value: vec![0x33; 24],
            }])
            .unwrap();
        let u2 = table
            .apply_batch(&[SubtreeMutation::Delete { smt_key: k1 }])
            .unwrap();

        let u1_bytes = encode_epoch_update(&u1).unwrap();
        assert_eq!(decode_epoch_update(&u1_bytes).unwrap(), u1);
        for cut in 0..u1_bytes.len() {
            assert!(decode_epoch_update(&u1_bytes[..cut]).is_err());
        }

        let stream_bytes = encode_delta_stream(&[u1.clone(), u2.clone()]).unwrap();
        let decoded_stream = decode_delta_stream(&stream_bytes).unwrap();
        assert_eq!(decoded_stream, vec![u1.clone(), u2.clone()]);

        // Non-contiguous chain must be rejected on encode.
        assert!(matches!(
            encode_delta_stream(&[u2, u1]),
            Err(WireError::InvalidValue(_))
        ));

        let manifest = RpcManifest {
            ohttp_keys_path: "/pir/v1/ohttp-keys".to_owned(),
            ohttp_gateway_path: "/pir/v1/ohttp".to_owned(),
            tables: vec![TableManifestEntry {
                name: "accounts".to_owned(),
                spec,
                params,
                hasher_id: hasher.hasher_id(),
                state_epoch: table.state_epoch(),
                backend_epoch: table.backend_epoch(),
                oldest_delta_from_epoch: 0,
                snapshot_digest: table.snapshot_digest(),
            }],
        };
        let m_bytes = manifest.encode().unwrap();
        assert_eq!(RpcManifest::decode(&m_bytes).unwrap(), manifest);

        // Invalid table name rejected.
        let mut bad_manifest = manifest.clone();
        bad_manifest.tables[0].name = "../etc".to_owned();
        assert!(matches!(
            bad_manifest.encode(),
            Err(WireError::InvalidValue(_))
        ));

        // Duplicate table name rejected.
        let mut dup_manifest = manifest.clone();
        dup_manifest.tables.push(dup_manifest.tables[0].clone());
        assert_eq!(
            dup_manifest.encode().unwrap_err(),
            WireError::InvalidValue("duplicate table name in manifest")
        );

        // oldest_delta_from_epoch > state_epoch rejected.
        let mut bad_oldest = manifest.clone();
        bad_oldest.tables[0].oldest_delta_from_epoch = bad_oldest.tables[0].state_epoch + 1;
        assert_eq!(
            bad_oldest.encode().unwrap_err(),
            WireError::InvalidValue("manifest oldest_delta_from_epoch exceeds state_epoch")
        );

        // Mismatched or scheme-relative OHTTP paths rejected.
        let mut half_ohttp = manifest.clone();
        half_ohttp.ohttp_gateway_path.clear();
        assert!(matches!(
            half_ohttp.encode(),
            Err(WireError::InvalidValue(_))
        ));

        let mut scheme_rel = manifest.clone();
        scheme_rel.ohttp_gateway_path = "//evil.example/ohttp".to_owned();
        assert!(matches!(
            scheme_rel.encode(),
            Err(WireError::InvalidValue(_))
        ));

        // Empty OHTTP paths (OHTTP disabled) are valid.
        let mut no_ohttp = manifest;
        no_ohttp.ohttp_keys_path.clear();
        no_ohttp.ohttp_gateway_path.clear();
        let encoded_no_ohttp = no_ohttp.encode().unwrap();
        assert_eq!(RpcManifest::decode(&encoded_no_ohttp).unwrap(), no_ohttp);
    }

    #[test]
    fn standalone_spec_params_and_adversarial_corruption_cases() {
        let (spec, params) = sample_spec_and_params();

        let spec_bytes = encode_table_spec(&spec).unwrap();
        assert_eq!(decode_table_spec(&spec_bytes).unwrap(), spec);
        let mut bad_ver = spec_bytes.clone();
        bad_ver[4] = 99;
        assert_eq!(
            decode_table_spec(&bad_ver).unwrap_err(),
            WireError::UnsupportedVersion(99)
        );

        let params_bytes = encode_multilevel_params(&params).unwrap();
        assert_eq!(decode_multilevel_params(&params_bytes).unwrap(), params);
        assert!(matches!(
            decode_multilevel_params(&spec_bytes),
            Err(WireError::InvalidMagic { .. })
        ));

        // Snapshot header rejects mismatched params/spec and non-canonical overflow key order.
        let bad_params = MultiLevelParams::two_level(
            spec.num_buckets() * 2,
            spec.record_size(),
            4,
            32,
            BackendVariant::FlatB,
        )
        .unwrap();
        let bad_header = SubtreeSnapshotHeader {
            spec: spec.clone(),
            params: bad_params,
            hasher_id: [0x42; 32],
            state_epoch: 1,
            backend_epoch: 1,
            snapshot_digest: [0x11; 32],
            overflow: BTreeMap::new(),
        };
        assert_eq!(
            bad_header.encode().unwrap_err(),
            WireError::InvalidValue("MultiLevelParams geometry does not match SubtreeTableSpec")
        );

        // Construct a snapshot header with 2 overflow entries and swap them in raw wire bytes
        // to verify canonical strictly-sorted overflow key enforcement.
        let mut ov = BTreeMap::new();
        ov.insert([0x01; 32], vec![0xAA; 24]);
        ov.insert([0x02; 32], vec![0xBB; 24]);
        let good_header = SubtreeSnapshotHeader {
            spec: spec.clone(),
            params: params.clone(),
            hasher_id: [0x42; 32],
            state_epoch: 1,
            backend_epoch: 1,
            snapshot_digest: [0x11; 32],
            overflow: ov,
        };
        let mut wire_header = good_header.encode().unwrap();
        let entry_len = 32 + 24;
        let tail_start = wire_header.len() - 2 * entry_len;
        let first = wire_header[tail_start..tail_start + entry_len].to_vec();
        let second = wire_header[tail_start + entry_len..].to_vec();
        wire_header[tail_start..tail_start + entry_len].copy_from_slice(&second);
        wire_header[tail_start + entry_len..].copy_from_slice(&first);
        assert_eq!(
            SubtreeSnapshotHeader::decode(&wire_header).unwrap_err(),
            WireError::InvalidValue("snapshot header overflow keys must be strictly sorted")
        );

        // Oversized snapshot header payload_len rejected before allocation.
        let mut huge_hdr = vec![0u8; 10];
        huge_hdr[0..4].copy_from_slice(&MAGIC_SNAPSHOT_HEADER);
        huge_hdr[4..6].copy_from_slice(&WIRE_VERSION.to_le_bytes());
        huge_hdr[6..10].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            SubtreeSnapshotHeader::decode(&huge_hdr),
            Err(WireError::BudgetExceeded(_))
        ));

        // Oversized snapshot header rejected on encode before allocation.
        assert_eq!(
            good_header.encode_with_limit(64).unwrap_err(),
            WireError::BudgetExceeded("snapshot header exceeds max_bytes")
        );

        // Epoch update rejects empty runs (both encode and decode), overlapping runs,
        // and inconsistent backend_epoch.
        let empty_runs = SubtreeEpochUpdate {
            table_epoch: 1,
            from_state_epoch: 1,
            to_state_epoch: 2,
            from_backend_epoch: 1,
            to_backend_epoch: 2,
            new_root: [0; 32],
            cap_updates: vec![],
            bucket_patches: vec![SparseBucketDelta {
                bucket_idx: 0,
                runs: vec![],
            }],
            overflow_ops: vec![],
        };
        assert_eq!(
            encode_epoch_update(&empty_runs).unwrap_err(),
            WireError::InvalidValue("sparse bucket delta must contain at least one run")
        );
        let mut raw_empty_runs = Vec::new();
        raw_empty_runs.extend_from_slice(&MAGIC_EPOCH_UPDATE);
        raw_empty_runs.extend_from_slice(&WIRE_VERSION.to_le_bytes());
        raw_empty_runs.extend_from_slice(&1u64.to_le_bytes());
        raw_empty_runs.extend_from_slice(&1u64.to_le_bytes());
        raw_empty_runs.extend_from_slice(&2u64.to_le_bytes());
        raw_empty_runs.extend_from_slice(&1u64.to_le_bytes());
        raw_empty_runs.extend_from_slice(&2u64.to_le_bytes());
        raw_empty_runs.extend_from_slice(&[0u8; 32]);
        raw_empty_runs.extend_from_slice(&0u32.to_le_bytes()); // cap_count
        raw_empty_runs.extend_from_slice(&1u32.to_le_bytes()); // patch_count
        raw_empty_runs.extend_from_slice(&0u32.to_le_bytes()); // bucket_idx
        raw_empty_runs.extend_from_slice(&0u32.to_le_bytes()); // run_count = 0
        raw_empty_runs.extend_from_slice(&0u32.to_le_bytes()); // ov_count
        assert_eq!(
            decode_epoch_update(&raw_empty_runs).unwrap_err(),
            WireError::InvalidValue("sparse bucket delta must contain at least one run")
        );

        let overlapping = SubtreeEpochUpdate {
            table_epoch: 1,
            from_state_epoch: 1,
            to_state_epoch: 2,
            from_backend_epoch: 1,
            to_backend_epoch: 2,
            new_root: [0; 32],
            cap_updates: vec![],
            bucket_patches: vec![SparseBucketDelta {
                bucket_idx: 0,
                runs: vec![(4, vec![1, 2, 3, 4]), (6, vec![5, 6])],
            }],
            overflow_ops: vec![],
        };
        assert_eq!(
            encode_epoch_update(&overlapping).unwrap_err(),
            WireError::InvalidValue("sparse bucket delta runs must be sorted and non-overlapping")
        );

        let bad_backend_step = SubtreeEpochUpdate {
            table_epoch: 1,
            from_state_epoch: 1,
            to_state_epoch: 2,
            from_backend_epoch: 1,
            to_backend_epoch: 2, // wrong: bucket_patches is empty
            new_root: [0; 32],
            cap_updates: vec![],
            bucket_patches: vec![],
            overflow_ops: vec![],
        };
        assert_eq!(
            encode_epoch_update(&bad_backend_step).unwrap_err(),
            WireError::InvalidValue("to_backend_epoch does not match bucket_patches presence")
        );

        // Oversized cap_count in raw PSU1 frame rejected before allocation.
        let mut fake_upd = Vec::new();
        fake_upd.extend_from_slice(&MAGIC_EPOCH_UPDATE);
        fake_upd.extend_from_slice(&WIRE_VERSION.to_le_bytes());
        fake_upd.extend_from_slice(&1u64.to_le_bytes()); // table_epoch
        fake_upd.extend_from_slice(&1u64.to_le_bytes()); // from_state_epoch
        fake_upd.extend_from_slice(&2u64.to_le_bytes()); // to_state_epoch
        fake_upd.extend_from_slice(&1u64.to_le_bytes()); // from_backend_epoch
        fake_upd.extend_from_slice(&1u64.to_le_bytes()); // to_backend_epoch
        fake_upd.extend_from_slice(&[0u8; 32]); // new_root
        fake_upd.extend_from_slice(&u32::MAX.to_le_bytes()); // cap_count
        assert!(matches!(
            decode_epoch_update(&fake_upd),
            Err(WireError::UnexpectedEof | WireError::BudgetExceeded(_))
        ));

        // Empty delta stream roundtrips cleanly (from == to).
        let empty_stream = encode_delta_stream(&[]).unwrap();
        assert!(decode_delta_stream(&empty_stream).unwrap().is_empty());
    }
}
