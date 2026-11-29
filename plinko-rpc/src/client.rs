//! Async HTTP and RFC 9458 OHTTP client for `plinko-rpc`.
//!
//! Security and selective-failure invariants enforced by this module:
//! - Callers must supply `(trusted_state_epoch, trusted_root)` out-of-band via
//!   [`TrustedStateAnchor`] (never derived from `/pir/v1/manifest` or
//!   `SubtreeEpochUpdate.new_root`).
//! - Mirror metadata `(backend_epoch, snapshot_digest)` is authenticated
//!   independently via [`TrustedMirrorAnchor`].
//! - Online queries sent through [`QueryTransport::Ohttp`] use minimal RFC 9292
//!   BHTTP requests containing only `content-type: application/octet-stream`
//!   (no `User-Agent`, cookies, auth tokens, or request IDs).
//! - A verification failure that poisons [`SubtreeClient`]
//!   (`SubtreeRootMismatch` or `MalformedBucket`) immediately returns
//!   [`ClientError::PoisonedVerification`]. The client never auto-retries and
//!   never auto-re-runs `HintInit` (`docs/integrity.md`).

use crate::ohttp::{
    decapsulate_query_response, encapsulate_query_request, has_media_type, OhttpError,
    MEDIA_TYPE_OHTTP_KEYS, MEDIA_TYPE_OHTTP_REQ, MEDIA_TYPE_OHTTP_RES,
};
use crate::server::{
    HEADER_CURRENT_STATE_EPOCH, HEADER_CURRENT_TABLE_EPOCH, HEADER_OLDEST_DELTA_EPOCH,
};
use plinko::multilevel::{
    LevelBackend, MultiLevelAnswer, MultiLevelClient, MultiLevelError, MultiLevelParams,
    DEFAULT_STREAM_CHUNK_BYTES,
};
use plinko::subtree::wire::{
    decode_delta_stream_with_limit, decode_subtree_answer_with_limit, encode_subtree_query,
    validate_table_name, RpcManifest, SubtreeSnapshotHeader, WireError, MAX_WIRE_ANSWER_BYTES,
    MAX_WIRE_DELTA_STREAM_BYTES, MAX_WIRE_MANIFEST_BYTES, MAX_WIRE_SNAPSHOT_HEADER_BYTES,
};
use plinko::subtree::{
    PendingSubtreeLookup, SmtHasher, SubtreeClient, SubtreeClientError, SubtreeEpochUpdate,
    SubtreeError, SubtreeLookupAnswer, SubtreeLookupPlan, VerifiedSubtreeHintBuilder,
};
use rand::Rng;
use reqwest::header::{ACCEPT, CONTENT_TYPE};
use reqwest::StatusCode;
use std::error::Error;
use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;

/// Maximum RFC 9458 `application/ohttp-keys` response size (`64 KiB`).
pub const MAX_OHTTP_KEYS_BYTES: usize = 64 * 1024;
/// Maximum encapsulated `message/ohttp-res` response size (`MAX_WIRE_ANSWER_BYTES + 64 KiB`).
pub const MAX_OHTTP_RESPONSE_BYTES: usize = MAX_WIRE_ANSWER_BYTES + 64 * 1024;
/// Default TCP/TLS connect timeout applied to internally constructed HTTP clients.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Default per-read socket timeout applied to internally constructed HTTP clients.
///
/// Applied per read rather than as a total-body cap so large streaming snapshots
/// continue transferring while stalled origins or relays fail promptly.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Default upper bound (`512 MiB`) on hint-buffer and bucket-root memory allocated
/// during [`PlinkoRpcClient::bootstrap_table`] before verifying the database stream.
pub const DEFAULT_MAX_HINT_INIT_BYTES: usize = 512 * 1024 * 1024;

/// Externally authenticated consensus anchor supplied out-of-band by the caller
/// (for example from a signed block header or light client).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrustedStateAnchor {
    /// Authenticated logical state epoch (for example block number).
    pub state_epoch: u64,
    /// Authenticated 256-bit SMT root at `state_epoch`.
    pub root: [u8; 32],
}

/// Mirror-level authentication for a PIR snapshot, checked independently of the
/// consensus root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrustedMirrorAnchor {
    /// Expected PIR backend snapshot epoch (`MultiLevelClient::epoch()`).
    pub backend_epoch: u64,
    /// Optional out-of-band expected BLAKE3 digest of `database.bin`.
    ///
    /// When `Some`, both the snapshot header and the streamed `database.bin`
    /// bytes must match this digest, preventing bucket-slot permutation attacks.
    pub snapshot_digest: Option<[u8; 32]>,
}

/// Source of the RFC 9458 `application/ohttp-keys` key configuration list.
///
/// Both variants bind the client to an out-of-band key commitment so a
/// malicious gateway cannot serve per-IP distinct key configurations and
/// correlate relayed queries back to client IP addresses (RFC 9458 Section 6.5.2
/// key-consistency / key-targeting threat).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OhttpKeySource {
    /// Pinned `application/ohttp-keys` bytes distributed out-of-band.
    Pinned(Vec<u8>),
    /// Fetch `application/ohttp-keys` from `origin_url + path` (for example
    /// `"/pir/v1/ohttp-keys"`), verify its BLAKE3 digest against
    /// `expected_blake3` supplied out-of-band, and cache the verified bytes.
    ///
    /// Fails closed with [`OhttpError::KeyDigestMismatch`] on mismatch before
    /// any query is encapsulated or transmitted.
    FetchFromPath {
        /// Origin-relative HTTP path (must start with a single `'/'`).
        path: String,
        /// Out-of-band expected `blake3::hash(encoded_key_configs)` digest.
        expected_blake3: [u8; 32],
    },
}

/// Transport mode used for online `POST /pir/v1/tables/{name}/query` requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryTransport {
    /// Send `PSQ1` directly to `{origin_url}/pir/v1/tables/{name}/query`.
    Direct,
    /// Encapsulate `POST /pir/v1/tables/{name}/query` using RFC 9458 OHTTP +
    /// RFC 9292 BHTTP and POST `message/ohttp-req` to `relay_url`.
    Ohttp {
        /// Full URL of the OHTTP relay (or gateway URL in direct-gateway tests).
        relay_url: String,
        /// Source of RFC 9458 key configurations.
        key_source: OhttpKeySource,
    },
}

/// Configuration for [`PlinkoRpcClient`].
#[derive(Clone)]
pub struct ClientConfig {
    /// Base URL of the `plinko-rpc` origin/CDN serving manifest, snapshots, and deltas.
    pub origin_url: String,
    /// Transport mode for online PIR queries (`Direct` or `Ohttp`).
    pub query_transport: QueryTransport,
    /// Optional pre-configured [`reqwest::Client`] used only for origin/CDN
    /// `GET` downloads (manifest, OHTTP keys, snapshots, deltas).
    ///
    /// Online queries (`POST /query` and OHTTP relay `POST`) always use an
    /// internally constructed, credential-free, no-redirect client so neither
    /// HTTP redirects nor default origin `Authorization` headers can resend a
    /// query or leak credentials to a relay.
    pub http_client: Option<reqwest::Client>,
    /// Optional TCP/TLS connect timeout for internally constructed HTTP clients.
    /// Defaults to [`DEFAULT_CONNECT_TIMEOUT`].
    pub connect_timeout: Option<Duration>,
    /// Optional per-read socket timeout for internally constructed HTTP clients.
    /// Defaults to [`DEFAULT_READ_TIMEOUT`].
    pub read_timeout: Option<Duration>,
    /// Upper bound in bytes on hint-driven memory allocations permitted during
    /// [`PlinkoRpcClient::bootstrap_table`] before the database stream is
    /// verified. Defaults to [`DEFAULT_MAX_HINT_INIT_BYTES`].
    pub max_hint_init_bytes: usize,
    /// Test-only opt-in permitting plaintext `http://` loopback OHTTP relay URLs
    /// (`localhost`, `127.0.0.0/8`, `[::1]`). Defaults to `false`, requiring
    /// `https://` per RFC 9458.
    pub allow_insecure_http_relay_for_tests: bool,
}

impl ClientConfig {
    /// Builds a [`ClientConfig`] using direct HTTP queries to `origin_url`.
    pub fn direct(origin_url: impl Into<String>) -> Self {
        Self {
            origin_url: origin_url.into(),
            query_transport: QueryTransport::Direct,
            http_client: None,
            connect_timeout: Some(DEFAULT_CONNECT_TIMEOUT),
            read_timeout: Some(DEFAULT_READ_TIMEOUT),
            max_hint_init_bytes: DEFAULT_MAX_HINT_INIT_BYTES,
            allow_insecure_http_relay_for_tests: false,
        }
    }

    /// Builds a [`ClientConfig`] encapsulating online PIR queries via RFC 9458
    /// OHTTP through `relay_url` using pinned `application/ohttp-keys` bytes.
    ///
    /// `relay_url` must use `https://` unless
    /// [`Self::with_insecure_http_relay_for_tests`] is enabled for loopback tests.
    pub fn with_pinned_ohttp(
        origin_url: impl Into<String>,
        relay_url: impl Into<String>,
        pinned_key_configs: Vec<u8>,
    ) -> Self {
        Self {
            origin_url: origin_url.into(),
            query_transport: QueryTransport::Ohttp {
                relay_url: relay_url.into(),
                key_source: OhttpKeySource::Pinned(pinned_key_configs),
            },
            http_client: None,
            connect_timeout: Some(DEFAULT_CONNECT_TIMEOUT),
            read_timeout: Some(DEFAULT_READ_TIMEOUT),
            max_hint_init_bytes: DEFAULT_MAX_HINT_INIT_BYTES,
            allow_insecure_http_relay_for_tests: false,
        }
    }

    /// Supplies a custom [`reqwest::Client`] for origin/CDN `GET` downloads.
    pub fn with_http_client(mut self, client: reqwest::Client) -> Self {
        self.http_client = Some(client);
        self
    }

    /// Overrides the connect timeout for internally constructed HTTP clients.
    pub fn with_connect_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Overrides the per-read socket timeout for internally constructed HTTP clients.
    pub fn with_read_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.read_timeout = timeout;
        self
    }

    /// Overrides the hint-init memory allocation budget enforced before
    /// constructing [`VerifiedSubtreeHintBuilder`].
    pub fn with_max_hint_init_bytes(mut self, max_bytes: usize) -> Self {
        self.max_hint_init_bytes = max_bytes;
        self
    }

    /// Enables or disables plaintext `http://` loopback OHTTP relay URLs for tests.
    pub fn with_insecure_http_relay_for_tests(mut self, allow: bool) -> Self {
        self.allow_insecure_http_relay_for_tests = allow;
        self
    }
}

/// Errors returned by [`PlinkoRpcClient`].
#[derive(Debug)]
pub enum ClientError {
    /// HTTP/network transport failure.
    Transport(String),
    /// Unexpected non-200 HTTP status from origin or relay.
    HttpStatus {
        /// HTTP status code.
        status: u16,
        /// Truncated error body text.
        body: String,
    },
    /// Wire framing or budget violation.
    Wire(WireError),
    /// RFC 9458 OHTTP or RFC 9292 BHTTP error.
    Ohttp(OhttpError),
    /// Underlying `plinko::subtree` validation error.
    Subtree(SubtreeError),
    /// Underlying `SubtreeClient` error that did not poison the client.
    SubtreeClient(SubtreeClientError<MultiLevelError>),
    /// Snapshot header or streamed body disagreed with the caller's
    /// [`TrustedStateAnchor`] or [`TrustedMirrorAnchor`].
    MirrorMismatch(&'static str),
    /// Delta range or `table_epoch` fell out of the server's retention window (`410 Gone`).
    DeltaWindowEvicted {
        /// Earliest retained `from_state_epoch`, if reported by the server.
        oldest_delta_from_epoch: Option<u64>,
        /// Server's current `table_epoch`, if reported by the server.
        current_table_epoch: Option<u64>,
    },
    /// Query targeted an expired `state_epoch` or retired `table_epoch` (`410 Gone`).
    QueryEpochExpired {
        /// Server's current `table_epoch`.
        current_table_epoch: Option<u64>,
        /// Server's current `state_epoch`.
        current_state_epoch: Option<u64>,
    },
    /// Query targeted a `state_epoch` ahead of the server (`409 Conflict`).
    ServerBehind {
        /// Server's current `state_epoch`.
        current_state_epoch: Option<u64>,
    },
    /// Operation refused immediately because [`SubtreeClient`] is already
    /// poisoned. No network request was sent.
    Poisoned,
    /// Online answer verification failed (`SubtreeRootMismatch` or
    /// `MalformedBucket`) and poisoned [`SubtreeClient`].
    ///
    /// Never auto-retried or auto-re-`HintInit`ed.
    PoisonedVerification(SubtreeClientError<MultiLevelError>),
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transport(msg) => write!(f, "transport error: {msg}"),
            Self::HttpStatus { status, body } => write!(f, "HTTP {status}: {body}"),
            Self::Wire(err) => write!(f, "wire error: {err}"),
            Self::Ohttp(err) => write!(f, "OHTTP error: {err}"),
            Self::Subtree(err) => write!(f, "subtree error: {err}"),
            Self::SubtreeClient(err) => write!(f, "subtree client error: {err}"),
            Self::MirrorMismatch(msg) => write!(f, "mirror/anchor mismatch: {msg}"),
            Self::DeltaWindowEvicted {
                oldest_delta_from_epoch,
                current_table_epoch,
            } => write!(
                f,
                "delta window evicted (oldest_delta_from_epoch={oldest_delta_from_epoch:?}, current_table_epoch={current_table_epoch:?})"
            ),
            Self::QueryEpochExpired {
                current_table_epoch,
                current_state_epoch,
            } => write!(
                f,
                "query epoch expired (current_table_epoch={current_table_epoch:?}, current_state_epoch={current_state_epoch:?})"
            ),
            Self::ServerBehind {
                current_state_epoch,
            } => write!(
                f,
                "server is behind requested state_epoch (current_state_epoch={current_state_epoch:?})"
            ),
            Self::Poisoned => write!(
                f,
                "subtree client is poisoned; refusing further requests to prevent selective-failure leakage"
            ),
            Self::PoisonedVerification(err) => write!(
                f,
                "verification failed and poisoned client (no auto-retry): {err}"
            ),
        }
    }
}

impl Error for ClientError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Wire(err) => Some(err),
            Self::Ohttp(err) => Some(err),
            Self::Subtree(err) => Some(err),
            Self::SubtreeClient(err) | Self::PoisonedVerification(err) => Some(err),
            _ => None,
        }
    }
}

impl From<WireError> for ClientError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<OhttpError> for ClientError {
    fn from(err: OhttpError) -> Self {
        Self::Ohttp(err)
    }
}

impl From<SubtreeError> for ClientError {
    fn from(err: SubtreeError) -> Self {
        Self::Subtree(err)
    }
}

/// Async HTTP / RFC 9458 OHTTP client for `plinko-rpc`.
#[derive(Clone)]
pub struct PlinkoRpcClient {
    origin_url: String,
    query_transport: QueryTransport,
    download_http: reqwest::Client,
    query_http: reqwest::Client,
    max_hint_init_bytes: usize,
    cached_ohttp_keys: Arc<RwLock<Option<Vec<u8>>>>,
}

impl PlinkoRpcClient {
    /// Creates a new [`PlinkoRpcClient`] from `config`.
    pub fn new(config: ClientConfig) -> Result<Self, ClientError> {
        let origin_url: String = config.origin_url.trim_end_matches('/').to_owned();
        if origin_url.is_empty() {
            return Err(ClientError::Transport(
                "origin_url must not be empty".to_owned(),
            ));
        }
        if let QueryTransport::Ohttp { relay_url, .. } = &config.query_transport {
            validate_relay_url(relay_url, config.allow_insecure_http_relay_for_tests)?;
        }
        let download_http: reqwest::Client = match config.http_client {
            Some(c) => c,
            None => build_http_client(config.connect_timeout, config.read_timeout, false)?,
        };
        // Dedicated credential-free, no-redirect client for online queries
        // (both direct POST /query and OHTTP relay POST): guarantees at most
        // one POST per query_key call, blocks HTTPS->HTTP redirect downgrades,
        // and prevents caller origin Authorization headers from leaking to relays.
        let query_http: reqwest::Client =
            build_http_client(config.connect_timeout, config.read_timeout, true)?;
        let initial_keys: Option<Vec<u8>> = match &config.query_transport {
            QueryTransport::Ohttp {
                key_source: OhttpKeySource::Pinned(keys),
                ..
            } => Some(keys.clone()),
            _ => None,
        };
        Ok(Self {
            origin_url,
            query_transport: config.query_transport,
            download_http,
            query_http,
            max_hint_init_bytes: config.max_hint_init_bytes,
            cached_ohttp_keys: Arc::new(RwLock::new(initial_keys)),
        })
    }

    /// Fetches and validates `GET /pir/v1/manifest`.
    ///
    /// Note that [`RpcManifest`] intentionally omits SMT roots; callers must
    /// still obtain [`TrustedStateAnchor`] out-of-band.
    pub async fn fetch_manifest(&self) -> Result<RpcManifest, ClientError> {
        let url: String = format!("{}/pir/v1/manifest", self.origin_url);
        let mut resp = self
            .download_http
            .get(&url)
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        if resp.status() != StatusCode::OK {
            return Err(http_status_error(resp).await);
        }
        let bytes: Vec<u8> = read_bounded_body(&mut resp, MAX_WIRE_MANIFEST_BYTES).await?;
        Ok(RpcManifest::decode(&bytes)?)
    }

    /// Fetches `application/ohttp-keys` from `origin_url + keys_path`.
    pub async fn fetch_ohttp_keys(&self, keys_path: &str) -> Result<Vec<u8>, ClientError> {
        if !keys_path.starts_with('/') || keys_path.starts_with("//") {
            return Err(ClientError::Ohttp(OhttpError::InvalidMessage(
                "ohttp_keys_path must start with a single '/'".to_owned(),
            )));
        }
        let url: String = format!("{}{keys_path}", self.origin_url);
        let mut resp = self
            .download_http
            .get(&url)
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        if resp.status() != StatusCode::OK {
            return Err(http_status_error(resp).await);
        }
        if !has_media_type(resp.headers(), MEDIA_TYPE_OHTTP_KEYS) {
            return Err(ClientError::Ohttp(OhttpError::InvalidMessage(
                "expected Content-Type: application/ohttp-keys".to_owned(),
            )));
        }
        read_bounded_body(&mut resp, MAX_OHTTP_KEYS_BYTES).await
    }

    /// Streams `GET /pir/v1/tables/{table_name}/{table_epoch}/snapshots/{state_epoch}`
    /// directly into [`VerifiedSubtreeHintBuilder`] without buffering
    /// `database.bin` in memory, authenticating both [`TrustedStateAnchor`]
    /// (out-of-band consensus root) and [`TrustedMirrorAnchor`]
    /// (`backend_epoch` + optional `snapshot_digest`).
    #[allow(clippy::too_many_arguments)]
    pub async fn bootstrap_table<H: SmtHasher>(
        &self,
        table_name: &str,
        table_epoch: u64,
        trusted_state: TrustedStateAnchor,
        trusted_mirror: TrustedMirrorAnchor,
        hasher: H,
        seed: &[u8; 32],
        threads: usize,
    ) -> Result<SubtreeClient<MultiLevelClient, H>, ClientError> {
        validate_table_name(table_name)?;
        let url: String = format!(
            "{}/pir/v1/tables/{table_name}/{table_epoch}/snapshots/{}",
            self.origin_url, trusted_state.state_epoch
        );
        let mut resp = self
            .download_http
            .get(&url)
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        if resp.status() != StatusCode::OK {
            return Err(http_status_error(resp).await);
        }

        let mut header_buf: Vec<u8> = Vec::new();
        let mut target_header_len: Option<usize> = None;
        let mut stream_state: Option<SnapshotStreamState<H>> = None;

        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?
        {
            if let Some(ref mut state) = stream_state {
                state.push_chunk(&chunk)?;
                continue;
            }
            header_buf.extend_from_slice(&chunk);
            if target_header_len.is_none() && header_buf.len() >= 10 {
                target_header_len = Some(parse_snapshot_header_frame_len(&header_buf)?);
            }
            if let Some(hdr_len) = target_header_len {
                if header_buf.len() >= hdr_len {
                    stream_state = Some(self.init_snapshot_stream_state(
                        &header_buf[..hdr_len],
                        &header_buf[hdr_len..],
                        table_epoch,
                        trusted_state,
                        trusted_mirror,
                        &hasher,
                        seed,
                        threads,
                    )?);
                    header_buf.clear();
                    header_buf.shrink_to_fit();
                }
            }
        }

        let Some(state) = stream_state else {
            return Err(ClientError::Wire(WireError::UnexpectedEof));
        };
        state.finish()
    }

    #[allow(clippy::too_many_arguments)]
    fn init_snapshot_stream_state<H: SmtHasher>(
        &self,
        header_bytes: &[u8],
        leftover: &[u8],
        table_epoch: u64,
        trusted_state: TrustedStateAnchor,
        trusted_mirror: TrustedMirrorAnchor,
        hasher: &H,
        seed: &[u8; 32],
        threads: usize,
    ) -> Result<SnapshotStreamState<H>, ClientError> {
        let header: SubtreeSnapshotHeader = SubtreeSnapshotHeader::decode(header_bytes)?;
        validate_snapshot_header_against_anchors(
            &header,
            table_epoch,
            trusted_state,
            trusted_mirror,
            hasher.hasher_id(),
        )?;
        validate_hint_init_budget(&header.params, threads, self.max_hint_init_bytes)?;
        let expected_db_bytes: usize = header.spec.database_bytes();
        let expected_digest: [u8; 32] = trusted_mirror
            .snapshot_digest
            .unwrap_or(header.snapshot_digest);
        let builder = VerifiedSubtreeHintBuilder::new(
            header.spec,
            header.params,
            seed,
            threads,
            hasher.clone(),
            trusted_state.root,
            Some(expected_digest),
            trusted_state.state_epoch,
            trusted_mirror.backend_epoch,
            header.overflow,
        )?;
        let mut state = SnapshotStreamState {
            builder,
            expected_db_bytes,
            fed_db_bytes: 0,
        };
        if !leftover.is_empty() {
            state.push_chunk(leftover)?;
        }
        Ok(state)
    }

    /// Fetches an ordered contiguous delta stream (`PSD1`) for
    /// `GET /pir/v1/tables/{table_name}/{table_epoch}/deltas/{from_state_epoch}..{to_state_epoch}`.
    ///
    /// Validates that the decoded frames cover the exact requested
    /// `(table_epoch, from_state_epoch, to_state_epoch)` range. Returns
    /// [`ClientError::DeltaWindowEvicted`] on `410 Gone`.
    pub async fn fetch_deltas(
        &self,
        table_name: &str,
        table_epoch: u64,
        from_state_epoch: u64,
        to_state_epoch: u64,
    ) -> Result<Vec<SubtreeEpochUpdate>, ClientError> {
        validate_table_name(table_name)?;
        if from_state_epoch > to_state_epoch {
            return Err(ClientError::Wire(WireError::InvalidValue(
                "delta range from_state_epoch exceeds to_state_epoch",
            )));
        }
        let url: String = format!(
            "{}/pir/v1/tables/{table_name}/{table_epoch}/deltas/{from_state_epoch}..{to_state_epoch}",
            self.origin_url
        );
        let mut resp = self
            .download_http
            .get(&url)
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        if resp.status() == StatusCode::GONE {
            let oldest = parse_u64_header(resp.headers(), HEADER_OLDEST_DELTA_EPOCH);
            let cur_table = parse_u64_header(resp.headers(), HEADER_CURRENT_TABLE_EPOCH);
            return Err(ClientError::DeltaWindowEvicted {
                oldest_delta_from_epoch: oldest,
                current_table_epoch: cur_table,
            });
        }
        if resp.status() != StatusCode::OK {
            return Err(http_status_error(resp).await);
        }
        let bytes: Vec<u8> = read_bounded_body(&mut resp, MAX_WIRE_DELTA_STREAM_BYTES).await?;
        let updates: Vec<SubtreeEpochUpdate> =
            decode_delta_stream_with_limit(&bytes, MAX_WIRE_DELTA_STREAM_BYTES)?;
        validate_delta_stream_range(&updates, table_epoch, from_state_epoch, to_state_epoch)?;
        Ok(updates)
    }

    /// Fetches deltas from `client.state_epoch()` to the last anchor in
    /// `trusted_steps` and applies each update against the caller's out-of-band
    /// `(TrustedStateAnchor, trusted_backend_epoch)`.
    ///
    /// Refuses immediately with [`ClientError::Poisoned`] without network I/O
    /// if `client` is poisoned.
    pub async fn sync_deltas<H: SmtHasher>(
        &self,
        client: &mut SubtreeClient<MultiLevelClient, H>,
        table_name: &str,
        trusted_steps: &[(TrustedStateAnchor, u64)],
        threads: usize,
    ) -> Result<usize, ClientError> {
        if client.is_poisoned() {
            return Err(ClientError::Poisoned);
        }
        let Some((last_anchor, _)) = trusted_steps.last() else {
            return Ok(0);
        };
        let updates: Vec<SubtreeEpochUpdate> = self
            .fetch_deltas(
                table_name,
                client.spec().table_epoch,
                client.state_epoch(),
                last_anchor.state_epoch,
            )
            .await?;
        if updates.len() != trusted_steps.len() {
            return Err(ClientError::MirrorMismatch(
                "delta stream frame count did not match trusted_steps length",
            ));
        }
        for (update, &(anchor, trusted_backend_epoch)) in updates.iter().zip(trusted_steps.iter()) {
            client
                .apply_epoch_update(
                    update,
                    anchor.state_epoch,
                    trusted_backend_epoch,
                    anchor.root,
                    threads,
                )
                .map_err(ClientError::SubtreeClient)?;
        }
        Ok(updates.len())
    }

    /// Executes one verifiable PIR lookup for `smt_key` against `table_name`.
    ///
    /// - Returns [`ClientError::Poisoned`] immediately (zero network requests)
    ///   if `client.is_poisoned()` is true.
    /// - Issues at most one query `POST` (direct HTTP or RFC 9458 OHTTP),
    ///   never following HTTP redirects and with reqwest protocol retries
    ///   disabled. When [`OhttpKeySource::FetchFromPath`] is used with a cold
    ///   key cache, an initial `GET` fetches and digest-verifies the OHTTP key
    ///   configuration before any query `POST` is encapsulated or transmitted.
    /// - Cancel-safe: dropping the returned future releases an unsent hint
    ///   reservation or retires a potentially transmitted hint so subsequent
    ///   delta syncs and checkpoints do not fail with `QueryInFlight`.
    /// - Never auto-retries and never auto-re-runs `HintInit` on verification
    ///   failure (`SubtreeRootMismatch` / `MalformedBucket`), returning
    ///   [`ClientError::PoisonedVerification`] instead.
    pub async fn query_key<H: SmtHasher, R: Rng + ?Sized>(
        &self,
        client: &mut SubtreeClient<MultiLevelClient, H>,
        table_name: &str,
        smt_key: &[u8; 32],
        rng: &mut R,
    ) -> Result<Option<Vec<u8>>, ClientError> {
        if client.is_poisoned() {
            return Err(ClientError::Poisoned);
        }
        validate_table_name(table_name)?;

        let (query, pending) = match client
            .prepare_lookup(smt_key, rng)
            .map_err(ClientError::SubtreeClient)?
        {
            SubtreeLookupPlan::Local(val) => return Ok(val),
            SubtreeLookupPlan::Query { query, pending } => (query, pending),
        };

        let mut pending_guard = PendingLookupGuard::new(client, pending);
        let psq1_bytes: Vec<u8> = encode_subtree_query(&query)?;

        let psa1_bytes: Vec<u8> = match &self.query_transport {
            QueryTransport::Direct => {
                pending_guard.mark_transmitted();
                self.send_direct_query_once(table_name, &psq1_bytes).await?
            }
            QueryTransport::Ohttp {
                relay_url,
                key_source,
            } => {
                let keys: Vec<u8> = self.resolve_ohttp_keys(key_source).await?;
                let (enc_req, client_resp) =
                    encapsulate_query_request(&keys, table_name, &psq1_bytes)?;
                pending_guard.mark_transmitted();
                self.send_ohttp_once(relay_url, enc_req, client_resp)
                    .await?
            }
        };

        let answer = decode_subtree_answer_with_limit(&psa1_bytes, MAX_WIRE_ANSWER_BYTES)?;
        pending_guard.finish(answer, rng)
    }

    async fn send_direct_query_once(
        &self,
        table_name: &str,
        psq1_bytes: &[u8],
    ) -> Result<Vec<u8>, ClientError> {
        let url: String = format!("{}/pir/v1/tables/{table_name}/query", self.origin_url);
        let mut resp = self
            .query_http
            .post(&url)
            .header(CONTENT_TYPE, "application/octet-stream")
            .body(psq1_bytes.to_vec())
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        let status = resp.status();
        let headers = resp.headers().clone();
        if status == StatusCode::OK {
            return read_bounded_body(&mut resp, MAX_WIRE_ANSWER_BYTES).await;
        }
        let body = read_error_text(resp).await;
        Err(map_query_error_status(status, &headers, body))
    }

    async fn send_ohttp_once(
        &self,
        relay_url: &str,
        enc_req: Vec<u8>,
        client_resp: ohttp::ClientResponse,
    ) -> Result<Vec<u8>, ClientError> {
        let mut resp = self
            .query_http
            .post(relay_url)
            .header(CONTENT_TYPE, MEDIA_TYPE_OHTTP_REQ)
            .header(ACCEPT, MEDIA_TYPE_OHTTP_RES)
            .body(enc_req)
            .send()
            .await
            .map_err(|e| ClientError::Transport(e.to_string()))?;
        if resp.status() != StatusCode::OK {
            return Err(http_status_error(resp).await);
        }
        if !has_media_type(resp.headers(), MEDIA_TYPE_OHTTP_RES) {
            return Err(ClientError::Ohttp(OhttpError::InvalidMessage(
                "expected Content-Type: message/ohttp-res".to_owned(),
            )));
        }
        let enc_res: Vec<u8> = read_bounded_body(&mut resp, MAX_OHTTP_RESPONSE_BYTES).await?;
        let inner = decapsulate_query_response(client_resp, &enc_res)?;
        if inner.status == StatusCode::OK {
            Ok(inner.body)
        } else {
            let body = String::from_utf8_lossy(&inner.body).into_owned();
            Err(map_query_error_status(inner.status, &inner.headers, body))
        }
    }

    async fn resolve_ohttp_keys(
        &self,
        key_source: &OhttpKeySource,
    ) -> Result<Vec<u8>, ClientError> {
        {
            let guard = self.cached_ohttp_keys.read().await;
            if let Some(keys) = guard.as_ref() {
                return Ok(keys.clone());
            }
        }
        let fetched: Vec<u8> = match key_source {
            OhttpKeySource::Pinned(keys) => keys.clone(),
            OhttpKeySource::FetchFromPath {
                path,
                expected_blake3,
            } => {
                let bytes: Vec<u8> = self.fetch_ohttp_keys(path).await?;
                let got: [u8; 32] = *blake3::hash(&bytes).as_bytes();
                if got != *expected_blake3 {
                    return Err(ClientError::Ohttp(OhttpError::KeyDigestMismatch {
                        expected: *expected_blake3,
                        got,
                    }));
                }
                bytes
            }
        };
        let mut guard = self.cached_ohttp_keys.write().await;
        *guard = Some(fetched.clone());
        Ok(fetched)
    }
}

struct SnapshotStreamState<H: SmtHasher> {
    builder: VerifiedSubtreeHintBuilder<H>,
    expected_db_bytes: usize,
    fed_db_bytes: usize,
}

impl<H: SmtHasher> SnapshotStreamState<H> {
    fn push_chunk(&mut self, chunk: &[u8]) -> Result<(), ClientError> {
        let next_fed: usize = self
            .fed_db_bytes
            .checked_add(chunk.len())
            .ok_or(ClientError::MirrorMismatch("snapshot byte count overflow"))?;
        if next_fed > self.expected_db_bytes {
            return Err(ClientError::MirrorMismatch(
                "snapshot stream exceeded spec.database_bytes()",
            ));
        }
        self.builder.push_bytes(chunk)?;
        self.fed_db_bytes = next_fed;
        debug_assert!(self.fed_db_bytes <= self.expected_db_bytes);
        Ok(())
    }

    fn finish(self) -> Result<SubtreeClient<MultiLevelClient, H>, ClientError> {
        if self.fed_db_bytes != self.expected_db_bytes {
            return Err(ClientError::MirrorMismatch(
                "snapshot stream ended before spec.database_bytes()",
            ));
        }
        Ok(self.builder.finish()?)
    }
}

fn parse_snapshot_header_frame_len(header_buf: &[u8]) -> Result<usize, ClientError> {
    debug_assert!(header_buf.len() >= 10);
    let payload_len: usize = u32::from_le_bytes(
        header_buf[6..10]
            .try_into()
            .expect("4-byte snapshot header payload length"),
    ) as usize;
    let total_hdr: usize =
        10usize
            .checked_add(payload_len)
            .ok_or(ClientError::Wire(WireError::BudgetExceeded(
                "snapshot header length overflow",
            )))?;
    if total_hdr > MAX_WIRE_SNAPSHOT_HEADER_BYTES {
        return Err(ClientError::Wire(WireError::BudgetExceeded(
            "snapshot header exceeds MAX_WIRE_SNAPSHOT_HEADER_BYTES",
        )));
    }
    Ok(total_hdr)
}

struct PendingLookupGuard<'a, H: SmtHasher> {
    client: &'a mut SubtreeClient<MultiLevelClient, H>,
    pending: Option<PendingSubtreeLookup<MultiLevelClient>>,
    transmitted: bool,
}

impl<'a, H: SmtHasher> PendingLookupGuard<'a, H> {
    fn new(
        client: &'a mut SubtreeClient<MultiLevelClient, H>,
        pending: PendingSubtreeLookup<MultiLevelClient>,
    ) -> Self {
        Self {
            client,
            pending: Some(pending),
            transmitted: false,
        }
    }

    fn mark_transmitted(&mut self) {
        self.transmitted = true;
    }

    fn finish<R: Rng + ?Sized>(
        mut self,
        answer: SubtreeLookupAnswer<MultiLevelAnswer>,
        rng: &mut R,
    ) -> Result<Option<Vec<u8>>, ClientError> {
        let mut pending = self.pending.take().expect("pending lookup present");
        match self.client.finish_lookup(&mut pending, answer, rng) {
            Ok(val) => Ok(val),
            Err(err) => {
                if self.client.is_poisoned() {
                    // Selective-failure rule: NEVER retry or re-HintInit.
                    Err(ClientError::PoisonedVerification(err))
                } else {
                    let _ = self.client.abort_lookup(&mut pending);
                    Err(ClientError::SubtreeClient(err))
                }
            }
        }
    }
}

impl<H: SmtHasher> Drop for PendingLookupGuard<'_, H> {
    fn drop(&mut self) {
        if let Some(mut pending) = self.pending.take() {
            if self.transmitted {
                let _ = self.client.abort_lookup(&mut pending);
            } else {
                let _ = self.client.cancel_unsent_lookup(&mut pending);
            }
        }
    }
}

fn build_http_client(
    connect_timeout: Option<Duration>,
    read_timeout: Option<Duration>,
    single_shot_query: bool,
) -> Result<reqwest::Client, ClientError> {
    let mut builder = reqwest::Client::builder();
    if let Some(timeout) = connect_timeout {
        builder = builder.connect_timeout(timeout);
    }
    if let Some(timeout) = read_timeout {
        builder = builder.read_timeout(timeout);
    }
    if single_shot_query {
        builder = builder
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never());
    }
    builder
        .build()
        .map_err(|e| ClientError::Transport(e.to_string()))
}

fn validate_relay_url(relay_url: &str, allow_insecure_loopback: bool) -> Result<(), ClientError> {
    let parsed: reqwest::Url = reqwest::Url::parse(relay_url).map_err(|e| {
        ClientError::Ohttp(OhttpError::InvalidMessage(format!(
            "invalid OHTTP relay_url: {e}"
        )))
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ClientError::Ohttp(OhttpError::InvalidMessage(
            "OHTTP relay_url must not embed userinfo credentials".to_owned(),
        )));
    }
    let Some(host) = parsed.host_str() else {
        return Err(ClientError::Ohttp(OhttpError::InvalidMessage(
            "OHTTP relay_url must include a host".to_owned(),
        )));
    };
    match parsed.scheme() {
        "https" => Ok(()),
        "http" if allow_insecure_loopback && is_loopback_host(host) => Ok(()),
        "http" if allow_insecure_loopback => Err(ClientError::Ohttp(OhttpError::InvalidMessage(
            "allow_insecure_http_relay_for_tests permits only loopback http:// relay hosts (localhost, 127.0.0.0/8, ::1)"
                .to_owned(),
        ))),
        _ => Err(ClientError::Ohttp(OhttpError::InvalidMessage(
            "OHTTP relay_url must use https:// (RFC 9458)".to_owned(),
        ))),
    }
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(v4) = host.parse::<Ipv4Addr>() {
        return v4.is_loopback();
    }
    let bare_v6: &str = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    if let Ok(v6) = bare_v6.parse::<Ipv6Addr>() {
        return v6.is_loopback();
    }
    false
}

fn validate_hint_init_budget(
    params: &MultiLevelParams,
    threads: usize,
    max_hint_init_bytes: usize,
) -> Result<(), ClientError> {
    let estimated: usize = estimate_hint_init_bytes(params, threads).ok_or(ClientError::Wire(
        WireError::BudgetExceeded("snapshot hint allocation estimate overflowed"),
    ))?;
    if estimated > max_hint_init_bytes {
        return Err(ClientError::Wire(WireError::BudgetExceeded(
            "snapshot hint allocation exceeds max_hint_init_bytes",
        )));
    }
    Ok(())
}

/// Conservatively estimates the peak heap bytes allocated by
/// [`VerifiedSubtreeHintBuilder`] across construction, streaming, and
/// finalization (`into_level_state`) for `params`: per-bucket SMT root buffer,
/// `MultiLevelHintBuilder` streaming `pending_buf` (`flush_bytes`), hint parity
/// accumulators, final parity buffers allocated while accumulators are live,
/// and selector/slot metadata tables, using checked arithmetic.
fn estimate_hint_init_bytes(params: &MultiLevelParams, threads: usize) -> Option<usize> {
    const LOCAL_ACCUM_THRESHOLD_BYTES: usize = 8 * 1024 * 1024;
    const LOCAL_ACCUM_MAX_WORKERS_BYTES: usize = 128 * 1024 * 1024;

    let expected_bytes: usize = params.num_entries.checked_mul(params.record_size)?;
    let max_block_size: usize = params.levels.iter().map(|s| s.block_size).max()?;
    // Matches `MultiLevelHintBuilder::with_chunk_bytes(..., DEFAULT_STREAM_CHUNK_BYTES)`.
    let pending_buf_bytes: usize = if params.num_entries <= max_block_size {
        expected_bytes
    } else {
        let sb: usize = max_block_size.checked_mul(params.record_size)?;
        let superblocks_per_chunk: usize = (DEFAULT_STREAM_CHUNK_BYTES / sb).max(1);
        superblocks_per_chunk.checked_mul(sb).unwrap_or(sb)
    };

    let words: usize = params.record_size.div_ceil(8);
    let word_bytes: usize = words.checked_mul(8)?;
    // Matches `effective_threads(threads, num_blocks)` in `plinko::multilevel`
    // (treats `threads == 0` as 1 worker).
    let requested_threads: usize = threads.max(1);

    let mut remaining_local_budget: usize = LOCAL_ACCUM_MAX_WORKERS_BYTES;
    let mut total: usize = params
        .num_entries
        .checked_mul(32)?
        .checked_add(pending_buf_bytes)?;
    for spec in &params.levels {
        let backup_slots: usize = spec.num_backup.checked_mul(2)?;
        let parity_slots: usize = spec.num_primary.checked_add(backup_slots)?;
        let level_parity_bytes: usize = parity_slots.checked_mul(word_bytes)?;
        let workers: usize = requested_threads.min(spec.num_blocks.max(1));
        let accum_bytes: usize = if spec.backend == LevelBackend::FlatAes
            && workers > 1
            && level_parity_bytes <= LOCAL_ACCUM_THRESHOLD_BYTES
        {
            let worker_bytes: usize = workers.saturating_mul(level_parity_bytes);
            if worker_bytes <= remaining_local_budget {
                remaining_local_budget -= worker_bytes;
                worker_bytes
            } else {
                level_parity_bytes
            }
        } else {
            level_parity_bytes
        };
        // Final parity buffers allocated by `into_level_state` while the
        // accumulator is still live.
        let final_parity_bytes: usize = parity_slots.checked_mul(params.record_size)?;
        // Selector (1 B) + primary_meta (4 B) + hint_id_to_slot (4 B per hint).
        let meta_bytes: usize = spec
            .num_primary
            .checked_mul(9)?
            .checked_add(spec.num_backup.checked_mul(4)?)?;
        total = total
            .checked_add(accum_bytes)?
            .checked_add(final_parity_bytes)?
            .checked_add(meta_bytes)?;
    }
    Some(total)
}

fn validate_delta_stream_range(
    updates: &[SubtreeEpochUpdate],
    expected_table_epoch: u64,
    from_state_epoch: u64,
    to_state_epoch: u64,
) -> Result<(), ClientError> {
    if from_state_epoch == to_state_epoch {
        if !updates.is_empty() {
            return Err(ClientError::MirrorMismatch(
                "non-empty delta stream returned for empty epoch range",
            ));
        }
        return Ok(());
    }
    let Some(first) = updates.first() else {
        return Err(ClientError::MirrorMismatch(
            "empty delta stream returned for non-empty epoch range",
        ));
    };
    let last = updates.last().expect("non-empty updates has last element");
    if first.table_epoch != expected_table_epoch {
        return Err(ClientError::MirrorMismatch(
            "delta stream table_epoch does not match request",
        ));
    }
    if first.from_state_epoch != from_state_epoch {
        return Err(ClientError::MirrorMismatch(
            "delta stream start state_epoch does not match request",
        ));
    }
    if last.to_state_epoch != to_state_epoch {
        return Err(ClientError::MirrorMismatch(
            "delta stream end state_epoch does not match request",
        ));
    }
    Ok(())
}

fn validate_snapshot_header_against_anchors(
    header: &SubtreeSnapshotHeader,
    expected_table_epoch: u64,
    trusted_state: TrustedStateAnchor,
    trusted_mirror: TrustedMirrorAnchor,
    expected_hasher_id: [u8; 32],
) -> Result<(), ClientError> {
    if header.spec.table_epoch != expected_table_epoch {
        return Err(ClientError::MirrorMismatch(
            "snapshot header table_epoch does not match request",
        ));
    }
    if header.state_epoch != trusted_state.state_epoch {
        return Err(ClientError::MirrorMismatch(
            "snapshot header state_epoch does not match TrustedStateAnchor",
        ));
    }
    if header.backend_epoch != trusted_mirror.backend_epoch {
        return Err(ClientError::MirrorMismatch(
            "snapshot header backend_epoch does not match TrustedMirrorAnchor",
        ));
    }
    if header.hasher_id != expected_hasher_id {
        return Err(ClientError::MirrorMismatch(
            "snapshot header hasher_id does not match client SmtHasher",
        ));
    }
    if let Some(expected_digest) = trusted_mirror.snapshot_digest {
        if header.snapshot_digest != expected_digest {
            return Err(ClientError::MirrorMismatch(
                "snapshot header snapshot_digest does not match TrustedMirrorAnchor",
            ));
        }
    }
    Ok(())
}

fn map_query_error_status(
    status: StatusCode,
    headers: &reqwest::header::HeaderMap,
    body: String,
) -> ClientError {
    match status {
        StatusCode::GONE => ClientError::QueryEpochExpired {
            current_table_epoch: parse_u64_header(headers, HEADER_CURRENT_TABLE_EPOCH),
            current_state_epoch: parse_u64_header(headers, HEADER_CURRENT_STATE_EPOCH),
        },
        StatusCode::CONFLICT => ClientError::ServerBehind {
            current_state_epoch: parse_u64_header(headers, HEADER_CURRENT_STATE_EPOCH),
        },
        _ => ClientError::HttpStatus {
            status: status.as_u16(),
            body,
        },
    }
}

fn parse_u64_header(headers: &reqwest::header::HeaderMap, name: &str) -> Option<u64> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
}

async fn read_bounded_body(
    resp: &mut reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, ClientError> {
    if let Some(len) = resp.content_length() {
        if len > max_bytes as u64 {
            return Err(ClientError::Wire(WireError::BudgetExceeded(
                "HTTP response Content-Length exceeds client budget",
            )));
        }
    }
    let mut out: Vec<u8> = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| ClientError::Transport(e.to_string()))?
    {
        let next_len: usize = out.len().checked_add(chunk.len()).ok_or(ClientError::Wire(
            WireError::BudgetExceeded("HTTP response length overflow"),
        ))?;
        if next_len > max_bytes {
            return Err(ClientError::Wire(WireError::BudgetExceeded(
                "HTTP response body exceeds client budget",
            )));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

async fn http_status_error(resp: reqwest::Response) -> ClientError {
    let status: u16 = resp.status().as_u16();
    let body: String = read_error_text(resp).await;
    ClientError::HttpStatus { status, body }
}

async fn read_error_text(mut resp: reqwest::Response) -> String {
    const MAX_ERR_BODY: usize = 4096;
    let mut out: Vec<u8> = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        let take: usize = chunk.len().min(MAX_ERR_BODY.saturating_sub(out.len()));
        out.extend_from_slice(&chunk[..take]);
        if out.len() >= MAX_ERR_BODY {
            break;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
