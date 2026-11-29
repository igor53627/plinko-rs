//! Chain-agnostic Axum HTTP server for `plinko-rpc`.
//!
//! Routes:
//! - `GET  /pir/v1/manifest`
//! - `GET  /pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}`
//! - `GET  /pir/v1/tables/{name}/{table_epoch}/deltas/{range}` (`{from}..{to}`)
//! - `POST /pir/v1/tables/{name}/query`
//! - `GET  /pir/v1/ohttp-keys` (when an [`OhttpGateway`] is configured)
//! - `POST /pir/v1/ohttp` (when an [`OhttpGateway`] is configured)

use crate::ohttp::{
    has_media_type, OhttpGateway, MAX_OHTTP_REQUEST_BYTES, MEDIA_TYPE_OHTTP_KEYS,
    MEDIA_TYPE_OHTTP_REQ, MEDIA_TYPE_OHTTP_RES, PATH_OHTTP_GATEWAY, PATH_OHTTP_KEYS,
};
use crate::store::{DeltaLookupError, QueryWindowError, ServedTable, SnapshotPayload, StoreError};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE, ETAG};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use plinko::subtree::wire::{
    decode_subtree_query, encode_subtree_answer, validate_table_name, RpcManifest,
    MAX_MANIFEST_TABLES, MAX_WIRE_QUERY_BYTES,
};
use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};

/// Response header carrying the 64-character lowercase hex BLAKE3 digest of `database.bin`.
pub const HEADER_SNAPSHOT_DIGEST: &str = "x-plinko-snapshot-digest";
/// Response header carrying the earliest retained `from_state_epoch` on `410 Gone`.
pub const HEADER_OLDEST_DELTA_EPOCH: &str = "x-plinko-oldest-delta-epoch";
/// Response header carrying the server's active `table_epoch` on `410 Gone`.
pub const HEADER_CURRENT_TABLE_EPOCH: &str = "x-plinko-current-table-epoch";
/// Response header carrying the server's active `state_epoch` on `409`/`410`.
pub const HEADER_CURRENT_STATE_EPOCH: &str = "x-plinko-current-state-epoch";

const CONTENT_TYPE_OCTET_STREAM: &str = "application/octet-stream";
const CACHE_CONTROL_BOUNDED: &str = "public, max-age=300";
const CACHE_CONTROL_IMMUTABLE: &str = "public, max-age=31536000, immutable";
const CACHE_CONTROL_OHTTP_KEYS: &str = "public, max-age=3600";
const CACHE_CONTROL_NO_STORE: &str = "no-store";

/// Shared state for a chain-agnostic `plinko-rpc` HTTP / RFC 9458 OHTTP server.
#[derive(Clone, Default)]
pub struct PlinkoRpcServer {
    tables: Arc<RwLock<BTreeMap<String, Arc<dyn ServedTable>>>>,
    ohttp: Option<OhttpGateway>,
    immutable_cache_headers: bool,
}

impl PlinkoRpcServer {
    /// Creates an empty [`PlinkoRpcServer`] with no registered tables, OHTTP
    /// disabled, and bounded (`public, max-age=300`) snapshot/delta caching.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a clone of this server configured with an RFC 9458 [`OhttpGateway`].
    ///
    /// Enables `GET /pir/v1/ohttp-keys` and `POST /pir/v1/ohttp` and advertises
    /// those paths in `GET /pir/v1/manifest`.
    pub fn with_ohttp(mut self, gateway: OhttpGateway) -> Self {
        self.ohttp = Some(gateway);
        self
    }

    /// Enables or disables `Cache-Control: public, max-age=31536000, immutable`
    /// on snapshot and non-empty delta responses.
    ///
    /// Defaults to `false` (`public, max-age=300` plus a strong `ETag`) because
    /// an in-memory server that restarts can reuse `(table_epoch, state_epoch)`
    /// with different bytes. Enable this only when `table_epoch` allocation is
    /// durably monotonic across process restarts and deployments under the same
    /// origin.
    pub fn with_immutable_cache_headers(mut self, enabled: bool) -> Self {
        self.immutable_cache_headers = enabled;
        self
    }

    /// Returns the attached [`OhttpGateway`], if configured.
    pub fn ohttp_gateway(&self) -> Option<&OhttpGateway> {
        self.ohttp.as_ref()
    }

    /// Registers a [`ServedTable`] (such as a [`crate::TableHandle`]).
    ///
    /// Returns [`StoreError::DuplicateTable`] if a table with the same name is
    /// already registered, or [`StoreError::TooManyTables`] if registering this
    /// table would exceed [`MAX_MANIFEST_TABLES`].
    pub fn register_table<T: ServedTable + 'static>(&self, table: T) -> Result<(), StoreError> {
        let name: String = table.name().to_owned();
        validate_table_name(&name)?;
        let mut guard = self.tables.write().expect("server table registry poisoned");
        if guard.contains_key(&name) {
            return Err(StoreError::DuplicateTable(name));
        }
        if guard.len() >= MAX_MANIFEST_TABLES {
            return Err(StoreError::TooManyTables {
                max_tables: MAX_MANIFEST_TABLES,
            });
        }
        guard.insert(name, Arc::new(table));
        Ok(())
    }

    /// Builds an [`RpcManifest`] snapshot for all currently registered tables.
    ///
    /// Intentionally omits SMT roots so clients must supply `trusted_root`
    /// out-of-band from a verified block header.
    pub fn manifest(&self, ohttp_keys_path: &str, ohttp_gateway_path: &str) -> RpcManifest {
        let guard = self.tables.read().expect("server table registry poisoned");
        let tables = guard.values().map(|t| t.manifest_entry()).collect();
        RpcManifest {
            ohttp_keys_path: ohttp_keys_path.to_owned(),
            ohttp_gateway_path: ohttp_gateway_path.to_owned(),
            tables,
        }
    }

    /// Builds an [`axum::Router`] serving the `/pir/v1/*` HTTP and OHTTP endpoints.
    pub fn router(&self) -> Router {
        Router::new()
            .route("/pir/v1/manifest", get(handle_manifest))
            .route(
                "/pir/v1/tables/{name}/{table_epoch}/snapshots/{state_epoch}",
                get(handle_snapshot),
            )
            .route(
                "/pir/v1/tables/{name}/{table_epoch}/deltas/{range}",
                get(handle_deltas),
            )
            .route(
                "/pir/v1/tables/{name}/query",
                post(handle_query).layer(DefaultBodyLimit::max(MAX_WIRE_QUERY_BYTES)),
            )
            .route(PATH_OHTTP_KEYS, get(handle_ohttp_keys))
            .route(
                PATH_OHTTP_GATEWAY,
                post(handle_ohttp_gateway).layer(DefaultBodyLimit::max(MAX_OHTTP_REQUEST_BYTES)),
            )
            .with_state(self.clone())
    }

    /// Dispatches a raw `PSQ1` query body for `table_name` synchronously and
    /// returns `(status, headers, body)` as a reusable dispatch hook for HTTP
    /// handlers and higher-level transport wrappers.
    pub fn dispatch_query_bytes(
        &self,
        table_name: &str,
        body: &[u8],
    ) -> (StatusCode, HeaderMap, Vec<u8>) {
        let mut headers = no_store_headers();

        if validate_table_name(table_name).is_err() {
            return (
                StatusCode::BAD_REQUEST,
                headers,
                b"invalid table name".to_vec(),
            );
        }

        let query = match decode_subtree_query(body) {
            Ok(q) => q,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    headers,
                    format!("invalid query frame: {err}").into_bytes(),
                );
            }
        };

        let Some(table) = self.get_table(table_name) else {
            return (StatusCode::NOT_FOUND, headers, b"unknown table".to_vec());
        };

        match table.answer_query(&query) {
            Ok(answer) => match encode_subtree_answer(&answer) {
                Ok(encoded) => {
                    headers.insert(
                        CONTENT_TYPE,
                        HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
                    );
                    (StatusCode::OK, headers, encoded)
                }
                Err(err) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    headers,
                    format!("failed to encode answer: {err}").into_bytes(),
                ),
            },
            Err(QueryWindowError::InvalidQuery(msg)) => {
                (StatusCode::BAD_REQUEST, headers, msg.into_bytes())
            }
            Err(QueryWindowError::AheadOfServer {
                current_state_epoch,
            }) => {
                insert_u64_header(
                    &mut headers,
                    HEADER_CURRENT_STATE_EPOCH,
                    current_state_epoch,
                );
                (
                    StatusCode::CONFLICT,
                    headers,
                    b"requested state_epoch is ahead of server".to_vec(),
                )
            }
            Err(
                QueryWindowError::TableEpochMismatch {
                    current_table_epoch,
                    current_state_epoch,
                }
                | QueryWindowError::WindowExpired {
                    current_table_epoch,
                    current_state_epoch,
                },
            ) => {
                insert_u64_header(
                    &mut headers,
                    HEADER_CURRENT_TABLE_EPOCH,
                    current_table_epoch,
                );
                insert_u64_header(
                    &mut headers,
                    HEADER_CURRENT_STATE_EPOCH,
                    current_state_epoch,
                );
                (
                    StatusCode::GONE,
                    headers,
                    b"requested epoch is outside query window".to_vec(),
                )
            }
        }
    }

    fn get_table(&self, name: &str) -> Option<Arc<dyn ServedTable>> {
        let guard = self.tables.read().expect("server table registry poisoned");
        guard.get(name).cloned()
    }
}

async fn handle_manifest(State(server): State<PlinkoRpcServer>) -> Response {
    let result = tokio::task::spawn_blocking(move || {
        let (keys_path, gw_path) = if server.ohttp.is_some() {
            (PATH_OHTTP_KEYS, PATH_OHTTP_GATEWAY)
        } else {
            ("", "")
        };
        server.manifest(keys_path, gw_path).encode()
    })
    .await;
    match result {
        Ok(Ok(bytes)) => {
            let mut headers = no_store_headers();
            headers.insert(
                CONTENT_TYPE,
                HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
            );
            (StatusCode::OK, headers, bytes).into_response()
        }
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            no_store_headers(),
            format!("failed to encode manifest: {err}"),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            no_store_headers(),
            "manifest worker task failed",
        )
            .into_response(),
    }
}

async fn handle_snapshot(
    State(server): State<PlinkoRpcServer>,
    Path((name, table_epoch, state_epoch)): Path<(String, u64, u64)>,
) -> Response {
    if validate_table_name(&name).is_err() {
        return (
            StatusCode::BAD_REQUEST,
            no_store_headers(),
            "invalid table name",
        )
            .into_response();
    }
    let immutable_cache: bool = server.immutable_cache_headers;
    let lookup = tokio::task::spawn_blocking(move || {
        let table = server.get_table(&name)?;
        Some(table.snapshot(table_epoch, state_epoch))
    })
    .await;

    let snap: SnapshotPayload = match lookup {
        Ok(None) => {
            return (StatusCode::NOT_FOUND, no_store_headers(), "unknown table").into_response();
        }
        Ok(Some(None)) => {
            return (
                StatusCode::NOT_FOUND,
                no_store_headers(),
                "snapshot not found",
            )
                .into_response();
        }
        Ok(Some(Some(snap))) => snap,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                no_store_headers(),
                "snapshot worker task failed",
            )
                .into_response();
        }
    };

    let total_len: usize = snap.header.len().saturating_add(snap.database_len);
    let digest_hex: String = encode_hex_32(&snap.snapshot_digest);
    let mut etag_hasher = blake3::Hasher::new();
    etag_hasher.update(&snap.header);
    etag_hasher.update(&snap.snapshot_digest);
    let etag_val: String = format!("\"{}\"", encode_hex_32(etag_hasher.finalize().as_bytes()));
    let cache_control: &'static str = if immutable_cache {
        CACHE_CONTROL_IMMUTABLE
    } else {
        CACHE_CONTROL_BOUNDED
    };

    let mut headers = HeaderMap::new();
    headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
    );
    headers.insert(CACHE_CONTROL, HeaderValue::from_static(cache_control));
    if let Ok(etag_hv) = HeaderValue::from_str(&etag_val) {
        headers.insert(ETAG, etag_hv);
    }
    if let Ok(len_val) = HeaderValue::from_str(&total_len.to_string()) {
        headers.insert(CONTENT_LENGTH, len_val);
    }
    if let Ok(hex_val) = HeaderValue::from_str(&digest_hex) {
        headers.insert(HeaderName::from_static(HEADER_SNAPSHOT_DIGEST), hex_val);
    }

    let body = Body::new(SnapshotChunkBody::new(snap));
    (StatusCode::OK, headers, body).into_response()
}

async fn handle_deltas(
    State(server): State<PlinkoRpcServer>,
    Path((name, table_epoch, range)): Path<(String, u64, String)>,
) -> Response {
    if validate_table_name(&name).is_err() {
        return (
            StatusCode::BAD_REQUEST,
            no_store_headers(),
            "invalid table name",
        )
            .into_response();
    }
    let Some((from_epoch, to_epoch)) = parse_epoch_range(&range) else {
        return (
            StatusCode::BAD_REQUEST,
            no_store_headers(),
            "invalid delta range (expected {from}..{to})",
        )
            .into_response();
    };

    let immutable_cache: bool = server.immutable_cache_headers;
    let lookup = tokio::task::spawn_blocking(move || {
        let table = server.get_table(&name)?;
        let res = table
            .deltas_wire(table_epoch, from_epoch, to_epoch)
            .map(|bytes| {
                let etag: Option<String> = (from_epoch < to_epoch)
                    .then(|| format!("\"{}\"", encode_hex_32(blake3::hash(&bytes).as_bytes())));
                (bytes, etag)
            });
        Some(res)
    })
    .await;

    let res = match lookup {
        Ok(None) => {
            return (StatusCode::NOT_FOUND, no_store_headers(), "unknown table").into_response();
        }
        Ok(Some(res)) => res,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                no_store_headers(),
                "delta worker task failed",
            )
                .into_response();
        }
    };

    match res {
        Ok((bytes, etag)) => {
            let mut headers = HeaderMap::new();
            headers.insert(
                CONTENT_TYPE,
                HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
            );
            let cache_val = if from_epoch < to_epoch {
                if immutable_cache {
                    CACHE_CONTROL_IMMUTABLE
                } else {
                    CACHE_CONTROL_BOUNDED
                }
            } else {
                CACHE_CONTROL_NO_STORE
            };
            headers.insert(CACHE_CONTROL, HeaderValue::from_static(cache_val));
            if let Some(etag_val) = etag {
                if let Ok(etag_hv) = HeaderValue::from_str(&etag_val) {
                    headers.insert(ETAG, etag_hv);
                }
            }
            (StatusCode::OK, headers, bytes).into_response()
        }
        Err(DeltaLookupError::InvalidRange) => (
            StatusCode::BAD_REQUEST,
            no_store_headers(),
            "invalid delta range: from > to",
        )
            .into_response(),
        Err(DeltaLookupError::TooManyFrames) => (
            StatusCode::BAD_REQUEST,
            no_store_headers(),
            "requested delta range exceeds MAX_WIRE_DELTA_STREAM_FRAMES",
        )
            .into_response(),
        Err(DeltaLookupError::ResponseTooLarge { max_bytes }) => (
            StatusCode::PAYLOAD_TOO_LARGE,
            no_store_headers(),
            format!(
                "requested delta range exceeds {max_bytes}-byte PSD1 limit; request smaller epoch ranges"
            ),
        )
            .into_response(),
        Err(DeltaLookupError::TableEpochRetired {
            current_table_epoch,
            current_state_epoch,
        }) => {
            let mut headers = no_store_headers();
            insert_u64_header(
                &mut headers,
                HEADER_CURRENT_TABLE_EPOCH,
                current_table_epoch,
            );
            insert_u64_header(
                &mut headers,
                HEADER_CURRENT_STATE_EPOCH,
                current_state_epoch,
            );
            (
                StatusCode::GONE,
                headers,
                "requested table_epoch was retired by a rebuild",
            )
                .into_response()
        }
        Err(
            DeltaLookupError::TableEpochNotFound
            | DeltaLookupError::NotYetAvailable { .. }
            | DeltaLookupError::BoundaryNotFound,
        ) => (
            StatusCode::NOT_FOUND,
            no_store_headers(),
            "delta range not found",
        )
            .into_response(),
        Err(DeltaLookupError::Evicted {
            oldest_delta_from_epoch,
        }) => {
            let mut headers = no_store_headers();
            insert_u64_header(
                &mut headers,
                HEADER_OLDEST_DELTA_EPOCH,
                oldest_delta_from_epoch,
            );
            (
                StatusCode::GONE,
                headers,
                "requested delta range fell out of retention window",
            )
                .into_response()
        }
        Err(DeltaLookupError::Wire(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            no_store_headers(),
            format!("failed to encode delta stream: {err}"),
        )
            .into_response(),
    }
}

async fn handle_query(
    State(server): State<PlinkoRpcServer>,
    Path(name): Path<String>,
    body: Bytes,
) -> Response {
    match tokio::task::spawn_blocking(move || server.dispatch_query_bytes(&name, &body)).await {
        Ok((status, headers, resp_body)) => (status, headers, resp_body).into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            no_store_headers(),
            "query worker task failed",
        )
            .into_response(),
    }
}

async fn handle_ohttp_keys(State(server): State<PlinkoRpcServer>) -> Response {
    let Some(gateway) = server.ohttp.as_ref() else {
        return (
            StatusCode::NOT_FOUND,
            no_store_headers(),
            "OHTTP is not enabled on this server",
        )
            .into_response();
    };
    let mut headers = HeaderMap::new();
    headers.insert(
        CONTENT_TYPE,
        HeaderValue::from_static(MEDIA_TYPE_OHTTP_KEYS),
    );
    headers.insert(
        CACHE_CONTROL,
        HeaderValue::from_static(CACHE_CONTROL_OHTTP_KEYS),
    );
    (
        StatusCode::OK,
        headers,
        gateway.encoded_key_configs().to_vec(),
    )
        .into_response()
}

async fn handle_ohttp_gateway(
    State(server): State<PlinkoRpcServer>,
    req_headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(gateway) = server.ohttp.clone() else {
        return (
            StatusCode::NOT_FOUND,
            no_store_headers(),
            "OHTTP is not enabled on this server",
        )
            .into_response();
    };
    if !has_media_type(&req_headers, MEDIA_TYPE_OHTTP_REQ) {
        return (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            no_store_headers(),
            "expected Content-Type: message/ohttp-req",
        )
            .into_response();
    }
    let result =
        tokio::task::spawn_blocking(move || gateway.handle_encapsulated_request(&server, &body))
            .await;

    match result {
        Ok(Ok(enc_res)) => {
            let mut headers = no_store_headers();
            headers.insert(CONTENT_TYPE, HeaderValue::from_static(MEDIA_TYPE_OHTTP_RES));
            (StatusCode::OK, headers, enc_res).into_response()
        }
        Ok(Err(err)) => (
            StatusCode::BAD_REQUEST,
            no_store_headers(),
            format!("OHTTP gateway rejected request: {err}"),
        )
            .into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            no_store_headers(),
            "OHTTP gateway worker task failed",
        )
            .into_response(),
    }
}

fn no_store_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        CACHE_CONTROL,
        HeaderValue::from_static(CACHE_CONTROL_NO_STORE),
    );
    headers
}

fn parse_epoch_range(range: &str) -> Option<(u64, u64)> {
    let (from_s, to_s) = range.split_once("..")?;
    if from_s.is_empty()
        || to_s.is_empty()
        || !from_s.bytes().all(|b| b.is_ascii_digit())
        || !to_s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((from_s.parse::<u64>().ok()?, to_s.parse::<u64>().ok()?))
}

fn insert_u64_header(headers: &mut HeaderMap, name: &'static str, value: u64) {
    if let Ok(hv) = HeaderValue::from_str(&value.to_string()) {
        headers.insert(HeaderName::from_static(name), hv);
    }
}

fn encode_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Zero-copy streaming HTTP body yielding `PSS1` header bytes followed by
/// copy-on-write `256 KiB` `database.bin` pages directly from shared `Arc<[u8]>`.
struct SnapshotChunkBody {
    header: Option<Bytes>,
    pages: Arc<[Arc<[u8]>]>,
    page_idx: usize,
    remaining_db_bytes: usize,
}

impl SnapshotChunkBody {
    fn new(snap: SnapshotPayload) -> Self {
        Self {
            header: Some(Bytes::from_owner(snap.header)),
            pages: snap.pages,
            page_idx: 0,
            remaining_db_bytes: snap.database_len,
        }
    }

    fn remaining_bytes(&self) -> u64 {
        let hdr_len: usize = self.header.as_ref().map_or(0, Bytes::len);
        hdr_len.saturating_add(self.remaining_db_bytes) as u64
    }
}

impl HttpBody for SnapshotChunkBody {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if let Some(hdr) = self.header.take() {
            if !hdr.is_empty() {
                return Poll::Ready(Some(Ok(Frame::data(hdr))));
            }
        }
        while self.page_idx < self.pages.len() {
            let page: Arc<[u8]> = Arc::clone(&self.pages[self.page_idx]);
            self.page_idx += 1;
            if !page.is_empty() {
                self.remaining_db_bytes = self.remaining_db_bytes.saturating_sub(page.len());
                return Poll::Ready(Some(Ok(Frame::data(Bytes::from_owner(page)))));
            }
        }
        Poll::Ready(None)
    }

    fn is_end_stream(&self) -> bool {
        self.header.as_ref().is_none_or(Bytes::is_empty) && self.page_idx >= self.pages.len()
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.remaining_bytes())
    }
}
