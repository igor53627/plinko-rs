//! Pure-Rust RFC 9458 Oblivious HTTP (OHTTP) gateway and RFC 9292 Binary HTTP
//! (BHTTP) framing for `plinko-rpc` online PIR queries.
//!
//! Only `POST /pir/v1/tables/{name}/query` is dispatched through the gateway.
//! Identifying HTTP headers (`User-Agent`, `Cookie`, `Authorization`, request
//! IDs, forwarding headers, etc.) are never emitted by the client and are
//! stripped by the gateway before dispatch.

use crate::server::{PlinkoRpcServer, HEADER_CURRENT_STATE_EPOCH, HEADER_CURRENT_TABLE_EPOCH};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use bhttp::{Message as BhttpMessage, Mode as BhttpMode, StatusCode as BhttpStatusCode};
use ohttp::hpke::{Aead, Kdf, Kem};
use ohttp::{ClientRequest, ClientResponse, KeyConfig, Server as OhttpServer, SymmetricSuite};
use plinko::subtree::wire::{validate_table_name, MAX_WIRE_QUERY_BYTES};
use std::error::Error;
use std::fmt;
use std::io::Cursor;
use std::sync::Arc;

/// RFC 9458 media type for `GET /pir/v1/ohttp-keys`.
pub const MEDIA_TYPE_OHTTP_KEYS: &str = "application/ohttp-keys";
/// RFC 9458 media type for encapsulated OHTTP requests (`POST /pir/v1/ohttp`).
pub const MEDIA_TYPE_OHTTP_REQ: &str = "message/ohttp-req";
/// RFC 9458 media type for encapsulated OHTTP responses (`POST /pir/v1/ohttp`).
pub const MEDIA_TYPE_OHTTP_RES: &str = "message/ohttp-res";

/// Default HTTP path serving RFC 9458 `application/ohttp-keys`.
pub const PATH_OHTTP_KEYS: &str = "/pir/v1/ohttp-keys";
/// Default HTTP path accepting RFC 9458 `message/ohttp-req` POSTs.
pub const PATH_OHTTP_GATEWAY: &str = "/pir/v1/ohttp";

/// Maximum outer `message/ohttp-req` body size accepted by the gateway
/// (`MAX_WIRE_QUERY_BYTES + 64 KiB` for HPKE/BHTTP overhead).
pub const MAX_OHTTP_REQUEST_BYTES: usize = MAX_WIRE_QUERY_BYTES + 64 * 1024;

/// Default canonical `:authority` placed inside client BHTTP requests so no
/// client-local hostname or relay address leaks inside the inner message.
pub const DEFAULT_BHTTP_AUTHORITY: &str = "plinko-rpc";

const ALLOWED_BHTTP_REQUEST_HEADERS: &[&[u8]] = &[b"content-type"];
const ALLOWED_BHTTP_RESPONSE_HEADERS: &[&str] = &[
    "content-type",
    "cache-control",
    HEADER_CURRENT_TABLE_EPOCH,
    HEADER_CURRENT_STATE_EPOCH,
];

/// Errors produced by OHTTP key setup, encapsulation, decapsulation, or BHTTP framing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OhttpError {
    /// Underlying RFC 9458 HPKE / OHTTP library error.
    Ohttp(String),
    /// Underlying RFC 9292 BHTTP encoding or decoding error.
    Bhttp(String),
    /// Invalid route, table name, or encapsulated HTTP status code.
    InvalidMessage(String),
    /// Fetched `application/ohttp-keys` bytes did not match the caller-supplied
    /// out-of-band BLAKE3 digest (RFC 9458 key-consistency / anti-key-targeting check).
    KeyDigestMismatch {
        /// Expected BLAKE3 digest supplied out-of-band.
        expected: [u8; 32],
        /// Observed BLAKE3 digest of fetched `application/ohttp-keys` bytes.
        got: [u8; 32],
    },
}

impl fmt::Display for OhttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ohttp(msg) => write!(f, "OHTTP error: {msg}"),
            Self::Bhttp(msg) => write!(f, "BHTTP error: {msg}"),
            Self::InvalidMessage(msg) => write!(f, "invalid OHTTP inner message: {msg}"),
            Self::KeyDigestMismatch { expected, got } => write!(
                f,
                "fetched OHTTP key config digest mismatch (expected {:02x?}, got {:02x?})",
                &expected[..4],
                &got[..4]
            ),
        }
    }
}

impl Error for OhttpError {}

/// Decapsulated, header-sanitized BHTTP request extracted by the gateway.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedBhttpRequest {
    /// HTTP method bytes (for example `b"POST"`).
    pub method: Vec<u8>,
    /// HTTP path bytes (for example `b"/pir/v1/tables/accounts/query"`).
    pub path: Vec<u8>,
    /// Strictly allowlisted request headers (identifying headers stripped).
    pub headers: Vec<(Vec<u8>, Vec<u8>)>,
    /// Request body bytes (`PSQ1` frame for PIR queries).
    pub body: Vec<u8>,
}

/// Decoded inner BHTTP response received by an OHTTP client.
#[derive(Debug, Clone)]
pub struct DecapsulatedQueryResponse {
    /// Inner HTTP status code (`200`, `400`, `404`, `409`, `410`, ...).
    pub status: StatusCode,
    /// Protocol headers carried inside the encrypted BHTTP response.
    pub headers: HeaderMap,
    /// Inner response payload bytes (`PSA1` frame on `200 OK`).
    pub body: Vec<u8>,
}

/// Pure-Rust RFC 9458 OHTTP gateway state attached to a [`PlinkoRpcServer`].
#[derive(Clone)]
pub struct OhttpGateway {
    server: Arc<OhttpServer>,
    encoded_key_configs: Arc<[u8]>,
}

impl OhttpGateway {
    /// Generates a fresh random X25519 + HKDF-SHA256 + (AES-128-GCM,
    /// ChaCha20Poly1305) OHTTP gateway key configuration.
    pub fn generate(key_id: u8) -> Result<Self, OhttpError> {
        let config = KeyConfig::new(key_id, Kem::X25519Sha256, default_symmetric_suites())
            .map_err(|e| OhttpError::Ohttp(e.to_string()))?;
        Self::from_key_config(config)
    }

    /// Deterministically derives an X25519 OHTTP gateway key configuration from
    /// secret input keying material (`ikm`, at least 32 bytes recommended).
    pub fn derive(key_id: u8, ikm: &[u8]) -> Result<Self, OhttpError> {
        let config = KeyConfig::derive(key_id, Kem::X25519Sha256, default_symmetric_suites(), ikm)
            .map_err(|e| OhttpError::Ohttp(e.to_string()))?;
        Self::from_key_config(config)
    }

    /// Wraps an explicit `ohttp::KeyConfig` into an [`OhttpGateway`].
    pub fn from_key_config(config: KeyConfig) -> Result<Self, OhttpError> {
        let encoded_list: Vec<u8> =
            KeyConfig::encode_list(&[&config]).map_err(|e| OhttpError::Ohttp(e.to_string()))?;
        let server = OhttpServer::new(config).map_err(|e| OhttpError::Ohttp(e.to_string()))?;
        Ok(Self {
            server: Arc::new(server),
            encoded_key_configs: Arc::from(encoded_list),
        })
    }

    /// Returns the RFC 9458 `application/ohttp-keys` encoded key config list
    /// suitable for publishing at `GET /pir/v1/ohttp-keys` or pinning in clients.
    pub fn encoded_key_configs(&self) -> &[u8] {
        &self.encoded_key_configs
    }

    /// Decapsulates an RFC 9458 `message/ohttp-req`, strips all identifying
    /// BHTTP headers, dispatches `POST /pir/v1/tables/{name}/query` against
    /// `rpc_server`, and returns the encrypted `message/ohttp-res` bytes.
    pub fn handle_encapsulated_request(
        &self,
        rpc_server: &PlinkoRpcServer,
        enc_request: &[u8],
    ) -> Result<Vec<u8>, OhttpError> {
        if enc_request.len() > MAX_OHTTP_REQUEST_BYTES {
            return Err(OhttpError::InvalidMessage(
                "OHTTP request exceeds MAX_OHTTP_REQUEST_BYTES".to_owned(),
            ));
        }

        let (plaintext_bhttp, server_resp) = self
            .server
            .decapsulate(enc_request)
            .map_err(|e| OhttpError::Ohttp(e.to_string()))?;

        let (inner_status, inner_headers, inner_body) =
            match decode_and_sanitize_bhttp_request_with_status(&plaintext_bhttp) {
                Ok(sanitized) => dispatch_sanitized_bhttp_query(rpc_server, &sanitized),
                Err((status, msg)) => (status, no_store_headers(), msg.into_bytes()),
            };

        let bhttp_resp: Vec<u8> = encode_bhttp_response(inner_status, &inner_headers, &inner_body)?;
        server_resp
            .encapsulate(&bhttp_resp)
            .map_err(|e| OhttpError::Ohttp(e.to_string()))
    }
}

/// Encapsulates a `PSQ1` PIR query for `table_name` inside a minimal BHTTP
/// `POST /pir/v1/tables/{table_name}/query` message with zero identifying
/// headers, encrypted under `encoded_key_configs` (`application/ohttp-keys`).
pub fn encapsulate_query_request(
    encoded_key_configs: &[u8],
    table_name: &str,
    psq1_body: &[u8],
) -> Result<(Vec<u8>, ClientResponse), OhttpError> {
    validate_table_name(table_name).map_err(|e| OhttpError::InvalidMessage(e.to_string()))?;
    let bhttp_req: Vec<u8> = encode_minimal_bhttp_query_request(table_name, psq1_body)?;
    let client_req = ClientRequest::from_encoded_config_list(encoded_key_configs)
        .map_err(|e| OhttpError::Ohttp(e.to_string()))?;
    client_req
        .encapsulate(&bhttp_req)
        .map_err(|e| OhttpError::Ohttp(e.to_string()))
}

/// Decapsulates an RFC 9458 `message/ohttp-res` payload and parses its inner
/// BHTTP response.
pub fn decapsulate_query_response(
    client_resp: ClientResponse,
    enc_response: &[u8],
) -> Result<DecapsulatedQueryResponse, OhttpError> {
    let plaintext_bhttp: Vec<u8> = client_resp
        .decapsulate(enc_response)
        .map_err(|e| OhttpError::Ohttp(e.to_string()))?;
    decode_bhttp_response(&plaintext_bhttp)
}

/// Encodes a minimal RFC 9292 BHTTP request targeting
/// `POST /pir/v1/tables/{table_name}/query` with only `content-type: application/octet-stream`
/// and zero identifying headers (`User-Agent`, `Cookie`, `Authorization`, etc.).
pub fn encode_minimal_bhttp_query_request(
    table_name: &str,
    psq1_body: &[u8],
) -> Result<Vec<u8>, OhttpError> {
    validate_table_name(table_name).map_err(|e| OhttpError::InvalidMessage(e.to_string()))?;
    let path: String = format!("/pir/v1/tables/{table_name}/query");
    let mut msg = BhttpMessage::request(
        b"POST".to_vec(),
        b"https".to_vec(),
        DEFAULT_BHTTP_AUTHORITY.as_bytes().to_vec(),
        path.into_bytes(),
    );
    msg.put_header(b"content-type", b"application/octet-stream");
    msg.write_content(psq1_body);
    let mut out = Vec::with_capacity(psq1_body.len() + 128);
    msg.write_bhttp(BhttpMode::KnownLength, &mut out)
        .map_err(|e| OhttpError::Bhttp(e.to_string()))?;
    Ok(out)
}

/// Parses a BHTTP request frame, rejects `Expect` headers per RFC 9458 Section 5.1,
/// and strips every header not in the strict request allowlist (`content-type`),
/// removing `User-Agent`, `Cookie`, `Authorization`, request IDs, and forwarding
/// headers.
pub fn decode_and_sanitize_bhttp_request(bytes: &[u8]) -> Result<SanitizedBhttpRequest, String> {
    decode_and_sanitize_bhttp_request_with_status(bytes).map_err(|(_, msg)| msg)
}

fn decode_and_sanitize_bhttp_request_with_status(
    bytes: &[u8],
) -> Result<SanitizedBhttpRequest, (StatusCode, String)> {
    let mut cursor = Cursor::new(bytes);
    let msg = BhttpMessage::read_bhttp(&mut cursor).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid BHTTP request: {e}"),
        )
    })?;
    if !msg.control().is_request() {
        return Err((
            StatusCode::BAD_REQUEST,
            "expected BHTTP request message".to_owned(),
        ));
    }
    let method: Vec<u8> = msg
        .control()
        .method()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "missing BHTTP method".to_owned()))?
        .to_vec();
    let path: Vec<u8> = msg
        .control()
        .path()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "missing BHTTP path".to_owned()))?
        .to_vec();

    let mut headers: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for field in msg.header().fields() {
        let lower_name: Vec<u8> = field.name().iter().map(u8::to_ascii_lowercase).collect();
        if lower_name == b"expect" {
            return Err((
                StatusCode::EXPECTATION_FAILED,
                "Expect header is not supported in encapsulated OHTTP requests (RFC 9458 Section 5.1)"
                    .to_owned(),
            ));
        }
        if ALLOWED_BHTTP_REQUEST_HEADERS.contains(&lower_name.as_slice()) {
            headers.push((lower_name, field.value().to_vec()));
        }
    }

    Ok(SanitizedBhttpRequest {
        method,
        path,
        headers,
        body: msg.content().to_vec(),
    })
}

fn dispatch_sanitized_bhttp_query(
    rpc_server: &PlinkoRpcServer,
    req: &SanitizedBhttpRequest,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    if req.method != b"POST" {
        return (
            StatusCode::METHOD_NOT_ALLOWED,
            no_store_headers(),
            b"OHTTP gateway only allows POST".to_vec(),
        );
    }
    let Ok(path_str) = std::str::from_utf8(&req.path) else {
        return (
            StatusCode::BAD_REQUEST,
            no_store_headers(),
            b"non-UTF8 BHTTP path".to_vec(),
        );
    };
    let Some(table_name) = parse_query_table_path(path_str) else {
        return (
            StatusCode::NOT_FOUND,
            no_store_headers(),
            b"OHTTP gateway only serves /pir/v1/tables/{name}/query".to_vec(),
        );
    };
    rpc_server.dispatch_query_bytes(table_name, &req.body)
}

fn parse_query_table_path(path: &str) -> Option<&str> {
    let rest: &str = path.strip_prefix("/pir/v1/tables/")?;
    let name: &str = rest.strip_suffix("/query")?;
    validate_table_name(name).ok()?;
    Some(name)
}

fn encode_bhttp_response(
    status: StatusCode,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<Vec<u8>, OhttpError> {
    let bhttp_status =
        BhttpStatusCode::try_from(status.as_u16()).map_err(|e| OhttpError::Bhttp(e.to_string()))?;
    let mut msg = BhttpMessage::response(bhttp_status);
    for (name, val) in headers {
        let lower = name.as_str();
        if ALLOWED_BHTTP_RESPONSE_HEADERS.contains(&lower) {
            msg.put_header(lower.as_bytes(), val.as_bytes());
        }
    }
    msg.write_content(body);
    let mut out = Vec::with_capacity(body.len() + 128);
    msg.write_bhttp(BhttpMode::KnownLength, &mut out)
        .map_err(|e| OhttpError::Bhttp(e.to_string()))?;
    Ok(out)
}

fn decode_bhttp_response(bytes: &[u8]) -> Result<DecapsulatedQueryResponse, OhttpError> {
    let mut cursor = Cursor::new(bytes);
    let msg =
        BhttpMessage::read_bhttp(&mut cursor).map_err(|e| OhttpError::Bhttp(e.to_string()))?;
    if msg.control().is_request() {
        return Err(OhttpError::InvalidMessage(
            "expected BHTTP response, got request".to_owned(),
        ));
    }
    let status_u16: u16 = msg
        .control()
        .status()
        .ok_or_else(|| OhttpError::InvalidMessage("missing BHTTP status".to_owned()))?
        .code();
    let status = StatusCode::from_u16(status_u16)
        .map_err(|e| OhttpError::InvalidMessage(format!("invalid status {status_u16}: {e}")))?;

    let mut headers = HeaderMap::new();
    for field in msg.header().fields() {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(field.name()),
            HeaderValue::from_bytes(field.value()),
        ) {
            headers.append(name, val);
        }
    }

    Ok(DecapsulatedQueryResponse {
        status,
        headers,
        body: msg.content().to_vec(),
    })
}

fn default_symmetric_suites() -> Vec<SymmetricSuite> {
    vec![
        SymmetricSuite::new(Kdf::HkdfSha256, Aead::Aes128Gcm),
        SymmetricSuite::new(Kdf::HkdfSha256, Aead::ChaCha20Poly1305),
    ]
}

fn no_store_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers
}

/// Checks whether a `Content-Type` header has `expected_media_type` (ignoring
/// optional RFC 9110 parameters after `;`).
pub(crate) fn has_media_type(headers: &HeaderMap, expected_media_type: &str) -> bool {
    let Some(raw) = headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let media_type = raw.split(';').next().unwrap_or("").trim();
    media_type.eq_ignore_ascii_case(expected_media_type)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bhttp_client_emits_only_content_type_and_gateway_strips_identifying_headers() {
        let minimal = encode_minimal_bhttp_query_request("accounts", b"payload").unwrap();
        let decoded = decode_and_sanitize_bhttp_request(&minimal).unwrap();
        assert_eq!(decoded.method, b"POST");
        assert_eq!(decoded.path, b"/pir/v1/tables/accounts/query");
        assert_eq!(
            decoded.headers,
            vec![(
                b"content-type".to_vec(),
                b"application/octet-stream".to_vec()
            )]
        );
        assert_eq!(decoded.body, b"payload");

        // Build an adversarial BHTTP request carrying identifying headers.
        let mut noisy = BhttpMessage::request(
            b"POST".to_vec(),
            b"https".to_vec(),
            b"evil.example".to_vec(),
            b"/pir/v1/tables/accounts/query".to_vec(),
        );
        noisy.put_header(b"Content-Type", b"application/octet-stream");
        noisy.put_header(b"User-Agent", b"TrackerBrowser/9.0");
        noisy.put_header(b"Cookie", b"session=secret-cookie");
        noisy.put_header(b"Authorization", b"Bearer top-secret");
        noisy.put_header(b"X-Request-Id", b"req-12345");
        noisy.put_header(b"X-Forwarded-For", b"203.0.113.7");
        noisy.write_content(b"psq1-bytes");
        let mut raw = Vec::new();
        noisy.write_bhttp(BhttpMode::KnownLength, &mut raw).unwrap();

        let sanitized = decode_and_sanitize_bhttp_request(&raw).unwrap();
        assert_eq!(
            sanitized.headers,
            vec![(
                b"content-type".to_vec(),
                b"application/octet-stream".to_vec()
            )]
        );
        assert_eq!(sanitized.body, b"psq1-bytes");
    }

    #[test]
    fn ohttp_gateway_rejects_non_query_routes_and_non_post_methods() {
        let gateway = OhttpGateway::derive(7, &[0x42u8; 32]).unwrap();
        let server = PlinkoRpcServer::new();

        // Attempt GET /pir/v1/manifest over OHTTP -> inner 405 Method Not Allowed.
        let get_manifest = BhttpMessage::request(
            b"GET".to_vec(),
            b"https".to_vec(),
            b"plinko-rpc".to_vec(),
            b"/pir/v1/manifest".to_vec(),
        );
        let mut bhttp_bytes = Vec::new();
        get_manifest
            .write_bhttp(BhttpMode::KnownLength, &mut bhttp_bytes)
            .unwrap();
        let client_req =
            ClientRequest::from_encoded_config_list(gateway.encoded_key_configs()).unwrap();
        let (enc_req, client_resp) = client_req.encapsulate(&bhttp_bytes).unwrap();
        let enc_res = gateway
            .handle_encapsulated_request(&server, &enc_req)
            .unwrap();
        let inner = decapsulate_query_response(client_resp, &enc_res).unwrap();
        assert_eq!(inner.status, StatusCode::METHOD_NOT_ALLOWED);

        // Attempt POST /pir/v1/manifest over OHTTP -> inner 404 Not Found.
        let post_manifest = BhttpMessage::request(
            b"POST".to_vec(),
            b"https".to_vec(),
            b"plinko-rpc".to_vec(),
            b"/pir/v1/manifest".to_vec(),
        );
        bhttp_bytes.clear();
        post_manifest
            .write_bhttp(BhttpMode::KnownLength, &mut bhttp_bytes)
            .unwrap();
        let client_req =
            ClientRequest::from_encoded_config_list(gateway.encoded_key_configs()).unwrap();
        let (enc_req, client_resp) = client_req.encapsulate(&bhttp_bytes).unwrap();
        let enc_res = gateway
            .handle_encapsulated_request(&server, &enc_req)
            .unwrap();
        let inner = decapsulate_query_response(client_resp, &enc_res).unwrap();
        assert_eq!(inner.status, StatusCode::NOT_FOUND);
    }

    #[test]
    fn ohttp_gateway_rejects_expect_100_continue_with_417() {
        let gateway = OhttpGateway::derive(9, &[0x24u8; 32]).unwrap();
        let server = PlinkoRpcServer::new();

        let mut req = BhttpMessage::request(
            b"POST".to_vec(),
            b"https".to_vec(),
            b"plinko-rpc".to_vec(),
            b"/pir/v1/tables/accounts/query".to_vec(),
        );
        req.put_header(b"Content-Type", b"application/octet-stream");
        req.put_header(b"Expect", b"100-continue");
        req.write_content(b"psq1-bytes");
        let mut bhttp_bytes = Vec::new();
        req.write_bhttp(BhttpMode::KnownLength, &mut bhttp_bytes)
            .unwrap();

        assert!(decode_and_sanitize_bhttp_request(&bhttp_bytes).is_err());

        let client_req =
            ClientRequest::from_encoded_config_list(gateway.encoded_key_configs()).unwrap();
        let (enc_req, client_resp) = client_req.encapsulate(&bhttp_bytes).unwrap();
        let enc_res = gateway
            .handle_encapsulated_request(&server, &enc_req)
            .unwrap();
        let inner = decapsulate_query_response(client_resp, &enc_res).unwrap();
        assert_eq!(inner.status, StatusCode::EXPECTATION_FAILED);
    }
}
