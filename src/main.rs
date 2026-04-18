use std::{
    env,
    net::{IpAddr, SocketAddr},
    sync::Arc,
};

use anyhow::{Context, Result, anyhow};
use axum::{
    Router,
    body::{Body, Bytes},
    extract::State,
    http::{
        HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Version,
        header::{ACCEPT_ENCODING, AUTHORIZATION, HOST},
    },
    response::{IntoResponse, Response},
    routing::{any, get},
};
use dotenvy::dotenv;
use hyper::body::to_bytes;
use hyper::{Client, Request, Server, Uri};
use hyper_tls::HttpsConnector;
use tokio::process::Command;
use tokio::sync::RwLock;
use tracing::{error, info};

#[derive(Clone)]
struct AppState {
    upstream: String,
    client: Client<HttpsConnector<hyper::client::HttpConnector>>,
    access_token: Arc<RwLock<Option<String>>>,
}

struct PreparedRequest {
    method: Method,
    version: Version,
    uri: Uri,
    headers: HeaderMap<HeaderValue>,
    body: Bytes,
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenv();
    init_tracing();

    let listen_addr: SocketAddr = env::var("LISTEN_ADDR")
        .unwrap_or_else(|_| "0.0.0.0:7865".to_string())
        .parse()
        .context("failed to parse LISTEN_ADDR")?;
    let upstream = build_upstream()?;
    let client = Client::builder().build(HttpsConnector::new());
    let access_token = Arc::new(RwLock::new(None));

    let app = Router::new()
        .route("/", get(health))
        .route("/*path", any(proxy))
        .with_state(AppState {
            upstream,
            client,
            access_token,
        });

    info!("listening on {}", listen_addr);

    Server::bind(&listen_addr)
        .serve(app.into_make_service())
        .await
        .context("server exited unexpectedly")?;

    Ok(())
}

fn build_upstream() -> Result<String> {
    let project_id = env::var("PROJECT_ID").context("missing PROJECT_ID in environment or .env")?;
    let location = env::var("VERTEX_LOCATION").unwrap_or_else(|_| "global".to_string());

    Ok(format!(
        "https://aiplatform.googleapis.com/v1beta1/projects/{project_id}/locations/{location}/endpoints/openapi"
    ))
}

fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "vertex_auto_auth=info,tower_http=info".into()),
        )
        .init();
}

async fn health() -> &'static str {
    "ok"
}

async fn proxy(State(state): State<AppState>, mut req: Request<Body>) -> Response {
    match rewrite_and_forward(&state, &mut req).await {
        Ok(resp) => resp,
        Err(err) => {
            error!("proxy request failed: {err:#}");
            (
                StatusCode::BAD_GATEWAY,
                format!("proxy request failed: {err}"),
            )
                .into_response()
        }
    }
}

async fn rewrite_and_forward(state: &AppState, req: &mut Request<Body>) -> Result<Response> {
    req.headers_mut()
        .insert(ACCEPT_ENCODING, HeaderValue::from_static("identity"));
    req.headers_mut().remove(HOST);
    req.headers_mut().remove("accept-encoding");

    let client_ip = req
        .headers()
        .get("x-forwarded-for")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(',').next())
        .map(str::trim)
        .unwrap_or("127.0.0.1")
        .parse()
        .context("failed to parse forwarded client IP")?;

    let prepared = prepare_request(req).await?;

    for attempt in 1..=3 {
        let token = get_access_token(state, attempt > 1).await?;
        let proxied_req = create_proxied_request(client_ip, &state.upstream, &prepared, &token)?;
        let proxied_uri = proxied_req.uri().clone();

        match state.client.request(proxied_req).await {
            Ok(response) => {
                if should_retry_status(response.status()) && attempt < 3 {
                    info!(
                        "upstream returned {}, refreshing access token and retrying attempt {}/3",
                        response.status(),
                        attempt + 1
                    );
                    invalidate_access_token(state).await;
                    continue;
                }

                return finalize_upstream_response(proxied_uri, response).await;
            }
            Err(err) => {
                if attempt < 3 {
                    info!(
                        "upstream request failed on attempt {}/3: {}, refreshing access token and retrying",
                        attempt, err
                    );
                    invalidate_access_token(state).await;
                    continue;
                }

                return Err(anyhow!("upstream proxy failed after 3 attempts: {err}"));
            }
        }
    }

    Err(anyhow!("upstream proxy exhausted retries"))
}

async fn fetch_access_token() -> Result<String> {
    let output = Command::new("gcloud")
        .args(["auth", "print-access-token"])
        .output()
        .await
        .context("failed to execute gcloud auth print-access-token")?;

    if !output.status.success() {
        return Err(anyhow!(
            "gcloud auth print-access-token failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let token = String::from_utf8(output.stdout).context("gcloud output was not valid UTF-8")?;
    let token = token.trim().to_string();
    if token.is_empty() {
        return Err(anyhow!("gcloud returned an empty access token"));
    }

    Ok(token)
}

fn create_proxied_request(
    client_ip: IpAddr,
    upstream: &str,
    prepared: &PreparedRequest,
    token: &str,
) -> Result<Request<Body>> {
    let bearer = HeaderValue::from_str(&format!("Bearer {token}"))
        .context("gcloud returned an invalid access token")?;
    let upstream_uri = forward_uri(upstream, &prepared.uri)?;
    let mut request = Request::builder()
        .method(prepared.method.clone())
        .uri(upstream_uri)
        .version(prepared.version)
        .body(Body::from(prepared.body.clone()))
        .context("failed to build proxied request")?;

    *request.headers_mut() = remove_hop_headers(&prepared.headers);
    request.headers_mut().insert(AUTHORIZATION, bearer);
    *request.headers_mut() = remove_hop_headers(request.headers());

    append_x_forwarded_for(request.headers_mut(), client_ip)?;

    Ok(request)
}

fn create_proxied_response(mut response: Response<Body>) -> Response<Body> {
    *response.headers_mut() = remove_hop_headers(response.headers());
    response
}

async fn finalize_upstream_response(
    upstream_uri: Uri,
    response: Response<Body>,
) -> Result<Response> {
    if response.status().is_success() {
        return Ok(create_proxied_response(response).into_response());
    }

    let (parts, body) = response.into_parts();
    let body_bytes = to_bytes(body)
        .await
        .context("failed to read upstream error response body")?;
    let body_preview = String::from_utf8_lossy(&body_bytes);

    error!(
        "upstream returned {} for {} with body: {}",
        parts.status, upstream_uri, body_preview
    );

    Ok(Response::from_parts(parts, Body::from(body_bytes)).into_response())
}

async fn maybe_rewrite_completions_path(req: &mut Request<Body>) -> Result<()> {
    if req.uri().path() != "/v1/completions" && req.uri().path() != "/completions" {
        return Ok(());
    }

    let (mut parts, body) = std::mem::replace(req, Request::new(Body::empty())).into_parts();
    let body_bytes = to_bytes(body)
        .await
        .context("failed to inspect request body for path rewrite")?;

    if looks_like_chat_completions(&body_bytes) {
        let new_uri = rewrite_path_only(parts.uri.clone(), "/chat/completions")
            .context("failed to rewrite completions path")?;
        parts.uri = new_uri;
    }

    *req = Request::from_parts(parts, Body::from(body_bytes));
    Ok(())
}

async fn prepare_request(req: &mut Request<Body>) -> Result<PreparedRequest> {
    maybe_rewrite_completions_path(req).await?;

    let request = std::mem::replace(req, Request::new(Body::empty()));
    let (parts, body) = request.into_parts();
    let body = to_bytes(body)
        .await
        .context("failed to buffer request body for retry support")?;

    Ok(PreparedRequest {
        method: parts.method,
        version: parts.version,
        uri: parts.uri,
        headers: parts.headers,
        body,
    })
}

fn looks_like_chat_completions(body: &Bytes) -> bool {
    let text = String::from_utf8_lossy(body);
    text.contains("\"messages\"")
}

fn rewrite_path_only(uri: Uri, new_path: &str) -> Result<Uri> {
    let mut parts = uri.into_parts();
    let path_and_query = match parts.path_and_query {
        Some(current) => {
            let query = current
                .query()
                .map(|query| format!("?{query}"))
                .unwrap_or_default();
            format!("{new_path}{query}")
        }
        None => new_path.to_string(),
    };

    parts.path_and_query = Some(
        path_and_query
            .parse()
            .context("failed to parse rewritten path and query")?,
    );

    Uri::from_parts(parts).context("failed to rebuild rewritten URI")
}

fn forward_uri(upstream: &str, uri: &Uri) -> Result<Uri> {
    let normalized_path = normalize_openai_path(uri.path());
    let path_and_query = match uri.query() {
        Some(query) => format!("{normalized_path}?{query}"),
        None => normalized_path.to_string(),
    };

    format!("{upstream}{path_and_query}")
        .parse()
        .context("failed to build upstream URI")
}

fn normalize_openai_path(path: &str) -> &str {
    match path.strip_prefix("/v1").unwrap_or(path) {
        "/completions" => "/chat/completions",
        normalized => normalized,
    }
}

fn append_x_forwarded_for(headers: &mut HeaderMap<HeaderValue>, client_ip: IpAddr) -> Result<()> {
    static X_FORWARDED_FOR: HeaderName = HeaderName::from_static("x-forwarded-for");

    match headers.get(&X_FORWARDED_FOR) {
        Some(existing) => {
            let forwarded = format!("{}, {}", existing.to_str()?, client_ip);
            headers.insert(
                X_FORWARDED_FOR.clone(),
                HeaderValue::from_str(&forwarded).context("invalid x-forwarded-for header")?,
            );
        }
        None => {
            headers.insert(
                X_FORWARDED_FOR.clone(),
                HeaderValue::from_str(&client_ip.to_string())
                    .context("invalid client IP header")?,
            );
        }
    }

    Ok(())
}

fn remove_hop_headers(headers: &HeaderMap<HeaderValue>) -> HeaderMap<HeaderValue> {
    let mut filtered = HeaderMap::new();

    for (name, value) in headers.iter() {
        if !is_hop_header(name) {
            filtered.insert(name.clone(), value.clone());
        }
    }

    filtered
}

fn is_hop_header(name: &HeaderName) -> bool {
    matches!(
        name.as_str().to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

async fn get_access_token(state: &AppState, force_refresh: bool) -> Result<String> {
    if !force_refresh {
        let cached = state.access_token.read().await.clone();
        if let Some(token) = cached {
            return Ok(token);
        }
    }

    let token = fetch_access_token().await?;
    *state.access_token.write().await = Some(token.clone());
    Ok(token)
}

async fn invalidate_access_token(state: &AppState) {
    *state.access_token.write().await = None;
}

fn should_retry_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::UNAUTHORIZED
            | StatusCode::FORBIDDEN
            | StatusCode::TOO_MANY_REQUESTS
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}
