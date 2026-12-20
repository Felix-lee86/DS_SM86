//! HTTP/SSE 서버 + `rust-embed` 내장 UI 서빙 스텁.
//!
//! Phase 0-1에서는 `/`, `/health`, `/metrics`, `/admin/events` 최소 엔드포인트만 제공한다.

use std::convert::Infallible;
use std::time::Duration;

use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use rust_embed::RustEmbed;
use tokio_stream::wrappers::IntervalStream;
use tokio_stream::StreamExt;

#[derive(RustEmbed)]
#[folder = "../../ui/"]
struct Assets;

async fn index() -> Response {
    match Assets::get("index.html") {
        Some(asset) => (
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            asset.data.into_owned(),
        )
            .into_response(),
        None => (StatusCode::NOT_FOUND, "index.html 없음").into_response(),
    }
}

async fn health() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        "{\"status\":\"ok\",\"stage\":\"phase-0-1-skeleton\",\"ready\":false}",
    )
}

async fn metrics() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        "# DS_SM86 Phase 0-1 skeleton\n\
         ds_sm86_up 1\n\
         ds_sm86_ready 0\n",
    )
}

async fn admin_events() -> Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>> {
    let ticker = tokio::time::interval(Duration::from_secs(1));
    let stream = IntervalStream::new(ticker)
        .map(|_| Ok(Event::default().data("{\"status\":\"stub\",\"ready\":false}")));
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn app() -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/admin/events", get(admin_events))
}

#[tokio::main]
async fn main() {
    let addr = "127.0.0.1:8096";
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("주소 바인딩 실패");
    eprintln!("DS_SM86 skeleton server listening on http://{addr}");
    axum::serve(listener, app())
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("서버 실행 실패");
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
