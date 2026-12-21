use std::io::Cursor;

use axum::{
    body::{Body, to_bytes},
    http::{Method, Request},
};
use futures::StreamExt;
use koharu_pipeline::{Progress, Stage};
use koharu_scene::EntityId;
use serde_json::Value;
use tower::ServiceExt;

use super::*;
use crate::jobs::{Failure, StageProgress};

fn engines() -> Engines {
    Engines {
        providers: ProvidersConfig::default(),
        default: vec![Provider::GoogleWeb],
    }
}

async fn request(app: &Router, method: Method, uri: &str) -> Response {
    app.clone()
        .oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
}

async fn json(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap()
}

fn png() -> Vec<u8> {
    let mut png = Cursor::new(Vec::new());
    image::DynamicImage::new_rgba8(2, 2)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    png.into_inner()
}

async fn upload(app: &Router, image: &[u8]) -> Response {
    let mut body = b"--page\r\nContent-Disposition: form-data; name=\"image\"; filename=\"page.png\"\r\nContent-Type: image/png\r\n\r\n".to_vec();
    body.extend_from_slice(image);
    body.extend_from_slice(b"\r\n--page\r\nContent-Disposition: form-data; name=\"target_language\"\r\n\r\nja\r\n--page\r\nContent-Disposition: form-data; name=\"instructions\"\r\n\r\nKeep character names\r\n--page--\r\n");
    app.clone()
        .oneshot(
            Request::post("/translations")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=page")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap()
}

async fn submit_page(app: &Router, image: &[u8]) -> String {
    let response = upload(app, image).await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let location = response.headers()[header::LOCATION]
        .to_str()
        .unwrap()
        .to_owned();
    let status = json(response).await;
    assert_eq!(
        location,
        format!("/translations/{}", status["id"].as_str().unwrap())
    );
    assert_eq!(status["status"], "queued");
    location
}

#[tokio::test]
async fn progress_and_result_are_available_across_connections() {
    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs, engines());
    let png = png();
    let location = submit_page(&app, &png).await;
    let events = format!("{location}/events");
    let result = format!("{location}/result");
    assert_eq!(
        request(&app, Method::GET, &result).await.status(),
        StatusCode::CONFLICT
    );

    let mut first = request(&app, Method::GET, &events)
        .await
        .into_body()
        .into_data_stream();
    let frame = first.next().await.unwrap().unwrap();
    assert!(frame.starts_with(b"event: snapshot\n"));
    assert!(
        std::str::from_utf8(&frame)
            .unwrap()
            .contains("\"status\":\"queued\"")
    );

    let job = queue.recv().await.unwrap();
    let input = job.start().unwrap();
    assert_eq!(input.language, Language::Japanese);
    assert_eq!(input.instructions.as_deref(), Some("Keep character names"));
    assert_eq!(input.engines, None);
    assert_eq!(input.source.as_ref(), png);

    job.progress(
        StageProgress::from_event(Progress::Finished {
            page: EntityId::new(),
            stage: Stage::Detection,
            model: "detector".to_owned(),
            elapsed: std::time::Duration::from_millis(30),
        })
        .unwrap(),
    );
    let frame = first.next().await.unwrap().unwrap();
    assert!(frame.starts_with(b"event: progress\n"));
    assert!(
        std::str::from_utf8(&frame)
            .unwrap()
            .contains("\"elapsed_ms\":30")
    );
    drop(first);

    let status = json(request(&app, Method::GET, &location).await).await;
    assert_eq!(status["status"], "running");
    assert_eq!(status["completed"], 1);
    assert_eq!(status["stages"][0]["elapsed_ms"], 30);

    let mut reconnected = request(&app, Method::GET, &events)
        .await
        .into_body()
        .into_data_stream();
    let frame = reconnected.next().await.unwrap().unwrap();
    assert!(frame.starts_with(b"event: snapshot\n"));
    assert!(
        std::str::from_utf8(&frame)
            .unwrap()
            .contains("\"completed\":1")
    );
    job.finish(Ok(Some(Bytes::copy_from_slice(&png))));
    let frame = reconnected.next().await.unwrap().unwrap();
    assert!(frame.starts_with(b"event: completed\n"));
    assert!(reconnected.next().await.is_none());

    let status = json(request(&app, Method::GET, &location).await).await;
    assert_eq!(status["result_url"], result);
    let response = request(&app, Method::GET, &result).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], "image/png");
    assert_eq!(
        to_bytes(response.into_body(), usize::MAX).await.unwrap(),
        png
    );

    let mut terminal = request(&app, Method::GET, &events)
        .await
        .into_body()
        .into_data_stream();
    let frame = terminal.next().await.unwrap().unwrap();
    assert!(frame.starts_with(b"event: snapshot\n"));
    assert!(
        std::str::from_utf8(&frame)
            .unwrap()
            .contains("\"status\":\"completed\"")
    );
    assert!(terminal.next().await.is_none());
}

#[tokio::test]
async fn shutdown_cancels_jobs_and_closes_active_events() {
    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs.clone(), engines());
    let png = png();
    let running = submit_page(&app, &png).await;
    let queued = submit_page(&app, &png).await;

    let mut events = request(&app, Method::GET, &format!("{running}/events"))
        .await
        .into_body()
        .into_data_stream();
    assert!(
        events
            .next()
            .await
            .unwrap()
            .unwrap()
            .starts_with(b"event: snapshot\n")
    );

    let first = queue.recv().await.unwrap();
    assert!(first.start().is_some());
    let second = queue.recv().await.unwrap();
    jobs.shutdown();

    assert_eq!(first.snapshot().status, crate::jobs::Status::Cancelling);
    assert_eq!(second.snapshot().status, crate::jobs::Status::Cancelled);
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(1), events.next())
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(
        upload(&app, &png).await.status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        json(request(&app, Method::GET, &queued).await).await["status"],
        "cancelled"
    );
}

#[tokio::test]
async fn cancels_queued_and_running_jobs_independently() {
    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs, engines());
    let png = png();
    let running = submit_page(&app, &png).await;
    let queued = submit_page(&app, &png).await;
    assert_ne!(running, queued);

    let first = queue.recv().await.unwrap();
    assert!(first.start().is_some());
    let cancel = |location: &str| format!("{location}/cancel");
    let response = request(&app, Method::POST, &cancel(&queued)).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json(response).await["status"], "cancelled");
    assert!(queue.recv().await.unwrap().start().is_none());

    let response = request(&app, Method::POST, &cancel(&running)).await;
    assert_eq!(json(response).await["status"], "cancelling");
    // The supervisor starts listening only after it finishes sending the page.
    tokio::time::timeout(std::time::Duration::from_secs(1), first.cancelled())
        .await
        .unwrap();
    first.finish(Ok(Some(Bytes::from(png))));
    assert_eq!(
        json(request(&app, Method::GET, &running).await).await["status"],
        "cancelled"
    );
    assert_eq!(
        request(&app, Method::GET, &format!("{running}/result"))
            .await
            .status(),
        StatusCode::CONFLICT
    );
}

#[tokio::test]
async fn serves_openapi_and_reports_failures() {
    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs, engines());
    let spec = json(request(&app, Method::GET, "/openapi.json").await).await;
    let paths = spec["paths"].as_object().unwrap();
    assert_eq!(paths.len(), 7);
    assert!(paths.contains_key("/languages"));
    assert_eq!(
        spec["components"]["schemas"]["Upload"]["properties"]["image"]["format"],
        "binary"
    );
    assert_eq!(
        spec["paths"]["/translations/{id}/result"]["get"]["responses"]["200"]["content"]["image/png"]
            ["schema"]["format"],
        "binary"
    );
    assert_eq!(
        request(&app, Method::GET, "/docs/").await.status(),
        StatusCode::OK
    );
    assert_eq!(
        request(&app, Method::POST, "/translate").await.status(),
        StatusCode::NOT_FOUND
    );

    let response = upload(&app, b"not an image").await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "application/problem+json"
    );
    assert_eq!(json(response).await["status"], 400);
    assert!(queue.try_recv().is_err());

    let location = submit_page(&app, &png()).await;
    let job = queue.recv().await.unwrap();
    assert!(job.start().is_some());
    job.progress(
        StageProgress::from_event(Progress::Loading {
            page: EntityId::new(),
            stage: Stage::Detection,
            model: "detector".to_owned(),
        })
        .unwrap(),
    );
    job.finish(Err(Failure::processing()));
    let status = json(request(&app, Method::GET, &location).await).await;
    assert_eq!(status["status"], "failed");
    assert_eq!(status["error"]["code"], "processing_failed");
    assert_eq!(status["stages"][0]["status"], "cancelled");
}

async fn upload_with_translators(app: &Router, translators: &[&str]) -> Response {
    let fields = translators
        .iter()
        .map(|translator| ("translator", *translator))
        .collect::<Vec<_>>();
    upload_with_fields(app, &fields).await
}

async fn upload_with_fields(app: &Router, fields: &[(&str, &str)]) -> Response {
    let mut body = b"--page\r\nContent-Disposition: form-data; name=\"image\"; filename=\"page.png\"\r\nContent-Type: image/png\r\n\r\n".to_vec();
    body.extend_from_slice(&png());
    for (name, value) in fields {
        body.extend_from_slice(
            format!("\r\n--page\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}")
                .as_bytes(),
        );
    }
    body.extend_from_slice(b"\r\n--page--\r\n");
    app.clone()
        .oneshot(
            Request::post("/translations")
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=page")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn lists_engines_and_keeps_requested_failover_order() {
    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs, engines());

    let listing = json(request(&app, Method::GET, "/translators").await).await;
    assert_eq!(listing["default"], serde_json::json!(["google-web"]));
    let providers = listing["engines"]
        .as_array()
        .unwrap()
        .iter()
        .map(|engine| engine["provider"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert!(providers.contains(&"google-web"));
    assert!(!providers.contains(&"deeplx"));

    let response = upload_with_translators(&app, &["microsoft-edge", "google-web"]).await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let input = queue.recv().await.unwrap().start().unwrap();
    assert_eq!(
        input.engines,
        Some(vec![Provider::MicrosoftEdge, Provider::GoogleWeb])
    );

    for translators in [&["deeplx"][..], &["openrouter:any/model"], &["local"]] {
        let response = upload_with_translators(&app, translators).await;
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "{translators:?}"
        );
    }
    assert!(queue.try_recv().is_err());
}

#[tokio::test]
async fn rejects_removed_upload_fields_before_queueing() {
    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs, engines());
    for field in [("decensor", "true"), ("translate", "false")] {
        let response = upload_with_fields(&app, &[field]).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
    assert!(queue.try_recv().is_err());
}

#[tokio::test]
async fn converts_non_srgb_icc_uploads_to_srgb_and_keeps_srgb_bytes() {
    let encode_with_icc = |icc: Vec<u8>| {
        let mut bytes = Vec::new();
        let mut encoder = PngEncoder::new(&mut bytes);
        encoder.set_icc_profile(icc).unwrap();
        let rgb = [10_u8, 200, 20, 10, 200, 20, 10, 200, 20, 10, 200, 20];
        encoder
            .write_image(&rgb, 2, 2, ExtendedColorType::Rgb8)
            .unwrap();
        bytes
    };

    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs, engines());

    // sRGB profile leaves the uploaded bytes intact.
    let srgb_png = encode_with_icc(ColorProfile::new_srgb().encode().unwrap());
    let response = upload(&app, &srgb_png).await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let kept = queue.recv().await.unwrap().start().unwrap();
    assert_eq!(kept.source.as_ref(), srgb_png.as_slice());

    // Adobe RGB green shifts substantially when converted to sRGB.
    let adobe_png = encode_with_icc(ColorProfile::new_adobe_rgb().encode().unwrap());
    let response = upload(&app, &adobe_png).await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let converted = queue.recv().await.unwrap().start().unwrap();
    assert_eq!(converted.media_type, "image/png");
    assert_ne!(converted.source.as_ref(), adobe_png.as_slice());
    let decoded = image::load_from_memory(&converted.source)
        .unwrap()
        .into_rgb8();
    assert_ne!(decoded.get_pixel(0, 0).0, [10, 200, 20]);

    // Grayscale ICC profile (linear gray gamma 1.0) shifts mid-gray into sRGB.
    let gray_profile = ColorProfile::new_gray_with_gamma(1.0);
    let mut gray_png = Vec::new();
    let mut encoder = PngEncoder::new(&mut gray_png);
    encoder
        .set_icc_profile(gray_profile.encode().unwrap())
        .unwrap();
    encoder
        .write_image(&[128_u8; 4], 2, 2, ExtendedColorType::L8)
        .unwrap();
    let response = upload(&app, &gray_png).await;
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let gray_converted = queue.recv().await.unwrap().start().unwrap();
    assert_eq!(gray_converted.media_type, "image/png");
    let gray_decoded = image::load_from_memory(&gray_converted.source)
        .unwrap()
        .into_luma8();
    assert!(
        gray_decoded.get_pixel(0, 0).0[0] > 170,
        "expected linear 0.5 gray to map near ~188 in sRGB, got {}",
        gray_decoded.get_pixel(0, 0).0[0]
    );
}

#[tokio::test]
async fn rejects_oversized_image_headers_before_allocating_pixels() {
    // Patch the IHDR width/height/CRC of a valid 2x2 PNG to advertise huge dimensions
    // without allocating any pixel buffer.
    fn forged_png(width: u32, height: u32, color_type: ExtendedColorType) -> Vec<u8> {
        let mut bytes = Vec::new();
        let channels = match color_type {
            ExtendedColorType::L8 => 1,
            ExtendedColorType::Rgba8 => 4,
            _ => unreachable!(),
        };
        PngEncoder::new(&mut bytes)
            .write_image(&vec![0_u8; 4 * channels], 2, 2, color_type)
            .unwrap();
        // IHDR starts at byte 8: 4-byte length (13), "IHDR" (12..16), width (16..20), height (20..24),
        // data (16..29), CRC32 over 12..29 at 29..33.
        bytes[16..20].copy_from_slice(&width.to_be_bytes());
        bytes[20..24].copy_from_slice(&height.to_be_bytes());
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in &bytes[12..29] {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        bytes[29..33].copy_from_slice(&(!crc).to_be_bytes());
        bytes
    }

    let (jobs, mut queue) = Jobs::new();
    let app = router(jobs, engines());
    for bytes in [
        // 20,000 x 20,000 L8 (~381 MiB) fits under 1 GiB max_alloc but exceeds MAX_SURFACE_PIXELS.
        forged_png(20_000, 20_000, ExtendedColorType::L8),
        // 65,535 x 65,535 RGBA8 (~16 GiB) decompression-bomb header.
        forged_png(65_535, 65_535, ExtendedColorType::Rgba8),
    ] {
        let response = upload(&app, &bytes).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
    assert!(queue.try_recv().is_err());
}

#[tokio::test]
async fn languages_lists_every_supported_target_language() {
    let (jobs, _queue) = Jobs::new();
    let app = router(jobs, engines());
    let response = request(&app, Method::GET, "/languages").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = json(response).await;
    assert_eq!(body["default"], Language::English.tag());
    let items = body["languages"].as_array().unwrap();
    assert_eq!(items.len(), Language::ALL.len());
    assert!(
        items
            .iter()
            .any(|item| item["tag"] == "ja-JP" && item["name"] == "Japanese")
    );
}
