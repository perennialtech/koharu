# Koharu

Koharu translates manga pages over HTTP. Upload a JPEG, PNG, or WebP page and download a translated PNG. Detection, OCR, cleanup, and lettering run locally. **Translation sends recognized text to the selected service.** Vision models also receive the page image.

## Start the server

On Linux x86-64, install Docker, an NVIDIA GPU driver, and the NVIDIA Container Toolkit. Run these commands from the repository root.

```sh
KOHARU_ACCEPT_DINOV3_LICENSE=1 docker compose up -d
docker compose logs -f koharu
```

[Compose](compose.yaml) binds port 8080 to loopback and keeps downloaded weights and TensorRT-RTX caches in the `koharu-cache` volume. The first translation may take longer while models download and build TensorRT-RTX engines. Set `KOHARU_ACCEPT_DINOV3_LICENSE=1` (or pass `--accept-dinov3-license`) after reviewing [Meta's DINOv3 License](https://huggingface.co/perennialtech/koharu-layout-3-onnx/blob/bf784f89ca38e0bb7e4307698d297e3c650a161a/licenses/DINOv3.md) to allow downloading the `koharu-layout-3` weights. Use `docker compose down` to stop the server and keep the cache, or `docker compose up --build -d` to build locally.

You can also run the published image without a checkout.

```sh
docker run --rm --name koharu --gpus all \
  --publish 127.0.0.1:8080:8080 \
  --env KOHARU_ACCEPT_DINOV3_LICENSE=1 \
  --cap-drop ALL --security-opt no-new-privileges \
  --read-only --tmpfs /tmp:rw,nosuid,nodev \
  --mount type=volume,source=koharu-cache,target=/var/cache/koharu \
  ghcr.io/perennialtech/koharu:latest
```

The server has **no authentication or TLS**. Keep it on loopback or place it behind an authenticated HTTPS reverse proxy.

## Translate a page

Open the [interactive API](http://127.0.0.1:8080/docs/) or submit a page with curl.

```sh
curl -i -F image=@page.png -F target_language=en http://127.0.0.1:8080/translations
```

Poll the path in the `Location` header on the same server. When the job finishes, download the PNG from `result_url`. Disconnecting leaves the job running. Download results within one hour of completion and before restarting the server.

The [OpenAPI schema](http://127.0.0.1:8080/openapi.json) covers progress events, cancellation, and all request fields.

### Web UI

Start the Gradio web UI alongside the server with Compose:

```sh
docker compose --profile ui up --build -d
```

Then open <http://127.0.0.1:7860> to translate single pages or multi-page batches, toggle between translated and original views, and download PNGs or a ZIP archive. To run the UI locally against an existing server instead of in Docker:

```sh
uv run --project ui koharu-ui --server-url http://127.0.0.1:8080
```

Run `uv run --project ui koharu-ui --help` for bind host, port, and reverse-proxy root-path options.

## Choose translation engines

The default engines need no account. [List available engines](http://127.0.0.1:8080/translators) to see the server's failover order. To override it for one page, repeat the `translator` form field in the order you want. Model selection stays on the server.

Run `koharu-server --help` or `docker run --rm ghcr.io/perennialtech/koharu:latest --help` for provider names, credentials, and settings. Export keys in the host environment. Compose forwards them automatically. With `docker run`, pass `--env NAME` before the image name to keep values out of the command line.

For DeepLX, uncomment its service in [compose.yaml](compose.yaml) and run `KOHARU_DEEPLX_BASE_URL=http://deeplx:1188 KOHARU_TRANSLATORS=deeplx docker compose up -d`. DeepLX stays on the Compose network.

## Build and develop

Koharu uses a hybrid architecture: the HTTP server, translation clients, and Torch-free TensorRT-RTX ML pipeline live in Python (`src/koharu/`), while balloon typography layout and headless CPU rasterization (`vello_cpu`) live in a single synchronous Rust PyO3 crate (`crates/koharu-render`).

Install Rust, [uv](https://docs.astral.sh/uv/), and Fontconfig. These commands assume Ubuntu 24.04.

```sh
sudo apt-get install libfontconfig1
uv sync --extra cuda
uv run koharu-server --accept-dinov3-license --listen 127.0.0.1:8080
```

For CPU-only development and tests without CUDA libraries, run `uv sync --dev` and `./scripts/check.sh`. For contribution rules and the CI check, see [AGENTS.md](AGENTS.md).

## License

Copyright 2025–2026 Mayo Takanashi and Koharu contributors. Choose [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).

### Downloaded model weights and licenses

Koharu does not bundle model weights in this repository or container image; weights are downloaded at runtime into the cache directory under their own licenses:

| Stage | Repository | License |
| --- | --- | --- |
| Lettering detection & stroke/outline masks | [`perennialtech/koharu-layout-3-onnx`](https://huggingface.co/perennialtech/koharu-layout-3-onnx) | [DINOv3 License](https://huggingface.co/perennialtech/koharu-layout-3-onnx/blob/bf784f89ca38e0bb7e4307698d297e3c650a161a/licenses/DINOv3.md) (explicit opt-in required via `--accept-dinov3-license` or `KOHARU_ACCEPT_DINOV3_LICENSE=1`) |
| Panel detection | [`forkger/manga-panel-rfdetr`](https://huggingface.co/forkger/manga-panel-rfdetr) | Apache 2.0 |
| Speech-bubble detection | [`perennialtech/comic-text-and-bubble-detector-onnx`](https://huggingface.co/perennialtech/comic-text-and-bubble-detector-onnx) (`ogkalu/comic-text-and-bubble-detector`) | Apache 2.0 |
| OCR | [`perennialtech/hayai-ocr-v2.8-hypernova-cjk`](https://huggingface.co/perennialtech/hayai-ocr-v2.8-hypernova-cjk) | Apache 2.0 |
| Inpainting | [`perennialtech/lama-halo`](https://huggingface.co/perennialtech/lama-halo) | Apache 2.0 |
