# Koharu project rules

Keep these rules specific to the repository and stable across refactors.

## Changes and ownership

- Update every in-repository consumer of a changed API, schema, or configuration. Remove the replaced form, calls, and dependencies. Keep one implementation of each workflow.
- Keep changes focused. Rebase onto the current owner when code moves. Defaults and provider-specific behavior belong to the component that owns them.
- Use the translation credential environment variables documented by `koharu-server --help`. Keep credentials, model weights, datasets, derived outputs, and machine-specific files out of Git.
- Keep source analysis, semantic content, and presentation separate. Preserve OCR provenance when translating and semantic text when typesetting.

## Execution

- Run one stage on one page. Detection unlocks OCR and inpainting immediately on that page. OCR unlocks translation.
- Local accelerator inference shares one lane; remote translation runs off the local accelerator lane. On out-of-memory, release the lane, unload other models, wait for a fresh resource sample, and retry once. Other failures unload the failing stage. Stop cooperatively and discard uncommitted results.
- Keep one translation prompt path. LLM engines enforce the output schema through their native structured-output APIs. Fail closed on invalid JSON and try the next engine in the requested order. Engines may ignore optional instructions they cannot follow.
- Only translations appear as rendered text.

## Native runtimes and models

- Keep the Python server strictly Torch-free (`tensorrt-rtx-cu13` + `cuda-python` + NumPy/SciPy/OpenCV/Pillow). Never import `torch` in `src/koharu/` so resident VRAM stays within the 10 GB co-tenancy budget.
- Keep Rust strictly limited to the single synchronous `crates/koharu-render` PyO3 crate (HarfRust/Skrifa/ICU4X typography layout + `vello_cpu` rasterization + `png` encoding) with zero `tokio`, WGPU, `image`, `moxcms`, or HTTP/TLS dependencies.
- Use a consistent model lifecycle with model-specific inputs and outputs. Separate TensorRT-RTX sessions and weight loading from preprocessing, postprocessing, slicing, and result types.
- Pin exact Hugging Face commits for every model snapshot. Preserve checkpoint names, tensor layouts, execution order, and postprocessing. Explain deliberate divergences beside the code.

## Verification

- Run `./scripts/check.sh` before declaring a change ready. During development, use the smallest relevant debug check once. Run full suites, non-debug profiles, and end-to-end tests only when explicitly requested.
- Test real regression boundaries with the existing harness. Avoid tests that pin phrases, display names, registration strings, compatibility shims, or self-evident one-line behavior.
- Compare model ports on identical inputs using structured outputs such as shapes, ranges, boxes, scores, masks, and ordering.
- Measure on the target device with representative inputs. Warm models and load assets outside the timed region. Account for asynchronous execution. Remove redundant transfers, synchronization, allocations, and host pixel loops before adding concurrency or caches.
- Report device, input size, baseline, result, and correctness difference. Use the active suites and frozen splits in [koharu-lab](https://github.com/perennialtech/koharu-lab) for manga detection, measurement, rendering, and inpainting. Exclude archived evaluations.
- Keep pull requests short and cover the problem, change, and verification. Comments should explain invariants, ownership, upstream mapping, or deliberate divergence.
