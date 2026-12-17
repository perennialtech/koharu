# Koharu project rules

Keep these rules specific to the repository and stable across refactors.

## Changes and ownership

- Update every in-repository consumer of a changed API, schema, or configuration. Remove the replaced form, calls, and dependencies. Keep one implementation of each workflow.
- Keep changes focused. Rebase onto the current owner when code moves. Defaults and provider-specific behavior belong to the component that owns them.
- Use the translation credential environment variables documented by `koharu-server --help`. Keep credentials, model weights, datasets, derived outputs, and machine-specific files out of Git.
- Scene owns project meaning. Storage owns opaque state and immutable blobs. Keep source analysis, semantic content, and presentation separate. Preserve OCR provenance when translating and semantic text when typesetting.
- Patches bind to a project and base revision, record preconditions, and carry inverses. Reject stale commits. Rebase derived work explicitly against everything it observed.
- Publish missing blobs before atomically replacing the inactive state slot. Open the newest valid slot and fall back when necessary. Pipeline and renderer use snapshots and patches.

## Execution

- Run one stage on one page. Detection unlocks OCR and inpainting immediately on that page. OCR unlocks translation. Admit pages in project order and run at most one job per stage. Each committed result is one undo step.
- Local accelerator inference shares one lane; remote translation runs off the local accelerator lane. On out-of-memory, release the lane, unload other models, wait for a fresh resource sample, and retry once. Other failures unload the failing stage. Stop cooperatively and discard uncommitted results.
- Keep one translation prompt path. LLM engines enforce the output schema through their native structured-output APIs. Fail closed on invalid JSON and try the next engine in the requested order. Engines may ignore optional instructions they cannot follow.
- Feed every rendered output from one prepared frame. Only translations appear as text. Incremental reuse must match a full render.

## Native runtimes and models

- Separate safe APIs from unsafe FFI, dynamic loading, and build integration. Generate derived source from its authoritative input. Use prebuilt native ML runtimes. Release and publish jobs do a fresh build.
- Probe hardware independently of managed package activation. Probing must leave cached accelerator runtimes unloaded.
- Use a consistent model lifecycle with model-specific inputs and outputs. Separate networks and weight loading from preprocessing, postprocessing, slicing, and result types. Choose runtimes for target-device support, correctness, performance, and maintenance cost.
- Convert the device once at the model boundary. Disable gradients during inference. Create generated token IDs and index tensors on the model device.
- Pin the authoritative upstream commit for a port. Preserve checkpoint names, construction order, parameter paths, tensor layouts, execution order, and postprocessing. Investigate architecture and naming before changing a weight loader. Explain deliberate divergences beside the code.

## Verification

- Run `./scripts/check.sh` before declaring a change ready. During development, use the smallest relevant debug check once. Run full suites, non-debug profiles, and end-to-end tests only when explicitly requested.
- Test real regression boundaries with the existing harness. Avoid tests that pin phrases, display names, registration strings, compatibility shims, or self-evident one-line behavior.
- Compare model ports on identical inputs using structured outputs such as shapes, ranges, boxes, scores, masks, and ordering.
- Measure on the target device with representative inputs. Warm models and load assets outside the timed region. Account for asynchronous execution. Remove redundant transfers, synchronization, allocations, and host pixel loops before adding concurrency or caches.
- Report device, input size, baseline, result, and correctness difference. Use the active suites and frozen splits in [koharu-lab](https://github.com/perennialtech/koharu-lab) for manga detection, measurement, rendering, and inpainting. Exclude archived evaluations.
- Keep pull requests short and cover the problem, change, and verification. Comments should explain invariants, ownership, upstream mapping, or deliberate divergence.
