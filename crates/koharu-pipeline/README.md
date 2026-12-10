# Koharu pipeline

The pipeline runs one stage on one page. Detection makes OCR and inpainting
eligible on that page. Translation consumes the OCR result. Pages enter in
project order, and the oldest ready page gets priority. A request may select
the full workflow, a subset of stages, or a scoped set of pages or entities.

Each stage reads a snapshot and returns a patch. The pipeline rebases the patch
against the latest committed snapshot. Changed inputs cause a conflict. The
committer publishes each completed stage independently, so completed work
remains available after a stop or a later failure.

Accelerated stages share one execution lane, including hosted translation.
Models load lazily and remain resident across pages. On a memory failure the
pipeline releases the lane, reacquires it for recovery, unloads other stages,
releases scratch memory, samples the device, and retries once. Other failures
unload the failing stage. Stopping discards uncommitted work and lets native
inference return before releasing its permit.

The server constructs the pipeline from startup settings. Request-level
translation engines, target language, and instructions apply to that job.
Library callers can use `Pipeline::load` for TOML settings. Detection
thresholds belong under `[pipeline.detection]` alongside the model name.

## Detection replay

`examples/detection_fuzz.rs` replays detection post-processing and fusion configs on CPU against either COCO annotations or pre-computed raw detector dumps (`--raw-dumps`), without re-running GPU detector inference:

```bash
# Score against COCO ground truth using pre-computed raw detector dumps
cargo run --release --example detection_fuzz -p koharu-pipeline -- \
  --raw-dumps /path/to/validation.raw.jsonl.gz \
  --coco /path/to/validation.coco.json

# Summary-only sweep on raw detector dumps without COCO annotations
cargo run --release --example detection_fuzz -p koharu-pipeline -- \
  --raw-dumps /path/to/unlabeled.raw.jsonl.gz \
  --summary-only
```

## Production replay

`production_replay` runs recorded RF-DETR and ogkalu predictions through the
same glyph fitting, fusion, reading order, paint inference, and page text-mask
assembly used by the detection stage. The raw dumps supply RF-DETR proposals
at the thresholds to evaluate. The CLI applies the configured ogkalu bubble
threshold during fusion.

```bash
cargo run -p koharu-pipeline --example production_replay -- \
  --raw-dumps /data/dumps --images-dir /data/pages \
  --out /data/replay.jsonl.gz --batch-size 64 --build-sha "$(git rev-parse HEAD)"
```

Dump directories are read in filename order. Image names are resolved under
`--images-dir`, trying shorter nested suffixes when a dump retains its original
dataset path and then looking for a unique basename under nested directories.
Use `--allow-missing-images` to skip missing pages and count them
in the final summary. `--max-pages` limits input records, including skips.
`--emit-mask-rle` includes crop-local, row-major runs starting with background
for text and onomatopoeia. `--perturb` changes the image presented to replay
while preserving the on-disk digest and codec in each record.

`--render-audit` typesets three fixed English profiles through the production
renderer and rasterizer. It requires an installed font that covers English and
a WGPU adapter. Font fallback uses the local system, so use matching fonts and
graphics backends when comparing runs. The audit measures alpha above 16 on
isolated text layers, including outline paint. Contrast compares composited
ink with the local source page, using the inferred paper color where the
source glyph mask covers the sample. Font size and contrast are null for
profiles without measurements.
