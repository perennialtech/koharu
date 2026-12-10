# Koharu scene

The scene owns project meaning, revisioned edits, and session-local undo.
Each page has an ordered entity hierarchy. Stable entity IDs cross snapshot
and storage boundaries. Page-local arenas, component indexes, and shared
immutable state make snapshot reads and edits independent of unrelated pages.

Detection describes source artwork. OCR and translation belong to semantic
content. Typesetting belongs to the presentation entity. Relations connect
those records so editing a text layer preserves its provenance.

```text
TextLayout + Typography  --presents--------> TextContent + SourceText + Translation
TextContent              --recognized-from-> Region + Geometry + OcrAnalysis
TextLayout               --fits-to---------> Region
Text region              --inside----------> Bubble region
```

Start an edit from a snapshot, finish it as a patch, and commit it through the
session. A patch carries its project, base revision, observations, operations,
and attachments. A stale patch requires an explicit rebase. Rebase rejects
changes to the values the edit observed.

A successful commit publishes the new scene and retains inverse operations
and their blob scopes for undo. Reopening restores the newest valid durable
state. Undo history lasts for the session. Storage owns the payload and blob
bytes. Image decoding, inference, and rendering belong to their consumers.
