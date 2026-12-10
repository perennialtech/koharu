# Koharu storage

A project directory holds two complete state slots, immutable blobs, and a
single-writer lock. Each slot records the document ID, revision, referenced
blob IDs, opaque scene payload, and checksum.

```text
project.khrproj/
  state-a.khr
  state-b.khr
  blobs/ab/<BLAKE3 blob ID>
  project.lock
```

`State::update` validates newly supplied bytes against their IDs and retains
pending bytes still referenced by the new state. `Session::save` requires a
newer revision from the same document. It publishes missing blobs first, then
atomically replaces the inactive state slot. Opening validates both slots
and chooses the newest complete state whose referenced blobs exist.

A blob read returns `bytes::Bytes`. Large durable reads use a read-only
memory map. A live reader retains its lease. Explicit garbage collection
preserves the blobs reachable from both valid slots and every live scope,
including undo history. Blocking filesystem work runs on Tokio's blocking
workers.
