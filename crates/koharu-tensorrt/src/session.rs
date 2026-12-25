//! One model on one GPU, with its engine and compiled kernels cached on disk.

use std::{
    collections::{HashMap, HashSet},
    ffi::CString,
    fs,
    io::{self, Write as _},
    path::{Path, PathBuf},
    ptr,
    sync::{Arc, LazyLock, Mutex, MutexGuard, mpsc},
    thread,
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use memmap2::Mmap;

use crate::{
    DeviceBuffer, Element, PinnedBuffer, ShapeRange, Stream, TensorInfo, cuda,
    engine::{self, Engine, ExecutionContext},
};

/// A buffer bound to one engine tensor for a run. Inputs carry their shape;
/// outputs take the shape TensorRT infers from the inputs.
pub struct Binding<'a> {
    name: &'a str,
    buffer: &'a DeviceBuffer,
    shape: Option<&'a [i64]>,
}

impl<'a> Binding<'a> {
    pub fn input(name: &'a str, buffer: &'a DeviceBuffer, shape: &'a [i64]) -> Self {
        Self {
            name,
            buffer,
            shape: Some(shape),
        }
    }

    pub fn output(name: &'a str, buffer: &'a DeviceBuffer) -> Self {
        Self {
            name,
            buffer,
            shape: None,
        }
    }
}

// TensorRT-RTX compiles kernels for a new dynamic shape in the background
// while runs use fallback kernels, so nothing marks when they are ready. After
// a new shape a saver thread writes the runtime cache this often, for this
// long, whether or not more runs come.
const CACHE_SAVE_INTERVAL: Duration = Duration::from_secs(5);
const CACHE_SAVE_WINDOW: Duration = Duration::from_secs(30);

// TensorRT-RTX 1.6.1–1.7.1 leaks small host allocations inside
// `IExecutionContext` across dynamic-shape runs and shape transitions
// (NVIDIA/TensorRT-RTX#48, fixed in 1.8.0). Recycling the execution context
// from the already-deserialized engine and warm `.jit` cache after a bounded
// number of runs caps transient host memory per dynamic session at negligible
// amortized latency.
const DYNAMIC_LEAK_FIXED_VERSION: i32 = 10800;
const MAX_DYNAMIC_RUNS_BEFORE_RECYCLE: usize = 128;

/// Shared per-device activation scratch buffer for all user-managed contexts.
struct SharedScratch {
    buffer: Option<DeviceBuffer>,
    /// Monotonic counter incremented on every allocation or release so
    /// `Live::bound_memory` never aliases a freed-and-reused device address.
    generation: u64,
    /// Number of live [`Session`]s on this device; when it drops to zero, the
    /// scratch buffer is freed automatically.
    sessions: usize,
}

static SCRATCH: LazyLock<Mutex<HashMap<u32, Arc<Mutex<SharedScratch>>>>> =
    LazyLock::new(Default::default);

fn device_scratch(device: u32) -> Arc<Mutex<SharedScratch>> {
    let mut map = SCRATCH.lock().unwrap_or_else(|error| error.into_inner());
    Arc::clone(map.entry(device).or_insert_with(|| {
        Arc::new(Mutex::new(SharedScratch {
            buffer: None,
            generation: 0,
            sessions: 0,
        }))
    }))
}

/// Releases the shared activation scratch buffer on `device`, returning its
/// VRAM to the CUDA driver until the next inference run reallocates it.
pub fn release_scratch(device: u32) {
    let scratch = device_scratch(device);
    let mut guard = scratch.lock().unwrap_or_else(|error| error.into_inner());
    if guard.buffer.take().is_some() {
        guard.generation = guard.generation.wrapping_add(1);
    }
}

/// `Drop` stops the saver, so the context is no longer shared, and field
/// order then drops the context before the engine.
pub struct Session {
    saver: Option<Saver>,
    live: Arc<Mutex<Live>>,
    engine: Engine,
    names: Vec<CString>,
    device: u32,
    cuda_graph: bool,
    /// Input shapes run so far; `None` for an engine without dynamic inputs,
    /// whose kernels are all compiled when the context is created.
    shapes: Option<HashSet<Vec<Vec<i64>>>>,
    shape_tracker: ShapeTracker,
}

/// Tracks the last input shapes bound to the current [`ExecutionContext`] so
/// unchanged shapes skip redundant `setInputShape` calls and dynamic contexts
/// on TensorRT-RTX < 1.8 recycle after a bounded number of runs.
struct ShapeTracker {
    last: Option<Vec<Vec<i64>>>,
    runs: usize,
    recycle_after: Option<usize>,
}

impl ShapeTracker {
    fn new(dynamic: bool, library_version: i32) -> Self {
        Self {
            last: None,
            runs: 0,
            recycle_after: (dynamic && library_version < DYNAMIC_LEAK_FIXED_VERSION)
                .then_some(MAX_DYNAMIC_RUNS_BEFORE_RECYCLE),
        }
    }

    fn take_last(&mut self) -> Option<Vec<Vec<i64>>> {
        self.last.take()
    }

    fn commit(&mut self, shapes: Vec<Vec<i64>>) {
        self.last = Some(shapes);
        self.runs += 1;
    }

    fn should_recycle(&self) -> bool {
        self.recycle_after.is_some_and(|limit| self.runs >= limit)
    }

    fn reset(&mut self) {
        self.last = None;
        self.runs = 0;
    }
}

/// The context and its runtime cache's bookkeeping, shared with the saver.
struct Live {
    context: Option<ExecutionContext>,
    /// Last `(scratch_generation, device_ptr, byte_len)` bound via
    /// `setDeviceMemoryV2`.
    bound_memory: Option<(u64, usize, i64)>,
    cache_path: PathBuf,
    /// The runtime cache as last written.
    saved: Vec<u8>,
    last_new_shape: Option<Instant>,
    /// Whether a saver thread is running; it clears this as it exits.
    saving: bool,
}

struct Saver {
    stop: mpsc::Sender<()>,
    thread: thread::JoinHandle<()>,
}

impl Session {
    /// Opens `onnx` on `device`, keeping the serialized engine and the
    /// runtime cache of compiled kernels in `cache_dir`.
    ///
    /// The engine file is keyed by the ONNX file's contents, including
    /// weights kept beside it in `<file name>.data`, and the TensorRT-RTX
    /// version, and the runtime cache additionally by the GPU's
    /// compute capability and the driver version, since compiled kernels are
    /// specific to both. With `cuda_graph`, runs replay a captured CUDA graph.
    /// `ranges` bounds each dynamic input and is part of the engine's key.
    #[tracing::instrument(level = "info", skip_all, fields(model = %onnx.display()))]
    pub fn open(
        onnx: &Path,
        cache_dir: &Path,
        device: u32,
        cuda_graph: bool,
        ranges: &[ShapeRange<'_>],
    ) -> Result<Self> {
        crate::cudart()?;
        cuda::set_device(device)?;
        fs::create_dir_all(cache_dir)
            .with_context(|| format!("failed to create {}", cache_dir.display()))?;
        let library_version = crate::version()?;
        let key = format!(
            "{}-{}-rtx{}",
            onnx.file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("model"),
            content_hash(onnx, ranges)?,
            library_version
        );
        let engine = load_engine(onnx, ranges, &cache_dir.join(format!("{key}.engine")))?;

        let (major, minor) = cuda::compute_capability(device)?;
        let cache_path = cache_dir.join(format!(
            "{key}-sm{major}{minor}-driver{}.jit",
            cuda::driver_version()?
        ));
        let cached = match fs::read(&cache_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error).context("failed to read the runtime cache"),
        };
        let started = Instant::now();
        let context = ExecutionContext::new(&engine, &cached, cuda_graph)?;
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis(),
            cached = !cached.is_empty(),
            device_memory_bytes = engine.device_memory(),
            "created TensorRT-RTX execution context"
        );
        // Kernels for fixed shapes are compiled with the context; save them
        // for the next process if anything new was compiled.
        let saved = if context.runtime_cache_has_changes() {
            let compiled = context.runtime_cache()?;
            if compiled != cached {
                write_atomic(&cache_path, &compiled)?;
            }
            compiled
        } else {
            cached
        };
        let live = Live {
            context: Some(context),
            bound_memory: None,
            cache_path,
            saved,
            last_new_shape: None,
            saving: false,
        };

        let names = engine
            .tensors()
            .iter()
            .map(|tensor| CString::new(tensor.name.as_str()))
            .collect::<Result<_, _>>()?;
        let dynamic = engine
            .tensors()
            .iter()
            .any(|tensor| tensor.input && tensor.shape.iter().any(|extent| *extent < 0));
        {
            let scratch = device_scratch(device);
            let mut guard = scratch.lock().unwrap_or_else(|error| error.into_inner());
            guard.sessions += 1;
        }
        Ok(Self {
            saver: None,
            live: Arc::new(Mutex::new(live)),
            engine,
            names,
            device,
            cuda_graph,
            shapes: dynamic.then(HashSet::new),
            shape_tracker: ShapeTracker::new(dynamic, library_version),
        })
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        self.engine.tensors()
    }

    /// Runs the model on `stream` and returns once the outputs are written.
    /// Every engine tensor must be bound exactly once.
    pub fn run(&mut self, bindings: &[Binding<'_>], stream: &Stream) -> Result<()> {
        self.run_inner(
            bindings,
            stream,
            None::<(&DeviceBuffer, &mut PinnedBuffer<u8>, usize)>,
        )
    }

    /// Runs the model on `stream`, enqueues an asynchronous download of
    /// `download_count` elements from `download_src` into `download_dst`, and
    /// synchronizes `stream` once after both complete.
    pub fn run_and_download<T: Element>(
        &mut self,
        bindings: &[Binding<'_>],
        download_src: &DeviceBuffer,
        download_dst: &mut PinnedBuffer<T>,
        download_count: usize,
        stream: &Stream,
    ) -> Result<()> {
        self.run_inner(
            bindings,
            stream,
            Some((download_src, download_dst, download_count)),
        )
    }

    fn run_inner<T: Element>(
        &mut self,
        bindings: &[Binding<'_>],
        stream: &Stream,
        download: Option<(&DeviceBuffer, &mut PinnedBuffer<T>, usize)>,
    ) -> Result<()> {
        if let Some((src, dst, count)) = &download {
            cuda::checked_transfer_bytes::<T>(*count, dst.len(), src.len())?;
        }
        cuda::set_device(self.device)?;
        let needed = usize::try_from(self.engine.device_memory().max(0))?;
        let scratch_arc = device_scratch(self.device);
        let mut scratch = scratch_arc
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let (memory_gen, memory_ptr, memory_size) = if needed == 0 {
            (scratch.generation, ptr::null_mut(), 0)
        } else {
            if scratch
                .buffer
                .as_ref()
                .is_none_or(|buffer| buffer.len() < needed)
            {
                // Drop the smaller buffer first so peak VRAM never holds both.
                scratch.buffer = None;
                scratch.generation = scratch.generation.wrapping_add(1);
                scratch.buffer = Some(DeviceBuffer::new(self.device, needed)?);
            }
            let buffer = scratch.buffer.as_ref().expect("scratch buffer allocated");
            (
                scratch.generation,
                buffer.raw(),
                i64::try_from(buffer.len())?,
            )
        };

        let mut live = lock(&self.live)?;
        if live.context.is_none() {
            live.context = Some(ExecutionContext::new(
                &self.engine,
                &live.saved,
                self.cuda_graph,
            )?);
            live.bound_memory = None;
            self.shape_tracker.reset();
        }
        let binding_key = (memory_gen, memory_ptr as usize, memory_size);
        if live.bound_memory != Some(binding_key) {
            // SAFETY: `scratch` lock keeps `memory_ptr` live and exclusive to
            // this context until `stream.synchronize()` returns below.
            unsafe {
                live.context
                    .as_mut()
                    .expect("execution context initialized")
                    .set_device_memory(memory_ptr, memory_size);
            }
            live.bound_memory = Some(binding_key);
        }
        let context = live
            .context
            .as_mut()
            .expect("execution context initialized");
        let mut bound = vec![None; self.names.len()];
        for binding in bindings {
            let index = self
                .engine
                .tensors()
                .iter()
                .position(|tensor| tensor.name == binding.name)
                .with_context(|| format!("the engine has no tensor {}", binding.name))?;
            ensure!(
                bound[index].is_none(),
                "tensor {} is bound twice",
                binding.name
            );
            bound[index] = Some(binding);
        }

        let mut input_indices = Vec::new();
        let mut input_shapes = Vec::new();
        for (index, tensor) in self.engine.tensors().iter().enumerate() {
            let binding =
                bound[index].with_context(|| format!("tensor {} is not bound", tensor.name))?;
            if !tensor.input {
                continue;
            }
            let shape = binding
                .shape
                .with_context(|| format!("input {} needs a shape", tensor.name))?;
            ensure!(
                shape.len() == tensor.shape.len()
                    && shape
                        .iter()
                        .zip(&tensor.shape)
                        .all(|(given, fixed)| *fixed < 0 || given == fixed),
                "input {} has shape {shape:?}, the engine expects {:?}",
                tensor.name,
                tensor.shape
            );
            input_indices.push(index);
            input_shapes.push(shape.to_vec());
        }

        let previous_shapes = self.shape_tracker.take_last();
        for (input_pos, (&index, shape)) in input_indices.iter().zip(&input_shapes).enumerate() {
            if previous_shapes
                .as_ref()
                .is_none_or(|prev| prev[input_pos] != *shape)
            {
                context.set_input_shape(&self.names[index], shape)?;
            }
        }
        self.shape_tracker.commit(input_shapes.clone());

        for (index, tensor) in self.engine.tensors().iter().enumerate() {
            let binding = bound[index].expect("every tensor is bound");
            let shape = context.shape(&self.names[index])?;
            if shape.iter().any(|extent| *extent < 0) {
                bail!("tensor {} has unresolved shape {shape:?}", tensor.name);
            }
            let bytes = shape.iter().product::<i64>() as usize * tensor.data_type.size();
            ensure!(
                binding.buffer.len() >= bytes,
                "tensor {} needs {bytes} bytes, its buffer has {}",
                tensor.name,
                binding.buffer.len()
            );
            // SAFETY: the buffer is large enough, and it stays borrowed until
            // the stream is synchronized below.
            unsafe {
                context.set_tensor_address(&self.names[index], binding.buffer.raw())?;
            }
        }

        // SAFETY: every tensor is bound to a large enough live buffer and the
        // stream is live; the borrows outlast the synchronization.
        let enqueued = unsafe { context.enqueue(stream.raw()) };
        let downloaded = if enqueued.is_ok() {
            if let Some((src, dst, count)) = download {
                src.download_pinned_async(dst, count, stream)
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        // A failed enqueue or download may still have submitted work on the stream.
        let synchronized = stream.synchronize();
        drop(scratch);
        enqueued?;
        downloaded?;
        synchronized?;

        if self.shape_tracker.should_recycle() {
            drop(live);
            self.recycle_context()?;
        } else if let Some(shapes) = &mut self.shapes
            && shapes.insert(input_shapes)
        {
            live.last_new_shape = Some(Instant::now());
            if !live.saving {
                live.saving = true;
                drop(live);
                self.start_saver()?;
            }
        }
        Ok(())
    }

    fn stop_saver(&mut self) {
        if let Some(Saver { stop, thread }) = self.saver.take() {
            drop(stop);
            let _ = thread.join();
        }
    }

    /// Destroys and recreates the execution context from the warm runtime cache
    /// to reclaim host memory leaked by TensorRT-RTX < 1.8 across dynamic-shape
    /// runs (NVIDIA/TensorRT-RTX#48).
    fn recycle_context(&mut self) -> Result<()> {
        self.stop_saver();
        let started = Instant::now();
        let runs = self.shape_tracker.runs;
        let mut live = lock(&self.live)?;
        live.save();
        live.context = None;
        live.bound_memory = None;
        live.last_new_shape = None;
        live.saving = false;
        trim_host_allocator();
        live.context = Some(ExecutionContext::new(
            &self.engine,
            &live.saved,
            self.cuda_graph,
        )?);
        self.shape_tracker.reset();
        tracing::debug!(
            runs,
            elapsed_ms = started.elapsed().as_millis(),
            "recycled TensorRT-RTX execution context to bound host memory"
        );
        Ok(())
    }

    /// Starts a thread that saves the runtime cache until the save window
    /// after the latest new shape closes.
    fn start_saver(&mut self) -> Result<()> {
        if let Some(saver) = self.saver.take() {
            // It has cleared `saving`, so it is exiting.
            let _ = saver.thread.join();
        }
        let (stop, stopped) = mpsc::channel();
        let live = Arc::clone(&self.live);
        let device = self.device;
        let spawned = thread::Builder::new()
            .name("tensorrt-cache".into())
            .spawn(move || {
                if let Err(error) = cuda::set_device(device) {
                    tracing::warn!(%error, "TensorRT-RTX cache saver cannot select the GPU");
                }
                while let Err(mpsc::RecvTimeoutError::Timeout) =
                    stopped.recv_timeout(CACHE_SAVE_INTERVAL)
                {
                    let Ok(mut live) = live.lock() else { return };
                    live.save();
                    if live
                        .last_new_shape
                        .is_none_or(|shape| shape.elapsed() >= CACHE_SAVE_WINDOW)
                    {
                        live.last_new_shape = None;
                        live.saving = false;
                        return;
                    }
                }
            });
        match spawned {
            Ok(thread) => {
                self.saver = Some(Saver { stop, thread });
                Ok(())
            }
            Err(error) => {
                // Only the next process's warm start depends on the saver;
                // `Drop` still saves.
                tracing::warn!(%error, "failed to start the TensorRT-RTX cache saver");
                lock(&self.live)?.saving = false;
                Ok(())
            }
        }
    }
}

impl Live {
    /// Writes kernels compiled since the last save. A failed save only costs
    /// the next process a recompile, so it is logged rather than returned.
    /// The lock keeps it apart from runs, while TensorRT-RTX's background
    /// compilation may still be adding to the cache.
    fn save(&mut self) {
        let Some(context) = self.context.as_ref() else {
            return;
        };
        if !context.runtime_cache_has_changes() {
            return;
        }
        let result = context.runtime_cache().and_then(|bytes| {
            if bytes != self.saved {
                write_atomic(&self.cache_path, &bytes)?;
                self.saved = bytes;
            }
            Ok(())
        });
        if let Err(error) = result {
            tracing::warn!(%error, "failed to save the TensorRT-RTX runtime cache");
        }
    }
}

/// Returns freed small-chunk heap pages to the OS after dropping a TensorRT
/// execution context so glibc thread arenas do not hold reclaimed RSS.
fn trim_host_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `malloc_trim(0)` is thread-safe in glibc and releases only free
    // pages across arenas.
    unsafe {
        libc::malloc_trim(0);
    }
}

fn lock(live: &Mutex<Live>) -> Result<MutexGuard<'_, Live>> {
    live.lock()
        .map_err(|_| anyhow!("TensorRT-RTX session lock is poisoned"))
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop_saver();
        if let Ok(mut live) = self.live.lock() {
            if self.shapes.is_some() {
                live.save();
            }
            // Drop the execution context before trimming so glibc can return
            // its small-chunk arena pages to the OS immediately.
            live.context = None;
            live.bound_memory = None;
        }
        let scratch = device_scratch(self.device);
        let mut guard = scratch.lock().unwrap_or_else(|error| error.into_inner());
        guard.sessions = guard.sessions.saturating_sub(1);
        if guard.sessions == 0 && guard.buffer.take().is_some() {
            guard.generation = guard.generation.wrapping_add(1);
        }
        drop(guard);
        trim_host_allocator();
    }
}

fn map_file(path: &Path) -> Result<Mmap> {
    let file =
        fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    // SAFETY: cached engine files are content-addressed and published
    // atomically by `write_atomic`, never mutated in place.
    unsafe { Mmap::map(&file) }.with_context(|| format!("failed to map {}", path.display()))
}

fn load_engine(onnx: &Path, ranges: &[ShapeRange<'_>], path: &Path) -> Result<Engine> {
    if let Ok(plan) = map_file(path) {
        match Engine::deserialize(&plan) {
            Ok(engine) => return Ok(engine),
            // The engine's weights did not fit; rebuilding cannot help, and
            // the caller may free memory and retry.
            Err(error) if out_of_memory(&error) => return Err(error),
            Err(error) => tracing::warn!(%error, "rebuilding unreadable cached engine"),
        }
    }
    let started = Instant::now();
    let bytes = engine::build(onnx, ranges)?;
    tracing::info!(
        elapsed_ms = started.elapsed().as_millis(),
        bytes = bytes.len(),
        "built TensorRT-RTX engine"
    );
    write_atomic(path, &bytes)?;
    drop(bytes);
    let plan = map_file(path)?;
    Engine::deserialize(&plan)
}

/// A file's digest, or `None` when it does not exist. Digests are kept by
/// path, size and modification time: models are reopened whenever memory
/// pressure unloaded them, and rereading gigabytes of weights each time
/// takes seconds.
fn file_digest(path: &Path) -> Result<Option<blake3::Hash>> {
    type Key = (PathBuf, u64, SystemTime);
    static DIGESTS: LazyLock<Mutex<HashMap<Key, blake3::Hash>>> = LazyLock::new(Default::default);

    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("failed to read {}", path.display()));
        }
    };
    let key = (path.to_owned(), metadata.len(), metadata.modified()?);
    let digests = || DIGESTS.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(digest) = digests().get(&key) {
        return Ok(Some(*digest));
    }
    let file =
        fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let digest = blake3::Hasher::new().update_reader(file)?.finalize();
    digests().insert(key, digest);
    Ok(Some(digest))
}

fn out_of_memory(error: &anyhow::Error) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.contains("outofmemory") || message.contains("out of memory")
}

fn content_hash(path: &Path, ranges: &[ShapeRange<'_>]) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    let graph = file_digest(path)?.with_context(|| format!("{} does not exist", path.display()))?;
    hasher.update(graph.as_bytes());
    // A graph over 2 GB keeps its weights in an external data file, which
    // its own bytes only name.
    let mut weights = path.as_os_str().to_owned();
    weights.push(".data");
    if let Some(weights) = file_digest(Path::new(&weights))? {
        hasher.update(weights.as_bytes());
    }
    for range in ranges {
        hasher.update(range.name.as_bytes());
        for extents in [range.min, range.opt, range.max] {
            hasher.update(&(extents.len() as u64).to_le_bytes());
            for extent in extents {
                hasher.update(&extent.to_le_bytes());
            }
        }
    }
    Ok(hasher.finalize().to_hex()[..16].to_owned())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let directory = path
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_owned);
    let mut file = tempfile::NamedTempFile::new_in(&directory)?;
    file.write_all(bytes)?;
    file.persist(path)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_tracker_skips_unchanged_shapes_and_recycles_on_affected_versions() {
        let mut tracker = ShapeTracker::new(true, 10701);
        let a = vec![vec![1, 3, 512, 512]];
        let b = vec![vec![1, 3, 768, 768]];

        for i in 0..MAX_DYNAMIC_RUNS_BEFORE_RECYCLE {
            assert!(!tracker.should_recycle());
            let next = if i < 4 { &a } else { &b };
            let prev = tracker.take_last();
            if i == 0 {
                assert!(prev.is_none());
            } else if i < 4 {
                assert_eq!(prev.as_ref(), Some(&a));
            }
            tracker.commit(next.clone());
        }
        assert!(tracker.should_recycle());

        tracker.reset();
        assert_eq!(tracker.runs, 0);
        assert!(tracker.take_last().is_none());
        assert!(!tracker.should_recycle());
    }

    #[test]
    fn shape_tracker_does_not_recycle_fixed_engines_or_fixed_tensorrt_versions() {
        let mut fixed = ShapeTracker::new(false, 10701);
        let a = vec![vec![1, 3, 640, 640]];
        for _ in 0..(MAX_DYNAMIC_RUNS_BEFORE_RECYCLE + 10) {
            fixed.commit(a.clone());
        }
        assert!(!fixed.should_recycle());

        let mut trt_1_8 = ShapeTracker::new(true, DYNAMIC_LEAK_FIXED_VERSION);
        for _ in 0..(MAX_DYNAMIC_RUNS_BEFORE_RECYCLE + 10) {
            trt_1_8.commit(a.clone());
        }
        assert!(!trt_1_8.should_recycle());
    }

    #[test]
    fn shape_tracker_invalidates_cached_shapes_if_binding_fails() {
        let mut tracker = ShapeTracker::new(true, 10701);
        tracker.commit(vec![vec![1, 16, 256]]);
        // Taking last before binding leaves it cleared if an error returns early.
        let _prev = tracker.take_last();
        assert!(tracker.take_last().is_none());
    }
}
