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
    DeviceBuffer, ShapeRange, Stream, TensorInfo, cuda,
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

/// Shared per-device activation scratch buffer for all user-managed contexts.
struct SharedScratch {
    buffer: Option<DeviceBuffer>,
    /// Monotonic counter incremented on every allocation or release so
    /// `Live::bound_memory` never aliases a freed-and-reused device address.
    generation: u64,
    /// Number of live [`Session`]s on this device; when it drops to zero, the
    /// scratch buffer is freed and CUDA's stream-ordered pool is trimmed.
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

/// Releases the shared activation scratch buffer and trims CUDA's default
/// stream-ordered memory pool on `device`, returning unused VRAM to the driver.
pub fn release_scratch(device: u32) {
    let scratch = device_scratch(device);
    let mut guard = scratch.lock().unwrap_or_else(|error| error.into_inner());
    if guard.buffer.take().is_some() {
        guard.generation = guard.generation.wrapping_add(1);
    }
    drop(guard);
    cuda::trim_mem_pool(device);
}

/// Counts live [`Session`]s on a device and releases shared scratch plus CUDA's
/// default mempool once the last session—including its `Engine`—has dropped.
struct ScratchLease(u32);

impl ScratchLease {
    fn acquire(device: u32) -> Self {
        let scratch = device_scratch(device);
        let mut guard = scratch.lock().unwrap_or_else(|error| error.into_inner());
        guard.sessions += 1;
        Self(device)
    }
}

impl Drop for ScratchLease {
    fn drop(&mut self) {
        let scratch = device_scratch(self.0);
        let mut guard = scratch.lock().unwrap_or_else(|error| error.into_inner());
        guard.sessions = guard.sessions.saturating_sub(1);
        let empty = guard.sessions == 0;
        if empty && guard.buffer.take().is_some() {
            guard.generation = guard.generation.wrapping_add(1);
        }
        drop(guard);
        if empty {
            cuda::trim_mem_pool(self.0);
        }
        trim_host_allocator();
    }
}

/// `Drop` stops the saver, so the context is no longer shared; field order
/// then drops the context before the engine, and `_scratch_lease` trims CUDA
/// and host memory after both are freed.
pub struct Session {
    saver: Option<Saver>,
    live: Arc<Mutex<Live>>,
    engine: Engine,
    names: Vec<CString>,
    device: u32,
    /// Input shapes run so far; `None` for an engine without dynamic inputs,
    /// whose kernels are all compiled when the context is created.
    shapes: Option<HashSet<Vec<Vec<i64>>>>,
    /// Last input shapes bound to the execution context so unchanged shapes
    /// skip redundant `setInputShape` calls.
    last_shapes: Option<Vec<Vec<i64>>>,
    _scratch_lease: ScratchLease,
}

/// The context and its runtime cache's bookkeeping, shared with the saver.
struct Live {
    context: Option<ExecutionContext>,
    /// Last `(scratch_generation, device_ptr, byte_len)` bound via
    /// `setDeviceMemoryV2`.
    bound_memory: Option<(u64, usize, i64)>,
    cache_path: PathBuf,
    /// Digest of the runtime cache as last written to disk.
    saved_hash: Option<blake3::Hash>,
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
        let cached_hash = (!cached.is_empty()).then(|| blake3::hash(&cached));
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
        let saved_hash = if context.runtime_cache_has_changes() {
            let compiled = context.runtime_cache()?;
            let hash = blake3::hash(&compiled);
            if cached_hash != Some(hash) {
                write_atomic(&cache_path, &compiled)?;
            }
            Some(hash)
        } else {
            cached_hash
        };
        let live = Live {
            context: Some(context),
            bound_memory: None,
            cache_path,
            saved_hash,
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
        Ok(Self {
            saver: None,
            live: Arc::new(Mutex::new(live)),
            engine,
            names,
            device,
            shapes: dynamic.then(HashSet::new),
            last_shapes: None,
            _scratch_lease: ScratchLease::acquire(device),
        })
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        self.engine.tensors()
    }

    /// Runs the model on `stream` and returns once the outputs are written.
    /// Every engine tensor must be bound exactly once.
    pub fn run(&mut self, bindings: &[Binding<'_>], stream: &Stream) -> Result<()> {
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
                scratch.buffer = Some(DeviceBuffer::new_sync(self.device, needed)?);
            }
            let buffer = scratch.buffer.as_ref().expect("scratch buffer allocated");
            (
                scratch.generation,
                buffer.raw(),
                i64::try_from(buffer.len())?,
            )
        };

        let mut live = lock(&self.live)?;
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
            ensure!(
                binding.buffer.same_stream(stream),
                "tensor {} buffer was allocated on a different CUDA stream",
                binding.name
            );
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

        // Clear cached shapes before mutating TensorRT's context so an early
        // error never leaves `last_shapes` out of sync.
        let previous_shapes = self.last_shapes.take();
        for (input_pos, (&index, shape)) in input_indices.iter().zip(&input_shapes).enumerate() {
            if previous_shapes
                .as_ref()
                .is_none_or(|prev| prev[input_pos] != *shape)
            {
                context.set_input_shape(&self.names[index], shape)?;
            }
        }
        self.last_shapes = Some(input_shapes.clone());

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
        // A failed enqueue may still have submitted work on the stream.
        let synchronized = stream.synchronize();
        drop(scratch);
        enqueued?;
        synchronized?;

        if let Some(shapes) = &mut self.shapes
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
            let hash = blake3::hash(&bytes);
            if self.saved_hash != Some(hash) {
                write_atomic(&self.cache_path, &bytes)?;
                self.saved_hash = Some(hash);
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
            live.context = None;
            live.bound_memory = None;
        }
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
