// TODO: `VoiceModelFile`のように、次のような設計にする。
//
// ```
// pub(crate) mod blocking {
//     pub struct Onnxruntime(Inner<SingleTasked>);
//     // …
// }
// pub(crate) mod nonblocking {
//     pub struct Onnxruntime(Inner<BlockingThreadPool>);
//     // …
// }
// ```

use std::{
    ffi::CStr,
    fmt::{Debug, Display},
    ptr,
    sync::{
        Arc, LazyLock, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    vec,
};

use anyhow::{Context as _, anyhow, bail, ensure};
use duplicate::duplicate_item;
use ndarray::{Array, Dimension};
use ort::{
    AsPointer as _,
    environment::{Environment, GlobalThreadPoolOptions},
    ep::{
        CPUExecutionProvider, CUDAExecutionProvider, DirectMLExecutionProvider,
        ExecutionProvider as _, cuda::ConvAlgorithmSearch,
    },
    session::{RunOptions, builder::GraphOptimizationLevel},
    value::{PrimitiveTensorElementType, TensorElementType, ValueType},
};
use tracing::warn;

use crate::error::ErrorRepr;

use super::super::{
    super::{
        devices::{DeviceSpec, GpuSpec, SupportedDevices},
        memory_config::{MemoryConfig, OrtArenaMode, OrtOptLevel},
        voice_model::ModelBytes,
    },
    InferenceRuntime, InferenceSessionOptions, InputScalarKind, OutputScalarKind, OutputTensor,
    ParamInfo, PushInputTensor,
};

const LIB_MIN_REQUIRED_MINOR_VERSION: u32 = ort::sys::ORT_API_VERSION;
const LIB_MAX_SUPPORTED_MINOR_VERSION: u32 = 29;

static SINGLETON: once_cell::sync::OnceCell<Inner> = once_cell::sync::OnceCell::new();

/// Coordinates creation of CPU sessions that share the ORT Environment's CPU `BFCArena`
/// with full arena reclamation (`UnregisterAllocator` + re-registration) once the last
/// tracked session in the process is dropped.
///
/// `InferenceSession::Run()` calls `BFCArena::Shrink()` before returning output tensors,
/// so output regions stay retained in the shared arena even after all voice models are
/// unloaded. Recycling the registered shared allocator when `live_sessions` drops to `0`
/// destroys the old `BFCArena` and returns all retained chunks to the process allocator.
struct SharedArenaState {
    /// Read-locked while constructing a shared-arena CPU session; write-locked while
    /// unregistering and re-registering the shared CPU arena when `live_sessions == 0`.
    lifecycle: RwLock<()>,
    live_sessions: AtomicUsize,
    arena_registered: AtomicBool,
    needs_recycle: AtomicBool,
    /// Process-lifetime `Arc<Environment>` retained by `setup()` so teardown-time
    /// `TrackedSession::drop` never triggers a second `CreateEnv` via `Environment::current()`.
    env: OnceLock<Arc<Environment>>,
}

impl SharedArenaState {
    const fn new() -> Self {
        Self {
            lifecycle: RwLock::new(()),
            live_sessions: AtomicUsize::new(0),
            arena_registered: AtomicBool::new(false),
            needs_recycle: AtomicBool::new(false),
            env: OnceLock::new(),
        }
    }

    fn mark_registered(&self) {
        self.arena_registered.store(true, Ordering::Release);
    }

    fn try_recycle_with<U, R>(&self, unregister: U, reregister: R)
    where
        U: FnOnce() -> anyhow::Result<()>,
        R: FnOnce() -> anyhow::Result<()>,
    {
        let _write_guard = self.lifecycle.write().unwrap_or_else(|e| e.into_inner());

        if self.live_sessions.load(Ordering::Acquire) != 0
            || !self.arena_registered.load(Ordering::Acquire)
            || !self.needs_recycle.load(Ordering::Acquire)
        {
            return;
        }

        if let Err(err) = unregister() {
            warn!("failed to unregister shared CPU arena allocator: {err:#}");
            return;
        }
        self.arena_registered.store(false, Ordering::Release);
        self.needs_recycle.store(false, Ordering::Release);

        match reregister() {
            Ok(()) => {
                self.arena_registered.store(true, Ordering::Release);
            }
            Err(err) => {
                warn!("failed to re-register shared CPU arena allocator: {err:#}");
            }
        }
    }
}

static SHARED_ARENA: SharedArenaState = SharedArenaState::new();

#[derive(Debug)]
pub(crate) struct TrackedSession {
    inner: Option<async_lock::Mutex<ort::session::Session>>,
    tracks_shared_arena: bool,
}

impl TrackedSession {
    fn new(sess: ort::session::Session, tracks_shared_arena: bool) -> Self {
        Self {
            inner: Some(async_lock::Mutex::new(sess)),
            tracks_shared_arena,
        }
    }

    fn mutex(&self) -> &async_lock::Mutex<ort::session::Session> {
        self.inner
            .as_ref()
            .expect("session is only taken during Drop")
    }
}

impl Drop for TrackedSession {
    fn drop(&mut self) {
        // Destroy the underlying `OrtSession` first so its `std::shared_ptr<IAllocator>`
        // reference to the shared CPU BFCArena is released before unregistering the arena.
        drop(self.inner.take());

        if !self.tracks_shared_arena {
            return;
        }

        let prev = SHARED_ARENA.live_sessions.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "shared arena live_sessions underflow");
        if prev == 1 {
            recycle_shared_cpu_arena_if_idle();
        }
    }
}

#[derive(Debug)]
struct Inner {
    #[cfg(feature = "load-onnxruntime")]
    _lib: libloading::Library,
}

impl Inner {
    fn get() -> Option<&'static Self> {
        SINGLETON.get()
    }

    #[cfg(feature = "load-onnxruntime")]
    fn get_or_try_init(filename: &std::ffi::OsStr) -> crate::Result<&'static Self> {
        use anyhow::Context as _;
        use libloading::Library;

        SINGLETON
            .get_or_try_init(|| {
                // SAFETY: Users' responsibility!
                let lib = unsafe { Library::new(filename)? };
                let ort_get_api_base = unsafe {
                    lib.get::<unsafe extern "C" fn() -> *const ort::sys::OrtApiBase>(
                        b"OrtGetApiBase",
                    )
                }
                .with_context(|| "`OrtGetApiBase` not found")?;

                // SAFETY: `OrtGetApiBase` should require no preconditions,
                // and should return a valid `OrtApiBase`.
                let api_base = unsafe { ({ ort_get_api_base })() };
                assert!(!api_base.is_null() && api_base.is_aligned());
                let api_base = unsafe { &*api_base };

                setup(
                    api_base,
                    #[cfg(windows)]
                    TargetLibOnnxruntimeInfo { dll: &lib },
                    #[cfg(not(windows))]
                    TargetLibOnnxruntimeInfo { filename },
                )?;

                Ok(Self { _lib: lib })
            })
            .map_err(|source| {
                ErrorRepr::InitInferenceRuntime {
                    runtime_display_name: "ONNX Runtime",
                    source,
                }
                .into()
            })
    }

    #[cfg(not(feature = "load-onnxruntime"))]
    fn get_or_try_init() -> crate::Result<&'static Self> {
        use std::marker::PhantomData;

        SINGLETON
            .get_or_try_init(|| {
                // SAFETY: `OrtGetApiBase` should require no preconditions,
                // and should return a valid `OrtApiBase`.
                let api_base = unsafe { ort::sys::OrtGetApiBase() };
                assert!(!api_base.is_null() && api_base.is_aligned());
                let api_base = unsafe { &*api_base };

                setup(
                    api_base,
                    TargetLibOnnxruntimeInfo {
                        _marker: PhantomData,
                    },
                )?;

                Ok(Self {})
            })
            .map_err(|source| {
                ErrorRepr::InitInferenceRuntime {
                    runtime_display_name: "ONNX Runtime",
                    source,
                }
                .into()
            })
    }
}

fn setup(
    api_base: &ort::sys::OrtApiBase,
    lib_info: TargetLibOnnxruntimeInfo<'_>,
) -> anyhow::Result<()> {
    const EXPECTED_MAJOR_VERSION: u64 = 1;

    // SAFETY: `GetVersionString` should require no preconditions,
    // and should return a valid string.
    let version_string = unsafe { ((api_base).GetVersionString)() };
    let version_string = unsafe { CStr::from_ptr(version_string) };

    let (major_version, minor_version) = version_string
        .to_str()
        .ok()
        .and_then(|version_string| {
            let mut version_string = version_string.split('.');
            let major_version = version_string.next()?.parse::<u64>().ok()?;
            let minor_version = version_string
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            Some((major_version, minor_version))
        })
        .with_context(|| "could not parse the version string")?;

    ensure!(
        major_version == EXPECTED_MAJOR_VERSION,
        "invalid major version",
    );

    match minor_version.try_into() {
        Ok(..LIB_MIN_REQUIRED_MINOR_VERSION) => bail!(
            "{message_for_version}。\
             ONNX Runtimeはバージョン1.{LIB_MIN_REQUIRED_MINOR_VERSION}以降でなくてはなりません",
            message_for_version = lib_info.message_for_version(version_string.to_string_lossy()),
        ),
        Ok(LIB_MIN_REQUIRED_MINOR_VERSION..=LIB_MAX_SUPPORTED_MINOR_VERSION) => {}
        Ok(_) | Err(_) => warn!(
            "{message_for_version}。\
             サポートされているONNX Runtimeのバージョンは1.{LIB_MAX_SUPPORTED_MINOR_VERSION}までなので、\
             互換性の問題があるかもしれません",
            message_for_version = lib_info.message_for_version(version_string.to_string_lossy()),
        ),
    }

    // SAFETY: `GetApi` should require no preconditions, and should return a valid `OrtApi`.
    let api = unsafe { (api_base.GetApi)(ort::sys::ORT_API_VERSION) };
    assert!(!api.is_null() && api.is_aligned());
    let api = unsafe { api.read() };

    let inserted = ort::set_api(api);
    if !inserted {
        warn!("`ort::set_api` already executed");
    }

    let mem_cfg = MemoryConfig::get();
    let mut env_builder = ort::init().with_name(env!("CARGO_PKG_NAME"));
    if mem_cfg.global_threads > 0 {
        let mut tp = GlobalThreadPoolOptions::default()
            .with_intra_threads(usize::from(mem_cfg.global_threads))?
            .with_inter_threads(1)?
            .with_spin_control(false)?;
        if mem_cfg.should_flush_to_zero() {
            tp = tp.with_flush_to_zero()?;
        }
        env_builder = env_builder.with_global_thread_pool(tp);
    }
    let configured = env_builder.commit();
    if !configured {
        warn!("`ort::environment::EnvironmentBuilder` was already configured");
    }

    let env = Environment::current()?;

    if mem_cfg.ort_arena == OrtArenaMode::Shared {
        match register_shared_cpu_arena(&env) {
            Ok(()) => SHARED_ARENA.mark_registered(),
            Err(err) => warn!("failed to register shared CPU arena allocator: {err:#}"),
        }
    }

    // `Environment`の数がゼロだとC API側で謎のdouble freeが起きてSEGVするため、プロセスの終了までゼロにならないようワークアラウンド。
    // プロセス終了時の`.fini_array`以降に`Environment::current()`を呼んで二重`CreateEnv`を起こすのも防ぐため、
    // 同じ`Arc<Environment>`を`SHARED_ARENA.env`に保持する。
    // TODO: このワークアラウンドによる microsoft/onnxruntime#24579 の可能性が否定しきれないため要調査。
    if let Err(env) = SHARED_ARENA.env.set(env) {
        std::mem::forget(env);
    }

    Ok(())
}

fn check_ort_status(api: &ort::sys::OrtApi, status: ort::sys::OrtStatusPtr) -> anyhow::Result<()> {
    if status.0.is_null() {
        return Ok(());
    }
    // SAFETY: `status` is a valid non-null `OrtStatus*` returned by ORT C API.
    let msg = unsafe {
        let ptr = (api.GetErrorMessage)(status.0);
        let msg = if ptr.is_null() {
            "unknown ORT error".to_owned()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        };
        (api.ReleaseStatus)(status.0);
        msg
    };
    bail!("{msg}")
}

struct CpuArenaMemInfoGuard(*mut ort::sys::OrtMemoryInfo);

impl CpuArenaMemInfoGuard {
    fn new(api: &ort::sys::OrtApi) -> anyhow::Result<Self> {
        let mut mem_info = ptr::null_mut();
        // SAFETY: valid out pointer passed to `CreateCpuMemoryInfo`.
        check_ort_status(api, unsafe {
            (api.CreateCpuMemoryInfo)(
                ort::sys::OrtAllocatorType::OrtArenaAllocator,
                ort::sys::OrtMemType::OrtMemTypeDefault,
                &mut mem_info,
            )
        })?;
        Ok(Self(mem_info))
    }

    fn as_ptr(&self) -> *const ort::sys::OrtMemoryInfo {
        self.0
    }
}

impl Drop for CpuArenaMemInfoGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: owned `OrtMemoryInfo*`.
            unsafe { (ort::api().ReleaseMemoryInfo)(self.0) };
        }
    }
}

fn register_shared_cpu_arena(env: &Environment) -> anyhow::Result<()> {
    let api = ort::api();
    let mem_info = CpuArenaMemInfoGuard::new(api)?;

    let keys = [
        c"initial_chunk_size_bytes".as_ptr(),
        c"arena_extend_strategy".as_ptr(),
    ];
    let values = [0usize, 1usize]; // on-demand initial chunk, kSameAsRequested
    let mut arena_cfg = ptr::null_mut();
    // SAFETY: `keys` and `values` have matching length `2`.
    check_ort_status(api, unsafe {
        (api.CreateArenaCfgV2)(keys.as_ptr(), values.as_ptr(), keys.len(), &mut arena_cfg)
    })?;

    struct ArenaCfgGuard(*mut ort::sys::OrtArenaCfg);
    impl Drop for ArenaCfgGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: owned `OrtArenaCfg*`.
                unsafe { (ort::api().ReleaseArenaCfg)(self.0) };
            }
        }
    }
    let _arena_cfg_guard = ArenaCfgGuard(arena_cfg);

    // SAFETY: `env`, `mem_info`, and `arena_cfg` are valid pointers.
    check_ort_status(api, unsafe {
        (api.CreateAndRegisterAllocatorV2)(
            env.ptr().cast_mut(),
            c"CPUExecutionProvider".as_ptr(),
            mem_info.as_ptr(),
            arena_cfg,
            ptr::null(),
            ptr::null(),
            0,
        )
    })?;

    Ok(())
}

fn unregister_shared_cpu_arena(env: &Environment) -> anyhow::Result<()> {
    let api = ort::api();
    let mem_info = CpuArenaMemInfoGuard::new(api)?;

    // SAFETY: `env` and `mem_info` are valid pointers; caller holds `SHARED_ARENA.lifecycle`
    // write lock with `live_sessions == 0`.
    check_ort_status(api, unsafe {
        (api.UnregisterAllocator)(env.ptr().cast_mut(), mem_info.as_ptr())
    })?;

    Ok(())
}

fn recycle_shared_cpu_arena_if_idle() {
    let Some(env) = SHARED_ARENA.env.get() else {
        return;
    };

    SHARED_ARENA.try_recycle_with(
        || unregister_shared_cpu_arena(env),
        || register_shared_cpu_arena(env),
    );
}

#[derive(Clone, Copy)]
struct TargetLibOnnxruntimeInfo<'a> {
    #[cfg(all(feature = "load-onnxruntime", windows))]
    dll: &'a libloading::Library,

    #[cfg(all(feature = "load-onnxruntime", not(windows)))]
    filename: &'a std::ffi::OsStr,

    #[cfg(not(feature = "load-onnxruntime"))]
    _marker: std::marker::PhantomData<&'a ()>,
}

impl TargetLibOnnxruntimeInfo<'_> {
    #[cfg(all(feature = "load-onnxruntime", windows))]
    fn message_for_version(self, version_string: impl Display) -> String {
        let Self { dll } = self;
        format!("`{dll:?}`はバージョン{version_string}のONNX Runtimeです")
    }

    #[cfg(all(feature = "load-onnxruntime", not(windows)))]
    fn message_for_version(self, version_string: impl Display) -> String {
        let Self { filename } = self;
        let filename = filename.to_string_lossy();
        format!("`{filename}`で指定されたONNX Runtimeはバージョン{version_string}です")
    }

    #[cfg(not(feature = "load-onnxruntime"))]
    fn message_for_version(self, version_string: impl Display) -> String {
        let Self { _marker } = self;
        format!("リンクされたONNX Runtimeはバージョン{version_string}です")
    }
}

impl InferenceRuntime for self::blocking::Onnxruntime {
    type Session = TrackedSession; // WASMでは`ort`を利用しないので、内部でasync-lockを用いてよいはず
    type RunContext = OnnxruntimeRunContext;

    const DISPLAY_NAME: &'static str = if cfg!(feature = "load-onnxruntime") {
        "現在ロードされているONNX Runtime"
    } else if cfg!(feature = "link-onnxruntime") {
        "現在リンクされているONNX Runtime"
    } else {
        panic!("either `load-onnxruntime` or `link-onnxruntime` must be enabled");
    };

    fn supported_devices(&self) -> crate::Result<SupportedDevices> {
        (|| {
            let cpu = CPUExecutionProvider::default().is_available()?;
            let cuda = CUDAExecutionProvider::default().is_available()?;
            let dml = DirectMLExecutionProvider::default().is_available()?;

            ensure!(cpu, "missing `CPUExecutionProvider`");

            Ok(SupportedDevices {
                cpu: true,
                cuda,
                dml,
            })
        })()
        .map_err(ErrorRepr::GetSupportedDevices)
        .map_err(Into::into)
    }

    fn test_gpu(&self, gpu: GpuSpec) -> anyhow::Result<()> {
        let sess_builder = &mut ort::session::builder::SessionBuilder::new()?;
        match gpu {
            GpuSpec::Cuda => CUDAExecutionProvider::default()
                .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
                .register(sess_builder),
            GpuSpec::Dml => DirectMLExecutionProvider::default().register(sess_builder),
        }
        .map_err(Into::into)
    }

    fn new_session(
        &self,
        model: &ModelBytes,
        options: InferenceSessionOptions,
    ) -> anyhow::Result<(
        Self::Session,
        Vec<ParamInfo<InputScalarKind>>,
        Vec<ParamInfo<OutputScalarKind>>,
    )> {
        static IS_VOICEVOX_ONNXRUNTIME: LazyLock<bool> =
            LazyLock::new(|| ort::info().starts_with("VOICEVOX ORT Build Info: "));

        let mem_cfg = MemoryConfig::get();
        let opt_level = match mem_cfg.effective_ort_opt_level() {
            OrtOptLevel::Level1 => GraphOptimizationLevel::Level1,
            OrtOptLevel::Level2 => GraphOptimizationLevel::Level2,
            OrtOptLevel::Level3 => GraphOptimizationLevel::Level3,
        };
        let mut builder = ort::session::Session::builder()?
            .with_optimization_level(opt_level)
            .map_err(ort::Error::<()>::from)?;

        if mem_cfg.ort_disable_prepacking {
            builder = builder
                .with_config_entry("session.disable_prepacking", "1")
                .map_err(ort::Error::<()>::from)?;
        }

        if mem_cfg.global_threads == 0 {
            builder = builder
                .with_intra_threads(options.cpu_num_threads.into())
                .map_err(ort::Error::<()>::from)?;
        }

        let use_shared_arena =
            options.device == DeviceSpec::Cpu && mem_cfg.ort_arena == OrtArenaMode::Shared;

        // Scope the shared-arena read lock strictly around session creation and counter update
        // so that `_arena_guard` is always released before `TrackedSession` is constructed
        // (preventing a self-deadlock if a later `?` drops `TrackedSession`).
        let (raw_sess, tracks_shared_arena) = {
            let _arena_guard = use_shared_arena.then(|| {
                SHARED_ARENA
                    .lifecycle
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
            });
            let track_shared_arena =
                use_shared_arena && SHARED_ARENA.arena_registered.load(Ordering::Acquire);

            match options.device {
                DeviceSpec::Cpu => {
                    if mem_cfg.should_flush_to_zero() {
                        builder = builder
                            .with_flush_to_zero()
                            .map_err(ort::Error::<()>::from)?;
                    }
                    if mem_cfg.ort_arena != OrtArenaMode::Default || mem_cfg.global_threads > 0 {
                        builder = builder
                            .with_parallel_execution(false)
                            .map_err(ort::Error::<()>::from)?
                            .with_intra_op_spinning(false)
                            .map_err(ort::Error::<()>::from)?
                            .with_inter_op_spinning(false)
                            .map_err(ort::Error::<()>::from)?;
                    }
                    match mem_cfg.ort_arena {
                        OrtArenaMode::Disabled => {
                            builder = builder
                                .with_memory_pattern(mem_cfg.ort_mem_pattern)
                                .map_err(ort::Error::<()>::from)?
                                .with_device_allocated_initializers()
                                .map_err(ort::Error::<()>::from)?;
                            CPUExecutionProvider::default()
                                .with_arena_allocator(false)
                                .register(&mut builder)?;
                        }
                        OrtArenaMode::Shared => {
                            builder = builder
                                .with_memory_pattern(mem_cfg.ort_mem_pattern)
                                .map_err(ort::Error::<()>::from)?
                                .with_device_allocated_initializers()
                                .map_err(ort::Error::<()>::from)?;
                            if track_shared_arena {
                                builder = builder
                                    .with_env_allocators()
                                    .map_err(ort::Error::<()>::from)?;
                            }
                        }
                        OrtArenaMode::Default => {}
                    }
                }
                DeviceSpec::Gpu(GpuSpec::Cuda) => {
                    CUDAExecutionProvider::default()
                        .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
                        .register(&mut builder)?;
                }
                DeviceSpec::Gpu(GpuSpec::Dml) => {
                    builder = builder
                        .with_parallel_execution(false)
                        .map_err(ort::Error::<()>::from)?
                        .with_memory_pattern(false)
                        .map_err(ort::Error::<()>::from)?;
                    DirectMLExecutionProvider::default().register(&mut builder)?;
                }
            };

            let sess = match model {
                ModelBytes::Onnx(onnx) => builder.commit_from_memory(onnx),
                ModelBytes::VvBin(bin) => {
                    ensure!(
                        *IS_VOICEVOX_ONNXRUNTIME,
                        "This ONNX Runtime does not support \"vv-bin\" format \
                         (note: load/link `voicevox_onnxruntime` instead of ` onnxruntime`)",
                    );
                    builder
                        .with_config_entry("session.use_vv_bin", "1")
                        .map_err(ort::Error::<()>::from)?
                        .commit_from_memory(bin)
                }
            }?;

            if track_shared_arena {
                SHARED_ARENA.live_sessions.fetch_add(1, Ordering::AcqRel);
                SHARED_ARENA.needs_recycle.store(true, Ordering::Release);
            }
            (sess, track_shared_arena)
        };

        let sess = TrackedSession::new(raw_sess, tracks_shared_arena);

        let (input_param_infos, output_param_infos) = {
            let sess_guard = sess.mutex().lock_blocking();
            let input_param_infos = sess_guard
                .inputs()
                .iter()
                .map(|info| {
                    let ValueType::Tensor { ty, .. } = info.dtype() else {
                        bail!(
                            "unexpected input value type for `{}`. currently `ONNX_TYPE_TENSOR` and \
                             `ONNX_TYPE_SPARSETENSOR` is supported",
                            info.name(),
                        );
                    };

                    let dt = match ty {
                        TensorElementType::Float32 => Ok(InputScalarKind::Float32),
                        TensorElementType::Uint8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8"),
                        TensorElementType::Int8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8"),
                        TensorElementType::Uint16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16"),
                        TensorElementType::Int16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16"),
                        TensorElementType::Int32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32"),
                        TensorElementType::Int64 => Ok(InputScalarKind::Int64),
                        TensorElementType::String => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING"),
                        TensorElementType::Bfloat16 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16")
                        }
                        TensorElementType::Float16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16"),
                        TensorElementType::Float64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE"),
                        TensorElementType::Uint32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32"),
                        TensorElementType::Uint64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64"),
                        TensorElementType::Bool => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL"),
                        TensorElementType::Complex64 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64")
                        }
                        TensorElementType::Complex128 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128")
                        }
                        TensorElementType::Float8E4M3FN => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN")
                        }
                        TensorElementType::Float8E4M3FNUZ => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ")
                        }
                        TensorElementType::Float8E5M2 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2")
                        }
                        TensorElementType::Float8E5M2FNUZ => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ")
                        }
                        TensorElementType::Uint4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4"),
                        TensorElementType::Int4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4"),
                        TensorElementType::Undefined => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED")
                        }
                    }
                    .map_err(|actual| {
                        anyhow!(
                            "unsupported input datatype `{actual}` for `{}`",
                            info.name(),
                        )
                    })?;

                    Ok(ParamInfo {
                        name: info.name().to_owned().into(),
                        dt,
                        ndim: info.dtype().tensor_shape().map(|s| s.len()),
                    })
                })
                .collect::<anyhow::Result<_>>()?;

            let output_param_infos = sess_guard
                .outputs()
                .iter()
                .map(|info| {
                    let ValueType::Tensor { ty, .. } = info.dtype() else {
                        bail!(
                            "unexpected output value type for `{}`. currently `ONNX_TYPE_TENSOR` and \
                             `ONNX_TYPE_SPARSETENSOR` is supported",
                            info.name(),
                        );
                    };

                    let dt = match ty {
                        TensorElementType::Float32 => Ok(OutputScalarKind::Float32),
                        TensorElementType::Uint8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8"),
                        TensorElementType::Int8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8"),
                        TensorElementType::Uint16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16"),
                        TensorElementType::Int16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16"),
                        TensorElementType::Int32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32"),
                        TensorElementType::Int64 => Ok(OutputScalarKind::Int64),
                        TensorElementType::String => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING"),
                        TensorElementType::Bfloat16 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16")
                        }
                        TensorElementType::Float16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16"),
                        TensorElementType::Float64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE"),
                        TensorElementType::Uint32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32"),
                        TensorElementType::Uint64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64"),
                        TensorElementType::Bool => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL"),
                        TensorElementType::Complex64 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64")
                        }
                        TensorElementType::Complex128 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128")
                        }
                        TensorElementType::Float8E4M3FN => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN")
                        }
                        TensorElementType::Float8E4M3FNUZ => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ")
                        }
                        TensorElementType::Float8E5M2 => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2")
                        }
                        TensorElementType::Float8E5M2FNUZ => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ")
                        }
                        TensorElementType::Uint4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4"),
                        TensorElementType::Int4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4"),
                        TensorElementType::Undefined => {
                            Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED")
                        }
                    }
                    .map_err(|actual| {
                        anyhow!(
                            "unsupported output datatype `{actual}` for `{}`",
                            info.name(),
                        )
                    })?;

                    Ok(ParamInfo {
                        name: info.name().to_owned().into(),
                        dt,
                        ndim: info.dtype().tensor_shape().map(|s| s.len()),
                    })
                })
                .collect::<anyhow::Result<_>>()?;

            (input_param_infos, output_param_infos)
        };

        Ok((sess, input_param_infos, output_param_infos))
    }

    fn run_blocking(
        OnnxruntimeRunContext { sess, inputs }: Self::RunContext,
    ) -> anyhow::Result<Vec<OutputTensor>> {
        let mut sess = sess.mutex().lock_blocking();
        if let Some(run_options) = shared_shrink_run_options()? {
            extract_outputs(&sess.run_with_options(inputs, run_options)?)
        } else {
            extract_outputs(&sess.run(inputs)?)
        }
    }

    async fn run_async(
        OnnxruntimeRunContext { sess, inputs }: Self::RunContext,
        cancellable: bool,
    ) -> anyhow::Result<Vec<OutputTensor>> {
        if cancellable {
            // `run_async` sets the termination flag on `RunOptions` if the future is dropped,
            // so cancellable runs always use an isolated per-invocation `RunOptions`.
            let run_options = build_fresh_cancellable_run_options()?;
            extract_outputs(
                &sess
                    .mutex()
                    .lock()
                    .await
                    .run_async(inputs, &run_options)?
                    .await?,
            )
        } else {
            ::blocking::unblock(move || {
                let mut sess = sess.mutex().lock_blocking();
                if let Some(run_options) = shared_shrink_run_options()? {
                    extract_outputs(&sess.run_with_options(inputs, run_options)?)
                } else {
                    extract_outputs(&sess.run(inputs)?)
                }
            })
            .await
        }
    }
}

fn shared_shrink_run_options() -> anyhow::Result<Option<&'static RunOptions>> {
    static CACHED_SHRINK_RUN_OPTIONS: OnceLock<RunOptions> = OnceLock::new();

    let mem_cfg = MemoryConfig::get();
    if mem_cfg.arena_shrink && mem_cfg.ort_arena != OrtArenaMode::Disabled {
        if let Some(run_options) = CACHED_SHRINK_RUN_OPTIONS.get() {
            return Ok(Some(run_options));
        }
        let mut run_options = RunOptions::new()?;
        run_options.add_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")?;
        let _ = CACHED_SHRINK_RUN_OPTIONS.set(run_options);
        Ok(CACHED_SHRINK_RUN_OPTIONS.get())
    } else {
        Ok(None)
    }
}

fn build_fresh_cancellable_run_options() -> anyhow::Result<RunOptions> {
    let mem_cfg = MemoryConfig::get();
    let mut run_options = RunOptions::new()?;
    if mem_cfg.arena_shrink && mem_cfg.ort_arena != OrtArenaMode::Disabled {
        run_options.add_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")?;
    }
    Ok(run_options)
}

pub(crate) struct OnnxruntimeRunContext {
    sess: Arc<TrackedSession>,
    inputs: Vec<(&'static str, ort::session::SessionInputValue<'static>)>,
}

impl OnnxruntimeRunContext {
    fn push_input(
        &mut self,
        name: &'static str,
        input: Array<
            impl PrimitiveTensorElementType + Debug + Clone + 'static,
            impl Dimension + 'static,
        >,
    ) -> anyhow::Result<()> {
        let input = ort::value::Value::from_array(input)?.into();
        self.inputs.push((name, input));
        Ok(())
    }
}

impl From<Arc<TrackedSession>> for OnnxruntimeRunContext {
    fn from(sess: Arc<TrackedSession>) -> Self {
        Self {
            sess,
            inputs: vec![],
        }
    }
}

impl PushInputTensor for OnnxruntimeRunContext {
    #[duplicate_item(
        method           T;
        [ push_int64 ]   [ i64 ];
        [ push_float32 ] [ f32 ];
    )]
    fn method(
        &mut self,
        name: &'static str,
        tensor: Array<T, impl Dimension + 'static>,
    ) -> anyhow::Result<()> {
        self.push_input(name, tensor)
    }
}

// FIXME: use ouroboros to reduce copies
fn extract_outputs(
    outputs: &ort::session::SessionOutputs<'_>,
) -> anyhow::Result<Vec<OutputTensor>> {
    (0..outputs.len())
        .map(|i| {
            let output = &outputs[i];

            let ValueType::Tensor { ty, .. } = output.dtype() else {
                bail!(
                    "unexpected output. currently `ONNX_TYPE_TENSOR` and `ONNX_TYPE_SPARSETENSOR`
                     is supported",
                );
            };

            match ty {
                TensorElementType::Int64 => {
                    let output = output.try_extract_array::<i64>()?;
                    Ok(OutputTensor::Int64(output.into_owned()))
                }
                TensorElementType::Float32 => {
                    let output = output.try_extract_array::<f32>()?;
                    Ok(OutputTensor::Float32(output.into_owned()))
                }
                _ => bail!("unexpected output tensor element data type"),
            }
        })
        .collect()
}

pub(crate) mod blocking {
    use ref_cast::{RefCastCustom, ref_cast_custom};

    use crate::{SupportedDevices, assert::assert_send_sync};

    use super::{super::super::InferenceRuntime, Inner};

    /// ONNX Runtime。
    ///
    /// シングルトンであり、インスタンスは高々一つ。インスタンスは[非同期版の`Onnxruntime`]と共有される。
    ///
    /// [非同期版の`Onnxruntime`]: crate::nonblocking::Onnxruntime
    #[cfg_attr(feature = "load-onnxruntime", doc = "```")]
    #[cfg_attr(not(feature = "load-onnxruntime"), doc = "```compile_fail")]
    /// # fn main() -> anyhow::Result<()> {
    /// # voicevox_core::blocking::Onnxruntime::load_once()
    /// #     .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
    /// #     .perform()?;
    /// #
    /// use std::ptr;
    ///
    /// let ort1 = voicevox_core::blocking::Onnxruntime::load_once().perform()?;
    /// let ort2 = voicevox_core::nonblocking::Onnxruntime::get().expect("`ort1`と同一のはず");
    /// assert!(ptr::addr_eq(ort1, ort2));
    /// # Ok(())
    /// # }
    /// ```
    #[cfg_attr(doc, doc(alias = "VoicevoxOnnxruntime"))]
    #[derive(Debug, RefCastCustom)]
    #[repr(transparent)]
    pub struct Onnxruntime(Inner);

    impl Onnxruntime {
        /// 必要なONNX Runtime 1.xの最小マイナーバージョン。
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_min_required_minor_version")
        )]
        pub const LIB_MIN_REQUIRED_MINOR_VERSION: u32 = 17;

        /// サポートされるONNX Runtime 1.xの最大マイナーバージョン。
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_max_supported_minor_version")
        )]
        pub const LIB_MAX_SUPPORTED_MINOR_VERSION: u32 = 29;

        /// 推奨されるONNX Runtimeのライブラリ名。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_NAME: &'static str = "voicevox_onnxruntime";

        /// 推奨されるONNX Runtimeのバージョン。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_VERSION: &'static str =
            include_str!("../../../../onnxruntime-recommended-version.txt");

        /// [`LIB_RECOMMENDED_NAME`]と[`LIB_RECOMMENDED_VERSION`]からなる動的ライブラリのファイル名。
        ///
        /// WindowsとAndroidでは[`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]と同じ。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        /// [`LIB_RECOMMENDED_VERSION`]: Self::LIB_RECOMMENDED_VERSION
        /// [`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]: Self::LIB_RECOMMENDED_UNVERSIONED_FILENAME
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_recommended_versioned_filename")
        )]
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_VERSIONED_FILENAME: &'static str = if cfg!(target_os = "linux") {
            const_format::concatcp!(
                "lib",
                Onnxruntime::LIB_RECOMMENDED_NAME,
                ".so.",
                Onnxruntime::LIB_RECOMMENDED_VERSION,
            )
        } else if cfg!(any(target_os = "macos", target_os = "ios")) {
            const_format::concatcp!(
                "lib",
                Onnxruntime::LIB_RECOMMENDED_NAME,
                ".",
                Onnxruntime::LIB_RECOMMENDED_VERSION,
                ".dylib",
            )
        } else {
            Self::LIB_RECOMMENDED_UNVERSIONED_FILENAME
        };

        /// [`LIB_RECOMMENDED_NAME`]からなる動的ライブラリのファイル名。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_recommended_unversioned_filename")
        )]
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_UNVERSIONED_FILENAME: &'static str = const_format::concatcp!(
            std::env::consts::DLL_PREFIX,
            Onnxruntime::LIB_RECOMMENDED_NAME,
            std::env::consts::DLL_SUFFIX,
        );

        #[ref_cast_custom]
        const fn new(inner: &Inner) -> &Self;

        /// インスタンスが既に作られているならそれを得る。
        ///
        /// 作られていなければ`None`を返す。
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_get"))]
        pub fn get() -> Option<&'static Self> {
            Inner::get().map(Self::new)
        }

        /// ONNX Runtimeをロードして初期化する。
        ///
        /// 対象のONNX Runtimeはバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>以降のものでなければならない。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しいONNX Runtimeに対しては[警告]を出す。
        ///
        /// 一度成功したら、以後は引数を無視して同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_load_once"))]
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub fn load_once() -> LoadOnce {
            LoadOnce::default()
        }

        /// ONNX Runtimeを初期化する。
        ///
        /// リンクされているONNX Runtimeがバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>よりも古い場合失敗する。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しい場合は[警告]を出す。
        ///
        /// 一度成功したら以後は同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_init_once"))]
        #[cfg(feature = "link-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "link-onnxruntime")))]
        pub fn init_once() -> crate::Result<&'static Self> {
            Inner::get_or_try_init().map(Onnxruntime::new)
        }

        #[cfg(test)]
        pub(crate) fn from_test_util_data() -> anyhow::Result<&'static Self> {
            #[cfg(feature = "load-onnxruntime")]
            {
                Self::load_once()
                    .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
                    .perform()
                    .map_err(Into::into)
            }

            #[cfg(feature = "link-onnxruntime")]
            {
                Self::init_once().map_err(Into::into)
            }
        }

        /// ONNX Runtimeとして利用可能なデバイスの情報を取得する。
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_create_supported_devices_json"))]
        pub fn supported_devices(&self) -> crate::Result<SupportedDevices> {
            <Self as InferenceRuntime>::supported_devices(self)
        }
    }

    const _: () = assert!(
        Onnxruntime::LIB_MIN_REQUIRED_MINOR_VERSION == super::LIB_MIN_REQUIRED_MINOR_VERSION,
    );
    const _: () = assert!(
        Onnxruntime::LIB_MAX_SUPPORTED_MINOR_VERSION == super::LIB_MAX_SUPPORTED_MINOR_VERSION,
    );
    assert_send_sync!(Onnxruntime);

    /// [`Onnxruntime::load_once`]のビルダー。
    #[cfg(feature = "load-onnxruntime")]
    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct LoadOnce {
        filename: std::ffi::OsString,
    }

    #[cfg(feature = "load-onnxruntime")]
    impl Default for LoadOnce {
        fn default() -> Self {
            let filename = Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME.into();
            Self { filename }
        }
    }

    #[cfg(feature = "load-onnxruntime")]
    impl LoadOnce {
        /// ONNX Runtimeのファイル名（モジュール名）もしくはファイルパスを指定する。
        ///
        /// `dlopen`/[`LoadLibraryExW`]の引数に使われる。デフォルトは[`Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME`]。
        ///
        /// [`LoadLibraryExW`]:
        /// https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexw
        pub fn filename(mut self, filename: impl Into<std::ffi::OsString>) -> Self {
            self.filename = filename.into();
            self
        }

        /// 実行する。
        pub fn perform(self) -> crate::Result<&'static Onnxruntime> {
            Inner::get_or_try_init(&self.filename).map(Onnxruntime::new)
        }
    }
}

pub(crate) mod nonblocking {
    use ref_cast::{RefCastCustom, ref_cast_custom};

    use crate::{SupportedDevices, assert::assert_send_sync};

    /// ONNX Runtime。
    ///
    /// シングルトンであり、インスタンスは高々一つ。インスタンスは[ブロッキング版の`Onnxruntime`]と共有される。
    ///
    /// [ブロッキング版の`Onnxruntime`]: crate::blocking::Onnxruntime
    #[cfg_attr(feature = "load-onnxruntime", doc = "```")]
    #[cfg_attr(not(feature = "load-onnxruntime"), doc = "```compile_fail")]
    /// # #[pollster::main]
    /// # async fn main() -> anyhow::Result<()> {
    /// # voicevox_core::blocking::Onnxruntime::load_once()
    /// #     .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
    /// #     .perform()?;
    /// #
    /// use std::ptr;
    ///
    /// let ort1 = voicevox_core::nonblocking::Onnxruntime::load_once()
    ///     .perform()
    ///     .await?;
    /// let ort2 = voicevox_core::blocking::Onnxruntime::get().expect("`ort1`と同一のはず");
    /// assert!(ptr::addr_eq(ort1, ort2));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Performance
    ///
    /// [blocking]クレートにより動いている。詳しくは[`nonblocking`モジュールのドキュメント]を参照。
    ///
    /// [blocking]: https://docs.rs/crate/blocking
    /// [`nonblocking`モジュールのドキュメント]: crate::nonblocking
    #[derive(Debug, RefCastCustom)]
    #[repr(transparent)]
    pub struct Onnxruntime(pub(crate) super::blocking::Onnxruntime);

    impl Onnxruntime {
        /// 必要なONNX Runtime 1.xの最小マイナーバージョン。
        pub const LIB_MIN_REQUIRED_MINOR_VERSION: u32 = 17;

        /// サポートされるONNX Runtime 1.xの最大マイナーバージョン。
        pub const LIB_MAX_SUPPORTED_MINOR_VERSION: u32 = 29;

        /// 推奨されるONNX Runtimeのライブラリ名。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        // ブロッキング版と等しいことはテストで担保
        pub const LIB_RECOMMENDED_NAME: &'static str = "voicevox_onnxruntime";

        /// 推奨されるONNX Runtimeのバージョン。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        // ブロッキング版と等しいことはテストで担保
        pub const LIB_RECOMMENDED_VERSION: &'static str =
            include_str!("../../../../onnxruntime-recommended-version.txt");

        /// [`LIB_RECOMMENDED_NAME`]と[`LIB_RECOMMENDED_VERSION`]からなる動的ライブラリのファイル名。
        ///
        /// WindowsとAndroidでは[`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]と同じ。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        /// [`LIB_RECOMMENDED_VERSION`]: Self::LIB_RECOMMENDED_VERSION
        /// [`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]: Self::LIB_RECOMMENDED_UNVERSIONED_FILENAME
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_VERSIONED_FILENAME: &'static str =
            super::blocking::Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME;

        /// [`LIB_RECOMMENDED_NAME`]からなる動的ライブラリのファイル名。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_UNVERSIONED_FILENAME: &'static str =
            super::blocking::Onnxruntime::LIB_RECOMMENDED_UNVERSIONED_FILENAME;

        #[ref_cast_custom]
        pub(crate) const fn from_blocking(blocking: &super::blocking::Onnxruntime) -> &Self;

        /// インスタンスが既に作られているならそれを得る。
        ///
        /// 作られていなければ`None`を返す。
        pub fn get() -> Option<&'static Self> {
            super::blocking::Onnxruntime::get().map(Self::from_blocking)
        }

        /// ONNX Runtimeをロードして初期化する。
        ///
        /// 対象のONNX Runtimeはバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>以降のものでなければならない。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しいONNX Runtimeに対しては[警告]を出す。
        ///
        /// 一度成功したら、以後は引数を無視して同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub fn load_once() -> LoadOnce {
            LoadOnce::default()
        }

        /// ONNX Runtimeを初期化する。
        ///
        /// リンクされているONNX Runtimeがバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>よりも古い場合失敗する。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しい場合は[警告]を出す。
        ///
        /// 一度成功したら以後は同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg(feature = "link-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "link-onnxruntime")))]
        pub async fn init_once() -> crate::Result<&'static Self> {
            let inner = crate::task::asyncify(super::blocking::Onnxruntime::init_once).await?;
            Ok(Self::from_blocking(inner))
        }

        #[cfg(test)]
        pub(crate) async fn from_test_util_data() -> anyhow::Result<&'static Self> {
            crate::task::asyncify(super::blocking::Onnxruntime::from_test_util_data)
                .await
                .map(Self::from_blocking)
        }

        /// ONNX Runtimeとして利用可能なデバイスの情報を取得する。
        pub fn supported_devices(&self) -> crate::Result<SupportedDevices> {
            self.0.supported_devices()
        }
    }

    const _: () = assert!(
        Onnxruntime::LIB_MIN_REQUIRED_MINOR_VERSION == super::LIB_MIN_REQUIRED_MINOR_VERSION,
    );
    const _: () = assert!(
        Onnxruntime::LIB_MAX_SUPPORTED_MINOR_VERSION == super::LIB_MAX_SUPPORTED_MINOR_VERSION,
    );
    assert_send_sync!(Onnxruntime);

    /// [`Onnxruntime::load_once`]のビルダー。
    #[cfg(feature = "load-onnxruntime")]
    #[derive(Default, derive_more::Debug)]
    #[debug("{_0:?}")]
    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    pub struct LoadOnce(super::blocking::LoadOnce);

    #[cfg(feature = "load-onnxruntime")]
    impl LoadOnce {
        /// ONNX Runtimeのファイル名（モジュール名）もしくはファイルパスを指定する。
        ///
        /// `dlopen`/[`LoadLibraryExW`]の引数に使われる。デフォルトは[`Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME`]。
        ///
        /// [`LoadLibraryExW`]:
        /// https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexw
        pub fn filename(self, filename: impl Into<std::ffi::OsString>) -> Self {
            Self(self.0.filename(filename))
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<&'static Onnxruntime> {
            let inner = crate::task::asyncify(|| self.0.perform()).await?;
            Ok(Onnxruntime::from_blocking(inner))
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    #[cfg(feature = "load-onnxruntime")]
    #[test]
    fn assert_same_lib_names_and_versions() {
        use pretty_assertions::assert_eq;

        assert_eq!(
            super::blocking::Onnxruntime::LIB_RECOMMENDED_NAME,
            super::nonblocking::Onnxruntime::LIB_RECOMMENDED_NAME,
        );
        assert_eq!(
            super::blocking::Onnxruntime::LIB_RECOMMENDED_VERSION,
            super::nonblocking::Onnxruntime::LIB_RECOMMENDED_VERSION,
        );
    }

    #[rstest]
    fn supported_devices_works() {
        let result = super::blocking::Onnxruntime::from_test_util_data()
            .and_then(|o| o.supported_devices().map_err(Into::into));
        // 環境によって結果が変わるので、関数呼び出しが成功するかどうかの確認のみ行う
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn shared_arena_state_recycles_only_when_idle_and_dirty() {
        use std::sync::atomic::Ordering;

        let state = super::SharedArenaState::new();
        let mut unreg_calls = 0usize;
        let mut rereg_calls = 0usize;

        // Not registered yet -> no-op.
        state.try_recycle_with(
            || {
                unreg_calls += 1;
                Ok(())
            },
            || {
                rereg_calls += 1;
                Ok(())
            },
        );
        assert_eq!((unreg_calls, rereg_calls), (0, 0));

        // Registered but never used -> no-op.
        state.mark_registered();
        state.try_recycle_with(
            || {
                unreg_calls += 1;
                Ok(())
            },
            || {
                rereg_calls += 1;
                Ok(())
            },
        );
        assert_eq!((unreg_calls, rereg_calls), (0, 0));

        // Active session present -> skipped.
        state.live_sessions.fetch_add(1, Ordering::AcqRel);
        state.needs_recycle.store(true, Ordering::Release);
        state.try_recycle_with(
            || {
                unreg_calls += 1;
                Ok(())
            },
            || {
                rereg_calls += 1;
                Ok(())
            },
        );
        assert_eq!((unreg_calls, rereg_calls), (0, 0));

        // Last session dropped -> unregisters and re-registers once.
        state.live_sessions.fetch_sub(1, Ordering::AcqRel);
        state.try_recycle_with(
            || {
                unreg_calls += 1;
                Ok(())
            },
            || {
                rereg_calls += 1;
                Ok(())
            },
        );
        assert_eq!((unreg_calls, rereg_calls), (1, 1));
        assert!(state.arena_registered.load(Ordering::Acquire));
        assert!(!state.needs_recycle.load(Ordering::Acquire));

        // Redundant ABA trigger -> skipped since `needs_recycle` was cleared.
        state.try_recycle_with(
            || {
                unreg_calls += 1;
                Ok(())
            },
            || {
                rereg_calls += 1;
                Ok(())
            },
        );
        assert_eq!((unreg_calls, rereg_calls), (1, 1));

        // Failed re-registration marks `arena_registered = false`.
        state.needs_recycle.store(true, Ordering::Release);
        state.try_recycle_with(
            || {
                unreg_calls += 1;
                Ok(())
            },
            || {
                rereg_calls += 1;
                anyhow::bail!("simulated re-register failure")
            },
        );
        assert_eq!((unreg_calls, rereg_calls), (2, 2));
        assert!(!state.arena_registered.load(Ordering::Acquire));
    }
}
