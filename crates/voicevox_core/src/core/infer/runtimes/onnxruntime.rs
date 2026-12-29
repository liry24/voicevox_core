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
    ffi::{CStr, CString},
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
enum SessionSlot {
    Exclusive(async_lock::Mutex<ort::session::Session>),
    Concurrent {
        sess: ort::session::Session,
        input_names: Box<[CString]>,
        output_names: Vec<CString>,
    },
}

#[derive(Debug)]
pub(crate) struct TrackedSession {
    inner: Option<SessionSlot>,
    tracks_shared_arena: bool,
}

impl TrackedSession {
    fn new_exclusive(sess: ort::session::Session, tracks_shared_arena: bool) -> Self {
        Self {
            inner: Some(SessionSlot::Exclusive(async_lock::Mutex::new(sess))),
            tracks_shared_arena,
        }
    }

    fn new_concurrent(
        sess: ort::session::Session,
        input_names: Box<[CString]>,
        output_names: Vec<CString>,
        tracks_shared_arena: bool,
    ) -> Self {
        Self {
            inner: Some(SessionSlot::Concurrent {
                sess,
                input_names,
                output_names,
            }),
            tracks_shared_arena,
        }
    }

    fn slot(&self) -> &SessionSlot {
        self.inner
            .as_ref()
            .expect("session is only taken during Drop")
    }
}

impl Drop for TrackedSession {
    fn drop(&mut self) {
        // Destroy the underlying `OrtSession` first so its `std::shared_ptr<IAllocator>`
        // reference to the shared CPU BFCArena is released before unregistering the arena.
        // Because every in-flight inference holds an `Arc<TrackedSession>` and releases all
        // output `OrtValue*`s before returning, no `OrtApi::Run` call or output tensor can
        // outlive this drop.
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
        self.new_session_with_concurrency(model, options, MemoryConfig::get().concurrent_sessions)
    }

    fn run_blocking(
        OnnxruntimeRunContext { sess, inputs }: Self::RunContext,
    ) -> anyhow::Result<Vec<OutputTensor>> {
        run_tracked_blocking(&sess, inputs, None)
    }

    async fn run_async(
        OnnxruntimeRunContext { sess, inputs }: Self::RunContext,
        cancellable: bool,
    ) -> anyhow::Result<Vec<OutputTensor>> {
        if cancellable {
            // Route both `Exclusive` and `Concurrent` sessions through `blocking::unblock` with
            // a shared `Arc<RunOptions>` termination guard instead of `ort::Session::run_async`:
            // the blocking worker owns `Arc<TrackedSession>`, `inputs`, and `Arc<RunOptions>`
            // (and holds the `Exclusive` mutex guard when applicable) until `OrtApi::Run`
            // actually returns, preventing UAF on unload, early mutex unlock, and leaked CStrings
            // if the future is dropped while pending.
            let run_options = Arc::new(build_fresh_run_options()?);
            let mut terminate_guard = TerminateOnDrop::new(Arc::clone(&run_options));
            let worker_run_options = Arc::clone(&run_options);
            let result = ::blocking::unblock(move || {
                run_tracked_blocking(&sess, inputs, Some(worker_run_options))
            })
            .await;
            terminate_guard.disarm();
            result
        } else {
            ::blocking::unblock(move || run_tracked_blocking(&sess, inputs, None)).await
        }
    }
}

type NewSessionResult = (
    TrackedSession,
    Vec<ParamInfo<InputScalarKind>>,
    Vec<ParamInfo<OutputScalarKind>>,
);

/// Restores the calling x86/x86_64 OS thread's MXCSR register on drop so ORT's
/// `session.set_denormal_as_zero` (`std::call_once -> SetDenormalAsZero`) cannot permanently
/// flip `FTZ`/`DAZ` on a host runtime thread (e.g. Go CGO threads).
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse")
))]
fn read_mxcsr() -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: SSE `stmxcsr` is baseline on x86_64 (and gated by `target_feature = "sse"` on x86)
    // and writes 4 bytes into the stack slot `csr`.
    unsafe {
        std::arch::asm!(
            "stmxcsr [{}]",
            in(reg) &mut csr,
            options(nostack, preserves_flags),
        );
    }
    csr
}

/// # Safety
/// `csr` must be a valid MXCSR bit pattern (reserved bits cleared) that restores a Rust/LLVM
/// compatible floating-point environment on the current thread.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse")
))]
unsafe fn write_mxcsr(csr: u32) {
    // SAFETY: Caller guarantees `csr` is a valid MXCSR bit pattern for `ldmxcsr`.
    unsafe {
        std::arch::asm!(
            "ldmxcsr [{}]",
            in(reg) &csr,
            options(readonly, nostack, preserves_flags),
        );
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse")
))]
struct MxcsrGuard(u32);

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse")
))]
impl MxcsrGuard {
    fn save() -> Self {
        Self(read_mxcsr())
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse")
))]
impl Drop for MxcsrGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was captured by `read_mxcsr()` on this same thread before ORT ran.
        unsafe { write_mxcsr(self.0) };
    }
}

#[cfg(target_arch = "aarch64")]
struct MxcsrGuard(u64);

#[cfg(target_arch = "aarch64")]
impl MxcsrGuard {
    fn save() -> Self {
        let fpcr: u64;
        // SAFETY: reading the thread's own `fpcr` control register has no memory side effects.
        unsafe {
            std::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
        }
        Self(fpcr)
    }
}

#[cfg(target_arch = "aarch64")]
impl Drop for MxcsrGuard {
    fn drop(&mut self) {
        // SAFETY: restores the exact `fpcr` captured on this thread prior to ORT session creation.
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) self.0, options(nomem, nostack, preserves_flags));
        }
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse"),
    target_arch = "aarch64",
)))]
struct MxcsrGuard;

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse"),
    target_arch = "aarch64",
)))]
impl MxcsrGuard {
    fn save() -> Self {
        Self
    }
}

impl self::blocking::Onnxruntime {
    fn new_session_with_concurrency(
        &self,
        model: &ModelBytes,
        options: InferenceSessionOptions,
        concurrent_sessions: bool,
    ) -> anyhow::Result<NewSessionResult> {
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

        let use_concurrent = concurrent_sessions && options.device == DeviceSpec::Cpu;
        if use_concurrent && mem_cfg.global_threads == 0 && options.cpu_num_threads == 0 {
            warn!(
                "VV_CORE_CONCURRENT_SESSIONS=true with VV_CORE_GLOBAL_THREADS=0 and \
                 cpu_num_threads=0 lets each concurrent session use all logical CPU cores; \
                 set cpu_num_threads explicitly (e.g. 1 or 2) to avoid thread oversubscription"
            );
        }
        let use_shared_arena =
            options.device == DeviceSpec::Cpu && mem_cfg.ort_arena == OrtArenaMode::Shared;

        // Scope the shared-arena read lock strictly around session creation and counter update
        // so that `_arena_guard` is always released before `TrackedSession` is constructed
        // (preventing a self-deadlock if a later `?` drops `TrackedSession`).
        let (raw_sess, cached_names, tracks_shared_arena) = {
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
                    // When the global thread pool is active (`global_threads > 0`), ORT worker
                    // threads already enable FTZ/DAZ via `GlobalThreadPoolOptions::with_flush_to_zero`.
                    // Only configure per-session FTZ when per-session pools are used, and guard
                    // the caller thread's MXCSR/FPCR around `commit_from_memory` below.
                    if mem_cfg.should_flush_to_zero() && mem_cfg.global_threads == 0 {
                        builder = builder
                            .with_flush_to_zero()
                            .map_err(ort::Error::<()>::from)?;
                    }
                    if mem_cfg.ort_arena != OrtArenaMode::Default
                        || mem_cfg.global_threads > 0
                        || use_concurrent
                    {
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
                            } else {
                                CPUExecutionProvider::default()
                                    .with_arena_allocator(false)
                                    .register(&mut builder)?;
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

            let sess = {
                let _mxcsr_guard = MxcsrGuard::save();
                match model {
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
                }
            }?;

            // Validate input/output CStrings before incrementing `live_sessions` so a NUL-byte
            // error never leaks an unmatched counter increment.
            let cached_names = if use_concurrent {
                let input_names = sess
                    .inputs()
                    .iter()
                    .map(|i| {
                        CString::new(i.name()).with_context(|| {
                            format!(
                                "ONNX input name {:?} contains an interior NUL byte",
                                i.name()
                            )
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?
                    .into_boxed_slice();
                let output_names = sess
                    .outputs()
                    .iter()
                    .map(|o| {
                        CString::new(o.name()).with_context(|| {
                            format!(
                                "ONNX output name {:?} contains an interior NUL byte",
                                o.name()
                            )
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                Some((input_names, output_names))
            } else {
                None
            };

            if track_shared_arena {
                SHARED_ARENA.live_sessions.fetch_add(1, Ordering::AcqRel);
                SHARED_ARENA.needs_recycle.store(true, Ordering::Release);
            }
            (sess, cached_names, track_shared_arena)
        };

        let sess = match cached_names {
            Some((input_names, output_names)) => TrackedSession::new_concurrent(
                raw_sess,
                input_names,
                output_names,
                tracks_shared_arena,
            ),
            None => TrackedSession::new_exclusive(raw_sess, tracks_shared_arena),
        };

        let (input_param_infos, output_param_infos) = match sess.slot() {
            SessionSlot::Exclusive(mu) => {
                let sess_guard = mu.lock_blocking();
                extract_param_infos(&sess_guard)?
            }
            SessionSlot::Concurrent { sess, .. } => extract_param_infos(sess)?,
        };

        Ok((sess, input_param_infos, output_param_infos))
    }
}

type SessionParamInfos = (
    Vec<ParamInfo<InputScalarKind>>,
    Vec<ParamInfo<OutputScalarKind>>,
);

fn extract_param_infos(sess: &ort::session::Session) -> anyhow::Result<SessionParamInfos> {
    let input_param_infos = sess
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
                TensorElementType::Bfloat16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16"),
                TensorElementType::Float16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16"),
                TensorElementType::Float64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE"),
                TensorElementType::Uint32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32"),
                TensorElementType::Uint64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64"),
                TensorElementType::Bool => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL"),
                TensorElementType::Complex64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64"),
                TensorElementType::Complex128 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128"),
                TensorElementType::Float8E4M3FN => {
                    Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN")
                }
                TensorElementType::Float8E4M3FNUZ => {
                    Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ")
                }
                TensorElementType::Float8E5M2 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2"),
                TensorElementType::Float8E5M2FNUZ => {
                    Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ")
                }
                TensorElementType::Uint4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4"),
                TensorElementType::Int4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4"),
                TensorElementType::Undefined => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED"),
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

    let output_param_infos = sess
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
                TensorElementType::Bfloat16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16"),
                TensorElementType::Float16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16"),
                TensorElementType::Float64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE"),
                TensorElementType::Uint32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32"),
                TensorElementType::Uint64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64"),
                TensorElementType::Bool => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL"),
                TensorElementType::Complex64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64"),
                TensorElementType::Complex128 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128"),
                TensorElementType::Float8E4M3FN => {
                    Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN")
                }
                TensorElementType::Float8E4M3FNUZ => {
                    Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ")
                }
                TensorElementType::Float8E5M2 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2"),
                TensorElementType::Float8E5M2FNUZ => {
                    Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ")
                }
                TensorElementType::Uint4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4"),
                TensorElementType::Int4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4"),
                TensorElementType::Undefined => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED"),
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

    Ok((input_param_infos, output_param_infos))
}

/// Signals `OrtApi::RunOptionsSetTerminate` if a cancellable async run is dropped before
/// completion. Because both this guard and the blocking worker hold an `Arc<RunOptions>`,
/// `ReleaseRunOptions` cannot execute until both `OrtApi::Run` and this guard have finished.
struct TerminateOnDrop {
    run_options: Arc<RunOptions>,
    disarmed: bool,
}

impl TerminateOnDrop {
    fn new(run_options: Arc<RunOptions>) -> Self {
        Self {
            run_options,
            disarmed: false,
        }
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for TerminateOnDrop {
    fn drop(&mut self) {
        if !self.disarmed
            && let Err(err) = self.run_options.terminate()
        {
            warn!("failed to signal termination for cancellable ORT run: {err:#}");
        }
    }
}

fn run_tracked_blocking(
    tracked: &TrackedSession,
    inputs: Vec<(&'static str, ort::session::SessionInputValue<'static>)>,
    run_options_override: Option<Arc<RunOptions>>,
) -> anyhow::Result<Vec<OutputTensor>> {
    match tracked.slot() {
        SessionSlot::Exclusive(mu) => {
            let mut sess = mu.lock_blocking();
            if let Some(run_options) = run_options_override.as_deref() {
                extract_outputs(&sess.run_with_options(inputs, run_options)?)
            } else if let Some(run_options) = shared_shrink_run_options()? {
                extract_outputs(&sess.run_with_options(inputs, run_options)?)
            } else {
                extract_outputs(&sess.run(inputs)?)
            }
        }
        SessionSlot::Concurrent {
            sess,
            input_names,
            output_names,
        } => run_concurrent_blocking(
            sess,
            input_names,
            output_names,
            inputs,
            run_options_override,
        ),
    }
}

fn run_concurrent_blocking(
    sess: &ort::session::Session,
    cached_input_names: &[CString],
    output_names: &[CString],
    inputs: Vec<(&'static str, ort::session::SessionInputValue<'static>)>,
    run_options_override: Option<Arc<RunOptions>>,
) -> anyhow::Result<Vec<OutputTensor>> {
    enum InputNameSlot<'a> {
        Cached(&'a CStr),
        Fallback(usize),
    }

    let api = ort::api();
    let mut fallback_input_names: Vec<CString> = Vec::new();
    let mut input_name_slots: Vec<InputNameSlot<'_>> = Vec::with_capacity(inputs.len());
    for (name, _) in &inputs {
        if let Some(cstr) = cached_input_names
            .iter()
            .find(|cached| cached.as_bytes() == name.as_bytes())
        {
            input_name_slots.push(InputNameSlot::Cached(cstr.as_c_str()));
        } else {
            let cstr = CString::new(*name).with_context(|| {
                format!("ONNX input name {name:?} contains an interior NUL byte")
            })?;
            let idx = fallback_input_names.len();
            fallback_input_names.push(cstr);
            input_name_slots.push(InputNameSlot::Fallback(idx));
        }
    }
    // Materialize raw pointers only after `fallback_input_names` is frozen so no `CString` move
    // or `Vec` reallocation can invalidate a previously derived `as_ptr()`.
    let input_name_ptrs: Vec<*const std::ffi::c_char> = input_name_slots
        .iter()
        .map(|slot| match *slot {
            InputNameSlot::Cached(cstr) => cstr.as_ptr(),
            InputNameSlot::Fallback(idx) => fallback_input_names[idx].as_ptr(),
        })
        .collect();
    let input_value_ptrs: Vec<*const ort::sys::OrtValue> =
        inputs.iter().map(|(_, v)| v.ptr()).collect();
    let output_name_ptrs: Vec<*const std::ffi::c_char> =
        output_names.iter().map(|s| s.as_ptr()).collect();

    // Reuse the immutable process-wide `shared_shrink_run_options()` when no per-call
    // cancellable `run_options_override` is supplied (avoiding per-slice ORT C API alloc/free).
    // `OrtApi::Run` takes `const OrtRunOptions*` and never mutates it when `terminate()` is unused.
    let shared_ro = if run_options_override.is_none() {
        shared_shrink_run_options()?
    } else {
        None
    };
    let run_options_ptr = run_options_override
        .as_deref()
        .or(shared_ro)
        .map_or(ptr::null(), |ro| ro.ptr());

    struct OrtValuesGuard(Vec<*mut ort::sys::OrtValue>);
    impl Drop for OrtValuesGuard {
        fn drop(&mut self) {
            let api = ort::api();
            for &v in &self.0 {
                if !v.is_null() {
                    // SAFETY: owned `OrtValue*` returned by `OrtApi::Run`.
                    unsafe { (api.ReleaseValue)(v) };
                }
            }
        }
    }

    let mut out_guard = OrtValuesGuard(vec![ptr::null_mut(); output_names.len()]);

    let input_name_ptr = if input_name_ptrs.is_empty() {
        ptr::null()
    } else {
        input_name_ptrs.as_ptr()
    };
    let input_value_ptr = if input_value_ptrs.is_empty() {
        ptr::null()
    } else {
        input_value_ptrs.as_ptr()
    };
    let output_name_ptr = if output_name_ptrs.is_empty() {
        ptr::null()
    } else {
        output_name_ptrs.as_ptr()
    };
    let output_values_ptr = if out_guard.0.is_empty() {
        ptr::null_mut()
    } else {
        out_guard.0.as_mut_ptr()
    };

    // SAFETY: ONNX Runtime `InferenceSession::Run` on `CPUExecutionProvider` is thread-safe
    // for concurrent invocations over immutable session weights. The caller holds
    // `Arc<TrackedSession>` across this call (ensuring `OrtSession*` and any shared CPU arena
    // outlive both `OrtApi::Run` and `out_guard` drop); `input_name_ptrs`, `input_value_ptrs`,
    // and `out_guard` are unique to this call, and `run_options_ptr` points either to a per-call
    // `RunOptions` or to the immutable process-wide `shared_shrink_run_options()` (never mutated
    // after `OnceLock` initialization).
    check_ort_status(api, unsafe {
        (api.Run)(
            sess.ptr().cast_mut(),
            run_options_ptr,
            input_name_ptr,
            input_value_ptr,
            input_value_ptrs.len(),
            output_name_ptr,
            output_name_ptrs.len(),
            output_values_ptr,
        )
    })?;

    struct TensorInfoGuard(*mut ort::sys::OrtTensorTypeAndShapeInfo);
    impl Drop for TensorInfoGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: owned `OrtTensorTypeAndShapeInfo*`.
                unsafe { (ort::api().ReleaseTensorTypeAndShapeInfo)(self.0) };
            }
        }
    }

    let mut results = Vec::with_capacity(out_guard.0.len());
    for &val_ptr in &out_guard.0 {
        ensure!(!val_ptr.is_null(), "ORT returned null output OrtValue");

        let mut is_tensor: std::ffi::c_int = 0;
        // SAFETY: `val_ptr` is a valid non-null `OrtValue*` owned by `out_guard`.
        check_ort_status(api, unsafe { (api.IsTensor)(val_ptr, &mut is_tensor) })?;
        ensure!(
            is_tensor != 0,
            "unexpected output. currently `ONNX_TYPE_TENSOR` is supported",
        );

        let mut info_ptr = ptr::null_mut();
        // SAFETY: `val_ptr` has been verified as a tensor `OrtValue*`.
        check_ort_status(api, unsafe {
            (api.GetTensorTypeAndShape)(val_ptr, &mut info_ptr)
        })?;
        ensure!(
            !info_ptr.is_null(),
            "ORT returned null OrtTensorTypeAndShapeInfo",
        );
        let info_guard = TensorInfoGuard(info_ptr);

        let mut elem_type =
            ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        // SAFETY: `info_guard.0` is a valid non-null `OrtTensorTypeAndShapeInfo*`.
        check_ort_status(api, unsafe {
            (api.GetTensorElementType)(info_guard.0, &mut elem_type)
        })?;

        let mut ndim: usize = 0;
        // SAFETY: `info_guard.0` is a valid non-null `OrtTensorTypeAndShapeInfo*`.
        check_ort_status(api, unsafe {
            (api.GetDimensionsCount)(info_guard.0, &mut ndim)
        })?;

        let mut dims_i64 = vec![0i64; ndim];
        if ndim > 0 {
            // SAFETY: `dims_i64` has length `ndim` matching `GetDimensionsCount`.
            check_ort_status(api, unsafe {
                (api.GetDimensions)(info_guard.0, dims_i64.as_mut_ptr(), ndim)
            })?;
        }
        let shape: Vec<usize> = dims_i64
            .iter()
            .map(|&d| usize::try_from(d).context("negative ORT output tensor dimension"))
            .collect::<anyhow::Result<_>>()?;
        let num_elems = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .context("ORT output tensor element count overflow")?;

        let mut data_ptr: *mut std::ffi::c_void = ptr::null_mut();
        if num_elems > 0 {
            // SAFETY: `val_ptr` is a valid non-null tensor `OrtValue*` owned by `out_guard`.
            check_ort_status(api, unsafe {
                (api.GetTensorMutableData)(val_ptr, &mut data_ptr)
            })?;
        }

        match elem_type {
            ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
                // SAFETY: `val_ptr` is a live FLOAT tensor with `num_elems` elements owned by
                // `out_guard`; `copy_tensor_slice` checks nullity, alignment, and byte bounds.
                let data =
                    unsafe { copy_tensor_slice::<f32>(data_ptr.cast_const(), num_elems, "f32") }?;
                results.push(OutputTensor::Float32(ndarray::ArrayD::from_shape_vec(
                    ndarray::IxDyn(&shape),
                    data,
                )?));
            }
            ort::sys::ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => {
                // SAFETY: `val_ptr` is a live INT64 tensor with `num_elems` elements owned by
                // `out_guard`; `copy_tensor_slice` checks nullity, alignment, and byte bounds.
                let data =
                    unsafe { copy_tensor_slice::<i64>(data_ptr.cast_const(), num_elems, "i64") }?;
                results.push(OutputTensor::Int64(ndarray::ArrayD::from_shape_vec(
                    ndarray::IxDyn(&shape),
                    data,
                )?));
            }
            other => bail!("unexpected output tensor element data type: {other:?}"),
        }
    }

    Ok(results)
}

/// Copies `num_elems` contiguous elements of type `T` from an ORT tensor buffer into an owned
/// `Vec<T>`, returning an error (rather than panicking across C FFI) if the pointer is null,
/// misaligned for `T`, or exceeds `isize::MAX` bytes.
///
/// # Safety
///
/// When `num_elems > 0`, `data_ptr` must point to an initialized, readable allocation of at least
/// `num_elems * size_of::<T>()` bytes that remains valid and unmutated for the duration of this
/// call.
unsafe fn copy_tensor_slice<T: Copy>(
    data_ptr: *const std::ffi::c_void,
    num_elems: usize,
    type_name: &'static str,
) -> anyhow::Result<Vec<T>> {
    if num_elems == 0 {
        return Ok(Vec::new());
    }
    ensure!(
        !data_ptr.is_null(),
        "ORT returned null tensor data pointer for {type_name}",
    );
    let byte_len = num_elems
        .checked_mul(std::mem::size_of::<T>())
        .with_context(|| format!("ORT {type_name} tensor byte size overflow"))?;
    ensure!(
        byte_len <= isize::MAX as usize,
        "ORT {type_name} tensor byte size {byte_len} exceeds isize::MAX",
    );
    let typed_ptr = data_ptr.cast::<T>();
    ensure!(
        typed_ptr.is_aligned(),
        "ORT returned misaligned {type_name} tensor data pointer {:p} (required alignment {})",
        typed_ptr,
        std::mem::align_of::<T>(),
    );
    // SAFETY: `typed_ptr` is non-null, aligned for `T`, `byte_len <= isize::MAX`, and the caller
    // guarantees `num_elems` initialized elements of `T` are readable for the duration of this call.
    Ok(unsafe { std::slice::from_raw_parts(typed_ptr, num_elems) }.to_vec())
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

fn build_fresh_run_options() -> anyhow::Result<RunOptions> {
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

    #[test]
    fn copy_tensor_slice_validates_bounds_and_alignment() {
        use std::{ffi::c_void, ptr};

        // Zero-length slice succeeds even with null pointer.
        let empty = unsafe { super::copy_tensor_slice::<f32>(ptr::null(), 0, "f32") }.unwrap();
        assert!(empty.is_empty());

        // Non-zero length with null pointer returns Err.
        let err = unsafe { super::copy_tensor_slice::<f32>(ptr::null(), 1, "f32") }.unwrap_err();
        assert!(err.to_string().contains("null"), "{err:#}");

        // Misaligned pointer returns Err instead of UB/panic.
        // Back the buffer with `u64` (8-byte alignment) so `base.add(1)` has `addr % 8 == 1`,
        // deterministically misaligned for both `f32` (align 4) and `i64` (align 8).
        let raw_words = [0u64; 4];
        let misaligned = unsafe { raw_words.as_ptr().cast::<u8>().add(1) }.cast::<c_void>();
        let err = unsafe { super::copy_tensor_slice::<f32>(misaligned, 1, "f32") }.unwrap_err();
        assert!(err.to_string().contains("misaligned"), "{err:#}");

        let err = unsafe { super::copy_tensor_slice::<i64>(misaligned, 1, "i64") }.unwrap_err();
        assert!(err.to_string().contains("misaligned"), "{err:#}");

        // Byte-size multiplication overflow returns Err.
        let valid_f32 = [1.5f32, -2.25f32, 3.0f32];
        let err = unsafe {
            super::copy_tensor_slice::<f32>(valid_f32.as_ptr().cast::<c_void>(), usize::MAX, "f32")
        }
        .unwrap_err();
        assert!(err.to_string().contains("overflow"), "{err:#}");

        // Byte length exceeding `isize::MAX` returns Err.
        let too_many_f32 = (isize::MAX as usize / std::mem::size_of::<f32>()) + 1;
        let err = unsafe {
            super::copy_tensor_slice::<f32>(
                valid_f32.as_ptr().cast::<c_void>(),
                too_many_f32,
                "f32",
            )
        }
        .unwrap_err();
        assert!(err.to_string().contains("isize::MAX"), "{err:#}");

        // Valid aligned slices copy exact data.
        let copied_f32 = unsafe {
            super::copy_tensor_slice::<f32>(
                valid_f32.as_ptr().cast::<c_void>(),
                valid_f32.len(),
                "f32",
            )
        }
        .unwrap();
        assert_eq!(copied_f32, valid_f32);

        let valid_i64 = [42i64, -7i64, 1_000_000i64];
        let copied_i64 = unsafe {
            super::copy_tensor_slice::<i64>(
                valid_i64.as_ptr().cast::<c_void>(),
                valid_i64.len(),
                "i64",
            )
        }
        .unwrap();
        assert_eq!(copied_i64, valid_i64);
    }

    #[test]
    fn concurrent_session_matches_exclusive_and_survives_parallel_runs_and_unload() {
        use std::sync::{Arc, Barrier};

        use super::{
            DeviceSpec, InferenceRuntime as _, InferenceSessionOptions, ModelBytes,
            OnnxruntimeRunContext, OutputTensor, PushInputTensor as _, SessionSlot,
        };

        let ort = super::blocking::Onnxruntime::from_test_util_data().unwrap();
        let onnx_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../model/sample.vvm/predict_duration.onnx"
        );
        let model_bytes = ModelBytes::Onnx(fs_err::read(onnx_path).unwrap().into());
        let opts = InferenceSessionOptions {
            cpu_num_threads: 1,
            device: DeviceSpec::Cpu,
        };

        let (excl_sess, _, _) = ort
            .new_session_with_concurrency(&model_bytes, opts, false)
            .unwrap();
        assert!(matches!(excl_sess.slot(), SessionSlot::Exclusive(_)));
        let excl_sess = Arc::new(excl_sess);

        let (conc_sess, _, _) = ort
            .new_session_with_concurrency(&model_bytes, opts, true)
            .unwrap();
        assert!(matches!(conc_sess.slot(), SessionSlot::Concurrent { .. }));
        let conc_sess = Arc::new(conc_sess);

        let build_ctx = |sess: Arc<super::TrackedSession>| {
            let mut ctx = OnnxruntimeRunContext::from(sess);
            let phoneme_list =
                ndarray::Array1::from_vec(test_util::EXAMPLE_DATA.duration.phoneme_vector.clone());
            // `sample.vvm/manifest.json` maps style_id `302` -> inner_voice_id `2`.
            let speaker_id = ndarray::arr1(&[2i64]);
            ctx.push_int64("phoneme_list", phoneme_list).unwrap();
            ctx.push_int64("speaker_id", speaker_id).unwrap();
            ctx
        };

        let extract_f32_bits = |outputs: Vec<OutputTensor>| -> Vec<u32> {
            assert_eq!(outputs.len(), 1);
            match &outputs[0] {
                OutputTensor::Float32(arr) => arr.iter().map(|v| v.to_bits()).collect(),
                OutputTensor::Int64(_) => panic!("expected Float32 output tensor"),
            }
        };

        let expected_bits = extract_f32_bits(
            super::blocking::Onnxruntime::run_blocking(build_ctx(Arc::clone(&excl_sess))).unwrap(),
        );
        assert!(!expected_bits.is_empty());

        // Reject input names containing interior NUL bytes with Err instead of panicking.
        {
            let mut bad_ctx = OnnxruntimeRunContext::from(Arc::clone(&conc_sess));
            bad_ctx
                .push_int64("bad\0name", ndarray::arr1(&[0i64]))
                .unwrap();
            let err = super::blocking::Onnxruntime::run_blocking(bad_ctx)
                .err()
                .expect("expected error for input name containing interior NUL byte");
            assert!(err.to_string().contains("interior NUL byte"), "{err:#}");
        }

        // 4 threads concurrently invoke the shared session while the owner drops its `Arc`
        // (simulating `unload_voice_model` mid-flight).
        const THREADS: usize = 4;
        const ITERS_PER_THREAD: usize = 25;
        let start_barrier = Arc::new(Barrier::new(THREADS + 1));
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let worker_sess = Arc::clone(&conc_sess);
            let barrier = Arc::clone(&start_barrier);
            let expected = expected_bits.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for _ in 0..ITERS_PER_THREAD {
                    let out = super::blocking::Onnxruntime::run_blocking(build_ctx(Arc::clone(
                        &worker_sess,
                    )))
                    .unwrap();
                    assert_eq!(extract_f32_bits(out), expected);
                }
            }));
        }

        start_barrier.wait();
        // Drop the owner's handle immediately after workers enter parallel inference.
        drop(conc_sess);

        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn cancellable_async_drop_safety_for_exclusive_and_concurrent_sessions() {
        use std::{sync::Arc, time::Duration};

        use super::{
            DeviceSpec, InferenceRuntime as _, InferenceSessionOptions, ModelBytes,
            OnnxruntimeRunContext, OutputTensor, PushInputTensor as _, SessionSlot,
        };

        let ort = super::blocking::Onnxruntime::from_test_util_data().unwrap();
        let onnx_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../model/sample.vvm/decode.onnx"
        );
        let model_bytes = ModelBytes::Onnx(fs_err::read(onnx_path).unwrap().into());
        let opts = InferenceSessionOptions {
            cpu_num_threads: 1,
            device: DeviceSpec::Cpu,
        };

        let build_decode_ctx = |sess: Arc<super::TrackedSession>| {
            let decode = &test_util::EXAMPLE_DATA.decode;
            let f0_len = usize::try_from(decode.f0_length).unwrap();
            let phoneme_size = usize::try_from(decode.phoneme_size).unwrap();
            let f0 =
                ndarray::Array2::from_shape_vec((f0_len, 1), decode.f0_vector.clone()).unwrap();
            let phoneme = ndarray::Array2::from_shape_vec(
                (f0_len, phoneme_size),
                decode.phoneme_vector.clone(),
            )
            .unwrap();
            // `sample.vvm/manifest.json` maps style_id `302` -> inner_voice_id `2`.
            let speaker_id = ndarray::arr1(&[2i64]);
            let mut ctx = OnnxruntimeRunContext::from(sess);
            ctx.push_float32("f0", f0).unwrap();
            ctx.push_float32("phoneme", phoneme).unwrap();
            ctx.push_int64("speaker_id", speaker_id).unwrap();
            ctx
        };

        let extract_wave_bits = |outputs: Vec<OutputTensor>| -> Vec<u32> {
            assert_eq!(outputs.len(), 1);
            match &outputs[0] {
                OutputTensor::Float32(arr) => arr.iter().map(|v| v.to_bits()).collect(),
                OutputTensor::Int64(_) => panic!("expected Float32 output tensor"),
            }
        };

        let mut expected_bits: Option<Vec<u32>> = None;
        for concurrent in [false, true] {
            let (sess, _, _) = ort
                .new_session_with_concurrency(&model_bytes, opts, concurrent)
                .unwrap();
            if concurrent {
                assert!(matches!(sess.slot(), SessionSlot::Concurrent { .. }));
            } else {
                assert!(matches!(sess.slot(), SessionSlot::Exclusive(_)));
            }
            let sess = Arc::new(sess);

            // Baseline cancellable run completes cleanly.
            let baseline_bits = pollster::block_on(async {
                let out = super::blocking::Onnxruntime::run_async(
                    build_decode_ctx(Arc::clone(&sess)),
                    true,
                )
                .await
                .unwrap();
                extract_wave_bits(out)
            });
            assert!(!baseline_bits.is_empty());
            if let Some(ref prev) = expected_bits {
                assert_eq!(&baseline_bits, prev);
            } else {
                expected_bits = Some(baseline_bits.clone());
            }

            // Repeatedly poll a cancellable future once to spawn the blocking ORT run, then drop
            // it mid-flight to exercise `TerminateOnDrop` + `Arc<RunOptions>` lifetime safety.
            for _ in 0..3 {
                pollster::block_on(async {
                    let mut fut = Box::pin(super::blocking::Onnxruntime::run_async(
                        build_decode_ctx(Arc::clone(&sess)),
                        true,
                    ));
                    let polled = futures_lite::future::poll_once(&mut fut).await;
                    assert!(
                        polled.is_none(),
                        "decode inference unexpectedly finished in a single poll",
                    );
                    std::thread::sleep(Duration::from_millis(2));
                    drop(fut);
                });
            }

            // Subsequent cancellable run on the same session remains bit-exact.
            let after_cancel_bits = pollster::block_on(async {
                let out = super::blocking::Onnxruntime::run_async(
                    build_decode_ctx(Arc::clone(&sess)),
                    true,
                )
                .await
                .unwrap();
                extract_wave_bits(out)
            });
            assert_eq!(after_cancel_bits, baseline_bits);

            // Drop the owner's `Arc<TrackedSession>` immediately after dropping an in-flight
            // cancellable future (simulating `unload_voice_model` racing with cancellation).
            pollster::block_on(async {
                let mut fut = Box::pin(super::blocking::Onnxruntime::run_async(
                    build_decode_ctx(Arc::clone(&sess)),
                    true,
                ));
                let _ = futures_lite::future::poll_once(&mut fut).await;
                drop(fut);
                drop(sess);
            });
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mxcsr_guard_restores_on_drop_and_unwind() {
        const FTZ_BIT: u32 = 1 << 15;
        const DAZ_BIT: u32 = 1 << 6;
        const MASK: u32 = FTZ_BIT | DAZ_BIT;

        std::thread::spawn(move || {
            let original = super::read_mxcsr();
            let cleared = original & !MASK;
            // SAFETY: clearing FTZ/DAZ on a dedicated test thread and restoring `original` via
            // `_outer` restores the standard IEEE-754 floating-point environment.
            unsafe { super::write_mxcsr(cleared) };
            let _outer = super::MxcsrGuard(original);

            // 1. Normal scope exit restores saved MXCSR.
            {
                let _guard = super::MxcsrGuard::save();
                // SAFETY: mutates FTZ/DAZ only within `_guard` scope; no FP ops rely on subnormals.
                unsafe { super::write_mxcsr(cleared | MASK) };
                assert_eq!(super::read_mxcsr() & MASK, MASK);
            }
            assert_eq!(
                super::read_mxcsr() & MASK,
                0,
                "MxcsrGuard must restore MXCSR on normal drop"
            );

            // 2. Panic unwind also restores saved MXCSR.
            let panicked = std::panic::catch_unwind(|| {
                let _guard = super::MxcsrGuard::save();
                // SAFETY: mutates FTZ/DAZ only within `_guard` scope prior to panic unwind.
                unsafe { super::write_mxcsr(cleared | MASK) };
                assert_eq!(super::read_mxcsr() & MASK, MASK);
                panic!("simulated failure inside commit_from_memory");
            });
            assert!(panicked.is_err());
            assert_eq!(
                super::read_mxcsr() & MASK,
                0,
                "MxcsrGuard must restore MXCSR on panic unwind"
            );
        })
        .join()
        .unwrap();
    }
}
