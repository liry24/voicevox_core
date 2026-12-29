//! 音声モデル（ VVM ファイル）。
//!
//! VVM ファイルの定義と形式は[ドキュメント](../../../docs/guide/dev/vvm.md)を参照。

pub(super) mod compat;
pub(crate) mod manifest;

use std::{
    collections::HashMap,
    fmt::{self, Debug},
    ops::Deref,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context as _, anyhow};
use derive_more::From;
use easy_ext::ext;
use enum_map::{Enum, EnumMap};
use futures_io::{AsyncBufRead, AsyncRead, AsyncSeek};
use itertools::Itertools as _;
use ouroboros::self_referencing;
use serde::Deserialize;
use uuid::Uuid;

use crate::{
    CharacterMeta, StyleMeta, StyleType, VoiceModelMeta,
    asyncs::{Async, Mutex as _},
    error::{LoadModelError, LoadModelErrorKind, LoadModelResult},
};

use super::{
    infer::{
        InferenceDomain, InferenceRuntime, InferenceSessionOptions,
        domains::{
            FrameDecodeDomain, InferenceDomainMap, SingingTeacherDomain, StreamingTalkDomain,
            TalkDomain, inference_domain_map, inference_domain_map_values,
        },
        session_set::InferenceSessionSet,
    },
    status::{SessionOptionsByDomain, SessionSetsWithInnerVoiceIdsByDomain},
};

use self::{
    compat::v1::VoiceModelMetaV1,
    manifest::{
        FormatVersion, Manifest, ManifestBody, ManifestDomain, ManifestDomains, ModelFile,
        ModelFileType, StyleIdToInnerVoiceId,
    },
};

#[cfg(test)]
pub(super) type ModelBytesWithInnerVoiceIdsByDomain = inference_domain_map_values!(
    for<D> Option<(StyleIdToInnerVoiceId, EnumMap<D::Operation, ModelBytes>)>
);

#[cfg(unix)]
const MIN_MMAP_ENTRY_BYTES: u64 = 16 * 1024;

/// 音声モデルID。
///
/// `Synthesizer`はこのIDをキーとして、音声モデルの挿入・削除を行う。
///
/// 同じIDを持つ複数のVVMファイルがあるときは、ファイルとして新しい方を常に使うことが推奨される。[VOICEVOX/voicevox_vvm]で管理されているVVMでは、次の方針が取られている。
///
/// - VVMに含まれる声が変化せず、軽微な修正のみのときはIDを使い回してリリースする。
/// - VVMに含まれる声が明確に変化するかもしくは削除されるような実質的な変更のときは、新しいIDを割り振ってリリースする。
///
/// これ以外は未定であり、更なるルールについては[VOICEVOX/voicevox_vvm#19]で議論される予定。
///
/// [VOICEVOX/voicevox_vvm]: https://github.com/VOICEVOX/voicevox_vvm
/// [VOICEVOX/voicevox_vvm#19]: https://github.com/VOICEVOX/voicevox_vvm/issues/19
#[cfg_attr(doc, doc(alias = "VoicevoxVoiceModelId"))]
#[derive(
    PartialEq,
    Eq,
    Clone,
    Copy,
    Ord,
    Hash,
    PartialOrd,
    Deserialize,
    derive_more::Display,
    Debug,
    From,
)]
pub struct VoiceModelId(pub Uuid);

pub(crate) struct CachedZipReader<R>(
    async_zip::base::read::seek::ZipFileReader<futures_util::io::BufReader<R>>,
);

impl<R> Debug for CachedZipReader<R> {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("CachedZipReader").finish_non_exhaustive()
    }
}

#[cfg(unix)]
type MmapFileHandle = Arc<std::fs::File>;
#[cfg(not(unix))]
type MmapFileHandle = ();

#[self_referencing]
pub(crate) struct Inner<A: Async> {
    header: Arc<VoiceModelHeader>,

    #[borrows(header)]
    #[not_covariant]
    inference_model_entries: InferenceDomainMap<InferenceModelEntries<'this>>,

    zip: A::Mutex<CachedZipReader<A::RoFile>>,

    ro_file: MmapFileHandle,
}

impl<A: Async> Inner<A> {
    async fn open(path: impl AsRef<Path>) -> crate::Result<Self> {
        const MANIFEST_FILENAME: &str = "manifest.json";

        let path = path.as_ref();

        let error = |context, source| LoadModelError {
            path: path.to_owned(),
            context,
            source: Some(source),
        };

        #[cfg(unix)]
        let (mut zip, ro_file) = A::open_zip_with_handle(path)
            .await
            .map_err(|source| error(LoadModelErrorKind::OpenZipFile, source))?;

        #[cfg(not(unix))]
        let (mut zip, ro_file) = (
            A::open_zip(path)
                .await
                .map_err(|source| error(LoadModelErrorKind::OpenZipFile, source))?,
            (),
        );

        let indices = zip.entry_indices_by_utf8_filenames();
        let find_entry_index = |filename: &str| {
            indices
                .get(filename)
                .with_context(|| "could not find `{filename}`")
                .copied()
        };

        let manifest = &async {
            let idx = find_entry_index(MANIFEST_FILENAME)?;
            zip.read_file(idx).await
        }
        .await
        .map_err(|source| {
            error(
                LoadModelErrorKind::ReadZipEntry {
                    filename: MANIFEST_FILENAME.to_owned(),
                },
                source,
            )
        })?;

        // TODO: `Manifest`への`Deserialize`実装をやめ、serde_ignoredを使いながらデシリアライズを
        // 繰り返す方式にすることで知らないフィールドに対して警告を出す
        let manifest = serde_json::from_slice::<Manifest>(manifest)
            .map_err(|source| error(LoadModelErrorKind::InvalidModelFormat, source.into()))?;

        let metas = &async {
            let idx = find_entry_index(&manifest.body.metas_filename)?;
            zip.read_file(idx).await
        }
        .await
        .map_err(|source| {
            error(
                LoadModelErrorKind::ReadZipEntry {
                    filename: manifest.body.metas_filename.clone(),
                },
                source,
            )
        })?;

        let header = VoiceModelHeader::new(manifest, metas, path)?.into();

        return InnerTryBuilder {
            header,
            inference_model_entries_builder: |header| {
                let VoiceModelHeader { manifest, .. } = &**header;
                manifest
                    .domains
                    .each_ref()
                    .map(inference_domain_map!(|manifest| find_entry_indices(
                        manifest,
                        find_entry_index,
                    )))
                    .collect()
                    .map_err(move |source| {
                        error(
                            LoadModelErrorKind::ReadZipEntry {
                                filename: MANIFEST_FILENAME.to_owned(),
                            },
                            source,
                        )
                        .into()
                    })
            },
            zip: CachedZipReader(zip).into(),
            ro_file,
        }
        .try_build();

        fn find_entry_indices<D: InferenceDomain>(
            manifest: &Option<ManifestDomain<D>>,
            find_entry_index: impl Fn(&str) -> anyhow::Result<usize>,
        ) -> anyhow::Result<Option<InferenceModelEntry<'_, D>>> {
            manifest
                .as_ref()
                .map(|manifest| {
                    let indices = EnumMap::from_fn(|k| &manifest[k])
                        .try_map(|_, ModelFile { filename, .. }| find_entry_index(filename))?;
                    Ok(InferenceModelEntry { indices, manifest })
                })
                .transpose()
        }

        #[ext]
        impl<K: Enum, V> EnumMap<K, V> {
            fn try_map<V2, E>(
                self,
                f: impl FnMut(K, V) -> Result<V2, E>,
            ) -> Result<EnumMap<K, V2>, E> {
                let mut elems = self
                    .map(f)
                    .into_iter()
                    .map(|(_, r)| r.map(Some))
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(EnumMap::<K, _>::from_fn(|key| {
                    let key = key.into_usize();
                    elems[key].take().expect("each `key` should be distinct")
                }))
            }
        }
    }

    pub(crate) fn id(&self) -> VoiceModelId {
        self.borrow_header().manifest.id
    }

    fn metas(&self) -> &VoiceModelMeta {
        &self.borrow_header().metas
    }

    pub(crate) fn header(&self) -> &Arc<VoiceModelHeader> {
        self.borrow_header()
    }

    pub(crate) async fn read_and_create_session_sets<R>(
        &self,
        rt: &'static R,
        session_options: &InferenceDomainMap<SessionOptionsByDomain>,
    ) -> LoadModelResult<InferenceDomainMap<SessionSetsWithInnerVoiceIdsByDomain<R>>>
    where
        R: InferenceRuntime + Sync,
        R::Session: Send + Sync + 'static,
    {
        let path = &self.borrow_header().path;
        let mem_cfg = super::memory_config::MemoryConfig::get();
        let mmap_vvm = mem_cfg.mmap_vvm;

        let read_error = |filename: &str, source| LoadModelError {
            path: path.to_owned(),
            context: LoadModelErrorKind::ReadZipEntry {
                filename: filename.to_owned(),
            },
            source: Some(source),
        };
        let invalid_data_error = |source| LoadModelError {
            path: path.to_owned(),
            context: LoadModelErrorKind::InvalidModelData,
            source: Some(source),
        };

        let InferenceDomainMap {
            mut talk,
            streaming_talk,
            mut singing_teacher,
            mut frame_decode,
        } = self.with_inference_model_entries(|inference_model_entries| {
            inference_model_entries
                .each_ref()
                .map(inference_domain_map!(|e| e.as_ref().map(Into::into)))
        });

        if mem_cfg.talk_only {
            singing_teacher = None;
            frame_decode = None;
            if streaming_talk.is_some()
                && self.borrow_header().streaming_talk_covers_all_talk_styles()
            {
                talk = None;
            }
        }

        let zip = &mut self.borrow_zip().lock().await.0;
        let ro_file = self.borrow_ro_file();

        type DomainLoadInput<D> = (
            EnumMap<<D as InferenceDomain>::Operation, (usize, ModelFile)>,
            StyleIdToInnerVoiceId,
        );

        #[expect(
            clippy::too_many_arguments,
            reason = "internal domain loader keeps zip, file handle, and error closures explicit"
        )]
        async fn load_domain<A, R, D>(
            zip: &mut async_zip::base::read::seek::ZipFileReader<
                futures_util::io::BufReader<A::RoFile>,
            >,
            ro_file: &MmapFileHandle,
            mmap_vvm: bool,
            domain: Option<DomainLoadInput<D>>,
            rt: &'static R,
            options: &EnumMap<D::Operation, InferenceSessionOptions>,
            read_error: impl Fn(&str, anyhow::Error) -> LoadModelError,
            invalid_data_error: impl Fn(anyhow::Error) -> LoadModelError,
        ) -> LoadModelResult<Option<(StyleIdToInnerVoiceId, InferenceSessionSet<R, D>)>>
        where
            A: Async,
            R: InferenceRuntime + Sync,
            R::Session: Send + Sync + 'static,
            D: InferenceDomain + 'static,
            D::Operation: Send + 'static,
        {
            let Some((entries, style_id_to_inner_voice_id)) = domain else {
                return Ok(None);
            };

            let mut built = HashMap::with_capacity(entries.len());
            for (op, (index, ModelFile { r#type, filename })) in entries {
                let opt = options[op];
                let stored_entry = zip.file().entries().get(index).cloned();
                if let Some(sess) = try_load_session_from_mmap::<A, R, D>(
                    ro_file,
                    mmap_vvm,
                    stored_entry,
                    r#type,
                    rt,
                    op,
                    opt,
                    &invalid_data_error,
                )
                .await?
                {
                    built.insert(op.into_usize(), sess);
                    continue;
                }

                let raw_bytes = zip
                    .read_file(index)
                    .await
                    .map_err(|source| read_error(&filename, source))?;
                let model_bytes = ModelBytes::new(r#type, raw_bytes);
                let sess = A::unblock(move || {
                    InferenceSessionSet::<R, D>::new_single_session(rt, op, model_bytes, opt)
                })
                .await
                .map_err(&invalid_data_error)?;
                built.insert(op.into_usize(), sess);
            }

            let session_set =
                InferenceSessionSet::from_sessions(EnumMap::from_fn(|k: D::Operation| {
                    built.remove(&k.into_usize()).expect("should exist")
                }));
            Ok(Some((style_id_to_inner_voice_id, session_set)))
        }

        let talk = load_domain::<A, R, TalkDomain>(
            zip,
            ro_file,
            mmap_vvm,
            talk,
            rt,
            &session_options.talk,
            &read_error,
            &invalid_data_error,
        )
        .await?;
        let streaming_talk = load_domain::<A, R, StreamingTalkDomain>(
            zip,
            ro_file,
            mmap_vvm,
            streaming_talk,
            rt,
            &session_options.streaming_talk,
            &read_error,
            &invalid_data_error,
        )
        .await?;
        let singing_teacher = load_domain::<A, R, SingingTeacherDomain>(
            zip,
            ro_file,
            mmap_vvm,
            singing_teacher,
            rt,
            &session_options.singing_teacher,
            &read_error,
            &invalid_data_error,
        )
        .await?;
        let frame_decode = load_domain::<A, R, FrameDecodeDomain>(
            zip,
            ro_file,
            mmap_vvm,
            frame_decode,
            rt,
            &session_options.frame_decode,
            &read_error,
            &invalid_data_error,
        )
        .await?;

        #[cfg(target_os = "linux")]
        if !matches!(
            mem_cfg.ort_arena,
            super::memory_config::OrtArenaMode::Default
        ) {
            let file_for_evict = Arc::clone(ro_file);
            A::unblock(move || evict_vvm_page_cache(&file_for_evict)).await;
        }

        Ok(InferenceDomainMap {
            talk,
            streaming_talk,
            singing_teacher,
            frame_decode,
        })
    }
}

#[cfg(unix)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper forwards session parameters directly into A::unblock"
)]
async fn try_load_session_from_mmap<A, R, D>(
    ro_file: &Arc<std::fs::File>,
    mmap_vvm: bool,
    stored_entry: Option<async_zip::StoredZipEntry>,
    kind: ModelFileType,
    rt: &'static R,
    op: D::Operation,
    opt: InferenceSessionOptions,
    invalid_data_error: &impl Fn(anyhow::Error) -> LoadModelError,
) -> LoadModelResult<Option<Arc<R::Session>>>
where
    A: Async,
    R: InferenceRuntime + Sync,
    R::Session: Send + Sync + 'static,
    D: InferenceDomain + 'static,
    D::Operation: Send + 'static,
{
    if !mmap_vvm {
        return Ok(None);
    }
    let Some(stored_entry) = stored_entry else {
        return Ok(None);
    };
    if stored_entry.compression() != async_zip::Compression::Stored
        || stored_entry.uncompressed_size() < MIN_MMAP_ENTRY_BYTES
        || stored_entry.uncompressed_size() != stored_entry.compressed_size()
    {
        return Ok(None);
    }

    let file = Arc::clone(ro_file);
    let res = A::unblock(move || {
        let mapped = try_mmap_stored_entry(&file, &stored_entry)?;
        let model_bytes = ModelBytes::new(kind, ModelData::Mapped(mapped));
        Some(InferenceSessionSet::<R, D>::new_single_session(
            rt,
            op,
            model_bytes,
            opt,
        ))
    })
    .await;

    match res {
        Some(Ok(sess)) => Ok(Some(sess)),
        Some(Err(err)) => Err(invalid_data_error(err)),
        None => Ok(None),
    }
}

#[cfg(not(unix))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches unix signature so callers require no platform cfg branches"
)]
async fn try_load_session_from_mmap<A, R, D>(
    _ro_file: &(),
    _mmap_vvm: bool,
    _stored_entry: Option<async_zip::StoredZipEntry>,
    _kind: ModelFileType,
    _rt: &'static R,
    _op: D::Operation,
    _opt: InferenceSessionOptions,
    _invalid_data_error: &impl Fn(anyhow::Error) -> LoadModelError,
) -> LoadModelResult<Option<Arc<R::Session>>>
where
    A: Async,
    R: InferenceRuntime + Sync,
    R::Session: Send + Sync + 'static,
    D: InferenceDomain + 'static,
    D::Operation: Send + 'static,
{
    Ok(None)
}

#[cfg(target_os = "linux")]
fn evict_vvm_page_cache(file: &std::fs::File) {
    use std::os::fd::AsRawFd as _;

    // SAFETY: `file` is the already-opened read-only VVM descriptor; best-effort eviction of
    // clean page-cache pages belonging to the VVM archive after all sessions have initialized
    // (applies regardless of whether entries were loaded via `mmap` or `read`).
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

impl<A: Async> Inner<A> {
    fn fill_debug_struct_body(&self, mut fmt: fmt::DebugStruct<'_, '_>) -> fmt::Result
    where
        A::Mutex<CachedZipReader<A::RoFile>>: Debug,
    {
        fmt.field("header", self.header());
        self.with_inference_model_entries(|inference_model_entries| {
            fmt.field("inference_model_entries", inference_model_entries)
        });
        self.with_zip(|zip| fmt.field("zip", zip));
        fmt.finish()
    }
}

type InferenceModelEntries<'manifest> =
    inference_domain_map_values!(for<D> Option<InferenceModelEntry<'manifest, D>>);

#[derive(derive_more::Debug)]
#[debug(bound(D::Operation: Debug))]
struct InferenceModelEntry<'manifest, D: InferenceDomain> {
    indices: EnumMap<D::Operation, usize>,
    manifest: &'manifest ManifestDomain<D>,
}

impl<D> From<&'_ InferenceModelEntry<'_, D>>
    for (
        EnumMap<D::Operation, (usize, ModelFile)>,
        StyleIdToInnerVoiceId,
    )
where
    D: InferenceDomain,
    <D::Operation as Enum>::Array<usize>: Copy,
{
    fn from(InferenceModelEntry { indices, manifest }: &'_ InferenceModelEntry<'_, D>) -> Self {
        (
            indices.map(|op, i| (i, manifest[op].clone())),
            manifest.style_id_to_inner_voice_id.clone(),
        )
    }
}

#[ext]
impl<A: Async> A {
    #[cfg(not(unix))]
    async fn open_zip(
        path: &Path,
    ) -> anyhow::Result<
        async_zip::base::read::seek::ZipFileReader<futures_util::io::BufReader<A::RoFile>>,
    > {
        let zip = Self::open_file_ro(path).await.with_context(|| {
            // fs-errのと同じにする
            format!("failed to open file `{}`", path.display())
        })?;
        let zip = async_zip::base::read::seek::ZipFileReader::with_bufreader(zip).await?;
        Ok(zip)
    }

    #[cfg(unix)]
    async fn open_zip_with_handle(
        path: &Path,
    ) -> anyhow::Result<(
        async_zip::base::read::seek::ZipFileReader<futures_util::io::BufReader<A::RoFile>>,
        Arc<std::fs::File>,
    )> {
        let (file, ro_handle) =
            Self::open_file_ro_with_std_clone(path)
                .await
                .with_context(|| {
                    // fs-errのと同じにする
                    format!("failed to open file `{}`", path.display())
                })?;
        let zip = async_zip::base::read::seek::ZipFileReader::with_bufreader(file).await?;
        Ok((zip, ro_handle))
    }
}

// `BufReader`はasync_zip v0.0.16では不要、v0.0.17では必要
#[ext]
impl<R: AsyncRead + AsyncSeek + Unpin>
    async_zip::base::read::seek::ZipFileReader<futures_util::io::BufReader<R>>
{
    async fn with_bufreader(rdr: R) -> async_zip::error::Result<Self>
    where
        Self: Sized, // trivial
    {
        Self::new(futures_util::io::BufReader::new(rdr)).await
    }
}

#[ext]
impl<R: AsyncBufRead + AsyncSeek + Unpin> async_zip::base::read::seek::ZipFileReader<R> {
    fn entry_indices_by_utf8_filenames(&self) -> HashMap<String, usize> {
        self.file()
            .entries()
            .iter()
            .enumerate()
            .flat_map(|(i, e)| e.filename().as_str().map(|s| (s.to_owned(), i)))
            .collect()
    }

    async fn read_file(&mut self, index: usize) -> anyhow::Result<Vec<u8>> {
        let mut rdr = self.reader_with_entry(index).await?;
        let mut buf = Vec::with_capacity(rdr.entry().uncompressed_size() as usize);
        rdr.read_to_end_checked(&mut buf).await?;
        Ok(buf)
    }
}

// FIXME: "header"といいつつ、VVMのファイルパスを持っている状態になっている。
/// 音声モデルが持つ、各モデルファイルの実体を除く情報。
///
/// モデルの`[u8]`と分けて`Status`に渡す。
#[derive(Debug)]
pub(crate) struct VoiceModelHeader {
    pub(super) manifest: ManifestBody,
    /// メタ情報。
    ///
    /// `manifest`が対応していない`StyleType`のスタイルは含まれるべきではない。
    pub(super) metas: VoiceModelMeta,
    pub(super) path: PathBuf,
}

impl VoiceModelHeader {
    fn new(manifest: Manifest, metas: &[u8], path: &Path) -> LoadModelResult<Self> {
        let error = |context, source| LoadModelError {
            path: path.to_owned(),
            context,
            source: Some(source),
        };

        let metas = {
            let error = |source| {
                error(
                    LoadModelErrorKind::InvalidModelFormat,
                    anyhow::Error::from(source)
                        .context(format!("{}が不正です", manifest.body.metas_filename)),
                )
            };

            match manifest.vvm_format_version {
                FormatVersion::V1 => serde_json::from_slice::<VoiceModelMetaV1>(metas)
                    .map_err(error)?
                    .into_iter()
                    .map(Into::into)
                    .collect(),
                FormatVersion::LATEST => {
                    serde_json::from_slice::<VoiceModelMeta>(metas).map_err(error)?
                }
            }
        };

        let manifest = manifest.body;

        manifest
            .domains
            .check_acceptable(&metas)
            .map_err(|style_type| {
                error(
                    LoadModelErrorKind::InvalidModelFormat,
                    anyhow!(
                        "{metas_filename}には`{style_type}`のスタイルが存在しますが、manifest.json\
                         での対応がありません",
                        metas_filename = manifest.metas_filename,
                    ),
                )
            })?;

        Ok(Self {
            manifest,
            metas,
            path: path.to_owned(),
        })
    }

    pub(super) fn streaming_talk_covers_all_talk_styles(&self) -> bool {
        let streaming_ids: std::collections::HashSet<_> = self
            .metas
            .iter()
            .flat_map(|c| &c.styles)
            .filter(|s| s.r#type == StyleType::StreamingTalk)
            .map(|s| s.id)
            .collect();
        self.metas
            .iter()
            .flat_map(|c| &c.styles)
            .filter(|s| s.r#type == StyleType::Talk)
            .all(|s| streaming_ids.contains(&s.id))
    }
}

/// Backing byte storage for a single model entry inside a VVM archive.
pub(crate) enum ModelData {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mapped(MappedZipEntry),
}

impl Deref for ModelData {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(bytes) => bytes.as_slice(),
            #[cfg(unix)]
            Self::Mapped(mapped) => mapped.as_slice(),
        }
    }
}

impl From<Vec<u8>> for ModelData {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }
}

#[cfg(unix)]
pub(crate) struct MappedZipEntry {
    file: Arc<std::fs::File>,
    map_ptr: std::ptr::NonNull<u8>,
    map_len: usize,
    data_offset_in_map: usize,
    data_len: usize,
    mmap_offset: libc::off_t,
}

// SAFETY: `MappedZipEntry` holds an immutable `PROT_READ` / `MAP_PRIVATE` virtual memory mapping
// backed by an owned read-only `Arc<std::fs::File>`, and unmaps cleanly on `Drop`.
// Note: callers enabling `VV_CORE_MMAP_VVM=true` must treat VVM archive files as immutable on
// disk while sessions are being loaded (external truncation/modification of a mapped file can
// raise `SIGBUS` or violate `&[u8]` immutability under POSIX `mmap` semantics).
#[cfg(unix)]
unsafe impl Send for MappedZipEntry {}
#[cfg(unix)]
unsafe impl Sync for MappedZipEntry {}

#[cfg(unix)]
impl MappedZipEntry {
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `data_offset_in_map + data_len <= map_len <= isize::MAX` was verified at
        // construction time, and the `PROT_READ` `MAP_PRIVATE` mapping remains valid until `Drop`.
        unsafe {
            std::slice::from_raw_parts(
                self.map_ptr.as_ptr().add(self.data_offset_in_map),
                self.data_len,
            )
        }
    }
}

#[cfg(unix)]
impl Drop for MappedZipEntry {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        use std::os::fd::AsRawFd as _;

        // SAFETY: `self.map_ptr` and `self.map_len` originate from a successful `libc::mmap`.
        unsafe {
            let _ = libc::munmap(self.map_ptr.as_ptr().cast(), self.map_len);
        }

        #[cfg(target_os = "linux")]
        if let Ok(advise_len) = libc::off_t::try_from(self.map_len) {
            // SAFETY: `self.file` is still open and we just unmapped the PTEs, allowing the kernel
            // to immediately reclaim clean page-cache pages for this entry.
            unsafe {
                let _ = libc::posix_fadvise(
                    self.file.as_raw_fd(),
                    self.mmap_offset,
                    advise_len,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        let _ = &self.file;
    }
}

#[cfg(unix)]
fn try_mmap_stored_entry(
    file: &Arc<std::fs::File>,
    entry: &async_zip::StoredZipEntry,
) -> Option<MappedZipEntry> {
    use std::os::{fd::AsRawFd as _, unix::fs::FileExt as _};

    const LFH_SIGNATURE: u32 = 0x0403_4b50;
    const LFH_FIXED_SIZE: u64 = 30;

    if entry.compression() != async_zip::Compression::Stored {
        return None;
    }
    let size_u64 = entry.uncompressed_size();
    if size_u64 < MIN_MMAP_ENTRY_BYTES || size_u64 != entry.compressed_size() {
        return None;
    }
    let data_len = usize::try_from(size_u64).ok()?;
    if data_len > isize::MAX as usize {
        return None;
    }

    let file_len = file.metadata().ok()?.len();

    let header_offset = entry.header_offset();
    let mut lfh = [0u8; 30];
    file.read_exact_at(&mut lfh, header_offset).ok()?;

    if u32::from_le_bytes([lfh[0], lfh[1], lfh[2], lfh[3]]) != LFH_SIGNATURE {
        return None;
    }
    let gp_flags = u16::from_le_bytes([lfh[6], lfh[7]]);
    if (gp_flags & 0x0001) != 0 {
        return None;
    }
    let lfh_compression = u16::from_le_bytes([lfh[8], lfh[9]]);
    if lfh_compression != 0 {
        return None;
    }

    let name_len = u64::from(u16::from_le_bytes([lfh[26], lfh[27]]));
    let extra_len = u64::from(u16::from_le_bytes([lfh[28], lfh[29]]));
    let data_offset = header_offset
        .checked_add(LFH_FIXED_SIZE)?
        .checked_add(name_len)?
        .checked_add(extra_len)?;
    let end_offset = data_offset.checked_add(size_u64)?;
    if end_offset > file_len {
        return None;
    }

    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let page_size_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = u64::try_from(page_size_raw)
        .ok()
        .filter(|&p| p > 0)
        .unwrap_or(4096);

    let aligned_offset = (data_offset / page_size) * page_size;
    let data_offset_in_map = usize::try_from(data_offset - aligned_offset).ok()?;
    let map_len = data_offset_in_map.checked_add(data_len)?;
    if map_len > isize::MAX as usize {
        return None;
    }
    let mmap_offset = libc::off_t::try_from(aligned_offset).ok()?;

    // SAFETY: valid read-only file descriptor from the already-opened VVM inode, page-aligned
    // `mmap_offset`, and non-zero `map_len <= isize::MAX` bounded by `end_offset <= file_len`.
    let raw_ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            mmap_offset,
        )
    };
    if raw_ptr == libc::MAP_FAILED || raw_ptr.is_null() {
        return None;
    }

    // SAFETY: valid mapped range returned by `libc::mmap`.
    unsafe {
        let _ = libc::madvise(raw_ptr, map_len, libc::MADV_SEQUENTIAL);
    }

    let map_ptr = std::ptr::NonNull::new(raw_ptr.cast::<u8>())?;
    Some(MappedZipEntry {
        file: Arc::clone(file),
        map_ptr,
        map_len,
        data_offset_in_map,
        data_len,
        mmap_offset,
    })
}

pub(crate) enum ModelBytes {
    Onnx(ModelData),
    VvBin(ModelData),
}

impl ModelBytes {
    fn new(kind: ModelFileType, bytes: impl Into<ModelData>) -> Self {
        let data = bytes.into();
        match kind {
            ModelFileType::Onnx => Self::Onnx(data),
            ModelFileType::VvBin => Self::VvBin(data),
        }
    }
}

impl InferenceDomainMap<ManifestDomains> {
    /// manifestとして対応していない`StyleType`に対してエラーを返す。
    ///
    /// `Status`はこのバリデーションを信頼し、`InferenceDomain`の不足時に[`StyleNotFoundError`]を出す。
    ///
    /// [`StyleNotFoundError`]: super::status::StyleNotFoundError
    fn check_acceptable(&self, metas: &[CharacterMeta]) -> Result<(), StyleType> {
        let err = metas
            .iter()
            .flat_map(|CharacterMeta { styles, .. }| styles)
            .map(|StyleMeta { r#type, .. }| *r#type)
            .unique()
            .find(|&style_type| !self.accepts(style_type));

        match err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// メタ情報にタイプが`style_type`のスタイルが含まれることを許容するかどうか。
    ///
    /// 例えば`self.singing_teacher`が`None`のとき、`StyleType::Sing`に対して`false`を返す。
    fn accepts(&self, style_type: StyleType) -> bool {
        let Self {
            talk,
            streaming_talk,
            singing_teacher,
            frame_decode,
        } = self;

        return TalkDomain::contains(style_type).implies(|| talk.is_some())
            && StreamingTalkDomain::contains(style_type).implies(|| streaming_talk.is_some())
            && SingingTeacherDomain::contains(style_type).implies(|| singing_teacher.is_some())
            && FrameDecodeDomain::contains(style_type).implies(|| frame_decode.is_some());

        #[ext]
        impl<D: InferenceDomain> D {
            fn contains(style_type: StyleType) -> bool {
                Self::style_types().contains(&style_type)
            }
        }

        #[ext]
        impl bool {
            fn implies(self, other: impl FnOnce() -> Self) -> Self {
                !self || other()
            }
        }
    }
}

pub(crate) mod blocking {
    use std::{
        fmt::{self, Debug},
        path::Path,
    };

    use crate::{
        VoiceModelMeta, assert::assert_send_sync, asyncs::SingleTasked, future::FutureExt as _,
    };

    use super::{Inner, VoiceModelId};

    /// 音声モデルファイル。
    ///
    /// VVMファイルと対応する。
    #[cfg_attr(doc, doc(alias = "VoicevoxVoiceModelFile"))]
    pub struct VoiceModelFile(Inner<SingleTasked>);

    impl self::VoiceModelFile {
        /// VVMファイルを開く。
        #[cfg_attr(doc, doc(alias = "voicevox_voice_model_file_open"))]
        pub fn open(path: impl AsRef<Path>) -> crate::Result<Self> {
            Inner::open(path).block_on().map(Self)
        }

        /// VVMファイルを閉じる。
        pub fn close(self) -> (VoiceModelId, VoiceModelMeta) {
            let heads = self.0.into_heads();
            (heads.header.manifest.id, heads.header.metas.clone())
        }

        pub(crate) fn inner(&self) -> &Inner<SingleTasked> {
            &self.0
        }

        /// ID。
        ///
        /// 詳細は[`VoiceModelId`]を参照。
        #[cfg_attr(doc, doc(alias = "voicevox_voice_model_file_id"))]
        pub fn id(&self) -> VoiceModelId {
            self.0.id()
        }

        /// メタ情報。
        #[cfg_attr(doc, doc(alias = "voicevox_voice_model_file_create_metas_json"))]
        pub fn metas(&self) -> &VoiceModelMeta {
            self.0.metas()
        }
    }

    impl Debug for VoiceModelFile {
        fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
            let fmt = fmt.debug_struct("VoiceModelFile");
            self.0.fill_debug_struct_body(fmt)
        }
    }

    assert_send_sync!(VoiceModelFile);
}

pub(crate) mod nonblocking {
    use std::{
        fmt::{self, Debug},
        path::Path,
    };

    use crate::{VoiceModelMeta, assert::assert_send_sync, asyncs::BlockingThreadPool};

    use super::{Inner, VoiceModelId};

    /// 音声モデルファイル。
    ///
    /// VVMファイルと対応する。
    ///
    /// # Performance
    ///
    /// [blocking]クレートにより動いている。詳しくは[`nonblocking`モジュールのドキュメント]を参照。
    ///
    /// [blocking]: https://docs.rs/crate/blocking
    /// [`nonblocking`モジュールのドキュメント]: crate::nonblocking
    pub struct VoiceModelFile(Inner<BlockingThreadPool>);

    impl self::VoiceModelFile {
        /// VVMファイルを開く。
        pub async fn open(path: impl AsRef<Path>) -> crate::Result<Self> {
            Inner::open(path).await.map(Self)
        }

        /// VVMファイルを閉じる。
        pub async fn close(self) -> (VoiceModelId, VoiceModelMeta) {
            let heads = self.0.into_heads();
            heads
                .zip
                .into_inner()
                .0
                .into_inner()
                .into_inner()
                .close()
                .await;
            #[cfg(unix)]
            {
                let ro_file = heads.ro_file;
                blocking::unblock(move || drop(ro_file)).await;
            }
            (heads.header.manifest.id, heads.header.metas.clone())
        }

        pub(crate) fn inner(&self) -> &Inner<BlockingThreadPool> {
            &self.0
        }

        /// ID。
        ///
        /// 詳細は[`VoiceModelId`]を参照。
        pub fn id(&self) -> VoiceModelId {
            self.0.id()
        }

        /// メタ情報。
        pub fn metas(&self) -> &VoiceModelMeta {
            self.0.metas()
        }
    }

    impl Debug for VoiceModelFile {
        fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
            let fmt = fmt.debug_struct("VoiceModelFile");
            self.0.fill_debug_struct_body(fmt)
        }
    }

    assert_send_sync!(VoiceModelFile);
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use crate::{CharacterMeta, StyleType};

    use super::super::{
        infer::domains::{InferenceDomainMap, inference_domain_map},
        voice_model::manifest::ManifestDomains,
    };

    #[rstest]
    #[case(
        &inference_domain_map!(None),
        &[],
        Ok(())
    )]
    #[case(
        &inference_domain_map!(Some(Default::default())),
        &[character(&[StyleType::Talk])],
        Ok(())
    )]
    #[case(
        &inference_domain_map!(Some(Default::default())),
        &[character(&[StyleType::Talk, StyleType::Sing])],
        Ok(())
    )]
    #[case(
        &inference_domain_map!(None),
        &[character(&[StyleType::Talk])],
        Err(())
    )]
    fn check_acceptable_works(
        #[case] manifest: &InferenceDomainMap<ManifestDomains>,
        #[case] metas: &[CharacterMeta],
        #[case] expected: Result<(), ()>,
    ) {
        let actual = manifest.check_acceptable(metas).map_err(|_| ());
        assert_eq!(expected, actual);
    }

    fn character(style_types: &'static [StyleType]) -> CharacterMeta {
        let styles = style_types
            .iter()
            .map(|style_type| {
                json!({
                    "id": 0,
                    "name": "style1",
                    "type": style_type,
                    "order": null
                })
            })
            .collect::<Vec<_>>();

        serde_json::from_value(json!({
            "name": "dummy",
            "styles": styles,
            "version": "0.0.1",
            "speaker_uuid": "574bc678-8370-44be-b941-08e46e7b47d7",
            "order": null
        }))
        .unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn mmap_stored_entry_maps_uncompressed_and_skips_compressed_or_small_entries() {
        use std::io::Write as _;

        use async_zip::{
            Compression, ZipEntryBuilder, base::read::seek::ZipFileReader,
            base::write::ZipFileWriter,
        };
        use pollster::FutureExt as _;

        let stored_payload: Vec<u8> = (0..40_963usize)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(7)) & 0xff) as u8)
            .collect();
        let deflate_payload: Vec<u8> = (0..32_768usize).map(|i| (i & 0x3f) as u8).collect();
        let tiny_payload = vec![0xabu8; 128];

        let archive_bytes = async {
            let mut buf = Vec::new();
            let mut writer = ZipFileWriter::new(&mut buf);
            writer
                .write_entry_whole(
                    ZipEntryBuilder::new("tiny.bin".into(), Compression::Stored),
                    &tiny_payload,
                )
                .await
                .unwrap();
            writer
                .write_entry_whole(
                    ZipEntryBuilder::new("models/ras.bin".into(), Compression::Stored),
                    &stored_payload,
                )
                .await
                .unwrap();
            writer
                .write_entry_whole(
                    ZipEntryBuilder::new("models/compressed.bin".into(), Compression::Deflate),
                    &deflate_payload,
                )
                .await
                .unwrap();
            writer.close().await.unwrap();
            buf
        }
        .block_on();

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&archive_bytes).unwrap();
        tmp.flush().unwrap();

        let entries = async {
            let cursor = futures_util::io::Cursor::new(archive_bytes.clone());
            let reader = ZipFileReader::new(cursor).await.unwrap();
            reader.file().entries().to_vec()
        }
        .block_on();
        assert_eq!(entries.len(), 3);

        let tmp_file = std::sync::Arc::new(std::fs::File::open(tmp.path()).unwrap());
        assert!(
            super::try_mmap_stored_entry(&tmp_file, &entries[0]).is_none(),
            "entries smaller than MIN_MMAP_ENTRY_BYTES should fall back to heap read"
        );

        let mapped = super::try_mmap_stored_entry(&tmp_file, &entries[1])
            .expect("uncompressed Stored entry >= 16 KiB should be memory-mapped");
        assert_eq!(mapped.as_slice(), stored_payload.as_slice());
        drop(mapped);

        assert!(
            super::try_mmap_stored_entry(&tmp_file, &entries[2]).is_none(),
            "Deflate entry must fall back to async_zip decompression"
        );

        let mut truncated = tempfile::NamedTempFile::new().unwrap();
        truncated.write_all(&archive_bytes[..256]).unwrap();
        truncated.flush().unwrap();
        let truncated_file = std::sync::Arc::new(std::fs::File::open(truncated.path()).unwrap());
        assert!(
            super::try_mmap_stored_entry(&truncated_file, &entries[1]).is_none(),
            "truncated archive must fall back cleanly instead of mapping past EOF"
        );
    }
}
