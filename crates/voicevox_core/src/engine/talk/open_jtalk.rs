use std::{
    fmt::{self, Debug},
    io::Write as _,
    sync::Mutex,
};

use anyhow::Context as _;
use camino::{Utf8Path, Utf8PathBuf};
use open_jtalk::{
    JpCommon, ManagedResource, Mecab, Njd, Text2MecabError, mecab_dict_index, text2mecab,
};
use tempfile::NamedTempFile;

use crate::error::ErrorRepr;

#[derive(thiserror::Error, Debug)]
#[error("`{function}`の実行が失敗しました")]
struct OpenjtalkFunctionError {
    function: &'static str,
    #[source]
    source: Option<Text2MecabError>,
}

/// # Panics
///
/// 出力結果が次の場合にパニックする。
///
/// - アクセント位置として`0`が存在する。
/// - 母音部分に母音以外の音素が置かれている。
pub(super) trait FullcontextExtractor {
    fn extract_fullcontext(&self, text: &str) -> anyhow::Result<Vec<String>>;
}

struct InnerState {
    resources: Option<Resources>,
    user_dict_words: Option<String>,
}

impl Debug for InnerState {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.debug_struct("InnerState")
            .field("resources", &self.resources)
            .finish_non_exhaustive()
    }
}

struct Inner {
    state: std::sync::Mutex<InnerState>,
    dict_dir: Utf8PathBuf,
}

impl Inner {
    fn new(open_jtalk_dict_dir: impl AsRef<Utf8Path>) -> crate::Result<Self> {
        let dict_dir = open_jtalk_dict_dir.as_ref().to_owned();

        if !dict_dir.join("sys.dic").is_file() {
            return Err(ErrorRepr::NotLoadedOpenjtalkDict.into());
        }

        let resources = if crate::core::memory_config::MemoryConfig::get().lazy_jtalk {
            None
        } else {
            Some(Self::load_resources(&dict_dir, None)?)
        };

        Ok(Self {
            state: Mutex::new(InnerState {
                resources,
                user_dict_words: None,
            }),
            dict_dir,
        })
    }

    fn load_resources(
        dict_dir: &Utf8Path,
        user_dict_words: Option<&str>,
    ) -> crate::Result<Resources> {
        let mut resources = Resources {
            mecab: ManagedResource::initialize(),
            njd: ManagedResource::initialize(),
            jpcommon: ManagedResource::initialize(),
        };

        if let Some(words) = user_dict_words.filter(|w| !w.is_empty()) {
            Self::compile_and_load_userdic(dict_dir, &mut resources.mecab, words)?;
        } else {
            // FIXME: 「システム辞書を読もうとしたけど読めなかった」というエラーをちゃんと用意する
            resources
                .mecab
                .load(dict_dir)
                .inspect_err(|e| tracing::error!("{e:?}"))
                .map_err(|_| ErrorRepr::NotLoadedOpenjtalkDict)?;
            let _ = advise_openjtalk_dict_random(dict_dir);
        }

        Ok(resources)
    }

    fn compile_and_load_userdic(
        dict_dir: &Utf8Path,
        mecab: &mut ManagedResource<Mecab>,
        words: &str,
    ) -> crate::Result<()> {
        // ユーザー辞書用のcsvを作成
        let mut temp_csv = NamedTempFile::new().map_err(|e| ErrorRepr::UseUserDict(e.into()))?;
        temp_csv
            .write_all(words.as_ref())
            .map_err(|e| ErrorRepr::UseUserDict(e.into()))?;
        let temp_csv_path = temp_csv.into_temp_path();
        let temp_dict = NamedTempFile::new().map_err(|e| ErrorRepr::UseUserDict(e.into()))?;
        let temp_dict_path = temp_dict.into_temp_path();

        // FIXME: `.unwrap()`ではなく、エラーとして回収する
        let temp_csv_path = Utf8Path::from_path(temp_csv_path.as_ref()).unwrap();
        let temp_dict_path = Utf8Path::from_path(temp_dict_path.as_ref()).unwrap();

        // Mecabでユーザー辞書をコンパイル
        // TODO: エラー（SEGV）が出るパターンを把握し、それをRust側で防ぐ。
        mecab_dict_index(&[
            "mecab-dict-index",
            "-d",
            dict_dir.as_ref(),
            "-u",
            temp_dict_path.as_ref(),
            "-f",
            "utf-8",
            "-t",
            "utf-8",
            temp_csv_path.as_ref(),
            "-q",
        ]);

        mecab
            .load_with_userdic(dict_dir, Some(temp_dict_path))
            .context("辞書を読み込めませんでした。")
            .map_err(ErrorRepr::UseUserDict)?;
        let _ = advise_openjtalk_dict_random(dict_dir);
        Ok(())
    }

    // TODO: 中断可能にする
    fn use_user_dict(&self, words: &str) -> crate::Result<()> {
        let stored = if words.is_empty() {
            None
        } else {
            Some(words.to_owned())
        };

        let mut state = self.state.lock().unwrap();
        if let Some(Resources { mecab, .. }) = state.resources.as_mut() {
            // `Mecab_load_with_userdic` calls `Mecab_clear` before attempting to open the
            // dictionary. Load into a fresh `Mecab` instance and swap only on success so a
            // failed update never leaves the active `Mecab` cleared/unusable.
            let mut next_mecab: ManagedResource<Mecab> = ManagedResource::initialize();
            // 空の辞書を読み込もうとするとクラッシュするのでユーザー辞書なしでロード
            if words.is_empty() {
                next_mecab
                    .load_with_userdic(self.dict_dir.as_ref(), None)
                    .context("辞書を読み込めませんでした。")
                    .map_err(ErrorRepr::UseUserDict)?;
                let _ = advise_openjtalk_dict_random(&self.dict_dir);
            } else {
                Self::compile_and_load_userdic(&self.dict_dir, &mut next_mecab, words)?;
            }
            *mecab = next_mecab;
        }
        // Commit `user_dict_words` only after active MeCab reload succeeds (or while unloaded)
        // under the same mutex so concurrent updates cannot diverge and failed loads cannot poison
        // subsequent lazy reloads.
        state.user_dict_words = stored;
        Ok(())
    }

    fn purge_resources(&self) {
        let mut state = self.state.lock().unwrap();
        if state.resources.take().is_some() {
            // `Resources` (and MeCab's `MAP_SHARED` dictionary mappings) have now been unmapped.
            // Advise the kernel while still holding `state` so a concurrent reload cannot race
            // with page-cache eviction.
            evict_openjtalk_dict_page_cache(&self.dict_dir);
        }
    }

    #[cfg(test)]
    fn is_loaded(&self) -> bool {
        self.state.lock().unwrap().resources.is_some()
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Ok(state) = self.state.get_mut()
            && state.resources.take().is_some()
        {
            evict_openjtalk_dict_page_cache(&self.dict_dir);
        }
    }
}

#[cfg(target_os = "linux")]
fn parse_proc_maps_readonly_ranges(
    maps: &str,
    target_path: &std::path::Path,
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    for line in maps.lines() {
        let mut rest = line.trim_start();
        let mut next_token = || -> Option<&str> {
            let end = rest.find(char::is_whitespace)?;
            let token = &rest[..end];
            rest = rest[end..].trim_start();
            Some(token)
        };

        let Some(addr_range) = next_token() else {
            continue;
        };
        let Some(perms) = next_token() else {
            continue;
        };
        if !perms.starts_with('r') || perms.contains('w') {
            continue;
        }
        // Skip offset, dev, inode; remaining `rest` preserves spaces in pathname.
        if next_token().is_none() || next_token().is_none() || next_token().is_none() {
            continue;
        }
        let pathname = rest;
        if pathname.is_empty() || std::path::Path::new(pathname) != target_path {
            continue;
        }

        let Some((start_hex, end_hex)) = addr_range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start_hex, 16),
            usize::from_str_radix(end_hex, 16),
        ) else {
            continue;
        };
        if start != 0 && end > start {
            ranges.push((start, end));
        }
    }
    ranges
}

#[cfg(target_os = "linux")]
fn advise_openjtalk_dict_random(dict_dir: &Utf8Path) -> usize {
    if !crate::core::memory_config::MemoryConfig::get().should_advise_jtalk_random() {
        return 0;
    }

    let Ok(target_path) = std::fs::canonicalize(dict_dir.join("sys.dic")) else {
        return 0;
    };
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return 0;
    };
    // SAFETY: querying OS page size via sysconf has no preconditions.
    let Ok(page_size) = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }) else {
        return 0;
    };
    if page_size == 0 {
        return 0;
    }

    let mut advised_bytes = 0usize;
    for (start, end) in parse_proc_maps_readonly_ranges(&maps, &target_path) {
        let len = end - start;
        if !start.is_multiple_of(page_size) || !len.is_multiple_of(page_size) {
            continue;
        }
        // SAFETY: `start..end` is a page-aligned read-only mapping of `sys.dic` from
        // `/proc/self/maps`; `MADV_RANDOM` only disables kernel speculative readahead on the VMA
        // without mutating or discarding memory.
        let rc = unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_RANDOM) };
        if rc == 0 {
            advised_bytes = advised_bytes.saturating_add(len);
        } else {
            tracing::debug!(
                "madvise(MADV_RANDOM) failed for {} ({start:#x}..{end:#x}): {}",
                target_path.display(),
                std::io::Error::last_os_error(),
            );
        }
    }
    advised_bytes
}

#[cfg(not(target_os = "linux"))]
fn advise_openjtalk_dict_random(_dict_dir: &Utf8Path) -> usize {
    0
}

#[cfg(target_os = "linux")]
fn evict_openjtalk_dict_page_cache(dict_dir: &Utf8Path) {
    use std::os::fd::AsRawFd as _;

    const DICT_FILES: [&str; 4] = ["sys.dic", "matrix.bin", "char.bin", "unk.dic"];
    for name in DICT_FILES {
        if let Ok(file) = std::fs::File::open(dict_dir.join(name)) {
            // SAFETY: `file` is a valid open read-only descriptor and MeCab has already unmapped
            // the dictionary files; best-effort eviction of clean page-cache pages.
            unsafe {
                let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn evict_openjtalk_dict_page_cache(_dict_dir: &Utf8Path) {}

impl FullcontextExtractor for Inner {
    fn extract_fullcontext(&self, text: &str) -> anyhow::Result<Vec<String>> {
        let mut state = self.state.lock().unwrap();
        if state.resources.is_none() {
            let loaded = Self::load_resources(&self.dict_dir, state.user_dict_words.as_deref())?;
            state.resources = Some(loaded);
        }
        let Resources {
            mecab,
            njd,
            jpcommon,
        } = state.resources.as_mut().expect("resources initialized");

        jpcommon.refresh();
        njd.refresh();
        mecab.refresh();

        let mecab_text = text2mecab(text).map_err(|e| OpenjtalkFunctionError {
            function: "text2mecab",
            source: Some(e),
        })?;
        if mecab.analysis(mecab_text) {
            njd.mecab2njd(
                mecab.get_feature().ok_or(OpenjtalkFunctionError {
                    function: "Mecab_get_feature",
                    source: None,
                })?,
                mecab.get_size(),
            );
            njd.set_pronunciation();
            njd.set_digit();
            njd.set_accent_phrase();
            njd.set_accent_type();
            njd.set_unvoiced_vowel();
            njd.set_long_vowel();
            jpcommon.njd2jpcommon(njd);
            jpcommon.make_label();
            jpcommon
                .get_label_feature_to_iter()
                .ok_or(OpenjtalkFunctionError {
                    function: "JPCommon_get_label_feature",
                    source: None,
                })
                .map(|iter| iter.map(|s| s.to_string()).collect())
                .map_err(Into::into)
        } else {
            Err(OpenjtalkFunctionError {
                function: "Mecab_analysis",
                source: None,
            }
            .into())
        }
    }
}

struct Resources {
    mecab: ManagedResource<Mecab>,
    njd: ManagedResource<Njd>,
    jpcommon: ManagedResource<JpCommon>,
}

impl Debug for Resources {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        // FIXME: open_jtalk-rs側に`Debug`実装を入れる
        let Self {
            mecab: _,
            njd: _,
            jpcommon: _,
        } = self;
        fmt.debug_struct("Resources")
            .field("mecab", &format_args!("_"))
            .field("njd", &format_args!("_"))
            .field("jpcommon", &format_args!("_"))
            .finish()
    }
}

pub(crate) mod blocking {
    use std::{
        fmt::{self, Debug},
        sync::Arc,
    };

    use camino::Utf8Path;

    use crate::assert::assert_send_sync;

    use super::Inner;

    use super::{
        super::{AccentPhrase, extract_full_context_label},
        FullcontextExtractor,
    };

    /// テキスト解析器としてのOpen JTalk。
    #[cfg_attr(doc, doc(alias = "OpenJtalkRc"))]
    #[derive(Clone)]
    pub struct OpenJtalk(pub(super) Arc<Inner>);

    impl self::OpenJtalk {
        #[cfg_attr(doc, doc(alias = "voicevox_open_jtalk_rc_new"))]
        pub fn new(open_jtalk_dict_dir: impl AsRef<Utf8Path>) -> crate::Result<Self> {
            Inner::new(open_jtalk_dict_dir).map(Into::into).map(Self)
        }

        /// ユーザー辞書を設定する。
        ///
        /// この関数を呼び出した後にユーザー辞書を変更した場合は、再度この関数を呼ぶ必要がある。
        #[cfg_attr(doc, doc(alias = "voicevox_open_jtalk_rc_use_user_dict"))]
        pub fn use_user_dict(&self, user_dict: &crate::blocking::UserDict) -> crate::Result<()> {
            let words = &user_dict.to_mecab_format();
            self.0.use_user_dict(words)
        }

        #[doc(hidden)]
        pub fn purge_resources_on_empty(&self) {
            if crate::core::memory_config::MemoryConfig::get().purge_jtalk_on_empty {
                self.0.purge_resources();
            }
        }
    }

    impl FullcontextExtractor for self::OpenJtalk {
        fn extract_fullcontext(&self, text: &str) -> anyhow::Result<Vec<String>> {
            self.0.extract_fullcontext(text)
        }
    }

    impl crate::blocking::TextAnalyzer for self::OpenJtalk {
        fn analyze(&self, text: &str) -> anyhow::Result<Vec<AccentPhrase>> {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            Ok(extract_full_context_label(&*self.0, text)?)
        }
    }

    impl Debug for self::OpenJtalk {
        fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
            let Self(inner) = self;
            let Inner { state, dict_dir } = &**inner;
            fmt.debug_struct("OpenJtalk")
                .field("state", state)
                .field("dict_dir", dict_dir)
                .finish()
        }
    }

    assert_send_sync!(self::OpenJtalk);
}

pub(crate) mod nonblocking {
    use camino::Utf8Path;

    use crate::assert::assert_send_sync;

    use super::super::{AccentPhrase, extract_full_context_label};

    /// テキスト解析器としてのOpen JTalk。
    ///
    /// # Performance
    ///
    /// [blocking]クレートにより動いている。詳しくは[`nonblocking`モジュールのドキュメント]を参照。
    ///
    /// [blocking]: https://docs.rs/crate/blocking
    /// [`nonblocking`モジュールのドキュメント]: crate::nonblocking
    #[derive(Clone, derive_more::Debug)]
    #[debug("{_0:?}")]
    pub struct OpenJtalk(pub(in super::super) super::blocking::OpenJtalk);

    impl self::OpenJtalk {
        pub async fn new(open_jtalk_dict_dir: impl AsRef<Utf8Path>) -> crate::Result<Self> {
            let open_jtalk_dict_dir = open_jtalk_dict_dir.as_ref().to_owned();
            let blocking =
                crate::task::asyncify(|| super::blocking::OpenJtalk::new(open_jtalk_dict_dir))
                    .await?;
            Ok(Self(blocking))
        }

        /// ユーザー辞書を設定する。
        ///
        /// この関数を呼び出した後にユーザー辞書を変更した場合は、再度この関数を呼ぶ必要がある。
        pub async fn use_user_dict(
            &self,
            user_dict: &crate::nonblocking::UserDict,
        ) -> crate::Result<()> {
            let inner = self.0.0.clone();
            let words = user_dict.to_mecab_format();
            crate::task::asyncify(move || inner.use_user_dict(&words)).await
        }
    }

    impl crate::nonblocking::TextAnalyzer for self::OpenJtalk {
        async fn analyze(&self, text: &str) -> anyhow::Result<Vec<AccentPhrase>> {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            let inner = self.0.0.clone();
            let text = text.to_owned();
            crate::task::asyncify(move || extract_full_context_label(&*inner, &text))
                .await
                .map_err(Into::into)
        }
    }

    assert_send_sync!(self::OpenJtalk);
}

#[cfg(test)]
mod tests {
    use ::test_util::OPEN_JTALK_DIC_DIR;
    use rstest::rstest;

    use crate::macros::tests::assert_debug_fmt_eq;

    use super::{FullcontextExtractor as _, OpenjtalkFunctionError};

    fn testdata_hello_hiho() -> Vec<String> {
        // こんにちは、ヒホです。の期待値
        vec![
            // sil (無音)
            String::from(
                "xx^xx-sil+k=o/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx",
            ) + "/F:xx_xx#xx_xx@xx_xx|xx_xx/G:5_5%0_xx_xx/H:xx_xx/I:xx-xx"
                + "@xx+xx&xx-xx|xx+xx/J:1_5/K:2+2-9",
            // k
            String::from("xx^sil-k+o=N/A:-4+1+5/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // o
            String::from("sil^k-o+N=n/A:-4+1+5/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // N (ん)
            String::from("k^o-N+n=i/A:-3+2+4/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // n
            String::from("o^N-n+i=ch/A:-2+3+3/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // i
            String::from("N^n-i+ch=i/A:-2+3+3/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // ch
            String::from("n^i-ch+i=w/A:-1+4+2/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // i
            String::from("i^ch-i+w=a/A:-1+4+2/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // w
            String::from("ch^i-w+a=pau/A:0+5+1/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // a
            String::from("i^w-a+pau=h/A:0+5+1/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // pau (読点)
            String::from("w^a-pau+h=i/A:xx+xx+xx/B:09-xx_xx/C:xx_xx+xx/D:09+xx_xx/E:5_5!0_xx-xx")
                + "/F:xx_xx#xx_xx@xx_xx|xx_xx/G:4_1%0_xx_xx/H:1_5/I:xx-xx"
                + "@xx+xx&xx-xx|xx+xx/J:1_4/K:2+2-9",
            // h
            String::from("a^pau-h+i=h/A:0+1+4/B:09-xx_xx/C:09_xx+xx/D:22+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // i
            String::from("pau^h-i+h=o/A:0+1+4/B:09-xx_xx/C:09_xx+xx/D:22+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // h
            String::from("h^i-h+o=d/A:1+2+3/B:09-xx_xx/C:22_xx+xx/D:10+7_2/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // o
            String::from("i^h-o+d=e/A:1+2+3/B:09-xx_xx/C:22_xx+xx/D:10+7_2/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // d
            String::from("h^o-d+e=s/A:2+3+2/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // e
            String::from("o^d-e+s=U/A:2+3+2/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // s
            String::from("d^e-s+U=sil/A:3+4+1/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // U (無声母音)
            String::from("e^s-U+sil=xx/A:3+4+1/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // sil (無音)
            String::from("s^U-sil+xx=xx/A:xx+xx+xx/B:10-7_2/C:xx_xx+xx/D:xx+xx_xx/E:4_1!0_xx-xx")
                + "/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:1_4/I:xx-xx"
                + "@xx+xx&xx-xx|xx+xx/J:xx_xx/K:2+2-9",
        ]
    }

    #[rstest]
    #[case("", Err(OpenjtalkFunctionError { function: "Mecab_get_feature", source: None }.into()))]
    #[case("こんにちは、ヒホです。", Ok(testdata_hello_hiho()))]
    #[tokio::test]
    async fn extract_fullcontext_works(
        #[case] text: &str,
        #[case] expected: anyhow::Result<Vec<String>>,
    ) {
        let open_jtalk = super::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
            .await
            .unwrap();
        let result = open_jtalk.0.extract_fullcontext(text);
        assert_debug_fmt_eq!(expected, result);
    }

    #[rstest]
    #[case("こんにちは、ヒホです。", Ok(testdata_hello_hiho()))]
    #[tokio::test]
    async fn extract_fullcontext_loop_works(
        #[case] text: &str,
        #[case] expected: anyhow::Result<Vec<String>>,
    ) {
        let open_jtalk = super::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
            .await
            .unwrap();
        for _ in 0..10 {
            let result = open_jtalk.0.extract_fullcontext(text);
            assert_debug_fmt_eq!(expected, result);
        }
    }

    #[tokio::test]
    async fn lazy_load_purge_and_reload_works() {
        let open_jtalk = super::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
            .await
            .unwrap();
        assert!(!open_jtalk.0.0.is_loaded());

        let first = open_jtalk
            .0
            .extract_fullcontext("こんにちは、ヒホです。")
            .unwrap();
        assert!(open_jtalk.0.0.is_loaded());
        assert_eq!(first, testdata_hello_hiho());

        open_jtalk.0.purge_resources_on_empty();
        assert!(!open_jtalk.0.0.is_loaded());

        let reloaded = open_jtalk
            .0
            .extract_fullcontext("こんにちは、ヒホです。")
            .unwrap();
        assert!(open_jtalk.0.0.is_loaded());
        assert_eq!(reloaded, testdata_hello_hiho());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn purge_and_drop_evict_dict_page_cache() {
        use std::{os::fd::AsRawFd as _, path::Path};

        fn count_resident_pages(path: &Path) -> usize {
            let file = std::fs::File::open(path).unwrap();
            let len = usize::try_from(file.metadata().unwrap().len()).unwrap();
            assert!(len > 0);
            // SAFETY: querying OS page size via sysconf has no preconditions.
            let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
            // SAFETY: read-only MAP_PRIVATE mapping of an open file descriptor for its exact size.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED);
            let num_pages = len.div_ceil(page_size);
            let mut vec = vec![0u8; num_pages];
            // SAFETY: `ptr` spans `len` bytes and `vec` has `len.div_ceil(page_size)` entries.
            let rc = unsafe { libc::mincore(ptr, len, vec.as_mut_ptr()) };
            // SAFETY: `ptr` and `len` originate from the matching `mmap` call above.
            let _ = unsafe { libc::munmap(ptr, len) };
            assert_eq!(rc, 0);
            vec.iter().filter(|&&b| (b & 1) != 0).count()
        }

        // Copy dictionary files into an isolated directory and flush dirty pages so parallel tests
        // using `OPEN_JTALK_DIC_DIR` never interfere with `mincore` measurements.
        let tmp_dir = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(OPEN_JTALK_DIC_DIR).unwrap() {
            let entry = entry.unwrap();
            let src_path = entry.path();
            if !src_path.is_file() {
                continue;
            }
            let dst_path = tmp_dir.path().join(entry.file_name());
            let mut src = std::fs::File::open(&src_path).unwrap();
            let mut dst = std::fs::File::create(&dst_path).unwrap();
            std::io::copy(&mut src, &mut dst).unwrap();
            dst.sync_data().unwrap();
        }
        let dict_dir = camino::Utf8PathBuf::try_from(tmp_dir.path().to_path_buf()).unwrap();
        let sys_dic = tmp_dir.path().join("sys.dic");

        let open_jtalk = super::nonblocking::OpenJtalk::new(&dict_dir).await.unwrap();
        let first = open_jtalk
            .0
            .extract_fullcontext("こんにちは、ヒホです。")
            .unwrap();
        assert_eq!(first, testdata_hello_hiho());
        assert!(
            count_resident_pages(&sys_dic) > 0,
            "expected sys.dic pages resident after analysis"
        );

        open_jtalk.0.purge_resources_on_empty();
        assert_eq!(
            count_resident_pages(&sys_dic),
            0,
            "expected purge_resources_on_empty() to evict clean sys.dic page cache"
        );

        let reloaded = open_jtalk
            .0
            .extract_fullcontext("こんにちは、ヒホです。")
            .unwrap();
        assert_eq!(reloaded, testdata_hello_hiho());
        assert!(
            count_resident_pages(&sys_dic) > 0,
            "expected sys.dic pages resident after reload"
        );

        drop(open_jtalk);
        assert_eq!(
            count_resident_pages(&sys_dic),
            0,
            "expected Drop for Inner to evict clean sys.dic page cache"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parse_proc_maps_readonly_ranges_filters_correctly() {
        use std::path::Path;

        let maps = "\
7f0000001000-7f0006241000 r--s 00000000 08:01 12345 /tmp/my dict dir/sys.dic
7f0006241000-7f0006242000 rw-p 00000000 08:01 12345 /tmp/my dict dir/sys.dic
7f0006242000-7f0006245000 r--p 00000000 08:01 12346 /tmp/my dict dir/sys.dic
7f0006245000-7f0006246000 r--s 00000000 08:01 12347 /tmp/my dict dir/sys.dic (deleted)
7f0006246000-7f0006248000 r--s 00000000 08:01 12348 /tmp/my dict dir/matrix.bin
malformed line
";
        let ranges =
            super::parse_proc_maps_readonly_ranges(maps, Path::new("/tmp/my dict dir/sys.dic"));
        assert_eq!(
            ranges,
            vec![
                (0x7f00_0000_1000, 0x7f00_0624_1000),
                (0x7f00_0624_2000, 0x7f00_0624_5000),
            ],
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn load_applies_madv_random_to_sys_dic() {
        // Copy dictionary files into an isolated directory so parallel tests using
        // `OPEN_JTALK_DIC_DIR` cannot interfere with `/proc/self/smaps` assertions.
        let tmp_dir = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(OPEN_JTALK_DIC_DIR).unwrap() {
            let entry = entry.unwrap();
            let src_path = entry.path();
            if !src_path.is_file() {
                continue;
            }
            let dst_path = tmp_dir.path().join(entry.file_name());
            std::fs::copy(&src_path, &dst_path).unwrap();
        }
        let dict_dir = camino::Utf8PathBuf::try_from(tmp_dir.path().to_path_buf()).unwrap();
        let target = std::fs::canonicalize(tmp_dir.path().join("sys.dic")).unwrap();
        let file_len = usize::try_from(std::fs::metadata(&target).unwrap().len()).unwrap();

        let open_jtalk = super::nonblocking::OpenJtalk::new(&dict_dir).await.unwrap();
        let _ = open_jtalk
            .0
            .extract_fullcontext("こんにちは、ヒホです。")
            .unwrap();

        // First assert that `Inner::load_resources` already applied `MADV_RANDOM` on load.
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let mut in_sys_dic = false;
            let mut found_rr = false;
            for line in smaps.lines() {
                let is_vma_header = line
                    .split_whitespace()
                    .next()
                    .is_some_and(|tok| tok.contains('-') && !tok.ends_with(':'));
                if is_vma_header {
                    in_sys_dic = !super::parse_proc_maps_readonly_ranges(line, &target).is_empty();
                } else if in_sys_dic
                    && let Some(flags) = line.strip_prefix("VmFlags:")
                    && flags.split_whitespace().any(|flag| flag == "rr")
                {
                    found_rr = true;
                    break;
                }
            }
            assert!(
                found_rr,
                "expected VmFlags for {} to contain `rr` (MADV_RANDOM) after load",
                target.display()
            );
        }

        let advised = super::advise_openjtalk_dict_random(&dict_dir);
        assert!(
            advised >= file_len,
            "expected advised bytes ({advised}) >= sys.dic length ({file_len})"
        );
    }

    #[tokio::test]
    async fn use_user_dict_error_preserves_prior_user_dict_across_purge() {
        // Isolate dictionary files in a temp dir so we can induce a deterministic
        // `load_with_userdic` failure without triggering `mecab_dict_index` C++ abort.
        let tmp_dir = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(OPEN_JTALK_DIC_DIR).unwrap() {
            let entry = entry.unwrap();
            let src_path = entry.path();
            if src_path.is_file() {
                std::fs::copy(&src_path, tmp_dir.path().join(entry.file_name())).unwrap();
            }
        }
        let dict_dir = camino::Utf8PathBuf::try_from(tmp_dir.path().to_path_buf()).unwrap();
        let open_jtalk = super::nonblocking::OpenJtalk::new(&dict_dir).await.unwrap();

        let without_user_dict = open_jtalk.0.extract_fullcontext("テスト語").unwrap();
        assert!(open_jtalk.0.0.is_loaded());

        // Install a valid user dictionary entry and confirm it changes pronunciation.
        let dict = crate::blocking::UserDict::new();
        dict.add_word(
            crate::UserDictWord::builder()
                .word_type(crate::UserDictWordType::ProperNoun)
                .priority(10u32.try_into().unwrap())
                .build("テスト語", "カスタムヨミ".to_owned(), 1)
                .unwrap(),
        )
        .unwrap();
        open_jtalk.0.use_user_dict(&dict).unwrap();
        let with_user_dict = open_jtalk.0.extract_fullcontext("テスト語").unwrap();
        assert_ne!(
            with_user_dict, without_user_dict,
            "user dict must alter fullcontext labels"
        );

        // Move `sys.dic` aside so clearing the user dict fails cleanly in `load_with_userdic`.
        let sys_dic = tmp_dir.path().join("sys.dic");
        let sys_dic_bak = tmp_dir.path().join("sys.dic.bak");
        std::fs::rename(&sys_dic, &sys_dic_bak).unwrap();
        let clear_err = open_jtalk.0.0.use_user_dict("");
        std::fs::rename(&sys_dic_bak, &sys_dic).unwrap();
        assert!(
            clear_err.is_err(),
            "clearing dict without sys.dic should fail"
        );

        // 1. Live MeCab must still work immediately WITHOUT requiring `purge_resources()`.
        let immediately_after_err = open_jtalk.0.extract_fullcontext("テスト語").unwrap();
        assert_eq!(immediately_after_err, with_user_dict);

        // 2. Purge and reload lazily: the failed clear must not have overwritten `user_dict_words`.
        open_jtalk.0.0.purge_resources();
        assert!(!open_jtalk.0.0.is_loaded());
        let after_reload = open_jtalk.0.extract_fullcontext("テスト語").unwrap();
        assert_eq!(after_reload, with_user_dict);
    }
}
