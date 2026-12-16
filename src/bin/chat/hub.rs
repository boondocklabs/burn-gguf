//! Model acquisition is independent of CUDA and runs on the inference worker.
use anyhow::{Context, Result, ensure};
use hf_hub::{
    Cache, Repo, RepoType,
    api::{Progress, sync::ApiBuilder},
};
use std::{
    path::{Component, Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct Options {
    pub repo: Option<String>,
    pub file: Option<String>,
    pub quant: Option<String>,
    pub revision: String,
    pub tokenizer_repo: Option<String>,
    pub tokenizer_revision: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub offline: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            repo: None,
            file: None,
            quant: None,
            revision: "main".into(),
            tokenizer_repo: None,
            tokenizer_revision: None,
            cache_dir: None,
            offline: false,
        }
    }
}

fn relative(value: &str) -> bool {
    !value.is_empty()
        && !value.contains('\\')
        && !value.chars().any(char::is_control)
        && Path::new(value)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}
fn repo_id(id: &str) -> bool {
    let parts = id.split('/').collect::<Vec<_>>();
    parts.len() == 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && *p != "."
                && *p != ".."
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
}
impl Options {
    pub fn shorthand(&mut self, model: &mut String) -> Result<()> {
        if Path::new(model).is_file() {
            return Ok(());
        }
        if let Some((repo, quant)) = model.split_once(':').filter(|(repo, _)| repo_id(repo)) {
            ensure!(
                self.repo.is_none() && self.file.is_none() && self.quant.is_none(),
                "use OWNER/REPO:QUANT or --hf-repo/--hf-file, not both"
            );
            ensure!(
                !quant.is_empty()
                    && quant
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-')),
                "invalid quantization selector {quant:?}"
            );
            self.repo = Some(repo.into());
            self.quant = Some(quant.into());
            model.clear();
        }
        Ok(())
    }

    pub fn validate(&self, model: &str, tokenizer: &str) -> Result<()> {
        ensure!(
            self.repo.is_some() == model.is_empty(),
            "pass a local MODEL.gguf or --hf-repo OWNER/REPO --hf-file FILE.gguf"
        );
        ensure!(
            (self.file.is_some() || self.quant.is_some()) == self.repo.is_some()
                && !(self.file.is_some() && self.quant.is_some()),
            "use OWNER/REPO:QUANT or --hf-repo OWNER/REPO --hf-file FILE.gguf"
        );
        ensure!(
            self.tokenizer_repo.is_none() || tokenizer.is_empty(),
            "use either --tokenizer PATH or --tokenizer-repo OWNER/REPO"
        );
        ensure!(
            self.tokenizer_revision.is_none()
                || self.tokenizer_repo.is_some()
                || self.repo.is_some(),
            "--tokenizer-revision requires a Hub repository"
        );
        ensure!(
            self.repo.is_some() || self.revision == "main",
            "--revision requires --hf-repo"
        );
        for repo in self.repo.iter().chain(self.tokenizer_repo.iter()) {
            ensure!(
                repo_id(repo),
                "invalid Hub repository {repo:?}; expected OWNER/REPO"
            );
        }
        for revision in std::iter::once(&self.revision).chain(self.tokenizer_revision.iter()) {
            ensure!(relative(revision), "invalid Hub revision {revision:?}");
        }
        if let Some(file) = &self.file {
            ensure!(
                relative(file) && file.ends_with(".gguf"),
                "--hf-file must be a relative .gguf filename"
            );
            let split = file.rsplit_once("-of-").is_some_and(|(prefix, total)| {
                let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
                total.strip_suffix(".gguf").is_some_and(digits)
                    && prefix.rsplit('-').next().is_some_and(digits)
            });
            ensure!(
                !split,
                "split GGUF files are not supported; select a single-file GGUF"
            );
        }
        Ok(())
    }

    fn cache(&self) -> Cache {
        self.cache_dir
            .clone()
            .or_else(|| std::env::var_os("HF_HUB_CACHE").map(PathBuf::from))
            .map(Cache::new)
            .unwrap_or_else(Cache::from_env)
    }

    fn api(&self) -> Result<hf_hub::api::sync::Api> {
        let token = std::env::var("HF_TOKEN")
            .ok()
            .filter(|t| !t.is_empty())
            .or_else(|| Cache::from_env().token());
        Ok(ApiBuilder::from_env()
            .with_cache_dir(self.cache().path().clone())
            .with_token(token)
            .with_progress(false)
            .with_retries(2)
            .build()?)
    }

    fn metadata_path(&self, repo: &str) -> PathBuf {
        let revision = self
            .revision
            .bytes()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        self.cache()
            .path()
            .join(".burn-gguf")
            .join(Repo::model(repo.into()).folder_name())
            .join(format!("{revision}.json"))
    }

    fn metadata(&self, repo: &str, status: &mut impl FnMut(String)) -> Result<serde_json::Value> {
        let path = self.metadata_path(repo);
        if path.is_file() {
            return Ok(serde_json::from_slice(&std::fs::read(path)?)?);
        }
        ensure!(
            !self.offline,
            "repository listing for {repo}@{} is not cached; run once without --offline",
            self.revision
        );
        status(format!("Looking up GGUF files in {repo}"));
        let repo = Repo::with_revision(repo.into(), RepoType::Model, self.revision.clone());
        let info: serde_json::Value = self.api()?.repo(repo).info_request().call()?.into_json()?;
        ensure!(
            info["siblings"].is_array(),
            "Hub repository listing has no files"
        );
        std::fs::create_dir_all(path.parent().unwrap())?;
        let temp = path.with_extension(format!("tmp-{}", std::process::id()));
        std::fs::write(&temp, serde_json::to_vec(&info)?)?;
        std::fs::rename(temp, path)?;
        Ok(info)
    }

    fn select_file(info: &serde_json::Value, quant: &str) -> Result<String> {
        let quant = quant.to_ascii_uppercase();
        let files = info["siblings"]
            .as_array()
            .context("Hub repository listing has no files")?
            .iter()
            .filter_map(|s| s["rfilename"].as_str())
            .filter(|s| s.ends_with(".gguf"))
            .collect::<Vec<_>>();
        let mut matches = files
            .iter()
            .filter(|f| {
                let name = f
                    .rsplit('/')
                    .next()
                    .unwrap()
                    .trim_end_matches(".gguf")
                    .to_ascii_uppercase();
                (name == quant || name.ends_with(&format!("-{quant}")))
                    && (quant.starts_with("UD-") || !name.ends_with(&format!("-UD-{quant}")))
            })
            .copied()
            .collect::<Vec<_>>();
        matches.sort_unstable();
        matches.dedup();
        ensure!(
            !matches.is_empty(),
            "no GGUF matches quant {quant}. Available GGUFs: {}",
            files.join(", ")
        );
        ensure!(
            matches.len() == 1,
            "quant {quant} is ambiguous: {}. Use --hf-file to select one",
            matches.join(", ")
        );
        ensure!(
            relative(matches[0]),
            "invalid GGUF filename in repository listing"
        );
        Ok(matches[0].into())
    }

    fn tokenizer_source(info: &serde_json::Value, repo: &str) -> Result<String> {
        if info["siblings"]
            .as_array()
            .is_some_and(|files| files.iter().any(|f| f["rfilename"] == "tokenizer.json"))
        {
            return Ok(repo.into());
        }
        let base = &info["cardData"]["base_model"];
        let candidates: Vec<&str> = match base {
            serde_json::Value::String(s) => vec![s],
            serde_json::Value::Array(v) => v.iter().filter_map(|v| v.as_str()).collect(),
            _ => Vec::new(),
        };
        ensure!(
            candidates.len() == 1 && repo_id(candidates[0]),
            "{repo} has no tokenizer.json and no unique base model; specify --tokenizer-repo or --tokenizer"
        );
        Ok(candidates[0].into())
    }

    fn fetch(
        &self,
        repo: &str,
        revision: &str,
        file: &str,
        status: &mut impl FnMut(String),
    ) -> Result<PathBuf> {
        let cache = self.cache();
        let repo = Repo::with_revision(repo.into(), RepoType::Model, revision.into());
        // Python Hub caches omit refs for a commit SHA. Accept those snapshots
        // as well as the branch/tag refs resolved by hf-hub itself.
        let pinned = (revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_hexdigit()))
            .then(|| {
                cache
                    .path()
                    .join(repo.folder_name())
                    .join("snapshots")
                    .join(revision)
                    .join(file)
            })
            .filter(|p| p.is_file());
        if let Some(path) = cache
            .repo(repo.clone())
            .get(file)
            .filter(|p| p.is_file())
            .or(pinned)
        {
            status(format!("Using cached {file}"));
            return Ok(path);
        }
        ensure!(
            !self.offline,
            "{file} at {}@{revision} is not cached; remove --offline to download it",
            repo.url()
        );
        status(format!(
            "Connecting to Hugging Face: {} / {file}",
            repo.url()
        ));
        let api = self.api()?;
        api.repo(repo).download_with_progress(file, DownloadProgress {
            status, file: file.into(), downloaded: 0, total: 0, last: Instant::now(),
        }).with_context(|| format!("cannot download {file}; check the repository, revision and HF_TOKEN. For tokenizer.json use --tokenizer-repo OWNER/REPO or --tokenizer PATH"))
    }

    pub fn resolve(
        &self,
        model: &str,
        tokenizer: &str,
        mut status: impl FnMut(String),
    ) -> Result<(PathBuf, PathBuf)> {
        self.validate(model, tokenizer)?;
        let info = match &self.repo {
            Some(repo) if self.quant.is_some() => Some(self.metadata(repo, &mut status)?),
            _ => None,
        };
        let file = self
            .quant
            .as_ref()
            .map(|q| Self::select_file(info.as_ref().unwrap(), q))
            .transpose()?
            .or(self.file.clone());
        if let Some(file) = &file {
            status(format!("Selected {file}"));
        }
        let local_model = PathBuf::from(model);
        if self.repo.is_none() {
            ensure!(
                local_model.is_file(),
                "model file does not exist: {}",
                local_model.display()
            );
        }
        let auto_tokenizer = if tokenizer.is_empty() && self.tokenizer_repo.is_none() {
            info.as_ref()
                .map(|info| Self::tokenizer_source(info, self.repo.as_ref().unwrap()))
                .transpose()?
        } else {
            None
        };
        let tokenizer = if !tokenizer.is_empty() {
            PathBuf::from(tokenizer)
        } else if let Some(repo) = self
            .tokenizer_repo
            .as_ref()
            .or(auto_tokenizer.as_ref())
            .or(self.repo.as_ref())
        {
            let revision = self.tokenizer_revision.as_deref().unwrap_or_else(|| {
                if Some(repo) == self.repo.as_ref() {
                    &self.revision
                } else {
                    "main"
                }
            });
            self.fetch(repo, revision, "tokenizer.json", &mut status)?
        } else {
            local_model
                .parent()
                .unwrap_or(Path::new("."))
                .join("tokenizer.json")
        };
        ensure!(
            tokenizer.is_file(),
            "tokenizer file does not exist: {}; use --tokenizer PATH or --tokenizer-repo OWNER/REPO",
            tokenizer.display()
        );
        let model = match &self.repo {
            Some(repo) => {
                self.fetch(repo, &self.revision, file.as_deref().unwrap(), &mut status)?
            }
            None => local_model,
        };
        Ok((model, tokenizer))
    }
}

struct DownloadProgress<'a, F> {
    status: &'a mut F,
    file: String,
    downloaded: usize,
    total: usize,
    last: Instant,
}
impl<F: FnMut(String)> DownloadProgress<'_, F> {
    fn report(&mut self) {
        (self.status)(format!(
            "Downloading {}: {:.1} / {:.1} MiB",
            self.file,
            self.downloaded as f64 / 1048576.,
            self.total as f64 / 1048576.
        ));
        self.last = Instant::now();
    }
}
impl<F: FnMut(String)> Progress for DownloadProgress<'_, F> {
    fn init(&mut self, size: usize, _filename: &str) {
        self.total = size;
        self.report();
    }
    fn update(&mut self, size: usize) {
        self.downloaded += size;
        if self.last.elapsed() >= Duration::from_millis(250) {
            self.report();
        }
    }
    fn finish(&mut self) {
        (self.status)(format!("Cached {}", self.file));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn listing(files: &[&str]) -> serde_json::Value {
        serde_json::json!({"siblings": files.iter().map(|f| serde_json::json!({"rfilename": f})).collect::<Vec<_>>(),
            "cardData": {"base_model": ["org/base"]}})
    }
    #[test]
    fn quant_selection_is_exact_case_insensitive_and_unambiguous() -> Result<()> {
        let info = listing(&["model-Q8_0.gguf", "model-UD-Q8_K_XL.gguf", "README.md"]);
        assert_eq!(
            Options::select_file(&info, "ud-q8_k_xl")?,
            "model-UD-Q8_K_XL.gguf"
        );
        assert_eq!(Options::select_file(&info, "Q8_0")?, "model-Q8_0.gguf");
        assert!(Options::select_file(&info, "Q8_K_XL").is_err());
        assert!(
            Options::select_file(&listing(&["a-Q8_0.gguf", "b-Q8_0.gguf"]), "Q8_0")
                .unwrap_err()
                .to_string()
                .contains("ambiguous")
        );
        assert!(
            Options::select_file(&listing(&["model-Q8_0-00001-of-00002.gguf"]), "Q8_0").is_err()
        );
        Ok(())
    }
    #[test]
    fn shorthand_resolves_cached_quant_and_base_tokenizer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut options = Options {
            offline: true,
            cache_dir: Some(dir.path().into()),
            ..Default::default()
        };
        let mut source = "org/model:UD-Q8_K_XL".into();
        options.shorthand(&mut source)?;
        assert!(source.is_empty());
        let model = cached(
            dir.path(),
            "org/model",
            "main",
            "a",
            "model-UD-Q8_K_XL.gguf",
        );
        let tokenizer = cached(dir.path(), "org/base", "main", "b", "tokenizer.json");
        let meta = options.metadata_path("org/model");
        std::fs::create_dir_all(meta.parent().unwrap())?;
        std::fs::write(
            &meta,
            serde_json::to_vec(&listing(&["model-UD-Q8_K_XL.gguf"]))?,
        )?;
        assert_eq!(options.resolve("", "", |_| {})?, (model, tokenizer));
        std::fs::remove_file(meta)?;
        assert!(
            options
                .resolve("", "", |_| {})
                .unwrap_err()
                .to_string()
                .contains("listing")
        );
        assert!(
            Options::default()
                .shorthand(&mut "org/model:".into())
                .is_err()
        );
        assert!(options.shorthand(&mut "org/model:Q8_0".into()).is_err());
        Ok(())
    }
    fn cached(cache: &Path, repo: &str, revision: &str, commit: &str, file: &str) -> PathBuf {
        let repo = Repo::with_revision(repo.into(), RepoType::Model, revision.into());
        let path = cache
            .join(repo.folder_name())
            .join("snapshots")
            .join(commit)
            .join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"fixture").unwrap();
        Cache::new(cache.into())
            .repo(repo)
            .create_ref(commit)
            .unwrap();
        path
    }
    #[test]
    fn cache_only_revisions_and_separate_tokenizer_repo() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let model = cached(dir.path(), "org/model", "v1", "a", "model.gguf");
        let tokenizer = cached(dir.path(), "org/base", "main", "b", "tokenizer.json");
        let options = Options {
            repo: Some("org/model".into()),
            file: Some("model.gguf".into()),
            revision: "v1".into(),
            tokenizer_repo: Some("org/base".into()),
            cache_dir: Some(dir.path().into()),
            offline: true,
            ..Default::default()
        };
        assert_eq!(options.resolve("", "", |_| {})?, (model, tokenizer));
        let missing = Options {
            revision: "v2".into(),
            ..options
        };
        assert!(
            missing
                .resolve("", "", |_| {})
                .unwrap_err()
                .to_string()
                .contains("not cached")
        );
        Ok(())
    }
    #[test]
    fn commit_snapshot_without_ref_and_local_tokenizer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let model = cached(dir.path(), "org/model", sha, sha, "model.gguf");
        std::fs::remove_dir_all(dir.path().join("models--org--model/refs"))?;
        let tokenizer = dir.path().join("local.json");
        std::fs::write(&tokenizer, b"fixture")?;
        let options = Options {
            repo: Some("org/model".into()),
            file: Some("model.gguf".into()),
            revision: sha.into(),
            cache_dir: Some(dir.path().into()),
            offline: true,
            ..Default::default()
        };
        assert_eq!(
            options.resolve("", tokenizer.to_str().unwrap(), |_| {})?,
            (model, tokenizer)
        );
        Ok(())
    }
    #[test]
    fn rejects_conflicting_sources_and_escaping_paths() {
        let mut options = Options {
            repo: Some("org/model".into()),
            file: Some("model.gguf".into()),
            ..Default::default()
        };
        assert!(options.validate("local.gguf", "").is_err());
        options.file = Some("../model.gguf".into());
        assert!(options.validate("", "").is_err());
        options.file = Some("model.gguf".into());
        options.revision = "../../escape".into();
        assert!(options.validate("", "").is_err());
    }
    #[test]
    fn local_model_uses_adjacent_tokenizer_without_network() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let model = dir.path().join("model.gguf");
        let tokenizer = dir.path().join("tokenizer.json");
        std::fs::write(&model, b"fixture")?;
        std::fs::write(&tokenizer, b"fixture")?;
        assert_eq!(
            Options::default().resolve(model.to_str().unwrap(), "", |_| {})?,
            (model, tokenizer)
        );
        Ok(())
    }
    #[test]
    #[ignore = "downloads a small public config from Hugging Face; requires network"]
    fn live_download_and_offline_cache_reuse() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut options = Options {
            cache_dir: Some(dir.path().into()),
            ..Default::default()
        };
        let path = options.fetch("Qwen/Qwen3.5-0.8B", "main", "config.json", &mut |_| {})?;
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        assert!(config.is_object());
        options.offline = true;
        assert_eq!(
            options.fetch("Qwen/Qwen3.5-0.8B", "main", "config.json", &mut |_| {})?,
            path
        );
        Ok(())
    }
    #[test]
    #[ignore = "queries public Hub metadata; requires network"]
    fn live_requested_quant_and_base_tokenizer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut options = Options {
            cache_dir: Some(dir.path().into()),
            ..Default::default()
        };
        let mut model = "unsloth/Qwen3.5-0.8B-GGUF:UD-Q8_K_XL".into();
        options.shorthand(&mut model)?;
        let info = options.metadata(options.repo.as_ref().unwrap(), &mut |_| {})?;
        assert_eq!(
            Options::select_file(&info, options.quant.as_ref().unwrap())?,
            "Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
        );
        assert_eq!(
            Options::tokenizer_source(&info, options.repo.as_ref().unwrap())?,
            "Qwen/Qwen3.5-0.8B"
        );
        options.offline = true;
        assert_eq!(
            options.metadata(options.repo.as_ref().unwrap(), &mut |_| {})?,
            info
        );
        Ok(())
    }
}
