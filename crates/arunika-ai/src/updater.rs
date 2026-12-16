//! GitHub Releases update checker for Arunika Render.
//! Queries the public GitHub Releases API asynchronously and compares semver tags
//! cleanly without blocking startup or requiring authentication.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const GITHUB_RELEASES_API: &str =
    "https://api.github.com/repos/dhafinmuntaz/Arunika-Render/releases?per_page=10";
pub const GITHUB_RELEASES_WEB: &str =
    "https://github.com/dhafinmuntaz/Arunika-Render/releases";

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct SketchUpExtensionInfo {
    pub detected_years: Vec<u16>,
    pub installed_years: Vec<u16>,
    pub installed_ext_version: Option<String>,
    pub installed_app_version: Option<String>,
    pub installed_rbz_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub version: String,
    pub name: String,
    pub html_url: String,
    pub installer_url: Option<String>,
    pub extension_installer_url: Option<String>,
    pub extension_rbz_url: Option<String>,
    pub extension_rbz_sha256_url: Option<String>,
    pub extension_rbz_sha256: Option<String>,
    pub published_at: String,
    pub body: String,
    pub prerelease: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum UpdateStatus {
    #[default]
    Idle,
    Checking,
    UpToDate {
        current: String,
        latest: Option<ReleaseInfo>,
        extension_info: SketchUpExtensionInfo,
    },
    UpdateAvailable {
        current: String,
        latest: ReleaseInfo,
        app_update_available: bool,
        extension_update_available: bool,
        extension_info: SketchUpExtensionInfo,
    },
    Error(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedSemver {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Option<String>,
}

/// Parses a version or tag like `"v0.3.0-alpha"` or `"0.3.1"`.
pub fn parse_semver(raw: &str) -> Option<ParsedSemver> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    if trimmed.is_empty() {
        return None;
    }
    let no_build = trimmed.split('+').next().unwrap_or(trimmed);
    let (core, pre) = match no_build.split_once('-') {
        Some((c, p)) => (
            c,
            if p.trim().is_empty() {
                None
            } else {
                Some(p.trim().to_ascii_lowercase())
            },
        ),
        None => (no_build, None),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(ParsedSemver {
        major,
        minor,
        patch,
        pre,
    })
}

fn compare_prerelease(a: &str, b: &str) -> Ordering {
    let segs_a: Vec<&str> = a.split(['.', '-']).filter(|s| !s.is_empty()).collect();
    let segs_b: Vec<&str> = b.split(['.', '-']).filter(|s| !s.is_empty()).collect();
    for (sa, sb) in segs_a.iter().zip(segs_b.iter()) {
        let ord = match (sa.parse::<u64>(), sb.parse::<u64>()) {
            (Ok(na), Ok(nb)) => na.cmp(&nb),
            (Ok(_), Err(_)) => Ordering::Less,
            (Err(_), Ok(_)) => Ordering::Greater,
            (Err(_), Err(_)) => sa.cmp(sb),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    segs_a.len().cmp(&segs_b.len())
}

pub fn compare_semver(a: &ParsedSemver, b: &ParsedSemver) -> Ordering {
    (a.major, a.minor, a.patch)
        .cmp(&(b.major, b.minor, b.patch))
        .then_with(|| match (&a.pre, &b.pre) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (Some(pa), Some(pb)) => compare_prerelease(pa, pb),
        })
}

/// Returns true iff `candidate` represents a strictly higher semver than `current`.
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_semver(current), parse_semver(candidate)) {
        (Some(cur), Some(cand)) => compare_semver(&cand, &cur) == Ordering::Greater,
        _ => false,
    }
}

/// Parses GitHub `/releases` JSON array, skipping drafts and selecting the highest semver release.
pub fn parse_latest_release(json_body: &str) -> Result<Option<ReleaseInfo>, String> {
    let val: Value =
        serde_json::from_str(json_body).map_err(|e| format!("Invalid GitHub JSON: {e}"))?;
    let arr = match val.as_array() {
        Some(a) => a,
        None => {
            if let Some(msg) = val.get("message").and_then(|m| m.as_str()) {
                return Err(format!("GitHub API: {msg}"));
            }
            return Err("Unexpected GitHub releases payload.".to_string());
        }
    };

    let mut best: Option<(ParsedSemver, ReleaseInfo)> = None;
    for item in arr {
        if item.get("draft").and_then(|d| d.as_bool()).unwrap_or(false) {
            continue;
        }
        let tag_name = item
            .get("tag_name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let Some(ver) = parse_semver(&tag_name) else {
            continue;
        };
        let version = tag_name.trim_start_matches(['v', 'V']).to_string();
        let name = item
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&tag_name)
            .to_string();
        let html_url = item
            .get("html_url")
            .and_then(|v| v.as_str())
            .unwrap_or(GITHUB_RELEASES_WEB)
            .to_string();
        let published_at = item
            .get("published_at")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let body = item
            .get("body")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let prerelease = item
            .get("prerelease")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut primary_setup: Option<String> = None;
        let mut any_exe: Option<String> = None;
        let mut ext_installer: Option<String> = None;
        let mut ext_rbz: Option<String> = None;
        let mut ext_rbz_sha: Option<String> = None;
        if let Some(assets) = item.get("assets").and_then(|a| a.as_array()) {
            for asset in assets {
                let aname = asset
                    .get("name")
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                let dl = asset
                    .get("browser_download_url")
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                if dl.is_empty() {
                    continue;
                }
                let lower = aname.to_ascii_lowercase();
                if lower.ends_with(".rbz.sha256") {
                    ext_rbz_sha = Some(dl.to_string());
                } else if lower.ends_with(".rbz") {
                    ext_rbz = Some(dl.to_string());
                } else if cfg!(target_os = "linux") {
                    if lower.contains("linux")
                        && (lower.ends_with(".run")
                            || lower.ends_with(".tar.gz")
                            || lower.ends_with(".sh"))
                    {
                        primary_setup = Some(dl.to_string());
                    }
                } else if (lower.contains("livesync") || lower.contains("sketchup"))
                    && lower.ends_with(".exe")
                {
                    ext_installer = Some(dl.to_string());
                } else if (lower.starts_with("arunikarender-setup")
                    || (lower.starts_with("arunika-render-") && lower.ends_with("-setup.exe")))
                    && lower.ends_with(".exe")
                {
                    primary_setup = Some(dl.to_string());
                } else if lower.ends_with(".exe") && any_exe.is_none() {
                    any_exe = Some(dl.to_string());
                }
            }
        }

        let info = ReleaseInfo {
            tag_name,
            version,
            name,
            html_url: html_url.clone(),
            installer_url: primary_setup.or(any_exe).or(Some(html_url)),
            extension_installer_url: ext_installer,
            extension_rbz_url: ext_rbz,
            extension_rbz_sha256_url: ext_rbz_sha,
            extension_rbz_sha256: None,
            published_at,
            body,
            prerelease,
        };

        let take = match &best {
            None => true,
            Some((best_ver, _)) => compare_semver(&ver, best_ver) == Ordering::Greater,
        };
        if take {
            best = Some((ver, info));
        }
    }

    Ok(best.map(|(_, info)| info))
}

fn parse_sketchup_year_dir(name: &str) -> Option<u16> {
    let rest = name.strip_prefix("SketchUp ")?;
    let year: u16 = rest.trim().parse().ok()?;
    (2020..=2099).contains(&year).then_some(year)
}

fn parse_ruby_ext_version(rb_text: &str) -> Option<String> {
    for line in rb_text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') || !trimmed.contains("VERSION") {
            continue;
        }
        let Some((_, rhs)) = trimmed.split_once('=') else {
            continue;
        };
        if let Some(q) = ['\'', '"']
            .into_iter()
            .find_map(|quote| {
                let start = rhs.find(quote)?;
                let after = &rhs[start + 1..];
                let end = after.find(quote)?;
                Some(after[..end].trim().to_string())
            })
        {
            if !q.is_empty() {
                return Some(q);
            }
        }
    }
    None
}

fn parse_sha256_token(raw: &str) -> Option<String> {
    let tok = raw.split_whitespace().next()?.trim();
    if tok.len() == 64 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(tok.to_ascii_lowercase())
    } else {
        None
    }
}

pub fn detect_sketchup_extensions_in_roots(
    appdata_su: &Path,
    program_files_roots: &[PathBuf],
) -> SketchUpExtensionInfo {
    let mut detected: BTreeSet<u16> = BTreeSet::new();
    if let Ok(entries) = std::fs::read_dir(appdata_su) {
        for entry in entries.flatten() {
            if entry.file_type().map_or(false, |t| t.is_dir()) {
                if let Some(y) = parse_sketchup_year_dir(&entry.file_name().to_string_lossy()) {
                    detected.insert(y);
                }
            }
        }
    }
    for pf in program_files_roots {
        let su_pf = pf.join("SketchUp");
        if let Ok(entries) = std::fs::read_dir(su_pf) {
            for entry in entries.flatten() {
                if entry.file_type().map_or(false, |t| t.is_dir()) {
                    if let Some(y) = parse_sketchup_year_dir(&entry.file_name().to_string_lossy())
                    {
                        detected.insert(y);
                    }
                }
            }
        }
    }

    let mut installed_years = Vec::new();
    let mut ext_ver: Option<String> = None;
    let mut min_app_ver: Option<String> = None;
    let mut missing_app_ver = false;
    let mut common_sha: Option<String> = None;
    let mut sha_consistent = true;

    for &year in &detected {
        let plugins_dir = appdata_su
            .join(format!("SketchUp {year}"))
            .join("SketchUp")
            .join("Plugins");
        let loader_rb = plugins_dir.join("arunika_live_sync.rb");
        if !loader_rb.is_file() {
            continue;
        }
        installed_years.push(year);
        if ext_ver.is_none() {
            if let Ok(rb) = std::fs::read_to_string(&loader_rb) {
                ext_ver = parse_ruby_ext_version(&rb);
            }
        }
        let sub_dir = plugins_dir.join("arunika_live_sync");
        match std::fs::read_to_string(sub_dir.join("app_version.txt")) {
            Ok(txt) if !txt.trim().is_empty() => {
                let v = txt.trim().to_string();
                let replace = match &min_app_ver {
                    None => true,
                    Some(prev) => is_newer_version(&v, prev),
                };
                if replace {
                    min_app_ver = Some(v);
                }
            }
            _ => missing_app_ver = true,
        }
        match std::fs::read_to_string(sub_dir.join("rbz_sha256.txt"))
            .ok()
            .and_then(|t| parse_sha256_token(&t))
        {
            Some(sha) => match &common_sha {
                None => common_sha = Some(sha),
                Some(prev) if prev != &sha => sha_consistent = false,
                _ => {}
            },
            None => sha_consistent = false,
        }
    }

    SketchUpExtensionInfo {
        detected_years: detected.into_iter().collect(),
        installed_years,
        installed_ext_version: ext_ver,
        installed_app_version: if missing_app_ver { None } else { min_app_ver },
        installed_rbz_sha256: if sha_consistent { common_sha } else { None },
    }
}

pub fn detect_installed_sketchup_extensions() -> SketchUpExtensionInfo {
    let appdata_su = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("SketchUp");
    let mut pf_roots = Vec::new();
    for var in ["ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(v) = std::env::var_os(var) {
            let p = PathBuf::from(v);
            if !p.as_os_str().is_empty() && !pf_roots.contains(&p) {
                pf_roots.push(p);
            }
        }
    }
    detect_sketchup_extensions_in_roots(&appdata_su, &pf_roots)
}

pub fn evaluate_extension_update(rel: &ReleaseInfo, ext: &SketchUpExtensionInfo) -> bool {
    if ext.detected_years.is_empty() {
        return false;
    }
    if rel.extension_rbz_url.is_none() && rel.extension_installer_url.is_none() {
        return false;
    }
    if ext.installed_years.len() < ext.detected_years.len() {
        return true;
    }
    if ext
        .installed_app_version
        .as_deref()
        .map_or(true, |v| is_newer_version(v, &rel.version))
    {
        return true;
    }
    if let Some(remote_sha) = rel.extension_rbz_sha256.as_deref() {
        if ext.installed_rbz_sha256.as_deref() != Some(remote_sha) {
            return true;
        }
    }
    false
}

/// Checks GitHub Releases synchronously (safe to call from a worker thread).
pub fn check_for_updates(current_version: &str) -> UpdateStatus {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(8)))
        .http_status_as_error(false)
        .build()
        .into();

    let mut resp = match agent
        .get(GITHUB_RELEASES_API)
        .header("User-Agent", &format!("Arunika-Render/{current_version}"))
        .header("Accept", "application/vnd.github+json")
        .call()
    {
        Ok(r) => r,
        Err(e) => {
            return UpdateStatus::Error(format!(
                "Could not reach GitHub ({e}). Check your internet connection or try again."
            ));
        }
    };

    let status = resp.status().as_u16();
    let body = match resp.body_mut().read_to_string() {
        Ok(s) => s,
        Err(e) => return UpdateStatus::Error(format!("Failed reading GitHub response: {e}")),
    };
    if status >= 400 {
        return UpdateStatus::Error(format!(
            "GitHub returned HTTP {status}. You can check releases manually on GitHub."
        ));
    }

    let extension_info = detect_installed_sketchup_extensions();
    match parse_latest_release(&body) {
        Ok(Some(mut rel)) => {
            if let Some(sha_url) = rel.extension_rbz_sha256_url.as_deref() {
                if let Ok(mut sresp) = agent
                    .get(sha_url)
                    .header("User-Agent", &format!("Arunika-Render/{current_version}"))
                    .call()
                {
                    if sresp.status().as_u16() < 400 {
                        if let Ok(txt) = sresp.body_mut().read_to_string() {
                            rel.extension_rbz_sha256 = parse_sha256_token(&txt);
                        }
                    }
                }
            }
            let app_update_available = is_newer_version(current_version, &rel.version);
            let extension_update_available = evaluate_extension_update(&rel, &extension_info);
            if app_update_available || extension_update_available {
                UpdateStatus::UpdateAvailable {
                    current: current_version.to_string(),
                    latest: rel,
                    app_update_available,
                    extension_update_available,
                    extension_info,
                }
            } else {
                UpdateStatus::UpToDate {
                    current: current_version.to_string(),
                    latest: Some(rel),
                    extension_info,
                }
            }
        }
        Ok(None) => UpdateStatus::UpToDate {
            current: current_version.to_string(),
            latest: None,
            extension_info,
        },
        Err(e) => UpdateStatus::Error(e),
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("Failed creating {}: {e}", dst.display()))?;
    for entry in std::fs::read_dir(src)
        .map_err(|e| format!("Failed reading {}: {e}", src.display()))?
    {
        let entry = entry.map_err(|e| format!("Directory entry error: {e}"))?;
        let s_path = entry.path();
        let d_path = dst.join(entry.file_name());
        if entry.file_type().map_or(false, |t| t.is_dir()) {
            copy_dir_recursive(&s_path, &d_path)?;
        } else {
            std::fs::copy(&s_path, &d_path).map_err(|e| {
                format!(
                    "Failed copying {} -> {}: {e}",
                    s_path.display(),
                    d_path.display()
                )
            })?;
        }
    }
    Ok(())
}

/// Downloads and installs the SketchUp extension `.rbz` from a release into all detected SketchUp
/// versions (2020+), preserving `viewer_path.txt` and stamping `app_version.txt` + `rbz_sha256.txt`.
pub fn install_sketchup_extension_update(
    rel: &ReleaseInfo,
) -> Result<(String, SketchUpExtensionInfo), String> {
    #[cfg(not(windows))]
    {
        if let Some(url) = rel
            .extension_installer_url
            .as_deref()
            .or(rel.extension_rbz_url.as_deref())
            .or(Some(rel.html_url.as_str()))
        {
            open_release_url(url)?;
        }
        return Ok((
            "Opened release download in your browser.".to_string(),
            detect_installed_sketchup_extensions(),
        ));
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;

        let Some(rbz_url) = rel.extension_rbz_url.as_deref() else {
            if let Some(ext_exe) = rel.extension_installer_url.as_deref() {
                open_release_url(ext_exe)?;
                return Ok((
                    "Opened SketchUp extension installer download in your browser.".to_string(),
                    detect_installed_sketchup_extensions(),
                ));
            }
            return Err("This release does not include a SketchUp extension package.".to_string());
        };

        let info = detect_installed_sketchup_extensions();
        if info.detected_years.is_empty() {
            return Err(
                "No SketchUp 2020 or newer installation detected under %APPDATA% or Program Files."
                    .to_string(),
            );
        }

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(30)))
            .http_status_as_error(false)
            .build()
            .into();
        let mut resp = agent
            .get(rbz_url)
            .header("User-Agent", "Arunika-Render-Updater")
            .call()
            .map_err(|e| format!("Failed downloading extension package: {e}"))?;
        let status = resp.status().as_u16();
        if status >= 400 {
            return Err(format!("Extension download returned HTTP {status}."));
        }
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_vec()
            .map_err(|e| format!("Failed reading extension download: {e}"))?;
        if bytes.is_empty() {
            return Err("Downloaded extension package is empty.".to_string());
        }

        let digest = Sha256::digest(&bytes);
        let computed_sha: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        if let Some(expected_sha) = rel.extension_rbz_sha256.as_deref() {
            if !computed_sha.eq_ignore_ascii_case(expected_sha) {
                return Err(format!(
                    "Extension SHA-256 mismatch (expected {expected_sha}, got {computed_sha})."
                ));
            }
        }

        let pid = std::process::id();
        let temp_root = std::env::temp_dir();
        let tmp_rbz = temp_root.join(format!("arunika_ext_update_{pid}.rbz"));
        let stage_dir = temp_root.join(format!("arunika_ext_stage_{pid}"));
        let _ = std::fs::remove_file(&tmp_rbz);
        let _ = std::fs::remove_dir_all(&stage_dir);

        let res: Result<(String, SketchUpExtensionInfo), String> = (|| {
            std::fs::write(&tmp_rbz, &bytes)
                .map_err(|e| format!("Failed writing temp RBZ: {e}"))?;
            let ps_script = format!(
                "Add-Type -AssemblyName System.IO.Compression.FileSystem; [System.IO.Compression.ZipFile]::ExtractToDirectory('{}', '{}')",
                tmp_rbz.display().to_string().replace('\'', "''"),
                stage_dir.display().to_string().replace('\'', "''"),
            );
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let out = std::process::Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", &ps_script])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                .map_err(|e| format!("Failed extracting RBZ via PowerShell: {e}"))?;
            if !out.status.success() {
                let err_txt = String::from_utf8_lossy(&out.stderr);
                return Err(format!("RBZ extraction failed: {}", err_txt.trim()));
            }

            let staged_rb = stage_dir.join("arunika_live_sync.rb");
            let staged_sub = stage_dir.join("arunika_live_sync");
            if !staged_rb.is_file() || !staged_sub.is_dir() {
                return Err("Downloaded RBZ does not contain arunika_live_sync plugin files."
                    .to_string());
            }

            let appdata_su = std::env::var_os("APPDATA")
                .map(PathBuf::from)
                .ok_or_else(|| "APPDATA environment variable is missing.".to_string())?
                .join("SketchUp");
            let fallback_viewer = std::env::current_exe()
                .ok()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();

            for &year in &info.detected_years {
                let plugins_dir = appdata_su
                    .join(format!("SketchUp {year}"))
                    .join("SketchUp")
                    .join("Plugins");
                std::fs::create_dir_all(&plugins_dir)
                    .map_err(|e| format!("Failed creating {}: {e}", plugins_dir.display()))?;

                let dest_rb = plugins_dir.join("arunika_live_sync.rb");
                let dest_sub = plugins_dir.join("arunika_live_sync");
                let prev_viewer_hint =
                    std::fs::read_to_string(dest_sub.join("viewer_path.txt"))
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());

                if dest_sub.exists() {
                    let _ = std::fs::remove_dir_all(&dest_sub);
                }
                std::fs::copy(&staged_rb, &dest_rb)
                    .map_err(|e| format!("Failed installing {}: {e}", dest_rb.display()))?;
                copy_dir_recursive(&staged_sub, &dest_sub)?;

                let viewer_hint = prev_viewer_hint.as_deref().unwrap_or(&fallback_viewer);
                if !viewer_hint.is_empty() {
                    let _ = std::fs::write(dest_sub.join("viewer_path.txt"), viewer_hint);
                }
                let _ = std::fs::write(dest_sub.join("app_version.txt"), &rel.version);
                let _ = std::fs::write(dest_sub.join("rbz_sha256.txt"), &computed_sha);
            }

            let years_label = info
                .detected_years
                .iter()
                .map(|y| y.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let updated_info = detect_installed_sketchup_extensions();
            Ok((
                format!(
                    "Updated Arunika Live Sync ({}) for SketchUp {years_label}. Restart SketchUp to reload.",
                    rel.tag_name
                ),
                updated_info,
            ))
        })();

        let _ = std::fs::remove_file(&tmp_rbz);
        let _ = std::fs::remove_dir_all(&stage_dir);
        res
    }
}

pub fn open_release_url(url: &str) -> Result<(), String> {
    webbrowser::open(url).map_err(|e| format!("Failed to open browser: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_parsing_and_comparison_handles_prereleases() {
        assert!(!is_newer_version("0.3.0-alpha", "0.3.0-alpha"));
        assert!(is_newer_version("0.3.0-alpha", "0.3.0-beta"));
        assert!(is_newer_version("0.3.0-alpha", "0.3.0-alpha.2"));
        assert!(is_newer_version("0.3.0-alpha", "0.3.0"));
        assert!(is_newer_version("0.3.0-alpha", "v0.3.1-alpha"));
        assert!(is_newer_version("0.3.0", "0.4.0-alpha"));
        assert!(!is_newer_version("0.4.0", "0.3.9"));
        assert_eq!(parse_semver("not-a-version"), None);
    }

    #[test]
    fn parse_latest_release_skips_drafts_and_picks_setup_installer() {
        let json = r#"[
          {
            "tag_name": "v9.9.9",
            "name": "Draft",
            "draft": true,
            "prerelease": false,
            "html_url": "https://example.com/draft",
            "assets": []
          },
          {
            "tag_name": "v0.3.0-alpha",
            "name": "Arunika 0.3.0 Alpha",
            "draft": false,
            "prerelease": true,
            "published_at": "2026-12-07T00:00:00Z",
            "html_url": "https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/v0.3.0-alpha",
            "body": "Initial release",
            "assets": []
          },
          {
            "tag_name": "v0.3.1",
            "name": "Arunika 0.3.1",
            "draft": false,
            "prerelease": false,
            "published_at": "2026-12-15T10:00:00Z",
            "html_url": "https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/v0.3.1",
            "body": "- Orbit fix\n- Cleaner quality tiers",
            "assets": [
              {
                "name": "ArunikaLiveSync.rbz",
                "browser_download_url": "https://example.com/ArunikaLiveSync.rbz"
              },
              {
                "name": "ArunikaLiveSync.rbz.sha256",
                "browser_download_url": "https://example.com/ArunikaLiveSync.rbz.sha256"
              },
              {
                "name": "ArunikaLiveSync-SketchUp-Setup-0.3.1.exe",
                "browser_download_url": "https://example.com/ArunikaLiveSync-SketchUp-Setup-0.3.1.exe"
              },
              {
                "name": "Arunika-Render-0.3.1-Setup.exe",
                "browser_download_url": "https://example.com/Arunika-Render-0.3.1-Setup.exe"
              }
            ]
          }
        ]"#;

        let best = parse_latest_release(json).unwrap().unwrap();
        assert_eq!(best.version, "0.3.1");
        #[cfg(not(target_os = "linux"))]
        {
            assert_eq!(
                best.installer_url.as_deref(),
                Some("https://example.com/Arunika-Render-0.3.1-Setup.exe")
            );
            assert_eq!(
                best.extension_installer_url.as_deref(),
                Some("https://example.com/ArunikaLiveSync-SketchUp-Setup-0.3.1.exe")
            );
        }
        #[cfg(target_os = "linux")]
        {
            assert_eq!(
                best.installer_url.as_deref(),
                Some("https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/v0.3.1")
            );
            assert_eq!(best.extension_installer_url.as_deref(), None);
        }
        assert_eq!(
            best.extension_rbz_url.as_deref(),
            Some("https://example.com/ArunikaLiveSync.rbz")
        );
        assert_eq!(
            best.extension_rbz_sha256_url.as_deref(),
            Some("https://example.com/ArunikaLiveSync.rbz.sha256")
        );
        assert!(is_newer_version("0.3.0-alpha", &best.version));
    }

    #[test]
    fn evaluate_extension_update_checks_missing_years_version_and_sha() {
        let rel = ReleaseInfo {
            tag_name: "v0.3.0-alpha".to_string(),
            version: "0.3.0-alpha".to_string(),
            name: "0.3.0-alpha".to_string(),
            html_url: "https://example.com".to_string(),
            installer_url: None,
            extension_installer_url: Some("https://example.com/ext.exe".to_string()),
            extension_rbz_url: Some("https://example.com/ext.rbz".to_string()),
            extension_rbz_sha256_url: None,
            extension_rbz_sha256: Some("a".repeat(64)),
            published_at: String::new(),
            body: String::new(),
            prerelease: true,
        };

        let none_detected = SketchUpExtensionInfo::default();
        assert!(!evaluate_extension_update(&rel, &none_detected));

        let missing_year = SketchUpExtensionInfo {
            detected_years: vec![2022, 2024],
            installed_years: vec![2024],
            installed_ext_version: Some("1.1.0".to_string()),
            installed_app_version: Some("0.3.0-alpha".to_string()),
            installed_rbz_sha256: Some("a".repeat(64)),
        };
        assert!(evaluate_extension_update(&rel, &missing_year));

        let old_ver = SketchUpExtensionInfo {
            detected_years: vec![2024],
            installed_years: vec![2024],
            installed_ext_version: Some("1.1.0".to_string()),
            installed_app_version: Some("0.2.9".to_string()),
            installed_rbz_sha256: Some("a".repeat(64)),
        };
        assert!(evaluate_extension_update(&rel, &old_ver));

        let sha_mismatch = SketchUpExtensionInfo {
            detected_years: vec![2024],
            installed_years: vec![2024],
            installed_ext_version: Some("1.1.0".to_string()),
            installed_app_version: Some("0.3.0-alpha".to_string()),
            installed_rbz_sha256: Some("b".repeat(64)),
        };
        assert!(evaluate_extension_update(&rel, &sha_mismatch));

        let up_to_date = SketchUpExtensionInfo {
            detected_years: vec![2024],
            installed_years: vec![2024],
            installed_ext_version: Some("1.1.0".to_string()),
            installed_app_version: Some("0.3.0-alpha".to_string()),
            installed_rbz_sha256: Some("a".repeat(64)),
        };
        assert!(!evaluate_extension_update(&rel, &up_to_date));
    }

    #[test]
    fn parse_latest_release_selects_os_appropriate_installer() {
        let json = r#"[
          {
            "tag_name": "v0.4.0-alpha",
            "name": "v0.4.0-alpha",
            "html_url": "https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/v0.4.0-alpha",
            "draft": false,
            "prerelease": true,
            "published_at": "2026-12-16T00:00:00Z",
            "body": "Notes",
            "assets": [
              {
                "name": "ArunikaRender-Setup-0.4.0-alpha.exe",
                "browser_download_url": "https://example.com/ArunikaRender-Setup-0.4.0-alpha.exe"
              },
              {
                "name": "ArunikaRender-Linux-x86_64-0.4.0-alpha.run",
                "browser_download_url": "https://example.com/ArunikaRender-Linux-x86_64-0.4.0-alpha.run"
              },
              {
                "name": "ArunikaLiveSync.rbz",
                "browser_download_url": "https://example.com/ArunikaLiveSync.rbz"
              }
            ]
          }
        ]"#;
        let rel = parse_latest_release(json).unwrap().unwrap();
        assert_eq!(
            rel.extension_rbz_url.as_deref(),
            Some("https://example.com/ArunikaLiveSync.rbz")
        );
        #[cfg(target_os = "linux")]
        assert_eq!(
            rel.installer_url.as_deref(),
            Some("https://example.com/ArunikaRender-Linux-x86_64-0.4.0-alpha.run")
        );
        #[cfg(not(target_os = "linux"))]
        assert_eq!(
            rel.installer_url.as_deref(),
            Some("https://example.com/ArunikaRender-Setup-0.4.0-alpha.exe")
        );
    }
}
