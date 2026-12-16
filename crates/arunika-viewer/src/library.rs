//! Local material library: materials already tweaked in the Inspector
//! are saved as `.json` files (one file per material) in a
//! folder on disk, so they can be reused in other projects.
//!
//! File format = the same `MaterialOverride` saved in
//! `.anka` (JSON), so library files can be opened/edited manually.
//! File name = the sanitized material name; if it already exists,
//! `(2)`, `(3)`, … are appended — the file that wins is the one
//! written last.

use std::path::{Path, PathBuf};

use crate::arunika_ui::UiState;
use crate::project::MaterialOverride;

/// One library entry: material name + its file.
#[derive(Debug, Clone)]
pub struct LibraryEntry {
    pub name: String,
    pub path: PathBuf,
}

/// The library folder in effect: the user's choice (saved in `.anka`) if
/// present; otherwise `arunika-library` next to the currently open project
/// file; if there is no project, next to the executable.
pub fn library_dir(s: &UiState) -> PathBuf {
    if let Some(dir) = &s.library_folder {
        return dir.clone();
    }
    if let Some(proj) = &s.project_path {
        if let Some(parent) = proj.parent() {
            return parent.join("arunika-library");
        }
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("arunika-render").join("library");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("arunika-render")
                    .join("library");
            }
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("arunika-library")
}

/// Safe file name: only letters/digits/`_`/`-`, the rest become `_`.
fn safe_file_name(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let clean = clean.trim_matches('_');
    if clean.is_empty() {
        "material".to_string()
    } else {
        clean.to_string()
    }
}

/// Save one material to the library (create the folder if it does not exist yet).
/// Returns the path of the file written.
pub fn save_material(dir: &Path, ov: &MaterialOverride) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("could not create library folder: {e}"))?;
    let base = safe_file_name(&ov.name);
    let mut path = dir.join(format!("{base}.json"));
    let mut k = 2;
    while path.exists() {
        // If the existing file has the SAME contents (the same material
        // saved again), just overwrite it — no need for (2), (3), …
        if let Ok(existing) = load_material(&path) {
            if existing.name == ov.name {
                break;
            }
        }
        path = dir.join(format!("{base} ({k}).json"));
        k += 1;
    }
    let json = serde_json::to_string_pretty(ov).map_err(|e| format!("failed to write JSON: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    Ok(path)
}

/// Read one library file.
pub fn load_material(path: &Path) -> Result<MaterialOverride, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("could not read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{} is not a valid material: {e}", path.display()))
}

/// Library contents (only valid `.json` files; broken files are
/// silently skipped so one bad file does not ruin the list).
/// Sorted by name.
pub fn list_materials(dir: &Path) -> Vec<LibraryEntry> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<LibraryEntry> = rd
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .map(|x| x.eq_ignore_ascii_case("json"))
                .unwrap_or(false)
        })
        .filter_map(|e| {
            let path = e.path();
            let ov = load_material(&path).ok()?;
            Some(LibraryEntry { name: ov.name, path })
        })
        .collect();
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

/// Reload the library list into `UiState` (called after saving
/// / changing folder / opening the Local tab).
pub fn refresh_library(s: &mut UiState) {
    let dir = library_dir(s);
    s.library_entries = list_materials(&dir);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ov(name: &str, rough: f32) -> MaterialOverride {
        MaterialOverride {
            name: name.to_string(),
            roughness: rough,
            ..Default::default()
        }
    }

    #[test]
    fn save_list_load_round_trip() {
        let dir = std::env::temp_dir().join(format!("arunika-lib-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let p1 = save_material(&dir, &ov("Teak Wood", 0.7)).unwrap();
        let p2 = save_material(&dir, &ov("White Marble", 0.2)).unwrap();
        assert_ne!(p1, p2);
        let list = list_materials(&dir);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].name, "Teak Wood");
        assert_eq!(list[1].name, "White Marble");
        let back = load_material(&list[0].path).unwrap();
        assert_eq!(back.name, "Teak Wood");
        assert!((back.roughness - 0.7).abs() < 1e-6);
        // Saving the same name again overwrites the same file
        // (instead of creating "Teak Wood (2).json").
        let p3 = save_material(&dir, &ov("Teak Wood", 0.8)).unwrap();
        assert_eq!(p3, p1);
        assert_eq!(list_materials(&dir).len(), 2);
        let back = load_material(&p1).unwrap();
        assert!((back.roughness - 0.8).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_duplicate_name_gets_suffix() {
        let dir = std::env::temp_dir().join(format!("arunika-lib-test2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        save_material(&dir, &ov("Wood", 0.7)).unwrap();
        // Same file name but different contents (a different material name
        // inside the file is impossible — the file name comes from the name;
        // the case where "Wood.json" already exists with another name
        // inside it cannot happen; so save a material with the
        // same name but different characters that sanitize to the same).
        let p = save_material(&dir, &ov("Wood!", 0.3)).unwrap();
        assert!(
            p.file_name().unwrap().to_string_lossy().contains("(2)"),
            "path={}",
            p.display()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_skips_broken_json() {
        let dir = std::env::temp_dir().join(format!("arunika-lib-test3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("rusak.json"), "bukan json {").unwrap();
        save_material(&dir, &ov("Bagus", 0.5)).unwrap();
        let list = list_materials(&dir);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "Bagus");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn library_dir_respects_override_project_and_default_fallback() {
        let mut s = UiState::default();
        s.library_folder = Some(PathBuf::from("/tmp/custom-arunika-lib"));
        s.project_path = Some(PathBuf::from("/tmp/proj/house.anka"));
        assert_eq!(library_dir(&s), PathBuf::from("/tmp/custom-arunika-lib"));

        s.library_folder = None;
        assert_eq!(library_dir(&s), PathBuf::from("/tmp/proj/arunika-library"));

        s.project_path = None;
        let fallback = library_dir(&s);
        assert!(!fallback.as_os_str().is_empty());
    }
}
