//! Path 4: Periodic `.anka` auto-save without overwriting the main project file.

use crate::arunika_ui::{notify, ModelMaterials, UiState};
use crate::{ModelPath, OrbitState, SunSettings};
use bevy::prelude::*;
use std::path::{Path, PathBuf};

#[derive(Resource, Default)]
pub(crate) struct AutoSaveTimer {
    pub last_save_secs: f32,
}

pub(crate) fn autosave_target_path(model_path: &Path) -> PathBuf {
    if !model_path.as_os_str().is_empty() {
        let stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("project");
        return model_path.with_file_name(format!("{stem}.autosave.anka"));
    }
    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_DATA_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".local").join("share"))
        })
        .unwrap_or_else(std::env::temp_dir)
        .join("Arunika");
    base.join("autosave.anka")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_autosave(
    time: Res<Time>,
    mut timer: ResMut<AutoSaveTimer>,
    mut ui_state: ResMut<UiState>,
    sun: Res<SunSettings>,
    orbit: Res<OrbitState>,
    model_mats: Res<ModelMaterials>,
    model_path: Res<ModelPath>,
) {
    let mins = ui_state.autosave_interval_mins;
    if mins == 0 || ui_state.loading || ui_state.render_inflight {
        return;
    }
    let now = time.elapsed_secs();
    let interval_secs = (mins as f32) * 60.0;
    if now - timer.last_save_secs < interval_secs {
        return;
    }
    timer.last_save_secs = now;

    if model_path.0.as_os_str().is_empty()
        && ui_state.added_lights.is_empty()
        && ui_state.custom_scenes.is_empty()
    {
        return;
    }

    let proj = crate::project::collect(
        model_path.0.as_path(),
        &sun,
        &ui_state,
        &orbit,
        &model_mats.0,
    );
    let target = autosave_target_path(&model_path.0);
    if let Some(parent) = target.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if crate::project::save_to(&target, &proj).is_ok() {
        let fname = target
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| target.display().to_string());
        notify(&mut ui_state, format!("Auto-saved: {fname}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autosave_target_path_uses_sidecar_next_to_model() {
        let p = autosave_target_path(Path::new("C:\\Models\\villa.skp"));
        assert_eq!(p.file_name().unwrap().to_str().unwrap(), "villa.autosave.anka");
        let empty = autosave_target_path(Path::new(""));
        assert_eq!(empty.file_name().unwrap().to_str().unwrap(), "autosave.anka");
    }
}
