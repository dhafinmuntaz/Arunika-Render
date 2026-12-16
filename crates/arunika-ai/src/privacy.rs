//! Outbound privacy masking & strict source-code leak guard.

use std::collections::HashMap;

/// Maps real user material/light names to anonymized tokens (`M01`, `L01`, ...)
/// when path/name masking is enabled, and strips OS paths from outbound metadata.
#[derive(Clone, Debug, Default)]
pub struct PrivacySanitizer {
    pub mask_names: bool,
    mat_real_to_ai: HashMap<String, String>,
    mat_ai_to_real: HashMap<String, String>,
    light_real_to_ai: HashMap<String, String>,
    light_ai_to_real: HashMap<String, String>,
    next_mat_idx: usize,
    next_light_idx: usize,
}

impl PrivacySanitizer {
    pub fn new(mask_names: bool) -> Self {
        Self {
            mask_names,
            ..Default::default()
        }
    }

    pub fn register_material(&mut self, real_name: &str) -> String {
        if !self.mask_names {
            return real_name.to_string();
        }
        if let Some(existing) = self.mat_real_to_ai.get(real_name) {
            return existing.clone();
        }
        self.next_mat_idx += 1;
        let alias = format!("M{:02}", self.next_mat_idx);
        self.mat_real_to_ai
            .insert(real_name.to_string(), alias.clone());
        self.mat_ai_to_real
            .insert(alias.clone(), real_name.to_string());
        alias
    }

    pub fn register_light(&mut self, real_name: &str) -> String {
        if !self.mask_names {
            return real_name.to_string();
        }
        if let Some(existing) = self.light_real_to_ai.get(real_name) {
            return existing.clone();
        }
        self.next_light_idx += 1;
        let alias = format!("L{:02}", self.next_light_idx);
        self.light_real_to_ai
            .insert(real_name.to_string(), alias.clone());
        self.light_ai_to_real
            .insert(alias.clone(), real_name.to_string());
        alias
    }

    pub fn resolve_material_name(&self, ai_name: &str) -> String {
        self.mat_ai_to_real
            .get(ai_name)
            .cloned()
            .unwrap_or_else(|| ai_name.to_string())
    }

    pub fn resolve_light_name(&self, ai_name: &str) -> String {
        self.light_ai_to_real
            .get(ai_name)
            .cloned()
            .unwrap_or_else(|| ai_name.to_string())
    }

    /// Always return only a safe basename or redacted token for texture/model paths.
    pub fn sanitize_file_ref(&self, path: Option<&str>) -> Option<String> {
        let p = path?.trim();
        if p.is_empty() {
            return None;
        }
        let file_name = p
            .rsplit(['/', '\\'])
            .find(|seg| !seg.is_empty())
            .unwrap_or("asset");
        if self.mask_names {
            let ext = file_name
                .rsplit_once('.')
                .map(|(_, e)| e)
                .filter(|e| !e.is_empty())
                .unwrap_or("tex");
            Some(format!("masked_asset.{ext}"))
        } else {
            Some(file_name.to_string())
        }
    }
}

/// Guard ensuring zero Arunika Rust source code or crate internals ever appear in an outbound JSON payload.
pub fn assert_no_source_leak(payload: &str) -> Result<(), String> {
    const FORBIDDEN_MARKERS: &[&str] = &[
        "crates/arunika-",
        "crates\\arunika-",
        "src/main.rs",
        "src\\main.rs",
        "StandardMaterial {",
        "arunika_pathtracer::",
    ];
    for marker in FORBIDDEN_MARKERS {
        if payload.contains(marker) {
            return Err(format!(
                "Outbound AI payload blocked by privacy guard (matched '{marker}')"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizer_masks_and_unmasks_roundtrip() {
        let mut s = PrivacySanitizer::new(true);
        let a1 = s.register_material("ClientFacadeBrick");
        let a2 = s.register_material("LobbyMarble");
        assert_eq!(a1, "M01");
        assert_eq!(a2, "M02");
        assert_eq!(s.resolve_material_name("M01"), "ClientFacadeBrick");
        assert_eq!(s.resolve_material_name("M02"), "LobbyMarble");
        assert_eq!(
            s.sanitize_file_ref(Some("C:\\Users\\Secret\\client_logo.png")).as_deref(),
            Some("masked_asset.png")
        );

        let mut plain = PrivacySanitizer::new(false);
        assert_eq!(plain.register_material("OakWood"), "OakWood");
        assert_eq!(
            plain.sanitize_file_ref(Some("C:\\Projects\\House\\wood.jpg")).as_deref(),
            Some("wood.jpg")
        );
    }

    #[test]
    fn source_leak_guard_catches_code_markers() {
        assert!(assert_no_source_leak(r#"{"material":"M01","roughness":0.45}"#).is_ok());
        assert!(assert_no_source_leak("crates/arunika-viewer/src/main.rs").is_err());
        assert!(assert_no_source_leak("StandardMaterial { base_color: ... }").is_err());
    }
}
