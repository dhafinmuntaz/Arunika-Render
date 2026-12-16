//! IES Photometric Light Profiles (IESNA LM-63 parser + architectural presets).
//!
//! Produces a normalized 91-bin angular intensity LUT covering 0°..=180°
//! (2° spacing, measured from light aim direction) for `Studio (Path Trace)`
//! and derives equivalent Bevy cone angles for the Realtime Viewport.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

pub const IES_LUT_LEN: usize = 91;

pub const IES_PRESETS: &[(&str, &str)] = &[
    ("preset:downlight_45", "Downlight 45°"),
    ("preset:wall_washer", "Wall Washer"),
    ("preset:narrow_spot_20", "Narrow Spot 20°"),
    ("preset:wide_flood_80", "Wide Flood 80°"),
    ("preset:double_cone", "Up/Down Sconce"),
];

#[derive(Clone, Debug)]
pub struct IesProfile {
    #[allow(dead_code)]
    pub name: String,
    pub lut: [f32; IES_LUT_LEN],
    pub suggested_inner_deg: f32,
    pub suggested_outer_deg: f32,
}

static IES_CACHE: OnceLock<Mutex<HashMap<String, Option<IesProfile>>>> = OnceLock::new();

#[inline]
#[allow(dead_code)]
pub fn sample_ies_lut(lut: &[f32; IES_LUT_LEN], theta_deg: f32) -> f32 {
    let f = (theta_deg.clamp(0.0, 180.0) * 0.5).clamp(0.0, 90.0);
    let i0 = (f.floor() as usize).min(90);
    let i1 = (i0 + 1).min(90);
    let t = f - i0 as f32;
    (lut[i0] * (1.0 - t) + lut[i1] * t).clamp(0.0, 4.0)
}

pub fn preset_display_name(spec: &str) -> String {
    for &(id, label) in IES_PRESETS {
        if id == spec {
            return label.to_string();
        }
    }
    Path::new(spec)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| spec.to_string())
}

fn suggest_cones_from_lut(lut: &[f32; IES_LUT_LEN]) -> (f32, f32) {
    let mut inner = 8.0f32;
    let mut outer = 28.0f32;
    for i in 0..=45 {
        let deg = i as f32 * 2.0;
        let v = lut[i];
        if v >= 0.72 {
            inner = deg;
        }
        if v >= 0.08 {
            outer = deg;
        }
    }
    let outer = outer.clamp(8.0, 88.0);
    let inner = inner.clamp(0.0, (outer - 2.0).max(0.0));
    (inner, outer)
}

fn build_preset(id: &str) -> Option<IesProfile> {
    let mut lut = [0.0f32; IES_LUT_LEN];
    let name = match id {
        "preset:downlight_45" => {
            for (i, slot) in lut.iter_mut().enumerate() {
                let deg = i as f32 * 2.0;
                *slot = if deg <= 48.0 {
                    let s = ((deg / 45.0).min(1.0) * std::f32::consts::FRAC_PI_2).cos();
                    let scallop = 1.0 + 0.12 * (deg * 0.14).sin();
                    (s * s * scallop).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
            "Downlight 45°"
        }
        "preset:wall_washer" => {
            for (i, slot) in lut.iter_mut().enumerate() {
                let deg = i as f32 * 2.0;
                *slot = if deg <= 76.0 {
                    let lobe = (-((deg - 28.0) / 22.0).powi(2)).exp();
                    let core = (-((deg) / 34.0).powi(2)).exp() * 0.55;
                    (lobe + core).min(1.0)
                } else {
                    0.0
                };
            }
            "Wall Washer"
        }
        "preset:narrow_spot_20" => {
            for (i, slot) in lut.iter_mut().enumerate() {
                let deg = i as f32 * 2.0;
                *slot = (-((deg / 11.5).powi(2)) * 2.2).exp();
            }
            "Narrow Spot 20°"
        }
        "preset:wide_flood_80" => {
            for (i, slot) in lut.iter_mut().enumerate() {
                let deg = i as f32 * 2.0;
                *slot = if deg <= 84.0 {
                    let t = (deg / 84.0).clamp(0.0, 1.0);
                    (1.0 - t * t).powf(1.3)
                } else {
                    0.0
                };
            }
            "Wide Flood 80°"
        }
        "preset:double_cone" => {
            for (i, slot) in lut.iter_mut().enumerate() {
                let deg = i as f32 * 2.0;
                let down = (-((deg / 24.0).powi(2)) * 1.8).exp();
                let up = (-(((180.0 - deg) / 26.0).powi(2)) * 1.8).exp() * 0.85;
                *slot = down.max(up);
            }
            "Up/Down Sconce"
        }
        _ => return None,
    };
    let peak = lut.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    for v in &mut lut {
        *v /= peak;
    }
    let (inner, outer) = suggest_cones_from_lut(&lut);
    Some(IesProfile {
        name: name.to_string(),
        lut,
        suggested_inner_deg: inner,
        suggested_outer_deg: outer,
    })
}

/// Parse an IESNA LM-63 `.ies` photometric data text string into a normalized 0..180 deg LUT.
pub fn parse_ies_text(text: &str, name: &str) -> Result<IesProfile, String> {
    let lines: Vec<&str> = text.lines().collect();
    let tilt_idx = lines
        .iter()
        .position(|l| l.trim_start().to_ascii_uppercase().starts_with("TILT="))
        .ok_or_else(|| "Missing TILT= header in IES file".to_string())?;
    let tilt_val = lines[tilt_idx].trim()[5..].trim().to_ascii_uppercase();
    let mut data_start = tilt_idx + 1;
    if tilt_val.starts_with("INCLUDE") {
        // 4 lines follow TILT=INCLUDE: lamp-to-luminaire geom, n_angles, angles..., multipliers...
        data_start = (tilt_idx + 5).min(lines.len());
    }

    let mut nums = Vec::<f32>::new();
    for line in &lines[data_start..] {
        for tok in line.split(|c: char| c.is_whitespace() || c == ',') {
            if !tok.is_empty() {
                if let Ok(v) = tok.parse::<f32>() {
                    if v.is_finite() {
                        nums.push(v);
                    }
                }
            }
        }
    }
    if nums.len() < 15 {
        return Err("IES file truncated before photometric data".to_string());
    }

    let n_vert = (nums[3].round() as usize).clamp(1, 2048);
    let n_horiz = (nums[4].round() as usize).clamp(1, 2048);
    let candela_start = 13usize;
    let needed = candela_start + n_vert + n_horiz + n_vert * n_horiz;
    if nums.len() < needed {
        return Err(format!(
            "IES data incomplete: expected {needed} numbers, got {}",
            nums.len()
        ));
    }

    let v_angles = &nums[candela_start..candela_start + n_vert];
    let c_offset = candela_start + n_vert + n_horiz;
    let mut vert_avg = vec![0.0f32; n_vert];
    for hi in 0..n_horiz {
        let base = c_offset + hi * n_vert;
        for vi in 0..n_vert {
            vert_avg[vi] += nums[base + vi].max(0.0);
        }
    }
    for v in &mut vert_avg {
        *v /= n_horiz as f32;
    }

    let mut pairs: Vec<(f32, f32)> = v_angles
        .iter()
        .copied()
        .zip(vert_avg.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let peak = pairs.iter().map(|p| p.1).fold(0.0f32, f32::max).max(1e-6);
    for p in &mut pairs {
        p.1 = (p.1 / peak).clamp(0.0, 1.0);
    }

    let mut lut = [0.0f32; IES_LUT_LEN];
    for (i, slot) in lut.iter_mut().enumerate() {
        let deg = i as f32 * 2.0;
        if deg < pairs[0].0 {
            *slot = pairs[0].1;
        } else if deg > pairs[pairs.len() - 1].0 {
            *slot = 0.0;
        } else {
            let mut val = 0.0f32;
            for w in pairs.windows(2) {
                let (a0, v0) = w[0];
                let (a1, v1) = w[1];
                if deg >= a0 && deg <= a1 {
                    let span = (a1 - a0).abs();
                    let t = if span > 1e-4 { (deg - a0) / span } else { 0.0 };
                    val = v0 + (v1 - v0) * t;
                    break;
                }
            }
            *slot = val;
        }
    }

    let (inner, outer) = suggest_cones_from_lut(&lut);
    Ok(IesProfile {
        name: name.to_string(),
        lut,
        suggested_inner_deg: inner,
        suggested_outer_deg: outer,
    })
}

/// Resolve an IES preset ID (`"preset:*"`) or on-disk `.ies` file path with in-memory caching.
pub fn resolve_ies_profile(spec: &str) -> Option<IesProfile> {
    if spec.is_empty() {
        return None;
    }
    let cache = IES_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(spec) {
            return hit.clone();
        }
    }
    let built = if spec.starts_with("preset:") {
        build_preset(spec)
    } else {
        std::fs::read_to_string(spec).ok().and_then(|txt| {
            let name = preset_display_name(spec);
            parse_ies_text(&txt, &name).ok()
        })
    };
    if let Ok(mut guard) = cache.lock() {
        guard.insert(spec.to_string(), built.clone());
    }
    built
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ies_lm63_parser_parses_sample_file_and_presets_valid() {
        for &(id, _) in IES_PRESETS {
            let p = resolve_ies_profile(id).expect("preset resolves");
            let peak = p.lut.iter().copied().fold(0.0f32, f32::max);
            assert!((peak - 1.0).abs() < 1e-4, "{id} peak={peak}");
            assert!(p.lut.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(p.suggested_outer_deg > p.suggested_inner_deg);
        }

        let sample = "\
IESNA:LM-63-2002
[TEST] Architectural Downlight
TILT=NONE
1 1200 1.0 5 1 1 2 0.1 0.1 0.05
1.0 1.0 18.0
0 15 30 45 60
0
1000 800 400 80 0
";
        let prof = parse_ies_text(sample, "Sample").expect("parses LM-63");
        assert!((sample_ies_lut(&prof.lut, 0.0) - 1.0).abs() < 1e-4);
        assert!((sample_ies_lut(&prof.lut, 30.0) - 0.4).abs() < 0.02);
        assert!(sample_ies_lut(&prof.lut, 70.0) < 1e-4);
    }
}
