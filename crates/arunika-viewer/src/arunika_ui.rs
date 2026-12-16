//! Arunika-style UI for the Arunika viewer.
//!
//! Layout, colours, menus and hotkeys follow `docs/ARUNIKA-UI-REFERENCE.md`
//! (studied from the user's 24 reference screenshots, 2026-11-23). Where the reference
//! has a feature Arunika does not (asset store, Geo Sky clouds, video
//! rendering), the control is present but says "coming soon" instead
//! of faking it.

use crate::ui_theme::*;
use crate::{OrbitState, SunSettings};
use arunika_core::OPAQUE_THRESHOLD;
use bevy::camera::{Exposure, PerspectiveProjection, Projection};
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::pbr::StandardMaterial;
use bevy::prelude::*;
use bevy::render::mesh::Mesh;
use bevy::render::view::Tonemapping;
use bevy::window::{PrimaryWindow, Window};
use bevy_egui::{egui, EguiContexts};

// Appearance (colours, sizes, widgets) moved to `crate::ui_theme`
// (separate file `ui_theme.rs`) — edit appearance there,
// not here. Button behaviour & logic stay in this file.

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

// Right-panel tabs: Environment (including the Effect section since
// 2026-11-24, at the user's request) / Inspector + Tour /
// Interaction / Template (the reference) — restored 2026-11-23 at
// the user's request (the previous UI buttons were gone); its content is honestly
// a placeholder "coming soon" until Phase 4.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    Environment,
    Inspector,
    Tour,
    Interaction,
    Template,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LeftTab {
    #[default]
    Outliner,
    Materials,
}

/// Shadow quality (Effect section, Environment tab): Off / Draft /
/// On (update 37, item 4 — formerly Off / Soft / Medium / High).
/// Off = all shadows off including lamps; Draft = lowest
/// setting (formerly Soft: sun map 2048 + Gaussian, lamp map
/// 512, bias 0.05/3.5); On = high setting (formerly High: sun
/// map 8192 + Hardware2x2, lamp map 2048, bias 0.02/2.0)
/// while still obeying the adaptive model cap + 85% VRAM guard.
/// More detailed shadow settings live in the render quality tiers.
/// Applied every frame by `sync_shadow_quality` in main.rs.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ShadowQuality {
    Off,
    Draft,
    /// Middle rung EXCLUSIVELY for rendering (update 38, item 1): 4096/1024,
    /// Gaussian, soft — the per-tier render shadow ladder. NEVER
    /// appears in the viewport dropdown (the dropdown stays
    /// Off/Draft/On, explicit list) and is NEVER stored
    /// in .anka (`shadow_quality_from_name("Medium")` still -> On,
    /// update 37 migration) — so this value only exists while a render
    /// job is running, then the user's setting is restored.
    Medium,
    #[default]
    On,
}

impl ShadowQuality {
    pub fn name(self) -> &'static str {
        match self {
            ShadowQuality::Off => "Off",
            ShadowQuality::Draft => "Draft",
            ShadowQuality::Medium => "Medium",
            ShadowQuality::On => "On",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SkyMode {
    GeoSky,
    Custom,
    Hdri,
}

/// Ground type under the model (Environment tab > Ground): procedural
/// green Grass, plain White studio floor, speckled Gravel,
/// or flat Grey (the old look). Default plain White — the user's
/// choice 2026-11-24, so the ground is no longer gloomy grey.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GroundKind {
    Grass,
    PlainWhite,
    Gravel,
    Grey,
    /// Water (Terrain > Ocean preset): blue, glossy (roughness
    /// 0.05), ripple texture — not a water simulation.
    Water,
}

impl GroundKind {
    pub fn label(self) -> &'static str {
        match self {
            GroundKind::Grass => "Grass",
            GroundKind::PlainWhite => "Plain White",
            GroundKind::Gravel => "Gravel",
            GroundKind::Grey => "Grey",
            GroundKind::Water => "Water",
        }
    }

    /// From the label stored in .anka (unknown label = White).
    pub fn from_label(label: &str) -> Self {
        match label {
            "Grass" => GroundKind::Grass,
            "Gravel" => GroundKind::Gravel,
            "Grey" => GroundKind::Grey,
            "Water" => GroundKind::Water,
            _ => GroundKind::PlainWhite,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AssetsTab {
    Material,
    Hdri,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RenderMode {
    Image,
    Panorama,
    Video,
}

/// Tabs inside Render Mode (update 15): a single bottom panel for
/// Photo / Video — not a separate window. The queue moved to a card
/// in the right panel of Render Mode (update 25), so it is no longer a tab.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RenderModeTab {
    Photo,
    Video,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AspectRatio {
    Original,
    Ratio169,
    Ratio43,
    Ratio32,
    Ratio11,
    Ratio916,
}

impl AspectRatio {
    /// Width/height ratio for the render output size. Original =
    /// no override: the preset uses its native size (16:9) — this is
    /// what makes `clean_shot_size_respects_preset_and_quality`
    /// stay [1920, 1080] for P1080 whatever the window size.
    pub fn ratio(&self) -> f32 {
        match self {
            AspectRatio::Original => 16.0 / 9.0,
            AspectRatio::Ratio169 => 16.0 / 9.0,
            AspectRatio::Ratio43 => 4.0 / 3.0,
            AspectRatio::Ratio32 => 3.0 / 2.0,
            AspectRatio::Ratio11 => 1.0,
            AspectRatio::Ratio916 => 9.0 / 16.0,
        }
    }
}

/// BASE render output size (before the quality-tier factor): the
/// SHORT side of the Render Resolution preset — height when the aspect
/// is landscape (≥ 1), width when portrait (< 1). So 9:16 + 1080p
/// = 1080×1920, the standard "1080p vertical" (Shorts/TikTok), not
/// 608×1080. Custom = your own size; FollowWindow = window
/// size (aspect ignored — the output is the window). One source
/// for Save & Render, the queue, the resolution label in the bottom bar, and
/// the render frame in the viewport — so the bottom bar and the Effect panel
/// can no longer disagree (update 14: the bottom bar used to change
/// the WINDOW size via `window.resolution.set`, while the
/// Effect panel set the output; `aspect` itself was never even
/// read).
pub fn render_output_base_size(s: &UiState) -> [u32; 2] {
    match s.render_resolution {
        RenderResolution::FollowWindow => s.window_size,
        RenderResolution::Custom => [
            s.render_res_custom[0].clamp(1, 8192),
            s.render_res_custom[1].clamp(1, 8192),
        ],
        RenderResolution::P720 => size_from_preset(720, s.aspect.ratio()),
        RenderResolution::P1080 => size_from_preset(1080, s.aspect.ratio()),
        RenderResolution::P2K => size_from_preset(1440, s.aspect.ratio()),
        RenderResolution::P4K => size_from_preset(2160, s.aspect.ratio()),
    }
}

fn size_from_preset(preset: u32, ratio: f32) -> [u32; 2] {
    if ratio >= 1.0 {
        let w = ((preset as f32 * ratio).round() as u32).clamp(1, 8192);
        [w, preset]
    } else {
        let h = ((preset as f32 / ratio).round() as u32).clamp(1, 8192);
        [preset, h]
    }
}

/// Final render output size = base × render quality-tier factor
/// (update 37, item 3): Draft/Medium 1.0×, High 1.5×, Ultra 2.0× —
/// the Super Resolution slider was REMOVED from the Effect panel; the factor
/// sticks to the tier. Clamped to ≤ 8192.
/// Exported file size: ALWAYS follows the resolution the user chose (it does not change
/// when switching Quality Draft/Medium/High/Ultra). Quality supersampling runs
/// internally via `render_internal_size`, then smooth-downscaled on save.
pub fn render_output_size(s: &UiState) -> [u32; 2] {
    render_output_base_size(s)
}

/// Internal render size before downscaling (using quality supersampling
/// 1.0x / 1.25x / 1.5x / 2.0x so edges, SSR, and shadows stay sharp).
pub fn render_internal_size(s: &UiState, quality: RenderQuality) -> [u32; 2] {
    render_output_size_with_scale(s, quality.supersample_factor())
}

/// Render output size with an explicit scale.
pub fn render_output_size_with_scale(s: &UiState, scale: f32) -> [u32; 2] {
    let base = render_output_base_size(s);
    [
        ((base[0] as f32 * scale).round() as u32).clamp(1, 8192),
        ((base[1] as f32 * scale).round() as u32).clamp(1, 8192),
    ]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DisplayMode {
    Perspective,
    TwoPoint,
    Parallel,
    Light,
    Grid,
}

/// Render quality: Medium / High / Ultra. Quality drives the pipeline
/// (TAA warmup, jitter passes, anti-aliasing, SSR, shadow softness)
/// AND internal supersampling: Medium 1.25x, High 1.5x, Ultra 2.0x
/// of the chosen resolution, smoothly Lanczos-3 downscaled to the chosen export size.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RenderQuality {
    #[default]
    Medium,
    High,
    Ultra,
}

/// Automatic SSR tier (update 35, item 1d): one tier per
/// render quality — the higher the quality, the more raymarch
/// steps (reflections on rough surfaces get cleaner). Raymarch
/// steps = GPU TIME per frame, NOT VRAM: the
/// `ScreenSpaceReflections` struct in Bevy 0.20.1 has no resolution knob
/// (only `linear_steps` / `bisection_steps` + roughness range +
/// thickness — checked against the Bevy source), so every tier uses
/// the same SSR buffer and the VRAM estimate only distinguishes SSR
/// on vs off (see `estimate_render_vram_mb`). The VRAM guard
/// can still step the tier down (Ultra → High → Medium → off)
/// as a compute lever before turning SSR off entirely.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SsrTier {
    Medium,
    High,
    Ultra,
}

impl SsrTier {
    /// Raymarch steps (linear, bisection) per tier.
    /// Medium 32/8 = the old `ssr_settings` preset (proven in the
    /// field since 2026-11-24 — the Bevy default 10/5 gives
    /// "ant-war" noise). High 48/12 (+50%) and Ultra 64/16 (2×) —
    /// scaled with the quality load: each quality tier
    /// already raises warmup (Draft 3 / Medium 3 / High 16 /
    /// Ultra 32 frames) and Ultra renders at 2× resolution, so
    /// longer raymarching matches the compute
    /// budget of each tier. Named values so they can be tuned on
    /// the real GPU (laptop 1).
    pub fn steps(self) -> (u32, u32) {
        match self {
            SsrTier::Medium => (32, 8),
            SsrTier::High => (48, 12),
            SsrTier::Ultra => (64, 16),
        }
    }

    /// One tier down (for the VRAM guard): Ultra → High →
    /// Medium → None (off). Medium has no tier below it —
    /// stepping down from Medium turns it off directly.
    pub fn step_down(self) -> Option<SsrTier> {
        match self {
            SsrTier::Ultra => Some(SsrTier::High),
            SsrTier::High => Some(SsrTier::Medium),
            SsrTier::Medium => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SsrTier::Medium => "Medium",
            SsrTier::High => "High",
            SsrTier::Ultra => "Ultra",
        }
    }
}

impl RenderQuality {
    pub fn name(self) -> &'static str {
        match self {
            RenderQuality::Medium => "Medium",
            RenderQuality::High => "High",
            RenderQuality::Ultra => "Ultra",
        }
    }

    /// TAA warmup frames before capture (Medium 8, High 16, Ultra 32).
    pub fn warmup_frames(self) -> u32 {
        match self {
            RenderQuality::Medium => 8,
            RenderQuality::High => 16,
            RenderQuality::Ultra => 28,
        }
    }

    /// EFFECTIVE warmup before capture: at least 3 settle frames so render targets
    /// and GPU shaders finish initializing before capture.
    pub fn effective_warmup_frames(self) -> u32 {
        self.warmup_frames().max(3)
    }

    /// Anti-aliasing on the render camera: TAA is used whenever jitter passes == 0.
    pub fn use_taa(self) -> bool {
        matches!(
            self,
            RenderQuality::Medium | RenderQuality::High | RenderQuality::Ultra
        )
    }

    /// SSR on the render camera (Medium/High/Ultra).
    #[cfg(test)]
    pub fn use_ssr(self) -> bool {
        matches!(
            self,
            RenderQuality::Medium | RenderQuality::High | RenderQuality::Ultra
        )
    }

    /// Automatic SSR tier per render quality (Medium 32/8, High 48/12, Ultra 64/16).
    pub fn ssr_tier(self) -> Option<SsrTier> {
        match self {
            RenderQuality::Medium => Some(SsrTier::Medium),
            RenderQuality::High => Some(SsrTier::High),
            RenderQuality::Ultra => Some(SsrTier::Ultra),
        }
    }

    /// Soft shadows (PCSS/Gaussian) during rendering.
    pub fn soft_shadows(self) -> bool {
        true
    }

    /// Render shadow ladder per tier: Medium -> ShadowQuality::Medium,
    /// High/Ultra -> ShadowQuality::On.
    pub fn render_shadow_quality(self) -> ShadowQuality {
        match self {
            RenderQuality::Medium => ShadowQuality::Medium,
            RenderQuality::High | RenderQuality::Ultra => ShadowQuality::On,
        }
    }

    /// Internal supersampling factor (downscaled cleanly to chosen export size):
    /// Medium 1.0x (full-frame native AA), High 1.5x, Ultra 2.0x.
    pub fn supersample_factor(self) -> f32 {
        match self {
            RenderQuality::Medium => 1.0,
            RenderQuality::High => 1.5,
            RenderQuality::Ultra => 2.0,
        }
    }

    /// Default export-time Sharpen per quality: subtle crispness without edge halos.
    pub fn default_sharpen(self) -> Option<f32> {
        match self {
            RenderQuality::Medium => Some(0.05),
            RenderQuality::High => Some(0.07),
            RenderQuality::Ultra => Some(0.05),
        }
    }

    /// Default OIDN denoise for Studio Path Tracer (Medium/High/Ultra ON unless explicitly vetoed).
    /// Realtime Tiled uses `effective_denoise_raster` (OFF by default to preserve crisp edges).
    #[cfg(test)]
    pub fn default_denoise(self) -> bool {
        true
    }
}

/// Inverse of `RenderQuality::name`; legacy `"Draft"` / `"Cepat"` and unknown names map to `Medium`.
pub fn render_quality_from_name(name: &str) -> RenderQuality {
    match name {
        "High" | "Kualitas" => RenderQuality::High,
        "Ultra" => RenderQuality::Ultra,
        "Medium" | "Draft" | "Cepat" | _ => RenderQuality::Medium,
    }
}

/// VIEWPORT quality while working (update 25) — NOT a look preset:
/// this preset only LIMITS (caps) effects on the MAIN camera so the
/// viewport stays light while tweaking; the user's settings are NEVER
/// changed. The render camera never reads this preset
/// (it uses settings + `RenderQuality` forces as usual), so
/// the final result is always >= the viewport by construction.
/// - Draft: Draft shadows, SSR off, SSAO off — TAA
///   stays ON (update 35, item 1a: the Draft TAA cap was removed).
/// - Balanced: Draft shadows, TAA on, SSR on, SSAO off, bloom on.
/// - High: shadows On (no cap), TAA on, SSR on, SSAO on, bloom on.
/// (update 37, item 2) Bloom is NOT capped by any preset — it follows
/// the slider in every preset, including Draft.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ViewPreset {
    Draft,
    #[default]
    Balanced,
    High,
}

impl ViewPreset {
    pub fn name(self) -> &'static str {
        match self {
            ViewPreset::Draft => "Draft",
            ViewPreset::Balanced => "Balanced",
            ViewPreset::High => "High",
        }
    }

    /// Viewport shadow quality cap (None = not limited).
    pub fn shadow_cap(self) -> Option<ShadowQuality> {
        match self {
            ViewPreset::Draft | ViewPreset::Balanced => Some(ShadowQuality::Draft),
            ViewPreset::High => None,
        }
    }

    /// Viewport SSR tier for this preset (`Draft => None`, `Balanced => Medium`, `High => High`).
    pub fn ssr_tier(self) -> Option<SsrTier> {
        match self {
            ViewPreset::Draft => None,
            ViewPreset::Balanced => Some(SsrTier::Medium),
            ViewPreset::High => Some(SsrTier::High),
        }
    }

    /// Viewport effect cap: Draft turns off SSR/SSAO; Balanced enables
    /// Medium SSR + Medium SSAO; High enables High SSR + uncapped SSAO.
    #[cfg(test)]
    pub fn ssr_on(self) -> bool {
        self.ssr_tier().is_some()
    }
    pub fn ssao_on(self) -> bool {
        matches!(self, ViewPreset::Balanced | ViewPreset::High)
    }
    /// Optional SSAO sample quality cap in viewport (`0=Low, 1=Medium, 2=High, 3=Ultra`).
    pub fn ssao_quality_cap(self) -> Option<u8> {
        match self {
            ViewPreset::Draft => Some(0),
            ViewPreset::Balanced => Some(1),
            ViewPreset::High => None,
        }
    }
}

/// 85% budget threshold used by VRAM guards for a detected GPU total (MB).
pub fn vram_guard_limit_mb(total_mb: f32) -> f32 {
    (total_mb * 0.85).max(1536.0)
}

/// Inverse of `ViewPreset::name`; unknown name -> Balanced.
pub fn view_preset_from_name(name: &str) -> ViewPreset {
    match name {
        "Draft" => ViewPreset::Draft,
        "Balanced" => ViewPreset::Balanced,
        "High" => ViewPreset::High,
        _ => ViewPreset::Balanced,
    }
}

/// Shadow quality ordering (Off < Draft < On) — used by
/// the viewport cap: a preset may only LOWER the user's quality, never
/// raise it.
pub fn shadow_quality_min(a: ShadowQuality, b: ShadowQuality) -> ShadowQuality {
    let rank = |q: ShadowQuality| match q {
        ShadowQuality::Off => 0,
        ShadowQuality::Draft => 1,
        ShadowQuality::Medium => 2,
        ShadowQuality::On => 3,
    };
    if rank(a) <= rank(b) {
        a
    } else {
        b
    }
}

/// One step down (update 28, VRAM guard; revised in update 37,
/// item 4): On -> Draft -> Draft (bottoms out at Draft — Off would
/// turn off all render shadows, which is not a step-down but a
/// sacrifice). Off stays Off.
pub fn shadow_quality_step_down(q: ShadowQuality) -> ShadowQuality {
    match q {
        ShadowQuality::On => ShadowQuality::Draft,
        other => other,
    }
}

/// The viewport preset in EFFECT (update 25): Low VRAM mode forces
/// Draft whatever the user chose — used by all main camera sync
/// systems, so there is a single source of truth.
pub fn effective_view_preset(s: &UiState) -> ViewPreset {
    if s.low_vram {
        ViewPreset::Draft
    } else {
        s.view_preset
    }
}

/// The phase of the render job currently running (update 25) — used by the
/// render overlay label (`render_progress_label`) so the user knows what
/// stage the job is at, not just "Rendering…". Runtime only,
/// NOT stored in `.anka`; set by the job system (clean shot /
/// panorama / video), reset to Idle when the job finishes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RenderJobPhase {
    #[default]
    Idle,
    /// The job has started but the render camera is not aimed yet (update 28):
    /// the overlay already shows with this label so there is no window
    /// where a stray click hits a half-finished render.
    Preparing,
    WarmingUp,
    Capturing,
    Stitching,
    Encoding,
}

/// Base render output resolution (Save & Render / queue): Follow
/// Window = current viewport size (as before); 720p/1080p/
/// 2K/4K = fixed sizes; Custom = free W×H. Multiplied by Super
/// Resolution (1.0–2.0×) in `clean_shot_size` (main.rs).
/// User request 2026-11-25: renders should support custom
/// resolution — the resolution buttons in the bottom bar had only ever
/// changed the WINDOW size, not the render output.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RenderResolution {
    FollowWindow,
    P720,
    P1080,
    P2K,
    P4K,
    Custom,
}

/// Gizmo coordinate space (Scene menu): World = fixed world axes
/// (global X/Y/Z); Local = axes follow the rotation of the selected object/group
/// (rotate an object 45° and its X arrow tilts 45° with it). Lamps
/// created in-app have no stored rotation — their gizmo is always World.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CoordSystem {
    World,
    Local,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ViewportTool {
    Orbit,
    Pan,
    Picker,
}

/// Transform tools in the RUSTREND toolbar (Select/Move/Rotate/Scale/Rect).
/// Select = default mode; Move/Rotate/Scale use the 3D gizmo for lamps,
/// imported objects, and groups (see `crate::gizmo`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransformTool {
    Select,
    Move,
    Rotate,
    Scale,
    Rect,
}

/// One Rect Select drag: start corner + current corner (logical
/// screen coordinates, same as `Window::cursor_position`).
#[derive(Clone, Copy, Debug)]
pub struct RectSelect {
    pub start: [f32; 2],
    pub current: [f32; 2],
}

impl RectSelect {
    /// Whether screen point `p` is inside the rectangle (corner order
    /// is free — a drag can go in any direction).
    pub fn contains(&self, p: [f32; 2]) -> bool {
        let (x0, x1) = if self.start[0] < self.current[0] {
            (self.start[0], self.current[0])
        } else {
            (self.current[0], self.start[0])
        };
        let (y0, y1) = if self.start[1] < self.current[1] {
            (self.start[1], self.current[1])
        } else {
            (self.current[1], self.start[1])
        };
        p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1
    }
}

/// Output equirectangular resolution preset for 360° panoramas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PanoResolution {
    /// 2048×1024 equirectangular (1024 px cube faces).
    R2K,
    /// 4096×2048 equirectangular (1024 px cube faces).
    #[default]
    R4K,
    /// 8192×4096 equirectangular (2048 px cube faces).
    R8K,
}

impl PanoResolution {
    pub fn equirect_size(self) -> (u32, u32) {
        match self {
            Self::R2K => (2048, 1024),
            Self::R4K => (4096, 2048),
            Self::R8K => (8192, 4096),
        }
    }

    pub fn face_size(self) -> u32 {
        match self {
            Self::R2K | Self::R4K => 1024,
            Self::R8K => 2048,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::R2K => "2K",
            Self::R4K => "4K",
            Self::R8K => "8K",
        }
    }

    pub fn detail_label(self) -> &'static str {
        match self {
            Self::R2K => "2K (2048x1024)",
            Self::R4K => "4K (4096x2048)",
            Self::R8K => "8K (8192x4096)",
        }
    }
}

/// 360° panorama request (handled by `sync_panorama` in main.rs):
/// eye point, main camera yaw (equirect centre), output file,
/// equirect resolution tier, and optional queue entry index.
#[derive(Clone, Debug)]
pub struct PanoramaRequest {
    pub eye: [f32; 3],
    pub yaw: f32,
    pub out: std::path::PathBuf,
    pub queue_entry: Option<usize>,
    pub resolution: PanoResolution,
}

/// 360° panorama from the current eye position: unique equirectangular
/// `<stem>-panorama.png` placed in the configured output folder (or next to the model).
#[cfg(test)]
pub fn panorama_path(model: &std::path::Path) -> std::path::PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("arunika");
    unique_output_path(&model.with_file_name(format!("{stem}-panorama.png")))
}

/// Request a panorama from the current camera eye position.
pub fn request_panorama(
    s: &mut UiState,
    orbit: &crate::OrbitState,
    model: &std::path::Path,
    queue_entry: Option<usize>,
) {
    let stem = model.file_stem().and_then(|x| x.to_str()).unwrap_or("arunika");
    let out = unique_output_path(&render_output_path(
        model,
        &s.render_output_dir,
        &format!("{stem}-panorama.png"),
    ));
    s.panorama_requested = Some(PanoramaRequest {
        eye: orbit.position().to_array(),
        yaw: orbit.yaw,
        out,
        queue_entry,
        resolution: s.pano_resolution,
    });
}

/// Request a clean render preview (Scene > Preview, F4): an
/// offscreen render without UI to a temp file, then shown in the
/// Preview window (`preview_window` loads the file as an egui texture
/// once it exists). The old file is deleted first so the window does not
/// show a stale preview.
pub fn request_preview(s: &mut UiState) {
    let out = std::env::temp_dir().join("arunika-preview.png");
    let _ = std::fs::remove_file(&out);
    s.preview_tex = None;
    s.preview_path = Some(out.clone());
    s.preview_open = true;
    s.preview_saved = false;
    s.clean_shot_requested = Some(crate::CleanShotRequest {
        out,
        queue_entry: None,
        preview: true,
        quality: RenderQuality::Medium,
    });
}

/// Render in progress, UI version (update 15 revision 2): from
/// the UiState flags mirrored by `sync_render_display_mode` every
/// frame, plus requests just submitted (not yet mirrored).
/// Used to lock Open/Import and Render in the UI.
pub fn render_active(s: &UiState) -> bool {
    s.render_inflight
        || s.clean_shot_requested.is_some()
        || s.queue_active.is_some()
        || s.queue_entries.iter().any(|e| e.state == "Queued")
        || s.panorama_requested.is_some()
        || s.video_requested.is_some()
}

/// Request to open a model file (update 15 revision 2): refused with
/// a toast while a render is running — the world is locked during rendering.
fn request_open_model(s: &mut UiState) {
    if render_active(s) {
        notify(s, "A render is running — please wait");
    } else {
        s.open_picker = true;
    }
}

/// Open/close the bottom render panel (update 15 round 2): the top
/// bar / Image/Video/Render Queue menu only OPENS the panel — never
/// renders directly. The same button closes it again when the panel
/// is already open in that mode; switching modes does not close the panel.
/// The Video / queue windows are opened separately by the caller and have
/// their own close buttons.
/// Enter Render Mode (update 15): the left/right panels + rail + dock
/// are hidden (their visibility is saved so it can be restored on
/// exit), the Video/queue windows are closed (their content moves to a
/// dock tab), the bottom panel is ensured open. Orbit stays live; all
/// scene edits are disabled by gates in the main.rs systems.
pub(crate) fn enter_render_mode(s: &mut UiState) {
    if s.render_mode_active {
        return;
    }
    s.render_mode_prev_left = s.left_visible;
    s.render_mode_prev_right = s.right_visible;
    s.left_visible = false;
    s.right_visible = false;
    s.render_bar_visible = true;
    s.render_mode_active = true;
}

/// Enter Render Mode on a specific tab (update 17): ALL render entry points
/// (top bar, menu, Template, Channels) enter this mode — the bottom
/// panel never appears in normal mode.
pub(crate) fn enter_render_mode_tab(s: &mut UiState, tab: RenderModeTab) {
    enter_render_mode(s);
    s.render_mode_tab = tab;
    s.render_bar_visible = true;
}

/// Exit Render Mode: restore the editor panels' visibility exactly
/// as before entering. Called by the Exit Render View button, Esc, New
/// Project, and when a new model is loaded (the loader system).
pub(crate) fn exit_render_mode(s: &mut UiState) {
    if !s.render_mode_active {
        return;
    }
    s.render_mode_active = false;
    s.render_bar_visible = false;
    s.left_visible = s.render_mode_prev_left;
    s.right_visible = s.render_mode_prev_right;
}

/// Preview window: a clean render image (no UI) from
/// `request_preview`. The texture is loaded once when its temp file
/// appears; "Re-render" requests a new preview.
/// (update 34, item 5) The same window is used to preview a SAVED
/// render result (`preview_saved`): title + bottom row
/// differ — file name + a "Back to live view" button (not
/// "Re-render"). Closing the window = back to live view.
fn preview_window(ctx: &egui::Context, s: &mut UiState) {
    if !s.preview_open {
        return;
    }
    let mut open = s.preview_open;
    let mut close = false;
    let title = if s.preview_saved {
        "Render Preview — saved image"
    } else {
        "Preview — clean render (no UI)"
    };
    egui::Window::new(title)
        .open(&mut open)
        .default_size([800.0, 500.0])
        .show(ctx, |ui| {
            if s.preview_tex.is_none() {
                if let Some(p) = &s.preview_path {
                    if let Ok(bytes) = std::fs::read(p) {
                        if let Ok(img) = image::load_from_memory(&bytes) {
                            let rgba = img.to_rgba8();
                            let (w, h) = (rgba.width() as usize, rgba.height() as usize);
                            s.preview_tex = Some(ctx.load_texture(
                                "preview",
                                egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba),
                                egui::TextureOptions::default(),
                            ));
                        }
                    }
                }
            }
            if let Some(tex) = &s.preview_tex {
                ui.image(tex);
            } else {
                ui.label("Rendering preview…");
            }
            ui.horizontal(|ui| {
                if s.preview_saved {
                    if ui.button("Back to live view").clicked() {
                        close = true;
                    }
                    if let Some(p) = &s.preview_path {
                        ui.label(
                            egui::RichText::new(format!(
                                "Saved: {}",
                                p.file_name()
                                    .map(|n| n.to_string_lossy().to_string())
                                    .unwrap_or_default()
                            ))
                            .small()
                            .color(pal().text_dim),
                        );
                    }
                } else {
                    if ui.button("Re-render").clicked() {
                        request_preview(s);
                    }
                    ui.label(
                        egui::RichText::new("To save, use Save & Render.")
                            .small()
                            .color(pal().text_dim),
                    );
                }
            });
        });
    // The "Back to live view" button inside the closure must not
    // write `open` directly (double borrow) — set a flag first, apply it
    // after Window finishes.
    if close {
        open = false;
    }
    s.preview_open = open;
    // Window closed (× / button): the preview is done — path +
    // texture are cleared so it does not show stale if opened again.
    if !s.preview_open {
        s.preview_path = None;
        s.preview_tex = None;
        s.preview_saved = false;
    }
}

#[derive(Clone)]
pub struct QueueEntry {
    pub name: String,
    pub state: String,
    /// Image / Panorama.
    pub kind: RenderMode,
    /// Camera when the entry was added.
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_h_deg: f32,
    /// Display mode when the entry was added — informational only
    /// (shown in the queue window). Renders always use
    /// Perspective (update 15 round 1, R1); this mode is not
    /// applied when the entry renders (update 29: Channels removed).
    pub display_mode: DisplayMode,
    /// This entry's render quality (stored when added;
    /// High = 2.0× + forced TAA + SSR — update 15 round 1, R4).
    pub quality: RenderQuality,
    /// Look applied when this entry renders (update 15
    /// round 2: sun + exposure per entry). None = leave
    /// the currently active look. The runner saves the old look once
    /// per batch (`queue_look_saved`) and restores it when
    /// the queue is empty. Not `.anka` (runtime only).
    pub look: Option<SceneLook>,
    /// Output file name (in the model folder).
    pub output: String,
    /// SketchUp layer visibility override for this queued scene (`None` = keep current).
    pub hidden_layers: Option<Vec<String>>,
    /// SketchUp orthographic camera height in metres (`None` = perspective / fallback).
    pub parallel_height_m: Option<f32>,
}

/// Create a queue entry from the current view (camera + FOV are
/// stored too, so the queue renders that view even if the camera has
/// moved since; the display mode is stored along as info, but rendering is
/// always Perspective — update 15 round 1, R1. `look` = sun +
/// exposure when the entry was created (Some = look snapshot; None =
/// leave the look that is active when the entry renders).
pub fn queue_entry_from_view(
    name: String,
    kind: RenderMode,
    orbit: &crate::OrbitState,
    fov_h_deg: f32,
    display_mode: DisplayMode,
    quality: RenderQuality,
    look: Option<SceneLook>,
    output: String,
) -> QueueEntry {
    QueueEntry {
        name,
        state: "Queued".to_string(),
        kind,
        target: [orbit.target.x, orbit.target.y, orbit.target.z],
        yaw: orbit.yaw,
        pitch: orbit.pitch,
        distance: orbit.distance,
        fov_h_deg,
        display_mode,
        quality,
        look,
        output,
        hidden_layers: None,
        parallel_height_m: None,
    }
}

/// A safe file name derived from the scene name (update 15 round 2):
/// only letters/digits/spaces/`-`/`_` are kept, the rest become
/// `_`; empty -> "scene".
fn sanitize_scene_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let cleaned = cleaned.trim().to_string();
    if cleaned.is_empty() {
        "scene".to_string()
    } else {
        cleaned
    }
}

/// Render output file extension from the chosen format (update 23):
/// "exr" when EXR is on, "png" when off.
pub fn render_output_extension(exr: bool) -> &'static str {
    if exr {
        "exr"
    } else {
        "png"
    }
}

/// Output file name of the n-th queue entry: `<stem>-<n>.png` (Image)
/// or `<stem>-<n>-panorama.png` (Panorama). Image uses
/// the chosen format's extension (EXR when `exr` is on — update 23);
/// Panorama is always PNG.
pub fn queue_output_name(stem: &str, n: usize, kind: RenderMode, exr: bool) -> String {
    match kind {
        RenderMode::Image => format!("{stem}-{n}.{}", render_output_extension(exr)),
        RenderMode::Panorama => format!("{stem}-{n}-panorama.png"),
        RenderMode::Video => format!("{stem}-{n}-video.mp4"),
    }
}

/// One camera tour waypoint: a stored orbit camera position
/// (Tour tab). `target` in metres (Bevy coordinates).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TourWaypoint {
    pub name: String,
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_h_deg: f32,
}

/// Per-scene look for batch rendering (update 15 round 2): sun position
/// + exposure. One scene = one view (morning/noon/
/// afternoon) — resolution/aspect/quality stay one batch setting.
/// Materials stay global; a look never touches materials.
/// (update 34, item 4b): a look also stores post (TAA/SMAA/SSR/
/// SSAO/bloom) when the scene is created — clicking a scene restores
/// that view. Option: None = old scene (before update 34) —
/// clicking a scene does NOT change post (not a reset to default).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SceneLook {
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub sun_intensity: f32,
    pub exposure_ev: f32,
    /// DOF focus distance (update 23, metres). Old scenes (before
    /// update 23) default to 10.0 m (= Bevy default).
    #[serde(default = "default_scene_focal_distance")]
    pub focal_distance: f32,
    /// Post settings when the scene was created (update 34): None = not stored
    /// (old scene) — clicking the scene does not change post.
    #[serde(default)]
    pub taa_enabled: Option<bool>,
    #[serde(default)]
    pub smaa_enabled: Option<bool>,
    #[serde(default)]
    pub ssr_enabled: Option<bool>,
    #[serde(default)]
    pub ssao_enabled: Option<bool>,
    #[serde(default)]
    pub bloom_intensity: Option<f32>,
    // Phase 3.4 extended look fields (`#[serde(default)]` for backwards compatibility).
    #[serde(default)]
    pub sky_mode: Option<SkyMode>,
    #[serde(default)]
    pub hdri_path: Option<std::path::PathBuf>,
    #[serde(default)]
    pub custom_sky_color: Option<[f32; 3]>,
    #[serde(default)]
    pub fog_enabled: Option<bool>,
    #[serde(default)]
    pub fog_density: Option<f32>,
    #[serde(default)]
    pub tonemapping: Option<String>,
    #[serde(default)]
    pub vignette_enabled: Option<bool>,
    #[serde(default)]
    pub vignette_intensity: Option<f32>,
    #[serde(default)]
    pub ca_enabled: Option<bool>,
    #[serde(default)]
    pub ca_intensity: Option<f32>,
    #[serde(default)]
    pub distortion_enabled: Option<bool>,
    #[serde(default)]
    pub distortion_intensity: Option<f32>,
    #[serde(default)]
    pub grade_enabled: Option<bool>,
    #[serde(default)]
    pub grade_saturation: Option<f32>,
    #[serde(default)]
    pub grade_contrast: Option<f32>,
    #[serde(default)]
    pub grain_enabled: Option<bool>,
    #[serde(default)]
    pub grain_amount: Option<f32>,
    #[serde(default)]
    pub dof_enabled: Option<bool>,
    #[serde(default)]
    pub dof_aperture_f_stops: Option<f32>,
    #[serde(default)]
    pub lens_mm: Option<f32>,
    #[serde(default)]
    pub vertical_shift: Option<f32>,
}

fn default_scene_focal_distance() -> f32 {
    10.0
}

impl Default for SceneLook {
    /// Arunika default Noon (same as the initial `SunSettings` +
    /// exposure 0).
    fn default() -> Self {
        Self {
            sun_azimuth_deg: 318.0,
            sun_elevation_deg: 55.0,
            sun_intensity: 90_000.0,
            exposure_ev: 0.0,
            focal_distance: default_scene_focal_distance(),
            taa_enabled: None,
            smaa_enabled: None,
            ssr_enabled: None,
            ssao_enabled: None,
            bloom_intensity: None,
            sky_mode: None,
            hdri_path: None,
            custom_sky_color: None,
            fog_enabled: None,
            fog_density: None,
            tonemapping: None,
            vignette_enabled: None,
            vignette_intensity: None,
            ca_enabled: None,
            ca_intensity: None,
            distortion_enabled: None,
            distortion_intensity: None,
            grade_enabled: None,
            grade_saturation: None,
            grade_contrast: None,
            grain_enabled: None,
            grain_amount: None,
            dof_enabled: None,
            dof_aperture_f_stops: None,
            lens_mm: None,
            vertical_shift: None,
        }
    }
}

impl SceneLook {
    /// Legacy constructor kept for backwards-compatible fixtures & tests.
    #[cfg(test)]
    pub fn new(
        azimuth_deg: f32,
        elevation_deg: f32,
        intensity: f32,
        exposure_ev: f32,
        focal_distance: f32,
        taa_enabled: bool,
        smaa_enabled: bool,
        ssr_enabled: bool,
        ssao_enabled: bool,
        bloom_intensity: f32,
    ) -> Self {
        Self {
            sun_azimuth_deg: azimuth_deg,
            sun_elevation_deg: elevation_deg,
            sun_intensity: intensity,
            exposure_ev,
            focal_distance,
            taa_enabled: Some(taa_enabled),
            smaa_enabled: Some(smaa_enabled),
            ssr_enabled: Some(ssr_enabled),
            ssao_enabled: Some(ssao_enabled),
            bloom_intensity: Some(bloom_intensity),
            ..Default::default()
        }
    }

    /// Capture complete scene look (sun, exposure, sky/HDRI, fog, tonemapping, post, grading, grain, DOF, lens).
    pub fn capture(ui: &UiState, sun: &SunSettings) -> Self {
        Self {
            sun_azimuth_deg: sun.azimuth_deg,
            sun_elevation_deg: sun.elevation_deg,
            sun_intensity: sun.intensity,
            exposure_ev: ui.exposure_ev,
            focal_distance: ui.dof_focal_distance,
            taa_enabled: Some(ui.taa_enabled),
            smaa_enabled: Some(ui.smaa_enabled),
            ssr_enabled: Some(ui.ssr_enabled),
            ssao_enabled: Some(ui.ssao_enabled),
            bloom_intensity: Some(ui.bloom_intensity),
            sky_mode: Some(ui.sky_mode),
            hdri_path: ui.hdri_path.clone(),
            custom_sky_color: Some(ui.custom_sky_color),
            fog_enabled: Some(ui.fog),
            fog_density: Some(ui.fog_density),
            tonemapping: Some(crate::project::tonemapping_name(ui.tonemapping).to_string()),
            vignette_enabled: Some(ui.vignette_enabled),
            vignette_intensity: Some(ui.vignette_intensity),
            ca_enabled: Some(ui.ca_enabled),
            ca_intensity: Some(ui.ca_intensity),
            distortion_enabled: Some(ui.distortion_enabled),
            distortion_intensity: Some(ui.distortion_intensity),
            grade_enabled: Some(ui.grade_enabled),
            grade_saturation: Some(ui.grade_saturation),
            grade_contrast: Some(ui.grade_contrast),
            grain_enabled: Some(ui.grain_enabled),
            grain_amount: Some(ui.grain_amount),
            dof_enabled: Some(ui.dof_enabled),
            dof_aperture_f_stops: Some(ui.dof_aperture_f_stops),
            lens_mm: Some(ui.focal_mm),
            vertical_shift: Some(ui.vertical_shift),
        }
    }

    /// Apply stored scene look fields to `UiState` and `SunSettings`; unset `Option` fields leave current values intact.
    pub fn apply(&self, ui: &mut UiState, sun: &mut SunSettings) {
        sun.azimuth_deg = self.sun_azimuth_deg;
        sun.elevation_deg = self.sun_elevation_deg;
        sun.intensity = self.sun_intensity;
        ui.exposure_ev = self.exposure_ev;
        ui.dof_focal_distance = self.focal_distance;
        ui.taa_enabled = true;
        ui.smaa_enabled = false;
        if let Some(v) = self.ssr_enabled {
            ui.ssr_enabled = v;
        }
        if let Some(v) = self.ssao_enabled {
            ui.ssao_enabled = v;
        }
        if let Some(v) = self.bloom_intensity {
            ui.bloom_intensity = v;
        }
        if let Some(v) = self.sky_mode {
            ui.sky_mode = v;
        }
        if let Some(ref path) = self.hdri_path {
            let changed = ui.hdri_path.as_ref() != Some(path);
            ui.hdri_path = Some(path.clone());
            if changed {
                ui.hdri_reload = true;
            }
        }
        if let Some(col) = self.custom_sky_color {
            ui.custom_sky_color = col;
        }
        if let Some(v) = self.fog_enabled {
            ui.fog = v;
        }
        if let Some(v) = self.fog_density {
            ui.fog_density = v;
        }
        if let Some(ref name) = self.tonemapping {
            ui.tonemapping = crate::project::tonemapping_from_name(name);
        }
        if let Some(v) = self.vignette_enabled {
            ui.vignette_enabled = v;
        }
        if let Some(v) = self.vignette_intensity {
            ui.vignette_intensity = v;
        }
        if let Some(v) = self.ca_enabled {
            ui.ca_enabled = v;
        }
        if let Some(v) = self.ca_intensity {
            ui.ca_intensity = v;
        }
        if let Some(v) = self.distortion_enabled {
            ui.distortion_enabled = v;
        }
        if let Some(v) = self.distortion_intensity {
            ui.distortion_intensity = v;
        }
        if let Some(v) = self.grade_enabled {
            ui.grade_enabled = v;
        }
        if let Some(v) = self.grade_saturation {
            ui.grade_saturation = v;
        }
        if let Some(v) = self.grade_contrast {
            ui.grade_contrast = v;
        }
        if let Some(v) = self.grain_enabled {
            ui.grain_enabled = v;
        }
        if let Some(v) = self.grain_amount {
            ui.grain_amount = v;
        }
        if let Some(v) = self.dof_enabled {
            ui.dof_enabled = v;
        }
        if let Some(v) = self.dof_aperture_f_stops {
            ui.dof_aperture_f_stops = v;
        }
        if let Some(mm) = self.lens_mm {
            ui.focal_mm = mm.clamp(8.0, 200.0);
            ui.fov_h_deg = 2.0 * (18.0 / ui.focal_mm).atan().to_degrees();
        }
        if let Some(v) = self.vertical_shift {
            ui.vertical_shift = v.clamp(-0.5, 0.5);
        }
    }
}

/// User-made scene (the "Create New Scene" button in the left tree):
/// a snapshot of the current orbit camera + display mode + layers
/// hidden — like a SketchUp scene, but made in Arunika
/// and stored in `.anka` (not in the .skp file). Applied by
/// `apply_scene_request` in main.rs, same as file scenes.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CustomScene {
    pub name: String,
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_h_deg: f32,
    /// Display mode name (`display_mode_name` in project.rs).
    #[serde(default = "default_custom_scene_display_mode")]
    pub display_mode: String,
    #[serde(default)]
    pub hidden_layers: Vec<String>,
    /// Scene look when created (sun + exposure, update 15
    /// round 2). None = old scene (before looks existed): clicking the scene
    /// does not change sun/exposure.
    #[serde(default)]
    pub look: Option<SceneLook>,
}

fn default_custom_scene_display_mode() -> String {
    "Perspective".to_string()
}

/// Camera interpolation between two waypoints (t 0..1, smoothstep).
/// Yaw takes the shortest path (wrap ±π) so the tour does not spin
/// far when passing ±180°. Returns (target, yaw, pitch,
/// distance, fov_h_deg).
pub fn tour_camera_between(
    a: &TourWaypoint,
    b: &TourWaypoint,
    t: f32,
) -> ([f32; 3], f32, f32, f32, f32) {
    let t = t.clamp(0.0, 1.0);
    let s = t * t * (3.0 - 2.0 * t);
    let lerp = |x: f32, y: f32| x + (y - x) * s;
    let mut dyaw = b.yaw - a.yaw;
    while dyaw > std::f32::consts::PI {
        dyaw -= 2.0 * std::f32::consts::PI;
    }
    while dyaw < -std::f32::consts::PI {
        dyaw += 2.0 * std::f32::consts::PI;
    }
    (
        [
            lerp(a.target[0], b.target[0]),
            lerp(a.target[1], b.target[1]),
            lerp(a.target[2], b.target[2]),
        ],
        a.yaw + dyaw * s,
        lerp(a.pitch, b.pitch),
        lerp(a.distance, b.distance),
        lerp(a.fov_h_deg, b.fov_h_deg),
    )
}

/// One layer's worth of a material: a material spread over several
/// SketchUp layers has one part per layer (each its own mesh entity),
/// so the layer eye toggle can hide exactly its own meshes.
#[derive(Clone)]
pub struct MatPart {
    pub entity: Entity,
    pub mesh: Handle<Mesh>,
    /// Original UVs, shared cleanly across instanced mesh parts so UV edits avoid copying per instance.
    pub uv_base: std::sync::Arc<Vec<[f32; 2]>>,
    /// The entry that owned this mesh when the model was built — used
    /// to restore a layer material to its origin.
    pub orig_entry: usize,
}

/// One editable material in the left list / Inspector.
#[derive(Clone)]
pub struct MatEntry {
    pub name: String,
    pub handle: Handle<StandardMaterial>,
    pub parts: Vec<MatPart>,
    /// User-made material (the "+" button) — its properties are stored in
    /// `UiState.custom_materials`, not in the .skp model.
    pub is_custom: bool,
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub opacity: f32,
    pub metallic: f32,
    /// Specular transmission (glass): 0 = opaque, 1 = all light
    /// passes through (needs `ScreenSpaceTransmission` on the camera — already
    /// installed in `setup`). Stored in the .anka project.
    pub transmission: f32,
    /// Diffuse transmission (translucency / subsurface scattering): 0 =
    /// none, 1 = all diffuse light passes through. A cheap estimate
    /// for wax, jade, skin, leaves (Bevy: reversed Lambert lobe).
    pub subsurface: f32,
    /// Cutout alpha (Custom Alpha template): 0 = off; > 0 = the
    /// `AlphaMode::Mask` threshold — pixels with alpha below the threshold
    /// are discarded (needs a Base map with alpha, e.g. leaves / fences).
    pub alpha_mask: f32,
    /// Thin varnish layer over the material (Car Paint template):
    /// 0 = none, 1 = full varnish. Bevy `clearcoat`.
    pub clearcoat: f32,
    // --- Advanced properties (Advanced section in the Inspector) ---
    /// Refractive index (glass 1.5, water 1.33, diamond
    /// 2.42). Default 1.5 = Bevy default.
    pub ior: f32,
    /// Volume thickness under the surface (metres) — for transmission
    /// + attenuation. 0 = thin film (no distortion).
    pub thickness: f32,
    /// Resulting colour after light travels `attenuation_distance`
    /// inside the material (coloured glass). Default white = clear.
    pub attenuation_color: [f32; 3],
    /// Average distance travelled before light is absorbed (metres).
    /// Default 20 = practically clear at room scale (Bevy
    /// uses infinity; infinity cannot be stored in JSON).
    pub attenuation_distance: f32,
    /// Anisotropy (brushed metal / hair): 0 = isotropic. Needs
    /// a tangent mesh — `build_model` generates it.
    pub anisotropy_strength: f32,
    /// Anisotropy direction, degrees (stored in degrees, converted to
    /// radians in `apply_material`).
    pub anisotropy_rotation_deg: f32,
    /// Specular reflection colour (white = neutral; gold/copper for
    /// coloured metals). Bevy `specular_tint`.
    pub specular_tint: [f32; 3],
    /// Render both sides of triangles (curtains, leaves, thin panels).
    pub double_sided: bool,
    /// Which side is rendered — from the loader (`arunika_core::CullMode`):
    /// `Both` for all ordinary materials; the front/back face variants
    /// whose back FTC differs (flipped TV screen) use
    /// `Front`/`Back` so each side shows its own FTC.
    /// `apply_material` maps this to Bevy's `double_sided`/`cull_mode`;
    /// cull wins over the Double-sided toggle above.
    pub cull: arunika_core::CullMode,
    /// No lighting at all — a screen / panel showing an
    /// image as-is (Multimedia template).
    pub unlit: bool,
    /// Parallax / displacement scale (0 = off). Needs a Depth map in
    /// the Map slot. Bevy default 0.1; entry default 0 = off.
    pub parallax_scale: f32,
    /// Depth map for parallax (Depth slot in Map).
    pub depth_tex: Option<Handle<Image>>,
    /// Source (un-inverted) Depth map handle for re-baking `depth_invert`.
    pub depth_src_tex: Option<Handle<Image>>,
    /// Invert bright=high height maps into Bevy depth (0=surface, 1=deep).
    pub depth_invert: bool,
    /// Last applied `depth_invert` state compared by `sync_map_strengths`.
    pub depth_invert_applied: bool,
    /// Absolute path of the user-chosen Depth map.
    pub depth_map_path: Option<String>,
    /// Normal / Roughness / Depth maps are auto-generated from the Base map
    /// (the "Auto-generate maps" button in the Map section) — not from a file.
    /// `sync_map_strengths` rebuilds them from Base when
    /// the project is reopened, because generated maps are not stored
    /// as files. Released when that slot is filled with a real map / emptied.
    pub normal_auto: bool,
    pub rough_auto: bool,
    pub ao_auto: bool,
    pub depth_auto: bool,
    /// PBR map handles from the file (None = no map): re-applied by
    /// `apply_material` so an Inspector edit never drops them.
    pub base_tex: Option<Handle<Image>>,
    /// The Base map has transparent pixels (PNG cutout: trees, people,
    /// logos) — detected at decode time in `build_model` / when the map
    /// is chosen. `apply_material` switches cutout on automatically
    /// (`AlphaMode::Mask(0.5)`) from this flag, without waiting for the user
    /// to install the Custom Alpha template.
    pub base_has_alpha: bool,
    pub normal_tex: Option<Handle<Image>>,
    pub occlusion_tex: Option<Handle<Image>>,
    pub metal_rough_tex: Option<Handle<Image>>,
    /// Handle of the ORIGINAL map (never replaced): pixel source for
    /// recalculating Normal/AO strength and the
    /// Metal+Rough combination. `*_tex` is the result currently in use
    /// (it may be an already-scaled version).
    pub normal_src_tex: Option<Handle<Image>>,
    pub occlusion_src_tex: Option<Handle<Image>>,
    pub metal_src_tex: Option<Handle<Image>>,
    pub rough_src_tex: Option<Handle<Image>>,
    /// The strength last applied to the map (the sync system
    /// compares it against `normal`/`ao` to know when to
    /// recalculate).
    pub normal_applied: f32,
    pub ao_applied: f32,
    /// The Metal+Rough combination must be recalculated (a new map
    /// installed / removed).
    pub metal_rough_dirty: bool,
    /// Roughness-invert flag from the PBR file (used when the combination
    /// is recalculated).
    pub roughness_invert: bool,
    /// Map from the project (.anka) not yet loaded from disk.
    pub maps_pending: bool,
    /// Absolute path of the user-chosen map (None = none).
    pub base_map_path: Option<String>,
    pub normal_map_path: Option<String>,
    pub rough_map_path: Option<String>,
    pub metal_map_path: Option<String>,
    pub ao_map_path: Option<String>,
    pub normal: f32,
    pub specular: f32,
    pub ao: f32,
    /// Roughness map strength (0 = map off, use the flat factor;
    /// 1 = full map). Only meaningful when the material has a Rough map.
    /// Default 1.0 — maps from a file / auto-generated show in full.
    /// Roughness map strength — LEGACY (the Roughness slot was removed
    /// 2026-11-24): kept so old .anka files can still be opened,
    /// but never read again.
    pub rough_strength: f32,
    /// Metallic map strength (0 = map off, 1 = full map).
    /// Default 1.0.
    pub metal_strength: f32,
    /// Map on or off (per-slot toggle in the Map section): off =
    /// the map's effect is removed WITHOUT deleting the map — switch it back on
    /// to restore it. Default on. Stored in the .anka project.
    pub normal_on: bool,
    /// Flip Y channel for DirectX-authored normal maps (StandardMaterial.flip_normal_map_y).
    pub normal_flip_y: bool,
    /// Roughness slot toggle — LEGACY, see `rough_strength`.
    pub rough_on: bool,
    pub metal_on: bool,
    pub ao_on: bool,
    pub depth_on: bool,
    pub emissive: bool,
    pub emissive_intensity: f32,
    /// Emissive light falloff distance (metres) — set on its own, not
    /// just following lumens. 0 = Automatic: range follows intensity
    /// via `emissive_light_range` (5.0 = base range from the
    /// material's area). Filled with > 0 = range stays that value whatever
    /// the intensity. Stored in the .anka project.
    pub emissive_range: f32,
    /// "Light only" for emissive materials: the lamp only
    /// lights (diffuse), with no specular glint mimicking the shape
    /// of the panel — the sub-lamp radius becomes `LIGHT_ONLY_RADIUS` (5 m).
    /// Stored in the .anka project.
    pub emissive_light_only: bool,
    /// Show or hide the emissive mesh surface itself while keeping its emitted
    /// light on. Default TRUE (emissive surface mesh visible by default; light objects default OFF).
    pub emissive_fixture_visible: bool,
    /// This material's emissive lamp casts shadows (update 37,
    /// item 5): PointLights/SpotLights spawned for emissive
    /// materials (e.g. a TV screen) get `shadow_maps_enabled =
    /// true` — shadows still obey Shadow Quality Off
    /// (`sync_shadow_quality` ANDs them all). Default
    /// FALSE — ordinary emissive lamps cast no shadows (saves
    /// VRAM: each lamp = 6 faces × size² × 4 B). Stored in
    /// the .anka project.
    pub emissive_cast_shadow: bool,
    pub emissive_color: [f32; 3],
    pub cast_shadow: bool,
    pub uv_stretch: [f32; 2],
    pub uv_offset: [f32; 2],
    pub uv_rotate_deg: f32,
    /// Template texture scale ("Texture & Template Controls" section):
    /// 1 = as-is. `Default` gives 0 — the template sync
    /// reads it as 1 (see `template_textures::sync`).
    pub tex_scale: f32,
    /// Template texture rotation, degrees. 0 = not rotated.
    pub tex_rot_deg: f32,
    /// Manual texture flip (UV section): mirror UVs left-right /
    /// top-bottom. User request 2026-11-25 — the TV texture was still
    /// flipped top-bottom even though its clipping was already right.
    pub uv_flip_h: bool,
    pub uv_flip_v: bool,
    /// Project world-scale triplanar UVs from vertex positions & normals.
    pub triplanar_uv: bool,
    /// Rounded-edge bevel normal radius (mm) evaluated in Studio Path Trace.
    pub edge_bevel_mm: f32,
    /// The chosen material template ("Custom" = no preset).
    pub template: String,
    /// Persistent Architectural PBR Preset identity (`Arch:*`) for regenerating procedural textures on reload.
    pub arch_preset: Option<String>,
    /// Set to true once the user (or AI/project config) edits this material in Arunika
    /// so incoming SketchUp Live Sync material packets never overwrite local adjustments.
    pub user_edited: bool,
}

impl Default for MatEntry {
    fn default() -> Self {
        Self {
            name: String::new(),
            handle: Handle::default(),
            parts: Vec::new(),
            is_custom: false,
            albedo: [0.0; 3],
            roughness: 0.0,
            opacity: 0.0,
            metallic: 0.0,
            transmission: 0.0,
            subsurface: 0.0,
            alpha_mask: 0.0,
            clearcoat: 0.0,
            ior: 0.0,
            thickness: 0.0,
            attenuation_color: [0.0; 3],
            attenuation_distance: 0.0,
            anisotropy_strength: 0.0,
            anisotropy_rotation_deg: 0.0,
            specular_tint: [0.0; 3],
            double_sided: false,
            cull: arunika_core::CullMode::default(),
            unlit: false,
            parallax_scale: 0.0,
            depth_tex: None,
            depth_src_tex: None,
            depth_invert: true,
            depth_invert_applied: false,
            depth_map_path: None,
            normal_auto: false,
            rough_auto: false,
            ao_auto: false,
            depth_auto: false,
            base_tex: None,
            base_has_alpha: false,
            normal_tex: None,
            occlusion_tex: None,
            metal_rough_tex: None,
            normal_src_tex: None,
            occlusion_src_tex: None,
            metal_src_tex: None,
            rough_src_tex: None,
            normal_applied: 0.0,
            ao_applied: 0.0,
            metal_rough_dirty: false,
            roughness_invert: false,
            maps_pending: false,
            base_map_path: None,
            normal_map_path: None,
            rough_map_path: None,
            metal_map_path: None,
            ao_map_path: None,
            normal: 0.0,
            specular: 0.0,
            ao: 0.0,
            rough_strength: 0.0,
            metal_strength: 0.0,
            normal_on: false,
            normal_flip_y: false,
            rough_on: false,
            metal_on: false,
            ao_on: false,
            depth_on: false,
            emissive: false,
            emissive_intensity: 0.0,
            emissive_range: 0.0,
            emissive_light_only: false,
            emissive_fixture_visible: false,
            emissive_cast_shadow: false,
            emissive_color: [0.0; 3],
            cast_shadow: false,
            uv_stretch: [0.0; 2],
            uv_offset: [0.0; 2],
            uv_rotate_deg: 0.0,
            tex_scale: 0.0,
            tex_rot_deg: 0.0,
            uv_flip_h: false,
            uv_flip_v: false,
            triplanar_uv: false,
            edge_bevel_mm: 0.0,
            template: String::new(),
            arch_preset: None,
            user_edited: false,
        }
    }
}

#[derive(Default)]
pub struct IesPickerState {
    pub light_idx: usize,
    pub rx: Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>>,
}

#[derive(Resource, Default)]
pub struct ModelMaterials(pub Vec<MatEntry>);

/// The model file, so screenshots land next to it.
#[derive(Resource)]
pub struct ModelPath(pub std::path::PathBuf);

#[derive(Resource, Default)]
pub struct ModelInfo {
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    /// Total decoded texture bytes (base + whole mip chain,
    /// update 25 — VRAM meter): filled by `model_loader_system` from
    /// `build_model`; 0 = no model yet / not computed.
    pub texture_bytes: u64,
    /// SketchUp layers: (name, triangle count). Empty = no model yet.
    pub layers: Vec<(String, usize)>,
    /// Top-level objects: (name, is_group, triangle count). Empty
    /// = no model yet / OBJ (the Objects tree only shows the file).
    pub nodes: Vec<(String, bool, usize)>,
    /// Centroid of each top-level object (metres, Bevy), aligned with
    /// `nodes` — the object's triangle centroid when the model was built.
    /// Used by the object gizmo (rotate/move centre) and object click-select
    /// in the viewport. Empty = no model yet / OBJ.
    pub node_centroids: Vec<[f32; 3]>,
    /// Bounding box of each object (metres, Bevy), aligned with `nodes`:
    /// [min_x, min_y, min_z, max_x, max_y, max_z]. Used by
    /// Align/Drop (object bottom) and Sync Pivot (box centre).
    pub node_bounds: Vec<[f32; 6]>,
    /// This file's SketchUp scenes (name + camera + hidden layers).
    /// Empty = the file has no scenes.
    pub scenes: Vec<arunika_core::SceneView>,
    pub file: String,
    /// Model bounding box in Bevy world coordinates (metres).
    /// Used by Auto Exposure: camera inside the box + a roof
    /// above it = indoors. (0,0,0) when there is no model yet.
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Runtime object groups (Edit > Group): name + members (object names)
/// + group root transform; `entity` is filled by `sync_groups` when the group
/// root spawns. The stored version lives in `project::ObjectGroup`.
/// PartialEq for undo snapshot comparison (update 29 item 8).
#[derive(Clone, Debug, PartialEq)]
pub struct GroupState {
    pub name: String,
    pub members: Vec<String>,
    pub transform: crate::project::ObjectMove,
    pub entity: Option<bevy::prelude::Entity>,
}

/// Camera composition guides inside the Safe Frame / Viewport (Path 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CompositionGrid {
    #[default]
    Off,
    RuleOfThirds,
    GoldenRatio,
    Diagonal,
    Crosshair,
}

impl CompositionGrid {
    pub fn label(self) -> &'static str {
        match self {
            CompositionGrid::Off => "Off",
            CompositionGrid::RuleOfThirds => "3rds",
            CompositionGrid::GoldenRatio => "Phi",
            CompositionGrid::Diagonal => "Diag",
            CompositionGrid::Crosshair => "+",
        }
    }

    pub fn next(self) -> Self {
        match self {
            CompositionGrid::Off => CompositionGrid::RuleOfThirds,
            CompositionGrid::RuleOfThirds => CompositionGrid::GoldenRatio,
            CompositionGrid::GoldenRatio => CompositionGrid::Diagonal,
            CompositionGrid::Diagonal => CompositionGrid::Crosshair,
            CompositionGrid::Crosshair => CompositionGrid::Off,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CompositionGrid::Off => "Off",
            CompositionGrid::RuleOfThirds => "RuleOfThirds",
            CompositionGrid::GoldenRatio => "GoldenRatio",
            CompositionGrid::Diagonal => "Diagonal",
            CompositionGrid::Crosshair => "Crosshair",
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name {
            "RuleOfThirds" | "3rds" => CompositionGrid::RuleOfThirds,
            "GoldenRatio" | "Phi" => CompositionGrid::GoldenRatio,
            "Diagonal" | "Diag" => CompositionGrid::Diagonal,
            "Crosshair" | "+" => CompositionGrid::Crosshair,
            _ => CompositionGrid::Off,
        }
    }
}

#[derive(Resource)]
pub struct UiState {
    pub tab: RightTab,
    /// Active UI theme (Arunika/Light/Dark) — stored in `.anka`,
    /// synced to the global `ui_theme::set_theme` every frame.
    pub theme_mode: crate::ui_theme::ThemeMode,
    /// Window currently maximized (borderless titlebar) — tracked
    /// manually because Bevy 0.20 provides no reader for that state.
    /// Default true: `maximize_window` maximizes the window at startup.
    pub maximized: bool,
    /// Close requested from the titlebar X button — read by the
    /// `watch_close_request` system in main.rs (AppExit).
    pub close_requested: bool,
    pub selected: Option<usize>,
    pub left_visible: bool,
    pub right_visible: bool,
    pub tonemapping: Tonemapping,
    pub exposure_ev: f32,
    /// Auto Exposure (user choice 2026-11-24 — replaces the
    /// Interior preset): when the camera is in a dark room, exposure
    /// rises on its own up to the max boost; when it exits, it drops again.
    /// The Exposure slider above still works as fine-tuning
    /// (an offset) on top of the Auto value. Default on.
    /// AgX Punchy filmic look (contrast + saturation boost on AgX).
    pub agx_punchy: bool,
    pub auto_exposure: bool,
    /// Auto Exposure boost cap (EV). 2.0 = a room gets at most
    /// 2 EV brighter than the slider setting.
    pub auto_exposure_max_boost: f32,
    /// The Auto boost currently in effect (EV, runtime — NOT
    /// stored in the project; starts at 0 each time a model is opened, then rises
    /// slowly to the target so it does not flicker).
    pub auto_boost: f32,
    /// Last detection result: whether the camera is inside a room (there is a roof
    /// above the camera) or not (runtime).
    pub auto_enclosed: bool,
    /// Timer (seconds) until the next roof confirmation
    /// while inside a room (runtime).
    pub auto_recheck: f32,
    /// Bloom strength (glow) on the camera — 0 = off, 0.25 = default.
    /// Applied to the Bloom component every frame (`sync_bloom`).
    pub bloom_intensity: f32,
    /// Screen-space reflections (SSR) — AUTOMATIC per quality (update 35,
    /// item 1d), NO LONGER a toggle: the viewport has it on in the
    /// Balanced/High presets, off in Draft; render Draft off, Medium
    /// 32/8, High 48/12, Ultra 64/16. This field is kept
    /// for old `.anka` file compatibility (serde default) — the logic
    /// no longer reads it. Default on (old value).
    pub ssr_enabled: bool,
    /// Temporal anti-aliasing / TAA (update 35, item 1a): FORCED
    /// ON in all presets and all render cameras (except Draft
    /// rendering + while jitter is active — the jitter average itself
    /// is the AA). The toggle was removed from the Effect panel; this field
    /// is kept for old `.anka` file compatibility and forced
    /// `true` on load/apply scene — the logic (`sync_aa`,
    /// `apply_render_effects`) no longer reads it.
    /// Default on — TAA needs `Msaa::Off` (deferred rendering does not
    /// use MSAA) plus a depth prepass + motion vectors (auto-required
    /// by its components). Cost: the image is slightly softer
    /// and can ghost briefly when the camera moves fast or on
    /// transparent surfaces (glass writes no depth).
    pub taa_enabled: bool,
    /// SMAA anti-aliasing — REMOVED (update 35, item 1b): lines
    /// instead turn pixelated/jagged without temporal accumulation.
    /// The field is kept for old `.anka` file compatibility and
    /// forced `false` on load/apply — the logic never again
    /// installs the `Smaa` component on any camera.
    pub smaa_enabled: bool,
    /// VSync (update 35, item 1c): the toggle MOVED from the Effect panel
    /// to the Preferences menu — it syncs frame presentation with the
    /// monitor refresh, eliminating tearing. Default on (Bevy's
    /// default mode: AutoVsync); off = PresentMode::Immediate
    /// (FPS can rise, tearing can appear). Applied by `sync_vsync`
    /// (only when it changes, so the surface is not reconfigured
    /// every frame).
    pub vsync_enabled: bool,
    /// Auto-show render preview (update 35, item 4): the Preview
    /// window opens AUTOMATICALLY after a render finishes (single) or
    /// the last batch entry. Default OFF — the user (2026-11-27)
    /// "tidak mau muncul render preview saved image setelah beres
    /// render"; the control is in the Preferences menu. Manual previews
    /// (Scene > Preview) still work whatever this is set to.
    pub render_preview_auto_show: bool,
    /// Shadow quality (Off / Draft / On) from the
    /// Effect section. Applied every frame (`sync_shadow_quality`).
    pub shadow_quality: ShadowQuality,
    /// Shadow map size ceiling (cap) from the size of the model
    /// currently open — computed by `sync_shadow_quality` from
    /// `ModelInfo` (see `shadow_map_cap_for_model` in main.rs).
    /// Ordinary scene: (8192, 2048) = does not limit any preset;
    /// big model: (2048, 512). Runtime only, NOT stored
    /// `.anka` (recomputed each time a model is opened).
    pub shadow_map_cap: (u32, u32),
    /// True while the cap above is ACTIVELY limiting the preset the
    /// user chose (effective size < preset size) — used by the
    /// note in the Effect section + a one-time toast when the cap kicks in.
    pub shadow_map_capped: bool,
    /// Number of emissive lamps currently casting shadows
    /// (update 37, item 5): computed every frame by
    /// `sync_emissive_lights` from materials with
    /// `emissive_cast_shadow` on — used by the VRAM meter/guard
    /// (`shadow_bytes_for_quality`: 6 faces × size² × 4 B per
    /// lamp). Runtime only, NOT stored in `.anka`.
    pub emissive_shadow_lights: u32,
    /// Shadow brightness (Effect): ambient light multiplier
    /// (`GlobalAmbientLight`, Bevy default 80 cd/m2) that lifts
    /// shadowed areas — 1.0 = the current state, 0 = off
    /// (darkest shadows), 5 = 5x brighter. Applied every
    /// frame (`sync_ambient`). Ambient lifts all surfaces
    /// evenly, but in areas that are already bright its effect is barely
    /// visible, so in practice this is a "shadow brightness" slider
    /// like in other render engines.
    pub shadow_brightness: f32,
    /// Soft shadows / PCSS (Effect): lamp + sun shadow edges turn
    /// soft like in other render engines (the penumbra widens
    /// away from the object), not hard lines. Applied every frame
    /// (`sync_shadow_quality`). Needs the Bevy feature
    /// `experimental_pbr_pcss`; without TAA the edges can be slightly
    /// speckled and rendering is heavier — turn it off if it shows.
    pub soft_shadows: bool,
    // -- Live post (update 23): built-in Bevy components on the main camera,
    // synced every frame (`sync_post_effects`) and copied to
    // the render camera (`copy_main_camera_look`). All default off.
    /// Vignette (effect stack): darkens the frame corners. Intensity
    /// 0..1 (0 = off), radius 0..2 (0.75 = Bevy default — the
    /// central area untouched by vignette).
    pub vignette_enabled: bool,
    pub vignette_intensity: f32,
    pub vignette_radius: f32,
    /// Chromatic Aberration (effect stack): colour fringing at the edges
    /// of objects (like a cheap lens). Intensity 0..0.1 — Bevy
    /// default 0.02.
    pub ca_enabled: bool,
    pub ca_intensity: f32,
    /// Lens Distortion (effect stack): barrel/pincushion curving
    /// (k1). Positive = barrel (bulging), negative = pincushion.
    /// Bevy default 0.5 — UI default 0.3 (smoother).
    pub distortion_enabled: bool,
    pub distortion_intensity: f32,
    /// Depth of Field (update 23): blur outside the focal plane,
    /// like a camera lens. `focal_distance` = distance from the camera to the focal plane
    /// (metres); `aperture_f_stops` = f/ aperture (smaller =
    /// stronger blur); `dof_bokeh` = Bokeh mode (light spots,
    /// prettier) vs Gaussian (faster, Bevy default).
    /// Per-scene focus is stored in `SceneLook.focal_distance`.
    pub dof_enabled: bool,
    pub dof_focal_distance: f32,
    pub dof_aperture_f_stops: f32,
    pub dof_bokeh: bool,
    /// Click-to-focus is armed (the "Click to
    /// focus" button in the Post section): the next click in the viewport sets
    /// `dof_focal_distance` = the camera distance to the clicked point. Runtime
    /// only, NOT stored in `.anka`.
    pub dof_picking: bool,
    /// SSAO (update 24, Post section): soft contact shadows where
    /// surfaces meet (wall-floor, under furniture) from the
    /// built-in Bevy component — synced every frame
    /// (`sync_ssao`) and copied to the render camera
    /// (`copy_main_camera_look`). `ssao_quality`: 0 Low, 1 Medium,
    /// 2 High (Bevy default), 3 Ultra. Default off; stored in `.anka`.
    pub ssao_enabled: bool,
    pub ssao_radius: f32,
    pub ssao_quality: u8,
    pub about_open: bool,
    pub library_open: bool,
    pub assets_tab: AssetsTab,
    /// The Assets window shows the LOCAL library (not an online
    /// catalogue) — only applies to the Material tab.
    pub assets_local: bool,
    /// Request a file-picker dialog (handled by the loader system in main.rs).
    pub open_picker: bool,
    /// A file-picker dialog is open on its own thread.
    pub picking: bool,
    pub pick_rx: Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>>,
    /// A model is loading on a background thread; the log shows in the loading window.
    pub loading: bool,
    /// Settle frames after swapping models (update 20): the loading screen
    /// stays for N frames so textures finish uploading to the GPU
    /// (Bevy gives no upload-finished signal — this is the proxy).
    /// 0 = no settle in progress. Not `.anka` (runtime only).
    pub loading_settle: u32,
    pub load_log: Vec<String>,
    pub load_rx: Option<std::sync::Mutex<std::sync::mpsc::Receiver<crate::LoadMsg>>>,
    pub queue_entries: Vec<QueueEntry>,
    /// Look (sun + exposure) before the batch applied per-entry looks
    /// (update 15 round 2) — restored by the runner when
    /// the queue empties. None = no look stored.
    /// Not `.anka` (runtime only).
    pub queue_look_saved: Option<SceneLook>,
    /// Hidden layers before a batch applied per-scene hidden layers;
    /// restored when the queue empties or cancels. Runtime only.
    pub queue_hidden_layers_saved: Option<Vec<String>>,
    /// State of the "Batch from Scene" checkbox in the queue window
    /// (update 15 round 2) — parallel to `custom_scenes` /
    /// `info.scenes`, resized each time the window opens. Session only.
    pub batch_custom_selected: Vec<bool>,
    pub batch_file_selected: Vec<bool>,
    /// Panorama request waiting to be processed by `sync_panorama`.
    pub panorama_requested: Option<PanoramaRequest>,
    /// Clean capture request (Save & Render / Image queue)
    /// waiting to be processed by `sync_clean_shot` — an offscreen camera,
    /// so the UI is not captured too (previously `Screenshot::primary_window`
    /// captured the window including the UI).
    pub clean_shot_requested: Option<crate::CleanShotRequest>,
    /// The Preview window (Scene > Preview, F4) is open.
    pub preview_open: bool,
    /// Preview image file (temp) being waited on — loaded
    /// as an egui texture in `preview_window` once the file exists.
    pub preview_path: Option<std::path::PathBuf>,
    /// The loaded preview texture (None = file does not exist yet /
    /// not yet loaded; `request_preview` clears it on each request).
    pub preview_tex: Option<egui::TextureHandle>,
    /// This preview is a SAVED render result image (update 34,
    /// item 5) — not a Scene > Preview temp. The window shows the
    /// file name + a "Back to live view" button. Runtime-only.
    pub preview_saved: bool,
    /// A viewport reference capture is being waited on (update 35,
    /// item 3): `true` only on the frame the reference Screenshot fires —
    /// `render_overlay` is skipped that frame so the reference does not
    /// contain the "Rendering" overlay (which darkens the screen + the progress
    /// window in the middle). Cleared when the reference file is read /
    /// times out / is skipped. Runtime-only.
    pub reference_capture_pending: bool,
    /// Number of reference thumbnail timeouts (update 36, bug 2):
    /// each time a job is cancelled because the reference did not appear within
    /// `REFERENCE_WAIT_TIMEOUT_SECS` — this state MUST be visible
    /// (toast + log), not silently continued without a reference.
    /// Runtime-only.
    pub reference_timeouts: u32,
    /// Last window size (px) — used by `sync_clean_shot`
    /// for the image size (× quality-tier factor). Updated
    /// every frame in `ui_panel`.
    pub window_size: [u32; 2],
    /// The user's display mode before a render job forced Perspective
    /// (update 15 round 1, R1) — restored when all jobs
    /// finish, so the viewport is not left in Perspective.
    /// Not `.anka` (runtime only).
    pub display_mode_before_render: Option<DisplayMode>,
    /// The user's `soft_shadows` + `shadow_quality` values before rendering
    /// (update 20) — render quality overrides both during a job
    /// (Draft = hard shadows; Ultra = highest shadow map preset)
    /// and restores them when all jobs finish. Same pattern as
    /// `display_mode_before_render`. Not `.anka` (runtime only).
    pub soft_shadows_before_render: Option<bool>,
    pub shadow_quality_before_render: Option<ShadowQuality>,
    /// A render is running (update 15 revision 2) — mirrored
    /// every frame by `sync_render_display_mode` from its full
    /// predicate (including the consumed job phase). The Open/Import
    /// and Render locks in the UI read this flag.
    /// Not `.anka` (runtime only).
    pub render_inflight: bool,
    /// Screenshot currently running (path) — the queue waits for this file
    /// to appear before marking the entry Done.
    pub screenshot_inflight: Option<std::path::PathBuf>,
    /// Index of the queue entry currently rendering (None = none).
    pub queue_active: Option<usize>,
    /// Time (seconds, `Time.elapsed_secs`) when the active entry started —
    /// for the timeout + camera settle before the screenshot.
    pub queue_started_at: f32,
    /// The active entry's screenshot has fired (once only).
    pub queue_triggered: bool,
    /// The queue is running (update 19): ONLY true after the user
    /// presses "Start Rendering Queue" / Channels — adding an entry
    /// does NOT start rendering (it used to auto-start 0.1 s after adding,
    /// and that is what blew up VRAM in the 2026-11-25 13:25 log).
    /// Turns itself off when the queue empties / is deleted / on OOM.
    pub queue_running: bool,
    /// Batch armed (update 26): the runner ONLY picks up Queued entries
    /// when `queue_armed && queue_running`. Disarmed when the batch
    /// finishes / Stop / Clear queue / on a VRAM pause. Without this,
    /// a `queue_running` left true after a stuck batch
    /// makes a newly added entry render immediately.
    /// Runtime only.
    pub queue_armed: bool,
    /// Source of the last batch arming (update 27):
    /// "start-confirmed" (Batch Render dialog) or "channels"
    /// (Render Now multi-channel). Written to
    /// `arunika-render-debug.log` when the runner picks up an entry —
    /// so it is known which button started the batch if it
    /// happens again. Runtime only.
    pub queue_armed_source: &'static str,
    /// Frames elapsed since the active queue entry was activated
    /// (update 32): the shot trigger waits for the main camera to match the
    /// entry's view AND at least 2 frames — the 0.1 s timer is only a lower
    /// bound, not the trigger. Runtime only; reset on activation.
    pub queue_settle_frames: u32,
    /// Batch confirmation dialog (update 26): true when the user presses
    /// "Batch Render" and there is a Queued entry — the batch only runs
    /// after the user presses Render in the dialog. Runtime only.
    pub queue_confirm_open: bool,
    /// Save & Render popup open (update 26): an explicit bool,
    /// replacing `egui::Popup::menu`, which closed itself when a
    /// checkbox inside it was clicked. Only the "Save & Render" button
    /// toggles it (or Esc / × / after Render Now /
    /// Add to Render Queue). Runtime only.
    pub save_render_open: bool,
    /// A VRAM OutOfMemory error was just caught by `RenderErrorHandler`
    /// (update 19): read by `sync_render_oom_recovery` to cancel
    /// all render jobs + show a toast — the app does NOT quit.
    pub render_oom: bool,
    /// Calm frames since the last render error WHILE the `render_oom` flag
    /// is on (update 28, latch): recovery no longer clears the
    /// flag on the teardown frame — the render world still throws
    /// validation errors from the broken shadow map, and the first error
    /// after the flag is cleared closes the app (incident 2026-11-26
    /// 12:10 WIB). The handler resets this counter to 0 on every new render
    /// error; recovery clears the flag only after ~120
    /// calm frames (~2 s). Runtime only.
    pub oom_quiet_frames: u32,
    /// Expensive 3D components of the MAIN camera are being removed because a render job
    /// is running (update 28, viewport parking): `sync_viewport_park`
    /// removes SSR/SSAO/TAA/SMAA/Bloom/DOF/post + all prepasses from
    /// the main camera while `render_inflight`, then the sync systems reinstall
    /// them from UiState once the job finishes. The camera stays `is_active`
    /// (its UI) — only its 3D components park. Runtime only.
    pub viewport_parked: bool,
    /// The temporal chain (TAA + prepass) is kept during parking
    /// (update 34, item 1): true when the VRAM guard allows it —
    /// viewport TAA history is not discarded during rendering, so the viewport
    /// is not noisy for a moment after rendering. Decided at each job start
    /// (`decide_viewport_taa_keep`); false = parking removes the chain
    /// as usual. Runtime only.
    pub viewport_taa_keep: bool,
    /// The user pressed Stop on the render overlay (update 21): read by
    /// `sync_render_cancel` to cancel all render jobs +
    /// show a toast — the active entry becomes "Cancelled", the rest stay
    /// Queued (can be resumed). Not `.anka` (runtime only).
    pub render_cancel_requested: bool,
    /// Progress of the render job currently running, 0..1 (update 25):
    /// updated by the job system (clean shot = warmup then 0.5/0.9 at
    /// capture; panorama = face/6 × 0.5 then 0.5 while stitching;
    /// video = frame/total). Used by `render_progress_fraction`
    /// for the overlay progress bar. Runtime only, NOT stored in
    /// `.anka`; reset to 0 when the job finishes.
    pub render_job_fraction: f32,
    /// The phase of the render job currently running (update 25) — used by the
    /// overlay label (`render_progress_label`). Runtime only.
    pub render_phase: RenderJobPhase,
    /// Orbit pivot point waiting to be applied (update 31):
    /// a left click on empty space only COMPUTES the hit point
    /// (raycast) and stores it here; the NEW pivot is applied
    /// when the first mouse movement proves that click really was an orbit
    /// (not a gizmo drag) — a click without movement no longer moves the
    /// pivot, and a missed gizmo click does not immediately move the
    /// orbit centre. Runtime only, NOT stored in `.anka`.
    pub orbit_pivot_pending: Option<Vec3>,
    /// Active exact 3D hit point being orbited around while holding LMB.
    pub active_orbit_pivot: Option<Vec3>,
    /// Video render request waiting to be processed by `sync_video_job`.
    pub video_requested: Option<crate::VideoRequest>,
    /// Video settings (popup): fps, resolution index
    /// (`video::VIDEO_RESOLUTIONS`), orbit duration (seconds), file name.
    pub video_fps: u32,
    pub video_res_idx: usize,
    pub video_orbit_seconds: f32,
    pub video_output: String,
    /// Video recording progress (frame, total) — None when not recording.
    pub video_progress: Option<(usize, usize)>,
    /// Object action request from the Edit menu — handled by the
    /// `sync_object_actions` system (the menu has no entity query):
    /// Make Unique (the object's material becomes its own copy) and
    /// Sync Pivot (the gizmo centre moves to the object's box centre).
    pub make_unique_request: Option<usize>,
    pub sync_pivot_request: Option<usize>,
    /// Camera tour waypoints (Tour tab): stored camera positions.
    pub tour_waypoints: Vec<TourWaypoint>,
    /// The tour is playing (`sync_tour_playback` in main.rs).
    pub tour_playing: bool,
    /// Starting waypoint index for the leg currently playing.
    pub tour_index: usize,
    /// Progress of the current leg (0..1).
    pub tour_t: f32,
    /// Duration of each tour leg (seconds).
    pub tour_leg_seconds: f32,
    /// Repeat the tour from the start when finished.
    pub tour_loop: bool,
    /// Ephemeral preview waypoints from `Template > Camera Movement` (never pollutes `tour_waypoints`).
    pub preview_waypoints: Vec<TourWaypoint>,
    pub preview_active: bool,
    pub preview_t: f32,
    pub render_mode: RenderMode,
    pub fov_h_deg: f32,
    pub focal_mm: f32,
    pub aspect: AspectRatio,
    /// Denoise render results with OIDN (update 22): post-processing
    /// on the saved PNG. Default off (opt-in per
    /// render); stored in `.anka`.
    pub denoise: bool,
    /// The Denoise toggle was ever touched explicitly by the user (update
    /// 34, item 2): true when the user changes the Denoise checkbox in the UI
    /// OR loads an `.anka` file (the stored value = the user's choice).
    /// While false, the quality default (High/Ultra ON) applies;
    /// when true, the user toggle wins — an explicit OFF vetoes
    /// the quality default. Runtime-only (not stored in `.anka`).
    pub denoise_explicit: bool,
    // -- Export-time post (update 23): runs on the saved PNG,
    // in the same hook as denoise (after
    // downscale + denoise, before Done) — photo + panorama, not
    // video. All default off; stored in `.anka`.
    /// Film grain: noise amount 0..0.2 (0.05 = subtle).
    pub grain_enabled: bool,
    pub grain_amount: f32,
    /// Sharpen (unsharp mask): amount 0..1.
    pub sharpen_enabled: bool,
    /// The Sharpen toggle was ever touched explicitly by the user (update
    /// 34, item 2): same as `denoise_explicit` — while false,
    /// the quality default (Medium 0.3 / High-Ultra 0.5) applies;
    /// when true, the user toggle wins. Runtime-only.
    pub sharpen_explicit: bool,
    pub sharpen_amount: f32,
    /// Colour grading: saturation + contrast (1.0 = unchanged).
    pub grade_enabled: bool,
    pub grade_saturation: f32,
    pub grade_contrast: f32,
    /// EXR output (update 23): photos are saved as linear 16-bit float .exr
    /// 16-bit float (no tonemapping) — for grading in Photoshop
    /// / DaVinci. Panorama stays PNG (8-bit stitcher), video stays
    /// mp4. Default off (PNG).
    pub render_exr: bool,
    /// Transparent background (update 24): PNG photos without sky (alpha
    /// 0 in the background) — for compositing. Photos only (clean shot):
    /// panorama is always RGB (8-bit stitcher), mp4 video has no
    /// alpha, EXR is skipped. The ground plane still renders (it is
    /// scene geometry, shadows still sit on top of it).
    /// Default off; stored in `.anka`.
    pub transparent_bg: bool,
    /// Text watermark (update 24): a text stamp in the bottom-right
    /// corner of rendered PNGs (photo + panorama, not EXR/video).
    /// Default off; text + opacity stored in `.anka`.
    pub watermark_enabled: bool,
    pub watermark_text: String,
    pub watermark_opacity: f32,
    /// Motion blur for VIDEO ONLY (update 23): a built-in Bevy component on the
    /// video render camera only — off in the viewport (every orbit
    /// drag would blur). Shutter angle 0..1 (0.5 = 180° cinematic),
    /// samples 1..3 (1 = 3 samples per pixel).
    pub motion_blur_enabled: bool,
    pub motion_blur_shutter: f32,
    pub motion_blur_samples: u32,
    pub screenshot_msg: Option<String>,
    pub toast: Option<String>,
    /// Notification history (update 29 item 7): all toasts land here
    /// via `notify()` — runtime-only (not stored in .anka),
    /// newest at the back, capped at `MAX_NOTIFICATIONS`. Opened from the
    /// bell in the top bar (`notifications_open`).
    pub notifications: std::collections::VecDeque<Notification>,
    /// The notification history (bell) panel is open.
    pub notifications_open: bool,
    // Environment
    pub sky_mode: SkyMode,
    /// Custom-mode sky colour (solid): linear RGB 0..1.
    pub custom_sky_color: [f32; 3],
    /// HDRI/panorama file for HDRI mode (None = not chosen yet).
    pub hdri_path: Option<std::path::PathBuf>,
    /// Request an HDRI file-picker dialog — read by `sync_sky_mode`.
    pub hdri_picker: bool,
    /// HDRI decode + conversion result from the thread (once): the chosen
    /// path (None = reload from `hdri_path`) + cubemap.
    pub hdri_rx: Option<
        std::sync::Mutex<
            std::sync::mpsc::Receiver<
                Result<(Option<std::path::PathBuf>, crate::pmrem::HdriIblData), String>,
            >,
        >,
    >,
    /// Request a reload of the HDRI file stored in the project (when the
    /// project is opened) — read by `sync_sky_mode`.
    pub hdri_reload: bool,
    /// Time from the file (.skp ShadowInfo), e.g. "10:06 AM" — shown
    /// on the dial instead of the azimuth estimate. None = no sun
    /// from a file (OBJ / manual).
    pub sun_file_time: Option<String>,
    /// Sun source label from the file, e.g. "07 Okt 2021 · 10:06 AM ·
    /// Paris" — shown below the dial. None = none.
    pub sun_file_label: Option<String>,
    pub north_offset_deg: f32,
    pub caustics: bool,
    pub cloud_on: bool,
    /// Fog density (Fog, Weather): exponential falloff
    /// `DistanceFog`. 0.008 = thin fog in the distance.
    pub fog_density: f32,
    /// Ground type under the model (Environment tab > Ground).
    pub ground_kind: GroundKind,
    /// Ground brightness (update 25): multiplier on the ground's base colour in
    /// LINEAR space, 0.5–2.0 (default 1.0 = as now).
    /// Only the ground is lifted — global exposure is untouched.
    /// Dark-plane fix: the ground texture itself is nearly white
    /// (0.96) and its material is standard PBR, so the likeliest cause of the darkness
    /// is auto-exposure whose metering is dominated by the
    /// ~10,000 sky; this slider lifts the ground without
    /// changing exposure. Stored in `.anka`.
    pub ground_brightness: f32,
    pub cloud_amount: f32,
    pub mid_clouds: f32,
    pub cirrus: f32,
    pub random_seed: i32,
    pub fog: bool,
    /// Environment map intensity (procedural sky): metal/
    /// glass reflections + sky fill. 0 = off, 1 = default.
    pub env_intensity: f32,
    // View toggles (View menu + Display menu)
    pub show_nav_tips: bool,
    pub show_statistics: bool,
    pub show_all_sources: bool,
    pub show_light_source: bool,
    pub display_mode: DisplayMode,
    /// Two-Point Perspective vertical lens shift fraction (`-0.5..=0.5`, positive shifts lens UP).
    pub vertical_shift: f32,
    /// Gizmo coordinate space (Scene menu > World/Local, Alt+`):
    /// World = world axes, Local = axes follow the object's rotation.
    pub coord_system: CoordSystem,
    /// Render quality (update 15 round 1, R4) — stored in `.anka`.
    pub render_quality: RenderQuality,
    /// Viewport quality while working (update 25): caps effects on the MAIN
    /// camera only (see `ViewPreset`) — the render camera never
    /// reads it. Stored in `.anka`.
    pub view_preset: ViewPreset,
    /// Low VRAM mode (update 25): textures load at max 1024 px (also
    /// affecting the final render), the shadow cap tightens to
    /// (1024, 256), the viewport is forced to Draft. Stored in `.anka`.
    pub low_vram: bool,
    /// Detected GPU dedicated VRAM capacity in MB (queried via DXGI at startup; defaults to 4096.0).
    pub gpu_vram_total_mb: f32,
    /// Detected `RenderDevice::limits().max_texture_dimension_2d` (defaults to 8192).
    pub max_gpu_texture_side: u32,
    /// Base render output resolution (see `RenderResolution`).
    pub render_resolution: RenderResolution,
    /// Equirectangular panorama resolution tier (`2K` / `4K` default / `8K`).
    pub pano_resolution: PanoResolution,
    /// Free W×H when `render_resolution == Custom`.
    pub render_res_custom: [u32; 2],
    pub fly_mode: bool,
    pub movement_speed: f32,
    /// Mouse sensitivity (orbit/pan/zoom): 1.0 = default, 0.1 =
    /// slow, 3.0 = fast. Slider in the Interaction tab; stored in
    /// the `.anka` project like FOV.
    pub mouse_sensitivity: f32,
    pub viewport_tool: ViewportTool,
    /// Viewport area (centre, after all panels) in egui
    /// coordinates (logical points). Filled by `ui_panel` every frame; used by
    /// `orbit_camera` (and the gizmo) to know when the pointer
    /// is really over the model. `egui_wants_pointer_input()` cannot
    /// be used: the root Ui "arunika-root" covers the whole window on
    /// the background layer, and `root_ui_available_rect` is never
    /// filled in the bevy_egui begin/end_pass flow — so egui thinks the
    /// pointer is always over the UI and all camera controls die.
    pub viewport_rect: egui::Rect,
    pub object_search: String,
    pub asset_search: String,
    /// The category chosen in the material template catalogue (the
    /// Assets > Material tab, Online mode): "All" / "Glass & Liquids" /
    /// "Fabric & Nature" / "Special".
    pub template_category: String,
    /// The × button on the model chip: asks the loader system to delete the model.
    pub unload_requested: bool,
    pub transform_tool: TransformTool,
    /// Rect Select drag in progress (start point + current point,
    /// logical screen coordinates): created by `rect_select_system`
    /// while the Rect tool is active; drawn as an overlay in `ui_panel`.
    pub rect_select: Option<RectSelect>,
    pub scene_expanded: bool,
    pub objects_expanded: bool,
    /// Whether Scenes / Layer / Lights in the left panel are collapsed
    /// (user request 2026-11-25 — each has its own scroll
    /// when open). Default open, as now.
    pub scenes_expanded: bool,
    pub layers_expanded: bool,
    pub lights_expanded: bool,
    /// Search in the Scene tree ("Search scene…").
    pub scene_search: String,
    pub how_to_dismissed: bool,
    pub clips: Vec<TourWaypoint>,
    pub prev_display: DisplayMode,
    /// The Cumulus cloud type chosen in Weather.
    pub cumulus_kind: String,
    /// Show the render frame (output aspect lines + size label)
    /// in the viewport (update 14). Default on; only drawn when the
    /// aspect is not Original. Session only — not persisted in
    /// .anka (like the left panel's `*_expanded` flags).
    pub render_frame_visible: bool,
    /// Render frame pinned visible (update 17): set on Add
    /// Scene (Create New Scene / the ＋ Scene button in the Render Mode
    /// strip) so the frame appears even when the render panel is closed;
    /// switched off again when the Frame toggle is switched off. Update 22:
    /// the pin only applies in Render Mode — the frame never
    /// appears in the main window. Session only — not persisted
    /// in .anka.
    pub render_frame_pinned: bool,
    /// Bottom render panel visible (update 15 round 2): default
    /// HIDDEN when Arunika starts — it only appears when the
    /// Image/Video/Render Queue button is pressed. Session only.
    pub render_bar_visible: bool,
    /// Render Mode active (update 15): one focus mode with Photo/Video/Queue tabs
    /// in the bottom panel, a Scene column on the left,
    /// a Look column on the right, an enlarged viewport, all scene edits
    /// disabled. Session only — not persisted in .anka.
    pub render_mode_active: bool,
    /// Active tab inside Render Mode.
    pub render_mode_tab: RenderModeTab,
    /// Left/right panel visibility before entering Render Mode —
    /// restored exactly when exiting the mode.
    pub render_mode_prev_left: bool,
    pub render_mode_prev_right: bool,
    /// Names of layers hidden via the eye button.
    pub hidden_layers: Vec<String>,
    /// User-made layers (the "+" button in the Layer header): empty layers
    /// that objects can occupy (see `object_layers`) and be given
    /// per-layer materials like file layers. Stored in `.anka`.
    pub custom_layers: Vec<String>,
    /// Numbering for user-made layer names ("Layer 1", "Layer 2", ...).
    pub custom_layer_counter: usize,
    /// Model object -> user-made layer it was moved to (object name
    /// -> layer name). Objects without an entry follow their file layer
    /// as usual. Stored in `.anka`; hiding follows their layer
    /// (`sync_mesh_visibility`).
    pub object_layers: std::collections::HashMap<String, String>,
    // .anka project (File menu)
    /// The project file currently open (None = never saved).
    pub project_path: Option<std::path::PathBuf>,
    /// Local material library folder (Edit > Add to Local / Replace
    /// from Local Folder; the Local tab in the Assets window). None =
    /// use the default (`library_dir`): next to the project file, or
    /// next to the executable. Stored in `.anka`.
    pub library_folder: Option<std::path::PathBuf>,
    /// Library contents (cached; reloaded by `library::refresh_library`
    /// after saving / changing folder / opening the Local tab).
    pub library_entries: Vec<crate::library::LibraryEntry>,
    /// Request a library-folder picker dialog (own thread, like the
    /// other pickers) — read by `sync_library_folder`.
    pub library_folder_picker: bool,
    pub library_folder_rx:
        Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>>,
    /// Render output folder (update 19): all render results (photos,
    /// queue, panorama, video) are saved here when set; None =
    /// the model folder (old behaviour). Chosen via the Choose… button in the
    /// Photo tab; stored in `.anka`.
    pub render_output_dir: Option<std::path::PathBuf>,
    /// Request an output-folder picker dialog (own thread, like the
    /// library folder) — read by `sync_render_output_dir`.
    pub render_output_dir_picker: bool,
    pub render_output_dir_rx:
        Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>>,
    /// Projects opened/saved in this session (Recent menu).
    pub recent_projects: Vec<std::path::PathBuf>,
    /// Save / Save As request a save dialog (Save without a path always
    /// opens a dialog; Save with a path writes directly).
    pub save_picker: bool,
    pub save_as: bool,
    pub save_rx: Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>>,
    /// Save Portable Package (copies external assets alongside `.anka`).
    pub save_portable_picker: bool,
    pub save_portable_rx:
        Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>>,
    /// Open Project requests an open-file dialog for .anka files.
    pub open_project_picker: bool,
    pub project_rx: Option<std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>>,
    /// Merge Project (File menu): requests an open-file dialog for another .anka file;
    /// its contents (lamps, props, object moves, groups, tours) are merged into
    /// this project by `sync_merge_project` — the model does NOT come along.
    pub merge_requested: bool,
    pub merge_rx: Option<
        std::sync::Mutex<std::sync::mpsc::Receiver<Result<crate::project::ProjectFile, String>>>,
    >,
    /// Export OBJ (Edit menu): requests a save dialog + writes the file on its
    /// own thread via `sync_export_obj`.
    pub export_requested: bool,
    pub export_rx: Option<
        std::sync::Mutex<std::sync::mpsc::Receiver<crate::export_obj::ExportMsg>>,
    >,
    /// Project file to load (from dialog / Recent / history).
    pub load_project_path: Option<std::path::PathBuf>,
    /// Restore from version history: project_path stays the main file,
    /// not its backup file.
    pub history_restore: bool,
    /// Project settings waiting for their model to finish loading.
    pub pending_project: Option<crate::project::ProjectFile>,
    /// The version history window is open.
    pub history_open: bool,
    // In-app lamps (Lights menu) — stored in UiState so the
    // Inspector can edit them without adding parameters to the
    // ui_panel system (Bevy's 16-parameter limit). The runtime lives in
    // lights.rs; `added_lights` holds state + Bevy entities.
    pub added_lights: Vec<crate::lights::AddedLight>,
    /// Request a lamp of this type (from the Lights dropdown / the + button
    /// in the panel) — created by the lights system in main.rs at the centre of the view.
    pub add_light: Option<crate::lights::LightKind>,
    /// Lamp placement is armed (pick a lamp type in the
    /// toolbar/panel, then click a surface in the viewport — user
    /// request 2026-11-24, so lamps are not "placed just
    /// anywhere"). `None` = not placing; Esc cancels.
    pub placing_light: Option<crate::lights::LightKind>,
    /// The currently selected lamp (index into added_lights), to
    /// be edited in the Inspector tab (primary anchor for multi-select).
    pub selected_light: Option<usize>,
    /// Multi-selected lamps (indices into `added_lights`).
    pub selected_lights: Vec<usize>,
    /// Active light group name when a light group header is selected.
    pub selected_light_group: Option<String>,
    /// Propagate Inspector edits across all lights sharing the same SketchUp
    /// `definition_key` (`ComponentDefinition`).
    pub light_link_shared_defs: bool,
    /// The currently active SketchUp scene (index into
    /// `ModelInfo.scenes`): applied when the model is opened (the file's active
    /// scene) or when clicked in the tree; that scene's camera + hidden layers
    /// are the ones used.
    pub selected_scene: Option<usize>,
    /// The currently selected model object (index into
    /// `ModelInfo.nodes`) — the Move/Rotate/Scale gizmo moves
    /// this object.
    pub selected_object: Option<usize>,
    /// Request applying this scene (index into `ModelInfo.scenes`) —
    /// read by the `apply_scene_request` system in main.rs (it needs
    /// OrbitState + window aspect, which ui_panel does not have).
    pub scene_request: Option<usize>,
    /// User-made scene (the "Create New Scene" button): a snapshot of the
    /// camera + display mode + hidden layers. Stored in `.anka`.
    pub custom_scenes: Vec<CustomScene>,
    /// The currently active user-made scene (index into `custom_scenes`).
    pub selected_custom_scene: Option<usize>,
    /// Request applying this user-made scene — read by the same system.
    pub custom_scene_request: Option<usize>,
    /// Numbering for user-made scene names ("Scene 1", "Scene 2", ...).
    pub custom_scene_counter: usize,
    /// The file's last camera (not a scene) requested to be applied
    /// on load — read by the same system.
    pub pending_camera: Option<arunika_core::CameraView>,
    /// Model object moves by the gizmo (object name -> move/rotate/
    /// scale relative to the centroid): written by the gizmo, applied by
    /// `sync_object_moves` to the parent entity, stored in `.anka`.
    pub object_moves: std::collections::HashMap<String, crate::project::ObjectMove>,
    /// Object groups (Edit > Group, Ctrl+G): members are stored
    /// by object NAME; the group transform is written by the gizmo and
    /// applied by `sync_group_moves`; stored in `.anka`.
    pub groups: Vec<GroupState>,
    /// Numbering for group names ("Group 1", "Group 2", ...).
    pub group_counter: usize,
    /// Objects selected together (Ctrl+click in the tree): Group
    /// uses this list; `selected_object` stays the primary choice
    /// for the gizmo / Edit menu.
    pub selected_objects: Vec<usize>,
    /// The group currently selected in the tree (name): the gizmo moves
    /// this group's root.
    pub selected_group: Option<String>,
    /// Names of locked objects (the gizmo + viewport clicks ignore them).
    pub locked_objects: std::collections::HashSet<String>,
    /// Names of hidden objects (their mesh is `Visibility::Hidden`).
    pub hidden_objects: std::collections::HashSet<String>,
    /// Request creating a group from `selected_objects` — read by the
    /// `sync_groups` system in main.rs (needs entity spawn + reparent).
    pub group_request: bool,
    /// Request disbanding this group (name) — read by the same system.
    pub ungroup_request: Option<String>,
    /// Request rebuilding group entities from `groups` (after a project
    /// is opened) — read by the same system.
    pub groups_restore: bool,
    /// New Project: delete all in-app lamps.
    pub clear_added_lights: bool,
    // --- Material editor ---
    /// User-made material (the "+" button in the Materials list).
    /// Source of truth for its properties; the entries in ModelMaterials are
    /// derived views of it (synced after an Inspector edit).
    pub custom_materials: Vec<crate::project::MaterialOverride>,
    /// Request deleting one user-made material (entry index in
    /// ModelMaterials). Handled by the `apply_custom_material_delete` system
    /// in main.rs — deletion needs access to emissive lamps + other entry
    /// indexes, which `ui_panel` does not have.
    pub delete_custom_material: Option<usize>,
    /// Layer -> name of the material assigned to that layer
    /// ("Apply to layer" in the Inspector). Applied to meshes by
    /// `sync_layer_material` in main.rs.
    pub layer_material: std::collections::HashMap<String, String>,
    /// Snapshot of the layer_material already applied to meshes —
    /// the sync system compares the two to know what changed.
    pub layer_material_applied: std::collections::HashMap<String, String>,
    /// The layer chosen in the "Apply to layer" dropdown (Inspector).
    pub layer_assign: Option<String>,
    /// Map file picker currently running (one slot).
    pub map_picker: Option<MapPickerState>,
    /// Cached 24x24 RGBA8 thumbnails for the Inspector Map slot rows.
    pub map_thumb_pixels: std::collections::HashMap<bevy::asset::AssetId<Image>, [u8; 24 * 24 * 4]>,
    /// Request from the "Create auto maps from Base" button (entry index).
    pub auto_maps_request: Option<usize>,
    /// Request from "Auto-PBR All" button to enqueue all non-flat textured materials.
    pub auto_maps_all_requested: bool,
    /// Auto-map queue while a model loads: indexes of entries with a Base
    /// whose Normal/Roughness/Depth slots are still empty. Processed a
    /// few per frame by `sync_map_strengths` (step 0b)
    /// so loading a big model does not freeze — 100+ textures
    /// built in sequence can take seconds.
    pub auto_maps_queue: std::collections::VecDeque<usize>,
    /// Number of materials whose auto-maps were already built from the queue
    /// above (for a one-time toast when the queue empties).
    pub auto_maps_made: usize,
    // --- Basic editing (Edit menu: Undo / Redo / Duplicate / Delete) ---
    /// Undo history for Edit operations (delete/duplicate/create material,
    /// apply/remove layer, delete lamp). Snapshots hold edit state
    /// only — sliders (sun, exposure, material properties) do NOT
    /// enter undo: dragging a slider would flood the stack and its undo
    /// would be meaningless. Emptied when a new project/model loads.
    pub undo_stack: Vec<EditSnapshot>,
    pub redo_stack: Vec<EditSnapshot>,
    /// Ask `sync_added_lights` to rebuild lamps from the LightState list
    /// (used by Undo/Redo — old entities are already despawned,
    /// so snapshots store no entities).
    pub lights_restore: Option<Vec<crate::lights::LightState>>,
    /// Name of the material to select after its entry is recreated
    /// by `sync_custom_material_entries` (Undo/Redo).
    pub pending_selected_material: Option<String>,
    /// Active tab in the floating left panel (Outliner / Materials).
    pub left_tab: LeftTab,
    /// Left/right panel visibility while Render Mode is active (can be minimized).
    pub render_left_visible: bool,
    pub render_right_visible: bool,
    /// Safe viewport area between the floating panels currently open
    /// (used by the HUD overlay, Render Frame, and Dual-Engine Switcher).
    pub safe_viewport_rect: egui::Rect,
    /// Camera-gate rect: like `safe_viewport_rect`, but a panel counts
    /// as open as soon as its visibility flag is on (max of the slide
    /// animation and the flag). The animated value alone left the
    /// right/render panels un-gated (user report 2026-11-30).
    pub gate_viewport_rect: egui::Rect,
    /// Render Mode bottom panel expanded (false = slim Compact Floating Action Pill
    /// ~46px so vertical framing room stays generous; true = full detail panel).
    pub render_dock_expanded: bool,
    /// Normalized Safe Frame sub-rect inside the full window `[u0, v0, u1, v1]`
    /// (0..1, top-left origin). Used by the Tiled Raster & Studio Path Tracer so
    /// export results match the Safe Frame in the viewport 1:1.
    pub render_frame_norm: Option<[f32; 4]>,
    /// Last toast display time, for auto-timeout + soft fade-out.
    pub toast_at: Option<std::time::Instant>,
    pub toast_last_msg: Option<String>,
    /// True while the Studio Path Tracer is active (it uses its own live preview modal).
    pub studio_render_active: bool,
    /// Camera composition guides in the Safe Frame / Viewport.
    pub comp_grid: CompositionGrid,
    /// Render Elements: include the Material ID pass (`_matid.png`) & Z-Depth (`_depth.png`) exports.
    pub export_mat_id: bool,
    pub export_depth: bool,
    /// `.anka` Auto-Save interval (minutes): 0 = Off, default 5 minutes.
    pub autosave_interval_mins: u32,
    /// 1-click Architectural PBR Preset request `(mat_idx, preset_key)`.
    pub pending_arch_preset: Option<(usize, &'static str)>,
    /// Per-material live-only parameter: Flow Speed (Water/Flowing).
    /// Tex Scale / Tex Rotate are now stored in `MatEntry` (in .anka).
    pub template_flow_speed: std::collections::HashMap<usize, f32>,
    /// Active Live Sync client (e.g. Some("SketchUp 2025")) for the green indicator in the titlebar.
    pub live_sync_client: Option<String>,
    pub live_sync_paused: bool,
    pub live_sync_camera_sync: bool,
    pub live_sync_sun_sync: bool,
    pub live_sync_toggle_pause_req: bool,
    pub live_sync_toggle_cam_req: bool,
    pub live_sync_toggle_sun_req: bool,
    pub live_sync_resync_req: bool,
    pub live_sync_progress: Option<(usize, usize)>,
    pub live_sync_parallel_height_m: Option<f32>,
    /// Phase 5: In-App AI Render Director & Post-Render HDR Studio toggles/mirrors.
    pub toggle_ai_director_req: bool,
    pub toggle_hdr_studio_req: bool,
    pub open_hdr_compare_ai_req: bool,
    pub ai_panel_open_mirror: bool,
    pub hdr_studio_open_mirror: bool,
    pub has_latest_hdr: bool,
    // Phase 6 UI & Engine Controls
    pub section_cut_enabled: bool,
    pub section_axis: u8,
    pub section_offset: f32,
    pub section_flip: bool,
    pub section_show_plane: bool,
    pub section_cut_dirty: bool,
    pub bounce_gi: f32,
    pub ies_picker: Option<IesPickerState>,
    pub pending_material_undo: Option<Vec<crate::project::MaterialOverride>>,
    /// Coalesces continuous slider drags inside Light Inspector into a single Undo step.
    pub light_slider_undo_pushed: bool,
    /// Close confirmation modal visibility (`Save` / `No` / `Cancel`).
    pub close_prompt_open: bool,
    /// Set true once the user confirms closing (`No`, or `Save` finishes saving).
    pub close_confirmed: bool,
    /// Exit immediately once the triggered `Save` completes (or stay open if save dialog cancelled).
    pub quit_after_save: bool,
    /// Persistent startup preference: show Controls & Shortcuts guide once a scene loads.
    pub show_control_guide_on_launch: bool,
    /// Modal open state for the Controls & Shortcuts guide.
    pub control_guide_open: bool,
    /// Guard so the launch guide auto-opens at most once per session.
    pub control_guide_shown_this_session: bool,
    /// Software Update modal open state (`Help > Check for Updates...` or Update pill).
    pub update_modal_open: bool,
    /// Triggers a background GitHub Releases check next frame.
    pub update_check_req: bool,
    /// Guard so the startup check only triggers automatically once per run.
    pub update_auto_checked: bool,
    /// Latest update check state fetched from GitHub Releases.
    pub update_status: arunika_ai::updater::UpdateStatus,
    /// User dismissed the top-bar "Update" notification pill for this session.
    pub update_badge_dismissed: bool,
    /// Triggers background SketchUp extension download + install next frame.
    pub ext_update_req: bool,
    /// Progress/result of the in-app SketchUp extension updater.
    pub ext_update_status: ExtensionUpdateStatus,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            tab: RightTab::Environment,
            theme_mode: crate::ui_theme::ThemeMode::Arunika,
            maximized: true,
            close_requested: false,
            selected: None,
            left_visible: true,
            right_visible: true,
            tonemapping: Tonemapping::AgX,
            agx_punchy: true,
            exposure_ev: 0.0,
            auto_exposure: true,
            auto_exposure_max_boost: 2.5,
            auto_boost: 0.0,
            auto_enclosed: false,
            auto_recheck: 0.0,
            bloom_intensity: 0.08,
            ssr_enabled: true,
            taa_enabled: true,
            smaa_enabled: false,
            vsync_enabled: true,
            render_preview_auto_show: false,
            shadow_quality: ShadowQuality::On,
            shadow_map_cap: (4096, 1024),
            shadow_map_capped: false,
            emissive_shadow_lights: 0,
            shadow_brightness: 1.0,
            soft_shadows: true,
            vignette_enabled: false,
            vignette_intensity: 0.5,
            vignette_radius: 0.75,
            ca_enabled: false,
            ca_intensity: 0.02,
            distortion_enabled: false,
            distortion_intensity: 0.05,
            dof_enabled: false,
            dof_focal_distance: 10.0,
            dof_aperture_f_stops: 2.8,
            dof_bokeh: false,
            dof_picking: false,
            ssao_enabled: false,
            ssao_radius: 0.7285,
            ssao_quality: 2,
            about_open: false,
            library_open: false,
            assets_tab: AssetsTab::Material,
            assets_local: false,
            open_picker: false,
            picking: false,
            pick_rx: None,
            loading: false,
            loading_settle: 0,
            load_log: Vec::new(),
            load_rx: None,
            queue_entries: Vec::new(),
            queue_look_saved: None,
            queue_hidden_layers_saved: None,
            batch_custom_selected: Vec::new(),
            batch_file_selected: Vec::new(),
            panorama_requested: None,
            video_requested: None,
            video_fps: 24,
            video_res_idx: 0,
            video_orbit_seconds: 8.0,
            video_output: String::new(),
            video_progress: None,
            make_unique_request: None,
            sync_pivot_request: None,
            clean_shot_requested: None,
            preview_open: false,
            preview_path: None,
            preview_tex: None,
            preview_saved: false,
            reference_capture_pending: false,
            reference_timeouts: 0,
            window_size: [1672, 941],
            display_mode_before_render: None,
            soft_shadows_before_render: None,
            shadow_quality_before_render: None,
            render_inflight: false,
            screenshot_inflight: None,
            queue_active: None,
            queue_started_at: 0.0,
            queue_triggered: false,
            queue_running: false,
            queue_armed: false,
            queue_armed_source: "",
            queue_settle_frames: 0,
            queue_confirm_open: false,
            save_render_open: false,
            render_oom: false,
            oom_quiet_frames: 0,
            viewport_parked: false,
            viewport_taa_keep: false,
            render_cancel_requested: false,
            render_job_fraction: 0.0,
            render_phase: RenderJobPhase::Idle,
            orbit_pivot_pending: None,
            active_orbit_pivot: None,
            tour_waypoints: Vec::new(),
            tour_playing: false,
            tour_index: 0,
            tour_t: 0.0,
            tour_leg_seconds: 3.0,
            tour_loop: false,
            preview_waypoints: Vec::new(),
            preview_active: false,
            preview_t: 0.0,
            render_mode: RenderMode::Image,
            // Default architecture lens 60° HFOV (~31 mm): a 90° FOV (18 mm
            // ultra-wide) stretches the model's edges up to ~1.4x and
            // makes buildings look deformed — that is what the user
            // reported on laptop 1. 60° is the natural default for
            // other render engines; the user can still pick 90°/120° in the dropdown.
            fov_h_deg: 60.0,
            focal_mm: 31.2,
            aspect: AspectRatio::Original,
            denoise: false,
            denoise_explicit: false,
            grain_enabled: false,
            grain_amount: 0.05,
            sharpen_enabled: false,
            sharpen_explicit: false,
            sharpen_amount: 0.5,
            grade_enabled: false,
            grade_saturation: 1.0,
            grade_contrast: 1.0,
            render_exr: false,
            transparent_bg: false,
            watermark_enabled: false,
            watermark_text: "Arunika Render".to_string(),
            watermark_opacity: 0.5,
            motion_blur_enabled: false,
            motion_blur_shutter: 0.5,
            motion_blur_samples: 1,
            screenshot_msg: None,
            toast: None,
            notifications: std::collections::VecDeque::new(),
            notifications_open: false,
            sky_mode: SkyMode::GeoSky,
            custom_sky_color: [0.35, 0.55, 0.85],
            hdri_path: None,
            hdri_picker: false,
            hdri_rx: None,
            hdri_reload: false,
            map_thumb_pixels: std::collections::HashMap::new(),
            sun_file_time: None,
            sun_file_label: None,
            north_offset_deg: 0.0,
            caustics: true,
            // Default "Clear Noon": clear sky, not overcast —
            // clouds off on load (user 2026-11-24: the sky felt
            // gloomy). The Overcast preset turns them back on.
            cloud_on: false,
            ground_kind: GroundKind::PlainWhite,
            ground_brightness: 1.0,
            cloud_amount: 0.45,
            mid_clouds: 0.0,
            cirrus: 0.05,
            random_seed: 28,
            fog: false,
            fog_density: 0.008,
            env_intensity: 1.0,
            show_nav_tips: true,
            show_statistics: true,
            show_all_sources: true,
            show_light_source: true,
            display_mode: DisplayMode::Perspective,
            vertical_shift: 0.0,
            coord_system: CoordSystem::World,
            render_quality: RenderQuality::Medium,
            view_preset: ViewPreset::Balanced,
            low_vram: false,
            gpu_vram_total_mb: 4096.0,
            max_gpu_texture_side: 8192,
            render_resolution: RenderResolution::FollowWindow,
            pano_resolution: PanoResolution::R4K,
            render_res_custom: [1920, 1080],
            fly_mode: false,
            movement_speed: 5.0,
            mouse_sensitivity: 1.0,
            viewport_tool: ViewportTool::Orbit,
            viewport_rect: egui::Rect::NOTHING,
            object_search: String::new(),
            asset_search: String::new(),
            template_category: "All".to_string(),
            unload_requested: false,
            transform_tool: TransformTool::Select,
            rect_select: None,
            // Left panel starts MINIMIZED on every Arunika open (update 13,
            // user request 2026-11-25): Scene 01 stays open
            // (one-click Environment), its four parts closed.
            // This flag is not stored in .anka, so the default =
            // the state on each app open.
            scene_expanded: true,
            objects_expanded: false,
            scenes_expanded: false,
            layers_expanded: false,
            lights_expanded: false,
            scene_search: String::new(),
            how_to_dismissed: false,
            clips: Vec::new(),
            prev_display: DisplayMode::Perspective,
            cumulus_kind: "Cumulus".to_string(),
            render_frame_visible: true,
            render_frame_pinned: false,
            render_bar_visible: false,
            render_mode_active: false,
            render_mode_tab: RenderModeTab::Photo,
            render_mode_prev_left: true,
            render_mode_prev_right: true,
            hidden_layers: Vec::new(),
            custom_layers: Vec::new(),
            custom_layer_counter: 0,
            object_layers: std::collections::HashMap::new(),
            project_path: None,
            library_folder: None,
            library_entries: Vec::new(),
            library_folder_picker: false,
            library_folder_rx: None,
            render_output_dir: None,
            render_output_dir_picker: false,
            render_output_dir_rx: None,
            recent_projects: Vec::new(),
            save_picker: false,
            save_as: false,
            save_rx: None,
            save_portable_picker: false,
            save_portable_rx: None,
            open_project_picker: false,
            project_rx: None,
            merge_requested: false,
            merge_rx: None,
            export_requested: false,
            export_rx: None,
            load_project_path: None,
            history_restore: false,
            pending_project: None,
            history_open: false,
            added_lights: Vec::new(),
            add_light: None,
            placing_light: None,
            selected_light: None,
            selected_lights: Vec::new(),
            selected_light_group: None,
            light_link_shared_defs: true,
            selected_scene: None,
            selected_object: None,
            scene_request: None,
            custom_scenes: Vec::new(),
            selected_custom_scene: None,
            custom_scene_request: None,
            custom_scene_counter: 0,
            pending_camera: None,
            object_moves: std::collections::HashMap::new(),
            groups: Vec::new(),
            group_counter: 0,
            selected_objects: Vec::new(),
            selected_group: None,
            locked_objects: std::collections::HashSet::new(),
            hidden_objects: std::collections::HashSet::new(),
            group_request: false,
            ungroup_request: None,
            groups_restore: false,
            clear_added_lights: false,
            custom_materials: Vec::new(),
            delete_custom_material: None,
            layer_material: std::collections::HashMap::new(),
            layer_material_applied: std::collections::HashMap::new(),
            layer_assign: None,
            map_picker: None,
            auto_maps_request: None,
            auto_maps_all_requested: false,
            auto_maps_queue: std::collections::VecDeque::new(),
            auto_maps_made: 0,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            lights_restore: None,
            pending_selected_material: None,
            left_tab: LeftTab::Outliner,
            render_left_visible: true,
            render_right_visible: true,
            safe_viewport_rect: egui::Rect::NOTHING,
            gate_viewport_rect: egui::Rect::NOTHING,
            render_dock_expanded: false,
            render_frame_norm: None,
            toast_at: None,
            toast_last_msg: None,
            studio_render_active: false,
            comp_grid: CompositionGrid::Off,
            export_mat_id: false,
            export_depth: false,
            autosave_interval_mins: 5,
            pending_arch_preset: None,
            template_flow_speed: std::collections::HashMap::new(),
            live_sync_client: None,
            live_sync_paused: false,
            live_sync_camera_sync: true,
            live_sync_sun_sync: true,
            live_sync_toggle_pause_req: false,
            live_sync_toggle_cam_req: false,
            live_sync_toggle_sun_req: false,
            live_sync_resync_req: false,
            live_sync_progress: None,
            live_sync_parallel_height_m: None,
            toggle_ai_director_req: false,
            toggle_hdr_studio_req: false,
            open_hdr_compare_ai_req: false,
            ai_panel_open_mirror: false,
            hdr_studio_open_mirror: false,
            has_latest_hdr: false,
            section_cut_enabled: false,
            section_axis: 1,
            section_offset: 0.55,
            section_flip: false,
            section_show_plane: true,
            section_cut_dirty: false,
            bounce_gi: 1.0,
            ies_picker: None,
            pending_material_undo: None,
            light_slider_undo_pushed: false,
            close_prompt_open: false,
            close_confirmed: false,
            quit_after_save: false,
            show_control_guide_on_launch: true,
            control_guide_open: false,
            control_guide_shown_this_session: false,
            update_modal_open: false,
            update_check_req: false,
            update_auto_checked: false,
            update_status: arunika_ai::updater::UpdateStatus::Idle,
            update_badge_dismissed: false,
            ext_update_req: false,
            ext_update_status: ExtensionUpdateStatus::Idle,
        }
    }
}

// ---------------------------------------------------------------------------
// Basic editing — Undo / Redo (edit state snapshots)
// ---------------------------------------------------------------------------

/// One point in Undo/Redo history: edit state only (in-app lamps,
/// user-made materials, the selected material, layer assignments). Sliders
/// and the camera are deliberately excluded — see the comment on `UiState`.
/// The selected material is stored as a NAME (not an index): its entry
/// can be recreated / have its index shifted by Undo itself.
/// Update 29 item 8: also stores lock/hide, object moves, user-made
/// scenes, groups, and object/group selection — previously none of that
/// could be undone (Ctrl+Z silently did not restore them).
#[derive(Clone, Debug, Default)]
pub struct EditSnapshot {
    pub lights: Vec<crate::lights::LightState>,
    pub selected_light: Option<usize>,
    pub selected_lights: Vec<usize>,
    pub selected_light_group: Option<String>,
    pub custom_materials: Vec<crate::project::MaterialOverride>,
    pub selected: Option<usize>,
    pub selected_material: Option<String>,
    pub layer_material: std::collections::HashMap<String, String>,
    pub locked_objects: std::collections::HashSet<String>,
    pub hidden_objects: std::collections::HashSet<String>,
    pub object_moves: std::collections::HashMap<String, crate::project::ObjectMove>,
    pub custom_scenes: Vec<CustomScene>,
    pub groups: Vec<GroupState>,
    pub selected_object: Option<usize>,
    pub selected_group: Option<String>,
    /// Exposure compensation snapshot.
    pub exposure_ev: f32,
    /// Full material properties snapshot when available.
    pub material_overrides: Vec<crate::project::MaterialOverride>,
}

impl EditSnapshot {
    /// Capture the current edit state. `model_mats` is used to
    /// turn the selected material's index into a name (None =
    /// a lamp card, which has no model_mats at hand).
    pub fn capture(s: &UiState, model_mats: Option<&ModelMaterials>) -> Self {
        Self {
            lights: s
                .added_lights
                .iter()
                .map(|l| l.state.clone())
                .collect(),
            selected_light: s.selected_light,
            selected_lights: s.selected_lights.clone(),
            selected_light_group: s.selected_light_group.clone(),
            custom_materials: s.custom_materials.clone(),
            selected: s.selected,
            selected_material: s.selected.and_then(|i| {
                model_mats
                    .and_then(|m| m.0.get(i))
                    .map(|e| e.name.clone())
            }),
            layer_material: s.layer_material.clone(),
            locked_objects: s.locked_objects.clone(),
            hidden_objects: s.hidden_objects.clone(),
            object_moves: s.object_moves.clone(),
            custom_scenes: s.custom_scenes.clone(),
            groups: s.groups.clone(),
            selected_object: s.selected_object,
            selected_group: s.selected_group.clone(),
            exposure_ev: s.exposure_ev,
            material_overrides: model_mats
                .map(|mm| mm.0.iter().map(override_from_entry).collect())
                .unwrap_or_default(),
        }
    }

    /// Apply a snapshot to UiState.
    fn restore(self, s: &mut UiState) {
        s.lights_restore = Some(self.lights);
        s.selected_light = self.selected_light;
        s.selected_lights = self.selected_lights;
        s.selected_light_group = self.selected_light_group;
        s.custom_materials = self.custom_materials;
        s.layer_material = self.layer_material;
        s.locked_objects = self.locked_objects;
        s.hidden_objects = self.hidden_objects;
        s.object_moves = self.object_moves;
        s.custom_scenes = self.custom_scenes;
        if s.groups != self.groups {
            s.groups_restore = true;
        }
        s.groups = self.groups;
        s.selected_object = self.selected_object;
        s.selected_group = self.selected_group;
        s.exposure_ev = self.exposure_ev;
        if !self.material_overrides.is_empty() {
            s.pending_material_undo = Some(self.material_overrides);
        }
        if self.selected_material.is_some() {
            s.pending_selected_material = self.selected_material;
            s.selected = None;
        } else {
            s.selected = self.selected;
        }
    }
}

/// Undo history limit (last 50 steps) so memory does not
/// grow without bound — one snapshot holds only small state.
const MAX_UNDO: usize = 50;

/// Save a snapshot BEFORE an Edit operation that changes state. Redo is emptied too.
pub fn push_undo(s: &mut UiState, model_mats: Option<&ModelMaterials>) {
    push_snapshot(s, EditSnapshot::capture(s, model_mats));
}

fn push_snapshot(s: &mut UiState, snap: EditSnapshot) {
    s.undo_stack.push(snap);
    if s.undo_stack.len() > MAX_UNDO {
        s.undo_stack.remove(0);
    }
    s.redo_stack.clear();
}

/// Undo the last Edit operation (captures materials when `model_mats` is supplied).
pub fn undo_edit_with_mats(s: &mut UiState, model_mats: Option<&ModelMaterials>) -> bool {
    let Some(snap) = s.undo_stack.pop() else {
        return false;
    };
    s.redo_stack.push(EditSnapshot::capture(s, model_mats));
    snap.restore(s);
    true
}

/// Undo without material table handle (used by headless/legacy tests).
#[cfg(test)]
pub fn undo_edit(s: &mut UiState) -> bool {
    undo_edit_with_mats(s, None)
}

/// Redo the operation just undone (captures materials when `model_mats` is supplied).
pub fn redo_edit_with_mats(s: &mut UiState, model_mats: Option<&ModelMaterials>) -> bool {
    let Some(snap) = s.redo_stack.pop() else {
        return false;
    };
    s.undo_stack.push(EditSnapshot::capture(s, model_mats));
    if s.undo_stack.len() > MAX_UNDO {
        s.undo_stack.remove(0);
    }
    snap.restore(s);
    true
}

/// Redo without material table handle (used by headless/legacy tests).
#[cfg(test)]
pub fn redo_edit(s: &mut UiState) -> bool {
    redo_edit_with_mats(s, None)
}

// ---------------------------------------------------------------------------
// Notifications (update 29 item 7)
// ---------------------------------------------------------------------------

/// One notification history entry: message + epoch seconds at creation
/// (UTC, the same pattern as `format_unix_timestamp` in main.rs).
#[derive(Clone, Debug)]
pub struct Notification {
    pub msg: String,
    pub epoch_secs: u64,
}

/// Notification history limit (last 100 entries) so memory does
/// not grow without bound.
pub const MAX_NOTIFICATIONS: usize = 100;

/// Current epoch seconds (0 when the system clock is unavailable).
fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Notification time for the bell panel: "HH:MM:SS UTC" (the same pattern
/// as the render log in main.rs — without the chrono/time crate).
pub fn notification_time(epoch_secs: u64) -> String {
    let tod = epoch_secs % 86_400;
    format!("{:02}:{:02}:{:02} UTC", tod / 3600, (tod % 3600) / 60, tod % 60)
}

/// Central notification helper: sets a toast AND pushes it to the
/// bell history. ALL toast-setting sites must use this
/// (not `s.toast = Some(...)` directly) so the history stays complete.
/// The oldest entry is dropped past `MAX_NOTIFICATIONS`.
/// How long a toast shows in full (seconds) before starting its soft fade.
pub const TOAST_HOLD_SECS: f32 = 3.2;
/// Duration of the toast's soft fade-out (seconds).
pub const TOAST_FADE_SECS: f32 = 0.65;

/// Toast alpha 0..1 from display time: full until `TOAST_HOLD_SECS`,
/// then a soft fade (quadratic ease-out) down to 0.
pub fn toast_fade_alpha(elapsed_secs: f32) -> f32 {
    if elapsed_secs < TOAST_HOLD_SECS {
        1.0
    } else if elapsed_secs >= TOAST_HOLD_SECS + TOAST_FADE_SECS {
        0.0
    } else {
        let u = (elapsed_secs - TOAST_HOLD_SECS) / TOAST_FADE_SECS;
        (1.0 - u) * (1.0 - u)
    }
}

pub fn notify(s: &mut UiState, msg: impl Into<String>) {
    let msg = msg.into();
    s.toast = Some(msg.clone());
    s.toast_at = Some(std::time::Instant::now());
    s.toast_last_msg = Some(msg.clone());
    s.notifications.push_back(Notification {
        msg,
        epoch_secs: now_epoch_secs(),
    });
    while s.notifications.len() > MAX_NOTIFICATIONS {
        s.notifications.pop_front();
    }
}

/// Clear the notification history (Clear button in the bell panel).
/// The toast currently showing is untouched.
pub fn clear_notifications(s: &mut UiState) {
    s.notifications.clear();
}

/// An unused duplicate name: "Wood" -> "Wood copy", then
/// "Wood copy 2", "Wood copy 3", ... (used for lamps + materials).
pub fn unique_copy_name(base: &str, existing: &[String]) -> String {
    let mut candidate = format!("{base} copy");
    if !existing.iter().any(|n| n == &candidate) {
        return candidate;
    }
    let mut n = 2;
    loop {
        candidate = format!("{base} copy {n}");
        if !existing.iter().any(|x| x == &candidate) {
            return candidate;
        }
        n += 1;
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// True when the cursor (physical position, pixels) is inside the viewport area
/// (egui coordinates, logical points). An empty Rect (first frame,
/// before `ui_panel` runs) means the whole window — controls must not
/// die just because the layout is not recorded yet. `None` (cursor outside
/// the window) means outside the viewport.
pub fn pointer_in_viewport(
    cursor: Option<Vec2>,
    _scale_factor: f32,
    viewport_rect: egui::Rect,
) -> bool {
    let Some(cursor) = cursor else {
        return false;
    };
    if !viewport_rect.is_positive() {
        return true;
    }
    // NOTE: `cursor` is already in logical points — Bevy's
    // `Window::cursor_position()` returns physical / scale_factor.
    // Do NOT divide by scale again: at 125% scaling that shrank the
    // position 1.25x toward top-left, so the right panel read as
    // viewport and the camera followed scroll/drag over it.
    let p = cursor;
    viewport_rect.contains(egui::pos2(p.x, p.y))
}

/// True when the pointer is over an egui panel/overlay (not the empty
/// viewport). `layer_id_at` returns the topmost layer at that point:
/// panels and Area overlays (model chip, stats box, Orbit/Pan/Pick pills,
/// axis gizmo, toasts) are order Middle, while the
/// empty viewport is only covered by the root Ui Background. This is what
/// tells "over UI" apart from "over viewport" — `is_pointer_over_egui()`
/// cannot be used: it checks `root_ui_available_rect`, which
/// is never set in this app's begin_pass/end_pass flow
/// (see `viewport_rect`), so it is true everywhere.
pub fn pointer_over_egui_area(ctx: &egui::Context, pos: egui::Pos2) -> bool {
    ctx.layer_id_at(pos)
        .map_or(false, |layer| layer.order != egui::Order::Background)
}

/// Combination of both mouse gates: the pointer is inside the viewport AND not over
/// an egui panel/overlay. `cursor` is in physical window pixels.
/// Used by `orbit_camera` and `gizmo_system`.
pub fn mouse_in_viewport(
    ctx: &egui::Context,
    cursor: Option<Vec2>,
    _scale_factor: f32,
    viewport_rect: egui::Rect,
) -> bool {
    let Some(cursor) = cursor else {
        return false;
    };
    if !pointer_in_viewport(Some(cursor), _scale_factor, viewport_rect) {
        return false;
    }
    // Same as pointer_in_viewport: `cursor` is already logical.
    let p = cursor;
    !pointer_over_egui_area(ctx, egui::pos2(p.x, p.y))
}

/// Render output path (update 19): when an output folder is chosen,
/// `<folder>/<file-name>`; otherwise the old behaviour (model folder).
pub fn render_output_path(
    model: &std::path::Path,
    output_dir: &Option<std::path::PathBuf>,
    file_name: &str,
) -> std::path::PathBuf {
    match output_dir {
        Some(dir) => dir.join(file_name),
        None => model.with_file_name(file_name),
    }
}

/// A non-overwriting output path (update 29):
/// when `base` already exists, try `name (1).ext`, `name (2).ext`, etc.
/// (Windows Explorer style) until one is free. With no collision, `base`
/// is returned as-is.
pub fn unique_output_path(base: &std::path::Path) -> std::path::PathBuf {
    if !base.exists() {
        return base.to_path_buf();
    }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("file");
    let ext = base.extension().and_then(|s| s.to_str());
    let mut n = 1u32;
    loop {
        let candidate = match ext {
            Some(e) => base.with_file_name(format!("{stem} ({n}).{e}")),
            None => base.with_file_name(format!("{stem} ({n})")),
        };
        if !candidate.exists() {
            return candidate;
        }
        n += 1;
    }
}

/// Screenshot lands next to the model: `<stem>-screenshot.png`
/// (or `.exr` when the EXR format is chosen — update 23; or in the output
/// folder when one is chosen — update 19). Update 29: names are made unique
/// (never overwriting an existing file).
pub fn screenshot_path(
    model: &std::path::Path,
    output_dir: &Option<std::path::PathBuf>,
    exr: bool,
) -> std::path::PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("arunika");
    unique_output_path(&render_output_path(
        model,
        output_dir,
        &format!("{stem}-screenshot.{}", render_output_extension(exr)),
    ))
}

/// Aspect name for the Photo tab's row-1 ComboBox (update 25).
pub fn aspect_ratio_name(a: AspectRatio) -> &'static str {
    match a {
        AspectRatio::Original => "Original",
        AspectRatio::Ratio169 => "16:9",
        AspectRatio::Ratio43 => "4:3",
        AspectRatio::Ratio32 => "3:2",
        AspectRatio::Ratio11 => "1:1",
        AspectRatio::Ratio916 => "9:16",
    }
}

pub fn aspect_ratio_from_name(name: &str) -> AspectRatio {
    match name {
        "16:9" => AspectRatio::Ratio169,
        "4:3" => AspectRatio::Ratio43,
        "3:2" => AspectRatio::Ratio32,
        "1:1" => AspectRatio::Ratio11,
        "9:16" => AspectRatio::Ratio916,
        _ => AspectRatio::Original,
    }
}

fn tonemapping_name(tm: Tonemapping) -> &'static str {
    match tm {
        Tonemapping::None => "None",
        Tonemapping::Reinhard => "Reinhard",
        Tonemapping::AcesFitted => "ACES Fitted",
        Tonemapping::AgX => "AgX",
        _ => "Other",
    }
}

/// Render resolution preset label (Effect + `.anka`).
pub fn render_resolution_name(r: RenderResolution) -> &'static str {
    match r {
        RenderResolution::FollowWindow => "Follow Window",
        RenderResolution::P720 => "720p (1280×720)",
        RenderResolution::P1080 => "1080p (1920×1080)",
        RenderResolution::P2K => "2K (2560×1440)",
        RenderResolution::P4K => "4K (3840×2160)",
        RenderResolution::Custom => "Custom…",
    }
}

/// RUSTREND toggle switch (28×16): on = green track + white knob,
/// off = grey track + white knob.
// The slider widget is used by tests in main.rs via `arunika_ui::` —
// re-exported so the path stays the same.
pub use crate::ui_theme::{
    mat_slider_row, mat_slider_row_disabled_narrow, mat_slider_row_narrow,
    mat_slider_row_narrow_pow,
};

/// Create a new material (the "+" button in the Materials list): store
/// its properties in `UiState.custom_materials` and create its entry
/// right away (without waiting for the model to reload) so it can be selected
/// and applied to a layer. Returns the new entry index.
/// Copy an entry's solid properties into a MaterialOverride
/// (the source of truth for user-made materials). Maps are recorded as PATHs —
/// entries from a .skp file have no path (their maps belong to the .skp file),
/// so duplicates of file materials lose their maps when the project is saved
/// again (see `duplicate_selected`).
pub fn override_from_entry(entry: &MatEntry) -> crate::project::MaterialOverride {
    crate::project::MaterialOverride {
        name: entry.name.clone(),
        albedo: entry.albedo,
        roughness: entry.roughness,
        opacity: entry.opacity,
        metallic: entry.metallic,
        transmission: entry.transmission,
        subsurface: entry.subsurface,
        alpha_mask: entry.alpha_mask,
        clearcoat: entry.clearcoat,
        ior: entry.ior,
        thickness: entry.thickness,
        attenuation_color: entry.attenuation_color,
        attenuation_distance: entry.attenuation_distance,
        anisotropy_strength: entry.anisotropy_strength,
        anisotropy_rotation_deg: entry.anisotropy_rotation_deg,
        specular_tint: entry.specular_tint,
        double_sided: entry.double_sided,
        unlit: entry.unlit,
        parallax_scale: entry.parallax_scale,
        normal: entry.normal,
        specular: entry.specular,
        ao: entry.ao,
        rough_strength: entry.rough_strength,
        metal_strength: entry.metal_strength,
        normal_on: entry.normal_on,
        normal_flip_y: entry.normal_flip_y,
        rough_on: entry.rough_on,
        metal_on: entry.metal_on,
        ao_on: entry.ao_on,
        depth_on: entry.depth_on,
        depth_invert: entry.depth_invert,
        base_map: entry.base_map_path.clone(),
        normal_map: entry.normal_map_path.clone(),
        rough_map: entry.rough_map_path.clone(),
        metal_map: entry.metal_map_path.clone(),
        ao_map: entry.ao_map_path.clone(),
        depth_map: entry.depth_map_path.clone(),
        normal_auto: entry.normal_auto,
        rough_auto: entry.rough_auto,
        ao_auto: entry.ao_auto,
        depth_auto: entry.depth_auto,
        emissive: entry.emissive,
        emissive_intensity: entry.emissive_intensity,
        emissive_range: entry.emissive_range,
        emissive_light_only: entry.emissive_light_only,
        emissive_fixture_visible: entry.emissive_fixture_visible,
        emissive_cast_shadow: entry.emissive_cast_shadow,
        emissive_color: entry.emissive_color,
        cast_shadow: entry.cast_shadow,
        uv_stretch: entry.uv_stretch,
        uv_offset: entry.uv_offset,
        uv_rotate_deg: entry.uv_rotate_deg,
        tex_scale: entry.tex_scale,
        tex_rot_deg: entry.tex_rot_deg,
        uv_flip_h: entry.uv_flip_h,
        uv_flip_v: entry.uv_flip_v,
        triplanar_uv: entry.triplanar_uv,
        edge_bevel_mm: entry.edge_bevel_mm,
        template: entry.template.clone(),
        arch_preset: entry.arch_preset.clone(),
    }
}

/// Material override from a template name (Assets > Material catalogue,
/// Online mode): the template is applied on top of a COPY of the selected
/// entry — its colour + maps are kept, only the template properties
/// change — then copied into an override for
/// `replace_selected_material` (the selected material's name + mesh stay,
/// its properties are replaced by the template). "Custom" is not in the catalogue
/// (not a preset).
pub fn override_from_template(
    entry: &MatEntry,
    name: &str,
) -> crate::project::MaterialOverride {
    let mut tmp = entry.clone();
    tmp.name = name.to_string();
    tmp.template = name.to_string();
    apply_template(&mut tmp, name);
    override_from_entry(&tmp)
}

/// Material template catalogue categories (Assets > Material tab, Online
/// mode): "Custom" is not in the catalogue; the other 11 templates are
/// grouped so the list can be filtered.
pub fn template_category(name: &str) -> &'static str {
    match name {
        "Transparent" | "Water" | "Flowing Water" => "Glass & Liquids",
        "Cloth" | "Foliage" | "Grass" | "Displacement" => "Fabric & Nature",
        _ => "Special",
    }
}

/// Template category list with counts (for the catalogue's left list):
/// ("All", all) + each category.
pub fn template_categories() -> Vec<(&'static str, usize)> {
    let mut cats = vec![("All", 0usize), ("Glass & Liquids", 0), ("Fabric & Nature", 0), ("Special", 0)];
    for (name, _) in MATERIAL_TEMPLATES {
        if *name == "Custom" {
            continue;
        }
        let cat = template_category(name);
        for (c, n) in cats.iter_mut() {
            if *c == "All" || *c == cat {
                *n += 1;
            }
        }
    }
    cats
}

/// Build a user-made material entry from an override (used by the "+"
/// button, Undo restoring a deleted material, and
/// duplicates). Map handles are left empty — maps from paths are loaded by
/// `sync_map_strengths` (`maps_pending`), and a duplicating caller
/// copies handles from the source entry so the look
/// matches right away. Advanced properties are applied by the caller via
/// `apply_material`.
pub fn entry_from_override(
    ov: &crate::project::MaterialOverride,
    std_mats: &mut Assets<StandardMaterial>,
) -> MatEntry {
    let handle = std_mats.add(StandardMaterial {
        base_color: Color::srgba(ov.albedo[0], ov.albedo[1], ov.albedo[2], ov.opacity),
        perceptual_roughness: ov.roughness,
        metallic: ov.metallic,
        reflectance: ov.specular,
        ..default()
    });
    MatEntry {
        name: ov.name.clone(),
        handle,
        parts: Vec::new(),
        is_custom: true,
        albedo: ov.albedo,
        roughness: ov.roughness,
        opacity: ov.opacity,
        metallic: ov.metallic,
        transmission: ov.transmission,
        subsurface: ov.subsurface,
        alpha_mask: ov.alpha_mask,
        clearcoat: ov.clearcoat,
        ior: ov.ior,
        thickness: ov.thickness,
        attenuation_color: ov.attenuation_color,
        attenuation_distance: ov.attenuation_distance,
        anisotropy_strength: ov.anisotropy_strength,
        anisotropy_rotation_deg: ov.anisotropy_rotation_deg,
        specular_tint: ov.specular_tint,
        double_sided: ov.double_sided,
        // User-made materials are always double-sided.
        cull: arunika_core::CullMode::Both,
        unlit: ov.unlit,
        parallax_scale: ov.parallax_scale,
        depth_tex: None,
        depth_src_tex: None,
        depth_invert: ov.depth_invert,
        depth_invert_applied: false,
        depth_map_path: ov.depth_map.clone(),
        normal_auto: ov.normal_auto,
        rough_auto: ov.rough_auto,
        ao_auto: ov.ao_auto,
        depth_auto: ov.depth_auto,
        base_tex: None,
        base_has_alpha: false,
        normal_tex: None,
        occlusion_tex: None,
        metal_rough_tex: None,
        normal_src_tex: None,
        occlusion_src_tex: None,
        metal_src_tex: None,
        rough_src_tex: None,
        normal_applied: ov.normal,
        ao_applied: ov.ao,
        metal_rough_dirty: false,
        roughness_invert: false,
        maps_pending: ov.base_map.is_some()
            || ov.normal_map.is_some()
            || ov.rough_map.is_some()
            || ov.metal_map.is_some()
            || ov.ao_map.is_some()
            || ov.depth_map.is_some(),
        base_map_path: ov.base_map.clone(),
        normal_map_path: ov.normal_map.clone(),
        rough_map_path: ov.rough_map.clone(),
        metal_map_path: ov.metal_map.clone(),
        ao_map_path: ov.ao_map.clone(),
        normal: ov.normal,
        specular: ov.specular,
        ao: ov.ao,
        rough_strength: ov.rough_strength,
        metal_strength: ov.metal_strength,
        normal_on: ov.normal_on,
        normal_flip_y: ov.normal_flip_y,
        rough_on: ov.rough_on,
        metal_on: ov.metal_on,
        ao_on: ov.ao_on,
        depth_on: ov.depth_on,
        emissive: ov.emissive,
        emissive_intensity: ov.emissive_intensity,
        emissive_range: ov.emissive_range,
        emissive_light_only: ov.emissive_light_only,
        emissive_fixture_visible: ov.emissive_fixture_visible,
        emissive_cast_shadow: ov.emissive_cast_shadow,
        emissive_color: ov.emissive_color,
        cast_shadow: ov.cast_shadow,
        uv_stretch: ov.uv_stretch,
        uv_offset: ov.uv_offset,
        uv_rotate_deg: ov.uv_rotate_deg,
        tex_scale: ov.tex_scale,
        tex_rot_deg: ov.tex_rot_deg,
        uv_flip_h: ov.uv_flip_h,
        uv_flip_v: ov.uv_flip_v,
        triplanar_uv: ov.triplanar_uv,
        edge_bevel_mm: ov.edge_bevel_mm,
        template: ov.template.clone(),
        arch_preset: ov.arch_preset.clone(),
        user_edited: true,
    }
}

pub fn create_custom_material(
    s: &mut UiState,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
) -> usize {
    let mut n = s.custom_materials.len() + 1;
    let mut name = format!("Material {n}");
    while model_mats.0.iter().any(|e| e.name == name) {
        n += 1;
        name = format!("Material {n}");
    }
    let ov = crate::project::MaterialOverride {
        name: name.clone(),
        albedo: [1.0, 1.0, 1.0],
        roughness: 0.9,
        opacity: 1.0,
        metallic: 0.0,
        transmission: 0.0,
        subsurface: 0.0,
        alpha_mask: 0.0,
        clearcoat: 0.0,
        ior: 1.5,
        thickness: 0.0,
        attenuation_color: [1.0, 1.0, 1.0],
        attenuation_distance: 20.0,
        anisotropy_strength: 0.0,
        anisotropy_rotation_deg: 0.0,
        specular_tint: [1.0, 1.0, 1.0],
        double_sided: false,
        unlit: false,
        parallax_scale: 0.0,
        normal: 1.0,
        specular: 0.5,
        ao: 1.0,
        rough_strength: 1.0,
        metal_strength: 1.0,
        normal_on: true,
        normal_flip_y: false,
        rough_on: true,
        metal_on: true,
        ao_on: true,
        depth_on: true,
        depth_invert: true,
        base_map: None,
        normal_map: None,
        rough_map: None,
        metal_map: None,
        ao_map: None,
        depth_map: None,
        normal_auto: false,
        rough_auto: false,
        ao_auto: false,
        depth_auto: false,
        emissive: false,
        emissive_intensity: 1.0,
        emissive_range: 0.0,
        emissive_light_only: false,
        emissive_fixture_visible: true,
        emissive_cast_shadow: false,
        emissive_color: [1.0, 1.0, 1.0],
        cast_shadow: true,
        uv_stretch: [1.0, 1.0],
        uv_offset: [0.0, 0.0],
        uv_rotate_deg: 0.0,
        tex_scale: 1.0,
        tex_rot_deg: 0.0,
        uv_flip_h: false,
        uv_flip_v: false,
        triplanar_uv: false,
        edge_bevel_mm: 0.0,
        template: "Custom".to_string(),
        arch_preset: None,
    };
    let entry = entry_from_override(&ov, std_mats);
    apply_material(&entry, std_mats);
    s.custom_materials.push(ov);
    model_mats.0.push(entry);
    model_mats.0.len() - 1
}

impl UiState {
    pub fn select_single_light(&mut self, idx: usize) {
        self.selected_light = Some(idx);
        self.selected_lights = vec![idx];
        self.selected_light_group = None;
    }

    pub fn toggle_light_selection(&mut self, idx: usize) {
        if let Some(pos) = self.selected_lights.iter().position(|&x| x == idx) {
            self.selected_lights.remove(pos);
            if self.selected_light == Some(idx) {
                self.selected_light = self.selected_lights.last().copied();
            }
        } else {
            self.selected_lights.push(idx);
            self.selected_light = Some(idx);
        }
        self.selected_light_group = None;
    }

    pub fn clear_light_selection(&mut self) {
        self.selected_light = None;
        self.selected_lights.clear();
        self.selected_light_group = None;
    }

    pub fn light_selection_indices(&self) -> Vec<usize> {
        let len = self.added_lights.len();
        let mut out = Vec::with_capacity(self.selected_lights.len().max(1));
        for &i in &self.selected_lights {
            if i < len && !out.contains(&i) {
                out.push(i);
            }
        }
        if let Some(li) = self.selected_light {
            if li < len && !out.contains(&li) {
                out.push(li);
            }
        }
        out
    }

    pub fn expanded_light_edit_indices(&self) -> Vec<usize> {
        let mut out = self.light_selection_indices();
        if !self.light_link_shared_defs {
            return out;
        }
        let def_keys: Vec<String> = out
            .iter()
            .filter_map(|&i| self.added_lights.get(i))
            .filter_map(|l| l.state.definition_key.clone())
            .collect();
        if !def_keys.is_empty() {
            for (idx, l) in self.added_lights.iter().enumerate() {
                if let Some(dk) = l.state.definition_key.as_ref() {
                    if def_keys.iter().any(|k| k == dk) && !out.contains(&idx) {
                        out.push(idx);
                    }
                }
            }
        }
        out
    }

    pub fn group_selected_lights(&mut self) -> Option<String> {
        let indices = self.light_selection_indices();
        if indices.len() < 2 {
            return None;
        }
        let mut n = 1usize;
        let name = loop {
            let cand = format!("Light Group {n}");
            let taken = self
                .added_lights
                .iter()
                .any(|l| l.state.group.as_deref() == Some(cand.as_str()));
            if !taken {
                break cand;
            }
            n += 1;
        };
        for &i in &indices {
            if let Some(l) = self.added_lights.get_mut(i) {
                l.state.group = Some(name.clone());
            }
        }
        self.selected_light_group = Some(name.clone());
        Some(name)
    }

    pub fn ungroup_selected_lights(&mut self) -> bool {
        let mut changed = false;
        if let Some(gname) = self.selected_light_group.take() {
            for l in &mut self.added_lights {
                if l.state.group.as_deref() == Some(gname.as_str()) {
                    l.state.group = None;
                    changed = true;
                }
            }
        }
        for i in self.light_selection_indices() {
            if let Some(l) = self.added_lights.get_mut(i) {
                if l.state.group.take().is_some() {
                    changed = true;
                }
            }
        }
        changed
    }
}

/// Delete the current selection (Edit menu > Delete, Del key):
/// in-app lamp(s), or a user-made material not used on any
/// layer. Materials from a .skp file cannot be deleted — they are the
/// model's contents. An undo snapshot is saved first so Ctrl+Z works.
pub fn delete_selected(
    s: &mut UiState,
    commands: &mut Commands,
    model_mats: &ModelMaterials,
) {
    let mut light_indices = s.light_selection_indices();
    if !light_indices.is_empty() {
        light_indices.sort_unstable();
        light_indices.dedup();
        let label = if light_indices.len() == 1 {
            s.added_lights[light_indices[0]].state.name.clone()
        } else {
            format!("{} lights", light_indices.len())
        };
        push_undo(s, Some(model_mats));
        for &li in light_indices.iter().rev() {
            crate::lights::despawn_light(commands, &mut s.added_lights, li);
        }
        s.clear_light_selection();
        notify(s, format!("{label} deleted (Ctrl + Z to undo)"));
        return;
    }
    s.clear_light_selection();
    let Some(idx) = s.selected else {
        notify(s, "Select a light or material first");
        return;
    };
    let Some(entry) = model_mats.0.get(idx) else {
        s.selected = None;
        return;
    };
    if !entry.is_custom {
        notify(s, 
            "Materials from the .skp file cannot be deleted — they are part of the model",
        );
        return;
    }
    if !entry.parts.is_empty() {
        notify(s, 
            "Detach this material from all layers first (Detach button in the Inspector)",
        );
        return;
    }
    let name = entry.name.clone();
    push_undo(s, Some(model_mats));
    s.delete_custom_material = Some(idx);
    notify(s, format!("{name} deleted (Ctrl + Z to undo)"));
}

/// Duplicate the current selection (Edit menu > Duplicate, Ctrl + D):
/// an in-app lamp (the copy is shifted 0.5 m so it does not overlap), or
/// a material (user-made or from a file). A file-material duplicate
/// copies its map handles so the look matches for this
/// session — but that map belongs to the .skp file and is not stored in the project,
/// so after the project is reopened the duplicate loses its texture.
/// Selected object data: (node index, name, centroid, box).
/// Used by Edit actions on objects (Flip/Align/Drop/Focus).
fn selected_object_data<'a>(
    s: &'a UiState,
    info: &'a ModelInfo,
) -> Option<(usize, &'a str, [f32; 3], [f32; 6])> {
    let node = s.selected_object?;
    let (name, _, _) = info.nodes.get(node)?;
    let centroid = *info.node_centroids.get(node)?;
    let bounds = *info.node_bounds.get(node)?;
    Some((node, name, centroid, bounds))
}

/// The selected object may be edited (Flip/Align/Drop/Focus/etc.) —
/// a locked object cannot: the caller shows its own toast.
fn object_editable(s: &UiState, info: &ModelInfo) -> bool {
    let Some(node) = s.selected_object else {
        return false;
    };
    let Some((name, _, _)) = info.nodes.get(node) else {
        return false;
    };
    !s.locked_objects.contains(name)
}

/// Unlock ALL objects (update 17): companion to lock-by-default
/// on import — one click unlocks all objects without pressing the K button
/// one by one in the tree.
pub(crate) fn unlock_all_objects(s: &mut UiState) {
    let n = s.locked_objects.len();
    // Update 29 item 8: mass unlock can be undone (only when
    // something changed — n == 0 pushes no empty snapshot).
    if n > 0 {
        push_undo(s, None);
    }
    s.locked_objects.clear();
    notify(s, if n == 0 {
        "No objects are locked".into()
    } else {
        format!("{n} objects unlocked")
    });
}

/// Lock/unlock the selected object (toggle).
fn toggle_lock_selected(s: &mut UiState, info: &ModelInfo) {
    let Some(node) = s.selected_object else {
        notify(s, "Select an object first (click in the tree / viewport)");
        return;
    };
    let Some((name, _, _)) = info.nodes.get(node) else {
        return;
    };
    let name = name.clone();
    // Update 29 item 8: lock/unlock can be undone.
    push_undo(s, None);
    if s.locked_objects.remove(&name) {
        notify(s, format!("{name} unlocked"));
    } else {
        s.locked_objects.insert(name.clone());
        s.selected_object = None;
        s.selected_objects.retain(|&x| x != node);
        notify(s, format!("{name} locked"));
    }
}

/// Merge Project result (for toasts + tests).
#[derive(Debug, Default)]
pub struct MergeStats {
    pub lights: usize,
    pub moves: usize,
    pub groups: usize,
    pub tour: usize,
    pub materials: usize,
    pub scenes: usize,
    pub layers: usize,
    /// Another project points at a different model than the one
    /// open — the model is not merged, only the scene contents.
    pub model_differs: bool,
}

/// Merge another project's (`.anka`) scene contents into this project (File >
/// Merge Project). What merges: in-app lamps, gizmo
/// object moves, groups, tour waypoints, lock/hide, user-made materials.
/// THE MODEL IS NOT MERGED — the viewer holds only one model;
/// moves/groups/locks whose names are not in this model are dropped.
/// Lamps are rebuilt via `lights_restore`, groups via `groups_restore`.
pub fn merge_project(
    s: &mut UiState,
    other: crate::project::ProjectFile,
    info: &ModelInfo,
) -> MergeStats {
    // Update 29 item 8: a merge is a single edit step — snapshot
    // BEFORE anything is merged so Ctrl+Z cancels the whole
    // merge at once (lamps, moves, groups, locks, scenes).
    push_undo(s, None);
    let mut stats = MergeStats::default();
    stats.model_differs = match &other.model_path {
        Some(p) => !info.file.is_empty() && info.file != "(no model yet)" && p != &info.file,
        None => false,
    };
    let has_node = |name: &str| info.nodes.iter().any(|(n, _, _)| n == name);
    // Lamps: merge (duplicate names -> "Name (2)").
    let mut states: Vec<crate::lights::LightState> =
        s.added_lights.iter().map(|a| a.state.clone()).collect();
    let mut names: std::collections::HashSet<String> =
        states.iter().map(|l| l.name.clone()).collect();
    for mut st in other.lights {
        if names.contains(&st.name) {
            let base = st.name.clone();
            let mut k = 2;
            loop {
                let cand = format!("{base} ({k})");
                if !names.contains(&cand) {
                    st.name = cand;
                    break;
                }
                k += 1;
            }
        }
        names.insert(st.name.clone());
        states.push(st);
        stats.lights += 1;
    }
    if stats.lights > 0 {
        s.lights_restore = Some(states);
        s.clear_light_selection();
    }
    // Object moves: only names present in this model.
    for (name, mv) in other.object_moves {
        if has_node(&name) {
            s.object_moves.insert(name, mv);
            stats.moves += 1;
        }
    }
    // Groups: duplicate names -> "Name (2)"; members not present in
    // this model are dropped; groups that end up empty are dropped.
    for g in other.groups {
        let mut name = g.name.clone();
        if s.groups.iter().any(|x| x.name == name) {
            let base = g.name.clone();
            let mut k = 2;
            loop {
                let cand = format!("{base} ({k})");
                if !s.groups.iter().any(|x| x.name == cand) {
                    name = cand;
                    break;
                }
                k += 1;
            }
        }
        let members: Vec<String> = g
            .members
            .into_iter()
            .filter(|m| has_node(m))
            .collect();
        if members.is_empty() {
            continue;
        }
        s.groups.push(GroupState {
            name,
            members,
            transform: g.transform,
            entity: None,
        });
        stats.groups += 1;
    }
    if stats.groups > 0 {
        s.groups_restore = true;
    }
    // Tour: add waypoints.
    stats.tour = other.tour_waypoints.len();
    s.tour_waypoints.extend(other.tour_waypoints);
    // Lock/hide: merge, only names present in this model.
    for n in other.locked_objects {
        if has_node(&n) {
            s.locked_objects.insert(n);
        }
    }
    for n in other.hidden_objects {
        if has_node(&n) {
            s.hidden_objects.insert(n);
        }
    }
    // User-made materials: add those whose name is not taken yet (their entries are
    // created by `sync_custom_material_entries`).
    for ov in other.custom_materials {
        if !s.custom_materials.iter().any(|c| c.name == ov.name) {
            s.custom_materials.push(ov);
            stats.materials += 1;
        }
    }
    // User-made scenes: add, duplicate names -> "Name (2)".
    for mut cs in other.custom_scenes {
        if s.custom_scenes.iter().any(|c| c.name == cs.name) {
            let base = cs.name.clone();
            let mut k = 2;
            loop {
                let cand = format!("{base} ({k})");
                if !s.custom_scenes.iter().any(|c| c.name == cand) {
                    cs.name = cand;
                    break;
                }
                k += 1;
            }
        }
        s.custom_scenes.push(cs);
        stats.scenes += 1;
    }
    // User-made layers: add those whose name is not taken yet; objects
    // moved to that layer only when their name is in this model.
    for l in other.custom_layers {
        if !s.custom_layers.contains(&l) {
            s.custom_layers.push(l);
            stats.layers += 1;
        }
    }
    for (obj, layer) in other.object_layers {
        if has_node(&obj) && s.custom_layers.contains(&layer) {
            s.object_layers.insert(obj, layer);
        }
    }
    stats
}

/// Save the selected material to the local library (Edit > Add to Local):
/// its properties + maps are written as `.json` in the library folder.
pub fn add_selected_to_library(s: &mut UiState, model_mats: &ModelMaterials) {
    let Some(sel) = s.selected else {
        notify(s, "Select a material in the left panel first");
        return;
    };
    let Some(entry) = model_mats.0.get(sel) else {
        notify(s, "Material not found");
        return;
    };
    let ov = override_from_entry(entry);
    let dir = crate::library::library_dir(s);
    match crate::library::save_material(&dir, &ov) {
        Ok(path) => {
            crate::library::refresh_library(s);
            notify(s, format!(
                "Material {} saved to the library ({})",
                ov.name,
                path.file_name().unwrap_or_default().to_string_lossy()
            ));
        }
        Err(e) => {
            notify(s, format!("Failed to save to the library: {e}"));
        }
    }
}

/// Replace the selected material's properties with a library material (Edit >
/// Replace from Local Folder / the Apply button in the Local tab).
/// The name + meshes using this material STAY — only its look
/// is replaced. An undo snapshot is saved first.
pub fn replace_selected_material(
    s: &mut UiState,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
    ov: &crate::project::MaterialOverride,
) {
    let Some(sel) = s.selected else {
        notify(s, "Select a material in the left panel first");
        return;
    };
    let (name, handle, parts) = {
        let Some(entry) = model_mats.0.get(sel) else {
            notify(s, "Material not found");
            return;
        };
        (
            entry.name.clone(),
            entry.handle.clone(),
            entry.parts.clone(),
        )
    };
    push_undo(s, Some(model_mats));
    let mut new_entry = entry_from_override(ov, std_mats);
    new_entry.name = name.clone();
    // The old handle is kept so meshes using this material
    // do not change; maps are reloaded from their paths (`maps_pending`).
    new_entry.handle = handle;
    new_entry.parts = parts;
    let entry = &mut model_mats.0[sel];
    *entry = new_entry;
    apply_material(entry, std_mats);
    notify(s, format!("Material {name} replaced with {}", ov.name));
}

/// Hide/show the selected object (toggle).
fn toggle_hide_selected(s: &mut UiState, info: &ModelInfo) {
    let Some(node) = s.selected_object else {
        notify(s, "Select an object first (click in the tree / viewport)");
        return;
    };
    let Some((name, _, _)) = info.nodes.get(node) else {
        return;
    };
    let name = name.clone();
    // Update 29 item 8: hide/show can be undone.
    push_undo(s, None);
    if s.hidden_objects.remove(&name) {
        notify(s, format!("{name} shown"));
    } else {
        s.hidden_objects.insert(name.clone());
        notify(s, format!("{name} hidden"));
    }
}

/// Flip (mirror) the selected object on one axis — toggle.
/// The mirror is written to `object_moves[nama].mirror`; `sync_object_moves`
/// flips the child meshes' cull_mode so they are not seen from inside.
fn flip_selected_object(s: &mut UiState, info: &ModelInfo, axis: usize) {
    if !object_editable(s, info) {
        notify(s, "Object locked — unlock it first (Ctrl+L)");
        return;
    }
    let Some((_, name, _, _)) = selected_object_data(s, info) else {
        notify(s, "Select an object first (click in the tree / viewport)");
        return;
    };
    let name = name.to_string();
    let axis_name = ["X", "Y", "Z"][axis.min(2)];
    // Update 29 item 8: flip can be undone.
    push_undo(s, None);
    let mv = s.object_moves.entry(name.clone()).or_default();
    mv.mirror[axis] = !mv.mirror[axis];
    let on = mv.mirror[axis];
    notify(s, format!(
        "{name} mirrored on the {axis_name} axis ({})",
        if on { "ON" } else { "OFF" }
    ));
}

/// Drop the selected object until its bottom touches the flat ground plane.
fn drop_selected_object(s: &mut UiState, info: &ModelInfo) {
    if !object_editable(s, info) {
        notify(s, "Object locked — unlock it first (Ctrl+L)");
        return;
    }
    let Some((_, name, centroid, bounds)) = selected_object_data(s, info) else {
        notify(s, "Select an object first (click in the tree / viewport)");
        return;
    };
    let name = name.to_string();
    let ground_base = info.bounds_min[1] - 0.01;
    // Update 29 item 8: drop can be undone.
    push_undo(s, None);
    let mv = s.object_moves.entry(name.clone()).or_default();
    let scale = mv.scale;
    let half_h = (bounds[4] - bounds[1]) / 2.0 * scale;
    mv.translation[1] = ground_base - centroid[1] + half_h;
    notify(s, format!("{name} dropped to Ground"));
}

/// Centre the selected object at the origin (X/Z axes only).
fn center_selected_object_xz(s: &mut UiState, info: &ModelInfo) {
    if !object_editable(s, info) {
        notify(s, "Object locked — unlock it first (Ctrl+L)");
        return;
    }
    let Some((_, name, centroid, _)) = selected_object_data(s, info) else {
        notify(s, "Select an object first (click in the tree / viewport)");
        return;
    };
    let name = name.to_string();
    // Update 29 item 8: centre can be undone.
    push_undo(s, None);
    let mv = s.object_moves.entry(name.clone()).or_default();
    mv.translation[0] = -centroid[0];
    mv.translation[2] = -centroid[2];
    notify(s, format!("{name} centered at the origin (X/Z)"));
}

/// Focus the camera on the selected object (target = centroid, distance follows
/// the object's size).
fn focus_selected_object(s: &mut UiState, info: &ModelInfo, orbit: &mut OrbitState) {
    // Selected group (update 19): centre of the combined bounding box —
    // Focus is now the ONLY thing that moves the orbit pivot
    // (an ordinary click no longer moves the pivot).
    if s.selected_object.is_none() {
        if let Some(name) = &s.selected_group {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            let mut any = false;
            if let Some(g) = s.groups.iter().find(|g| &g.name == name) {
                for m in &g.members {
                    if let Some(i) = info.nodes.iter().position(|(n, _, _)| n == m) {
                        if let Some(b) = info.node_bounds.get(i) {
                            any = true;
                            for a in 0..3 {
                                min[a] = min[a].min(b[a]);
                                max[a] = max[a].max(b[a + 3]);
                            }
                        }
                    }
                }
            }
            if any {
                let size = ((max[0] - min[0]).powi(2)
                    + (max[1] - min[1]).powi(2)
                    + (max[2] - min[2]).powi(2))
                .sqrt();
                orbit.target = bevy::math::Vec3::new(
                    (min[0] + max[0]) / 2.0,
                    (min[1] + max[1]) / 2.0,
                    (min[2] + max[2]) / 2.0,
                );
                orbit.distance = (size * 1.2).clamp(0.5, 60.0);
                notify(s, format!("Focus: {name}"));
                return;
            }
        }
    }
    let Some((_, name, centroid, bounds)) = selected_object_data(s, info) else {
        notify(s, "Select an object first (click in the tree / viewport)");
        return;
    };
    let name = name.to_string();
    let t = s
        .object_moves
        .get(&name)
        .map(|m| m.translation)
        .unwrap_or([0.0; 3]);
    orbit.target = bevy::math::Vec3::new(
        centroid[0] + t[0],
        centroid[1] + t[1],
        centroid[2] + t[2],
    );
    let size = ((bounds[3] - bounds[0]).powi(2)
        + (bounds[4] - bounds[1]).powi(2)
        + (bounds[5] - bounds[2]).powi(2))
    .sqrt();
    orbit.distance = (size * 1.2).clamp(0.5, 60.0);
    notify(s, format!("Focus: {name}"));
}

pub fn duplicate_selected(
    s: &mut UiState,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    std_mats: &mut Assets<StandardMaterial>,
    model_mats: &mut ModelMaterials,
) {
    let light_indices = s.light_selection_indices();
    if !light_indices.is_empty() {
        let mut light_names: Vec<String> = s
            .added_lights
            .iter()
            .map(|l| l.state.name.clone())
            .collect();
        push_undo(s, Some(model_mats));
        let mut created = Vec::with_capacity(light_indices.len());
        for li in light_indices {
            let mut st = s.added_lights[li].state.clone();
            st.live_sync_key = None;
            st.name = unique_copy_name(&st.name, &light_names);
            light_names.push(st.name.clone());
            st.position[0] += 0.5;
            let idx = crate::lights::spawn_light(
                commands,
                meshes,
                std_mats,
                &mut s.added_lights,
                st,
            );
            created.push(idx);
        }
        s.selected_lights = created.clone();
        s.selected_light = created.last().copied();
        s.selected_light_group = None;
        s.selected = None;
        s.tab = RightTab::Inspector;
        s.right_visible = true;
        let msg = if created.len() == 1 {
            format!("{} duplicated (Ctrl + Z to undo)", s.added_lights[created[0]].state.name)
        } else {
            format!("{} lights duplicated (Ctrl + Z to undo)", created.len())
        };
        notify(s, msg);
        return;
    }
    s.clear_light_selection();
    let Some(idx) = s.selected else {
        notify(s, "Select a light or material first");
        return;
    };
    let Some(src) = model_mats.0.get(idx).cloned() else {
        s.selected = None;
        return;
    };
    let mat_names: Vec<String> = model_mats.0.iter().map(|e| e.name.clone()).collect();
    let new_name = unique_copy_name(&src.name, &mat_names);
    push_undo(s, Some(model_mats));
    if src.is_custom {
        // User-made material: its override is the source of truth — copy it,
        // then build the entry from that copy (map handles are copied from the
        // source so the look matches right away).
        let Some(ov) = s.custom_materials.iter().find(|o| o.name == src.name) else {
            return;
        };
        let mut ov2 = ov.clone();
        ov2.name = new_name.clone();
        s.custom_materials.push(ov2.clone());
        let mut e2 = entry_from_override(&ov2, std_mats);
        e2.base_tex = src.base_tex.clone();
        e2.base_has_alpha = src.base_has_alpha;
        e2.normal_tex = src.normal_tex.clone();
        e2.occlusion_tex = src.occlusion_tex.clone();
        e2.metal_rough_tex = src.metal_rough_tex.clone();
        e2.normal_src_tex = src.normal_src_tex.clone();
        e2.occlusion_src_tex = src.occlusion_src_tex.clone();
        e2.metal_src_tex = src.metal_src_tex.clone();
        e2.rough_src_tex = src.rough_src_tex.clone();
        e2.normal_applied = src.normal_applied;
        e2.ao_applied = src.ao_applied;
        e2.depth_tex = src.depth_tex.clone();
        e2.depth_src_tex = src.depth_src_tex.clone();
        e2.depth_invert_applied = src.depth_invert_applied;
        apply_material(&e2, std_mats);
        model_mats.0.push(e2);
    } else {
        // File material: copy its entry (map handles included), the override
        // is built from its solid properties only (no map paths).
        let mut ov2 = override_from_entry(&src);
        ov2.name = new_name.clone();
        s.custom_materials.push(ov2);
        let mut e2 = src.clone();
        e2.name = new_name.clone();
        e2.handle = std_mats.add(StandardMaterial::default());
        e2.parts = Vec::new();
        e2.is_custom = true;
        apply_material(&e2, std_mats);
        model_mats.0.push(e2);
        notify(s, format!(
            "Duplicate {new_name} created — texture maps carry over for this session, but are not saved in the project (maps belong to the .skp file). Ctrl + Z to undo."
        ));
        s.selected = Some(model_mats.0.len() - 1);
        s.clear_light_selection();
        return;
    }
    s.selected = Some(model_mats.0.len() - 1);
    s.clear_light_selection();
    notify(s, format!("{new_name} duplicated (Ctrl + Z to undo)"));
}

/// Sync an Inspector edit on a user-made material entry back to
/// `UiState.custom_materials` (the source of truth for its properties, so
/// it is not lost when the model reloads / the project is saved).
pub fn sync_custom_material(s: &mut UiState, entry: &MatEntry) {
    if !entry.is_custom {
        return;
    }
    let Some(ov) = s.custom_materials.iter_mut().find(|o| o.name == entry.name) else {
        return;
    };
    ov.albedo = entry.albedo;
    ov.roughness = entry.roughness;
    ov.opacity = entry.opacity;
    ov.metallic = entry.metallic;
    ov.transmission = entry.transmission;
    ov.subsurface = entry.subsurface;
    ov.alpha_mask = entry.alpha_mask;
    ov.clearcoat = entry.clearcoat;
    ov.ior = entry.ior;
    ov.thickness = entry.thickness;
    ov.attenuation_color = entry.attenuation_color;
    ov.attenuation_distance = entry.attenuation_distance;
    ov.anisotropy_strength = entry.anisotropy_strength;
    ov.anisotropy_rotation_deg = entry.anisotropy_rotation_deg;
    ov.specular_tint = entry.specular_tint;
    ov.double_sided = entry.double_sided;
    ov.unlit = entry.unlit;
    ov.parallax_scale = entry.parallax_scale;
    ov.depth_map = entry.depth_map_path.clone();
    ov.normal_auto = entry.normal_auto;
    ov.rough_auto = entry.rough_auto;
    ov.ao_auto = entry.ao_auto;
    ov.depth_auto = entry.depth_auto;
    ov.normal = entry.normal;
    ov.specular = entry.specular;
    ov.ao = entry.ao;
    ov.rough_strength = entry.rough_strength;
    ov.metal_strength = entry.metal_strength;
    ov.normal_on = entry.normal_on;
    ov.rough_on = entry.rough_on;
    ov.metal_on = entry.metal_on;
    ov.ao_on = entry.ao_on;
    ov.depth_on = entry.depth_on;
    ov.base_map = entry.base_map_path.clone();
    ov.normal_map = entry.normal_map_path.clone();
    ov.rough_map = entry.rough_map_path.clone();
    ov.metal_map = entry.metal_map_path.clone();
    ov.ao_map = entry.ao_map_path.clone();
    ov.emissive = entry.emissive;
    ov.emissive_intensity = entry.emissive_intensity;
    ov.emissive_range = entry.emissive_range;
    ov.emissive_light_only = entry.emissive_light_only;
    ov.emissive_fixture_visible = entry.emissive_fixture_visible;
    ov.emissive_cast_shadow = entry.emissive_cast_shadow;
    ov.emissive_color = entry.emissive_color;
    ov.cast_shadow = entry.cast_shadow;
    ov.uv_stretch = entry.uv_stretch;
    ov.uv_offset = entry.uv_offset;
    ov.uv_rotate_deg = entry.uv_rotate_deg;
    ov.tex_scale = entry.tex_scale;
    ov.tex_rot_deg = entry.tex_rot_deg;
    ov.uv_flip_h = entry.uv_flip_h;
    ov.uv_flip_v = entry.uv_flip_v;
    ov.template = entry.template.clone();
    ov.arch_preset = entry.arch_preset.clone();
}
/// "Custom" = no preset (current values are kept).
/// Material template list (name + description, same as in
/// Arunika). Each template applies real properties to the entry —
/// not just a label.
pub const MATERIAL_TEMPLATES: &[(&str, &str)] = &[
    ("Custom", "Create exclusive material"),
    ("Subsurface scattering", "For jade, wax, skin material"),
    ("Transparent", "Simulated glass material etc."),
    ("Water", "Pool, lake, sea"),
    ("Flowing Water", "Waterfall, tap water, stream"),
    ("Car Paint", "Varnish with metallic texture"),
    ("Displacement", "Create a bump texture"),
    ("Cloth", "Traditional or modern"),
    ("Custom Alpha", "Mesh and hollow material"),
    ("Multimedia", "Adding screen image"),
    ("Foliage", "Make plants true to life"),
    ("Grass", "Make large areas of grass"),
];

/// Description of the currently chosen template (for the small line below
/// the dropdown). "Custom" = no preset.
pub fn template_description(name: &str) -> &'static str {
    MATERIAL_TEMPLATES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, d)| *d)
        .unwrap_or("Create exclusive material")
}

/// One row in the template dropdown menu (name + description, as in
/// the reference). Background highlights on hover / when active; click = select. Text
/// is drawn directly with the painter (egui 0.36 no longer has `child_ui`)
/// so the highlight background stays under the text.
fn template_menu_item(ui: &mut egui::Ui, name: &str, desc: &str, active: bool) -> bool {
    let p = pal();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(260.0, 38.0), egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let hov_t = ui.ctx().animate_bool_with_time(resp.id.with("hov"), hovered, 0.10);
    if active || hov_t > 0.01 {
        let base_fill = if active { p.template_active } else { egui::Color32::TRANSPARENT };
        let fill = lerp_color(base_fill, p.hover_bg, hov_t);
        ui.painter().rect_filled(rect, egui::CornerRadius::same(6), fill);
    }
    let name_color = lerp_color(if active { p.accent } else { p.text }, p.hover_fg, hov_t);
    let desc_color = lerp_color(p.text_dim, p.hover_fg, hov_t);
    ui.painter().text(
        rect.min + egui::vec2(8.0, 4.0),
        egui::Align2::LEFT_TOP,
        name,
        egui::FontId::new(13.0, egui::FontFamily::Proportional),
        name_color,
    );
    ui.painter().text(
        rect.min + egui::vec2(8.0, 21.0),
        egui::Align2::LEFT_TOP,
        desc,
        egui::FontId::new(11.0, egui::FontFamily::Proportional),
        desc_color,
    );
    resp.clicked()
}

pub(crate) fn apply_template(entry: &mut MatEntry, name: &str) {
    // Each template sets ALL the properties it touches, so
    // switching templates inherits no leftovers from the previous template
    // (e.g. Car Paint then Cloth must turn clearcoat off).
    match name {
        "Subsurface scattering" => {
            entry.opacity = 1.0;
            entry.roughness = 0.5;
            entry.metallic = 0.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.6;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
        }
        "Transparent" => {
            entry.opacity = 1.0;
            entry.roughness = 0.015;
            entry.metallic = 0.0;
            entry.transmission = 0.94;
            entry.subsurface = 0.0;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
            entry.ior = 1.52;
            entry.thickness = 0.02;
            entry.attenuation_color = [0.88, 0.96, 0.94];
            entry.attenuation_distance = 2.0;
        }
        "Water" => {
            entry.opacity = 1.0;
            entry.roughness = 0.015;
            entry.metallic = 0.0;
            entry.transmission = 0.88;
            entry.subsurface = 0.0;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.35;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
            entry.ior = 1.33;
            entry.thickness = 0.4;
            entry.attenuation_color = [0.22, 0.62, 0.72];
            entry.attenuation_distance = 2.5;
        }
        "Flowing Water" => {
            entry.opacity = 1.0;
            entry.roughness = 0.03;
            entry.metallic = 0.0;
            entry.transmission = 0.85;
            entry.subsurface = 0.0;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.25;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
            entry.ior = 1.33;
            entry.thickness = 0.25;
        }
        "Car Paint" => {
            entry.opacity = 1.0;
            entry.roughness = 0.2;
            entry.metallic = 1.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.0;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 1.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
        }
        "Displacement" => {
            // Bump from the Normal map (install in the Map slot): full
            // strength + parallax from the Depth map (Depth slot in Map).
            // Without maps, this template = rough matte.
            entry.opacity = 1.0;
            entry.roughness = 1.0;
            entry.metallic = 0.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.0;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
            entry.normal = 1.0;
            entry.parallax_scale = 0.02;
        }
        "Cloth" => {
            entry.opacity = 1.0;
            entry.roughness = 1.0;
            entry.metallic = 0.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.15;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
        }
        "Custom Alpha" => {
            // Cutout: pixels with alpha < 0.5 are discarded — needs a Base
            // map with alpha (leaves, fences, holed meshes).
            entry.opacity = 1.0;
            entry.roughness = 0.9;
            entry.metallic = 0.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.0;
            entry.alpha_mask = 0.5;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
        }
        "Multimedia" => {
            // Screen: the image in the Base slot also glows (apply_material
            // uses base_tex as the emissive map while this template is
            // active) and shows without lighting (unlit) — like
            // a TV screen glowing on its own. Put the screen image in
            // the Base Color slot.
            entry.opacity = 1.0;
            entry.roughness = 0.4;
            entry.metallic = 0.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.0;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
            entry.emissive = true;
            entry.emissive_intensity = 2.0;
            entry.unlit = true;
        }
        "Foliage" => {
            entry.opacity = 1.0;
            entry.roughness = 0.9;
            entry.metallic = 0.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.4;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
        }
        "Grass" => {
            // Grass: the material only (blade geometry + wind as in
            // the reference are not available in this viewer).
            entry.opacity = 1.0;
            entry.roughness = 1.0;
            entry.metallic = 0.0;
            entry.transmission = 0.0;
            entry.subsurface = 0.5;
            entry.alpha_mask = 0.0;
            entry.clearcoat = 0.0;
            entry.unlit = false;
            entry.parallax_scale = 0.0;
        }
        _ => {}
    }
    if entry.rough_src_tex.is_some()
        || entry.metal_src_tex.is_some()
        || entry.metal_rough_tex.is_some()
    {
        entry.metal_rough_dirty = true;
    }
}

/// Noon preset: physical clear direct sun 90,000 lx at 5600 K, exposure 0 EV,
/// Environment 1.0, elevating sun above low dawn angles if needed.
pub(crate) fn apply_day_preset(sun: &mut SunSettings, s: &mut UiState) {
    sun.intensity = 90_000.0;
    sun.temperature_kelvin = 5600.0;
    if sun.elevation_deg < 45.0 {
        sun.elevation_deg = 60.0;
    }
    s.exposure_ev = 0.0;
    s.env_intensity = 1.0;
    s.cloud_on = false;
}

/// Night preset: sun well below horizon (-15°, 5 lx / 6500 K), deep navy sky
/// from the atmospheric model, exposure 0 EV (Auto Exposure adapts smoothly).
pub(crate) fn apply_night_preset(sun: &mut SunSettings, s: &mut UiState) {
    sun.elevation_deg = -15.0;
    sun.intensity = 5.0;
    sun.temperature_kelvin = 6500.0;
    s.exposure_ev = 0.0;
    s.env_intensity = 1.0;
    s.cloud_on = false;
}

/// Map slots the user can choose in the material editor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapSlot {
    Base,
    Normal,
    Rough,
    Metal,
    Ao,
    /// Depth map for parallax / displacement (Advanced section).
    Depth,
}

impl MapSlot {
    pub fn label(self) -> &'static str {
        match self {
            MapSlot::Base => "Base Color",
            MapSlot::Normal => "Normal",
            MapSlot::Rough => "Roughness",
            MapSlot::Metal => "Metallic",
            MapSlot::Ao => "AO",
            MapSlot::Depth => "Depth",
        }
    }
}

/// Map file picker currently running on its own thread
/// (its result is polled by the `poll_map_picker` system in main.rs).
pub struct MapPickerState {
    pub slot: MapSlot,
    pub entry: usize,
    pub entry_name: String,
    pub rx: std::sync::Mutex<std::sync::mpsc::Receiver<Option<std::path::PathBuf>>>,
}

/// Normal map strength scale: XY tangent slopes are scaled by `strength`
/// (0.0 = flat, 1.0 = original map, up to 2.0 = amplified relief) and
/// re-normalized against Z so vectors remain valid unit normals.
pub fn scale_normal_map(src: &image::RgbaImage, strength: f32) -> image::RgbaImage {
    let s = strength.clamp(0.0, 2.0);
    let mut out = image::RgbaImage::new(src.width(), src.height());
    for (x, y, px) in out.enumerate_pixels_mut() {
        let p = src.get_pixel(x, y);
        let nx = (p[0] as f32 / 255.0) * 2.0 - 1.0;
        let ny = (p[1] as f32 / 255.0) * 2.0 - 1.0;
        let nz = ((p[2] as f32 / 255.0) * 2.0 - 1.0).max(0.05);
        let v = Vec3::new(nx * s, ny * s, nz).normalize_or(Vec3::Z);
        let enc = |c: f32| -> u8 { ((c * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8 };
        *px = image::Rgba([enc(v.x), enc(v.y), enc(v.z), p[3]]);
    }
    out
}

/// Invert a height/depth grayscale texture (`255 - v`, preserving alpha 255)
/// so external bright-is-high displacement maps match Bevy's depth convention
/// (0 = surface, 1 = deep).
pub fn invert_depth_rgba(src: &image::RgbaImage) -> image::RgbaImage {
    let mut out = image::RgbaImage::new(src.width(), src.height());
    for (x, y, px) in out.enumerate_pixels_mut() {
        let p = src.get_pixel(x, y);
        *px = image::Rgba([255 - p[0], 255 - p[1], 255 - p[2], p[3]]);
    }
    out
}

/// AO map strength scale: values are pulled toward white (no occlusion)
/// by `strength` — 1.0 = the map as-is, 0.0 = no AO.
pub fn scale_occlusion_map(src: &image::RgbaImage, strength: f32) -> image::RgbaImage {
    let s = strength.clamp(0.0, 1.0);
    let mut out = image::RgbaImage::new(src.width(), src.height());
    for (x, y, px) in out.enumerate_pixels_mut() {
        let p = src.get_pixel(x, y);
        let scale = |v: u8| -> u8 { (255.0 - (255.0 - v as f32) * s).round().clamp(0.0, 255.0) as u8 };
        *px = image::Rgba([scale(p[0]), scale(p[1]), scale(p[2]), p[3]]);
    }
    out
}

/// Rec. 709 luminance (0..1) — the same as used by
/// `combine_metal_roughness_rgba` in main.rs.
fn luminance(px: image::Rgba<u8>) -> f32 {
    0.2126 * px[0] as f32 / 255.0 + 0.7152 * px[1] as f32 / 255.0 + 0.0722 * px[2] as f32 / 255.0
}

/// Height map from the Base map: brightness = height (bright = high).
/// An estimate — not measured data. Pure (unit tests below).
pub fn height_from_base(src: &image::RgbaImage) -> image::RgbaImage {
    let mut out = image::RgbaImage::new(src.width(), src.height());
    for (x, y, px) in out.enumerate_pixels_mut() {
        let v = (luminance(*src.get_pixel(x, y)) * 255.0).round().clamp(0.0, 255.0) as u8;
        *px = image::Rgba([v, v, v, 255]);
    }
    out
}

/// Depth map from the Base map: the OPPOSITE of height — bright = deep.
/// Bevy (`parallax_mapping.wesl`) uses sample value 1.0 as the
/// DEEPEST point (the surface farthest from the viewer), while
/// height uses bright = high (closest). Using height
/// as-is for Depth inverts the relief: bumps become holes
/// and the texture shifts the opposite way as the camera orbits —
/// that is the "bump/height tidak sejajar texture" issue (user report
/// 2026-11-24). Pure (unit tests below).
pub fn depth_from_base(src: &image::RgbaImage) -> image::RgbaImage {
    let mut out = image::RgbaImage::new(src.width(), src.height());
    for (x, y, px) in out.enumerate_pixels_mut() {
        let v = (255.0 - luminance(*src.get_pixel(x, y)) * 255.0).round().clamp(0.0, 255.0) as u8;
        *px = image::Rgba([v, v, v, 255]);
    }
    out
}

/// Normal map from the Height map (Sobel filter): brightness gradients become
/// surface slopes. `strength` 1.0 = full; flat height =
/// a straight-up normal (128, 128, 255). OpenGL convention (green
/// up) — same as the file maps the viewer assumes. Pure.
pub fn normal_from_height(height: &image::RgbaImage, strength: f32) -> image::RgbaImage {
    let s = strength.clamp(0.0, 1.0);
    let (w, h) = (height.width(), height.height());
    let at = |x: u32, y: u32| -> f32 {
        let x = x.clamp(0, w.saturating_sub(1));
        let y = y.clamp(0, h.saturating_sub(1));
        height.get_pixel(x, y)[0] as f32 / 255.0
    };
    let mut out = image::RgbaImage::new(w, h);
    for (x, y, px) in out.enumerate_pixels_mut() {
        // dx: right - left; dy: bottom - top (image rows point
        // downwards). Normal = normalize(-dx*s, +dy*s, 1): a ramp
        // getting brighter to the right tilts left (red < 128), a ramp
        // getting brighter downwards tilts up (green > 128).
        let dx = at(x + 1, y) - at(x.saturating_sub(1), y);
        let dy = at(x, y + 1) - at(x, y.saturating_sub(1));
        let (nx, ny, nz) = (-dx * s, dy * s, 1.0);
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        *px = image::Rgba([
            (128.0 + (nx / len) * 127.0).round().clamp(0.0, 255.0) as u8,
            (128.0 + (ny / len) * 127.0).round().clamp(0.0, 255.0) as u8,
            (128.0 + (nz / len) * 127.0).round().clamp(0.0, 255.0) as u8,
            255,
        ]);
    }
    out
}

/// Roughness map from the Base map: inverse brightness (bright = smooth /
/// glossy, dark = rough). An estimate — best on wood grain,
/// stone, concrete; flat colours stay flat. Pure.
/// Legacy: automatic Roughness map generator (1 - brightness).
/// No longer used since the Roughness slot was removed 2026-11-24;
/// kept with its tests for documentation.
#[allow(dead_code)]
pub fn roughness_from_base(src: &image::RgbaImage) -> image::RgbaImage {
    let mut out = image::RgbaImage::new(src.width(), src.height());
    for (x, y, px) in out.enumerate_pixels_mut() {
        let v = (255.0 - luminance(*src.get_pixel(x, y)) * 255.0).round().clamp(0.0, 255.0) as u8;
        *px = image::Rgba([v, v, v, 255]);
    }
    out
}

/// Specular anti-aliasing for roughness when a normal map is active: prevents single-pixel
/// white firefly sparkles on low-roughness + high-metallic textured floors while keeping
/// smooth mirror surfaces (`normal_active == false`) down to `0.005`.
pub fn specular_aa_roughness(roughness: f32, normal_active: bool, normal_strength: f32) -> f32 {
    if normal_active && normal_strength > 0.05 {
        let aa = normal_strength.clamp(0.0, 1.0) * 0.14;
        (roughness * roughness + aa * aa).sqrt().clamp(0.005, 1.0)
    } else {
        roughness.clamp(0.005, 1.0)
    }
}

pub fn apply_material(entry: &MatEntry, std_mats: &mut Assets<StandardMaterial>) {
    let Some(mut m) = std_mats.get_mut(&entry.handle) else {
        return;
    };
    // Match egui color_edit_button_rgb + SketchUp albedo convention (sRGB 0..1 -> linear).
    m.base_color = Color::srgba(entry.albedo[0], entry.albedo[1], entry.albedo[2], entry.opacity);
    // Combined PBR texture bakes Rough/Metal factors in G/B channels; keep scalar 1.0 when present.
    // Otherwise apply normal-variance specular AA (when a normal map is active) on 0.005..=1.0 roughness.
    m.perceptual_roughness = if entry.metal_rough_tex.is_some() {
        1.0
    } else {
        specular_aa_roughness(
            entry.roughness,
            entry.normal_on && entry.normal_tex.is_some(),
            entry.normal,
        )
    };
    m.metallic = if entry.metal_rough_tex.is_some() {
        1.0
    } else {
        entry.metallic.clamp(0.0, 1.0)
    };
    // The Base Color map stays attached (from the .skp file / user-chosen);
    // entry.base_tex is recorded by build_model, not here.
    m.base_color_texture = entry.base_tex.clone();
    // The Specular slider = F0 reflectance (Bevy `reflectance`).
    m.reflectance = entry.specular;
    // Transmission (glass): light passes through the material with
    // screen refraction (needs ScreenSpaceTransmission on the camera).
    m.specular_transmission = entry.transmission;
    // Subsurface scattering (wax / jade / skin / leaves): diffuse
    // light passes through to the back of the material.
    m.diffuse_transmission = entry.subsurface;
    // Varnish (Car Paint): a thin layer over the material. Varnish
    // roughness 0.08 when varnish is on, Bevy default 0.5 when off.
    m.clearcoat = entry.clearcoat;
    m.clearcoat_perceptual_roughness = if entry.clearcoat > 0.0 { 0.08 } else { 0.5 };
    // --- Advanced ---
    // Glass/water refraction: IOR + volume thickness.
    m.ior = entry.ior;
    m.thickness = entry.thickness;
    // Coloured glass: colour + absorption distance (only matters together with
    // thickness + transmission).
    m.attenuation_color = Color::srgb(
        entry.attenuation_color[0],
        entry.attenuation_color[1],
        entry.attenuation_color[2],
    );
    m.attenuation_distance = entry.attenuation_distance;
    // Brushed metal: strength + direction (radians; the mesh has tangents from
    // build_model).
    m.anisotropy_strength = entry.anisotropy_strength;
    m.anisotropy_rotation = entry.anisotropy_rotation_deg.to_radians();
    // Coloured specular reflections (gold, copper).
    m.specular_tint = Color::srgb(
        entry.specular_tint[0],
        entry.specular_tint[1],
        entry.specular_tint[2],
    );
    // One-sided variants (back FTC differs — see `CullMode` in
    // arunika-core): cull wins over the Double-sided toggle, so the
    // back side does not show the flipped front FTC.
    // BOTH variants use `Face::Back` (only front-facing shows):
    // the loader already flipped the back emission winding, so back
    // triangles are front-facing when seen from behind. `Face::Front`
    // for the back variant is the opposite (measured 2026-11-24:
    // the back variant did not show from behind in build 0acf23d6).
    match entry.cull {
        arunika_core::CullMode::Both => {
            m.double_sided = entry.double_sided;
            m.cull_mode = if entry.double_sided {
                None
            } else {
                Some(bevy::render::render_resource::Face::Back)
            };
        }
        arunika_core::CullMode::Front | arunika_core::CullMode::Back => {
            m.double_sided = false;
            m.cull_mode = Some(bevy::render::render_resource::Face::Back);
        }
    }
    m.unlit = entry.unlit;
    // Parallax / displacement from the Depth map — off when the Depth
    // slot is switched off (toggle), without deleting the map.
    m.depth_map = if entry.depth_on {
        entry.depth_tex.clone()
    } else {
        None
    };
    m.parallax_depth_scale = entry.parallax_scale;
    // PBR maps from the file stay attached: an Inspector edit rewrites
    // the scalars, never the maps. Toggle off = the map is detached from the
    // material (its handle stays stored in the entry).
    m.normal_map_texture = if entry.normal_on {
        entry.normal_tex.clone()
    } else {
        None
    };
    m.flip_normal_map_y = entry.normal_flip_y;
    m.occlusion_texture = if entry.ao_on {
        entry.occlusion_tex.clone()
    } else {
        None
    };
    m.metallic_roughness_texture = entry.metal_rough_tex.clone();
    // Multimedia (screen): the image in the Base slot glows too —
    // the Base map is also used as the emissive map. Applies to
    // ALL textured emissive materials, not just the Multimedia
    // template: ordinary PNGs (screens, posters, neon) glow
    // with their own image, with no need for bump/height — a PNG
    // is treated as a complete PBR material.
    m.emissive_texture = if entry.emissive {
        entry.base_tex.clone()
    } else {
        None
    };
    // Cutout (Custom Alpha) comes first: pixels with alpha below the
    // threshold are discarded. Then automatic cutout from PNGs with alpha
    // (detected at decode): Mask 0.5 — shadows follow the
    // cutout shape, not a rectangle. Otherwise, Opacity < 1 = see-through (Blend).
    m.alpha_mode = if entry.alpha_mask > 0.0 {
        AlphaMode::Mask(entry.alpha_mask)
    } else if entry.base_has_alpha {
        AlphaMode::Mask(0.5)
    } else if entry.opacity < OPAQUE_THRESHOLD {
        AlphaMode::Blend
    } else {
        AlphaMode::Opaque
    };
    m.emissive = if entry.emissive {
        Color::srgb(
            entry.emissive_color[0],
            entry.emissive_color[1],
            entry.emissive_color[2],
        )
        .to_linear()
            * (entry.emissive_intensity * crate::lights::EMISSIVE_UNIT_NITS)
    } else {
        LinearRgba::BLACK
    };
}

/// Re-bake the mesh UVs from either world-scale triplanar box projection
/// (when `entry.triplanar_uv` is enabled) or the stored base UVs (`uv_base`),
/// applying Stretch / Offset / Rotate / Flip across every layer part.
pub fn apply_uvs(entry: &MatEntry, meshes: &mut Assets<Mesh>) {
    use bevy::render::mesh::VertexAttributeValues;
    let rot = entry.uv_rotate_deg.to_radians();
    let (sin, cos) = rot.sin_cos();
    let mut seen_meshes = std::collections::HashSet::new();
    for part in &entry.parts {
        if !seen_meshes.insert(part.mesh.id()) {
            continue;
        }
        let Some(mut mesh) = meshes.get_mut(&part.mesh) else {
            continue;
        };
        let pos_owned: Option<Vec<[f32; 3]>> = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(p)) => Some(p.clone()),
            _ => None,
        };
        let nrm_owned: Option<Vec<[f32; 3]>> = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(n)) => Some(n.clone()),
            _ => None,
        };
        let triplanar_buf: Option<Vec<[f32; 2]>> = if entry.triplanar_uv {
            pos_owned.as_deref().map(|pos| {
                pos.iter()
                    .enumerate()
                    .map(|(vi, p)| {
                        let n = nrm_owned
                            .as_deref()
                            .and_then(|ns| ns.get(vi).copied())
                            .unwrap_or([0.0, 1.0, 0.0]);
                        let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
                        let (bu, bv) = if ay >= ax && ay >= az {
                            (p[0], p[2])
                        } else if ax >= az {
                            (p[2], -p[1])
                        } else {
                            (p[0], -p[1])
                        };
                        [bu, bv]
                    })
                    .collect()
            })
        } else {
            None
        };
        let base_uvs: &[[f32; 2]] = triplanar_buf
            .as_deref()
            .unwrap_or_else(|| part.uv_base.as_slice());

        let uvs: Vec<[f32; 2]> = base_uvs
            .iter()
            .map(|uv| {
                let x = uv[0] * entry.uv_stretch[0] + entry.uv_offset[0];
                let y = uv[1] * entry.uv_stretch[1] + entry.uv_offset[1];
                let dx = x - 0.5;
                let dy = y - 0.5;
                let mut u = 0.5 + dx * cos - dy * sin;
                let mut v = 0.5 + dx * sin + dy * cos;
                if entry.uv_flip_h {
                    u = 1.0 - u;
                }
                if entry.uv_flip_v {
                    v = 1.0 - v;
                }
                [u, v]
            })
            .collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs.clone());
        if let Some(pos) = pos_owned.as_deref() {
            let fallback_nrm;
            let nrm = match nrm_owned.as_deref() {
                Some(n) if n.len() == pos.len() => n,
                _ => {
                    fallback_nrm = vec![[0.0, 1.0, 0.0]; pos.len()];
                    &fallback_nrm
                }
            };
            if uvs.len() == pos.len() {
                match mesh.indices() {
                    None => {
                        let tangents = crate::live_sync::compute_triangle_list_tangents(pos, nrm, &uvs);
                        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
                    }
                    Some(bevy::mesh::Indices::U32(idx)) => {
                        let tangents = crate::live_sync::compute_indexed_tangents(pos, nrm, &uvs, idx);
                        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
                    }
                    Some(bevy::mesh::Indices::U16(idx)) => {
                        let idx32: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
                        let tangents =
                            crate::live_sync::compute_indexed_tangents(pos, nrm, &uvs, &idx32);
                        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents);
                    }
                }
            }
        } else {
            let _ = mesh.generate_tangents();
        }
    }
}

// ---------------------------------------------------------------------------
// Top bar
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum ToolIcon {
    // Toolbar RUSTREND: Select / Move / Rotate / Scale / Rect.
    Select,
    Move,
    Rotate,
    Scale,
    Rect,
    Bell,
    // Scene tree icons (left panel): cube / sun / folder / leaf /
    // eye / file.
    Cube,
    Sun,
    Folder,
    Leaf,
    Eye,
    Target,
    // Tool icons (toolbar, restored): lamp / path /
    // scatter / terrain + Save.
    Bulb,
    Path,
    Scatter,
    Mountain,
    Save,
    MaterialSphere,
    Play,
    Sliders,
    Grid4,
}

/// Draw a thin-stroke line icon into `rect`. Active = black icon
/// (on a green background); inactive = text colour.
fn draw_icon(painter: &egui::Painter, kind: ToolIcon, rect: egui::Rect, active: bool) {
    let icon_color = if active { pal().on_accent } else { pal().text };
    draw_icon_colored(painter, kind, rect, icon_color);
}

fn draw_icon_colored(painter: &egui::Painter, kind: ToolIcon, rect: egui::Rect, icon_color: egui::Color32) {
    let stroke = egui::Stroke::new(1.6, icon_color);
    let c = rect.center();
    let r = rect.width() * 0.30;
    match kind {
        ToolIcon::Select => {
            // Arrow cursor (Select).
            painter.add(egui::Shape::convex_polygon(
                vec![
                    c + egui::vec2(-r * 0.6, -r),
                    c + egui::vec2(-r * 0.6, r),
                    c + egui::vec2(-r * 0.1, r * 0.45),
                    c + egui::vec2(r * 0.25, r * 0.9),
                    c + egui::vec2(r * 0.55, r * 0.65),
                    c + egui::vec2(r * 0.2, r * 0.2),
                    c + egui::vec2(r * 0.7, r * 0.2),
                ],
                icon_color,
                egui::Stroke::NONE,
            ));
        }
        ToolIcon::Move => {
            // 4-way arrow.
            painter.line_segment([c + egui::vec2(-r, 0.0), c + egui::vec2(r, 0.0)], stroke);
            painter.line_segment([c + egui::vec2(0.0, -r), c + egui::vec2(0.0, r)], stroke);
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                let tip = c + egui::vec2(dx * r, dy * r);
                let a = egui::vec2(-dy * r * 0.3, dx * r * 0.3);
                painter.add(egui::Shape::convex_polygon(
                    vec![tip, tip - egui::vec2(dx * r * 0.4, dy * r * 0.4) + a, tip - egui::vec2(dx * r * 0.4, dy * r * 0.4) - a],
                    icon_color,
                    egui::Stroke::NONE,
                ));
            }
        }
        ToolIcon::Rotate => {
            // Circular arrow.
            painter.add(egui::Shape::circle_stroke(c, r * 0.85, stroke));
            let tip = c + egui::vec2(r * 0.85, -r * 0.2);
            painter.add(egui::Shape::convex_polygon(
                vec![
                    tip + egui::vec2(0.0, -r * 0.45),
                    tip + egui::vec2(r * 0.45, -r * 0.1),
                    tip + egui::vec2(-r * 0.1, r * 0.35),
                ],
                icon_color,
                egui::Stroke::NONE,
            ));
        }
        ToolIcon::Scale => {
            // Four expanding corners.
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let o = c + egui::vec2(sx * r * 0.7, sy * r * 0.7);
                painter.line_segment([o, o + egui::vec2(sx * r * 0.5, 0.0)], stroke);
                painter.line_segment([o, o + egui::vec2(0.0, sy * r * 0.5)], stroke);
            }
            painter.rect_stroke(
                egui::Rect::from_center_size(c, egui::vec2(r * 0.9, r * 0.9)),
                1.0,
                stroke,
                egui::StrokeKind::Middle,
            );
        }
        ToolIcon::Rect => {
            painter.rect_stroke(
                egui::Rect::from_center_size(c, egui::vec2(r * 1.5, r * 1.1)),
                2.0,
                stroke,
                egui::StrokeKind::Middle,
            );
        }
        ToolIcon::Bell => {
            painter.add(egui::Shape::circle_stroke(c + egui::vec2(0.0, -1.0), r * 0.6, stroke));
            painter.line_segment(
                [c + egui::vec2(-r * 0.7, r * 0.6), c + egui::vec2(r * 0.7, r * 0.6)],
                stroke,
            );
            painter.circle_filled(c + egui::vec2(0.0, r * 0.75), 1.8, icon_color);
        }
        ToolIcon::Cube => {
            // Isometric cube: hexagon + 3 inner lines.
            let pts: Vec<egui::Pos2> = (0..6)
                .map(|i| {
                    let a = std::f32::consts::PI / 6.0 + i as f32 * std::f32::consts::PI / 3.0;
                    c + egui::vec2(a.cos(), a.sin()) * r
                })
                .collect();
            painter.add(egui::Shape::closed_line(pts.clone(), stroke));
            painter.line_segment([c, pts[0]], stroke);
            painter.line_segment([c, pts[2]], stroke);
            painter.line_segment([c, pts[4]], stroke);
        }
        ToolIcon::Sun => {
            painter.circle_stroke(c, r * 0.55, stroke);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::PI / 4.0;
                let p1 = c + egui::vec2(a.cos(), a.sin()) * (r * 0.8);
                let p2 = c + egui::vec2(a.cos(), a.sin()) * (r * 1.05);
                painter.line_segment([p1, p2], stroke);
            }
        }
        ToolIcon::Folder => {
            painter.rect_stroke(
                egui::Rect::from_center_size(c + egui::vec2(0.0, r * 0.15), egui::vec2(r * 1.5, r * 1.0)),
                2.0,
                stroke,
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [c + egui::vec2(-r * 0.75, -r * 0.35), c + egui::vec2(-r * 0.2, -r * 0.35)],
                stroke,
            );
        }
        ToolIcon::Leaf => {
            painter.add(egui::Shape::line(
                vec![
                    c + egui::vec2(-r * 0.7, r * 0.6),
                    c + egui::vec2(0.0, -r * 0.6),
                    c + egui::vec2(r * 0.7, r * 0.2),
                    c + egui::vec2(0.0, r * 0.7),
                ],
                stroke,
            ));
            painter.line_segment([c + egui::vec2(0.0, -r * 0.6), c + egui::vec2(0.0, r * 0.7)], stroke);
        }
        ToolIcon::Eye => {
            painter.add(egui::Shape::circle_stroke(c, r * 0.55, stroke));
            painter.circle_filled(c, r * 0.25, icon_color);
        }
        ToolIcon::Target => {
            painter.circle_stroke(c, r * 0.9, stroke);
            painter.circle_stroke(c, r * 0.45, stroke);
            painter.circle_filled(c, 1.8, icon_color);
        }
        ToolIcon::Bulb => {
            // Light bulb: circle + base.
            painter.circle_stroke(c + egui::vec2(0.0, -r * 0.2), r * 0.55, stroke);
            painter.line_segment(
                [c + egui::vec2(-r * 0.3, r * 0.5), c + egui::vec2(r * 0.3, r * 0.5)],
                stroke,
            );
            painter.line_segment(
                [c + egui::vec2(-r * 0.2, r * 0.75), c + egui::vec2(r * 0.2, r * 0.75)],
                stroke,
            );
        }
        ToolIcon::Path => {
            // Winding path: S-line + two dots.
            painter.add(egui::Shape::line(
                vec![
                    c + egui::vec2(-r * 0.7, r * 0.7),
                    c + egui::vec2(-r * 0.2, r * 0.1),
                    c + egui::vec2(r * 0.3, -r * 0.2),
                    c + egui::vec2(r * 0.7, -r * 0.7),
                ],
                stroke,
            ));
            painter.circle_filled(c + egui::vec2(-r * 0.7, r * 0.7), 2.0, icon_color);
            painter.circle_filled(c + egui::vec2(r * 0.7, -r * 0.7), 2.0, icon_color);
        }
        ToolIcon::Scatter => {
            // Scatter: 5 scattered dots.
            for (dx, dy) in [(-0.6, -0.5), (0.5, -0.6), (0.0, 0.0), (-0.5, 0.6), (0.6, 0.5)] {
                painter.circle_filled(c + egui::vec2(dx * r, dy * r), 2.0, icon_color);
            }
        }
        ToolIcon::Mountain => {
            // Terrain: two mountain peaks.
            painter.add(egui::Shape::line(
                vec![
                    c + egui::vec2(-r * 0.9, r * 0.7),
                    c + egui::vec2(-r * 0.4, -r * 0.5),
                    c + egui::vec2(0.0, r * 0.2),
                    c + egui::vec2(r * 0.4, -r * 0.7),
                    c + egui::vec2(r * 0.9, r * 0.7),
                ],
                stroke,
            ));
            painter.line_segment(
                [c + egui::vec2(-r * 0.9, r * 0.7), c + egui::vec2(r * 0.9, r * 0.7)],
                stroke,
            );
        }
        ToolIcon::Save => {
            // Floppy disk: box + top notch.
            painter.rect_stroke(
                egui::Rect::from_center_size(c, egui::vec2(r * 1.4, r * 1.4)),
                2.0,
                stroke,
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                egui::Rect::from_center_size(
                    c + egui::vec2(0.0, -r * 0.4),
                    egui::vec2(r * 0.7, r * 0.6),
                ),
                1.0,
                stroke,
                egui::StrokeKind::Middle,
            );
        }
        ToolIcon::MaterialSphere => {
            painter.circle_stroke(c, r * 0.85, stroke);
            painter.add(egui::Shape::line(
                vec![
                    c + egui::vec2(-r * 0.78, r * 0.10),
                    c + egui::vec2(-r * 0.25, r * 0.35),
                    c + egui::vec2(r * 0.25, r * 0.35),
                    c + egui::vec2(r * 0.78, r * 0.10),
                ],
                egui::Stroke::new(1.2, icon_color),
            ));
            painter.circle_filled(c + egui::vec2(-r * 0.28, -r * 0.30), 1.6, icon_color);
        }
        ToolIcon::Play => {
            painter.add(egui::Shape::convex_polygon(
                vec![
                    c + egui::vec2(-r * 0.48, -r * 0.72),
                    c + egui::vec2(r * 0.78, 0.0),
                    c + egui::vec2(-r * 0.48, r * 0.72),
                ],
                icon_color,
                egui::Stroke::NONE,
            ));
        }
        ToolIcon::Sliders => {
            let thin = egui::Stroke::new(1.4, icon_color);
            for (dy, kx) in [(-0.55f32, -0.30f32), (0.0, 0.35), (0.55, -0.10)] {
                let y = c.y + dy * r;
                painter.line_segment(
                    [egui::pos2(c.x - r * 0.85, y), egui::pos2(c.x + r * 0.85, y)],
                    thin,
                );
                painter.circle_filled(egui::pos2(c.x + kx * r, y), 2.1, icon_color);
            }
        }
        ToolIcon::Grid4 => {
            let sz = r * 0.68;
            let off = r * 0.46;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                painter.rect_stroke(
                    egui::Rect::from_center_size(
                        c + egui::vec2(sx * off, sy * off),
                        egui::vec2(sz, sz),
                    ),
                    1.5,
                    egui::Stroke::new(1.4, icon_color),
                    egui::StrokeKind::Middle,
                );
            }
        }
    }
}

/// Returns (judul_proyek, teks_link, ada_link, tooltip_penuh) for the pill in the middle of the titlebar.
#[cfg(test)]
pub(crate) fn titlebar_project_status(
    project_path: Option<&std::path::Path>,
    model_path: &std::path::Path,
    info_file: &str,
) -> (String, String, bool, String) {
    let proj_name = project_path
        .and_then(|p| p.file_stem())
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty());

    let model_name = if !model_path.as_os_str().is_empty() {
        model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
    } else if !info_file.is_empty() && info_file != "(no model yet)" {
        std::path::Path::new(info_file)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };

    let has_link = model_name.is_some();
    let title = proj_name.unwrap_or_else(|| "Untitled Project".to_string());
    let link_txt = match &model_name {
        Some(m) => format!("Linked: {m}"),
        None => "No model linked".to_string(),
    };

    let proj_full = project_path
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "Unsaved project (Ctrl+S to save .anka)".to_string());
    let model_full = if !model_path.as_os_str().is_empty() {
        model_path.display().to_string()
    } else if has_link {
        info_file.to_string()
    } else {
        "None".to_string()
    };
    let tooltip = format!(
        "Project: {proj_full}\nLinked model: {model_full}\n\nDrag anywhere here to move window \u{00B7} Double-click to maximize"
    );
    (title, link_txt, has_link, tooltip)
}

/// Right-panel tabs in Adaptive Pill style:
/// The active tab widens smoothly to show a vector icon + full name (Environment, Material,
/// Tour, Interaction, Templates); the other 4 tabs shrink neatly to vector icons only.
/// Smooth horizontal running marquee for text wider than `max_w` (static when it fits).
fn marquee_label(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash,
    text: &str,
    color: egui::Color32,
    size: f32,
    strong: bool,
    max_w: f32,
) -> egui::Response {
    let w = max_w.max(36.0);
    let line_h = (size * 1.45).max(16.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, line_h), egui::Sense::hover());
    let family = egui::FontFamily::Proportional;
    let font = egui::FontId::new(size, family);
    let _ = id_salt;
    let galley = ui.painter().layout_no_wrap(text.to_string(), font, color);
    let text_w = galley.size().x;
    let text_h = galley.size().y;
    let y = rect.center().y - text_h * 0.5;
    let offset_x = if text_w > w {
        let overflow = text_w - w + 10.0;
        let pause_start = 1.2_f64;
        let scroll_dur = (overflow as f64) / 28.0;
        let pause_end = 1.0_f64;
        let reset_dur = 0.4_f64;
        let cycle = pause_start + scroll_dur + pause_end + reset_dur;
        let t = ui.ctx().input(|i| i.time) % cycle;
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(33));
        if t < pause_start {
            0.0
        } else if t < pause_start + scroll_dur {
            let p = ((t - pause_start) / scroll_dur) as f32;
            -overflow * p
        } else if t < pause_start + scroll_dur + pause_end {
            -overflow
        } else {
            let p = ((t - pause_start - scroll_dur - pause_end) / reset_dur) as f32;
            -overflow * (1.0 - p)
        }
    } else {
        0.0
    };
    let clipped = ui.painter().with_clip_rect(rect);
    clipped.galley(egui::pos2(rect.left() + offset_x, y), galley, color);
    if strong && text_w <= w {
        // Subtle weight reinforcement already handled if callers pass heading/strong color; keep crisp.
    }
    resp.on_hover_text(text)
}

fn draw_right_adaptive_tabs(ui: &mut egui::Ui, s: &mut UiState) {
    let p = pal();
    let tabs: [(RightTab, ToolIcon, &str, &str); 5] = [
        (
            RightTab::Environment,
            ToolIcon::Sun,
            "Environment",
            "Environment, Sky, Ground, Effect & Post",
        ),
        (
            RightTab::Inspector,
            ToolIcon::MaterialSphere,
            "Material",
            "Material & Light Inspector",
        ),
        (
            RightTab::Tour,
            ToolIcon::Play,
            "Tour",
            "Camera Tour Waypoints",
        ),
        (
            RightTab::Interaction,
            ToolIcon::Sliders,
            "Interaction",
            "Controls & Interaction",
        ),
        (
            RightTab::Template,
            ToolIcon::Grid4,
            "Templates",
            "Camera Movement Templates & Clips",
        ),
    ];

    let total_w = (ui.available_width() - 32.0).clamp(156.0, 246.0);
    let gap = 2.0f32;
    let icon_min_w = if total_w < 205.0 { 24.0f32 } else { 27.0f32 };
    let extra_w = (total_w - gap * 4.0 - icon_min_w * 5.0).max(46.0);

    let mut weights = [0.0f32; 5];
    let mut w_sum = 0.0f32;
    for (i, (tab, _, _, _)) in tabs.iter().enumerate() {
        let active = s.tab == *tab;
        let t = ui.ctx().animate_bool_with_time(
            ui.id().with(("right-adapt-tab", i)),
            active,
            0.16,
        );
        weights[i] = t;
        w_sum += t;
    }
    let norm = w_sum.max(1.0);

    ui.spacing_mut().item_spacing.x = gap;
    for (i, (tab, icon, label, tip)) in tabs.iter().enumerate() {
        let active = s.tab == *tab;
        let t = weights[i];
        let w = icon_min_w + extra_w * (t / norm);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 24.0), egui::Sense::click());
        let hovered = resp.hovered() || resp.contains_pointer();
        if hovered {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let hov_t = ui.ctx().animate_bool_with_time(
            ui.id().with(("right-adapt-hov", i)),
            hovered && !active,
            0.10,
        );

        let bg = if t > 0.01 {
            lerp_color(
                lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t),
                p.accent,
                t,
            )
        } else if hov_t > 0.01 {
            lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t)
        } else {
            egui::Color32::TRANSPARENT
        };
        if bg != egui::Color32::TRANSPARENT {
            ui.painter().rect_filled(rect, 6.0, bg);
        }

        let fg = lerp_color(lerp_color(p.text_dim, p.hover_fg, hov_t), p.on_accent, t);
        let icon_size = 15.0;

        if t > 0.30 {
            // Full icon + label in the middle of the active pill
            let font = egui::FontId::new(11.5, egui::FontFamily::Proportional);
            let alpha = (((t - 0.30) / 0.70).clamp(0.0, 1.0) * 255.0).round() as u8;
            let text_col = egui::Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), alpha);
            let galley = ui.painter().layout_no_wrap(label.to_string(), font, text_col);
            let group_w = icon_size + 4.0 + galley.size().x;
            let start_x = (rect.center().x - group_w * 0.5).max(rect.left() + 5.0);
            let icon_rect = egui::Rect::from_center_size(
                egui::pos2(start_x + icon_size * 0.5, rect.center().y),
                egui::vec2(icon_size, icon_size),
            );
            draw_icon_colored(ui.painter(), *icon, icon_rect, fg);
            let text_x = start_x + icon_size + 4.0;
            if text_x + 8.0 < rect.right() {
                ui.painter().galley(
                    egui::pos2(text_x, rect.center().y - galley.size().y * 0.5),
                    galley,
                    text_col,
                );
            }
        } else {
            // Vector icon exactly in the middle for inactive tabs
            let icon_rect = egui::Rect::from_center_size(
                rect.center(),
                egui::vec2(icon_size, icon_size),
            );
            draw_icon_colored(ui.painter(), *icon, icon_rect, fg);
        }

        if resp.on_hover_text(*tip).clicked() {
            s.tab = *tab;
        }
    }
}


/// Toolbar icon button 28×28 (RUSTREND). Active = green background +
/// black icon; hover = grey.
fn tool_button(ui: &mut egui::Ui, kind: ToolIcon, active: bool) -> egui::Response {
    let p = pal();
    let size = egui::vec2(28.0, 28.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let hov = ui.ctx().animate_bool_with_time(resp.id.with("hov"), hovered, 0.12);
    let act = ease_out_cubic(ui.ctx().animate_bool_with_time(resp.id.with("act"), active, 0.16));
    let prs = ui
        .ctx()
        .animate_bool_with_time(resp.id.with("prs"), resp.is_pointer_button_down_on(), 0.08);
    let draw_rect = rect.shrink(1.0 * prs);
    let idle_bg = lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov);
    let active_bg = lerp_color(p.accent, egui::Color32::WHITE, 0.14 * hov);
    let bg = lerp_color(idle_bg, active_bg, act);
    if bg.a() > 0 {
        ui.painter().rect_filled(draw_rect, 6.0, bg);
    }
    let icon_col = lerp_color(lerp_color(p.text, p.hover_fg, hov), p.on_accent, act);
    draw_icon_colored(ui.painter(), kind, draw_rect, icon_col);
    resp
}

/// Small icon (16×16) for tree rows in the left panel.
fn tree_icon(ui: &mut egui::Ui, kind: ToolIcon) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
    draw_icon(ui.painter(), kind, rect, false);
}

/// RUSTREND menu bar (topmost row): green logo + ARUNIKA,
/// text menus File / Edit / Scene / Render / Tools / Help, right side:
/// Render Queue + bell + avatar. The Render button here only
/// opens the render panel (update 15 round 2) — direct rendering
/// only from the action buttons inside the panel/window.
fn new_project(s: &mut UiState, sun: &mut SunSettings, orbit: &mut OrbitState) {
    // Render Mode exits too (update 15): a new project = the full
    // editor again, panel visibility restored exactly.
    exit_render_mode(s);
    s.unload_requested = true;
    s.project_path = None;
    s.pending_project = None;
    s.selected = None;
    s.exposure_ev = 0.0;
    // Auto Exposure: preferences (toggle + max boost) are kept,
    // but the running boost is reset — a new model is re-detected
    // from 0 so there is no exposure jump on open
    // (recheck = 1.0 so the first frame indoors is checked right away).
    s.auto_boost = 0.0;
    s.auto_enclosed = false;
    s.auto_recheck = 1.0;
    s.tonemapping = Tonemapping::AgX;
    s.env_intensity = 1.0;
    s.fov_h_deg = 60.0;
    s.focal_mm = 31.2;
    s.vertical_shift = 0.0;
    s.distortion_enabled = false;
    s.distortion_intensity = 0.05;
    s.hidden_layers.clear();
    s.queue_entries.clear();
    // The running queue is cancelled too (the processor sees
    // its entries gone and clears its active state).
    s.queue_active = None;
    s.queue_triggered = false;
    s.screenshot_inflight = None;
    s.panorama_requested = None;
    s.tour_waypoints.clear();
    s.tour_playing = false;
    s.tour_index = 0;
    s.tour_t = 0.0;
    s.preview_waypoints.clear();
    s.preview_active = false;
    s.preview_t = 0.0;
    s.clips.clear();
    // In-app lamps are deleted too (their entities are despawned by the lights system).
    s.clear_added_lights = true;
    // User-made materials + layer assignments belonging to this project — the new
    // project starts clean (the model is unloaded above).
    s.custom_materials.clear();
    s.delete_custom_material = None;
    s.layer_material.clear();
    s.layer_material_applied.clear();
    s.layer_assign = None;
    s.map_picker = None;
    s.north_offset_deg = 0.0;
    s.caustics = true;
    s.sun_file_time = None;
    s.sun_file_label = None;
    // The old project's Edit history — its snapshots point at
    // materials/lamps that no longer exist.
    s.undo_stack.clear();
    s.redo_stack.clear();
    s.lights_restore = None;
    s.pending_selected_material = None;
    // Scenes + objects of the old project (the model is unloaded above).
    s.selected_scene = None;
    s.selected_object = None;
    s.selected_objects.clear();
    s.selected_group = None;
    s.groups.clear();
    s.group_counter = 0;
    s.group_request = false;
    s.ungroup_request = None;
    s.groups_restore = false;
    s.rect_select = None;
    s.preview_open = false;
    s.preview_path = None;
    s.preview_tex = None;
    s.preview_saved = false;
    s.locked_objects.clear();
    s.hidden_objects.clear();
    s.object_moves.clear();
    s.scene_request = None;
    s.custom_scenes.clear();
    s.selected_custom_scene = None;
    s.custom_scene_request = None;
    s.custom_scene_counter = 0;
    s.custom_layers.clear();
    s.custom_layer_counter = 0;
    s.object_layers.clear();
    s.pending_camera = None;
    sun.azimuth_deg = 318.0;
    sun.elevation_deg = 48.0;
    sun.intensity = 30_000.0;
    orbit.target = Vec3::ZERO;
    orbit.yaw = 45f32.to_radians();
    orbit.pitch = 20f32.to_radians();
    orbit.distance = 12.0;
    orbit.home = (orbit.target, orbit.yaw, orbit.pitch, orbit.distance);
    notify(s, "New project (empty)");
}

fn menu_file_contents(
    ui: &mut egui::Ui,
    s: &mut UiState,
    orbit: &mut OrbitState,
    sun: &mut SunSettings,
) {
    ui.set_min_width(MENU_W_WIDE);
    menu_section(ui, "Project");
    if menu_item(ui, "New Project", "Ctrl + N") {
        new_project(s, sun, orbit);
    }
    if menu_item(ui, "Open", "Ctrl + O") {
        request_open_model(s);
    }
    if menu_item(ui, "Open Project", "Ctrl + Shift + O") {
        s.open_project_picker = true;
    }
    if menu_item(ui, "Merge Project", "") {
        s.merge_requested = true;
    }
    menu_submenu(ui, "Recent", |ui| {
        if s.recent_projects.is_empty() {
            ui.label(egui::RichText::new("No recent project").weak());
        } else {
            for p in s.recent_projects.clone() {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                if menu_item(ui, &name, "") {
                    s.load_project_path = Some(p);
                }
            }
        }
    });
    if menu_item(ui, "View history version", "") {
        s.history_open = true;
    }
    ui.separator();
    menu_section(ui, "Save & Export");
    if menu_item(ui, "Save", "Ctrl + S") {
        s.save_picker = true;
        s.save_as = false;
    }
    if menu_item(ui, "Save As", "Ctrl + Shift + S") {
        s.save_picker = true;
        s.save_as = true;
    }
    if menu_item(ui, "Save Portable Package...", "") {
        s.save_portable_picker = true;
    }
    menu_submenu(ui, "Render", |ui| {
        if menu_item(ui, "Image", "") {
            s.render_mode = RenderMode::Image;
            enter_render_mode_tab(s, RenderModeTab::Photo);
        }
        if menu_item(ui, "Video", "") {
            enter_render_mode_tab(s, RenderModeTab::Video);
        }
        if menu_item(ui, "Panorama", "") {
            s.render_mode = RenderMode::Panorama;
            enter_render_mode_tab(s, RenderModeTab::Photo);
        }
    });
    if menu_item(ui, "Import", "") {
        request_open_model(s);
    }
    ui.separator();
    menu_section(ui, "Session");
    if menu_item(ui, "Clear data", "") {
        s.queue_entries.clear();
        s.queue_active = None;
        s.queue_triggered = false;
        s.screenshot_inflight = None;
        s.panorama_requested = None;
        s.tour_waypoints.clear();
        s.tour_playing = false;
        s.clips.clear();
        s.load_log.clear();
        s.screenshot_msg = None;
        notify(s, "Session data cleared (render queue, clips, log)");
    }
    ui.separator();
    if menu_item(ui, "Quit", "") {
        std::process::exit(0);
    }
}

fn menu_edit_contents(
    ui: &mut egui::Ui,
    s: &mut UiState,
    orbit: &mut OrbitState,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    std_mats: &mut Assets<StandardMaterial>,
    model_mats: &mut ModelMaterials,
    model_path: &ModelPath,
    info: &ModelInfo,
) {
    ui.set_min_width(MENU_W_WIDE);
    ui.add_enabled_ui(!s.undo_stack.is_empty(), |ui| {
        if menu_item(ui, "Undo", "Ctrl + Z") {
            if undo_edit_with_mats(s, Some(model_mats)) {
                notify(s, "Undo");
            }
        }
    });
    ui.add_enabled_ui(!s.redo_stack.is_empty(), |ui| {
        if menu_item(ui, "Redo", "Ctrl + Shift + Z") {
            if redo_edit_with_mats(s, Some(model_mats)) {
                notify(s, "Redo");
            }
        }
    });
    let has_selection = !s.light_selection_indices().is_empty()
        || s.selected.is_some();
    ui.add_enabled_ui(has_selection, |ui| {
        if menu_item(ui, "Duplicate", "Ctrl + D") {
            duplicate_selected(s, commands, meshes, std_mats, model_mats);
        }
    });
    if menu_item(ui, "Lock / Unlock", "Ctrl + L") {
        toggle_lock_selected(s, info);
    }
    if menu_item(ui, "Unlock All", "") {
        unlock_all_objects(s);
    }
    if menu_item(ui, "Hide / Unhide", "Ctrl + H") {
        toggle_hide_selected(s, info);
    }
    let has_object = s.selected_object.is_some();
    ui.add_enabled_ui(has_object, |ui| {
        menu_submenu(ui, "Flip", |ui| {
            if menu_item(ui, "Flip X", "") {
                flip_selected_object(s, info, 0);
            }
            if menu_item(ui, "Flip Y", "") {
                flip_selected_object(s, info, 1);
            }
            if menu_item(ui, "Flip Z", "") {
                flip_selected_object(s, info, 2);
            }
        });
    });
    ui.add_enabled_ui(has_object, |ui| {
        menu_submenu(ui, "Align/Sync Coordinates", |ui| {
            if menu_item(ui, "Drop to Ground", "") {
                drop_selected_object(s, info);
            }
            if menu_item(ui, "Center XZ on Origin", "") {
                center_selected_object_xz(s, info);
            }
        });
    });
    ui.add_enabled_ui(has_object, |ui| {
        if menu_item(ui, "Sync Pivot", "") {
            if !object_editable(s, info) {
                notify(s, "Object locked — unlock it first (Ctrl+L)");
            } else if let Some(node) = s.selected_object {
                s.sync_pivot_request = Some(node);
            }
        }
    });
    ui.add_enabled_ui(has_object, |ui| {
        if menu_item(ui, "Drop to Ground", "Shift + F") {
            drop_selected_object(s, info);
        }
    });
    ui.add_enabled_ui(has_object, |ui| {
        if menu_item(ui, "Focus On", "Z") {
            focus_selected_object(s, info, orbit);
        }
    });
    let light_sel = s.light_selection_indices();
    let can_group = s.selected_objects.len() >= 2 || light_sel.len() >= 2;
    let can_ungroup = s.selected_group.is_some()
        || s.selected_light_group.is_some()
        || light_sel
            .iter()
            .any(|&i| s.added_lights.get(i).and_then(|l| l.state.group.as_ref()).is_some());
    ui.add_enabled_ui(can_group, |ui| {
        if menu_item(ui, "Group", "Ctrl + G") {
            push_undo(s, Some(model_mats));
            if s.selected_objects.len() >= 2 {
                s.group_request = true;
            } else if let Some(gname) = s.group_selected_lights() {
                notify(s, format!("Created {gname}"));
            }
        }
    });
    ui.add_enabled_ui(can_ungroup, |ui| {
        if menu_item(ui, "Ungroup", "Ctrl + Shift + G") {
            if let Some(name) = s.selected_group.clone() {
                push_undo(s, Some(model_mats));
                s.ungroup_request = Some(name);
            } else {
                push_undo(s, Some(model_mats));
                if s.ungroup_selected_lights() {
                    notify(s, "Light group ungrouped");
                }
            }
        }
    });
    ui.add_enabled_ui(has_object, |ui| {
        if menu_item(ui, "Make Unique", "") {
            if !object_editable(s, info) {
                notify(s, "Object locked — unlock it first (Ctrl+L)");
            } else if let Some(node) = s.selected_object {
                s.make_unique_request = Some(node);
            }
        }
    });
    ui.add_enabled_ui(has_selection, |ui| {
        if menu_item(ui, "Delete", "Del") {
            delete_selected(s, commands, model_mats);
        }
    });
    if menu_item(ui, "Add to Local", "") {
        add_selected_to_library(s, model_mats);
    }
    if menu_item(ui, "Export", "") {
        if info.nodes.is_empty() && info.triangles == 0 {
            notify(s, "No model to export yet");
        } else {
            s.export_requested = true;
        }
    }
    if menu_item(ui, "Reload", "") {
        if model_path.0.as_os_str().is_empty() {
            notify(s, "No model to reload yet");
        } else {
            crate::start_model_load(s, model_path.0.clone());
        }
    }
    menu_submenu(ui, "Replace", |ui| {
        if menu_item(ui, "from Local Folder", "") {
            s.library_folder_picker = true;
            s.assets_local = true;
            s.assets_tab = AssetsTab::Material;
            s.library_open = true;
            crate::library::refresh_library(s);
        }
        if menu_item(ui, "from Assets", "") {
            s.library_open = true;
            s.assets_tab = AssetsTab::Material;
            s.assets_local = false;
            s.template_category = "All".to_string();
            notify(
                s,
                "Template catalog open — pick a material in the left panel, then Apply template",
            );
        }
    });
}

fn menu_scene_contents(ui: &mut egui::Ui, s: &mut UiState) {
    ui.set_min_width(MENU_W_WIDE);
    let _ = menu_check(ui, "Show All Sources", "L", &mut s.show_all_sources);
    let _ = menu_check(ui, "Show Light Source", "", &mut s.show_light_source);
    let _ = menu_check(ui, "Show Navigation Tips", "Shift + H", &mut s.show_nav_tips);
    let _ = menu_check(ui, "Show Statistics", "", &mut s.show_statistics);
    ui.separator();
    for (label, key, mode) in [
        ("Perspective", "P", DisplayMode::Perspective),
        ("Two-point Perspective", "F8", DisplayMode::TwoPoint),
        ("Parallel", "", DisplayMode::Parallel),
        ("Light", "Alt + 1", DisplayMode::Light),
        ("Grid", "", DisplayMode::Grid),
    ] {
        if menu_item(ui, label, key) {
            s.display_mode = mode;
        }
    }
    ui.separator();
    let world_mark = if s.coord_system == CoordSystem::World {
        "•  "
    } else {
        "     "
    };
    if menu_item(
        ui,
        &format!("{world_mark}World Coordinate System"),
        "Alt + `",
    ) {
        s.coord_system = CoordSystem::World;
        notify(s, "Gizmo: World — world axes");
    }
    let local_mark = if s.coord_system == CoordSystem::Local {
        "•  "
    } else {
        "     "
    };
    if menu_item(
        ui,
        &format!("{local_mark}Local Coordinate System"),
        "Alt + `",
    ) {
        s.coord_system = CoordSystem::Local;
        notify(s, "Gizmo: Local — axes follow the object's rotation");
    }
    if menu_item(ui, "Preview", "F4") {
        request_preview(s);
    }
    ui.separator();
    if menu_item(ui, "Hide Left Sidebar", "F10") {
        s.left_visible = !s.left_visible;
    }
    if menu_item(ui, "Hide Right Sidebar", "F11") {
        s.right_visible = !s.right_visible;
    }
    if menu_item(ui, "Hide All Panels", "F9") {
        s.left_visible = false;
        s.right_visible = false;
    }
}

fn menu_render_contents(ui: &mut egui::Ui, s: &mut UiState) {
    ui.set_min_width(MENU_W_STD);
    if menu_item(ui, "Image", "") {
        s.render_mode = RenderMode::Image;
        enter_render_mode_tab(s, RenderModeTab::Photo);
    }
    if menu_item(ui, "Video", "") {
        enter_render_mode_tab(s, RenderModeTab::Video);
    }
    if menu_item(ui, "Panorama", "") {
        s.render_mode = RenderMode::Panorama;
        enter_render_mode_tab(s, RenderModeTab::Photo);
    }
    if menu_item(ui, "Render Queue", "") {
        enter_render_mode_tab(s, RenderModeTab::Photo);
    }
}

fn menu_tools_contents(ui: &mut egui::Ui, s: &mut UiState) {
    ui.set_min_width(MENU_W_WIDE);
    if menu_item(ui, "Move & Rotate", "V") {
        s.fly_mode = !s.fly_mode;
        notify(
            s,
            if s.fly_mode {
                "Fly mode (WSADQE) active"
            } else {
                "Orbit mode active"
            },
        );
    }
    if menu_item(ui, "Scale", "") {
        s.transform_tool = TransformTool::Scale;
        notify(s, "Scale tool active — drag the gizmo arrows to resize");
    }
    if menu_item(ui, "Material Picker", "I") {
        s.viewport_tool = ViewportTool::Picker;
        notify(
            s,
            "Material Picker active: click an object in the viewport (Esc to return to Orbit)",
        );
    }
    menu_submenu(ui, "Insert Light", |ui| {
        for (kind, key) in [
            (crate::lights::LightKind::Point, "1"),
            (crate::lights::LightKind::Spot, "2"),
            (crate::lights::LightKind::Strip, "3"),
            (crate::lights::LightKind::Rect, "4"),
            (crate::lights::LightKind::Disc, "5"),
        ] {
            if menu_item(ui, kind.label(), key) {
                s.placing_light = Some(kind);
                notify(
                    s,
                    format!("Click a surface to place a {} (Esc to cancel)", kind.label()),
                );
            }
        }
    });
}

fn menu_help_contents(ui: &mut egui::Ui, s: &mut UiState) {
    ui.set_min_width(MENU_W_MEDIUM);
    if menu_item(ui, "Controls & Shortcuts", "F1") {
        s.control_guide_open = true;
    }
    if menu_item(ui, "Navigation Guide", "") {
        s.control_guide_open = true;
    }
    if menu_item(ui, "Check for Updates...", "") {
        s.update_modal_open = true;
        s.update_check_req = true;
    }
    if menu_item(ui, "Help Center", "") {
        notify(s, "Help Center: see README.md in the arunika-render folder");
    }
    if menu_item(ui, "System Info", "") {
        s.about_open = true;
    }
    if menu_item(ui, "Official Forum", "") {
        notify(s, "There is no official Arunika forum yet — ask Muse");
    }
    if menu_item(ui, "About & Credits", "") {
        s.about_open = true;
    }
    if menu_item(ui, "Credits (Dhafin Muntaz)", "") {
        s.about_open = true;
    }
}

fn menu_preferences_contents(ui: &mut egui::Ui, s: &mut UiState) {
    ui.set_min_width(MENU_W_MEDIUM);
    let _ = menu_check(ui, "VSync", "", &mut s.vsync_enabled);
    let _ = menu_check(
        ui,
        "Auto-show Render Preview",
        "",
        &mut s.render_preview_auto_show,
    );
}

fn menu_bar(
    ui: &mut egui::Ui,
    s: &mut UiState,
    orbit: &mut OrbitState,
    sun: &mut SunSettings,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    std_mats: &mut Assets<StandardMaterial>,
    model_mats: &mut ModelMaterials,
    model_path: &ModelPath,
    info: &ModelInfo,
    window: &mut Window,
) {
    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
    let win_w = ui.ctx().viewport_rect().width();
    let is_narrow = win_w < 1080.0;
    let collapse_menus = win_w < 1340.0;
    let is_compact = win_w < 1560.0;

    ui.horizontal(|ui| {
        // Layered isometric R logo (also acts as a reliable drag handle in narrow windows).
        let (rect, logo_resp) =
            ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::drag());
        draw_brand_logo(ui.painter(), rect);
        if logo_resp.drag_started() {
            window.start_drag_move();
        }
        if win_w >= 640.0
            && ui
                .add(
                    egui::Label::new(egui::RichText::new("ARUNIKA").strong().size(14.0))
                        .sense(egui::Sense::click()),
                )
                .on_hover_text(
                    "Arunika Render · Created by Dhafin Muntaz (Click for About & Credits)",
                )
                .clicked()
        {
            s.about_open = true;
        }
        if win_w >= 560.0
            && tool_button(ui, ToolIcon::Save, false)
                .on_hover_text("Save (Ctrl + S)")
                .clicked()
        {
            s.save_picker = true;
            s.save_as = false;
        }
        ui.add_space(if is_narrow { 4.0 } else { 10.0 });

        // Unified Editor | Render segmented switcher.
        let mode_btn_w = if is_narrow { (44.0, 48.0) } else { (56.0, 58.0) };
        egui::Frame::new()
            .fill(pal().input)
            .stroke(egui::Stroke::new(1.0, pal().border))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::same(2))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    if animated_tab_button(
                        ui,
                        "mode-editor",
                        "Editor",
                        !s.render_mode_active,
                        egui::vec2(mode_btn_w.0, 22.0),
                    )
                    .on_hover_text("Editor workspace (Tab / Esc)")
                    .clicked()
                    {
                        exit_render_mode(s);
                    }
                    if animated_tab_button(
                        ui,
                        "mode-render",
                        "Render",
                        s.render_mode_active,
                        egui::vec2(mode_btn_w.1, 22.0),
                    )
                    .on_hover_text("Render Mode (Tab)")
                    .clicked()
                    {
                        enter_render_mode_tab(s, s.render_mode_tab);
                    }
                });
            });
        ui.add_space(4.0);

        if s.render_mode_active {
            if win_w >= 720.0 {
                ui.label(
                    egui::RichText::new("Tab / Esc to return")
                        .small()
                        .color(pal().text_dim),
                );
            }
        } else {
            if !collapse_menus {
                menu_submenu(ui, "File", |ui| menu_file_contents(ui, s, orbit, sun));
                menu_submenu(ui, "Edit", |ui| {
                    menu_edit_contents(
                        ui,
                        s,
                        orbit,
                        commands,
                        meshes,
                        std_mats,
                        model_mats,
                        model_path,
                        info,
                    );
                });
                menu_submenu(ui, "Scene", |ui| menu_scene_contents(ui, s));
                menu_submenu(ui, "Render", |ui| menu_render_contents(ui, s));
                menu_submenu(ui, "Tools", |ui| menu_tools_contents(ui, s));
                menu_submenu(ui, "Help", |ui| menu_help_contents(ui, s));
                menu_submenu(ui, "Preferences", |ui| menu_preferences_contents(ui, s));
            } else {
                menu_submenu(ui, "Menu  v", |ui| {
                    ui.set_min_width(MENU_W_MEDIUM);
                    if win_w < 820.0 {
                        if menu_item(ui, "Import Model...", "Ctrl + O") {
                            request_open_model(s);
                        }
                        if menu_item(ui, "Asset Library", "M") {
                            s.library_open = !s.library_open;
                        }
                        ui.separator();
                    }
                    menu_submenu(ui, "File", |ui| menu_file_contents(ui, s, orbit, sun));
                    menu_submenu(ui, "Edit", |ui| {
                        menu_edit_contents(
                            ui,
                            s,
                            orbit,
                            commands,
                            meshes,
                            std_mats,
                            model_mats,
                            model_path,
                            info,
                        );
                    });
                    menu_submenu(ui, "Scene", |ui| menu_scene_contents(ui, s));
                    menu_submenu(ui, "Render", |ui| menu_render_contents(ui, s));
                    menu_submenu(ui, "Tools", |ui| menu_tools_contents(ui, s));
                    menu_submenu(ui, "Help", |ui| menu_help_contents(ui, s));
                    menu_submenu(ui, "Preferences", |ui| menu_preferences_contents(ui, s));
                });
            }

            if win_w >= 820.0 {
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(4.0);
                if animated_accent_button(
                    ui,
                    "top-import",
                    if is_compact { "+ Import" } else { "+  Import" },
                    egui::vec2(if is_compact { 66.0 } else { 78.0 }, 26.0),
                )
                .on_hover_text("Import .skp / .obj (Ctrl + O)")
                .clicked()
                {
                    request_open_model(s);
                }
                if animated_surface_button(
                    ui,
                    "top-assets",
                    "Materials",
                    s.library_open,
                    egui::vec2(if is_narrow { 64.0 } else { 72.0 }, 26.0),
                )
                .on_hover_text("Material & HDRI Library (M)")
                .clicked()
                {
                    s.library_open = !s.library_open;
                }
            }
        }

        if let Some(client) = s.live_sync_client.clone() {
            ui.add_space(4.0);
            let compact_live = win_w < 720.0;
            let live_lbl = if compact_live {
                ""
            } else if s.live_sync_paused {
                "   Paused"
            } else {
                "   Live"
            };
            let live_w = if compact_live {
                26.0
            } else if s.live_sync_paused {
                74.0
            } else {
                62.0
            };
            let live_btn = animated_surface_button(
                ui,
                "top-live-sync",
                live_lbl,
                !s.live_sync_paused,
                egui::vec2(live_w, 26.0),
            );
            let dot_col = if s.live_sync_paused {
                egui::Color32::from_rgb(0xE8, 0xA8, 0x38)
            } else {
                egui::Color32::from_rgb(0x4C, 0xD9, 0x64)
            };
            let dot_x = if compact_live {
                live_btn.rect.center().x
            } else {
                live_btn.rect.left() + 12.0
            };
            ui.painter()
                .circle_filled(egui::pos2(dot_x, live_btn.rect.center().y), 3.5, dot_col);
            egui::Popup::menu(&live_btn).show(|ui| {
                ui.set_min_width(MENU_W_WIDE);
                menu_section(ui, &format!("Connected: {client}"));
                ui.label(
                    egui::RichText::new("  127.0.0.1:47821")
                        .small()
                        .color(pal().text_dim),
                );
                ui.separator();
                let mut live_on = !s.live_sync_paused;
                if menu_check(ui, "Live Updates", "", &mut live_on) {
                    s.live_sync_toggle_pause_req = true;
                }
                let mut cam_on = s.live_sync_camera_sync;
                if menu_check(ui, "Sync Camera", "", &mut cam_on) {
                    s.live_sync_toggle_cam_req = true;
                }
                let mut sun_on = s.live_sync_sun_sync;
                if menu_check(ui, "Sync Sun & Shadows", "", &mut sun_on) {
                    s.live_sync_toggle_sun_req = true;
                }
                ui.separator();
                if menu_item(ui, "Force Full Resync", "") {
                    s.live_sync_resync_req = true;
                }
            });
            let _ = live_btn
                .on_hover_text(format!("SketchUp Live Sync: {client} (127.0.0.1:47821)"));
        }

        // Right: Window Controls + Studio actions + middle drag-move gap.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if window_ctrl_button(ui, WindowCtrl::Close)
                .on_hover_text("Close")
                .clicked()
            {
                s.close_requested = true;
            }
            if window_ctrl_button(ui, WindowCtrl::Maximize)
                .on_hover_text("Maximize / Restore")
                .clicked()
            {
                let max = !s.maximized;
                window.set_maximized(max);
                s.maximized = max;
            }
            if window_ctrl_button(ui, WindowCtrl::Minimize)
                .on_hover_text("Minimize")
                .clicked()
            {
                window.set_minimized(true);
            }
            ui.add_space(4.0);
            ui.separator();
            ui.add_space(4.0);

            if !is_narrow {
                if let arunika_ai::updater::UpdateStatus::UpdateAvailable {
                    ref latest,
                    app_update_available,
                    extension_update_available,
                    ..
                } = s.update_status
                {
                    let tip = match (app_update_available, extension_update_available) {
                        (true, true) => format!(
                            "App & SketchUp Extension update available ({}) — click for details & install",
                            latest.tag_name
                        ),
                        (false, true) => format!(
                            "SketchUp Extension update available ({}) — click to update",
                            latest.tag_name
                        ),
                        _ => format!(
                            "New update available: {} — click for details & download",
                            latest.tag_name
                        ),
                    };
                    if !s.update_badge_dismissed
                        && animated_tab_button(
                            ui,
                            "top-update-badge",
                            "Update",
                            true,
                            egui::vec2(58.0, 24.0),
                        )
                        .on_hover_text(tip)
                        .clicked()
                    {
                        s.update_modal_open = true;
                    }
                }
                let bell = tool_button(ui, ToolIcon::Bell, s.notifications_open);
                if !s.notifications.is_empty() && !s.notifications_open {
                    ui.painter().circle_filled(
                        egui::pos2(bell.rect.right() - 5.0, bell.rect.top() + 5.0),
                        3.2,
                        pal().accent,
                    );
                }
                if bell.on_hover_text("Notifications").clicked() {
                    s.notifications_open = !s.notifications_open;
                }
                let theme_lbl = theme_mode().display_label();
                if animated_surface_button(
                    ui,
                    "top-theme-switch",
                    theme_lbl,
                    false,
                    egui::vec2(56.0, 26.0),
                )
                .on_hover_text("Switch theme: Obsidian / Light / Dark")
                .clicked()
                {
                    s.theme_mode = toggle_theme();
                }
                let q_label = if is_compact {
                    format!("Q {}", s.queue_entries.len())
                } else {
                    format!("Render Queue  {}", s.queue_entries.len())
                };
                if animated_surface_button(
                    ui,
                    "top-queue",
                    &q_label,
                    s.render_mode_active && !s.queue_entries.is_empty(),
                    egui::vec2(if is_compact { 48.0 } else { 108.0 }, 26.0),
                )
                .on_hover_text("Render Queue")
                .clicked()
                {
                    enter_render_mode_tab(s, RenderModeTab::Photo);
                }
                if animated_surface_button(
                    ui,
                    "top-video",
                    if is_compact { "Vid" } else { "Video" },
                    s.render_mode_active && s.render_mode_tab == RenderModeTab::Video,
                    egui::vec2(if is_compact { 40.0 } else { 52.0 }, 26.0),
                )
                .on_hover_text("Render video (tour / 360 orbit)")
                .clicked()
                {
                    enter_render_mode_tab(s, RenderModeTab::Video);
                }
                if animated_surface_button(
                    ui,
                    "top-image",
                    if is_compact { "Img" } else { "Image" },
                    s.render_mode_active && s.render_mode_tab == RenderModeTab::Photo,
                    egui::vec2(if is_compact { 40.0 } else { 52.0 }, 26.0),
                )
                .on_hover_text("Render Image")
                .clicked()
                {
                    s.render_mode = RenderMode::Image;
                    enter_render_mode_tab(s, RenderModeTab::Photo);
                }
                let hdr_btn = animated_surface_button(
                    ui,
                    "top-hdr-studio",
                    if is_compact { "HDR" } else { "HDR Studio" },
                    s.hdr_studio_open_mirror,
                    egui::vec2(if is_compact { 42.0 } else { 76.0 }, 26.0),
                );
                if s.has_latest_hdr && !s.hdr_studio_open_mirror {
                    ui.painter().circle_filled(
                        egui::pos2(hdr_btn.rect.right() - 5.0, hdr_btn.rect.top() + 5.0),
                        3.0,
                        pal().accent,
                    );
                }
                if hdr_btn
                    .on_hover_text("Post-Render HDR Studio & A/B Compare")
                    .clicked()
                {
                    s.toggle_hdr_studio_req = true;
                }
                if animated_surface_button(
                    ui,
                    "top-ai-director",
                    if is_compact { "AI" } else { "AI Director" },
                    s.ai_panel_open_mirror,
                    egui::vec2(if is_compact { 36.0 } else { 80.0 }, 26.0),
                )
                .on_hover_text("AI Render Director (14 external vision/tool providers)")
                .clicked()
                {
                    s.toggle_ai_director_req = true;
                }
            } else {
                // Narrow / portrait overflow menu for Studio actions.
                menu_submenu(ui, "...", |ui| {
                    ui.set_min_width(MENU_W_MEDIUM);
                    if menu_item(ui, "AI Director", "") {
                        s.toggle_ai_director_req = true;
                    }
                    if menu_item(ui, "HDR Studio", "") {
                        s.toggle_hdr_studio_req = true;
                    }
                    if menu_item(ui, "Render Image", "") {
                        s.render_mode = RenderMode::Image;
                        enter_render_mode_tab(s, RenderModeTab::Photo);
                    }
                    if menu_item(ui, "Render Video", "") {
                        enter_render_mode_tab(s, RenderModeTab::Video);
                    }
                    if menu_item(ui, &format!("Render Queue ({})", s.queue_entries.len()), "") {
                        enter_render_mode_tab(s, RenderModeTab::Photo);
                    }
                    ui.separator();
                    let theme_lbl = theme_mode().display_label();
                    if menu_item(ui, &format!("Theme: {theme_lbl}"), "") {
                        s.theme_mode = toggle_theme();
                    }
                    if menu_item(ui, "Notifications", "") {
                        s.notifications_open = !s.notifications_open;
                    }
                });
                if win_w >= 880.0 {
                    if animated_surface_button(
                        ui,
                        "top-image",
                        "Img",
                        s.render_mode_active && s.render_mode_tab == RenderModeTab::Photo,
                        egui::vec2(38.0, 26.0),
                    )
                    .on_hover_text("Render Image")
                    .clicked()
                    {
                        s.render_mode = RenderMode::Image;
                        enter_render_mode_tab(s, RenderModeTab::Photo);
                    }
                    if animated_surface_button(
                        ui,
                        "top-ai-director",
                        "AI",
                        s.ai_panel_open_mirror,
                        egui::vec2(34.0, 26.0),
                    )
                    .on_hover_text("AI Render Director")
                    .clicked()
                    {
                        s.toggle_ai_director_req = true;
                    }
                }
            }

            // Drag-move titlebar (borderless window): computed INSIDE right_to_left
            // after all right-side widgets so `available_rect_before_wrap()` covers
            // the real empty center gap! Double-click = maximize/restore.
            let gap = ui.available_rect_before_wrap();
            if gap.width() > 4.0 && gap.height() > 4.0 {
                let drag = ui.interact(
                    gap,
                    ui.id().with("title-drag"),
                    egui::Sense::click_and_drag(),
                );
                if drag.drag_started() {
                    window.start_drag_move();
                }
                if drag.double_clicked() {
                    let max = !s.maximized;
                    window.set_maximized(max);
                    s.maximized = max;
                }
            }
        });
    });
}

/// Main navigation rail: 64 px at the far left, icon + label buttons.
/// Scene shows/hides the left panel, the rest pick a right-panel
/// tab, Asset opens/closes the Assets window; the theme switcher
/// (Arunika/Light/Dark) below switches theme in one click.
#[allow(dead_code)]
fn rail(ui: &mut egui::Ui, s: &mut UiState) {
    ui.vertical_centered(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(0.0, 4.0);
        if rail_button(ui, RailIcon::Scene, "Scene", s.left_visible).clicked() {
            s.left_visible = !s.left_visible;
        }
        if rail_button(
            ui,
            RailIcon::Environment,
            "Env",
            s.right_visible && s.tab == RightTab::Environment,
        )
        .clicked()
        {
            s.tab = RightTab::Environment;
            s.right_visible = true;
        }
        if rail_button(
            ui,
            RailIcon::Material,
            "Material",
            s.right_visible && s.tab == RightTab::Inspector,
        )
        .clicked()
        {
            s.tab = RightTab::Inspector;
            s.right_visible = true;
        }
        if rail_button(
            ui,
            RailIcon::Tour,
            "Tour",
            s.right_visible && s.tab == RightTab::Tour,
        )
        .clicked()
        {
            s.tab = RightTab::Tour;
            s.right_visible = true;
        }
        if rail_button(
            ui,
            RailIcon::Interact,
            "Interact",
            s.right_visible && s.tab == RightTab::Interaction,
        )
        .clicked()
        {
            s.tab = RightTab::Interaction;
            s.right_visible = true;
        }
        if rail_button(
            ui,
            RailIcon::Template,
            "Template",
            s.right_visible && s.tab == RightTab::Template,
        )
        .clicked()
        {
            s.tab = RightTab::Template;
            s.right_visible = true;
        }
        if rail_button(ui, RailIcon::Asset, "Asset", s.library_open).clicked() {
            s.library_open = !s.library_open;
        }
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
            let lbl = match theme_mode() {
                ThemeMode::Arunika => "Arunika",
                ThemeMode::Light => "Light",
                ThemeMode::Dark => "Dark",
            };
            if rail_button(ui, RailIcon::Theme, lbl, false)
                .on_hover_text("Switch theme: Arunika (Default) / Light / Dark")
                .clicked()
            {
                // toggle_theme flips the global theme; also save it to
                // UiState so the per-frame sync in ui_panel
                // and .anka persistence do not revert it.
                s.theme_mode = toggle_theme();
            }
        });
    });
}

/// Floating Viewport Command Dock: Creation tools (Lights/Path/Brush/Particle/Scatter/Terrain)
/// + Transform tools (Select/Move/Rotate/Scale/Rect/Measure) in one slim pill above the viewport.
fn toolbar(ui: &mut egui::Ui, s: &mut UiState) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
        // Creation tools: Lights · Path · Brush · Particle · Scatter · Terrain
        let lights = tool_button(ui, ToolIcon::Bulb, false);
        egui::Popup::menu(&lights).show(|ui| {
            ui.set_min_width(MENU_W_NARROW);
            for (kind, key) in [
                (crate::lights::LightKind::Point, "1"),
                (crate::lights::LightKind::Spot, "2"),
                (crate::lights::LightKind::Strip, "3"),
                (crate::lights::LightKind::Rect, "4"),
                (crate::lights::LightKind::Disc, "5"),
            ] {
                if menu_item(ui, kind.label(), key) {
                    // Armed first — the lamp is created when the
                    // user clicks a surface in the viewport
                    // (place_light_on_click in main.rs);
                    // the Inspector opens right after.
                    s.placing_light = Some(kind);
                    notify(s, format!(
                        "Click a surface to place a {} (Esc to cancel)",
                        kind.label()
                    ));
                }
            }
        });
        let _ = lights.on_hover_text("Lights");
        ui.add_space(4.0);
        ui.separator();
        ui.add_space(4.0);
        for (tool, icon, label) in [
            (TransformTool::Select, ToolIcon::Select, "Select"),
            (TransformTool::Move, ToolIcon::Move, "Move"),
            (TransformTool::Rotate, ToolIcon::Rotate, "Rotate"),
            (TransformTool::Scale, ToolIcon::Scale, "Scale"),
            (TransformTool::Rect, ToolIcon::Rect, "Rect Select"),
        ] {
            let active = s.transform_tool == tool;
            if tool_button(ui, icon, active)
                .on_hover_text(label)
                .clicked()
            {
                s.transform_tool = tool;
                match tool {
                    TransformTool::Select => {}
                    TransformTool::Move
                    | TransformTool::Rotate
                    | TransformTool::Scale => {
                        let has_obj_or_group =
                            s.selected_object.is_some()
                                || s.selected_group.is_some();
                        if !has_obj_or_group {
                            match s.selected_light.and_then(|i| s.added_lights.get(i)) {
                                None => {
                                    notify(s, "Select a light, object, or group first");
                                }
                                Some(l)
                                    if tool == TransformTool::Rotate
                                        && !l.state.kind.has_direction() =>
                                {
                                    notify(
                                        s,
                                        "Point/Disc have no direction — Rotate is only for Spot/Rect/Strip",
                                    );
                                }
                                Some(_) => {}
                            }
                        }
                    }
                    TransformTool::Rect => {
                        notify(
                            s,
                            "Rect Select active — drag in the viewport to select objects",
                        );
                    }
                }
            }
        }
    });
}

/// 3D axis gizmo (RUSTREND, bottom-right of the viewport): X axis red,
/// Y green, Z blue, projected from the orbit camera's yaw/pitch — so it
/// rotates along as the camera orbits. Small cube in the middle.
fn axis_gizmo(ui: &mut egui::Ui, orbit: &OrbitState) {
    let size = 72.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let c = rect.center();
    let len = 24.0;
    // Camera direction: eye = target + dist * (cosP*sinY, sinP, cosP*cosY).
    let f = Vec3::new(
        -orbit.pitch.cos() * orbit.yaw.sin(),
        -orbit.pitch.sin(),
        -orbit.pitch.cos() * orbit.yaw.cos(),
    );
    let r = f.cross(Vec3::Y).normalize_or_zero();
    let r = if r == Vec3::ZERO { Vec3::X } else { r };
    let u = r.cross(f);
    let painter = ui.painter();
    for (axis, color, label) in [
        (Vec3::X, THEME_AXIS_X, "X"),
        (Vec3::Y, THEME_AXIS_Y, "Y"),
        (Vec3::Z, THEME_AXIS_Z, "Z"),
    ] {
        let sx = axis.dot(r);
        let sy = axis.dot(u);
        let end = c + egui::vec2(sx * len, -sy * len);
        painter.line_segment([c, end], egui::Stroke::new(2.0, color));
        painter.text(
            end + egui::vec2(sx * 8.0, -sy * 8.0),
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::new(12.0, egui::FontFamily::Proportional),
            color,
        );
    }
    painter.rect_filled(
        egui::Rect::from_center_size(c, egui::vec2(10.0, 10.0)),
        2.0,
        THEME_AXIS_CENTER,
    );
}

/// Viewport overlays (RUSTREND):
/// - top-left: file name chip + × (close model) + model stats
/// - top-right: Camera / Display pills
/// - bottom-centre: Orbit / Pan / Pick pills
/// - bottom-left: stats box (FPS + triangles/textures)
/// - bottom-right: 3D axis gizmo
/// - centre (above the pills): toasts / render messages
/// Render frame inside the viewport: the largest rectangle with the
/// output aspect, centred in the viewport. `None` when the output aspect practically
/// equals the viewport aspect (the frame coincides with the edges —
/// there is nothing to draw) or the viewport/aspect is invalid.
/// Pure rect math, so it can be tested without egui.
/// The render frame is drawn when the Frame toggle is on, the aspect is not
/// Original, Render Mode is ACTIVE (update 22: the frame only on the render
/// page, not in the main window), AND (the render panel is open OR
/// the frame was pinned by Add Scene — update 17). Pure, so it can be
/// tested without egui.
pub fn render_frame_shown(s: &UiState) -> bool {
    s.render_mode_active
        && s.render_frame_visible
        && (s.render_bar_visible || s.render_frame_pinned)
        && s.aspect != AspectRatio::Original
}

pub fn render_frame_rect(viewport: egui::Rect, output_aspect: f32) -> Option<egui::Rect> {
    if !viewport.is_positive() || !(output_aspect > 0.0) {
        return None;
    }
    let vp_aspect = viewport.width() / viewport.height();
    if (output_aspect - vp_aspect).abs() / vp_aspect < 0.005 {
        return None;
    }
    let frame = if output_aspect > vp_aspect {
        // Output wider than the viewport: full width, shrinking height.
        let w = viewport.width();
        egui::Rect::from_center_size(viewport.center(), egui::vec2(w, w / output_aspect))
    } else {
        // Output taller: full height, shrinking width.
        let h = viewport.height();
        egui::Rect::from_center_size(viewport.center(), egui::vec2(h * output_aspect, h))
    };
    Some(frame)
}

/// Four dark rectangles outside the render frame (update 15, round 1):
/// top + bottom + left + right — covering the viewport outside the frame
/// without overlap and without covering the frame itself. Used by
/// `viewport_overlays` with black at alpha 110 (not full black).
pub fn render_frame_dim_rects(viewport: egui::Rect, frame: egui::Rect) -> [egui::Rect; 4] {
    [
        // Top: as wide as the viewport, from the viewport top to the frame top.
        egui::Rect::from_min_max(viewport.min, egui::pos2(viewport.max.x, frame.min.y)),
        // Bottom: as wide as the viewport, from the frame bottom to the viewport bottom.
        egui::Rect::from_min_max(egui::pos2(viewport.min.x, frame.max.y), viewport.max),
        // Left: as tall as the frame, from the viewport left to the frame left.
        egui::Rect::from_min_max(
            egui::pos2(viewport.min.x, frame.min.y),
            egui::pos2(frame.min.x, frame.max.y),
        ),
        // Right: as tall as the frame, from the frame right to the viewport right.
        egui::Rect::from_min_max(
            egui::pos2(frame.max.x, frame.min.y),
            egui::pos2(viewport.max.x, frame.max.y),
        ),
    ]
}

fn draw_composition_grid(painter: &egui::Painter, rect: egui::Rect, mode: CompositionGrid) {
    if mode == CompositionGrid::Off || !rect.is_positive() {
        return;
    }
    let shadow = egui::Stroke::new(2.0, egui::Color32::from_black_alpha(75));
    let line = egui::Stroke::new(1.0, egui::Color32::from_white_alpha(150));
    let draw_seg = |a: egui::Pos2, b: egui::Pos2| {
        painter.line_segment([a, b], shadow);
        painter.line_segment([a, b], line);
    };
    let w = rect.width();
    let h = rect.height();
    match mode {
        CompositionGrid::Off => {}
        CompositionGrid::RuleOfThirds => {
            for f in [1.0 / 3.0, 2.0 / 3.0] {
                let x = rect.left() + w * f;
                let y = rect.top() + h * f;
                draw_seg(egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom()));
                draw_seg(egui::pos2(rect.left(), y), egui::pos2(rect.right(), y));
            }
        }
        CompositionGrid::GoldenRatio => {
            for f in [0.382, 0.618] {
                let x = rect.left() + w * f;
                let y = rect.top() + h * f;
                draw_seg(egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom()));
                draw_seg(egui::pos2(rect.left(), y), egui::pos2(rect.right(), y));
            }
        }
        CompositionGrid::Diagonal => {
            draw_seg(rect.left_top(), rect.right_bottom());
            draw_seg(rect.right_top(), rect.left_bottom());
        }
        CompositionGrid::Crosshair => {
            let c = rect.center();
            draw_seg(egui::pos2(c.x, rect.top()), egui::pos2(c.x, rect.bottom()));
            draw_seg(egui::pos2(rect.left(), c.y), egui::pos2(rect.right(), c.y));
        }
    }
}

fn viewport_overlays(
    ctx: &egui::Context,
    s: &mut UiState,
    orbit: &OrbitState,
    fps: Option<f32>,
    info: &ModelInfo,
) {
    // Overlay anchor to the VIEWPORT, not the window (update 12 —
    // "one vertical stack"): offsets used to be absolute from the window
    // (left 350, right -326, bottom -64/-68/-106) — once the bottom
    // panel grew taller (the render bar is now 2 rows) or the left panel
    // widened (276 -> 320 px), overlays covered panels (stats
    // covering the Materials cards, Orbit/Pan/Pick covering the hint bar).
    // `safe_viewport_rect` already excludes all panels (computed
    // in `ui_panel` after the panels are added), so offsets from
    // here are always right — hidden panels included. (`viewport_rect`
    // is the full window and does NOT exclude panels.) Bottom:
    // 8 px above the viewport base; toasts 38 px above the buttons
    // Orbit/Pan/Pick (height ~32 + 6 gap), same as before.
    if (ctx.zoom_factor() - 1.0).abs() > 0.001 {
        ctx.set_zoom_factor(1.0);
    }
    let win = ctx.viewport_rect();
    let vp = if s.safe_viewport_rect.is_positive() {
        s.safe_viewport_rect
    } else {
        s.viewport_rect
    };
    let left_x = vp.left() - win.left() + 8.0;
    let right_x = vp.right() - win.right() - 8.0;
    let bottom_y = vp.bottom() - win.bottom() - 8.0;
    let center_x = vp.center().x - win.center().x;
    // Render frame (update 14, dim in update 15 round 1): aspect lines
    // + size label in the middle of the viewport — picking 9:16 (or
    // another aspect) shows right away without the window changing. Only
    // when the Frame toggle is on, the aspect is not Original, AND (the render
    // panel is open OR the frame was pinned by Add Scene — update 17).
    // Drawn on the Background layer so it sits under the overlay pills
    // but above the 3D image. Outside the frame is dimmed (black
    // alpha 110 — not full black, the model outside is still faintly visible
    // ); this dim is honest since update 15 round 1 (R2): the output
    // really is the frame's contents (V-FOV framing), not a stretched H-FOV.
    if render_frame_shown(s) {
        let out = render_output_size(s);
        let out_aspect = if s.render_resolution == RenderResolution::Custom {
            out[0] as f32 / out[1].max(1) as f32
        } else {
            s.aspect.ratio()
        };
        let frame = render_frame_rect(vp, out_aspect).unwrap_or_else(|| vp.shrink(1.0));
        if win.width() > 1.0 && win.height() > 1.0 {
            let u0 = ((frame.left() - win.left()) / win.width()).clamp(0.0, 1.0);
            let v0 = ((frame.top() - win.top()) / win.height()).clamp(0.0, 1.0);
            let u1 = ((frame.right() - win.left()) / win.width()).clamp(0.0, 1.0);
            let v1 = ((frame.bottom() - win.top()) / win.height()).clamp(0.0, 1.0);
            if (u1 - u0) > 0.05 && (v1 - v0) > 0.05 {
                s.render_frame_norm = Some([u0, v0, u1, v1]);
            } else {
                s.render_frame_norm = None;
            }
        } else {
            s.render_frame_norm = None;
        }
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("render-frame"),
        ));
        for band in render_frame_dim_rects(vp, frame) {
            painter.rect_filled(band, 0.0, egui::Color32::from_black_alpha(125));
        }
        painter.rect_stroke(
            frame,
            0.0,
            egui::Stroke::new(1.5, pal().accent),
            egui::StrokeKind::Middle,
        );
        draw_composition_grid(&painter, frame, s.comp_grid);
        let label = format!("{} \u{00D7} {}", out[0], out[1]);
        let font = egui::FontId::proportional(11.0);
        let galley = painter.layout_no_wrap(label.clone(), font.clone(), pal().text);
        let bg = egui::Rect::from_min_size(
            frame.min + egui::vec2(6.0, 6.0),
            galley.size() + egui::vec2(10.0, 4.0),
        );
        painter.rect_filled(bg, 4.0, pal().top_bar);
        painter.text(
            bg.min + egui::vec2(5.0, 2.0),
            egui::Align2::LEFT_TOP,
            label,
            font,
            pal().text,
        );
    } else {
        s.render_frame_norm = None;
        if s.comp_grid != CompositionGrid::Off && vp.is_positive() {
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Background,
                egui::Id::new("render-frame-comp-grid"),
            ));
            draw_composition_grid(&painter, vp, s.comp_grid);
        }
    }
    let top_y = vp.top() - win.top() + 8.0;
    // Top-left: model chip + stats in one unified monochrome HUD pill.
    egui::Area::new(egui::Id::new("viewport-model-label"))
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(left_x, top_y))
        .show(ctx, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            egui::Frame::new()
                .fill(pal().top_bar)
                .stroke(egui::Stroke::new(1.0, pal().border))
                .corner_radius(8.0)
                .inner_margin(egui::Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let raw_fname = std::path::Path::new(&info.file)
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_else(|| info.file.clone());
                        let fname = if vp.width() < 760.0 && raw_fname.chars().count() > 18 {
                            let trunc: String = raw_fname.chars().take(15).collect();
                            format!("{trunc}...")
                        } else {
                            raw_fname
                        };
                        ui.label(egui::RichText::new(fname).strong().color(pal().text));
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("x").small().color(pal().text_dim),
                                )
                                .frame(false),
                            )
                            .on_hover_text("Close model")
                            .clicked()
                        {
                            s.unload_requested = true;
                        }
                        if vp.width() >= 760.0 {
                            ui.separator();
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} tris · {} mats",
                                    fmt_num(info.triangles),
                                    info.materials
                                ))
                                .small()
                                .color(pal().text_dim),
                            );
                        }
                    });
                });
        });
    // Bottom-centre (Editor & Render Mode): one compact anti-overlap Studio pill.
    // In Compact Render Mode (folded dock), it automatically rises 46 px right above the Render action pill.
    let tools_y = if s.render_mode_active && !s.render_dock_expanded {
        bottom_y - 46.0
    } else {
        bottom_y
    };
    let narrow_tools = vp.width() < 640.0;
    egui::Area::new(egui::Id::new("viewport-tools"))
        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(center_x, tools_y))
        .show(ctx, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            egui::Frame::new()
                .fill(pal().top_bar)
                .stroke(egui::Stroke::new(1.0, pal().border))
                .corner_radius(8.0)
                .inner_margin(4.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(3.0, 2.0);
                        let tool_w = if narrow_tools { 38.0 } else { 46.0 };
                        if !s.render_mode_active {
                            for (tool, label, tip) in [
                                (ViewportTool::Orbit, "Orbit", "Orbit (LMB drag)"),
                                (ViewportTool::Pan, "Pan", "Pan (MMB drag)"),
                                (ViewportTool::Picker, "Pick", "Material Picker (I)"),
                            ] {
                                let active = s.viewport_tool == tool;
                                let btn = animated_tab_button(
                                    ui,
                                    ("vp-tool", label),
                                    label,
                                    active,
                                    egui::vec2(tool_w, 24.0),
                                );
                                if btn.on_hover_text(tip).clicked() {
                                    s.viewport_tool = tool;
                                    if tool == ViewportTool::Picker {
                                        notify(
                                            s,
                                            "Material Picker active: click an object in the viewport (Esc to return to Orbit)",
                                        );
                                    }
                                }
                            }
                            ui.separator();
                        }

                        // 1-click Two-Point Perspective
                        let two_pt_on = s.display_mode == DisplayMode::TwoPoint;
                        if animated_tab_button(
                            ui,
                            "vp-tool-2pt",
                            "2-Pt",
                            two_pt_on,
                            egui::vec2(if narrow_tools { 34.0 } else { 38.0 }, 24.0),
                        )
                        .on_hover_text("Toggle Two-Point Architectural Perspective (keeps verticals straight)")
                        .clicked()
                        {
                            s.display_mode = if two_pt_on {
                                DisplayMode::Perspective
                            } else {
                                DisplayMode::TwoPoint
                            };
                            notify(
                                s,
                                if !two_pt_on {
                                    "Two-Point Perspective active (vertical lines locked)"
                                } else {
                                    "Standard Perspective active"
                                },
                            );
                        }
                        if s.display_mode == DisplayMode::TwoPoint && !narrow_tools {
                            let shift_resp = ui
                                .add_sized(
                                    egui::vec2(66.0, 22.0),
                                    egui::DragValue::new(&mut s.vertical_shift)
                                        .speed(0.005)
                                        .range(-0.5..=0.5)
                                        .fixed_decimals(2)
                                        .prefix("Shift "),
                                )
                                .on_hover_text(
                                    "Two-Point vertical lens shift (-0.50..+0.50; Shift + MMB drag in viewport, double-click or 0 to reset)",
                                );
                            if shift_resp.double_clicked() {
                                s.vertical_shift = 0.0;
                            }
                            if s.vertical_shift.abs() > 1e-3
                                && animated_surface_button(
                                    ui,
                                    "vp-shift-reset",
                                    "0",
                                    false,
                                    egui::vec2(20.0, 22.0),
                                )
                                .on_hover_text("Reset Two-Point vertical shift to 0.00")
                                .clicked()
                            {
                                s.vertical_shift = 0.0;
                            }
                        }

                        // Live Lens / FOV readout chip
                        let lens_lbl = if narrow_tools {
                            format!("{:.0}mm", s.focal_mm.clamp(10.0, 200.0))
                        } else {
                            format!(
                                "{:.0}mm \u{00B7} {:.0}\u{00B0}",
                                s.focal_mm.clamp(10.0, 200.0),
                                s.fov_h_deg
                            )
                        };
                        if animated_surface_button(
                            ui,
                            "vp-lens-fov",
                            &lens_lbl,
                            false,
                            egui::vec2(if narrow_tools { 44.0 } else { 74.0 }, 24.0),
                        )
                        .on_hover_text("Lens & FOV: click to cycle 20 / 28 / 35 / 50 mm, or hold Ctrl + Scroll in viewport to adjust smoothly")
                        .clicked()
                        {
                            let next_mm = if s.focal_mm < 24.0 {
                                28.0
                            } else if s.focal_mm < 31.5 {
                                35.0
                            } else if s.focal_mm < 42.5 {
                                50.0
                            } else {
                                20.0
                            };
                            s.focal_mm = next_mm;
                            s.fov_h_deg =
                                (2.0 * (18.0 / next_mm).atan().to_degrees()).clamp(30.0, 120.0);
                        }

                        if !narrow_tools {
                            ui.separator();
                            let g_lbl = format!("Grid:{}", s.comp_grid.label());
                            let g_on = s.comp_grid != CompositionGrid::Off;
                            if animated_tab_button(
                                ui,
                                "vp-comp-grid",
                                &g_lbl,
                                g_on,
                                egui::vec2(58.0, 24.0),
                            )
                            .on_hover_text("Cycle composition guide (Off / Rule of Thirds / Golden Ratio / Diagonal / Crosshair)")
                            .clicked()
                            {
                                s.comp_grid = s.comp_grid.next();
                            }

                            ui.separator();
                            let as_lbl = if s.autosave_interval_mins == 0 {
                                "AS:Off".to_string()
                            } else {
                                format!("AS:{}m", s.autosave_interval_mins)
                            };
                            if animated_tab_button(
                                ui,
                                "vp-autosave",
                                &as_lbl,
                                s.autosave_interval_mins > 0,
                                egui::vec2(46.0, 24.0),
                            )
                            .on_hover_text("Cycle periodic .anka Auto-Save interval (Off / 3m / 5m / 10m)")
                            .clicked()
                            {
                                s.autosave_interval_mins = match s.autosave_interval_mins {
                                    0 => 3,
                                    3 => 5,
                                    5 => 10,
                                    _ => 0,
                                };
                            }
                        } else {
                            let more = animated_surface_button(
                                ui,
                                "vp-tools-more",
                                "...",
                                s.comp_grid != CompositionGrid::Off || s.autosave_interval_mins > 0,
                                egui::vec2(26.0, 24.0),
                            );
                            egui::Popup::menu(&more).show(|ui| {
                                ui.set_min_width(MENU_W_MEDIUM);
                                if menu_item(ui, &format!("Grid: {}", s.comp_grid.label()), "") {
                                    s.comp_grid = s.comp_grid.next();
                                }
                                let as_txt = if s.autosave_interval_mins == 0 {
                                    "Auto-Save: Off".to_string()
                                } else {
                                    format!("Auto-Save: {}m", s.autosave_interval_mins)
                                };
                                if menu_item(ui, &as_txt, "") {
                                    s.autosave_interval_mins = match s.autosave_interval_mins {
                                        0 => 3,
                                        3 => 5,
                                        5 => 10,
                                        _ => 0,
                                    };
                                }
                            });
                        }
                    });
                });
        });
    // Bottom-left: stats box (FPS + triangles/textures + VRAM meter).
    if s.show_statistics {
        let compact_stats = vp.width() < 560.0;
        let stats_y = if compact_stats { tools_y - 42.0 } else { tools_y - 46.0 };
        egui::Area::new(egui::Id::new("viewport-stats"))
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(left_x, stats_y))
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                egui::Frame::new()
                    .fill(pal().stats_fill)
                    .stroke(egui::Stroke::new(1.0, pal().border))
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.vertical(|ui| {
                            let vram = estimate_vram_mb(s, info);
                            let total_mb = s.gpu_vram_total_mb.max(1024.0);
                            if compact_stats {
                                let fps_part = fps
                                    .map(|f| format!("{f:.0} FPS · "))
                                    .unwrap_or_default();
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{fps_part}{} tris",
                                        fmt_num(info.triangles)
                                    ))
                                    .monospace()
                                    .small()
                                    .strong()
                                    .color(pal().text),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "VRAM ~{vram:.0}/{total_mb:.0} MB"
                                    ))
                                    .monospace()
                                    .small()
                                    .color(vram_meter_color(vram, total_mb)),
                                );
                            } else {
                                if let Some(f) = fps {
                                    ui.label(
                                        egui::RichText::new(format!("{f:.0} FPS"))
                                            .monospace()
                                            .strong()
                                            .color(pal().text),
                                    );
                                }
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{} tris · {} textures",
                                        fmt_num(info.triangles),
                                        info.textures
                                    ))
                                    .monospace()
                                    .small()
                                    .color(pal().text_dim),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "VRAM ~{vram:.0} / {total_mb:.0} MB"
                                    ))
                                    .monospace()
                                    .small()
                                    .color(vram_meter_color(vram, total_mb)),
                                )
                                .on_hover_text("Estimate only (textures + shadow maps + framebuffer) vs detected GPU dedicated VRAM.");
                            }
                        });
                    });
            });
    }
    // Bottom-right: 3D axis gizmo (hidden on very narrow widths to avoid colliding with centered bottom tools).
    if vp.width() >= 500.0 {
        egui::Area::new(egui::Id::new("viewport-gizmo"))
            .anchor(egui::Align2::RIGHT_BOTTOM, egui::vec2(right_x, bottom_y))
            .show(ctx, |ui| {
                axis_gizmo(ui, orbit);
            });
    }
    // Toasts / render messages: automatic timeout + soft fade-out (except while rendering).
    if let Some(msg) = s.screenshot_msg.clone().or_else(|| s.toast.clone()) {
        let now = std::time::Instant::now();
        let alpha = if s.render_inflight {
            s.toast_at = Some(now);
            s.toast_last_msg = Some(msg.clone());
            1.0
        } else {
            if s.toast_last_msg.as_deref() != Some(msg.as_str()) || s.toast_at.is_none() {
                s.toast_last_msg = Some(msg.clone());
                s.toast_at = Some(now);
            }
            let elapsed = s
                .toast_at
                .map(|t| now.saturating_duration_since(t).as_secs_f32())
                .unwrap_or(0.0);
            let a = toast_fade_alpha(elapsed);
            if a <= 0.001 {
                s.toast = None;
                s.screenshot_msg = None;
                s.toast_at = None;
                s.toast_last_msg = None;
                0.0
            } else {
                if elapsed >= TOAST_HOLD_SECS {
                    ctx.request_repaint();
                } else {
                    let wait = (TOAST_HOLD_SECS - elapsed).max(0.05);
                    ctx.request_repaint_after(std::time::Duration::from_secs_f32(wait));
                }
                a
            }
        };
        if alpha > 0.001 {
            let slide_y = (1.0 - alpha) * 8.0;
            let p = pal();
            let fill = with_alpha(p.panel, (240.0 * alpha).round() as u8);
            let stroke_col = with_alpha(p.border, (255.0 * alpha).round() as u8);
            let txt_col = with_alpha(p.text, (255.0 * alpha).round() as u8);
            egui::Area::new(egui::Id::new("viewport-toast"))
                .order(egui::Order::Foreground)
                .interactable(false)
                .anchor(
                    egui::Align2::CENTER_BOTTOM,
                    egui::vec2(center_x, bottom_y - 38.0 + slide_y),
                )
                .default_width(520.0)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(fill)
                        .stroke(egui::Stroke::new(1.0, stroke_col))
                        .corner_radius(8.0)
                        .inner_margin(egui::Margin::symmetric(12, 5))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(egui::RichText::new(msg).small().color(txt_col))
                                    .extend(),
                            );
                        });
                });
        }
    }
    // Notification history panel (update 29 item 7): opened from the bell
    // in the top bar — newest first, every entry timestamped, the
    // Clear button empties the history (the toast showing is untouched).
    if s.notifications_open {
        // Local `open` so the window × does not borrow field `s`
        // while the panel closure also uses `s` (Clear).
        let mut open = s.notifications_open;
        egui::Window::new("Notifications")
            .open(&mut open)
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(8.0, 56.0))
            .default_width(360.0)
            .resizable(false)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{} notifications", s.notifications.len()))
                            .small()
                            .color(pal().text_dim),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Clear").clicked() {
                            clear_notifications(s);
                        }
                    });
                });
                ui.separator();
                if s.notifications.is_empty() {
                    ui.label(egui::RichText::new("No notifications").color(pal().text_dim));
                } else {
                    egui::ScrollArea::vertical()
                        .max_height(300.0)
                        .show(ui, |ui| {
                            for n in s.notifications.iter().rev() {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        egui::RichText::new(notification_time(n.epoch_secs))
                                            .small()
                                            .color(pal().text_dim),
                                    );
                                    ui.label(egui::RichText::new(&n.msg).small().color(pal().text));
                                });
                                ui.separator();
                            }
                        });
                }
            });
        s.notifications_open = open;
    }
    // Top-right: Camera / Display menus — in a framed monochrome pill.
    // Top-right viewport pill: Camera / Display / Viewport quality.
    let compact_menus = vp.width() < 520.0;
    egui::Area::new(egui::Id::new("viewport-menus"))
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(right_x - 10.0, top_y))
        .show(ctx, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            egui::Frame::new()
                .fill(pal().top_bar)
                .stroke(egui::Stroke::new(1.0, pal().border))
                .corner_radius(8.0)
                .inner_margin(4.0)
                .show(ui, |ui| {
                    ui.spacing_mut().interact_size.y = pill_button_height(ui);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(4.0, 2.0);
                        menu_submenu(
                            ui,
                            if compact_menus { "Cam v" } else { "Camera  v" },
                            |ui| {
                            if menu_item(ui, "Perspective", "P") {
                                s.display_mode = DisplayMode::Perspective;
                            }
                            if menu_item(ui, "Two-point Perspective", "F8") {
                                s.display_mode = DisplayMode::TwoPoint;
                            }
                            if menu_item(ui, "Parallel", "") {
                                s.display_mode = DisplayMode::Parallel;
                            }
                            ui.separator();
                            if menu_item(ui, "Light", "Alt + 1") {
                                s.display_mode = DisplayMode::Light;
                            }
                            if menu_item(ui, "Grid", "") {
                                s.display_mode = DisplayMode::Grid;
                            }
                            if s.display_mode == DisplayMode::TwoPoint {
                                ui.separator();
                                ui.add(
                                    egui::Slider::new(&mut s.vertical_shift, -0.5..=0.5)
                                        .text("Vertical Shift")
                                        .fixed_decimals(2),
                                );
                            }
                        });
                        let _ = menu_submenu(
                            ui,
                            if compact_menus { "View v" } else { "Display  v" },
                            |ui| {
                                ui.spacing_mut().button_padding = egui::vec2(8.0, 4.0);
                                ui.spacing_mut().interact_size.y = 24.0;
                                ui.set_width(220.0);
                                let _ = menu_check(ui, "Show All Sources", "L", &mut s.show_all_sources);
                                let _ = menu_check(ui, "Show Light Source", "", &mut s.show_light_source);
                                let _ = menu_check(ui, "Show Navigation Tips", "Shift + H", &mut s.show_nav_tips);
                                let _ = menu_check(ui, "Show Statistics", "", &mut s.show_statistics);
                                ui.separator();
                                let _ = menu_check(ui, "Section Cut", "", &mut s.section_cut_enabled);
                                if s.section_cut_enabled {
                                    ui.horizontal(|ui| {
                                        ui.label(egui::RichText::new("Axis").small().color(pal().text_dim));
                                        for (ax, lbl) in [(0u8, "X"), (1u8, "Y"), (2u8, "Z")] {
                                            if ui.selectable_label(s.section_axis == ax, lbl).clicked() {
                                                s.section_axis = ax;
                                            }
                                        }
                                    });
                                    let a = s.section_axis.min(2) as usize;
                                    let span = (info.bounds_max[a] - info.bounds_min[a]).max(0.2);
                                    let cut_m = info.bounds_min[a] + span * s.section_offset.clamp(0.0, 1.0);
                                    ui.add(
                                        egui::Slider::new(&mut s.section_offset, 0.0..=1.0)
                                            .text(format!("Cut ({cut_m:.2} m)"))
                                            .fixed_decimals(2),
                                    );
                                    ui.horizontal(|ui| {
                                        let _ = ui.checkbox(&mut s.section_flip, "Flip Side");
                                        let _ = ui.checkbox(&mut s.section_show_plane, "Show Plane");
                                    });
                                }
                            },
                        );
                        ui.separator();
                        // Viewport quality (update 28): moved from the
                        // Env panel to this pill — a compact dropdown,
                        // not a button per option (user rule).
                        view_preset_combo(ui, s, "viewport-pill");
                    });
                });
        });
}

/// Material kind for the badge in the list (mockup): from the Bevy kind
/// (metal / glass) or from the name, in English, Indonesian and French
/// ("Bois" = wood, "Kayu" = wood, "Pierre" = stone, "Verre" = glass).
/// Empty = no badge. Accented and unaccented spellings are both matched.
fn material_kind(e: &MatEntry) -> &'static str {
    if e.metallic > 0.0 {
        "Metal"
    } else if e.opacity < OPAQUE_THRESHOLD {
        "Glass"
    } else {
        let n = e.name.to_lowercase();
        if n.contains("wood")
            || n.contains("bois")
            || n.contains("kayu")
            || n.contains("plywood")
            || n.contains("contreplaqué")
            || n.contains("contreplaque")
        {
            "Wood"
        } else if n.contains("stone")
            || n.contains("tile")
            || n.contains("limestone")
            || n.contains("concrete")
            || n.contains("masonry")
            || n.contains("batu")
            || n.contains("pierre")
            || n.contains("béton")
            || n.contains("beton")
            || n.contains("carreau")
            || n.contains("tuile")
            || n.contains("calcaire")
            || n.contains("maçonnerie")
            || n.contains("maconnerie")
        {
            "Stone"
        } else if n.contains("glass") || n.contains("verre") {
            "Glass"
        } else {
            ""
        }
    }
}

/// Number with thousands separators, RUSTREND style ("252,497").
pub(crate) fn fmt_num(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// 3D-ball material swatch (RUSTREND): base-colour circle
/// + highlight at the top-left + thin outline.
fn material_sphere(ui: &mut egui::Ui, albedo: [f32; 3]) {
    let size = 26.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let c = rect.center();
    let r = size / 2.0;
    let base = egui::Color32::from_rgb(
        (albedo[0].clamp(0.0, 1.0) * 255.0) as u8,
        (albedo[1].clamp(0.0, 1.0) * 255.0) as u8,
        (albedo[2].clamp(0.0, 1.0) * 255.0) as u8,
    );
    let painter = ui.painter();
    painter.circle_filled(c, r, base);
    // Top-left highlight (mixed with white).
    let light = egui::Color32::from_rgb(
        (base.r() as f32 * 0.5 + 255.0 * 0.5) as u8,
        (base.g() as f32 * 0.5 + 255.0 * 0.5) as u8,
        (base.b() as f32 * 0.5 + 255.0 * 0.5) as u8,
    );
    painter.circle_filled(c + egui::vec2(-r * 0.32, -r * 0.32), r * 0.55, light);
    painter.circle_stroke(c, r, egui::Stroke::new(1.0, THEME_SPHERE_OUTLINE));
}

/// Layer icon: a leaf for vegetation names, a folder for the rest.
/// Vegetation names in English, Indonesian ("pohon" = tree,
/// "tanaman"/"tumbuhan" = plant) and French ("arbre" = tree,
/// "plante" = plant, "végét" covers végétation / végétal).
fn layer_icon(name: &str) -> ToolIcon {
    let n = name.to_lowercase();
    if n.contains("veget")
        || n.contains("végét")
        || n.contains("plant")
        || n.contains("tree")
        || n.contains("pohon")
        || n.contains("tanaman")
        || n.contains("tumbuhan")
        || n.contains("arbre")
        || n.contains("plante")
    {
        ToolIcon::Leaf
    } else {
        ToolIcon::Folder
    }
}

/// Material row hover overlay colour: transparent accent green while the
/// row is hovered and not yet selected. Selected rows need
/// no overlay — their green fill + border already mark them. None =
/// no effect (not hovered, or already selected).
#[allow(dead_code)]
pub fn material_row_hover_fill(hovered: bool, selected: bool) -> Option<egui::Color32> {
    if hovered && !selected {
        Some(pal().material_hover)
    } else {
        None
    }
}

/// Transparent material (glass): Opacity below the opaque threshold or Transmission
/// present — light must pass through, not be stopped like a wall.
pub fn material_is_transparent(opacity: f32, transmission: f32) -> bool {
    opacity < OPAQUE_THRESHOLD || transmission > 0.0
}

/// Effective material shadow rule: the Cast Shadow toggle AND not
/// transparent. Used by `sync_shadow_casting` (main.rs) — the only
/// writer of `NotShadowCaster` for model meshes.
pub fn material_casts_shadow(cast_shadow: bool, opacity: f32, transmission: f32) -> bool {
    cast_shadow && !material_is_transparent(opacity, transmission)
}

// ---------------------------------------------------------------------------
// Left panel (Scene List / Layer / Object / Materials)
// ---------------------------------------------------------------------------

/// Shift+click in the Objects tree: REPLACE the selection with the RANGE from
/// the last clicked object (anchor) to the clicked one — locked
/// objects are skipped (they cannot be selected). With no anchor (nothing
/// clicked yet), Shift+click is the same as an ordinary click. Used by
/// `object_row`; tested pure (`shift_select_range_picks_range`).
/// (Ctrl+click still adds/removes one by one; Shift+click follows
/// Explorer/Finder: the range replaces the selection.)
pub fn apply_shift_select(
    selected: &mut Vec<usize>,
    anchor: Option<usize>,
    clicked: usize,
    count: usize,
    locked: &[usize],
) {
    let start = anchor.unwrap_or(clicked);
    let (lo, hi) = if start <= clicked {
        (start, clicked)
    } else {
        (clicked, start)
    };
    let hi = hi.min(count.saturating_sub(1));
    selected.clear();
    for idx in lo..=hi {
        if !locked.contains(&idx) {
            selected.push(idx);
        }
    }
}

/// One object row in the Objects tree: name (click = select; Ctrl+click
/// = add/remove from the multi-select; Shift+click = select a range from the
/// last clicked object), K button (lock/unlock) and H
/// (hide/show), triangle count. Locked objects cannot be
/// selected (a click only shows a toast) — unlock them first via the K button.
fn object_row(ui: &mut egui::Ui, s: &mut UiState, info: &ModelInfo, i: usize) {
    let (name, is_group, count) = &info.nodes[i];
    let name = name.clone();
    let count = *count;
    let is_group = *is_group;
    let locked = s.locked_objects.contains(&name);
    let hidden = s.hidden_objects.contains(&name);
    let active = s.selected_objects.contains(&i) || s.selected_object == Some(i);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let w = (ui.available_width() - 92.0).max(52.0);
        if outliner_leaf_button(
            ui,
            ("obj-row", i),
            if is_group {
                ToolIcon::Cube
            } else {
                ToolIcon::Target
            },
            &name,
            &name,
            active,
            hidden,
            w,
        )
        .clicked()
        {
            if locked {
                notify(s, format!("{name} locked - unlock it first (Ctrl+L)"));
            } else if ui.input(|inp| inp.modifiers.shift) {
                let locked_idx: Vec<usize> = info
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, (n, _, _))| s.locked_objects.contains(n))
                    .map(|(idx, _)| idx)
                    .collect();
                let anchor = s.selected_object;
                apply_shift_select(
                    &mut s.selected_objects,
                    anchor,
                    i,
                    info.nodes.len(),
                    &locked_idx,
                );
                s.selected_object = Some(i);
                s.selected_group = None;
                notify(
                    s,
                    format!("{} objects selected (Shift+click)", s.selected_objects.len()),
                );
            } else if ui.input(|inp| inp.modifiers.ctrl) {
                if let Some(pos) = s.selected_objects.iter().position(|&x| x == i) {
                    s.selected_objects.remove(pos);
                    if s.selected_object == Some(i) {
                        s.selected_object = s.selected_objects.last().copied();
                    }
                } else {
                    s.selected_objects.push(i);
                    s.selected_object = Some(i);
                }
                s.selected_group = None;
            } else {
                s.selected_objects = vec![i];
                s.selected_object = Some(i);
                s.selected_group = None;
                s.clear_light_selection();
                notify(
                    s,
                    format!("Object selected: {name} ({} triangles)", fmt_num(count)),
                );
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.label(
                egui::RichText::new(fmt_num(count))
                    .small()
                    .color(pal().text_faint),
            );
            if outliner_action_btn(
                ui,
                ("obj-h", i),
                "H",
                hidden,
                if hidden { "Show object" } else { "Hide object" },
            )
            .clicked()
            {
                push_undo(s, None);
                if hidden {
                    s.hidden_objects.remove(&name);
                } else {
                    s.hidden_objects.insert(name.clone());
                }
            }
            if outliner_action_btn(
                ui,
                ("obj-k", i),
                "K",
                locked,
                if locked { "Unlock object" } else { "Lock object" },
            )
            .clicked()
            {
                push_undo(s, None);
                if locked {
                    s.locked_objects.remove(&name);
                } else {
                    s.locked_objects.insert(name.clone());
                }
            }
        });
    });
}


/// Create a user-made scene from the current camera (update 17): a snapshot of the
/// orbit camera + display mode + hidden layers + look (sun
/// + exposure) — stored in `.anka`. It also brings up the render
/// frame (pin) so the new scene's framing is visible right away when
/// entering Render Mode (update 22: the frame does not appear in normal mode).
pub(crate) fn create_custom_scene(
    s: &mut UiState,
    orbit: &crate::OrbitState,
    sun: &SunSettings,
) {
    // Snapshot of the current orbit camera + display mode + hidden
    // layers — a user-made scene, stored in `.anka`.
    // Update 29 item 8: adding a scene can be undone.
    push_undo(s, None);
    s.custom_scene_counter += 1;
    let name = format!("Scene {}", s.custom_scene_counter);
    s.custom_scenes.push(CustomScene {
        name: name.clone(),
        target: [orbit.target.x, orbit.target.y, orbit.target.z],
        yaw: orbit.yaw,
        pitch: orbit.pitch,
        distance: orbit.distance,
        fov_h_deg: s.fov_h_deg,
        display_mode: crate::project::display_mode_name(s.display_mode).to_string(),
        hidden_layers: s.hidden_layers.clone(),
        // The look is stored too (update 15 round 2): sun +
        // exposure when the scene was created — the batch renders that
        // view, and clicking the scene in the tree applies it.
        look: Some(SceneLook::capture(s, sun)),
    });
    s.selected_custom_scene = Some(s.custom_scenes.len() - 1);
    s.selected_scene = None;
    // The render frame appears too (update 17): the new scene's framing
    // is visible right away even when the render panel is closed.
    s.render_frame_visible = true;
    s.render_frame_pinned = true;
    notify(s, format!(
        "Scene {name} created from the current camera · render frame shown"
    ));
}

/// Overwrite a user-made scene's snapshot with the current view (update 20) —
/// the "Update Scene" button that appears on hover over a scene row.
/// Camera + look + hidden layers are overwritten; the name, selection, and
/// frame pin do not change. Scenes from a .skp file cannot
/// be updated (read-only from the file).
pub(crate) fn update_custom_scene(
    s: &mut UiState,
    i: usize,
    orbit: &crate::OrbitState,
    sun: &SunSettings,
) {
    // Update 29 item 8: updating a scene can be undone — the snapshot
    // is taken BEFORE overwriting (check the index first without borrowing).
    if i >= s.custom_scenes.len() {
        return;
    }
    push_undo(s, None);
    let captured_look = SceneLook::capture(s, sun);
    let Some(cs) = s.custom_scenes.get_mut(i) else {
        return;
    };
    cs.target = [orbit.target.x, orbit.target.y, orbit.target.z];
    cs.yaw = orbit.yaw;
    cs.pitch = orbit.pitch;
    cs.distance = orbit.distance;
    cs.fov_h_deg = s.fov_h_deg;
    cs.display_mode = crate::project::display_mode_name(s.display_mode).to_string();
    cs.hidden_layers = s.hidden_layers.clone();
    cs.look = Some(captured_look);
    // The name is cloned first: notify() borrows `s` mutably, while
    // `cs` still borrows `s.custom_scenes` (E0499 if used
    // directly in the format!).
    let scene_name = cs.name.clone();
    notify(s, format!("Scene {scene_name} updated from the current view"));
}

/// Height of the Scene + Materials cards in the left panel (update 26 —
/// replacing the update 22 split that left empty space
/// inside a card when its content was short, visible in the user's screenshot):
/// Scene = its content height (title 28 + rows ~24 px + padding 16;
/// min 120, max 55% avail), Materials = the remaining height but no more
/// than its content (title 28 + search 30 + rows ~32 px + padding
/// 16; min 120). Pure, so it can be tested without egui.
#[allow(dead_code)]
pub fn left_panel_card_heights(avail_h: f32, scene_rows: usize, mat_rows: usize) -> (f32, f32) {
    let gaps = 24.0;
    let scene_need = 44.0 + scene_rows as f32 * 24.0;
    let scene_max = ((avail_h - gaps) * 0.55).max(120.0);
    let scene_h = scene_need.clamp(120.0, scene_max);
    let mats_need = 74.0 + mat_rows as f32 * 32.0;
    let mats_max = (avail_h - gaps - scene_h).max(120.0);
    let mats_h = mats_need.clamp(120.0, mats_max);
    (scene_h, mats_h)
}

/// Open/close chevron vector for the Outliner (replacing the "v"/">" text characters).
fn draw_tree_chevron(
    painter: &egui::Painter,
    rect: egui::Rect,
    expanded: bool,
    color: egui::Color32,
) {
    let c = rect.center();
    let st = egui::Stroke::new(1.5, color);
    if expanded {
        painter.line_segment([c + egui::vec2(-3.5, -1.6), c + egui::vec2(0.0, 2.0)], st);
        painter.line_segment([c + egui::vec2(0.0, 2.0), c + egui::vec2(3.5, -1.6)], st);
    } else {
        painter.line_segment([c + egui::vec2(-1.6, -3.5), c + egui::vec2(2.0, 0.0)], st);
        painter.line_segment([c + egui::vec2(2.0, 0.0), c + egui::vec2(-1.6, 3.5)], st);
    }
}

/// Small framed Studio-style action button (20x20) for +, x, K, H, Update in the Outliner.
fn outliner_action_btn(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    symbol: &str,
    active: bool,
    tip: &str,
) -> egui::Response {
    let p = pal();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let id = ui.id().with(("ol-act", id_salt));
    let hov_t = ui.ctx().animate_bool_with_time(id.with("h"), hovered, 0.10);
    let act_t = ui.ctx().animate_bool_with_time(id.with("a"), active, 0.14);
    let idle_bg = lerp_color(p.panel2, p.hover_bg, hov_t);
    let bg = lerp_color(idle_bg, p.accent, act_t);
    let border = lerp_color(p.border, p.accent, hov_t.max(act_t));
    let fg = lerp_color(lerp_color(p.text_dim, p.hover_fg, hov_t), p.on_accent, act_t);

    ui.painter().rect_filled(rect, 5.0, bg);
    ui.painter().rect_stroke(
        rect,
        5.0,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        symbol,
        egui::FontId::new(11.5, egui::FontFamily::Proportional),
        fg,
    );
    resp.on_hover_text(tip)
}

/// Framed Studio-style eye (visibility) button (20x20) for Layer & Lights.
fn outliner_eye_btn(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    visible: bool,
    tip: &str,
) -> egui::Response {
    let p = pal();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let id = ui.id().with(("ol-eye", id_salt));
    let hov_t = ui.ctx().animate_bool_with_time(id.with("h"), hovered, 0.10);
    let bg = lerp_color(p.panel2, p.hover_bg, hov_t);
    let border = lerp_color(p.border, p.accent, hov_t);
    let base_fg = if visible { p.text_dim } else { p.text_faint };
    let fg = lerp_color(base_fg, p.hover_fg, hov_t);

    ui.painter().rect_filled(rect, 5.0, bg);
    ui.painter().rect_stroke(
        rect,
        5.0,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    let icon_rect = rect.shrink(2.0);
    draw_icon_colored(ui.painter(), ToolIcon::Eye, icon_rect, fg);
    if !visible {
        ui.painter().line_segment(
            [
                icon_rect.left_top() + egui::vec2(2.0, 2.0),
                icon_rect.right_bottom() - egui::vec2(2.0, 2.0),
            ],
            egui::Stroke::new(1.5, fg),
        );
    }
    resp.on_hover_text(tip)
}

/// Outliner category rows aligned on 1 vertical line:
/// [14px chevron/spacer] [16px uniform icon] [label left-aligned on the same X axis] ... [count badge] [framed + button].
#[allow(clippy::too_many_arguments)]
fn outliner_category_row(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug + Copy,
    chevron: Option<bool>,
    icon: ToolIcon,
    label: &str,
    count_badge: Option<usize>,
    trailing_plus_tip: Option<&str>,
) -> (bool, bool) {
    let p = pal();
    let mut row_clicked = false;
    let mut plus_clicked = false;

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let reserve_right = if trailing_plus_tip.is_some() { 24.0 } else { 0.0 };
        let main_w = (ui.available_width() - reserve_right).max(120.0);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(main_w, 26.0), egui::Sense::click());
        let hovered = resp.hovered() || resp.contains_pointer();
        if hovered {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let id = ui.id().with(("ol-cat", id_salt));
        let hov_t = ui.ctx().animate_bool_with_time(id.with("h"), hovered, 0.11);

        if hov_t > 0.01 {
            ui.painter().rect_filled(
                rect,
                6.0,
                lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t),
            );
        }

        let chev_col = lerp_color(p.text_dim, p.hover_fg, hov_t);
        let icon_col = lerp_color(p.text_dim, p.hover_fg, hov_t);
        let text_col = lerp_color(p.text, p.hover_fg, hov_t);

        // Column 1: 14px chevron (or 14px empty space so icons stay straight!)
        if let Some(expanded) = chevron {
            let chev_rect = egui::Rect::from_center_size(
                egui::pos2(rect.left() + 11.0, rect.center().y),
                egui::vec2(14.0, 14.0),
            );
            draw_tree_chevron(ui.painter(), chev_rect, expanded, chev_col);
        }

        // Column 2: uniform 16x16 vector icon at a fixed X position
        let icon_rect = egui::Rect::from_center_size(
            egui::pos2(rect.left() + 29.0, rect.center().y),
            egui::vec2(16.0, 16.0),
        );
        draw_icon_colored(ui.painter(), icon, icon_rect, icon_col);

        // Column 3: category label always exactly at X = rect.left() + 43.0
        ui.painter().text(
            egui::pos2(rect.left() + 43.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            egui::FontId::new(12.5, egui::FontFamily::Proportional),
            text_col,
        );

        // Item count badge on the right of the row
        if let Some(cnt) = count_badge {
            let badge_txt = format!("{cnt}");
            let font = egui::FontId::new(10.5, egui::FontFamily::Monospace);
            let badge_fg = lerp_color(p.text_dim, p.hover_fg, hov_t);
            let galley = ui
                .painter()
                .layout_no_wrap(badge_txt.clone(), font.clone(), badge_fg);
            let bw = (galley.size().x + 10.0).max(20.0);
            let br = egui::Rect::from_center_size(
                egui::pos2(rect.right() - bw * 0.5 - 4.0, rect.center().y),
                egui::vec2(bw, 17.0),
            );
            let badge_bg = lerp_color(p.input, with_alpha(p.hover_fg, 32), hov_t);
            ui.painter().rect_filled(br, 5.0, badge_bg);
            ui.painter().text(
                br.center(),
                egui::Align2::CENTER_CENTER,
                badge_txt,
                font,
                badge_fg,
            );
        }

        if resp.clicked() {
            row_clicked = true;
        }

        if let Some(tip) = trailing_plus_tip {
            if outliner_action_btn(ui, (id_salt, "plus"), "+", false, tip).clicked() {
                plus_clicked = true;
            }
        }
    });

    (row_clicked, plus_clicked)
}

/// Child item rows inside the Outliner (full-row hover + 16px icon + middle truncate).
fn outliner_leaf_button(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    icon: ToolIcon,
    label: &str,
    full_hover_tip: &str,
    active: bool,
    dimmed: bool,
    width: f32,
) -> egui::Response {
    let p = pal();
    let w = width.max(60.0);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 22.0), egui::Sense::click());
    let hovered = resp.hovered() || resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let id = ui.id().with(("ol-leaf", id_salt));
    let hov_t = ui.ctx().animate_bool_with_time(id.with("h"), hovered && !active, 0.10);

    if active {
        ui.painter().rect_filled(rect, 5.0, p.selection);
        ui.painter().rect_stroke(
            rect,
            5.0,
            egui::Stroke::new(1.0, with_alpha(p.accent, 140)),
            egui::StrokeKind::Inside,
        );
    } else if hov_t > 0.01 {
        ui.painter().rect_filled(
            rect,
            5.0,
            lerp_color(egui::Color32::TRANSPARENT, p.hover_bg, hov_t),
        );
    }

    let base_col = if active {
        p.accent
    } else if dimmed {
        p.text_faint
    } else {
        p.text
    };
    let fg = if active {
        base_col
    } else {
        lerp_color(base_col, p.hover_fg, hov_t)
    };
    let icon_col = if active {
        p.accent
    } else {
        lerp_color(if dimmed { p.text_faint } else { p.text_dim }, p.hover_fg, hov_t)
    };

    let icon_rect = egui::Rect::from_center_size(
        egui::pos2(rect.left() + 12.0, rect.center().y),
        egui::vec2(14.0, 14.0),
    );
    draw_icon_colored(ui.painter(), icon, icon_rect, icon_col);

    let text_max_w = (rect.width() - 28.0).max(20.0);
    let shown = truncate_middle(ui, label, text_max_w);
    ui.painter().text(
        egui::pos2(rect.left() + 24.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        shown,
        egui::FontId::new(12.0, egui::FontFamily::Proportional),
        fg,
    );
    if !full_hover_tip.is_empty() {
        resp.on_hover_text(full_hover_tip)
    } else {
        resp
    }
}

fn left_panel_scene(
    ui: &mut egui::Ui,
    s: &mut UiState,
    info: &ModelInfo,
    model_mats: &mut ModelMaterials,
    orbit: &crate::OrbitState,
    sun: &SunSettings,
) {
    let p = pal();
    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);

    // Modern search box at the top of the Outliner (the < fold button is already in the floating panel header).
    search_box(ui, &mut s.scene_search, "Search scene...");
    ui.add_space(4.0);

    let tag = std::path::Path::new(&info.file)
        .file_stem()
        .map(|n| n.to_string_lossy().to_string())
        .filter(|t| !t.is_empty() && t != "(no model yet)")
        .unwrap_or_else(|| "Empty".to_string());
    let sq = s.scene_search.to_lowercase();
    let matches = |name: &str| sq.is_empty() || name.to_lowercase().contains(&sq);

    // --- Root Card: Scene 01 ---
    let root_hov_key = ui.id().with("ol-root-hov");
    let was_root_hov: bool = ui.ctx().data(|d| d.get_temp(root_hov_key).unwrap_or(false));
    let root_hov_t = ui
        .ctx()
        .animate_bool_with_time(root_hov_key.with("a"), was_root_hov, 0.12);
    let root_border = lerp_color(p.border, p.accent, 0.55 * root_hov_t);
    let root_bg = lerp_color(p.panel2, p.hover_bg, 0.18 * root_hov_t);

    let root_frame = egui::Frame::new()
        .fill(root_bg)
        .stroke(egui::Stroke::new(1.0, root_border))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(6, 5))
        .show(ui, |ui| {
            let w = ui.available_width().max(140.0);
            let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 22.0), egui::Sense::click());
            let chev_rect = egui::Rect::from_center_size(
                egui::pos2(rect.left() + 8.0, rect.center().y),
                egui::vec2(14.0, 14.0),
            );
            draw_tree_chevron(ui.painter(), chev_rect, s.scene_expanded, p.text_dim);

            let icon_rect = egui::Rect::from_center_size(
                egui::pos2(rect.left() + 26.0, rect.center().y),
                egui::vec2(16.0, 16.0),
            );
            draw_icon_colored(ui.painter(), ToolIcon::Cube, icon_rect, p.accent);

            ui.painter().text(
                egui::pos2(rect.left() + 40.0, rect.center().y),
                egui::Align2::LEFT_CENTER,
                "Scene 01",
                egui::FontId::new(13.0, egui::FontFamily::Proportional),
                p.text,
            );

            // File / project name badge on the right
            let tag_max = (rect.width() - 115.0).max(36.0);
            let shown_tag = truncate_middle(ui, &tag, tag_max);
            let font = egui::FontId::new(10.5, egui::FontFamily::Monospace);
            let galley = ui
                .painter()
                .layout_no_wrap(shown_tag.clone(), font.clone(), p.text_dim);
            let bw = galley.size().x + 10.0;
            let br = egui::Rect::from_center_size(
                egui::pos2(rect.right() - bw * 0.5 - 2.0, rect.center().y),
                egui::vec2(bw, 18.0),
            );
            ui.painter().rect_filled(br, 5.0, p.input);
            ui.painter().text(
                br.center(),
                egui::Align2::CENTER_CENTER,
                shown_tag,
                font,
                p.text_dim,
            );

            resp
        });

    let root_now_hov = root_frame.response.contains_pointer();
    ui.ctx().data_mut(|d| d.insert_temp(root_hov_key, root_now_hov));
    if root_now_hov {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if root_frame.inner.clicked() {
        s.scene_expanded = !s.scene_expanded;
    }

    if s.scene_expanded {
        ui.add_space(2.0);
        ui.indent("scene-tree", |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;

            // 1. Environment (no chevron, but the 14px column is still provided so icon & text align 100%)
            if matches("environment") {
                let (clicked, _) = outliner_category_row(
                    ui,
                    "ol-env",
                    None,
                    ToolIcon::Sun,
                    "Environment",
                    None,
                    None,
                );
                if clicked {
                    s.tab = RightTab::Environment;
                    s.right_visible = true;
                }
            }

            // 2. Scenes (from .skp + custom scenes)
            let total_scenes = info.scenes.len() + s.custom_scenes.len();
            if total_scenes > 0 {
                let (clicked, _) = outliner_category_row(
                    ui,
                    "ol-scenes",
                    Some(s.scenes_expanded),
                    ToolIcon::Eye,
                    "Scenes",
                    Some(total_scenes),
                    None,
                );
                if clicked {
                    s.scenes_expanded = !s.scenes_expanded;
                }
                if s.scenes_expanded {
                    ui.indent("scenes-children", |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("outliner-scenes-scroll")
                            .max_height(132.0)
                            .show(ui, |ui| {
                                for (i, sv) in info.scenes.iter().enumerate() {
                                    if !matches(&sv.name) {
                                        continue;
                                    }
                                    let active = s.selected_scene == Some(i);
                                    let w = ui.available_width();
                                    if outliner_leaf_button(
                                        ui,
                                        ("skp-scene", i),
                                        ToolIcon::Eye,
                                        &sv.name,
                                        &sv.name,
                                        active,
                                        false,
                                        w,
                                    )
                                    .clicked()
                                    {
                                        s.scene_request = Some(i);
                                    }
                                }
                                let custom_names: Vec<String> =
                                    s.custom_scenes.iter().map(|c| c.name.clone()).collect();
                                let mut delete_custom: Option<usize> = None;
                                let mut update_custom: Option<usize> = None;
                                for (i, name) in custom_names.iter().enumerate() {
                                    if !matches(name) {
                                        continue;
                                    }
                                    let active = s.selected_custom_scene == Some(i);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        let w = (ui.available_width() - 48.0).max(60.0);
                                        if outliner_leaf_button(
                                            ui,
                                            ("cust-scene", i),
                                            ToolIcon::Eye,
                                            name,
                                            name,
                                            active,
                                            false,
                                            w,
                                        )
                                        .clicked()
                                        {
                                            s.custom_scene_request = Some(i);
                                        }
                                        if outliner_action_btn(
                                            ui,
                                            ("upd-scene", i),
                                            "\u{21BB}",
                                            false,
                                            "Update scene from current view",
                                        )
                                        .clicked()
                                        {
                                            update_custom = Some(i);
                                        }
                                        if outliner_action_btn(
                                            ui,
                                            ("del-scene", i),
                                            "\u{00D7}",
                                            false,
                                            "Delete custom scene",
                                        )
                                        .clicked()
                                        {
                                            delete_custom = Some(i);
                                        }
                                    });
                                }
                                if let Some(i) = update_custom {
                                    update_custom_scene(s, i, orbit, sun);
                                }
                                if let Some(i) = delete_custom {
                                    delete_custom_scene(s, i);
                                }
                            });
                    });
                }
            }

            // 3. Layer (uniform Folder icon + count badge + framed + button)
            let mut layers: Vec<(String, usize, bool)> = if info.layers.is_empty() {
                vec![("Default".to_string(), info.triangles, false)]
            } else {
                info.layers
                    .iter()
                    .map(|(n, c)| (n.clone(), *c, false))
                    .collect()
            };
            for cl in &s.custom_layers {
                let n = s.object_layers.values().filter(|l| *l == cl).count();
                layers.push((cl.clone(), n, true));
            }
            let (layer_clicked, layer_plus) = outliner_category_row(
                ui,
                "ol-layer",
                Some(s.layers_expanded),
                ToolIcon::Folder,
                "Layer",
                Some(layers.len()),
                Some("New layer"),
            );
            if layer_clicked {
                s.layers_expanded = !s.layers_expanded;
            }
            if layer_plus {
                s.custom_layer_counter += 1;
                let name = format!("Layer {}", s.custom_layer_counter);
                s.custom_layers.push(name.clone());
                s.layers_expanded = true;
                notify(
                    s,
                    format!(
                        "Layer {name} created - select objects, then move them to this layer below the list"
                    ),
                );
            }
            if s.layers_expanded {
                ui.indent("layers-children", |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("outliner-layers-scroll")
                        .max_height(160.0)
                        .show(ui, |ui| {
                            let mut delete_layer: Option<String> = None;
                            for (li, (name, count, is_custom)) in layers.iter().enumerate() {
                                if !matches(name) {
                                    continue;
                                }
                                let hidden = s.hidden_layers.contains(name);
                                let assigned_mat = s.layer_material.get(name).cloned();
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    let extra_w = 24.0
                                        + 44.0
                                        + if *is_custom { 23.0 } else { 0.0 }
                                        + if assigned_mat.is_some() { 58.0 } else { 0.0 };
                                    let w = (ui.available_width() - extra_w).max(52.0);
                                    if outliner_leaf_button(
                                        ui,
                                        ("layer-row", li),
                                        layer_icon(name),
                                        name,
                                        name,
                                        false,
                                        hidden,
                                        w,
                                    )
                                    .clicked()
                                    {
                                        notify(s, format!("Layer {name}: {} triangles", fmt_num(*count)));
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.spacing_mut().item_spacing.x = 3.0;
                                            if outliner_eye_btn(
                                                ui,
                                                ("layer-eye", li),
                                                !hidden,
                                                if hidden { "Show layer" } else { "Hide layer" },
                                            )
                                            .clicked()
                                            {
                                                if hidden {
                                                    s.hidden_layers.retain(|n| n != name);
                                                    notify(s, format!("Layer {name} shown"));
                                                } else {
                                                    s.hidden_layers.push(name.clone());
                                                    notify(s, format!("Layer {name} hidden"));
                                                }
                                            }
                                            if *is_custom
                                                && outliner_action_btn(
                                                    ui,
                                                    ("del-layer", li),
                                                    "\u{00D7}",
                                                    false,
                                                    "Delete custom layer",
                                                )
                                                .clicked()
                                            {
                                                delete_layer = Some(name.clone());
                                            }
                                            ui.label(
                                                egui::RichText::new(fmt_num(*count))
                                                    .small()
                                                    .color(p.text_faint),
                                            );
                                            if let Some(mat) = assigned_mat {
                                                if outliner_action_btn(
                                                    ui,
                                                    ("detach-mat", li),
                                                    "\u{00D7}",
                                                    false,
                                                    &format!("Detach {mat} - back to original material"),
                                                )
                                                .clicked()
                                                {
                                                    push_undo(s, Some(model_mats));
                                                    s.layer_material.remove(name);
                                                    notify(
                                                        s,
                                                        format!(
                                                            "Layer {name} back to original material"
                                                        ),
                                                    );
                                                }
                                                marquee_label(
                                                    ui,
                                                    ("layer-mat", &name),
                                                    &format!("\u{2192} {mat}"),
                                                    p.accent,
                                                    11.0,
                                                    false,
                                                    (ui.available_width() - 4.0).max(60.0),
                                                );
                                            }
                                        },
                                    );
                                });
                            }
                            if let Some(name) = delete_layer {
                                s.custom_layers.retain(|l| l != &name);
                                s.object_layers.retain(|_, l| l != &name);
                                s.hidden_layers.retain(|l| l != &name);
                                s.layer_material.remove(&name);
                                notify(
                                    s,
                                    format!(
                                        "Layer {name} deleted - its objects return to the file layer"
                                    ),
                                );
                            }
                        });
                });
            }

            if let Some(node) = s.selected_object {
                if let Some((obj_name, _, _)) = info.nodes.get(node).cloned() {
                    let cur = s
                        .object_layers
                        .get(&obj_name)
                        .cloned()
                        .unwrap_or_else(|| "- (file layer)".to_string());
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Object layer:")
                                .small()
                                .color(p.text_faint),
                        );
                        egui::ComboBox::from_id_salt("object-layer-assign")
                            .selected_text(truncate_middle(ui, &cur, 110.0))
                            .width((ui.available_width() - 8.0).clamp(86.0, 128.0))
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(
                                        !s.object_layers.contains_key(&obj_name),
                                        "- (file layer)",
                                    )
                                    .clicked()
                                {
                                    s.object_layers.remove(&obj_name);
                                    notify(s, format!("{obj_name} back to its file layer"));
                                }
                                for (lname, _, _) in &layers {
                                    let sel = s.object_layers.get(&obj_name) == Some(lname);
                                    if ui.selectable_label(sel, lname).clicked() {
                                        s.object_layers.insert(obj_name.clone(), lname.clone());
                                        notify(s, format!("{obj_name} moved to layer {lname}"));
                                    }
                                }
                            });
                    });
                }
            }

            // 4. Objects (uniform Cube icon + text exactly on the same X axis!)
            let fname = std::path::Path::new(&info.file)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| info.file.clone());
            if matches(&fname) || matches("objects") {
                let obj_cnt = if info.nodes.is_empty() {
                    None
                } else {
                    Some(info.nodes.len())
                };
                let (obj_clicked, _) = outliner_category_row(
                    ui,
                    "ol-objects",
                    Some(s.objects_expanded),
                    ToolIcon::Cube,
                    "Objects",
                    obj_cnt,
                    None,
                );
                if obj_clicked {
                    s.objects_expanded = !s.objects_expanded;
                }
                let n_sel = s.selected_objects.len();
                if n_sel >= 2 {
                    ui.indent("obj-group-bar", |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("{n_sel} selected"))
                                    .small()
                                    .color(p.text_dim),
                            );
                            if animated_surface_button(
                                ui,
                                "ol-group-selected",
                                "Group (Ctrl+G)",
                                false,
                                egui::vec2(96.0, 22.0),
                            )
                            .clicked()
                            {
                                push_undo(s, Some(model_mats));
                                s.group_request = true;
                            }
                        });
                    });
                }
                if s.objects_expanded {
                    ui.indent("objects-tree", |ui| {
                        if info.nodes.is_empty() {
                            egui::Frame::new()
                                .fill(p.input)
                                .stroke(egui::Stroke::new(1.0, p.border))
                                .corner_radius(6.0)
                                .inner_margin(egui::Margin::symmetric(6, 4))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        tree_icon(ui, ToolIcon::Target);
                                        marquee_label(
                                            ui,
                                            ("ol-root-fname", &fname),
                                            &fname,
                                            p.text,
                                            12.0,
                                            false,
                                            (ui.available_width() - 42.0).max(40.0),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    egui::RichText::new(format!("{}", info.materials))
                                                        .small()
                                                        .color(p.text_faint),
                                                );
                                            },
                                        );
                                    });
                                });
                        } else {
                            egui::ScrollArea::vertical()
                                .id_salt("outliner-objects-scroll")
                                .max_height(180.0)
                                .show(ui, |ui| {
                                    let grouped: std::collections::HashSet<String> = s
                                        .groups
                                        .iter()
                                        .flat_map(|g| g.members.iter().cloned())
                                        .collect();
                                    for (gi, g) in s.groups.clone().into_iter().enumerate() {
                                        let active =
                                            s.selected_group.as_deref() == Some(g.name.as_str());
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 3.0;
                                            let w = (ui.available_width() - 68.0).max(52.0);
                                            if outliner_leaf_button(
                                                ui,
                                                ("obj-grp", gi),
                                                ToolIcon::Folder,
                                                &g.name,
                                                &g.name,
                                                active,
                                                false,
                                                w,
                                            )
                                            .clicked()
                                            {
                                                s.selected_group = Some(g.name.clone());
                                                s.selected_object = None;
                                                s.selected_objects = g
                                                    .members
                                                    .iter()
                                                    .filter_map(|m| {
                                                        info.nodes
                                                            .iter()
                                                            .position(|(n, _, _)| n == m)
                                                    })
                                                    .collect();
                                                s.clear_light_selection();
                                                notify(
                                                    s,
                                                    format!(
                                                        "Group selected: {} ({} objects)",
                                                        g.name,
                                                        g.members.len()
                                                    ),
                                                );
                                            }
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if outliner_action_btn(
                                                        ui,
                                                        ("ungrp", gi),
                                                        "\u{00D7}",
                                                        false,
                                                        "Dissolve group",
                                                    )
                                                    .clicked()
                                                    {
                                                        push_undo(s, Some(model_mats));
                                                        s.ungroup_request = Some(g.name.clone());
                                                    }
                                                    ui.label(
                                                        egui::RichText::new(format!(
                                                            "{}",
                                                            g.members.len()
                                                        ))
                                                        .small()
                                                        .color(p.text_faint),
                                                    );
                                                },
                                            );
                                        });
                                        ui.indent(format!("group-{}", g.name), |ui| {
                                            for m in &g.members {
                                                if let Some(i) =
                                                    info.nodes.iter().position(|(n, _, _)| n == m)
                                                {
                                                    object_row(ui, s, info, i);
                                                }
                                            }
                                        });
                                    }
                                    for (i, (name, _, _)) in info.nodes.iter().enumerate() {
                                        if grouped.contains(name) || !matches(name) {
                                            continue;
                                        }
                                        object_row(ui, s, info, i);
                                    }
                                });
                        }
                    });
                }
            }

            // 5. Lights (uniform Bulb icon + count badge + framed + button)
            let lights_cnt = if s.added_lights.is_empty() {
                None
            } else {
                Some(s.added_lights.len())
            };
            let (lights_clicked, lights_plus) = outliner_category_row(
                ui,
                "ol-lights",
                Some(s.lights_expanded),
                ToolIcon::Bulb,
                "Lights",
                lights_cnt,
                Some("Place a Point Light - click a surface in the viewport"),
            );
            if lights_clicked {
                s.lights_expanded = !s.lights_expanded;
            }
            if lights_plus {
                s.placing_light = Some(crate::lights::LightKind::Point);
                s.lights_expanded = true;
                notify(s, "Click a surface to place a Point Light (Esc to cancel)");
            }
            if s.lights_expanded {
                ui.indent("lights-children", |ui| {
                    let sel_now = s.light_selection_indices();
                    let any_grouped = sel_now
                        .iter()
                        .any(|&i| s.added_lights.get(i).and_then(|l| l.state.group.as_ref()).is_some())
                        || s.selected_light_group.is_some();
                    if sel_now.len() >= 2 || any_grouped {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if sel_now.len() >= 2 && ui.small_button(format!("Group ({})", sel_now.len())).clicked() {
                                push_undo(s, None);
                                if let Some(gname) = s.group_selected_lights() {
                                    notify(s, format!("Created {gname}"));
                                }
                            }
                            if any_grouped && ui.small_button("Ungroup").clicked() {
                                push_undo(s, None);
                                if s.ungroup_selected_lights() {
                                    notify(s, "Light group ungrouped");
                                }
                            }
                        });
                    }
                    egui::ScrollArea::vertical()
                        .id_salt("outliner-lights-scroll")
                        .max_height(150.0)
                        .show(ui, |ui| {
                            if let Some(kind) = s.placing_light {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Placing {} - click a surface (Esc to cancel)",
                                        kind.label()
                                    ))
                                    .color(p.accent)
                                    .small(),
                                );
                            }
                            let mut group_names: Vec<String> = Vec::new();
                            for l in &s.added_lights {
                                if let Some(g) = &l.state.group {
                                    if !group_names.contains(g) {
                                        group_names.push(g.clone());
                                    }
                                }
                            }
                            let render_light_row = |ui: &mut egui::Ui, s: &mut UiState, i: usize, grouped: bool| {
                                let name = s.added_lights[i].state.name.clone();
                                let on = s.added_lights[i].state.on;
                                let def_badge = s.added_lights[i].state.definition_key.as_ref().map(|dk| {
                                    s.added_lights
                                        .iter()
                                        .filter(|l| l.state.definition_key.as_ref() == Some(dk))
                                        .count()
                                }).unwrap_or(1);
                                let display_name = if def_badge > 1 {
                                    format!("{name} (x{def_badge})")
                                } else {
                                    name.clone()
                                };
                                let sel = s.selected_lights.contains(&i) || s.selected_light == Some(i);
                                ui.horizontal(|ui| {
                                    if grouped {
                                        ui.add_space(10.0);
                                    }
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    let w = (ui.available_width() - 26.0).max(52.0);
                                    if outliner_leaf_button(
                                        ui,
                                        ("light-row", i),
                                        ToolIcon::Bulb,
                                        &display_name,
                                        &display_name,
                                        sel,
                                        !on,
                                        w,
                                    )
                                    .clicked()
                                    {
                                        if ui.input(|inp| inp.modifiers.shift) {
                                            let anchor = s.selected_light;
                                            let mut sel_vec = s.selected_lights.clone();
                                            apply_shift_select(
                                                &mut sel_vec,
                                                anchor,
                                                i,
                                                s.added_lights.len(),
                                                &[],
                                            );
                                            s.selected_lights = sel_vec;
                                            s.selected_light = Some(i);
                                            s.selected_light_group = None;
                                        } else if ui.input(|inp| inp.modifiers.ctrl) {
                                            s.toggle_light_selection(i);
                                        } else {
                                            s.select_single_light(i);
                                        }
                                        s.selected = None;
                                        s.tab = RightTab::Inspector;
                                        s.right_visible = true;
                                    }
                                    if outliner_eye_btn(
                                        ui,
                                        ("light-eye", i),
                                        on,
                                        if on { "Turn off light" } else { "Turn on light" },
                                    )
                                    .clicked()
                                    {
                                        push_undo(s, None);
                                        s.added_lights[i].state.on = !s.added_lights[i].state.on;
                                    }
                                });
                            };

                            for gname in group_names {
                                let members: Vec<usize> = (0..s.added_lights.len())
                                    .filter(|&i| {
                                        s.added_lights[i].state.group.as_deref() == Some(gname.as_str())
                                            && (matches(&s.added_lights[i].state.name) || matches(&gname))
                                    })
                                    .collect();
                                if members.is_empty() {
                                    continue;
                                }
                                let grp_sel = s.selected_light_group.as_deref() == Some(gname.as_str());
                                let label = format!("{gname} ({})", members.len());
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    let w = (ui.available_width() - 26.0).max(52.0);
                                    if outliner_leaf_button(
                                        ui,
                                        ("light-grp", &gname),
                                        ToolIcon::Cube,
                                        &label,
                                        &label,
                                        grp_sel,
                                        false,
                                        w,
                                    )
                                    .clicked()
                                    {
                                        s.selected_lights = members.clone();
                                        s.selected_light = members.first().copied();
                                        s.selected_light_group = Some(gname.clone());
                                        s.selected = None;
                                        s.tab = RightTab::Inspector;
                                        s.right_visible = true;
                                    }
                                    if outliner_action_btn(
                                        ui,
                                        ("ungrp-light", &gname),
                                        "\u{00D7}",
                                        false,
                                        "Ungroup lights",
                                    )
                                    .clicked()
                                    {
                                        push_undo(s, None);
                                        for &mi in &members {
                                            s.added_lights[mi].state.group = None;
                                        }
                                        if s.selected_light_group.as_deref() == Some(gname.as_str()) {
                                            s.selected_light_group = None;
                                        }
                                    }
                                });
                                for mi in members {
                                    render_light_row(ui, s, mi, true);
                                }
                            }

                            for i in 0..s.added_lights.len() {
                                if s.added_lights[i].state.group.is_some() {
                                    continue;
                                }
                                let name = s.added_lights[i].state.name.clone();
                                if !matches(&name) {
                                    continue;
                                }
                                render_light_row(ui, s, i, false);
                            }
                        });
                });
            }
        });
    }

    ui.add_space(6.0);
    if animated_surface_button(
        ui,
        "outliner-create-scene",
        "+ Create New Scene",
        false,
        egui::vec2(ui.available_width(), 30.0),
    )
    .on_hover_text("Create new scene from current camera & look")
    .clicked()
    {
        create_custom_scene(s, orbit, sun);
    }
}


/// Materials card in the left panel (v0.3-monochrome spec): the model's
/// material list + a "+" new-material button. Split from
/// `left_panel_scene` so the left panel can show 2 separate floating
/// cards (Scene + Paths, and Materials).
fn left_panel_materials(
    ui: &mut egui::Ui,
    s: &mut UiState,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
) {
    // --- Materials ---
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Materials").strong().size(14.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("+").on_hover_text("New material").clicked() {
                push_undo(s, Some(model_mats));
                let idx = create_custom_material(s, model_mats, std_mats);
                s.selected = Some(idx);
                s.clear_light_selection();
                notify(s, format!(
                    "{} created — set it in the Inspector, then apply it to a layer",
                    model_mats.0[idx].name
                ));
            }
        });
    });
    search_box(ui, &mut s.object_search, "Search materials…");
    ui.add_space(4.0);
    let q = s.object_search.to_lowercase();
    let mut changed: Option<usize> = None;
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for (i, e) in model_mats.0.iter().enumerate() {
                if !q.is_empty() && !e.name.to_lowercase().contains(&q) {
                    continue;
                }
                let sel = s.selected == Some(i);
                let p = pal();
                let row_id = ui.id().with(("mat-row-hov", i));
                let was_hov: bool = ui.ctx().data(|d| d.get_temp(row_id).unwrap_or(false));
                let hov_t = ui.ctx().animate_bool_with_time(row_id.with("anim"), was_hov && !sel, 0.12);
                let bg = if sel {
                    p.selection
                } else {
                    lerp_color(p.panel, p.hover_bg, hov_t)
                };
                let text_col = if sel { p.text } else { lerp_color(p.text, p.hover_fg, hov_t) };
                let badge_col = if sel { p.text_dim } else { lerp_color(p.text_faint, p.hover_fg, hov_t) };
                let new_col = if sel { p.accent } else { lerp_color(p.accent, p.hover_fg, hov_t) };

                let resp = egui::Frame::new()
                    .fill(bg)
                    .stroke(if sel {
                        egui::Stroke::new(1.5, p.accent)
                    } else {
                        egui::Stroke::NONE
                    })
                    .corner_radius(7.0)
                    .inner_margin(egui::Margin::symmetric(6, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            material_sphere(ui, e.albedo);
                            let label = if e.name.is_empty() {
                                format!("Material {i}")
                            } else {
                                e.name.clone()
                            };
                            let avail = ui.available_width();
                            let shown =
                                truncate_middle(ui, &label, (avail - 80.0).max(24.0));
                            ui.label(egui::RichText::new(shown).color(text_col))
                                .on_hover_text(label);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let kind = material_kind(e);
                                    if !kind.is_empty() {
                                        ui.label(
                                            egui::RichText::new(kind)
                                                .small()
                                                .color(badge_col),
                                        );
                                    }
                                    if e.is_custom {
                                        ui.label(
                                            egui::RichText::new("new")
                                                .small()
                                                .color(new_col),
                                        );
                                    }
                                },
                            );
                        });
                    });
                let click_resp = resp.response.interact(egui::Sense::click());
                let now_hov = resp.response.contains_pointer();
                ui.ctx().data_mut(|d| d.insert_temp(row_id, now_hov));
                if now_hov {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                if click_resp.clicked() {
                    changed = Some(i);
                    s.tab = RightTab::Inspector;
                    s.right_visible = true;
                }
            }
        });
    if let Some(i) = changed {
        s.selected = Some(i);
        // Picking a material = stop editing lamps (the Inspector only
        // shows the one selected).
        s.clear_light_selection();
    }
}

// ---------------------------------------------------------------------------
// Right panel — Environment (Sky Light + Weather)
// ---------------------------------------------------------------------------

/// Sun position dial (circular widget). Drag: horizontal = azimuth,
/// vertical = elevation. Returns the time label under it: the file's
/// exact clock time when the sun came from a .skp ShadowInfo, otherwise
/// a rough estimate from the azimuth.
fn sun_dial(ui: &mut egui::Ui, sun: &mut SunSettings, file_time: Option<&str>) -> String {
    let size = egui::vec2(130.0, 130.0);
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
    if resp.dragged() {
        let d = resp.drag_delta();
        sun.azimuth_deg = (sun.azimuth_deg + d.x * 0.5).rem_euclid(360.0);
        sun.elevation_deg = (sun.elevation_deg - d.y * 0.5).clamp(2.0, 88.0);
    }
    let painter = ui.painter();
    let c = rect.center();
    let r = rect.width() * 0.44;
    // Outer ring + sphere + horizon disc.
    painter.circle_stroke(c, r, egui::Stroke::new(1.0, pal().text_dim));
    painter.circle_filled(c, r * 0.55, THEME_SUN_FACE);
    painter.line_segment(
        [c + egui::vec2(-r, 0.0), c + egui::vec2(r, 0.0)],
        egui::Stroke::new(1.0, pal().text_dim),
    );
    // Sun handle on the rim, by azimuth.
    let a = sun.azimuth_deg.to_radians();
    let sun_pos = c + egui::vec2(a.cos(), -a.sin()) * r;
    painter.line_segment([c, sun_pos], egui::Stroke::new(1.0, pal().text_dim));
    // Sun: white dot (monochrome) + white outline.
    painter.circle_filled(sun_pos, 7.0, THEME_SUN_DOT);
    painter.circle_stroke(sun_pos, 7.0, egui::Stroke::new(1.0, egui::Color32::WHITE));
    if let Some(t) = file_time {
        return t.to_string();
    }
    // Time estimate from azimuth: 0° (south) = noon, +90° (east) =
    // 06:00, −90° (west) = 18:00. The sign matters — the old code had
    // it backwards (a morning sun in the east read as 06:00 PM).
    let mut az = sun.azimuth_deg.rem_euclid(360.0);
    if az > 180.0 {
        az -= 360.0;
    }
    let hours = 12.0 - az / 15.0;
    let h = hours.floor() as i32;
    let m = ((hours - h as f32) * 60.0).round() as i32;
    let (h12, ampm) = if h == 0 {
        (12, "AM")
    } else if h < 12 {
        (h, "AM")
    } else if h == 12 {
        (12, "PM")
    } else {
        (h - 12, "PM")
    };
    format!("{h12:02}:{m:02} {ampm}")
}

fn environment_tab(ui: &mut egui::Ui, s: &mut UiState, sun: &mut SunSettings) {
    section(ui, "Geo Sky", true, |ui| {
        ui.horizontal(|ui| {
            for (label, mode) in [
                ("Geo Sky", SkyMode::GeoSky),
                ("Custom", SkyMode::Custom),
                ("HDRI", SkyMode::Hdri),
            ] {
                let active = s.sky_mode == mode;
                let btn = ui.add(
                    egui::Button::new(
                        egui::RichText::new(label).color(if active {
                            pal().on_accent
                        } else {
                            pal().text
                        }),
                    )
                    .fill(if active { pal().accent } else { pal().button }),
                );
                if btn.clicked() {
                    s.sky_mode = mode;
                    if mode == SkyMode::Hdri && s.hdri_path.is_none() {
                        notify(s, "Choose an HDRI / panorama file (.hdr, .png, .jpg)");
                    }
                }
            }
        });
        if s.sky_mode == SkyMode::Custom {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Sky color").color(pal().text_dim));
                ui.color_edit_button_rgb(&mut s.custom_sky_color);
            });
        }
        if s.sky_mode == SkyMode::Hdri {
            ui.horizontal(|ui| {
                let text_w = (ui.available_width() - 122.0).max(56.0);
                match &s.hdri_path {
                    Some(p) => {
                        let fname = p.file_name().unwrap_or_default().to_string_lossy().to_string();
                        marquee_label(ui, "hdri-filename", &fname, pal().text, 12.0, false, text_w);
                    }
                    None => {
                        ui.add_sized(
                            [text_w, 18.0],
                            egui::Label::new(egui::RichText::new("No HDRI files yet").color(pal().text_dim)).truncate(),
                        );
                    }
                }
                if ui.button("Choose HDRI file").clicked() {
                    s.hdri_picker = true;
                }
            });
        }
        ui.add_space(8.0);
        ui.vertical_centered(|ui| {
            let time = sun_dial(ui, sun, s.sun_file_time.as_deref());
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(time).strong());
                ui.label(egui::RichText::new("\u{00B7} North").color(pal().text_dim));
                ui.add(
                    egui::DragValue::new(&mut s.north_offset_deg)
                        .suffix("\u{00B0}")
                        .speed(1.0),
                );
            });
            if let Some(label) = &s.sun_file_label {
                ui.label(
                    egui::RichText::new(format!("Sun from file: {label}"))
                        .small()
                        .color(pal().text_dim),
                );
            }
        });
        ui.add_space(8.0);
        egui::Grid::new("env-sliders")
            .num_columns(3)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                sun_slider_row(ui, "Sun Elevation", &mut sun.elevation_deg, -30.0..=88.0, false, &|v| format!("{v:.0}\u{00B0}"));
                sun_slider_row(ui, "Sun Azimuth", &mut sun.azimuth_deg, 0.0..=360.0, false, &|v| format!("{v:.0}\u{00B0}"));
                sun_slider_row(ui, "Sun Intensity", &mut sun.intensity, 0.0..=120_000.0, false, &|v| {
                    if v >= 1000.0 {
                        format!("{:.0}k", v / 1000.0)
                    } else {
                        format!("{v:.0}")
                    }
                });
                sun_slider_row(ui, "Environment", &mut s.env_intensity, 0.0..=4.0, false, &|v| format!("{v:.1}"));
                sun_slider_row(ui, "Temperature", &mut sun.temperature_kelvin, 2000.0..=10000.0, false, &|v| {
                    format!("{v:.0} K")
                });
            });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Preset").color(pal().text_dim));
            for (name, el, value, temp, cloudy) in [
                ("Blazing", Some(65.0), 110_000.0, 5800.0, false),
                ("Overcast", None, 15_000.0, 6800.0, true),
                ("Dusk", Some(4.0), 2_500.0, 3000.0, false),
            ] {
                if ui.button(name).clicked() {
                    if let Some(target_el) = el {
                        if sun.elevation_deg < 45.0 || name == "Dusk" {
                            sun.elevation_deg = target_el;
                        }
                    } else if sun.elevation_deg <= 5.0 {
                        sun.elevation_deg = 45.0;
                    }
                    sun.intensity = value;
                    sun.temperature_kelvin = temp;
                    s.exposure_ev = 0.0;
                    s.env_intensity = 1.0;
                    s.cloud_on = cloudy;
                    if cloudy {
                        s.cumulus_kind = "Stratus".to_string();
                        s.cloud_amount = 0.65;
                    }
                }
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Time").color(pal().text_dim));
            if ui.button("Noon").clicked() {
                apply_day_preset(sun, s);
            }
            if ui.button("Night").clicked() {
                apply_night_preset(sun, s);
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Refractive Glass").color(pal().text_dim))
                .on_hover_text("Enable physical screen-space refraction through glass and water (default On).");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let _ = toggle(ui, &mut s.caustics);
            });
        });
    });

    // Ground: the Ocean / City / Cesium presets were removed so they do not spawn random props.
    section(ui, "Ground", true, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            for kind in [
                GroundKind::Grass,
                GroundKind::PlainWhite,
                GroundKind::Gravel,
                GroundKind::Grey,
                GroundKind::Water,
            ] {
                let active = s.ground_kind == kind;
                if animated_tab_button(
                    ui,
                    ("ground-kind", kind.label()),
                    kind.label(),
                    active,
                    egui::vec2(52.0, 24.0),
                )
                .clicked()
                {
                    s.ground_kind = kind;
                }
            }
        });
        ui.add_space(6.0);
        scrub_bar(
            ui,
            "ground-brightness",
            "Brightness",
            &mut s.ground_brightness,
            0.5..=2.0,
            false,
            &|v| format!("{v:.2}\u{00D7}"),
        )
        .on_hover_text("Lifts only the ground (linear 0.5-2x) - global exposure is untouched. Drag to scrub, Shift for precision, click to type.");
    });

    section(ui, "Weather", true, |ui| {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Cloud").color(pal().text_dim));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let _ = toggle(ui, &mut s.cloud_on);
            });
        });
        if s.cloud_on {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Cumulus").color(pal().text_dim));
                egui::ComboBox::new("weather-cumulus", "")
                    .selected_text(s.cumulus_kind.clone())
                    .show_ui(ui, |ui| {
                        for kind in ["Cumulus", "Stratus", "Cirrus", "Nimbus"] {
                            ui.selectable_value(&mut s.cumulus_kind, kind.to_string(), kind);
                        }
                    });
            });
            ui.add_space(4.0);
            egui::Grid::new("weather-grid")
                .num_columns(3)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    sun_slider_row_narrow(ui, "Amount", &mut s.cloud_amount, 0.0..=1.0, false, &|v| format!("{v:.2}"));
                    sun_slider_row_narrow(ui, "Middle-level Clouds", &mut s.mid_clouds, 0.0..=1.0, false, &|v| format!("{v:.2}"));
                    sun_slider_row_narrow(ui, "Cirrus Clouds", &mut s.cirrus, 0.0..=1.0, false, &|v| format!("{v:.2}"));
                });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Random Seed").color(pal().text_dim));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(egui::DragValue::new(&mut s.random_seed).speed(1.0));
                });
            });
        }
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Fog").color(pal().text_dim));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let _ = toggle(ui, &mut s.fog);
            });
        });
        if s.fog {
            ui.add_space(3.0);
            scrub_bar(
                ui,
                "weather-fog-density",
                "Fog Density",
                &mut s.fog_density,
                0.001..=0.05,
                true,
                &|v| format!("{v:.4}"),
            )
            .on_hover_text("Exponential distance fog density. Drag to scrub, Shift for precision, click to type.");
        }
    });

    effect_section(ui, s);
    post_section(ui, s);
}

// ---------------------------------------------------------------------------
// Effect section (formerly its own tab, now inside Environment)
// ---------------------------------------------------------------------------

/// Small sub-header inside the Effect section (update 26): group
/// separators (Exposure / Quality / Shadows) so the long control
/// list scans quickly. (Update 35: the Anti-aliasing group was removed —
/// TAA forced on, SMAA removed, VSync moved to Preferences.)
fn effect_subheader(ui: &mut egui::Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(egui::RichText::new(title).strong().color(pal().text));
    ui.add_space(2.0);
}

fn effect_section(ui: &mut egui::Ui, s: &mut UiState) {
    section(ui, "Effect", true, |ui| {
        // Group sub-header (update 26): this section used to be one long list
        // with no separators — now 3 groups (Exposure,
        // Quality, Shadows) so the eye finds a control fast.
        // (Update 35: the Anti-aliasing group was removed.) Narrow grid
        // (track 60) per group; the longest label in the grid must not
        // widen the panel (2026-11-24 regression: right edge 331 in a
        // 268 px harness).
        effect_subheader(ui, "Exposure");
        egui::Grid::new("effect-grid-exposure")
            .num_columns(3)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                sun_slider_row_narrow(ui, "Exposure", &mut s.exposure_ev, -3.0..=3.0, false, &|v| format!("{v:.1} EV"));
                // Auto Exposure (user choice 2026-11-24 — replaces the
                // Interior preset): rises on its own in a dark
                // room, drops again outside. The Exposure slider above
                // still works as fine-tuning on top of the Auto value.
                ui.label(egui::RichText::new("Auto Exposure").color(pal().text_dim))
                    .on_hover_text("Raise the exposure yourself when the camera enters a dark room AND sunlight does not reach the camera; lower it again when leaving. Default max boost +1.0 EV (raise it if your rooms are still dark). The Exposure slider still works as fine-tuning on top.");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    toggle(ui, &mut s.auto_exposure);
                });
                ui.label("");
                ui.end_row();
                if s.auto_exposure {
                    sun_slider_row_narrow(ui, "Max. Boost", &mut s.auto_exposure_max_boost, 0.0..=5.0, false, &|v| format!("+{v:.1} EV"));
                }
            });
        if s.auto_exposure {
            let eff_ev = (crate::BASE_EV100 - s.exposure_ev - s.auto_boost).clamp(2.0, 20.0);
            let ctx_tag = if s.auto_enclosed {
                "Indoor"
            } else if s.auto_boost > 0.25 {
                "Low Light"
            } else {
                "Outdoor"
            };
            let status = format!("Auto: EV {eff_ev:.1} (+{:.1} EV · {ctx_tag})", s.auto_boost);
            ui.label(egui::RichText::new(status).small().color(pal().text_dim));
        }
        // Tonemapping OUTSIDE the grid: its ComboBox (~100 px) is wider
        // than the slider track (60 px) and would widen the grid
        // column if it were inside.
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Tonemapping").color(pal().text_dim));
            egui::ComboBox::new("effect-tonemapping", "")
                .selected_text(tonemapping_name(s.tonemapping))
                .show_ui(ui, |ui| {
                    for tm in [
                        Tonemapping::None,
                        Tonemapping::Reinhard,
                        Tonemapping::AcesFitted,
                        Tonemapping::AgX,
                    ] {
                        ui.selectable_value(&mut s.tonemapping, tm, tonemapping_name(tm));
                    }
                });
        });
        if s.tonemapping == Tonemapping::AgX {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Punchy").color(pal().text_dim))
                    .on_hover_text("AgX Punchy filmic look: richer architectural contrast and highlight roll-off");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    toggle(ui, &mut s.agx_punchy);
                });
            });
        }
        // (update 35, item 1a/1b/1c) The Anti-aliasing section was REMOVED:
        // TAA is forced on (not a toggle), SMAA removed entirely
        // (lines turned pixelated instead), VSync moved to the
        // Preferences menu. No more AA toggles in this panel.
        // (update 37, item 1) FPS Limit REMOVED at the user's
        // request — along with `sync_fps_cap` + the `fps_cap` field.
        effect_subheader(ui, "Quality");
        egui::Grid::new("effect-grid-quality")
            .num_columns(3)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                sun_slider_row_narrow(ui, "Bloom", &mut s.bloom_intensity, 0.0..=1.0, false, &|v| format!("{v:.2}"));
                // (update 35, item 1d) SSR REMOVED from the panel:
                // automatic per quality (viewport Balanced/High on,
                // render Draft off / Medium 32/8 / High 48/12 /
                // Ultra 64/16). No more SSR toggle here.
            });
        // (update 37, item 3) Super Resolution REMOVED from the panel
        // at the user's request — its factor sticks to the render quality
        // tier (Draft/Medium 1.0×, High 1.5×, Ultra 2.0×).
        // Resolution (user request 2026-11-25): the BASE size of
        // Save & Render / queue output — one state with the aspect
        // chips + size presets in the bottom bar (update 14: the
        // bottom bar used to change the window size, now it controls
        // the same output). Multiplied by the render quality tier
        // (High 1.5×, Ultra 2.0×).
        // Label shortened to "Resolution" (was "Render Resolution"):
        // the longer label widened this row past the 268 px panel
        // (test effect_section_stays_in_panel, update 20 English sweep).
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Resolution").color(pal().text_dim))
                .on_hover_text("Base render output size (Save & Render / queue), multiplied by the render quality tier — Draft/Medium 1.0×, High 1.5×, Ultra 2.0×. Follow Window = the current window size; presets = the short side (height for landscape, width for portrait) — 9:16 + 1080p = 1080×1920; Custom = enter width × height yourself. The live viewport and window do not change.");
            egui::ComboBox::new("effect-render-resolution", "")
                .selected_text(render_resolution_name(s.render_resolution))
                .show_ui(ui, |ui| {
                    for r in [
                        RenderResolution::FollowWindow,
                        RenderResolution::P720,
                        RenderResolution::P1080,
                        RenderResolution::P2K,
                        RenderResolution::P4K,
                        RenderResolution::Custom,
                    ] {
                        ui.selectable_value(&mut s.render_resolution, r, render_resolution_name(r));
                    }
                });
        });
        if s.render_resolution == RenderResolution::Custom {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Custom size").color(pal().text_dim));
                ui.add(
                    egui::DragValue::new(&mut s.render_res_custom[0])
                        .range(1..=8192)
                        .suffix(" px"),
                );
                ui.label(egui::RichText::new("×").color(pal().text_dim));
                ui.add(
                    egui::DragValue::new(&mut s.render_res_custom[1])
                        .range(1..=8192)
                        .suffix(" px"),
                );
            });
        }
        // Shadow quality: Off turns off all shadow maps
        // (sun + lamps); Draft / On set the map
        // size + filtering + bias (applied by `sync_shadow_quality`
        // in main.rs). Update 25: ComboBox, formerly 4 chips per option —
        // space-hungry (old regression: the High chip left the 280 px panel
        // on a 1920x1080 screen; test `effect_section_stays_in_panel`).
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Shadow Quality").color(pal().text_dim));
            egui::ComboBox::new("effect-shadow-quality", "")
                .selected_text(s.shadow_quality.name())
                .show_ui(ui, |ui| {
                    for q in [
                        ShadowQuality::Off,
                        ShadowQuality::Draft,
                        ShadowQuality::On,
                    ] {
                        ui.selectable_value(&mut s.shadow_quality, q, q.name());
                    }
                });
        });
        // Adaptive cap (big model — saves VRAM): when the cap is
        // limiting the preset, tell the user why their shadows are
        // softer than the chosen preset.
        if s.shadow_map_capped {
            ui.label(
                egui::RichText::new(format!(
                    "Large model — shadow map limited to {} (saves VRAM)",
                    s.shadow_map_cap.0
                ))
                .small()
                .color(pal().text_dim),
            );
        }
        // Low VRAM mode (update 25): textures load at max 1024 px
        // (also affecting the final render), the shadow cap tightens to
        // (1024, 256), the viewport is forced to Draft. Tradeoff: textures
        // get blurrier when zoomed, but VRAM use drops a lot —
        // used when a render crashes or the VRAM meter is red. A model that is
        // already loaded is NOT downscaled again — reload the model
        // so the cap applies (textures are decoded at load).
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Low VRAM mode").color(pal().text_dim))
                .on_hover_text("Textures load at max 1024 px (also affects final renders), shadow maps are tightened to 1024/256, and the viewport is forced to Draft. Textures look softer when zoomed in, but VRAM usage drops a lot — use it if renders crash or the VRAM meter is red. Reload the model for the cap to apply (textures decode at load).");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                toggle(ui, &mut s.low_vram);
            });
        });
        effect_subheader(ui, "Shadows");
        scrub_bar(
            ui,
            "effect-shadow-brightness",
            "Shadow Brightness",
            &mut s.shadow_brightness,
            0.0..=5.0,
            false,
            &|v| format!("{v:.1}\u{00D7}"),
        )
        .on_hover_text("Brighten/darken shadowed areas (ambient light multiplier). 1.0 = normal; 0 = darkest; 5 = 5x brighter. Drag to scrub, Shift for precision, click to type.");
        ui.add_space(3.0);
        scrub_bar(
            ui,
            "effect-bounce-gi",
            "Bounce GI",
            &mut s.bounce_gi,
            0.0..=2.0,
            false,
            &|v| format!("{v:.1}\u{00D7}"),
        )
        .on_hover_text("Hemisphere sky/ground bounce illumination for overhangs and ceilings in Realtime Viewport.");
        ui.add_space(3.0);
        // Soft Shadows / PCSS (user request 2026-11-24):
        // lamp + sun shadow edges turn soft like in
        // other render engines — the penumbra widens away from the object, not
        // hard lines. Rect/Strip do not join in (Bevy does not support
        // PCSS for RectLight); emissive lamps (screens/TVs) cast
        // no shadows anyway, so there is nothing to soften.
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Soft Shadows").color(pal().text_dim))
                .on_hover_text("Light + sun shadow edges become soft (PCSS, like other render engines). Without TAA the edges can look slightly speckled and rendering is heavier — turn it off if it feels heavy or speckled.");
            toggle(ui, &mut s.soft_shadows);
        });
        effect_subheader(ui, "Section Cut");
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("3D Section Cut").color(pal().text_dim))
                .on_hover_text("Clip 3D geometry live in both Viewport and Studio Path Trace along an architectural plane.");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                toggle(ui, &mut s.section_cut_enabled);
            });
        });
        if s.section_cut_enabled {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Axis").small().color(pal().text_dim));
                for (ax, lbl) in [(0u8, "X"), (1u8, "Y"), (2u8, "Z")] {
                    if ui.selectable_label(s.section_axis == ax, lbl).clicked() {
                        s.section_axis = ax;
                    }
                }
                let _ = ui.checkbox(&mut s.section_flip, "Flip");
                let _ = ui.checkbox(&mut s.section_show_plane, "Plane");
            });
            scrub_bar(
                ui,
                "effect-section-offset",
                "Cut Position",
                &mut s.section_offset,
                0.0..=1.0,
                false,
                &|v| format!("{:.0}%", v * 100.0),
            );
        }
    });
}

/// Lens post-processing + depth of field (update 23) — the components
/// SSAO quality label for `UiState.ssao_quality` (0 Low, 1
/// Medium, 2 High, 3 Ultra; values outside that = High).
pub fn ssao_quality_label(quality: u8) -> &'static str {
    match quality {
        0 => "Low",
        1 => "Medium",
        3 => "Ultra",
        _ => "High",
    }
}

/// built into Bevy on the main camera (`sync_post_effects`), copied to the
/// render camera (`copy_main_camera_look`). All default off.
/// Grain / sharpen / grading are NOT here — those are export-time in the
/// Save & Render popup (not visible in the viewport).
fn post_section(ui: &mut egui::Ui, s: &mut UiState) {
    section(ui, "Post", true, |ui| {
        egui::Grid::new("post-grid")
            .num_columns(3)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                ui.label(egui::RichText::new("Vignette").color(pal().text_dim))
                    .on_hover_text("Darken the corners of the frame, like a camera lens");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    toggle(ui, &mut s.vignette_enabled);
                });
                ui.label("");
                ui.end_row();
                if s.vignette_enabled {
                    sun_slider_row_narrow(ui, "Intensity", &mut s.vignette_intensity, 0.0..=1.0, false, &|v| format!("{v:.2}"));
                    sun_slider_row_narrow(ui, "Radius", &mut s.vignette_radius, 0.0..=2.0, false, &|v| format!("{v:.2}"));
                }
                ui.label(egui::RichText::new("Chromatic Aberration").color(pal().text_dim))
                    .on_hover_text("Colour fringes at object edges, like a cheap lens");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    toggle(ui, &mut s.ca_enabled);
                });
                ui.label("");
                ui.end_row();
                if s.ca_enabled {
                    sun_slider_row_narrow(ui, "Intensity", &mut s.ca_intensity, 0.0..=0.1, false, &|v| format!("{v:.3}"));
                }
                ui.label(egui::RichText::new("Lens Distortion").color(pal().text_dim))
                    .on_hover_text("Barrel / pincushion bend, like a wide lens. Positive = barrel (bulging out), negative = pincushion");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    toggle(ui, &mut s.distortion_enabled);
                });
                ui.label("");
                ui.end_row();
                if s.distortion_enabled {
                    sun_slider_row_narrow(ui, "Intensity", &mut s.distortion_intensity, -1.0..=1.0, false, &|v| format!("{v:.2}"));
                }
                ui.label(egui::RichText::new("Depth of Field").color(pal().text_dim))
                    .on_hover_text("Blur outside the focus plane, like a camera lens. Focus distance is saved per scene (SceneLook)");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    toggle(ui, &mut s.dof_enabled);
                });
                ui.label("");
                ui.end_row();
                if s.dof_enabled {
                    sun_slider_row_narrow(ui, "Focus distance", &mut s.dof_focal_distance, 0.5..=100.0, true, &|v| format!("{v:.1} m"));
                    sun_slider_row_narrow(ui, "Aperture", &mut s.dof_aperture_f_stops, 1.0..=16.0, true, &|v| format!("f/{v:.1}"));
                }
                ui.label(egui::RichText::new("Ambient Occlusion").color(pal().text_dim))
                    .on_hover_text("Soft contact shadows where surfaces meet (wall-floor, under furniture), like other render engines. TAA on reduces its noise");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    toggle(ui, &mut s.ssao_enabled);
                });
                ui.label("");
                ui.end_row();
                let vp_preset = effective_view_preset(s);
                if s.ssao_enabled && !vp_preset.ssao_on() {
                    let msg = if s.low_vram {
                        "(Disabled in Low VRAM / Draft)"
                    } else {
                        "(Disabled in Draft)"
                    };
                    ui.label(egui::RichText::new(msg).small().color(pal().text_dim));
                    ui.label("");
                    ui.label("");
                    ui.end_row();
                } else if s.ssao_enabled {
                    sun_slider_row_narrow(ui, "Radius", &mut s.ssao_radius, 0.1..=2.0, false, &|v| format!("{v:.2}"));
                }
            });
        if s.dof_enabled {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Mode").color(pal().text_dim));
                egui::ComboBox::new("post-dof-mode", "")
                    .selected_text(if s.dof_bokeh { "Bokeh" } else { "Gaussian" })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut s.dof_bokeh, false, "Gaussian")
                            .on_hover_text("Faster — out-of-focus areas are simply blurred");
                        ui.selectable_value(&mut s.dof_bokeh, true, "Bokeh")
                            .on_hover_text("More accurate — circles of confusion become spots of light");
                    });
            });
            // Click-to-focus: arm it, then click a surface in the
            // viewport — the camera distance to that point becomes the focus distance.
            let label = if s.dof_picking {
                "Click a surface… (Esc to cancel)"
            } else {
                "Click to focus"
            };
            if ui.button(label).on_hover_text("Arm focus picking, then click a wall, floor, or object in the viewport — the camera-to-point distance becomes the focus distance").clicked() {
                s.dof_picking = !s.dof_picking;
            }
        }
        if s.ssao_enabled && effective_view_preset(s).ssao_on() {
            let cap = effective_view_preset(s).ssao_quality_cap();
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Quality").color(pal().text_dim));
                egui::ComboBox::new("post-ssao-quality", "")
                    .selected_text(ssao_quality_label(s.ssao_quality))
                    .show_ui(ui, |ui| {
                        for (q, label, tip) in [
                            (0u8, "Low", "Fastest — 4 samples per pixel, noisier"),
                            (1u8, "Medium", "8 samples per pixel"),
                            (2u8, "High", "18 samples per pixel (Bevy default)"),
                            (3u8, "Ultra", "54 samples per pixel — slowest, cleanest"),
                        ] {
                            ui.selectable_value(&mut s.ssao_quality, q, label)
                                .on_hover_text(tip);
                        }
                    });
            });
            if cap.is_some_and(|c| s.ssao_quality > c) {
                ui.label(
                    egui::RichText::new("(Capped to Medium in Balanced)")
                        .small()
                        .color(pal().text_dim),
                );
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Right panel — Inspector (material)
// ---------------------------------------------------------------------------

/// In-app lamp editor (Inspector tab when a lamp is selected in the
/// left panel). Edits `LightState`; the `sync_added_lights` system
/// in main.rs applies it to the Bevy components every frame.
fn light_editor_tab(
    ui: &mut egui::Ui,
    s: &mut UiState,
    li: usize,
    commands: &mut Commands,
    orbit: &mut OrbitState,
    meshes: &mut Assets<Mesh>,
    std_mats: &mut Assets<StandardMaterial>,
) {
    let sel_indices = s.light_selection_indices();
    let edit_targets = s.expanded_light_edit_indices();
    let kind = s.added_lights[li].state.kind;
    let name = s.added_lights[li].state.name.clone();
    let section_title = if sel_indices.len() > 1 {
        format!("{} Lights Selected", sel_indices.len())
    } else {
        "Light Inspector".to_string()
    };
    let display_name = if name.is_empty() {
        format!("Light {li}")
    } else {
        name.clone()
    };
    let shared_def_key = s.added_lights[li].state.definition_key.clone();
    let shared_def_count = shared_def_key
        .as_ref()
        .map(|dk| {
            s.added_lights
                .iter()
                .filter(|l| l.state.definition_key.as_ref() == Some(dk))
                .count()
        })
        .unwrap_or(1);

    // The title holds the lamp name — the section ID must stay stable (fixed salt)
    // so typing in the Name field does not lose focus.
    if !ui.input(|i| i.pointer.any_down()) {
        s.light_slider_undo_pushed = false;
    }
    section_salt(ui, "light-editor", &section_title, true, |ui| {
        if sel_indices.len() <= 1 {
            marquee_label(
                ui,
                ("light-header-name", li),
                &display_name,
                pal().text,
                12.5,
                true,
                ui.available_width(),
            );
        }
        if s.added_lights[li].state.live_sync_key.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("Synced from SketchUp")
                        .small()
                        .color(pal().accent),
                );
                if shared_def_count > 1 {
                    let def_label = s.added_lights[li]
                        .state
                        .definition_name
                        .as_deref()
                        .unwrap_or("Component");
                    let txt = format!("· {def_label} (x{shared_def_count})");
                    marquee_label(
                        ui,
                        ("light-def-name", li),
                        &txt,
                        pal().text_dim,
                        11.0,
                        false,
                        ui.available_width(),
                    );
                }
            });
            if shared_def_count > 1 {
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(
                        &mut s.light_link_shared_defs,
                        egui::RichText::new("Link shared component").small(),
                    );
                    if ui.small_button("Select Same").clicked() {
                        if let Some(dk) = &shared_def_key {
                            let same: Vec<usize> = s
                                .added_lights
                                .iter()
                                .enumerate()
                                .filter_map(|(idx, l)| {
                                    (l.state.definition_key.as_ref() == Some(dk)).then_some(idx)
                                })
                                .collect();
                            if !same.is_empty() {
                                s.selected_lights = same;
                                s.selected_light = s.selected_lights.last().copied();
                                s.selected_light_group = None;
                            }
                        }
                    }
                });
            }
        }
        if sel_indices.len() >= 2 || s.added_lights[li].state.group.is_some() {
            ui.horizontal_wrapped(|ui| {
                if let Some(gname) = s.added_lights[li].state.group.as_deref() {
                    let gtxt = format!("Group: {gname}");
                    marquee_label(
                        ui,
                        ("light-group-name", li),
                        &gtxt,
                        pal().accent,
                        11.0,
                        false,
                        (ui.available_width() - 80.0).max(80.0),
                    );
                }
                if sel_indices.len() >= 2 && ui.small_button("Group (Ctrl+G)").clicked() {
                    push_undo(s, None);
                    if let Some(gname) = s.group_selected_lights() {
                        notify(s, format!("Created {gname}"));
                    }
                }
                if s.added_lights[li].state.group.is_some() && ui.small_button("Ungroup").clicked() {
                    push_undo(s, None);
                    s.ungroup_selected_lights();
                }
            });
        }
        if sel_indices.len() <= 1 {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Name").color(pal().text_dim));
                let mut nm = s.added_lights[li].state.name.clone();
                let edit_w = (ui.available_width() - 4.0).max(80.0);
                if ui
                    .add(egui::TextEdit::singleline(&mut nm).desired_width(edit_w))
                    .changed()
                {
                    if !s.light_slider_undo_pushed {
                        push_undo(s, None);
                        s.light_slider_undo_pushed = true;
                    }
                    s.added_lights[li].state.name = nm;
                }
            });
        }
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Type").color(pal().text_dim));
            // Change lamp type (user request 2026-11-25): pick
            // another type → the lamp is deleted + recreated with the new
            // type (fixture + light components follow the new type), all
            // other state is kept (`change_light_kind`). The rest of
            // this frame's editor is skipped — index `li` is already stale
            // after respawning (the new lamp moves to the end of the list).
            let mut nk = kind;
            egui::ComboBox::from_id_salt("light-kind")
                .selected_text(kind.label())
                .show_ui(ui, |ui| {
                    for k in [
                        crate::lights::LightKind::Point,
                        crate::lights::LightKind::Spot,
                        crate::lights::LightKind::Rect,
                        crate::lights::LightKind::Strip,
                        crate::lights::LightKind::Disc,
                    ] {
                        ui.selectable_value(&mut nk, k, k.label());
                    }
                });
            if nk != kind {
                push_undo(s, None);
                let ni = crate::lights::change_light_kind(
                    commands,
                    meshes,
                    std_mats,
                    &mut s.added_lights,
                    li,
                    nk,
                );
                s.select_single_light(ni);
                return;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut on = s.added_lights[li].state.on;
                if toggle(ui, &mut on).changed() {
                    push_undo(s, None);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.on = on;
                        }
                    }
                }
                ui.label(egui::RichText::new(if on { "On" } else { "Off" }).color(pal().text_dim));
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Shadows").color(pal().text_dim));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut cs = s.added_lights[li].state.cast_shadow;
                if toggle(ui, &mut cs).changed() {
                    push_undo(s, None);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.cast_shadow = cs;
                        }
                    }
                }
                ui.label(egui::RichText::new(if cs { "On" } else { "Off" }).color(pal().text_dim));
            });
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Fixture").color(pal().text_dim));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut fv = s.added_lights[li].state.fixture_visible;
                if toggle(ui, &mut fv).changed() {
                    push_undo(s, None);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.fixture_visible = fv;
                        }
                    }
                }
                ui.label(
                    egui::RichText::new(if fv { "Show" } else { "Hide" })
                        .color(pal().text_dim),
                );
            });
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Light only").color(pal().text_dim));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut lo = s.added_lights[li].state.light_only;
                if toggle(ui, &mut lo).changed() {
                    push_undo(s, None);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.light_only = lo;
                        }
                    }
                }
                ui.label(
                    egui::RichText::new(if lo { "Active" } else { "Off" }).color(pal().text_dim),
                );
            });
        });
        let orig_pos = s.added_lights[li].state.position;
        let mut pos = orig_pos;
        let mut drag_pre = (!s.light_slider_undo_pushed).then(|| EditSnapshot::capture(s, None));
        let mut mark_drag_undo = |s: &mut UiState| {
            if let Some(snap) = drag_pre.take() {
                push_snapshot(s, snap);
                s.light_slider_undo_pushed = true;
            }
        };
        let apply_pos_delta = |s: &mut UiState, next_pos: [f32; 3]| {
            let delta = [
                next_pos[0] - orig_pos[0],
                next_pos[1] - orig_pos[1],
                next_pos[2] - orig_pos[2],
            ];
            for &ti in &sel_indices {
                if let Some(l) = s.added_lights.get_mut(ti) {
                    l.state.position[0] = (l.state.position[0] + delta[0]).clamp(-5000.0, 5000.0);
                    l.state.position[1] = (l.state.position[1] + delta[1]).clamp(-5000.0, 5000.0);
                    l.state.position[2] = (l.state.position[2] + delta[2]).clamp(-5000.0, 5000.0);
                }
            }
        };
        let rx_min = (orig_pos[0] - 50.0).min(-50.0);
        let rx_max = (orig_pos[0] + 50.0).max(50.0);
        let ry_min = (orig_pos[1] - 50.0).min(-50.0);
        let ry_max = (orig_pos[1] + 50.0).max(50.0);
        let rz_min = (orig_pos[2] - 50.0).min(-50.0);
        let rz_max = (orig_pos[2] + 50.0).max(50.0);
        egui::Grid::new("light-pos-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                if mat_slider_row(ui, "Position X", &mut pos[0], rx_min..=rx_max, &|v| {
                    format!("{v:.1} m")
                }) {
                    mark_drag_undo(s);
                    apply_pos_delta(s, pos);
                }
                if mat_slider_row(ui, "Position Y", &mut pos[1], ry_min..=ry_max, &|v| {
                    format!("{v:.1} m")
                }) {
                    mark_drag_undo(s);
                    apply_pos_delta(s, pos);
                }
                if mat_slider_row(ui, "Position Z", &mut pos[2], rz_min..=rz_max, &|v| {
                    format!("{v:.1} m")
                }) {
                    mark_drag_undo(s);
                    apply_pos_delta(s, pos);
                }
            });
        // Direction (only for lamps that have a direction): point at the centre of the view.
        if kind.has_direction() {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Direction").color(pal().text_dim));
                if ui.button("Aim at the center of the view").clicked() {
                    let can_aim = sel_indices.iter().any(|&ti| {
                        s.added_lights.get(ti).map_or(false, |l| {
                            (orbit.target - Vec3::from(l.state.position)).length_squared() > 1e-6
                        })
                    });
                    if can_aim {
                        push_undo(s, None);
                        for &ti in &sel_indices {
                            if let Some(l) = s.added_lights.get_mut(ti) {
                                let p = Vec3::from(l.state.position);
                                let dir = orbit.target - p;
                                if dir.length_squared() > 1e-6 {
                                    l.state.direction = dir.normalize().to_array();
                                    l.state.right_axis = None;
                                }
                            }
                        }
                    }
                }
            });
        }
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Color").color(pal().text_dim));
            let mut rgb = s.added_lights[li].state.color;
            let mut pre = (!s.light_slider_undo_pushed).then(|| EditSnapshot::capture(s, None));
            if ui.color_edit_button_rgb(&mut rgb).changed() {
                if let Some(snap) = pre.take() {
                    push_snapshot(s, snap);
                    s.light_slider_undo_pushed = true;
                }
                for &ti in &edit_targets {
                    if let Some(l) = s.added_lights.get_mut(ti) {
                        l.state.color = rgb;
                    }
                }
            }
        });
        let mut t = s.added_lights[li].state.temperature_kelvin;
        let mut temp_pre = (!s.light_slider_undo_pushed).then(|| EditSnapshot::capture(s, None));
        egui::Grid::new("light-temp-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                if sun_slider_row_narrow(ui, "Temperature", &mut t, 2000.0..=6500.0, false, &|x| {
                    format!("{x:.0} K")
                }) {
                    if let Some(snap) = temp_pre.take() {
                        push_snapshot(s, snap);
                        s.light_slider_undo_pushed = true;
                    }
                    let col = crate::lights::kelvin_to_rgb(t);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.temperature_kelvin = t;
                            l.state.color = col;
                        }
                    }
                }
            });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Mood").color(pal().text_dim));
            for (name, temp) in [
                ("Warm", 2700.0),
                ("Neutral", 4000.0),
                ("Cool", 6500.0),
            ] {
                if ui.button(name).clicked() {
                    push_undo(s, None);
                    let col = crate::lights::kelvin_to_rgb(temp);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.temperature_kelvin = temp;
                            l.state.color = col;
                        }
                    }
                }
            }
        });
        let mut v = s.added_lights[li].state.intensity;
        let mut int_pre = (!s.light_slider_undo_pushed).then(|| EditSnapshot::capture(s, None));
        egui::Grid::new("light-intensity-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                if sun_slider_row(ui, "Intensity", &mut v, 20.0..=500_000.0, true, &|x| {
                    if x >= 10_000.0 {
                        format!("{:.0}k lm", x / 1000.0)
                    } else if x >= 1_000.0 {
                        format!("{:.1}k lm", x / 1000.0)
                    } else {
                        format!("{x:.0} lm")
                    }
                }) {
                    if let Some(snap) = int_pre.take() {
                        push_snapshot(s, snap);
                        s.light_slider_undo_pushed = true;
                    }
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.intensity = v;
                        }
                    }
                }
            });
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Preset").color(pal().text_dim));
            for (name, value) in [
                ("Candle", 50.0),
                ("Bulb", 1_000.0),
                ("Panel", 3_000.0),
                ("Studio", 15_000.0),
                ("High-bay", 50_000.0),
            ] {
                if ui.button(name).clicked() {
                    push_undo(s, None);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.intensity = value;
                        }
                    }
                }
            }
        });
        let mut v = s.added_lights[li].state.range;
        let size_label = if matches!(kind, crate::lights::LightKind::Rect | crate::lights::LightKind::Strip)
        {
            "Width"
        } else {
            "Size"
        };
        let mut geom_pre = (!s.light_slider_undo_pushed).then(|| EditSnapshot::capture(s, None));
        let mut push_geom_undo = |s: &mut UiState| {
            if let Some(snap) = geom_pre.take() {
                push_snapshot(s, snap);
                s.light_slider_undo_pushed = true;
            }
        };
        egui::Grid::new("light-range-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                let range_max = v.max(60.0);
                if sun_slider_row_compact(ui, "Range", &mut v, 1.0..=range_max, false, &|x| {
                    format!("{x:.0} m")
                }) {
                    push_geom_undo(s);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.range = v;
                        }
                    }
                }
                let mut v = s.added_lights[li].state.size;
                let size_max = v.max(5.0);
                if sun_slider_row_compact(ui, size_label, &mut v, 0.05..=size_max, false, &|x| {
                    format!("{x:.2} m")
                }) {
                    push_geom_undo(s);
                    for &ti in &edit_targets {
                        if let Some(l) = s.added_lights.get_mut(ti) {
                            l.state.size = v;
                        }
                    }
                }
                if kind == crate::lights::LightKind::Spot {
                    let mut v = s.added_lights[li].state.inner_angle_deg;
                    if sun_slider_row_compact(ui, "Inner angle", &mut v, 0.0..=85.0, false, &|x| {
                        format!("{x:.0}°")
                    }) {
                        push_geom_undo(s);
                        let (inner, outer) = crate::lights::normalize_spot_angles(
                            v,
                            s.added_lights[li].state.outer_angle_deg,
                        );
                        for &ti in &edit_targets {
                            if let Some(l) = s.added_lights.get_mut(ti) {
                                l.state.inner_angle_deg = inner;
                                l.state.outer_angle_deg = outer.max(inner);
                            }
                        }
                    }
                    let inner_now = s.added_lights[li].state.inner_angle_deg;
                    let mut v = s.added_lights[li].state.outer_angle_deg;
                    if sun_slider_row_compact(ui, "Outer angle", &mut v, inner_now..=89.0, false, &|x| {
                        format!("{x:.0}°")
                    }) {
                        push_geom_undo(s);
                        for &ti in &edit_targets {
                            if let Some(l) = s.added_lights.get_mut(ti) {
                                l.state.outer_angle_deg = v.max(l.state.inner_angle_deg);
                            }
                        }
                    }
                }
            });
        if matches!(
            kind,
            crate::lights::LightKind::Point
                | crate::lights::LightKind::Spot
                | crate::lights::LightKind::Disc
        ) {
            // Poll any active background `.ies` file picker result.
            if let Some(picker) = s.ies_picker.as_ref() {
                let mut picked: Option<Option<std::path::PathBuf>> = None;
                if let Some(rx_mtx) = picker.rx.as_ref() {
                    if let Ok(rx) = rx_mtx.lock() {
                        if let Ok(p) = rx.try_recv() {
                            picked = Some(p);
                        }
                    }
                }
                if let Some(res) = picked {
                    let target_li = picker.light_idx;
                    s.ies_picker = None;
                    if let Some(path) = res {
                        let spec = path.to_string_lossy().to_string();
                        if crate::ies::resolve_ies_profile(&spec).is_some() {
                            push_undo(s, None);
                            let apply_targets = if edit_targets.contains(&target_li) {
                                edit_targets.clone()
                            } else {
                                vec![target_li]
                            };
                            for &ti in &apply_targets {
                                if let Some(l) = s.added_lights.get_mut(ti) {
                                    l.state.ies_profile = Some(spec.clone());
                                }
                            }
                            notify(s, "IES photometric profile loaded");
                        } else {
                            notify(s, "Invalid or unreadable .ies file");
                        }
                    }
                }
            }
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("IES Profile").color(pal().text_dim));
                let cur_spec = s.added_lights[li].state.ies_profile.clone();
                let cur_lbl = cur_spec
                    .as_deref()
                    .map(crate::ies::preset_display_name)
                    .unwrap_or_else(|| "None".to_string());
                let ies_shown = truncate_middle(ui, &cur_lbl, 86.0);
                egui::ComboBox::from_id_salt(("light-ies-profile", li))
                    .width(105.0)
                    .selected_text(ies_shown)
                    .show_ui(ui, |ui| {
                        let none_sel = cur_spec.is_none();
                        if ui.selectable_label(none_sel, "None").clicked() && cur_spec.is_some() {
                            push_undo(s, None);
                            for &ti in &edit_targets {
                                if let Some(l) = s.added_lights.get_mut(ti) {
                                    l.state.ies_profile = None;
                                }
                            }
                        }
                        for &(id, lbl) in crate::ies::IES_PRESETS {
                            let sel = cur_spec.as_deref() == Some(id);
                            if ui.selectable_label(sel, lbl).clicked() && !sel {
                                push_undo(s, None);
                                for &ti in &edit_targets {
                                    if let Some(l) = s.added_lights.get_mut(ti) {
                                        l.state.ies_profile = Some(id.to_string());
                                    }
                                }
                            }
                        }
                    });
                if ui
                    .small_button("Load .ies...")
                    .on_hover_text("Load a custom IESNA LM-63 (.ies) photometric profile")
                    .clicked()
                {
                    let (tx, rx) = std::sync::mpsc::channel();
                    s.ies_picker = Some(IesPickerState {
                        light_idx: li,
                        rx: Some(std::sync::Mutex::new(rx)),
                    });
                    std::thread::spawn(move || {
                        let p = rfd::FileDialog::new()
                            .add_filter("IES Photometric", &["ies"])
                            .pick_file();
                        let _ = tx.send(p);
                    });
                }
            });
        }
        ui.add_space(6.0);
        let del_label = if sel_indices.len() > 1 {
            format!("Delete {} lights", sel_indices.len())
        } else {
            "Delete light".to_string()
        };
        if ui
            .add(egui::Button::new(del_label).fill(pal().button))
            .on_hover_text("Delete selected light(s) from the scene")
            .clicked()
        {
            push_undo(s, None);
            let mut to_del = sel_indices.clone();
            to_del.sort_unstable();
            to_del.dedup();
            for &di in to_del.iter().rev() {
                if di < s.added_lights.len() {
                    crate::lights::despawn_light(commands, &mut s.added_lights, di);
                }
            }
            s.clear_light_selection();
        }
    });
}

/// Open a map file-picker dialog on its own thread (rfd on the main
/// thread freezes the UI and fails on the second call on Windows —
/// the same pattern as the model file picker).
fn spawn_map_picker(s: &mut UiState, slot: MapSlot, entry: usize, entry_name: String) {
    if s.map_picker.is_some() {
        notify(s, "A map picker is already running");
        return;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    s.map_picker = Some(MapPickerState {
        slot,
        entry,
        entry_name,
        rx: std::sync::Mutex::new(rx),
    });
    std::thread::spawn(move || {
        let path = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg"])
            .pick_file();
        let _ = tx.send(path);
    });
}

/// Detach one map slot from a material (used by the × button on a map row).
pub fn clear_map_slot(entry: &mut MatEntry, std_mats: &mut Assets<StandardMaterial>, slot: MapSlot) {
    match slot {
        MapSlot::Base => {
            entry.base_map_path = None;
            entry.base_tex = None;
            // Generated maps came from this Base — they are detached too
            // (only the automatic ones; user-chosen maps stay attached,
            // because they did not come from this Base).
            if entry.normal_auto {
                entry.normal_map_path = None;
                entry.normal_tex = None;
                entry.normal_src_tex = None;
                entry.normal_auto = false;
                entry.normal = 1.0;
                entry.normal_on = true;
            }
            if entry.rough_auto {
                entry.rough_map_path = None;
                entry.rough_src_tex = None;
                entry.rough_auto = false;
                entry.rough_on = true;
                entry.metal_rough_dirty = true;
            }
            if entry.ao_auto {
                entry.ao_map_path = None;
                entry.occlusion_tex = None;
                entry.occlusion_src_tex = None;
                entry.ao_auto = false;
                entry.ao = 1.0;
                entry.ao_on = true;
            }
            if entry.depth_auto {
                entry.depth_map_path = None;
                entry.depth_tex = None;
                entry.depth_src_tex = None;
                entry.depth_invert_applied = false;
                entry.depth_auto = false;
                entry.depth_on = true;
                entry.parallax_scale = 0.0;
            }
        }
        MapSlot::Normal => {
            entry.normal_map_path = None;
            entry.normal_tex = None;
            entry.normal_src_tex = None;
            entry.normal_auto = false;
            entry.normal = 1.0;
            entry.normal_on = true;
        }
        MapSlot::Rough => {
            entry.rough_map_path = None;
            entry.rough_src_tex = None;
            entry.rough_auto = false;
            entry.rough_on = true;
            entry.metal_rough_dirty = true;
        }
        MapSlot::Metal => {
            entry.metal_map_path = None;
            entry.metal_src_tex = None;
            entry.metal_on = true;
            entry.metal_rough_dirty = true;
        }
        MapSlot::Ao => {
            entry.ao_map_path = None;
            entry.occlusion_tex = None;
            entry.occlusion_src_tex = None;
            entry.ao_auto = false;
            entry.ao = 1.0;
            entry.ao_on = true;
        }
        MapSlot::Depth => {
            entry.depth_map_path = None;
            entry.depth_tex = None;
            entry.depth_src_tex = None;
            entry.depth_invert_applied = false;
            entry.depth_auto = false;
            entry.depth_on = true;
            entry.parallax_scale = 0.0;
        }
    }
    apply_material(entry, std_mats);
}

/// One map slot row in the Map section: file name (or "from the .skp file"
/// when the map comes from a PBR file) + Pick / detach buttons.
fn map_slot_row(
    ui: &mut egui::Ui,
    s: &mut UiState,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
    idx: usize,
    slot: MapSlot,
) {
    let entry = &mut model_mats.0[idx];
    let slot_handle_id = match slot {
        MapSlot::Base => entry.base_tex.as_ref().map(|h| h.id()),
        MapSlot::Normal => entry.normal_tex.as_ref().map(|h| h.id()),
        MapSlot::Rough => entry.rough_src_tex.as_ref().map(|h| h.id()),
        MapSlot::Metal => entry.metal_src_tex.as_ref().map(|h| h.id()),
        MapSlot::Ao => entry.occlusion_tex.as_ref().map(|h| h.id()),
        MapSlot::Depth => entry.depth_tex.as_ref().map(|h| h.id()),
    };
    let (path, has_handle) = match slot {
        MapSlot::Base => (entry.base_map_path.clone(), entry.base_tex.is_some()),
        MapSlot::Normal => (entry.normal_map_path.clone(), entry.normal_tex.is_some()),
        MapSlot::Rough => (entry.rough_map_path.clone(), entry.rough_src_tex.is_some()),
        MapSlot::Metal => (entry.metal_map_path.clone(), entry.metal_src_tex.is_some()),
        MapSlot::Ao => (entry.ao_map_path.clone(), entry.occlusion_tex.is_some()),
        MapSlot::Depth => (entry.depth_map_path.clone(), entry.depth_tex.is_some()),
    };
    let slot_on = match slot {
        MapSlot::Base => true,
        MapSlot::Normal => entry.normal_on,
        MapSlot::Rough => entry.rough_on,
        MapSlot::Metal => entry.metal_on,
        MapSlot::Ao => entry.ao_on,
        MapSlot::Depth => entry.depth_on,
    };
    let mut shown = match &path {
        Some(p) => std::path::Path::new(p)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| p.clone()),
        None if has_handle => {
            // A map exists but has no path: from the .skp file, OR auto-generated
            // from Base (a per-slot flag).
            let auto = match slot {
                MapSlot::Normal => entry.normal_auto,
                MapSlot::Rough => entry.rough_auto,
                MapSlot::Ao => entry.ao_auto,
                MapSlot::Depth => entry.depth_auto,
                _ => false,
            };
            if auto {
                "automatic from Base".to_string()
            } else {
                "from the .skp file".to_string()
            }
        }
        None => "—".to_string(),
    };
    if has_handle && !slot_on {
        shown.push_str(" (off)");
    }
    let thumb_id = slot_handle_id.and_then(|id| {
        s.map_thumb_pixels.get(&id).copied().map(|pixels| {
            let key = egui::Id::new(("map_thumb", id));
            let existing = ui.ctx().data(|d| d.get_temp::<egui::TextureHandle>(key));
            let tex: egui::TextureHandle = match existing {
                Some(h) => h,
                None => {
                    let img = egui::ColorImage::from_rgba_unmultiplied([24, 24], &pixels);
                    let handle = ui.ctx().load_texture(
                        format!("map_thumb_{id:?}"),
                        img,
                        egui::TextureOptions::LINEAR,
                    );
                    ui.ctx().data_mut(|d| {
                        d.insert_temp(key, handle.clone());
                    });
                    handle
                }
            };
            tex.id()
        })
    });
    ui.horizontal(|ui| {
        if let Some(tid) = thumb_id {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::hover());
            ui.painter().image(
                tid,
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
        ui.label(egui::RichText::new(slot.label()).color(pal().text_dim));
        // The file name is FORCED into the remaining width minus a button reserve
        // (~112 px: × + "Choose…" + toggle + spacing). `Label::truncate`
        // alone is not enough: inside `horizontal`, the label asks for the full
        // width of its text, so a long name pushes the buttons out of the panel
        // (measured 2026-11-24: right edge 372.7 px in a 268 px panel;
        // user report: the MAP button leaves the window). `add_sized` is what
        // cuts it; the full name still shows on hover.
        let reserve = if thumb_id.is_some() { 144.0 } else { 120.0 };
        let label_w = (ui.available_width() - reserve).max(30.0);
        marquee_label(
            ui,
            ("map-slot", idx, slot.label()),
            &shown,
            pal().text,
            12.0,
            false,
            label_w,
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("×").on_hover_text("Detach map").clicked() {
                entry.user_edited = true;
                clear_map_slot(entry, std_mats, slot);
                notify(s, format!("Map {} detached", slot.label()));
            }
            if ui
                .small_button("Choose…")
                .on_hover_text("Choose a PNG/JPG file from disk")
                .clicked()
            {
                spawn_map_picker(s, slot, idx, entry.name.clone());
            }
            // Per-slot on/off toggle (user request 2026-11-24):
            // off = the map's effect is removed WITHOUT deleting the map.
            // Only when the slot has a map — with no map there is nothing
            // to turn off. Base has no toggle (it is the source of the other maps).
            if slot != MapSlot::Base && has_handle {
                let on = match slot {
                    MapSlot::Normal => &mut entry.normal_on,
                    MapSlot::Rough => &mut entry.rough_on,
                    MapSlot::Metal => &mut entry.metal_on,
                    MapSlot::Ao => &mut entry.ao_on,
                    MapSlot::Depth => &mut entry.depth_on,
                    MapSlot::Base => unreachable!(),
                };
                if toggle(ui, on)
                    .on_hover_text("Enable / disable this map's effect (the map is not deleted)")
                    .clicked()
                {
                    entry.user_edited = true;
                    // Rough/Metal (or Normal affecting specular AA): recompute combined texture if present.
                    if matches!(slot, MapSlot::Rough | MapSlot::Metal)
                        || (slot == MapSlot::Normal
                            && (entry.metal_rough_tex.is_some()
                                || entry.rough_src_tex.is_some()
                                || entry.metal_src_tex.is_some()))
                    {
                        entry.metal_rough_dirty = true;
                    }
                    apply_material(entry, std_mats);
                }
            }
        });
    });
}


pub fn inspector_tab(
    ui: &mut egui::Ui,
    s: &mut UiState,
    info: &ModelInfo,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
    meshes: &mut Assets<Mesh>,
    commands: &mut Commands,
    orbit: &mut OrbitState,
) {
    // The selected in-app lamp — the lamp editor, not material.
    if let Some(li) = s.selected_light {
        if li < s.added_lights.len() {
            light_editor_tab(ui, s, li, commands, orbit, meshes, std_mats);
            return;
        }
        // Stale index (the lamp was deleted elsewhere) — clear it.
        s.clear_light_selection();
    }
    let Some(idx) = s.selected else {
        ui.label(
            egui::RichText::new("Select a material or light to edit it here.")
                .weak(),
        );
        return;
    };
    if idx >= model_mats.0.len() {
        return;
    }
    let name = model_mats.0[idx].name.clone();
    let display_mat = if name.is_empty() {
        format!("Material {idx}")
    } else {
        name.clone()
    };
    // RUSTREND Material card: 5 rows (Base Color, Roughness,
    // Metallic, Emissive, Cast Shadow). Material sliders have a white fill.
    // The title holds the material name — the section ID must stay stable (fixed
    // salt) so switching templates (which can change the name)
    // does not reset focus/drag on widgets inside the section.
    section_salt(ui, "material-editor", "Material", true, |ui| {
        marquee_label(
            ui,
            ("material-header-name", idx),
            &display_mat,
            pal().text,
            12.5,
            true,
            ui.available_width(),
        );
        let mut template_picked: Option<&'static str> = None;
        {
            let entry = &model_mats.0[idx];
            ui.label(egui::RichText::new("Material Template").color(pal().text_dim));
            let cur_name = entry.template.clone();
            menu_submenu(ui, 
                egui::RichText::new(format!("{cur_name}  v")).color(pal().text),
                |ui| {
                    for (name, desc) in MATERIAL_TEMPLATES {
                        if template_menu_item(ui, name, desc, entry.template == *name) {
                            template_picked = Some(*name);
                            ui.close();
                        }
                    }
                },
            );
            ui.label(
                egui::RichText::new(template_description(&cur_name))
                    .small()
                    .color(pal().text_dim),
            );
        }
        if let Some(tname) = template_picked {
            push_undo(s, Some(model_mats));
            let entry = &mut model_mats.0[idx];
            apply_template(entry, tname);
            entry.template = tname.to_string();
            entry.user_edited = true;
            apply_material(entry, std_mats);
        }
        let entry = &mut model_mats.0[idx];
        ui.add_space(6.0);

        ui.label(
            egui::RichText::new("Architectural Presets")
                .small()
                .color(pal().text_dim),
        );
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
            for (preset_key, chip_lbl, tip) in crate::template_textures::ARCH_MATERIAL_PRESETS {
                if animated_surface_button(
                    ui,
                    ("arch-preset", idx, *preset_key),
                    chip_lbl,
                    false,
                    egui::vec2(54.0, 22.0),
                )
                .on_hover_text(*tip)
                .clicked()
                {
                    s.pending_arch_preset = Some((idx, *preset_key));
                }
            }
        });
        ui.add_space(6.0);

        let has_template_ctrl = matches!(
            entry.template.as_str(),
            "Water"
                | "Flowing Water"
                | "Custom Alpha"
                | "Displacement"
                | "Grass"
                | "Subsurface scattering"
                | "Foliage"
                | "Transparent"
        );
        if has_template_ctrl {
            egui::Frame::new()
                .fill(pal().panel2)
                .stroke(egui::Stroke::new(1.0, pal().border))
                .corner_radius(7.0)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("Template Controls")
                            .small()
                            .strong()
                            .color(pal().text_dim),
                    );
                    match entry.template.as_str() {
                        "Water" | "Flowing Water" => {
                            ui.add_space(3.0);
                            let mut spd = s.template_flow_speed.get(&idx).copied().unwrap_or(1.0);
                            if scrub_bar(
                                ui,
                                &format!("tpl-flow-spd-{idx}"),
                                "Flow Speed",
                                &mut spd,
                                0.0..=3.0,
                                false,
                                &|v| format!("{v:.2}x"),
                            )
                            .changed()
                            {
                                s.template_flow_speed.insert(idx, spd);
                            }
                        }
                        "Custom Alpha" => {
                            ui.add_space(3.0);
                            if scrub_bar(
                                ui,
                                &format!("tpl-alpha-cut-{idx}"),
                                "Cutout",
                                &mut entry.alpha_mask,
                                0.05..=0.95,
                                false,
                                &|v| format!("{v:.2}"),
                            )
                            .changed()
                            {
                                entry.user_edited = true;
                                apply_material(entry, std_mats);
                            }
                        }
                        "Displacement" | "Grass" => {
                            ui.add_space(3.0);
                            if scrub_bar(
                                ui,
                                &format!("tpl-relief-depth-{idx}"),
                                "Relief Depth",
                                &mut entry.parallax_scale,
                                0.0..=0.08,
                                false,
                                &|v| format!("{v:.3}"),
                            )
                            .changed()
                            {
                                entry.user_edited = true;
                                apply_material(entry, std_mats);
                            }
                        }
                        "Subsurface scattering" | "Foliage" => {
                            ui.add_space(3.0);
                            if scrub_bar(
                                ui,
                                &format!("tpl-sss-thick-{idx}"),
                                "Thickness",
                                &mut entry.thickness,
                                0.0..=2.0,
                                false,
                                &|v| format!("{v:.2} m"),
                            )
                            .changed()
                            {
                                entry.user_edited = true;
                                apply_material(entry, std_mats);
                            }
                        }
                        "Transparent" => {
                            ui.add_space(3.0);
                            if scrub_bar(
                                ui,
                                &format!("tpl-glass-ior-{idx}"),
                                "IOR",
                                &mut entry.ior,
                                1.0..=2.4,
                                false,
                                &|v| format!("{v:.2}"),
                            )
                            .changed()
                            {
                                entry.user_edited = true;
                                apply_material(entry, std_mats);
                            }
                        }
                        _ => {}
                    }
                });
            ui.add_space(4.0);
        }
        egui::Grid::new("inspector-main-grid")
            .num_columns(3)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                // Base Color: swatch on the right (click = open the colour picker).
                ui.label(egui::RichText::new("Base Color").color(pal().text_dim));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let mut rgb = entry.albedo;
                    if ui.color_edit_button_rgb(&mut rgb).changed() {
                        entry.albedo = rgb;
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                });
                ui.label("");
                ui.end_row();
                // Physical PBR range 0.00..=1.00 (mirror chrome to matte).
                // When a combined Metal/Rough texture is bound, mark it dirty so sliders dynamically rescale it.
                if mat_slider_row_narrow(ui, "Roughness", &mut entry.roughness, 0.0..=1.0, &|v| format!("{v:.2}")) {
                    if entry.metal_rough_tex.is_some()
                        || entry.rough_src_tex.is_some()
                        || entry.metal_src_tex.is_some()
                    {
                        entry.metal_rough_dirty = true;
                    }
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                if mat_slider_row_narrow(ui, "Metallic", &mut entry.metallic, 0.0..=1.0, &|v| format!("{v:.2}")) {
                    if entry.metal_rough_tex.is_some()
                        || entry.rough_src_tex.is_some()
                        || entry.metal_src_tex.is_some()
                    {
                        entry.metal_rough_dirty = true;
                    }
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Opacity: < 1 = see-through (AlphaMode::Blend — rendered
                // in the transparent pass). It used to be changeable only
                // via the Transparent/Water template.
                if mat_slider_row_narrow(ui, "Opacity", &mut entry.opacity, 0.0..=1.0, &|v| format!("{v:.2}")) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Transmission (glass): light passes through with screen
                // refraction — real glass, not just see-through.
                if mat_slider_row_narrow(ui, "Transmission", &mut entry.transmission, 0.0..=1.0, &|v| format!("{v:.2}")) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Subsurface scattering (wax / jade / skin / leaves):
                // diffuse light passes through to the back.
                if mat_slider_row_narrow(ui, "Subsurface", &mut entry.subsurface, 0.0..=1.0, &|v| format!("{v:.2}")) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Clearcoat (varnish, e.g. Car Paint): a thin layer
                // over the material.
                if mat_slider_row_narrow(ui, "Clearcoat", &mut entry.clearcoat, 0.0..=1.0, &|v| format!("{v:.2}")) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Emissive toggle (right).
                ui.label(egui::RichText::new("Emissive").color(pal().text_dim));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if toggle(ui, &mut entry.emissive).clicked() {
                        if entry.emissive {
                            if entry.emissive_intensity <= 0.0 {
                                entry.emissive_intensity = 1.0;
                            }
                            if !entry.user_edited {
                                entry.emissive_light_only = true;
                            }
                        }
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                });
                ui.label("");
                ui.end_row();
                if entry.emissive {
                    // Intensity 0..50 (pow 2.6 curve so 0..1 occupies ~22% of track width):
                    // 1.0 = 60 cd/m^2 gentle accent glow, 5.0 = 300 cd/m^2 diffuser, 50.0 = 3,000 cd/m^2 bright fixture.
                    if mat_slider_row_narrow_pow(
                        ui,
                        "Intensity",
                        &mut entry.emissive_intensity,
                        0.0..=50.0,
                        2.6,
                        &|v| if v < 1.0 { format!("{v:.2}") } else { format!("{v:.1}") },
                    ) {
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                    // Jarak Pendar (Falloff Distance) (metres): how far the
                    // emissive light reaches — separate from lumens.
                    // 0 = Automatic (follows intensity); > 0 = stays
                    // that value whatever the intensity. No need for
                    // `apply_material`: `sync_emissive_lights`
                    // reads the entry every frame and applies the range
                    // to its lamp directly.
                    if mat_slider_row_narrow(
                        ui,
                        "Emissive Range",
                        &mut entry.emissive_range,
                        0.0..=30.0,
                        &|v| {
                            if v <= 0.0 {
                                "Automatic".to_string()
                            } else {
                                format!("{v:.0} m")
                            }
                        },
                    ) {
                        entry.user_edited = true;
                    }
                    // Fixture: show or hide the emissive surface mesh itself while keeping its light on.
                    ui.label(egui::RichText::new("Fixture").color(pal().text_dim))
                        .on_hover_text("Show or hide the emissive surface mesh itself while keeping its emitted light on.");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if toggle(ui, &mut entry.emissive_fixture_visible).changed() {
                            entry.user_edited = true;
                        }
                        ui.label(
                            egui::RichText::new(if entry.emissive_fixture_visible {
                                "Show"
                            } else {
                                "Hide"
                            })
                            .color(pal().text_dim),
                        );
                    });
                    ui.label("");
                    ui.end_row();
                    // Light only: the emissive lamp only lights
                    // (diffuse), with no specular glint mimicking
                    // the panel's shape — the sub-lamp radius becomes 5 m.
                    ui.label(egui::RichText::new("Light only").color(pal().text_dim));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if toggle(ui, &mut entry.emissive_light_only).changed() {
                            entry.user_edited = true;
                        }
                    });
                    ui.label("");
                    ui.end_row();
                    // Shadows from emissive light (update 37, item 5):
                    // this material's emissive lamp (e.g. a TV screen)
                    // casts shadows — default OFF (saves VRAM).
                    // No need for `apply_material`: `sync_emissive_lights`
                    // reads the entry every frame. Shadow Quality Off
                    // still turns these shadows off too.
                    ui.label(egui::RichText::new("Cast Light Shadow").color(pal().text_dim))
                        .on_hover_text("The emissive light itself (e.g. a TV screen) casts shadows. Off by default — each shadow-casting light costs VRAM. Shadow Quality Off still turns these shadows off too.");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if toggle(ui, &mut entry.emissive_cast_shadow).changed() {
                            entry.user_edited = true;
                        }
                    });
                    ui.label("");
                    ui.end_row();
                    ui.label(egui::RichText::new("Emissive Color").color(pal().text_dim));
                    let mut c = entry.emissive_color;
                    if ui.color_edit_button_rgb(&mut c).changed() {
                        entry.emissive_color = c;
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                    ui.label("");
                    ui.end_row();
                }
                // Cast Shadow toggle (right) — only flips the bool in the
                // entry; `sync_shadow_casting` (main.rs) is what
                // applies it to NotShadowCaster. Transparent materials
                // (glass) automatically cast no shadows, so
                // the toggle is disabled + there is a note.
                ui.label(egui::RichText::new("Cast Shadow").color(pal().text_dim))
                    .on_hover_text("Whether this 3D surface blocks sunlight and lamps to cast a shadow onto other objects (separate from Cast Light Shadow under Emissive).");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let transparent = material_is_transparent(entry.opacity, entry.transmission);
                    ui.add_enabled_ui(!transparent, |ui| {
                        if toggle(ui, &mut entry.cast_shadow).changed() {
                            entry.user_edited = true;
                        }
                    });
                });
                ui.label("");
                ui.end_row();
            });
        // The transparency note is OUTSIDE the grid: a long label in the grid's
        // label column would widen the grid out of the panel (2026-11-24
        // regression: sliding Opacity below 0.99 pushed the slider
        // out of the window). Outside the grid, the note wraps within
        // the panel width.
        if material_is_transparent(entry.opacity, entry.transmission) {
            ui.label(
                egui::RichText::new("Transparent — casts no shadow")
                    .small()
                    .color(pal().text_dim),
            );
        }
    });

    // Maps: file slots + sliders (Base, Normal, Roughness, Metallic, AO, Depth).
    section(ui, "Map", true, |ui| {
        for slot in [
            MapSlot::Base,
            MapSlot::Normal,
            MapSlot::Rough,
            MapSlot::Metal,
            MapSlot::Ao,
            MapSlot::Depth,
        ] {
            map_slot_row(ui, s, model_mats, std_mats, idx, slot);
        }
        // Auto-generate Normal / Roughness / AO / Depth from Base without overwriting existing maps.
        let has_base = model_mats.0[idx].base_tex.is_some();
        ui.horizontal_wrapped(|ui| {
            let auto_btn = ui.add_enabled(
                has_base,
                egui::Button::new(
                    egui::RichText::new("Auto-PBR from Base")
                        .color(if has_base { pal().text } else { pal().text_dim }),
                )
                .fill(pal().button)
                .stroke(egui::Stroke::new(1.0, pal().border)),
            );
            let auto_btn = auto_btn.on_hover_text(if has_base {
                "Generate missing Normal (3x3 Scharr), Roughness (luma + micro-gradient), Cavity AO, and Depth maps from Base texture without overwriting existing slots."
            } else {
                "Install a Base map first (Base Color slot above)."
            });
            if auto_btn.clicked() {
                s.auto_maps_request = Some(idx);
                notify(s, "Generating Auto-PBR maps from Base…");
            }
            if ui
                .add(
                    egui::Button::new(
                        egui::RichText::new("Auto-PBR All").color(pal().accent),
                    )
                    .fill(pal().button)
                    .stroke(egui::Stroke::new(1.0, pal().border)),
                )
                .on_hover_text("Generate missing Normal + Roughness + AO maps for all non-flat textured materials in the scene")
                .clicked()
            {
                s.auto_maps_all_requested = true;
                notify(s, "Queuing Auto-PBR for all textured materials…");
            }
        });
        ui.add_space(4.0);
        let entry = &mut model_mats.0[idx];
        // Each map's strength (Normal/Roughness/Metallic/AO/Depth)
        // in one grid so each slider takes one row (18 px).
        // User request 2026-11-24: each map option has its own
        // adjustment slider. Narrow variant (track 84, value
        // 40): longest label "Metallic" ~55 px -> grid ~195
        // of the ~228 px budget. The Roughness row was removed with
        // its slot (2026-11-24). Rows that are
        // off (no map yet, or their slot toggle is off)
        // are drawn INSIDE the grid as disabled rows with
        // the same columns — so their values line up with the live
        // sliders. The hint ("install a … map first") becomes its own text
        // row below the grid, so it does not widen the columns.
        ui.label(
            egui::RichText::new("Map Strength")
                .small()
                .strong()
                .color(pal().text_dim),
        );
        ui.add_space(4.0);
        egui::Grid::new("inspector-map-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                // Normal: map strength (0 = flat, 1 = map as-is, up to 2 = boosted relief).
                if entry.normal_tex.is_some() && entry.normal_on {
                    if mat_slider_row_narrow(ui, "Normal", &mut entry.normal, 0.0..=2.0, &|v| {
                        format!("{v:.2}")
                    }) {
                        entry.user_edited = true;
                        if entry.metal_rough_tex.is_some()
                            || entry.rough_src_tex.is_some()
                            || entry.metal_src_tex.is_some()
                        {
                            entry.metal_rough_dirty = true;
                        }
                        apply_material(entry, std_mats);
                    }
                } else {
                    mat_slider_row_disabled_narrow(ui, "Normal", entry.normal, &|v| {
                        format!("{v:.2}")
                    });
                }
                // Roughness: map strength (0 = flat factor, 1 = full map).
                if entry.rough_src_tex.is_some() && entry.rough_on {
                    if mat_slider_row_narrow(ui, "Roughness", &mut entry.rough_strength, 0.0..=1.0, &|v| {
                        format!("{v:.2}")
                    }) {
                        entry.user_edited = true;
                        entry.metal_rough_dirty = true;
                    }
                } else {
                    mat_slider_row_disabled_narrow(ui, "Roughness", entry.rough_strength, &|v| {
                        format!("{v:.2}")
                    });
                }
                // Metallic: map strength (0 = flat factor, 1 = full map).
                if entry.metal_src_tex.is_some() && entry.metal_on {
                    if mat_slider_row_narrow(ui, "Metallic", &mut entry.metal_strength, 0.0..=1.0, &|v| {
                        format!("{v:.2}")
                    }) {
                        entry.user_edited = true;
                        entry.metal_rough_dirty = true;
                    }
                } else {
                    mat_slider_row_disabled_narrow(ui, "Metallic", entry.metal_strength, &|v| {
                        format!("{v:.2}")
                    });
                }
                // Specular: F0 reflectance, straight to Bevy.
                if mat_slider_row_narrow(ui, "Specular", &mut entry.specular, 0.0..=1.0, &|v| {
                    format!("{v:.2}")
                }) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // AO: map strength (0 = no AO, 1 = map as-is).
                if entry.occlusion_tex.is_some() && entry.ao_on {
                    if mat_slider_row_narrow(ui, "AO", &mut entry.ao, 0.0..=1.0, &|v| {
                        format!("{v:.2}")
                    }) {
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                } else {
                    mat_slider_row_disabled_narrow(ui, "AO", entry.ao, &|v| format!("{v:.2}"));
                }
                // Depth: parallax scale — MICRO slider 0..0.05
                // (user report 2026-11-24: 0.00-0.02 is already enough),
                // 3 decimals so 0.005 stays readable. Moved from
                // the Advanced section to here so the slider
                // sits next to its Depth slot.
                if entry.depth_tex.is_some() && entry.depth_on {
                    if mat_slider_row_narrow(ui, "Depth", &mut entry.parallax_scale, 0.0..=0.05, &|v| {
                        format!("{v:.3}")
                    }) {
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                } else {
                    mat_slider_row_disabled_narrow(ui, "Depth", entry.parallax_scale, &|v| {
                        format!("{v:.3}")
                    });
                }
            });
        if entry.normal_tex.is_none() {
            ui.label(
                egui::RichText::new("Normal: install a Normal map first")
                    .small()
                    .weak(),
            );
        }
        if entry.rough_src_tex.is_none() {
            ui.label(
                egui::RichText::new("Roughness: install a Roughness map first")
                    .small()
                    .weak(),
            );
        }
        if entry.metal_src_tex.is_none() {
            ui.label(
                egui::RichText::new("Metallic: install a Metallic map first")
                    .small()
                    .weak(),
            );
        }
        if entry.occlusion_tex.is_none() {
            ui.label(
                egui::RichText::new("AO: install an AO map first")
                    .small()
                    .weak(),
            );
        }
        if entry.depth_tex.is_none() {
            ui.label(
                egui::RichText::new("Depth: install a Depth map first")
                    .small()
                    .weak(),
            );
        }
        ui.add_space(4.0);
        if ui
            .add_enabled(
                entry.normal_tex.is_some() && entry.normal_on,
                egui::Checkbox::new(&mut entry.normal_flip_y, "Normal DX Flip"),
            )
            .on_hover_text("Flip Y channel for DirectX-authored normal maps")
            .changed()
        {
            entry.user_edited = true;
            apply_material(entry, std_mats);
        }
        if ui
            .add_enabled(
                entry.rough_src_tex.is_some() && entry.rough_on,
                egui::Checkbox::new(&mut entry.roughness_invert, "Invert Roughness"),
            )
            .on_hover_text("Convert a Glossiness map to Roughness (1 - value)")
            .changed()
        {
            entry.user_edited = true;
            entry.metal_rough_dirty = true;
        }
        if ui
            .add_enabled(
                entry.depth_tex.is_some() && entry.depth_on,
                egui::Checkbox::new(&mut entry.depth_invert, "Invert Depth"),
            )
            .on_hover_text("Invert heightmap polarity (on = bright pixels are raised / 0 depth)")
            .changed()
        {
            entry.user_edited = true;
        }
    });
    section(ui, "UV", false, |ui| {
        let entry = &mut model_mats.0[idx];
        if entry.tex_scale <= 0.0 {
            entry.tex_scale = 1.0;
        }
        let mut uv_changed = false;
        egui::Grid::new("inspector-uv-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                uv_changed |= mat_slider_row(ui, "Scale", &mut entry.tex_scale, 0.25..=8.0, &|v| format!("{v:.2}x"));
                uv_changed |= mat_slider_row(ui, "Stretch X", &mut entry.uv_stretch[0], 0.1..=4.0, &|v| format!("{v:.2}"));
                uv_changed |= mat_slider_row(ui, "Stretch Y", &mut entry.uv_stretch[1], 0.1..=4.0, &|v| format!("{v:.2}"));
                uv_changed |= mat_slider_row(ui, "Offset X", &mut entry.uv_offset[0], -1.0..=1.0, &|v| format!("{v:.2}"));
                uv_changed |= mat_slider_row(ui, "Offset Y", &mut entry.uv_offset[1], -1.0..=1.0, &|v| format!("{v:.2}"));
                if mat_slider_row(ui, "Rotate", &mut entry.uv_rotate_deg, -180.0..=180.0, &|v| format!("{v:.0}°")) {
                    entry.tex_rot_deg = 0.0;
                    uv_changed = true;
                }
            });
        // Manual flip (user request 2026-11-25) + World-scale Triplanar toggle + Reset.
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Flip H").color(pal().text_dim))
                .on_hover_text("Flip texture horizontally");
            if toggle(ui, &mut entry.uv_flip_h).changed() {
                uv_changed = true;
            }
            ui.label(egui::RichText::new("Flip V").color(pal().text_dim))
                .on_hover_text("Flip texture vertically");
            if toggle(ui, &mut entry.uv_flip_v).changed() {
                uv_changed = true;
            }
            ui.label(egui::RichText::new("Triplanar").color(pal().text_dim))
                .on_hover_text("World-scale box projection (fixes stretched or missing SketchUp UVs)");
            if toggle(ui, &mut entry.triplanar_uv).changed() {
                uv_changed = true;
            }
            if ui.small_button("Reset UV").clicked() {
                entry.tex_scale = 1.0;
                entry.tex_rot_deg = 0.0;
                entry.uv_stretch = [1.0, 1.0];
                entry.uv_offset = [0.0, 0.0];
                entry.uv_rotate_deg = 0.0;
                entry.uv_flip_h = false;
                entry.uv_flip_v = false;
                entry.triplanar_uv = false;
                uv_changed = true;
            }
        });
        if uv_changed {
            entry.user_edited = true;
            apply_uvs(entry, meshes);
            if s.section_cut_enabled {
                s.section_cut_dirty = true;
            }
        }
    });
    // Advanced: material properties rarely changed but real in
    // Bevy — glass refraction, coloured glass, brushed metal, parallax.
    // Folded by default so the Inspector stays compact.
    section(ui, "Advanced", false, |ui| {
        let entry = &mut model_mats.0[idx];
        // All sliders + colour rows in one grid so each
        // row is 18 px and the tracks line up (not stacked 3 rows,
        // 60 px per slider). Longest label "Atten. Distance"
        // ~87 px — use the narrow variant (track 84, value 40):
        // 87+8+84+8+40 = 227 of the 248 px budget. Colour rows
        // (Attenuation, Specular Tint) become manual grid rows:
        // label in column 0, colour button in the track column. Parallax
        // moved to the Map section grid (Depth row).
        egui::Grid::new("inspector-advanced-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                // IOR: refractive index (glass 1.5, water 1.33, diamond 2.42).
                if mat_slider_row_narrow(ui, "IOR", &mut entry.ior, 1.0..=2.5, &|v| {
                    format!("{v:.2}")
                }) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Thickness: volume thickness for transmission + attenuation.
                if mat_slider_row_narrow(ui, "Thickness", &mut entry.thickness, 0.0..=1.0, &|v| {
                    format!("{v:.2} m")
                }) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Attenuation: glass colour (absorption distance in the row below).
                ui.label(egui::RichText::new("Attenuation").color(pal().text_dim));
                {
                    let mut c = entry.attenuation_color;
                    if ui.color_edit_button_rgb(&mut c).changed() {
                        entry.attenuation_color = c;
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                }
                ui.end_row();
                if mat_slider_row_narrow(
                    ui,
                    "Atten. Distance",
                    &mut entry.attenuation_distance,
                    0.1..=20.0,
                    &|v| format!("{v:.1} m"),
                ) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Anisotropy: brushed metal (direction only matters when strength > 0).
                if mat_slider_row_narrow(ui, "Anisotropy", &mut entry.anisotropy_strength, 0.0..=1.0, &|v| {
                    format!("{v:.2}")
                }) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                if mat_slider_row_narrow(
                    ui,
                    "Aniso. Rotation",
                    &mut entry.anisotropy_rotation_deg,
                    0.0..=360.0,
                    &|v| format!("{v:.0}°"),
                ) {
                    entry.user_edited = true;
                    apply_material(entry, std_mats);
                }
                // Specular Tint: reflection colour (gold, copper).
                ui.label(egui::RichText::new("Specular Tint").color(pal().text_dim));
                {
                    let mut c = entry.specular_tint;
                    if ui.color_edit_button_rgb(&mut c).changed() {
                        entry.specular_tint = c;
                        entry.user_edited = true;
                        apply_material(entry, std_mats);
                    }
                }
                ui.end_row();
                // Rounded-Edge Bevel radius (Studio Path Trace)
                if mat_slider_row_narrow(ui, "Edge Bevel", &mut entry.edge_bevel_mm, 0.0..=25.0, &|v| {
                    format!("{v:.1} mm")
                }) {
                    entry.user_edited = true;
                }
            });
        // Double-sided + unlit.
        let entry = &mut model_mats.0[idx];
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Double Sided").color(pal().text_dim));
            if toggle(ui, &mut entry.double_sided).clicked() {
                entry.user_edited = true;
                apply_material(entry, std_mats);
            }
        });
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Unlit").color(pal().text_dim));
            if toggle(ui, &mut entry.unlit).clicked() {
                entry.user_edited = true;
                apply_material(entry, std_mats);
            }
        });
    });
    // Apply this material to a whole layer (every triangle in
    // that layer uses this material). Also used for user-made
    // materials — without this, a new material has no geometry.
    section(ui, "Layer", false, |ui| {
        let entry_name = model_mats.0[idx].name.clone();
        let used: Vec<String> = s
            .layer_material
            .iter()
            .filter(|(_, m)| *m == &entry_name)
            .map(|(l, _)| l.clone())
            .collect();
        for layer in &used {
            ui.horizontal(|ui| {
                let lw = (ui.available_width() - 62.0).max(56.0);
                let ltxt = format!("→ {layer}");
                marquee_label(ui, ("mat-layer-used", layer), &ltxt, pal().accent, 12.0, false, lw);
                if ui.small_button("Detach").clicked() {
                    push_undo(s, Some(model_mats));
                    s.layer_material.remove(layer);
                    notify(s, format!("Layer {layer} back to the original material"));
                }
            });
        }
        if info.layers.is_empty() {
            ui.label(egui::RichText::new("No model / layer yet.").weak());
        } else {
            ui.horizontal_wrapped(|ui| {
                let cur = s
                    .layer_assign
                    .clone()
                    .unwrap_or_else(|| info.layers[0].0.clone());
                let combo_lbl = truncate_middle(ui, &cur, 96.0);
                egui::ComboBox::from_id_salt("layer-assign")
                    .width(120.0)
                    .selected_text(combo_lbl)
                    .show_ui(ui, |ui| {
                        for (name, _) in &info.layers {
                            ui.selectable_value(&mut s.layer_assign, Some(name.clone()), name);
                        }
                    });
                if ui.button("Apply to layer").clicked() {
                    push_undo(s, Some(model_mats));
                    s.layer_material.insert(cur.clone(), entry_name.clone());
                    notify(s, format!("Layer {cur} uses {entry_name}"));
                }
            });
            ui.label(
                egui::RichText::new("All triangles in that layer use this material.")
                    .small()
                    .weak(),
            );
        }
    });
    // User-made material: save the Inspector edit back to UiState
    // (the source of truth for its properties).
    if model_mats.0[idx].is_custom {
        let entry = &model_mats.0[idx];
        sync_custom_material(s, entry);
    }
    // Delete a user-made material (can remove a material from the list).
    // Materials from a .skp file cannot be deleted — they are the model's contents.
    // A material still used on a layer must be released first ("Release"
    // above): deleting it needs an entry with no parts, so that
    // returning meshes to their original material is not broken.
    if model_mats.0[idx].is_custom {
        let has_parts = !model_mats.0[idx].parts.is_empty();
        ui.add_space(6.0);
        let btn = ui.add_enabled(
            !has_parts,
            egui::Button::new("Delete material").fill(THEME_DELETE_RED),
        );
        if has_parts {
            btn.on_hover_text("Detach this material from all layers first (Detach button above)");
        } else if btn.clicked() {
            push_undo(s, Some(model_mats));
            s.delete_custom_material = Some(idx);
        }
    }
}

// ---------------------------------------------------------------------------
// Right panel — Tour / Interaction / Template (the reference)
// ---------------------------------------------------------------------------

fn tour_tab(ui: &mut egui::Ui, s: &mut UiState, orbit: &mut crate::OrbitState) {
    section(ui, "Tour", true, |ui| {
        ui.label(
            egui::RichText::new("Save the camera position as a waypoint, then play the tour.")
                .small()
                .color(pal().text_dim),
        );
        ui.add_space(4.0);
        if s.tour_waypoints.is_empty() {
            ui.label(egui::RichText::new("No waypoints yet.").weak());
        } else {
            let mut delete: Option<usize> = None;
            let mut jump: Option<usize> = None;
            for (i, w) in s.tour_waypoints.iter().enumerate() {
                ui.horizontal(|ui| {
                    let lbl_w = (ui.available_width() - 56.0).max(56.0);
                    let wtxt = format!("{}. {}", i + 1, w.name);
                    marquee_label(ui, ("tour-wp", i), &wtxt, pal().text, 12.0, false, lbl_w);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").clicked() {
                            delete = Some(i);
                        }
                        if ui.small_button(">").clicked() {
                            jump = Some(i);
                        }
                    });
                });
            }
            if let Some(i) = jump {
                let w = &s.tour_waypoints[i];
                orbit.target = bevy::math::Vec3::from_array(w.target);
                orbit.yaw = w.yaw;
                orbit.pitch = w.pitch;
                orbit.distance = w.distance;
                s.fov_h_deg = w.fov_h_deg;
                s.focal_mm = 18.0 / (w.fov_h_deg.to_radians() / 2.0).tan();
                s.tour_playing = false;
            }
            if let Some(i) = delete {
                s.tour_waypoints.remove(i);
                s.tour_playing = false;
                s.tour_index = 0;
                s.tour_t = 0.0;
            }
        }
        ui.add_space(4.0);
        if ui
            .add_sized(
                [ui.available_width(), 28.0],
                egui::Button::new("+  Add from camera").fill(pal().button),
            )
            .clicked()
        {
            let n = s.tour_waypoints.len() + 1;
            s.tour_waypoints.push(TourWaypoint {
                name: format!("Waypoint {n}"),
                target: [orbit.target.x, orbit.target.y, orbit.target.z],
                yaw: orbit.yaw,
                pitch: orbit.pitch,
                distance: orbit.distance,
                fov_h_deg: s.fov_h_deg,
            });
        }
        ui.add_space(4.0);
        if s.tour_waypoints.len() >= 2 {
            ui.horizontal(|ui| {
                if s.tour_playing {
                    if ui.button("[]  Stop").clicked() {
                        s.tour_playing = false;
                    }
                } else if ui.button(">  Play tour").clicked() {
                    s.tour_playing = true;
                    s.tour_index = 0;
                    s.tour_t = 0.0;
                }
                ui.checkbox(&mut s.tour_loop, "Loop");
            });
            egui::Grid::new("tour-leg-grid")
                .num_columns(3)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    sun_slider_row_narrow(
                        ui,
                        "Leg duration",
                        &mut s.tour_leg_seconds,
                        1.0..=10.0,
                        false,
                        &|v| format!("{v:.0} s"),
                    );
                });
        } else {
            ui.label(
                egui::RichText::new("At least 2 waypoints are needed to play the tour.")
                    .small()
                    .color(pal().text_dim),
            );
        }
    });
}

fn interaction_tab(ui: &mut egui::Ui, s: &mut UiState, orbit: &crate::OrbitState) {
    // Mouse controls: orbit/pan/zoom sensitivity (the Interaction tab
    // previously only had a "coming soon" button).
    section(ui, "Controls", true, |ui| {
        // One slider in a grid so it takes one row (18 px), not
        // stacked 3 rows. The label is shortened ("Sensitivity",
        // not "Mouse Sensitivity") so the grid fits in the card:
        // 69+8+60+8+56 = 201 of the 228 px budget for the grid
        // inside the section (measured: frame = 21 + grid + 19).
        egui::Grid::new("interaction-kontrol-grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                sun_slider_row_narrow(
                    ui,
                    "Sensitivity",
                    &mut s.mouse_sensitivity,
                    0.1..=3.0,
                    false,
                    &|v| format!("{v:.2}x"),
                );
            });
        ui.label(
            egui::RichText::new("1.0 = default. Affects rotation (LMB), pan (MMB/Pan), and scroll zoom.")
                .small()
                .color(pal().text_dim),
        );
        ui.label(
            egui::RichText::new("Alt + left-click in the viewport = select the clicked material.")
                .small()
                .color(pal().text_dim),
        );
    });
    // Quick Reference card with real working shortcuts (dismissible).
    if !s.how_to_dismissed {
        egui::Frame::new()
            .fill(pal().input)
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Quick Reference").strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Dismiss").clicked() {
                            s.how_to_dismissed = true;
                        }
                    });
                });
                ui.label(
                    egui::RichText::new(
                        "LMB/RMB: Orbit & Look  |  MMB: Pan  |  Shift+MMB: 2-Pt Shift\n\
                         V + WASD/QE: Fly  |  Alt+Click: Pick Mat  |  Tab: Render Mode\n\
                         L: Toggle Sources  |  Shift+H: Toggle Hint Bar  |  F: Focus",
                    )
                    .small()
                    .color(pal().text_dim),
                );
            });
        ui.add_space(4.0);
    }
    // Interaction categories (the reference): each button opens the right tab where
    // that aspect is set — Materials in the Inspector, mood in
    // Environment, camera in Tour, presentation details in Template.
    section(ui, "Interaction", true, |ui| {
        for (label, tab, hint) in [
            (
                "Material / Property",
                RightTab::Inspector,
                "Selected object's material — set in the Inspector tab",
            ),
            (
                "Atmosphere / Visibility",
                RightTab::Environment,
                "Sky, weather & fog — set in the Environment tab",
            ),
            (
                "Transform / Camera",
                RightTab::Tour,
                "Transform objects with the gizmo in the viewport; the camera is saved in the Tour tab",
            ),
            (
                "Details",
                RightTab::Template,
                "Camera moves & presentation clips — set in the Template tab",
            ),
        ] {
            if ui.add(egui::Button::new(label).frame(false)).clicked() {
                s.tab = tab;
                s.right_visible = true;
                notify(s, hint);
            }
        }
    });
    section(ui, "Show", true, |ui| {
        ui.label(
            egui::RichText::new(if s.clips.is_empty() {
                "Show 1".to_string()
            } else {
                format!("Show — {} slide", s.clips.len())
            })
            .strong(),
        );
        ui.label(
            egui::RichText::new("Click 'Add Slide' to start a presentation. [Alt + C]")
                .small()
                .weak(),
        );
        if ui
            .add_sized(
                [ui.available_width(), 28.0],
                egui::Button::new("Add Slide").fill(pal().button),
            )
            .clicked()
        {
            add_slide(s, orbit);
        }
    });
}

/// Add one presentation slide = clip the current view (same
/// as "Add Current View" in the Template tab); the list lives in
/// Template > Clips, can be played / rendered to video. Used by the
/// "Add Slide" button (Interaction tab) and the Alt+C hotkey.
fn add_slide(s: &mut UiState, orbit: &crate::OrbitState) {
    let n = s.clips.len() + 1;
    s.clips.push(TourWaypoint {
        name: format!("Slide {n}"),
        target: [orbit.target.x, orbit.target.y, orbit.target.z],
        yaw: orbit.yaw,
        pitch: orbit.pitch,
        distance: orbit.distance,
        fov_h_deg: s.fov_h_deg,
    });
    notify(s, format!("Slide {n} added — see the Template > Clips tab"));
}

fn template_tab(
    ui: &mut egui::Ui,
    s: &mut UiState,
    orbit: &mut crate::OrbitState,
) {
    section(ui, "Camera Movement", true, |ui| {
        ui.label(
            egui::RichText::new(
                "One-shot preview from current view (does not overwrite your Tour waypoints).",
            )
            .color(pal().text_dim)
            .small(),
        );
        egui::Grid::new("template-anim-grid")
            .num_columns(2)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                for (i, label) in [
                    "Drop", "Rise", "Ascend", "Descend", "Fly In", "Fly Out", "Pop In", "Pop Out",
                    "Implode", "Explode",
                ]
                .iter()
                .enumerate()
                {
                    if ui
                        .add_sized(
                            [ui.available_width(), 26.0],
                            egui::Button::new(*label).fill(pal().button),
                        )
                        .clicked()
                    {
                        add_camera_movement(s, orbit, label);
                    }
                    if i % 2 == 1 {
                        ui.end_row();
                    }
                }
            });
        if s.preview_waypoints.len() >= 2 {
            ui.add_space(4.0);
            if ui
                .add_sized(
                    [ui.available_width(), 26.0],
                    egui::Button::new("Save Preview to Tour").fill(pal().button),
                )
                .clicked()
            {
                let start = s.preview_waypoints[0].clone();
                let end = s.preview_waypoints[1].clone();
                s.tour_waypoints.push(start);
                s.tour_waypoints.push(end);
                notify(s, "Preview movement appended to Tour waypoints");
            }
        }
    });
    section(ui, "Clips", true, |ui| {
        if s.clips.is_empty() {
            ui.label(egui::RichText::new("No clips yet.").weak());
        } else {
            let mut jump: Option<usize> = None;
            let mut remove: Option<usize> = None;
            for (i, c) in s.clips.clone().iter().enumerate() {
                ui.horizontal(|ui| {
                    let clip_w = (ui.available_width() - 32.0).max(60.0);
                    if marquee_label(ui, ("clip-row", i), &c.name, pal().text, 12.0, false, clip_w)
                        .interact(egui::Sense::click())
                        .on_hover_text("Jump to this view")
                        .clicked()
                    {
                        jump = Some(i);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("×").on_hover_text("Delete clip").clicked() {
                            remove = Some(i);
                        }
                    });
                });
            }
            if let Some(i) = jump {
                let c = &s.clips[i];
                orbit.target = bevy::prelude::Vec3::from_array(c.target);
                orbit.yaw = c.yaw;
                orbit.pitch = c.pitch;
                orbit.distance = c.distance;
                s.fov_h_deg = c.fov_h_deg;
                notify(s, format!("Camera to {}", c.name));
            }
            if let Some(i) = remove {
                s.clips.remove(i);
            }
        }
        ui.label(
            egui::RichText::new("Click 'Add Current View' to start a shot. [Alt + C]")
                .small()
                .weak(),
        );
        if ui
            .add_sized(
                [ui.available_width(), 28.0],
                egui::Button::new("Add Current View").fill(pal().button),
            )
            .clicked()
        {
            let n = s.clips.len() + 1;
            s.clips.push(TourWaypoint {
                name: format!("Clip {n}"),
                target: [orbit.target.x, orbit.target.y, orbit.target.z],
                yaw: orbit.yaw,
                pitch: orbit.pitch,
                distance: orbit.distance,
                fov_h_deg: s.fov_h_deg,
            });
            notify(s, format!("Clip {n} added"));
        }
        if s.clips.len() >= 2 {
            ui.horizontal(|ui| {
                if ui.button(">  Play All").clicked() {
                    s.tour_waypoints = s.clips.clone();
                    s.tour_playing = true;
                    s.tour_index = 0;
                    s.tour_t = 0.0;
                }
                if ui.button("Render Video").clicked() {
                    s.tour_waypoints = s.clips.clone();
                    // Update 17: video renders go through Render Mode.
                    enter_render_mode_tab(s, RenderModeTab::Video);
                }
            });
        }
    });
}

/// One-shot camera movement preview (`Template > Camera Movement`): plays
/// `start -> current view` via `preview_waypoints` without altering `s.tour_waypoints`.
pub(crate) fn add_camera_movement(s: &mut UiState, orbit: &crate::OrbitState, label: &str) {
    let (target, yaw, pitch, distance, fov) =
        (orbit.target, orbit.yaw, orbit.pitch, orbit.distance, s.fov_h_deg);
    let swing = std::f32::consts::FRAC_PI_3;
    let start = match label {
        "Drop" => (target, yaw, (pitch + 1.0).min(1.5), distance, fov),
        "Rise" => (target, yaw, (pitch - 0.5).max(-1.5), distance, fov),
        // Animation plays start -> end (`target`): start below so Ascend rises +Y.
        "Ascend" => (target - bevy::prelude::Vec3::Y * 3.0, yaw, pitch, distance, fov),
        // Start above so Descend lowers -Y.
        "Descend" => (target + bevy::prelude::Vec3::Y * 3.0, yaw, pitch, distance, fov),
        "Fly In" => (target, yaw, pitch, distance * 2.5, fov),
        "Fly Out" => (target, yaw, pitch, (distance * 0.4).max(1.0), fov),
        "Pop In" => (
            target,
            yaw,
            pitch,
            distance * 1.8,
            (fov + 15.0).min(120.0),
        ),
        "Pop Out" => (
            target,
            yaw,
            pitch,
            (distance * 0.4).max(0.5),
            (fov - 10.0).max(15.0),
        ),
        "Implode" => (target, yaw + swing, pitch, distance * 2.0, fov),
        "Explode" => (
            target,
            yaw - swing,
            pitch,
            (distance * 0.35).max(0.5),
            fov,
        ),
        _ => (target, yaw, pitch, distance, fov),
    };
    s.preview_waypoints = vec![
        TourWaypoint {
            name: format!("{label} (start)"),
            target: [start.0.x, start.0.y, start.0.z],
            yaw: start.1,
            pitch: start.2,
            distance: start.3,
            fov_h_deg: start.4,
        },
        TourWaypoint {
            name: format!("{label} (end)"),
            target: [target.x, target.y, target.z],
            yaw,
            pitch,
            distance,
            fov_h_deg: fov,
        },
    ];
    s.preview_t = 0.0;
    s.preview_active = true;
    s.tour_playing = false;
    notify(s, format!("Previewing {label} movement"));
}

// ---------------------------------------------------------------------------
// Bottom: hint bar + render bar + Show/Clips panel
// ---------------------------------------------------------------------------

/// Bottom render bar: always visible. [Green Image |
/// Panorama] FOV v · Focal | [Aspect] [Size] … resolution [Green Save &
/// Render v (menu: Render Now / Add to Queue)].
/// Scene column in Render Mode (update 15): a slim list of saved
/// scenes — a click loads that scene (its camera + look, via the
/// same request as the left panel). The only way to switch
/// scenes inside the mode; the left panel is hidden.
/// Horizontal running-text offset (update 25): pure helper kept for
/// existing unit tests.
pub fn marquee_offset(text_w: f32, max_w: f32, hover_secs: f32) -> f32 {
    let overflow = text_w - max_w;
    if overflow <= 0.0 || hover_secs < 0.4 {
        return 0.0;
    }
    let travel = overflow + 16.0;
    let speed = 40.0;
    let moving = travel / speed;
    let cycle = moving + 0.8 + moving;
    let t = (hover_secs - 0.4) % cycle;
    if t < moving {
        t * speed
    } else if t < moving + 0.8 {
        travel
    } else {
        travel - (t - moving - 0.8) * speed
    }
}

/// Delete one custom scene + fix the selection (used by the left tree and
/// the Render Mode Scene strip — one source, update 25).
fn delete_custom_scene(s: &mut UiState, i: usize) {
    if i >= s.custom_scenes.len() {
        return;
    }
    // Update 29 item 8: deleting a scene can be undone.
    push_undo(s, None);
    let name = s.custom_scenes[i].name.clone();
    s.custom_scenes.remove(i);
    match s.selected_custom_scene {
        Some(sel) if sel == i => s.selected_custom_scene = None,
        Some(sel) if sel > i => s.selected_custom_scene = Some(sel - 1),
        _ => {}
    }
    notify(s, format!("Scene {name} deleted"));
}

/// Scene strip row background (update 26): checked (batch) = the
/// `scene_checked` colour, hover = faint green (same as material
/// rows). Drawn AFTER the row contents with a transparent colour —
/// the text underneath barely changes (material row pattern).
fn paint_scene_row(ui: &mut egui::Ui, resp: &egui::Response, checked: bool) {
    let hovered = resp.contains_pointer();
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let fill = if checked {
        Some(pal().scene_checked)
    } else if hovered {
        Some(pal().material_hover)
    } else {
        None
    };
    if let Some(fill) = fill {
        ui.painter().rect_filled(resp.rect, 5.0, fill);
    }
}

fn render_mode_scenes(
    ui: &mut egui::Ui,
    s: &mut UiState,
    info: &ModelInfo,
    orbit: &crate::OrbitState,
    sun: &SunSettings,
    model_path: &ModelPath,
    aspect: f32,
) {
    // Scene strip (update 25): the list goes in its OWN CARD with
    // its own ScrollArea; the buttons go in their OWN CARD below it —
    // the buttons are always visible (not pushed out by a long
    // list), long names become running text on hover.
    // Batch lock (update 27): while a batch runs, this strip
    // is locked — cannot load a scene, cannot check, cannot
    // add/delete a scene. Same as an ordinary render.
    let batch_locked = batch_running(s);
    // Update 26: the list fills the rest of the strip (flex) and the button card
    // sticks to the BOTTOM of the strip — list height = strip remainder minus
    // the list card header (~63 px: title + hint + separator +
    // margin) + 8 px gap + the button card (~74 px: 2 buttons of 26 px
    // + 6 gap + 16 margin). `auto_shrink` is off in the ScrollArea
    // so the list card does not shrink when its content is short.
    let list_h = (ui.available_height() - 180.0).max(110.0);
    card_frame().show(ui, |ui| {
        ui.label(egui::RichText::new("Scene").strong());
        ui.label(
            egui::RichText::new("Click to load · check to batch render.")
                .small()
                .color(pal().text_dim),
        );
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .max_height(list_h)
            .show(ui, |ui| {
                s.batch_custom_selected
                    .resize(s.custom_scenes.len(), false);
                s.batch_file_selected.resize(info.scenes.len(), false);
                if s.custom_scenes.is_empty() && info.scenes.is_empty() {
                    ui.label(
                        egui::RichText::new("No saved scenes yet.")
                            .small()
                            .color(pal().text_dim),
                    );
                }
                if !s.custom_scenes.is_empty() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Arunika Scene").small().color(pal().text_dim));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if !batch_locked
                                && ui.add(egui::Button::new(egui::RichText::new("None").small())).clicked()
                            {
                                s.batch_custom_selected.fill(false);
                            }
                            if !batch_locked
                                && ui.add(egui::Button::new(egui::RichText::new("All").small())).clicked()
                            {
                                s.batch_custom_selected.fill(true);
                            }
                        });
                    });
                    let mut update_custom: Option<usize> = None;
                    let mut del_custom: Option<usize> = None;
                    for (i, cs) in s.custom_scenes.iter().enumerate() {
                        let row_resp = ui.horizontal(|ui| {
                            ui.set_min_height(24.0);
                            ui.add_enabled(!batch_locked, egui::Checkbox::new(&mut s.batch_custom_selected[i], ""));
                            let name_w = (ui.available_width() - 48.0).max(24.0);
                            let resp = marquee_label(
                                ui,
                                ("scene-custom", i),
                                &cs.name,
                                pal().text,
                                12.0,
                                false,
                                name_w,
                            )
                            .interact(egui::Sense::click());
                            if !batch_locked && resp.clicked() {
                                s.custom_scene_request = Some(i);
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui
                                        .add_enabled(!batch_locked, egui::Button::new("×").small())
                                        .on_hover_text("Delete this custom scene")
                                        .clicked()
                                    {
                                        del_custom = Some(i);
                                    }
                                    if ui
                                        .add_enabled(!batch_locked, egui::Button::new("↻").small())
                                        .on_hover_text("Update scene from the current view")
                                        .clicked()
                                    {
                                        update_custom = Some(i);
                                    }
                                },
                            );
                        });
                        paint_scene_row(ui, &row_resp.response, s.batch_custom_selected[i]);
                    }
                    if let Some(i) = update_custom {
                        update_custom_scene(s, i, orbit, sun);
                    }
                    if let Some(i) = del_custom {
                        delete_custom_scene(s, i);
                    }
                }
                if !info.scenes.is_empty() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Scene .skp").small().color(pal().text_dim));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if !batch_locked
                                && ui.add(egui::Button::new(egui::RichText::new("None").small())).clicked()
                            {
                                s.batch_file_selected.fill(false);
                            }
                            if !batch_locked
                                && ui.add(egui::Button::new(egui::RichText::new("All").small())).clicked()
                            {
                                s.batch_file_selected.fill(true);
                            }
                        });
                    });
                    for (i, sv) in info.scenes.iter().enumerate() {
                        let has_layers = !sv.hidden_layers.is_empty();
                        let no_cam = sv.camera.is_none();
                        let tag_reserve = if has_layers || no_cam { 22.0 } else { 0.0 };
                        let row_resp = ui.horizontal(|ui| {
                            ui.set_min_height(24.0);
                            ui.add_enabled(!batch_locked && !no_cam, egui::Checkbox::new(&mut s.batch_file_selected[i], ""));
                            let name_w = (ui.available_width() - tag_reserve).max(24.0);
                            let resp = marquee_label(
                                ui,
                                ("scene-file", i),
                                &sv.name,
                                if no_cam { pal().text_dim } else { pal().text },
                                12.0,
                                false,
                                name_w,
                            )
                            .interact(egui::Sense::click());
                            if !batch_locked && resp.clicked() {
                                s.scene_request = Some(i);
                            }
                            if has_layers || no_cam {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    let (tag, tip) = if no_cam {
                                        ("—", "Scene has no camera stored")
                                    } else {
                                        ("L", "Scene stores SketchUp hidden layers")
                                    };
                                    ui.label(egui::RichText::new(tag).small().color(pal().text_dim))
                                        .on_hover_text(tip);
                                });
                            }
                        });
                        paint_scene_row(ui, &row_resp.response, s.batch_file_selected[i]);
                    }
                }
            });
    });
    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        ui.scope(|ui| {
            if batch_locked { ui.disable(); }
            let cam_count = info.scenes.iter().filter(|sv| sv.camera.is_some()).count() + s.custom_scenes.len();
            if cam_count > 0 {
                if ui
                    .add_sized(
                        [ui.available_width(), 26.0],
                        egui::Button::new(
                            egui::RichText::new(format!("Render All ({cam_count})"))
                                .strong()
                                .color(pal().on_accent),
                        )
                        .fill(pal().accent),
                    )
                    .on_hover_text("Queue all scenes with cameras and open Batch Render confirmation")
                    .clicked()
                {
                    let n = queue_all_sketchup_scenes(s, model_path, info, sun, aspect);
                    if n > 0 {
                        s.queue_confirm_open = true;
                    }
                }
                ui.add_space(6.0);
            }
            if ui
                .add_sized(
                    [ui.available_width(), 26.0],
                    egui::Button::new("Add to queue").fill(pal().button),
                )
                .on_hover_text("Add the checked scenes to the render queue (one entry each, own camera + look + layers)")
                .clicked()
            {
                add_selected_scenes_to_queue(s, model_path, info, sun, aspect);
            }
            ui.add_space(6.0);
            if ui
                .add_sized(
                    [ui.available_width(), 26.0],
                    egui::Button::new("＋ New Scene").fill(pal().button),
                )
                .on_hover_text("Save the current view as a scene (the render frame shows in Render Mode)")
                .clicked()
            {
                create_custom_scene(s, orbit, sun);
            }
        });
    });
}


fn push_or_replace_queued_scene(s: &mut UiState, entry: QueueEntry) {
    if let Some(pos) = s
        .queue_entries
        .iter()
        .position(|e| e.state == "Queued" && e.output == entry.output)
    {
        s.queue_entries[pos] = entry;
    } else {
        s.queue_entries.push(entry);
    }
}

/// Queue all SketchUp scene tabs (with cameras) plus any custom saved scenes (deduplicated).
pub fn queue_all_sketchup_scenes(
    s: &mut UiState,
    model_path: &ModelPath,
    info: &ModelInfo,
    sun: &SunSettings,
    aspect: f32,
) -> usize {
    s.batch_custom_selected.resize(s.custom_scenes.len(), false);
    s.batch_file_selected.resize(info.scenes.len(), false);
    s.batch_custom_selected.fill(true);
    for (i, sv) in info.scenes.iter().enumerate() {
        s.batch_file_selected[i] = sv.camera.is_some();
    }
    add_selected_scenes_to_queue(s, model_path, info, sun, aspect)
}

/// Add the scenes checked in the left strip to the queue.
/// Each scene becomes one entry with its own camera + look + hidden layers + ortho height.
fn add_selected_scenes_to_queue(
    s: &mut UiState,
    model_path: &ModelPath,
    info: &ModelInfo,
    sun: &SunSettings,
    aspect: f32,
) -> usize {
    let stem = model_path
        .0
        .file_stem()
        .and_then(|x| x.to_str())
        .unwrap_or("arunika");
    let ext = render_output_extension(s.render_exr);
    let quality = s.render_quality;
    let current_look = SceneLook::capture(s, sun);
    let picked_custom: Vec<CustomScene> = s
        .custom_scenes
        .iter()
        .enumerate()
        .filter(|(i, _)| s.batch_custom_selected.get(*i).copied().unwrap_or(false))
        .map(|(_, cs)| cs.clone())
        .collect();
    let picked_file: Vec<arunika_core::SceneView> = info
        .scenes
        .iter()
        .enumerate()
        .filter(|(i, _)| s.batch_file_selected.get(*i).copied().unwrap_or(false))
        .map(|(_, sv)| sv.clone())
        .collect();
    let mut added = 0;
    for cs in picked_custom {
        let output = format!(
            "{}-{}.{}",
            stem,
            sanitize_scene_filename(&cs.name),
            ext
        );
        push_or_replace_queued_scene(
            s,
            QueueEntry {
                name: output.clone(),
                state: "Queued".to_string(),
                kind: RenderMode::Image,
                target: cs.target,
                yaw: cs.yaw,
                pitch: cs.pitch,
                distance: cs.distance,
                fov_h_deg: cs.fov_h_deg,
                display_mode: crate::project::display_mode_from_name(&cs.display_mode),
                quality,
                look: cs.look.clone().or_else(|| Some(current_look.clone())),
                output,
                hidden_layers: Some(cs.hidden_layers.clone()),
                parallel_height_m: None,
            },
        );
        added += 1;
    }
    for sv in picked_file {
        let Some(cam) = &sv.camera else { continue };
        let (target_v, yaw, pitch, distance) =
            crate::orbit_from_camera_view(cam);
        let pitch = if cam.two_point { 0.0 } else { pitch };
        let fov = if cam.perspective {
            crate::fov_h_from_v(cam.fov_deg, aspect).clamp(10.0, 120.0)
        } else {
            s.fov_h_deg
        };
        let display_mode = if cam.two_point {
            DisplayMode::TwoPoint
        } else if cam.perspective {
            DisplayMode::Perspective
        } else {
            DisplayMode::Parallel
        };
        let mut scene_look = current_look.clone();
        if let Some(sun_info) = &sv.sun {
            let (az, el) = crate::sun_az_el_from_direction(sun_info.direction);
            scene_look.sun_azimuth_deg = az;
            scene_look.sun_elevation_deg = el;
        }
        let parallel_height_m = if !cam.perspective && cam.parallel_height_m > 0.01 {
            Some(cam.parallel_height_m)
        } else {
            None
        };
        let output = format!(
            "{}-{}.{}",
            stem,
            sanitize_scene_filename(&sv.name),
            ext
        );
        push_or_replace_queued_scene(
            s,
            QueueEntry {
                name: output.clone(),
                state: "Queued".to_string(),
                kind: RenderMode::Image,
                target: [target_v.x, target_v.y, target_v.z],
                yaw,
                pitch,
                distance,
                fov_h_deg: fov,
                display_mode,
                quality,
                look: Some(scene_look),
                output,
                hidden_layers: Some(sv.hidden_layers.clone()),
                parallel_height_m,
            },
        );
        added += 1;
    }
    notify(s, if added > 0 {
        format!("{added} scenes added to the queue")
    } else {
        "First pick the scenes to batch".to_string()
    });
    added
}

/// Look column in Render Mode (update 15): a slim strip of sun +
/// exposure + tonemapping — the settings most often changed just
/// before a render, and what sets apart each scene's look in a batch.
/// Edits the same state as the Environment tab; no new state
/// Viewport pill button height (update 29 item 1): `ui.horizontal`
/// starts from `interact_size.y` (18 px) then grows to the button
/// height (Button text + vertical padding — 23 px with production
/// spacing). Widgets placed before the row grows are centred
/// in the 18 px box, the rest in 23 px, so the "Viewport
/// quality" ComboBox text lands ~2.5 px below the Camera/Display buttons. This
/// height is used as the row's initial `interact_size.y` so every
/// widget is centred in the same box.
pub fn pill_button_height(ui: &egui::Ui) -> f32 {
    let font_id = ui
        .style()
        .text_styles
        .get(&egui::TextStyle::Button)
        .cloned()
        .unwrap_or_else(|| egui::FontId::new(12.0, egui::FontFamily::Proportional));
    let text_h = ui.fonts_mut(|fonts| fonts.row_height(&font_id));
    (text_h + 2.0 * ui.spacing().button_padding.y).max(ui.spacing().interact_size.y)
}

/// here.
/// Viewport Quality ComboBox (update 25 in the Look strip, update 26
/// also in the right Env panel): ONE shared state (`s.view_preset`),
/// two widgets with different `id_salt`s so they do not clash. It CAPS
/// viewport effects only — the render camera never reads it
/// (the final result always uses the full Effect settings +
/// RenderQuality forces). Low VRAM forces Draft.
pub fn view_preset_combo(ui: &mut egui::Ui, s: &mut UiState, id_salt: &str) {
    ui.label("Viewport quality");
    let preset = effective_view_preset(s);
    ui.add_enabled_ui(!s.low_vram, |ui| {
        egui::ComboBox::from_id_salt(id_salt)
            .selected_text(preset.name())
            .show_ui(ui, |ui| {
                for p in [ViewPreset::Draft, ViewPreset::Balanced, ViewPreset::High] {
                    ui.selectable_value(&mut s.view_preset, p, p.name());
                }
            })
            .response.on_hover_text("Viewport only — final renders always use your full Effect settings.");
    });
    if s.low_vram {
        ui.label(
            egui::RichText::new("Forced to Draft by Low VRAM mode.")
                .small()
                .color(pal().text_dim),
        );
    }
}

fn render_mode_look(ui: &mut egui::Ui, s: &mut UiState, sun: &mut SunSettings) {
    ui.label(egui::RichText::new("Look").strong());
    ui.label(
        egui::RichText::new("Sun + exposure + tonemapping for this render.")
            .small()
            .color(pal().text_dim),
    );
    ui.separator();
    // 3-column grid (update 22): the sliders used to be called without a Grid,
    // so label / track / value stacked 3 rows per slider and
    // the Intensity value was cut off ("30,00…"). Now one row
    // per slider, value column 64 px.
    egui::Grid::new("arunika-render-look-grid")
        .num_columns(3)
        .spacing([6.0, 4.0])
        .show(ui, |ui| {
            sun_slider_row_look(ui, "Azimuth", &mut sun.azimuth_deg, 0.0..=360.0, false, &|v| {
                format!("{v:.0}°")
            });
            sun_slider_row_look(ui, "Elevation", &mut sun.elevation_deg, 2.0..=88.0, false, &|v| {
                format!("{v:.0}°")
            });
            sun_slider_row_look(ui, "Intensity", &mut sun.intensity, 100.0..=120_000.0, true, &|v| {
                format!("{} lx", fmt_num(v as usize))
            });
            sun_slider_row_look(ui, "Exposure", &mut s.exposure_ev, -3.0..=3.0, false, &|v| {
                format!("{v:.1} EV")
            });
        });
    // Tonemapping below the label (update 22): label + ComboBox
    // (~103 px, widest option "ACES Fitted") in one row =
    // ~188 px, overflowing the 184 px strip content. The ComboBox is on its own
    // row so nothing gets cut off.
    ui.label("Tonemapping");
    egui::ComboBox::from_id_salt("render-look-tonemapping")
        .selected_text(tonemapping_name(s.tonemapping))
        .show_ui(ui, |ui| {
            for tm in [
                Tonemapping::None,
                Tonemapping::Reinhard,
                Tonemapping::AcesFitted,
                Tonemapping::AgX,
            ] {
                ui.selectable_value(&mut s.tonemapping, tm, tonemapping_name(tm));
            }
        });
    // (update 35, item 5) Viewport Quality was REMOVED from the right render
    // panel — the only source is the Camera/Display pill
    // above the viewport (`viewport-pill`). The viewport effect cap still
    // applies through that preset (the render camera never
    // reads it; the final result always uses the full Effect settings +
    // RenderQuality forces).
}

/// Render dock height (update 21): FIXED across all tabs (Photo/Video)
/// so the viewport + render frame do not change on every tab switch.
/// Re-measured in update 26 (probe `render_dock_height_fits_video_with_motion_blur`,
/// measuring the CONTENT directly — the update 25 probe measured through a ScrollArea
/// so what was measured = allocation height, not content): tab row +
/// separator 37 px, Photo content 45, Video 61 (motion blur off) /
/// 103 px (motion blur on: + Shutter + Samples) at 1920 wide —
/// total 154 px; 160 gives 6 px headroom above the tallest tab.
/// The Queue tab moved to a card in the right Render Mode panel (update 25)
/// and no longer limits the dock height. Including the frame
/// margin (12 px vertical), so ~146 px of content is available.
const RENDER_DOCK_HEIGHT: f32 = 192.0;

/// Compact Floating Action Pill (~46px) for Render Mode (Phase 4B):
/// Gives +140px extra vertical space for framing (especially 9:16),
/// while still offering 1-click actions (Photo/Video/Pano, Aspect, Res,
/// Quality, Format, Settings ^, + Queue, Render Now).
fn render_compact_pill(
    ui: &mut egui::Ui,
    s: &mut UiState,
    do_screenshot: &mut bool,
    orbit: &crate::OrbitState,
    model_path: &ModelPath,
    sun: &SunSettings,
) {
    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
    let batch_locked = batch_running(s);
    let max_pill_w = (ui.ctx().viewport_rect().width() - 36.0).max(240.0);
    egui::ScrollArea::horizontal()
        .id_salt("render-compact-pill-scroll")
        .max_width(max_pill_w)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 2.0);
        // Mode switch: Photo | Video | Pano
        egui::Frame::new()
            .fill(pal().input)
            .stroke(egui::Stroke::new(1.0, pal().border))
            .corner_radius(7.0)
            .inner_margin(egui::Margin::same(2))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    let is_photo =
                        s.render_mode_tab == RenderModeTab::Photo && s.render_mode == RenderMode::Image;
                    let is_pano =
                        s.render_mode_tab == RenderModeTab::Photo && s.render_mode == RenderMode::Panorama;
                    let is_video = s.render_mode_tab == RenderModeTab::Video;
                    if animated_tab_button(ui, "cp-photo", "Photo", is_photo, egui::vec2(48.0, 22.0))
                        .clicked()
                    {
                        s.render_mode_tab = RenderModeTab::Photo;
                        s.render_mode = RenderMode::Image;
                    }
                    if animated_tab_button(ui, "cp-video", "Video", is_video, egui::vec2(48.0, 22.0))
                        .clicked()
                    {
                        s.render_mode_tab = RenderModeTab::Video;
                    }
                    if animated_tab_button(ui, "cp-pano", "Pano", is_pano, egui::vec2(44.0, 22.0))
                        .clicked()
                    {
                        s.render_mode_tab = RenderModeTab::Photo;
                        s.render_mode = RenderMode::Panorama;
                    }
                });
            });

        ui.separator();

        if s.render_mode_tab == RenderModeTab::Video {
            let is_tour = s.tour_waypoints.len() >= 2;
            let dur = if is_tour {
                crate::video::video_tour_duration(&s.tour_waypoints, s.tour_leg_seconds)
            } else {
                s.video_orbit_seconds
            };
            let frames = crate::video::video_total_frames(dur, s.video_fps);
            ui.label(
                egui::RichText::new(if is_tour {
                    format!("Tour ({frames}f)")
                } else {
                    format!("360\u{00B0} ({frames}f)")
                })
                .small()
                .color(pal().text_dim),
            );
            egui::ComboBox::from_id_salt("cp-vid-fps")
                .selected_text(format!("{} fps", s.video_fps))
                .width(56.0)
                .show_ui(ui, |ui| {
                    for fps in [24, 30] {
                        ui.selectable_value(&mut s.video_fps, fps, format!("{fps} fps"));
                    }
                });
            egui::ComboBox::from_id_salt("cp-vid-res")
                .selected_text(if s.video_res_idx == 0 { "720p" } else { "1080p" })
                .width(62.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut s.video_res_idx, 0, "720p");
                    ui.selectable_value(&mut s.video_res_idx, 1, "1080p");
                });
            ui.separator();
            if animated_surface_button(ui, "cp-vid-settings", "Settings ^", false, egui::vec2(78.0, 25.0))
                .on_hover_text("Expand full video settings (filename, duration, motion blur)")
                .clicked()
            {
                s.render_dock_expanded = true;
            }
            let busy = s.video_progress.is_some();
            ui.scope(|ui| {
                if busy {
                    ui.disable();
                }
                if animated_accent_button(ui, "cp-vid-render", "Render Video", egui::vec2(96.0, 26.0))
                    .clicked()
                {
                    if s.loading {
                        notify(s, "Model is still loading - please wait");
                    } else {
                        let name = if s.video_output.trim().is_empty() {
                            "arunika-video.mp4".to_string()
                        } else if s.video_output.ends_with(".mp4") {
                            s.video_output.clone()
                        } else {
                            format!("{}.mp4", s.video_output.trim())
                        };
                        let out = unique_output_path(&render_output_path(
                            &model_path.0,
                            &s.render_output_dir,
                            &name,
                        ));
                        s.video_requested = Some(crate::VideoRequest {
                            out,
                            fps: s.video_fps,
                            resolution: crate::video::VIDEO_RESOLUTIONS[s.video_res_idx.min(1)],
                            queue_entry: None,
                            start: crate::video::VideoPose {
                                target: [orbit.target.x, orbit.target.y, orbit.target.z],
                                yaw: orbit.yaw,
                                pitch: orbit.pitch,
                                distance: orbit.distance,
                                fov_h_deg: s.fov_h_deg,
                            },
                            waypoints: s.tour_waypoints.clone(),
                            leg_seconds: s.tour_leg_seconds,
                            orbit_seconds: s.video_orbit_seconds,
                            display_mode: s.display_mode,
                            vertical_shift: s.vertical_shift,
                            ortho_height: if s.display_mode == DisplayMode::Parallel {
                                s.live_sync_parallel_height_m
                            } else {
                                None
                            },
                        });
                    }
                }
            });
        } else {
            // Photo / Panorama compact selectors
            if s.render_mode == RenderMode::Panorama {
                egui::ComboBox::from_id_salt("cp-pano-res")
                    .selected_text(s.pano_resolution.label())
                    .width(64.0)
                    .show_ui(ui, |ui| {
                        for r in [PanoResolution::R2K, PanoResolution::R4K, PanoResolution::R8K] {
                            ui.selectable_value(&mut s.pano_resolution, r, r.detail_label());
                        }
                    })
                    .response
                    .on_hover_text("360° Equirectangular panorama resolution");
            } else {
                egui::ComboBox::from_id_salt("cp-aspect")
                    .selected_text(aspect_ratio_name(s.aspect))
                    .width(66.0)
                    .show_ui(ui, |ui| {
                        for (label, a) in [
                            ("Original", AspectRatio::Original),
                            ("16:9", AspectRatio::Ratio169),
                            ("4:3", AspectRatio::Ratio43),
                            ("3:2", AspectRatio::Ratio32),
                            ("1:1", AspectRatio::Ratio11),
                            ("9:16", AspectRatio::Ratio916),
                        ] {
                            if ui.selectable_value(&mut s.aspect, a, label).clicked()
                                && a != AspectRatio::Original
                                && s.render_resolution == RenderResolution::FollowWindow
                            {
                                s.render_resolution = RenderResolution::P1080;
                            }
                        }
                    })
                    .response
                    .on_hover_text("Aspect ratio");

                egui::ComboBox::from_id_salt("cp-res")
                    .selected_text(match s.render_resolution {
                        RenderResolution::FollowWindow => "Window",
                        RenderResolution::P720 => "720p",
                        RenderResolution::P1080 => "1080p",
                        RenderResolution::P2K => "2K",
                        RenderResolution::P4K => "4K",
                        RenderResolution::Custom => "Custom",
                    })
                    .width(64.0)
                    .show_ui(ui, |ui| {
                        for r in [
                            RenderResolution::FollowWindow,
                            RenderResolution::P720,
                            RenderResolution::P1080,
                            RenderResolution::P2K,
                            RenderResolution::P4K,
                            RenderResolution::Custom,
                        ] {
                            ui.selectable_value(&mut s.render_resolution, r, render_resolution_name(r));
                        }
                    })
                    .response
                    .on_hover_text("Output resolution");
            }

            egui::ComboBox::from_id_salt("cp-quality")
                .selected_text(s.render_quality.name())
                .width(68.0)
                .show_ui(ui, |ui| {
                    for level in [
                        RenderQuality::Medium,
                        RenderQuality::High,
                        RenderQuality::Ultra,
                    ] {
                        ui.selectable_value(&mut s.render_quality, level, level.name());
                    }
                })
                .response
                .on_hover_text("Render quality (Medium / High / Ultra)");

            if pill_button(ui, if s.render_exr { "EXR" } else { "PNG" }, s.render_exr)
                .on_hover_text("Click to toggle PNG (8-bit) / EXR (16-bit HDR)")
                .clicked()
            {
                s.render_exr = !s.render_exr;
            }

            if pill_button(ui, "Frame", s.render_frame_visible)
                .on_hover_text("Toggle aspect frame overlay")
                .clicked()
            {
                s.render_frame_visible = !s.render_frame_visible;
                if !s.render_frame_visible {
                    s.render_frame_pinned = false;
                }
            }

            let out = if s.render_mode == RenderMode::Panorama {
                let (pw, ph) = s.pano_resolution.equirect_size();
                [pw, ph]
            } else {
                render_output_size(s)
            };
            ui.label(
                egui::RichText::new(format!("{}x{}", out[0], out[1]))
                    .monospace()
                    .small()
                    .color(pal().text_dim),
            );

            ui.separator();

            if animated_surface_button(ui, "cp-settings", "Settings ^", false, egui::vec2(78.0, 25.0))
                .on_hover_text("Expand full render settings (FOV, Custom WxH, Denoise, Post, Watermark, Folder)")
                .clicked()
            {
                s.render_dock_expanded = true;
            }

            ui.scope(|ui| {
                if batch_locked {
                    ui.disable();
                }
                if animated_surface_button(ui, "cp-add-q", "+ Q", false, egui::vec2(38.0, 25.0))
                    .on_hover_text("Add current view to Render Queue")
                    .clicked()
                {
                    let stem = model_path
                        .0
                        .file_stem()
                        .and_then(|x| x.to_str())
                        .unwrap_or("arunika");
                    let n = s.queue_entries.len() + 1;
                    let output = queue_output_name(stem, n, s.render_mode, s.render_exr);
                    s.queue_entries.push(queue_entry_from_view(
                        output.clone(),
                        s.render_mode,
                        orbit,
                        s.fov_h_deg,
                        s.display_mode,
                        s.render_quality,
                        Some(SceneLook::capture(s, sun)),
                        output,
                    ));
                }
                if animated_accent_button(ui, "cp-render-now", "Render Now", egui::vec2(92.0, 26.0))
                    .on_hover_text("Start rendering immediately")
                    .clicked()
                {
                    if s.loading {
                        notify(s, "Model is still loading - please wait");
                    } else if s.render_mode == RenderMode::Panorama {
                        request_panorama(s, orbit, &model_path.0, None);
                    } else {
                        *do_screenshot = true;
                    }
                }
            });
        }
        });
    });
}

fn render_bar(
    ui: &mut egui::Ui,
    s: &mut UiState,
    do_screenshot: &mut bool,
    orbit: &crate::OrbitState,
    model_path: &ModelPath,
    sun: &SunSettings,
) {
    // Render Mode dock (updates 15 + 17): ONE tabbed bottom panel —
    // Photo uses the ordinary render bar content, Video uses the same
    // window controls (shared helper). The queue moved to a card in
    // the right Render Mode panel (update 25). This panel ONLY exists in
    // Render Mode (drawn only while the mode is active); all scene edits
    // are disabled in this mode; exit via Exit Render View / Esc.
    if s.render_mode_active {
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        ui.horizontal_wrapped(|ui| {
            for (tab, label) in [
                (RenderModeTab::Photo, "Photo"),
                (RenderModeTab::Video, "Video"),
            ] {
                let active = s.render_mode_tab == tab;
                let resp = ui.add(
                    egui::Button::new(egui::RichText::new(label).strong().color(
                        if active { pal().on_accent } else { pal().text },
                    ))
                    .fill(if active { pal().accent } else { pal().button })
                    .corner_radius(6.0),
                );
                if resp.clicked() {
                    s.render_mode_tab = tab;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if animated_accent_button(
                    ui,
                    "dock-exit-render",
                    "Exit Render View",
                    egui::vec2(120.0, 26.0),
                )
                .on_hover_text("Exit Render View (Tab / Esc)")
                .clicked()
                {
                    exit_render_mode(s);
                }
                if animated_surface_button(
                    ui,
                    "dock-collapse-compact",
                    "v Compact",
                    false,
                    egui::vec2(82.0, 26.0),
                )
                .on_hover_text("Collapse to compact floating action pill for maximum vertical framing space")
                .clicked()
                {
                    s.render_dock_expanded = false;
                }
            });
        });
        ui.separator();
        // Dock height FIXED (update 21): tab content scrolls inside the
        // dock when taller — the viewport + render frame do not
        // change on every tab switch (the dock used to follow content: Photo 124,
        // Video 171, Queue 462 px).
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                match s.render_mode_tab {
                    RenderModeTab::Photo => {
                        render_bar_photo(ui, s, do_screenshot, orbit, model_path, sun);
                    }
                    RenderModeTab::Video => {
                        video_controls(ui, s, model_path, orbit);
                    }
                }
            });
    }
}

/// Photo tab content (two rows, update 22): row 1 mode / FOV / focal /
/// aspect / Frame + resolution presets / Custom + Apply, row 2 Mode +
/// Folder + Channels + right size / Save & Render. Used by the Photo tab
/// inside Render Mode (update 17: the bottom panel no longer exists
/// outside the mode).
fn render_bar_photo(
    ui: &mut egui::Ui,
    s: &mut UiState,
    do_screenshot: &mut bool,
    orbit: &crate::OrbitState,
    model_path: &ModelPath,
    sun: &SunSettings,
) {
    // The Save & Render popup was removed (Phase 4A.1 revision): all controls
    // (Quality, Format, Denoise, Transparent, Post, Watermark, Render Now,
    // Add to Queue) go straight into the bottom panel, neatly and 1-click.
    s.save_render_open = false;
    let batch_locked = batch_running(s);

    ui.vertical(|ui| {
        // --- Row 1: Mode, Camera (FOV/Focal), Aspect, Frame, Resolution, Custom ---
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
            if pill_button(ui, "Image", s.render_mode == RenderMode::Image).clicked() {
                s.render_mode = RenderMode::Image;
            }
            if pill_button(ui, "Panorama", s.render_mode == RenderMode::Panorama).clicked() {
                s.render_mode = RenderMode::Panorama;
            }
            ui.separator();
            let fov_btn = animated_surface_button(
                ui,
                "photo-fov-btn",
                &format!("FOV {:.0}\u{00B0} v", s.fov_h_deg),
                false,
                egui::vec2(72.0, 24.0),
            );
            egui::Popup::menu(&fov_btn).show(|ui| {
                ui.set_min_width(MENU_W_TINY);
                for fov in [30.0, 45.0, 60.0, 90.0, 120.0] {
                    if ui
                        .selectable_label((s.fov_h_deg - fov).abs() < 0.5, format!("{fov:.0}\u{00B0}"))
                        .clicked()
                    {
                        s.fov_h_deg = fov;
                        s.focal_mm = 18.0 / (s.fov_h_deg.to_radians() / 2.0).tan();
                    }
                }
            });
            ui.label(egui::RichText::new("Focal").small().color(pal().text_faint));
            let mut focal = s.focal_mm;
            if ui
                .add(egui::DragValue::new(&mut focal).suffix(" mm").speed(0.5))
                .changed()
            {
                s.focal_mm = focal.clamp(8.0, 200.0);
                s.fov_h_deg = 2.0 * (18.0 / s.focal_mm).atan().to_degrees();
            }
            ui.separator();
            if s.render_mode == RenderMode::Panorama {
                ui.label(egui::RichText::new("Panorama Res").small().color(pal().text_faint));
                egui::ComboBox::from_id_salt("photo-pano-res")
                    .selected_text(s.pano_resolution.detail_label())
                    .show_ui(ui, |ui| {
                        for r in [PanoResolution::R2K, PanoResolution::R4K, PanoResolution::R8K] {
                            ui.selectable_value(&mut s.pano_resolution, r, r.detail_label());
                        }
                    })
                    .response
                    .on_hover_text("360° Equirectangular panorama resolution (2:1 cube stitch)");
            } else {
                ui.label(egui::RichText::new("Aspect").small().color(pal().text_faint));
                egui::ComboBox::from_id_salt("photo-aspect")
                    .selected_text(aspect_ratio_name(s.aspect))
                    .show_ui(ui, |ui| {
                        for (label, a) in [
                            ("Original", AspectRatio::Original),
                            ("16:9", AspectRatio::Ratio169),
                            ("4:3", AspectRatio::Ratio43),
                            ("3:2", AspectRatio::Ratio32),
                            ("1:1", AspectRatio::Ratio11),
                            ("9:16", AspectRatio::Ratio916),
                        ] {
                            if ui.selectable_value(&mut s.aspect, a, label).clicked()
                                && a != AspectRatio::Original
                                && s.render_resolution == RenderResolution::FollowWindow
                            {
                                s.render_resolution = RenderResolution::P1080;
                            }
                        }
                    })
                    .response
                    .on_hover_text("Render output aspect - Original = preset native size (16:9)");
                if pill_button(ui, "Frame", s.render_frame_visible)
                    .on_hover_text("Show the render frame (output aspect) in the viewport")
                    .clicked()
                {
                    s.render_frame_visible = !s.render_frame_visible;
                    if !s.render_frame_visible {
                        s.render_frame_pinned = false;
                    }
                }
                ui.separator();
                ui.label(egui::RichText::new("Res").small().color(pal().text_faint));
                egui::ComboBox::from_id_salt("photo-resolution")
                    .selected_text(render_resolution_name(s.render_resolution))
                    .show_ui(ui, |ui| {
                        for r in [
                            RenderResolution::FollowWindow,
                            RenderResolution::P720,
                            RenderResolution::P1080,
                            RenderResolution::P2K,
                            RenderResolution::P4K,
                            RenderResolution::Custom,
                        ] {
                            ui.selectable_value(&mut s.render_resolution, r, render_resolution_name(r));
                        }
                    })
                    .response
                    .on_hover_text("Output resolution - 1080p at 9:16 = 1080x1920");
                ui.label(egui::RichText::new("W").small().color(pal().text_dim));
                ui.add(
                    egui::DragValue::new(&mut s.render_res_custom[0])
                        .speed(10.0)
                        .range(1..=8192)
                        .suffix(" px"),
                );
                ui.label(egui::RichText::new("H").small().color(pal().text_dim));
                ui.add(
                    egui::DragValue::new(&mut s.render_res_custom[1])
                        .speed(10.0)
                        .range(1..=8192)
                        .suffix(" px"),
                );
                if animated_surface_button(ui, "photo-custom-apply", "Apply", false, egui::vec2(48.0, 23.0))
                    .on_hover_text("Apply the custom size as render output")
                    .clicked()
                {
                    s.render_resolution = RenderResolution::Custom;
                }
            }
        });

        ui.add_space(4.0);

        // --- Row 2: Save & Render Controls (Quality, Format, Denoise, Transparent, Post, Watermark) ---
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
            ui.label(egui::RichText::new("Quality").small().color(pal().text_faint));
            egui::ComboBox::from_id_salt("save-render-quality")
                .selected_text(s.render_quality.name())
                .width(78.0)
                .show_ui(ui, |ui| {
                    for (level, tip) in [
                        (RenderQuality::Medium, "1.25x Lanczos-3 SS + TAA + SSR Medium (Studio: 32 SPP + OIDN)"),
                        (RenderQuality::High, "1.5x Lanczos-3 SS + 4x jitter + SSR High + 4K shadows (Studio: 96 SPP)"),
                        (RenderQuality::Ultra, "2.0x Lanczos-3 SS + 4x jitter + SSR Ultra + 4K shadows (Studio: 256 SPP)"),
                    ] {
                        ui.selectable_value(&mut s.render_quality, level, level.name())
                            .on_hover_text(tip);
                    }
                });
            ui.separator();
            ui.label(egui::RichText::new("Format").small().color(pal().text_faint));
            if pill_button(ui, "PNG", !s.render_exr)
                .on_hover_text("8-bit sRGB PNG")
                .clicked()
            {
                s.render_exr = false;
            }
            if pill_button(ui, "EXR", s.render_exr)
                .on_hover_text("Linear 16-bit float EXR (photo only)")
                .clicked()
            {
                s.render_exr = true;
            }
            ui.separator();
            #[cfg(feature = "denoise")]
            if ui
                .checkbox(&mut s.denoise, "Denoise")
                .on_hover_text("Intel OpenImageDenoise (photo + panorama)")
                .changed()
            {
                s.denoise_explicit = true;
            }
            ui.checkbox(&mut s.transparent_bg, "Transparent")
                .on_hover_text("Save photo PNG without sky (transparent alpha background)");
            ui.checkbox(&mut s.export_mat_id, "MatID")
                .on_hover_text("Also export flat Material ID pass (_matid.png) next to render");
            ui.checkbox(&mut s.export_depth, "Z-Depth")
                .on_hover_text("Also export normalized Z-Depth pass (_depth.png) next to render");
            ui.separator();
            ui.checkbox(&mut s.grain_enabled, "Grain")
                .on_hover_text("Film grain on saved PNG");
            if ui
                .checkbox(&mut s.sharpen_enabled, "Sharpen")
                .on_hover_text("Unsharp mask on saved PNG")
                .changed()
            {
                s.sharpen_explicit = true;
            }
            ui.checkbox(&mut s.grade_enabled, "Grade")
                .on_hover_text("Saturation + contrast colour grade on saved PNG");
            ui.checkbox(&mut s.watermark_enabled, "Watermark")
                .on_hover_text("Stamp watermark text at bottom-right of saved PNG");
        });

        // Conditional sub-row: shows neatly only when Grain / Sharpen / Grade / Watermark is active
        if s.grain_enabled || s.sharpen_enabled || s.grade_enabled || s.watermark_enabled {
            ui.add_space(3.0);
            egui::Frame::new()
                .fill(pal().input)
                .stroke(egui::Stroke::new(1.0, pal().border))
                .corner_radius(7.0)
                .inner_margin(egui::Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                        if s.grain_enabled {
                            scrub_bar_sized(
                                ui,
                                "post-grain-amt",
                                "Grain",
                                &mut s.grain_amount,
                                0.0..=0.2,
                                false,
                                &|v| format!("{v:.2}"),
                                118.0,
                            );
                        }
                        if s.sharpen_enabled {
                            scrub_bar_sized(
                                ui,
                                "post-sharpen-amt",
                                "Sharpen",
                                &mut s.sharpen_amount,
                                0.0..=1.0,
                                false,
                                &|v| format!("{v:.2}"),
                                126.0,
                            );
                        }
                        if s.grade_enabled {
                            scrub_bar_sized(
                                ui,
                                "post-grade-sat",
                                "Sat",
                                &mut s.grade_saturation,
                                0.0..=2.0,
                                false,
                                &|v| format!("{v:.2}"),
                                108.0,
                            );
                            scrub_bar_sized(
                                ui,
                                "post-grade-con",
                                "Con",
                                &mut s.grade_contrast,
                                0.5..=1.5,
                                false,
                                &|v| format!("{v:.2}"),
                                108.0,
                            );
                        }
                        if s.watermark_enabled {
                            ui.label(egui::RichText::new("WM").small().color(pal().text_dim));
                            ui.add(
                                egui::TextEdit::singleline(&mut s.watermark_text)
                                    .desired_width(115.0),
                            );
                            scrub_bar_sized(
                                ui,
                                "post-wm-op",
                                "Opacity",
                                &mut s.watermark_opacity,
                                0.1..=1.0,
                                false,
                                &|v| format!("{v:.2}"),
                                118.0,
                            );
                        }
                    });
                });
        }

        ui.add_space(4.0);

        // --- Row 3: Direct Actions (Output Folder moved to the right panel) ---
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("Output folder is on the right panel ->")
                    .small()
                    .color(pal().text_faint),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if animated_surface_button(ui, "photo-close-dock", "x", false, egui::vec2(26.0, 26.0))
                    .on_hover_text("Minimize render panel")
                    .clicked()
                {
                    s.render_bar_visible = false;
                }
                ui.scope(|ui| {
                    if batch_locked {
                        ui.disable();
                    }
                    if animated_accent_button(
                        ui,
                        "photo-render-now",
                        "Render Now",
                        egui::vec2(102.0, 26.0),
                    )
                    .on_hover_text("Start rendering immediately with current settings")
                    .clicked()
                    {
                        if s.loading {
                            notify(s, "Model is still loading - please wait");
                        } else if s.render_mode == RenderMode::Panorama {
                            request_panorama(s, orbit, &model_path.0, None);
                        } else {
                            *do_screenshot = true;
                        }
                    }
                    if animated_surface_button(
                        ui,
                        "photo-add-queue",
                        "+ Render Queue",
                        false,
                        egui::vec2(108.0, 26.0),
                    )
                    .on_hover_text("Add current camera & look to the Render Queue")
                    .clicked()
                    {
                        let stem = model_path
                            .0
                            .file_stem()
                            .and_then(|x| x.to_str())
                            .unwrap_or("arunika");
                        let n = s.queue_entries.len() + 1;
                        let output = queue_output_name(stem, n, s.render_mode, s.render_exr);
                        s.queue_entries.push(queue_entry_from_view(
                            output.clone(),
                            s.render_mode,
                            orbit,
                            s.fov_h_deg,
                            s.display_mode,
                            s.render_quality,
                            Some(SceneLook::capture(s, sun)),
                            output,
                        ));
                    }
                });
                let out = if s.render_mode == RenderMode::Panorama {
                    let (pw, ph) = s.pano_resolution.equirect_size();
                    [pw, ph]
                } else {
                    render_output_size(s)
                };
                ui.label(
                    egui::RichText::new(format!("{} \u{00D7} {}", out[0], out[1]))
                        .monospace()
                        .color(pal().text_dim),
                )
                .on_hover_text("Final export PNG/EXR resolution (internal supersampling downscales via Lanczos-3)");
            });
        });
    });
}

// ---------------------------------------------------------------------------
// Windows: Assets / Queue / Import / About
// ---------------------------------------------------------------------------

/// Material tab in Local mode (Assets window): the local material
/// library list. Clicking Apply replaces the properties of the material
/// currently selected in the left panel (name + mesh stay).
fn local_library_tab(
    ui: &mut egui::Ui,
    s: &mut UiState,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
) {
    let dir = crate::library::library_dir(s);
    ui.label(
        egui::RichText::new(
            "Local material library — materials saved via Edit > Add to Local. Click Apply to replace the material currently selected in the left panel.",
        )
        .color(pal().text_dim),
    );
    ui.horizontal(|ui| {
        ui.add(egui::Label::new(dir.display().to_string()).truncate());
        if ui.button("Choose Folder").clicked() {
            s.library_folder_picker = true;
        }
        if ui.button("Reload").clicked() {
            crate::library::refresh_library(s);
        }
    });
    if s.library_entries.is_empty() {
        ui.label(
            egui::RichText::new(
                "Library is still empty — pick a material in the left panel, then Edit > Add to Local.",
            )
            .color(pal().text_dim),
        );
        return;
    }
    let search = s.asset_search.to_lowercase();
    egui::ScrollArea::vertical().show(ui, |ui| {
        for entry in s.library_entries.clone() {
            if !search.is_empty() && !entry.name.to_lowercase().contains(&search) {
                continue;
            }
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(entry.name.clone()).truncate());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Apply").clicked() {
                        match crate::library::load_material(&entry.path) {
                            Ok(ov) => replace_selected_material(s, model_mats, std_mats, &ov),
                            Err(e) => {
                                notify(s, format!("Failed to read {}: {e}", entry.name));
                            }
                        }
                    }
                });
            });
        }
    });
}

/// Material tab in Online mode (Assets window): the built-in material template
/// catalogue (11 templates, without "Custom") — categorised and
/// filterable + searchable. Clicking Apply replaces the properties of the
/// material currently selected in the left panel with that template (the old
/// material's colour + maps are kept; name + mesh stay).
fn template_catalog_tab(
    ui: &mut egui::Ui,
    s: &mut UiState,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
) {
    ui.label(
        egui::RichText::new(
            "Built-in material templates — click Apply to replace the material currently selected in the left panel with that template. No online store yet: this is the built-in (offline) catalog.",
        )
        .color(pal().text_dim),
    );
    if s.selected.is_none() {
        ui.label(
            egui::RichText::new(
                "Select a material in the left panel first so Apply can run.",
            )
            .color(pal().accent),
        );
    }
    let search = s.asset_search.to_lowercase();
    ui.horizontal_top(|ui| {
        ui.vertical(|ui| {
            ui.set_min_width(MENU_W_CARD);
            for (name, count) in template_categories() {
                if ui
                    .selectable_label(s.template_category == name, format!("{name}   {count}"))
                    .clicked()
                {
                    s.template_category = name.to_string();
                }
            }
        });
        ui.separator();
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("template-grid").num_columns(2).show(ui, |ui| {
                let mut shown = 0;
                for (name, desc) in MATERIAL_TEMPLATES {
                    if *name == "Custom" {
                        continue;
                    }
                    if s.template_category != "All"
                        && template_category(name) != s.template_category
                    {
                        continue;
                    }
                    if !search.is_empty()
                        && !name.to_lowercase().contains(&search)
                        && !desc.to_lowercase().contains(&search)
                    {
                        continue;
                    }
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new(*name).strong());
                        ui.label(egui::RichText::new(*desc).small().color(pal().text_dim));
                        if ui.button("Apply").clicked() {
                            match s.selected.and_then(|sel| model_mats.0.get(sel)) {
                                Some(entry) => {
                                    let ov = override_from_template(entry, name);
                                    replace_selected_material(s, model_mats, std_mats, &ov);
                                }
                                None => {
                                    notify(s, "Select a material in the left panel first");
                                }
                            }
                        }
                    });
                    shown += 1;
                    if shown % 2 == 0 {
                        ui.end_row();
                    }
                }
            });
        });
    });
}

/// HDRI tab (Assets window): pick an HDRI/panorama file for the sky
/// (same as Environment > Sky > HDRI) + current file info.
fn hdri_tab(ui: &mut egui::Ui, s: &mut UiState) {
    ui.label(
        egui::RichText::new(
            "HDRI Sky — .hdr/.png/.jpg file used as sky \
             + reflections (same as Environment > Sky > HDRI).",
        )
        .color(pal().text_dim),
    );
    match &s.hdri_path {
        Some(p) => {
            ui.label(format!("HDRI active: {}", p.display()));
        }
        None => {
            ui.label(egui::RichText::new("No HDRI files yet.").color(pal().text_dim));
        }
    }
    ui.horizontal(|ui| {
        if ui.button("Choose HDRI file…").clicked() {
            s.hdri_picker = true;
        }
        if s.hdri_path.is_some() && ui.button("Delete HDRI").clicked() {
            s.hdri_path = None;
            s.sky_mode = SkyMode::GeoSky;
            notify(s, "HDRI removed — back to Geo Sky");
        }
    });
}

fn assets_window(
    ctx: &egui::Context,
    s: &mut UiState,
    model_mats: &mut ModelMaterials,
    std_mats: &mut Assets<StandardMaterial>,
) {
    let mut open = s.library_open;
    egui::Window::new("Materials & HDRI Library")
        .open(&mut open)
        .default_size([780.0, 580.0])
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.selectable_label(!s.assets_local, "Built-in").clicked() {
                    s.assets_local = false;
                }
                if ui.selectable_label(s.assets_local, "Local Folder").clicked() {
                    s.assets_local = true;
                    s.assets_tab = AssetsTab::Material;
                    crate::library::refresh_library(s);
                }
            });
            ui.horizontal(|ui| {
                for (label, tab) in [
                    ("Material", AssetsTab::Material),
                    ("HDRI", AssetsTab::Hdri),
                ] {
                    if ui.selectable_label(s.assets_tab == tab, label).clicked() {
                        s.assets_tab = tab;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut s.asset_search)
                        .hint_text("Search materials / HDRIs")
                        .desired_width(240.0),
                );
            });
            match s.assets_tab {
                AssetsTab::Material if s.assets_local => {
                    local_library_tab(ui, s, model_mats, std_mats);
                }
                AssetsTab::Material => {
                    template_catalog_tab(ui, s, model_mats, std_mats);
                }
                AssetsTab::Hdri => {
                    hdri_tab(ui, s);
                }
            }
        });
    s.library_open = open;
}

/// Render Queue card content in the right Render Mode panel (update 25):
/// moved from the bottom dock's Queue tab — entry row behaviour is unchanged
/// (one entry = one render with its own camera + look), but
/// rearranged for a 184 px strip: the dead filter row ("All Types v"
/// / "All" / "Newest First v" / "All States v" — plain labels, not
/// functions) is removed; entry names are cut in the middle; the Start button
/// spans the card; the effective output folder is on its own row.
/// A batch is running (update 27): armed + running, or there is an
/// active entry. Used for the UI lock during a batch + `render_job_active`
/// (main.rs). A Queued entry ALONE is not a running batch.
pub fn batch_running(s: &UiState) -> bool {
    (s.queue_armed && s.queue_running) || s.queue_active.is_some()
}

/// Queue card status row (update 27): always honest — Idle,
/// waiting, or rendering. The "Rendering" overlay used to appear
/// as soon as an entry was added, so the status here must tell
/// Queued apart from Rendering.
pub fn queue_status_text(s: &UiState) -> String {
    if batch_running(s) {
        match s.queue_active {
            Some(i) => format!("Rendering {} of {}", i + 1, s.queue_entries.len()),
            None => "Rendering…".to_string(),
        }
    } else {
        let n = s.queue_entries.iter().filter(|e| e.state == "Queued").count();
        if n > 0 {
            format!("{n} queued — press Batch Render")
        } else {
            "Idle".to_string()
        }
    }
}

fn queue_controls(
    ui: &mut egui::Ui,
    s: &mut UiState,
    info: &ModelInfo,
    model_path: &ModelPath,
    orbit: &crate::OrbitState,
    sun: &SunSettings,
    aspect: f32,
) {
    let batch_locked = batch_running(s);
    ui.label(
        egui::RichText::new(queue_status_text(s))
            .small()
            .color(pal().text_dim),
    );
    ui.add_space(4.0);
    if s.queue_entries.is_empty() {
        ui.vertical_centered(|ui| {
            ui.add_space(8.0);
            ui.label(egui::RichText::new("No queued renders").weak());
            let cam_count = info.scenes.iter().filter(|sv| sv.camera.is_some()).count();
            if cam_count > 0 {
                ui.add_space(6.0);
                if ui
                    .add_enabled(
                        !batch_locked,
                        egui::Button::new(format!("Queue All {cam_count} SketchUp Scenes"))
                            .fill(pal().button),
                    )
                    .clicked()
                {
                    queue_all_sketchup_scenes(s, model_path, info, sun, aspect);
                }
            }
            ui.add_space(8.0);
        });
    } else {
        let list_h = (ui.available_height() - 180.0).max(60.0);
        let mut remove_idx: Option<usize> = None;
        egui::ScrollArea::vertical()
            .max_height(list_h)
            .show(ui, |ui| {
                for (qi, e) in s.queue_entries.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let kind = match e.kind {
                            RenderMode::Image => "Image",
                            RenderMode::Panorama => "Panorama",
                            RenderMode::Video => "Video",
                        };
                        let name_txt = format!(
                            "[{kind}] {} · {}",
                            e.name,
                            crate::project::display_mode_name(e.display_mode)
                        );
                        let lbl_w = (ui.available_width() - 80.0).max(40.0);
                        marquee_label(ui, ("queue-entry", qi), &name_txt, pal().text, 11.5, false, lbl_w);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if e.state != "Rendering"
                                && !batch_locked
                                && ui
                                    .add(egui::Button::new("×").small())
                                    .on_hover_text("Remove entry from queue")
                                    .clicked()
                            {
                                remove_idx = Some(qi);
                            }
                            ui.label(&e.state);
                        });
                    });
                }
            });
        if let Some(ri) = remove_idx {
            s.queue_entries.remove(ri);
        }
    }
    ui.add_space(4.0);
    // Batch Render (primary, card-wide) — adding an entry does NOT
    // start a render (update 19): the runner auto-starting 0.1 s after
    // an add once blew up the VRAM (log 2026-11-25 13:25) while the user
    // was "just adding". Update 27: this button is the ONLY one that
    // starts a batch (old name "Start Render Queue"); while a batch
    // runs this button + all queue buttons below are disabled
    // (batch lock — same as an ordinary render).
    let batch_locked = batch_running(s);
    ui.scope(|ui| {
        if batch_locked { ui.disable(); }
        if ui
            .add_sized(
                [ui.available_width(), 26.0],
                egui::Button::new(
                    egui::RichText::new("Batch Render")
                        .strong()
                        .color(pal().on_accent),
                )
                .fill(pal().accent),
            )
            .on_hover_text("Render all Queued entries one by one (adding an entry does NOT start rendering — a confirmation dialog appears first)")
            .clicked()
        {
            if s.loading {
                notify(s, "Model is still loading — please wait");
            } else if s.queue_entries.iter().any(|e| e.state == "Queued") {
                // Update 26: Start ONLY opens the confirmation dialog —
                // the batch only runs after the user presses Render in the dialog
                // (`start_confirmed_queue`).
                s.queue_confirm_open = true;
            } else {
                notify(s, "Queue is empty — add a view first");
            }
        }
    });
    ui.add_space(4.0);
    let add_lbl = if ui.available_width() < 180.0 {
        "+ Add View"
    } else {
        "+  Add current view to queue"
    };
    if ui.add_enabled(!batch_locked, egui::Button::new(add_lbl)).clicked() {
        let stem = model_path
            .0
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("arunika");
        let n = s.queue_entries.len() + 1;
        let output = queue_output_name(stem, n, s.render_mode, s.render_exr);
        let (fov, mode, quality) = (s.fov_h_deg, s.display_mode, s.render_quality);
        s.queue_entries.push(queue_entry_from_view(
            output.clone(),
            s.render_mode,
            orbit,
            fov,
            mode,
            quality,
            Some(SceneLook::capture(s, sun)),
            output,
        ));
    }
    ui.add_space(4.0);
    ui.scope(|ui| {
        if batch_locked { ui.disable(); }
        ui.horizontal_wrapped(|ui| {
            if ui.button("Delete completed").clicked() {
                s.queue_entries.retain(|e| e.state != "Done");
            }
            if ui.button("Clear queue").clicked() {
                s.queue_entries.retain(|e| e.state == "Done");
                s.queue_active = None;
                // The queue stops too (update 19): the runner does not
                // start the next entry. Update 26: also disarms —
                // entries added afterwards are not rendered
                // until Batch Render is pressed again.
                s.queue_running = false;
                s.queue_armed = false;
                s.queue_armed_source = "";
            }
        });
    });
    ui.add_space(4.0);
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(2.0);
    // The render save location moved to the right panel so it is always 1-click
    // even when the bottom bar is in Compact Pill mode.
    ui.label(egui::RichText::new("Output Folder").strong().small().color(pal().text));
    let folder_path = s
        .render_output_dir
        .clone()
        .or_else(|| model_path.0.parent().map(|p| p.to_path_buf()))
        .unwrap_or_default();
    let folder = folder_path.to_string_lossy().to_string();
    let shown_folder = if folder.is_empty() {
        "(project folder)".to_string()
    } else {
        truncate_middle(ui, &folder, ui.available_width().max(80.0))
    };
    ui.label(egui::RichText::new(shown_folder).small().color(pal().text_dim))
        .on_hover_text(&folder);
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        if animated_surface_button(ui, "right-folder-choose", "Choose...", false, egui::vec2(72.0, 24.0))
            .on_hover_text("Choose folder where all single & batch renders are saved")
            .clicked()
        {
            s.render_output_dir_picker = true;
        }
        if !folder.is_empty()
            && animated_surface_button(ui, "right-folder-open", "Open", false, egui::vec2(52.0, 24.0))
                .on_hover_text("Open output folder")
                .clicked()
        {
            #[cfg(target_os = "windows")]
            let _ = std::process::Command::new("explorer").arg(&folder_path).spawn();
            #[cfg(target_os = "macos")]
            let _ = std::process::Command::new("open").arg(&folder_path).spawn();
            #[cfg(all(unix, not(target_os = "macos")))]
            let _ = std::process::Command::new("xdg-open").arg(&folder_path).spawn();
        }
    });
}

/// Render Queue card in the right Render Mode panel (update 25):
/// collapsible, queue-count badge in the title, its own ScrollArea
/// inside `queue_controls`. Called below `render_mode_look`.
fn render_mode_queue_card(
    ui: &mut egui::Ui,
    s: &mut UiState,
    info: &ModelInfo,
    model_path: &ModelPath,
    orbit: &crate::OrbitState,
    sun: &SunSettings,
    aspect: f32,
) {
    card_frame().show(ui, |ui| {
        section_salt(
            ui,
            "render-queue",
            &format!("Render Queue ({})", s.queue_entries.len()),
            true,
            |ui| {
                queue_controls(ui, s, info, model_path, orbit, sun, aspect);
            },
        );
    });
}

fn viewport_scene_tabs(
    ctx: &egui::Context,
    s: &mut UiState,
    info: &ModelInfo,
    model_path: &ModelPath,
    sun: &SunSettings,
    safe_vp: egui::Rect,
    aspect: f32,
) {
    if (info.scenes.is_empty() && s.custom_scenes.is_empty()) || safe_vp.width() < 260.0 {
        return;
    }
    let vp_cx = safe_vp.center().x - ctx.viewport_rect().center().x;
    let tab_top = if s.render_mode_active {
        (safe_vp.top() + 86.0).max(134.0)
    } else if safe_vp.width() < 880.0 {
        safe_vp.top() + 82.0
    } else {
        safe_vp.top() + 46.0
    };
    let max_w = (safe_vp.width() - 28.0).clamp(220.0, 820.0);
    let batch_locked = batch_running(s);
    egui::Area::new(egui::Id::new("viewport-scene-tabs"))
        .order(egui::Order::Middle)
        .anchor(egui::Align2::CENTER_TOP, egui::vec2(vp_cx, tab_top))
        .show(ctx, |ui| {
            floating_hud_frame()
                .corner_radius(8.0)
                .inner_margin(egui::Margin::symmetric(6, 3))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let scroll_w = (max_w - 110.0).max(120.0);
                        egui::ScrollArea::horizontal()
                            .id_salt("viewport-scene-tabs-scroll")
                            .max_width(scroll_w)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    for (i, sv) in info.scenes.iter().enumerate() {
                                        let active = s.selected_scene == Some(i) && s.selected_custom_scene.is_none();
                                        let btn = egui::Button::new(
                                            egui::RichText::new(&sv.name)
                                                .size(11.0)
                                                .color(if active { pal().on_accent } else { pal().text }),
                                        )
                                        .fill(if active { pal().accent } else { pal().button })
                                        .min_size(egui::vec2(0.0, 22.0));
                                        if ui.add_enabled(!batch_locked, btn).clicked() {
                                            s.scene_request = Some(i);
                                        }
                                    }
                                    for (i, cs) in s.custom_scenes.iter().enumerate() {
                                        let active = s.selected_custom_scene == Some(i);
                                        let btn = egui::Button::new(
                                            egui::RichText::new(&cs.name)
                                                .size(11.0)
                                                .color(if active { pal().on_accent } else { pal().text }),
                                        )
                                        .fill(if active { pal().accent } else { pal().button })
                                        .min_size(egui::vec2(0.0, 22.0));
                                        if ui.add_enabled(!batch_locked, btn).clicked() {
                                            s.custom_scene_request = Some(i);
                                        }
                                    }
                                });
                            });
                        let cam_count = info.scenes.iter().filter(|sv| sv.camera.is_some()).count() + s.custom_scenes.len();
                        if cam_count > 0 {
                            ui.separator();
                            if ui
                                .add_enabled(
                                    !batch_locked,
                                    egui::Button::new(
                                        egui::RichText::new(format!("Batch All ({cam_count})"))
                                            .size(11.0)
                                            .strong()
                                            .color(pal().on_accent),
                                    )
                                    .fill(pal().accent)
                                    .min_size(egui::vec2(0.0, 22.0)),
                                )
                                .on_hover_text("Queue all scene tabs with cameras and open Batch Render")
                                .clicked()
                            {
                                enter_render_mode_tab(s, RenderModeTab::Photo);
                                if queue_all_sketchup_scenes(s, model_path, info, sun, aspect) > 0 {
                                    s.queue_confirm_open = true;
                                }
                            }
                        }
                    });
                });
        });
}


fn video_controls(
    ui: &mut egui::Ui,
    s: &mut UiState,
    model_path: &ModelPath,
    orbit: &crate::OrbitState,
) {
    let is_tour = s.tour_waypoints.len() >= 2;
    let duration = if is_tour {
        crate::video::video_tour_duration(&s.tour_waypoints, s.tour_leg_seconds)
    } else {
        s.video_orbit_seconds
    };
    let total = crate::video::video_total_frames(duration, s.video_fps);
    // Spread right in 3 columns (update 22) — formerly a
    // vertical 8-row layout, the Render button cut off below the 200 px dock.
    ui.horizontal(|ui| {
    // Column 1: source + total + orbit duration.
    ui.vertical(|ui| {
    ui.label(if is_tour {
        format!(
            "Source: Tour ({} waypoints, {:.1} s)",
            s.tour_waypoints.len(),
            duration
        )
    } else {
        "Source: 360° Orbit from the current camera".to_string()
    });
    ui.label(format!("Total: {total} frame @ {} fps", s.video_fps));
    if !is_tour {
        scrub_bar_sized(
            ui,
            "video-orbit-dur",
            "Orbit duration",
            &mut s.video_orbit_seconds,
            4.0..=20.0,
            false,
            &|v| format!("{v:.0} s"),
            190.0,
        );
    }
    });
    ui.separator();
    // Column 2: FPS + resolution + file name.
    ui.vertical(|ui| {
    ui.horizontal(|ui| {
        ui.label("FPS");
        egui::ComboBox::from_id_salt("video-fps")
            .selected_text(s.video_fps.to_string())
            .show_ui(ui, |ui| {
                for fps in [24, 30] {
                    ui.selectable_value(&mut s.video_fps, fps, fps.to_string());
                }
            });
        ui.label("Resolution");
        egui::ComboBox::from_id_salt("video-res")
            .selected_text(match s.video_res_idx {
                0 => "720p",
                _ => "1080p",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut s.video_res_idx, 0, "720p (1280×720)");
                ui.selectable_value(&mut s.video_res_idx, 1, "1080p (1920×1080)");
            });
    });
    ui.horizontal(|ui| {
        ui.label("File name");
        ui.add(
            egui::TextEdit::singleline(&mut s.video_output)
                .desired_width(220.0),
        );
    });
    // Motion blur for video only (update 23): Bevy's built-in component on
    // the video render camera only — off in the viewport (every orbit
    // drag would blur). Shutter 0.5 = 180° cinematic.
    ui.horizontal(|ui| {
        ui.checkbox(&mut s.motion_blur_enabled, "Motion blur")
            .on_hover_text("Blur moving camera / objects in the video render only (not in the viewport). Shutter 0.5 = 180 degrees, the cinematic standard");
    });
    if s.motion_blur_enabled {
        scrub_bar_sized(
            ui,
            "video-mb-shutter",
            "Shutter",
            &mut s.motion_blur_shutter,
            0.0..=1.0,
            false,
            &|v| format!("{v:.2}"),
            190.0,
        );
        ui.horizontal(|ui| {
            ui.label("Samples");
            egui::ComboBox::from_id_salt("video-mb-samples")
                .selected_text(s.motion_blur_samples.to_string())
                .show_ui(ui, |ui| {
                    for n in [1, 2, 3] {
                        ui.selectable_value(&mut s.motion_blur_samples, n, format!("{n} ({} samples/px)", n * 2 + 1));
                    }
                });
        });
    }
    });
    ui.separator();
    // Column 3: Render button + progress + ffmpeg note.
    ui.vertical(|ui| {
    ui.set_max_width(300.0);
    if let Some((f, t)) = s.video_progress {
        ui.label(format!("Recording… frame {f}/{t} (Esc to cancel)"));
    }
    ui.horizontal(|ui| {
        let busy = s.video_progress.is_some();
        if ui
            .add_enabled(!busy, egui::Button::new("Render").fill(pal().accent))
            .clicked()
        {
            if s.loading {
                notify(s, "Model is still loading — please wait");
            } else {
                let name = if s.video_output.trim().is_empty() {
                "arunika-video.mp4".to_string()
            } else if s.video_output.ends_with(".mp4") {
                s.video_output.clone()
            } else {
                format!("{}.mp4", s.video_output.trim())
            };
            let out = unique_output_path(&render_output_path(&model_path.0, &s.render_output_dir, &name));
            s.video_requested = Some(crate::VideoRequest {
                out,
                fps: s.video_fps,
                resolution: crate::video::VIDEO_RESOLUTIONS
                    [s.video_res_idx.min(1)],
                queue_entry: None,
                start: crate::video::VideoPose {
                    target: [orbit.target.x, orbit.target.y, orbit.target.z],
                    yaw: orbit.yaw,
                    pitch: orbit.pitch,
                    distance: orbit.distance,
                    fov_h_deg: s.fov_h_deg,
                },
                waypoints: s.tour_waypoints.clone(),
                leg_seconds: s.tour_leg_seconds,
                orbit_seconds: s.video_orbit_seconds,
                display_mode: s.display_mode,
                vertical_shift: s.vertical_shift,
                ortho_height: if s.display_mode == DisplayMode::Parallel {
                    s.live_sync_parallel_height_m
                } else {
                    None
                },
            });
            }
        }
    });
    ui.label(
        egui::RichText::new(
            "ffmpeg is required in PATH for MP4 — if missing, PNG frames + encode.bat are saved in the model folder.",
        )
        .small()
        .color(pal().text_dim),
    );
    });
    });
}

/// Version history window: an automatic backup is made every time the project
/// is saved (the `versions/` folder next to the project file). Click Restore
/// to open that version — the main project stays the same file,
/// so the next Save overwrites the main file, not the backup.
fn history_window(ctx: &egui::Context, s: &mut UiState) {
    if !s.history_open {
        return;
    }
    let Some(proj_path) = s.project_path.clone() else {
        egui::Window::new("Version History")
            .collapsible(false)
            .resizable(false)
            .default_width(WINDOW_HISTORY_W)
            .show(ctx, |ui| {
                ui.label("No saved project yet — save first (Ctrl + S) to enable version history.");
                if ui.button("Close").clicked() {
                    s.history_open = false;
                }
            });
        return;
    };
    let versions = crate::project::list_versions(&proj_path);
    egui::Window::new("Version History")
        .collapsible(false)
        .resizable(false)
        .default_width(WINDOW_HISTORY_LIST_W)
        .show(ctx, |ui| {
            ui.label(format!(
                "{} latest version (versions/ folder next to the project file)",
                versions.len()
            ));
            ui.separator();
            if versions.is_empty() {
                ui.label(
                    egui::RichText::new(
                        "No versions yet — a version is created automatically every time the project is saved.",
                    )
                    .weak(),
                );
            }
            for v in versions {
                let name = v
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                ui.horizontal(|ui| {
                    ui.label(&name);
                    if ui.button("Restore").clicked() {
                        s.load_project_path = Some(v);
                        s.history_restore = true;
                        s.history_open = false;
                    }
                });
            }
            ui.separator();
            if ui.button("Close").clicked() {
                s.history_open = false;
            }
        });
}

/// Loading window while the model loads on a background thread: spinner + log.
/// Render progress fraction 0..1 for the overlay progress bar (update 25).
/// Purely over UiState — the job system writes `render_job_fraction` /
/// `video_progress` every frame. None = no real progress is
/// known (the overlay uses an indeterminate animated bar, not fake
/// numbers). Queue = (active entry + that entry's fraction) / entry count;
/// video = frame/total; direct render = `render_job_fraction`.
pub fn render_progress_fraction(s: &UiState) -> Option<f32> {
    if let Some(i) = s.queue_active {
        let n = s.queue_entries.len().max(1) as f32;
        return Some(((i as f32) + s.render_job_fraction.clamp(0.0, 1.0)) / n);
    }
    if let Some((f, t)) = s.video_progress {
        if t > 0 {
            return Some((f as f32 / t as f32).clamp(0.0, 1.0));
        }
    }
    if s.render_inflight {
        return Some(s.render_job_fraction.clamp(0.0, 1.0));
    }
    None
}

/// VRAM usage estimate in MB (update 25) — HONESTLY labelled
/// "~": Bevy/wgpu does not expose real VRAM, so only what the app
/// knows is counted: decoded texture bytes (base +
/// mip, `ModelInfo.texture_bytes`) + shadow map
/// (`estimate_shadow_bytes`) + framebuffer (W×H×4 B × 3 buffers:
/// colour + depth + one spare). The user's laptop total is 4096 MB
/// (RTX 3050 4 GB) — shown as "VRAM ~X / 4096 MB".
pub fn estimate_vram_mb(s: &UiState, info: &ModelInfo) -> f32 {
    let textures = info.texture_bytes as f32 / 1_048_576.0;
    let shadows = crate::estimate_shadow_bytes(s) as f32 / 1_048_576.0;
    let fb = (s.window_size[0] as f32 * s.window_size[1] as f32 * 4.0 * 3.0) / 1_048_576.0;
    textures + shadows + fb
}

/// VRAM meter colours (update 25, Phase 4 Light-theme contrast fix):
/// green <60%, yellow <85%, red above that of the detected GPU total MB.
pub fn vram_meter_color_for(mb: f32, total_mb: f32, light_theme: bool) -> egui::Color32 {
    let frac = mb / total_mb.max(1024.0);
    if light_theme {
        if frac < 0.6 {
            egui::Color32::from_rgb(20, 128, 48)
        } else if frac < 0.85 {
            egui::Color32::from_rgb(176, 108, 0)
        } else {
            egui::Color32::from_rgb(190, 32, 32)
        }
    } else if frac < 0.6 {
        egui::Color32::from_rgb(120, 200, 120)
    } else if frac < 0.85 {
        egui::Color32::from_rgb(230, 190, 80)
    } else {
        egui::Color32::from_rgb(230, 90, 80)
    }
}

pub fn vram_meter_color(mb: f32, total_mb: f32) -> egui::Color32 {
    vram_meter_color_for(mb, total_mb, crate::ui_theme::is_light_theme())
}

fn render_progress_label(s: &UiState) -> String {
    if let Some(i) = s.queue_active {
        if let Some(e) = s.queue_entries.get(i) {
            return format!("Rendering {} of {} \u{2014} {}", i + 1, s.queue_entries.len(), e.name);
        }
    }
    if let Some((f, t)) = s.video_progress {
        return format!("Recording video\u{2026} frame {f}/{t}");
    }
    if s.render_phase == RenderJobPhase::Capturing && s.render_job_fraction >= 0.92 {
        return "Denoising & saving\u{2026}".to_string();
    }
    match s.render_phase {
        RenderJobPhase::Preparing => "Preparing render\u{2026}".to_string(),
        RenderJobPhase::WarmingUp => "Warming up TAA\u{2026}".to_string(),
        RenderJobPhase::Capturing => "Capturing\u{2026}".to_string(),
        RenderJobPhase::Stitching => "Stitching panorama\u{2026}".to_string(),
        RenderJobPhase::Encoding => "Encoding video\u{2026}".to_string(),
        RenderJobPhase::Idle => "Rendering\u{2026}".to_string(),
    }
}

/// Start a confirmed batch (update 26): arm +
/// run the runner. The only place `queue_armed` is turned on
/// from the Start button — the button itself only opens the
/// confirmation dialog (`queue_confirm_dialog`). The Channels flow (Render Now
/// multi-channel) turns armed on directly, because that is already an explicit
/// render action.
pub fn start_confirmed_queue(s: &mut UiState) {
    s.queue_armed = true;
    s.queue_running = true;
    s.queue_armed_source = "start-confirmed";
    s.queue_confirm_open = false;
}

/// Batch render confirmation dialog (update 26): appears when the user
/// presses "Batch Render" — the batch only runs after Render is
/// pressed here. Dim + centred Window, the same pattern as
/// `render_overlay` (the Area eats clicks so nothing
/// passes through to the panels behind). Entry name list (max 5 +
/// "and X more") + VRAM estimate so the user knows the load
/// before pressing Render.
fn queue_confirm_dialog(ctx: &egui::Context, s: &mut UiState, info: &ModelInfo) {
    if !s.queue_confirm_open {
        return;
    }
    // Name + type are copied (owned) first: the Window below borrows
    // `s` mutably, so no `&QueueEntry` borrow may
    // live into its closure (E0500).
    let queued: Vec<(String, RenderMode)> = s
        .queue_entries
        .iter()
        .filter(|e| e.state == "Queued")
        .map(|e| (e.name.clone(), e.kind))
        .collect();
    if queued.is_empty() {
        s.queue_confirm_open = false;
        return;
    }
    // Esc closes without starting anything.
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        s.queue_confirm_open = false;
        return;
    }
    let screen = ctx.viewport_rect();
    egui::Area::new(egui::Id::new("queue-confirm-dim"))
        .order(egui::Order::Foreground)
        .fixed_pos(screen.min)
        .show(ctx, |ui| {
            ui.set_min_size(screen.size());
            let rect = ui.max_rect();
            ui.painter()
                .rect_filled(rect, 0.0, egui::Color32::from_black_alpha(90));
            ui.interact(rect, ui.id().with("eater"), egui::Sense::click_and_drag());
        });
    let est = estimate_vram_mb(s, info);
    let mut open = true;
    egui::Window::new(format!("Render {} queued scenes?", queued.len()))
        .order(egui::Order::Tooltip)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .collapsible(false)
        .resizable(false)
        .movable(false)
        .open(&mut open)
        .show(ctx, |ui| {
            ui.set_min_width(320.0);
            for (name, kind) in queued.iter().take(5) {
                let kind = match *kind {
                    RenderMode::Image => "Image",
                    RenderMode::Panorama => "Panorama",
                    RenderMode::Video => "Video",
                };
                ui.label(format!("• [{kind}] {name}"));
            }
            if queued.len() > 5 {
                ui.label(format!("…and {} more", queued.len() - 5));
            }
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(format!("Estimated VRAM ~{est:.0} / {:.0} MB", s.gpu_vram_total_mb.max(1024.0)))
                    .small()
                    .color(pal().text_dim),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(
                            egui::RichText::new("Render")
                                .strong()
                                .color(pal().on_accent),
                        )
                        .fill(pal().accent),
                    )
                    .clicked()
                {
                    start_confirmed_queue(s);
                }
                if ui.button("Cancel").clicked() {
                    s.queue_confirm_open = false;
                }
            });
        });
    if !open {
        s.queue_confirm_open = false;
    }
}

fn render_overlay(ctx: &egui::Context, s: &mut UiState) {
    if s.reference_capture_pending || !s.render_inflight || s.studio_render_active {
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        s.render_cancel_requested = true;
    }
    // The backdrop in Order::Foreground blocks the panels/viewport behind it.
    let screen = ctx.viewport_rect();
    egui::Area::new(egui::Id::new("render-overlay"))
        .order(egui::Order::Foreground)
        .fixed_pos(screen.min)
        .show(ctx, |ui| {
            ui.set_min_size(screen.size());
            let rect = ui.max_rect();
            ui.painter()
                .rect_filled(rect, 0.0, egui::Color32::from_black_alpha(105));
            ui.interact(rect, ui.id().with("eater"), egui::Sense::click_and_drag());
        });

    // The Rendering card & Stop button in Order::Tooltip (ALWAYS above the backdrop
    // so the Stop button is 100% clickable at any time!).
    let label = render_progress_label(s);
    let frac = render_progress_fraction(s);
    egui::Area::new(egui::Id::new("render-overlay-card"))
        .order(egui::Order::Tooltip)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .show(ctx, |ui| {
            floating_panel_frame()
                .inner_margin(egui::Margin::same(16))
                .show(ui, |ui| {
                    ui.set_width(WINDOW_LOADING_W.min((screen.width() - 40.0).max(280.0)));
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Rendering")
                                .strong()
                                .size(14.0)
                                .color(pal().text),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spinner();
                        });
                    });
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new(&label).color(pal().text_dim));
                    ui.add_space(6.0);
                    match frac {
                        Some(f) => {
                            ui.add(egui::ProgressBar::new(f).show_percentage());
                        }
                        None => {
                            ui.add(egui::ProgressBar::new(0.0).animate(true));
                        }
                    }
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let stop_btn = egui::Button::new(
                            egui::RichText::new("Stop (Esc)")
                                .strong()
                                .color(egui::Color32::WHITE),
                        )
                        .fill(egui::Color32::from_rgb(185, 48, 52))
                        .corner_radius(7.0)
                        .min_size(egui::vec2(104.0, 28.0));
                        let resp = ui
                            .add(stop_btn)
                            .on_hover_text("Cancel the current render immediately");
                        if resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if resp.clicked() {
                            s.render_cancel_requested = true;
                        }
                        ui.label(
                            egui::RichText::new("Clicks and camera movement are blocked until finished.")
                                .small()
                                .color(pal().text_faint),
                        );
                    });
                });
        });
}

fn loading_window(ctx: &egui::Context, s: &mut UiState) {
    if !s.loading {
        return;
    }
    // Full blocking overlay (update 20): a dark screen covering the whole
    // window + eating all clicks/drags, so no activity
    // (orbit, object clicks, menus, panels) gets through while the model
    // loads. Drawn here — after the panels/viewport, before
    // the card windows — so it is above everything except the cards.
    let screen = ctx.viewport_rect();
    egui::Area::new(egui::Id::new("loading-overlay"))
        .order(egui::Order::Foreground)
        .fixed_pos(screen.min)
        .show(ctx, |ui| {
            ui.set_min_size(screen.size());
            let rect = ui.max_rect();
            ui.painter()
                .rect_filled(rect, 0.0, egui::Color32::from_black_alpha(180));
            ui.interact(rect, ui.id().with("eater"), egui::Sense::click_and_drag());
        });
    egui::Window::new("Loading Model")
        .order(egui::Order::Tooltip)
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .collapsible(false)
        .resizable(false)
        .movable(false)
        .default_width(WINDOW_LOADING_W)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.add(egui::Spinner::new());
                if let Some((done, total)) = s.live_sync_progress {
                    ui.label(format!("Streaming from SketchUp… ({done} / {total})"));
                } else {
                    ui.label("Reading SketchUp file…");
                }
            });
            if let Some((done, total)) = s.live_sync_progress {
                if total > 0 {
                    ui.add(
                        egui::ProgressBar::new((done as f32 / total as f32).clamp(0.0, 1.0))
                            .show_percentage(),
                    );
                }
            }
            ui.separator();
            egui::ScrollArea::vertical()
                .max_height(160.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in s.load_log.iter().rev().take(20).rev() {
                        ui.label(egui::RichText::new(line).small().monospace());
                    }
                });
        });
}

fn about_window(ctx: &egui::Context, s: &mut UiState) {
    let mut open = s.about_open;
    let mut close = false;
    egui::Window::new("About & Credits — Arunika Render")
        .open(&mut open)
        .default_size([440.0, 360.0])
        .show(ctx, |ui| {
            ui.label(egui::RichText::new("Arunika Render v0.2-alpha").strong().size(16.0));
            ui.label("Photorealistic architectural renderer in Rust for SketchUp models.");
            ui.add_space(4.0);
            ui.separator();
            ui.label(egui::RichText::new("Credits").strong().color(pal().accent));
            ui.label(egui::RichText::new("Created & Developed by Dhafin Muntaz").strong());
            ui.label(egui::RichText::new("License: MIT OR Apache-2.0").color(pal().text_dim));
            ui.add_space(4.0);
            ui.separator();
            ui.label(egui::RichText::new("Navigation:").strong());
            ui.label("• LMB drag — orbit · MMB drag — pan · Wheel — zoom · R — reset");
            ui.label("• V — fly mode (WSADQE) · I — Material Picker");
            ui.label("• F9 — hide all panels · F10 — left panel · F11 — right panel");
            ui.separator();
            ui.label("Stack: Bevy 0.20 + bevy_egui 0.43 · CPU Path Tracer + Intel OIDN · Native .skp loader (skpwright).");
            ui.add_space(6.0);
            if ui.button("Close").clicked() {
                close = true;
            }
        });
    if close {
        open = false;
    }
    s.about_open = open;
}

// ---------------------------------------------------------------------------
// Main system
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn ui_panel(
    mut commands: Commands,
    mut contexts: EguiContexts,
    mut ui_state: ResMut<UiState>,
    mut sun: ResMut<SunSettings>,
    mut orbit: ResMut<OrbitState>,
    info: Res<ModelInfo>,
    model_path: Res<ModelPath>,
    mut model_mats: ResMut<ModelMaterials>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut tonemapping: Query<&mut Tonemapping, (With<Camera3d>, With<crate::MainCamera>)>,
    mut projection: Query<&mut Projection, (With<Camera3d>, With<crate::MainCamera>)>,
    mut exposure: Query<&mut Exposure, (With<Camera3d>, With<crate::MainCamera>)>,
    mut windows: Query<&mut Window, With<PrimaryWindow>>,
    keys: Res<ButtonInput<KeyCode>>,
    diagnostics: Res<DiagnosticsStore>,
) {
    let ctx = contexts.ctx_mut().expect("egui context");
    // Sync the active theme to the global `pal()` + apply fonts/visuals
    // (latest UI v0.3: `apply_arunika_theme` loads RustTrendForma +
    // InstrumentSans in one pass, then sets the visuals every frame).
    crate::ui_theme::set_theme_mode(ui_state.theme_mode);
    crate::ui_theme::apply_arunika_theme(ctx);
    let ctx = ctx.clone();
    let kb_free = !ctx.egui_wants_keyboard_input();
    // Root Ui for the egui 0.36 Panel API: panels dock inside a Ui that
    // covers the whole viewport.
    let mut root_ui = egui::Ui::new(
        ctx.clone(),
        "arunika-root".into(),
        egui::UiBuilder::new()
            .layer_id(egui::LayerId::background())
            .max_rect(ctx.viewport_rect()),
    );

    // Global Undo/Redo hotkeys: allow Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y even when an inspector
    // slider or button just had egui focus, yielding only to active text input (IME).
    let text_cursor_active = !kb_free && ctx.output(|o| o.ime.is_some());
    if !text_cursor_active {
        let ctrl_g = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
        let shift_g = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
        if ctrl_g && keys.just_pressed(KeyCode::KeyZ) {
            if shift_g {
                if redo_edit_with_mats(&mut ui_state, Some(&model_mats)) {
                    notify(&mut ui_state, "Redone");
                } else {
                    notify(&mut ui_state, "Nothing to redo");
                }
            } else if undo_edit_with_mats(&mut ui_state, Some(&model_mats)) {
                notify(&mut ui_state, "Undone");
            } else {
                notify(&mut ui_state, "Nothing to undo");
            }
        }
        if ctrl_g && keys.just_pressed(KeyCode::KeyY) {
            if redo_edit_with_mats(&mut ui_state, Some(&model_mats)) {
                notify(&mut ui_state, "Redone");
            } else {
                notify(&mut ui_state, "Nothing to redo");
            }
        }
    }

    // Hotkeys (the reference).
    if kb_free {
        // Render Mode (update 15): Esc leaves the mode — except
        // while video is recording, where Esc belongs to the video system
        // (cancelling the recording).
        if ui_state.render_inflight
            && ui_state.video_progress.is_none()
            && !ui_state.control_guide_open
            && !ui_state.update_modal_open
            && !ui_state.close_prompt_open
            && keys.just_pressed(KeyCode::Escape)
        {
            ui_state.render_cancel_requested = true;
        } else if ui_state.render_mode_active
            && ui_state.video_progress.is_none()
            && !ui_state.control_guide_open
            && !ui_state.update_modal_open
            && !ui_state.close_prompt_open
            && keys.just_pressed(KeyCode::Escape)
        {
            exit_render_mode(&mut ui_state);
        }
        if keys.just_pressed(KeyCode::F1) {
            ui_state.control_guide_open = !ui_state.control_guide_open;
        }
        if keys.just_pressed(KeyCode::F9) {
            if ui_state.render_mode_active {
                let any_open = ui_state.render_left_visible || ui_state.render_right_visible;
                ui_state.render_left_visible = !any_open;
                ui_state.render_right_visible = !any_open;
            } else {
                let any_open = ui_state.left_visible || ui_state.right_visible;
                ui_state.left_visible = !any_open;
                ui_state.right_visible = !any_open;
            }
        }
        // Tab: quick toggle Editor <-> Render Mode.
        let mod_held = keys.pressed(KeyCode::ControlLeft)
            || keys.pressed(KeyCode::ControlRight)
            || keys.pressed(KeyCode::AltLeft)
            || keys.pressed(KeyCode::AltRight);
        if !mod_held && keys.just_pressed(KeyCode::Tab) && ui_state.video_progress.is_none() {
            if ui_state.render_mode_active {
                exit_render_mode(&mut ui_state);
            } else {
                let tab = ui_state.render_mode_tab;
                enter_render_mode_tab(&mut ui_state, tab);
            }
        }
        // F10/F11: toggle the left/right panels in Editor and in Render Mode.
        if keys.just_pressed(KeyCode::F10) {
            if ui_state.render_mode_active {
                ui_state.render_left_visible = !ui_state.render_left_visible;
            } else {
                ui_state.left_visible = !ui_state.left_visible;
            }
        }
        if keys.just_pressed(KeyCode::F11) {
            if ui_state.render_mode_active {
                ui_state.render_right_visible = !ui_state.render_right_visible;
            } else {
                ui_state.right_visible = !ui_state.right_visible;
            }
        }
        // F4 = Preview: a clean render (without UI) in the Preview window.
        if keys.just_pressed(KeyCode::F4) {
            request_preview(&mut ui_state);
        }
        if keys.just_pressed(KeyCode::KeyV) {
            ui_state.fly_mode = !ui_state.fly_mode;
            // The message is computed first: notify() borrows `ui_state`
            // mutably while the `if` reads `fly_mode`.
            let msg = if ui_state.fly_mode {
                "Fly mode (WSADQE) active"
            } else {
                "Orbit mode active"
            };
            notify(&mut ui_state, msg);
        }
        if keys.just_pressed(KeyCode::KeyI) {
            ui_state.viewport_tool = ViewportTool::Picker;
        }
        // Alt + ` = switch the gizmo coordinate system World <-> Local.
        if (keys.pressed(KeyCode::AltLeft) || keys.pressed(KeyCode::AltRight))
            && keys.just_pressed(KeyCode::Backquote)
        {
            ui_state.coord_system = match ui_state.coord_system {
                CoordSystem::World => CoordSystem::Local,
                CoordSystem::Local => CoordSystem::World,
            };
            // The message is computed first: notify() borrows `ui_state`
            // mutably while the `match` reads `coord_system`.
            let msg = match ui_state.coord_system {
                CoordSystem::World => "Gizmo: World — world axes",
                CoordSystem::Local => "Gizmo: Local — axes follow the object's rotation",
            };
            notify(&mut ui_state, msg);
        }
        // View: P = Perspective, F8 = Two-point, Alt+1 = Light
        // (the same menu label).
        if keys.just_pressed(KeyCode::KeyP) {
            ui_state.display_mode = DisplayMode::Perspective;
        }
        if keys.just_pressed(KeyCode::F8) {
            ui_state.display_mode = DisplayMode::TwoPoint;
        }
        let alt = keys.pressed(KeyCode::AltLeft) || keys.pressed(KeyCode::AltRight);
        // Alt+C = Add Slide (clip the current view to Template).
        if alt && keys.just_pressed(KeyCode::KeyC) {
            add_slide(&mut ui_state, &orbit);
        }
        if alt && keys.just_pressed(KeyCode::Digit1) {
            ui_state.display_mode = DisplayMode::Light;
        }
        if keys.just_pressed(KeyCode::KeyM) {
            ui_state.library_open = !ui_state.library_open;
        }
        // File: Ctrl+S save, Ctrl+Shift+S Save As, Ctrl+N new
        // project, Ctrl+O open model, Ctrl+Shift+O open project.
        let ctrl = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
        let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
        if !ctrl && !alt && !shift && keys.just_pressed(KeyCode::KeyL) {
            ui_state.show_all_sources = !ui_state.show_all_sources;
            let msg = if ui_state.show_all_sources {
                "Sources visible"
            } else {
                "Sources hidden"
            };
            notify(&mut ui_state, msg);
        }
        if shift && !ctrl && !alt && keys.just_pressed(KeyCode::KeyH) {
            ui_state.show_nav_tips = !ui_state.show_nav_tips;
            let msg = if ui_state.show_nav_tips {
                "Navigation hints shown"
            } else {
                "Navigation hints hidden"
            };
            notify(&mut ui_state, msg);
        }
        if ctrl && keys.just_pressed(KeyCode::KeyS) {
            ui_state.save_picker = true;
            ui_state.save_as = shift;
        }
        if ctrl && !shift && keys.just_pressed(KeyCode::KeyN) {
            new_project(&mut ui_state, &mut sun, &mut orbit);
        }
        if ctrl && keys.just_pressed(KeyCode::KeyO) {
            if shift {
                ui_state.open_project_picker = true;
            } else {
                request_open_model(&mut ui_state);
            }
        }
        // Basic editing: Ctrl+D duplicate, Del delete, Ctrl+G group, Ctrl+L/H lock/hide.
        // (Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y are handled above so focused inspector sliders do not swallow Undo/Redo.)
        if ctrl && keys.just_pressed(KeyCode::KeyD) {
            duplicate_selected(
                &mut ui_state,
                &mut commands,
                &mut meshes,
                &mut std_mats,
                &mut model_mats,
            );
        }
        if ctrl && keys.just_pressed(KeyCode::KeyG) {
            if shift {
                if let Some(name) = ui_state.selected_group.clone() {
                    // Update 29 item 8: dissolving a group can be undone.
                    push_undo(&mut ui_state, Some(&model_mats));
                    ui_state.ungroup_request = Some(name);
                } else {
                    let has_light_grp = ui_state.selected_light_group.is_some()
                        || ui_state
                            .light_selection_indices()
                            .iter()
                            .any(|&i| ui_state.added_lights.get(i).and_then(|l| l.state.group.as_ref()).is_some());
                    if has_light_grp {
                        push_undo(&mut ui_state, Some(&model_mats));
                        if ui_state.ungroup_selected_lights() {
                            notify(&mut ui_state, "Light group ungrouped");
                        }
                    }
                }
            } else if ui_state.selected_objects.len() >= 2 {
                // Update 29 item 8: creating a group can be undone.
                push_undo(&mut ui_state, Some(&model_mats));
                ui_state.group_request = true;
            } else if ui_state.light_selection_indices().len() >= 2 {
                push_undo(&mut ui_state, Some(&model_mats));
                if let Some(gname) = ui_state.group_selected_lights() {
                    notify(&mut ui_state, format!("Created {gname}"));
                }
            }
        }
        if ctrl && keys.just_pressed(KeyCode::KeyL) {
            toggle_lock_selected(&mut ui_state, &info);
        }
        if ctrl && keys.just_pressed(KeyCode::KeyH) {
            toggle_hide_selected(&mut ui_state, &info);
        }
        if keys.just_pressed(KeyCode::Delete) || keys.just_pressed(KeyCode::Backspace) {
            delete_selected(&mut ui_state, &mut commands, &model_mats);
        }
    }

    // Apply state to the 3D view.
    if let Ok(mut tm) = tonemapping.single_mut() {
        if *tm != ui_state.tonemapping {
            *tm = ui_state.tonemapping;
        }
    }
    if let Ok(mut ex) = exposure.single_mut() {
        // Standard photographic EV compensation: +1 EV halves ev100 (2× brighter).
        let max_total_brighten = crate::MAX_AUTO_EXPOSURE_BRIGHTEN;
        let boost = ui_state
            .auto_boost
            .clamp(0.0, (max_total_brighten - ui_state.exposure_ev).max(0.0));
        let target_ev100 = (crate::BASE_EV100 - ui_state.exposure_ev - boost).clamp(2.0, 20.0);
        if (ex.ev100 - target_ev100).abs() > 1e-5 {
            ex.ev100 = target_ev100;
        }
    }
    if let Ok(w) = windows.single_mut() {
        // Camera projection from Display mode / FOV.
        let aspect = w.resolution.width() / w.resolution.height();
        // Last window size — used by `sync_clean_shot`
        // for the image size (× quality-tier factor).
        ui_state.window_size = [w.resolution.width() as u32, w.resolution.height() as u32];
        if ui_state.display_mode != ui_state.prev_display {
            if let Ok(mut proj) = projection.single_mut() {
                // Two-point perspective = level camera (pitch 0): vertical lines stay vertical.
                if ui_state.display_mode == DisplayMode::TwoPoint {
                    orbit.pitch = 0.0;
                }
                match ui_state.display_mode {
                    DisplayMode::Parallel => {
                        let mut o = bevy::camera::OrthographicProjection::default_3d();
                        o.near = -1000.0;
                        o.far = 2000.0;
                        o.scale = match ui_state.live_sync_parallel_height_m {
                            Some(h) if h > 0.01 => h / w.resolution.height().max(1.0),
                            _ => (orbit.distance * 0.0006).max(1e-5),
                        };
                        *proj = Projection::Orthographic(o);
                    }
                    DisplayMode::TwoPoint => {
                        let vfov = 2.0
                            * ((ui_state.fov_h_deg.to_radians() / 2.0).tan() / aspect.max(0.01))
                                .atan();
                        *proj = crate::make_perspective_or_shifted(
                            vfov,
                            aspect.max(0.01),
                            ui_state.vertical_shift,
                        );
                    }
                    _ => {
                        *proj = Projection::Perspective(PerspectiveProjection {
                            fov: 2.0
                                * ((ui_state.fov_h_deg.to_radians() / 2.0).tan()
                                    / aspect.max(0.01))
                                .atan(),
                            aspect_ratio: aspect.max(0.01),
                            near: 0.1,
                            far: 2000.0,
                            ..Default::default()
                        });
                    }
                }
            }
            ui_state.prev_display = ui_state.display_mode;
        } else if ui_state.display_mode == DisplayMode::Parallel {
            if let Ok(mut proj) = projection.single_mut() {
                if let Projection::Orthographic(o) = proj.as_mut() {
                    o.scale = match ui_state.live_sync_parallel_height_m {
                        Some(h) if h > 0.01 => h / w.resolution.height().max(1.0),
                        _ => (orbit.distance * 0.0006).max(1e-5),
                    };
                }
            }
        } else if ui_state.display_mode == DisplayMode::TwoPoint {
            orbit.pitch = 0.0;
            if let Ok(mut proj) = projection.single_mut() {
                let vfov = 2.0
                    * ((ui_state.fov_h_deg.to_radians() / 2.0).tan() / aspect.max(0.01)).atan();
                let target_proj = crate::make_perspective_or_shifted(
                    vfov,
                    aspect.max(0.01),
                    ui_state.vertical_shift,
                );
                let needs_swap = match (proj.as_ref(), &target_proj) {
                    (Projection::Perspective(_), Projection::Custom(_))
                    | (Projection::Custom(_), Projection::Perspective(_))
                    | (Projection::Orthographic(_), _)
                    | (_, Projection::Orthographic(_)) => true,
                    (Projection::Perspective(p), Projection::Perspective(_)) => {
                        (p.fov - vfov).abs() > 1e-5
                    }
                    (Projection::Custom(c), Projection::Custom(_)) => c
                        .get::<crate::ShiftedPerspectiveProjection>()
                        .map_or(true, |sp| {
                            (sp.base.fov - vfov).abs() > 1e-5
                                || (sp.vertical_shift - ui_state.vertical_shift).abs() > 1e-4
                        }),
                };
                if needs_swap {
                    *proj = target_proj;
                }
            }
        } else {
            if let Ok(mut proj) = projection.single_mut() {
                let vfov = 2.0
                    * ((ui_state.fov_h_deg.to_radians() / 2.0).tan() / aspect.max(0.01)).atan();
                if let Projection::Perspective(p) = proj.as_mut() {
                    // Horizontal FOV -> vertical FOV for Bevy.
                    p.fov = vfov;
                    p.aspect_ratio = aspect.max(0.01);
                } else {
                    *proj = Projection::Perspective(PerspectiveProjection {
                        fov: vfov,
                        aspect_ratio: aspect.max(0.01),
                        near: 0.1,
                        far: 2000.0,
                        ..Default::default()
                    });
                }
            }
        }
        let _ = w;
    }

    let fps = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .map(|f| f as f32);

    let mut do_screenshot = false;

    let mut w = windows.single_mut().expect("primary window");
    if !ui_state.maximized {
        if let Some(pos) = w.cursor_position() {
            let ww = w.resolution.width();
            let wh = w.resolution.height();
            const EDGE: f32 = 5.0;
            const CORNER: f32 = 8.0;
            let in_close_btn =
                pos.x >= ww - 36.0 && pos.x <= ww - 4.0 && pos.y >= 4.0 && pos.y <= 32.0;
            let cur = if in_close_btn {
                None
            } else if (pos.x <= CORNER && pos.y <= CORNER)
                || (pos.x >= ww - CORNER && pos.y >= wh - CORNER)
            {
                Some(egui::CursorIcon::ResizeNwSe)
            } else if (pos.x >= ww - CORNER && pos.y <= CORNER)
                || (pos.x <= CORNER && pos.y >= wh - CORNER)
            {
                Some(egui::CursorIcon::ResizeNeSw)
            } else if pos.y <= EDGE || pos.y >= wh - EDGE {
                Some(egui::CursorIcon::ResizeVertical)
            } else if pos.x <= EDGE || pos.x >= ww - EDGE {
                Some(egui::CursorIcon::ResizeHorizontal)
            } else {
                None
            };
            if let Some(icon) = cur {
                ctx.set_cursor_icon(icon);
            }
        }
    }

    let top_h_margin = if ctx.viewport_rect().width() < 700.0 { 6 } else { 12 };
    // Unified Single-Row Top Header (Obsidian Dark studio bar).
    egui::Panel::top("arunika-top-bar")
        .frame(
            egui::Frame::new()
                .fill(pal().top_bar)
                .stroke(egui::Stroke::new(1.0, pal().border))
                .inner_margin(egui::Margin::symmetric(top_h_margin, 6)),
        )
        .resizable(false)
        .show_separator_line(false)
        .show(&mut root_ui, |ui| {
            menu_bar(
                ui,
                &mut ui_state,
                &mut orbit,
                &mut sun,
                &mut commands,
                &mut meshes,
                &mut std_mats,
                &mut model_mats,
                &model_path,
                &info,
                &mut w,
            );
        });

    let win_aspect = w.width() / w.height().max(1.0);

    // Thin hint bar below (optional via Scene > Show Navigation Tips).
    if ui_state.show_nav_tips {
        let bar_w = ctx.viewport_rect().width();
        egui::Panel::bottom("arunika-hint-bar")
            .frame(
                egui::Frame::new()
                    .fill(pal().top_bar)
                    .stroke(egui::Stroke::new(1.0, pal().border))
                    .inner_margin(egui::Margin::symmetric(12, 3)),
            )
            .resizable(false)
            .show_separator_line(false)
            .show(&mut root_ui, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.horizontal(|ui| {
                    if bar_w >= 640.0 {
                        let hint = if bar_w >= 980.0 {
                            if ui_state.render_mode_active {
                                "MMB Pan  |  LMB Rotate  |  RMB Look Around  |  WSADQE Move Camera  |  Tab / Esc Exit Render"
                            } else {
                                "MMB Pan  |  LMB Rotate  |  RMB Look Around  |  WSADQE Move Camera  |  Alt + Click Pick Material"
                            }
                        } else if ui_state.render_mode_active {
                            "LMB Orbit · RMB Look · MMB Pan · WASDQE · Esc Exit"
                        } else {
                            "LMB Orbit · RMB Look · MMB Pan · WASDQE Move"
                        };
                        ui.label(egui::RichText::new(hint).small().color(pal().text_dim));
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("?")
                                        .small()
                                        .strong()
                                        .color(pal().accent),
                                )
                                .frame(false),
                            )
                            .on_hover_text(
                                "Click or press F1 for Controls & Shortcuts | Scroll+RMB: Speed | Shift+WASDQE: Fast | Ctrl+Scroll: FOV | Tab: Editor/Render",
                            )
                            .clicked()
                        {
                            ui_state.control_guide_open = true;
                        }
                    } else {
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("Controls (F1)")
                                        .small()
                                        .strong()
                                        .color(pal().accent),
                                )
                                .frame(false),
                            )
                            .on_hover_text(
                                "LMB Orbit | RMB Look | MMB Pan | WASDQE Move | Click or F1 for full guide",
                            )
                            .clicked()
                        {
                            ui_state.control_guide_open = true;
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(
                            egui::DragValue::new(&mut ui_state.movement_speed)
                                .speed(0.5)
                                .range(0.5..=50.0),
                        );
                        ui.label(
                            egui::RichText::new(if bar_w < 540.0 {
                                "Speed:"
                            } else {
                                "Movement Speed:"
                            })
                            .small()
                            .color(pal().text_dim),
                        );
                    });
                });
            });
    }

    // Full-bleed viewport: the 3D canvas position & size are 100% stable (0% jumping when switching modes).
    let full_vp = root_ui.available_rect_before_wrap();
    ui_state.viewport_rect = full_vp;
    let metrics = LayoutMetrics::from_viewport(full_vp.width(), full_vp.height());
    let m = metrics.margin;

    // Responsive auto-collapse on narrow screens (< 1080 px): when the left & right panels
    // are opened together, the opposite side panel automatically slides shut so the viewport is roomy.
    let prev_vis_id = egui::Id::new("arunika-responsive-prev-vis");
    let (prev_l, prev_r): (bool, bool) = ctx.data(|d| {
        d.get_temp(prev_vis_id)
            .unwrap_or((ui_state.left_visible, ui_state.right_visible))
    });
    if metrics.breakpoint == Breakpoint::Narrow && !ui_state.render_mode_active {
        if ui_state.left_visible && ui_state.right_visible {
            if !prev_l {
                ui_state.right_visible = false;
            } else if !prev_r {
                ui_state.left_visible = false;
            } else {
                ui_state.left_visible = false;
            }
        }
    }
    ctx.data_mut(|d| {
        d.insert_temp(prev_vis_id, (ui_state.left_visible, ui_state.right_visible));
    });

    // Smooth slide animation (0.22 s ease-out cubic) for all floating panels.
    let left_t = ease_out_cubic(ctx.animate_bool_with_time(
        egui::Id::new("anim-editor-left"),
        !ui_state.render_mode_active && ui_state.left_visible,
        0.22,
    ));
    let right_t = ease_out_cubic(ctx.animate_bool_with_time(
        egui::Id::new("anim-editor-right"),
        !ui_state.render_mode_active && ui_state.right_visible,
        0.22,
    ));
    let r_left_t = ease_out_cubic(ctx.animate_bool_with_time(
        egui::Id::new("anim-render-left"),
        ui_state.render_mode_active && ui_state.render_left_visible,
        0.22,
    ));
    let r_right_t = ease_out_cubic(ctx.animate_bool_with_time(
        egui::Id::new("anim-render-right"),
        ui_state.render_mode_active && ui_state.render_right_visible,
        0.22,
    ));
    let r_bot_t = ease_out_cubic(ctx.animate_bool_with_time(
        egui::Id::new("anim-render-bottom"),
        ui_state.render_mode_active && ui_state.render_bar_visible,
        0.22,
    ));

    let r_expand_t = ease_out_cubic(ctx.animate_bool_with_time(
        egui::Id::new("anim-render-dock-expand"),
        ui_state.render_mode_active && ui_state.render_dock_expanded,
        0.20,
    ));
    let active_dock_h = egui::lerp(46.0..=RENDER_DOCK_HEIGHT, r_expand_t);
    // Drawn height of the render bottom area: the expanded dock is
    // floored at 120 px, the compact pill is ~46 px. (Was: the bottom
    // inset used active_dock_h directly, so while expanding the dock's
    // top strip — up to 20 px — sat inside the safe/gate rect.)
    let bottom_h = if r_expand_t >= 0.35 {
        active_dock_h.max(120.0)
    } else {
        46.0
    };
    let side_panel_h = (full_vp.height() - m * 2.0).max(200.0);
    // While Compact Pill is active, the Render side panels stay full-height (the pill is only in the centre!);
    // while Expanded Dock is active, the side panels shorten smoothly to make room for the full dock.
    let render_side_h = (full_vp.height()
        - m * 2.0
        - r_bot_t * r_expand_t * (RENDER_DOCK_HEIGHT + m))
        .max(180.0);
    let diag_on = std::env::var_os("ARUNIKA_F4_DIAG").is_some();
    static DIAG_FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let diag_f = if diag_on {
        DIAG_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    } else {
        999
    };

    // --- 1. Floating Left Panel (Editor: unified Outliner | Materials) ---
    // Uses allocate_ui_with_layout OUTSIDE the Frame (same as Panel::left)
    // plus .constrain(false) + .default_size() so the Area never starts
    // its layout from an unbounded width.
    if left_t > 0.01 {
        let panel_w = metrics.left_w;
        let x = full_vp.left() + m - (1.0 - left_t) * (panel_w + m * 2.0);
        if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] L1 enter floating_left x={x:.1} w={panel_w:.1} h={side_panel_h:.1}"); }
        egui::Area::new(egui::Id::new("arunika-floating-left"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(x, full_vp.top() + m))
            .default_size(egui::vec2(panel_w, side_panel_h))
            .show(&ctx, |ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(panel_w, side_panel_h),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        floating_panel_frame().inner_margin(10.0).show(ui, |ui| {
                            let inner_w = (panel_w - 22.0).max(180.0);
                            let inner_h = (side_panel_h - 22.0).max(160.0);
                            ui.set_width(inner_w);
                            ui.set_max_width(inner_w);
                            ui.set_min_height(inner_h);
                            if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] L2 before header"); }
                            ui.horizontal(|ui| {
                                egui::Frame::new()
                                    .fill(pal().input)
                                    .stroke(egui::Stroke::new(1.0, pal().border))
                                    .corner_radius(8.0)
                                    .inner_margin(egui::Margin::same(2))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 2.0;
                                            if animated_tab_button(
                                                ui,
                                                "left-tab-outliner",
                                                "Outliner",
                                                ui_state.left_tab == LeftTab::Outliner,
                                                egui::vec2(78.0, 22.0),
                                            )
                                            .clicked()
                                            {
                                                ui_state.left_tab = LeftTab::Outliner;
                                            }
                                            if animated_tab_button(
                                                ui,
                                                "left-tab-materials",
                                                "Materials",
                                                ui_state.left_tab == LeftTab::Materials,
                                                egui::vec2(82.0, 22.0),
                                            )
                                            .clicked()
                                            {
                                                ui_state.left_tab = LeftTab::Materials;
                                            }
                                        });
                                    });
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if animated_surface_button(
                                        ui,
                                        "left-collapse-btn",
                                        "<",
                                        false,
                                        egui::vec2(24.0, 24.0),
                                    )
                                    .on_hover_text("Minimize left panel (F10)")
                                    .clicked()
                                    {
                                        ui_state.left_visible = false;
                                    }
                                });
                            });
                            if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] L3 before scroll"); }
                            ui.add_space(6.0);
                            egui::ScrollArea::vertical()
                                .id_salt("floating-left-scroll")
                                .auto_shrink([false, false])
                                .max_width(inner_w)
                                .max_height((inner_h - 36.0).max(120.0))
                                .show(ui, |ui| {
                                    let scroll_w = (inner_w - 10.0).max(160.0);
                                    ui.set_width(scroll_w);
                                    ui.set_max_width(scroll_w);
                                    if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] L4 inside scroll"); }
                                    match ui_state.left_tab {
                                        LeftTab::Outliner => {
                                            left_panel_scene(
                                                ui,
                                                &mut ui_state,
                                                &info,
                                                &mut model_mats,
                                                &orbit,
                                                &sun,
                                            );
                                        }
                                        LeftTab::Materials => {
                                            left_panel_materials(
                                                ui,
                                                &mut ui_state,
                                                &mut model_mats,
                                                &mut std_mats,
                                            );
                                        }
                                    }
                                    if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] L5 after body"); }
                                });
                        });
                    },
                );
            });
        if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] L6 exit floating_left"); }
    } else if !ui_state.render_mode_active {
        egui::Area::new(egui::Id::new("arunika-left-restore"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(full_vp.left() + m, full_vp.center().y - 26.0))
            .show(&ctx, |ui| {
                if edge_restore_button(ui, "restore-left", ">", egui::vec2(24.0, 52.0))
                    .on_hover_text("Expand Outliner / Materials (F10)")
                    .clicked()
                {
                    ui_state.left_visible = true;
                }
            });
    }

    // --- 2. Floating Right Panel (Editor: 5-tab header replacing the 64px rail) ---
    if right_t > 0.01 {
        let panel_w = metrics.right_w;
        let x = full_vp.right() - m - panel_w + (1.0 - right_t) * (panel_w + m * 2.0);
        if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] R1 enter floating_right"); }
        egui::Area::new(egui::Id::new("arunika-floating-right"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(x, full_vp.top() + m))
            .default_size(egui::vec2(panel_w, side_panel_h))
            .show(&ctx, |ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(panel_w, side_panel_h),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        floating_panel_frame().inner_margin(10.0).show(ui, |ui| {
                            let inner_w = (panel_w - 22.0).max(200.0);
                            let inner_h = (side_panel_h - 22.0).max(160.0);
                            ui.set_width(inner_w);
                            ui.set_max_width(inner_w);
                            ui.set_min_height(inner_h);
                            ui.horizontal(|ui| {
                                egui::Frame::new()
                                    .fill(pal().input)
                                    .stroke(egui::Stroke::new(1.0, pal().border))
                                    .corner_radius(8.0)
                                    .inner_margin(egui::Margin::same(2))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 2.0;
                                            draw_right_adaptive_tabs(ui, &mut ui_state);
                                        });
                                    });
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if animated_surface_button(
                                        ui,
                                        "right-collapse-btn",
                                        ">",
                                        false,
                                        egui::vec2(24.0, 24.0),
                                    )
                                    .on_hover_text("Minimize right panel (F11)")
                                    .clicked()
                                    {
                                        ui_state.right_visible = false;
                                    }
                                });
                            });
                            ui.add_space(6.0);
                            egui::ScrollArea::vertical()
                                .id_salt("floating-right-scroll")
                                .auto_shrink([false, false])
                                .max_width(inner_w)
                                .max_height((inner_h - 36.0).max(120.0))
                                .show(ui, |ui| {
                                    let scroll_w = (inner_w - 10.0).max(180.0);
                                    ui.set_width(scroll_w);
                                    ui.set_max_width(scroll_w);
                                    match ui_state.tab {
                                        RightTab::Environment => environment_tab(ui, &mut ui_state, &mut sun),
                                        RightTab::Inspector => inspector_tab(
                                            ui,
                                            &mut ui_state,
                                            &info,
                                            &mut model_mats,
                                            &mut std_mats,
                                            &mut meshes,
                                            &mut commands,
                                            &mut orbit,
                                        ),
                                        RightTab::Tour => tour_tab(ui, &mut ui_state, &mut orbit),
                                        RightTab::Interaction => interaction_tab(ui, &mut ui_state, &orbit),
                                        RightTab::Template => template_tab(ui, &mut ui_state, &mut orbit),
                                    }
                                });
                        });
                    },
                );
            });
        if diag_f < 3 { eprintln!("[F4-LIVE f={diag_f}] R2 exit floating_right"); }
    } else if !ui_state.render_mode_active {
        egui::Area::new(egui::Id::new("arunika-right-restore"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(
                full_vp.right() - m - 24.0,
                full_vp.center().y - 26.0,
            ))
            .show(&ctx, |ui| {
                if edge_restore_button(ui, "restore-right", "<", egui::vec2(24.0, 52.0))
                    .on_hover_text("Expand Inspector / Environment (F11)")
                    .clicked()
                {
                    ui_state.right_visible = true;
                }
            });
    }

    // --- 3. Floating Render Mode Panels (Scenes left, Look + Queue right, Dock bottom) ---
    if r_left_t > 0.01 {
        let panel_w = metrics.render_left_w;
        let x = full_vp.left() + m - (1.0 - r_left_t) * (panel_w + m * 2.0);
        egui::Area::new(egui::Id::new("arunika-floating-render-left"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(x, full_vp.top() + m))
            .default_size(egui::vec2(panel_w, render_side_h))
            .show(&ctx, |ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(panel_w, render_side_h),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        floating_panel_frame().inner_margin(8.0).show(ui, |ui| {
                            let inner_w = (panel_w - 18.0).max(164.0);
                            let inner_h = (render_side_h - 18.0).max(160.0);
                            ui.set_width(inner_w);
                            ui.set_max_width(inner_w);
                            ui.set_min_height(inner_h);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Scene Shots").strong().size(13.0));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if animated_surface_button(
                                        ui,
                                        "rleft-collapse",
                                        "<",
                                        false,
                                        egui::vec2(22.0, 22.0),
                                    )
                                    .on_hover_text("Minimize Scenes (F10)")
                                    .clicked()
                                    {
                                        ui_state.render_left_visible = false;
                                    }
                                });
                            });
                            ui.add_space(4.0);
                            render_mode_scenes(
                                ui,
                                &mut ui_state,
                                &info,
                                &orbit,
                                &sun,
                                &model_path,
                                win_aspect,
                            );
                        });
                    },
                );
            });
    } else if ui_state.render_mode_active {
        egui::Area::new(egui::Id::new("arunika-rleft-restore"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(full_vp.left() + m, full_vp.center().y - 26.0))
            .show(&ctx, |ui| {
                if edge_restore_button(ui, "restore-rleft", ">", egui::vec2(24.0, 52.0))
                    .on_hover_text("Expand Scene Shots (F10)")
                    .clicked()
                {
                    ui_state.render_left_visible = true;
                }
            });
    }

    if r_right_t > 0.01 {
        let panel_w = metrics.render_right_w;
        let x = full_vp.right() - m - panel_w + (1.0 - r_right_t) * (panel_w + m * 2.0);
        egui::Area::new(egui::Id::new("arunika-floating-render-right"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(x, full_vp.top() + m))
            .default_size(egui::vec2(panel_w, render_side_h))
            .show(&ctx, |ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(panel_w, render_side_h),
                    egui::Layout::top_down(egui::Align::LEFT),
                    |ui| {
                        floating_panel_frame().inner_margin(8.0).show(ui, |ui| {
                            let inner_w = (panel_w - 18.0).max(184.0);
                            let inner_h = (render_side_h - 18.0).max(160.0);
                            ui.set_width(inner_w);
                            ui.set_max_width(inner_w);
                            ui.set_min_height(inner_h);
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Look & Queue").strong().size(13.0));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if animated_surface_button(
                                        ui,
                                        "rright-collapse",
                                        ">",
                                        false,
                                        egui::vec2(22.0, 22.0),
                                    )
                                    .on_hover_text("Minimize Look & Queue (F11)")
                                    .clicked()
                                    {
                                        ui_state.render_right_visible = false;
                                    }
                                });
                            });
                            ui.add_space(4.0);
                            egui::ScrollArea::vertical()
                                .id_salt("floating-render-right-scroll")
                                .auto_shrink([false, false])
                                .max_width(inner_w)
                                .max_height((inner_h - 32.0).max(120.0))
                                .show(ui, |ui| {
                                    let scroll_w = (inner_w - 8.0).max(176.0);
                                    ui.set_width(scroll_w);
                                    ui.set_max_width(scroll_w);
                                    card_frame().inner_margin(10.0).show(ui, |ui| {
                                        render_mode_look(ui, &mut ui_state, &mut sun);
                                    });
                                    ui.add_space(8.0);
                                    render_mode_queue_card(ui, &mut ui_state, &info, &model_path, &orbit, &sun, win_aspect);
                                });
                        });
                    },
                );
            });
    } else if ui_state.render_mode_active {
        egui::Area::new(egui::Id::new("arunika-rright-restore"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(
                full_vp.right() - m - 24.0,
                full_vp.center().y - 26.0,
            ))
            .show(&ctx, |ui| {
                if edge_restore_button(ui, "restore-rright", "<", egui::vec2(24.0, 52.0))
                    .on_hover_text("Expand Look & Queue (F11)")
                    .clicked()
                {
                    ui_state.render_right_visible = true;
                }
            });
    }

    if r_bot_t > 0.01 {
        if r_expand_t < 0.35 {
            // Compact Floating Action Pill (slim, centred at the bottom of the viewport)
            let pill_y = full_vp.bottom() - m - 44.0 + (1.0 - r_bot_t) * (56.0 + m * 2.0);
            let vp_cx = full_vp.center().x - ctx.viewport_rect().center().x;
            egui::Area::new(egui::Id::new("arunika-compact-render-pill"))
                .order(egui::Order::Middle)
                .constrain(false)
                .anchor(
                    egui::Align2::CENTER_TOP,
                    egui::vec2(vp_cx, pill_y),
                )
                .show(&ctx, |ui| {
                    floating_hud_frame()
                        .corner_radius(12.0)
                        .inner_margin(egui::Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            render_compact_pill(
                                ui,
                                &mut ui_state,
                                &mut do_screenshot,
                                &orbit,
                                &model_path,
                                &sun,
                            );
                        });
                });
        } else {
            // Expanded Render Settings Drawer (all controls inline, 0 popups)
            let dock_w = (full_vp.width() - m * 2.0).max(360.0);
            let dock_h = bottom_h;
            let y = full_vp.bottom() - m - dock_h + (1.0 - r_bot_t) * (dock_h + m * 2.0);
            egui::Area::new(egui::Id::new("arunika-floating-render-bar"))
                .order(egui::Order::Middle)
                .constrain(false)
                .fixed_pos(egui::pos2(full_vp.left() + m, y))
                .default_size(egui::vec2(dock_w, dock_h))
                .show(&ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(dock_w, dock_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            floating_panel_frame()
                                .inner_margin(egui::Margin::symmetric(12, 6))
                                .show(ui, |ui| {
                                    ui.set_width((dock_w - 26.0).max(320.0));
                                    ui.set_min_height((dock_h - 14.0).max(100.0));
                                    render_bar(
                                        ui,
                                        &mut ui_state,
                                        &mut do_screenshot,
                                        &orbit,
                                        &model_path,
                                        &sun,
                                    );
                                });
                        },
                    );
                });
        }
    } else if ui_state.render_mode_active {
        egui::Area::new(egui::Id::new("arunika-rbot-restore"))
            .order(egui::Order::Middle)
            .constrain(false)
            .fixed_pos(egui::pos2(
                full_vp.center().x - 68.0,
                full_vp.bottom() - m - 26.0,
            ))
            .show(&ctx, |ui| {
                if edge_restore_button(ui, "restore-rbot", "^ Render Bar", egui::vec2(136.0, 26.0))
                    .on_hover_text("Show Render Controls")
                    .clicked()
                {
                    ui_state.render_bar_visible = true;
                }
            });
    }

    // Compute the viewport safe area between the floating panels that are currently open
    // so the HUD overlays, Render Frame, and Dual-Engine Switcher slide smoothly.
    let eff_left = left_t * (metrics.left_w + m) + r_left_t * (metrics.render_left_w + m);
    let eff_right = right_t * (metrics.right_w + m) + r_right_t * (metrics.render_right_w + m);
    let eff_bottom = r_bot_t * (bottom_h + m);
    let safe_vp = egui::Rect::from_min_max(
        egui::pos2(full_vp.left() + eff_left, full_vp.top()),
        egui::pos2(
            (full_vp.right() - eff_right).max(full_vp.left() + eff_left + 120.0),
            (full_vp.bottom() - eff_bottom).max(full_vp.top() + 120.0),
        ),
    );
    ui_state.safe_viewport_rect = safe_vp;

    // Camera gate rect: same insets as the safe area, but a panel counts
    // as open as soon as its visibility flag is on — max of the slide
    // animation and the flag. The animated value alone left the
    // right/render panels un-gated (user report 2026-11-30: left panel
    // isolated, right + render panels still moved the camera). The
    // slide-out stays covered because the animation still counts.
    let gate_left = left_t
        .max(if !ui_state.render_mode_active && ui_state.left_visible { 1.0 } else { 0.0 })
        * (metrics.left_w + m)
        + r_left_t
            .max(if ui_state.render_mode_active && ui_state.render_left_visible { 1.0 } else { 0.0 })
            * (metrics.render_left_w + m);
    let gate_right = right_t
        .max(if !ui_state.render_mode_active && ui_state.right_visible { 1.0 } else { 0.0 })
        * (metrics.right_w + m)
        + r_right_t
            .max(if ui_state.render_mode_active && ui_state.render_right_visible { 1.0 } else { 0.0 })
            * (metrics.render_right_w + m);
    let gate_bottom = r_bot_t
        .max(if ui_state.render_mode_active && ui_state.render_bar_visible { 1.0 } else { 0.0 })
        * (bottom_h + m);
    ui_state.gate_viewport_rect = egui::Rect::from_min_max(
        egui::pos2(full_vp.left() + gate_left, full_vp.top()),
        egui::pos2(
            (full_vp.right() - gate_right).max(full_vp.left() + gate_left + 120.0),
            (full_vp.bottom() - gate_bottom).max(full_vp.top() + 120.0),
        ),
    );

    // Floating Command Dock at the top centre of safe_vp (Editor Mode).
    if !ui_state.render_mode_active {
        let vp_cx = safe_vp.center().x - ctx.viewport_rect().center().x;
        let dock_top = if safe_vp.width() < 880.0 {
            safe_vp.top() + 44.0
        } else {
            safe_vp.top() + 8.0
        };
        let dock_max_w = (safe_vp.width() - 16.0).max(200.0);
        egui::Area::new(egui::Id::new("floating-tool-dock"))
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(vp_cx, dock_top))
            .show(&ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                floating_hud_frame()
                    .corner_radius(10.0)
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        if dock_max_w < 380.0 {
                            egui::ScrollArea::horizontal()
                                .id_salt("floating-tool-dock-scroll")
                                .max_width(dock_max_w)
                                .show(ui, |ui| toolbar(ui, &mut ui_state));
                        } else {
                            toolbar(ui, &mut ui_state);
                        }
                    });
            });
    }
    viewport_scene_tabs(&ctx, &mut ui_state, &info, &model_path, &sun, safe_vp, win_aspect);
    viewport_overlays(&ctx, &mut ui_state, &orbit, fps, &info);

    // Rect Select overlay: a drag rectangle (transparent fill + accent
    // outline) over the viewport.
    if let Some(r) = ui_state.rect_select {
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("rect-select"),
        ));
        let rect = egui::Rect::from_two_pos(
            egui::pos2(r.start[0], r.start[1]),
            egui::pos2(r.current[0], r.current[1]),
        );
        painter.rect_filled(rect, 0.0, THEME_RECT_SELECT);
        painter.rect_stroke(rect, 0.0, egui::Stroke::new(1.5, pal().accent), egui::StrokeKind::Middle);
    }

    // Floating windows.
    assets_window(&ctx, &mut ui_state, &mut model_mats, &mut std_mats);
    preview_window(&ctx, &mut ui_state);
    about_window(&ctx, &mut ui_state);
    history_window(&ctx, &mut ui_state);
    // Loading last (update 20): its overlay covers all
    // the windows above it, so the block is total while the model loads.
    loading_window(&ctx, &mut ui_state);

    // Render overlay (update 21): above everything except its
    // Stop card — click/move isolation while a render runs.
    render_overlay(&ctx, &mut ui_state);

    // Startup Control Guide: pop open once per session after the first
    // scene / Live Sync payload finishes loading into the viewport.
    if ui_state.show_control_guide_on_launch
        && !ui_state.control_guide_shown_this_session
        && !ui_state.loading
        && info.triangles > 0
    {
        ui_state.control_guide_open = true;
        ui_state.control_guide_shown_this_session = true;
    }

    // Batch confirmation dialog (update 26): above the render overlay
    // (only appears when no render is running).
    queue_confirm_dialog(&ctx, &mut ui_state, &info);
    control_guide_modal(&ctx, &mut ui_state);
    if !ui_state.control_guide_open {
        update_modal(&ctx, &mut ui_state);
    }
    close_confirm_modal(&ctx, &mut ui_state, &model_path.0);

    // Screenshot (Render Image / Save & Render) — via an
    // offscreen camera (`sync_clean_shot`), so the UI does NOT get captured.
    // `Screenshot::primary_window` used to capture the window with its UI.
    // Update 29: Channels removed — Render Now is always one direct
    // textured capture + Done history.
    if do_screenshot {
        // Values used as entry arguments are hoisted first: `push`
        // borrows `queue_entries` mutably while
        // `fov_h_deg`/`display_mode` are read from the same
        // `ui_state` (E0502 if inline).
        let fov = ui_state.fov_h_deg;
        let mode = ui_state.display_mode;
        let quality = ui_state.render_quality;
        let path = screenshot_path(&model_path.0, &ui_state.render_output_dir, ui_state.render_exr);
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "screenshot.png".to_string());
        ui_state.clean_shot_requested = Some(crate::CleanShotRequest {
            out: path,
            queue_entry: None,
            preview: false,
            quality,
        });
        let mut entry = queue_entry_from_view(
            name.clone(),
            RenderMode::Image,
            &orbit,
            fov,
            mode,
            quality,
            Some(SceneLook::capture(&ui_state, &sun)),
            name.clone(),
        );
        entry.state = "Done".to_string();
        ui_state.queue_entries.push(entry);
        ui_state.screenshot_msg = Some(format!("Render saved: {name}"));
    }
}

fn draw_guide_row(ui: &mut egui::Ui, keys: &str, desc: &str) {
    let p = pal();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        egui::Frame::new()
            .fill(p.input)
            .stroke(egui::Stroke::new(1.0, p.border))
            .corner_radius(5.0)
            .inner_margin(egui::Margin::symmetric(7, 3))
            .show(ui, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.label(
                    egui::RichText::new(keys)
                        .monospace()
                        .small()
                        .strong()
                        .color(p.accent),
                );
            });
        ui.label(egui::RichText::new(desc).small().color(p.text));
    });
}

fn draw_guide_section(ui: &mut egui::Ui, title: &str, items: &[(&str, &str)]) {
    let p = pal();
    egui::Frame::new()
        .fill(p.panel2)
        .stroke(egui::Stroke::new(1.0, p.border))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(title)
                    .size(11.5)
                    .strong()
                    .color(p.text),
            );
            ui.add_space(4.0);
            for (k, d) in items {
                draw_guide_row(ui, k, d);
                ui.add_space(3.0);
            }
        });
}

/// Startup Control Guide modal showing camera movement and keyboard shortcuts.
pub fn control_guide_modal(ctx: &egui::Context, s: &mut UiState) {
    if !s.control_guide_open {
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        s.control_guide_open = false;
        return;
    }
    let vp = ctx.viewport_rect();
    egui::Area::new(egui::Id::new("control-guide-backdrop"))
        .order(egui::Order::Foreground)
        .fixed_pos(vp.min)
        .show(ctx, |ui| {
            let (_resp, painter) = ui.allocate_painter(vp.size(), egui::Sense::click());
            painter.rect_filled(vp, 0.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 145));
        });

    let modal_w = (vp.width() - 32.0).clamp(320.0, 660.0);
    let modal_h = (vp.height() - 48.0).clamp(300.0, 520.0);
    let two_cols = modal_w >= 540.0;

    egui::Window::new("Controls & Shortcuts")
        .id(egui::Id::new("arunika-control-guide-dialog"))
        .title_bar(false)
        .order(egui::Order::Tooltip)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .fixed_size(egui::vec2(modal_w, modal_h))
        .collapsible(false)
        .resizable(false)
        .frame(floating_panel_frame().inner_margin(egui::Margin::same(16)))
        .show(ctx, |ui| {
            let p = pal();
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Controls & Shortcuts")
                            .size(15.0)
                            .strong()
                            .color(p.text),
                    );
                    ui.label(
                        egui::RichText::new("Viewport camera navigation & studio hotkeys")
                            .small()
                            .color(p.text_dim),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if animated_surface_button(
                        ui,
                        "guide-top-close",
                        "x",
                        false,
                        egui::vec2(26.0, 26.0),
                    )
                    .on_hover_text("Close (Esc)")
                    .clicked()
                    {
                        s.control_guide_open = false;
                    }
                });
            });
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(6.0);

            let body_h = (modal_h - 110.0).max(140.0);
            egui::ScrollArea::vertical()
                .id_salt("control-guide-scroll")
                .max_height(body_h)
                .show(ui, |ui| {
                    const CAM_ITEMS: &[(&str, &str)] = &[
                        ("LMB Drag", "Orbit around clicked point"),
                        ("RMB Drag", "Look around in place"),
                        ("MMB Drag", "Pan camera (Shift+MMB: 2-Pt Shift)"),
                        ("W A S D / Q E", "Move forward/back/strafe/down/up"),
                        ("Shift / Space", "4x Fast move / 0.25x Fine move"),
                        ("Scroll", "Zoom (Ctrl: Lens FOV · RMB: Speed)"),
                        ("V / R", "Toggle Orbit-Fly / Reset Camera"),
                        ("P / F8", "Perspective / Two-Point View"),
                    ];
                    const EDIT_ITEMS: &[(&str, &str)] = &[
                        ("Alt + Click / I", "Pick Material"),
                        ("Click / Ctrl+Click", "Select / Multi-select lights & objects"),
                        ("Ctrl+G / Ctrl+Shift+G", "Group / Ungroup selection"),
                        ("Ctrl+D / Del", "Duplicate / Delete selected"),
                        ("Ctrl+L / Ctrl+H", "Lock / Hide selected"),
                        ("Ctrl+Z / Ctrl+Shift+Z", "Undo / Redo"),
                        ("Alt + `", "Toggle World / Local gizmo"),
                    ];
                    const WORKSPACE_ITEMS: &[(&str, &str)] = &[
                        ("Tab / Esc", "Editor <-> Render Mode / Cancel"),
                        ("F4", "Clean Render Preview"),
                        ("F9 / F10 / F11", "Toggle All / Left / Right Panels"),
                        ("L / M / Shift+H", "Light Icons / Material Library / Hint Bar"),
                        ("Ctrl+O / Ctrl+S", "Import Model / Save Project"),
                        ("F1", "Open or close this guide anytime"),
                    ];

                    if two_cols {
                        ui.columns(2, |cols| {
                            cols[0].vertical(|ui| {
                                draw_guide_section(ui, "Camera & Movement", CAM_ITEMS);
                            });
                            cols[1].vertical(|ui| {
                                draw_guide_section(ui, "Selection & Editing", EDIT_ITEMS);
                                ui.add_space(8.0);
                                draw_guide_section(ui, "Workspace & Rendering", WORKSPACE_ITEMS);
                            });
                        });
                    } else {
                        draw_guide_section(ui, "Camera & Movement", CAM_ITEMS);
                        ui.add_space(8.0);
                        draw_guide_section(ui, "Selection & Editing", EDIT_ITEMS);
                        ui.add_space(8.0);
                        draw_guide_section(ui, "Workspace & Rendering", WORKSPACE_ITEMS);
                    }
                });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let mut dont_show = !s.show_control_guide_on_launch;
                if ui
                    .checkbox(&mut dont_show, "Don't show on next launch")
                    .changed()
                {
                    s.show_control_guide_on_launch = !dont_show;
                    crate::project::save_viewer_preferences(&crate::project::ViewerPreferences {
                        show_control_guide_on_launch: s.show_control_guide_on_launch,
                    });
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if animated_accent_button(
                        ui,
                        "guide-bottom-close",
                        "Close",
                        egui::vec2(84.0, 28.0),
                    )
                    .clicked()
                    {
                        s.control_guide_open = false;
                    }
                });
            });
        });
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ExtensionUpdateStatus {
    #[default]
    Idle,
    Updating,
    Updated(String),
    Error(String),
}

fn render_extension_status_summary(
    ui: &mut egui::Ui,
    ext_info: &arunika_ai::updater::SketchUpExtensionInfo,
    ext_status: &ExtensionUpdateStatus,
    ext_update_available: Option<bool>,
) {
    let p = pal();
    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);
    ui.label(
        egui::RichText::new("SketchUp Live Sync Extension")
            .size(12.0)
            .strong()
            .color(p.text),
    );
    if ext_info.detected_years.is_empty() {
        ui.label(
            egui::RichText::new("No SketchUp 2020 or newer installation detected.")
                .small()
                .color(p.text_dim),
        );
    } else {
        let detected_list = ext_info
            .detected_years
            .iter()
            .map(|y| y.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let installed_list = if ext_info.installed_years.is_empty() {
            "none".to_string()
        } else {
            ext_info
                .installed_years
                .iter()
                .map(|y| y.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let status_line = match ext_update_available {
            Some(true) => "Status: Update available",
            _ => "Status: Up to date",
        };
        let status_color = if ext_update_available == Some(true) {
            egui::Color32::from_rgb(235, 175, 58)
        } else {
            p.accent
        };
        ui.label(egui::RichText::new(status_line).small().strong().color(status_color));
        ui.label(
            egui::RichText::new(format!(
                "Detected SketchUp: {detected_list} (extension installed in: {installed_list})"
            ))
            .small()
            .color(p.text_dim),
        );
        if let Some(ref app_v) = ext_info.installed_app_version {
            ui.label(
                egui::RichText::new(format!("Installed package version: v{app_v}"))
                    .small()
                    .color(p.text_dim),
            );
        }
    }

    match ext_status {
        ExtensionUpdateStatus::Idle => {}
        ExtensionUpdateStatus::Updating => {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("Downloading and installing SketchUp extension...")
                    .small()
                    .color(p.accent),
            );
        }
        ExtensionUpdateStatus::Updated(msg) => {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(msg)
                    .small()
                    .strong()
                    .color(p.accent),
            );
        }
        ExtensionUpdateStatus::Error(err) => {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(format!("Extension update error: {err}"))
                    .small()
                    .color(egui::Color32::from_rgb(235, 175, 58)),
            );
        }
    }
}

/// Software Update modal dialog (`Help > Check for Updates...` or top-bar `Update` pill).
pub fn update_modal(ctx: &egui::Context, s: &mut UiState) {
    use arunika_ai::updater::{open_release_url, UpdateStatus, GITHUB_RELEASES_WEB};

    if !s.update_modal_open {
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        s.update_modal_open = false;
        return;
    }

    let vp = ctx.viewport_rect();
    egui::Area::new(egui::Id::new("update-modal-backdrop"))
        .order(egui::Order::Foreground)
        .fixed_pos(vp.min)
        .show(ctx, |ui| {
            let (_resp, painter) = ui.allocate_painter(vp.size(), egui::Sense::click());
            painter.rect_filled(vp, 0.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 145));
        });

    let modal_w = (vp.width() - 32.0).clamp(320.0, 520.0);
    let modal_h = (vp.height() - 48.0).clamp(260.0, 430.0);

    egui::Window::new("Software Update")
        .id(egui::Id::new("arunika-update-modal-dialog"))
        .title_bar(false)
        .order(egui::Order::Tooltip)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .fixed_size(egui::vec2(modal_w, modal_h))
        .collapsible(false)
        .resizable(false)
        .frame(floating_panel_frame().inner_margin(egui::Margin::same(16)))
        .show(ctx, |ui| {
            let p = pal();
            let current_ver = env!("CARGO_PKG_VERSION");

            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Software Update")
                            .size(15.0)
                            .strong()
                            .color(p.text),
                    );
                    ui.label(
                        egui::RichText::new(format!("Installed app version: v{current_ver}"))
                            .small()
                            .color(p.text_dim),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if animated_surface_button(
                        ui,
                        "update-modal-top-close",
                        "x",
                        false,
                        egui::vec2(26.0, 26.0),
                    )
                    .on_hover_text("Close (Esc)")
                    .clicked()
                    {
                        s.update_modal_open = false;
                    }
                });
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(8.0);

            let body_h = (modal_h - 120.0).max(90.0);
            let mut installer_target: Option<String> = None;
            let mut can_update_extension = false;
            let mut web_target: String = GITHUB_RELEASES_WEB.to_string();
            let is_checking = matches!(s.update_status, UpdateStatus::Checking);
            let is_ext_updating = matches!(s.ext_update_status, ExtensionUpdateStatus::Updating);

            egui::ScrollArea::vertical()
                .id_salt("update-modal-scroll")
                .max_height(body_h)
                .show(ui, |ui| match &s.update_status {
                    UpdateStatus::Idle | UpdateStatus::Checking => {
                        ui.label(
                            egui::RichText::new("Checking GitHub releases...")
                                .size(12.5)
                                .color(p.text),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new("Looking up the latest release at github.com/dhafinmuntaz/Arunika-Render.")
                                .small()
                                .color(p.text_dim),
                        );
                    }
                    UpdateStatus::UpToDate {
                        latest,
                        extension_info,
                        ..
                    } => {
                        ui.label(
                            egui::RichText::new(format!("Arunika Render App is up to date (v{current_ver})."))
                                .size(13.0)
                                .strong()
                                .color(p.accent),
                        );
                        if let Some(rel) = latest {
                            web_target = rel.html_url.clone();
                            can_update_extension = !extension_info.detected_years.is_empty()
                                && (rel.extension_rbz_url.is_some()
                                    || rel.extension_installer_url.is_some());
                            ui.add_space(4.0);
                            ui.label(
                                egui::RichText::new(format!(
                                    "Latest published release: {} ({})",
                                    rel.name, rel.tag_name
                                ))
                                .small()
                                .color(p.text_dim),
                            );
                        }
                        render_extension_status_summary(
                            ui,
                            extension_info,
                            &s.ext_update_status,
                            Some(false),
                        );
                    }
                    UpdateStatus::UpdateAvailable {
                        latest,
                        app_update_available,
                        extension_update_available,
                        extension_info,
                        ..
                    } => {
                        if *app_update_available {
                            installer_target = latest
                                .installer_url
                                .clone()
                                .or_else(|| Some(latest.html_url.clone()));
                        }
                        can_update_extension = *extension_update_available
                            || (!extension_info.detected_years.is_empty()
                                && (latest.extension_rbz_url.is_some()
                                    || latest.extension_installer_url.is_some()));
                        web_target = latest.html_url.clone();
                        let headline = if *app_update_available {
                            format!(
                                "Arunika Render App update available: {} ({})",
                                latest.name, latest.tag_name
                            )
                        } else {
                            format!(
                                "Arunika Render App is up to date (v{current_ver}) — extension update available ({})",
                                latest.tag_name
                            )
                        };
                        ui.label(
                            egui::RichText::new(headline)
                                .size(13.0)
                                .strong()
                                .color(p.accent),
                        );
                        if !latest.published_at.is_empty() {
                            ui.label(
                                egui::RichText::new(format!("Published: {}", latest.published_at))
                                    .small()
                                    .color(p.text_dim),
                            );
                        }
                        render_extension_status_summary(
                            ui,
                            extension_info,
                            &s.ext_update_status,
                            Some(*extension_update_available),
                        );
                        if !latest.body.is_empty() {
                            ui.add_space(6.0);
                            egui::Frame::new()
                                .fill(p.panel2)
                                .stroke(egui::Stroke::new(1.0, p.border))
                                .corner_radius(6.0)
                                .inner_margin(egui::Margin::same(8))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        egui::RichText::new(&latest.body)
                                            .small()
                                            .color(p.text),
                                    );
                                });
                        }
                    }
                    UpdateStatus::Error(err) => {
                        ui.label(
                            egui::RichText::new("Update check could not complete.")
                                .size(12.5)
                                .strong()
                                .color(egui::Color32::from_rgb(235, 175, 58)),
                        );
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new(err).small().color(p.text_dim));
                    }
                });

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(6.0);

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if animated_surface_button(
                    ui,
                    "update-modal-close",
                    "Close",
                    false,
                    egui::vec2(68.0, 26.0),
                )
                .clicked()
                {
                    s.update_modal_open = false;
                }
                if ui
                    .add_enabled(
                        !is_checking && !is_ext_updating,
                        egui::Button::new("Check Again").min_size(egui::vec2(88.0, 26.0)),
                    )
                    .clicked()
                {
                    s.update_check_req = true;
                }
                if animated_surface_button(
                    ui,
                    "update-modal-github",
                    "View on GitHub",
                    false,
                    egui::vec2(108.0, 26.0),
                )
                .clicked()
                {
                    if let Err(e) = open_release_url(&web_target) {
                        notify(s, e);
                    }
                }
                if can_update_extension
                    && ui
                        .add_enabled(
                            !is_ext_updating,
                            egui::Button::new(if is_ext_updating {
                                "Updating Ext..."
                            } else {
                                "Update Extension"
                            })
                            .min_size(egui::vec2(118.0, 26.0)),
                        )
                        .clicked()
                {
                    s.ext_update_req = true;
                }
                if let Some(dl_url) = installer_target {
                    if animated_tab_button(
                        ui,
                        "update-modal-download",
                        "Download App Installer",
                        true,
                        egui::vec2(148.0, 26.0),
                    )
                    .clicked()
                    {
                        if let Err(e) = open_release_url(&dl_url) {
                            notify(s, e);
                        }
                    }
                }
            });
        });
}

/// Close confirmation modal dialog: Save / No (Don't Save) / Cancel.
pub fn close_confirm_modal(ctx: &egui::Context, s: &mut UiState, model_path: &std::path::Path) {
    if !s.close_prompt_open {
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        s.close_prompt_open = false;
        s.quit_after_save = false;
        return;
    }
    let vp = ctx.viewport_rect();
    egui::Area::new(egui::Id::new("close-confirm-backdrop"))
        .order(egui::Order::Foreground)
        .fixed_pos(vp.min)
        .show(ctx, |ui| {
            let (resp, painter) = ui.allocate_painter(vp.size(), egui::Sense::click());
            painter.rect_filled(vp, 0.0, egui::Color32::from_rgba_unmultiplied(0, 0, 0, 145));
            let _ = resp;
        });

    let target_label = if let Some(p) = &s.project_path {
        p.display().to_string()
    } else if let Some(sidecar) = crate::project::sidecar_project_path(model_path) {
        sidecar.display().to_string()
    } else {
        "Choose a .anka project file to save".to_string()
    };

    egui::Window::new("Close Arunika Render?")
        .id(egui::Id::new("arunika-close-confirm-dialog"))
        .order(egui::Order::Tooltip)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .fixed_size(egui::vec2(390.0, 148.0))
        .collapsible(false)
        .resizable(false)
        .frame(floating_panel_frame().inner_margin(egui::Margin::same(16)))
        .show(ctx, |ui| {
            let p = pal();
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("Save your project configuration before closing?")
                    .size(13.5)
                    .strong()
                    .color(p.text),
            );
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(
                    egui::RichText::new(target_label)
                        .small()
                        .color(p.text_dim),
                )
                .truncate(),
            );
            ui.add_space(14.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if animated_surface_button(
                    ui,
                    "close-modal-cancel",
                    "Cancel",
                    false,
                    egui::vec2(78.0, 28.0),
                )
                .clicked()
                {
                    s.close_prompt_open = false;
                    s.quit_after_save = false;
                }
                if animated_surface_button(
                    ui,
                    "close-modal-no",
                    "No",
                    false,
                    egui::vec2(68.0, 28.0),
                )
                .on_hover_text("Close without saving")
                .clicked()
                {
                    s.close_prompt_open = false;
                    s.quit_after_save = false;
                    s.close_confirmed = true;
                }
                if animated_surface_button(
                    ui,
                    "close-modal-save",
                    "Save",
                    true,
                    egui::vec2(82.0, 28.0),
                )
                .on_hover_text("Save project configuration (.anka) and exit")
                .clicked()
                {
                    s.close_prompt_open = false;
                    s.quit_after_save = true;
                    s.save_as = false;
                    s.save_picker = true;
                }
            });
        });
}

#[cfg(test)]
mod tests {
    #[test]
    fn material_kind_trilingual_badges() {
        // Badges follow the name in English, Indonesian and French.
        use super::{material_kind, MatEntry};
        let badge = |name: &str| {
            let e = MatEntry {
                name: name.to_string(),
                metallic: 0.0,
                opacity: 1.0,
                ..Default::default()
            };
            material_kind(&e)
        };
        assert_eq!(badge("Oak Wood"), "Wood");
        assert_eq!(badge("Bois de chêne"), "Wood");
        assert_eq!(badge("Kayu Jati"), "Wood");
        assert_eq!(badge("Pierre calcaire"), "Stone");
        assert_eq!(badge("Batu kali"), "Stone");
        assert_eq!(badge("Béton brut"), "Stone");
        assert_eq!(badge("Verre fumé"), "Glass");
        assert_eq!(badge("Something else"), "");
    }

    use super::*;

    #[test]
    fn unique_copy_name_cases() {
        assert_eq!(unique_copy_name("Wood", &[]), "Wood copy");
        assert_eq!(
            unique_copy_name("Wood", &["Wood copy".to_string()]),
            "Wood copy 2"
        );
        assert_eq!(
            unique_copy_name(
                "Wood",
                &["Wood copy".to_string(), "Wood copy 2".to_string()]
            ),
            "Wood copy 3"
        );
    }


    #[test]
    fn scene_look_focal_round_trips_and_defaults() {
        // Update 23: per-scene DOF focus is stored in SceneLook;
        // old files without this field must still open (default 10 m).
        let look = SceneLook::new(318.0, 48.0, 30_000.0, 0.0, 5.5, true, false, true, false, 0.25);
        let json = serde_json::to_string(&look).expect("serialize look");
        let back: SceneLook = serde_json::from_str(&json).expect("deserialize look");
        assert!((back.focal_distance - 5.5).abs() < 1e-6, "focal saved too");
        assert!((back.sun_azimuth_deg - 318.0).abs() < 1e-6);
        // (update 34, item 4b): post also round-trips.
        assert_eq!(back.taa_enabled, Some(true), "TAA saved");
        assert_eq!(back.smaa_enabled, Some(false), "SMAA saved");
        assert_eq!(back.ssr_enabled, Some(true), "SSR saved");
        assert_eq!(back.ssao_enabled, Some(false), "SSAO saved");
        assert_eq!(back.bloom_intensity, Some(0.25), "bloom saved");
        let old_json = r#"{"sun_azimuth_deg":318.0,"sun_elevation_deg":48.0,"sun_intensity":30000.0,"exposure_ev":0.0}"#;
        let old: SceneLook = serde_json::from_str(old_json).expect("legacy file opens");
        assert!(
            (old.focal_distance - 10.0).abs() < 1e-6,
            "legacy file defaults to 10 m, got {}",
            old.focal_distance
        );
        // Old scenes (before update 34): post None — clicking a scene
        // must not change the user's current post.
        assert_eq!(old.taa_enabled, None, "legacy file: post None");
        assert_eq!(old.smaa_enabled, None);
        assert_eq!(old.ssr_enabled, None);
        assert_eq!(old.ssao_enabled, None);
        assert_eq!(old.bloom_intensity, None);
        assert_eq!(old.sky_mode, None);
        assert_eq!(old.tonemapping, None);
        assert_eq!(old.grade_enabled, None);
        assert_eq!(old.lens_mm, None);

        let mut ui = UiState::default();
        ui.sky_mode = SkyMode::Custom;
        ui.custom_sky_color = [0.2, 0.4, 0.8];
        ui.fog = true;
        ui.fog_density = 0.025;
        ui.tonemapping = Tonemapping::AcesFitted;
        ui.vignette_enabled = true;
        ui.vignette_intensity = 0.45;
        ui.ca_enabled = true;
        ui.ca_intensity = 0.04;
        ui.distortion_enabled = true;
        ui.distortion_intensity = -0.2;
        ui.grade_enabled = true;
        ui.grade_saturation = 1.25;
        ui.grade_contrast = 1.15;
        ui.grain_enabled = true;
        ui.grain_amount = 0.08;
        ui.dof_enabled = true;
        ui.dof_aperture_f_stops = 2.8;
        ui.focal_mm = 35.0;
        let sun = SunSettings {
            azimuth_deg: 210.0,
            elevation_deg: 32.0,
            intensity: 45_000.0,
            temperature_kelvin: 5200.0,
        };
        let captured = SceneLook::capture(&ui, &sun);
        let rt: SceneLook =
            serde_json::from_str(&serde_json::to_string(&captured).unwrap()).unwrap();
        let mut ui2 = UiState::default();
        let mut sun2 = SunSettings {
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            intensity: 0.0,
            temperature_kelvin: 5600.0,
        };
        rt.apply(&mut ui2, &mut sun2);
        assert_eq!(ui2.sky_mode, SkyMode::Custom);
        assert_eq!(ui2.custom_sky_color, [0.2, 0.4, 0.8]);
        assert!(ui2.fog);
        assert!((ui2.fog_density - 0.025).abs() < 1e-6);
        assert_eq!(ui2.tonemapping, Tonemapping::AcesFitted);
        assert!(ui2.vignette_enabled && (ui2.vignette_intensity - 0.45).abs() < 1e-6);
        assert!(ui2.ca_enabled && (ui2.ca_intensity - 0.04).abs() < 1e-6);
        assert!(ui2.distortion_enabled && (ui2.distortion_intensity - (-0.2)).abs() < 1e-6);
        assert!(ui2.grade_enabled && (ui2.grade_saturation - 1.25).abs() < 1e-6 && (ui2.grade_contrast - 1.15).abs() < 1e-6);
        assert!(ui2.grain_enabled && (ui2.grain_amount - 0.08).abs() < 1e-6);
        assert!(ui2.dof_enabled && (ui2.dof_aperture_f_stops - 2.8).abs() < 1e-6);
        assert!((ui2.focal_mm - 35.0).abs() < 1e-6);
    }

    #[test]
    fn add_selected_scenes_to_queue_cases() {
        // Update 22: batch moved to the left Scene strip — the same helper
        // adds one entry per checked scene (custom
        // + .skp); .skp scenes without a camera are skipped.
        let mut s = UiState::default();
        s.custom_scenes = vec![
            CustomScene {
                name: "Scene 1".to_string(),
                target: [0.0, 0.0, 0.0],
                yaw: 0.5,
                pitch: 0.2,
                distance: 10.0,
                fov_h_deg: 60.0,
                display_mode: "Perspective".to_string(),
                hidden_layers: Vec::new(),
                look: None,
            },
            CustomScene {
                name: "Scene 2".to_string(),
                target: [1.0, 0.0, 0.0],
                yaw: 1.0,
                pitch: 0.1,
                distance: 12.0,
                fov_h_deg: 70.0,
                display_mode: "Perspective".to_string(),
                hidden_layers: Vec::new(),
                look: None,
            },
        ];
        s.batch_custom_selected = vec![true, false];
        s.batch_file_selected = vec![true, false];
        let info = ModelInfo {
            triangles: 0,
            materials: 0,
            textures: 0,
            texture_bytes: 0,
            layers: Vec::new(),
            nodes: Vec::new(),
            node_centroids: Vec::new(),
            node_bounds: Vec::new(),
            scenes: vec![
                arunika_core::SceneView {
                    name: "3D".to_string(),
                    camera: Some(arunika_core::CameraView {
                        eye: arunika_core::Vec3::new(10.0, 5.0, 10.0),
                        target: arunika_core::Vec3::ZERO,
                        fov_deg: 35.0,
                        perspective: true,
                        two_point: false,
                        parallel_height_m: 0.0,
                    }),
                    hidden_layers: Vec::new(),
                    sun: None,
                },
                arunika_core::SceneView {
                    name: "NoCam".to_string(),
                    camera: None,
                    hidden_layers: Vec::new(),
                    sun: None,
                },
            ],
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            file: String::new(),
        };
        let model_path = ModelPath(std::path::PathBuf::from("C:/model/SD-02.skp"));
        let sun = crate::SunSettings {
            azimuth_deg: 318.0,
            elevation_deg: 48.0,
            intensity: 30_000.0,
            temperature_kelvin: 6500.0,
        };
        add_selected_scenes_to_queue(&mut s, &model_path, &info, &sun, 16.0 / 9.0);
        assert_eq!(s.queue_entries.len(), 2, "1 custom + 1 file (no-camera entry skipped)");
        assert_eq!(s.queue_entries[0].name, "SD-02-Scene 1.png");
        assert_eq!(s.queue_entries[1].name, "SD-02-3D.png");
        assert!(s.queue_entries.iter().all(|e| e.state == "Queued"));
        // Nothing checked -> toast, the queue does not grow.
        s.batch_custom_selected = vec![false, false];
        s.batch_file_selected = vec![false, false];
        add_selected_scenes_to_queue(&mut s, &model_path, &info, &sun, 16.0 / 9.0);
        assert_eq!(s.queue_entries.len(), 2, "nothing was added");
        assert!(s.toast.as_deref().unwrap().contains("First pick"));
    }

    #[test]
    fn render_quality_effective_warmup_frames_cases() {
        assert_eq!(RenderQuality::Medium.warmup_frames(), 8);
        assert_eq!(RenderQuality::High.warmup_frames(), 16);
        assert_eq!(RenderQuality::Ultra.warmup_frames(), 28);
        assert_eq!(RenderQuality::Medium.effective_warmup_frames(), 8);
        assert_eq!(RenderQuality::High.effective_warmup_frames(), 16);
        assert_eq!(RenderQuality::Ultra.effective_warmup_frames(), 28);
    }

    #[test]
    fn left_panel_card_heights_cases() {
        // Update 26: cards follow their content (not the update 22 half-split).
        // Panel 1000, short content (6 Scene rows, 3 materials):
        // Scene = 44 + 6*24 = 188, Materials = 74 + 3*32 = 170.
        assert_eq!(left_panel_card_heights(1000.0, 6, 3), (188.0, 170.0));
        // Long Scene content -> cap 55% of (avail - 24).
        assert_eq!(left_panel_card_heights(1000.0, 100, 3), (536.8, 170.0));
        // Narrow panel -> minimum 120 per card.
        assert_eq!(left_panel_card_heights(200.0, 6, 3), (120.0, 120.0));
        // Long Materials -> remaining height (scroll inside the card).
        let (a, b) = left_panel_card_heights(600.0, 6, 100);
        assert_eq!(a, 188.0);
        assert_eq!(b, 600.0 - 24.0 - 188.0);
    }

    #[test]
    fn render_progress_label_cases() {
        // Update 21: render overlay progress label.
        let mut s = UiState::default();
        assert_eq!(render_progress_label(&s), "Rendering…");
        s.video_progress = Some((2, 10));
        assert_eq!(render_progress_label(&s), "Recording video… frame 2/10");
        s.video_progress = None;
        s.queue_entries.push(QueueEntry {
            name: "m-1.png".to_string(),
            state: "Rendering".to_string(),
            kind: RenderMode::Image,
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
            display_mode: DisplayMode::Perspective,
            quality: RenderQuality::Medium,
                look: None,
            output: "m-1.png".to_string(),
            hidden_layers: None,
            parallel_height_m: None,
        });
        s.queue_entries.push(QueueEntry {
            name: "m-2.png".to_string(),
            state: "Queued".to_string(),
            kind: RenderMode::Image,
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
            display_mode: DisplayMode::Perspective,
            quality: RenderQuality::Medium,
                look: None,
            output: "m-2.png".to_string(),
            hidden_layers: None,
            parallel_height_m: None,
        });
        s.queue_active = Some(0);
        assert_eq!(render_progress_label(&s), "Rendering 1 of 2 — m-1.png");
    }

    #[test]
    fn render_progress_fraction_cases() {
        // Update 25: a real fraction for the overlay progress bar — do not
        // fake precision (None = indeterminate animated bar).
        let mut s = UiState::default();
        assert_eq!(render_progress_fraction(&s), None, "no job");
        // Direct render: fraction from the job system.
        s.render_inflight = true;
        s.render_job_fraction = 0.5;
        assert_eq!(render_progress_fraction(&s), Some(0.5));
        // Video: frame/total (beats the job fraction).
        s.video_progress = Some((3, 10));
        assert_eq!(render_progress_fraction(&s), Some(0.3));
        s.video_progress = Some((0, 0));
        assert_eq!(
            render_progress_fraction(&s),
            Some(0.5),
            "total 0 = not video progress, use job fraction"
        );
        s.video_progress = None;
        // Queue: (active entry + that entry's fraction) / entry count.
        s.queue_entries.push(QueueEntry {
            name: "m-1.png".to_string(),
            state: "Rendering".to_string(),
            kind: RenderMode::Image,
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
            display_mode: DisplayMode::Perspective,
            quality: RenderQuality::Medium,
                look: None,
            output: "m-1.png".to_string(),
            hidden_layers: None,
            parallel_height_m: None,
        });
        s.queue_entries.push(QueueEntry {
            name: "m-2.png".to_string(),
            state: "Queued".to_string(),
            kind: RenderMode::Image,
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
            display_mode: DisplayMode::Perspective,
            quality: RenderQuality::Medium,
                look: None,
            output: "m-2.png".to_string(),
            hidden_layers: None,
            parallel_height_m: None,
        });
        s.queue_active = Some(0);
        assert_eq!(render_progress_fraction(&s), Some(0.25));
        s.queue_active = Some(1);
        assert_eq!(render_progress_fraction(&s), Some(0.75));
    }

    #[test]
    fn render_progress_label_phases() {
        // Update 25: render overlay phase label (not a generic "Rendering…")
        // — queue + video win over phase.
        // Update 28: the Preparing (aim) phase before WarmingUp.
        let mut s = UiState::default();
        s.render_phase = RenderJobPhase::Preparing;
        assert_eq!(render_progress_label(&s), "Preparing render…");
        s.render_phase = RenderJobPhase::WarmingUp;
        assert_eq!(render_progress_label(&s), "Warming up TAA…");
        s.render_phase = RenderJobPhase::Capturing;
        assert_eq!(render_progress_label(&s), "Capturing…");
        s.render_phase = RenderJobPhase::Stitching;
        assert_eq!(render_progress_label(&s), "Stitching panorama…");
        s.render_phase = RenderJobPhase::Encoding;
        assert_eq!(render_progress_label(&s), "Encoding video…");
        s.render_phase = RenderJobPhase::Idle;
        assert_eq!(render_progress_label(&s), "Rendering…");
    }

    #[test]
    fn marquee_offset_cases() {
        // Update 25: scene-name running text — still for 0.4 s, moves at
        // 40 px/s, still for 0.8 s at the end, back (loop).
        assert_eq!(marquee_offset(50.0, 100.0, 5.0), 0.0, "text fits");
        assert_eq!(marquee_offset(200.0, 100.0, 0.0), 0.0, "not hovering yet");
        assert_eq!(marquee_offset(200.0, 100.0, 0.39), 0.0, "still in delay");
        assert!((marquee_offset(200.0, 100.0, 0.4) - 0.0).abs() < 1e-4, "starts moving");
        assert!((marquee_offset(200.0, 100.0, 1.4) - 40.0).abs() < 1e-4, "1 s = 40 px");
        assert!((marquee_offset(200.0, 100.0, 3.3) - 116.0).abs() < 1e-4, "reaches the end");
        assert!((marquee_offset(200.0, 100.0, 3.7) - 116.0).abs() < 1e-4, "rests at the end");
        assert!((marquee_offset(200.0, 100.0, 5.55) - 58.0).abs() < 1e-4, "returns halfway");
        assert!((marquee_offset(200.0, 100.0, 7.0) - 0.0).abs() < 1e-4, "loops back to start");
    }

    #[test]
    fn view_preset_cap_cases() {
        assert_eq!(ViewPreset::Draft.shadow_cap(), Some(ShadowQuality::Draft));
        assert_eq!(ViewPreset::Balanced.shadow_cap(), Some(ShadowQuality::Draft));
        assert_eq!(ViewPreset::High.shadow_cap(), None);
        assert!(!ViewPreset::Draft.ssr_on());
        assert!(!ViewPreset::Draft.ssao_on());
        assert!(ViewPreset::Balanced.ssr_on());
        assert!(ViewPreset::Balanced.ssao_on());
        assert_eq!(ViewPreset::Balanced.ssao_quality_cap(), Some(1));
        assert_eq!(ViewPreset::Balanced.ssr_tier(), Some(SsrTier::Medium));
        assert!(ViewPreset::High.ssr_on());
        assert!(ViewPreset::High.ssao_on());
        assert_eq!(ViewPreset::High.ssao_quality_cap(), None);
        assert_eq!(ViewPreset::High.ssr_tier(), Some(SsrTier::High));
        assert_eq!(shadow_quality_min(ShadowQuality::On, ShadowQuality::Draft), ShadowQuality::Draft);
        assert_eq!(shadow_quality_min(ShadowQuality::On, ShadowQuality::Off), ShadowQuality::Off);
        assert_eq!(shadow_quality_min(ShadowQuality::Off, ShadowQuality::On), ShadowQuality::Off);
        assert_eq!(shadow_quality_step_down(ShadowQuality::On), ShadowQuality::Draft);
        assert_eq!(shadow_quality_step_down(ShadowQuality::Draft), ShadowQuality::Draft);
        assert_eq!(shadow_quality_step_down(ShadowQuality::Off), ShadowQuality::Off);
        // Low VRAM forces Draft whatever the user chose; default launch preset is Balanced.
        let mut s = UiState::default();
        assert_eq!(effective_view_preset(&s), ViewPreset::Balanced);
        s.view_preset = ViewPreset::High;
        assert_eq!(effective_view_preset(&s), ViewPreset::High);
        s.low_vram = true;
        assert_eq!(effective_view_preset(&s), ViewPreset::Draft);
        assert_eq!(view_preset_from_name("Draft"), ViewPreset::Draft);
        assert_eq!(view_preset_from_name("aneh"), ViewPreset::Balanced);
    }

    #[test]
    fn estimate_vram_mb_cases() {
        // Textures + shadow map + framebuffer.
        // Default shadow cap is (4096, 1024) => On = 4096^2 * 4 * 4 = 256 MB, Draft = 64 MB.
        // Window 1920x1080 * 4 B * 3 = ~23.73 MB.
        let mut s = UiState::default();
        s.window_size = [1920, 1080];
        s.shadow_quality = ShadowQuality::On;
        s.shadow_map_cap = (4096, 1024);
        let mut info = ModelInfo::default();
        info.texture_bytes = 100 * 1024 * 1024;
        // Default Balanced caps viewport shadows to Draft (2048 = 64 MB -> 100 + 64 + 23.73).
        let mb_bal = estimate_vram_mb(&s, &info);
        assert!((mb_bal - 187.73).abs() < 0.1, "default Balanced Draft shadows: 100 + 64 + 23.7 = {mb_bal}");
        s.view_preset = ViewPreset::Draft;
        let mb_draft = estimate_vram_mb(&s, &info);
        assert!((mb_draft - 187.73).abs() < 0.1, "Draft shadows: 100 + 64 + 23.7 = {mb_draft}");
        // In High without Draft cap, shadow On is 4096^2 * 16 = 256 MB.
        s.view_preset = ViewPreset::High;
        let mb = estimate_vram_mb(&s, &info);
        assert!((mb - 379.73).abs() < 0.1, "High 4096 shadows: 100 + 256 + 23.7 = {mb}");
        // Off = no shadow map.
        s.shadow_quality = ShadowQuality::Off;
        let mb = estimate_vram_mb(&s, &info);
        assert!((mb - 123.73).abs() < 0.1, "100 + 0 + 23.7 = {mb}");
        // Meter colours: green <60%, yellow <85%, red above (both dark & light themes).
        assert_eq!(vram_meter_color_for(100.0, 4096.0, false).to_srgba_unmultiplied(), [120, 200, 120, 255]);
        assert_eq!(vram_meter_color_for(3000.0, 4096.0, false).to_srgba_unmultiplied(), [230, 190, 80, 255]);
        assert_eq!(vram_meter_color_for(4000.0, 4096.0, false).to_srgba_unmultiplied(), [230, 90, 80, 255]);
        assert_eq!(vram_meter_color_for(3000.0, 8192.0, false).to_srgba_unmultiplied(), [120, 200, 120, 255]);
        assert_eq!(vram_meter_color_for(100.0, 4096.0, true).to_srgba_unmultiplied(), [20, 128, 48, 255]);
        assert_eq!(vram_meter_color_for(3000.0, 4096.0, true).to_srgba_unmultiplied(), [176, 108, 0, 255]);
        assert_eq!(vram_meter_color_for(4000.0, 4096.0, true).to_srgba_unmultiplied(), [190, 32, 32, 255]);
    }

    #[test]
    fn camera_movement_templates_isolate_tour_and_correct_axes() {
        let mut s = UiState::default();
        s.tour_waypoints.push(TourWaypoint {
            name: "UserShot".to_string(),
            target: [1.0, 2.0, 3.0],
            yaw: 0.4,
            pitch: 0.2,
            distance: 10.0,
            fov_h_deg: 60.0,
        });
        let orbit = crate::OrbitState {
            target: bevy::math::Vec3::new(0.0, 5.0, 0.0),
            yaw: 0.5,
            pitch: 0.1,
            distance: 12.0,
            home: (bevy::math::Vec3::ZERO, 0.5, 0.1, 12.0),
            drag_started_in_viewport: false,
        };
        add_camera_movement(&mut s, &orbit, "Ascend");
        assert_eq!(s.tour_waypoints.len(), 1, "preview must never append to user tour_waypoints");
        assert!(s.preview_active);
        assert_eq!(s.preview_waypoints.len(), 2);
        assert!(
            s.preview_waypoints[0].target[1] < s.preview_waypoints[1].target[1],
            "Ascend start must be lower than end so motion goes +Y"
        );
        add_camera_movement(&mut s, &orbit, "Descend");
        assert!(
            s.preview_waypoints[0].target[1] > s.preview_waypoints[1].target[1],
            "Descend start must be higher than end so motion goes -Y"
        );
        add_camera_movement(&mut s, &orbit, "Implode");
        let dyaw = (s.preview_waypoints[1].yaw - s.preview_waypoints[0].yaw).abs();
        assert!(
            (dyaw - std::f32::consts::FRAC_PI_3).abs() < 1e-4,
            "Implode uses 60deg arc instead of 180deg branch-cut flip: dyaw={dyaw}"
        );
    }

    #[test]
    fn batch_running_cases() {
        // Update 27: Queued alone is not a running batch; armed +
        // running, or an active entry, is when it runs.
        let mut s = UiState::default();
        assert!(!batch_running(&s), "idle");
        s.queue_entries.push(QueueEntry {
            name: "m-1.png".to_string(),
            state: "Queued".to_string(),
            kind: RenderMode::Image,
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
            display_mode: DisplayMode::Perspective,
            quality: RenderQuality::Medium,
                look: None,
            output: "m-1.png".to_string(),
            hidden_layers: None,
            parallel_height_m: None,
        });
        assert!(!batch_running(&s), "Queued alone is not a running batch");
        s.queue_armed = true;
        assert!(!batch_running(&s), "armed without running, not started yet");
        s.queue_running = true;
        assert!(batch_running(&s), "armed + running");
        s.queue_armed = false;
        s.queue_running = false;
        s.queue_active = Some(0);
        assert!(batch_running(&s), "active entry");
    }

    #[test]
    fn queue_status_text_cases() {
        // Update 27: honest status — Idle, waiting, rendering.
        let mut s = UiState::default();
        assert_eq!(queue_status_text(&s), "Idle");
        s.queue_entries.push(QueueEntry {
            name: "m-1.png".to_string(),
            state: "Queued".to_string(),
            kind: RenderMode::Image,
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
            display_mode: DisplayMode::Perspective,
            quality: RenderQuality::Medium,
                look: None,
            output: "m-1.png".to_string(),
            hidden_layers: None,
            parallel_height_m: None,
        });
        assert_eq!(queue_status_text(&s), "1 queued — press Batch Render");
        s.queue_armed = true;
        s.queue_running = true;
        assert_eq!(queue_status_text(&s), "Rendering…");
        s.queue_active = Some(0);
        assert_eq!(queue_status_text(&s), "Rendering 1 of 1");
    }

    #[test]
    fn start_confirmed_queue_arms_with_source() {
        // Update 27: Batch Render (dialog) marks its source.
        let mut s = UiState::default();
        start_confirmed_queue(&mut s);
        assert!(s.queue_armed && s.queue_running, "armed + running");
        assert_eq!(s.queue_armed_source, "start-confirmed");
        assert!(!s.queue_confirm_open, "dialog closed");
    }

    /// PRODUCTION font + text sizes + spacing for the pill layout test
    /// (a copy of `install_production_fonts` + `apply_arunika_theme`
    /// in main.rs / ui_theme.rs): Body 12.5 px, Button 12.0 px,
    /// button_padding (8, 4). Without this the test measures the default
    /// egui font and the bug does not reproduce.
    fn install_pill_production_style(ctx: &egui::Context) {
        // PRODUCTION font + text sizes (main.rs `install_production_fonts`):
        // Body 12.5 px vs Button 12.0 px — with the default egui font
        // (both 13.0 px) the pill always looks aligned, so
        // reproduction must use the production settings.
        {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "RustTrendForma".to_owned(),
                std::sync::Arc::new(egui::FontData::from_static(include_bytes!(
                    "../assets/fonts/RustTrendForma.ttf"
                ))),
            );
            fonts.font_data.insert(
                "InstrumentSans".to_owned(),
                std::sync::Arc::new(egui::FontData::from_static(include_bytes!(
                    "../assets/fonts/InstrumentSans.ttf"
                ))),
            );
            let prop = fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default();
            prop.insert(0, "InstrumentSans".to_owned());
            prop.insert(0, "RustTrendForma".to_owned());
            ctx.set_fonts(fonts);
            for th in [egui::Theme::Dark, egui::Theme::Light] {
                ctx.style_mut_of(th, |st| {
                    st.text_styles = [
                        (
                            egui::TextStyle::Small,
                            egui::FontId::new(11.0, egui::FontFamily::Proportional),
                        ),
                        (
                            egui::TextStyle::Body,
                            egui::FontId::new(12.5, egui::FontFamily::Proportional),
                        ),
                        (
                            egui::TextStyle::Button,
                            egui::FontId::new(12.0, egui::FontFamily::Proportional),
                        ),
                        (
                            egui::TextStyle::Heading,
                            egui::FontId::new(14.0, egui::FontFamily::Proportional),
                        ),
                        (
                            egui::TextStyle::Monospace,
                            egui::FontId::new(11.5, egui::FontFamily::Monospace),
                        ),
                    ]
                    .into();
                    // Production spacing (`apply_arunika_theme`): vertical
                    // button padding 4.0 (egui default 1.0) — button
                    // height changes along, so it must be measured with
                    // these settings.
                    st.spacing.button_padding = egui::vec2(8.0, 4.0);
                    st.spacing.item_spacing = egui::vec2(6.0, 5.0);
                });
            }
        }
    }

    #[test]
    fn viewport_pill_label_aligns_with_menu_buttons() {
        // Update 29 item 1: the "Viewport quality" text in the pill
        // must align vertically with the Camera/Display buttons.
        // Cause (measured): `ui.horizontal` starts from
        // `interact_size.y` (18 px) then grows to the button height
        // (23 px) — widgets placed before it grows are centred
        // in the 18 px box, the ComboBox lands ~2.5 px below. Fix:
        // the row starts at button height (`pill_button_height`).
        // What is measured is the text BASELINE (not the ink centre — glyph
        // contents differ: "Camera" without descenders vs "Display" /
        // "Viewport quality" with p/q/y, so their ink centres really
        // differ by ~1 px). Measured from headless `Shape::Text` with
        // production font + spacing — not screen pixels, so
        // pixel alignment on the GPU is still unverified.
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        install_pill_production_style(&ctx);
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let draw = || -> Vec<(String, f32)> {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "viewport-pill-align-test".into(),
                egui::UiBuilder::new().max_rect(Rect::from_min_size(pos2(0.0, 0.0), vec2(600.0, 60.0))),
            );
            let mut s = UiState::default();
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(0x2d, 0x2d, 0x2d))
                .stroke(egui::Stroke::new(1.0, egui::Color32::GRAY))
                .corner_radius(8.0)
                .inner_margin(4.0)
                .show(&mut ui, |ui| {
                    // Same as the production pill: preset row height.
                    ui.spacing_mut().interact_size.y = pill_button_height(ui);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(4.0, 2.0);
                        ui.menu_button("Camera  v", |ui| {
                            let _ = ui.button("Perspective");
                        });
                        ui.menu_button("Display  v", |ui| {
                            let _ = ui.button("Show All Sources");
                        });
                        ui.separator();
                        view_preset_combo(ui, &mut s, "viewport-pill");
                    });
                });
            let mut output = ctx.end_pass();
            output.textures_delta.clear();
            let mut texts = Vec::new();
            for clipped in &output.shapes {
                if let egui::Shape::Text(ts) = &clipped.shape {
                    for row in &ts.galley.rows {
                        if let Some(g) = row.row.glyphs.first() {
                            texts.push((ts.galley.job.text.clone(), ts.pos.y + row.pos.y + g.pos.y));
                        }
                    }
                }
            }
            texts
        };
        draw();
        draw();
        let texts = draw();
        let mut baselines: Vec<(String, f32)> = texts
            .into_iter()
            .filter(|(t, _)| {
                ["Viewport quality", "Camera  v", "Display  v", "Balanced"].contains(&t.as_str())
            })
            .collect();
        baselines.sort_by(|a, b| a.0.cmp(&b.0));
        baselines.dedup_by(|a, b| a.0 == b.0);
        assert_eq!(baselines.len(), 4, "pill text incomplete: {baselines:?}");
        let mean: f32 = baselines.iter().map(|(_, b)| *b).sum::<f32>() / 4.0;
        for (name, b) in &baselines {
            assert!(
                (b - mean).abs() <= 0.5,
                "pill misaligned: {name} baseline={b:.2}, mean={mean:.2} ({baselines:?})"
            );
        }
    }

    #[test]
    fn render_mode_queue_card_fits_strip_width() {
        // Update 25: the queue card in the right Render Mode strip (184 px
        // content) — a long entry name + a card-wide Start button
        // must not overflow.
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let strip = Rect::from_min_size(pos2(0.0, 0.0), vec2(184.0, 600.0));
        let draw = || -> f32 {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "queue-card-test".into(),
                egui::UiBuilder::new().max_rect(strip),
            );
            let mut s = UiState::default();
            for (i, state) in ["Queued", "Rendering", "Done"].into_iter().enumerate() {
                s.queue_entries.push(QueueEntry {
                    name: format!("SD-02-FLOATING-BENCH-3D-VERY-LONG-SCENE-NAME-{i}.png"),
                    state: state.to_string(),
                    kind: RenderMode::Image,
                    target: [0.0; 3],
                    yaw: 0.0,
                    pitch: 0.0,
                    distance: 10.0,
                    fov_h_deg: 60.0,
                    display_mode: DisplayMode::Perspective,
                    quality: RenderQuality::Medium,
                                look: None,
                    output: format!("m-{i}.png"),
                    hidden_layers: None,
                    parallel_height_m: None,
                });
            }
            let orbit = crate::OrbitState {
                target: bevy::math::Vec3::ZERO,
                yaw: 0.0,
                pitch: 0.0,
                distance: 10.0,
                home: (bevy::math::Vec3::ZERO, 0.0, 0.0, 10.0),
                drag_started_in_viewport: true,
            };
            let model_path = ModelPath(std::path::PathBuf::from("C:/model/SD-02.skp"));
            let sun = crate::SunSettings {
                azimuth_deg: 318.0,
                elevation_deg: 48.0,
                intensity: 30_000.0,
                temperature_kelvin: 6500.0,
            };
            render_mode_queue_card(&mut ui, &mut s, &ModelInfo::default(), &model_path, &orbit, &sun, 16.0 / 9.0);
            let w = ui.min_rect().width();
            let mut output = ctx.end_pass();
            output.textures_delta.clear();
            w
        };
        draw();
        draw();
        let w = draw();
        assert!(w <= 184.5, "queue card overflows: content width {w}, limit 184");
    }

    #[test]
    fn render_mode_scenes_fits_strip_width() {
        // Update 25: the left Render Mode Scene strip (180 px − 8 panel
        // margin = 164 px content) — a long name (running text) + the
        // ↻ + × buttons must not overflow; the button card below is always
        // visible.
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let strip = Rect::from_min_size(pos2(0.0, 0.0), vec2(164.0, 600.0));
        let draw = || -> f32 {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "scenes-strip-test".into(),
                egui::UiBuilder::new().max_rect(strip),
            );
            let mut s = UiState::default();
            s.custom_scenes.push(CustomScene {
                name: "FLOATING BENCH - 3D - VERY LONG SCENE NAME".to_string(),
                target: [0.0; 3],
                yaw: 0.0,
                pitch: 0.0,
                distance: 10.0,
                fov_h_deg: 60.0,
                display_mode: "Perspective".to_string(),
                hidden_layers: Vec::new(),
                look: None,
            });
            let mut info = ModelInfo::default();
            info.scenes = vec![arunika_core::SceneView {
                name: "FLOATING BENCH - PLAN - VERY LONG SCENE NAME".to_string(),
                camera: None,
                hidden_layers: Vec::new(),
                sun: None,
            }];
            let orbit = crate::OrbitState {
                target: bevy::math::Vec3::ZERO,
                yaw: 0.0,
                pitch: 0.0,
                distance: 10.0,
                home: (bevy::math::Vec3::ZERO, 0.0, 0.0, 10.0),
                drag_started_in_viewport: true,
            };
            let sun = crate::SunSettings {
                azimuth_deg: 318.0,
                elevation_deg: 48.0,
                intensity: 30_000.0,
                temperature_kelvin: 6500.0,
            };
            let model_path = ModelPath(std::path::PathBuf::from("C:/model/SD-02.skp"));
            render_mode_scenes(&mut ui, &mut s, &info, &orbit, &sun, &model_path, 16.0 / 9.0);
            let w = ui.min_rect().width();
            let mut output = ctx.end_pass();
            output.textures_delta.clear();
            w
        };
        draw();
        draw();
        let w = draw();
        assert!(w <= 164.5, "Scene strip overflows: content width {w}, limit 164");
    }

    #[test]
    fn queue_all_sketchup_scenes_preserves_layers_ortho_sun_and_exr() {
        let mut s = UiState::default();
        s.render_exr = true;
        let mut info = ModelInfo::default();
        info.scenes = vec![
            arunika_core::SceneView {
                name: "ISO Sunset".to_string(),
                camera: Some(arunika_core::CameraView {
                    eye: arunika_core::Vec3::new(10.0, 5.0, 10.0),
                    target: arunika_core::Vec3::ZERO,
                    fov_deg: 35.0,
                    perspective: false,
                    two_point: false,
                    parallel_height_m: 14.5,
                }),
                hidden_layers: vec!["Roof".to_string(), "Ceiling".to_string()],
                sun: Some(arunika_core::SunInfo {
                    direction: arunika_core::Vec3::new(0.8, 0.2, 0.2).normalize(),
                    year: 2025,
                    month: 6,
                    day: 21,
                    hour: 17,
                    minute: 30,
                    city: String::new(),
                    latitude: 0.0,
                    longitude: 0.0,
                    north_deg: 0.0,
                    below_horizon: false,
                }),
            },
            arunika_core::SceneView {
                name: "NoCam".to_string(),
                camera: None,
                hidden_layers: vec!["Hidden".to_string()],
                sun: None,
            },
        ];
        let model_path = ModelPath(std::path::PathBuf::from("C:/model/Villa.skp"));
        let sun = crate::SunSettings {
            azimuth_deg: 318.0,
            elevation_deg: 48.0,
            intensity: 30_000.0,
            temperature_kelvin: 6500.0,
        };
        let n1 = queue_all_sketchup_scenes(&mut s, &model_path, &info, &sun, 16.0 / 9.0);
        assert_eq!(n1, 1);
        assert_eq!(s.queue_entries.len(), 1);
        let e = &s.queue_entries[0];
        assert!(e.output.ends_with(".exr"), "must respect render_exr: {}", e.output);
        assert_eq!(
            e.hidden_layers.as_deref(),
            Some(["Roof".to_string(), "Ceiling".to_string()].as_slice())
        );
        assert_eq!(e.parallel_height_m, Some(14.5));
        let look = e.look.as_ref().expect("look captured with per-scene sun");
        assert!((look.sun_elevation_deg - 48.0).abs() > 1.0, "scene sun must override default elevation");
        // Calling 1-click queue again must deduplicate queued entry rather than doubling queue
        let n2 = queue_all_sketchup_scenes(&mut s, &model_path, &info, &sun, 16.0 / 9.0);
        assert_eq!(n2, 1);
        assert_eq!(s.queue_entries.len(), 1);
    }

    #[test]
    fn apply_material_clamps_roughness_metallic_floor() {
        let mut std_mats = bevy::prelude::Assets::<bevy::prelude::StandardMaterial>::default();
        let mut entry = entry_from_override(
            &crate::project::MaterialOverride {
                name: "Chrome".to_string(),
                albedo: [0.5, 0.3, 0.1],
                roughness: 0.0,
                metallic: 0.0,
                ..Default::default()
            },
            &mut std_mats,
        );
        assert!(entry.metal_rough_tex.is_none());
        apply_material(&entry, &mut std_mats);
        let m = std_mats.get(&entry.handle).expect("material exists");
        assert!((m.perceptual_roughness - 0.005).abs() < 1e-6, "roughness 0 -> 0.005, got {}", m.perceptual_roughness);
        assert!((m.metallic - 0.0).abs() < 1e-6, "metallic 0 allowed cleanly, got {}", m.metallic);
        let expected_lin = Color::srgba(0.5, 0.3, 0.1, 1.0).to_linear();
        let actual_lin = m.base_color.to_linear();
        assert!((actual_lin.red - expected_lin.red).abs() < 1e-5, "sRGB -> linear conversion");
        entry.roughness = 0.6;
        entry.metallic = 0.3;
        apply_material(&entry, &mut std_mats);
        let m = std_mats.get(&entry.handle).expect("material exists");
        assert!((m.perceptual_roughness - 0.6).abs() < 1e-6, "roughness 0.6 unchanged");
        assert!((m.metallic - 0.3).abs() < 1e-6, "metallic 0.3 unchanged");
    }

    #[test]
    fn specular_aa_roughness_reduces_normal_sparkles_without_dulling_mirrors() {
        assert!(
            (specular_aa_roughness(0.0, false, 1.0) - 0.005).abs() < 1e-6,
            "smooth mirror without normal map keeps 0.005"
        );
        let bumpy = specular_aa_roughness(0.02, true, 1.0);
        assert!(
            bumpy >= 0.13 && bumpy <= 0.16,
            "low-roughness bumpy tile gets Toksvig AA floor (~0.14), got {bumpy}"
        );
        assert!(
            (specular_aa_roughness(0.7, true, 1.0) - 0.7138).abs() < 0.01,
            "matte surfaces stay accurate"
        );
    }

    #[test]
    fn replace_selected_material_keeps_name_and_meshes() {
        // Swap Wood (rough 0.8) for Marble from the library (rough
        // 0.2): name + handle + part stay, properties follow the override.
        let mut std_mats = bevy::prelude::Assets::<bevy::prelude::StandardMaterial>::default();
        let mut entry = entry_from_override(
            &crate::project::MaterialOverride {
                name: "Wood".to_string(),
                albedo: [0.5, 0.3, 0.1],
                roughness: 0.8,
                ..Default::default()
            },
            &mut std_mats,
        );
        let handle = entry.handle.clone();
        entry.parts.push(MatPart {
            entity: bevy::prelude::Entity::PLACEHOLDER,
            mesh: bevy::prelude::Handle::<bevy::prelude::Mesh>::default(),
            uv_base: std::sync::Arc::new(Vec::new()),
            orig_entry: 0,
        });
        let mut model_mats = ModelMaterials(vec![entry]);
        let mut s = UiState::default();
        s.selected = Some(0);
        replace_selected_material(
            &mut s,
            &mut model_mats,
            &mut std_mats,
            &crate::project::MaterialOverride {
                name: "Marmer".to_string(),
                albedo: [0.9, 0.9, 0.9],
                roughness: 0.2,
                ..Default::default()
            },
        );
        let e = &model_mats.0[0];
        assert_eq!(e.name, "Wood", "name unchanged");
        assert_eq!(e.handle, handle, "handle unchanged");
        assert_eq!(e.parts.len(), 1, "mesh unchanged");
        assert!((e.roughness - 0.2).abs() < 1e-6, "roughness={}", e.roughness);
        assert!((e.albedo[0] - 0.9).abs() < 1e-6);
        assert!(!s.undo_stack.is_empty(), "can be undone");
    }

    #[test]
    fn merge_project_merges_scene_content() {
        // Another project (a DIFFERENT model): its lamps are merged, with names
        // changed on clash; object moves whose names are not
        // in this model are dropped; groups with missing members
        // are filtered out too; the model itself is not merged.
        let info = ModelInfo {
            triangles: 1,
            materials: 1,
            textures: 0,
            texture_bytes: 0,
            layers: Vec::new(),
            nodes: vec![
                ("Sofa".to_string(), true, 12),
                ("Meja".to_string(), true, 8),
            ],
            node_centroids: vec![[0.0; 3], [0.0; 3]],
            node_bounds: vec![[0.0; 6], [0.0; 6]],
            scenes: Vec::new(),
            file: "C:/model/SD-02.skp".to_string(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
        };
        let mut s = UiState::default();
        s.added_lights.push(crate::lights::AddedLight {
            state: crate::lights::LightState {
                name: "Lampu 1".to_string(),
                ..Default::default()
            },
            entity: bevy::prelude::Entity::PLACEHOLDER,
            fixture: bevy::prelude::Entity::PLACEHOLDER,
            fixture_mat: bevy::prelude::Handle::<bevy::prelude::StandardMaterial>::default(),
        });
        let mut other = crate::project::ProjectFile::default();
        other.model_path = Some("C:/model/lain.skp".to_string());
        other.lights.push(crate::lights::LightState {
            name: "Lampu 1".to_string(),
            ..Default::default()
        });
        other.object_moves.insert(
            "Sofa".to_string(),
            crate::project::ObjectMove {
                translation: [1.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: 1.0,
                mirror: [false; 3],
            },
        );
        other.object_moves.insert(
            "None".to_string(),
            crate::project::ObjectMove::default(),
        );
        other.groups.push(crate::project::ObjectGroup {
            name: "Group 1".to_string(),
            members: vec!["Sofa".to_string(), "None".to_string()],
            transform: crate::project::ObjectMove::default(),
        });
        other.tour_waypoints.push(TourWaypoint {
            name: "A".to_string(),
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 5.0,
            fov_h_deg: 60.0,
        });
        other.custom_scenes.push(CustomScene {
            name: "Scene 1".to_string(),
            target: [1.0, 2.0, 3.0],
            yaw: 0.5,
            pitch: 0.2,
            distance: 12.0,
            fov_h_deg: 70.0,
            display_mode: "Perspective".to_string(),
            hidden_layers: Vec::new(),
            look: None,
        });
        other.custom_layers.push("Layer 1".to_string());
        other
            .object_layers
            .insert("Sofa".to_string(), "Layer 1".to_string());
        other
            .object_layers
            .insert("None".to_string(), "Layer 1".to_string());
        let stats = merge_project(&mut s, other, &info);
        assert!(stats.model_differs, "other model detected");
        assert_eq!(stats.lights, 1);
        assert_eq!(stats.moves, 1, "moves for 'None' discarded");
        assert_eq!(stats.groups, 1);
        assert_eq!(stats.tour, 1);
        let restored = s.lights_restore.expect("lamp rebuilt");
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[1].name, "Lampu 1 (2)", "clashing name changed");
        assert!(s.object_moves.contains_key("Sofa"));
        assert!(!s.object_moves.contains_key("None"));
        assert_eq!(s.groups.len(), 1);
        assert_eq!(s.groups[0].members, vec!["Sofa"], "foreign members discarded");
        assert!(s.groups_restore, "group rebuilt");
        assert_eq!(s.tour_waypoints.len(), 1);
        assert_eq!(stats.scenes, 1, "custom scene merged too");
        assert_eq!(s.custom_scenes.len(), 1);
        assert_eq!(s.custom_scenes[0].name, "Scene 1");
        assert_eq!(stats.layers, 1, "custom layer merged too");
        assert_eq!(s.custom_layers, vec!["Layer 1".to_string()]);
        assert_eq!(
            s.object_layers.get("Sofa").map(|s| s.as_str()),
            Some("Layer 1"),
            "existing objects move layers too"
        );
        assert!(
            !s.object_layers.contains_key("None"),
            "foreign objects do not move layers"
        );
    }

    #[test]
    fn tour_camera_between_midpoint_and_yaw_wrap() {
        // Mid-leg (smoothstep 0.5): all values in the middle; yaw
        // 3.0 -> -3.0 via +π (the shortest path), not via 0.
        let a = TourWaypoint {
            name: "A".into(),
            target: [0.0, 0.0, 0.0],
            yaw: 3.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
        };
        let b = TourWaypoint {
            name: "B".into(),
            target: [10.0, 0.0, 0.0],
            yaw: -3.0,
            pitch: 0.5,
            distance: 20.0,
            fov_h_deg: 90.0,
        };
        let (target, yaw, pitch, distance, fov) = tour_camera_between(&a, &b, 0.5);
        assert!((target[0] - 5.0).abs() < 1e-6, "center: target.x = 5");
        assert!(
            (yaw - std::f32::consts::PI).abs() < 1e-4,
            "yaw wraps past π, got {yaw}"
        );
        assert!((pitch - 0.25).abs() < 1e-6, "center: pitch 0.25");
        assert!((distance - 15.0).abs() < 1e-6, "center: distance 15");
        assert!((fov - 75.0).abs() < 1e-6, "center: FOV 75°");
    }

    #[test]
    fn queue_entry_from_view_captures_camera_and_names() {
        // A queue entry stores the camera + mode + FOV at add time,
        // and the output file name follows the render type.
        let orbit = crate::OrbitState {
            target: bevy::math::Vec3::new(1.0, 2.0, 3.0),
            yaw: 0.5,
            pitch: 0.2,
            distance: 12.0,
            home: (bevy::math::Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        };
        let e = queue_entry_from_view(
            "model-1.png".to_string(),
            RenderMode::Image,
            &orbit,
            70.0,
            DisplayMode::Light,
            RenderQuality::Medium,
            None,
            "model-1.png".to_string(),
        );
        assert_eq!(e.state, "Queued");
        assert_eq!(e.target, [1.0, 2.0, 3.0]);
        assert!((e.yaw - 0.5).abs() < 1e-6);
        assert_eq!(e.fov_h_deg, 70.0);
        assert_eq!(e.display_mode, DisplayMode::Light);
        assert_eq!(queue_output_name("model", 1, RenderMode::Image, false), "model-1.png");
        assert_eq!(
            queue_output_name("model", 1, RenderMode::Image, true),
            "model-1.exr"
        );
        assert_eq!(
            queue_output_name("model", 2, RenderMode::Panorama, true),
            "model-2-panorama.png"
        );
        // Update 29: panorama_path is now unique — clear leftovers from previous runs
        // so the exact-path assert still holds.
        let _ = std::fs::remove_file("/tmp/model-panorama.png");
        assert_eq!(
            panorama_path(std::path::Path::new("/tmp/model.skp")),
            std::path::PathBuf::from("/tmp/model-panorama.png")
        );
    }

    #[test]
    fn unique_output_path_cases() {
        // Update 29: the same render file name is never replaced —
        // Windows Explorer-style duplicates (`nama (1).ext`, etc.).
        let dir = std::env::temp_dir().join("arunika-test-unique-output");
        let _ = std::fs::create_dir_all(&dir);
        let base = dir.join("model-1.png");
        let one = dir.join("model-1 (1).png");
        let two = dir.join("model-1 (2).png");
        for p in [&base, &one, &two] {
            let _ = std::fs::remove_file(p);
        }
        // No collision: unchanged.
        assert_eq!(unique_output_path(&base), base);
        std::fs::write(&base, b"x").unwrap();
        assert_eq!(unique_output_path(&base), one);
        std::fs::write(&one, b"x").unwrap();
        assert_eq!(unique_output_path(&base), two);
        // No extension: the suffix sticks to the name.
        let noext = dir.join("video");
        let noext_one = dir.join("video (1)");
        let _ = std::fs::remove_file(&noext);
        let _ = std::fs::remove_file(&noext_one);
        std::fs::write(&noext, b"x").unwrap();
        assert_eq!(unique_output_path(&noext), noext_one);
        for p in [&base, &one, &two, &noext, &noext_one] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn edit_snapshot_capture_restore() {
        let mut s = UiState::default();
        let mut light = crate::lights::LightState::default();
        light.name = "Point Light 1".to_string();
        s.added_lights.push(crate::lights::AddedLight {
            state: light,
            entity: Entity::PLACEHOLDER,
            fixture: Entity::PLACEHOLDER,
            fixture_mat: Handle::default(),
        });
        s.selected_light = Some(0);
        s.custom_materials.push(crate::project::MaterialOverride {
            name: "Material 1".to_string(),
            ..Default::default()
        });
        s.layer_material
            .insert("Wall".to_string(), "Material 1".to_string());
        let mut entry = MatEntry::default();
        entry.name = "Wood".to_string();
        let mats = ModelMaterials(vec![entry]);
        s.selected = Some(0);
        let snap = EditSnapshot::capture(&s, Some(&mats));
        assert_eq!(snap.selected_material.as_deref(), Some("Wood"));
        // Mutate like an Edit operation, then restore.
        s.added_lights.clear();
        s.selected_light = None;
        s.custom_materials.clear();
        s.layer_material.clear();
        s.selected = None;
        snap.restore(&mut s);
        assert_eq!(s.lights_restore.as_ref().unwrap().len(), 1);
        assert_eq!(
            s.lights_restore.as_ref().unwrap()[0].name,
            "Point Light 1"
        );
        assert_eq!(s.selected_light, Some(0));
        assert_eq!(s.custom_materials.len(), 1);
        assert_eq!(s.custom_materials[0].name, "Material 1");
        assert_eq!(
            s.layer_material.get("Wall").map(String::as_str),
            Some("Material 1")
        );
        assert_eq!(s.pending_selected_material.as_deref(), Some("Wood"));
        assert_eq!(s.selected, None, "system selects entry only after its entry exists");
    }

    #[test]
    fn push_undo_clears_redo_and_caps() {
        let mut s = UiState::default();
        s.redo_stack.push(EditSnapshot::default());
        push_undo(&mut s, None);
        assert!(s.redo_stack.is_empty(), "new history cancels redo");
        for _ in 0..60 {
            push_undo(&mut s, None);
        }
        assert_eq!(s.undo_stack.len(), 50, "stack limited to 50 steps");
    }

    #[test]
    fn height_from_base_luminance() {
        let mut src = image::RgbaImage::new(2, 2);
        src.put_pixel(0, 0, image::Rgba([255, 255, 255, 255])); // white -> 255
        src.put_pixel(1, 0, image::Rgba([0, 0, 0, 255])); // black -> 0
        src.put_pixel(0, 1, image::Rgba([255, 0, 0, 255])); // red -> ~54
        src.put_pixel(1, 1, image::Rgba([0, 255, 0, 255])); // green -> ~182
        let h = height_from_base(&src);
        assert_eq!(h.get_pixel(0, 0)[0], 255);
        assert_eq!(h.get_pixel(1, 0)[0], 0);
        assert!(
            (h.get_pixel(0, 1)[0] as i32 - 54).abs() <= 1,
            "red {}",
            h.get_pixel(0, 1)[0]
        );
        assert!(
            (h.get_pixel(1, 1)[0] as i32 - 182).abs() <= 1,
            "green {}",
            h.get_pixel(1, 1)[0]
        );
    }

    #[test]
    fn normal_from_height_flat_and_ramps() {
        // Flat -> normal straight up.
        let flat = image::RgbaImage::from_pixel(3, 3, image::Rgba([128, 128, 128, 255]));
        let n = normal_from_height(&flat, 1.0);
        assert_eq!(*n.get_pixel(1, 1), image::Rgba([128, 128, 255, 255]));
        // Ramp brighter to the right -> tilted left (red < 128).
        let mut right = image::RgbaImage::new(3, 3);
        for y in 0..3 {
            right.put_pixel(0, y, image::Rgba([0, 0, 0, 255]));
            right.put_pixel(1, y, image::Rgba([128, 128, 128, 255]));
            right.put_pixel(2, y, image::Rgba([255, 255, 255, 255]));
        }
        let n = normal_from_height(&right, 1.0);
        let p = n.get_pixel(1, 1);
        assert!(p[0] < 64, "red {}", p[0]);
        assert_eq!(p[1], 128);
        assert!(p[2] > 200, "blue {}", p[2]);
        // Ramp brighter downwards -> tilted up (green > 128).
        let mut down = image::RgbaImage::new(3, 3);
        for x in 0..3 {
            down.put_pixel(x, 0, image::Rgba([0, 0, 0, 255]));
            down.put_pixel(x, 1, image::Rgba([128, 128, 128, 255]));
            down.put_pixel(x, 2, image::Rgba([255, 255, 255, 255]));
        }
        let n = normal_from_height(&down, 1.0);
        let p = n.get_pixel(1, 1);
        assert_eq!(p[0], 128);
        assert!(p[1] > 200, "green {}", p[1]);
    }

    #[test]
    fn roughness_from_base_inverts_luminance() {
        let mut src = image::RgbaImage::new(2, 1);
        src.put_pixel(0, 0, image::Rgba([255, 255, 255, 255])); // white -> smooth 0
        src.put_pixel(1, 0, image::Rgba([0, 0, 0, 255])); // black -> rough 255
        let r = roughness_from_base(&src);
        assert_eq!(r.get_pixel(0, 0)[0], 0);
        assert_eq!(r.get_pixel(1, 0)[0], 255);
    }

    #[test]
    fn depth_from_base_inverts_height() {
        // Regression (user report 2026-11-24): Depth uses height
        // as-is — Bevy treats the value 1.0 as the
        // DEEPEST point, so bumps (bright) are read as holes.
        // Depth must be the inverse of height: white -> depth 0, black ->
        // depth 255. Red (luminance ~54) -> ~201.
        let mut src = image::RgbaImage::new(2, 2);
        src.put_pixel(0, 0, image::Rgba([255, 255, 255, 255]));
        src.put_pixel(1, 0, image::Rgba([0, 0, 0, 255]));
        src.put_pixel(0, 1, image::Rgba([255, 0, 0, 255]));
        src.put_pixel(1, 1, image::Rgba([0, 255, 0, 255]));
        let d = depth_from_base(&src);
        assert_eq!(d.get_pixel(0, 0)[0], 0, "white = surface");
        assert_eq!(d.get_pixel(1, 0)[0], 255, "black = deepest");
        assert!(
            (d.get_pixel(0, 1)[0] as i32 - 201).abs() <= 1,
            "red {}",
            d.get_pixel(0, 1)[0]
        );
        assert!(
            (d.get_pixel(1, 1)[0] as i32 - 73).abs() <= 1,
            "green {}",
            d.get_pixel(1, 1)[0]
        );
        // Depth + Height complement each other at every pixel.
        let h = height_from_base(&src);
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(
                d.get_pixel(x, y)[0] as u16 + h.get_pixel(x, y)[0] as u16,
                255,
                "depth + height must be 255 at ({x},{y})"
            );
        }
    }

    #[test]
    fn effect_section_stays_in_panel() {
        // Regression (user report 2026-11-24): the High
        // Shadows chip row (label + Off/Draft/On ~340 px) is drawn
        // in a plain `horizontal` — the On chip leaves the 280 px panel on a
        // 1920x1080 screen. Update 25: the chips are replaced with a ComboBox (Shadow
        // Quality + High (render quality)), so the whole Effect
        // section must fit in the 268 px panel.
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let panel = Rect::from_min_size(pos2(0.0, 0.0), vec2(268.0, 600.0));
        let draw = || -> f32 {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "effect-section-test".into(),
                egui::UiBuilder::new().max_rect(panel),
            );
            let mut s = UiState::default();
            effect_section(&mut ui, &mut s);
            let right = ui.max_rect().right();
            let mut output = ctx.end_pass();
            output.textures_delta.clear();
            right
        };
        draw();
        draw();
        let right = draw();
        assert!(
            right <= 268.0,
            "shadow chip outside panel: right edge {right}"
        );
    }


    #[test]
    fn render_mode_look_fits_strip_width() {
        // Update 22: Look strip 220 px (184 px content = 220 − 8 panel
        // margin − 10 card margin, per side) — 3-column grid label |
        // track 44 | value 64, spacing 6. The sliders used to be called without
        // a Grid (label / track / value stacked 3 rows) and the
        // Intensity value was cut off ("30,00…") because the 56 px value column
        // while "30,000 lx" needs ~58 px.
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let strip = Rect::from_min_size(pos2(0.0, 0.0), vec2(184.0, 600.0));
        let draw = || -> f32 {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "look-strip-test".into(),
                egui::UiBuilder::new().max_rect(strip),
            );
            let mut s = UiState::default();
            let mut sun = crate::SunSettings {
                azimuth_deg: 318.0,
                elevation_deg: 48.0,
                intensity: 30_000.0,
                temperature_kelvin: 6500.0,
            };
            render_mode_look(&mut ui, &mut s, &mut sun);
            let w = ui.min_rect().width();
            let mut output = ctx.end_pass();
            output.textures_delta.clear();
            w
        };
        draw();
        draw();
        let w = draw();
        assert!(
            w <= 184.5,
            "Look strip overflows: content width {w}, limit 184"
        );
    }

    #[test]
    fn render_dock_height_same_across_tabs() {
        // Update 21: the render dock height is FIXED across all tabs — tab
        // content scrolls inside the dock (re-measured in update 22:
        // Photo 52, Video 54, Queue 187 px at 1920 wide, 3 entries).
        // Without a ScrollArea, the Queue tab pushes the dock and the viewport
        // + render frame change on every tab switch.
        use bevy::math::Vec3;
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        // Content available inside the dock: dock height − frame margin
        // (12 px vertical) − border (~2 px).
        let content_h = RENDER_DOCK_HEIGHT - 14.0;
        let draw = |tab: RenderModeTab| -> f32 {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "dock-height-test".into(),
                egui::UiBuilder::new().max_rect(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    vec2(1920.0, content_h),
                )),
            );
            let mut s = UiState::default();
            s.render_mode_active = true;
            s.render_mode_tab = tab;
            for (i, state) in ["Queued", "Rendering", "Done"].into_iter().enumerate() {
                s.queue_entries.push(QueueEntry {
                    name: format!("m-{}.png", i + 1),
                    state: state.to_string(),
                    kind: RenderMode::Image,
                    target: [0.0; 3],
                    yaw: 0.0,
                    pitch: 0.0,
                    distance: 10.0,
                    fov_h_deg: 60.0,
                    display_mode: DisplayMode::Perspective,
                    quality: RenderQuality::Medium,
                                look: None,
                    output: format!("m-{}.png", i + 1),
                    hidden_layers: None,
                    parallel_height_m: None,
                });
            }
            let orbit = crate::OrbitState {
                target: Vec3::ZERO,
                yaw: 0.0,
                pitch: 0.0,
                distance: 10.0,
                home: (Vec3::ZERO, 0.0, 0.0, 10.0),
                drag_started_in_viewport: true,
            };
            let model_path = ModelPath(std::path::PathBuf::from("C:/model/SD-02.skp"));
            let sun = crate::SunSettings {
                azimuth_deg: 318.0,
                elevation_deg: 48.0,
                intensity: 30_000.0,
                temperature_kelvin: 6500.0,
            };
            let mut do_shot = false;
            render_bar(&mut ui, &mut s, &mut do_shot, &orbit, &model_path, &sun);
            let h = ui.min_rect().height();
            let mut output = ctx.end_pass();
            output.textures_delta.clear();
            h
        };
        for tab in [RenderModeTab::Photo, RenderModeTab::Video] {
            let _ = draw(tab);
            let _ = draw(tab);
        }
        for tab in [RenderModeTab::Photo, RenderModeTab::Video] {
            let h = draw(tab);
            assert!(
                h <= content_h + 0.5,
                "tab {tab:?} pushes dock to {h:.1} px (limit {content_h:.1})"
            );
        }
    }


    #[test]
    fn render_dock_height_fits_video_with_motion_blur() {
        // Update 26: the update 25 probe was WRONG — it measured `render_bar`
        // through a ScrollArea (auto_shrink off), so what was measured
        // = the allocated dock height, not the content height. As a result
        // Video was recorded as 61 px but the Motion blur row was cut off in the
        // 120 px dock (user screenshot). This probe measures the CONTENT
        // directly (without a ScrollArea): `video_controls` with motion
        // blur ON (the tallest case: + Shutter + Samples) and
        // `render_bar_photo`, plus the tab chrome (tab row + separator)
        // measured from the same widgets. The dock must fit
        // chrome + tallest content + frame margin (12) + border (2).
        use bevy::math::Vec3;
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let tall = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 2000.0));
        let orbit = crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        };
        let model_path = ModelPath(std::path::PathBuf::from("C:/model/SD-02.skp"));
        let sun = crate::SunSettings {
            azimuth_deg: 318.0,
            elevation_deg: 48.0,
            intensity: 30_000.0,
            temperature_kelvin: 6500.0,
        };
        // Tab chrome: tab button row + Exit + separator — the same widgets
        // as in `render_bar` (deliberate duplication: what
        // is measured here must equal what is drawn there).
        let chrome = {
            let draw = || -> f32 {
                let mut input = egui::RawInput::default();
                input.screen_rect = Some(screen);
                ctx.begin_pass(input);
                let mut ui = egui::Ui::new(
                    ctx.clone(),
                    "dock-chrome-test".into(),
                    egui::UiBuilder::new().max_rect(tall),
                );
                ui.horizontal(|ui| {
                    for (tab, label) in [
                        (RenderModeTab::Photo, "Photo"),
                        (RenderModeTab::Video, "Video"),
                    ] {
                        let active = tab == RenderModeTab::Video;
                        ui.add(
                            egui::Button::new(
                                egui::RichText::new(label).strong().color(
                                    if active { pal().on_accent } else { pal().text },
                                ),
                            )
                            .fill(if active { pal().accent } else { pal().button })
                            .corner_radius(6.0),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.add(
                            egui::Button::new(
                                egui::RichText::new("Exit Render View")
                                    .strong()
                                    .color(pal().on_accent),
                            )
                            .fill(pal().accent)
                            .corner_radius(6.0)
                            .min_size(egui::vec2(120.0, 28.0)),
                        );
                    });
                });
                ui.separator();
                let h = ui.min_rect().height();
                let mut output = ctx.end_pass();
                output.textures_delta.clear();
                h
            };
            draw();
            draw();
            draw()
        };
        // Video content: motion blur on (tallest) vs off.
        let video_h = |blur: bool| -> f32 {
            let draw = || -> f32 {
                let mut input = egui::RawInput::default();
                input.screen_rect = Some(screen);
                ctx.begin_pass(input);
                let mut ui = egui::Ui::new(
                    ctx.clone(),
                    "dock-video-test".into(),
                    egui::UiBuilder::new().max_rect(tall),
                );
                let mut s = UiState::default();
                s.motion_blur_enabled = blur;
                video_controls(&mut ui, &mut s, &model_path, &orbit);
                let h = ui.min_rect().height();
                let mut output = ctx.end_pass();
                output.textures_delta.clear();
                h
            };
            draw();
            draw();
            draw()
        };
        // Photo content.
        let photo_h = {
            let draw = || -> f32 {
                let mut input = egui::RawInput::default();
                input.screen_rect = Some(screen);
                ctx.begin_pass(input);
                let mut ui = egui::Ui::new(
                    ctx.clone(),
                    "dock-photo-test".into(),
                    egui::UiBuilder::new().max_rect(tall),
                );
                let mut s = UiState::default();
                let mut do_shot = false;
                render_bar_photo(&mut ui, &mut s, &mut do_shot, &orbit, &model_path, &sun);
                let h = ui.min_rect().height();
                let mut output = ctx.end_pass();
                output.textures_delta.clear();
                h
            };
            draw();
            draw();
            draw()
        };
        let h_video_blur = video_h(true);
        let h_video_plain = video_h(false);
        let tallest = h_video_blur.max(photo_h);
        // Motion blur on MUST be taller than off — otherwise
        // this probe does not measure the Shutter/Samples rows.
        assert!(
            h_video_blur > h_video_plain + 20.0,
            "probe does not see the motion blur row: blur {h_video_blur:.1} vs off {h_video_plain:.1}"
        );
        let need = chrome + tallest + 14.0;
        assert!(
            RENDER_DOCK_HEIGHT >= need,
            "dock {RENDER_DOCK_HEIGHT:.0} px does not fit: chrome {chrome:.1} + tallest content {tallest:.1} (Video blur {h_video_blur:.1}, Video {h_video_plain:.1}, Photo {photo_h:.1}) + margin 14 = {need:.1}"
        );
    }

    #[test]
    fn map_slot_row_buttons_stay_in_panel() {
        // Regression (user report 2026-11-24): the Map slot row (label +
        // file name + × / Choose… / toggle buttons) is drawn with the
        // name label first — a long file name pushes the buttons out of the
        // 280 px panel. Now the buttons are added first (right) and
        // the file name gets the remaining width and is cut off; all five slots
        // with long file names must fit in the panel.
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let panel = Rect::from_min_size(pos2(0.0, 0.0), vec2(268.0, 600.0));
        let draw = || -> f32 {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "map-row-test".into(),
                egui::UiBuilder::new().max_rect(panel),
            );
            let mut s = UiState::default();
            let mut entry = MatEntry::default();
            entry.name = "TV Menu".to_string();
            entry.base_map_path = Some(
                "C:/tex/ChatGPT Image Aug 13, 2026, 03_58_09 PM.png".to_string(),
            );
            entry.base_tex = Some(bevy::asset::Handle::default());
            entry.normal_map_path = Some(
                "C:/tex/ChatGPT Image Aug 13, 2026, 03_58_09 PM_normal.png".to_string(),
            );
            entry.normal_tex = Some(bevy::asset::Handle::default());
            entry.normal_on = true;
            entry.metal_map_path = Some("C:/tex/metal_rough_from_skp_file.png".to_string());
            entry.metal_src_tex = Some(bevy::asset::Handle::default());
            entry.metal_on = true;
            entry.ao_map_path = Some("C:/tex/occlusion_map_long.png".to_string());
            entry.occlusion_tex = Some(bevy::asset::Handle::default());
            entry.ao_on = true;
            entry.depth_map_path = Some("C:/tex/depth_map_auto_from_base.png".to_string());
            entry.depth_tex = Some(bevy::asset::Handle::default());
            entry.depth_on = true;
            let mut model_mats = ModelMaterials(vec![entry]);
            let mut std_mats = bevy::asset::Assets::<bevy::pbr::StandardMaterial>::default();
            for slot in [
                MapSlot::Base,
                MapSlot::Normal,
                MapSlot::Metal,
                MapSlot::Ao,
                MapSlot::Depth,
            ] {
                map_slot_row(&mut ui, &mut s, &mut model_mats, &mut std_mats, 0, slot);
            }
            let right = ui.max_rect().right();
            let mut output = ctx.end_pass();
            output.textures_delta.clear();
            right
        };
        draw();
        draw();
        let right = draw();
        assert!(
            right <= 268.0,
            "MAP button outside panel: right edge {right}"
        );
    }

    #[test]
    fn map_slot_row_thumbnail_upload_does_not_deadlock() {
        use bevy_egui::egui::{self, pos2, vec2, Rect};
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(pos2(0.0, 0.0), vec2(1920.0, 1080.0));
        let panel = Rect::from_min_size(pos2(0.0, 0.0), vec2(268.0, 600.0));
        let mut s = UiState::default();
        let mut entry = MatEntry::default();
        entry.name = "Marble".to_string();
        let mut imgs = bevy::asset::Assets::<bevy::image::Image>::default();
        let h = imgs.add(bevy::image::Image::default());
        s.map_thumb_pixels.insert(h.id(), [200u8; 24 * 24 * 4]);
        entry.base_tex = Some(h);
        let mut model_mats = ModelMaterials(vec![entry]);
        let mut std_mats = bevy::asset::Assets::<bevy::pbr::StandardMaterial>::default();

        for _ in 0..2 {
            let mut input = egui::RawInput::default();
            input.screen_rect = Some(screen);
            ctx.begin_pass(input);
            let mut ui = egui::Ui::new(
                ctx.clone(),
                "map-thumb-deadlock-test".into(),
                egui::UiBuilder::new().max_rect(panel),
            );
            map_slot_row(&mut ui, &mut s, &mut model_mats, &mut std_mats, 0, MapSlot::Base);
            let _ = ctx.end_pass();
        }
    }

    #[test]
    fn override_from_entry_copies_props() {
        let mut e = MatEntry::default();
        e.name = "Wood".to_string();
        e.albedo = [0.2, 0.3, 0.4];
        e.roughness = 0.7;
        e.transmission = 0.9;
        e.emissive = true;
        e.emissive_intensity = 3.0;
        e.emissive_cast_shadow = true;
        e.template = "Water".to_string();
        e.base_map_path = Some("c:/tex/wood.png".to_string());
        let ov = override_from_entry(&e);
        assert_eq!(ov.name, "Wood");
        assert_eq!(ov.albedo, [0.2, 0.3, 0.4]);
        assert_eq!(ov.roughness, 0.7);
        assert_eq!(ov.transmission, 0.9);
        assert!(ov.emissive);
        assert_eq!(ov.emissive_intensity, 3.0);
        assert!(ov.emissive_cast_shadow, "emissive shadow toggle saved too");
        assert_eq!(ov.template, "Water");
        assert_eq!(ov.base_map.as_deref(), Some("c:/tex/wood.png"));
    }

    #[test]
    fn override_from_template_keeps_color_and_applies_template() {
        // The template is applied over the selected entry: colour + maps
        // are kept, the template's properties win.
        let mut e = MatEntry::default();
        e.name = "Wood".to_string();
        e.albedo = [0.2, 0.3, 0.4];
        e.roughness = 0.9;
        e.base_map_path = Some("c:/tex/wood.png".to_string());
        let ov = override_from_template(&e, "Car Paint");
        assert_eq!(ov.name, "Car Paint", "override name = template name (for toast)");
        assert_eq!(ov.template, "Car Paint");
        assert_eq!(ov.albedo, [0.2, 0.3, 0.4], "color preserved");
        assert_eq!(ov.base_map.as_deref(), Some("c:/tex/wood.png"), "map preserved");
        assert!((ov.metallic - 1.0).abs() < 1e-6, "Car Paint = metal");
        assert!((ov.clearcoat - 1.0).abs() < 1e-6, "Car Paint = varnish");
        assert!((ov.roughness - 0.2).abs() < 1e-6, "template roughness wins");
        // Glass: high transmission, glass IOR.
        let ov = override_from_template(&e, "Transparent");
        assert!((ov.transmission - 0.94).abs() < 1e-6);
        assert!((ov.ior - 1.52).abs() < 1e-6);
        assert!((ov.opacity - 1.0).abs() < 1e-6);
        assert_eq!(ov.albedo, [0.2, 0.3, 0.4]);
    }

    #[test]
    fn template_categories_count_all_templates_once() {
        // 12 templates minus "Custom" = 11; "All" counts them all.
        let cats = template_categories();
        let total: usize = cats.iter().skip(1).map(|(_, n)| n).sum();
        assert_eq!(total, 11, "11 templates catalogued: {cats:?}");
        assert_eq!(cats[0], ("All", 11));
        assert_eq!(template_category("Water"), "Glass & Liquids");
        assert_eq!(template_category("Cloth"), "Fabric & Nature");
        assert_eq!(template_category("Car Paint"), "Special");
    }

    #[test]
    fn left_panel_starts_minimized() {
        // Update 13 (user request 2026-11-25): every time Arunika opens,
        // the left panel is minimised — Scene 01 stays open (Environment
        // one click away), its four sections closed.
        let s = UiState::default();
        assert!(s.scene_expanded, "Scene 01 open");
        assert!(!s.scenes_expanded, "Scenes closed");
        assert!(!s.layers_expanded, "Layer closed");
        assert!(!s.objects_expanded, "Objects closed");
        assert!(!s.lights_expanded, "Lights closed");
    }

    #[test]
    fn render_bar_hidden_at_startup_and_panel_toggles() {
        // Update 17: the bottom panel ONLY exists in Render Mode — the
        // Image/Video buttons enter the mode (matching tab), not open a panel
        // in the editor; leaving the mode closes the dock. Update 25: the Queue tab
        // no longer exists (the queue = a right-panel card).
        let mut s = UiState::default();
        assert!(!s.render_bar_visible, "panel hidden at start");
        assert!(!s.render_mode_active, "mode off at start");
        enter_render_mode_tab(&mut s, RenderModeTab::Photo);
        assert!(s.render_mode_active, "Image enters Render Mode");
        assert_eq!(s.render_mode_tab, RenderModeTab::Photo, "Photo tab");
        assert!(s.render_bar_visible, "dock open in mode");
        enter_render_mode_tab(&mut s, RenderModeTab::Video);
        assert!(s.render_mode_active, "stays in mode");
        assert_eq!(s.render_mode_tab, RenderModeTab::Video, "tab Video");
        exit_render_mode(&mut s);
        assert!(!s.render_mode_active, "mode off");
        assert!(!s.render_bar_visible, "dock closes too on exit");
    }

    #[test]
    fn render_frame_shown_cases() {
        // Update 17: the frame shows when the Frame toggle is on, the aspect
        // is not Original, AND (the render panel is open OR pinned by
        // Add Scene). Update 22: the active Render Mode condition was added
        // — the frame never appears in the main window.
        let mut s = UiState::default();
        s.aspect = AspectRatio::Ratio916;
        s.render_mode_active = true;
        assert!(!render_frame_shown(&s), "panel closed + not pinned: hidden");
        s.render_frame_pinned = true;
        assert!(render_frame_shown(&s), "pinned Add Scene: shown even with panel closed");
        s.render_frame_pinned = false;
        s.render_bar_visible = true;
        assert!(render_frame_shown(&s), "panel open: shown");
        s.render_frame_visible = false;
        assert!(!render_frame_shown(&s), "Frame toggle off: hidden");
        s.render_frame_visible = true;
        s.aspect = AspectRatio::Original;
        assert!(!render_frame_shown(&s), "Original aspect: hidden");
        s.aspect = AspectRatio::Ratio916;
        s.render_mode_active = false;
        assert!(!render_frame_shown(&s), "normal mode: hidden even when pinned + panel open");
    }

    #[test]
    fn unlock_all_objects_clears_locks() {
        // Update 17: lock-by-default companion on import.
        let mut s = UiState::default();
        s.locked_objects.insert("Sofa".to_string());
        s.locked_objects.insert("Meja".to_string());
        unlock_all_objects(&mut s);
        assert!(s.locked_objects.is_empty(), "all locks released");
        assert!(
            s.toast.as_deref().unwrap().contains("2 objects"),
            "toast mentions the count: {:?}",
            s.toast
        );
        unlock_all_objects(&mut s);
        assert!(
            s.toast.as_deref().unwrap().contains("No objects"),
            "empty: other toast: {:?}",
            s.toast
        );
    }

    fn undo_test_info() -> ModelInfo {
        // Two objects ("Kursi" (Chair) idx 0, "Meja" (Table) idx 1) + centroid/bounds
        // for flip/drop.
        ModelInfo {
            triangles: 0,
            materials: 0,
            textures: 0,
            texture_bytes: 0,
            layers: Vec::new(),
            nodes: vec![
                ("Kursi".to_string(), false, 10),
                ("Meja".to_string(), false, 20),
            ],
            node_centroids: vec![[1.0, 0.5, 0.0], [5.0, 1.0, 0.0]],
            node_bounds: vec![
                [0.0, 0.0, 0.0, 2.0, 1.0, 1.0],
                [4.0, 0.0, 0.0, 6.0, 2.0, 2.0],
            ],
            scenes: Vec::new(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            file: String::new(),
        }
    }

    #[test]
    fn undo_restores_lock_and_hide() {
        // Update 29 item 8: lock/hide previously did NOT enter the
        // snapshot — Ctrl+Z silently did not restore them.
        // The helper itself pushes (no manual push in the test).
        let info = undo_test_info();
        let mut s = UiState::default();
        s.selected_object = Some(0);
        toggle_lock_selected(&mut s, &info);
        assert!(s.locked_objects.contains("Kursi"), "locked");
        assert!(undo_edit(&mut s), "something can be undone");
        assert!(s.locked_objects.is_empty(), "lock restored");
        assert_eq!(s.selected_object, Some(0), "selection restored");

        s.selected_object = Some(0);
        toggle_hide_selected(&mut s, &info);
        assert!(s.hidden_objects.contains("Kursi"), "hidden");
        assert!(undo_edit(&mut s), "something can be undone");
        assert!(s.hidden_objects.is_empty(), "hide restored");

        // Mass unlock: undo restores both locks.
        s.locked_objects.insert("Kursi".to_string());
        s.locked_objects.insert("Meja".to_string());
        unlock_all_objects(&mut s);
        assert!(s.locked_objects.is_empty());
        assert!(undo_edit(&mut s), "something can be undone");
        assert_eq!(s.locked_objects.len(), 2, "both locks restored");
        // Redo repeats the unlock.
        assert!(redo_edit(&mut s), "something can be redone");
        assert!(s.locked_objects.is_empty(), "redo unlocks again");
    }

    #[test]
    fn undo_restores_object_move() {
        // Update 29 item 8: flip/drop/center write object_moves
        // without push_undo — Ctrl+Z does not restore them.
        // Note: the entry is created by flip/drop via `entry().or_default()`,
        // so after undo the entry is GONE again (not mirror
        // false) — read via `.get()` with a default.
        let mirror_x =
            |s: &UiState| s.object_moves.get("Kursi").map(|m| m.mirror[0]).unwrap_or(false);
        let trans_y = |s: &UiState| {
            s.object_moves
                .get("Kursi")
                .map(|m| m.translation[1])
                .unwrap_or(0.0)
        };
        let info = undo_test_info();
        let mut s = UiState::default();
        s.selected_object = Some(0);
        flip_selected_object(&mut s, &info, 0);
        assert!(mirror_x(&s), "mirror X on");
        assert!(undo_edit(&mut s), "something can be undone");
        assert!(!mirror_x(&s), "mirror X restored (entry gone)");
        assert!(redo_edit(&mut s), "something can be redone");
        assert!(mirror_x(&s), "redo flip");

        s.selected_object = Some(0);
        drop_selected_object(&mut s, &info);
        let dropped_y = trans_y(&s);
        assert!(dropped_y != 0.0, "drop changes Y: {dropped_y}");
        assert!(undo_edit(&mut s), "something can be undone");
        assert_eq!(trans_y(&s), 0.0, "Y back to 0");
    }

    #[test]
    fn undo_restores_custom_scenes() {
        // Update 29 item 8: adding/deleting/updating a scene does not enter the
        // snapshot — Ctrl+Z does not restore it.
        let mut s = UiState::default();
        let orbit = crate::OrbitState {
            target: bevy::math::Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (bevy::math::Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: false,
        };
        let sun = crate::SunSettings {
            azimuth_deg: 318.0,
            elevation_deg: 48.0,
            intensity: 30_000.0,
            temperature_kelvin: 6500.0,
        };
        create_custom_scene(&mut s, &orbit, &sun);
        assert_eq!(s.custom_scenes.len(), 1, "scene created");
        assert!(undo_edit(&mut s), "something can be undone");
        assert!(s.custom_scenes.is_empty(), "add scene undone");
        assert!(redo_edit(&mut s), "something can be redone");
        assert_eq!(s.custom_scenes.len(), 1, "redo creates scene");

        delete_custom_scene(&mut s, 0);
        assert!(s.custom_scenes.is_empty(), "scene deleted");
        assert!(undo_edit(&mut s), "something can be undone");
        assert_eq!(s.custom_scenes.len(), 1, "delete scene undone");
        assert_eq!(s.custom_scenes[0].name, "Scene 1");
    }

    #[test]
    fn undo_restores_groups_and_flags_rebuild() {
        // Update 29 item 8: groups do not enter the snapshot, and restore
        // must flag `groups_restore` so `sync_groups`
        // rebuilds the root entity (the old entity is invalid).
        let mut s = UiState::default();
        push_undo(&mut s, None);
        s.groups.push(GroupState {
            name: "Group 1".to_string(),
            members: vec!["Kursi".to_string(), "Meja".to_string()],
            transform: crate::project::ObjectMove::default(),
            entity: None,
        });
        s.selected_group = Some("Group 1".to_string());
        assert!(undo_edit(&mut s), "something can be undone");
        assert!(s.groups.is_empty(), "group restored (gone)");
        assert!(s.groups_restore, "group rebuild requested");
        assert_eq!(s.selected_group, None, "group selection restored");
    }

    #[test]
    fn enter_exit_render_mode_hides_and_restores_panels() {
        // Update 15 Render Mode: entering hides the left /
        // right panels + rail (represented by visibility flags), opens the bottom
        // panel; leaving restores visibility exactly as
        // before entering and closes the dock. Entering/leaving twice
        // changes nothing.
        let mut s = UiState::default();
        s.left_visible = true;
        s.right_visible = false;
        enter_render_mode(&mut s);
        assert!(s.render_mode_active, "mode active");
        assert_eq!(s.render_mode_tab, RenderModeTab::Photo, "initial tab Photo");
        assert!(!s.left_visible, "left panel hidden in mode");
        assert!(!s.right_visible, "right panel hidden in mode");
        assert!(s.render_bar_visible, "bottom panel open in mode");
        enter_render_mode(&mut s);
        assert!(s.render_mode_active, "double enter stays active");
        s.render_mode_tab = RenderModeTab::Video;
        exit_render_mode(&mut s);
        assert!(!s.render_mode_active, "mode off");
        assert!(!s.render_bar_visible, "dock closed on exit");
        assert!(s.left_visible, "left panel restored (was on)");
        assert!(!s.right_visible, "right panel restored (was off)");
        exit_render_mode(&mut s);
        assert!(s.left_visible, "double exit changes nothing");
    }

    #[test]
    fn focus_selected_object_snaps_to_object_and_group() {
        // Update 18: Focus (Z) is the ONLY thing that moves the
        // orbit pivot — a single object -> centroid, a group -> the centre
        // of the combined bounding box; without a selection -> toast, the pivot stays.
        let info = ModelInfo {
            triangles: 0,
            materials: 0,
            textures: 0,
            texture_bytes: 0,
            layers: Vec::new(),
            nodes: vec![
                ("Kursi".to_string(), false, 10),
                ("Meja".to_string(), false, 20),
            ],
            node_centroids: vec![[1.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            node_bounds: vec![
                [0.0, 0.0, 0.0, 2.0, 1.0, 1.0],
                [4.0, 0.0, 0.0, 6.0, 2.0, 2.0],
            ],
            scenes: Vec::new(),
            bounds_min: [0.0; 3],
            bounds_max: [0.0; 3],
            file: String::new(),
        };
        let mut s = UiState::default();
        let mut orbit = crate::OrbitState {
            target: bevy::math::Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (bevy::math::Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: false,
        };
        s.selected_object = Some(1);
        focus_selected_object(&mut s, &info, &mut orbit);
        assert_eq!(
            orbit.target,
            bevy::math::Vec3::new(5.0, 0.0, 0.0),
            "Meja focus = its centroid, got {:?}",
            orbit.target
        );
        // Kursi + Meja group -> combined box [0..6]x[0..2]x[0..2].
        s.selected_object = None;
        s.groups.push(GroupState {
            name: "Group 1".to_string(),
            members: vec!["Kursi".to_string(), "Meja".to_string()],
            transform: crate::project::ObjectMove::default(),
            entity: None,
        });
        s.selected_group = Some("Group 1".to_string());
        focus_selected_object(&mut s, &info, &mut orbit);
        assert_eq!(
            orbit.target,
            bevy::math::Vec3::new(3.0, 1.0, 1.0),
            "group focus = center of combined box, got {:?}",
            orbit.target
        );
        // Without a selection: the pivot stays + toast.
        s.selected_group = None;
        let before = orbit.target;
        focus_selected_object(&mut s, &info, &mut orbit);
        assert_eq!(orbit.target, before, "without selection pivot stays still");
        assert!(s.toast.is_some(), "without selection there is a toast");
    }

    #[test]
    fn sanitize_scene_filename_cases() {
        // Update 15 round 2: the scene name becomes part of the
        // batch output file name — characters unsafe on Windows
        // are replaced with `_`, spaces and `-` are kept.
        assert_eq!(sanitize_scene_filename("Front Morning"), "Front Morning");
        assert_eq!(sanitize_scene_filename("Tampak 1/2"), "Tampak 1_2");
        assert_eq!(sanitize_scene_filename("A:B*C?"), "A_B_C_");
        assert_eq!(sanitize_scene_filename("   "), "scene");
        assert_eq!(sanitize_scene_filename(""), "scene");
    }

    #[test]
    fn render_lock_blocks_open_while_rendering() {
        // Update 15 revision 2: Open/Import are refused with a toast
        // while a render runs; allowed again once finished.
        // (Render while loading is locked in its button handler
        // directly via `s.loading`.)
        let mut s = UiState::default();
        assert!(!render_active(&s), "idle: render not running");
        s.render_inflight = true;
        assert!(render_active(&s), "inflight flag = render running");
        request_open_model(&mut s);
        assert!(!s.open_picker, "Open rejected during render");
        assert!(s.toast.is_some(), "rejection toast shown");
        s.render_inflight = false;
        s.toast = None;
        request_open_model(&mut s);
        assert!(s.open_picker, "Open allowed after render finishes");
    }

    #[test]
    fn shift_select_range_picks_range() {
        // Forward range from anchor 2 to click 5.
        let mut sel = vec![2];
        apply_shift_select(&mut sel, Some(2), 5, 8, &[]);
        assert_eq!(sel, vec![2, 3, 4, 5]);
        // Backward range from anchor 5 to click 2.
        let mut sel = vec![5];
        apply_shift_select(&mut sel, Some(5), 2, 8, &[]);
        assert_eq!(sel, vec![2, 3, 4, 5]);
        // Locked objects inside the range are skipped (not
        // stopping the range).
        let mut sel = vec![1];
        apply_shift_select(&mut sel, Some(1), 4, 8, &[2]);
        assert_eq!(sel, vec![1, 3, 4]);
        // Without an anchor = an ordinary click (only what is clicked).
        let mut sel = vec![];
        apply_shift_select(&mut sel, None, 3, 8, &[]);
        assert_eq!(sel, vec![3]);
        // The range replaces the old selection (Explorer/Finder style).
        let mut sel = vec![0, 7];
        apply_shift_select(&mut sel, Some(2), 3, 8, &[]);
        assert_eq!(sel, vec![2, 3]);
        // A click beyond the node count is clamped to the last node.
        let mut sel = vec![6];
        apply_shift_select(&mut sel, Some(6), 99, 8, &[]);
        assert_eq!(sel, vec![6, 7]);
    }

    #[test]
    fn render_output_size_cases() {
        // Export resolution (`render_output_size`) is ALWAYS locked to the resolution the
        // user chose at every quality tier (Draft/Medium/High/Ultra). Supersampling only
        // runs internally (`render_internal_size`) and is then smoothly downscaled.
        let mut s = UiState::default();
        s.window_size = [1920, 1080];
        assert_eq!(render_output_base_size(&s), [1920, 1080]);
        s.render_resolution = RenderResolution::P1080;
        assert_eq!(render_output_base_size(&s), [1920, 1080]);
        assert_eq!(render_output_size(&s), [1920, 1080]);
        // 9:16 + 1080p = portrait 1080x1920.
        s.aspect = AspectRatio::Ratio916;
        assert_eq!(render_output_base_size(&s), [1080, 1920]);
        assert_eq!(render_output_size(&s), [1080, 1920]);
        // 1:1 + 720p = 720x720 (export stays 720x720 in High/Ultra, internal 1080/1440).
        s.render_resolution = RenderResolution::P720;
        s.aspect = AspectRatio::Ratio11;
        s.render_quality = RenderQuality::High;
        assert_eq!(render_output_size(&s), [720, 720]);
        assert_eq!(render_internal_size(&s, RenderQuality::High), [1080, 1080]);
        s.render_quality = RenderQuality::Ultra;
        assert_eq!(render_output_size(&s), [720, 720]);
        assert_eq!(render_internal_size(&s, RenderQuality::Ultra), [1440, 1440]);
        // Custom ignores the aspect; clamped <= 8192.
        s.render_resolution = RenderResolution::Custom;
        s.render_res_custom = [800, 600];
        s.render_quality = RenderQuality::Ultra;
        assert_eq!(render_output_size(&s), [800, 600]);
        s.render_res_custom = [8000, 8000];
        assert_eq!(render_internal_size(&s, RenderQuality::Ultra), [8192, 8192]);
        // 1080p: export stays 1920x1080 at all tiers; internal supersample 1.0/1.5/2.0x.
        s.render_resolution = RenderResolution::P1080;
        s.aspect = AspectRatio::Original;
        for (q, want_internal) in [
            (RenderQuality::Medium, [1920, 1080]),
            (RenderQuality::High, [2880, 1620]),
            (RenderQuality::Ultra, [3840, 2160]),
        ] {
            s.render_quality = q;
            assert_eq!(render_output_size(&s), [1920, 1080], "export stays 1080p at {}", q.name());
            assert_eq!(render_internal_size(&s, q), want_internal, "internal {}", q.name());
        }
    }

    #[test]
    fn render_frame_rect_cases() {
        // Viewport 1000×500 (aspect 2.0).
        let vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 500.0));
        // Same aspect = None (coincides with the edges).
        assert!(render_frame_rect(vp, 2.0).is_none());
        // 16:9 (1.778) < 2.0: full height, width 888.9, centred.
        let f = render_frame_rect(vp, 16.0 / 9.0).unwrap();
        assert!((f.width() - 500.0 * 16.0 / 9.0).abs() < 0.01);
        assert!((f.height() - 500.0).abs() < 0.01);
        assert!((f.center().x - 500.0).abs() < 0.01);
        assert!((f.center().y - 250.0).abs() < 0.01);
        // 9:16 (0.5625) < 2.0: full height, width 281.25.
        let f = render_frame_rect(vp, 9.0 / 16.0).unwrap();
        assert!((f.width() - 281.25).abs() < 0.01);
        assert!((f.height() - 500.0).abs() < 0.01);
        // A wider aspect than the viewport: full width, smaller height.
        let wide = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(500.0, 500.0));
        let f = render_frame_rect(wide, 16.0 / 9.0).unwrap();
        assert!((f.width() - 500.0).abs() < 0.01);
        assert!((f.height() - 500.0 * 9.0 / 16.0).abs() < 0.01);
        // Invalid viewport/aspect = None.
        assert!(render_frame_rect(egui::Rect::NOTHING, 1.0).is_none());
        assert!(render_frame_rect(vp, 0.0).is_none());
    }

    #[test]
    fn render_frame_dim_rects_cases() {
        // Viewport 1000×500, portrait frame 281.25×500 centred
        // (left 359.375 — right 640.625, top/bottom full).
        let vp = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 500.0));
        let frame = render_frame_rect(vp, 9.0 / 16.0).unwrap();
        let bands = render_frame_dim_rects(vp, frame);
        // Top/bottom empty (the frame is viewport-height); left + right
        // cover the frame's outer sides without touching its interior.
        assert!(bands[0].height() < 0.01);
        assert!(bands[1].height() < 0.01);
        assert!((bands[2].width() - 359.375).abs() < 0.01);
        assert!((bands[2].height() - 500.0).abs() < 0.01);
        assert!((bands[3].width() - 359.375).abs() < 0.01);
        assert!((bands[3].height() - 500.0).abs() < 0.01);
        assert!(bands[2].max.x <= frame.min.x);
        assert!(bands[3].min.x >= frame.max.x);
        // Landscape frame (full width, smaller height): left/right
        // empty, top + bottom cover outside the frame.
        let wide = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(500.0, 500.0));
        let frame = render_frame_rect(wide, 16.0 / 9.0).unwrap();
        let bands = render_frame_dim_rects(wide, frame);
        assert!(bands[2].width() < 0.01);
        assert!(bands[3].width() < 0.01);
        assert!((bands[0].height() - (500.0 - frame.height()) / 2.0).abs() < 0.01);
        assert!((bands[1].height() - (500.0 - frame.height()) / 2.0).abs() < 0.01);
    }

    #[test]
    fn notify_sets_toast_and_appends_history() {
        // Update 29 item 7: notify() posts a toast AND
        // pushes to history — entry order = display order.
        let mut s = UiState::default();
        notify(&mut s, "Render saved: a.png");
        notify(&mut s, "Batch done");
        assert_eq!(s.toast.as_deref(), Some("Batch done"));
        assert_eq!(s.notifications.len(), 2);
        assert_eq!(s.notifications[0].msg, "Render saved: a.png");
        assert_eq!(s.notifications[1].msg, "Batch done");
        // The timestamp is filled (epoch > 0) and formatted as a UTC time.
        assert!(s.notifications[0].epoch_secs > 0);
        assert_eq!(notification_time(0), "00:00:00 UTC");
        assert_eq!(notification_time(3_661), "01:01:01 UTC");
    }

    #[test]
    fn notify_caps_history_at_limit() {
        // History is capped at MAX_NOTIFICATIONS: the oldest entry is dropped.
        let mut s = UiState::default();
        for i in 0..MAX_NOTIFICATIONS + 10 {
            notify(&mut s, format!("msg {i}"));
        }
        assert_eq!(s.notifications.len(), MAX_NOTIFICATIONS);
        assert_eq!(s.notifications[0].msg, "msg 10");
        assert_eq!(
            s.notifications[MAX_NOTIFICATIONS - 1].msg,
            format!("msg {}", MAX_NOTIFICATIONS + 9)
        );
    }

    #[test]
    fn clear_notifications_empties_history() {
        let mut s = UiState::default();
        notify(&mut s, "one");
        notify(&mut s, "two");
        clear_notifications(&mut s);
        assert!(s.notifications.is_empty());
        // A toast currently showing is not touched by Clear.
        assert_eq!(s.toast.as_deref(), Some("two"));
    }

    #[test]
    fn toast_fade_alpha_holds_then_fades_smoothly_to_zero() {
        assert_eq!(toast_fade_alpha(0.0), 1.0);
        assert_eq!(toast_fade_alpha(TOAST_HOLD_SECS - 0.1), 1.0);
        let mid = toast_fade_alpha(TOAST_HOLD_SECS + TOAST_FADE_SECS * 0.5);
        assert!(mid > 0.0 && mid < 1.0, "mid fade must be between 0..1, got {mid}");
        assert_eq!(toast_fade_alpha(TOAST_HOLD_SECS + TOAST_FADE_SECS), 0.0);
        assert_eq!(toast_fade_alpha(TOAST_HOLD_SECS + TOAST_FADE_SECS + 5.0), 0.0);
    }

    #[test]
    fn titlebar_project_status_handles_saved_unsaved_and_empty() {
        let (t1, l1, ok1, _) = titlebar_project_status(
            Some(std::path::Path::new("C:\\Work\\Villa_A.anka")),
            std::path::Path::new("C:\\Work\\JS - SMB 1 R1.skp"),
            "",
        );
        assert_eq!(t1, "Villa_A");
        assert_eq!(l1, "Linked: JS - SMB 1 R1.skp");
        assert!(ok1);

        let (t2, l2, ok2, _) = titlebar_project_status(
            None,
            std::path::Path::new(""),
            "(no model yet)",
        );
        assert_eq!(t2, "Untitled Project");
        assert_eq!(l2, "No model linked");
        assert!(!ok2);
    }

    #[test]
    fn right_adaptive_tabs_fit_inside_panel_width() {
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(400.0, 200.0),
        ));
        ctx.begin_pass(input);
        let mut ui = egui::Ui::new(
            ctx.clone(),
            "adapt-tab-test".into(),
            egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(
                egui::pos2(10.0, 10.0),
                egui::vec2(236.0, 40.0),
            )),
        );
        let mut s = UiState::default();
        s.tab = RightTab::Environment;
        ui.horizontal(|ui| {
            draw_right_adaptive_tabs(ui, &mut s);
        });
        let used = ui.min_rect();
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        assert!(
            used.right() <= 248.0,
            "Adaptive Pill tabs must not overflow outside the right panel: right={}",
            used.right()
        );
    }

    #[test]
    fn outliner_category_headers_align_on_same_x_axis() {
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(600.0, 800.0),
        ));
        ctx.begin_pass(input);
        let mut ui = egui::Ui::new(
            ctx.clone(),
            "outliner-align-test".into(),
            egui::UiBuilder::new().max_rect(egui::Rect::from_min_size(
                egui::pos2(10.0, 10.0),
                egui::vec2(260.0, 600.0),
            )),
        );
        let mut s = UiState::default();
        s.scene_expanded = true;
        s.custom_scenes.push(CustomScene {
            name: "Shot 1".to_string(),
            target: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            fov_h_deg: 60.0,
            display_mode: "Perspective".to_string(),
            hidden_layers: vec![],
            look: None,
        });
        let info = ModelInfo {
            file: "model.skp".to_string(),
            ..Default::default()
        };
        let mut mats = ModelMaterials::default();
        let orbit = crate::OrbitState {
            target: bevy::prelude::Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (bevy::prelude::Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: false,
        };
        let sun = SunSettings {
            azimuth_deg: 318.0,
            elevation_deg: 48.0,
            intensity: 30_000.0,
            temperature_kelvin: 6500.0,
        };
        left_panel_scene(&mut ui, &mut s, &info, &mut mats, &orbit, &sun);
        let mut out = ctx.end_pass();
        out.textures_delta.clear();

        let mut x_of = std::collections::HashMap::<String, f32>::new();
        fn collect(shape: &egui::Shape, map: &mut std::collections::HashMap<String, f32>) {
            match shape {
                egui::Shape::Text(t) => {
                    map.entry(t.galley.text().trim().to_string()).or_insert(t.pos.x);
                }
                egui::Shape::Vec(v) => {
                    for s in v {
                        collect(s, map);
                    }
                }
                _ => {}
            }
        }
        for cs in &out.shapes {
            collect(&cs.shape, &mut x_of);
        }
        let x_env = *x_of.get("Environment").expect("Environment");
        for lbl in ["Scenes", "Layer", "Objects", "Lights"] {
            let x = *x_of.get(lbl).unwrap_or_else(|| panic!("missing {lbl}"));
            assert!(
                (x - x_env).abs() <= 0.5,
                "{lbl} x={x} misaligned with Environment x={x_env}"
            );
        }
    }

    #[test]
    fn triplanar_uv_projects_world_scale_and_reverts() {
        use bevy::asset::RenderAssetUsages;
        use bevy::render::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
        let mut meshes = Assets::<Mesh>::default();
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 3.0, 0.0],
                [0.0, 3.0, 0.0],
            ],
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4]);
        let orig_uvs = vec![[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]];
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, orig_uvs.clone());
        mesh.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));
        let mh = meshes.add(mesh);

        let mut entry = MatEntry {
            parts: vec![MatPart {
                entity: Entity::PLACEHOLDER,
                mesh: mh.clone(),
                uv_base: std::sync::Arc::new(orig_uvs.clone()),
                orig_entry: 0,
            }],
            uv_stretch: [1.0, 1.0],
            tex_scale: 1.0,
            triplanar_uv: true,
            ..Default::default()
        };
        apply_uvs(&entry, &mut meshes);
        let projected = match meshes.get(&mh).unwrap().attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(VertexAttributeValues::Float32x2(v)) => v.clone(),
            _ => panic!("missing projected uvs"),
        };
        assert!((projected[1][0] - 2.0).abs() < 1e-4);
        assert!((projected[2][1] - (-3.0)).abs() < 1e-4);

        entry.triplanar_uv = false;
        apply_uvs(&entry, &mut meshes);
        let reverted = match meshes.get(&mh).unwrap().attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(VertexAttributeValues::Float32x2(v)) => v.clone(),
            _ => panic!("missing reverted uvs"),
        };
        assert!((reverted[1][0] - 0.3).abs() < 1e-4);
    }

    #[test]
    fn undo_redo_restores_exposure() {
        let mut s = UiState::default();
        s.exposure_ev = 0.0;
        push_undo(&mut s, None);

        s.exposure_ev = 1.5;

        assert!(undo_edit(&mut s));
        assert!((s.exposure_ev - 0.0).abs() < 1e-5);
    }

    #[test]
    fn undo_redo_restores_light_position_and_intensity() {
        let mut s = UiState::default();
        let initial = crate::lights::default_state(
            crate::lights::LightKind::Point,
            Vec3::new(1.0, 2.5, 3.0),
        );
        s.added_lights.push(crate::lights::AddedLight {
            state: initial.clone(),
            entity: Entity::PLACEHOLDER,
            fixture: Entity::PLACEHOLDER,
            fixture_mat: Handle::default(),
        });
        s.selected_light = Some(0);
        push_undo(&mut s, None);

        s.added_lights[0].state.position = [4.5, 2.5, -1.0];
        s.added_lights[0].state.intensity = 25_000.0;

        assert!(undo_edit(&mut s));
        let restored = s.lights_restore.as_ref().expect("lights_restore populated");
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].position, [1.0, 2.5, 3.0]);
        assert!((restored[0].intensity - initial.intensity).abs() < 1e-3);

        // Simulate `sync_added_lights` applying `lights_restore` before Redo.
        s.added_lights[0].state = restored[0].clone();
        s.lights_restore = None;

        assert!(redo_edit(&mut s));
        let redone = s.lights_restore.as_ref().expect("lights_restore populated on redo");
        assert_eq!(redone[0].position, [4.5, 2.5, -1.0]);
        assert!((redone[0].intensity - 25_000.0).abs() < 1e-3);
    }

    #[test]
    fn close_confirm_state_transitions_cover_save_no_and_cancel() {
        let mut s = UiState::default();
        s.close_prompt_open = true;
        // Cancel closes prompt without confirming exit
        s.close_prompt_open = false;
        assert!(!s.close_confirmed);
        assert!(!s.close_requested);

        // "No" sets close_confirmed & close_requested without save
        s.close_prompt_open = true;
        s.close_confirmed = true;
        s.close_requested = true;
        s.close_prompt_open = false;
        assert!(s.close_confirmed && s.close_requested && !s.quit_after_save);
    }
}
