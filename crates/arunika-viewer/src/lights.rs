//! Added lights — the Lights menu in the toolbar (Point / Spot / Strip /
//! Rect / Disc Light).
//!
//! Each light = one Bevy light component (`PointLight`,
//! `SpotLight`, or `RectLight` — the last one needs the cargo feature
//! `area_light_luts`) + one emissive fixture mesh (sphere / panel /
//! strip / disc) so the light's position is visible in the viewport.
//! The fixture is a separate entity (not a child) and
//! is synced every frame by [`sync_added_lights`], so
//! the Inspector only needs to edit `LightState` and the Bevy components
//! follow.
//!
//! Lights are stored in [`crate::arunika_ui::UiState::added_lights`]
//! (not their own resource) so the Inspector tab can edit them
//! without adding parameters to the `ui_panel` system — Bevy limits
//! function systems to 16 parameters. Lights are also saved in the
//! `.anka` project file (see `project.rs`) and survive a model reload —
//! lights belong to the scene, not to the model.

use bevy::color::LinearRgba;
use bevy::light::{NotShadowCaster, NotShadowReceiver, PointLight, RectLight, SpotLight};
// Cuboid / Cylinder / Sphere come from bevy::prelude (shape::prelude)
// — in Bevy 0.20 these shapes live in the bevy_shape crate, not
// bevy::math::primitives or bevy::mesh::primitives.
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::arunika_ui::{notify, UiState};
use crate::OrbitState;

/// Kinds of added light that can be added from the Lights menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightKind {
    Point,
    Spot,
    Rect,
    Strip,
    Disc,
}

impl LightKind {
    pub fn label(self) -> &'static str {
        match self {
            LightKind::Point => "Point Light",
            LightKind::Spot => "Spotlight",
            LightKind::Rect => "Rect Light",
            LightKind::Strip => "Strip Light",
            LightKind::Disc => "Disc Light",
        }
    }

    /// Directional light kinds that aim along `-Z` (`Spot`, `Rect`, `Strip`, `Disc`).
    /// `Point` radiates omnidirectionally.
    pub fn has_direction(self) -> bool {
        matches!(
            self,
            LightKind::Spot | LightKind::Rect | LightKind::Strip | LightKind::Disc
        )
    }

    /// All 5 light kinds support shadows (`Rect`/`Strip` use a wide shadow-casting proxy SpotLight in Bevy).
    #[allow(dead_code)]
    pub fn casts_shadow(self) -> bool {
        matches!(
            self,
            LightKind::Point | LightKind::Spot | LightKind::Rect | LightKind::Strip | LightKind::Disc
        )
    }
}

/// The serializable state of one added light — this is what
/// is stored in the `.anka` project file. Color is stored as sRGB
/// 0..1 (as edited by the egui color picker), position in Bevy-space meters
/// (Y up).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LightState {
    pub name: String,
    pub kind: LightKind,
    pub position: [f32; 3],
    /// Light direction (unit vector, the light's local -Z axis). Only
    /// used by Spot/Rect/Strip; Point/Disc ignore it.
    pub direction: [f32; 3],
    pub color: [f32; 3],
    /// Color temperature in Kelvin (2000 warm – 6500 cool):
    /// the Temperature slider in the Inspector writes `color` from this value.
    /// Old projects (without this field) load as 4000 K (warm neutral).
    #[serde(default = "default_light_temperature")]
    pub temperature_kelvin: f32,
    /// Light power in lumens.
    pub intensity: f32,
    /// Range in meters.
    pub range: f32,
    /// Size in meters: fixture diameter for Point/Spot/Disc,
    /// panel width for Rect/Strip.
    pub size: f32,
    /// Spotlight cone angle in degrees (Spot only).
    pub inner_angle_deg: f32,
    pub outer_angle_deg: f32,
    pub on: bool,
    /// Fixture (the sphere/panel/disc marking the light) visible in
    /// the viewport. Off = only the light remains (the fixture
    /// is hidden, the light stays on). Old projects (without
    /// this field) load as `true` — the fixture stays visible.
    #[serde(default = "default_fixture_visible")]
    pub fixture_visible: bool,
    /// Casts shadows (shadow map). Point/Spot/Disc only;
    /// Rect/Strip ignore it because Bevy RectLight cannot
    /// cast shadows. Old .anka projects (without this field) load
    /// as `false` — old lights stay shadowless until
    /// the toggle is turned on; new lights default per kind.
    pub cast_shadow: bool,
    /// optional Bevy-space local `+X` axis hint so rotated `Rect` / `Strip`
    /// lights preserve roll/yaw orientation (including when pointing straight down `-Y`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right_axis: Option<[f32; 3]>,
    /// Identifies lights synced from SketchUp Luma Link (`None` for manual Arunika lights).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_sync_key: Option<String>,
    /// "Light only": the light only illuminates (diffuse), with no
    /// specular highlight mimicking the shape of its source (round for Point,
    /// square for Rect) — the radius becomes `LIGHT_ONLY_RADIUS`.
    /// Shadows can STILL be on: `cast_shadow` is independent —
    /// `sync_shadow_quality` turns off PCSS for this light only
    /// (its shadows become hard, not soft), because a PCSS penumbra
    /// from a 5 m radius would erase its shadows (user request
    /// 2026-11-25). Point/Spot/Disc: the radius becomes `LIGHT_ONLY_RADIUS`
    /// (the highlight spreads until invisible; diffuse is
    /// unaffected by radius). Rect/Strip: the RectLight is turned off, replaced
    /// by a wide-angle + huge-radius substitute SpotLight
    /// (Bevy RectLight has no radius — its boxy highlight comes from LTC,
    /// which cannot be spread). Old projects load as `false` — the old behavior.
    #[serde(default)]
    pub light_only: bool,
    /// Optional IES photometric profile (`"preset:downlight_45"`, ..., or on-disk `.ies` path).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ies_profile: Option<String>,
    /// Optional user-assigned light group name (Ctrl+G in Arunika).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Shared SketchUp ComponentDefinition identifier (`ldef_...` / `ldeid_...`) so identical
    /// SketchUp light instances can share properties together when linked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition_name: Option<String>,
}

impl Default for LightState {
    fn default() -> Self {
        LightState {
            name: String::new(),
            kind: LightKind::Point,
            position: [0.0, 2.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            color: kelvin_to_rgb(4000.0),
            temperature_kelvin: 4000.0,
            intensity: 1_000.0,
            range: 12.0,
            size: 0.16,
            inner_angle_deg: 0.0,
            outer_angle_deg: 45.0,
            on: true,
            cast_shadow: false,
            fixture_visible: false,
            light_only: false,
            ies_profile: None,
            right_axis: None,
            live_sync_key: None,
            group: None,
            definition_key: None,
            definition_name: None,
        }
    }
}

/// One added light currently alive in the scene: its state
/// (edited in the Inspector / saved in the project) + its Bevy light entity +
/// fixture entity + fixture material.
pub struct AddedLight {
    pub state: LightState,
    pub entity: Entity,
    pub fixture: Entity,
    pub fixture_mat: Handle<StandardMaterial>,
}

fn default_light_temperature() -> f32 {
    4000.0
}

fn default_fixture_visible() -> bool {
    false
}

/// Light color (sRGB 0..1) from a Kelvin color temperature — the
/// Tanner Helland approximation (Neil Babbitt), used by most color
/// pickers. 2000 K = dusk orange, 4000 K = warm neutral, 6500 K =
/// midday white, 10000 K = cold blue. Clamped to 1000..12000 K so
/// the logarithms below are never negative / infinite.
pub fn kelvin_to_rgb(kelvin: f32) -> [f32; 3] {
    let t = (kelvin.clamp(1000.0, 12000.0) / 100.0).max(1.0);
    let (r, g, b) = if t <= 66.0 {
        let r = 255.0;
        let g = 99.4708025861 * t.ln() - 161.1195681661;
        let b = if t <= 19.0 {
            0.0
        } else {
            138.5177312231 * (t - 10.0).ln() - 305.0447927307
        };
        (r, g, b)
    } else {
        let r = 329.698727446 * (t - 60.0).powf(-0.1332047592);
        let g = 288.1221695283 * (t - 60.0).powf(-0.0755148492);
        (r, g, 255.0)
    };
    [
        (r / 255.0).clamp(0.0, 1.0),
        (g / 255.0).clamp(0.0, 1.0),
        (b / 255.0).clamp(0.0, 1.0),
    ]
}

/// Photometric starting values per light kind (`1.0x` real-world lumens).
pub fn default_state(kind: LightKind, position: Vec3) -> LightState {
    let mut s = LightState {
        kind,
        position: position.to_array(),
        ..LightState::default()
    };
    s.cast_shadow = false;
    s.light_only = false;
    match kind {
        LightKind::Point => {
            s.intensity = 1_000.0;
            s.range = 12.0;
            s.size = 0.16;
        }
        LightKind::Spot => {
            s.intensity = 1_200.0;
            s.range = 20.0;
            s.size = 0.12;
        }
        LightKind::Rect => {
            s.intensity = 2_400.0;
            s.range = 20.0;
            s.size = 0.6;
        }
        LightKind::Strip => {
            s.intensity = 1_800.0;
            s.range = 16.0;
            s.size = 1.2;
        }
        LightKind::Disc => {
            s.intensity = 1_000.0;
            s.range = 15.0;
            s.size = 0.20;
        }
    }
    s
}

/// Rotation that turns the local -Z axis (the Bevy light direction) toward `dir`,
/// with roll stable against the world Y axis. A shortest arc
/// (`from_rotation_arc`) leaves roll free: for a diagonal direction
/// (a slanted surface), the fixture's local X/Y axes end up diagonal —
/// the Rect/Strip/Disc panel looks tilted even though the light direction is correct
/// (user report 2026-11-25: "sumbu x y z lampu masih miring").
/// Here the local X axis is made as horizontal as possible (perpendicular
/// to world Y), so the panel stays "level" whichever way it faces.
/// A zero or near-zero direction is treated as "down" (-Y).
pub fn rotation_for_direction(dir: Vec3) -> Quat {
    let d = dir.normalize_or_zero();
    if d == Vec3::ZERO {
        return Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    }
    // Local Z axis = -dir (because local -Z is what maps to dir).
    let z = -d;
    // Local X = perpendicular to world Y and local Z — as horizontal
    // as possible. If dir is parallel to Y (a ceiling/floor light),
    // the fallback X = world +X (same result as the shortest arc:
    // the panel stays axis-aligned).
    let x = Vec3::Y.cross(z).normalize_or_zero();
    let x = if x == Vec3::ZERO { Vec3::X } else { x };
    let y = z.cross(x);
    Quat::from_mat3(&Mat3::from_cols(x, y, z))
}

/// Rotation that maps local `-Z` to `dir` and, when `right_hint` is supplied
/// and not parallel to `dir`, aligns local `+X` to `right_hint` projected perpendicular
/// to `dir`. Falls back to [`rotation_for_direction`] otherwise.
pub fn rotation_for_light(dir: Vec3, right_hint: Option<Vec3>) -> Quat {
    if let Some(r) = right_hint {
        let d = dir.normalize_or_zero();
        let d = if d == Vec3::ZERO { Vec3::NEG_Y } else { d };
        let z = -d;
        let x = (r - z * r.dot(z)).normalize_or_zero();
        if x.length_squared() > 1e-6 {
            let y = z.cross(x);
            return Quat::from_mat3(&Mat3::from_cols(x, y, z));
        }
    }
    rotation_for_direction(dir)
}

/// Fixture scale (unit mesh) by kind and size.
fn fixture_scale(kind: LightKind, size: f32) -> Vec3 {
    match kind {
        LightKind::Point | LightKind::Spot => Vec3::splat(size),
        LightKind::Rect => Vec3::new(size, size, 1.0),
        LightKind::Strip => Vec3::new(size, 1.0, 1.0),
        LightKind::Disc => Vec3::new(size, size, 1.0),
    }
}

fn fixture_mesh(kind: LightKind, meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
    match kind {
        LightKind::Point => meshes.add(Mesh::from(Sphere::new(0.46))),
        // Spot: recessed circular front lens (canister body lives on housing child).
        LightKind::Spot => meshes.add(
            Mesh::from(Cylinder::new(0.42, 0.03))
                .rotated_by(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        ),
        // Thin inset diffuser panel — housing bezel + opaque backplate live on child.
        LightKind::Rect => meshes.add(Mesh::from(Cuboid::new(0.92, 0.60, 0.014))),
        LightKind::Strip => meshes.add(Mesh::from(Cuboid::new(0.98, 0.055, 0.014))),
        // Thin circular diffuser oriented with flat face along local -Z.
        LightKind::Disc => meshes.add(
            Mesh::from(Cylinder::new(0.42, 0.012))
                .rotated_by(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        ),
    }
}

fn fixture_housing_spec(
    kind: LightKind,
    meshes: &mut Assets<Mesh>,
) -> Vec<(Handle<Mesh>, Transform)> {
    let mut parts = Vec::new();
    match kind {
        LightKind::Point => {
            // Top dark anodized socket collar on bulb.
            let collar = meshes.add(Mesh::from(Cylinder::new(0.24, 0.22)));
            parts.push((collar, Transform::from_xyz(0.0, 0.42, 0.0)));
        }
        LightKind::Spot => {
            // Tapered canister body + outer trim flange behind -Z lens.
            let can = meshes.add(
                Mesh::from(Cylinder::new(0.48, 0.72))
                    .rotated_by(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            );
            let flange = meshes.add(
                Mesh::from(Cylinder::new(0.56, 0.07))
                    .rotated_by(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            );
            parts.push((can, Transform::from_xyz(0.0, 0.0, 0.37)));
            parts.push((flange, Transform::from_xyz(0.0, 0.0, 0.04)));
        }
        LightKind::Rect => {
            // Outer architectural bezel & opaque backplate blocking rear glow.
            let body = meshes.add(Mesh::from(Cuboid::new(1.0, 0.66, 0.026)));
            parts.push((body, Transform::from_xyz(0.0, 0.0, 0.016)));
        }
        LightKind::Strip => {
            // Slim extruded aluminum channel backing the LED diffuser.
            let body = meshes.add(Mesh::from(Cuboid::new(1.0, 0.085, 0.026)));
            parts.push((body, Transform::from_xyz(0.0, 0.0, 0.016)));
        }
        LightKind::Disc => {
            // Recessed downlight trim ring + shallow housing can behind -Z diffuser.
            let flange = meshes.add(
                Mesh::from(Cylinder::new(0.50, 0.024))
                    .rotated_by(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            );
            let can = meshes.add(
                Mesh::from(Cylinder::new(0.44, 0.16))
                    .rotated_by(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            );
            parts.push((flange, Transform::from_xyz(0.0, 0.0, 0.012)));
            parts.push((can, Transform::from_xyz(0.0, 0.0, 0.095)));
        }
    }
    parts
}

/// Fixture surface luminance (cd/m²) from lumens and emitting area
/// — diffuse emitter: L = Φ / (π·A). Used as the fixture material's
/// `emissive` (unlit), so the sphere/panel glows
/// as bright as its lumens. The old fixed value (×2.0) reads ~0.0002
/// at EV13/EV10 exposure — practically black.
/// Emitting area per kind: Point/Spot sphere r=size/2 -> A = π·size²;
/// Rect panel size × 0.66·size; Strip size × 0.08; Disc both sides of
/// the disc r=size/2 -> A = π·size²/2. Clamped to 0..=100,000 so
/// a tiny fixture + huge lumens does not blow up.
pub fn fixture_emissive_luminance(kind: LightKind, size: f32, lumens: f32) -> f32 {
    if !(lumens > 0.0) || !(size > 0.0) {
        return 0.0;
    }
    let area = match kind {
        LightKind::Point | LightKind::Spot => std::f32::consts::PI * size * size,
        LightKind::Rect => 0.66 * size * size,
        LightKind::Strip => size * 0.08,
        LightKind::Disc => std::f32::consts::PI * size * size / 2.0,
    };
    (lumens / (std::f32::consts::PI * area)).clamp(0.0, 100_000.0)
}

/// Physical emissive proxy light multiplier (`1.0x` true physical lumens).
pub const RENDER_LUMEN_MULTIPLIER: f32 = 1.0;

/// Photometric added-light multiplier (`16.0x` calibrated against Arunika's
/// EV 12.3–14.8 interior/daylight exposure range so default 1,000 lm lights
/// produce a clean soft fill without blowing out, 15k lm lights fill rooms,
/// and 500k lm lights punch through noon sun). Shared 1:1 with Studio Path Tracer.
pub const LIGHT_OBJECT_RENDER_MULTIPLIER: f32 = 16.0;

/// Physical surface luminance (`cd/m^2`) per `1.0` unit of material `emissive_intensity`
/// (`1.0` = `60 cd/m^2` soft ambient glow, `5.0` = `300 cd/m^2` architectural diffuser/screen at EV 14.8).
pub const EMISSIVE_UNIT_NITS: f32 = 60.0;

/// Disc downlight cone angles (~150 deg outer hemisphere, zero backward ceiling spill).
pub const DISC_SPOT_INNER_RAD: f32 = 55.0_f32.to_radians();
pub const DISC_SPOT_OUTER_RAD: f32 = 75.0_f32.to_radians();

/// Valid Spot cone angles: inner 0..=85°, outer must not be smaller than inner
/// (Bevy panics if it is) and at most 89°. Used by the UI editor
/// (the Outer angle slider's minimum = the current inner angle)
/// AND by `sync_added_lights` as a safety net —
/// previously the clamp only lived in sync, so the UI showed "5°"
/// while the render used 37° (a silent clamp), and the Outer angle slider
/// dragged below the Inner angle felt broken
/// (user report 2026-11-25, screenshot: inner 37° / outer 5°).
pub fn normalize_spot_angles(inner_deg: f32, outer_deg: f32) -> (f32, f32) {
    let inner = inner_deg.clamp(0.0, 85.0);
    let outer = outer_deg.clamp(inner, 89.0);
    (inner, outer)
}

/// Physical radius of an added light's source: half the fixture diameter (`0.02..=2.0 m`)
/// for crisp specular reflections and physically proportioned PCSS soft shadows.
pub fn light_radius(size: f32) -> f32 {
    (size * 0.5).clamp(0.02, 2.0)
}

/// Radius while "Light only" is active (spreads the point-proxy specular highlight cleanly
/// into a subtle sheen on glossy floors without creating a bright circular ball).
pub const LIGHT_ONLY_RADIUS: f32 = 4.5;

/// Cone angles of the panel substitute SpotLight (Rect/Strip) while shadowed or in "Light only" mode.
pub const LIGHT_ONLY_SPOT_INNER_RAD: f32 = 0.95;
pub const LIGHT_ONLY_SPOT_OUTER_RAD: f32 = 1.48;

pub fn spawn_light(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    std_mats: &mut Assets<StandardMaterial>,
    lights: &mut Vec<AddedLight>,
    mut state: LightState,
) -> usize {
    if state.name.is_empty() {
        let n = lights.iter().filter(|l| l.state.kind == state.kind).count() + 1;
        state.name = format!("{} {n}", state.kind.label());
    }
    let color = Color::srgb(state.color[0], state.color[1], state.color[2]);
    let pos = Vec3::from(state.position);
    let rot = rotation_for_light(Vec3::from(state.direction), state.right_axis.map(Vec3::from));
    let transform = Transform::from_translation(pos).with_rotation(rot);
    let intensity = if state.on { state.intensity } else { 0.0 };
    // Rendered light = lumens × light object multiplier (UI still shows the original lumens).
    let render_intensity = intensity * LIGHT_OBJECT_RENDER_MULTIPLIER;
    // Physical light-source radius = half the fixture diameter —
    // used by PCSS (Soft Shadows) as the source size: the bigger
    // the fixture, the softer its shadows. Default size 0.16 m
    // -> 0.08 m radius (previously a fixed 0.05 m). "Light only": a huge
    // radius from birth (sync corrects it every frame too).
    let radius = if state.light_only {
        LIGHT_ONLY_RADIUS
    } else {
        light_radius(state.size)
    };
    // Fixture: unlit material + emissive following the lumens (and picked up
    // by Bloom), casting / receiving no shadows.
    let fixture_mat = std_mats.add(StandardMaterial {
        base_color: color,
        emissive: color.to_linear()
            * fixture_emissive_luminance(state.kind, state.size, intensity),
        unlit: true,
        ..default()
    });
    // Explicit Visibility: Mesh3d only requires Transform,
    // so without this the fixture has NO Visibility component —
    // sync_added_lights cannot hide it (the bulb stays visible even when
    // the light is off) and the Fixture toggle does nothing.
    let fixture_vis = if state.on && state.fixture_visible {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    let housing_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb(0.14, 0.15, 0.18),
        perceptual_roughness: 0.55,
        metallic: 0.35,
        ..default()
    });
    let housing_parts = fixture_housing_spec(state.kind, meshes);
    let fixture = commands
        .spawn((
            Mesh3d(fixture_mesh(state.kind, meshes)),
            MeshMaterial3d(fixture_mat.clone()),
            Transform::from_translation(pos)
                .with_rotation(rot)
                .with_scale(fixture_scale(state.kind, state.size)),
            fixture_vis,
            NotShadowCaster,
            NotShadowReceiver,
        ))
        .with_children(|parent| {
            for (h_mesh, h_tf) in housing_parts {
                parent.spawn((
                    Mesh3d(h_mesh),
                    MeshMaterial3d(housing_mat.clone()),
                    h_tf,
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
            }
        })
        .id();
    let entity = match state.kind {
        LightKind::Point => commands
            .spawn((
                transform,
                PointLight {
                    color,
                    intensity: render_intensity,
                    range: state.range,
                    radius,
                    shadow_maps_enabled: state.cast_shadow,
                    contact_shadows_enabled: state.cast_shadow,
                    soft_shadows_enabled: !state.light_only,
                    ..default()
                },
            ))
            .id(),
        LightKind::Disc => commands
            .spawn((
                transform,
                SpotLight {
                    color,
                    intensity: render_intensity,
                    range: state.range,
                    radius,
                    inner_angle: DISC_SPOT_INNER_RAD,
                    outer_angle: DISC_SPOT_OUTER_RAD,
                    shadow_maps_enabled: state.cast_shadow,
                    contact_shadows_enabled: state.cast_shadow,
                    soft_shadows_enabled: !state.light_only,
                    ..default()
                },
            ))
            .id(),
        LightKind::Spot => commands
            .spawn((
                transform,
                SpotLight {
                    color,
                    intensity: render_intensity,
                    range: state.range,
                    radius,
                    inner_angle: state.inner_angle_deg.to_radians(),
                    outer_angle: state.outer_angle_deg.to_radians(),
                    shadow_maps_enabled: state.cast_shadow,
                    contact_shadows_enabled: state.cast_shadow,
                    soft_shadows_enabled: !state.light_only,
                    ..default()
                },
            ))
            .id(),
        LightKind::Rect | LightKind::Strip => {
            let use_spot_proxy = state.cast_shadow || state.light_only;
            commands
                .spawn((
                    transform,
                    RectLight {
                        color,
                        intensity: if use_spot_proxy { 0.0 } else { render_intensity },
                        range: state.range,
                        width: state.size,
                        height: if state.kind == LightKind::Strip {
                            0.08
                        } else {
                            state.size * 0.66
                        },
                    },
                    SpotLight {
                        color,
                        intensity: if use_spot_proxy { render_intensity } else { 0.0 },
                        range: state.range,
                        radius,
                        inner_angle: LIGHT_ONLY_SPOT_INNER_RAD,
                        outer_angle: LIGHT_ONLY_SPOT_OUTER_RAD,
                        shadow_maps_enabled: state.cast_shadow,
                        ..default()
                    },
                ))
                .id()
        }
    };
    lights.push(AddedLight {
        state,
        entity,
        fixture,
        fixture_mat,
    });
    lights.len() - 1
}

/// Remove one light (light + fixture) from the scene and the list.
pub fn despawn_light(commands: &mut Commands, lights: &mut Vec<AddedLight>, idx: usize) {
    if idx >= lights.len() {
        return;
    }
    let l = lights.remove(idx);
    commands.entity(l.entity).despawn();
    commands.entity(l.fixture).despawn();
}

/// Change an added light's kind (e.g. Point → Rect): delete + recreate
/// it with the new kind — the fixture (sphere/panel/disc) and
/// light component follow the new kind, all other state (name,
/// position, direction, color, temperature, lumens, range, size,
/// angles, on, shadows, fixture, Light only) is kept.
/// Returns the light's new index in the list (the new light
/// is always at the end of the list). User request 2026-11-25.
pub fn change_light_kind(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    std_mats: &mut Assets<StandardMaterial>,
    lights: &mut Vec<AddedLight>,
    idx: usize,
    new_kind: LightKind,
) -> usize {
    let mut state = lights[idx].state.clone();
    state.kind = new_kind;
    despawn_light(commands, lights, idx);
    spawn_light(commands, meshes, std_mats, lights, state)
}

/// Remove all added lights (used by New Project and when a new project
/// is opened — so old lights do not pile up).
pub fn clear_lights(commands: &mut Commands, lights: &mut Vec<AddedLight>) {
    for l in lights.drain(..) {
        commands.entity(l.entity).despawn();
        commands.entity(l.fixture).despawn();
    }
}

/// Per-frame system: create the light requested by the Lights dropdown,
/// clear lights on New Project, then apply `LightState` to
/// the Bevy components (transform, color, intensity, range, angles,
/// panel size, visibility, shadows, and fixture material).
///
/// Intensity is written as 0 when the light is off — a safety net alongside
/// `Visibility::Hidden`, so a light that is off truly stays dark even if
/// Bevy ever ignores light visibility.
pub fn sync_added_lights(
    mut commands: Commands,
    mut ui_state: ResMut<UiState>,
    orbit: Res<OrbitState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
    mut transforms: Query<&mut Transform>,
    mut point_q: Query<&mut PointLight>,
    mut spot_q: Query<&mut SpotLight>,
    mut rect_q: Query<&mut RectLight>,
    mut vis_q: Query<&mut Visibility>,
) {
    if ui_state.clear_added_lights {
        ui_state.clear_added_lights = false;
        clear_lights(&mut commands, &mut ui_state.added_lights);
        ui_state.selected_light = None;
    }
    // Undo/Redo: rebuild the lights from the LightState list (the old
    // entities are gone — the snapshot does not store them). Spawn
    // order = snapshot order, so the selected_light index stays correct.
    if let Some(states) = ui_state.lights_restore.take() {
        clear_lights(&mut commands, &mut ui_state.added_lights);
        for st in states {
            spawn_light(
                &mut commands,
                &mut meshes,
                &mut std_mats,
                &mut ui_state.added_lights,
                st,
            );
        }
        if let Some(sel) = ui_state.selected_light {
            if sel >= ui_state.added_lights.len() {
                ui_state.selected_light = None;
            }
        }
    }
    if let Some(kind) = ui_state.add_light.take() {
        crate::arunika_ui::push_undo(&mut ui_state, None);
        // Starting position: 1.5 m above the view center — its effect is
        // immediately visible on the model, then it is moved with the sliders.
        let pos = orbit.target + Vec3::new(0.0, 1.5, 0.0);
        let idx = spawn_light(
            &mut commands,
            &mut meshes,
            &mut std_mats,
            &mut ui_state.added_lights,
            default_state(kind, pos),
        );
        ui_state.selected_light = Some(idx);
        ui_state.selected = None;
        ui_state.tab = crate::arunika_ui::RightTab::Inspector;
        ui_state.right_visible = true;
        notify(&mut ui_state, format!(
            "{} added — set it in the Inspector panel",
            kind.label()
        ));
    }
    for l in &ui_state.added_lights {
        let s = &l.state;
        let color = Color::srgb(s.color[0], s.color[1], s.color[2]);
        let rot = rotation_for_light(Vec3::from(s.direction), s.right_axis.map(Vec3::from));
        let pos = Vec3::from(s.position);
        let fscale = fixture_scale(s.kind, s.size);
        let vis = if s.on {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        // The fixture turns off with the light, can be hidden individually (`fixture_visible`),
        // and follows global Scene/Display toggles (`show_all_sources && show_light_source`).
        let fixture_vis = if s.on
            && s.fixture_visible
            && ui_state.show_all_sources
            && ui_state.show_light_source
        {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if transforms
            .get(l.entity)
            .is_ok_and(|t| t.translation != pos || t.rotation != rot)
        {
            if let Ok(mut t) = transforms.get_mut(l.entity) {
                t.translation = pos;
                t.rotation = rot;
            }
        }
        if transforms
            .get(l.fixture)
            .is_ok_and(|t| t.translation != pos || t.rotation != rot || t.scale != fscale)
        {
            if let Ok(mut t) = transforms.get_mut(l.fixture) {
                t.translation = pos;
                t.rotation = rot;
                t.scale = fscale;
            }
        }
        if vis_q.get(l.entity).is_ok_and(|v| *v != vis) {
            if let Ok(mut v) = vis_q.get_mut(l.entity) {
                *v = vis;
            }
        }
        if vis_q.get(l.fixture).is_ok_and(|v| *v != fixture_vis) {
            if let Ok(mut v) = vis_q.get_mut(l.fixture) {
                *v = fixture_vis;
            }
        }
        let intensity = if s.on { s.intensity } else { 0.0 };
        let render_intensity = intensity * LIGHT_OBJECT_RENDER_MULTIPLIER;
        let target_radius = if s.light_only {
            LIGHT_ONLY_RADIUS
        } else {
            light_radius(s.size)
        };
        if point_q.get(l.entity).is_ok_and(|pl| {
            pl.color != color
                || pl.intensity != render_intensity
                || pl.range != s.range
                || pl.radius != target_radius
                || pl.shadow_maps_enabled != s.cast_shadow
                || pl.contact_shadows_enabled != s.cast_shadow
                || pl.soft_shadows_enabled != !s.light_only
        }) {
            if let Ok(mut pl) = point_q.get_mut(l.entity) {
                pl.color = color;
                pl.intensity = render_intensity;
                pl.range = s.range;
                // Radius follows the fixture size (Size slider in the Inspector)
                // — used by PCSS as the light-source size, and
                // as the specular highlight size (see `light_radius`:
                // 0.3 m lower bound so it does not become a bright ball).
                // "Light only": huge radius (highlight spreads
                // until invisible). Shadows are NOT forcibly turned off —
                // `cast_shadow` is independent (user 2026-11-25); PCSS
                // for this light is turned off in `sync_shadow_quality`
                // so its shadows stay visible.
                pl.radius = target_radius;
                pl.shadow_maps_enabled = s.cast_shadow;
                pl.contact_shadows_enabled = s.cast_shadow;
                pl.soft_shadows_enabled = !s.light_only;
            }
        }
        if spot_q.get(l.entity).is_ok() {
            let (target_intensity, target_inner, target_outer) =
                if matches!(s.kind, LightKind::Rect | LightKind::Strip) {
                    let use_spot_proxy = s.cast_shadow || s.light_only;
                    (
                        if use_spot_proxy { render_intensity } else { 0.0 },
                        LIGHT_ONLY_SPOT_INNER_RAD,
                        LIGHT_ONLY_SPOT_OUTER_RAD,
                    )
                } else if s.kind == LightKind::Disc {
                    let (inner, outer) =
                        if let Some(prof) = s.ies_profile.as_deref().and_then(crate::ies::resolve_ies_profile) {
                            (
                                prof.suggested_inner_deg.to_radians(),
                                prof.suggested_outer_deg
                                    .to_radians()
                                    .min(std::f32::consts::FRAC_PI_2 - 0.01),
                            )
                        } else {
                            (DISC_SPOT_INNER_RAD, DISC_SPOT_OUTER_RAD)
                        };
                    (render_intensity, inner, outer)
                } else {
                    let (inner_deg, outer_deg) =
                        if let Some(prof) = s.ies_profile.as_deref().and_then(crate::ies::resolve_ies_profile) {
                            (prof.suggested_inner_deg, prof.suggested_outer_deg)
                        } else {
                            normalize_spot_angles(s.inner_angle_deg, s.outer_angle_deg)
                        };
                    (
                        render_intensity,
                        inner_deg.to_radians(),
                        outer_deg
                            .to_radians()
                            .min(std::f32::consts::FRAC_PI_2 - 0.01),
                    )
                };
            if spot_q.get(l.entity).is_ok_and(|sl| {
                sl.color != color
                    || sl.range != s.range
                    || sl.intensity != target_intensity
                    || sl.radius != target_radius
                    || sl.inner_angle != target_inner
                    || sl.outer_angle != target_outer
                    || sl.shadow_maps_enabled != s.cast_shadow
                    || sl.contact_shadows_enabled != s.cast_shadow
                    || sl.soft_shadows_enabled != !s.light_only
            }) {
                if let Ok(mut sl) = spot_q.get_mut(l.entity) {
                    sl.color = color;
                    sl.range = s.range;
                    sl.intensity = target_intensity;
                    sl.radius = target_radius;
                    sl.inner_angle = target_inner;
                    sl.outer_angle = target_outer;
                    sl.shadow_maps_enabled = s.cast_shadow;
                    sl.contact_shadows_enabled = s.cast_shadow;
                    sl.soft_shadows_enabled = !s.light_only;
                }
            }
        }
        let use_spot_proxy = s.cast_shadow || s.light_only;
        let rect_intensity = if use_spot_proxy { 0.0 } else { render_intensity };
        let rect_height = if s.kind == LightKind::Strip {
            0.08
        } else {
            s.size * 0.66
        };
        if rect_q.get(l.entity).is_ok_and(|rl| {
            rl.color != color
                || rl.intensity != rect_intensity
                || rl.range != s.range
                || rl.width != s.size
                || rl.height != rect_height
        }) {
            if let Ok(mut rl) = rect_q.get_mut(l.entity) {
                rl.color = color;
                rl.intensity = rect_intensity;
                rl.range = s.range;
                rl.width = s.size;
                rl.height = rect_height;
            }
        }
        let (target_base, target_emissive) = if s.on {
            (
                color,
                color.to_linear() * fixture_emissive_luminance(s.kind, s.size, s.intensity),
            )
        } else {
            (Color::srgb(0.15, 0.15, 0.15), LinearRgba::BLACK)
        };
        if std_mats
            .get(&l.fixture_mat)
            .is_some_and(|m| m.base_color != target_base || m.emissive != target_emissive)
        {
            if let Some(mut m) = std_mats.get_mut(&l.fixture_mat) {
                m.base_color = target_base;
                m.emissive = target_emissive;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_down_maps_neg_z_to_down() {
        let q = rotation_for_direction(Vec3::NEG_Y);
        let fwd = q * Vec3::NEG_Z;
        assert!((fwd - Vec3::NEG_Y).length() < 1e-5, "got {fwd:?}");
    }

    #[test]
    fn rotation_aims_at_arbitrary_direction() {
        let dir = Vec3::new(1.0, -0.5, 0.3).normalize();
        let q = rotation_for_direction(dir);
        let fwd = q * Vec3::NEG_Z;
        assert!((fwd - dir).length() < 1e-5, "got {fwd:?}");
    }

    #[test]
    fn rotation_keeps_fixture_level_for_diagonal_direction() {
        // Roll stable against the world Y axis (user report 2026-11-25):
        // for a diagonal direction, the fixture's local X axis must stay
        // horizontal (Y component ~ 0) and -Z must still point along the light direction.
        for dir in [
            Vec3::new(1.0, -0.5, 0.3).normalize(),
            Vec3::new(-0.4, -0.9, 0.2).normalize(),
            Vec3::new(0.0, -0.2, 1.0).normalize(),
        ] {
            let q = rotation_for_direction(dir);
            let x = q * Vec3::X;
            assert!(x.y.abs() < 1e-5, "local X tilted for {dir:?}: {x:?}");
            let fwd = q * Vec3::NEG_Z;
            assert!((fwd - dir).length() < 1e-5, "direction changed for {dir:?}");
            // The basis stays orthonormal (a pure rotation, not a shear).
            let y = q * Vec3::Y;
            let z = q * Vec3::Z;
            assert!((x.cross(y) - z).length() < 1e-5, "basis is not right-handed");
        }
        // Axis-aligned directions stay axis-aligned.
        let q = rotation_for_direction(Vec3::NEG_Y);
        assert!(((q * Vec3::X) - Vec3::X).length() < 1e-5, "X changed when direction is down");
        let q = rotation_for_direction(Vec3::Z);
        assert!(((q * Vec3::Y) - Vec3::Y).length() < 1e-5, "Y changed when direction is +Z");
    }

    #[test]
    fn rotation_zero_direction_defaults_down() {
        let q = rotation_for_direction(Vec3::ZERO);
        let fwd = q * Vec3::NEG_Z;
        assert!((fwd - Vec3::NEG_Y).length() < 1e-5, "got {fwd:?}");
    }

    #[test]
    fn default_state_shadow_by_kind() {
        for kind in [
            LightKind::Point,
            LightKind::Spot,
            LightKind::Rect,
            LightKind::Strip,
            LightKind::Disc,
        ] {
            let s = default_state(kind, Vec3::ZERO);
            assert!(!s.cast_shadow, "{kind:?} defaults shadows off");
            assert!(!s.light_only, "{kind:?} defaults light_only off");
        }
    }

    #[test]
    fn light_state_json_round_trip_all_kinds() {
        for kind in [
            LightKind::Point,
            LightKind::Spot,
            LightKind::Rect,
            LightKind::Strip,
            LightKind::Disc,
        ] {
            let s = LightState {
                name: format!("{} 1", kind.label()),
                kind,
                ..default_state(kind, Vec3::new(1.0, 2.0, 3.0))
            };
            let json = serde_json::to_string(&s).unwrap();
            let back: LightState = serde_json::from_str(&json).unwrap();
            assert_eq!(back.name, s.name);
            assert_eq!(back.kind, s.kind);
            assert_eq!(back.position, s.position);
            assert!((back.intensity - s.intensity).abs() < 1e-6);
            assert!((back.temperature_kelvin - s.temperature_kelvin).abs() < 1e-6);
            assert_eq!(back.cast_shadow, s.cast_shadow);
            assert_eq!(back.fixture_visible, s.fixture_visible);
        }
    }

    #[test]
    fn kelvin_to_rgb_rules() {
        // 6500 K = midday white (all channels ~1); 2000 K = dusk orange
        // (full red, near-zero blue); 10000 K = cold blue
        // (blue > green > red); red falls and blue rises as K increases.
        let noon = kelvin_to_rgb(6500.0);
        assert!(noon.iter().all(|c| *c > 0.95), "noon must be nearly white: {noon:?}");
        let dusk = kelvin_to_rgb(2000.0);
        assert!(dusk[0] > 0.99 && dusk[1] > 0.4 && dusk[1] < 0.7 && dusk[2] < 0.1);
        assert!(dusk[0] > dusk[1] && dusk[1] > dusk[2]);
        let cold = kelvin_to_rgb(10000.0);
        assert!(cold[2] > cold[1] && cold[1] > cold[0]);
        assert!(kelvin_to_rgb(3000.0)[0] >= kelvin_to_rgb(6500.0)[0]);
        assert!(kelvin_to_rgb(3000.0)[2] <= kelvin_to_rgb(6500.0)[2]);
        // Clamp: outside 1000..12000 K there is no NaN / infinity.
        for k in [0.0, -500.0, 50000.0] {
            let rgb = kelvin_to_rgb(k);
            assert!(rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }
    }

    #[test]
    fn sync_added_lights_applies_shadow_flag() {
        // Real system in a bare App: the Shadow toggle in LightState
        // must track `PointLight.shadow_maps_enabled`, and
        // a new Point light spawns with shadows on.
        use bevy::app::{App, Startup, Update};
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(UiState::default());
        app.insert_resource(crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        });
        app.add_systems(
            Startup,
            |mut commands: Commands,
             mut meshes: ResMut<Assets<Mesh>>,
             mut std_mats: ResMut<Assets<StandardMaterial>>,
             mut ui: ResMut<UiState>| {
                spawn_light(
                    &mut commands,
                    &mut meshes,
                    &mut std_mats,
                    &mut ui.added_lights,
                    default_state(LightKind::Point, Vec3::new(0.0, 2.0, 0.0)),
                );
            },
        );
        app.add_systems(Update, sync_added_lights);
        app.update();
        let entity = app
            .world()
            .resource::<UiState>()
            .added_lights[0]
            .entity;
        let light = app.world().get::<PointLight>(entity).unwrap();
        assert!(!light.shadow_maps_enabled, "new Point defaults shadowless");
        assert!(
            (light.radius - 0.08).abs() < 1e-6,
            "new Point defaults light_only off (16cm fixture radius 0.08 m), got {}",
            light.radius
        );
        {
            let mut ui = app.world_mut().resource_mut::<UiState>();
            ui.added_lights[0].state.cast_shadow = true;
            ui.added_lights[0].state.light_only = false;
        }
        app.update();
        let light = app.world().get::<PointLight>(entity).unwrap();
        assert!(light.shadow_maps_enabled, "on toggle must enable the shadow map");
        assert!(
            (light.radius - 0.08).abs() < 1e-6,
            "16cm fixture radius 0.08 m, got {}",
            light.radius
        );
        app.world_mut()
            .resource_mut::<UiState>()
            .added_lights[0]
            .state
            .cast_shadow = false;
        app.update();
        let light = app.world().get::<PointLight>(entity).unwrap();
        assert!(
            !light.shadow_maps_enabled,
            "off toggle must disable the shadow map"
        );
    }

    #[test]
    fn sync_added_lights_light_only_point() {
        // "Light only" (user 2026-11-25): a Point with no specular
        // highlight mimicking the shape of its source — the radius becomes 5 m
        // (the highlight spreads until invisible; diffuse is
        // unaffected by radius). Shadows can STILL be on
        // (user request 2026-11-25): `cast_shadow` is independent —
        // its PCSS is what `sync_shadow_quality` turns off, not
        // its shadow map.
        use bevy::app::{App, Startup, Update};
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(UiState::default());
        app.insert_resource(crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        });
        app.add_systems(
            Startup,
            |mut commands: Commands,
             mut meshes: ResMut<Assets<Mesh>>,
             mut std_mats: ResMut<Assets<StandardMaterial>>,
             mut ui: ResMut<UiState>| {
                let mut s = default_state(LightKind::Point, Vec3::new(0.0, 2.0, 0.0));
                s.light_only = true;
                s.cast_shadow = true;
                spawn_light(
                    &mut commands,
                    &mut meshes,
                    &mut std_mats,
                    &mut ui.added_lights,
                    s,
                );
            },
        );
        app.add_systems(Update, sync_added_lights);
        app.update();
        let entity = app
            .world()
            .resource::<UiState>()
            .added_lights[0]
            .entity;
        let light = app.world().get::<PointLight>(entity).unwrap();
        assert_eq!(light.radius, LIGHT_ONLY_RADIUS, "giant radius");
        assert!(
            light.shadow_maps_enabled,
            "shadow stays on in Light only mode"
        );
        // The Shadow toggle still works in Light only mode.
        app.world_mut()
            .resource_mut::<UiState>()
            .added_lights[0]
            .state
            .cast_shadow = false;
        app.update();
        let light = app.world().get::<PointLight>(entity).unwrap();
        assert!(
            !light.shadow_maps_enabled,
            "Shadow Off still disables the shadow map"
        );
        app.world_mut()
            .resource_mut::<UiState>()
            .added_lights[0]
            .state
            .cast_shadow = true;
        app.world_mut()
            .resource_mut::<UiState>()
            .added_lights[0]
            .state
            .light_only = false;
        app.update();
        let light = app.world().get::<PointLight>(entity).unwrap();
        assert!(
            (light.radius - 0.08).abs() < 1e-6,
            "off toggle: back to fixture radius 0.08 m, got {}",
            light.radius
        );
        assert!(
            light.shadow_maps_enabled,
            "shadow back on"
        );
    }

    #[test]
    fn sync_added_lights_light_only_rect_uses_spot() {
        // Unshadowed non-light-only Rect drives RectLight; Light-only or shadowed Rect/Strip
        // routes to wide shadow proxy SpotLight so light cannot leak through walls.
        use bevy::app::{App, Startup, Update};
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(UiState::default());
        app.insert_resource(crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        });
        app.add_systems(
            Startup,
            |mut commands: Commands,
             mut meshes: ResMut<Assets<Mesh>>,
             mut std_mats: ResMut<Assets<StandardMaterial>>,
             mut ui: ResMut<UiState>| {
                let mut s = default_state(LightKind::Rect, Vec3::new(0.0, 2.0, 0.0));
                s.light_only = true;
                spawn_light(
                    &mut commands,
                    &mut meshes,
                    &mut std_mats,
                    &mut ui.added_lights,
                    s,
                );
            },
        );
        app.add_systems(Update, sync_added_lights);
        app.update();
        let entity = app
            .world()
            .resource::<UiState>()
            .added_lights[0]
            .entity;
        let rect = app.world().get::<RectLight>(entity).unwrap();
        assert_eq!(rect.intensity, 0.0, "RectLight off when Spot proxy active");
        let spot = app.world().get::<SpotLight>(entity).unwrap();
        assert_eq!(
            spot.intensity,
            2_400.0 * LIGHT_OBJECT_RENDER_MULTIPLIER,
            "2400 lm scaled by LIGHT_OBJECT_RENDER_MULTIPLIER"
        );
        assert_eq!(spot.radius, LIGHT_ONLY_RADIUS, "spread radius");
        assert!(
            (spot.outer_angle - LIGHT_ONLY_SPOT_OUTER_RAD).abs() < 1e-6,
            "wide angle, got {}",
            spot.outer_angle
        );
        // Disable both light_only and cast_shadow -> RectLight takes over cleanly.
        {
            let mut ui = app.world_mut().resource_mut::<UiState>();
            ui.added_lights[0].state.light_only = false;
            ui.added_lights[0].state.cast_shadow = false;
        }
        app.update();
        let rect = app.world().get::<RectLight>(entity).unwrap();
        assert_eq!(
            rect.intensity,
            2_400.0 * LIGHT_OBJECT_RENDER_MULTIPLIER,
            "Rect back on when shadowless"
        );
        let spot = app.world().get::<SpotLight>(entity).unwrap();
        assert_eq!(spot.intensity, 0.0, "substitute Spot dormant again");
    }

    #[test]
    fn change_light_kind_respawns_with_new_kind_and_keeps_state() {
        use bevy::app::{App, Startup, Update};
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(UiState::default());
        app.insert_resource(crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        });
        app.add_systems(
            Startup,
            |mut commands: Commands,
             mut meshes: ResMut<Assets<Mesh>>,
             mut std_mats: ResMut<Assets<StandardMaterial>>,
             mut ui: ResMut<UiState>| {
                let mut s = default_state(LightKind::Point, Vec3::new(0.0, 2.0, 0.0));
                s.light_only = true;
                s.cast_shadow = true;
                spawn_light(
                    &mut commands,
                    &mut meshes,
                    &mut std_mats,
                    &mut ui.added_lights,
                    s,
                );
                let ni = change_light_kind(
                    &mut commands,
                    &mut meshes,
                    &mut std_mats,
                    &mut ui.added_lights,
                    0,
                    LightKind::Rect,
                );
                assert_eq!(ni, 0, "one light: new index stays 0");
            },
        );
        app.add_systems(Update, sync_added_lights);
        app.update();
        let ui = app.world().resource::<UiState>();
        assert_eq!(ui.added_lights.len(), 1, "list stays at 1 light");
        let l = &ui.added_lights[0];
        assert_eq!(l.state.kind, LightKind::Rect, "kind changed");
        assert_eq!(l.state.name, "Point Light 1", "name kept");
        assert!(l.state.light_only, "Light only toggle kept");
        assert_eq!(l.state.intensity, 1_000.0, "lumens kept");
        let entity = l.entity;
        assert!(
            app.world().get::<PointLight>(entity).is_none(),
            "no longer a Point"
        );
        let rect = app.world().get::<RectLight>(entity).unwrap();
        assert_eq!(rect.intensity, 0.0, "RectLight off (proxy active)");
        let spot = app.world().get::<SpotLight>(entity).unwrap();
        assert_eq!(
            spot.intensity,
            1_000.0 * LIGHT_OBJECT_RENDER_MULTIPLIER,
            "lumens scaled by LIGHT_OBJECT_RENDER_MULTIPLIER"
        );
    }

    #[test]
    fn disc_spawns_directional_spot_light_not_omni_point() {
        use bevy::app::{App, Startup, Update};
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(UiState::default());
        app.insert_resource(crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        });
        assert!(LightKind::Disc.has_direction());
        app.add_systems(
            Startup,
            |mut commands: Commands,
             mut meshes: ResMut<Assets<Mesh>>,
             mut std_mats: ResMut<Assets<StandardMaterial>>,
             mut ui: ResMut<UiState>| {
                spawn_light(
                    &mut commands,
                    &mut meshes,
                    &mut std_mats,
                    &mut ui.added_lights,
                    default_state(LightKind::Disc, Vec3::new(0.0, 2.5, 0.0)),
                );
            },
        );
        app.add_systems(Update, sync_added_lights);
        app.update();
        let entity = app.world().resource::<UiState>().added_lights[0].entity;
        assert!(app.world().get::<PointLight>(entity).is_none(), "Disc must not use omni PointLight");
        let spot = app.world().get::<SpotLight>(entity).expect("Disc must spawn wide SpotLight");
        assert!((spot.outer_angle - DISC_SPOT_OUTER_RAD).abs() < 1e-6);
        assert!(!spot.shadow_maps_enabled);
    }

    #[test]
    fn light_radius_floor_spreads_specular() {
        assert!((light_radius(0.01) - 0.02).abs() < 1e-6, "floor 0.02 m");
        assert!((light_radius(0.16) - 0.08).abs() < 1e-6, "16 cm -> 0.08 m");
        assert!((light_radius(0.6) - 0.3).abs() < 1e-6, "60 cm -> 0.3 m");
        assert!((light_radius(1.2) - 0.6).abs() < 1e-6, "1.2 m -> 0.6 m");
        assert!((light_radius(6.0) - 2.0).abs() < 1e-6, "cap 2.0 m");
    }

    #[test]
    fn sync_added_lights_restores_from_flag() {
        // Real system in a bare App: an Undo/Redo asking for a light rebuild
        // must bring the light + fixture entities back to life from LightState
        // (the snapshot stores no entities).
        use bevy::app::{App, Update};
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        let mut ui = UiState::default();
        let mut st = default_state(LightKind::Point, Vec3::new(1.0, 2.0, 3.0));
        st.name = "Point Light 1".to_string();
        ui.lights_restore = Some(vec![st]);
        app.insert_resource(ui);
        app.insert_resource(crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        });
        app.add_systems(Update, sync_added_lights);
        app.update();
        let world = app.world();
        let ui = world.resource::<UiState>();
        assert_eq!(ui.added_lights.len(), 1, "light rebuilt from snapshot");
        assert_eq!(ui.added_lights[0].state.name, "Point Light 1");
        let entity = ui.added_lights[0].entity;
        assert!(
            world.get::<PointLight>(entity).is_some(),
            "light entity alive"
        );
        assert!(
            world.get::<Mesh3d>(ui.added_lights[0].fixture).is_some(),
            "fixture alive"
        );
    }

    #[test]
    fn default_states_have_positive_intensity_and_range() {
        for kind in [
            LightKind::Point,
            LightKind::Spot,
            LightKind::Rect,
            LightKind::Strip,
            LightKind::Disc,
        ] {
            let s = default_state(kind, Vec3::ZERO);
            assert!(s.intensity > 0.0, "{kind:?}");
            assert!(s.range > 0.0, "{kind:?}");
            assert!(s.size > 0.0, "{kind:?}");
            assert!(s.on, "{kind:?}");
        }
    }

    #[test]
    fn default_state_brighter_defaults() {
        assert_eq!(default_state(LightKind::Point, Vec3::ZERO).intensity, 1_000.0);
        assert_eq!(default_state(LightKind::Spot, Vec3::ZERO).intensity, 1_200.0);
        assert_eq!(default_state(LightKind::Rect, Vec3::ZERO).intensity, 2_400.0);
        assert_eq!(default_state(LightKind::Strip, Vec3::ZERO).intensity, 1_800.0);
        assert_eq!(default_state(LightKind::Disc, Vec3::ZERO).intensity, 1_000.0);
        for kind in [
            LightKind::Point,
            LightKind::Spot,
            LightKind::Rect,
            LightKind::Strip,
            LightKind::Disc,
        ] {
            assert!(
                !default_state(kind, Vec3::ZERO).fixture_visible,
                "{kind:?} is born with fixture hidden"
            );
        }
    }

    #[test]
    fn fixture_emissive_luminance_rules() {
        // L = Φ / (π·A): Point bulb 400 lm, sphere r=0.08 m
        // (size 0.16) -> ~1,583 cd/m²; Rect panel 2,000 lm
        // 0.6×0.396 m -> ~2,679 cd/m². The old ×2.0 value
        // is practically black at this exposure scale.
        let point = fixture_emissive_luminance(LightKind::Point, 0.16, 400.0);
        assert!((point - 1583.0).abs() < 5.0, "Point 400 lm: {point}");
        let rect = fixture_emissive_luminance(LightKind::Rect, 0.6, 2000.0);
        assert!((rect - 2679.0).abs() < 5.0, "Rect 2000 lm: {rect}");
        // Linear in lumens; zero / negative / zero size -> 0.
        let double = fixture_emissive_luminance(LightKind::Point, 0.16, 800.0);
        assert!((double - 2.0 * point).abs() < 1.0, "linear: {double}");
        assert_eq!(fixture_emissive_luminance(LightKind::Point, 0.16, 0.0), 0.0);
        assert_eq!(fixture_emissive_luminance(LightKind::Point, 0.0, 400.0), 0.0);
        assert_eq!(fixture_emissive_luminance(LightKind::Point, -0.1, 400.0), 0.0);
        // Clamp: a tiny fixture + huge lumens does not blow up.
        assert_eq!(
            fixture_emissive_luminance(LightKind::Point, 0.1, 100_000.0),
            100_000.0
        );
    }

    #[test]
    fn sync_added_lights_hides_fixture_only() {
        // Real system in a bare App: turning off fixture_visible
        // hides the fixture ONLY — the light entity stays
        // Visible (the light stays on); turning it back on
        // brings the fixture back.
        use bevy::app::{App, Startup, Update};
        use bevy::camera::visibility::Visibility;
        let mut app = App::new();
        app.insert_resource(Assets::<Mesh>::default());
        app.insert_resource(Assets::<StandardMaterial>::default());
        app.insert_resource(UiState::default());
        app.insert_resource(crate::OrbitState {
            target: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            distance: 10.0,
            home: (Vec3::ZERO, 0.0, 0.0, 10.0),
            drag_started_in_viewport: true,
        });
        app.add_systems(
            Startup,
            |mut commands: Commands,
             mut meshes: ResMut<Assets<Mesh>>,
             mut std_mats: ResMut<Assets<StandardMaterial>>,
             mut ui: ResMut<UiState>| {
                spawn_light(
                    &mut commands,
                    &mut meshes,
                    &mut std_mats,
                    &mut ui.added_lights,
                    default_state(LightKind::Point, Vec3::new(0.0, 2.0, 0.0)),
                );
            },
        );
        app.add_systems(Update, sync_added_lights);
        app.update();
        let (entity, fixture) = {
            let ui = app.world().resource::<UiState>();
            (ui.added_lights[0].entity, ui.added_lights[0].fixture)
        };
        assert_eq!(
            *app.world().get::<Visibility>(fixture).unwrap(),
            Visibility::Hidden,
            "fixture is born hidden"
        );
        assert_eq!(
            *app.world().get::<Visibility>(entity).unwrap(),
            Visibility::Visible,
            "light is active even with fixture hidden"
        );
        app.world_mut()
            .resource_mut::<UiState>()
            .added_lights[0]
            .state
            .fixture_visible = true;
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(fixture).unwrap(),
            Visibility::Visible,
            "fixture shown when enabled"
        );
        app.world_mut()
            .resource_mut::<UiState>()
            .added_lights[0]
            .state
            .fixture_visible = false;
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(fixture).unwrap(),
            Visibility::Hidden,
            "fixture hidden again"
        );
        assert_eq!(
            *app.world().get::<Visibility>(entity).unwrap(),
            Visibility::Visible,
            "light stays on even while the fixture is hidden"
        );
    }

    #[test]
    fn fixture_scale_rect_keeps_thickness() {
        let sc = fixture_scale(LightKind::Rect, 1.2);
        assert_eq!(sc, Vec3::new(1.2, 1.2, 1.0));
        let sc = fixture_scale(LightKind::Strip, 1.2);
        assert_eq!(sc, Vec3::new(1.2, 1.0, 1.0));
        let sc = fixture_scale(LightKind::Disc, 0.3);
        assert_eq!(sc, Vec3::new(0.3, 0.3, 1.0));
    }

    #[test]
    fn normalize_spot_angles_keeps_outer_above_inner() {
        // User report case 2026-11-25 (inner 37° / outer 5°): outer
        // rises to inner, not silently clamped in sync only.
        assert_eq!(normalize_spot_angles(37.0, 5.0), (37.0, 37.0));
        assert_eq!(normalize_spot_angles(45.0, 60.0), (45.0, 60.0));
        assert_eq!(normalize_spot_angles(0.0, 0.0), (0.0, 0.0));
        assert_eq!(normalize_spot_angles(90.0, 100.0), (85.0, 89.0));
        assert_eq!(normalize_spot_angles(-5.0, 10.0), (0.0, 10.0));
    }

    #[test]
    fn rotation_for_light_honors_right_axis_for_vertical_strip() {
        let q = rotation_for_light(Vec3::NEG_Y, Some(Vec3::NEG_Z));
        let fwd = q * Vec3::NEG_Z;
        let right = q * Vec3::X;
        let up = q * Vec3::Y;
        let z = q * Vec3::Z;
        assert!((fwd - Vec3::NEG_Y).length() < 1e-5, "got fwd {fwd:?}");
        assert!((right - Vec3::NEG_Z).length() < 1e-5, "got right {right:?}");
        assert!((right.cross(up) - z).length() < 1e-5, "basis must be right-handed");
    }

    #[test]
    fn light_state_backward_compat_without_new_fields() {
        let old_json = r#"{"name":"Legacy","kind":"Point","position":[1,2,3]}"#;
        let back: LightState = serde_json::from_str(old_json).unwrap();
        assert_eq!(back.name, "Legacy");
        assert!(back.right_axis.is_none());
        assert!(back.live_sync_key.is_none());

        let mut linked = default_state(LightKind::Strip, Vec3::new(0.0, 3.0, 0.0));
        linked.right_axis = Some([0.0, 0.0, -1.0]);
        linked.live_sync_key = Some("luma_42".to_string());
        let json = serde_json::to_string(&linked).unwrap();
        let round: LightState = serde_json::from_str(&json).unwrap();
        assert_eq!(round.right_axis, Some([0.0, 0.0, -1.0]));
        assert_eq!(round.live_sync_key.as_deref(), Some("luma_42"));
    }

    #[test]
    fn light_object_multiplier_scales_smoothly_across_slider_range() {
        assert_eq!(LIGHT_OBJECT_RENDER_MULTIPLIER, 16.0);
        let levels = [20.0_f32, 1_000.0, 15_000.0, 500_000.0];
        let mut prev = 0.0_f32;
        for lum in levels {
            let effective = lum * LIGHT_OBJECT_RENDER_MULTIPLIER;
            assert!(effective > prev, "expected effective lumens to increase monotonically for {lum}");
            prev = effective;
        }
    }
}
