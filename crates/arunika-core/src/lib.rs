//! Arunika core: scene, materials, camera.
//!
//! Pure data + math. No file I/O, no rendering, no CLI.
//! Every renderer (offline path tracer now, real-time viewer later)
//! reads the same `Scene`.

pub use glam::Vec3;

pub mod sky;

/// How a surface scatters light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaterialKind {
    /// Lambertian diffuse.
    Diffuse,
    /// Mirror-like, tinted by albedo. `roughness` blurs the reflection.
    Metal,
    /// Dielectric (glass / water). Refracts + reflects (Schlick).
    Glass,
}

/// Which side of a face is rendered in the viewer.
///
/// SketchUp stores the front AND back texture of each face separately
/// (front/back FTC). Usually both are the same — the viewer is fine
/// being double-sided. But sometimes the back side is positioned
/// differently (e.g. a TV screen mounted backwards: it reads correctly
/// from the front via the back FTC, while from behind the front FTC
/// appears mirrored). For such faces the loader creates two material
/// variants: front (only visible from the front) + back (only from
/// behind), so each side shows its own FTC as in SketchUp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CullMode {
    /// Both sides (double-sided) — the default, as before.
    #[default]
    Both,
    /// Front side only (discards triangles facing away).
    Front,
    /// Back side only (discards triangles facing the camera).
    Back,
}

/// How `Material::texture_tint` is applied to a textured material.
/// - `Multiply`: direct RGB multiplication (`texel * tint`), default for manual/non-SketchUp materials.
/// - `Shift`: SketchUp `COLORIZE_SHIFT` (`colorizeType = 0`, default RGB/HSB/HLS slider edits) —
///   applies the HLS delta `(ΔH, ΔS, ΔL)` from the image's average color to `texture_tint`.
/// - `Tint`: SketchUp `COLORIZE_TINT` (`colorizeType = 1`, SketchUp "Colorize" checkbox) —
///   replaces pixel hue with `texture_tint`'s hue while applying `(ΔS, ΔL)` relative to the image average.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorizeMode {
    #[default]
    Multiply,
    Shift,
    Tint,
}

#[derive(Debug, Clone)]
pub struct Material {
    pub kind: MaterialKind,
    /// Display name (MTL `newmtl` / SketchUp material name). Empty for
    /// procedural materials (Cornell Box). Shown in the viewer UI.
    pub name: String,
    /// Base colour (linear space, 0..1).
    pub albedo: Vec3,
    /// Light emitted by the surface itself (linear). 0 = not a light.
    pub emission: Vec3,
    /// 0 = smooth, 1 = fully rough. Only used by Metal for now.
    pub roughness: f32,
    /// 0 = dielectric, 1 = full metal (PBR metallic factor). The
    /// viewer drives its `metallic` from this; the path tracer still
    /// uses `kind` (Metal vs Diffuse). 0 unless the file's PBR block
    /// says otherwise, or the loader's name heuristic made a metal
    /// (then 1.0).
    pub metallic: f32,
    /// True when `roughness`/`metallic` (and the texture slots below)
    /// came from the file's PBR block rather than the loader's
    /// name heuristic — the viewer then trusts them as-is instead of
    /// applying its display defaults (0.9 matte / 0.15 glass).
    pub pbr: bool,
    /// Index of refraction for Glass. 1.5 = ordinary glass.
    pub ior: f32,
    /// Opacity from MTL `d` (1 = opaque, 0 = fully transparent).
    /// The offline path tracer applies it as a stochastic alpha-test
    /// (a ray passes through with probability `1 - opacity`) and the
    /// shadow ray attenuates by it; the live viewer renders
    /// clearly-transparent materials as alpha-blended
    /// (see `OPAQUE_THRESHOLD`).
    pub opacity: f32,
    /// Texture image, index into `Scene::textures`. `None` = flat colour.
    /// The offline path tracer samples it with the triangle's UVs
    /// (bilinear, × `texture_tint` when set); the live viewer does
    /// the same.
    pub texture: Option<usize>,
    /// Tint colour of a textured material (SketchUp "colorize"): `Some`
    /// when the user changes the colour of a textured material in
    /// SketchUp — the viewer multiplies the texture by this tint (as in
    /// SketchUp). `None` = the texture shows as-is (white albedo in the
    /// viewer); `albedo` below stays the image average, used as the
    /// fallback colour if the texture fails to decode. `None` for plain
    /// materials and for OBJ.
    pub texture_tint: Option<Vec3>,
    /// PBR map slots (SketchUp `mat:pbrMR`, read by the .skp loader):
    /// indices into `Scene::textures`. All `None` unless the file
    /// carries the map. The viewer combines metallic + roughness into
    /// one metallic-roughness texture (Bevy's layout: G = roughness,
    /// B = metallic) and applies the normal map (with the green
    /// channel flipped when `normal_flip_green`) and the occlusion
    /// map directly. The path tracer ignores them for now.
    pub normal_texture: Option<usize>,
    pub metallic_texture: Option<usize>,
    pub roughness_texture: Option<usize>,
    pub occlusion_texture: Option<usize>,
    /// The file's normal map is DirectX-style (green down, the
    /// SketchUp default) — the viewer flips its green channel to
    /// OpenGL-style (green up), which Bevy expects.
    pub normal_flip_green: bool,
    /// The file's roughness map is inverted (rare; no authored file
    /// sets it) — the viewer inverts it back while combining.
    pub roughness_invert: bool,
    /// Normal map strength (`normalScale`, 0..=1) and AO strength
    /// (`occlusionStrength`, 0..=1) from the file's PBR block — the
    /// viewer uses both as the initial values of the Normal / AO sliders
    /// (the sync system then bakes them into the map). 1.0 = the map
    /// as-is; 0.0 = flat normals / no AO. 1.0 when the file does not mention them.
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    /// Which side is rendered (see `CullMode`): `Both` for all ordinary
    /// materials; the loader fills in `Front`/`Back` on the front/back
    /// variants of faces whose back FTC differs.
    pub cull: CullMode,
    /// How `texture_tint` is applied (`Multiply`, SketchUp `Shift`, or SketchUp `Tint`).
    pub colorize_mode: ColorizeMode,
}

impl Material {
    pub fn diffuse(albedo: Vec3) -> Self {
        Self { kind: MaterialKind::Diffuse, name: String::new(), albedo, emission: Vec3::ZERO, roughness: 1.0, metallic: 0.0, pbr: false, ior: 1.5, opacity: 1.0, texture: None, normal_texture: None, metallic_texture: None, roughness_texture: None, occlusion_texture: None, normal_flip_green: false, roughness_invert: false, normal_scale: 1.0, occlusion_strength: 1.0, texture_tint: None, cull: CullMode::Both, colorize_mode: ColorizeMode::Multiply }
    }
    pub fn metal(albedo: Vec3, roughness: f32) -> Self {
        Self { kind: MaterialKind::Metal, name: String::new(), albedo, emission: Vec3::ZERO, roughness, metallic: 1.0, pbr: false, ior: 1.5, opacity: 1.0, texture: None, normal_texture: None, metallic_texture: None, roughness_texture: None, occlusion_texture: None, normal_flip_green: false, roughness_invert: false, normal_scale: 1.0, occlusion_strength: 1.0, texture_tint: None, cull: CullMode::Both, colorize_mode: ColorizeMode::Multiply }
    }
    pub fn glass(ior: f32) -> Self {
        Self { kind: MaterialKind::Glass, name: String::new(), albedo: Vec3::ONE, emission: Vec3::ZERO, roughness: 0.0, metallic: 0.0, pbr: false, ior, opacity: 1.0, texture: None, normal_texture: None, metallic_texture: None, roughness_texture: None, occlusion_texture: None, normal_flip_green: false, roughness_invert: false, normal_scale: 1.0, occlusion_strength: 1.0, texture_tint: None, cull: CullMode::Both, colorize_mode: ColorizeMode::Multiply }
    }
    pub fn light(emission: Vec3) -> Self {
        Self { kind: MaterialKind::Diffuse, name: String::new(), albedo: Vec3::ZERO, emission, roughness: 1.0, metallic: 0.0, pbr: false, ior: 1.5, opacity: 1.0, texture: None, normal_texture: None, metallic_texture: None, roughness_texture: None, occlusion_texture: None, normal_flip_green: false, roughness_invert: false, normal_scale: 1.0, occlusion_strength: 1.0, texture_tint: None, cull: CullMode::Both, colorize_mode: ColorizeMode::Multiply }
    }
    pub fn is_light(&self) -> bool {
        self.emission.length_squared() > 0.0
    }
    /// True for glass/water (clearly transparent). Near-opaque solids
    /// (>= 0.99) render as opaque: alpha blending disables depth writes,
    /// so a 0.99 solid would let the faces behind it draw over it
    /// instead of being occluded by it.
    pub fn is_transparent(&self) -> bool {
        self.opacity < OPAQUE_THRESHOLD
    }
}

/// Convert sRGB `[0..1]` RGB to `(H in [0, 360), L in [0, 1], S in [0, 1])`.
pub fn rgb_to_hls(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let r = r.clamp(0.0, 1.0);
    let g = g.clamp(0.0, 1.0);
    let b = b.clamp(0.0, 1.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) * 0.5;
    let d = max - min;
    if d <= 1e-6 {
        return (0.0, l, 0.0);
    }
    let s = if l <= 0.5 {
        d / (max + min)
    } else {
        d / (2.0 - max - min)
    };
    let mut h = if (max - r).abs() <= 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() <= 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h *= 60.0;
    (h.rem_euclid(360.0), l.clamp(0.0, 1.0), s.clamp(0.0, 1.0))
}

/// Convert `(H in degrees, L in [0, 1], S in [0, 1])` back to RGB `[0..1]`.
pub fn hls_to_rgb(h: f32, l: f32, s: f32) -> (f32, f32, f32) {
    let l = l.clamp(0.0, 1.0);
    let s = s.clamp(0.0, 1.0);
    if s <= 1e-6 {
        return (l, l, l);
    }
    let hue_to_rgb = |p: f32, q: f32, mut t: f32| -> f32 {
        t = t.rem_euclid(1.0);
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    let hk = h.rem_euclid(360.0) / 360.0;
    (
        hue_to_rgb(p, q, hk + 1.0 / 3.0).clamp(0.0, 1.0),
        hue_to_rgb(p, q, hk).clamp(0.0, 1.0),
        hue_to_rgb(p, q, hk - 1.0 / 3.0).clamp(0.0, 1.0),
    )
}

/// Compute SketchUp's `(hue_param, delta_s, delta_l)` from the texture's average
/// color `from_rgb` to the material's target `to_rgb`.
/// For `Shift`, `hue_param` is `ΔH`; for `Tint`, `hue_param` is `to_h`.
pub fn sketchup_colorize_deltas(
    from_rgb: [f32; 3],
    to_rgb: [f32; 3],
    mode: ColorizeMode,
) -> (f32, f32, f32) {
    let (base_h, base_l, base_s) = rgb_to_hls(from_rgb[0], from_rgb[1], from_rgb[2]);
    let (to_h, to_l, to_s) = rgb_to_hls(to_rgb[0], to_rgb[1], to_rgb[2]);
    let from_mono = base_s <= 1e-4;
    let to_mono = to_s <= 1e-4;
    if to_mono && from_mono {
        (0.0, 0.0, to_l - base_l)
    } else if to_mono {
        (0.0, -1.0, to_l - base_l)
    } else if from_mono {
        (to_h, to_s, to_l - base_l)
    } else {
        let dh = if mode == ColorizeMode::Shift {
            to_h - base_h
        } else {
            to_h
        };
        (dh, to_s - base_s, to_l - base_l)
    }
}

/// Apply precomputed SketchUp HLS colorize deltas to one `[0..1]` RGB pixel.
pub fn sketchup_colorize_pixel(
    px_rgb: [f32; 3],
    deltas: (f32, f32, f32),
    mode: ColorizeMode,
) -> [f32; 3] {
    let (ph, pl, ps) = rgb_to_hls(px_rgb[0], px_rgb[1], px_rgb[2]);
    let h_new = match mode {
        ColorizeMode::Shift => (ph + deltas.0).rem_euclid(360.0),
        ColorizeMode::Tint => deltas.0.rem_euclid(360.0),
        ColorizeMode::Multiply => ph,
    };
    let s_new = (ps + deltas.1).clamp(0.0, 1.0);
    let l_new = (pl + deltas.2).clamp(0.0, 1.0);
    let (r, g, b) = hls_to_rgb(h_new, l_new, s_new);
    [r, g, b]
}

/// Opacity at or above this value renders as fully opaque.
pub const OPAQUE_THRESHOLD: f32 = 0.99;

#[derive(Debug, Clone, Copy)]
pub struct Triangle {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub material: usize,
    /// Index into `Scene::layers` (SketchUp layer this triangle came
    /// from). 0 when the source has no layers (OBJ) — the viewer then
    /// shows a single "Default" layer.
    pub layer: usize,
    /// Index into `Scene::nodes`: the top-level object (Group /
    /// ComponentInstance at the .skp root) owning this triangle. 0 =
    /// loose geometry / OBJ (the viewer uses a single "Model" object).
    pub node: usize,
    /// Texture coordinates, one per vertex. Zero when the material has
    /// no texture (OBJ faces) — the viewer then uses the flat colour.
    pub uv: [[f32; 2]; 3],
}

impl Triangle {
    pub fn new(v0: Vec3, v1: Vec3, v2: Vec3, material: usize) -> Self {
        Self { v0, v1, v2, material, layer: 0, node: 0, uv: [[0.0; 2]; 3] }
    }
    pub fn centroid(&self) -> Vec3 {
        (self.v0 + self.v1 + self.v2) / 3.0
    }
    /// Geometric (flat) normal, unit length.
    pub fn normal(&self) -> Vec3 {
        (self.v1 - self.v0).cross(self.v2 - self.v0).normalize()
    }
}

/// A quad made of two triangles. `a,b,c,d` must be coplanar, in order.
pub fn quad(scene: &mut Scene, a: Vec3, b: Vec3, c: Vec3, d: Vec3, material: usize) {
    scene.triangles.push(Triangle::new(a, b, c, material));
    scene.triangles.push(Triangle::new(a, c, d, material));
}

/// An embedded texture image (PNG or JPEG bytes, as the file holds them).
#[derive(Debug, Clone)]
pub struct Texture {
    /// File name from the model (may be empty for embedded images).
    pub name: String,
    /// Raw image bytes: PNG (`89 50 4E 47 …`) or JPEG (`FF D8 …`).
    pub bytes: Vec<u8>,
    /// The material's applied texture size in inches (SketchUp "texture
    /// size"), used to compute UVs. `None` = unknown, UVs fall back to 1".
    pub applied_size_in: Option<(f64, f64)>,
}

impl Texture {
    pub fn is_png(&self) -> bool {
        self.bytes.starts_with(&[0x89, b'P', b'N', b'G'])
    }
}

/// One top-level object in the file (Group / ComponentInstance at the
/// `.skp` root): triangles store its index (`Triangle::node`), the
/// viewer groups meshes per object and the gizmo moves this object.
/// Names are deduplicated at load time ("Group", "Group #2", ...) so
/// that per-name transform persistence in `.anka` does not get mixed up.
#[derive(Debug, Clone)]
pub struct NodeInfo {
    pub name: String,
    pub is_group: bool,
}

/// Camera of one SketchUp Scene (metres, model space Z-up — same as
/// the loader's geometry; the viewer converts it to Bevy).
#[derive(Debug, Clone)]
pub struct CameraView {
    pub eye: Vec3,
    pub target: Vec3,
    /// Vertical FOV (degrees) for a perspective camera.
    pub fov_deg: f32,
    pub perspective: bool,
    pub two_point: bool,
    /// View height (metres) for a parallel camera.
    pub parallel_height_m: f32,
}

/// One SketchUp Scene (the Scenes tab in SketchUp): name + camera +
/// the layers that scene hides.
#[derive(Debug, Clone)]
pub struct SceneView {
    pub name: String,
    pub camera: Option<CameraView>,
    /// Names of the layers this scene hides.
    pub hidden_layers: Vec<String>,
    /// Optional per-scene sun override from SketchUp `page.shadow_info`.
    pub sun: Option<SunInfo>,
}

/// Everything a renderer needs: triangles + their materials.
#[derive(Debug, Default)]
pub struct Scene {
    pub triangles: Vec<Triangle>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    /// Layers (SketchUp): (name, triangle count), most first.
    /// Empty for OBJ — the viewer shows a single "Default" row.
    pub layers: Vec<(String, usize)>,
    /// Top-level objects (Group/Component at the root). Empty for OBJ.
    pub nodes: Vec<NodeInfo>,
    /// SketchUp Scenes (name + camera + hidden layers). Empty when the
    /// file has no scenes.
    pub scenes: Vec<SceneView>,
    /// The scene active in the file when it was saved (`None` = none).
    pub selected_scene: Option<usize>,
    /// The file's last view (not a scene) — used by the viewer as the
    /// starting camera when the file has no scenes.
    pub current_camera: Option<CameraView>,
    /// The sun as stored in the model's file (SketchUp ShadowInfo).
    /// `None` when the file carries no sun (e.g. OBJ) — the viewer
    /// then keeps its default sun.
    pub sun: Option<SunInfo>,
}

/// The sun as stored in the model's file (SketchUp ShadowInfo).
#[derive(Debug, Clone)]
pub struct SunInfo {
    /// Unit vector toward the sun, SketchUp model space (Z-up).
    /// Computed from the file's date/time + latitude/longitude +
    /// model north, so a render matches SketchUp's shadows. It may
    /// point below the horizon when the file's time is at night — the
    /// viewer clamps the elevation when converting to its sliders.
    pub direction: Vec3,
    /// Local clock time the model was set to (the file's timezone).
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    /// Geolocation name from the file, e.g. "Paris" (empty when the
    /// file has no geolocation).
    pub city: String,
    pub latitude: f64,
    pub longitude: f64,
    /// The model's north, in degrees clockwise from SketchUp +Y
    /// (0 = model north is SketchUp +Y). Shown next to "North" in
    /// the Environment tab.
    pub north_deg: f32,
    /// True when the sun was below the horizon at the file's time.
    pub below_horizon: bool,
}

impl SunInfo {
    /// "07 Okt 2021 · 10:06 AM · Paris" (city omitted when empty).
    pub fn label(&self) -> String {
        const MONTHS: [&str; 12] = [
            "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
        ];
        let m = MONTHS[(self.month.saturating_sub(1) as usize).min(11)];
        let base = format!(
            "{:02} {} {} · {}",
            self.day,
            m,
            self.year,
            fmt_12h(self.hour, self.minute)
        );
        if self.city.is_empty() {
            base
        } else {
            format!("{base} · {}", self.city)
        }
    }

    /// "10:06 AM" — the clock time shown in the sun dial.
    pub fn time_label(&self) -> String {
        fmt_12h(self.hour, self.minute)
    }
}

/// "10:06 AM" / "12:40 PM" — 12-hour clock, as the sun dial shows.
fn fmt_12h(hour: u32, minute: u32) -> String {
    let (h12, ampm) = match hour % 24 {
        0 => (12, "AM"),
        h if h < 12 => (h, "AM"),
        12 => (12, "PM"),
        h => (h - 12, "PM"),
    };
    format!("{h12:02}:{minute:02} {ampm}")
}

/// Solar position (azimuth clockwise from true north, elevation above
/// the horizon, both degrees) for a latitude/longitude and a UTC
/// instant. NOAA solar-calculator algorithm (low precision, ~0.01° —
/// far tighter than a render needs). `unix_seconds` is the UTC instant
/// (SketchUp ShadowInfo `time`).
pub fn sun_position(lat_deg: f64, lon_deg: f64, unix_seconds: u64) -> (f64, f64) {
    let jd = unix_seconds as f64 / 86_400.0 + 2_440_587.5;
    let t = (jd - 2_451_545.0) / 36_525.0;
    let l0 = (280.46646 + t * (36_000.76983 + t * 0.0003032)).rem_euclid(360.0);
    let m = 357.52911 + t * (35_999.05029 - 0.0001537 * t);
    let e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t);
    let m_r = m.to_radians();
    let c = m_r.sin() * (1.914602 - t * (0.004817 + 0.000014 * t))
        + (2.0 * m_r).sin() * (0.019993 - 0.000101 * t)
        + (3.0 * m_r).sin() * 0.000289;
    let true_long = l0 + c;
    let omega = 125.04 - 1934.136 * t;
    let lambda = true_long - 0.00569 - 0.00478 * omega.to_radians().sin();
    let eps0 = 23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0;
    let eps = eps0 + 0.00256 * omega.to_radians().cos();
    let decl = (eps.to_radians().sin() * lambda.to_radians().sin()).asin();
    let y = (eps.to_radians() / 2.0).tan().powi(2);
    let l0_r = l0.to_radians();
    // Equation of time, minutes.
    let eq_time = 4.0
        * (y * (2.0 * l0_r).sin()
            - 2.0 * e * m_r.sin()
            + 4.0 * e * y * m_r.sin() * (2.0 * l0_r).cos()
            - 0.5 * y * y * (4.0 * l0_r).sin()
            - 1.25 * e * e * (2.0 * m_r).sin())
        .to_degrees();
    // True solar time (minutes): UTC clock + equation of time + 4 min
    // per degree of longitude east.
    let utc_min = (unix_seconds % 86_400) as f64 / 60.0;
    let tst = (utc_min + eq_time + 4.0 * lon_deg).rem_euclid(1440.0);
    let mut ha = tst / 4.0 - 180.0;
    if ha < -180.0 {
        ha += 360.0;
    }
    let lat_r = lat_deg.to_radians();
    let ha_r = ha.to_radians();
    let cos_zenith = lat_r.sin() * decl.sin() + lat_r.cos() * decl.cos() * ha_r.cos();
    let zenith = cos_zenith.clamp(-1.0, 1.0).acos();
    let elevation = 90.0 - zenith.to_degrees();
    // Azimuth clockwise from north (NOAA formula: the raw atan2 is
    // measured from south, hence +180°).
    let az = (ha_r.sin().atan2(ha_r.cos() * lat_r.sin() - decl.tan() * lat_r.cos()))
        .to_degrees()
        + 180.0;
    (az.rem_euclid(360.0), elevation)
}

/// (year, month, day, hour, minute, second) in UTC for a UNIX
/// timestamp (Howard Hinnant's civil-from-days algorithm).
pub fn civil_from_unix(unix_seconds: u64) -> (i32, u32, u32, u32, u32, u32) {
    let days = (unix_seconds / 86_400) as i64;
    let secs = unix_seconds % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (
        y as i32,
        m as u32,
        d as u32,
        (secs / 3600) as u32,
        ((secs % 3600) / 60) as u32,
        (secs % 60) as u32,
    )
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_material(&mut self, material: Material) -> usize {
        self.materials.push(material);
        self.materials.len() - 1
    }

    /// Axis-aligned bounding box of the whole scene, if not empty.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        if self.triangles.is_empty() {
            return None;
        }
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for t in &self.triangles {
            for v in [t.v0, t.v1, t.v2] {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        Some((lo, hi))
    }
}

/// Pinhole camera.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub origin: Vec3,
    pub lower_left: Vec3,
    pub horizontal: Vec3,
    pub vertical: Vec3,
}

impl Camera {
    pub fn new(look_from: Vec3, look_at: Vec3, up: Vec3, fov_deg: f32, aspect: f32) -> Self {
        let theta = fov_deg.to_radians();
        let h = (theta / 2.0).tan();
        let viewport_h = 2.0 * h;
        let viewport_w = aspect * viewport_h;

        let w = (look_from - look_at).normalize();
        let u = up.cross(w).normalize();
        let v = w.cross(u);

        let horizontal = viewport_w * u;
        let vertical = viewport_h * v;
        let lower_left = look_from - horizontal / 2.0 - vertical / 2.0 - w;
        Self { origin: look_from, lower_left, horizontal, vertical }
    }

    /// Ray through normalized viewport coordinates u, v in [0, 1].
    pub fn ray(&self, u: f32, v: f32) -> (Vec3, Vec3) {
        let dir = self.lower_left + u * self.horizontal + v * self.vertical - self.origin;
        (self.origin, dir.normalize())
    }
}

/// The classic Cornell Box: white back/floor/ceiling, red left wall,
/// green right wall, a ceiling light, and two boxes. 1 unit = 1 metre
/// scale, box spans x/z in [-1, 1], y in [0, 2].
pub fn cornell_box() -> Scene {
    let mut s = Scene::new();
    let white = s.add_material(Material::diffuse(Vec3::new(0.73, 0.73, 0.73)));
    let red = s.add_material(Material::diffuse(Vec3::new(0.65, 0.05, 0.05)));
    let green = s.add_material(Material::diffuse(Vec3::new(0.12, 0.45, 0.09)));
    let light = s.add_material(Material::light(Vec3::splat(15.0)));

    // Floor y=0, ceiling y=2, back z=-1. Camera looks from +z.
    quad(&mut s, Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 1.0), white);
    quad(&mut s, Vec3::new(-1.0, 2.0, -1.0), Vec3::new(-1.0, 2.0, 1.0), Vec3::new(1.0, 2.0, 1.0), Vec3::new(1.0, 2.0, -1.0), white);
    quad(&mut s, Vec3::new(-1.0, 0.0, -1.0), Vec3::new(-1.0, 0.0, 1.0), Vec3::new(-1.0, 2.0, 1.0), Vec3::new(-1.0, 2.0, -1.0), red);
    quad(&mut s, Vec3::new(1.0, 0.0, -1.0), Vec3::new(1.0, 2.0, -1.0), Vec3::new(1.0, 2.0, 1.0), Vec3::new(1.0, 0.0, 1.0), green);
    quad(&mut s, Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0), Vec3::new(1.0, 2.0, -1.0), Vec3::new(-1.0, 2.0, -1.0), white);

    // Ceiling light (emissive quad, slightly below the ceiling).
    quad(&mut s, Vec3::new(-0.3, 1.999, -0.3), Vec3::new(0.3, 1.999, -0.3), Vec3::new(0.3, 1.999, 0.3), Vec3::new(-0.3, 1.999, 0.3), light);

    // Short box (left), tall box (right). Axis-aligned, built from quads.
    box_at(&mut s, Vec3::new(-0.7, 0.0, -0.2), Vec3::new(-0.1, 0.6, 0.4), white);
    box_at(&mut s, Vec3::new(0.15, 0.0, -0.55), Vec3::new(0.75, 1.2, 0.05), white);
    s
}

/// Axis-aligned box from min to max corner, all faces `material`.
fn box_at(s: &mut Scene, lo: Vec3, hi: Vec3, material: usize) {
    let (x0, y0, z0) = (lo.x, lo.y, lo.z);
    let (x1, y1, z1) = (hi.x, hi.y, hi.z);
    // Bottom / top
    quad(s, Vec3::new(x0, y0, z0), Vec3::new(x1, y0, z0), Vec3::new(x1, y0, z1), Vec3::new(x0, y0, z1), material);
    quad(s, Vec3::new(x0, y1, z0), Vec3::new(x0, y1, z1), Vec3::new(x1, y1, z1), Vec3::new(x1, y1, z0), material);
    // Sides
    quad(s, Vec3::new(x0, y0, z0), Vec3::new(x0, y0, z1), Vec3::new(x0, y1, z1), Vec3::new(x0, y1, z0), material);
    quad(s, Vec3::new(x1, y0, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y1, z1), Vec3::new(x1, y0, z1), material);
    quad(s, Vec3::new(x0, y0, z0), Vec3::new(x0, y1, z0), Vec3::new(x1, y1, z0), Vec3::new(x1, y0, z0), material);
    quad(s, Vec3::new(x0, y0, z1), Vec3::new(x1, y0, z1), Vec3::new(x1, y1, z1), Vec3::new(x0, y1, z1), material);
}

/// Shared SketchUp/Arunika heuristic for self-illuminated material names
/// (`Emissive`, `Neon`, `Lampu`, `Mat_Emit_*`, `LED_*`, `Lightbox`, etc.).
pub fn is_emissive_material_name(name: &str) -> bool {
    let n = name.to_lowercase();
    const SUBSTRINGS: &[&str] = &[
        "emissive",
        "emissif",
        "émissif",
        "neon",
        "néon",
        "lampu",
        "lampe",
        "lightbox",
        "light_box",
        "backlight",
        "backlit",
        "self_illum",
        "selfillum",
        "lightstrip",
        "light_strip",
        "ledstrip",
        "led_strip",
        "lightcoffer",
        "light_coffer",
        "polycoffer",
        "covelight",
        "cove_light",
        "tickerband",
        "ticker_band",
        "exitsign",
        "exit_sign",
    ];
    if SUBSTRINGS.iter().any(|k| n.contains(k)) {
        return true;
    }
    const TOKENS: &[&str] = &["emit", "led", "glow", "coffer"];
    n.split(|c: char| !c.is_alphanumeric())
        .any(|tok| TOKENS.contains(&tok))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_noon_london_june() {
        // 2024-06-21 12:00 UTC, London (51.5°N): solar noon, sun due
        // south, elevation 90 - |51.5 - 23.44| ≈ 61.9°.
        let (az, el) = sun_position(51.5, 0.0, 1_718_971_200);
        assert!((el - 61.9).abs() < 1.0, "elevation {el}");
        assert!((az - 180.0).abs() < 3.0, "azimuth {az}");
    }

    #[test]
    fn sun_noon_london_december() {
        // 2024-12-21 12:00 UTC, London: elevation 90 - |51.5 + 23.44|.
        let (az, el) = sun_position(51.5, 0.0, 1_734_782_400);
        assert!((el - 15.1).abs() < 1.0, "elevation {el}");
        assert!((az - 180.0).abs() < 3.0, "azimuth {az}");
    }

    #[test]
    fn sun_noon_jakarta_june_is_north() {
        // 2024-06-21 05:00 UTC ≈ solar noon in Jakarta (-6.2°):
        // the sun is NORTH of the observer at noon (declination
        // +23.44° > latitude), elevation 90 - |-6.2 - 23.44| ≈ 60.4°.
        let (az, el) = sun_position(-6.2, 106.8, 1_718_946_000);
        assert!((el - 60.4).abs() < 1.5, "elevation {el}");
        assert!(az < 4.0 || az > 356.0, "azimuth {az}");
    }

    #[test]
    fn sun_paris_sd02_morning() {
        // SD-02's own ShadowInfo: 2021-10-07 09:06:20 UTC, Paris
        // (48.867°N, 2.333°E) — a morning sun in the south-east.
        let (az, el) = sun_position(48.867, 2.333, 1_633_597_580);
        assert!((20.0..35.0).contains(&el), "elevation {el}");
        assert!((110.0..150.0).contains(&az), "azimuth {az}");
    }

    #[test]
    fn civil_from_unix_known() {
        assert_eq!(civil_from_unix(1_633_597_580), (2021, 10, 7, 9, 6, 20));
        assert_eq!(civil_from_unix(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil_from_unix(1_700_000_000), (2023, 11, 14, 22, 13, 20));
    }

    #[test]
    fn sun_info_label() {
        let s = SunInfo {
            direction: Vec3::new(0.0, -1.0, 0.0),
            year: 2021,
            month: 10,
            day: 7,
            hour: 10,
            minute: 6,
            city: "Paris".to_string(),
            latitude: 48.867,
            longitude: 2.333,
            north_deg: 0.0,
            below_horizon: false,
        };
        assert_eq!(s.label(), "07 Okt 2021 · 10:06 AM · Paris");
        assert_eq!(s.time_label(), "10:06 AM");
    }

    #[test]
    fn rgb_hls_roundtrip() {
        let samples = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            [0.72, 0.41, 0.23],
            [0.15, 0.63, 0.88],
        ];
        for [r, g, b] in samples {
            let (h, l, s) = rgb_to_hls(r, g, b);
            let (rr, gg, bb) = hls_to_rgb(h, l, s);
            assert!(
                (r - rr).abs() < 1e-4 && (g - gg).abs() < 1e-4 && (b - bb).abs() < 1e-4,
                "roundtrip mismatch for [{r},{g},{b}] -> ({h},{l},{s}) -> [{rr},{gg},{bb}]"
            );
        }
    }

    #[test]
    fn sketchup_shift_identity_when_target_equals_avg() {
        let avg = [0.45, 0.62, 0.31];
        let px = [0.35, 0.70, 0.25];
        let deltas = sketchup_colorize_deltas(avg, avg, ColorizeMode::Shift);
        let out = sketchup_colorize_pixel(px, deltas, ColorizeMode::Shift);
        for i in 0..3 {
            assert!((out[i] - px[i]).abs() < 1e-4, "channel {i}: {out:?} != {px:?}");
        }
    }

    #[test]
    fn sketchup_shift_hue_and_brighten() {
        // Green texture shifted to red -> red, not black.
        let green = [0.1, 0.8, 0.1];
        let red = [0.8, 0.1, 0.1];
        let deltas = sketchup_colorize_deltas(green, red, ColorizeMode::Shift);
        let out = sketchup_colorize_pixel(green, deltas, ColorizeMode::Shift);
        assert!(out[0] > 0.75 && out[1] < 0.15 && out[2] < 0.15, "got {out:?}");

        // Dark texture shifted toward white -> brightens to white/bright greyscale.
        let dark = [0.2, 0.2, 0.2];
        let white = [1.0, 1.0, 1.0];
        let deltas_w = sketchup_colorize_deltas(dark, white, ColorizeMode::Shift);
        let out_w = sketchup_colorize_pixel(dark, deltas_w, ColorizeMode::Shift);
        assert!(out_w[0] > 0.99 && out_w[1] > 0.99 && out_w[2] > 0.99, "got {out_w:?}");
    }

    #[test]
    fn sketchup_tint_forces_uniform_hue() {
        let avg = [0.5, 0.5, 0.3];
        let target_blue = [0.2, 0.3, 0.9];
        let deltas = sketchup_colorize_deltas(avg, target_blue, ColorizeMode::Tint);
        let px_red = [0.8, 0.2, 0.2];
        let px_green = [0.2, 0.7, 0.2];
        let out_a = sketchup_colorize_pixel(px_red, deltas, ColorizeMode::Tint);
        let out_b = sketchup_colorize_pixel(px_green, deltas, ColorizeMode::Tint);
        let (ha, _, _) = rgb_to_hls(out_a[0], out_a[1], out_a[2]);
        let (hb, _, _) = rgb_to_hls(out_b[0], out_b[1], out_b[2]);
        let (ht, _, _) = rgb_to_hls(target_blue[0], target_blue[1], target_blue[2]);
        assert!((ha - ht).abs() < 1.0, "out_a hue {ha} != {ht}");
        assert!((hb - ht).abs() < 1.0, "out_b hue {hb} != {ht}");
    }

    #[test]
    fn sketchup_shift_from_monochrome_adds_target_hue_and_sat() {
        let grey = [0.5, 0.5, 0.5];
        let orange = [0.9, 0.5, 0.1];
        let deltas = sketchup_colorize_deltas(grey, orange, ColorizeMode::Shift);
        let out = sketchup_colorize_pixel(grey, deltas, ColorizeMode::Shift);
        for i in 0..3 {
            assert!((out[i] - orange[i]).abs() < 1e-3, "channel {i}: {out:?} != {orange:?}");
        }
    }

    #[test]
    fn is_emissive_material_name_matches_fixtures_without_false_positives() {
        for pos in [
            "Mat_Emissive_Warm",
            "Mat_Emit_PolyCoffer",
            "Mat_Emit_AccentStrip",
            "LED_Warm_3000K",
            "Lightbox_Hero",
            "Émissif blanc",
            "Lampu Plafon",
            "Ceiling_Coffer_Fill",
            "NeonSign",
        ] {
            assert!(is_emissive_material_name(pos), "expected emissive match for {pos}");
        }
        for neg in [
            "Wood_Tiled_Floor",
            "Oak_Paneled_Wall",
            "Plaster_White",
            "Delimited_Metal",
        ] {
            assert!(!is_emissive_material_name(neg), "unexpected emissive match for {neg}");
        }
    }
}
