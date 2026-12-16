//! Shared physical atmospheric sky, cloud FBM, and blackbody color math.
//!
//! Used by both the Bevy GPU viewport (`arunika-viewer`) and the CPU path
//! tracer (`arunika-pathtracer`) so sky gradients, sunset/night scatter,
//! clouds, and solar corona match 1:1 across engines.

use glam::Vec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CloudKind {
    #[default]
    Cumulus,
    Stratus,
    Cirrus,
    Nimbus,
}

impl CloudKind {
    pub fn from_str_name(s: &str) -> Self {
        match s {
            "Stratus" => Self::Stratus,
            "Cirrus" => Self::Cirrus,
            "Nimbus" => Self::Nimbus,
            _ => Self::Cumulus,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CloudParams {
    pub kind: CloudKind,
    pub amount: f32,
    pub mid: f32,
    pub cirrus: f32,
    pub seed: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SkyParams {
    /// Unit vector pointing TOWARD the sun.
    pub sun_dir: Vec3,
    /// Sun elevation angle in degrees (-30..=88).
    pub elevation_deg: f32,
    /// Sun/light correlated color temperature in Kelvin.
    pub temperature_kelvin: f32,
    /// Direct sun intensity in lux (0..=120_000).
    pub sun_intensity: f32,
    /// Whether to draw the bright solar disc & corona (true for skybox/specular,
    /// false for diffuse irradiance sampling).
    pub with_sun: bool,
    /// Atmospheric cloud haze (0..1).
    pub haze: f32,
    pub clouds: CloudParams,
}

impl Default for SkyParams {
    fn default() -> Self {
        Self {
            sun_dir: Vec3::new(-0.45, 0.75, 0.5).normalize(),
            elevation_deg: 55.0,
            temperature_kelvin: 5600.0,
            sun_intensity: 90_000.0,
            with_sun: true,
            haze: 0.0,
            clouds: CloudParams::default(),
        }
    }
}

/// Correlated color temperature (1,000..=15,000 K) -> **linear** sRGB [0..1]
/// normalized to peak component 1.0 (Tanner Helland CIE curve linearized).
#[inline]
pub fn kelvin_to_linear_rgb(kelvin: f32) -> [f32; 3] {
    let temp = kelvin.clamp(1000.0, 15000.0) / 100.0;
    let r = if temp <= 66.0 {
        255.0
    } else {
        (329.69873 * (temp - 60.0).powf(-0.13320476)).clamp(0.0, 255.0)
    };
    let g = if temp <= 66.0 {
        (99.4708 * temp.ln() - 161.11957).clamp(0.0, 255.0)
    } else {
        (288.12216 * (temp - 60.0).powf(-0.07551485)).clamp(0.0, 255.0)
    };
    let b = if temp >= 66.0 {
        255.0
    } else if temp <= 19.0 {
        0.0
    } else {
        (138.51773 * (temp - 10.0).ln() - 305.0448).clamp(0.0, 255.0)
    };
    let to_lin = |c: f32| -> f32 {
        let s = (c / 255.0).clamp(0.0, 1.0);
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let lr = to_lin(r);
    let lg = to_lin(g);
    let lb = to_lin(b);
    let peak = lr.max(lg).max(lb).max(1e-5);
    [lr / peak, lg / peak, lb / peak]
}

#[inline]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash_u32(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix.wrapping_mul(374_761_393) ^ iy.wrapping_mul(668_265_263)) as u32;
    h ^= seed.wrapping_mul(1_597_334_677);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xFFFF) as f32 / 65535.0
}

#[inline]
fn value_noise_2d(u: f32, v: f32, seed: u32) -> f32 {
    let ix = u.floor() as i32;
    let iy = v.floor() as i32;
    let fx = u - ix as f32;
    let fy = v - iy as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash_u32(ix, iy, seed);
    let b = hash_u32(ix + 1, iy, seed);
    let c = hash_u32(ix, iy + 1, seed);
    let d = hash_u32(ix + 1, iy + 1, seed);
    (a * (1.0 - sx) + b * sx) * (1.0 - sy) + (c * (1.0 - sx) + d * sx) * sy
}

/// 4-octave FBM noise in `[0, 1]` for smooth organic clouds without 128px blockiness.
#[inline]
fn cloud_fbm(u: f32, v: f32, seed: u32) -> f32 {
    let n0 = value_noise_2d(u, v, seed);
    let n1 = value_noise_2d(u * 2.03 + 7.1, v * 2.03 + 3.4, seed.wrapping_add(11));
    let n2 = value_noise_2d(u * 4.11 + 19.3, v * 4.11 + 11.7, seed.wrapping_add(29));
    let n3 = value_noise_2d(u * 8.27 + 41.9, v * 8.27 + 23.1, seed.wrapping_add(53));
    n0 * 0.52 + n1 * 0.27 + n2 * 0.14 + n3 * 0.07
}

/// Cloud coverage `(opacity, sun_shading_weight, albedo_tint)` in direction `dir`.
fn cloud_cover(dir: Vec3, clouds: &CloudParams) -> Option<(f32, f32, Vec3)> {
    if dir.y < 0.005 || (clouds.amount <= 0.001 && clouds.mid <= 0.001 && clouds.cirrus <= 0.001) {
        return None;
    }
    // Fade clouds near the horizon into atmospheric Perspective haze.
    let horizon_fade = smoothstep(0.005, 0.18, dir.y);
    let denom = dir.y + 0.35;
    let u = dir.x / denom;
    let v = dir.z / denom;

    let (cover, detail, base_col) = match clouds.kind {
        CloudKind::Stratus => {
            let n = cloud_fbm(u * 1.15, v * 2.8, clouds.seed);
            let c = smoothstep(0.42 - clouds.amount * 0.16, 0.72, n) * clouds.amount;
            (c, n, Vec3::new(0.84, 0.86, 0.90))
        }
        CloudKind::Cirrus => {
            let warp = cloud_fbm(u * 1.8, v * 1.8, clouds.seed.wrapping_add(7)) * 0.6;
            let n = cloud_fbm(u * 4.2 + warp, v * 1.2 - warp * 0.4, clouds.seed);
            let strength = clouds.cirrus.max(clouds.amount * 0.6);
            let c = smoothstep(0.54, 0.82, n) * strength * 0.72;
            (c, n, Vec3::new(0.95, 0.96, 0.99))
        }
        CloudKind::Nimbus => {
            let n = cloud_fbm(u * 1.65, v * 1.65, clouds.seed);
            let c = smoothstep(0.32 - clouds.amount * 0.14, 0.68, n) * clouds.amount;
            (c, n, Vec3::new(0.28, 0.30, 0.35))
        }
        CloudKind::Cumulus => {
            let macro_n = cloud_fbm(u * 1.85, v * 1.85, clouds.seed);
            let puffs = cloud_fbm(u * 3.6 + 5.2, v * 3.6 + 2.8, clouds.seed.wrapping_add(3));
            let n = macro_n * 0.72 + puffs * 0.28;
            let amt = clouds.amount.max(clouds.mid);
            let c = smoothstep(0.52 - amt * 0.24, 0.76, n) * amt;
            (c, n, Vec3::new(0.94, 0.95, 0.98))
        }
    };

    let final_cover = (cover * horizon_fade).clamp(0.0, 1.0);
    if final_cover <= 0.005 {
        None
    } else {
        Some((final_cover, detail, base_col))
    }
}

/// Normalized daytime sky brightness factor `[0.04, 1.0]` used as a quick scaler
/// for intensity-driven fallback clear color and skybox sanity checks.
#[inline]
pub fn sky_day_factor(intensity: f32) -> f32 {
    (intensity / 30_000.0).clamp(0.04, 1.0)
}

/// Evaluate physical scene-referred linear sky radiance `[R, G, B]` scaled so
/// a bright midday horizon sits around `0.55–0.75` (`* SKY_BASE_CD_M2 = 10_000 cd/m²`)
/// and a deep midnight sky sits around `0.001–0.004` (`~10–40 cd/m²`).
pub fn sky_radiance_linear(dir: Vec3, p: &SkyParams) -> Vec3 {
    let dir = dir.normalize_or_zero();
    let sun_dir = p.sun_dir.normalize_or_zero();
    let sun_rgb = Vec3::from_array(kelvin_to_linear_rgb(p.temperature_kelvin));

    // Sun elevation blending:
    //  day_w:   1.0 above +20 deg, fades to 0.0 below -6 deg
    //  twi_w:   peaks near sunset/sunrise (-4..+18 deg) or when Temperature < 4500 K
    //  night_w: 1.0 below -6 deg (or very low <= 25 lx sun intensity)
    let el = p.elevation_deg;
    let el_day = smoothstep(-5.0, 22.0, el);
    let intensity_day = smoothstep(20.0, 15_000.0, p.sun_intensity);
    let day_or_twi = el_day.min(smoothstep(10.0, 200.0, p.sun_intensity).max(el_day));
    let warm_el = (1.0 - smoothstep(-3.0, 24.0, el)) * smoothstep(-10.0, -1.0, el);
    let warm_kelvin = ((4500.0 - p.temperature_kelvin).max(0.0) / 2500.0).clamp(0.0, 1.0);
    let warm_w = (warm_el * 0.95).max(warm_kelvin * 0.85 * el_day);
    let night_w = 1.0 - smoothstep(-9.0, 2.0, el).min(smoothstep(8.0, 120.0, p.sun_intensity));

    // Noon / clear Rayleigh palette (linear)
    let day_zen = Vec3::new(0.055, 0.165, 0.560);
    let day_hor = Vec3::new(0.480, 0.670, 0.910);

    // Golden-hour Rayleigh/Mie sunset palette
    let sun_horiz = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize_or_zero();
    let dir_horiz = Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero();
    let sun_azimuth_align = (dir_horiz.dot(sun_horiz) * 0.5 + 0.5).clamp(0.0, 1.0);
    let dusk_zen = Vec3::new(0.045, 0.075, 0.240);
    let dusk_hor_sun = Vec3::new(1.050, 0.420, 0.120) * sun_rgb.lerp(Vec3::ONE, 0.25);
    let dusk_hor_anti = Vec3::new(0.240, 0.270, 0.420);
    let dusk_hor = dusk_hor_anti.lerp(dusk_hor_sun, sun_azimuth_align.powf(1.8));

    // Night palette (~10-40 cd/m² when scaled by SKY_BASE_CD_M2)
    let night_zen = Vec3::new(0.0006, 0.0012, 0.0036);
    let night_hor = Vec3::new(0.0014, 0.0024, 0.0058);

    // Intensity softening (e.g. Overcast 15k lx dims zenith relative to 90k Noon without going pitch black)
    let lum_scale = 0.22 + 0.78 * intensity_day.sqrt();
    let base_zen = day_zen.lerp(dusk_zen, warm_w) * (day_or_twi * lum_scale) + night_zen * night_w;
    let base_hor = day_hor.lerp(dusk_hor, warm_w) * (day_or_twi * lum_scale) + night_hor * night_w;

    let mut c = if dir.y >= 0.0 {
        // Exponential airmass curve -> vivid zenith overhead, glowing scatter band at horizon
        let k = (1.0 - (-dir.y * 3.8).exp()).clamp(0.0, 1.0);
        base_hor.lerp(base_zen, k.powf(0.75))
    } else {
        // Lower hemisphere: smooth ground bounce matching horizon edge (no harsh brown cutoff bar)
        let k = (-dir.y * 7.5).min(1.0);
        let ground_bounce = Vec3::new(0.11, 0.11, 0.12) * (day_or_twi * lum_scale)
            + Vec3::new(0.0006, 0.0008, 0.0014) * night_w;
        base_hor.lerp(ground_bounce, k.sqrt())
    };

    // Mie solar forward aureole & bright HDR sun disc
    if p.with_sun && el > -2.0 && p.sun_intensity > 25.0 {
        let d = dir.dot(sun_dir).max(0.0);
        let sun_vis = smoothstep(-2.0, 6.0, el) * smoothstep(25.0, 5_000.0, p.sun_intensity);
        let mie_halo = (d.powf(10.0) * 0.22 + d.powf(72.0) * 0.65) * sun_vis;
        let disc = smoothstep(0.99975, 0.99994, d) * 14.0 * sun_vis;
        c += sun_rgb * (mie_halo + disc);
    }

    // Procedural FBM clouds lit by sun warmth & atmospheric ambient
    if let Some((cover, detail, cloud_tint)) = cloud_cover(dir, &p.clouds) {
        let sun_lit = if el > 0.0 {
            let align = (dir.dot(sun_dir) * 0.5 + 0.5).clamp(0.0, 1.0);
            let crest = smoothstep(0.35, 0.85, detail);
            let day_cloud = base_hor * 0.55 + sun_rgb * (0.45 * crest + 0.22 * align) * lum_scale;
            cloud_tint * day_cloud
        } else {
            cloud_tint * (night_hor * 1.4)
        };
        c = c.lerp(sun_lit, cover);
    }

    // Soft atmospheric overcast veil (desaturates slightly toward luminous mist without dull grey wash)
    let h = p.haze.clamp(0.0, 1.0);
    if h > 0.001 {
        let mist_day = Vec3::new(0.46, 0.50, 0.56) * (0.45 + 0.55 * intensity_day.sqrt());
        let mist = mist_day * day_or_twi + night_hor * 1.3 * night_w;
        c = c.lerp(mist, h * 0.72);
    }

    c.max(Vec3::ZERO)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kelvin_warm_has_more_red_than_blue() {
        let warm = kelvin_to_linear_rgb(2500.0);
        let cool = kelvin_to_linear_rgb(8000.0);
        assert!(warm[0] > warm[2] * 3.0, "2500K should be strongly warm: {warm:?}");
        assert!(cool[2] >= cool[0], "8000K should lean blue: {cool:?}");
    }

    #[test]
    fn dusk_horizon_warmer_and_night_dimmer_than_noon() {
        let dir_sun_horiz = Vec3::new(0.0, 0.05, 1.0).normalize();
        let noon = SkyParams {
            sun_dir: Vec3::new(0.0, 0.866, 0.5).normalize(),
            elevation_deg: 60.0,
            temperature_kelvin: 5600.0,
            sun_intensity: 90_000.0,
            with_sun: false,
            haze: 0.0,
            clouds: CloudParams::default(),
        };
        let dusk = SkyParams {
            sun_dir: Vec3::new(0.0, 0.07, 0.997).normalize(),
            elevation_deg: 4.0,
            temperature_kelvin: 3000.0,
            sun_intensity: 2_500.0,
            with_sun: false,
            haze: 0.0,
            clouds: CloudParams::default(),
        };
        let night = SkyParams {
            sun_dir: Vec3::new(0.0, -0.25, 0.96).normalize(),
            elevation_deg: -15.0,
            temperature_kelvin: 6500.0,
            sun_intensity: 5.0,
            with_sun: false,
            haze: 0.0,
            clouds: CloudParams::default(),
        };

        let c_noon = sky_radiance_linear(dir_sun_horiz, &noon);
        let c_dusk = sky_radiance_linear(dir_sun_horiz, &dusk);
        let c_night = sky_radiance_linear(Vec3::Y, &night);

        let noon_rb = c_noon.x / c_noon.z.max(1e-5);
        let dusk_rb = c_dusk.x / c_dusk.z.max(1e-5);
        assert!(dusk_rb > noon_rb * 1.5, "dusk horizon should scatter warmer red/blue ratio than noon: dusk={dusk_rb}, noon={noon_rb}");
        assert!(c_night.z > c_night.x * 1.5, "night zenith should be deep navy blue: {c_night:?}");
        assert!(c_night.length() < c_dusk.length() * 0.1, "night must be far dimmer than dusk: night={c_night:?}, dusk={c_dusk:?}");
    }
}
