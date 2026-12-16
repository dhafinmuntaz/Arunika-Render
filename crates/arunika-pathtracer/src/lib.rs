//! CPU Monte Carlo path tracer: BVH + integrator + ACES tone mapping.
//!
//! Reads `arunika_core::Scene` only. No file I/O here — the CLI owns that.

#[cfg(feature = "gpu")]
mod gpu;
pub mod studio;

use arunika_core::{
    sketchup_colorize_deltas, sketchup_colorize_pixel, Camera, ColorizeMode, MaterialKind, Scene,
    Triangle, Vec3,
};
use image::{Rgb, RgbImage};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Directional sun light, sampled explicitly (next-event estimation)
/// so surfaces get a strong key light + shadows even with few bounces.
#[derive(Debug, Clone, Copy)]
pub struct Sun {
    /// Direction TOWARD the sun (unit length).
    pub direction: Vec3,
    pub color: Vec3,
    pub intensity: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self {
            direction: Vec3::new(-0.45, 0.75, 0.5).normalize(),
            color: Vec3::new(1.0, 0.96, 0.88),
            intensity: 3.0,
        }
    }
}

pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    /// Samples per pixel.
    pub spp: u32,
    /// Max path bounces.
    pub max_depth: u32,
    /// Directional sun (explicitly sampled). `None` = sky light only.
    pub sun: Option<Sun>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { width: 400, height: 400, spp: 32, max_depth: 8, sun: Some(Sun::default()) }
    }
}

// ---------------------------------------------------------------------------
// Ray / hit
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Hit {
    point: Vec3,
    normal: Vec3,
    material: usize,
    /// UV interpolated at the hit point (for texture sampling).
    uv: [f32; 2],
}

/// Möller–Trumbore. Returns (distance `t`, barycentric u, v), if hit.
fn ray_triangle(origin: Vec3, dir: Vec3, tri: &Triangle) -> Option<(f32, f32, f32)> {
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = origin - tri.v0;
    let u = tvec.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tvec.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    if t > 1e-4 { Some((t, u, v)) } else { None }
}

// ---------------------------------------------------------------------------
// BVH (median split, flat node list)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    fn empty() -> Self {
        Self { min: Vec3::splat(f32::INFINITY), max: Vec3::splat(f32::NEG_INFINITY) }
    }
    fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }
    fn grow_tri(&mut self, t: &Triangle) {
        self.grow_point(t.v0);
        self.grow_point(t.v1);
        self.grow_point(t.v2);
    }
    fn longest_axis(&self) -> usize {
        let d = self.max - self.min;
        if d.x >= d.y && d.x >= d.z {
            0
        } else if d.y >= d.z {
            1
        } else {
            2
        }
    }
    /// Slab test. `inv_dir` is 1/dir per component.
    fn hit(&self, origin: Vec3, inv_dir: Vec3, mut tmin: f32, mut tmax: f32) -> bool {
        for axis in 0..3 {
            let o = origin[axis];
            let inv = inv_dir[axis];
            let (mut t0, mut t1) = ((self.min[axis] - o) * inv, (self.max[axis] - o) * inv);
            if inv < 0.0 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
struct Node {
    bounds: Aabb,
    left: i32,  // -1 = leaf
    right: i32, // -1 = leaf
    first: usize,
    count: usize,
}

pub struct Bvh {
    nodes: Vec<Node>,
    indices: Vec<usize>,
    root: usize,
}

impl Bvh {
    pub fn build(scene: &Scene) -> Self {
        let mut indices: Vec<usize> = (0..scene.triangles.len()).collect();
        let mut nodes: Vec<Node> = Vec::new();
        let n = indices.len();
        let root = build_node(scene, &mut indices, &mut nodes, 0, n, 0);
        Self { nodes, indices, root }
    }

    /// Closest hit, if any. Normal is flipped to face the incoming ray.
    fn intersect(&self, scene: &Scene, origin: Vec3, dir: Vec3) -> Option<Hit> {
        let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
        let mut best: Option<Hit> = None;
        let mut best_t = f32::INFINITY;
        let mut stack: Vec<usize> = vec![self.root];
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx];
            if !node.bounds.hit(origin, inv_dir, 1e-4, best_t) {
                continue;
            }
            if node.left == -1 {
                for k in 0..node.count {
                    let tri = &scene.triangles[self.indices[node.first + k]];
                    if let Some((t, bu, bv)) = ray_triangle(origin, dir, tri) {
                        if t < best_t {
                            best_t = t;
                            let point = origin + t * dir;
                            let mut n = tri.normal();
                            if n.dot(dir) > 0.0 {
                                n = -n;
                            }
                            let w = 1.0 - bu - bv;
                            let uv = [
                                w * tri.uv[0][0] + bu * tri.uv[1][0] + bv * tri.uv[2][0],
                                w * tri.uv[0][1] + bu * tri.uv[1][1] + bv * tri.uv[2][1],
                            ];
                            best = Some(Hit { point, normal: n, material: tri.material, uv });
                        }
                    }
                }
            } else {
                stack.push(node.left as usize);
                stack.push(node.right as usize);
            }
        }
        best
    }
}

fn build_node(
    scene: &Scene,
    indices: &mut Vec<usize>,
    nodes: &mut Vec<Node>,
    start: usize,
    end: usize,
    depth: usize,
) -> usize {
    let count = end - start;
    let mut bounds = Aabb::empty();
    let mut centroid_bounds = Aabb::empty();
    for k in start..end {
        let tri = &scene.triangles[indices[k]];
        bounds.grow_tri(tri);
        centroid_bounds.grow_point(tri.centroid());
    }
    if count <= 4 || depth >= 24 {
        nodes.push(Node { bounds, left: -1, right: -1, first: start, count });
        return nodes.len() - 1;
    }
    let axis = centroid_bounds.longest_axis();
    indices[start..end].sort_by(|&a, &b| {
        scene.triangles[a].centroid()[axis]
            .partial_cmp(&scene.triangles[b].centroid()[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = (start + end) / 2;
    if mid == start || mid == end {
        nodes.push(Node { bounds, left: -1, right: -1, first: start, count });
        return nodes.len() - 1;
    }
    let left = build_node(scene, indices, nodes, start, mid, depth + 1);
    let right = build_node(scene, indices, nodes, mid, end, depth + 1);
    nodes.push(Node { bounds, left: left as i32, right: right as i32, first: 0, count: 0 });
    nodes.len() - 1
}

// ---------------------------------------------------------------------------
// Sampling helpers
// ---------------------------------------------------------------------------

fn random_in_unit_sphere(rng: &mut SmallRng) -> Vec3 {
    loop {
        let v = Vec3::new(
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
            rng.random_range(-1.0..1.0),
        );
        if v.length_squared() < 1.0 {
            return v;
        }
    }
}

fn random_unit_vector(rng: &mut SmallRng) -> Vec3 {
    let v = random_in_unit_sphere(rng).normalize();
    if v.is_nan() { Vec3::Y } else { v }
}

fn reflect(v: Vec3, n: Vec3) -> Vec3 {
    v - 2.0 * v.dot(n) * n
}

fn refract(uv: Vec3, n: Vec3, eta: f32) -> Vec3 {
    let cos_theta = (-uv).dot(n).min(1.0);
    let r_perp = eta * (uv + cos_theta * n);
    let r_par = -(1.0 - r_perp.length_squared()).abs().sqrt() * n;
    r_perp + r_par
}

fn schlick(cos: f32, ior: f32) -> f32 {
    let r0 = ((1.0 - ior) / (1.0 + ior)).powi(2);
    r0 + (1.0 - r0) * (1.0 - cos).powi(5)
}

// ---------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------

/// Decode all scene textures once (raw PNG/JPEG) — decoding per
/// hit would destroy performance. `None` = decode failed / empty slot.
fn decode_textures(scene: &Scene) -> Vec<Option<RgbImage>> {
    scene
        .textures
        .iter()
        .map(|t| image::load_from_memory(&t.bytes).ok().map(|i| i.to_rgb8()))
        .collect()
}

/// Arithmetic mean `[r, g, b]` in `[0, 1]` across all pixels of an `RgbImage`.
fn rgb_image_average(img: &RgbImage) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let mut count = 0u64;
    for p in img.pixels() {
        sum[0] += p.0[0] as f64;
        sum[1] += p.0[1] as f64;
        sum[2] += p.0[2] as f64;
        count += 1;
    }
    if count == 0 {
        return [0.5, 0.5, 0.5];
    }
    let inv = 1.0 / (count as f64 * 255.0);
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

/// Pre-bake SketchUp HLS colorize (`Shift` / `Tint`) into an `RgbImage`.
fn bake_sketchup_colorize_rgb(img: &RgbImage, target: Vec3, mode: ColorizeMode) -> RgbImage {
    let from_rgb = rgb_image_average(img);
    let deltas = sketchup_colorize_deltas(from_rgb, [target.x, target.y, target.z], mode);
    let mut out = img.clone();
    for p in out.pixels_mut() {
        let px = [
            p.0[0] as f32 / 255.0,
            p.0[1] as f32 / 255.0,
            p.0[2] as f32 / 255.0,
        ];
        let [r, g, b] = sketchup_colorize_pixel(px, deltas, mode);
        p.0 = [
            (r * 255.0).round().clamp(0.0, 255.0) as u8,
            (g * 255.0).round().clamp(0.0, 255.0) as u8,
            (b * 255.0).round().clamp(0.0, 255.0) as u8,
        ];
    }
    out
}

/// Build per-material texture references: uncolorized / `Multiply` materials share
/// the raw decoded `Arc<RgbImage>`, while `Shift`/`Tint` materials get a pre-baked image.
fn build_material_textures(
    scene: &Scene,
    decoded: &[Option<RgbImage>],
) -> Vec<Option<Arc<RgbImage>>> {
    let raw_arcs: Vec<Option<Arc<RgbImage>>> = decoded
        .iter()
        .map(|opt| opt.as_ref().map(|img| Arc::new(img.clone())))
        .collect();
    let mut cache: HashMap<(usize, Option<[u32; 3]>, u8), Arc<RgbImage>> = HashMap::new();
    scene
        .materials
        .iter()
        .map(|mat| {
            let ti = mat.texture?;
            let base_arc = raw_arcs.get(ti)?.as_ref()?;
            match (mat.texture_tint, mat.colorize_mode) {
                (Some(tint), ColorizeMode::Shift | ColorizeMode::Tint) => {
                    let mode_id = match mat.colorize_mode {
                        ColorizeMode::Shift => 1,
                        ColorizeMode::Tint => 2,
                        ColorizeMode::Multiply => 0,
                    };
                    let key = (
                        ti,
                        Some([tint.x.to_bits(), tint.y.to_bits(), tint.z.to_bits()]),
                        mode_id,
                    );
                    if let Some(cached) = cache.get(&key) {
                        return Some(Arc::clone(cached));
                    }
                    let baked = Arc::new(bake_sketchup_colorize_rgb(
                        base_arc,
                        tint,
                        mat.colorize_mode,
                    ));
                    cache.insert(key, Arc::clone(&baked));
                    Some(baked)
                }
                _ => Some(Arc::clone(base_arc)),
            }
        })
        .collect()
}

/// Bilinear wrap sample of an `RgbImage` at SketchUp/OBJ bottom-left UVs
/// (`v=0` at bottom; image rows run from the top, so `v` is flipped).
fn sample_rgb_image(img: &RgbImage, uv: [f32; 2]) -> Vec3 {
    let w = img.width() as f32;
    let h = img.height() as f32;
    if w < 1.0 || h < 1.0 {
        return Vec3::ONE;
    }
    let wrap = |x: f32| ((x % 1.0) + 1.0) % 1.0;
    // Texel coordinates wrap in texel space (not UV space): u=1.0
    // is the texture's right edge (last column), not column 0 —
    // wrapping UV first would shift the edge of every tile.
    let fx = wrap(uv[0]) * w - 0.5;
    let fy = (1.0 - wrap(uv[1])) * h - 0.5;
    let x0 = fx.floor() as i32;
    let y0 = fy.floor() as i32;
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);
    let x0w = x0.rem_euclid(img.width() as i32) as u32;
    let y0w = y0.rem_euclid(img.height() as i32) as u32;
    let x1w = (x0 + 1).rem_euclid(img.width() as i32) as u32;
    let y1w = (y0 + 1).rem_euclid(img.height() as i32) as u32;
    let px = |x: u32, y: u32| {
        let p = img.get_pixel(x, y).0;
        Vec3::new(p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0)
    };
    px(x0w, y0w) * (1.0 - tx) * (1.0 - ty)
        + px(x1w, y0w) * tx * (1.0 - ty)
        + px(x0w, y1w) * (1.0 - tx) * ty
        + px(x1w, y1w) * tx * ty
}

/// Sample albedo at the hit UV (bilinear, wrap): texel × SketchUp tint
/// when `texture_tint` is set, texel as-is when not (same as the
/// viewer's `display_albedo` rule). v=0 is at the bottom (SketchUp/OBJ
/// convention) while `image` rows run from the top, so the v axis is
/// flipped. No texture / failed decode -> flat albedo.
#[cfg(test)]
fn sample_albedo(mat: &arunika_core::Material, uv: [f32; 2], decoded: &[Option<RgbImage>]) -> Vec3 {
    let Some(ti) = mat.texture else {
        return mat.albedo;
    };
    let Some(Some(img)) = decoded.get(ti) else {
        return mat.albedo;
    };
    if img.width() < 1 || img.height() < 1 {
        return mat.albedo;
    }
    let c = sample_rgb_image(img, uv);
    match (mat.texture_tint, mat.colorize_mode) {
        (Some(tint), ColorizeMode::Multiply) => c * tint,
        (Some(tint), mode) => {
            let from_rgb = rgb_image_average(img);
            let deltas = sketchup_colorize_deltas(from_rgb, [tint.x, tint.y, tint.z], mode);
            Vec3::from_array(sketchup_colorize_pixel([c.x, c.y, c.z], deltas, mode))
        }
        (None, _) => c,
    }
}

/// Sample albedo using pre-baked per-material textures during `render`.
fn sample_material_albedo(
    mat_idx: usize,
    mat: &arunika_core::Material,
    uv: [f32; 2],
    mat_textures: &[Option<Arc<RgbImage>>],
) -> Vec3 {
    if mat.texture.is_none() {
        return mat.albedo;
    }
    let Some(Some(img)) = mat_textures.get(mat_idx) else {
        return mat.albedo;
    };
    if img.width() < 1 || img.height() < 1 {
        return mat.albedo;
    }
    let c = sample_rgb_image(img, uv);
    match (mat.texture_tint, mat.colorize_mode) {
        (Some(tint), ColorizeMode::Multiply) => c * tint,
        _ => c,
    }
}

/// Sunlight transmittance along a shadow ray: 1 = sun fully
/// visible, 0 = blocked by an opaque object. Transparent materials
/// weaken light according to their opacity instead of blocking it fully —
/// glass no longer casts a solid shadow. Limited to 16 surfaces
/// (a ray passing through more is treated as exhausted).
fn shadow_transmittance(scene: &Scene, bvh: &Bvh, origin: Vec3, dir: Vec3) -> f32 {
    let mut t = 1.0f32;
    let mut o = origin;
    for _ in 0..16 {
        let Some(hit) = bvh.intersect(scene, o, dir) else {
            break;
        };
        let mat = &scene.materials[hit.material];
        if !mat.is_transparent() {
            return 0.0;
        }
        t *= mat.opacity;
        if t < 0.01 {
            return 0.0;
        }
        o = hit.point + dir * 1e-3;
    }
    t
}

// ---------------------------------------------------------------------------
// Integrator
// ---------------------------------------------------------------------------

fn sky(dir: Vec3, sun: Option<&Sun>) -> Vec3 {
    // Sun disc: a ray escaping toward the sun "sees"
    // the sun itself, not just the gradient — a visible light source in the sky.
    if let Some(sun) = sun {
        if dir.dot(sun.direction) > 0.9995 {
            return sun.color * sun.intensity;
        }
    }
    let t = 0.5 * (dir.y + 1.0);
    (Vec3::ONE * (1.0 - t) + Vec3::new(0.5, 0.7, 1.0) * t) * 0.6
}

fn radiance(
    scene: &Scene,
    bvh: &Bvh,
    mat_textures: &[Option<Arc<RgbImage>>],
    origin: Vec3,
    dir: Vec3,
    rng: &mut SmallRng,
    max_depth: u32,
    sun: Option<&Sun>,
) -> Vec3 {
    let mut throughput = Vec3::ONE;
    let mut color = Vec3::ZERO;
    let mut origin = origin;
    let mut dir = dir;
    // `while` (not `for`): the alpha test below uses `continue`
    // without consuming a bounce — a ray may pass through many
    // transparent layers before actually bouncing.
    let mut depth = 0u32;
    while depth < max_depth {
        let Some(hit) = bvh.intersect(scene, origin, dir) else {
            color += throughput * sky(dir, sun);
            break;
        };
        let mat = &scene.materials[hit.material];
        if mat.is_light() {
            color += throughput * mat.emission;
            break;
        }
        // Stochastic alpha test: a ray sometimes just passes through
        // transparent material (throughput unchanged) — SketchUp glass
        // (Diffuse + opacity < 1) is no longer rendered as solid.
        if mat.is_transparent() && rng.random::<f32>() > mat.opacity {
            origin = hit.point + dir * 1e-3;
            continue;
        }
        let albedo = sample_material_albedo(hit.material, mat, hit.uv, mat_textures);
        match mat.kind {
            MaterialKind::Diffuse => {
                // Direct sun: shadow ray toward the sun. This is what
                // makes outdoor models read as solid instead of grey mush.
                if let Some(sun) = sun {
                    let cos = hit.normal.dot(sun.direction).max(0.0);
                    if cos > 0.0 {
                        let shadow_origin = hit.point + hit.normal * 1e-4;
                        let trans =
                            shadow_transmittance(scene, bvh, shadow_origin, sun.direction);
                        if trans > 0.0 {
                            color += throughput
                                * albedo
                                * sun.color
                                * (sun.intensity * cos * trans);
                        }
                    }
                }
                let mut scatter = hit.normal + random_unit_vector(rng);
                if scatter.length_squared() < 1e-8 {
                    scatter = hit.normal;
                }
                throughput *= albedo;
                origin = hit.point + hit.normal * 1e-4;
                dir = scatter.normalize();
            }
            MaterialKind::Metal => {
                let reflected = reflect(dir, hit.normal);
                let scattered = reflected + mat.roughness * random_in_unit_sphere(rng);
                if scattered.dot(hit.normal) <= 0.0 {
                    break;
                }
                throughput *= albedo;
                origin = hit.point + hit.normal * 1e-4;
                dir = scattered.normalize();
            }
            MaterialKind::Glass => {
                let front = dir.dot(hit.normal) < 0.0;
                let n = if front { hit.normal } else { -hit.normal };
                let eta = if front { 1.0 / mat.ior } else { mat.ior };
                let cos_theta = (-dir).dot(n).min(1.0);
                let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                let cannot_refract = eta * sin_theta > 1.0;
                let next = if cannot_refract || schlick(cos_theta, mat.ior) > rng.random::<f32>() {
                    reflect(dir, n)
                } else {
                    refract(dir, n, eta)
                };
                origin = hit.point - n * 1e-4;
                dir = next.normalize();
            }
        }
        depth += 1;
        // Russian roulette after a few bounces.
        if depth >= 3 {
            let p = throughput.max_element().clamp(0.05, 0.95);
            if rng.random::<f32>() > p {
                break;
            }
            throughput /= p;
        }
    }
    color
}

/// ACES fitted tone mapping, then gamma 2.2, to 8-bit sRGB.
fn tonemap(c: Vec3) -> Rgb<u8> {
    let aces = |x: f32| {
        let x = x.max(0.0);
        (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    };
    let g = |x: f32| (aces(x).powf(1.0 / 2.2) * 255.0).clamp(0.0, 255.0) as u8;
    Rgb([g(c.x), g(c.y), g(c.z)])
}

pub fn render(scene: &Scene, camera: &Camera, opts: &RenderOptions) -> RgbImage {
    let bvh = Bvh::build(scene);
    // Textures are decoded once here, not per hit.
    let decoded = decode_textures(scene);
    let mat_textures = build_material_textures(scene, &decoded);
    let (w, h) = (opts.width, opts.height);
    let rows: Vec<Vec<Rgb<u8>>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize);
            for x in 0..w {
                let mut acc = Vec3::ZERO;
                for s in 0..opts.spp {
                    let seed = ((y as u64 * w as u64 + x as u64) as u64)
                        .wrapping_mul(0x9E3779B97F4A7C15)
                        // wrapping_mul: s × this constant overflows u64
                        // (a debug build panics on plain `*`).
                        .wrapping_add((s as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                    let mut rng = SmallRng::seed_from_u64(seed);
                    let u = (x as f32 + rng.random::<f32>()) / w as f32;
                    let v = 1.0 - (y as f32 + rng.random::<f32>()) / h as f32;
                    let (origin, dir) = camera.ray(u, v);
                    acc += radiance(
                        scene,
                        &bvh,
                        &mat_textures,
                        origin,
                        dir,
                        &mut rng,
                        opts.max_depth,
                        opts.sun.as_ref(),
                    );
                }
                row.push(tonemap(acc / opts.spp as f32));
            }
            row
        })
        .collect();

    let mut img = RgbImage::new(w, h);
    for (y, row) in rows.iter().enumerate() {
        for (x, px) in row.iter().enumerate() {
            img.put_pixel(x as u32, y as u32, *px);
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use arunika_core::Material;

    fn solid_tex(r: u8, g: u8, b: u8) -> RgbImage {
        let mut img = RgbImage::new(4, 4);
        for p in img.pixels_mut() {
            *p = Rgb([r, g, b]);
        }
        img
    }

    #[test]
    fn sample_albedo_solid_tint_and_fallback() {
        // Solid red image: any UV -> red; tint multiplies it.
        let decoded = vec![Some(solid_tex(255, 0, 0))];
        let mut m = Material::diffuse(Vec3::ONE);
        m.texture = Some(0);
        let c = sample_albedo(&m, [0.3, 0.7], &decoded);
        assert!((c.x - 1.0).abs() < 1e-6 && c.y.abs() < 1e-6, "red texel, got {c:?}");
        m.texture_tint = Some(Vec3::new(0.5, 1.0, 1.0));
        let c = sample_albedo(&m, [0.3, 0.7], &decoded);
        assert!((c.x - 0.5).abs() < 1e-6, "tint 0.5: red becomes 0.5, got {c:?}");
        // No texture -> flat albedo; failed decode -> flat albedo.
        let plain = Material::diffuse(Vec3::new(0.2, 0.3, 0.4));
        assert_eq!(sample_albedo(&plain, [0.5, 0.5], &decoded), plain.albedo);
        let broken: Vec<Option<RgbImage>> = vec![None];
        assert_eq!(sample_albedo(&m, [0.5, 0.5], &broken), m.albedo);
    }

    #[test]
    fn sample_albedo_v_axis_is_flipped() {
        // 1×2 image: top row (y=0) green, bottom row (y=1) blue.
        // Center of the top texel v=0.75 must be green, center of the bottom texel
        // v=0.25 must be blue (v=1.0 exactly is the tile seam: a mix of
        // both rows, not pure green).
        let mut img = RgbImage::new(1, 2);
        img.put_pixel(0, 0, Rgb([0, 255, 0]));
        img.put_pixel(0, 1, Rgb([0, 0, 255]));
        let decoded = vec![Some(img)];
        let mut m = Material::diffuse(Vec3::ONE);
        m.texture = Some(0);
        let top = sample_albedo(&m, [0.5, 0.75], &decoded);
        assert!(top.y > 0.9 && top.z < 0.1, "v=0.75 -> green, got {top:?}");
        let bottom = sample_albedo(&m, [0.5, 0.25], &decoded);
        assert!(bottom.z > 0.9 && bottom.y < 0.1, "v=0.25 -> blue, got {bottom:?}");
    }

    #[test]
    fn sample_albedo_sketchup_shift_brightens_and_shifts_hue() {
        let green = vec![Some(solid_tex(26, 204, 26))];
        let mut m = Material::diffuse(Vec3::ONE);
        m.texture = Some(0);
        m.texture_tint = Some(Vec3::new(0.8, 0.1, 0.1));
        m.colorize_mode = ColorizeMode::Shift;
        let c = sample_albedo(&m, [0.5, 0.5], &green);
        assert!(c.x > 0.75 && c.y < 0.15 && c.z < 0.15, "shifted green -> red, got {c:?}");

        let grey = vec![Some(solid_tex(102, 102, 102))];
        m.texture_tint = Some(Vec3::ONE);
        let cw = sample_albedo(&m, [0.5, 0.5], &grey);
        assert!(cw.x > 0.98 && cw.y > 0.98 && cw.z > 0.98, "shifted grey -> white, got {cw:?}");
    }

    #[test]
    fn sample_albedo_sketchup_tint_replaces_hue() {
        let mut img = RgbImage::new(2, 1);
        img.put_pixel(0, 0, Rgb([204, 51, 51]));
        img.put_pixel(1, 0, Rgb([51, 179, 51]));
        let decoded = vec![Some(img)];
        let mut m = Material::diffuse(Vec3::ONE);
        m.texture = Some(0);
        let target = Vec3::new(0.2, 0.3, 0.9);
        m.texture_tint = Some(target);
        m.colorize_mode = ColorizeMode::Tint;
        let left = sample_albedo(&m, [0.25, 0.5], &decoded);
        let right = sample_albedo(&m, [0.75, 0.5], &decoded);
        let (hl, _, _) = arunika_core::rgb_to_hls(left.x, left.y, left.z);
        let (hr, _, _) = arunika_core::rgb_to_hls(right.x, right.y, right.z);
        let (ht, _, _) = arunika_core::rgb_to_hls(target.x, target.y, target.z);
        assert!((hl - ht).abs() < 2.0, "left hue {hl} != {ht}");
        assert!((hr - ht).abs() < 2.0, "right hue {hr} != {ht}");
    }

    fn pane_scene(opacity: f32) -> Scene {
        // One flat panel at y=1 (two triangles), Diffuse material
        // with the requested opacity; below it an opaque floor at y=0.
        let mut scene = Scene::default();
        let mut glass = Material::diffuse(Vec3::ONE);
        glass.opacity = opacity;
        let g = scene.add_material(glass);
        let floor = scene.add_material(Material::diffuse(Vec3::new(0.5, 0.5, 0.5)));
        let quad = |scene: &mut Scene, y: f32, mat: usize| {
            let a = Vec3::new(-1.0, y, -1.0);
            let b = Vec3::new(1.0, y, -1.0);
            let c = Vec3::new(1.0, y, 1.0);
            let d = Vec3::new(-1.0, y, 1.0);
            scene.triangles.push(Triangle::new(a, b, c, mat));
            scene.triangles.push(Triangle::new(a, c, d, mat));
        };
        quad(&mut scene, 1.0, g);
        quad(&mut scene, 0.0, floor);
        scene
    }

    #[test]
    fn shadow_transmittance_glass_halves_and_opaque_blocks() {
        // Ray from below the panel upward (+Y, toward the sun).
        let scene = pane_scene(0.5);
        let bvh = Bvh::build(&scene);
        let t = shadow_transmittance(&scene, &bvh, Vec3::new(0.0, 0.5, 0.0), Vec3::Y);
        assert!((t - 0.5).abs() < 1e-6, "glass opacity 0.5 -> transmittance 0.5, got {t}");
        let scene = pane_scene(1.0);
        let bvh = Bvh::build(&scene);
        let t = shadow_transmittance(&scene, &bvh, Vec3::new(0.0, 0.5, 0.0), Vec3::Y);
        assert_eq!(t, 0.0, "opaque panel -> 0");
        // With no blocker at all -> 1.
        let empty = Scene::default();
        let bvh = Bvh::build(&empty);
        let t = shadow_transmittance(&empty, &bvh, Vec3::ZERO, Vec3::Y);
        assert_eq!(t, 1.0, "empty sky -> 1");
    }

    #[test]
    fn render_cornell_small_is_lit() {
        // Integrator regression guard (while-loop + alpha-test): the small Cornell
        // must produce a correctly sized image that is not
        // entirely black.
        let scene = arunika_core::cornell_box();
        let camera = Camera::new(
            Vec3::new(0.0, 1.0, 3.2),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::Y,
            40.0,
            1.0,
        );
        let img = render(
            &scene,
            &camera,
            &RenderOptions { width: 16, height: 16, spp: 4, max_depth: 8, sun: Some(Sun::default()) },
        );
        assert_eq!(img.dimensions(), (16, 16));
        let lit = img.pixels().filter(|p| p.0.iter().any(|&c| c > 10)).count();
        assert!(lit > 0, "small Cornell must have bright pixels");
    }
}
