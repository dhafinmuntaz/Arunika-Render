//! Path 4: Render Elements - Material ID Pass & Normalized Z-Depth Pass.
//!
//! Using a lightweight CPU BVH (0 MB VRAM, multi-threaded via `std::thread::scope`)
//! synchronized 1:1 with the active camera & Safe Frame so that the resulting
//! `<name>_matid.png` and `<name>_depth.png` align exactly pixel-for-pixel
//! with the Realtime (Tiled), Studio (Path Trace), and Batch Render outputs.

use crate::arunika_ui::{notify, DisplayMode, ModelMaterials, UiState};
use crate::{Ground, MainCamera, ShiftedPerspectiveProjection};
use bevy::prelude::*;
use bevy::render::mesh::{Indices, VertexAttributeValues};
use image::{Rgb, RgbImage};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{mpsc, Mutex};

/// A Render Elements export request waiting in the queue until the main render finishes.
#[derive(Clone, Debug)]
pub(crate) struct RenderElementsRequest {
    pub out_path: PathBuf,
    pub size: [u32; 2],
    pub safe_frame_norm: Option<[f32; 4]>,
}

#[derive(Resource, Default)]
pub(crate) struct RenderElementsState {
    queue: VecDeque<RenderElementsRequest>,
    worker_rx: Option<Mutex<mpsc::Receiver<Result<Vec<String>, String>>>>,
}

impl RenderElementsState {
    pub(crate) fn enqueue(
        &mut self,
        out_path: PathBuf,
        size: [u32; 2],
        safe_frame_norm: Option<[f32; 4]>,
    ) {
        self.queue.push_back(RenderElementsRequest {
            out_path,
            size,
            safe_frame_norm,
        });
    }
}

#[derive(Clone, Copy)]
struct Tri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    centroid: Vec3,
    bmin: Vec3,
    bmax: Vec3,
    mat_id: u32,
}

#[derive(Clone, Copy)]
struct BvhNode {
    bmin: Vec3,
    bmax: Vec3,
    left_or_first: u32,
    count: u32,
}

struct SimpleBvh {
    tris: Vec<Tri>,
    nodes: Vec<BvhNode>,
}

impl SimpleBvh {
    fn build(tris: Vec<Tri>) -> Self {
        if tris.is_empty() {
            return Self {
                tris,
                nodes: Vec::new(),
            };
        }
        let n = tris.len() as u32;
        let mut nodes = Vec::with_capacity((tris.len() * 2).max(4));
        nodes.push(BvhNode {
            bmin: Vec3::splat(f32::INFINITY),
            bmax: Vec3::splat(f32::NEG_INFINITY),
            left_or_first: 0,
            count: n,
        });
        let mut bvh = Self { tris, nodes };
        bvh.update_bounds(0);
        bvh.subdivide(0, 0);
        bvh
    }

    fn update_bounds(&mut self, idx: usize) {
        let node = self.nodes[idx];
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let start = node.left_or_first as usize;
        let end = start + node.count as usize;
        for t in &self.tris[start..end] {
            bmin = bmin.min(t.bmin);
            bmax = bmax.max(t.bmax);
        }
        self.nodes[idx].bmin = bmin;
        self.nodes[idx].bmax = bmax;
    }

    fn subdivide(&mut self, idx: usize, depth: u32) {
        let node = self.nodes[idx];
        if node.count <= 4 || depth >= 28 {
            return;
        }
        let start = node.left_or_first as usize;
        let end = start + node.count as usize;
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for t in &self.tris[start..end] {
            cmin = cmin.min(t.centroid);
            cmax = cmax.max(t.centroid);
        }
        let cext = cmax - cmin;
        let axis = if cext.y > cext.x && cext.y > cext.z {
            1
        } else if cext.z > cext.x {
            2
        } else {
            0
        };
        let mut left_count = if cext[axis] > 1e-6 {
            let split_pos = cmin[axis] + cext[axis] * 0.5;
            let mut i = start;
            let mut j = end;
            while i < j {
                if self.tris[i].centroid[axis] < split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    self.tris.swap(i, j);
                }
            }
            (i - start) as u32
        } else {
            0
        };
        if left_count == 0 || left_count == node.count {
            let mid = (node.count / 2) as usize;
            self.tris[start..end].select_nth_unstable_by(mid, |a, b| {
                a.centroid[axis].total_cmp(&b.centroid[axis])
            });
            left_count = mid as u32;
        }
        if left_count == 0 || left_count == node.count {
            return;
        }
        let split_idx = start + left_count as usize;
        let left_idx = self.nodes.len() as u32;
        self.nodes.push(BvhNode {
            bmin: Vec3::ZERO,
            bmax: Vec3::ZERO,
            left_or_first: start as u32,
            count: left_count,
        });
        self.nodes.push(BvhNode {
            bmin: Vec3::ZERO,
            bmax: Vec3::ZERO,
            left_or_first: split_idx as u32,
            count: node.count - left_count,
        });
        self.nodes[idx].left_or_first = left_idx;
        self.nodes[idx].count = 0;
        self.update_bounds(left_idx as usize);
        self.update_bounds((left_idx + 1) as usize);
        self.subdivide(left_idx as usize, depth + 1);
        self.subdivide((left_idx + 1) as usize, depth + 1);
    }

    #[inline]
    fn intersect(&self, origin: Vec3, dir: Vec3) -> Option<(f32, u32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-8 { 1.0 / dir.x } else { 1e12 },
            if dir.y.abs() > 1e-8 { 1.0 / dir.y } else { 1e12 },
            if dir.z.abs() > 1e-8 { 1.0 / dir.z } else { 1e12 },
        );
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;
        let mut best_t = f32::INFINITY;
        let mut best_mat = u32::MAX;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !ray_aabb(origin, inv_dir, node.bmin, node.bmax, best_t) {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_first as usize;
                let end = start + node.count as usize;
                for tri in &self.tris[start..end] {
                    if let Some(t) = ray_tri(origin, dir, tri) {
                        if t < best_t {
                            best_t = t;
                            best_mat = tri.mat_id;
                        }
                    }
                }
            } else {
                let l = node.left_or_first;
                let r = l + 1;
                if sp + 2 <= stack.len() {
                    stack[sp] = r;
                    stack[sp + 1] = l;
                    sp += 2;
                }
            }
        }
        if best_t.is_finite() {
            Some((best_t, best_mat))
        } else {
            None
        }
    }
}

#[inline]
fn ray_aabb(origin: Vec3, inv_dir: Vec3, bmin: Vec3, bmax: Vec3, max_t: f32) -> bool {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tmin = t0.min(t1).max_element().max(1e-4);
    let tmax = t0.max(t1).min_element().min(max_t);
    tmax >= tmin
}

#[inline]
fn ray_tri(origin: Vec3, dir: Vec3, tri: &Tri) -> Option<f32> {
    let h = dir.cross(tri.e2);
    let a = tri.e1.dot(h);
    if a.abs() < 1e-8 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - tri.v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(tri.e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * tri.e2.dot(q);
    if t > 1e-4 { Some(t) } else { None }
}

/// Unique flat color per Material ID using the golden angle (golden angle HSV)
/// so that adjacent materials always contrast sharply for selection in Photoshop.
pub(crate) fn mat_id_color(mat_id: u32) -> [u8; 3] {
    if mat_id == u32::MAX {
        return [0, 0, 0];
    }
    if mat_id == u32::MAX - 1 {
        return [110, 118, 126];
    }
    let h = ((mat_id as f32 * 0.618_033_988_7) % 1.0) * 360.0;
    let s = if mat_id % 3 == 0 {
        0.85
    } else if mat_id % 3 == 1 {
        0.68
    } else {
        0.95
    };
    let v = if mat_id % 2 == 0 { 0.94 } else { 0.76 };
    hsv_to_rgb(h, s, v)
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [u8; 3] {
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match (h as i32 / 60) % 6 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [
        ((r + m).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((g + m).clamp(0.0, 1.0) * 255.0).round() as u8,
        ((b + m).clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

#[derive(Clone, Copy)]
struct CamSnap {
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    tan_half_vfov: f32,
    win_aspect: f32,
    ortho_height: Option<f32>,
    vertical_shift: f32,
    crop_norm: Option<[f32; 4]>,
}

impl CamSnap {
    #[inline]
    fn ray(&self, u: f32, v: f32) -> (Vec3, Vec3) {
        let (wu, wv) = if let Some([u0, v0, u1, v1]) = self.crop_norm {
            (u0 + u * (u1 - u0), v0 + v * (v1 - v0))
        } else {
            (u, v)
        };
        let ndc_x = wu * 2.0 - 1.0;
        let ndc_y = 1.0 - wv * 2.0;
        let shifted_y = ndc_y + 2.0 * self.vertical_shift;
        if let Some(oh) = self.ortho_height {
            let hh = oh * 0.5;
            let hw = hh * self.win_aspect;
            let orig = self.origin + (ndc_x * hw) * self.right + (shifted_y * hh) * self.up;
            (orig, self.forward)
        } else {
            let sx = ndc_x * self.tan_half_vfov * self.win_aspect;
            let sy = shifted_y * self.tan_half_vfov;
            (
                self.origin,
                (self.forward + self.right * sx + self.up * sy).normalize(),
            )
        }
    }
}

fn push_mesh_tris(tris: &mut Vec<Tri>, mesh: &Mesh, mat: Mat4, mat_id: u32) {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    let mut add_tri = |i0: usize, i1: usize, i2: usize| {
        if i0 >= pos.len() || i1 >= pos.len() || i2 >= pos.len() {
            return;
        }
        let v0 = mat.transform_point3(Vec3::from(pos[i0]));
        let v1 = mat.transform_point3(Vec3::from(pos[i1]));
        let v2 = mat.transform_point3(Vec3::from(pos[i2]));
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        if e1.cross(e2).length_squared() < 1e-12 {
            return;
        }
        let bmin = v0.min(v1).min(v2);
        let bmax = v0.max(v1).max(v2);
        let centroid = (v0 + v1 + v2) * (1.0 / 3.0);
        tris.push(Tri {
            v0,
            e1,
            e2,
            centroid,
            bmin,
            bmax,
            mat_id,
        });
    };
    match mesh.indices() {
        Some(Indices::U32(idx)) => {
            for c in idx.chunks_exact(3) {
                add_tri(c[0] as usize, c[1] as usize, c[2] as usize);
            }
        }
        Some(Indices::U16(idx)) => {
            for c in idx.chunks_exact(3) {
                add_tri(c[0] as usize, c[1] as usize, c[2] as usize);
            }
        }
        None => {
            for i in (0..pos.len() / 3).map(|k| k * 3) {
                add_tri(i, i + 1, i + 2);
            }
        }
    }
}

/// `Update` system: processes the Material ID & Z-Depth Pass export queue on a background thread.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_render_elements(
    mut state: ResMut<RenderElementsState>,
    mut ui_state: ResMut<UiState>,
    model_mats: Res<ModelMaterials>,
    meshes: Res<Assets<Mesh>>,
    mesh_q: Query<(&Mesh3d, &GlobalTransform, Option<&Visibility>)>,
    ground_q: Query<(&Mesh3d, &GlobalTransform, Option<&Visibility>), With<Ground>>,
    cam_q: Query<(&GlobalTransform, &Projection), (With<Camera3d>, With<MainCamera>)>,
) {
    if state.worker_rx.is_some() {
        let done = state.worker_rx.as_ref().and_then(|mtx| {
            mtx.lock().ok().and_then(|rx| match rx.try_recv() {
                Ok(res) => Some(res),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("render elements worker disconnected".to_string()))
                }
            })
        });
        if let Some(res) = done {
            state.worker_rx = None;
            match res {
                Ok(files) if !files.is_empty() => {
                    notify(
                        &mut ui_state,
                        format!("Render passes saved: {}", files.join(", ")),
                    );
                }
                Ok(_) => {}
                Err(e) => {
                    notify(&mut ui_state, format!("Render passes failed: {e}"));
                }
            }
        }
        return;
    }

    let Some(req) = state.queue.pop_front() else {
        return;
    };
    let want_matid = ui_state.export_mat_id;
    let want_depth = ui_state.export_depth;
    if !want_matid && !want_depth {
        return;
    }

    let Ok((cam_gt, cam_proj)) = cam_q.single() else {
        return;
    };
    let (vfov, win_aspect, ortho_height, vertical_shift) = match cam_proj {
        Projection::Perspective(p) => (p.fov, p.aspect_ratio.max(0.01), None, 0.0),
        Projection::Custom(c) => {
            if let Some(sp) = c.get::<ShiftedPerspectiveProjection>() {
                (
                    sp.base.fov,
                    sp.base.aspect_ratio.max(0.01),
                    None,
                    sp.vertical_shift.clamp(-0.5, 0.5),
                )
            } else {
                (
                    45.0f32.to_radians(),
                    (req.size[0] as f32 / req.size[1].max(1) as f32).max(0.01),
                    None,
                    0.0,
                )
            }
        }
        Projection::Orthographic(o) => {
            let h = o.area.height().abs().max(0.5);
            let w = o.area.width().abs().max(0.01);
            (
                45.0f32.to_radians(),
                (w / h).max(0.01),
                Some(h),
                if ui_state.display_mode == DisplayMode::TwoPoint {
                    ui_state.vertical_shift.clamp(-0.5, 0.5)
                } else {
                    0.0
                },
            )
        }
    };
    let (_, rot, origin) = cam_gt.to_scale_rotation_translation();
    let out_aspect = (req.size[0] as f32 / req.size[1].max(1) as f32).max(0.01);
    let cam = CamSnap {
        origin,
        right: rot * Vec3::X,
        up: rot * Vec3::Y,
        forward: rot * Vec3::NEG_Z,
        tan_half_vfov: (vfov * 0.5).tan(),
        win_aspect: if req.safe_frame_norm.is_some() {
            win_aspect
        } else {
            out_aspect
        },
        ortho_height,
        vertical_shift,
        crop_norm: req.safe_frame_norm,
    };

    let mut entity_mat: HashMap<Entity, u32> = HashMap::new();
    for (mat_idx, entry) in model_mats.0.iter().enumerate() {
        for part in &entry.parts {
            entity_mat.insert(part.entity, mat_idx as u32);
        }
    }

    let mut tris = Vec::with_capacity(16384);
    for (entity, mat_id) in entity_mat {
        if let Ok((m3d, gt, vis)) = mesh_q.get(entity) {
            if vis.map_or(false, |v| *v == Visibility::Hidden) {
                continue;
            }
            if let Some(mesh) = meshes.get(&m3d.0) {
                push_mesh_tris(&mut tris, mesh, gt.to_matrix(), mat_id);
            }
        }
    }
    for (m3d, gt, vis) in &ground_q {
        if vis.map_or(false, |v| *v == Visibility::Hidden) {
            continue;
        }
        if let Some(mesh) = meshes.get(&m3d.0) {
            push_mesh_tris(&mut tris, mesh, gt.to_matrix(), u32::MAX - 1);
        }
    }

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let res = render_elements_worker(tris, cam, req, want_matid, want_depth);
        let _ = tx.send(res);
    });
    state.worker_rx = Some(Mutex::new(rx));
}

fn render_elements_worker(
    tris: Vec<Tri>,
    cam: CamSnap,
    req: RenderElementsRequest,
    want_matid: bool,
    want_depth: bool,
) -> Result<Vec<String>, String> {
    let w = req.size[0].max(1);
    let h = req.size[1].max(1);
    let bvh = SimpleBvh::build(tris);

    let total_px = (w as usize) * (h as usize);
    let mut hit_mat = vec![u32::MAX; total_px];
    let mut hit_depth = vec![f32::INFINITY; total_px];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(h as usize)
        .max(1);
    let rows_per = ((h as usize) + n_threads - 1) / n_threads;

    std::thread::scope(|scope| {
        let mat_chunks = hit_mat.chunks_mut(rows_per * w as usize);
        let dep_chunks = hit_depth.chunks_mut(rows_per * w as usize);
        for (ti, (m_chunk, d_chunk)) in mat_chunks.zip(dep_chunks).enumerate() {
            let bvh_ref = &bvh;
            let y0 = ti * rows_per;
            scope.spawn(move || {
                let rows = m_chunk.len() / w as usize;
                for ly in 0..rows {
                    let y = y0 + ly;
                    let v = (y as f32 + 0.5) / h as f32;
                    let row_off = ly * w as usize;
                    for x in 0..w as usize {
                        let u = (x as f32 + 0.5) / w as f32;
                        let (ro, dir) = cam.ray(u, v);
                        if let Some((t, mid)) = bvh_ref.intersect(ro, dir) {
                            m_chunk[row_off + x] = mid;
                            d_chunk[row_off + x] = (t * dir.dot(cam.forward)).max(0.0);
                        }
                    }
                }
            });
        }
    });

    let stem = req
        .out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("render");
    let mut saved_names = Vec::new();

    if want_matid {
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            let row = (y as usize) * (w as usize);
            for x in 0..w {
                let col = mat_id_color(hit_mat[row + x as usize]);
                img.put_pixel(x, y, Rgb(col));
            }
        }
        let p = req.out_path.with_file_name(format!("{stem}_matid.png"));
        img.save(&p)
            .map_err(|e| format!("failed to save {}: {e}", p.display()))?;
        saved_names.push(format!("{stem}_matid.png"));
    }

    if want_depth {
        let mut finite: Vec<f32> = hit_depth
            .iter()
            .step_by(4)
            .copied()
            .filter(|d| d.is_finite() && *d > 0.0)
            .collect();
        finite.sort_by(|a, b| a.total_cmp(b));
        let (d_near, d_far) = if finite.len() >= 4 {
            let n_idx = (finite.len() / 100).min(finite.len() - 1);
            let f_idx = ((finite.len() * 99) / 100).min(finite.len() - 1);
            let lo = finite[n_idx];
            let hi = finite[f_idx].max(lo + 0.5);
            (lo, hi)
        } else {
            (0.5, 50.0)
        };
        let inv_span = 1.0 / (d_far - d_near).max(1e-3);

        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            let row = (y as usize) * (w as usize);
            for x in 0..w {
                let d = hit_depth[row + x as usize];
                let g = if d.is_finite() {
                    let norm = ((d - d_near) * inv_span).clamp(0.0, 1.0);
                    ((1.0 - norm) * 255.0).round() as u8
                } else {
                    0u8
                };
                img.put_pixel(x, y, Rgb([g, g, g]));
            }
        }
        let p = req.out_path.with_file_name(format!("{stem}_depth.png"));
        img.save(&p)
            .map_err(|e| format!("failed to save {}: {e}", p.display()))?;
        saved_names.push(format!("{stem}_depth.png"));
    }

    Ok(saved_names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat_id_colors_are_distinct_and_sky_is_black() {
        assert_eq!(mat_id_color(u32::MAX), [0, 0, 0]);
        let c0 = mat_id_color(0);
        let c1 = mat_id_color(1);
        let c2 = mat_id_color(2);
        assert_ne!(c0, c1);
        assert_ne!(c1, c2);
        assert_ne!(c0, c2);
    }

    #[test]
    fn bvh_hits_quad_and_writes_matid_and_depth_pngs() {
        let tri1 = Tri {
            v0: Vec3::new(-2.0, -2.0, 0.0),
            e1: Vec3::new(4.0, 0.0, 0.0),
            e2: Vec3::new(0.0, 4.0, 0.0),
            centroid: Vec3::new(-0.6, -0.6, 0.0),
            bmin: Vec3::new(-2.0, -2.0, 0.0),
            bmax: Vec3::new(2.0, 2.0, 0.0),
            mat_id: 3,
        };
        let cam = CamSnap {
            origin: Vec3::new(0.0, 0.0, 5.0),
            right: Vec3::X,
            up: Vec3::Y,
            forward: Vec3::NEG_Z,
            tan_half_vfov: 0.5,
            win_aspect: 1.0,
            ortho_height: None,
            vertical_shift: 0.0,
            crop_norm: None,
        };
        let dir = std::env::temp_dir().join("arunika-test-render-elements");
        let _ = std::fs::create_dir_all(&dir);
        let out = dir.join("shot.png");
        let req = RenderElementsRequest {
            out_path: out.clone(),
            size: [32, 32],
            safe_frame_norm: None,
        };
        let files = render_elements_worker(vec![tri1], cam, req, true, true).expect("passes ok");
        assert_eq!(files.len(), 2);
        let matid_p = dir.join("shot_matid.png");
        let depth_p = dir.join("shot_depth.png");
        assert!(matid_p.exists() && depth_p.exists());
        let _ = std::fs::remove_file(&matid_p);
        let _ = std::fs::remove_file(&depth_p);
    }

    #[test]
    fn shifted_and_orthographic_cam_snap_rays_match_contract() {
        let ortho = CamSnap {
            origin: Vec3::new(0.0, 0.0, 5.0),
            right: Vec3::X,
            up: Vec3::Y,
            forward: Vec3::NEG_Z,
            tan_half_vfov: 0.5,
            win_aspect: 2.0,
            ortho_height: Some(4.0),
            vertical_shift: 0.0,
            crop_norm: None,
        };
        let (o0, d0) = ortho.ray(0.0, 0.5);
        let (o1, d1) = ortho.ray(1.0, 0.5);
        assert!((d0 - Vec3::NEG_Z).length() < 1e-5 && (d1 - Vec3::NEG_Z).length() < 1e-5);
        assert!((o1.x - o0.x - 8.0).abs() < 1e-4, "ortho width = height*aspect = 8");

        let shifted = CamSnap {
            origin: Vec3::ZERO,
            right: Vec3::X,
            up: Vec3::Y,
            forward: Vec3::NEG_Z,
            tan_half_vfov: 0.5,
            win_aspect: 1.0,
            ortho_height: None,
            vertical_shift: 0.25,
            crop_norm: None,
        };
        let (_, dir_center) = shifted.ray(0.5, 0.5);
        assert!(dir_center.y > 0.2, "positive vertical_shift aims center pixel upward: {dir_center:?}");
    }

    #[test]
    fn bvh_subdivides_deeply_with_giant_ground_quad() {
        let mut tris = Vec::new();
        let make_tri = |a: Vec3, b: Vec3, c: Vec3, mat_id: u32| Tri {
            v0: a,
            e1: b - a,
            e2: c - a,
            centroid: (a + b + c) * (1.0 / 3.0),
            bmin: a.min(b).min(c),
            bmax: a.max(b).max(c),
            mat_id,
        };
        // Two giant 2000m x 2000m ground triangles whose shared AABB midpoint trapped old splitters at depth 1.
        tris.push(make_tri(
            Vec3::new(-1000.0, 0.0, -1000.0),
            Vec3::new(1000.0, 0.0, -1000.0),
            Vec3::new(1000.0, 0.0, 1000.0),
            u32::MAX - 1,
        ));
        tris.push(make_tri(
            Vec3::new(-1000.0, 0.0, -1000.0),
            Vec3::new(1000.0, 0.0, 1000.0),
            Vec3::new(-1000.0, 0.0, 1000.0),
            u32::MAX - 1,
        ));
        // 500 small building triangles clustered within [-5, +5]m.
        for i in 0..500u32 {
            let fx = ((i % 25) as f32) * 0.4 - 4.8;
            let fy = ((i / 25) as f32) * 0.4 + 0.1;
            let p0 = Vec3::new(fx, fy, 0.0);
            let p1 = Vec3::new(fx + 0.25, fy, 0.0);
            let p2 = Vec3::new(fx, fy + 0.25, 0.2);
            tris.push(make_tri(p0, p1, p2, i % 5));
        }
        let bvh = SimpleBvh::build(tris);
        assert!(bvh.nodes.len() > 100, "BVH must subdivide deeply: nodes={}", bvh.nodes.len());
        let max_leaf = bvh.nodes.iter().map(|n| n.count).max().unwrap_or(0);
        assert!(max_leaf <= 8, "max leaf size must stay compact, got {max_leaf}");
    }
}
