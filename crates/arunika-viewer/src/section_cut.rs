//! True 3D Architectural Section Cut / Clipping Plane.
//!
//! Computes a world-space plane `[nx, ny, nz, d]` (`n·p + d > 0` clipped away)
//! shared 1:1 between the Bevy Viewport (`clip_mesh_against_plane`) and the
//! Studio Path Tracer (`PtEnvironment.section_plane`).

use crate::arunika_ui::{ModelInfo, UiState};
use crate::ModelMesh;
use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use std::collections::HashMap;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const SECTION_DRAG_DEBOUNCE_MS: u64 = 55;

/// Build world-space section plane `[nx, ny, nz, d]` where `dot(n, p) + d > 0` is clipped away.
pub fn section_plane_vec4(
    axis: u8,
    norm_offset: f32,
    flip: bool,
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> [f32; 4] {
    let t = norm_offset.clamp(0.0, 1.0);
    let idx = (axis.min(2)) as usize;
    let span = (bmax[idx] - bmin[idx]).max(0.2);
    let cut_coord = bmin[idx] + span * t;
    let mut n = match idx {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    };
    if flip {
        n = -n;
    }
    let pt = match idx {
        0 => Vec3::new(cut_coord, 0.0, 0.0),
        1 => Vec3::new(0.0, cut_coord, 0.0),
        _ => Vec3::new(0.0, 0.0, cut_coord),
    };
    let d = -n.dot(pt);
    [n.x, n.y, n.z, d]
}

#[derive(Clone, Copy)]
struct ClipVert {
    pos: Vec3,
    nrm: Vec3,
    uv: Vec2,
    sd: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AabbClipClass {
    KeepOriginal,
    FullyClipped,
    Straddling,
}

#[inline]
fn lerp_vert(a: ClipVert, b: ClipVert) -> ClipVert {
    let denom = a.sd - b.sd;
    let t = if denom.abs() > 1e-8 {
        (a.sd / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let pos = a.pos.lerp(b.pos, t);
    let nrm = a.nrm.lerp(b.nrm, t).normalize_or_zero();
    let uv = a.uv.lerp(b.uv, t);
    ClipVert {
        pos,
        nrm: if nrm.length_squared() > 0.1 { nrm } else { a.nrm },
        uv,
        sd: 0.0,
    }
}

/// Fast analytical per-triangle tangents (OpenGL handedness) for unindexed TriangleList meshes,
/// avoiding multi-hundred-millisecond MikkTSpace overhead during section cuts.
fn compute_fast_tangents(pos: &[[f32; 3]], nrm: &[[f32; 3]], uv: &[[f32; 2]]) -> Vec<[f32; 4]> {
    let mut out = vec![[1.0f32, 0.0, 0.0, 1.0]; pos.len()];
    for (ti, tri) in pos.chunks_exact(3).enumerate() {
        let base = ti * 3;
        let p0 = Vec3::from_array(tri[0]);
        let p1 = Vec3::from_array(tri[1]);
        let p2 = Vec3::from_array(tri[2]);
        let uv0 = Vec2::from_array(uv[base]);
        let uv1 = Vec2::from_array(uv[base + 1]);
        let uv2 = Vec2::from_array(uv[base + 2]);

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let d1 = uv1 - uv0;
        let d2 = uv2 - uv0;
        let det = d1.x * d2.y - d2.x * d1.y;

        let (raw_t, raw_b, has_uv) = if det.abs() > 1e-8 {
            let inv = 1.0 / det;
            (
                (e1 * d2.y - e2 * d1.y) * inv,
                (e2 * d1.x - e1 * d2.x) * inv,
                true,
            )
        } else {
            (Vec3::ZERO, Vec3::ZERO, false)
        };

        for k in 0..3 {
            let n = Vec3::from_array(nrm[base + k]).normalize_or_zero();
            let n = if n.length_squared() > 0.1 { n } else { Vec3::Y };
            let t = if has_uv {
                let ortho = raw_t - n * n.dot(raw_t);
                if ortho.length_squared() > 1e-8 {
                    ortho.normalize()
                } else {
                    n.any_orthonormal_vector()
                }
            } else {
                n.any_orthonormal_vector()
            };
            let w = if has_uv && n.cross(t).dot(raw_b) < 0.0 {
                -1.0
            } else {
                1.0
            };
            out[base + k] = [t.x, t.y, t.z, w];
        }
    }
    out
}

/// Shared degenerate placeholder for fully-clipped meshes (valid 1 zero-area triangle so Bevy
/// emits zero `contains no vertices` warnings while rendering 0 fragments & casting 0 shadows).
fn degenerate_empty_mesh() -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0f32, 0.0, 0.0]; 3]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0f32, 1.0, 0.0]; 3]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0f32, 0.0]; 3]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0f32, 0.0, 0.0, 1.0]; 3]);
    mesh
}

fn classify_local_aabb(
    lmin: Vec3,
    lmax: Vec3,
    world_from_local: Mat4,
    plane: [f32; 4],
) -> (AabbClipClass, Vec4) {
    // dot([nx, ny, nz, d], M * [px, py, pz, 1]) == dot(M^T * [nx, ny, nz, d], [px, py, pz, 1])
    let local_p = world_from_local.transpose().mul_vec4(Vec4::from_array(plane));
    let ln = local_p.truncate();
    let ld = local_p.w;
    let p_max = Vec3::new(
        if ln.x >= 0.0 { lmax.x } else { lmin.x },
        if ln.y >= 0.0 { lmax.y } else { lmin.y },
        if ln.z >= 0.0 { lmax.z } else { lmin.z },
    )
    .dot(ln)
        + ld;
    let p_min = Vec3::new(
        if ln.x >= 0.0 { lmin.x } else { lmax.x },
        if ln.y >= 0.0 { lmin.y } else { lmax.y },
        if ln.z >= 0.0 { lmin.z } else { lmax.z },
    )
    .dot(ln)
        + ld;

    let class = if p_max <= 1e-5 {
        AabbClipClass::KeepOriginal
    } else if p_min > 0.0 {
        AabbClipClass::FullyClipped
    } else {
        AabbClipClass::Straddling
    };
    (class, local_p)
}

pub struct ClipSourceData {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    indices: Vec<u32>,
    local_min: Vec3,
    local_max: Vec3,
    sig: (usize, usize, u64),
}

impl ClipSourceData {
    fn fingerprint(mesh: &Mesh) -> Option<(usize, usize, u64)> {
        let VertexAttributeValues::Float32x3(pos) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?
        else {
            return None;
        };
        let i_len = match mesh.indices() {
            Some(Indices::U32(ix)) => ix.len(),
            Some(Indices::U16(ix)) => ix.len(),
            None => pos.len(),
        };
        let uv_sig = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(VertexAttributeValues::Float32x2(uv)) if !uv.is_empty() => {
                let a = uv[0];
                let b = uv[uv.len() / 2];
                let c = uv[uv.len() - 1];
                (a[0].to_bits() as u64)
                    ^ ((a[1].to_bits() as u64) << 16)
                    ^ ((b[0].to_bits() as u64) << 32)
                    ^ ((c[1].to_bits() as u64) << 8)
            }
            _ => 0,
        };
        Some((pos.len(), i_len, uv_sig))
    }

    fn from_mesh(mesh: &Mesh) -> Option<Self> {
        let sig = Self::fingerprint(mesh)?;
        let VertexAttributeValues::Float32x3(pos_raw) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)?
        else {
            return None;
        };
        if pos_raw.is_empty() {
            return None;
        }
        let mut lmin = Vec3::splat(f32::INFINITY);
        let mut lmax = Vec3::splat(f32::NEG_INFINITY);
        for &p in pos_raw {
            let v = Vec3::from_array(p);
            lmin = lmin.min(v);
            lmax = lmax.max(v);
        }
        let nrm = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(n)) if n.len() == pos_raw.len() => n.clone(),
            _ => vec![[0.0, 1.0, 0.0]; pos_raw.len()],
        };
        let uv = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(VertexAttributeValues::Float32x2(u)) if u.len() == pos_raw.len() => u.clone(),
            _ => vec![[0.0, 0.0]; pos_raw.len()],
        };
        let indices: Vec<u32> = match mesh.indices() {
            Some(Indices::U32(ix)) => ix.clone(),
            Some(Indices::U16(ix)) => ix.iter().map(|&i| i as u32).collect(),
            None => (0..pos_raw.len() as u32).collect(),
        };
        Some(Self {
            pos: pos_raw.clone(),
            nrm,
            uv,
            indices,
            local_min: lmin,
            local_max: lmax,
            sig,
        })
    }
}

enum ClipOutcome {
    KeepOriginal,
    FullyClipped,
    Clipped(Mesh),
}

fn clip_source_against_plane(
    src: &ClipSourceData,
    world_from_local: Mat4,
    plane: [f32; 4],
) -> ClipOutcome {
    let (class, local_p) = classify_local_aabb(src.local_min, src.local_max, world_from_local, plane);
    match class {
        AabbClipClass::KeepOriginal => return ClipOutcome::KeepOriginal,
        AabbClipClass::FullyClipped => return ClipOutcome::FullyClipped,
        AabbClipClass::Straddling => {}
    }

    let ln = local_p.truncate();
    let ld = local_p.w;
    let get_v = |vi: u32| -> ClipVert {
        let i = vi as usize;
        let lp = Vec3::from_array(src.pos[i]);
        let lnorm = Vec3::from_array(src.nrm[i]);
        let luv = Vec2::from_array(src.uv[i]);
        ClipVert {
            pos: lp,
            nrm: lnorm,
            uv: luv,
            sd: ln.dot(lp) + ld,
        }
    };

    let mut out_pos: Vec<[f32; 3]> = Vec::with_capacity(src.indices.len());
    let mut out_nrm: Vec<[f32; 3]> = Vec::with_capacity(src.indices.len());
    let mut out_uv: Vec<[f32; 2]> = Vec::with_capacity(src.indices.len());
    let mut all_kept = true;

    let mut push_tri = |a: ClipVert, b: ClipVert, c: ClipVert| {
        out_pos.push(a.pos.to_array());
        out_pos.push(b.pos.to_array());
        out_pos.push(c.pos.to_array());
        out_nrm.push(a.nrm.to_array());
        out_nrm.push(b.nrm.to_array());
        out_nrm.push(c.nrm.to_array());
        out_uv.push(a.uv.to_array());
        out_uv.push(b.uv.to_array());
        out_uv.push(c.uv.to_array());
    };

    for tri in src.indices.chunks_exact(3) {
        let va = get_v(tri[0]);
        let vb = get_v(tri[1]);
        let vc = get_v(tri[2]);
        let ia = va.sd <= 0.0;
        let ib = vb.sd <= 0.0;
        let ic = vc.sd <= 0.0;
        let inside_count = (ia as u8) + (ib as u8) + (ic as u8);
        match inside_count {
            0 => {
                all_kept = false;
            }
            3 => push_tri(va, vb, vc),
            1 => {
                all_kept = false;
                let (v0, v1, v2) = if ia {
                    (va, vb, vc)
                } else if ib {
                    (vb, vc, va)
                } else {
                    (vc, va, vb)
                };
                let p01 = lerp_vert(v0, v1);
                let p02 = lerp_vert(v0, v2);
                push_tri(v0, p01, p02);
            }
            2 => {
                all_kept = false;
                let (v0, v1, v2) = if !ic {
                    (va, vb, vc)
                } else if !ia {
                    (vb, vc, va)
                } else {
                    (vc, va, vb)
                };
                let p12 = lerp_vert(v1, v2);
                let p02 = lerp_vert(v0, v2);
                push_tri(v0, v1, p12);
                push_tri(v0, p12, p02);
            }
            _ => unreachable!(),
        }
    }

    if all_kept {
        return ClipOutcome::KeepOriginal;
    }
    if out_pos.is_empty() {
        return ClipOutcome::FullyClipped;
    }

    let out_tan = compute_fast_tangents(&out_pos, &out_nrm, &out_uv);
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, out_pos);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, out_nrm);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, out_uv);
    mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, out_tan);
    ClipOutcome::Clipped(mesh)
}

/// Sutherland–Hodgman 1-plane clip on a TriangleList mesh (`dot(plane.xyz, world_p) + plane.w > 0` clipped away).
#[allow(dead_code)]
pub fn clip_mesh_against_plane(src: &Mesh, world_from_local: Mat4, plane: [f32; 4]) -> Mesh {
    let Some(data) = ClipSourceData::from_mesh(src) else {
        return src.clone();
    };
    match clip_source_against_plane(&data, world_from_local, plane) {
        ClipOutcome::KeepOriginal => src.clone(),
        ClipOutcome::FullyClipped => degenerate_empty_mesh(),
        ClipOutcome::Clipped(m) => m,
    }
}

struct SectionCutJob {
    seq: u64,
    plane: [f32; 4],
    items: Vec<(Entity, Mat4, Arc<ClipSourceData>)>,
}

struct SectionCutResult {
    seq: u64,
    plane: [f32; 4],
    items: Vec<(Entity, ClipOutcome)>,
}

/// Latest-plane-wins background worker for non-blocking section-cut slider dragging.
#[derive(Resource)]
pub struct SectionCutWorker {
    slot: Arc<(Mutex<Option<SectionCutJob>>, Condvar)>,
    res_rx: Mutex<mpsc::Receiver<SectionCutResult>>,
    next_seq: u64,
    applied_seq: u64,
}

impl Default for SectionCutWorker {
    fn default() -> Self {
        let slot: Arc<(Mutex<Option<SectionCutJob>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        let (res_tx, res_rx) = mpsc::channel::<SectionCutResult>();
        let slot_w = Arc::clone(&slot);
        let _ = std::thread::Builder::new()
            .name("section-cut-worker".to_string())
            .spawn(move || loop {
                let job = {
                    let (mtx, cvar) = &*slot_w;
                    let Ok(mut guard) = mtx.lock() else {
                        break;
                    };
                    while guard.is_none() {
                        match cvar.wait(guard) {
                            Ok(g) => guard = g,
                            Err(_) => return,
                        }
                    }
                    guard.take()
                };
                let Some(job) = job else {
                    continue;
                };
                let plane = job.plane;
                let outcomes: Vec<(Entity, ClipOutcome)> = job
                    .items
                    .into_iter()
                    .map(|(entity, mat, data)| {
                        let outcome = clip_source_against_plane(&data, mat, plane);
                        (entity, outcome)
                    })
                    .collect();
                if res_tx
                    .send(SectionCutResult {
                        seq: job.seq,
                        plane,
                        items: outcomes,
                    })
                    .is_err()
                {
                    break;
                }
            });
        Self {
            slot,
            res_rx: Mutex::new(res_rx),
            next_seq: 1,
            applied_seq: 0,
        }
    }
}

impl SectionCutWorker {
    fn submit(&mut self, plane: [f32; 4], items: Vec<(Entity, Mat4, Arc<ClipSourceData>)>) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let (mtx, cvar) = &*self.slot;
        if let Ok(mut guard) = mtx.lock() {
            *guard = Some(SectionCutJob { seq, plane, items });
            cvar.notify_one();
        }
    }

    fn drain_latest(&mut self) -> Option<SectionCutResult> {
        let mut latest: Option<SectionCutResult> = None;
        if let Ok(rx) = self.res_rx.try_lock() {
            while let Ok(r) = rx.try_recv() {
                if r.seq > self.applied_seq {
                    self.applied_seq = r.seq;
                    latest = Some(r);
                }
            }
        }
        latest
    }

    pub(crate) fn is_busy(&self) -> bool {
        self.applied_seq != self.next_seq.wrapping_sub(1)
    }
}

#[derive(Resource, Default)]
pub struct SectionCutCache {
    pub applied_plane: Option<[f32; 4]>,
    pub orig_meshes: HashMap<Entity, Handle<Mesh>>,
    pub clipped_meshes: Vec<Handle<Mesh>>,
    empty_mesh: Option<Handle<Mesh>>,
    sources: HashMap<AssetId<Mesh>, Arc<ClipSourceData>>,
    desired_plane: Option<[f32; 4]>,
    last_submit_at: Option<(Instant, [f32; 4])>,
}

fn apply_clip_outcomes(
    items: Vec<(Entity, ClipOutcome)>,
    plane: [f32; 4],
    meshes: &mut Assets<Mesh>,
    cache: &mut SectionCutCache,
    model_q: &mut Query<(Entity, &mut Mesh3d, &GlobalTransform), With<ModelMesh>>,
) {
    let empty_h = cache
        .empty_mesh
        .get_or_insert_with(|| meshes.add(degenerate_empty_mesh()))
        .clone();
    let mut new_clipped = Vec::new();
    for (entity, outcome) in items {
        let Ok((_, mut m3d, _)) = model_q.get_mut(entity) else {
            continue;
        };
        let Some(orig_handle) = cache.orig_meshes.get(&entity).cloned() else {
            continue;
        };
        match outcome {
            ClipOutcome::KeepOriginal => {
                m3d.0 = orig_handle;
            }
            ClipOutcome::FullyClipped => {
                m3d.0 = empty_h.clone();
            }
            ClipOutcome::Clipped(mesh) => {
                let h = meshes.add(mesh);
                m3d.0 = h.clone();
                new_clipped.push(h);
            }
        }
    }
    for ch in cache.clipped_meshes.drain(..) {
        meshes.remove(&ch);
    }
    cache.clipped_meshes = new_clipped;
    cache.applied_plane = Some(plane);
}

/// Synchronizes live Viewport mesh clipping + section plane wireframe gizmo with `UiState`.
pub fn sync_section_cut(
    mut ui_state: ResMut<UiState>,
    info: Res<ModelInfo>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut cache: ResMut<SectionCutCache>,
    mut model_q: Query<(Entity, &mut Mesh3d, &GlobalTransform), With<ModelMesh>>,
    mut gizmos: Gizmos,
    mut worker: Option<ResMut<SectionCutWorker>>,
) {
    // Drop stale entity tracking if a model was reloaded.
    cache
        .orig_meshes
        .retain(|e, _| model_q.get(*e).is_ok());

    if !ui_state.section_cut_enabled {
        ui_state.section_cut_dirty = false;
        if let Some(w) = worker.as_deref_mut() {
            let _ = w.drain_latest();
        }
        cache.desired_plane = None;
        cache.last_submit_at = None;
        cache.sources.clear();
        if cache.applied_plane.is_some() || !cache.orig_meshes.is_empty() {
            for (entity, mut m3d, _) in &mut model_q {
                if let Some(orig) = cache.orig_meshes.remove(&entity) {
                    m3d.0 = orig;
                }
            }
            for ch in cache.clipped_meshes.drain(..) {
                meshes.remove(&ch);
            }
            cache.applied_plane = None;
        }
        return;
    }

    // Apply any completed async worker batch first so the viewport updates promptly.
    if let Some(w) = worker.as_deref_mut() {
        if let Some(res) = w.drain_latest() {
            apply_clip_outcomes(res.items, res.plane, &mut meshes, &mut cache, &mut model_q);
        }
    }

    let plane = section_plane_vec4(
        ui_state.section_axis,
        ui_state.section_offset,
        ui_state.section_flip,
        info.bounds_min,
        info.bounds_max,
    );

    if ui_state.section_show_plane && !ui_state.render_mode_active && info.bounds_max[0] > info.bounds_min[0] {
        let min = Vec3::from_array(info.bounds_min) - Vec3::splat(0.6);
        let max = Vec3::from_array(info.bounds_max) + Vec3::splat(0.6);
        let col = Color::srgba(0.16, 0.78, 0.78, 0.85);
        let idx = ui_state.section_axis.min(2) as usize;
        let coord = info.bounds_min[idx]
            + (info.bounds_max[idx] - info.bounds_min[idx]).max(0.2)
                * ui_state.section_offset.clamp(0.0, 1.0);
        let pts = match idx {
            0 => [
                Vec3::new(coord, min.y, min.z),
                Vec3::new(coord, max.y, min.z),
                Vec3::new(coord, max.y, max.z),
                Vec3::new(coord, min.y, max.z),
            ],
            1 => [
                Vec3::new(min.x, coord, min.z),
                Vec3::new(max.x, coord, min.z),
                Vec3::new(max.x, coord, max.z),
                Vec3::new(min.x, coord, max.z),
            ],
            _ => [
                Vec3::new(min.x, min.y, coord),
                Vec3::new(max.x, min.y, coord),
                Vec3::new(max.x, max.y, coord),
                Vec3::new(min.x, max.y, coord),
            ],
        };
        for i in 0..4 {
            gizmos.line(pts[i], pts[(i + 1) % 4], col);
        }
    }

    let has_unclipped = model_q
        .iter()
        .any(|(e, _, _)| !cache.orig_meshes.contains_key(&e));
    let dirty = ui_state.section_cut_dirty;
    ui_state.section_cut_dirty = false;

    let need_submit = dirty || has_unclipped || cache.applied_plane != Some(plane);
    if !need_submit && cache.desired_plane.is_none() {
        return;
    }
    if need_submit {
        cache.desired_plane = Some(plane);
    }

    let Some(target_plane) = cache.desired_plane else {
        return;
    };

    if let Some(w) = worker.as_deref_mut() {
        // Immediate dispatch on first enable or axis/flip switch; 55 ms debounce during offset drag.
        let can_dispatch_now = match cache.last_submit_at {
            None => true,
            Some((t, prev_p)) => {
                let axis_or_flip_changed =
                    prev_p[0] != target_plane[0] || prev_p[1] != target_plane[1] || prev_p[2] != target_plane[2];
                has_unclipped
                    || axis_or_flip_changed
                    || t.elapsed() >= Duration::from_millis(SECTION_DRAG_DEBOUNCE_MS)
            }
        };
        if !can_dispatch_now {
            return;
        }
        cache.desired_plane = None;
        cache.last_submit_at = Some((Instant::now(), target_plane));

        let mut items = Vec::with_capacity(model_q.iter().len());
        for (entity, m3d, gt) in &model_q {
            let orig_handle = cache
                .orig_meshes
                .entry(entity)
                .or_insert_with(|| m3d.0.clone())
                .clone();
            let orig_id = orig_handle.id();
            let Some(orig_mesh) = meshes.get(&orig_handle) else {
                continue;
            };
            let need_extract = match (cache.sources.get(&orig_id), ClipSourceData::fingerprint(orig_mesh)) {
                (Some(existing), Some(sig)) => existing.sig != sig,
                (None, Some(_)) => true,
                (_, None) => false,
            };
            if need_extract {
                if let Some(data) = ClipSourceData::from_mesh(orig_mesh) {
                    cache.sources.insert(orig_id, Arc::new(data));
                }
            }
            if let Some(data) = cache.sources.get(&orig_id) {
                items.push((entity, gt.to_matrix(), Arc::clone(data)));
            }
        }
        w.submit(target_plane, items);
    } else {
        cache.desired_plane = None;
        let mut outcomes = Vec::with_capacity(model_q.iter().len());
        for (entity, m3d, gt) in &model_q {
            let orig_handle = cache
                .orig_meshes
                .entry(entity)
                .or_insert_with(|| m3d.0.clone())
                .clone();
            let Some(orig_mesh) = meshes.get(&orig_handle) else {
                continue;
            };
            let Some(data) = ClipSourceData::from_mesh(orig_mesh) else {
                continue;
            };
            outcomes.push((
                entity,
                clip_source_against_plane(&data, gt.to_matrix(), target_plane),
            ));
        }
        apply_clip_outcomes(outcomes, target_plane, &mut meshes, &mut cache, &mut model_q);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sutherland_hodgman_clips_quad_cleanly_at_plane() {
        // Unit quad spanning y = 0..2, x = 0..1 at z = 0
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4]);
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_UV_0,
            vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        );
        mesh.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));

        // Clip y > 1.0 => +y - 1.0 > 0 clipped away
        let plane = [0.0, 1.0, 0.0, -1.0];
        let out = clip_mesh_against_plane(&mesh, Mat4::IDENTITY, plane);
        let Some(VertexAttributeValues::Float32x3(pos)) = out.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!("missing clipped positions");
        };
        assert!(!pos.is_empty());
        assert!(
            pos.iter().all(|p| p[1] <= 1.0001),
            "clipped verts exceed plane y=1: {pos:?}"
        );

        // Analytical tangents must be finite unit vectors with +/-1 handedness.
        let Some(VertexAttributeValues::Float32x4(tans)) = out.attribute(Mesh::ATTRIBUTE_TANGENT)
        else {
            panic!("missing analytical tangents");
        };
        assert_eq!(tans.len(), pos.len());
        for t in tans {
            let len = Vec3::new(t[0], t[1], t[2]).length();
            assert!((len - 1.0).abs() < 1e-3, "tangent not unit: {t:?}");
            assert!(t[3].abs() == 1.0, "invalid tangent handedness: {t:?}");
        }

        // Check total clipped area equals 1.0 (half of original 1x2 = 2.0)
        let mut area = 0.0f32;
        for tri in pos.chunks_exact(3) {
            let a = Vec3::from_array(tri[0]);
            let b = Vec3::from_array(tri[1]);
            let c = Vec3::from_array(tri[2]);
            area += (b - a).cross(c - a).length() * 0.5;
        }
        assert!(
            (area - 1.0).abs() < 1e-4,
            "expected clipped area 1.0, got {area}"
        );
    }

    #[test]
    fn aabb_classification_trivially_keeps_and_culls_non_empty_placeholder() {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 3]);
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_UV_0,
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        );
        mesh.insert_indices(Indices::U32(vec![0, 1, 2]));
        let data = ClipSourceData::from_mesh(&mesh).expect("clip source valid");

        // Entirely inside (y <= 5): must trivially KeepOriginal without clipping.
        assert!(matches!(
            clip_source_against_plane(&data, Mat4::IDENTITY, [0.0, 1.0, 0.0, -5.0]),
            ClipOutcome::KeepOriginal
        ));
        // Entirely outside (y > -1, with translation +2 in Y): must trivially FullyClipped.
        let raised = Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0));
        assert!(matches!(
            clip_source_against_plane(&data, raised, [0.0, 1.0, 0.0, -0.5]),
            ClipOutcome::FullyClipped
        ));
        // Degenerate placeholder contains vertices (prevents Bevy 'contains no vertices' warning).
        let placeholder = degenerate_empty_mesh();
        assert_eq!(placeholder.count_vertices(), 3);
    }
}
