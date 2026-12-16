//! Cached local-space BVH acceleration for fast viewport picking, auto-exposure, and light placement.

use bevy::asset::AssetId;
use bevy::mesh::{Indices, Mesh, VertexAttributeValues};
use bevy::prelude::*;
use std::collections::HashMap;

const LEAF_MAX_TRIS: usize = 8;

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    min: Vec3,
    max: Vec3,
    /// Inner node: index of left child (`right = left + 1`); leaf: first offset into `tri_indices`.
    first: u32,
    /// `0` = inner node; `> 0` = triangle count in leaf.
    count: u32,
}

#[derive(Clone, Debug)]
struct TriRef {
    tri_idx: u32,
    min: Vec3,
    max: Vec3,
    centroid: Vec3,
}

/// Fast local-space BVH built over a mesh's triangles.
#[derive(Clone, Debug)]
pub struct MeshBvh {
    nodes: Vec<BvhNode>,
    /// Packed vertex triples `(i0, i1, i2)` in original triangle order.
    tris: Vec<[u32; 3]>,
    tri_indices: Vec<u32>,
    bounds_min: Vec3,
    bounds_max: Vec3,
}

#[derive(Resource, Default)]
pub struct MeshBvhCache {
    entries: HashMap<AssetId<Mesh>, (usize, usize, MeshBvh)>,
    local_bounds: HashMap<AssetId<Mesh>, (usize, usize, Vec3, Vec3)>,
}

impl MeshBvhCache {
    pub fn clear(&mut self) {
        self.entries.clear();
        self.local_bounds.clear();
    }

    pub fn invalidate(&mut self, id: AssetId<Mesh>) {
        self.entries.remove(&id);
        self.local_bounds.remove(&id);
    }

    pub fn local_bounds(&mut self, id: AssetId<Mesh>, mesh: &Mesh) -> Option<(Vec3, Vec3)> {
        let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
            return None;
        };
        let v_count = pos.len();
        let i_count = match mesh.indices() {
            Some(Indices::U32(v)) => v.len(),
            Some(Indices::U16(v)) => v.len(),
            None => v_count,
        };
        let stale = match self.local_bounds.get(&id) {
            Some((vc, ic, _, _)) => *vc != v_count || *ic != i_count,
            None => true,
        };
        if stale {
            let mut mn = Vec3::splat(f32::INFINITY);
            let mut mx = Vec3::splat(f32::NEG_INFINITY);
            for &p in pos {
                let v = Vec3::from(p);
                mn = mn.min(v);
                mx = mx.max(v);
            }
            if pos.is_empty() {
                mn = Vec3::ZERO;
                mx = Vec3::ZERO;
            }
            self.local_bounds.insert(id, (v_count, i_count, mn, mx));
        }
        self.local_bounds.get(&id).map(|&(_, _, mn, mx)| (mn, mx))
    }

    /// Returns cached/lazily-built BVH only if the local-space ray intersects the mesh's local AABB.
    pub fn get_or_build_for_local_ray(
        &mut self,
        id: AssetId<Mesh>,
        mesh: &Mesh,
        local_origin: Vec3,
        local_inv_dir: Vec3,
        t_max: f32,
    ) -> Option<&MeshBvh> {
        let (bmin, bmax) = self.local_bounds(id, mesh)?;
        ray_aabb(local_origin, local_inv_dir, bmin, bmax, t_max)?;
        self.get_or_build(id, mesh)
    }

    pub fn get_or_build(&mut self, id: AssetId<Mesh>, mesh: &Mesh) -> Option<&MeshBvh> {
        let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
            return None;
        };
        let v_count = pos.len();
        let i_count = match mesh.indices() {
            Some(Indices::U32(v)) => v.len(),
            Some(Indices::U16(v)) => v.len(),
            None => v_count,
        };
        let stale = match self.entries.get(&id) {
            Some((vc, ic, _)) => *vc != v_count || *ic != i_count,
            None => true,
        };
        if stale {
            let bvh = MeshBvh::from_mesh(mesh)?;
            self.entries.insert(id, (v_count, i_count, bvh));
        }
        self.entries.get(&id).map(|(_, _, bvh)| bvh)
    }
}

impl MeshBvh {
    pub fn from_mesh(mesh: &Mesh) -> Option<Self> {
        let VertexAttributeValues::Float32x3(pos) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)? else {
            return None;
        };
        let mut tris = Vec::new();
        match mesh.indices() {
            Some(Indices::U32(idx)) => {
                tris.reserve(idx.len() / 3);
                for c in idx.chunks_exact(3) {
                    tris.push([c[0], c[1], c[2]]);
                }
            }
            Some(Indices::U16(idx)) => {
                tris.reserve(idx.len() / 3);
                for c in idx.chunks_exact(3) {
                    tris.push([c[0] as u32, c[1] as u32, c[2] as u32]);
                }
            }
            None => {
                tris.reserve(pos.len() / 3);
                for i in (0..pos.len()).step_by(3) {
                    if i + 2 < pos.len() {
                        tris.push([i as u32, (i + 1) as u32, (i + 2) as u32]);
                    }
                }
            }
        }
        Some(Self::build_from_tris(pos, tris))
    }

    pub fn build(pos: &[[f32; 3]]) -> Self {
        let mut tris = Vec::with_capacity(pos.len() / 3);
        for i in (0..pos.len()).step_by(3) {
            if i + 2 < pos.len() {
                tris.push([i as u32, (i + 1) as u32, (i + 2) as u32]);
            }
        }
        Self::build_from_tris(pos, tris)
    }

    fn build_from_tris(pos: &[[f32; 3]], tris: Vec<[u32; 3]>) -> Self {
        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris,
                tri_indices: Vec::new(),
                bounds_min: Vec3::ZERO,
                bounds_max: Vec3::ZERO,
            };
        }
        let mut refs = Vec::with_capacity(tris.len());
        let mut g_min = Vec3::splat(f32::INFINITY);
        let mut g_max = Vec3::splat(f32::NEG_INFINITY);
        for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
            let Some(&p0) = pos.get(i0 as usize) else { continue };
            let Some(&p1) = pos.get(i1 as usize) else { continue };
            let Some(&p2) = pos.get(i2 as usize) else { continue };
            let a = Vec3::from(p0);
            let b = Vec3::from(p1);
            let c = Vec3::from(p2);
            let min = a.min(b).min(c);
            let max = a.max(b).max(c);
            g_min = g_min.min(min);
            g_max = g_max.max(max);
            refs.push(TriRef {
                tri_idx: ti as u32,
                min,
                max,
                centroid: (a + b + c) * (1.0 / 3.0),
            });
        }
        if refs.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris,
                tri_indices: Vec::new(),
                bounds_min: Vec3::ZERO,
                bounds_max: Vec3::ZERO,
            };
        }
        let mut nodes = Vec::with_capacity(refs.len().saturating_mul(2).max(1));
        nodes.push(BvhNode {
            min: g_min,
            max: g_max,
            first: 0,
            count: refs.len() as u32,
        });
        subdivide_bvh(0, 0, refs.len(), &mut refs, &mut nodes);
        let tri_indices = refs.into_iter().map(|r| r.tri_idx).collect();
        Self {
            nodes,
            tris,
            tri_indices,
            bounds_min: g_min,
            bounds_max: g_max,
        }
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.bounds_min, self.bounds_max)
    }

    /// Nearest triangle hit in mesh-local space along `(origin, dir)` up to `t_max`.
    /// Returns `(t, unnormalized_local_normal, front_facing)`. Uses 0.1 mm coplanar front-facing tie-break
    /// matching `pick_material`.
    pub fn intersect_nearest(
        &self,
        pos: &[[f32; 3]],
        origin: Vec3,
        dir: Vec3,
        t_max: f32,
        coplanar_tie_break: bool,
    ) -> Option<(f32, Vec3, bool)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = safe_inv_dir(dir);
        let mut best: Option<(f32, Vec3, bool)> = None;
        let mut best_t = t_max;
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        if ray_aabb(origin, inv_dir, self.nodes[0].min, self.nodes[0].max, best_t).is_none() {
            return None;
        }
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node.count > 0 {
                let end = (node.first + node.count) as usize;
                for &ti in &self.tri_indices[node.first as usize..end] {
                    let [i0, i1, i2] = self.tris[ti as usize];
                    let a = Vec3::from(pos[i0 as usize]);
                    let b = Vec3::from(pos[i1 as usize]);
                    let c = Vec3::from(pos[i2 as usize]);
                    if let Some(t) = ray_tri(origin, dir, a, b, c) {
                        if t > best_t + 1e-4 {
                            continue;
                        }
                        let n = (b - a).cross(c - a);
                        if n.length_squared() < 1e-12 {
                            continue;
                        }
                        let front = n.dot(dir) < 0.0;
                        let better = match best {
                            None => t <= best_t,
                            Some((bt, _, bfront)) => {
                                t < bt - if coplanar_tie_break { 1e-4 } else { 0.0 }
                                    || (coplanar_tie_break
                                        && (t - bt).abs() <= 1e-4
                                        && front
                                        && !bfront)
                            }
                        };
                        if better {
                            best = Some((t, n, front));
                            best_t = t;
                        }
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let t_l = ray_aabb(origin, inv_dir, self.nodes[left as usize].min, self.nodes[left as usize].max, best_t + 1e-4);
                let t_r = ray_aabb(origin, inv_dir, self.nodes[right as usize].min, self.nodes[right as usize].max, best_t + 1e-4);
                match (t_l, t_r) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            if sp + 2 <= stack.len() {
                                stack[sp] = right;
                                stack[sp + 1] = left;
                                sp += 2;
                            }
                        } else if sp + 2 <= stack.len() {
                            stack[sp] = left;
                            stack[sp + 1] = right;
                            sp += 2;
                        }
                    }
                    (Some(_), None) if sp < stack.len() => {
                        stack[sp] = left;
                        sp += 1;
                    }
                    (None, Some(_)) if sp < stack.len() => {
                        stack[sp] = right;
                        sp += 1;
                    }
                    _ => {}
                }
            }
        }
        best
    }

    /// Early-exit intersection within `t_max` for enclosure / roof shadow tests.
    pub fn intersect_any(&self, pos: &[[f32; 3]], origin: Vec3, dir: Vec3, t_max: f32) -> Option<f32> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = safe_inv_dir(dir);
        if ray_aabb(origin, inv_dir, self.nodes[0].min, self.nodes[0].max, t_max).is_none() {
            return None;
        }
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if node.count > 0 {
                let end = (node.first + node.count) as usize;
                for &ti in &self.tri_indices[node.first as usize..end] {
                    let [i0, i1, i2] = self.tris[ti as usize];
                    let a = Vec3::from(pos[i0 as usize]);
                    let b = Vec3::from(pos[i1 as usize]);
                    let c = Vec3::from(pos[i2 as usize]);
                    if let Some(t) = ray_tri(origin, dir, a, b, c) {
                        if t <= t_max {
                            return Some(t);
                        }
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                if ray_aabb(origin, inv_dir, self.nodes[left as usize].min, self.nodes[left as usize].max, t_max).is_some()
                    && sp < stack.len()
                {
                    stack[sp] = left;
                    sp += 1;
                }
                if ray_aabb(origin, inv_dir, self.nodes[right as usize].min, self.nodes[right as usize].max, t_max).is_some()
                    && sp < stack.len()
                {
                    stack[sp] = right;
                    sp += 1;
                }
            }
        }
        None
    }
}

fn subdivide_bvh(
    node_idx: usize,
    start: usize,
    end: usize,
    refs: &mut [TriRef],
    nodes: &mut Vec<BvhNode>,
) {
    let count = end - start;
    if count <= LEAF_MAX_TRIS {
        return;
    }
    let mut c_min = Vec3::splat(f32::INFINITY);
    let mut c_max = Vec3::splat(f32::NEG_INFINITY);
    for r in &refs[start..end] {
        c_min = c_min.min(r.centroid);
        c_max = c_max.max(r.centroid);
    }
    let ext = c_max - c_min;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    if ext[axis] <= 1e-6 {
        return;
    }
    let split_pos = 0.5 * (c_min[axis] + c_max[axis]);
    let mid_rel = partition(&mut refs[start..end], |r| r.centroid[axis] < split_pos);
    let mid = if mid_rel == 0 || mid_rel == count {
        refs[start..end].select_nth_unstable_by(count / 2, |a, b| {
            a.centroid[axis].partial_cmp(&b.centroid[axis]).unwrap_or(std::cmp::Ordering::Equal)
        });
        start + count / 2
    } else {
        start + mid_rel
    };
    let (l_min, l_max) = slice_bounds(&refs[start..mid]);
    let (r_min, r_max) = slice_bounds(&refs[mid..end]);
    let left_idx = nodes.len() as u32;
    nodes.push(BvhNode {
        min: l_min,
        max: l_max,
        first: start as u32,
        count: (mid - start) as u32,
    });
    nodes.push(BvhNode {
        min: r_min,
        max: r_max,
        first: mid as u32,
        count: (end - mid) as u32,
    });
    nodes[node_idx].first = left_idx;
    nodes[node_idx].count = 0;

    subdivide_bvh(left_idx as usize, start, mid, refs, nodes);
    subdivide_bvh(left_idx as usize + 1, mid, end, refs, nodes);
}

fn partition<T>(slice: &mut [T], mut pred: impl FnMut(&T) -> bool) -> usize {
    let mut i = 0;
    for j in 0..slice.len() {
        if pred(&slice[j]) {
            slice.swap(i, j);
            i += 1;
        }
    }
    i
}

fn slice_bounds(refs: &[TriRef]) -> (Vec3, Vec3) {
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for r in refs {
        mn = mn.min(r.min);
        mx = mx.max(r.max);
    }
    (mn, mx)
}

#[inline]
pub fn safe_inv_dir(d: Vec3) -> Vec3 {
    Vec3::new(
        if d.x.abs() > 1e-8 { 1.0 / d.x } else { 1e8_f32.copysign(d.x) },
        if d.y.abs() > 1e-8 { 1.0 / d.y } else { 1e8_f32.copysign(d.y) },
        if d.z.abs() > 1e-8 { 1.0 / d.z } else { 1e8_f32.copysign(d.z) },
    )
}

#[inline]
pub fn ray_aabb(origin: Vec3, inv_dir: Vec3, bmin: Vec3, bmax: Vec3, t_max: f32) -> Option<f32> {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tmin = t0.min(t1).max_element().max(0.0);
    let tmax = t0.max(t1).min_element().min(t_max);
    if tmax >= tmin { Some(tmin) } else { None }
}

#[inline]
pub fn ray_tri(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = origin - v0;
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
    if t > 1e-6 { Some(t) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_positions(n: usize) -> Vec<[f32; 3]> {
        let mut pos = Vec::with_capacity(n * n * 6);
        for z in 0..n {
            for x in 0..n {
                let x0 = x as f32 - (n as f32 * 0.5);
                let z0 = z as f32 - (n as f32 * 0.5);
                let y = ((x + z) % 3) as f32 * 0.25;
                pos.push([x0, y, z0]);
                pos.push([x0 + 1.0, y, z0]);
                pos.push([x0, y, z0 + 1.0]);
                pos.push([x0 + 1.0, y, z0]);
                pos.push([x0 + 1.0, y, z0 + 1.0]);
                pos.push([x0, y, z0 + 1.0]);
            }
        }
        pos
    }

    #[test]
    fn mesh_bvh_nearest_matches_bruteforce_on_grid() {
        let pos = grid_positions(16); // 512 triangles
        let bvh = MeshBvh::build(&pos);
        for i in 0..20 {
            let ox = (i as f32 - 10.0) * 0.7;
            let oz = ((i * 7) % 15) as f32 - 7.0;
            let origin = Vec3::new(ox, 12.0, oz);
            let dir = Vec3::new(0.15, -1.0, -0.1).normalize();
            let got = bvh.intersect_nearest(&pos, origin, dir, f32::INFINITY, false);
            let mut brute: Option<f32> = None;
            for tri in pos.chunks_exact(3) {
                if let Some(t) = ray_tri(origin, dir, Vec3::from(tri[0]), Vec3::from(tri[1]), Vec3::from(tri[2])) {
                    brute = Some(brute.map_or(t, |bt| bt.min(t)));
                }
            }
            match (got, brute) {
                (Some((gt, _, _)), Some(bt)) => assert!((gt - bt).abs() < 1e-4, "ray {i}: {gt} vs {bt}"),
                (None, None) => {}
                other => panic!("mismatch on ray {i}: {other:?}"),
            }
        }
    }

    #[test]
    fn mesh_bvh_coplanar_tie_break_prefers_front_facing() {
        // Two coplanar triangles at z=0 with opposite winding
        let pos = vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
        ];
        let bvh = MeshBvh::build(&pos);
        let origin = Vec3::new(0.0, 0.0, 3.0);
        let dir = Vec3::NEG_Z;
        let hit = bvh.intersect_nearest(&pos, origin, dir, f32::INFINITY, true).expect("hit");
        assert!(hit.2, "front-facing triangle must win tie-break");
    }

    #[test]
    fn mesh_bvh_any_respects_max_t() {
        let pos = grid_positions(8);
        let bvh = MeshBvh::build(&pos);
        let origin = Vec3::new(0.5, 5.0, 0.5);
        let dir = Vec3::NEG_Y;
        assert!(bvh.intersect_any(&pos, origin, dir, 10.0).is_some());
        assert!(bvh.intersect_any(&pos, origin, dir, 2.0).is_none());
    }
}
