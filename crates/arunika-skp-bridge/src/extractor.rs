use crate::su_api::{
    get_api, MatInfo, SUComponentDefinitionRef, SUComponentInstanceRef,
    SUEntitiesRef, SUEntityRef, SUFaceRef, SUGroupRef, SUMaterialRef, SUMeshHelperRef,
    SUModelRef, SUPoint3D, SUTransformation, SUVector3D, SuApi, TexScale, SU_ERROR_NONE,
};
use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::CStr;
use std::time::{Duration, Instant};

pub const INCH_TO_M: f64 = 0.0254;
pub const DEFAULT_MAT: &str = "Default";
pub const DEFAULT_LAYER: &str = "Default";
pub const LOOSE_NODE_KEY: &str = "__loose_root__";
pub const INHERITED_MAT_TOKEN: &str = "__arunika_inherited__";
pub const INHERITED_LAYER_TOKEN: &str = "__arunika_inherited_layer__";
pub const MAX_PATCH_POS_FLOATS: usize = 1_500_000;

pub const BIN_MAGIC: &[u8; 4] = b"AKM1";
pub const BIN_KIND_MESH_PATCH: u8 = 1;
pub const BIN_KIND_DEF_MESH_PATCH: u8 = 2;

pub const IDENTITY_MAT4: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, // col 0
    0.0, 1.0, 0.0, 0.0, // col 1
    0.0, 0.0, 1.0, 0.0, // col 2
    0.0, 0.0, 0.0, 1.0, // col 3
];

pub const IDENTITY_MAT4_F32: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0, //
];

#[inline]
pub fn determinant3(m: &[f64; 16]) -> f64 {
    m[0] * (m[5] * m[10] - m[6] * m[9])
        - m[4] * (m[1] * m[10] - m[2] * m[9])
        + m[8] * (m[1] * m[6] - m[2] * m[5])
}

/// True when a column-major 4x4 transform has positive determinant and orthogonal axes (no shear).
pub fn clean_trs(m: &[f64; 16]) -> bool {
    if determinant3(m) <= 1.0e-9 {
        return false;
    }
    let lx = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    let ly = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt();
    let lz = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt();
    if lx < 1.0e-6 || ly < 1.0e-6 || lz < 1.0e-6 {
        return false;
    }
    let x = [m[0] / lx, m[1] / lx, m[2] / lx];
    let y = [m[4] / ly, m[5] / ly, m[6] / ly];
    let z = [m[8] / lz, m[9] / lz, m[10] / lz];
    let xy = (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]).abs();
    let yz = (y[0] * z[0] + y[1] * z[1] + y[2] * z[2]).abs();
    let zx = (z[0] * x[0] + z[1] * x[1] + z[2] * x[2]).abs();
    xy < 1.0e-4 && yz < 1.0e-4 && zx < 1.0e-4
}

pub fn skp_matrix_meters(m: &[f64; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for i in 0..16 {
        out[i] = m[i] as f32;
    }
    out[12] = (m[12] * INCH_TO_M) as f32;
    out[13] = (m[13] * INCH_TO_M) as f32;
    out[14] = (m[14] * INCH_TO_M) as f32;
    out
}

pub fn normal_matrix_3x3(m: &[f64; 16]) -> [f64; 9] {
    let a00 = m[0];
    let a01 = m[4];
    let a02 = m[8];
    let a10 = m[1];
    let a11 = m[5];
    let a12 = m[9];
    let a20 = m[2];
    let a21 = m[6];
    let a22 = m[10];

    let c00 = a11 * a22 - a12 * a21;
    let c01 = -(a10 * a22 - a12 * a20);
    let c02 = a10 * a21 - a11 * a20;
    let c10 = -(a01 * a22 - a02 * a21);
    let c11 = a00 * a22 - a02 * a20;
    let c12 = -(a00 * a21 - a01 * a20);
    let c20 = a01 * a12 - a02 * a11;
    let c21 = -(a00 * a12 - a02 * a10);
    let c22 = a00 * a11 - a01 * a10;

    let det = a00 * c00 + a01 * c01 + a02 * c02;
    if det.abs() < 1.0e-12 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let inv_det = 1.0 / det;
    [
        c00 * inv_det,
        c01 * inv_det,
        c02 * inv_det,
        c10 * inv_det,
        c11 * inv_det,
        c12 * inv_det,
        c20 * inv_det,
        c21 * inv_det,
        c22 * inv_det,
    ]
}

pub fn mul_mat4(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for col in 0..4 {
        for row in 0..4 {
            out[col * 4 + row] = a[0 * 4 + row] * b[col * 4 + 0]
                + a[1 * 4 + row] * b[col * 4 + 1]
                + a[2 * 4 + row] * b[col * 4 + 2]
                + a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    out
}

pub fn is_identity_mat4(m: &[f64; 16]) -> bool {
    for i in 0..16 {
        if (m[i] - IDENTITY_MAT4[i]).abs() > 1.0e-9 {
            return false;
        }
    }
    true
}

#[inline]
pub fn transform_point_m(tr: Option<&[f64; 16]>, p: SUPoint3D) -> [f32; 3] {
    match tr {
        None => [
            (p.x * INCH_TO_M) as f32,
            (p.y * INCH_TO_M) as f32,
            (p.z * INCH_TO_M) as f32,
        ],
        Some(m) => {
            let x = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
            let y = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
            let z = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
            let w = m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15];
            let inv_w = if w.abs() > 1.0e-12 { 1.0 / w } else { 1.0 };
            [
                (x * inv_w * INCH_TO_M) as f32,
                (y * inv_w * INCH_TO_M) as f32,
                (z * inv_w * INCH_TO_M) as f32,
            ]
        }
    }
}

#[inline]
pub fn transform_normal(nmat: Option<&[f64; 9]>, normal_sign: f64, n: SUVector3D) -> [f32; 3] {
    match nmat {
        None => {
            let nx = n.x * normal_sign;
            let ny = n.y * normal_sign;
            let nz = n.z * normal_sign;
            if nx == 0.0 && ny == 0.0 && nz == 0.0 {
                [0.0, 0.0, normal_sign as f32]
            } else {
                [nx as f32, ny as f32, nz as f32]
            }
        }
        Some(nm) => {
            let tx = nm[0] * n.x + nm[1] * n.y + nm[2] * n.z;
            let ty = nm[3] * n.x + nm[4] * n.y + nm[5] * n.z;
            let tz = nm[6] * n.x + nm[7] * n.y + nm[8] * n.z;
            let len = (tx * tx + ty * ty + tz * tz).sqrt();
            if len > 1.0e-8 {
                let inv = normal_sign / len;
                [(tx * inv) as f32, (ty * inv) as f32, (tz * inv) as f32]
            } else {
                [0.0, 0.0, normal_sign as f32]
            }
        }
    }
}

#[inline]
pub fn compute_stq_uv(
    stq: SUPoint3D,
    mat_inherited: bool,
    tex_scale: Option<&TexScale>,
) -> [f32; 2] {
    let Some(ts) = tex_scale else {
        return [0.0, 0.0];
    };
    let q = if stq.z.abs() > 1.0e-9 { stq.z } else { 1.0 };
    let mut u = stq.x / q;
    let mut v = stq.y / q;
    if mat_inherited {
        u *= ts.s_scale;
        v *= ts.t_scale;
    }
    v = 1.0 - v;
    [u as f32, v as f32]
}

pub fn format_ruby_round4(val: f64) -> String {
    let rounded = (val * 10_000.0).round() / 10_000.0;
    if (rounded - rounded.trunc()).abs() < 1.0e-9 {
        format!("{:.1}", rounded)
    } else {
        let mut s = format!("{:.4}", rounded);
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.push('0');
        }
        s
    }
}

pub fn def_key_from_parts(pid: i64, eid: i32, inh_tex: Option<&TexScale>) -> String {
    let base = if pid != 0 {
        format!("def_{pid}")
    } else {
        format!("deid_{eid}")
    };
    if let Some(ts) = inh_tex {
        format!(
            "{base}|{}x{}",
            format_ruby_round4(ts.width_in),
            format_ruby_round4(ts.height_in)
        )
    } else {
        base
    }
}

#[derive(Default)]
pub struct BucketData {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub uvs: Vec<f32>,
}

pub type BucketKey = (String, String, &'static str);
pub type BucketMap = BTreeMap<BucketKey, BucketData>;

#[derive(Default)]
pub struct WireBuilder {
    pub buf: Vec<u8>,
}

impl WireBuilder {
    pub fn push_json_line(&mut self, val: &serde_json::Value) {
        if let Ok(s) = serde_json::to_string(val) {
            self.buf.extend_from_slice(s.as_bytes());
            self.buf.push(b'\n');
        }
    }

    pub fn push_binary_mesh_chunks(
        &mut self,
        kind: u8,
        node_key: &str,
        def_key: Option<&str>,
        rev: u64,
        name: &str,
        replace_node: bool,
        material: &str,
        layer: &str,
        cull: &str,
        pos: &[f32],
        norm: &[f32],
        uvs: &[f32],
    ) {
        if pos.is_empty() {
            return;
        }
        let tri_floats = 9usize;
        let tris_per_chunk = (MAX_PATCH_POS_FLOATS / tri_floats).max(1);
        let total_tris = pos.len() / tri_floats;
        let mut offset_tri = 0usize;

        while offset_tri < total_tris {
            let count_tris = tris_per_chunk.min(total_tris - offset_tri);
            let p_off = offset_tri * 9;
            let p_len = count_tris * 9;
            let u_off = offset_tri * 6;
            let u_len = count_tris * 6;

            let p_slice = &pos[p_off..p_off + p_len];
            let n_slice = if norm.len() >= p_off + p_len {
                &norm[p_off..p_off + p_len]
            } else {
                &[][..]
            };
            let u_slice = if uvs.len() >= u_off + u_len {
                &uvs[u_off..u_off + u_len]
            } else {
                &[][..]
            };

            let hdr = if kind == BIN_KIND_DEF_MESH_PATCH {
                json!({
                    "node_key": "",
                    "def_key": def_key.unwrap_or(""),
                    "rev": rev,
                    "name": "",
                    "replace_node": false,
                    "material": material,
                    "layer": layer,
                    "cull": cull,
                    "pos_floats": p_slice.len(),
                    "norm_floats": n_slice.len(),
                    "uv_floats": u_slice.len(),
                })
            } else {
                json!({
                    "node_key": node_key,
                    "name": name,
                    "replace_node": replace_node,
                    "material": material,
                    "layer": layer,
                    "cull": cull,
                    "pos_floats": p_slice.len(),
                    "norm_floats": n_slice.len(),
                    "uv_floats": u_slice.len(),
                })
            };

            let hdr_bytes = serde_json::to_vec(&hdr).unwrap_or_default();
            let float_bytes = (p_slice.len() + n_slice.len() + u_slice.len()) * 4;
            self.buf.reserve(4 + 1 + 4 + hdr_bytes.len() + float_bytes);

            self.buf.extend_from_slice(BIN_MAGIC);
            self.buf.push(kind);
            self.buf
                .extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(&hdr_bytes);
            for &f in p_slice {
                self.buf.extend_from_slice(&f.to_le_bytes());
            }
            for &f in n_slice {
                self.buf.extend_from_slice(&f.to_le_bytes());
            }
            for &f in u_slice {
                self.buf.extend_from_slice(&f.to_le_bytes());
            }

            offset_tri += count_tris;
        }
    }

    pub fn push_def_buckets(&mut self, def_key: &str, rev: u64, buckets: &BucketMap) {
        self.push_json_line(&json!({
            "type": "def_mesh_clear",
            "def_key": def_key,
            "rev": rev,
        }));
        for ((mat_name, layer_name, cull), bucket) in buckets {
            if bucket.positions.is_empty() {
                continue;
            }
            self.push_binary_mesh_chunks(
                BIN_KIND_DEF_MESH_PATCH,
                "",
                Some(def_key),
                rev,
                "",
                false,
                mat_name,
                layer_name,
                cull,
                &bucket.positions,
                &bucket.normals,
                &bucket.uvs,
            );
        }
    }

    pub fn push_node_buckets(
        &mut self,
        node_key: &str,
        name: &str,
        is_group: bool,
        skp_matrix: &[f32; 16],
        buckets: &BucketMap,
    ) {
        self.push_json_line(&json!({
            "type": "node_clear",
            "node_key": node_key,
            "name": name,
            "is_group": is_group,
            "skp_matrix": skp_matrix,
        }));
        for ((mat_name, layer_name, cull), bucket) in buckets {
            if bucket.positions.is_empty() {
                continue;
            }
            self.push_binary_mesh_chunks(
                BIN_KIND_MESH_PATCH,
                node_key,
                None,
                0,
                name,
                false,
                mat_name,
                layer_name,
                cull,
                &bucket.positions,
                &bucket.normals,
                &bucket.uvs,
            );
        }
    }
}

struct MeshGuard<'a> {
    api: &'a SuApi,
    mesh: SUMeshHelperRef,
}

impl<'a> Drop for MeshGuard<'a> {
    fn drop(&mut self) {
        if self.mesh.is_valid() {
            unsafe {
                let _ = (self.api.SUMeshHelperRelease)(&mut self.mesh);
            }
        }
    }
}

#[derive(Default)]
struct ScratchBuffers {
    pts: Vec<SUPoint3D>,
    norms: Vec<SUVector3D>,
    front_stq: Vec<SUPoint3D>,
    back_stq: Vec<SUPoint3D>,
    indices: Vec<usize>,
    c_pos: Vec<Option<[f32; 3]>>,
    c_norm: Vec<Option<[f32; 3]>>,
    c_uv: Vec<Option<[f32; 2]>>,
}

pub struct BridgeSession {
    api: &'static SuApi,
    model: SUModelRef,
    default_layer_id: i32,
    defs: HashMap<i32, SUComponentDefinitionRef>,
    mat_cache: HashMap<usize, Option<MatInfo>>,
    light_def_cache: HashMap<i32, bool>,
    scratch: ScratchBuffers,
}

impl BridgeSession {
    pub fn new_active() -> Result<Self, String> {
        let api = get_api()?;
        let mut model = SUModelRef::INVALID;
        let res = unsafe { (api.SUApplicationGetActiveModel)(&mut model) };
        if res != SU_ERROR_NONE || !model.is_valid() {
            return Err("No active SketchUp model found".to_string());
        }

        let mut default_layer_id = -1i32;
        unsafe {
            let mut layer = crate::su_api::SULayerRef::INVALID;
            if (api.SUModelGetDefaultLayer)(model, &mut layer) == SU_ERROR_NONE && layer.is_valid()
            {
                let ent = (api.SULayerToEntity)(layer);
                default_layer_id = api.entity_id(ent);
            }
        }

        let mut session = Self {
            api,
            model,
            default_layer_id,
            defs: HashMap::new(),
            mat_cache: HashMap::new(),
            light_def_cache: HashMap::new(),
            scratch: ScratchBuffers::default(),
        };
        session.index_all_definitions()?;
        Ok(session)
    }

    fn is_light_definition(&mut self, defn: SUComponentDefinitionRef) -> bool {
        if !defn.is_valid() {
            return false;
        }
        let ent = unsafe { (self.api.SUComponentDefinitionToEntity)(defn) };
        let did = unsafe { self.api.entity_id(ent) };
        if let Some(&cached) = self.light_def_cache.get(&did) {
            return cached;
        }
        let dict = CStr::from_bytes_with_nul(b"arunika_light\0").unwrap();
        let key = CStr::from_bytes_with_nul(b"is_arunika_light\0").unwrap();
        let is_light = unsafe { self.api.entity_bool_attr(ent, dict, key) };
        self.light_def_cache.insert(did, is_light);
        is_light
    }

    fn is_light_entity(&mut self, ent: SUEntityRef, defn: SUComponentDefinitionRef) -> bool {
        let dict = CStr::from_bytes_with_nul(b"arunika_light\0").unwrap();
        let key = CStr::from_bytes_with_nul(b"is_arunika_light\0").unwrap();
        if unsafe { self.api.entity_bool_attr(ent, dict, key) } {
            return true;
        }
        self.is_light_definition(defn)
    }

    fn index_all_definitions(&mut self) -> Result<(), String> {
        let mut root_entities = SUEntitiesRef::INVALID;
        let res = unsafe { (self.api.SUModelGetEntities)(self.model, &mut root_entities) };
        if res != SU_ERROR_NONE || !root_entities.is_valid() {
            return Err("SUModelGetEntities failed".to_string());
        }
        let mut queue = Vec::new();
        queue.push(root_entities);
        let mut visited_defs = HashSet::new();

        while let Some(entities) = queue.pop() {
            for g in unsafe { self.get_groups(entities) } {
                let mut defn = SUComponentDefinitionRef::INVALID;
                if unsafe { (self.api.SUGroupGetDefinition)(g, &mut defn) } == SU_ERROR_NONE
                    && defn.is_valid()
                {
                    let def_ent = unsafe { (self.api.SUComponentDefinitionToEntity)(defn) };
                    let did = unsafe { self.api.entity_id(def_ent) };
                    if visited_defs.insert(did) {
                        self.defs.insert(did, defn);
                        let mut sub = SUEntitiesRef::INVALID;
                        if unsafe { (self.api.SUComponentDefinitionGetEntities)(defn, &mut sub) }
                            == SU_ERROR_NONE
                            && sub.is_valid()
                        {
                            queue.push(sub);
                        }
                    }
                }
            }
            for inst in unsafe { self.get_instances(entities) } {
                let mut defn = SUComponentDefinitionRef::INVALID;
                if unsafe { (self.api.SUComponentInstanceGetDefinition)(inst, &mut defn) }
                    == SU_ERROR_NONE
                    && defn.is_valid()
                {
                    let def_ent = unsafe { (self.api.SUComponentDefinitionToEntity)(defn) };
                    let did = unsafe { self.api.entity_id(def_ent) };
                    if visited_defs.insert(did) {
                        self.defs.insert(did, defn);
                        let mut sub = SUEntitiesRef::INVALID;
                        if unsafe { (self.api.SUComponentDefinitionGetEntities)(defn, &mut sub) }
                            == SU_ERROR_NONE
                            && sub.is_valid()
                        {
                            queue.push(sub);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    unsafe fn get_faces(&self, entities: SUEntitiesRef) -> Vec<SUFaceRef> {
        let mut count = 0usize;
        if (self.api.SUEntitiesGetNumFaces)(entities, &mut count) != SU_ERROR_NONE || count == 0 {
            return Vec::new();
        }
        let mut out = vec![SUFaceRef::INVALID; count];
        let mut got = 0usize;
        if (self.api.SUEntitiesGetFaces)(entities, count, out.as_mut_ptr(), &mut got) != SU_ERROR_NONE
        {
            return Vec::new();
        }
        out.truncate(got);
        out
    }

    unsafe fn get_groups(&self, entities: SUEntitiesRef) -> Vec<SUGroupRef> {
        let mut count = 0usize;
        if (self.api.SUEntitiesGetNumGroups)(entities, &mut count) != SU_ERROR_NONE || count == 0 {
            return Vec::new();
        }
        let mut out = vec![SUGroupRef::INVALID; count];
        let mut got = 0usize;
        if (self.api.SUEntitiesGetGroups)(entities, count, out.as_mut_ptr(), &mut got)
            != SU_ERROR_NONE
        {
            return Vec::new();
        }
        out.truncate(got);
        out
    }

    unsafe fn get_instances(&self, entities: SUEntitiesRef) -> Vec<SUComponentInstanceRef> {
        let mut count = 0usize;
        if (self.api.SUEntitiesGetNumInstances)(entities, &mut count) != SU_ERROR_NONE || count == 0
        {
            return Vec::new();
        }
        let mut out = vec![SUComponentInstanceRef::INVALID; count];
        let mut got = 0usize;
        if (self.api.SUEntitiesGetInstances)(entities, count, out.as_mut_ptr(), &mut got)
            != SU_ERROR_NONE
        {
            return Vec::new();
        }
        out.truncate(got);
        out
    }

    fn get_mat_info(&mut self, mat: SUMaterialRef) -> Option<MatInfo> {
        if !mat.is_valid() {
            return None;
        }
        let key = mat.0 as usize;
        if let Some(hit) = self.mat_cache.get(&key) {
            return hit.clone();
        }
        let info = unsafe { self.api.material_info(mat) };
        self.mat_cache.insert(key, info.clone());
        info
    }

    fn append_face(
        &mut self,
        face: SUFaceRef,
        tr: Option<&[f64; 16]>,
        nmat: Option<&[f64; 9]>,
        mirrored: bool,
        inh_mat: Option<&MatInfo>,
        layer_name: &str,
        buckets: &mut BucketMap,
        root_tex_scale: Option<&TexScale>,
        local_def_mode: bool,
    ) {
        let (f_own, b_own) = unsafe {
            let mut fm = SUMaterialRef::INVALID;
            let _ = (self.api.SUFaceGetFrontMaterial)(face, &mut fm);
            let mut bm = SUMaterialRef::INVALID;
            let _ = (self.api.SUFaceGetBackMaterial)(face, &mut bm);
            (self.get_mat_info(fm), self.get_mat_info(bm))
        };

        let (front_name, front_tex, front_inherited): (String, Option<TexScale>, bool) =
            if let Some(fm) = f_own {
                (fm.name, fm.tex, false)
            } else if let Some(im) = inh_mat {
                (im.name.clone(), im.tex.clone(), true)
            } else if local_def_mode {
                (
                    INHERITED_MAT_TOKEN.to_string(),
                    root_tex_scale.cloned(),
                    true,
                )
            } else {
                (DEFAULT_MAT.to_string(), None, false)
            };

        let (back_name, back_tex, back_inherited): (String, Option<TexScale>, bool) =
            if let Some(bm) = b_own {
                (bm.name, bm.tex, false)
            } else if let Some(im) = inh_mat {
                (im.name.clone(), im.tex.clone(), true)
            } else if local_def_mode {
                (
                    INHERITED_MAT_TOKEN.to_string(),
                    root_tex_scale.cloned(),
                    true,
                )
            } else {
                (DEFAULT_MAT.to_string(), None, false)
            };

        let need_f_uv = front_tex.is_some();
        let need_b_uv = back_tex.is_some();

        let mut mesh = SUMeshHelperRef::INVALID;
        if unsafe { (self.api.SUMeshHelperCreate)(&mut mesh, face) } != SU_ERROR_NONE
            || !mesh.is_valid()
        {
            return;
        }
        let _guard = MeshGuard {
            api: self.api,
            mesh,
        };

        let mut num_tris = 0usize;
        let mut num_verts = 0usize;
        unsafe {
            if (self.api.SUMeshHelperGetNumTriangles)(mesh, &mut num_tris) != SU_ERROR_NONE
                || (self.api.SUMeshHelperGetNumVertices)(mesh, &mut num_verts) != SU_ERROR_NONE
            {
                return;
            }
        }
        if num_tris == 0 || num_verts == 0 {
            return;
        }

        let idx_cap = num_tris * 3;
        self.scratch.pts.resize(num_verts, SUPoint3D::default());
        self.scratch.norms.resize(num_verts, SUVector3D::default());
        self.scratch.indices.resize(idx_cap, 0);

        let mut got_pts = 0usize;
        let mut got_norms = 0usize;
        let mut got_idx = 0usize;
        unsafe {
            if (self.api.SUMeshHelperGetVertices)(
                mesh,
                num_verts,
                self.scratch.pts.as_mut_ptr(),
                &mut got_pts,
            ) != SU_ERROR_NONE
                || (self.api.SUMeshHelperGetNormals)(
                    mesh,
                    num_verts,
                    self.scratch.norms.as_mut_ptr(),
                    &mut got_norms,
                ) != SU_ERROR_NONE
                || (self.api.SUMeshHelperGetVertexIndices)(
                    mesh,
                    idx_cap,
                    self.scratch.indices.as_mut_ptr(),
                    &mut got_idx,
                ) != SU_ERROR_NONE
            {
                return;
            }
        }

        let valid_verts = got_pts.min(got_norms).min(num_verts);
        let valid_tris = (got_idx / 3).min(num_tris);
        if valid_verts == 0 || valid_tris == 0 {
            return;
        }

        let mut got_fstq = 0usize;
        if need_f_uv {
            self.scratch
                .front_stq
                .resize(num_verts, SUPoint3D::default());
            unsafe {
                if (self.api.SUMeshHelperGetFrontSTQCoords)(
                    mesh,
                    num_verts,
                    self.scratch.front_stq.as_mut_ptr(),
                    &mut got_fstq,
                ) != SU_ERROR_NONE
                {
                    got_fstq = 0;
                }
            }
        }
        let mut got_bstq = 0usize;
        if need_b_uv {
            self.scratch
                .back_stq
                .resize(num_verts, SUPoint3D::default());
            unsafe {
                if (self.api.SUMeshHelperGetBackSTQCoords)(
                    mesh,
                    num_verts,
                    self.scratch.back_stq.as_mut_ptr(),
                    &mut got_bstq,
                ) != SU_ERROR_NONE
                {
                    got_bstq = 0;
                }
            }
        }

        let same_mat = front_name == back_name;
        if same_mat && !need_f_uv && !need_b_uv {
            Self::emit_side_from_scratch(
                &mut self.scratch,
                valid_verts,
                valid_tris,
                tr,
                nmat,
                mirrored,
                true,
                front_tex.as_ref(),
                front_inherited,
                got_fstq,
                &front_name,
                layer_name,
                "both",
                buckets,
            );
        } else {
            Self::emit_side_from_scratch(
                &mut self.scratch,
                valid_verts,
                valid_tris,
                tr,
                nmat,
                mirrored,
                true,
                front_tex.as_ref(),
                front_inherited,
                got_fstq,
                &front_name,
                layer_name,
                "front",
                buckets,
            );
            Self::emit_side_from_scratch(
                &mut self.scratch,
                valid_verts,
                valid_tris,
                tr,
                nmat,
                mirrored,
                false,
                back_tex.as_ref(),
                back_inherited,
                got_bstq,
                &back_name,
                layer_name,
                "back",
                buckets,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_side_from_scratch(
        scratch: &mut ScratchBuffers,
        valid_verts: usize,
        valid_tris: usize,
        tr: Option<&[f64; 16]>,
        nmat: Option<&[f64; 9]>,
        mirrored: bool,
        is_front: bool,
        tex_scale: Option<&TexScale>,
        mat_inherited: bool,
        stq_count: usize,
        mat_name: &str,
        layer_name: &str,
        cull: &'static str,
        buckets: &mut BucketMap,
    ) {
        let bucket = buckets
            .entry((mat_name.to_string(), layer_name.to_string(), cull))
            .or_default();

        let flip_winding = mirrored ^ (!is_front);
        let normal_sign = if flip_winding { -1.0 } else { 1.0 };

        scratch.c_pos.clear();
        scratch.c_pos.resize(valid_verts, None);
        scratch.c_norm.clear();
        scratch.c_norm.resize(valid_verts, None);
        scratch.c_uv.clear();
        scratch.c_uv.resize(valid_verts, None);

        let stq_slice = if is_front {
            &scratch.front_stq[..stq_count.min(scratch.front_stq.len())]
        } else {
            &scratch.back_stq[..stq_count.min(scratch.back_stq.len())]
        };

        for tri in 0..valid_tris {
            let base = tri * 3;
            let i0 = scratch.indices[base];
            let mut i1 = scratch.indices[base + 1];
            let mut i2 = scratch.indices[base + 2];
            if i0 >= valid_verts || i1 >= valid_verts || i2 >= valid_verts {
                continue;
            }
            if flip_winding {
                std::mem::swap(&mut i1, &mut i2);
            }
            for &vi in &[i0, i1, i2] {
                let p = match scratch.c_pos[vi] {
                    Some(v) => v,
                    None => {
                        let v = transform_point_m(tr, scratch.pts[vi]);
                        scratch.c_pos[vi] = Some(v);
                        v
                    }
                };
                bucket.positions.extend_from_slice(&p);

                let n = match scratch.c_norm[vi] {
                    Some(v) => v,
                    None => {
                        let v = transform_normal(nmat, normal_sign, scratch.norms[vi]);
                        scratch.c_norm[vi] = Some(v);
                        v
                    }
                };
                bucket.normals.extend_from_slice(&n);

                if let Some(ts) = tex_scale {
                    let uv = match scratch.c_uv[vi] {
                        Some(v) => v,
                        None => {
                            let stq = stq_slice.get(vi).copied().unwrap_or_default();
                            let v = compute_stq_uv(stq, mat_inherited, Some(ts));
                            scratch.c_uv[vi] = Some(v);
                            v
                        }
                    };
                    bucket.uvs.extend_from_slice(&uv);
                } else {
                    bucket.uvs.extend_from_slice(&[0.0, 0.0]);
                }
            }
        }
    }

    pub fn extract_definition_wire(
        &mut self,
        def_id: i32,
        dkey: &str,
        rev: u64,
        inh_tex: Option<TexScale>,
        edit_inv: Option<[f64; 16]>,
    ) -> Result<Vec<u8>, String> {
        let Some(&defn) = self.defs.get(&def_id) else {
            return Err(format!("Unknown SketchUp definition ID {def_id}"));
        };
        let mut entities = SUEntitiesRef::INVALID;
        if unsafe { (self.api.SUComponentDefinitionGetEntities)(defn, &mut entities) }
            != SU_ERROR_NONE
            || !entities.is_valid()
        {
            return Err("SUComponentDefinitionGetEntities failed".to_string());
        }

        let tr_ref = edit_inv.as_ref().filter(|m| !is_identity_mat4(m));
        let nmat = tr_ref.map(normal_matrix_3x3);
        let mirrored = tr_ref.map(|m| determinant3(m) < 0.0).unwrap_or(false);

        let faces = unsafe { self.get_faces(entities) };
        let mut buckets = BucketMap::new();
        for face in faces {
            let de = unsafe { (self.api.SUFaceToDrawingElement)(face) };
            if unsafe { self.api.drawing_element_hidden(de) } {
                continue;
            }
            let lname = unsafe {
                self.api
                    .drawing_element_layer_name(de, self.default_layer_id, INHERITED_LAYER_TOKEN)
            };
            self.append_face(
                face,
                tr_ref,
                nmat.as_ref(),
                mirrored,
                None,
                &lname,
                &mut buckets,
                inh_tex.as_ref(),
                true,
            );
        }

        let mut wire = WireBuilder::default();
        wire.push_def_buckets(dkey, rev, &buckets);
        Ok(wire.buf)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extract_baked_node_wire(
        &mut self,
        def_id: i32,
        node_key: &str,
        name: &str,
        is_group: bool,
        job_tr: [f64; 16],
        inh_mat_name: Option<&str>,
        inh_tex: Option<TexScale>,
        inh_layer: &str,
    ) -> Result<Vec<u8>, String> {
        let Some(&defn) = self.defs.get(&def_id) else {
            return Err(format!("Unknown SketchUp definition ID {def_id}"));
        };
        let mut entities = SUEntitiesRef::INVALID;
        if unsafe { (self.api.SUComponentDefinitionGetEntities)(defn, &mut entities) }
            != SU_ERROR_NONE
            || !entities.is_valid()
        {
            return Err("SUComponentDefinitionGetEntities failed".to_string());
        }

        let tr_ref = (!is_identity_mat4(&job_tr)).then_some(&job_tr);
        let nmat = tr_ref.map(normal_matrix_3x3);
        let mirrored = tr_ref.map(|m| determinant3(m) < 0.0).unwrap_or(false);
        let inh_mat_info = inh_mat_name.filter(|s| !s.is_empty()).map(|s| MatInfo {
            mat_ptr: 0,
            name: s.to_string(),
            tex: inh_tex,
        });

        let faces = unsafe { self.get_faces(entities) };
        let mut buckets = BucketMap::new();
        for face in faces {
            let de = unsafe { (self.api.SUFaceToDrawingElement)(face) };
            if unsafe { self.api.drawing_element_hidden(de) } {
                continue;
            }
            let lname = unsafe {
                self.api
                    .drawing_element_layer_name(de, self.default_layer_id, inh_layer)
            };
            self.append_face(
                face,
                tr_ref,
                nmat.as_ref(),
                mirrored,
                inh_mat_info.as_ref(),
                &lname,
                &mut buckets,
                None,
                false,
            );
        }

        let mut wire = WireBuilder::default();
        wire.push_node_buckets(node_key, name, is_group, &IDENTITY_MAT4_F32, &buckets);
        Ok(wire.buf)
    }

    pub fn extract_loose_faces_wire(&mut self) -> Result<Vec<u8>, String> {
        let mut entities = SUEntitiesRef::INVALID;
        if unsafe { (self.api.SUModelGetEntities)(self.model, &mut entities) } != SU_ERROR_NONE
            || !entities.is_valid()
        {
            return Err("SUModelGetEntities failed".to_string());
        }
        let faces = unsafe { self.get_faces(entities) };
        let mut buckets = BucketMap::new();
        for face in faces {
            let de = unsafe { (self.api.SUFaceToDrawingElement)(face) };
            if unsafe { self.api.drawing_element_hidden(de) } {
                continue;
            }
            let lname = unsafe {
                self.api
                    .drawing_element_layer_name(de, self.default_layer_id, DEFAULT_LAYER)
            };
            self.append_face(
                face,
                None,
                None,
                false,
                None,
                &lname,
                &mut buckets,
                None,
                false,
            );
        }

        let mut wire = WireBuilder::default();
        wire.push_node_buckets(
            LOOSE_NODE_KEY,
            "Loose Geometry",
            false,
            &IDENTITY_MAT4_F32,
            &buckets,
        );
        Ok(wire.buf)
    }

    unsafe fn entity_uid(&self, ent: SUEntityRef) -> String {
        let pid = self.api.entity_persistent_id(ent);
        if pid != 0 {
            format!("p{pid}")
        } else {
            let eid = self.api.entity_id(ent);
            format!("e{eid}")
        }
    }

    unsafe fn def_info(
        &self,
        defn: SUComponentDefinitionRef,
    ) -> (i32, i64, String) {
        let ent = (self.api.SUComponentDefinitionToEntity)(defn);
        let did = self.api.entity_id(ent);
        let pid = self.api.entity_persistent_id(ent);
        let name = self
            .api
            .read_su_string(|s| (self.api.SUComponentDefinitionGetName)(defn, s));
        (did, pid, name)
    }
}

enum SyncTask {
    Def {
        did: i32,
        dkey: String,
        inh_tex: Option<TexScale>,
    },
    Instance {
        node_key: String,
        dkey: String,
        name: String,
        is_group: bool,
        skp_matrix: [f32; 16],
        inh_mat_name: Option<String>,
        inh_layer: String,
        hidden: bool,
    },
    NodeClearOnly {
        node_key: String,
        name: String,
        is_group: bool,
        skp_matrix: [f32; 16],
    },
    BakedNode {
        did: i32,
        node_key: String,
        name: String,
        is_group: bool,
        job_tr: [f64; 16],
        inh_mat_name: Option<String>,
        inh_tex: Option<TexScale>,
        inh_layer: String,
        hidden: bool,
    },
    LooseFaces,
}

pub struct FullSyncStream {
    session: BridgeSession,
    active_def_id: i32,
    edit_inv: Option<[f64; 16]>,
    tasks: std::collections::VecDeque<SyncTask>,
}

impl FullSyncStream {
    pub fn begin(active_def_id: i32, edit_inv: Option<[f64; 16]>) -> Result<Self, String> {
        let mut session = BridgeSession::new_active()?;
        let mut root_entities = SUEntitiesRef::INVALID;
        if unsafe { (session.api.SUModelGetEntities)(session.model, &mut root_entities) }
            != SU_ERROR_NONE
            || !root_entities.is_valid()
        {
            return Err("SUModelGetEntities failed".to_string());
        }

        let mut tasks = std::collections::VecDeque::new();
        let mut queued_defs = HashSet::new();
        let mut has_loose_faces = false;

        let root_faces = unsafe { session.get_faces(root_entities) };
        if !root_faces.is_empty() {
            has_loose_faces = true;
        }

        let mut inst_tasks = Vec::new();
        let mut stack: Vec<(
            bool,
            Option<SUGroupRef>,
            Option<SUComponentInstanceRef>,
            String,
            [f64; 16],
            Option<MatInfo>,
            String,
            bool,
        )> = Vec::new();

        for g in unsafe { session.get_groups(root_entities) }.into_iter().rev() {
            stack.push((
                true,
                Some(g),
                None,
                String::new(),
                IDENTITY_MAT4,
                None,
                DEFAULT_LAYER.to_string(),
                false,
            ));
        }
        for inst in unsafe { session.get_instances(root_entities) }
            .into_iter()
            .rev()
        {
            stack.push((
                false,
                None,
                Some(inst),
                String::new(),
                IDENTITY_MAT4,
                None,
                DEFAULT_LAYER.to_string(),
                false,
            ));
        }

        while let Some((
            is_group,
            g_opt,
            i_opt,
            parent_key,
            parent_world_tr,
            parent_inh_mat,
            parent_inh_layer,
            parent_hidden,
        )) = stack.pop()
        {
            let (ent, de, defn, mut local_tr, raw_name) = if is_group {
                let g = g_opt.unwrap();
                let de = unsafe { (session.api.SUGroupToDrawingElement)(g) };
                let ent = unsafe { (session.api.SUGroupToEntity)(g) };
                let mut defn = SUComponentDefinitionRef::INVALID;
                let _ = unsafe { (session.api.SUGroupGetDefinition)(g, &mut defn) };
                let mut tr = SUTransformation::default();
                let _ = unsafe { (session.api.SUGroupGetTransform)(g, &mut tr) };
                let name = unsafe {
                    session
                        .api
                        .read_su_string(|s| (session.api.SUGroupGetName)(g, s))
                };
                (ent, de, defn, tr.values, name)
            } else {
                let inst = i_opt.unwrap();
                let de = unsafe { (session.api.SUComponentInstanceToDrawingElement)(inst) };
                let ent = unsafe { (session.api.SUComponentInstanceToEntity)(inst) };
                let mut defn = SUComponentDefinitionRef::INVALID;
                let _ = unsafe { (session.api.SUComponentInstanceGetDefinition)(inst, &mut defn) };
                let mut tr = SUTransformation::default();
                let _ = unsafe { (session.api.SUComponentInstanceGetTransform)(inst, &mut tr) };
                let name = unsafe {
                    session
                        .api
                        .read_su_string(|s| (session.api.SUComponentInstanceGetName)(inst, s))
                };
                (ent, de, defn, tr.values, name)
            };

            if !defn.is_valid() || session.is_light_entity(ent, defn) {
                continue;
            }

            if active_def_id > 0 {
                if let Some(inv) = edit_inv.as_ref() {
                    // Note: parent check is approximated; entities inside active_edit match ruby active_def.
                    let _ = &mut local_tr;
                    let _ = inv;
                }
            }

            let world_tr = if is_identity_mat4(&parent_world_tr) {
                local_tr
            } else {
                mul_mat4(&parent_world_tr, &local_tr)
            };

            let uid = unsafe { session.entity_uid(ent) };
            let node_key = if parent_key.is_empty() {
                uid
            } else {
                format!("{parent_key}/{uid}")
            };

            let own_mat = unsafe {
                let mut m = SUMaterialRef::INVALID;
                let _ = (session.api.SUDrawingElementGetMaterial)(de, &mut m);
                session.get_mat_info(m)
            };
            let inh_mat = own_mat.or(parent_inh_mat);
            let inh_layer = unsafe {
                session.api.drawing_element_layer_name(
                    de,
                    session.default_layer_id,
                    &parent_inh_layer,
                )
            };
            let own_hidden = unsafe { session.api.drawing_element_hidden(de) };
            let eff_hidden = parent_hidden || own_hidden;
            let (did, def_pid, def_name) = unsafe { session.def_info(defn) };
            let eid = unsafe { session.api.entity_id(ent) };

            let display_name = if !raw_name.trim().is_empty() {
                raw_name.trim().to_string()
            } else if !is_group && !def_name.trim().is_empty() {
                def_name.trim().to_string()
            } else if is_group {
                format!("Group #{eid}")
            } else {
                format!("Component #{eid}")
            };

            let mut def_entities = SUEntitiesRef::INVALID;
            let _ = unsafe { (session.api.SUComponentDefinitionGetEntities)(defn, &mut def_entities) };
            let has_faces = if def_entities.is_valid() {
                let mut fc = 0usize;
                unsafe {
                    let _ = (session.api.SUEntitiesGetNumFaces)(def_entities, &mut fc);
                }
                fc > 0
            } else {
                false
            };

            let used_local = clean_trs(&world_tr);
            let inh_tex = inh_mat.as_ref().and_then(|m| m.tex.clone());
            let inh_mat_name = inh_mat.as_ref().map(|m| m.name.clone()).filter(|s| !s.is_empty());

            if has_faces {
                if used_local {
                    let dkey = def_key_from_parts(def_pid, did, inh_tex.as_ref());
                    if queued_defs.insert(dkey.clone()) {
                        tasks.push_back(SyncTask::Def {
                            did,
                            dkey: dkey.clone(),
                            inh_tex: inh_tex.clone(),
                        });
                    }
                    inst_tasks.push(SyncTask::Instance {
                        node_key: node_key.clone(),
                        dkey,
                        name: display_name,
                        is_group,
                        skp_matrix: skp_matrix_meters(&world_tr),
                        inh_mat_name,
                        inh_layer: inh_layer.clone(),
                        hidden: eff_hidden,
                    });
                } else {
                    let job_tr = if did == active_def_id {
                        if let Some(inv) = edit_inv.as_ref() {
                            mul_mat4(&world_tr, inv)
                        } else {
                            world_tr
                        }
                    } else {
                        world_tr
                    };
                    inst_tasks.push(SyncTask::BakedNode {
                        did,
                        node_key: node_key.clone(),
                        name: display_name,
                        is_group,
                        job_tr,
                        inh_mat_name,
                        inh_tex,
                        inh_layer: inh_layer.clone(),
                        hidden: eff_hidden,
                    });
                }
            } else {
                inst_tasks.push(SyncTask::NodeClearOnly {
                    node_key: node_key.clone(),
                    name: display_name,
                    is_group,
                    skp_matrix: skp_matrix_meters(&world_tr),
                });
            }

            if def_entities.is_valid() {
                for g in unsafe { session.get_groups(def_entities) }.into_iter().rev() {
                    stack.push((
                        true,
                        Some(g),
                        None,
                        node_key.clone(),
                        world_tr,
                        inh_mat.clone(),
                        inh_layer.clone(),
                        eff_hidden,
                    ));
                }
                for cinst in unsafe { session.get_instances(def_entities) }
                    .into_iter()
                    .rev()
                {
                    stack.push((
                        false,
                        None,
                        Some(cinst),
                        node_key.clone(),
                        world_tr,
                        inh_mat.clone(),
                        inh_layer.clone(),
                        eff_hidden,
                    ));
                }
            }
        }

        for t in inst_tasks {
            tasks.push_back(t);
        }
        if has_loose_faces {
            tasks.push_back(SyncTask::LooseFaces);
        }

        Ok(Self {
            session,
            active_def_id,
            edit_inv,
            tasks,
        })
    }

    pub fn pump_chunk(&mut self, budget_ms: u32) -> Result<(Vec<u8>, bool), String> {
        let mut out = Vec::new();
        let start = Instant::now();
        let budget = Duration::from_millis(budget_ms.max(1) as u64);

        while let Some(task) = self.tasks.pop_front() {
            match task {
                SyncTask::Def { did, dkey, inh_tex } => {
                    let einv = if did == self.active_def_id {
                        self.edit_inv
                    } else {
                        None
                    };
                    let bytes = self.session.extract_definition_wire(
                        did,
                        &dkey,
                        1,
                        inh_tex,
                        einv,
                    )?;
                    out.extend_from_slice(&bytes);
                }
                SyncTask::Instance {
                    node_key,
                    dkey,
                    name,
                    is_group,
                    skp_matrix,
                    inh_mat_name,
                    inh_layer,
                    hidden,
                } => {
                    let mut wb = WireBuilder::default();
                    wb.push_json_line(&json!({
                        "type": "instance_upsert",
                        "node_key": node_key,
                        "def_key": dkey,
                        "rev": 1,
                        "name": name,
                        "is_group": is_group,
                        "skp_matrix": skp_matrix,
                        "inherited_mat": inh_mat_name,
                        "inherited_layer": inh_layer,
                        "hidden": hidden,
                    }));
                    out.extend_from_slice(&wb.buf);
                }
                SyncTask::NodeClearOnly {
                    node_key,
                    name,
                    is_group,
                    skp_matrix,
                } => {
                    let mut wb = WireBuilder::default();
                    wb.push_json_line(&json!({
                        "type": "node_clear",
                        "node_key": node_key,
                        "name": name,
                        "is_group": is_group,
                        "skp_matrix": skp_matrix,
                    }));
                    out.extend_from_slice(&wb.buf);
                }
                SyncTask::BakedNode {
                    did,
                    node_key,
                    name,
                    is_group,
                    job_tr,
                    inh_mat_name,
                    inh_tex,
                    inh_layer,
                    hidden,
                } => {
                    if hidden {
                        let mut wb = WireBuilder::default();
                        wb.push_json_line(&json!({
                            "type": "node_clear",
                            "node_key": node_key,
                            "name": name,
                            "is_group": is_group,
                            "skp_matrix": IDENTITY_MAT4_F32,
                        }));
                        out.extend_from_slice(&wb.buf);
                    } else {
                        let bytes = self.session.extract_baked_node_wire(
                            did,
                            &node_key,
                            &name,
                            is_group,
                            job_tr,
                            inh_mat_name.as_deref(),
                            inh_tex,
                            &inh_layer,
                        )?;
                        out.extend_from_slice(&bytes);
                    }
                }
                SyncTask::LooseFaces => {
                    let bytes = self.session.extract_loose_faces_wire()?;
                    out.extend_from_slice(&bytes);
                }
            }

            if !out.is_empty() && start.elapsed() >= budget {
                break;
            }
        }

        let done = self.tasks.is_empty();
        Ok((out, !done))
    }
}
