//! Native `.skp` import via `skpwright` (clean-room reader, no Trimble SDK).
//!
//! Reads a SketchUp file directly — geometry, materials (solid + textured),
//! embedded texture images with per-face UVs, component/group hierarchy with
//! world transforms, layer visibility, and hidden flags — and flattens it
//! into an `arunika_core::Scene` (millimetres, same convention as OBJ).
//!
//! What it maps, v0.2:
//! - Geometry: `Model::scene()` nodes -> runs -> faces, triangulated
//!   with ear clipping (a fan breaks concave faces — see `triangulate_ring`).
//!   Front and back materials are emitted as separate triangles so both
//!   sides of a SketchUp face show their own material.
//! - Materials: solid `rgba` / textured `avg_rgba` + `opacity`; textured
//!   materials keep their embedded PNG/JPEG bytes in `Scene::textures`
//!   and their UVs come from the face's `uv_xform` (§4v).
//! - Emissive: SketchUp has no emissive property, so materials whose name
//!   contains "emissive", "neon" or "lampu" are treated as lamps
//!   (emission = albedo x4). Name your lamp materials that way.
//! - Hidden nodes/faces and hidden layers are skipped (WYSIWYG).
//! - Mirrored instances (negative-determinant transforms) get their
//!   winding flipped so faces stay front-facing.
//!
//! Faces with holes are triangulated by bridging each hole into the
//! outer ring (`triangulate_with_holes`); only unbridgeable holes skip
//! the face (counted). The sun comes from the file's `ShadowInfo`
//! (date/time + geolocation + model north) via
//! `arunika_core::sun_position`, so the viewer lights the model the
//! way SketchUp does. PBR is mapped too: a material's `mat:pbrMR`
//! block (`PbrMaterial`) sets its roughness/metallic factors and its
//! metal/rough/normal/occlusion maps (see `apply_pbr`); a block with
//! only default values (workflow 0, factors 1.0, no maps — all 8 on
//! SD-02) leaves the name heuristic in charge. Not yet mapped
//! (v0.2.x): SketchUp scenes/cameras, section planes,
//! dimensions/texts. The offline path tracer does not sample textures
//! yet — UVs are stored for the viewer.

use arunika_core::{sun_position, CameraView, ColorizeMode, CullMode, Material, MaterialKind, NodeInfo, Scene, SceneView, SunInfo, Texture, Triangle, Vec3};
use skpwright::{LayerFolder, Material as SkpMaterial, Model, Node, Side};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Metres (what `.skp` stores) -> millimetres (Scene convention).
const M_TO_MM: f64 = 1000.0;

/// Coplanar-face dedup — ENABLED 2026-11-24 22:52 at the request of
/// user ("nyalakan dedup — aturan sketchup yang terakhir dibuat yang
/// tampil"): two faces on exactly the same plane (z-fight, flickering
/// texture) — the one created LATER in SketchUp is the one
/// kept (that is the one SketchUp displays). Previously PARKED
/// 2026-11-24 17:15 ("double texture mungkin sulit, skip dulu");
/// the code is already verified on the bench (TV.skp: exactly 1 face
/// removed; SD-02: 66 solid faces).
const DEDUP_COPLANAR_FACES: bool = true;

#[derive(Default)]
struct Stats {
    nodes: usize,
    faces: usize,
    holes_skipped: usize,
    hidden_skipped: usize,
    dedup_skipped: usize,
    global_dedup_skipped: usize,
    coplanar_offset_applied: usize,
    hidden_by_folder: HashSet<String>,
}

fn preorder_layer_folders<'a>(folders: &'a [LayerFolder], out: &mut Vec<&'a LayerFolder>) {
    for f in folders {
        out.push(f);
        preorder_layer_folders(&f.folders, out);
    }
}

fn collect_hidden_folder_layers(
    folders: &[LayerFolder],
    layers: &[skpwright::Layer],
    inherited_hidden: bool,
    force_collect: bool,
    out: &mut HashSet<String>,
) {
    for f in folders {
        let is_hidden = inherited_hidden || f.hidden;
        if force_collect || is_hidden {
            for &li in &f.layers {
                if let Some(layer) = layers.get(li) {
                    out.insert(layer.name.clone());
                }
            }
        }
        collect_hidden_folder_layers(&f.folders, layers, is_hidden, force_collect, out);
    }
}

/// Metadata for one side of a face already emitted into `scene.triangles`
/// for the cross-node/group/component/image coplanar resolver.
#[derive(Clone, Debug)]
struct EmittedFace {
    /// Unique ID per SketchUp face (front & back of the same face
    /// share a UID so they never discard / shift each other).
    source_face_uid: usize,
    tri_start: usize,
    tri_end: usize,
#[allow(dead_code)]
    mat_idx: usize,
    layer_idx: usize,
    /// Canonical plane normal (first nonzero component > 0).
    plane_n: [f32; 3],
    /// Plane offset `plane_n . p0` (mm).
    plane_d: f32,
    /// Normal facing out of this side (from the triangle winding).
    facing_n: Vec3,
    ax: (usize, usize),
    lo: [f32; 2],
    hi: [f32; 2],
    aabb_area: f32,
    tri_area: f32,
    is_opaque: bool,
    is_single_sided: bool,
    maybe_alpha_png: bool,
}

/// Load a native SketchUp `.skp` file into a `Scene`.
pub fn load_skp(path: &Path) -> Result<Scene, String> {
    let model = Model::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut scene = Scene::new();
    let default_mat = scene.add_material(Material::diffuse(Vec3::splat(0.8)));
    let mut cache: HashMap<u16, usize> = HashMap::new();
    // One-sided variant (slot, front?) — see `side_variant`.
    let mut side_cache: HashMap<(u16, bool), usize> = HashMap::new();
    let mut stats = Stats::default();
    collect_hidden_folder_layers(
        &model.features.layer_folders,
        &model.layers,
        false,
        false,
        &mut stats.hidden_by_folder,
    );
    let mut layer_counts: HashMap<String, usize> = HashMap::new();
    // Layer names in first-seen order: triangles store their layer as
    // an index into this list while loading (the final `scene.layers`
    // is sorted by count below, so the indices are remapped after).
    let mut layer_names: Vec<String> = Vec::new();
    let mut emitted_faces: Vec<EmittedFace> = Vec::new();
    let mut next_face_uid: usize = 0;
    for node in model.scene() {
        let top = register_top_node(&mut scene, &node);
        walk_node(
            &model,
            &node,
            &mut scene,
            default_mat,
            &mut cache,
            &mut side_cache,
            &mut stats,
            &mut layer_counts,
            &mut layer_names,
            top,
            &mut emitted_faces,
            &mut next_face_uid,
        );
    }
    // Global cross-node/group/component/image resolver: the surface
    // created LAST always wins (drop identical duplicates that are
    // older, or lift 0.5 mm forward along the normal for
    // partial overlap / alpha PNGs to stay free of z-fighting).
    resolve_global_coplanar_faces(&mut scene, &emitted_faces, &mut stats);

    // Recompute the per-layer triangle counts from the final scene.triangles
    // so the layer counts always match exactly after the global dedup.
    let mut counts_by_idx = vec![0usize; layer_names.len()];
    for tri in &scene.triangles {
        if let Some(c) = counts_by_idx.get_mut(tri.layer) {
            *c += 1;
        }
    }
    let mut layers_with_old: Vec<(String, usize, usize)> = layer_names
        .iter()
        .enumerate()
        .filter_map(|(old_idx, name)| {
            let c = counts_by_idx[old_idx];
            if c > 0 { Some((name.clone(), c, old_idx)) } else { None }
        })
        .collect();
    layers_with_old.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut inv = vec![0usize; layer_names.len()];
    for (new_idx, (_, _, old_idx)) in layers_with_old.iter().enumerate() {
        inv[*old_idx] = new_idx;
    }
    for tri in &mut scene.triangles {
        tri.layer = inv[tri.layer];
    }
    scene.layers = layers_with_old
        .into_iter()
        .map(|(name, count, _)| (name, count))
        .collect();
    // Sun from the file's ShadowInfo (date/time + geolocation +
    // model north): the viewer lights the model the way SketchUp
    // does, instead of its default sun. A file without a ShadowInfo
    // time keeps `sun: None`. (`displayed` is ignored on purpose —
    // it only says whether SketchUp draws shadows in its own viewport,
    // not whether the sun exists.)
    if let Some(sh) = &model.shadows {
        if sh.time > 0 {
            scene.sun = Some(sun_from_shadow_info(sh));
        }
    }
    // SketchUp scenes (name + camera + hidden layers): the viewer
    // lists them in the tree and applies a scene camera when it is
    // clicked; the active scene is applied when the model is opened.
    let mut preorder_folders = Vec::new();
    preorder_layer_folders(&model.features.layer_folders, &mut preorder_folders);
    for (scene_idx, s) in model.scenes.iter().enumerate() {
        let mut hidden_layers: Vec<String> = s
            .hidden_layers
            .iter()
            .filter_map(|&i| model.layers.get(i).map(|l| l.name.clone()))
            .collect();
        if let Some((_, extras)) = model.features.scene_pages.iter().find(|(idx, _)| *idx == scene_idx) {
            let mut folder_hidden = HashSet::new();
            for &fi in &extras.hidden_layer_folders {
                if let Some(f) = preorder_folders.get(fi) {
                    for &li in &f.layers {
                        if let Some(layer) = model.layers.get(li) {
                            folder_hidden.insert(layer.name.clone());
                        }
                    }
                    collect_hidden_folder_layers(
                        &f.folders,
                        &model.layers,
                        true,
                        true,
                        &mut folder_hidden,
                    );
                }
            }
            for lname in folder_hidden {
                if !hidden_layers.contains(&lname) {
                    hidden_layers.push(lname);
                }
            }
        }
        scene.scenes.push(SceneView {
            name: s.name.clone(),
            camera: s.camera.as_ref().map(camera_view_from_skp),
            hidden_layers,
            sun: None,
        });
    }
    scene.selected_scene = model.selected_scene.filter(|&i| i < scene.scenes.len());
    scene.current_camera = model.camera.as_ref().map(camera_view_from_skp);
    if scene.triangles.is_empty() {
        return Err(format!("{}: no triangles found (empty model or everything hidden?)", path.display()));
    }
    if stats.holes_skipped > 0
        || stats.hidden_skipped > 0
        || stats.dedup_skipped > 0
        || stats.global_dedup_skipped > 0
        || stats.coplanar_offset_applied > 0
    {
        eprintln!(
            "skp note: skipped {} faces with holes, {} hidden faces/nodes, {} local + {} global coplanar duplicates, offset {} overlapping faces",
            stats.holes_skipped,
            stats.hidden_skipped,
            stats.dedup_skipped,
            stats.global_dedup_skipped,
            stats.coplanar_offset_applied
        );
    }
    eprintln!(
        "skp: {} nodes, {} faces -> {} triangles, {} materials, {} textures, {} scenes, {} objects",
        stats.nodes,
        stats.faces,
        scene.triangles.len(),
        scene.materials.len(),
        scene.textures.len(),
        scene.scenes.len(),
        scene.nodes.len()
    );
    Ok(scene)
}

/// Register one top-level node as an object (`Scene::nodes`)
/// and return its index. The name comes from the definition ("Sofa",
/// "Component#47"); without a name -> "Group"/"Component"; duplicates
/// are numbered ("Group", "Group #2") so names are unique per file.
fn register_top_node(scene: &mut Scene, node: &Node) -> usize {
    let is_group = node.is_group.unwrap_or(false);
    let base = node.definition.clone().unwrap_or_else(|| {
        if is_group { "Group".to_string() } else { "Component".to_string() }
    });
    let mut name = base.clone();
    let mut n = 2;
    while scene.nodes.iter().any(|x| x.name == name) {
        name = format!("{base} #{n}");
        n += 1;
    }
    scene.nodes.push(NodeInfo { name, is_group });
    scene.nodes.len() - 1
}

/// Camera skpwright (meter, Z-up) -> `CameraView` core.
fn camera_view_from_skp(c: &skpwright::Camera) -> CameraView {
    CameraView {
        eye: Vec3::new(c.eye_m[0] as f32, c.eye_m[1] as f32, c.eye_m[2] as f32),
        target: Vec3::new(c.target_m[0] as f32, c.target_m[1] as f32, c.target_m[2] as f32),
        fov_deg: c.fov_deg as f32,
        perspective: c.perspective,
        two_point: c.two_point_perspective,
        parallel_height_m: c.parallel_height_m as f32,
    }
}

/// Sun direction + display data from a SketchUp ShadowInfo.
/// `sun_position` gives azimuth (clockwise from true north) and
/// elevation in the true-north frame; the file's north vector rotates
/// that frame into model space (default north is SketchUp +Y, so an
/// unrotated model needs no rotation). The local clock time is UTC +
/// the file's timezone offset.
fn sun_from_shadow_info(sh: &skpwright::ShadowInfo) -> SunInfo {
    let (az_deg, el_deg) = sun_position(sh.latitude, sh.longitude, sh.time as u64);
    let north = {
        let n = Vec3::new(sh.north[0] as f32, sh.north[1] as f32, sh.north[2] as f32);
        if n.length_squared() > 1e-6 {
            n.normalize()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        }
    };
    // East in model space: north rotated -90° about Z (viewed from
    // above, +X right, +Y up): (x, y) -> (y, -x).
    let east = Vec3::new(north.y, -north.x, 0.0).normalize();
    let up = Vec3::new(0.0, 0.0, 1.0);
    let az = (az_deg as f32).to_radians();
    let el = (el_deg as f32).to_radians();
    let direction = east * (az.sin() * el.cos())
        + north * (az.cos() * el.cos())
        + up * el.sin();
    let local_unix = (sh.time as f64 + sh.tz_offset_h * 3600.0).max(0.0) as u64;
    let (year, month, day, hour, minute, _) = arunika_core::civil_from_unix(local_unix);
    SunInfo {
        direction: direction.normalize(),
        year,
        month,
        day,
        hour,
        minute,
        city: sh.city.clone(),
        latitude: sh.latitude,
        longitude: sh.longitude,
        north_deg: north.x.atan2(north.y).to_degrees(),
        below_horizon: el_deg < 0.0,
    }
}

fn walk_node(
    model: &Model,
    node: &Node,
    scene: &mut Scene,
    default_mat: usize,
    cache: &mut HashMap<u16, usize>,
    side_cache: &mut HashMap<(u16, bool), usize>,
    stats: &mut Stats,
    layer_counts: &mut HashMap<String, usize>,
    layer_names: &mut Vec<String>,
    // Index of the top-level object (`Scene::nodes`) that owns this subtree —
    // passed down as-is to the children, so every triangle under
    // one Group/Component root carries the same index.
    top_node: usize,
    emitted_faces: &mut Vec<EmittedFace>,
    next_face_uid: &mut usize,
) {
    if node.hidden {
        stats.hidden_skipped += 1;
        return;
    }
    if node.layer != 0 {
        if let Some(layer) = model.layer_of(node.layer) {
            if !layer.visible || stats.hidden_by_folder.contains(&layer.name) {
                stats.hidden_skipped += 1;
                return;
            }
        }
    }
    stats.nodes += 1;
    if let Some(run_idx) = node.run {
        if let Some(run) = model.geometry.get(run_idx) {
            emit_run(model, node, &run.mesh, scene, default_mat, cache, side_cache, stats, layer_counts, layer_names, top_node, emitted_faces, next_face_uid);
            emit_images(model, node, run, scene, default_mat, cache, side_cache, stats, layer_counts, layer_names, top_node, emitted_faces, next_face_uid);
        }
    }
    for child in &node.children {
        walk_node(model, child, scene, default_mat, cache, side_cache, stats, layer_counts, layer_names, top_node, emitted_faces, next_face_uid);
    }
}

/// The 13-f64 transform as a row-major 4×4 (copied from skpwright's
/// private `mat_of`: t[0..9] is the 3×3, t[9..12] the translation in
/// inches). `t[12]` is unused there too.
fn mat_of_13(t: &[f64; 13]) -> [f64; 16] {
    const M_PER_IN: f64 = 0.0254;
    [
        t[0], t[1], t[2], t[9] * M_PER_IN, t[3], t[4], t[5], t[10] * M_PER_IN, t[6], t[7],
        t[8], t[11] * M_PER_IN, 0.0, 0.0, 0.0, 1.0,
    ]
}

/// Row-major 4×4 multiply (copied from skpwright's private `mat_mul`).
fn mat_mul_16(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = (0..4).map(|k| a[r * 4 + k] * b[k * 4 + c]).sum();
        }
    }
    out
}

/// Standalone images (File > Import > as Image): a PNG/JPG placed on
/// its own quad. skpwright keeps them apart from the scene tree —
/// `Model::scene()` only walks group/component instances, while the
/// placements live in `GeometryRun.images` with the quad + its
/// material in the image definition's own geometry run. The loader
/// used to never look there, so every standalone PNG was invisible.
/// Each placement is emitted with the definition's faces under the
/// composed world transform (parent node × placement); a definition
/// instanced twice shows its images twice, like SketchUp does. An
/// image casts no shadow in SketchUp and receives them — the viewer
/// gives its material the PNG's alpha (cutout), so the shadow, if
/// any, follows the cutout instead of the quad.
#[allow(clippy::too_many_arguments)]
fn emit_images(
    model: &Model,
    node: &skpwright::Node,
    run: &skpwright::GeometryRun,
    scene: &mut Scene,
    default_mat: usize,
    cache: &mut HashMap<u16, usize>,
    side_cache: &mut HashMap<(u16, bool), usize>,
    stats: &mut Stats,
    layer_counts: &mut HashMap<String, usize>,
    layer_names: &mut Vec<String>,
    top_node: usize,
    emitted_faces: &mut Vec<EmittedFace>,
    next_face_uid: &mut usize,
) {
    for img in &run.images {
        if img.hidden {
            stats.hidden_skipped += 1;
            continue;
        }
        if img.layer != 0 {
            if let Some(layer) = model.layer_of(img.layer) {
                if !layer.visible {
                    stats.hidden_skipped += 1;
                    continue;
                }
            }
        }
        let Some(def_idx) = model
            .geometry
            .iter()
            .position(|r| r.def_index == Some(img.defref as usize))
        else {
            continue;
        };
        let def_run = &model.geometry[def_idx];
        let mut img_node = node.clone();
        img_node.world = mat_mul_16(&node.world, &mat_of_13(&img.transform));
        img_node.run = Some(def_idx);
        img_node.layer = img.layer;
        img_node.material = 0;
        emit_run(
            model,
            &img_node,
            &def_run.mesh,
            scene,
            default_mat,
            cache,
            side_cache,
            stats,
            layer_counts,
            layer_names,
            top_node,
            emitted_faces,
            next_face_uid,
        );
    }
}

/// One face, reduced to its world plane + AABB footprint — for
/// coplanar-face dedup (below).
struct FacePlane {
    /// World normal (unit, canonicalised: first nonzero component > 0).
    n: [f64; 3],
    /// Plane offset: n.p (metre).
    d: f64,
    /// The plane's two dominant world axes (the axes with the smallest |n|).
    ax: (usize, usize),
    /// AABB footprint on those two axes (metre).
    lo: [f64; 2],
    hi: [f64; 2],
    /// AABB footprint area (metre^2).
    area: f64,
    front: Option<u16>,
    has_holes: bool,
}

/// True if face `later` covers face `earlier` (same plane +
/// footprint covers >= 95% of the earlier area). `tri_*` = area from
/// triangulating the outer ring (None = not computed / failed). Used by dedup
/// below.
fn coplanar_covers(
    earlier: &FacePlane,
    later: &FacePlane,
    tri_earlier: Option<f64>,
    tri_later: Option<f64>,
) -> bool {
    if earlier.front == later.front || earlier.has_holes || later.has_holes {
        return false;
    }
    if earlier.ax != later.ax {
        return false;
    }
    // Both must be "solid": their triangulated area fills >= 90% of the AABB.
    // This is what separates square faces / menu duplicates (triangulation
    // fills the AABB) from concave/L faces (triangulation only fills the
    // actual shape — its AABB is deceptive, AABB coverage overstates the actual
    // coverage) and from "folded" rings (shoelace ~0 but triangulation
    // sometimes fills the AABB, sometimes only a sliver — measured on TV.skp:
    // 'TV MENU B' is only a 0.0034 m2 sliver, 'TV Menu 1' fills the full
    // 0.51 m2). Without this condition dedup once ate the Bambu01 face
    // of 10.96 m2 on SD-02.
    let solid = |f: &FacePlane, tri: Option<f64>| tri.map_or(false, |t| t >= 0.9 * f.area);
    if !solid(earlier, tri_earlier) || !solid(later, tri_later) {
        return false;
    }
    let dot = earlier.n[0] * later.n[0] + earlier.n[1] * later.n[1] + earlier.n[2] * later.n[2];
    if dot < 0.999 {
        return false;
    }
    if (earlier.d - later.d).abs() > 1e-4 {
        return false;
    }
    let ox = (earlier.hi[0].min(later.hi[0]) - earlier.lo[0].max(later.lo[0])).max(0.0);
    let oy = (earlier.hi[1].min(later.hi[1]) - earlier.lo[1].max(later.lo[1])).max(0.0);
    ox * oy >= 0.95 * earlier.area
}

/// Dedup of exactly-coplanar faces within one geometry run.
///
/// Cause (measured 2026-11-24 on TV.skp): every TV screen has TWO faces
/// for its menu on the EXACT SAME plane (sharing vertices — offset 0, not
/// 1 mm): the old image below + the new image above. SketchUp
/// displays the one created LAST (larger pid); Bevy with a
/// LESS depth test displays the one created FIRST — so in Arunika
/// the right panel shows 'TV Menu 1' (FTC +1, mirrored instance =
/// flipped), while SketchUp shows 'ChatGPT ... 03_58_14'
/// (FTC -1 = correct). The middle panel survived because both of its images
/// are FTC -1. Fix: drop the earlier face when the later face
/// covers it >= 95% on the same plane — so what is shown
/// matches SketchUp, and the z-fighting is gone.
/// Faces with holes do not join the dedup (their holes could be wrongly covered).
/// `tri_area_of` computes the triangulated area of the outer ring of face `i`
/// (called lazily + cached: only for pairs whose plane and
/// AABB already match). It returns the covering face for each face
/// removed (None = kept), for diagnostics. Buckets per quantised plane
/// keep O(n^2) inside one plane only, not
/// the whole run.
fn dedup_coplanar_faces(
    faces: &[FacePlane],
    tri_area_of: &dyn Fn(usize) -> Option<f64>,
) -> Vec<Option<usize>> {
    let mut cover: Vec<Option<usize>> = vec![None; faces.len()];
    let mut tri_cache: Vec<Option<Option<f64>>> = vec![None; faces.len()];
    let mut tri = |i: usize| -> Option<f64> {
        if tri_cache[i].is_none() {
            tri_cache[i] = Some(tri_area_of(i));
        }
        tri_cache[i].unwrap()
    };
    let mut buckets: HashMap<(i64, i64, i64, i64), Vec<usize>> = HashMap::new();
    for (i, f) in faces.iter().enumerate() {
        let key = (
            (f.n[0] * 1000.0).round() as i64,
            (f.n[1] * 1000.0).round() as i64,
            (f.n[2] * 1000.0).round() as i64,
            (f.d * 10_000.0).round() as i64,
        );
        buckets.entry(key).or_default().push(i);
    }
    for members in buckets.values() {
        for (a_pos, &i) in members.iter().enumerate() {
            if cover[i].is_some() {
                continue;
            }
            for &j in members.iter().skip(a_pos + 1) {
                // Cheap check first (plane + AABB); triangulate only when
                // this pair is a strong candidate — see `coplanar_covers`.
                if faces[i].front == faces[j].front
                    || faces[i].has_holes
                    || faces[j].has_holes
                    || faces[i].ax != faces[j].ax
                {
                    continue;
                }
                let dot = faces[i].n[0] * faces[j].n[0]
                    + faces[i].n[1] * faces[j].n[1]
                    + faces[i].n[2] * faces[j].n[2];
                if dot < 0.999 || (faces[i].d - faces[j].d).abs() > 1e-4 {
                    continue;
                }
                let ox = (faces[i].hi[0].min(faces[j].hi[0])
                    - faces[i].lo[0].max(faces[j].lo[0]))
                .max(0.0);
                let oy = (faces[i].hi[1].min(faces[j].hi[1])
                    - faces[i].lo[1].max(faces[j].lo[1]))
                .max(0.0);
                if ox * oy < 0.95 * faces[i].area {
                    continue;
                }
                let (ti, tj) = (tri(i), tri(j));
                if coplanar_covers(&faces[i], &faces[j], ti, tj) {
                    cover[i] = Some(j);
                    break;
                }
            }
        }
    }
    cover
}

/// NOTE (update 30): there used to be `back_uv_flip_needed` here —
/// flipping the U axis on the back emission when the back FTC orientation
/// matched the front, so the image would "read upright" from behind.
/// REMOVED: SketchUp displays a texture applied to both sides
/// as a MIRROR from behind (proven in the SketchUp forum: "if you
/// apply a texture image to both the front and back sides of a face,
/// it will be reversed on the back side"), and skpwright's `uv_xform`
/// returns the stored per-side FTC in ONE front frame that is
/// the same — so the back UVs as-is are ALREADY the same as the ones
/// rendered by SketchUp. Flipping them only makes Arunika deviate
/// from SketchUp. The back side is now emitted with the stored back FTC,
/// no mirroring — just like the front side with its front FTC,
/// and just like the front != back material path, which
/// never flipped either.

/// One-sided material variant for a textured face whose front
/// == back material (see `CullMode` in arunika-core): clone this slot's
/// base material named "… (front)"/"… (back)" + cull
/// Front/Back. Cached per (slot, side) so all faces share
/// the same variant.
#[allow(clippy::too_many_arguments)]
fn side_variant(
    model: &Model,
    slot: u16,
    front: bool,
    scene: &mut Scene,
    cache: &mut HashMap<u16, usize>,
    side_cache: &mut HashMap<(u16, bool), usize>,
) -> usize {
    if let Some(&idx) = side_cache.get(&(slot, front)) {
        return idx;
    }
    let base = *cache
        .entry(slot)
        .or_insert_with(|| convert_material(model, slot, scene));
    let mut mat = scene.materials[base].clone();
    mat.name = format!(
        "{} ({})",
        mat.name,
        if front { "front" } else { "back" }
    );
    mat.cull = if front { CullMode::Front } else { CullMode::Back };
    let idx = scene.add_material(mat);
    side_cache.insert((slot, front), idx);
    idx
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaceSidePlan {
    SingleFront,
    FrontAndBack {
        front_variant_slot: Option<u16>,
        back_slot: u16,
    },
}

fn plan_face_sides(
    front_material: Option<u16>,
    back_material: Option<u16>,
    front_is_textured: bool,
) -> FaceSidePlan {
    match (front_material, back_material) {
        (Some(front), Some(back)) if front == back => {
            if front_is_textured {
                FaceSidePlan::FrontAndBack {
                    front_variant_slot: Some(front),
                    back_slot: back,
                }
            } else {
                FaceSidePlan::SingleFront
            }
        }
        (Some(front), Some(back)) => FaceSidePlan::FrontAndBack {
            front_variant_slot: Some(front),
            back_slot: back,
        },
        (None, Some(back)) => FaceSidePlan::FrontAndBack {
            front_variant_slot: None,
            back_slot: back,
        },
        (_, None) => FaceSidePlan::SingleFront,
    }
}

fn default_front_variant(
    scene: &mut Scene,
    default_mat: usize,
    default_front_cache: &mut Option<usize>,
) -> usize {
    if let Some(idx) = *default_front_cache {
        return idx;
    }
    let mut mat = scene.materials[default_mat].clone();
    mat.name = format!("{} (front)", mat.name);
    mat.cull = CullMode::Front;
    let idx = scene.add_material(mat);
    *default_front_cache = Some(idx);
    idx
}
fn apply_rot(m: &[f64; 16], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[4] * v[0] + m[5] * v[1] + m[6] * v[2],
        m[8] * v[0] + m[9] * v[1] + m[10] * v[2],
    ]
}

fn emit_run(
    model: &Model,
    node: &Node,
    mesh: &skpwright::Mesh,
    scene: &mut Scene,
    default_mat: usize,
    cache: &mut HashMap<u16, usize>,
    side_cache: &mut HashMap<(u16, bool), usize>,
    stats: &mut Stats,
    layer_counts: &mut HashMap<String, usize>,
    layer_names: &mut Vec<String>,
    top_node: usize,
    emitted_faces: &mut Vec<EmittedFace>,
    next_face_uid: &mut usize,
) {
    // World rotation determinant: negative = mirrored instance.
    let w = &node.world;
    let det = w[0] * (w[5] * w[10] - w[6] * w[9])
        - w[1] * (w[4] * w[10] - w[6] * w[8])
        + w[2] * (w[4] * w[9] - w[5] * w[8]);
    let mirrored = det < 0.0;

    // Dedup pre-pass (see `dedup_coplanar_faces`): reduce each face
    // to be emitted to its plane + world footprint. PARKED
    // (DEDUP_COPLANAR_FACES = false) — see the constant above.
    let mut skip: Vec<bool> = vec![false; mesh.faces.len()];
    if DEDUP_COPLANAR_FACES {
        let mut list: Vec<FacePlane> = Vec::new();
        let mut idx_of: Vec<usize> = Vec::new();
        for (fi, face) in mesh.faces.iter().enumerate() {
            if face.hidden {
                continue;
            }
            if face.layer != 0 {
                if let Some(layer) = model.layer_of(face.layer) {
                    if !layer.visible {
                        continue;
                    }
                }
            }
            if face.outer.len() < 3 {
                continue;
            }
            let nw = apply_rot(&node.world, face.normal);
            let len = (nw[0] * nw[0] + nw[1] * nw[1] + nw[2] * nw[2]).sqrt();
            if len < 1e-9 {
                continue;
            }
            let mut n = [nw[0] / len, nw[1] / len, nw[2] / len];
            for k in 0..3 {
                if n[k].abs() > 1e-6 {
                    if n[k] < 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    break;
                }
            }
            let p0 = apply_world(&node.world, mesh.vertices[face.outer[0] as usize]);
            let d = n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2];
            let mut axes = [0usize, 1, 2];
            axes.sort_by(|&a, &b| n[a].abs().partial_cmp(&n[b].abs()).unwrap());
            let (ax0, ax1) = (axes[0], axes[1]);
            let (mut lo0, mut hi0, mut lo1, mut hi1) =
                (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for &vi in &face.outer {
                let p = apply_world(&node.world, mesh.vertices[vi as usize]);
                lo0 = lo0.min(p[ax0]);
                hi0 = hi0.max(p[ax0]);
                lo1 = lo1.min(p[ax1]);
                hi1 = hi1.max(p[ax1]);
            }
            let area = (hi0 - lo0) * (hi1 - lo1);
            if area <= 1e-12 {
                continue;
            }
            idx_of.push(fi);
            list.push(FacePlane {
                n,
                d,
                ax: (ax0, ax1),
                lo: [lo0, lo1],
                hi: [hi0, hi1],
                area,
                front: face.front_material,
                has_holes: !face.holes.is_empty(),
            });
        }
        // Outer-ring triangulated area (used by the "solid" condition in
        // `coplanar_covers`): the same triangulation as the one used by
        // `emit_side`, so its size matches what is rendered.
        let tri_area_of = |pos: usize| -> Option<f64> {
            let fi = idx_of[pos];
            let face = &mesh.faces[fi];
            if face.outer.len() < 3 || !face.holes.is_empty() {
                return None;
            }
            let pts: Vec<[f64; 3]> = face
                .outer
                .iter()
                .map(|&i| apply_world(&node.world, mesh.vertices[i as usize]))
                .collect();
            let tris = triangulate_ring(&pts);
            if tris.is_empty() {
                return None;
            }
            let mut area = 0.0f64;
            for [a, b, c] in tris {
                let (p, q, r) = (pts[a], pts[b], pts[c]);
                let ab = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let ac = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
                let cx = ab[1] * ac[2] - ab[2] * ac[1];
                let cy = ab[2] * ac[0] - ab[0] * ac[2];
                let cz = ab[0] * ac[1] - ab[1] * ac[0];
                area += 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
            }
            Some(area)
        };
        let cover = dedup_coplanar_faces(&list, &tri_area_of);
        for (pos, &fi) in idx_of.iter().enumerate() {
            skip[fi] = cover[pos].is_some();
        }
        // Diagnostics (ARUNIKA_DEDUP_DEBUG=1): which faces were removed,
        // to make sure dedup never eats visible geometry.
        if std::env::var("ARUNIKA_DEDUP_DEBUG").is_ok() {
            for (pos, &fi) in idx_of.iter().enumerate() {
                if let Some(cj) = cover[pos] {
                    let f = &list[pos];
                    let g = &list[cj];
                    let name_of = |slot: Option<u16>| {
                        slot.and_then(|s| model.material_of(s))
                            .map(|m| match m {
                                skpwright::Material::Solid { name, .. } => name.clone(),
                                skpwright::Material::Textured { name, .. } => name.clone(),
                            })
                            .unwrap_or_default()
                    };
                    eprintln!(
                        "dedup: drop face idx={fi} mat='{}' aabb={:.4} tri={:.4} <- cover mat='{}' aabb={:.4} tri={:.4}",
                        name_of(f.front),
                        f.area,
                        tri_area_of(pos).unwrap_or(-1.0),
                        name_of(g.front),
                        g.area,
                        tri_area_of(cj).unwrap_or(-1.0)
                    );
                }
            }
        }
    }

    let mut default_front_cache: Option<usize> = None;
    for (fi, face) in mesh.faces.iter().enumerate() {
        if skip[fi] {
            stats.dedup_skipped += 1;
            continue;
        }
        if face.hidden {
            stats.hidden_skipped += 1;
            continue;
        }
        if face.layer != 0 {
            if let Some(layer) = model.layer_of(face.layer) {
                if !layer.visible || stats.hidden_by_folder.contains(&layer.name) {
                    stats.hidden_skipped += 1;
                    continue;
                }
            }
        }
        if face.outer.len() < 3 {
            continue;
        }
        stats.faces += 1;
        // Whenever both sides of a SketchUp face are emitted (same textured
        // material with different back UVs, OR two distinct front/back materials),
        // assign single-sided Front/Back cull variants so the two coplanar meshes
        // never Z-fight against each other on either side of the face.
        let front_textured = face
            .front_material
            .is_some_and(|s| matches!(model.material_of(s), Some(SkpMaterial::Textured { .. })));
        let face_uid = *next_face_uid;
        *next_face_uid += 1;
        match plan_face_sides(face.front_material, face.back_material, front_textured) {
            FaceSidePlan::FrontAndBack {
                front_variant_slot,
                back_slot,
            } => {
                let front_idx = match front_variant_slot {
                    Some(slot) => side_variant(model, slot, true, scene, cache, side_cache),
                    None => default_front_variant(scene, default_mat, &mut default_front_cache),
                };
                let back_idx = side_variant(model, back_slot, false, scene, cache, side_cache);
                emit_side(model, node, mesh, face, face.front_material, false, mirrored, scene, default_mat, cache, layer_counts, layer_names, stats, Some(front_idx), top_node, face_uid, emitted_faces);
                emit_side(model, node, mesh, face, Some(back_slot), true, mirrored, scene, default_mat, cache, layer_counts, layer_names, stats, Some(back_idx), top_node, face_uid, emitted_faces);
            }
            FaceSidePlan::SingleFront => {
                emit_side(model, node, mesh, face, face.front_material, false, mirrored, scene, default_mat, cache, layer_counts, layer_names, stats, None, top_node, face_uid, emitted_faces);
            }
        }
    }
}

/// Shift the back emission (mm) along the world normal — only for
/// transparent materials: one textured face emitted twice
/// (front/back variant, or front != back material) puts
/// two layers of triangles at EXACTLY the same position; when opacity < 1,
/// both are blended without a depth write and the blend order is not
/// stable while the camera moves → flickering (user report
/// 2026-11-25). 1 mm backwards is enough for the depth buffer + stable
/// sorting, and is invisible at a normal viewing distance. Opaque
/// materials do not need it: the LESS depth test already picks one winner
/// deterministically.
fn back_variant_offset_mm(opacity: f32) -> f32 {
    if opacity < 0.99 {
        1.0
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_side(
    model: &Model,
    node: &Node,
    mesh: &skpwright::Mesh,
    face: &skpwright::MeshFace,
    slot: Option<u16>,
    back: bool,
    mirrored: bool,
    scene: &mut Scene,
    default_mat: usize,
    cache: &mut HashMap<u16, usize>,
    layer_counts: &mut HashMap<String, usize>,
    layer_names: &mut Vec<String>,
    stats: &mut Stats,
    // Material already fixed by the caller (front/back variant
    // — see `side_variant`): used as-is, without slot
    // resolution. `None` = normal resolution (face slot / instance inheritance /
    // default).
    mat_override: Option<usize>,
    // Index of the top-level object that owns this face (`Scene::nodes`).
    top_node: usize,
    face_uid: usize,
    emitted_faces: &mut Vec<EmittedFace>,
) {
    // Resolve the material: face slot, else the instance's inherited
    // material, else the default white — unless the caller already
    // fixed its variant.
    let mat_idx = match mat_override {
        Some(idx) => idx,
        None => {
            let slot = slot.or(if node.material != 0 { Some(node.material) } else { None });
            match slot {
                Some(s) => *cache.entry(s).or_insert_with(|| {
                    convert_material(model, s, scene)
                }),
                None => default_mat,
            }
        }
    };
    let textured = scene.materials[mat_idx].texture.is_some();

    // UV transform for this side, from the material's applied size.
    let xform = if textured {
        let size = scene.materials[mat_idx]
            .texture
            .and_then(|t| scene.textures[t].applied_size_in)
            .unwrap_or((1.0, 1.0));
        face.uv_xform(if back { Side::Back } else { Side::Front }, size)
    } else {
        None
    };

    // Triangulate the (possibly concave) outer ring — with its holes —
    // with ear clipping. A triangle fan from vertex 0 puts triangles
    // OUTSIDE concave faces (measured 8,980 on SD-02) — visible as warped
    // geometry, and the spilled triangles cover neighbouring faces with
    // the wrong texture. Faces with holes were skipped entirely until
    // v0.2.x (160 on SD-02); their holes are now bridged into the ring.
    // World-space points in METRES (UVs need metres, not mm): the outer
    // ring first, then each hole in order; vert_ids maps each combined
    // index back to its mesh vertex.
    //
    // UVs SPLIT OFF: triangulation uses WORLD points (above), but UVs
    // use the definition's LOCAL points (below). The reason (measured
    // 2026-11-24 on SD-02): the FTC pins + their projection matrix live in
    // definition-local space — 132,061 of 155,944 pins land inside
    // the local frame range, only 4 inside the world range. The old code
    // applied `uv_xform` to world points: on rotated instances
    // (42,692 textured faces on SD-02) the frame was wrong and the UVs
    // wild (max |UV| 1383, even though a 1 m tile on a 13 m wall is only
    // ~14). `uv_xform` itself was already right — it uses the face's local
    // normal; only the points fed into it were wrong.
    let outer3: Vec<[f64; 3]> = face
        .outer
        .iter()
        .map(|&i| apply_world(&node.world, mesh.vertices[i as usize]))
        .collect();
    let mut pts_m: Vec<[f64; 3]> = outer3.clone();
    let mut pts_local_m: Vec<[f64; 3]> = face
        .outer
        .iter()
        .map(|&i| mesh.vertices[i as usize])
        .collect();
    let mut vert_ids: Vec<usize> = face.outer.iter().map(|&i| i as usize).collect();
    let mut hole_rings: Vec<Vec<[f64; 3]>> = Vec::new();
    for hole in &face.holes {
        let mut ring3 = Vec::with_capacity(hole.len());
        for &i in hole {
            ring3.push(apply_world(&node.world, mesh.vertices[i as usize]));
            pts_local_m.push(mesh.vertices[i as usize]);
            vert_ids.push(i as usize);
        }
        pts_m.extend_from_slice(&ring3);
        hole_rings.push(ring3);
    }
    let tris = if face.holes.is_empty() {
        triangulate_ring(&outer3)
    } else {
        match triangulate_with_holes(&outer3, &hole_rings) {
            Some(t) => t,
            None => {
                // Hole cannot be bridged (e.g. outside the outer ring) —
                // skip the face, as before. Count once (front side).
                if !back {
                    stats.holes_skipped += 1;
                }
                return;
            }
        }
    };
    let tri_start = scene.triangles.len();
    for [ia, ib, ic] in tris {
        let (ia, ib, ic) = if back ^ mirrored {
            (ia, ic, ib)
        } else {
            (ia, ib, ic)
        };
        let (a, b, c) = (vert_ids[ia], vert_ids[ib], vert_ids[ic]);
        let mut tri = Triangle::new(
            world_mm(&node.world, mesh.vertices[a]),
            world_mm(&node.world, mesh.vertices[b]),
            world_mm(&node.world, mesh.vertices[c]),
            mat_idx,
        );
        // Skip degenerate (zero-area) triangles — SketchUp exports carry
        // sliver faces that produce NaN normals / black pixels downstream.
        if (tri.v1 - tri.v0).cross(tri.v2 - tri.v0).length_squared() < 1e-12 {
            continue;
        }
        // The back emission of a transparent material is shifted 1 mm backwards
        // along the world normal — see `back_variant_offset_mm`.
        if back {
            let off = back_variant_offset_mm(scene.materials[mat_idx].opacity);
            if off > 0.0 {
                let nw = apply_rot(&node.world, face.normal);
                let len = (nw[0] * nw[0] + nw[1] * nw[1] + nw[2] * nw[2]).sqrt();
                if len > 1e-9 {
                    let n = Vec3::new(
                        (nw[0] / len * off as f64) as f32,
                        (nw[1] / len * off as f64) as f32,
                        (nw[2] / len * off as f64) as f32,
                    );
                    // Back = opposite the front normal direction.
                    tri.v0 -= n;
                    tri.v1 -= n;
                    tri.v2 -= n;
                }
            }
        }
        if let Some(xf) = &xform {
            let f = |uv: [f64; 2]| [uv[0] as f32, uv[1] as f32];
            // LOCAL points (not the world pts_m) — see the note above.
            // UVs are used as-is from this side's xform (front uses the
            // front FTC, back uses the stored back FTC) —
            // no mirroring: SketchUp displays a two-sided texture
            // as a mirror from behind (update 30).
            let uvs = [
                f(xf.apply(pts_local_m[ia])),
                f(xf.apply(pts_local_m[ib])),
                f(xf.apply(pts_local_m[ic])),
            ];
            tri.uv = uvs;
        }
        // Effective layer of this face: face layer, then node layer, then Default.
        // The triangle stores its layer as a first-seen index into
        // `layer_names`; `load_skp` remaps it to the sorted
        // `scene.layers` order afterwards.
        let layer_slot = if face.layer != 0 {
            face.layer
        } else {
            node.layer
        };
        let layer_name = if layer_slot == 0 {
            "Default".to_string()
        } else {
            model
                .layer_of(layer_slot)
                .map(|l| l.name.clone())
                .unwrap_or_else(|| "Default".to_string())
        };
        let layer_idx = match layer_names.iter().position(|n| n == &layer_name) {
            Some(i) => i,
            None => {
                layer_names.push(layer_name.clone());
                layer_names.len() - 1
            }
        };
        tri.layer = layer_idx;
        tri.node = top_node;
        scene.triangles.push(tri);
        *layer_counts.entry(layer_name).or_insert(0) += 1;
    }
    let tri_end = scene.triangles.len();
    if tri_end > tri_start {
        if let Some(meta) = build_emitted_face_meta(scene, face_uid, tri_start, tri_end, mat_idx) {
            emitted_faces.push(meta);
        }
    }
}

/// Quick PNG IHDR header check (without the `image` crate): true when the PNG colour
/// has an alpha channel or a palette (color type 3, 4, or 6), so it can be
/// a transparent cutout sticker/logo.
fn png_may_have_alpha(bytes: &[u8]) -> bool {
    if bytes.len() < 26 || !bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return false;
    }
    if &bytes[12..16] != b"IHDR" {
        return false;
    }
    matches!(bytes[25], 3 | 4 | 6)
}

/// Build the one-sided geometry summary of a newly emitted face (in mm).
fn build_emitted_face_meta(
    scene: &Scene,
    source_face_uid: usize,
    tri_start: usize,
    tri_end: usize,
    mat_idx: usize,
) -> Option<EmittedFace> {
    let slice = &scene.triangles[tri_start..tri_end];
    if slice.is_empty() {
        return None;
    }
    let mut n_sum = Vec3::ZERO;
    let mut tri_area = 0.0f32;
    for t in slice {
        let c = (t.v1 - t.v0).cross(t.v2 - t.v0);
        let len = c.length();
        if len > 1e-9 {
            n_sum += c;
            tri_area += 0.5 * len;
        }
    }
    if n_sum.length_squared() < 1e-12 || tri_area <= 1e-6 {
        return None;
    }
    let facing_n = n_sum.normalize();
    let mut plane_n = [facing_n.x, facing_n.y, facing_n.z];
    for k in 0..3 {
        if plane_n[k].abs() > 1e-5 {
            if plane_n[k] < 0.0 {
                plane_n = [-plane_n[0], -plane_n[1], -plane_n[2]];
            }
            break;
        }
    }
    let p0 = slice[0].v0;
    let plane_d = plane_n[0] * p0.x + plane_n[1] * p0.y + plane_n[2] * p0.z;
    let mut axes = [0usize, 1, 2];
    axes.sort_by(|&a, &b| plane_n[a].abs().partial_cmp(&plane_n[b].abs()).unwrap());
    let (ax0, ax1) = (axes[0], axes[1]);
    let (mut lo0, mut hi0, mut lo1, mut hi1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for t in slice {
        for v in [t.v0, t.v1, t.v2] {
            let arr = v.to_array();
            lo0 = lo0.min(arr[ax0]);
            hi0 = hi0.max(arr[ax0]);
            lo1 = lo1.min(arr[ax1]);
            hi1 = hi1.max(arr[ax1]);
        }
    }
    let aabb_area = (hi0 - lo0).max(0.0) * (hi1 - lo1).max(0.0);
    if aabb_area <= 1e-6 {
        return None;
    }
    let mat = &scene.materials[mat_idx];
    let maybe_alpha_png = mat
        .texture
        .and_then(|ti| scene.textures.get(ti))
        .map(|tex| png_may_have_alpha(&tex.bytes))
        .unwrap_or(false);
    Some(EmittedFace {
        source_face_uid,
        tri_start,
        tri_end,
        mat_idx,
        layer_idx: slice[0].layer,
        plane_n,
        plane_d,
        facing_n,
        ax: (ax0, ax1),
        lo: [lo0, lo1],
        hi: [hi0, hi1],
        aabb_area,
        tri_area,
        is_opaque: !mat.is_transparent(),
        is_single_sided: mat.cull != CullMode::Both,
        maybe_alpha_png,
    })
}

/// Maximum plane distance (mm) for two faces to count as touching / nearly coplanar.
const GLOBAL_COPLANAR_DIST_MM: f32 = 1.2;
/// Forward shift per layer (mm) for the newer face when stacking
/// over an older face (suppresses Z-fighting across camera and shadow cascades).
const GLOBAL_COPLANAR_OFFSET_MM: f32 = 1.5;
/// Upper bound of the offset stack (max 4 layers = 6.0 mm).
const GLOBAL_COPLANAR_MAX_RANK: u32 = 4;

/// Global resolver across nodes/groups/components/standalone-images:
/// When two different surfaces sit on nearly the same plane
/// (<= 1.2 mm), the surface created LAST always wins:
/// 1. Identical/fully-covered duplicates (non-alpha PNG, same layer) ->
///    drop the older surface (including concave / holed letters).
/// 2. Partial overlap or an alpha PNG (e.g. a TV logo/menu on
///    top of a board) -> leave the back plane whole, and lift the
///    newer surface 1.5 mm forward along its normal.
fn resolve_global_coplanar_faces(
    scene: &mut Scene,
    faces: &[EmittedFace],
    stats: &mut Stats,
) {
    if faces.len() < 2 {
        return;
    }
    let bin_of = |f: &EmittedFace| -> (i32, i32, i32, i64) {
        (
            (f.plane_n[0] * 100.0).round() as i32,
            (f.plane_n[1] * 100.0).round() as i32,
            (f.plane_n[2] * 100.0).round() as i32,
            (f.plane_d / 1.2).floor() as i64,
        )
    };
    let mut buckets: HashMap<(i32, i32, i32, i64), Vec<usize>> = HashMap::new();
    for (idx, f) in faces.iter().enumerate() {
        buckets.entry(bin_of(f)).or_default().push(idx);
    }

    let mut dropped = vec![false; faces.len()];
    let mut rank = vec![0u32; faces.len()];

    for j in 0..faces.len() {
        let later = &faces[j];
        let (nx, ny, nz, db) = bin_of(later);
        for d_off in -1..=1 {
            let Some(members) = buckets.get(&(nx, ny, nz, db + d_off)) else {
                continue;
            };
            for &i in members {
                if i >= j || dropped[i] {
                    continue;
                }
                let earlier = &faces[i];
                if earlier.source_face_uid == later.source_face_uid {
                    continue;
                }
                if earlier.ax != later.ax {
                    continue;
                }
                let dot = earlier.plane_n[0] * later.plane_n[0]
                    + earlier.plane_n[1] * later.plane_n[1]
                    + earlier.plane_n[2] * later.plane_n[2];
                if dot < 0.999 {
                    continue;
                }
                if (earlier.plane_d - later.plane_d).abs() > GLOBAL_COPLANAR_DIST_MM {
                    continue;
                }
                // Two one-sided faces back to back never collide.
                if earlier.is_single_sided
                    && later.is_single_sided
                    && earlier.facing_n.dot(later.facing_n) < 0.0
                {
                    continue;
                }
                // Compute the 2D overlap (mm). Neighbours that only
                // touch at an edge have ox <= 0 or oy <= 0 -> skipped.
                let ox = earlier.hi[0].min(later.hi[0]) - earlier.lo[0].max(later.lo[0]);
                let oy = earlier.hi[1].min(later.hi[1]) - earlier.lo[1].max(later.lo[1]);
                if ox <= 0.5 || oy <= 0.5 {
                    continue;
                }
                let overlap = ox * oy;
                let min_aabb = earlier.aabb_area.min(later.aabb_area);
                if overlap < 0.05 * min_aabb {
                    continue;
                }

                // Check whether `later` fully duplicates/covers `earlier`:
                let aabb_covered = overlap >= 0.95 * earlier.aabb_area;
                let both_solid_rect = earlier.tri_area >= 0.90 * earlier.aabb_area
                    && later.tri_area >= 0.90 * later.aabb_area;
                let exact_same_shape = later.aabb_area <= 1.05 * earlier.aabb_area
                    && (later.tri_area - earlier.tri_area).abs() <= 0.08 * earlier.tri_area;

                if aabb_covered
                    && (both_solid_rect || exact_same_shape)
                    && earlier.is_opaque
                    && later.is_opaque
                    && !later.maybe_alpha_png
                    && earlier.layer_idx == later.layer_idx
                {
                    dropped[i] = true;
                    stats.global_dedup_skipped += 1;
                } else {
                    let next_rank = (rank[i] + 1).min(GLOBAL_COPLANAR_MAX_RANK);
                    if next_rank > rank[j] {
                        rank[j] = next_rank;
                    }
                }
            }
        }
    }

    for (idx, f) in faces.iter().enumerate() {
        if dropped[idx] || rank[idx] == 0 {
            continue;
        }
        let shift = f.facing_n * (rank[idx] as f32 * GLOBAL_COPLANAR_OFFSET_MM);
        for tri in &mut scene.triangles[f.tri_start..f.tri_end] {
            tri.v0 += shift;
            tri.v1 += shift;
            tri.v2 += shift;
        }
        stats.coplanar_offset_applied += 1;
    }

    if stats.global_dedup_skipped > 0 {
        let mut keep_tri = vec![true; scene.triangles.len()];
        for (idx, f) in faces.iter().enumerate() {
            if dropped[idx] {
                for slot in &mut keep_tri[f.tri_start..f.tri_end] {
                    *slot = false;
                }
            }
        }
        let mut ti = 0usize;
        scene.triangles.retain(|_| {
            let k = keep_tri[ti];
            ti += 1;
            k
        });
    }
}

/// Apply a row-major 4x4 world transform to a point in metres.
fn apply_world(m: &[f64; 16], p: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = p;
    [
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    ]
}

/// World point in millimetres (Scene convention).
fn world_mm(m: &[f64; 16], p: [f64; 3]) -> Vec3 {
    let w = apply_world(m, p);
    Vec3::new(
        (w[0] * M_TO_MM) as f32,
        (w[1] * M_TO_MM) as f32,
        (w[2] * M_TO_MM) as f32,
    )
}

fn convert_material(model: &Model, slot: u16, scene: &mut Scene) -> usize {
    // The file's PBR block for this material, if any (`material_pbr`
    // is keyed by the same material index as `material_of`).
    let pbr = model
        .features
        .material_pbr
        .iter()
        .find(|(i, _)| *i == slot as usize)
        .map(|(_, p)| p);
    let Some(m) = model.material_of(slot) else {
        return scene.add_material(Material::diffuse(Vec3::splat(0.8)));
    };
    match m {
        SkpMaterial::Solid { name, rgba, opacity, .. } => {
            let mut mat = material_for_name(name, srgb_u8(rgba));
            mat.opacity = (*opacity as f32).clamp(0.0, 1.0);
            mat.name = name.clone();
            if let Some(p) = pbr {
                apply_pbr(&mut mat, p, scene);
            }
            apply_emissive(name, &mut mat);
            scene.add_material(mat)
        }
        SkpMaterial::Textured { name, texture, applied_size_in, image_bytes, avg_rgba, colorized, texture_avg_rgba, colorize_type, opacity, .. } => {
            // `avg_rgba` = material colour: image average, OR tint
            // when its texture was colorized by the user in SketchUp (§8.1).
            // SketchUp draws a plain texture AS-IS (without
            // multiplying by the image average) and a colorized texture multiplied by
            // its tint. The old loader used avg as the albedo in
            // ALL cases — so a texture got multiplied by its own average
            // (dark wood 60/255 = 0.23x) and its colours no longer
            // matched SketchUp (user report 2026-11-24). The core `albedo`
            // stays avg (the offline path tracer does not sample textures yet);
            // the viewer uses `texture_tint` (see `display_albedo`).
            let albedo = avg_rgba.map(|c| srgb_u8(&c)).unwrap_or_else(|| Vec3::splat(0.8));
            let img_avg = texture_avg_rgba
                .map(|c| srgb_u8(&c))
                .unwrap_or(albedo);
            let mut mat = material_for_name(name, img_avg);
            mat.albedo = albedo;
            // Tint when a material is user-colorized — two signals: the
            // `colorized` flag (material type 2, §8.1) OR the material colour
            // (avg) differing from the image average. The second signal
            // covers RGB/HSB/HLS colour edits in SketchUp that
            // change the material colour without turning on the
            // colorized flag (user report 2026-11-24). Measured on SD-02:
            // avg != texture_avg ONLY happens on 10
            // colorized materials (0 on plain ones) — this rule changes
            // nothing there.
            let tinted = *colorized || avg_rgba != texture_avg_rgba;
            mat.texture_tint = if tinted { Some(albedo) } else { None };
            mat.colorize_mode = if tinted {
                if *colorize_type == 1 {
                    ColorizeMode::Tint
                } else {
                    ColorizeMode::Shift
                }
            } else {
                ColorizeMode::Multiply
            };
            mat.opacity = (*opacity as f32).clamp(0.0, 1.0);
            mat.name = name.clone();
            if let Some(bytes) = image_bytes {
                let tex = Texture {
                    name: texture.clone().unwrap_or_else(|| name.clone()),
                    bytes: bytes.clone(),
                    applied_size_in: *applied_size_in,
                };
                scene.textures.push(tex);
                mat.texture = Some(scene.textures.len() - 1);
            }
            if let Some(p) = pbr {
                apply_pbr(&mut mat, p, scene);
            }
            apply_emissive(name, &mut mat);
            scene.add_material(mat)
        }
    }
}

/// PBR data from the file's `mat:pbrMR` block (`PbrMaterial`). A block
/// counts as authored when it chooses the metallic-roughness workflow,
/// enables any map, carries a map, or sets a factor off 1.0 — a plain
/// converted file's blocks are all workflow 0 / factors 1.0 / no maps
/// (all 8 blocks on SD-02), and those leave the material untouched so
/// the name heuristic still decides. Authored values win over the name
/// heuristic: the file saying metallic 0 makes a "Steel" painted, and
/// metallic 0.9 makes it metal even with a dark albedo (the dark-metal
/// guard is a guess; the file is explicit).
fn apply_pbr(mat: &mut Material, pbr: &skpwright::PbrMaterial, scene: &mut Scene) {
    let authored = pbr.workflow == 1
        || pbr.enable_metalness
        || pbr.enable_roughness
        || pbr.enable_normal
        || pbr.enable_occlusion
        || pbr.metallic_factor != 1.0
        || pbr.roughness_factor != 1.0
        || pbr.metallic.is_some()
        || pbr.roughness.is_some()
        || pbr.normal.is_some()
        || pbr.occlusion.is_some();
    if !authored {
        return;
    }
    mat.pbr = true;
    mat.roughness = pbr.roughness_factor.clamp(0.0, 1.0);
    mat.metallic = pbr.metallic_factor.clamp(0.0, 1.0);
    if mat.metallic >= 0.5 {
        mat.kind = MaterialKind::Metal;
    } else if mat.kind == MaterialKind::Metal {
        mat.kind = MaterialKind::Diffuse;
    }
    // DirectX-style normal maps (green down) are the SketchUp default;
    // the viewer flips their green channel to OpenGL-style (green up).
    mat.normal_flip_green = pbr.normal_map_style == 1;
    mat.roughness_invert = pbr.roughness_texture_invert;
    // Map strength from the file: the viewer Normal/AO sliders start from
    // here (0..=1 — outside that it is clamped to the slider range; the
    // sync system bakes it into the map on the first frame).
    mat.normal_scale = pbr.normal_scale.clamp(0.0, 1.0);
    mat.occlusion_strength = pbr.occlusion_strength.clamp(0.0, 1.0);
    // A map is used only when its enable flag says so; a disabled slot
    // may still carry a stale PNG.
    if pbr.enable_metalness {
        if let Some(t) = &pbr.metallic {
            mat.metallic_texture = Some(push_pbr_texture(scene, &mat.name, "metallic", &t.png));
        }
    }
    if pbr.enable_roughness {
        if let Some(t) = &pbr.roughness {
            mat.roughness_texture = Some(push_pbr_texture(scene, &mat.name, "roughness", &t.png));
        }
    }
    if pbr.enable_normal {
        if let Some(t) = &pbr.normal {
            mat.normal_texture = Some(push_pbr_texture(scene, &mat.name, "normal", &t.png));
        }
    }
    if pbr.enable_occlusion {
        if let Some(t) = &pbr.occlusion {
            mat.occlusion_texture = Some(push_pbr_texture(scene, &mat.name, "occlusion", &t.png));
        }
    }
}

/// Store one PBR map's PNG bytes in `Scene::textures` (PBR maps have
/// no applied size — the face UVs come from the base-colour texture).
fn push_pbr_texture(scene: &mut Scene, mat_name: &str, slot: &str, png: &[u8]) -> usize {
    scene.textures.push(Texture {
        name: format!("{mat_name} ({slot})"),
        bytes: png.to_vec(),
        applied_size_in: None,
    });
    scene.textures.len() - 1
}

fn srgb_u8(rgba: &[u8; 4]) -> Vec3 {
    Vec3::new(rgba[0] as f32 / 255.0, rgba[1] as f32 / 255.0, rgba[2] as f32 / 255.0)
}

/// SketchUp has no metal flag. Materials whose name says metal
/// ("Metal", "Stainless", "Steel", "Chrome", "Besi", "Galvanis",
/// "Corrogated" …) become real metals — otherwise every metal in the
/// model renders as flat matte grey and there is nothing to reflect.
/// Corrugated cladding is rougher than polished metal.
///
/// A metal's specular reflection is scaled by its albedo (F0), so a
/// dark painted metal — e.g. 'Stuv Metal' with albedo 0.08 — as a
/// metal reflects almost nothing and renders pitch black. Real dark
/// cladding is paint, not bare metal, so only materials bright enough
/// to reflect become metal; dark ones stay dielectric (diffuse) and
/// are lit by the sun like the offline path tracer renders them.
fn material_for_name(name: &str, albedo: Vec3) -> Material {
    let n = name.to_lowercase();
    // Corrugated cladding in English, Indonesian ("gelombang" = wavy
    // sheet) and French ("ondul" covers ondulé / ondulée).
    let corrugated = n.contains("corrogat")
        || n.contains("corrugat")
        || n.contains("gelombang")
        || n.contains("ondul");
    // Metal keywords in English, Indonesian ("besi" = iron, "baja" =
    // steel) and French ("acier" = steel, "inox" = stainless, "laiton" =
    // brass, "cuivre" = copper, "titane" = titanium, "métal" = metal).
    // NOTE: "fer" (French iron) is deliberately NOT matched — as a
    // substring it would false-positive on "offer", "different", etc.
    let metal = corrugated
        || ["metal", "stainless", "steel", "aluminium", "aluminum", "chrome", "brass", "copper", "besi", "baja", "galvan", "zinc", "titanium", "acier", "inox", "laiton", "cuivre", "titane", "métal"]
            .iter()
            .any(|k| n.contains(k));
    let lum = 0.2126 * albedo.x + 0.7152 * albedo.y + 0.0722 * albedo.z;
    if metal && lum >= 0.2 {
        Material::metal(albedo, if corrugated { 0.55 } else { 0.35 })
    } else {
        Material::diffuse(albedo)
    }
}

/// SketchUp has no emissive property. Materials named like lamps
/// (English "Emissive"/"Neon", Indonesian "Lampu", French "Lampe"/
/// "Émissif") are treated as light sources so they glow in the viewer
/// and light the path tracer. Accented and unaccented spellings are
/// both matched — the matcher lowercases but does not strip accents.
fn apply_emissive(name: &str, mat: &mut Material) {
    if arunika_core::is_emissive_material_name(name) {
        mat.emission = mat.albedo * 4.0;
    }
}

/// 2D cross product (z-component) of (b - a) x (c - b).
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
}

/// Is point `p` inside triangle (a,b,c) OR on its boundary? A vertex
/// sitting exactly on the ear's diagonal must block the ear: in
/// axis-aligned SketchUp faces a reflex vertex often lands exactly on
/// the diagonal, and the ear would then swallow the notch behind it
/// (the strict test misses this and the notch test failed on it).
fn point_in_tri(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let d1 = cross2(a, b, p);
    let d2 = cross2(b, c, p);
    let d3 = cross2(c, a, p);
    let eps = 1e-12;
    (d1 >= -eps && d2 >= -eps && d3 >= -eps)
        || (d1 <= eps && d2 <= eps && d3 <= eps)
}

/// Undirected-edge key, canonicalised by point bits so slit duplicates
/// (same point, different index) match. Used to recognise hole-bridge
/// edges, which are traversed once in each direction.
fn ekey(p: [f64; 2], q: [f64; 2]) -> (u64, u64, u64, u64) {
    let (a, b) = (p, q);
    if (a[0].to_bits(), a[1].to_bits()) <= (b[0].to_bits(), b[1].to_bits()) {
        (
            a[0].to_bits(),
            a[1].to_bits(),
            b[0].to_bits(),
            b[1].to_bits(),
        )
    } else {
        (
            b[0].to_bits(),
            b[1].to_bits(),
            a[0].to_bits(),
            a[1].to_bits(),
        )
    }
}

/// Triangulate a simple polygon (the outer ring of a SketchUp face) with
/// ear clipping. Returns index triples into `pts` (ring positions), in
/// ring order so the caller's front/back winding is preserved.
///
/// A triangle fan from vertex 0 breaks on concave polygons: fan triangles
/// spill OUTSIDE the face. On the user's SD-02 model the fan put 8,980
/// triangles outside their polygon — visible as warped geometry, and the
/// spilled triangles cover neighbouring faces with the wrong texture
/// (the "texture on top should cover the one behind" bug). Ear clipping
/// only emits ears fully inside the polygon, so every triangle stays
/// within the face. Faces with holes go through `triangulate_with_holes`,
/// which bridges them into one ring and calls `triangulate_ring_with_bridges`.
pub fn triangulate_ring(pts: &[[f64; 3]]) -> Vec<[usize; 3]> {
    triangulate_ring_inner(pts, None)
}

/// Like `triangulate_ring`, but the caller supplies the exact hole-bridge
/// edges as 3D point pairs (see `triangulate_with_holes`). A bridge is a
/// zero-width cut, not a boundary, so diagonals may cross it — but a
/// doubled edge in the merged ring is NOT necessarily a bridge: a hole
/// touching the outer boundary shares a real boundary segment with it
/// (32 of SD-02's holes touch), and inferring that segment as a bridge
/// let split diagonals cross the face boundary (15 outside triangles on
/// SD-02). So the true bridges are passed in, not inferred.
pub fn triangulate_ring_with_bridges(
    pts: &[[f64; 3]],
    bridges: &[([f64; 3], [f64; 3])],
) -> Vec<[usize; 3]> {
    triangulate_ring_inner(pts, Some(bridges))
}

fn triangulate_ring_inner(
    pts: &[[f64; 3]],
    bridges: Option<&[([f64; 3], [f64; 3])]>,
) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    // Newell normal -> dominant axis for the 2D projection.
    let mut nx = 0.0f64;
    let mut ny = 0.0f64;
    let mut nz = 0.0f64;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        nx += (p[1] - q[1]) * (p[2] + q[2]);
        ny += (p[2] - q[2]) * (p[0] + q[0]);
        nz += (p[0] - q[0]) * (p[1] + q[1]);
    }
    let ax = if nx.abs() >= ny.abs() && nx.abs() >= nz.abs() {
        0
    } else if ny.abs() >= nz.abs() {
        1
    } else {
        2
    };
    let proj = |p: [f64; 3]| -> [f64; 2] {
        match ax {
            0 => [p[1], p[2]],
            1 => [p[0], p[2]],
            _ => [p[0], p[1]],
        }
    };
    let pts2: Vec<[f64; 2]> = pts.iter().map(|&p| proj(p)).collect();
    // Clean the ring: drop consecutive duplicates (SketchUp rings often
    // repeat the closing point) and collinear points — they carry no
    // shape, but a zero-length edge stalls ear clipping and forces the
    // fan fallback, which is exactly the bug being fixed.
    let mut idx: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        let cur = pts2[i];
        let next = pts2[(i + 1) % n];
        if (cur[0] - next[0]).hypot(cur[1] - next[1]) <= 1e-9 {
            continue; // duplicate of the next point (within 1 nm)
        }
        idx.push(i);
    }
    if idx.len() < 3 {
        return Vec::new();
    }
    let mut kept: Vec<usize> = Vec::with_capacity(idx.len());
    let m = idx.len();
    for k in 0..m {
        let prev = pts2[idx[(k + m - 1) % m]];
        let cur = pts2[idx[k]];
        let next = pts2[idx[(k + 1) % m]];
        let e1 = (cur[0] - prev[0]).hypot(cur[1] - prev[1]);
        let e2 = (next[0] - cur[0]).hypot(next[1] - cur[1]);
        let cross = (cur[0] - prev[0]) * (next[1] - cur[1])
            - (cur[1] - prev[1]) * (next[0] - cur[0]);
        if e1 > 0.0 && e2 > 0.0 && cross.abs() <= 1e-12 * e1 * e2 {
            continue; // collinear
        }
        kept.push(idx[k]);
    }
    idx = kept;
    if idx.len() < 3 {
        return Vec::new();
    }
    // Twice the signed area; its sign is the polygon's winding.
    let area2 = {
        let mut a = 0.0;
        for k in 0..idx.len() {
            let p = pts2[idx[k]];
            let q = pts2[idx[(k + 1) % idx.len()]];
            a += p[0] * q[1] - q[0] * p[1];
        }
        a
    };
    if area2.abs() < 1e-18 {
        return Vec::new();
    }
    let sign = area2.signum();
    // Bridge edges: a hole bridge (V,H) is traversed once in each
    // direction, so the undirected edge appears twice in the ring — once
    // as (V,H) and once as (H,V). A bridge is a zero-width cut, not a
    // boundary of the face, so a diagonal crossing it is fine and must
    // not block an ear (it did: on SD-02 the diagonal from an outer
    // corner crossed the bridge to a hole and deadlocked the clipper).
    // Bridge edges: zero-width cuts, not boundaries — a diagonal may
    // cross them. When the caller supplies the true bridges, use
    // exactly those (projected with this ring's own projection, so the
    // keys match even if the projection axis differs from the caller's).
    // Otherwise (plain ring) infer them: a bridge is the only way an
    // undirected edge appears twice in a simple ring. Keyed by point
    // bits so slit duplicates (same point, different index) match.
    let bridge_edges: std::collections::HashSet<(u64, u64, u64, u64)> =
        match bridges {
            Some(pairs) => pairs.iter().map(|&(a, b)| ekey(proj(a), proj(b))).collect(),
            None => {
                let mut bridge_edges = std::collections::HashSet::new();
                let mut seen: std::collections::HashSet<(u64, u64, u64, u64)> =
                    std::collections::HashSet::new();
                for k in 0..idx.len() {
                    let (u, v) = (idx[k], idx[(k + 1) % idx.len()]);
                    let (p, q) = (pts2[u], pts2[v]);
                    let dkey = (
                        p[0].to_bits(),
                        p[1].to_bits(),
                        q[0].to_bits(),
                        q[1].to_bits(),
                    );
                    let rkey = (
                        q[0].to_bits(),
                        q[1].to_bits(),
                        p[0].to_bits(),
                        p[1].to_bits(),
                    );
                    if seen.contains(&rkey) {
                        bridge_edges.insert(ekey(p, q));
                    }
                    seen.insert(dkey);
                }
                bridge_edges
            }
        };
    // (segments_cross, cross2, point_in_tri are free functions below,
    // shared with the hole bridging and the split fallback.)
    ear_clip_loop(idx, &pts2, sign, &bridge_edges)
}

/// Ear-clip the ring `rest` (indices into `pts2`) down to triangles.
/// When no ear is found the ring is deadlocked — on SD-02 this happened
/// on thin multi-hole frames, where every convex corner's ear contains
/// a hole vertex — so clip the least-bad convex ear (fewest reflex
/// vertices inside, fewest diagonal crossings, and a heavy penalty
/// when the triangle's centroid falls outside the remaining region,
/// i.e. inside a hole). The remainder is fanned only if the ring has
/// no convex vertex at all or the iteration guard fires.
fn ear_clip_loop(
    rest: Vec<usize>,
    pts2: &[[f64; 2]],
    sign: f64,
    bridge_edges: &std::collections::HashSet<(u64, u64, u64, u64)>,
) -> Vec<[usize; 3]> {
    let mut out: Vec<[usize; 3]> = Vec::with_capacity(rest.len().saturating_sub(2));
    let mut rest = rest;
    // Safety bound on total iterations, fixed from the initial size: each
    // iteration removes exactly one vertex, so the loop needs at most
    // n-3 passes. (An earlier version recomputed the bound from the
    // SHRINKING rest length, so it fired spuriously near the end of every
    // face with more than ~15 vertices and fanned the last triangles —
    // the 69 "outside" triangles on SD-02.)
    let max_iter = rest.len() * rest.len() + 4;
    let mut guard = 0usize;
    while rest.len() > 3 {
        guard += 1;
        if guard > max_iter {
            // Numerical degeneracy — fan the remainder rather than loop forever.
            if std::env::var("ARUNIKA_DEBUG_TRI").is_ok() {
                eprintln!("[tri] guard fan, rest_len={}", rest.len());
            }
            for k in 1..rest.len() - 1 {
                out.push([rest[0], rest[k], rest[k + 1]]);
            }
            return out;
        }
        let m = rest.len();
        let mut ear: Option<usize> = None;
        for i in 0..m {
            let (pi, ci, ni) = (rest[(i + m - 1) % m], rest[i], rest[(i + 1) % m]);
            let (a, b, c) = (pts2[pi], pts2[ci], pts2[ni]);
            let e1 = (b[0] - a[0]).hypot(b[1] - a[1]);
            let e2 = (c[0] - b[0]).hypot(c[1] - b[1]);
            if cross2(a, b, c) * sign <= 1e-12 * e1 * e2 {
                continue; // reflex or collinear vertex, not an ear tip
            }
            let mut blocked = false;
            for k in 0..m {
                let j = rest[k];
                if j == pi || j == ci || j == ni {
                    continue;
                }
                // Slit duplicates: a hole bridge repeats a vertex (same
                // point, different index) — the copy must not block the
                // ear its original belongs to (point_in_tri reports the
                // identical point as "inside" the ear).
                let p = pts2[j];
                if p == a || p == b || p == c {
                    continue;
                }
                // Only reflex vertices can block an ear (earcut): a
                // convex vertex inside the ear implies a reflex one is
                // inside too — and convex vertices lying exactly on the
                // ear's boundary, common on axis-aligned SketchUp
                // frames, must not deadlock the clipper (they did: the
                // no-ear fan fired on 3 big multi-hole SD-02 faces).
                let (pj, nj) = (rest[(k + m - 1) % m], rest[(k + 1) % m]);
                let (pa, pc) = (pts2[pj], pts2[nj]);
                let re1 = (p[0] - pa[0]).hypot(p[1] - pa[1]);
                let re2 = (pc[0] - p[0]).hypot(pc[1] - p[1]);
                if cross2(pa, p, pc) * sign > 1e-12 * re1 * re2 {
                    continue; // convex vertex — cannot block the ear
                }
                if point_in_tri(p, a, b, c) {
                    blocked = true;
                    break;
                }
            }
            // The diagonal (a,c) must not cross any other polygon edge:
            // on a thin curved sliver an ear can bulge outside without
            // containing any vertex, and only the crossing test catches
            // it. (A diagonal that merely touches a vertex is rejected
            // too — conservative; another ear always exists.)
            if !blocked {
                for k in 0..m {
                    let e0 = rest[k];
                    let e1 = rest[(k + 1) % m];
                    if e0 == pi || e0 == ni || e1 == pi || e1 == ni {
                        continue; // edges incident to the diagonal
                    }
                    // Same for slit duplicates (same point, different
                    // index): an edge incident to a copy of a diagonal
                    // endpoint touches the diagonal at its own endpoint
                    // and must not block it. Likewise an edge the
                    // diagonal endpoint merely LIES ON: after earlier
                    // ears are removed, a rest edge can pass exactly
                    // through a still-present vertex (SD-02: the top
                    // edges of two adjacent windows are one straight
                    // line), and the diagonal ending on that edge is not
                    // crossing it.
                    if pts2[e0] == a || pts2[e0] == c || pts2[e1] == a || pts2[e1] == c {
                        continue;
                    }
                    if point_on_segment(a, pts2[e0], pts2[e1])
                        || point_on_segment(c, pts2[e0], pts2[e1])
                    {
                        continue;
                    }
                    // Bridge edges are zero-width cuts, not boundaries.
                    if bridge_edges.contains(&ekey(pts2[e0], pts2[e1])) {
                        continue;
                    }
                    if segments_cross(a, c, pts2[e0], pts2[e1]) {
                        blocked = true;
                        break;
                    }
                }
            }
            if !blocked {
                // Centroid guard (hole of the letter "B" in the cafe model, 2026-11-24):
                // a "valid" ear can still swallow a whole hole. The
                // vertex-inside test above only sees REFLEX vertices,
                // and a hole vertex looks CONVEX once its neighbours
                // are clipped away — the B's ear [outer12, outer20,
                // hole1_2] passed every local test, yet its centroid
                // sat inside the upper counter. A genuine ear's
                // triangle lies inside the remaining region, so its
                // centroid is inside too (even-odd ray casting counts
                // the doubled slit edges twice — no net effect — and a
                // ray from inside a hole crosses hole + outer boundary
                // = outside). Reject the ear and try the next tip; if
                // none passes, the least-bad fallback below takes over
                // exactly as before (no worse). The on-edge escape
                // covers the measure-zero case of a centroid landing
                // exactly on a ring edge, where ray casting is
                // meaningless.
                let ctr = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                ];
                let on_edge = (0..m).any(|k| {
                    point_on_segment(ctr, pts2[rest[k]], pts2[rest[(k + 1) % m]])
                });
                if !on_edge && !point_in_ring(ctr, &rest, pts2) {
                    if std::env::var("ARUNIKA_DEBUG_TRI").is_ok() {
                        eprintln!(
                            "[tri] ear rejected, centroid {ctr:?} outside region (a={a:?} b={b:?} c={c:?})"
                        );
                    }
                    continue;
                }
                ear = Some(i);
                break;
            }
        }
        match ear {
            Some(i) => {
                let m = rest.len();
                out.push([rest[(i + m - 1) % m], rest[i], rest[(i + 1) % m]]);
                rest.remove(i);
            }
            None => {
                // No ear found — the ring is deadlocked (on SD-02 this
                // happened on thin multi-hole frames, where every convex
                // corner's ear contains a hole vertex). Clip the
                // "least-bad" convex ear instead: the one whose triangle
                // contains the fewest reflex vertices, so the error is
                // one triangle rather than fanning the whole remainder.
                // (Splitting the ring along a diagonal was tried and
                // reverted twice: first a midpoint-only test picked
                // ~8 mm diagonals through neighbouring holes (15
                // outside vs 12 fan), then a full validity test plus a
                // "don't separate slit duplicates" rule still stranded
                // holes across the two sub-rings (12 outside on two
                // faces). A split of a weakly-simple merged ring needs
                // the hole structure to stay intact in one sub-ring,
                // which a purely geometric diagonal test does not
                // guarantee — the robust fix would be carving holes out
                // of an outer triangulation instead of bridging them
                // all into one ring.) This guarantees progress: one
                // vertex removed per iteration.
                let mut best: Option<(usize, usize)> = None;
                // Does the ring have any convex vertex? In a tangled
                // weakly-simple ring the local convex/reflex call is
                // unreliable: SD-02's perforated panel reaches a
                // 19-vertex remainder with NO convex vertex at all,
                // and fanning that remainder spans 5 holes. When no
                // convex tip exists, score every tip (a reflex tip
                // whose triangle lies inside the region — centroid
                // test — is a valid clip) instead of fanning.
                let any_convex = (0..m).any(|i| {
                    let (pi, ci, ni) =
                        (rest[(i + m - 1) % m], rest[i], rest[(i + 1) % m]);
                    let (a, b, c) = (pts2[pi], pts2[ci], pts2[ni]);
                    let e1 = (b[0] - a[0]).hypot(b[1] - a[1]);
                    let e2 = (c[0] - b[0]).hypot(c[1] - b[1]);
                    cross2(a, b, c) * sign > 1e-12 * e1 * e2
                });
                for i in 0..m {
                    let (pi, ci, ni) =
                        (rest[(i + m - 1) % m], rest[i], rest[(i + 1) % m]);
                    let (a, b, c) = (pts2[pi], pts2[ci], pts2[ni]);
                    let e1 = (b[0] - a[0]).hypot(b[1] - a[1]);
                    let e2 = (c[0] - b[0]).hypot(c[1] - b[1]);
                    if any_convex && cross2(a, b, c) * sign <= 1e-12 * e1 * e2 {
                        continue; // reflex — not an ear tip (a convex tip exists)
                    }
                    let mut count = 0usize;
                    for k in 0..m {
                        let j = rest[k];
                        if j == pi || j == ci || j == ni {
                            continue;
                        }
                        let p = pts2[j];
                        if p == a || p == b || p == c {
                            continue;
                        }
                        let (pj, nj) = (rest[(k + m - 1) % m], rest[(k + 1) % m]);
                        let (pa, pc) = (pts2[pj], pts2[nj]);
                        let re1 = (p[0] - pa[0]).hypot(p[1] - pa[1]);
                        let re2 = (pc[0] - p[0]).hypot(pc[1] - p[1]);
                        if cross2(pa, p, pc) * sign > 1e-12 * re1 * re2 {
                            continue; // convex — cannot block the ear
                        }
                        if point_in_tri(p, a, b, c) {
                            count += 1;
                        }
                    }
                    // Heavily penalise an ear whose triangle's centroid
                    // falls outside the remaining region: the remaining
                    // region excludes the holes (even-odd ray casting
                    // counts a ray from inside a hole twice — hole
                    // boundary plus outer boundary), so a centroid
                    // outside the region sits inside a hole or outside
                    // the face, i.e. the ear spans a hole. On SD-02's
                    // perforated panel the least-bad ear kept spanning
                    // ~5 mm webs because the crossing count alone does
                    // not see hole area.
                    let ctr = [
                        (a[0] + b[0] + c[0]) / 3.0,
                        (a[1] + b[1] + c[1]) / 3.0,
                    ];
                    if !point_in_ring(ctr, &rest, pts2) {
                        count += 100;
                    }
                    // Also count ring edges the ear's diagonal crosses
                    // (same rules as the ear scan): an ear whose
                    // diagonal stays inside is less wrong than one
                    // whose diagonal cuts across the face.
                    for k in 0..m {
                        let e0 = rest[k];
                        let e1 = rest[(k + 1) % m];
                        if e0 == pi || e0 == ni || e1 == pi || e1 == ni {
                            continue;
                        }
                        if pts2[e0] == a || pts2[e0] == c || pts2[e1] == a || pts2[e1] == c {
                            continue;
                        }
                        if point_on_segment(a, pts2[e0], pts2[e1])
                            || point_on_segment(c, pts2[e0], pts2[e1])
                        {
                            continue;
                        }
                        if bridge_edges.contains(&ekey(pts2[e0], pts2[e1])) {
                            continue;
                        }
                        if segments_cross(a, c, pts2[e0], pts2[e1]) {
                            count += 1;
                        }
                    }
                    if best.map_or(true, |(_, bc)| count < bc) {
                        best = Some((i, count));
                    }
                }
                if let Some((i, _)) = best {
                    let m = rest.len();
                    out.push([rest[(i + m - 1) % m], rest[i], rest[(i + 1) % m]]);
                    rest.remove(i);
                    continue;
                }
                // No convex vertex at all (degenerate ring) — fan the remainder.
                if std::env::var("ARUNIKA_DEBUG_TRI").is_ok() {
                    eprintln!("[tri] no-ear fan, rest_len={} rest={rest:?}", rest.len());
                    // Diagnostic: why is each vertex not an ear?
                    let mm = rest.len();
                    for i in 0..mm {
                        let (pi, ci, ni) =
                            (rest[(i + mm - 1) % mm], rest[i], rest[(i + 1) % mm]);
                        let (a, b, c) = (pts2[pi], pts2[ci], pts2[ni]);
                        let e1 = (b[0] - a[0]).hypot(b[1] - a[1]);
                        let e2 = (c[0] - b[0]).hypot(c[1] - b[1]);
                        if cross2(a, b, c) * sign <= 1e-12 * e1 * e2 {
                            eprintln!("  v{i} ({b:?}): reflex");
                            continue;
                        }
                        let mut reason = String::from("?");
                        for k in 0..mm {
                            let j = rest[k];
                            if j == pi || j == ci || j == ni {
                                continue;
                            }
                            let p = pts2[j];
                            if p == a || p == b || p == c {
                                continue;
                            }
                            let (pj, nj) = (rest[(k + mm - 1) % mm], rest[(k + 1) % mm]);
                            let (pa, pc) = (pts2[pj], pts2[nj]);
                            let re1 = (p[0] - pa[0]).hypot(p[1] - pa[1]);
                            let re2 = (pc[0] - p[0]).hypot(pc[1] - p[1]);
                            if cross2(pa, p, pc) * sign > 1e-12 * re1 * re2 {
                                continue;
                            }
                            if point_in_tri(p, a, b, c) {
                                reason = format!("vertex {j} {p:?} in ear");
                                break;
                            }
                        }
                        if reason == "?" {
                            for k in 0..mm {
                                let e0 = rest[k];
                                let ee = rest[(k + 1) % mm];
                                if e0 == pi || e0 == ni || ee == pi || ee == ni {
                                    continue;
                                }
                                if pts2[e0] == a
                                    || pts2[e0] == c
                                    || pts2[ee] == a
                                    || pts2[ee] == c
                                {
                                    continue;
                                }
                                if point_on_segment(a, pts2[e0], pts2[ee])
                                    || point_on_segment(c, pts2[e0], pts2[ee])
                                {
                                    continue;
                                }
                                if bridge_edges.contains(&ekey(pts2[e0], pts2[ee])) {
                                    continue;
                                }
                                if segments_cross(a, c, pts2[e0], pts2[ee]) {
                                    reason = format!(
                                        "diagonal crosses edge ({:?},{:?})",
                                        pts2[e0], pts2[ee]
                                    );
                                    break;
                                }
                            }
                        }
                        eprintln!("  v{i} ({b:?}): {reason}");
                    }
                }
                for k in 1..rest.len() - 1 {
                    out.push([rest[0], rest[k], rest[k + 1]]);
                }
                return out;
            }
        }
    }
    if rest.len() == 3 {
        out.push([rest[0], rest[1], rest[2]]);
    }
    out
}

/// Ray-cast point-in-polygon (even-odd) over the ring `rest`. Slit
/// edges appear twice in opposite directions, so a ray crossing a slit
/// counts twice and parity is unchanged — the test stays valid on
/// merged hole rings.
fn point_in_ring(p: [f64; 2], rest: &[usize], pts2: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let m = rest.len();
    for k in 0..m {
        let a = pts2[rest[k]];
        let b = pts2[rest[(k + 1) % m]];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if x > p[0] {
                inside = !inside;
            }
        }
    }
    inside
}

/// Do two segments intersect (including touching)? Used by ear clipping
/// to check that a diagonal stays inside the polygon, and by the hole
/// bridging to check that a bridge stays clear of every edge.
fn segments_cross(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], p4: [f64; 2]) -> bool {
    let orient = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let scale = ((p2[0] - p1[0]).hypot(p2[1] - p1[1])
        * (p4[0] - p3[0]).hypot(p4[1] - p3[1]))
    .max(1e-18);
    let eps = 1e-12 * scale;
    let o1 = orient(p1, p2, p3);
    let o2 = orient(p1, p2, p4);
    let o3 = orient(p3, p4, p1);
    let o4 = orient(p3, p4, p2);
    let on = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        // b on segment a-c (collinear, within the bounding box).
        orient(a, c, b).abs() <= eps
            && b[0] >= a[0].min(c[0]) - 1e-9
            && b[0] <= a[0].max(c[0]) + 1e-9
            && b[1] >= a[1].min(c[1]) - 1e-9
            && b[1] <= a[1].max(c[1]) + 1e-9
    };
    ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps))
        && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
        || (o1.abs() <= eps && on(p1, p3, p2))
        || (o2.abs() <= eps && on(p1, p4, p2))
        || (o3.abs() <= eps && on(p3, p1, p4))
        || (o4.abs() <= eps && on(p3, p2, p4))
}

/// Is point `p` on segment a-b (collinear, within the bounding box)?
fn point_on_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    let orient = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let scale = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-18);
    orient.abs() <= 1e-9 * scale
        && p[0] >= a[0].min(b[0]) - 1e-9
        && p[0] <= a[0].max(b[0]) + 1e-9
        && p[1] >= a[1].min(b[1]) - 1e-9
        && p[1] <= a[1].max(b[1]) + 1e-9
}

/// Project `all` points to 2D on the Newell plane of the outer ring
/// (first `outer_len` points). SketchUp faces are planar, so one
/// projection serves the outer ring and every hole.
fn project_rings(outer: &[[f64; 3]], all: &[[f64; 3]]) -> Vec<[f64; 2]> {
    let mut nx = 0.0f64;
    let mut ny = 0.0f64;
    let mut nz = 0.0f64;
    for i in 0..outer.len() {
        let p = outer[i];
        let q = outer[(i + 1) % outer.len()];
        nx += (p[1] - q[1]) * (p[2] + q[2]);
        ny += (p[2] - q[2]) * (p[0] + q[0]);
        nz += (p[0] - q[0]) * (p[1] + q[1]);
    }
    let ax = if nx.abs() >= ny.abs() && nx.abs() >= nz.abs() {
        0
    } else if ny.abs() >= nz.abs() {
        1
    } else {
        2
    };
    all.iter()
        .map(|&p| match ax {
            0 => [p[1], p[2]],
            1 => [p[0], p[2]],
            _ => [p[0], p[1]],
        })
        .collect()
}

/// Clean one ring (combined indices into `pts2`): drop consecutive
/// duplicates and collinear points. Same tolerances as `triangulate_ring`,
/// so the merged ring the ear clipper sees is identical in spirit.
fn clean_ring(ring: &[usize], pts2: &[[f64; 2]]) -> Vec<usize> {
    let mut idx: Vec<usize> = Vec::with_capacity(ring.len());
    for (k, &i) in ring.iter().enumerate() {
        let cur = pts2[i];
        let next = pts2[ring[(k + 1) % ring.len()]];
        if (cur[0] - next[0]).hypot(cur[1] - next[1]) <= 1e-9 {
            continue; // duplicate of the next point (within 1 nm)
        }
        idx.push(i);
    }
    if idx.len() < 3 {
        return idx;
    }
    let mut kept: Vec<usize> = Vec::with_capacity(idx.len());
    let m = idx.len();
    for k in 0..m {
        let prev = pts2[idx[(k + m - 1) % m]];
        let cur = pts2[idx[k]];
        let next = pts2[idx[(k + 1) % m]];
        let e1 = (cur[0] - prev[0]).hypot(cur[1] - prev[1]);
        let e2 = (next[0] - cur[0]).hypot(next[1] - cur[1]);
        let cross = (cur[0] - prev[0]) * (next[1] - cur[1])
            - (cur[1] - prev[1]) * (next[0] - cur[0]);
        if e1 > 0.0 && e2 > 0.0 && cross.abs() <= 1e-12 * e1 * e2 {
            continue; // collinear
        }
        kept.push(idx[k]);
    }
    kept
}

/// Twice the signed area of a ring (combined indices into `pts2`).
fn ring_area2(ring: &[usize], pts2: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for k in 0..ring.len() {
        let p = pts2[ring[k]];
        let q = pts2[ring[(k + 1) % ring.len()]];
        a += p[0] * q[1] - q[0] * p[1];
    }
    a
}

/// Split a self-touching ("pinched") ring at its repeated vertices into
/// simple rings. SketchUp stores two adjacent openings as ONE hole ring
/// joined by a zero-width slit (measured on SD-02: a 10-point hole ring
/// that is really two window rectangles sharing a slit edge) — ear
/// clipping a pinched ring fans triangles straight across the openings.
/// Each split separates one loop at the repeated point; the leftover
/// slit pieces have fewer than 3 points and are dropped. Recursion
/// terminates because both parts are strictly shorter than the input.
fn split_pinched_ring(ring: &[usize], pts2: &[[f64; 2]]) -> Vec<Vec<usize>> {
    for i in 0..ring.len() {
        for j in (i + 1)..ring.len() {
            if pts2[ring[i]] == pts2[ring[j]] {
                let mut out = split_pinched_ring(&ring[i..j], pts2);
                let mut rest: Vec<usize> = ring[j..].to_vec();
                rest.extend_from_slice(&ring[..i]);
                out.extend(split_pinched_ring(&rest, pts2));
                return out;
            }
        }
    }
    if ring.len() < 3 {
        Vec::new()
    } else {
        vec![ring.to_vec()]
    }
}

/// Is point `p` inside the ring (combined indices into `pts2`) or on its
/// boundary? Even-odd ray casting, with an explicit on-edge check because
/// ray casting is meaningless exactly on an edge.
fn point_in_or_on(p: [f64; 2], ring: &[usize], pts2: &[[f64; 2]]) -> bool {
    let mut inside = false;
    for k in 0..ring.len() {
        let a = pts2[ring[k]];
        let b = pts2[ring[(k + 1) % ring.len()]];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x {
                inside = !inside;
            }
        }
        if point_on_segment(p, a, b) {
            return true;
        }
    }
    inside
}

/// Is the bridge segment h->v free of crossings with the edges of `ring`
/// (the boundary built so far) and every hole in `holes` — including
/// holes not bridged yet, so a bridge never cuts through a neighbouring
/// opening? Edges incident to h or v are skipped — the segment
/// starts/ends there. An edge the bridge endpoint lies ON is skipped
/// too: 32 of SD-02's holes touch the outer boundary, so a bridge from
/// a boundary-touching hole vertex runs along that edge and must not be
/// rejected for touching the very edge it starts on.
fn bridge_visible(
    ring: &[usize],
    holes: &[Vec<usize>],
    pts2: &[[f64; 2]],
    h: usize,
    v: usize,
) -> bool {
    if h == v {
        return true;
    }
    let (a, b) = (pts2[h], pts2[v]);
    let clear = |edges: &[usize]| -> bool {
        for k in 0..edges.len() {
            let e0 = edges[k];
            let e1 = edges[(k + 1) % edges.len()];
            if e0 == h || e0 == v || e1 == h || e1 == v {
                continue;
            }
            if point_on_segment(a, pts2[e0], pts2[e1])
                || point_on_segment(b, pts2[e0], pts2[e1])
            {
                continue;
            }
            if segments_cross(a, b, pts2[e0], pts2[e1]) {
                return false;
            }
        }
        true
    };
    if !clear(ring) {
        return false;
    }
    holes.iter().all(|hole| clear(hole))
}

/// Triangulate a face with holes: bridge every hole into the outer ring
/// (a zero-width "slit" from a hole vertex to the nearest visible vertex
/// of the ring built so far) and ear-clip the merged ring.
/// `outer` is the face's outer ring, `holes` its hole rings, all in
/// metres, all coplanar. Returns index triples into the concatenated
/// point list (outer first, then the holes in order), or `None` if a hole
/// cannot be bridged (e.g. it lies outside the outer ring) — the caller
/// then skips the face, as before.
///
/// SketchUp stores hole rings with the SAME winding as the outer ring
/// (measured on SD-02: all 270 holes), so each hole is reversed before
/// splicing: the merged ring's signed area is outer minus holes, and the
/// ear clipper's winding test stays correct. A hole ring that is really
/// two openings joined by a zero-width slit is split into simple rings
/// first (`split_pinched_ring`).
pub fn triangulate_with_holes(
    outer: &[[f64; 3]],
    holes: &[Vec<[f64; 3]>],
) -> Option<Vec<[usize; 3]>> {
    if outer.len() < 3 {
        return None;
    }
    // Concatenated points: outer first, then each hole in order.
    let mut all: Vec<[f64; 3]> = outer.to_vec();
    let mut hole_ranges: Vec<(usize, usize)> = Vec::with_capacity(holes.len());
    for h in holes {
        hole_ranges.push((all.len(), h.len()));
        all.extend_from_slice(h);
    }
    let pts2 = project_rings(outer, &all);
    let mut merged = clean_ring(&(0..outer.len()).collect::<Vec<_>>(), &pts2);
    if merged.len() < 3 {
        return None;
    }
    let outer_area = ring_area2(&merged, &pts2);
    if outer_area.abs() < 1e-18 {
        return None;
    }
    // Split pinched hole rings (two openings stored as one ring) into
    // simple rings, THEN clean each part — in that order: cleaning drops
    // collinear points, and a pinch vertex often lies on a straight edge
    // (SD-02: the two windows' shared bottom edge), so cleaning first
    // would erase the pinch before splitting can see it. All parts get
    // opposite winding to the outer ring. A part that is not inside the
    // outer ring at all (a bogus "hole" outside the face) makes the
    // whole face unbridgeable — without this check the all-pairs bridge
    // search would happily attach an outside ring.
    let outer_clean = merged.clone();
    let mut simple_holes: Vec<Vec<usize>> = Vec::new();
    for (start, len) in hole_ranges {
        let raw: Vec<usize> = (start..start + len).collect();
        for part in split_pinched_ring(&raw, &pts2) {
            let mut hole = clean_ring(&part, &pts2);
            if hole.len() < 3 {
                continue; // degenerate part (a slit) — ignore it
            }
            if !hole
                .iter()
                .all(|&h| point_in_or_on(pts2[h], &outer_clean, &pts2))
            {
                return None;
            }
            if ring_area2(&hole, &pts2) * outer_area > 0.0 {
                hole.reverse(); // same winding as outer — flip it
            }
            simple_holes.push(hole);
        }
    }
    // Drop holes nested inside another hole (cafe FOOD+DISPLAY#4,
    // 2026-11-24: two near-identical circles at the same spot, the
    // smaller ~1 mm inside the bigger). A nested hole removes material
    // that is already removed, so dropping it does not change the face
    // — but bridging it breaks the slit construction: even-odd ray
    // casting counts the annulus between the two as face material
    // (outer + inner + outer = 3 crossings) and the clipper fills it.
    // Largest first, so chains (A inside B inside C) resolve in one
    // pass and exactly-identical holes keep only the first.
    {
        let mut order: Vec<usize> = (0..simple_holes.len()).collect();
        order.sort_by(|&a, &b| {
            ring_area2(&simple_holes[b], &pts2)
                .abs()
                .partial_cmp(&ring_area2(&simple_holes[a], &pts2).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut keep = vec![true; simple_holes.len()];
        for (oi, &hi) in order.iter().enumerate() {
            for &hj in &order[..oi] {
                if keep[hj]
                    && simple_holes[hi]
                        .iter()
                        .all(|&h| point_in_or_on(pts2[h], &simple_holes[hj], &pts2))
                {
                    keep[hi] = false;
                    break;
                }
            }
        }
        let mut filtered: Vec<Vec<usize>> = Vec::with_capacity(simple_holes.len());
        for (i, hole) in simple_holes.into_iter().enumerate() {
            if keep[i] {
                filtered.push(hole);
            }
        }
        simple_holes = filtered;
    }
    // The true bridge edges, as 3D point pairs — the clipper must know
    // exactly which doubled edges are zero-width cuts (see
    // `triangulate_ring_with_bridges`); inferring them from the merged
    // ring mislabels real boundary segments shared by touching holes.
    let mut bridge_pairs: Vec<([f64; 3], [f64; 3])> = Vec::new();
    // Bridge endpoints already used by an earlier hole. Two bridges
    // sharing one ring vertex pinch the merged ring at that vertex
    // (three lobes meet there) and ear-clipping then emits triangles
    // across the holes: the cafe letter "B" (2026-11-24) bridged BOTH
    // counters to the same notch vertex and its upper counter got
    // covered. So prefer an endpoint no earlier bridge used; only if
    // no unused endpoint is visible do we fall back to a used one
    // (the old behaviour — a face that cannot be bridged otherwise
    // is no worse than before).
    let mut used_points: std::collections::HashSet<(u64, u64)> =
        std::collections::HashSet::new();
    for hole in &simple_holes {
        // Shortest visible bridge between ANY hole vertex and ANY vertex
        // of the ring built so far. The rightmost vertex alone is not
        // enough: on SD-02 two big round holes sit 5 mm apart with 5 mm
        // to the outer boundary, so the rightmost vertex's view is
        // blocked on every side (its own hole to the left, the neighbour
        // to the right) while the topmost vertex bridges out cleanly.
        let mut best: Option<(usize, usize, f64)> = None;
        for allow_used in [false, true] {
            for (h_pos, &h) in hole.iter().enumerate() {
                for (v_pos, &v) in merged.iter().enumerate() {
                    if !allow_used
                        && (used_points.contains(&(
                            pts2[h][0].to_bits(),
                            pts2[h][1].to_bits(),
                        )) || used_points.contains(&(
                            pts2[v][0].to_bits(),
                            pts2[v][1].to_bits(),
                        )))
                    {
                        continue;
                    }
                    let d2 = (pts2[v][0] - pts2[h][0]).powi(2)
                        + (pts2[v][1] - pts2[h][1]).powi(2);
                    if best.map_or(true, |(_, _, bd)| d2 < bd)
                        && bridge_visible(&merged, &simple_holes, &pts2, h, v)
                    {
                        best = Some((h_pos, v_pos, d2));
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        let Some((h_pos, v_pos, _)) = best else {
            return None;
        };
        used_points.insert((
            pts2[merged[v_pos]][0].to_bits(),
            pts2[merged[v_pos]][1].to_bits(),
        ));
        used_points.insert((
            pts2[hole[h_pos]][0].to_bits(),
            pts2[hole[h_pos]][1].to_bits(),
        ));
        bridge_pairs.push((all[merged[v_pos]], all[hole[h_pos]]));
        // Splice the hole in at v_pos: [..., V, H, ..., H, V, ...].
        let mut new_merged = Vec::with_capacity(merged.len() + hole.len() + 1);
        new_merged.extend_from_slice(&merged[..=v_pos]);
        for k in 0..hole.len() {
            new_merged.push(hole[(h_pos + k) % hole.len()]);
        }
        new_merged.push(hole[h_pos]);
        new_merged.extend_from_slice(&merged[v_pos..]);
        merged = new_merged;
    }
    if std::env::var("ARUNIKA_DEBUG_TRI").is_ok() {
        let m2: Vec<[f64; 2]> = merged.iter().map(|&i| pts2[i]).collect();
        eprintln!("[tri] merged ring ({} pts): {m2:?}", merged.len());
    }
    let merged3: Vec<[f64; 3]> = merged.iter().map(|&i| all[i]).collect();
    let tris = triangulate_ring_with_bridges(&merged3, &bridge_pairs);
    Some(
        tris.into_iter()
            .map(|[a, b, c]| [merged[a], merged[b], merged[c]])
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        back_variant_offset_mm, coplanar_covers, dedup_coplanar_faces, triangulate_ring,
        FacePlane,
    };

    fn plane(n: [f64; 3], d: f64, lo: [f64; 2], hi: [f64; 2], front: Option<u16>) -> FacePlane {
        let area = (hi[0] - lo[0]) * (hi[1] - lo[1]);
        FacePlane {
            n,
            d,
            ax: (0, 2),
            lo,
            hi,
            area,
            front,
            has_holes: false,
        }
    }

    /// TV.skp case 2026-11-24: the old menu image (material 1) covered by
    /// the new image (material 2) on exactly the same plane — the old face
    /// is dropped, the new face is kept (same as SketchUp).
    #[test]
    fn dedup_keeps_later_menu_face() {
        let old = plane([0.0, -0.96, -0.29], 0.0, [0.95, 0.0], [1.89, 0.53], Some(1));
        let new = plane([0.0, -0.96, -0.29], 0.0, [0.95, 0.0], [1.88, 0.52], Some(2));
        assert!(coplanar_covers(&old, &new, Some(0.49), Some(0.48)));
        assert_eq!(
            dedup_coplanar_faces(&[old, new], &|_| Some(1.0)),
            vec![Some(1), None]
        );
    }

    #[test]
    fn dedup_ignores_same_material_and_other_plane() {
        let a = plane([0.0, 0.0, 1.0], 0.0, [0.0, 0.0], [1.0, 1.0], Some(1));
        let same_mat = plane([0.0, 0.0, 1.0], 0.0, [0.0, 0.0], [1.0, 1.0], Some(1));
        let other_plane = plane([0.0, 0.0, 1.0], 0.05, [0.0, 0.0], [1.0, 1.0], Some(2));
        let half_cover = plane([0.0, 0.0, 1.0], 0.0, [0.5, 0.0], [1.5, 1.0], Some(2));
        assert!(!coplanar_covers(&a, &same_mat, Some(1.0), Some(1.0)));
        assert!(!coplanar_covers(&a, &other_plane, Some(1.0), Some(1.0)));
        assert!(!coplanar_covers(&a, &half_cover, Some(1.0), Some(1.0)));
        assert_eq!(
            dedup_coplanar_faces(&[a, same_mat, other_plane, half_cover], &|_| Some(1.0)),
            vec![None, None, None, None]
        );
    }

    /// A "folded" ring is not solid: measured on TV.skp, 'TV MENU B'
    /// triangulation is only a 0.0034 m2 sliver of a 0.49 m2 AABB — a face
    /// like that does not join the dedup even when its AABB is 95% covered.
    #[test]
    fn dedup_ignores_non_solid_face() {
        let hook = plane([0.0, 0.0, 1.0], 0.0, [0.0, 0.0], [1.0, 1.0], Some(1));
        let cover = plane([0.0, 0.0, 1.0], 0.0, [0.0, 0.0], [1.0, 1.0], Some(2));
        assert!(!coplanar_covers(&hook, &cover, Some(0.003), Some(1.0)));
        assert!(!coplanar_covers(&cover, &hook, Some(1.0), Some(0.003)));
        assert_eq!(
            dedup_coplanar_faces(&[hook, cover], &|i| Some(if i == 0 { 0.003 } else { 1.0 })),
            vec![None, None]
        );
    }

    #[test]
    fn back_variant_offset_only_when_transparent() {
        // Back-emission shift rule (user report 2026-11-25:
        // two coplanar transparent textures flickering).
        assert_eq!(back_variant_offset_mm(1.0), 0.0, "opaque is not shifted");
        assert_eq!(back_variant_offset_mm(0.99), 0.0, "threshold 0.99");
        assert_eq!(back_variant_offset_mm(0.5), 1.0, "transparent shifts 1 mm");
        assert_eq!(back_variant_offset_mm(0.0), 1.0, "fully transparent too");
    }

    fn area2_of(pts: &[[f64; 3]], tris: &[[usize; 3]]) -> f64 {
        // Sum of signed 2D areas (XY plane) of the emitted triangles.
        let mut a = 0.0;
        for [i, j, k] in tris {
            let (p, q, r) = (pts[*i], pts[*j], pts[*k]);
            a += (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]);
        }
        a / 2.0
    }

    fn poly_area2(pts: &[[f64; 3]]) -> f64 {
        let mut a = 0.0;
        for i in 0..pts.len() {
            let p = pts[i];
            let q = pts[(i + 1) % pts.len()];
            a += p[0] * q[1] - q[0] * p[1];
        }
        a / 2.0
    }

    fn centroid_inside(pts: &[[f64; 3]], tri: [usize; 3]) -> bool {
        // Centroid of an ear-clipped triangle must lie inside the polygon
        // (even-odd ray casting in the XY plane).
        let c = [
            (pts[tri[0]][0] + pts[tri[1]][0] + pts[tri[2]][0]) / 3.0,
            (pts[tri[0]][1] + pts[tri[1]][1] + pts[tri[2]][1]) / 3.0,
        ];
        let mut inside = false;
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            if (a[1] > c[1]) != (b[1] > c[1]) {
                let x = a[0] + (c[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                if c[0] < x {
                    inside = !inside;
                }
            }
        }
        inside
    }

    #[test]
    fn triangulate_convex_quad() {
        let pts = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let tris = triangulate_ring(&pts);
        assert_eq!(tris.len(), 2);
        assert!((area2_of(&pts, &tris) - poly_area2(&pts)).abs() < 1e-9);
    }

    #[test]
    fn triangulate_concave_l_shape() {
        // L-shape: a fan from vertex 0 puts 2 of its 4 triangles outside.
        let pts = [
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
        ];
        let tris = triangulate_ring(&pts);
        assert_eq!(tris.len(), 4);
        assert!((area2_of(&pts, &tris) - poly_area2(&pts)).abs() < 1e-9);
        for t in &tris {
            assert!(centroid_inside(&pts, *t), "triangle {t:?} outside the L-shape");
        }
    }

    #[test]
    fn triangulate_concave_notch() {
        // Arrow/notch shape: the reflex vertex must never become an ear tip.
        let pts = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 4.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 4.0, 0.0],
        ];
        let tris = triangulate_ring(&pts);
        assert_eq!(tris.len(), 3);
        assert!((area2_of(&pts, &tris) - poly_area2(&pts)).abs() < 1e-9);
        for t in &tris {
            assert!(centroid_inside(&pts, *t), "triangle {t:?} outside the notch");
        }
    }

    #[test]
    fn triangulate_collinear_point_dropped() {
        // A point lying on a straight edge carries no shape: 5 points -> 2 triangles.
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let tris = triangulate_ring(&pts);
        assert_eq!(tris.len(), 2);
        assert!((area2_of(&pts, &tris) - poly_area2(&pts)).abs() < 1e-9);
    }

    #[test]
    fn triangulate_degenerate_returns_empty() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ];
        assert!(triangulate_ring(&pts).is_empty());
        assert!(triangulate_ring(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]).is_empty());
    }

    // --- faces with holes (triangulate_with_holes) ---

    use super::triangulate_with_holes;

    fn holes_area2(outer: &[[f64; 3]], holes: &[Vec<[f64; 3]>], tris: &[[usize; 3]]) -> f64 {
        // Sum of signed 2D areas of the emitted triangles (XY plane).
        // Concatenated point list: outer first, then holes in order.
        let mut all: Vec<[f64; 3]> = outer.to_vec();
        for h in holes {
            all.extend_from_slice(h);
        }
        let mut a = 0.0;
        for [i, j, k] in tris {
            let (p, q, r) = (all[*i], all[*j], all[*k]);
            a += (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]);
        }
        a / 2.0
    }

    fn holes_expected_area(outer: &[[f64; 3]], holes: &[Vec<[f64; 3]>]) -> f64 {
        poly_area2(outer) - holes.iter().map(|h| poly_area2(h).abs()).sum::<f64>()
    }

    fn centroid_in_face(
        outer: &[[f64; 3]],
        holes: &[Vec<[f64; 3]>],
        tri: [usize; 3],
    ) -> bool {
        // Centroid inside the outer ring and outside every hole.
        let mut all: Vec<[f64; 3]> = outer.to_vec();
        for h in holes {
            all.extend_from_slice(h);
        }
        let c = [
            (all[tri[0]][0] + all[tri[1]][0] + all[tri[2]][0]) / 3.0,
            (all[tri[0]][1] + all[tri[1]][1] + all[tri[2]][1]) / 3.0,
        ];
        let inside = |poly: &[[f64; 3]]| -> bool {
            let mut inside = false;
            for i in 0..poly.len() {
                let a = poly[i];
                let b = poly[(i + 1) % poly.len()];
                if (a[1] > c[1]) != (b[1] > c[1]) {
                    let x = a[0] + (c[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                    if c[0] < x {
                        inside = !inside;
                    }
                }
            }
            inside
        };
        // On a ring's boundary (within 1 nm): a valid triangle's centroid
        // can graze the hole's edge exactly (integer test coordinates) —
        // ray casting is meaningless there, so boundary counts as inside.
        let on = |poly: &[[f64; 3]]| -> bool {
            for i in 0..poly.len() {
                let a = poly[i];
                let b = poly[(i + 1) % poly.len()];
                let ab = [b[0] - a[0], b[1] - a[1]];
                let ap = [c[0] - a[0], c[1] - a[1]];
                let len2 = ab[0] * ab[0] + ab[1] * ab[1];
                if len2 == 0.0 {
                    continue;
                }
                let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / len2).clamp(0.0, 1.0);
                let d2 = (ap[0] - t * ab[0]).powi(2) + (ap[1] - t * ab[1]).powi(2);
                if d2 < 1e-18 {
                    return true;
                }
            }
            false
        };
        (inside(outer) || on(outer)) && holes.iter().all(|h| !inside(h) || on(h))
    }

    #[test]
    fn triangulate_square_with_square_hole() {
        // 4x4 square with a 1x1 hole in the middle: 8 triangles, area 15.
        let outer = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 4.0, 0.0],
            [0.0, 4.0, 0.0],
        ];
        let hole = vec![
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
        ];
        let tris = triangulate_with_holes(&outer, &[hole.clone()]).expect("bridges");
        // Merged ring: 4 outer + 4 hole + 2 slit copies = 10 vertices -> 8 tris.
        assert_eq!(tris.len(), 8);
        assert!((holes_area2(&outer, &[hole.clone()], &tris) - 15.0).abs() < 1e-9);
        for t in &tris {
            assert!(
                centroid_in_face(&outer, &[hole.clone()], *t),
                "triangle {t:?} outside the holed square"
            );
        }
    }

    #[test]
    fn triangulate_hole_same_winding_as_outer() {
        // SketchUp stores holes with the SAME winding as the outer ring
        // (measured on SD-02: all 270). The function must flip the hole
        // itself; the result is identical to the opposite-winding input.
        let outer = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 4.0, 0.0],
            [0.0, 4.0, 0.0],
        ];
        let hole_ccw = vec![
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
        ];
        let mut hole_cw = hole_ccw.clone();
        hole_cw.reverse();
        let a = triangulate_with_holes(&outer, &[hole_ccw]).expect("bridges");
        let b = triangulate_with_holes(&outer, &[hole_cw]).expect("bridges");
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), 8);
    }

    #[test]
    fn triangulate_two_holes_and_l_shape() {
        // L-shape outer with two rectangular holes.
        let outer = [
            [0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [6.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
            [2.0, 6.0, 0.0],
            [0.0, 6.0, 0.0],
        ];
        let hole1 = vec![
            [0.5, 0.5, 0.0],
            [1.5, 0.5, 0.0],
            [1.5, 1.5, 0.0],
            [0.5, 1.5, 0.0],
        ];
        let hole2 = vec![
            [3.0, 0.5, 0.0],
            [5.0, 0.5, 0.0],
            [5.0, 1.5, 0.0],
            [3.0, 1.5, 0.0],
        ];
        let holes = [hole1, hole2];
        let tris = triangulate_with_holes(&outer, &holes).expect("bridges");
        // Outer area 20, holes 1 + 2 = 3 -> 17.
        assert!(
            (holes_area2(&outer, &holes, &tris) - holes_expected_area(&outer, &holes)).abs()
                < 1e-9
        );
        for t in &tris {
            assert!(
                centroid_in_face(&outer, &holes, *t),
                "triangle {t:?} outside the holed L-shape"
            );
        }
    }

    #[test]
    fn triangulate_hole_outside_outer_returns_none() {
        // A hole outside its outer ring cannot be bridged — None, so the
        // caller skips the face instead of emitting garbage.
        let outer = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 4.0, 0.0],
            [0.0, 4.0, 0.0],
        ];
        let hole = vec![
            [5.0, 5.0, 0.0],
            [6.0, 5.0, 0.0],
            [6.0, 6.0, 0.0],
            [5.0, 6.0, 0.0],
        ];
        assert!(triangulate_with_holes(&outer, &[hole]).is_none());
    }

    #[test]
    fn triangulate_pinched_hole_two_rects_one_ring() {
        // SketchUp stores two adjacent openings as ONE hole ring joined
        // by a zero-width slit (real SD-02 data: a 10-point ring that is
        // really two window rectangles). The face is a 1.4 x 2.15 rect
        // minus rect A [0.25,0.875]x[0.05,2.1] and rect B
        // [0.925,1.55]x[0.05,2.1]: area 3.01 - 1.28125 - 1.28125.
        let outer = [
            [0.2, 0.0, 0.0],
            [1.6, 0.0, 0.0],
            [1.6, 2.15, 0.0],
            [0.2, 2.15, 0.0],
        ];
        let hole = vec![
            [0.875, 2.1, 0.0],
            [0.25, 2.1, 0.0],
            [0.25, 0.05, 0.0],
            [0.875, 0.05, 0.0],
            [0.925, 0.05, 0.0],
            [1.55, 0.05, 0.0],
            [1.55, 2.1, 0.0],
            [0.925, 2.1, 0.0],
            [0.925, 0.05, 0.0],
            [0.875, 0.05, 0.0],
        ];
        let tris = triangulate_with_holes(&outer, &[hole.clone()]).expect("bridges");
        let expected = 1.4 * 2.15 - 0.625 * 2.05 - 0.625 * 2.05;
        assert!(
            (holes_area2(&outer, &[hole.clone()], &tris) - expected).abs() < 1e-9,
            "area mismatch: got {} expected {expected}",
            holes_area2(&outer, &[hole.clone()], &tris)
        );
        for t in &tris {
            assert!(
                centroid_in_face(&outer, &[hole.clone()], *t),
                "triangle {t:?} outside the pinched-hole face"
            );
        }
    }

    #[test]
    fn triangulate_cafe_staircase_hole() {
        // Original cafe face 2026-11-24 (Component#47 > Group#102): outer 23
        // points, one 31-point hole shaped like a staircase/snake. Bench probe:
        // the old triangulation closed its hole (points inside the hole covered by
        // triangles), so the panel hole got filled in the render.
        let outer = [
            [0.182929, 0.169331, 0.0],
            [0.059142, 0.050955, 0.0],
            [0.066213, 0.044193, 0.0],
            [0.190000, 0.162569, 0.0],
            [0.190000, 0.136201, 0.0],
            [0.075858, 0.027048, 0.0],
            [0.082929, 0.020286, 0.0],
            [0.104142, 0.000000, 0.0],
            [0.084142, 0.000000, 0.0],
            [0.045000, 0.037431, 0.0],
            [0.020000, 0.013524, 0.0],
            [0.020000, 0.386476, 0.0],
            [0.045000, 0.362569, 0.0],
            [0.084142, 0.400000, 0.0],
            [0.104142, 0.400000, 0.0],
            [0.082929, 0.379714, 0.0],
            [0.075858, 0.372952, 0.0],
            [0.190000, 0.263799, 0.0],
            [0.190000, 0.237431, 0.0],
            [0.066213, 0.355807, 0.0],
            [0.059142, 0.349045, 0.0],
            [0.182929, 0.230669, 0.0],
            [0.150858, 0.200000, 0.0],
        ];
        let hole = vec![
            [0.129645, 0.200000, 0.0],
            [0.161716, 0.169331, 0.0],
            [0.030000, 0.043373, 0.0],
            [0.030000, 0.093507, 0.0],
            [0.060000, 0.093507, 0.0],
            [0.060000, 0.112633, 0.0],
            [0.080000, 0.112633, 0.0],
            [0.080000, 0.131759, 0.0],
            [0.100000, 0.131759, 0.0],
            [0.100000, 0.150885, 0.0],
            [0.120000, 0.150885, 0.0],
            [0.120000, 0.170010, 0.0],
            [0.140000, 0.170010, 0.0],
            [0.115503, 0.200000, 0.0],
            [0.140000, 0.229990, 0.0],
            [0.120000, 0.229990, 0.0],
            [0.120000, 0.249115, 0.0],
            [0.100000, 0.249115, 0.0],
            [0.100000, 0.268241, 0.0],
            [0.080000, 0.268241, 0.0],
            [0.080000, 0.287367, 0.0],
            [0.060000, 0.287367, 0.0],
            [0.060000, 0.306493, 0.0],
            [0.040000, 0.306493, 0.0],
            [0.040000, 0.252596, 0.0],
            [0.075000, 0.219126, 0.0],
            [0.095000, 0.200000, 0.0],
            [0.075000, 0.180874, 0.0],
            [0.030000, 0.137841, 0.0],
            [0.030000, 0.356627, 0.0],
            [0.161716, 0.230669, 0.0],
        ];
        let tris = triangulate_with_holes(&outer, &[hole.clone()]).expect("bridges");
        // Signed face area = sign(outer) * (|outer| - |hole|): this outer
        // face is CW (negative) — `holes_expected_area` (outer - |hole|)
        // is only correct for a CCW outer, so compute it directly here.
        let expected = poly_area2(&outer).signum()
            * (poly_area2(&outer).abs() - poly_area2(&hole).abs());
        assert!(
            (holes_area2(&outer, &[hole.clone()], &tris) - expected).abs() < 1e-9,
            "area mismatch: got {} expected {expected}",
            holes_area2(&outer, &[hole.clone()], &tris)
        );
        for t in &tris {
            assert!(
                centroid_in_face(&outer, &[hole.clone()], *t),
                "triangle {t:?} outside the staircase-hole face"
            );
        }
        // Probe-style check: points INSIDE a hole (hole centroid + points
        // halfway to each corner, filtered by ray-casting against the hole)
        // must not fall inside a resulting triangle.
        let mut all: Vec<[f64; 3]> = outer.to_vec();
        all.extend_from_slice(&hole);
        let n = hole.len();
        let cx = hole.iter().map(|p| p[0]).sum::<f64>() / n as f64;
        let cy = hole.iter().map(|p| p[1]).sum::<f64>() / n as f64;
        let in_hole = |p: [f64; 2]| -> bool {
            let mut inside = false;
            for i in 0..n {
                let a = hole[i];
                let b = hole[(i + 1) % n];
                if (a[1] > p[1]) != (b[1] > p[1]) {
                    let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                    if p[0] < x {
                        inside = !inside;
                    }
                }
            }
            inside
        };
        let in_tri = |p: [f64; 2], t: [usize; 3]| -> bool {
            let (a, b, c) = (all[t[0]], all[t[1]], all[t[2]]);
            let d = |p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]| {
                (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
            };
            let (d1, d2, d3) = (
                d(p, [a[0], a[1]], [b[0], b[1]]),
                d(p, [b[0], b[1]], [c[0], c[1]]),
                d(p, [c[0], c[1]], [a[0], a[1]]),
            );
            let neg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
            let pos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
            !(neg && pos)
        };
        let mut samples = vec![[cx, cy]];
        for v in hole.iter().step_by(3.max(n / 4)) {
            samples.push([(cx + v[0]) / 2.0, (cy + v[1]) / 2.0]);
        }
        for s in samples {
            if !in_hole(s) {
                continue;
            }
            for t in &tris {
                assert!(
                    !in_tri(s, *t),
                    "hole sample {s:?} covered by triangle {t:?}"
                );
            }
        }
    }

    #[test]
    fn triangulate_letter_b_two_counters() {
        // Original cafe face 2026-11-24 (ASIA'S BEST FROZ, letter "B"):
        // outer 25 points with a middle notch (concave) + 2 counters
        // of 11 points. Bench probe (holes_dump_probe, interior samples
        // with a 0.2 mm margin): point (1.2448, 0.3144) INSIDE the upper
        // counter covered by a resulting triangle — the letter counter filled in the render.
        let outer = [
            [1.300091, 0.288238, 0.001068],
            [1.308841, 0.280327, 0.001068],
            [1.314489, 0.269974, 0.001068],
            [1.316371, 0.258248, 0.001068],
            [1.315589, 0.249757, 0.001068],
            [1.313243, 0.242196, 0.001068],
            [1.309332, 0.235563, 0.001068],
            [1.303856, 0.229859, 0.001068],
            [1.296982, 0.225274, 0.001068],
            [1.288873, 0.221999, 0.001068],
            [1.268956, 0.219379, 0.001068],
            [1.202411, 0.219379, 0.001068],
            [1.202411, 0.362236, 0.001068],
            [1.266717, 0.362236, 0.001068],
            [1.286126, 0.359743, 0.001068],
            [1.294056, 0.356627, 0.001068],
            [1.300804, 0.352264, 0.001068],
            [1.306190, 0.346833, 0.001068],
            [1.310038, 0.340511, 0.001068],
            [1.312346, 0.333300, 0.001068],
            [1.313116, 0.325198, 0.001068],
            [1.311462, 0.313650, 0.001068],
            [1.306502, 0.304238, 0.001068],
            [1.298794, 0.297166, 0.001068],
            [1.288899, 0.292639, 0.001068],
        ];
        let hole0 = vec![
            [1.237210, 0.304441, 0.001068],
            [1.237210, 0.334356, 0.001068],
            [1.260002, 0.334356, 0.001068],
            [1.267557, 0.333390, 0.001068],
            [1.273128, 0.330490, 0.001068],
            [1.276561, 0.325758, 0.001068],
            [1.277706, 0.319296, 0.001068],
            [1.276561, 0.312861, 0.001068],
            [1.273128, 0.308206, 0.001068],
            [1.267557, 0.305383, 0.001068],
            [1.260002, 0.304441, 0.001068],
        ];
        let hole1 = vec![
            [1.262851, 0.247462, 0.001068],
            [1.237210, 0.247462, 0.001068],
            [1.237210, 0.279004, 0.001068],
            [1.262444, 0.279004, 0.001068],
            [1.270253, 0.277936, 0.001068],
            [1.276180, 0.274731, 0.001068],
            [1.279919, 0.269643, 0.001068],
            [1.281165, 0.262927, 0.001068],
            [1.279970, 0.256289, 0.001068],
            [1.276383, 0.251430, 0.001068],
            [1.270609, 0.248454, 0.001068],
        ];
        let holes = vec![hole0.clone(), hole1.clone()];
        let tris = triangulate_with_holes(&outer, &holes).expect("bridges");
        let expected = poly_area2(&outer).signum()
            * (poly_area2(&outer).abs()
                - poly_area2(&hole0).abs()
                - poly_area2(&hole1).abs());
        assert!(
            (holes_area2(&outer, &holes, &tris) - expected).abs() < 1e-9,
            "area mismatch: got {} expected {expected}",
            holes_area2(&outer, &holes, &tris)
        );
        for t in &tris {
            assert!(
                centroid_in_face(&outer, &holes, *t),
                "triangle {t:?} outside the letter-B face"
            );
        }
        // Probe-style check: interior samples of the upper counter (from the bench)
        // must not fall inside a resulting triangle.
        let mut all: Vec<[f64; 3]> = outer.to_vec();
        for h in &holes {
            all.extend_from_slice(h);
        }
        let s = [1.2448075401353833, 0.3144130573900802];
        for t in &tris {
            let (a, b, c) = (all[t[0]], all[t[1]], all[t[2]]);
            let d = |p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]| {
                (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
            };
            let (d1, d2, d3) = (
                d(s, [a[0], a[1]], [b[0], b[1]]),
                d(s, [b[0], b[1]], [c[0], c[1]]),
                d(s, [c[0], c[1]], [a[0], a[1]]),
            );
            let neg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
            let pos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
            assert!(
                neg && pos,
                "hole sample {s:?} covered by triangle {t:?}"
            );
        }
    }

    #[test]
    fn triangulate_nested_holes_inner_dropped() {
        // Original cafe face 2026-11-24 (FOOD+DISPLAY#4): 5 round holes,
        // two of them nested (a small circle ~1 mm inside
        // a big circle at the same spot). The inner hole does not
        // change the face (its material is already removed) but it breaks the
        // slit construction — even-odd ray casting counts the
        // annulus between them as material and the clipper fills it.
        // Simplified version: a 10x10 box, a 4x4 hole in the middle, a
        // 2x2 hole inside the first hole. The resulting area must be 100 - 16 = 84.
        let outer = [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
        ];
        let hole_a = vec![
            [3.0, 3.0, 0.0],
            [7.0, 3.0, 0.0],
            [7.0, 7.0, 0.0],
            [3.0, 7.0, 0.0],
        ];
        let hole_b = vec![
            [4.0, 4.0, 0.0],
            [6.0, 4.0, 0.0],
            [6.0, 6.0, 0.0],
            [4.0, 6.0, 0.0],
        ];
        let holes = vec![hole_a.clone(), hole_b.clone()];
        let tris = triangulate_with_holes(&outer, &holes).expect("bridges");
        assert!(
            (holes_area2(&outer, &holes, &tris) - 84.0).abs() < 1e-9,
            "area mismatch: got {} expected 84",
            holes_area2(&outer, &holes, &tris)
        );
        for t in &tris {
            assert!(
                centroid_in_face(&outer, &holes, *t),
                "triangle {t:?} outside the nested-holes face"
            );
        }
        // A point inside the inner hole (5,5) must not be covered.
        let mut all: Vec<[f64; 3]> = outer.to_vec();
        for h in &holes {
            all.extend_from_slice(h);
        }
        let s = [5.0, 5.0];
        for t in &tris {
            let (a, b, c) = (all[t[0]], all[t[1]], all[t[2]]);
            let d = |p1: [f64; 2], p2: [f64; 2], p3: [f64; 2]| {
                (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
            };
            let (d1, d2, d3) = (
                d(s, [a[0], a[1]], [b[0], b[1]]),
                d(s, [b[0], b[1]], [c[0], c[1]]),
                d(s, [c[0], c[1]], [a[0], a[1]]),
            );
            let neg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
            let pos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
            assert!(neg && pos, "nested-hole sample {s:?} covered by {t:?}");
        }
    }

    #[test]
    fn triangulate_hole_touching_boundary() {
        // Hole sharing a vertex with the outer ring (a door opening that
        // reaches the edge): the bridge is zero-length at the shared
        // vertex and the face still triangulates.
        let outer = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 4.0, 0.0],
            [0.0, 4.0, 0.0],
        ];
        // Hole from (2,0) on the bottom edge to (3,0)-(3,2)-(2,2).
        let hole = vec![
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
        ];
        let tris = triangulate_with_holes(&outer, &[hole.clone()]).expect("bridges");
        assert!(
            (holes_area2(&outer, &[hole.clone()], &tris)
                - holes_expected_area(&outer, &[hole.clone()]))
            .abs()
                < 1e-9,
            "area mismatch: got {} tris",
            tris.len()
        );
    }

    #[test]
    fn apply_pbr_default_block_changes_nothing() {
        // A plain converted file's PBR block (workflow 0, factors 1.0,
        // no maps — every block on SD-02) leaves the name heuristic
        // in charge: a "Steel" stays metal at roughness 0.35.
        use super::{apply_pbr, material_for_name};
        use arunika_core::{MaterialKind, Scene, Vec3};
        let mut mat = material_for_name("Steel", Vec3::new(0.8, 0.8, 0.8));
        let mut scene = Scene::default();
        apply_pbr(&mut mat, &skpwright::PbrMaterial::default(), &mut scene);
        assert!(!mat.pbr);
        assert_eq!(mat.kind, MaterialKind::Metal);
        assert_eq!(mat.roughness, 0.35);
        assert_eq!(mat.metallic, 1.0);
        assert_eq!(mat.normal_scale, 1.0, "default file scale is 1.0");
        assert_eq!(mat.occlusion_strength, 1.0, "default file AO strength is 1.0");
        assert!(scene.textures.is_empty());
    }

    #[test]
    fn apply_pbr_authored_factors_win() {
        // The file saying metallic 0.9 / roughness 0.3 decides, and a
        // dark albedo still becomes metal — the file is explicit, the
        // dark-metal guard is only a name-guess.
        use super::{apply_pbr, material_for_name};
        use arunika_core::{MaterialKind, Scene, Vec3};
        let mut mat = material_for_name("Steel", Vec3::new(0.08, 0.08, 0.08));
        assert_eq!(mat.kind, MaterialKind::Diffuse, "dark steel is diffuse by name");
        let mut scene = Scene::default();
        let pbr = skpwright::PbrMaterial {
            workflow: 1,
            metallic_factor: 0.9,
            roughness_factor: 0.3,
            ..Default::default()
        };
        apply_pbr(&mut mat, &pbr, &mut scene);
        assert!(mat.pbr);
        assert_eq!(mat.kind, MaterialKind::Metal);
        assert_eq!(mat.metallic, 0.9);
        assert_eq!(mat.roughness, 0.3);
    }

    #[test]
    fn apply_pbr_metallic_zero_unmetals() {
        // The file saying metallic 0 makes a "Steel" painted: kind
        // drops back to Diffuse and the file's roughness applies.
        use super::{apply_pbr, material_for_name};
        use arunika_core::{MaterialKind, Scene, Vec3};
        let mut mat = material_for_name("Steel", Vec3::new(0.8, 0.8, 0.8));
        let mut scene = Scene::default();
        let pbr = skpwright::PbrMaterial {
            workflow: 1,
            metallic_factor: 0.0,
            roughness_factor: 0.45,
            ..Default::default()
        };
        apply_pbr(&mut mat, &pbr, &mut scene);
        assert!(mat.pbr);
        assert_eq!(mat.kind, MaterialKind::Diffuse);
        assert_eq!(mat.metallic, 0.0);
        assert_eq!(mat.roughness, 0.45);
    }

    #[test]
    fn material_for_name_trilingual_keywords() {
        // French metal words and corrugated sheet are recognised like
        // their English and Indonesian counterparts.
        use super::material_for_name;
        use arunika_core::{MaterialKind, Vec3};
        let bright = Vec3::new(0.8, 0.8, 0.8);
        let mat = material_for_name("Acier brossé", bright);
        assert_eq!(mat.kind, MaterialKind::Metal, "acier is steel");
        assert_eq!(mat.roughness, 0.35, "flat metal roughness is 0.35");
        let mat = material_for_name("Tôle ondulée", bright);
        assert_eq!(mat.kind, MaterialKind::Metal, "ondulée is corrugated");
        assert_eq!(mat.roughness, 0.55, "corrugated roughness is 0.55");
        let mat = material_for_name("Baja ringan", bright);
        assert_eq!(mat.kind, MaterialKind::Metal, "baja is steel");
        let mat = material_for_name("Laiton poli", bright);
        assert_eq!(mat.kind, MaterialKind::Metal, "laiton is brass");
    }

    #[test]
    fn apply_emissive_trilingual_lamp() {
        // French "Lampe" glows like English "Neon" and Indonesian "Lampu".
        use super::{apply_emissive, material_for_name};
        use arunika_core::Vec3;
        let mut mat = material_for_name("Lampe salon", Vec3::new(1.0, 1.0, 1.0));
        apply_emissive("Lampe salon", &mut mat);
        assert!(mat.emission.x > 0.0, "lampe is emissive");
        let mut mat = material_for_name("Émissif blanc", Vec3::new(1.0, 1.0, 1.0));
        apply_emissive("Émissif blanc", &mut mat);
        assert!(mat.emission.x > 0.0, "émissif is emissive");
    }

    #[test]
    fn apply_pbr_maps_stored_only_when_enabled() {
        // An enabled normal slot stores its PNG in Scene::textures;
        // a disabled slot's PNG (stale data) is ignored.
        use super::apply_pbr;
        use arunika_core::{Material, Scene, Vec3};
        let mut mat = Material::diffuse(Vec3::new(0.8, 0.8, 0.8));
        mat.name = "PBR Wall".to_string();
        let mut scene = Scene::default();
        let slot = skpwright::PbrTexture {
            id: 1,
            path: "./normal.png".to_string(),
            file_name: "normal.png".to_string(),
            png: vec![1, 2, 3],
            other_attrs: vec![],
        };
        let pbr = skpwright::PbrMaterial {
            workflow: 1,
            enable_normal: true,
            enable_metalness: false,
            metallic: Some(slot.clone()),
            normal: Some(slot),
            ..Default::default()
        };
        apply_pbr(&mut mat, &pbr, &mut scene);
        assert!(mat.pbr);
        assert!(mat.normal_flip_green, "DirectX style (1) is the default");
        assert!(mat.normal_texture.is_some());
        assert_eq!(scene.textures.len(), 1);
        assert_eq!(scene.textures[0].name, "PBR Wall (normal)");
        assert!(mat.metallic_texture.is_none(), "disabled metallic slot ignored");
    }

    #[test]
    fn apply_pbr_map_strengths_stored_and_clamped() {
        // normalScale / occlusionStrength from the file are stored in Material
        // and clamped to the viewer slider range (0..=1).
        use super::apply_pbr;
        use arunika_core::{Material, Scene, Vec3};
        let mut mat = Material::diffuse(Vec3::new(0.8, 0.8, 0.8));
        let mut scene = Scene::default();
        let pbr = skpwright::PbrMaterial {
            workflow: 1,
            normal_scale: 0.5,
            occlusion_strength: 0.25,
            ..Default::default()
        };
        apply_pbr(&mut mat, &pbr, &mut scene);
        assert!(mat.pbr);
        assert_eq!(mat.normal_scale, 0.5);
        assert_eq!(mat.occlusion_strength, 0.25);
        // Outside the range they are clamped, not passed through raw.
        let pbr = skpwright::PbrMaterial {
            workflow: 1,
            normal_scale: 2.0,
            occlusion_strength: -0.5,
            ..Default::default()
        };
        apply_pbr(&mut mat, &pbr, &mut scene);
        assert_eq!(mat.normal_scale, 1.0);
        assert_eq!(mat.occlusion_strength, 0.0);
    }

    #[test]
    fn image_placement_transforms_are_metres() {
        // `mat_of_13` copies skpwright's private `mat_of`: the 3×3
        // passes through, t[9..12] are inches -> metres. An identity
        // placement stays identity; a 39.37 in (= 1 m) X shift lands
        // at 1.0 m.
        use super::{mat_mul_16, mat_of_13};
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(mat_of_13(&id)[..], mat_mul_16(&mat_of_13(&id), &mat_of_13(&id))[..]);
        let mut shift = id;
        shift[9] = 39.370_079;
        let m = mat_of_13(&shift);
        assert!((m[3] - 1.0).abs() < 1e-6, "39.37 in = 1 m, got {}", m[3]);
        assert_eq!(m[15], 1.0);
    }

    /// Update 30 — back UVs are NO LONGER flipped: triangles of the
    /// "(back)" variant must carry the SAME UVs as their
    /// "(front)" twin on the same vertex, for faces whose front FTC
    /// == back FTC in the file (SketchUp displays a two-sided texture
    /// as a mirror from behind — the mirror comes from the viewing
    /// angle + winding, not from flipped UVs). Pairs are
    /// matched by identical vertex positions (0.1 mm) + node + base
    /// material name; UVs are compared per vertex because the back
    /// winding is rewound. On SD-02 (measured by `back_uv_probe`):
    /// 13,926 pairs, 13,228 SAME, 0 MIRROR-U, 698 OTHER — of
    /// which the 698 are faces whose back FTC genuinely differs in the file
    /// (not a mirror), so they MAY differ. What this test guards:
    /// this: the SAME population stays dominant (the old flip would turn
    /// them all into MIRROR-U) and there is no MIRROR-U pair.
    /// Skipped when SD-02 is not present on this machine.
    #[test]
    fn back_variant_uv_matches_front_variant() {
        use std::collections::HashMap;
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .unwrap_or_default();
        let path = std::path::PathBuf::from(home)
            .join("workspace/user/files/SD-02_1_a6uf.skp");
        if !path.exists() {
            eprintln!("skip: SD-02 not found in {}", path.display());
            return;
        }
        let scene = crate::load_model(&path).expect("SD-02 loads");
        type Qv = (i64, i64, i64);
        let q = |v: [f32; 3]| {
            (
                (v[0] * 10.0).round() as i64,
                (v[1] * 10.0).round() as i64,
                (v[2] * 10.0).round() as i64,
            )
        };
        let mut pairs: HashMap<(usize, String, [Qv; 3]), (Vec<usize>, Vec<usize>)> =
            HashMap::new();
        for (ti, tri) in scene.triangles.iter().enumerate() {
            let name = &scene.materials[tri.material].name;
            let (base, front) = if let Some(b) = name.strip_suffix(" (front)") {
                (b.to_string(), true)
            } else if let Some(b) = name.strip_suffix(" (back)") {
                (b.to_string(), false)
            } else {
                continue;
            };
            let mut vs = [
                q(tri.v0.to_array()),
                q(tri.v1.to_array()),
                q(tri.v2.to_array()),
            ];
            vs.sort_unstable();
            let e = pairs
                .entry((tri.node, base, vs))
                .or_insert_with(|| (Vec::new(), Vec::new()));
            if front {
                e.0.push(ti);
            } else {
                e.1.push(ti);
            }
        }
        let mut n_pair = 0usize;
        let mut n_same = 0usize;
        let mut n_mirror = 0usize;
        for (_, (fronts, backs)) in &pairs {
            for (&fi, &bi) in fronts.iter().zip(backs.iter()) {
                let ft = &scene.triangles[fi];
                let bt = &scene.triangles[bi];
                let bmap: HashMap<Qv, [f32; 2]> = [bt.v0, bt.v1, bt.v2]
                    .iter()
                    .zip(bt.uv.iter())
                    .map(|(v, uv)| (q(v.to_array()), *uv))
                    .collect();
                if bmap.len() != 3 {
                    continue;
                }
                n_pair += 1;
                let mut max_du = 0.0f32;
                let mut max_dv = 0.0f32;
                let mut centers = Vec::new();
                let mut ok = true;
                for (v, uv) in [ft.v0, ft.v1, ft.v2].iter().zip(ft.uv.iter()) {
                    match bmap.get(&q(v.to_array())) {
                        Some(buv) => {
                            max_du = max_du.max((uv[0] - buv[0]).abs());
                            max_dv = max_dv.max((uv[1] - buv[1]).abs());
                            centers.push(0.5 * (uv[0] + buv[0]));
                        }
                        None => ok = false,
                    }
                }
                if !ok {
                    continue;
                }
                let mirrored = centers
                    .windows(2)
                    .all(|w| (w[0] - w[1]).abs() < 1e-3);
                if max_du < 1e-4 && max_dv < 1e-4 {
                    n_same += 1;
                } else if mirrored && max_dv < 1e-3 {
                    n_mirror += 1;
                }
            }
        }
        assert!(n_pair > 100, "SD-02 must have front/back pairs, found {n_pair}");
        assert!(
            n_same > 10_000,
            "back UV must equal front UV for same-FTC faces (SAME={n_same} of {n_pair} pairs; old flip turned everything into MIRROR-U)"
        );
        assert_eq!(
            n_mirror, 0,
            "no pair may have a back UV that is a U-mirror of the front (MIRROR-U={n_mirror})"
        );
    }

    #[test]
    fn global_coplanar_drops_earlier_identical_concave_logo() {
        use super::{build_emitted_face_meta, resolve_global_coplanar_faces, Stats};
        use arunika_core::{Material, Scene, Triangle, Vec3};

        let mut scene = Scene::new();
        let yellow = scene.add_material(Material::diffuse(Vec3::new(1.0, 1.0, 0.0)));
        let pink = scene.add_material(Material::diffuse(Vec3::new(1.0, 0.4, 0.8)));

        let push_l = |scene: &mut Scene, mat: usize, z: f32| -> (usize, usize) {
            let start = scene.triangles.len();
            scene.triangles.push(Triangle::new(
                Vec3::new(0.0, 0.0, z),
                Vec3::new(300.0, 0.0, z),
                Vec3::new(300.0, 100.0, z),
                mat,
            ));
            scene.triangles.push(Triangle::new(
                Vec3::new(0.0, 0.0, z),
                Vec3::new(300.0, 100.0, z),
                Vec3::new(0.0, 100.0, z),
                mat,
            ));
            scene.triangles.push(Triangle::new(
                Vec3::new(0.0, 100.0, z),
                Vec3::new(100.0, 100.0, z),
                Vec3::new(100.0, 300.0, z),
                mat,
            ));
            scene.triangles.push(Triangle::new(
                Vec3::new(0.0, 100.0, z),
                Vec3::new(100.0, 300.0, z),
                Vec3::new(0.0, 300.0, z),
                mat,
            ));
            (start, scene.triangles.len())
        };

        let (s0, e0) = push_l(&mut scene, yellow, 0.0);
        let (s1, e1) = push_l(&mut scene, pink, 0.02);
        let faces = vec![
            build_emitted_face_meta(&scene, 1, s0, e0, yellow).unwrap(),
            build_emitted_face_meta(&scene, 2, s1, e1, pink).unwrap(),
        ];
        let mut stats = Stats::default();
        resolve_global_coplanar_faces(&mut scene, &faces, &mut stats);

        assert_eq!(stats.global_dedup_skipped, 1, "old logo must be discarded");
        assert_eq!(scene.triangles.len(), 4);
        assert!(scene.triangles.iter().all(|t| t.material == pink), "only the newest logo remains");
    }

    #[test]
    fn global_coplanar_offsets_later_partial_sticker_and_keeps_backing() {
        use super::{build_emitted_face_meta, resolve_global_coplanar_faces, Stats};
        use arunika_core::{Material, Scene, Triangle, Vec3};

        let mut scene = Scene::new();
        let wall = scene.add_material(Material::diffuse(Vec3::splat(0.5)));
        let sticker = scene.add_material(Material::diffuse(Vec3::new(1.0, 0.2, 0.6)));
        let label = scene.add_material(Material::diffuse(Vec3::ONE));

        let push_rect = |scene: &mut Scene, x0: f32, y0: f32, x1: f32, y1: f32, mat: usize| {
            let s = scene.triangles.len();
            scene.triangles.push(Triangle::new(
                Vec3::new(x0, y0, 0.0),
                Vec3::new(x1, y0, 0.0),
                Vec3::new(x1, y1, 0.0),
                mat,
            ));
            scene.triangles.push(Triangle::new(
                Vec3::new(x0, y0, 0.0),
                Vec3::new(x1, y1, 0.0),
                Vec3::new(x0, y1, 0.0),
                mat,
            ));
            (s, scene.triangles.len())
        };

        let (s0, e0) = push_rect(&mut scene, 0.0, 0.0, 1000.0, 1000.0, wall);
        let (s1, e1) = push_rect(&mut scene, 200.0, 200.0, 600.0, 600.0, sticker);
        let (s2, e2) = push_rect(&mut scene, 300.0, 300.0, 450.0, 450.0, label);
        let faces = vec![
            build_emitted_face_meta(&scene, 1, s0, e0, wall).unwrap(),
            build_emitted_face_meta(&scene, 2, s1, e1, sticker).unwrap(),
            build_emitted_face_meta(&scene, 3, s2, e2, label).unwrap(),
        ];
        let mut stats = Stats::default();
        resolve_global_coplanar_faces(&mut scene, &faces, &mut stats);

        assert_eq!(stats.global_dedup_skipped, 0, "back wall must not be discarded");
        assert_eq!(stats.coplanar_offset_applied, 2, "stickers and labels must be lifted in steps");
        assert!((scene.triangles[0].v0.z - 0.0).abs() < 1e-4, "wall stays at z=0");
        assert!((scene.triangles[2].v0.z - 1.5).abs() < 1e-4, "sticker rises 1.5 mm");
        assert!((scene.triangles[4].v0.z - 3.0).abs() < 1e-4, "label rises 3.0 mm");
    }

    #[test]
    fn two_material_face_emits_single_sided_front_and_back() {
        use super::{default_front_variant, plan_face_sides, FaceSidePlan};
        use arunika_core::{CullMode, Material, Scene, Vec3};

        // Different materials on front & back must emit two single-sided variants
        // so coplanar front/back faces do not Z-fight.
        assert_eq!(
            plan_face_sides(Some(1), Some(2), false),
            FaceSidePlan::FrontAndBack {
                front_variant_slot: Some(1),
                back_slot: 2
            }
        );
        // Unpainted front + painted back also uses single-sided default_mat front + painted back.
        assert_eq!(
            plan_face_sides(None, Some(3), false),
            FaceSidePlan::FrontAndBack {
                front_variant_slot: None,
                back_slot: 3
            }
        );
        // Same solid material stays a single double-sided emission.
        assert_eq!(
            plan_face_sides(Some(4), Some(4), false),
            FaceSidePlan::SingleFront
        );
        // Same textured material uses front & back variants.
        assert_eq!(
            plan_face_sides(Some(4), Some(4), true),
            FaceSidePlan::FrontAndBack {
                front_variant_slot: Some(4),
                back_slot: 4
            }
        );

        let mut scene = Scene::new();
        let def = scene.add_material(Material::diffuse(Vec3::splat(0.8)));
        let mut cache = None;
        let front_idx = default_front_variant(&mut scene, def, &mut cache);
        assert_eq!(scene.materials[front_idx].cull, CullMode::Front);
        assert_eq!(default_front_variant(&mut scene, def, &mut cache), front_idx);
    }

    #[test]
    fn global_coplanar_ignores_same_face_front_back_and_edge_neighbors() {
        use super::{build_emitted_face_meta, resolve_global_coplanar_faces, Stats};
        use arunika_core::{Material, Scene, Triangle, Vec3};

        let mut scene = Scene::new();
        let m1 = scene.add_material(Material::diffuse(Vec3::X));
        let m2 = scene.add_material(Material::diffuse(Vec3::Y));

        scene.triangles.push(Triangle::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(100.0, 100.0, 0.0),
            m1,
        ));
        scene.triangles.push(Triangle::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(100.0, 100.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            m2,
        ));
        scene.triangles.push(Triangle::new(
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(200.0, 0.0, 0.0),
            Vec3::new(200.0, 100.0, 0.0),
            m2,
        ));

        let faces = vec![
            build_emitted_face_meta(&scene, 10, 0, 1, m1).unwrap(),
            build_emitted_face_meta(&scene, 10, 1, 2, m2).unwrap(),
            build_emitted_face_meta(&scene, 11, 2, 3, m2).unwrap(),
        ];
        let mut stats = Stats::default();
        resolve_global_coplanar_faces(&mut scene, &faces, &mut stats);

        assert_eq!(stats.global_dedup_skipped, 0);
        assert_eq!(stats.coplanar_offset_applied, 0);
        assert_eq!(scene.triangles.len(), 3);
    }

    #[test]
    fn hidden_layer_folders_hide_nested_tag_names() {
        let layers = vec![
            skpwright::Layer { name: "Untagged".into(), visible: true, rgba: [255, 255, 255, 255] },
            skpwright::Layer { name: "Walls".into(), visible: true, rgba: [255, 255, 255, 255] },
            skpwright::Layer { name: "Furniture".into(), visible: true, rgba: [255, 255, 255, 255] },
            skpwright::Layer { name: "Trees".into(), visible: true, rgba: [255, 255, 255, 255] },
        ];
        let folders = vec![skpwright::LayerFolder {
            name: "Site".into(),
            hidden: true,
            hidden_on_new_pages: false,
            layers: vec![3],
            folders: vec![skpwright::LayerFolder {
                name: "Interior".into(),
                hidden: false,
                hidden_on_new_pages: false,
                layers: vec![2],
                folders: vec![],
            }],
        }];
        let mut hidden = std::collections::HashSet::new();
        super::collect_hidden_folder_layers(&folders, &layers, false, false, &mut hidden);
        assert!(hidden.contains("Trees"));
        assert!(hidden.contains("Furniture"), "nested child folder must inherit parent folder hidden state");
        assert!(!hidden.contains("Walls"));
    }
}
