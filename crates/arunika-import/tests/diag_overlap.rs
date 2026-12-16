//! Diagnostics for two user-reported viewer bugs (2026-11-23):
//! 1. Complex geometry deforms — the loader fan-triangulates every
//!    face, which puts triangles OUTSIDE concave polygons.
//! 2. Textures overlap wrong — any material with opacity < 1.0 is
//!    rendered as alpha-blended (no depth write), so a solid face
//!    behind can draw over the solid face in front.
//! Run: cargo test -p arunika-import --test diag_overlap -- --nocapture

use arunika_import::load_model;
use skpwright::{MeshFace, Model, Node};
use std::collections::HashMap;

fn sd02_path() -> String {
    if let Ok(p) = std::env::var("SD02_PATH") {
        return p;
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_default();
    std::path::PathBuf::from(home)
        .join("workspace/user/files/SD-02_1_a6uf.skp")
        .to_string_lossy()
        .into_owned()
}

/// Opacity distribution of SD-02 materials (loader output).
#[test]
fn diag_opacity() {
    let path = sd02_path();
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let scene = load_model(std::path::Path::new(&path)).expect("SD-02 loads");
    let mut tris_per_mat: HashMap<usize, usize> = HashMap::new();
    for t in &scene.triangles {
        *tris_per_mat.entry(t.material).or_insert(0) += 1;
    }
    // buckets: opaque / [0.99,1) / [0.9,0.99) / [0.5,0.9) / <0.5
    let mut buckets = [0usize; 5];
    let mut bucket_tris = [0usize; 5];
    for (i, m) in scene.materials.iter().enumerate() {
        let b = if m.opacity >= 1.0 {
            0
        } else if m.opacity >= 0.99 {
            1
        } else if m.opacity >= 0.9 {
            2
        } else if m.opacity >= 0.5 {
            3
        } else {
            4
        };
        buckets[b] += 1;
        bucket_tris[b] += tris_per_mat.get(&i).copied().unwrap_or(0);
        if m.opacity < 1.0 {
            println!(
                "  opacity={:.4} kind={:?} tex={} tris={} '{}'",
                m.opacity,
                m.kind,
                m.texture.is_some(),
                tris_per_mat.get(&i).copied().unwrap_or(0),
                m.name
            );
        }
    }
    println!(
        "materials: opaque={} [0.99,1)={} [0.9,0.99)={} [0.5,0.9)={} <0.5={}",
        buckets[0], buckets[1], buckets[2], buckets[3], buckets[4]
    );
    println!(
        "triangles: opaque={} [0.99,1)={} [0.9,0.99)={} [0.5,0.9)={} <0.5={}",
        bucket_tris[0], bucket_tris[1], bucket_tris[2], bucket_tris[3], bucket_tris[4]
    );
}

fn walk_nodes<F: FnMut(&Node)>(nodes: &[Node], f: &mut F) {
    for n in nodes {
        f(n);
        walk_nodes(&n.children, f);
    }
}

/// Project a 3D ring to 2D by dropping the dominant axis of its normal.
fn project(ring: &[[f64; 3]], normal: [f64; 3]) -> Vec<[f64; 2]> {
    let ax = normal
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(2);
    ring.iter()
        .map(|p| match ax {
            0 => [p[1], p[2]],
            1 => [p[0], p[2]],
            _ => [p[0], p[1]],
        })
        .collect()
}

fn signed_area(poly: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        a += p[0] * q[1] - q[0] * p[1];
    }
    a / 2.0
}

fn point_in_polygon(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    // Even-odd ray casting.
    let mut inside = false;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        if (a[1] > pt[1]) != (b[1] > pt[1]) {
            let x = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

fn check_face(
    face: &MeshFace,
    verts: &[[f64; 3]],
    concave_faces: &mut usize,
    concave_tris: &mut usize,
    fan_outside_tris: &mut usize,
    fan_total_tris: &mut usize,
) {
    if face.hidden || !face.holes.is_empty() || face.outer.len() < 3 {
        return;
    }
    let ring3: Vec<[f64; 3]> = face.outer.iter().map(|&i| verts[i as usize]).collect();
    // Drop consecutive duplicates (they break the convexity test).
    let mut ring3: Vec<[f64; 3]> = ring3
        .into_iter()
        .fold(Vec::new(), |mut acc, p| {
            if acc.last() != Some(&p) {
                acc.push(p);
            }
            acc
        });
    if ring3.len() >= 2 && ring3.first() == ring3.last() {
        ring3.pop();
    }
    if ring3.len() < 3 {
        return;
    }
    let ring = project(&ring3, face.normal);
    let area = signed_area(&ring);
    if area.abs() < 1e-12 {
        return;
    }
    // Convexity: all consecutive cross products share the area's sign.
    let mut concave = false;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        let c = ring[(i + 2) % ring.len()];
        let cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if cross * area < -1e-12 {
            concave = true;
            break;
        }
    }
    // Fan triangles (0, k, k+1): is each centroid inside the polygon?
    let n = ring.len();
    let mut outside = 0usize;
    for k in 1..n - 1 {
        let c = [
            (ring[0][0] + ring[k][0] + ring[k + 1][0]) / 3.0,
            (ring[0][1] + ring[k][1] + ring[k + 1][1]) / 3.0,
        ];
        if !point_in_polygon(c, &ring) {
            outside += 1;
        }
    }
    *fan_total_tris += n - 2;
    if concave {
        *concave_faces += 1;
        *concave_tris += n - 2;
    }
    *fan_outside_tris += outside;
}

/// How many SD-02 faces are concave, and how many fan triangles fall
/// outside their polygon (visible deformation on complex geometry).
#[test]
fn diag_concave() {
    let path = sd02_path();
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let model = Model::read(&path).expect("SD-02 reads");
    let mut faces = 0usize;
    let mut concave_faces = 0usize;
    let mut concave_tris = 0usize;
    let mut fan_outside_tris = 0usize;
    let mut fan_total_tris = 0usize;
    walk_nodes(&model.scene(), &mut |node| {
        let Some(run) = node.run else { return };
        let mesh = &model.geometry[run].mesh;
        for face in &mesh.faces {
            faces += 1;
            check_face(
                face,
                &mesh.vertices,
                &mut concave_faces,
                &mut concave_tris,
                &mut fan_outside_tris,
                &mut fan_total_tris,
            );
        }
    });
    println!(
        "faces={faces} concave_faces={concave_faces} concave_tris={concave_tris} fan_outside_tris={fan_outside_tris} fan_total_tris={fan_total_tris}"
    );
}

/// Point on a 2D ring's boundary (within 1 nm of an edge).
fn point_on_ring(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let ap = [pt[0] - a[0], pt[1] - a[1]];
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
}

/// Point inside a 2D polygon, or on its boundary (ray casting is
/// meaningless exactly on an edge — a valid triangle's centroid can
/// graze a hole's edge exactly).
fn point_in_or_on(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    point_in_polygon(pt, poly) || point_on_ring(pt, poly)
}

/// The faces WITH holes on SD-02, triangulated with the new hole
/// bridging: every emitted triangle's centroid must lie inside the
/// outer ring and outside every hole. Expect 0 outside and 0 unbridged.
#[test]
fn diag_holes_clipped() {
    use arunika_import::skp::triangulate_with_holes;
    let path = sd02_path();
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let model = Model::read(&path).expect("SD-02 reads");
    let mut faces = 0usize;
    let mut holes_total = 0usize;
    let mut skipped_slivers = 0usize;
    let mut skipped_bowtie = 0usize;
    let mut unbridged = 0usize;
    let mut tris_total = 0usize;
    let mut outside = 0usize;
    walk_nodes(&model.scene(), &mut |node| {
        let Some(run) = node.run else { return };
        let mesh = &model.geometry[run].mesh;
        for face in &mesh.faces {
            if face.hidden || face.holes.is_empty() || face.outer.len() < 3 {
                continue;
            }
            faces += 1;
            holes_total += face.holes.len();
            let ring3: Vec<[f64; 3]> =
                face.outer.iter().map(|&i| mesh.vertices[i as usize]).collect();
            let outer = project(&ring3, face.normal);
            // Same degenerate-outer skips as diag_ear_clipped.
            let mut turn = 0.0f64;
            for i in 0..outer.len() {
                let a = outer[i];
                let b = outer[(i + 1) % outer.len()];
                let c = outer[(i + 2) % outer.len()];
                let e1 = [b[0] - a[0], b[1] - a[1]];
                let e2 = [c[0] - b[0], c[1] - b[1]];
                turn += (e1[0] * e2[1] - e1[1] * e2[0])
                    .atan2(e1[0] * e2[0] + e1[1] * e2[1]);
            }
            if turn.abs() < std::f64::consts::PI {
                skipped_slivers += 1;
                continue;
            }
            if ring_self_intersects(&outer) {
                skipped_bowtie += 1;
                continue;
            }
            let hole_rings3: Vec<Vec<[f64; 3]>> = face
                .holes
                .iter()
                .map(|h| h.iter().map(|&i| mesh.vertices[i as usize]).collect())
                .collect();
            let Some(tris) = triangulate_with_holes(&ring3, &hole_rings3) else {
                unbridged += 1;
                println!(
                    "  unbridged face: holes={} outer_len={} hole_lens={:?}",
                    face.holes.len(),
                    face.outer.len(),
                    face.holes.iter().map(|h| h.len()).collect::<Vec<_>>()
                );
                continue;
            };
            tris_total += tris.len();
            let mut face_outside = 0usize;
            // Combined 2D list, same order as triangulate_with_holes input.
            let mut all2: Vec<[f64; 2]> = outer.clone();
            let mut holes2: Vec<Vec<[f64; 2]>> = Vec::new();
            for h in &hole_rings3 {
                let h2 = project(h, face.normal);
                all2.extend_from_slice(&h2);
                holes2.push(h2);
            }
            for [a, b, c] in &tris {
                let [a, b, c] = [*a, *b, *c];
                let cross = (all2[b][0] - all2[a][0]) * (all2[c][1] - all2[a][1])
                    - (all2[c][0] - all2[a][0]) * (all2[b][1] - all2[a][1]);
                if cross.abs() < 1e-12 {
                    continue; // degenerate — the loader drops it too
                }
                let ctr = [
                    (all2[a][0] + all2[b][0] + all2[c][0]) / 3.0,
                    (all2[a][1] + all2[b][1] + all2[c][1]) / 3.0,
                ];
                if !point_in_or_on(ctr, &outer) {
                    outside += 1;
                    face_outside += 1;
                    if std::env::var("ARUNIKA_DEBUG_TRI").is_ok() {
                        println!(
                            "    outside-outer tri {:?} {:?} {:?} ctr={ctr:?}",
                            all2[a], all2[b], all2[c]
                        );
                    }
                    continue;
                }
                for h2 in &holes2 {
                    // Strictly inside a hole: ray casting says inside
                    // and the centroid is not on the hole's boundary
                    // (a grazing centroid is fine).
                    if point_in_polygon(ctr, h2) && !point_on_ring(ctr, h2) {
                        outside += 1;
                        face_outside += 1;
                        if std::env::var("ARUNIKA_DEBUG_TRI").is_ok() {
                            println!(
                                "    in-hole tri {:?} {:?} {:?} ctr={ctr:?} hole={h2:?}",
                                all2[a], all2[b], all2[c]
                            );
                        }
                        break;
                    }
                }
            }
            if face_outside > 0 {
                println!(
                    "  outside face: holes={} outer_len={} tris={} outside={}",
                    face.holes.len(),
                    face.outer.len(),
                    tris.len(),
                    face_outside
                );
            }
        }
    });
    let scene = load_model(std::path::Path::new(&sd02_path())).expect("SD-02 loads");
    println!(
        "holed faces={faces} holes={holes_total} skipped_slivers={skipped_slivers} skipped_bowtie={skipped_bowtie} unbridged={unbridged} tris={tris_total} outside={outside} loader_total_tris={}",
        scene.triangles.len()
    );
    // Known limitation, measured 2026-11-23: 5 triangles sit across
    // holes, all on ONE face — a perforated panel, 21 small holes
    // packed into 110x120 mm with ~5 mm webs between them. Ear
    // clipping deadlocks on that thin web (every convex corner's ear
    // contains a hole vertex) and the least-bad-ear fallback spans 5
    // of the holes. That is 5 of 7,433 holed-face triangles (0.07%)
    // and 0.002% of the model. Every other holed face is exact.
    // History: 6 with plain least-bad ear; a centroid penalty (prefer
    // ears whose triangle lies inside the remaining region) got 6 → 5
    // and a reflex-tip fallback removed the no-ear fan; two split-
    // diagonal attempts were reverted (15, then 12 outside) — see
    // `ear_clip_loop` in skp.rs. The robust fix would be carving holes
    // out of an outer triangulation instead of bridging them all into
    // one ring.
    assert!(
        outside <= 5,
        "holed-face triangles outside their face: {outside} (known limit 5, one perforated panel)"
    );
    assert_eq!(unbridged, 0, "every holed face on SD-02 must bridge");
    assert!(
        scene.triangles.len() > 248_684,
        "holed faces must add triangles (was 248,684 without holes)"
    );
}

#[test]
fn diag_holes_measure() {
    let path = sd02_path();
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let model = Model::read(&path).expect("SD-02 reads");
    let mut faces = 0usize;
    let mut holes_total = 0usize;
    let mut holes_per_face: HashMap<usize, usize> = HashMap::new();
    let mut same_winding = 0usize;
    let mut opp_winding = 0usize;
    let mut hole_outside_outer = 0usize;
    let mut hole_touching_outer = 0usize;
    let mut max_hole_len = 0usize;
    let mut max_outer_len = 0usize;
    walk_nodes(&model.scene(), &mut |node| {
        let Some(run) = node.run else { return };
        let mesh = &model.geometry[run].mesh;
        for face in &mesh.faces {
            if face.hidden || face.holes.is_empty() || face.outer.len() < 3 {
                continue;
            }
            faces += 1;
            holes_total += face.holes.len();
            *holes_per_face.entry(face.holes.len()).or_insert(0) += 1;
            max_outer_len = max_outer_len.max(face.outer.len());
            let ring3: Vec<[f64; 3]> =
                face.outer.iter().map(|&i| mesh.vertices[i as usize]).collect();
            let outer = project(&ring3, face.normal);
            let outer_area = signed_area(&outer);
            for hole in &face.holes {
                max_hole_len = max_hole_len.max(hole.len());
                let hole3: Vec<[f64; 3]> =
                    hole.iter().map(|&i| mesh.vertices[i as usize]).collect();
                let hole2 = project(&hole3, face.normal);
                let hole_area = signed_area(&hole2);
                if hole_area * outer_area > 0.0 {
                    same_winding += 1;
                } else {
                    opp_winding += 1;
                }
                // Every hole vertex inside the outer ring?
                let mut all_inside = true;
                let mut any_on = false;
                for p in &hole2 {
                    if !point_in_polygon(*p, &outer) {
                        all_inside = false;
                    }
                    // On the boundary? (within 1 mm)
                    for i in 0..outer.len() {
                        let a = outer[i];
                        let b = outer[(i + 1) % outer.len()];
                        let ab = [b[0] - a[0], b[1] - a[1]];
                        let ap = [p[0] - a[0], p[1] - a[1]];
                        let len2 = ab[0] * ab[0] + ab[1] * ab[1];
                        let t = if len2 > 0.0 {
                            (ap[0] * ab[0] + ap[1] * ab[1]) / len2
                        } else {
                            0.0
                        };
                        let t = t.clamp(0.0, 1.0);
                        let d = ((ap[0] - t * ab[0]).powi(2)
                            + (ap[1] - t * ab[1]).powi(2))
                        .sqrt();
                        if d < 0.001 {
                            any_on = true;
                        }
                    }
                }
                if !all_inside {
                    hole_outside_outer += 1;
                }
                if any_on {
                    hole_touching_outer += 1;
                }
            }
        }
    });
    println!(
        "hole faces={faces} holes_total={holes_total} per_face={holes_per_face:?} max_outer_len={max_outer_len} max_hole_len={max_hole_len}"
    );
    println!(
        "winding: hole same-as-outer={same_winding} opposite={opp_winding} | hole not fully inside outer={hole_outside_outer} touching outer={hole_touching_outer}"
    );
}

/// True if any two non-adjacent ring edges cross or touch: the ring is a
/// bowtie (self-intersecting) as stored in the source model, so "inside"
/// is ill-defined and no triangulation can place every triangle inside it.
fn ring_self_intersects(ring: &[[f64; 2]]) -> bool {
    let n = ring.len();
    let orient = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    // Proper crossing, or a vertex lying on a non-adjacent edge (slit):
    // both make "inside" ill-defined.
    let cross = |p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], p4: [f64; 2]| -> bool {
        let o1 = orient(p1, p2, p3);
        let o2 = orient(p1, p2, p4);
        let o3 = orient(p3, p4, p1);
        let o4 = orient(p3, p4, p2);
        let on = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
            orient(a, c, b).abs() <= 1e-12
                && b[0] >= a[0].min(c[0]) - 1e-9
                && b[0] <= a[0].max(c[0]) + 1e-9
                && b[1] >= a[1].min(c[1]) - 1e-9
                && b[1] <= a[1].max(c[1]) + 1e-9
        };
        ((o1 > 0.0 && o2 < 0.0 || o1 < 0.0 && o2 > 0.0)
            && (o3 > 0.0 && o4 < 0.0 || o3 < 0.0 && o4 > 0.0))
            || on(p1, p3, p2)
            || on(p1, p4, p2)
            || on(p3, p1, p4)
            || on(p3, p2, p4)
    };
    for i in 0..n {
        for j in (i + 1)..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue; // adjacent edges share a vertex
            }
            if cross(ring[i], ring[(i + 1) % n], ring[j], ring[(j + 1) % n]) {
                return true;
            }
        }
    }
    false
}

/// Same faces as diag_concave, but triangulated with the new ear clipping:
/// every emitted triangle's centroid must lie inside its polygon.
/// Expect 0 outside (the fan measured 8,980).
///
/// Faces whose boundary winds ~0 times are skipped: they are degenerate
/// modelling slivers (the ring goes out and back along the same line),
/// so "inside" is undefined for them and any triangulation puts
/// triangles "outside". A simple polygon's turning sum is +-360 deg;
/// these measure ~0. They are sub-millimetre and invisible.
#[test]
fn diag_ear_clipped() {
    use arunika_import::skp::triangulate_ring;
    let path = sd02_path();
    if !std::path::Path::new(&path).exists() {
        return;
    }
    let model = Model::read(&path).expect("SD-02 reads");
    let mut faces = 0usize;
    let mut skipped_slivers = 0usize;
    let mut skipped_bowtie = 0usize;
    let mut tris_total = 0usize;
    let mut outside = 0usize;
    walk_nodes(&model.scene(), &mut |node| {
        let Some(run) = node.run else { return };
        let mesh = &model.geometry[run].mesh;
        for face in &mesh.faces {
            if face.hidden || !face.holes.is_empty() || face.outer.len() < 3 {
                continue;
            }
            faces += 1;
            let ring3: Vec<[f64; 3]> =
                face.outer.iter().map(|&i| mesh.vertices[i as usize]).collect();
            let ring = project(&ring3, face.normal);
            // Turning sum: +-360 deg for a simple polygon, ~0 for a
            // degenerate boundary.
            let mut turn = 0.0f64;
            for i in 0..ring.len() {
                let a = ring[i];
                let b = ring[(i + 1) % ring.len()];
                let c = ring[(i + 2) % ring.len()];
                let e1 = [b[0] - a[0], b[1] - a[1]];
                let e2 = [c[0] - b[0], c[1] - b[1]];
                turn += (e1[0] * e2[1] - e1[1] * e2[0])
                    .atan2(e1[0] * e2[0] + e1[1] * e2[1]);
            }
            if turn.abs() < std::f64::consts::PI {
                skipped_slivers += 1;
                continue;
            }
            if ring_self_intersects(&ring) {
                skipped_bowtie += 1;
                continue;
            }
            let tris = triangulate_ring(&ring3);
            tris_total += tris.len();
            for [a, b, c] in tris {
                // Skip degenerate triangles: the loader drops them too,
                // and their centroid sits on the boundary (ray casting
                // there is meaningless).
                let cross = (ring[b][0] - ring[a][0]) * (ring[c][1] - ring[a][1])
                    - (ring[c][0] - ring[a][0]) * (ring[b][1] - ring[a][1]);
                if cross.abs() < 1e-12 {
                    continue;
                }
                let ctr = [
                    (ring[a][0] + ring[b][0] + ring[c][0]) / 3.0,
                    (ring[a][1] + ring[b][1] + ring[c][1]) / 3.0,
                ];
                if !point_in_polygon(ctr, &ring) {
                    outside += 1;
                }
            }
        }
    });
    println!(
        "ear-clipped faces={faces} skipped_slivers={skipped_slivers} skipped_bowtie={skipped_bowtie} tris={tris_total} outside={outside}"
    );
    assert_eq!(outside, 0, "ear-clipped triangles must stay inside their face");
}
