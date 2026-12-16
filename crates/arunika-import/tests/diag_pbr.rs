//! Measure the real PBR data in the .skp file: how many materials have a
//! `mat:pbrMR` block (skpwright `Model::material_pbr`), its workflow,
//! its metallic/roughness factors, and which texture slots are filled.
//! Answers whether "reading PBR from the file" changes anything in the
//! user's model (SD-02) or only applies to newer SketchUp files.
use std::path::PathBuf;

fn user_file(name: &str) -> PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_default();
    let mut p = PathBuf::from(home);
    p.push("workspace/user/files");
    p.push(name);
    p
}

fn measure(path: &PathBuf, label: &str) {
    let model = skpwright::Model::read(path).unwrap_or_else(|e| panic!("{label} reads: {e}"));
    let total_mats = model.materials.len();
    let pbr = &model.features.material_pbr;
    println!("{label}: {total_mats} materials, {} with PBR blocks", pbr.len());
    for (idx, p) in pbr {
        let name = model
            .material_of(*idx as u16)
            .map(|m| match m {
                skpwright::Material::Solid { name, .. } => name.clone(),
                skpwright::Material::Textured { name, .. } => name.clone(),
            })
            .unwrap_or_else(|| "?".to_string());
        let slots = [
            ("metallic", p.metallic.as_ref().map(|t| t.png.len())),
            ("roughness", p.roughness.as_ref().map(|t| t.png.len())),
            ("normal", p.normal.as_ref().map(|t| t.png.len())),
            ("occlusion", p.occlusion.as_ref().map(|t| t.png.len())),
        ];
        println!(
            "  [{idx}] {name:?} workflow={} metallic_factor={:.2} roughness_factor={:.2} enable m/r/n/o={}/{}/{}/{} normal_style={} normal_scale={:.2} occlusion_strength={:.2} slots={slots:?}",
            p.workflow,
            p.metallic_factor,
            p.roughness_factor,
            p.enable_metalness,
            p.enable_roughness,
            p.enable_normal,
            p.enable_occlusion,
            p.normal_map_style,
            p.normal_scale,
            p.occlusion_strength,
        );
    }
}

#[test]
fn diag_pbr_sd02() {
    let path = user_file("SD-02_1_a6uf.skp");
    if !path.exists() {
        eprintln!("skipping diag_pbr_sd02: fixture {} not present", path.display());
        return;
    }
    measure(&path, "SD-02");
    // SD-02's 8 PBR blocks are all defaults (workflow 0, factors 1.0,
    // no maps, nothing enabled), so mapping them must change nothing:
    // no material becomes PBR-authored, no PBR map lands in the scene,
    // and the texture count stays at the 48 base-colour textures.
    let model = skpwright::Model::read(&path).expect("SD-02 reads");
    assert_eq!(model.features.material_pbr.len(), 8);
    for (_, p) in &model.features.material_pbr {
        assert_eq!(p.workflow, 0);
        assert_eq!(p.metallic_factor, 1.0);
        assert_eq!(p.roughness_factor, 1.0);
        assert!(!p.enable_metalness && !p.enable_roughness && !p.enable_normal && !p.enable_occlusion);
        assert!(p.metallic.is_none() && p.roughness.is_none() && p.normal.is_none() && p.occlusion.is_none());
    }
    let scene = arunika_import::load_model(&path).expect("SD-02 loads");
    assert!(scene.materials.iter().all(|m| !m.pbr), "no SD-02 material is PBR-authored");
    assert!(scene.materials.iter().all(|m| {
        m.normal_texture.is_none()
            && m.metallic_texture.is_none()
            && m.roughness_texture.is_none()
            && m.occlusion_texture.is_none()
    }));
    // SD-02 carries exactly ONE standalone image (File > Import > as
    // Image): its quad (+2 triangles) + its material (+1) + its PNG
    // (+1 texture) are now loaded — 48 base-colour textures + 1 image
    // texture. Before the image fix this was 257,227 tris / 77 mats /
    // 48 textures and the image was invisible. Coplanar dedup
    // briefly brought the count down to 257,097 (66 duplicate faces removed),
    // but PARKED 2026-11-24 at the user's request ("double texture
    // skip dulu") — see DEDUP_COPLANAR_FACES in skp.rs. Front/back
    // variants (axis fix 2026-11-24): ALL textured faces whose
    // front material == back material are emitted double-sided — previously only when the
    // back FTC differed (+698 tris / +6 mats: '*55', 'bois_enfilade3',
    // '[Granite Dark Gray]'), but faces whose FTC was the same were still flipped
    // when seen from behind ('TV Menu 1' in TV.skp), so now
    // everything gets "(depan)"/"(belakang)" variants with the back UV
    // as stored from the back FTC (update 30: previously the back UV
    // was mirrored on the U axis when its orientation matched the front —
    // it turned out that deviates from SketchUp, which displays
    // two-sided textures as a mirror from behind; the mirror was
    // removed, tri/mat counts unchanged). Total variants
    // now +13,926 tris / +14 mats over the 257,229 base — 271,155 tris /
    // 92 materials.
    //
    // Hole fix 2026-11-24 (the "B" in cafe: two bridges to the same
    // vertex closing a counter) — each hole's bridge now
    // uses an endpoint not yet used by another hole, plus a centroid
    // guard in the ear clipper: total +2 tris (271,157) from the changed
    // merged-ring order (collinear points that pass/fail
    // cleaning differ), materials & textures stay at 92 / 49.
    //
    // Coplanar dedup ENABLED 2026-11-24 22:52 (SketchUp rule:
    // the face created later is the one kept): SD-02
    // loses 132 tris = 66 duplicate solid faces (mostly quads),
    // matching the earlier bench verification — total 271,025 tris,
    // materials & textures stay at 92 / 49.
    assert_eq!(scene.triangles.len(), 271_025);
    assert_eq!(scene.materials.len(), 92);
    assert_eq!(scene.textures.len(), 49);
}

#[test]
fn diag_pbr_theater() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("theater-2026.skp");
    measure(&path, "theater");
}
