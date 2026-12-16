//! `arunika` CLI: render a Cornell Box or a model (.skp/.obj) to PNG.
//!
//!   arunika cornell --output cornell.png --width 400 --height 400 --spp 32
//!   arunika render model.skp --output render.png --width 800 --height 600 --spp 64
//!   arunika render model.obj --output render.png --width 800 --height 600 --spp 64

use arunika_core::{cornell_box, Camera, Scene, Vec3};
use arunika_pathtracer::{render, RenderOptions, Sun};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "arunika", version, about = "Arunika Render — SketchUp to photorealistic, in Rust")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Render the procedural Cornell Box (no input file needed).
    Cornell {
        #[arg(long, default_value = "cornell.png")]
        output: PathBuf,
        #[arg(long, default_value_t = 400)]
        width: u32,
        #[arg(long, default_value_t = 400)]
        height: u32,
        #[arg(long, default_value_t = 32)]
        spp: u32,
    },
    /// Render a model: native `.skp` or Wavefront `.obj`.
    Render {
        /// Input .skp or .obj file (.obj: with its .mtl next to it, if any).
        input: PathBuf,
        #[arg(long, default_value = "render.png")]
        output: PathBuf,
        #[arg(long, default_value_t = 800)]
        width: u32,
        #[arg(long, default_value_t = 600)]
        height: u32,
        #[arg(long, default_value_t = 64)]
        spp: u32,
        /// Camera position "x,y,z". Default: auto-framed from the model.
        #[arg(long)]
        eye: Option<String>,
        /// Look-at point "x,y,z". Default: centre of the model.
        #[arg(long)]
        target: Option<String>,
        #[arg(long, default_value_t = 40.0)]
        fov: f32,
        /// Sun intensity (tracer units). Default: 3.0 — same as the
        /// default sun; only used when there is a sun (from the
        /// .skp file or the default).
        #[arg(long, default_value_t = 3.0)]
        sun_intensity: f32,
    },
}

fn parse_vec3(s: &str) -> Result<Vec3, String> {
    let parts: Vec<f32> = s.split(',').map(|p| p.trim().parse().map_err(|_| format!("bad number in '{s}'"))).collect::<Result<_, _>>()?;
    if parts.len() != 3 {
        return Err(format!("expected 'x,y,z', got '{s}'"));
    }
    Ok(Vec3::new(parts[0], parts[1], parts[2]))
}

/// Camera that frames the whole scene: placed out along (1, 0.6, 1)
/// from the centre, at a distance fitting the bounding sphere.
fn auto_camera(scene: &Scene, fov: f32, aspect: f32) -> Camera {
    let (lo, hi) = scene.bounds().unwrap_or((Vec3::new(-1.0, 0.0, -1.0), Vec3::ONE));
    let centre = (lo + hi) / 2.0;
    let radius = (hi - lo).length() / 2.0;
    let dist = radius / (fov.to_radians() / 2.0).tan() * 1.4;
    let dir = Vec3::new(1.0, 0.55, 1.0).normalize();
    Camera::new(centre + dir * dist, centre, Vec3::Y, fov, aspect)
}

/// Rotate Z-up -> Y-up: (x, y, z) -> (x, z, -y). Same as
/// `skp_to_bevy` in the viewer — geometry and sun direction must
/// be rotated with the same rotation so the shadows match.
fn z_up_to_y_up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// Convert the `.skp` scene to the tracer frame: the loader emits
/// Z-up geometry in millimetres; the tracer (camera + sky) is Y-up
/// in metres like Cornell. Without this, the model lies tilted
/// and the ray epsilon (1e-4) means nothing at millimetre scale.
/// OBJ is not converted (already Y-up, proven by the hero render).
fn convert_skp_scene(scene: &mut Scene) {
    for tri in &mut scene.triangles {
        tri.v0 = z_up_to_y_up(tri.v0) / 1000.0;
        tri.v1 = z_up_to_y_up(tri.v1) / 1000.0;
        tri.v2 = z_up_to_y_up(tri.v2) / 1000.0;
    }
    if let Some(sun) = &mut scene.sun {
        sun.direction = z_up_to_y_up(sun.direction).normalize();
    }
}

/// Sun for the render: from the `.skp` file (ShadowInfo) if present,
/// otherwise the default sun. The file direction has already been converted
/// to the tracer frame by `convert_skp_scene`. If the file sun is below
/// the horizon (file set to night time), use the default and say so —
/// a sun from below would light the model from underneath.
fn sun_for_scene(scene: &Scene, intensity: f32) -> Sun {
    match &scene.sun {
        Some(info) if !info.below_horizon => {
            println!(
                "Sun from file: dir=({:.2}, {:.2}, {:.2}){} {:04}-{:02}-{:02} {:02}:{:02}",
                info.direction.x,
                info.direction.y,
                info.direction.z,
                if info.city.is_empty() { String::new() } else { format!(", {}", info.city) },
                info.year,
                info.month,
                info.day,
                info.hour,
                info.minute,
            );
            Sun { direction: info.direction, color: Vec3::new(1.0, 0.96, 0.88), intensity }
        }
        Some(_) => {
            println!("Sun: file set to night (sun below horizon) — using default");
            Sun { intensity, ..Sun::default() }
        }
        None => {
            println!("Sun: default (file carries no ShadowInfo)");
            Sun { intensity, ..Sun::default() }
        }
    }
}

fn main() {
    let cli = Cli::parse();
    let started = Instant::now();
    match cli.command {
        Command::Cornell { output, width, height, spp } => {
            let scene = cornell_box();
            let aspect = width as f32 / height as f32;
            let camera = Camera::new(
                Vec3::new(0.0, 1.0, 3.2),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::Y,
                40.0,
                aspect,
            );
            println!("Cornell Box: {width}x{height}, spp={spp} ({}) triangles", scene.triangles.len());
            let img = render(&scene, &camera, &RenderOptions { width, height, spp, max_depth: 8, sun: Some(Sun::default()) });
            save(&img, &output, started);
        }
        Command::Render { input, output, width, height, spp, eye, target, fov, sun_intensity } => {
            let mut scene = match arunika_import::load_model(&input) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            };
            println!("Loaded {}: {} triangles, {} materials", input.display(), scene.triangles.len(), scene.materials.len());
            // `.skp` = Z-up millimetres -> Y-up metres (tracer frame).
            // OBJ is left as-is (already Y-up).
            let is_skp = input.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("skp")).unwrap_or(false);
            if is_skp {
                convert_skp_scene(&mut scene);
            }
            let sun = sun_for_scene(&scene, sun_intensity);
            let aspect = width as f32 / height as f32;
            let camera = match (eye, target) {
                (Some(e), Some(t)) => match (parse_vec3(&e), parse_vec3(&t)) {
                    (Ok(eye), Ok(target)) => Camera::new(eye, target, Vec3::Y, fov, aspect),
                    _ => {
                        eprintln!("error: --eye / --target must be 'x,y,z'");
                        std::process::exit(1);
                    }
                },
                _ => auto_camera(&scene, fov, aspect),
            };
            let img = render(&scene, &camera, &RenderOptions { width, height, spp, max_depth: 8, sun: Some(sun) });
            save(&img, &output, started);
        }
    }
}

fn save(img: &image::RgbImage, output: &PathBuf, started: Instant) {
    match img.save(output) {
        Ok(()) => println!("Saved {} in {:.1}s", output.display(), started.elapsed().as_secs_f32()),
        Err(e) => {
            eprintln!("error: cannot save {}: {e}", output.display());
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arunika_core::SunInfo;

    fn sun_info(direction: Vec3, below_horizon: bool) -> SunInfo {
        SunInfo {
            direction,
            year: 2026,
            month: 11,
            day: 24,
            hour: 10,
            minute: 0,
            city: "Jakarta".to_string(),
            latitude: -6.2,
            longitude: 106.8,
            north_deg: 0.0,
            below_horizon,
        }
    }

    #[test]
    fn convert_skp_scene_rotates_and_scales() {
        // Z-up mm triangle: (1000,0,0), (0,1000,0), (0,0,1000) ->
        // Y-up metres: (1,0,0), (0,0,-1), (0,1,0). SketchUp's up axis
        // (z) must become the tracer's +y.
        let mut scene = Scene::default();
        scene.triangles.push(arunika_core::Triangle::new(
            Vec3::new(1000.0, 0.0, 0.0),
            Vec3::new(0.0, 1000.0, 0.0),
            Vec3::new(0.0, 0.0, 1000.0),
            0,
        ));
        scene.sun = Some(sun_info(Vec3::new(0.0, 0.0, 1.0), false));
        convert_skp_scene(&mut scene);
        let t = &scene.triangles[0];
        assert!((t.v0 - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-6, "x unchanged, mm->m: {t:?}");
        assert!((t.v1 - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-6, "y SketchUp -> -z: {t:?}");
        assert!((t.v2 - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-6, "z SketchUp (up) -> +y: {t:?}");
        // Sun straight overhead (Z-up) -> +Y in the tracer.
        assert!((scene.sun.as_ref().unwrap().direction - Vec3::Y).length() < 1e-6);
    }

    #[test]
    fn sun_for_scene_uses_file_sun_or_default() {
        let mut scene = Scene::default();
        scene.sun = Some(sun_info(Vec3::new(0.0, 0.0, 1.0), false));
        convert_skp_scene(&mut scene);
        let sun = sun_for_scene(&scene, 5.0);
        assert!((sun.direction - Vec3::Y).length() < 1e-6, "direction from file");
        assert!((sun.intensity - 5.0).abs() < 1e-6, "intensity from flag");
        // Night time -> default.
        scene.sun = Some(sun_info(Vec3::new(0.0, 0.0, -1.0), true));
        let sun = sun_for_scene(&scene, 5.0);
        assert!(
            (sun.direction - Sun::default().direction).length() < 1e-6,
            "night -> default"
        );
        // Without ShadowInfo -> default.
        scene.sun = None;
        let sun = sun_for_scene(&scene, 5.0);
        assert!(
            (sun.direction - Sun::default().direction).length() < 1e-6,
            "no info -> default"
        );
    }
}
