# Arunika Render

A realistic architectural renderer built with Rust — long-term goal:
SketchUp models (`.skp` / `.obj` / `.glb`) rendered into
photorealistic images like Enscape / Lumion, but with our own
codebase that we fully control.

The name *Arunika* means morning sun (Sanskrit). Fitting for a renderer:
it's all about light.

## Status: v0.4.0-alpha — offline CLI + live viewer (Bevy PBR + GGX PMREM) + GPU SAH Path Tracer (OIDN 2.x aux prefiltering) + SketchUp Live Sync (1.3.0)

What already works in v1:

- `arunika cornell` — renders a procedural Cornell Box (no external files),
  proving the integrator, BVH, materials, and tone mapping work.
- `arunika render model.obj` — loads OBJ (+ simple `.mtl`),
  auto-frames the camera, renders PNG with Monte Carlo path tracing.
- Materials: diffuse (Lambertian), metal, glass (dielectric, Schlick),
  emissive (lights).
- Directional sun with explicit direct-light sampling (NEE):
  diffuse surfaces get a key light + sharp shadows, not just
  the sky. The sky remains ambient.
- Our own median-split BVH, parallel with Rayon, ACES tone mapping.

Not yet available (see `ROADMAP.md`): direct `.skp` import
(via `skpwright`, Phase 2), glTF import, textures, denoiser,
real-time viewer (wgpu/Bevy), asset library, and animation.

## How to use (Windows — laptop 1)

See `WINDOWS-SETUP.md`. In short:

```powershell
# one time only: install Rust from https://rustup.rs
cargo --version

# from this project folder:
cargo run --release -- cornell --output cornell.png --width 400 --height 400 --spp 32

# render a model from SketchUp (first export to OBJ in SketchUp:
# File > Export > 3D Model > Wavefront OBJ)
cargo run --release -- render model.obj --output render.png --width 800 --height 600 --spp 64
```

On Linux/macOS the commands are the same, just use a regular shell instead of PowerShell.

## Workspace structure

```
crates/
  arunika-core/         Scene, PBR materials, camera, Cornell Box. No I/O, no rendering.
  arunika-import/       OBJ loader (+ simple MTL). glTF & .skp in Phase 2.
  arunika-pathtracer/   BVH, integrator Monte Carlo path tracing, ACES tone mapping.
  arunika-cli/          Binary `arunika`: subcommands `cornell` and `render`.
```

Architecture rules (see `ARCHITECTURE.md`):
- `core` must not depend on any other crate in the workspace.
- One scene, one truth: all renderers read the same `Scene`.
- Offline renderer first, real-time viewer later — do not
  mix the two in one crate.

## Roadmap

See `ROADMAP.md` — Phases 1 to 5, from the offline CLI to
the real-time viewer + asset library.
