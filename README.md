# Arunika Render

**Free Real-Time Architectural Rendering for SketchUp — MIT Licensed ($0 Forever)**

Live Showcase: <https://dhafinmuntaz.github.io/Arunika-Render/>  
Latest Release: **v0.4.0-alpha** (SketchUp Live Sync **v1.3.0**)

---

## Downloads (`v0.4.0-alpha`)

| Package | Purpose | Size | Download |
| --- | --- | --- | --- |
| **Arunika Studio Installer** | Full Windows 10/11 studio app (`arunika-viewer.exe`, GPU SAH Path Tracer + OIDN 2.x denoiser, assets) **plus optional 1-click SketchUp 2020+ Live Sync extension install** | 69.2 MB | [ArunikaRender-Setup-0.4.0-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaRender-Setup-0.4.0-alpha.exe) |
| **SketchUp Live Sync Installer** | Standalone auto-detector for SketchUp 2020 to latest that installs/updates the extension + native C/Rust bridge | 381.9 KB | [ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe) |
| **Manual SketchUp Plugin** | Install directly inside SketchUp via *Extensions → Extension Manager* | 197.0 KB | [ArunikaLiveSync.rbz](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaLiveSync.rbz) |

---

## What's New in v0.4.0-alpha (Ext 1.3.0)

- **Lean & Instant Real-Time Architecture:** Stripped legacy entourage bloat and terrain hills, eliminated idle redraw churn with on-demand event rendering (`reactive_low_power`), and upgraded mouse picking, brush placement, and auto-focus rays to a 12-bin **BVH** (`mesh_bvh`) for crisp, zero-lag responsiveness.
- **Physically Calibrated Daylight, Interior Lights & AgX Punchy Look:** Unified `EV100` sky, sun, emissive nits, and interior artificial light luminance with realistic inverse-square falloff and **AgX Punchy** tone mapping so indoor/outdoor ratios feel natural without manual slider fighting.
- **Zero-Noise GGX Reflections & Complete PBR Map Pipeline:** Replaced unprefiltered cubemap specular reflections with 6-mip **GGX PMREM** spherical-harmonics IBL, tuned Balanced/Quality SSR to remove dotted noise on rough surfaces, aligned OpenGL tangent handedness (`+Y`/`-dP/dv`), and added non-destructive Normal strength (`0–2`), DX Flip-Y, Invert Roughness, Invert Depth, and 20×20 Inspector map thumbnails.
- **D5-Class GPU Compute Path Tracer + OIDN 2.x Aux Prefiltering:** Upgraded `studio_pt.wgsl` + `studio.rs` with a **12-bin SAH BVH**, **GeoSky CDF** + unbiased **Window Portal MIS**, distortion-free **thin-walled architectural glass**, indirect firefly clamping, **4 SPP/dispatch** GPU batching, persistent BVH + VRAM scene caching for instant camera orbits, and **OIDN 2.x auxiliary prefiltering** (`clean_aux(true)` with `High`/`Balanced` quality tiers).
- **60 FPS Responsiveness, Fast Model Loading & Low-Power Idle Refresh:** Fixed an `egui::Context` deadlock in textured Material Inspector rows, moved GeoSky/PMREM rebuilds, single-material Auto-PBR, and `1024×1024` procedural Architectural Presets to background threads, accelerated Section Cuts (`30×` faster), added **indexed vertex welding + single-pass analytical tangents**, **static `(material, layer)` draw-call batching** with on-demand node materialization, **adaptive orbit step-down** for SSR/Contact Shadows, **change-detection guards** on per-frame sync systems, and **true idle low-power redraw mode** (`WinitSettings`).
- **Calibrated Emissive Curves & Auto-Exposure + Unified Setup:** Tuned Inspector Emissive intensity with a power-curved slider (`0–50`) and capped outdoor/enclosed Auto-Exposure overshoot, while bundling the optional **SketchUp 2020+ Live Sync extension** directly inside **`ArunikaRender-Setup-0.4.0-alpha.exe`**.

---

## SHA-256 Verification

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.4.0-alpha.exe` | `b0a0f0daea51056ea080ee044012e23859de44d34c04f7b37fbcddceb12bcae5` |
| `ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe` | `e8883427eb8edcc65cdd749575cc5333d71021f4bb5b15196a5d5875f63cc4d3` |
| `ArunikaLiveSync.rbz` | `45ac0d8c8e162957ee6e52a2192c53944754b8aa1f834f3579727670e157971a` |

---

## Quick Start

1. Run **`ArunikaRender-Setup-0.4.0-alpha.exe`** — keep **"SketchUp Live Sync Extension"** checked during setup to install both Arunika Studio and the SketchUp 2020–latest plugin in one step (uncheck it if you want Studio only).
2. *(Optional standalone)* Run **`ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe`** or install **`ArunikaLiveSync.rbz`** via SketchUp *Extension Manager* if you only need to update the plugin.
3. Open your model in SketchUp → click **Extensions → Arunika Live Sync** (or the toolbar icon) and render live with **Live Sync**, **GPU Path Tracer**, **Auto-PBR**, **AI Director**, and **Batch Scene Queue**.
