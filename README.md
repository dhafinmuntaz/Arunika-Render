# Arunika Render

**Free Real-Time Architectural Rendering for SketchUp — MIT Licensed ($0 Forever)**

Live Showcase: <https://dhafinmuntaz.github.io/Arunika-Render/>  
Latest Release: **v0.4.0-alpha** (SketchUp Live Sync **v1.3.0**)

---

## Downloads (`v0.4.0-alpha`)

| Package | Purpose | Size | Download |
| --- | --- | --- | --- |
| **Arunika Studio Installer** | Full Windows 10/11 studio app (`arunika-viewer.exe`, GPU SAH Path Tracer + OIDN 2.x denoiser, assets & bundled Live Sync) | 69.1 MB | [ArunikaRender-Setup-0.4.0-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaRender-Setup-0.4.0-alpha.exe) |
| **SketchUp Live Sync Installer** | Auto-detects installed SketchUp 2020 to latest and installs/updates the extension + native C/Rust bridge | 381.4 KB | [ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe) |
| **Manual SketchUp Plugin** | Install directly inside SketchUp via *Extensions → Extension Manager* | 197.0 KB | [ArunikaLiveSync.rbz](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaLiveSync.rbz) |

---

## What's New in v0.4.0-alpha (Ext 1.3.0)

- **Lean & Instant Real-Time Architecture:** Stripped legacy entourage bloat and terrain hills, eliminated idle redraw churn with on-demand event rendering (`reactive_low_power`), and upgraded mouse picking, brush placement, and auto-focus rays to a 12-bin **BVH** (`mesh_bvh`) for crisp, zero-lag responsiveness.
- **Physically Calibrated Daylight, Interior Lights & AgX Punchy Look:** Unified `EV100` sky, sun, emissive nits, and interior artificial light luminance with realistic inverse-square falloff and **AgX Punchy** tone mapping so indoor/outdoor ratios feel natural without manual slider fighting.
- **Zero-Noise GGX Reflections & Complete PBR Map Pipeline:** Replaced unprefiltered cubemap specular reflections with 6-mip **GGX PMREM** spherical-harmonics IBL, tuned Balanced/Quality SSR to remove dotted noise on rough surfaces, aligned OpenGL tangent handedness (`+Y`/`-dP/dv`), and added non-destructive Normal strength (`0–2`), DX Flip-Y, Invert Roughness, Invert Depth, and 20×20 Inspector map thumbnails.
- **D5-Class GPU Compute Path Tracer + OIDN 2.x Aux Prefiltering:** Upgraded `studio_pt.wgsl` + `studio.rs` with a **12-bin SAH BVH**, **GeoSky CDF** + unbiased **Window Portal MIS**, distortion-free **thin-walled architectural glass**, indirect firefly clamping, **4 SPP/dispatch** GPU batching, persistent BVH + VRAM scene caching for instant camera orbits, and **OIDN 2.x auxiliary prefiltering** (`clean_aux(true)` with `High`/`Balanced` quality tiers).

---

## SHA-256 Verification

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.4.0-alpha.exe` | `7aefdd050cc1f863438abd9c452a108e8909903e35a3b5a19ddb5b38e2e5c4ff` |
| `ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe` | `c3ea15c862db42a26445cd253f76c3bbcd8572c9013301f540bbc966ad0b30c2` |
| `ArunikaLiveSync.rbz` | `8a44fb7afa618ad2de6378092d92ed2d1c6acf5ed2d7962a126476c1bdc72076` |

---

## Quick Start

1. Run **`ArunikaRender-Setup-0.4.0-alpha.exe`** to install Arunika Studio.
2. Run **`ArunikaLiveSync-SketchUp-Setup-0.4.0-alpha.exe`** (or install **`ArunikaLiveSync.rbz`** via SketchUp Extension Manager).
3. Open your model in SketchUp → click **Extensions → Arunika Live Sync** (or the toolbar icon) and render live with **Live Sync**, **GPU Path Tracer**, **Auto-PBR**, **AI Director**, and **Batch Scene Queue**.
