# Arunika Render

**Free Real-Time Architectural Rendering for SketchUp — MIT Licensed ($0 Forever)**

Live Showcase: <https://dhafinmuntaz.github.io/Arunika-Render/>  
Latest Release: **v0.4.0-alpha** (SketchUp Live Sync **v1.3.0**)

---

## Downloads (`v0.4.0-alpha`)

| Package | Purpose | Size | Download |
| --- | --- | --- | --- |
| **Arunika Studio Windows Installer** | Full Windows 10/11 studio app (`arunika-viewer.exe`, GPU SAH Path Tracer + OIDN 2.x denoiser, assets) **plus bundled 1-click SketchUp 2020–latest Live Sync extension** | 66.0 MB | [ArunikaRender-Setup-0.4.0-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaRender-Setup-0.4.0-alpha.exe) |
| **Arunika Render Linux x86_64 Installer** | Native Rust Linux x86_64 studio app (Ubuntu 22.04+ / GLIBC 2.35+) + bundled Intel OIDN 2.5.1 runtime (`chmod +x ... && ./ArunikaRender-Linux-x86_64-0.4.0-alpha.run`) | 88.8 MB | [ArunikaRender-Linux-x86_64-0.4.0-alpha.run](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaRender-Linux-x86_64-0.4.0-alpha.run) |
| **SketchUp Live Sync Extension (`.rbz`)** | Standalone SketchUp 2020–latest plugin with **Wine <-> Linux** texture & launcher support (install via **Extensions → Extension Manager**) | 198 KB | [ArunikaLiveSync.rbz](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.4.0-alpha/ArunikaLiveSync.rbz) |

---

## What's New in v0.4.0-alpha (Ext 1.3.0)

- **Native Linux x86_64 + Wine SketchUp Support:** Native Rust Linux installer (`ArunikaRender-Linux-x86_64-0.4.0-alpha.run`) with bundled OIDN 2.5.1 libraries, XDG config/vault paths, automatic `Z:/tmp` & Wine drive-path translation in Live Sync, and a Wine-ready `ArunikaLiveSync.rbz` extension for SketchUp under Wine.
- **Lean & Instant Real-Time Architecture:** Stripped legacy entourage bloat and terrain hills, eliminated idle redraw churn with on-demand event rendering (`reactive_low_power`), and upgraded mouse picking, brush placement, and auto-focus rays to a 12-bin **BVH** (`mesh_bvh`) for crisp, zero-lag responsiveness.
- **Physically Calibrated Daylight, Interior Lights & AgX Punchy Look:** Unified `EV100` sky, sun, emissive nits, and interior artificial light luminance with realistic inverse-square falloff and **AgX Punchy** tone mapping so indoor/outdoor ratios feel natural without manual slider fighting.
- **Dot-Free Cone-Filtered SSR & Complete PBR Map Pipeline:** Custom `arunika_ssr.wesl` cone-traced Vogel-disc SSR with sky/matte GPU early-out eliminates salt-and-pepper specular dots on low-roughness & metallic surfaces, paired with 6-mip **GGX PMREM** spherical-harmonics IBL, OpenGL tangent handedness (`+Y`/`-dP/dv`), and non-destructive Normal strength (`0–2`), DX Flip-Y, Invert Roughness, Invert Depth, and 20×20 Inspector map thumbnails.
- **D5-Class GPU Compute Path Tracer + OIDN 2.x Aux Prefiltering:** Upgraded `studio_pt.wgsl` + `studio.rs` with a **12-bin SAH BVH**, **GeoSky CDF** + unbiased **Window Portal MIS**, distortion-free **thin-walled architectural glass**, indirect firefly clamping, **4 SPP/dispatch** GPU batching, persistent BVH + VRAM scene caching for instant camera orbits, and **OIDN 2.x auxiliary prefiltering** (`clean_aux(true)` with `High`/`Balanced` quality tiers).
- **60 FPS Responsiveness, Fast Model Loading & Low-Power Idle Refresh:** Fixed an `egui::Context` deadlock in textured Material Inspector rows, moved GeoSky/PMREM rebuilds, single-material Auto-PBR, and `1024×1024` procedural Architectural Presets to background threads, accelerated Section Cuts (`30×` faster), added **indexed vertex welding + single-pass analytical tangents**, **spatial `16 m × 16 m` static `(material, layer)` draw-call batching** with on-demand node materialization, **parallel CPU texture decode + fast integer 2×2 mipmaps**, **adaptive orbit step-down**, **change-detection guards**, and **true idle low-power redraw mode** (`WinitSettings`).
- **Calibrated Lighting, Glass Picking & Live Sync Scene Recovery:** Tuned Inspector Emissive intensity (`0–50`), added a `16×` calibrated Light Object multiplier across a full-travel `20–500k lm` log slider, enabled **Alt+Click & Picker glass selection**, fixed SketchUp **Section-to-Perspective Live Sync** missing geometry recovery, and bundled the **SketchUp 2020–latest Live Sync extension** directly inside **`ArunikaRender-Setup-0.4.0-alpha.exe`**.

---

## SHA-256 Verification

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.4.0-alpha.exe` | `e50d601e1da040219dc226a361c36421ae80f198b09eb465db58c2ba5be3a08e` |
| `ArunikaRender-Linux-x86_64-0.4.0-alpha.run` | `f3c70cd360eb721c1fd6f5bac1139ae44b5d2c64ac2a768252dd69d5cf722c0c` |
| `ArunikaLiveSync.rbz` | `50d7291bf7b1a0e7d054ae65d7deddda3f4bb081a4ec891c9ed55333904cb645` |

---

## Quick Start

### Windows
1. Run **`ArunikaRender-Setup-0.4.0-alpha.exe`** — keep **"SketchUp Live Sync Extension"** checked during setup to install both Arunika Studio and the SketchUp 2020–latest plugin in one step.
2. Open your model in SketchUp → click **Extensions → Arunika Live Sync**.

### Linux + SketchUp under Wine
1. Run the native Rust Linux installer:
   ```bash
   chmod +x ArunikaRender-Linux-x86_64-0.4.0-alpha.run
   ./ArunikaRender-Linux-x86_64-0.4.0-alpha.run
   ```
2. Launch native `arunika-render` (or `arunika-viewer`).
3. Inside SketchUp (running under Wine), go to **Extensions → Extension Manager → Install Extension** and select **`ArunikaLiveSync.rbz`**. Then click **Start Live Sync** (connects over `127.0.0.1:47821`, sharing exported textures via `/tmp/arunika_live_sync_tex`).
