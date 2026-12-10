# Arunika Render

**Free Real-Time Architectural Rendering for SketchUp — MIT Licensed ($0 Forever)**

Live Showcase: <https://dhafinmuntaz.github.io/Arunika-Render/>  
Latest Release: **v0.3.2-alpha** (SketchUp Live Sync **v1.3.0**)

---

## Downloads (`v0.3.2-alpha`)

| Package | Purpose | Size | Download |
| --- | --- | --- | --- |
| **Arunika Studio Installer** | Full Windows 10/11 studio app (`arunika-viewer.exe`, GPU/CPU Path Tracer + OIDN denoiser, assets & bundled Live Sync) | 69.1 MB | [ArunikaRender-Setup-0.3.2-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.2-alpha/ArunikaRender-Setup-0.3.2-alpha.exe) |
| **SketchUp Live Sync Installer** | Auto-detects installed SketchUp 2020 to latest and installs/updates the extension + native C/Rust bridge | 381.4 KB | [ArunikaLiveSync-SketchUp-Setup-0.3.2-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.2-alpha/ArunikaLiveSync-SketchUp-Setup-0.3.2-alpha.exe) |
| **Manual SketchUp Plugin** | Install directly inside SketchUp via *Extensions → Extension Manager* | 197.0 KB | [ArunikaLiveSync.rbz](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.2-alpha/ArunikaLiveSync.rbz) |

---

## What's New in v0.3.2-alpha (Ext 1.3.0)

- **GPU Compute Path Tracer (`wgpu`) + Material Parity:** Offline Studio Path Tracer now runs natively on your GPU via `wgpu` compute shaders (GeoSky LUT, HDRI CDF importance sampling, RIS multi-light, IES profiles, tinted glass Beer-Lambert, GGX + clearcoat, DOF, orthographic mode, section cuts, and adaptive Welford sampling) with seamless CPU fallback (`ARUNIKA_PT_BACKEND=cpu` or beveled edges).
- **Native Rust/C SketchUp Live Sync Bridge (`Ext 1.3.0`):** Bundled `arunika_skp_bridge.dll` loads directly inside SketchUp 2020–2027 to tessellate components and stream `AKM1` binary frames without Ruby array allocations, paired with zero-clone `Arc` UV sharing and background PBR texture workers—keeping automatic pure-Ruby fallback if unavailable.
- **Auto-PBR Material Maps & 1024 px Architectural Presets:** Generate Scharr Normals, PBR Roughness, multi-radius Cavity AO, and Depth from Base Color with 1 click (**Auto-PBR from Base** / **Auto-PBR All**), plus 4 new 1024 px templates (*Brushed Steel*, *Frosted Glass*, *Linen Fabric*, *Calm Water*). Auto-PBR source maps stay CPU-only (zero duplicate GPU VRAM), run on background worker threads, and preserve matte Balanced SSR performance.
- **SketchUp Scene Tabs → 1-Click Batch Render Queue:** Scrollable Scene Tabs in the viewport + multi-scene checkboxes (**Batch All / Render All**) with per-scene sun direction, hidden tag/layer states, orthographic height, and PNG/JPG/EXR export.

---

## SHA-256 Verification

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.3.2-alpha.exe` | `305d37e7b9bbe489179252bdf16da709f280821f1bb4e3d9cd7a5fd716338445` |
| `ArunikaLiveSync-SketchUp-Setup-0.3.2-alpha.exe` | `6f6bb866a952b3695b4cd3e3c8b8b76a124661dcc426354fb894ea64219380f0` |
| `ArunikaLiveSync.rbz` | `09671acd339ebcceb64f3b8cf31154a0c874660d0ab828d14b0d73946b0e9fb9` |

---

## Quick Start

1. Run **`ArunikaRender-Setup-0.3.2-alpha.exe`** to install Arunika Studio.
2. Run **`ArunikaLiveSync-SketchUp-Setup-0.3.2-alpha.exe`** (or install **`ArunikaLiveSync.rbz`** via SketchUp Extension Manager).
3. Open your model in SketchUp → click **Extensions → Arunika Live Sync** (or the toolbar icon) and render live with **Live Sync**, **GPU Path Tracer**, **Auto-PBR**, **AI Director**, and **Batch Scene Queue**.
