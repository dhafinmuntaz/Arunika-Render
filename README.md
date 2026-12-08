# Arunika Render

**Free Real-Time Architectural Rendering for SketchUp — MIT Licensed ($0 Forever)**

Live Showcase: <https://dhafinmuntaz.github.io/Arunika-Render/>  
Latest Release: **v0.3.1-alpha** (SketchUp Live Sync **v1.2.0**)

---

## Downloads (`v0.3.1-alpha`)

| Package | Purpose | Size | Download |
| --- | --- | --- | --- |
| **Arunika Studio Installer** | Full Windows 10/11 studio app (`arunika-viewer.exe`, OIDN denoiser, assets & bundled Live Sync) | 68.7 MB | [ArunikaRender-Setup-0.3.1-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.1-alpha/ArunikaRender-Setup-0.3.1-alpha.exe) |
| **SketchUp Live Sync Installer** | Auto-detects installed SketchUp 2020 to latest and installs/updates the extension | 237.7 KB | [ArunikaLiveSync-SketchUp-Setup-0.3.1-alpha.exe](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.1-alpha/ArunikaLiveSync-SketchUp-Setup-0.3.1-alpha.exe) |
| **Manual SketchUp Plugin** | Install directly inside SketchUp via *Extensions → Extension Manager* | 53.4 KB | [ArunikaLiveSync.rbz](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.1-alpha/ArunikaLiveSync.rbz) |

---

## What's New in v0.3.1-alpha (Ext 1.2.0)

- **Much Faster Hierarchical Live Sync:** Re-engineered SketchUp Live Sync (`v1.2.0`) uses hierarchical per-definition extraction, non-blocking off-main-thread mesh/tangent prep, `2–6` parallel texture workers, and adaptive polling (`5 ms` active / `33 ms` idle) so heavy models sync without freezing SketchUp.
- **Stable Hide/Unhide, Nested Transforms & Undo/Redo:** Fixed geometry jumping or snapping into wrong positions when hiding/unhiding objects in SketchUp, undoing/redoing, or editing nested components and moving the camera while loading.
- **Direct SKP 2022–2023 Support:** Expanded `.skp` import compatibility to support SketchUp 2022–2023 scenes alongside newer versions.
- **In-App GitHub Auto-Updater + Extension Sync:** Checks GitHub Releases automatically after the startup Control Guide closes and detects/updates both **Arunika Studio** and the **Arunika Live Sync** SketchUp extension.
- **Better Lighting, Shadows & Viewport/Render Parity:** Improved soft contact shadows (sun & light objects), boosted lumens multiplier while preserving light properties across moves, added undo/redo & deletion for brushed/scattered assets, switched left-drag orbit to focus on the pressed point, and upgraded AI Director viewport-scoped lighting and framing.

---

## SHA-256 Verification

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.3.1-alpha.exe` | `8dae38e9f61d52fbe2349fdc3d46f75f757f083ebd4fdb0bf7f8a7f94be6d759` |
| `ArunikaLiveSync-SketchUp-Setup-0.3.1-alpha.exe` | `869a2a94a06087fdf74d369b3e500464f45a57305670f806e1cb010237290778` |
| `ArunikaLiveSync.rbz` | `495e99f40a0c1c44dd451edb176c307c2ae5e6c18bad60e7d20f58dd046fbdb7` |

---

## Quick Start

1. Run **`ArunikaRender-Setup-0.3.1-alpha.exe`** to install Arunika Studio.
2. Run **`ArunikaLiveSync-SketchUp-Setup-0.3.1-alpha.exe`** (or install **`ArunikaLiveSync.rbz`** via SketchUp Extension Manager).
3. Open your model in SketchUp → click **Extensions → Arunika Live Sync** (or the toolbar icon) and render live with **Live Sync**, **AI Director**, and **OIDN Denoising**.
