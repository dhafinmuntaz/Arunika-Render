# Arunika Render — Free Render for All (MIT License)

![Arunika Render Studio](media/demo_ai_prompt_poster_1080p.webp)

**Free Render for All — MIT License ($0 Forever for students, freelancers, and commercial studios).**
**Arunika Render** pairs with **SketchUp 2020 to latest** on Windows for real-time PBR look development, physical sunlight and sky studies, interior fixtures, live section planes, and `$0` AI lighting and material direction.

- **Release Page:** https://dhafinmuntaz.github.io/Arunika-Render/
- **Releases & Installers:** https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/v0.3.0-alpha

---

## Downloads (`v0.3.0-alpha`)

Download the installers directly from the [GitHub Releases page](https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/v0.3.0-alpha):

| Package | Size | Purpose |
| --- | --- | --- |
| [`ArunikaRender-Setup-0.3.0-alpha.exe`](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.0-alpha/ArunikaRender-Setup-0.3.0-alpha.exe) | 68.6 MB | Full Windows desktop render studio installer |
| [`ArunikaLiveSync-SketchUp-Setup-0.3.0-alpha.exe`](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.0-alpha/ArunikaLiveSync-SketchUp-Setup-0.3.0-alpha.exe) | 223.1 KB | Standalone SketchUp extension installer (auto-detects SketchUp 2020 to latest) |
| [`ArunikaLiveSync.rbz`](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/v0.3.0-alpha/ArunikaLiveSync.rbz) | 45.9 KB | Manual SketchUp plugin package (`v1.1.0`) for Extension Manager |

### What's New in `v0.3.0-alpha`

- **Free Render for All (MIT License):** $0 forever with no seat fees, watermarks, or usage restrictions for students, freelancers, and commercial studios.
- **Clean Clipping-Free SketchUp Surfaces:** Eliminated z-fighting and texture clipping on coplanar and thin two-sided SketchUp faces across still renders, live viewport, and orbit videos.
- **Brush Undo/Redo & Prop Deletion:** Undo (`Ctrl+Z`) and redo painted brush strokes, scatter batches, and select/`Del` props directly in the viewport.
- **Orbit Around Clicked Point:** Left-click dragging smoothly orbits around the exact surface point under your cursor without sudden camera jumps.
- **Calibrated Medium / High / Ultra Render Tiers:** Upgraded anti-aliasing, Gaussian shadow filtering, 6-mip Bloom, and Studio Path Tracer exposure balance so every render tier matches or exceeds viewport quality.
- **Camera-Locked Viewport AI Director & Built-In Auto-Updater:** Keeps your exact framing locked while placing lights and entourage directly on visible viewport surfaces, plus automatic GitHub update checks (`Help > Check for Updates...`).

### Verify SHA-256 Checksums

Run `Get-FileHash` in PowerShell before running your downloaded files:

```powershell
Get-FileHash .\ArunikaRender-Setup-0.3.0-alpha.exe -Algorithm SHA256
Get-FileHash .\ArunikaLiveSync-SketchUp-Setup-0.3.0-alpha.exe -Algorithm SHA256
Get-FileHash .\ArunikaLiveSync.rbz -Algorithm SHA256
```

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.3.0-alpha.exe` | `3b2a9e4531b52e6d71b8c1d5cc255195745b813a496010f0c00d0a54efabf68c` |
| `ArunikaLiveSync-SketchUp-Setup-0.3.0-alpha.exe` | `8b11df80156204c69572e38ed517fb7997238c83fada280819b9e88f8caea262` |
| `ArunikaLiveSync.rbz` | `58ac16395991797e7f076fa60207abaa3f211f2c2f107bf4fe670b9abc08f045` |

---

## Quick Start in 4 Steps

1. **Install Arunika Render & SketchUp LiveSync**
   - Run `ArunikaRender-Setup-0.3.0-alpha.exe` to install the Windows render studio.
   - Run `ArunikaLiveSync-SketchUp-Setup-0.3.0-alpha.exe` to automatically detect all installed SketchUp versions from **2020 to latest** and install the extension (or install `ArunikaLiveSync.rbz` manually in SketchUp via **Extensions → Extension Manager → Install Extension**).
2. **Start LiveSync**
   - Open your architectural model in SketchUp and click **Extensions → Arunika Live Sync → Start LiveSync**. Camera framing, geometry, textures, and sun orientation stay synchronized.
3. **Adjust Lighting by Hand or `$0` AI Render Director**
   - Tune Geo Sky sun elevation, clouds, materials, and interior fixtures manually, or open **AI Director** and select a `$0` preset:
     - **OpenRouter Free** (`openrouter/free` with 1-click browser sign-in or free API key)
     - **Google AI Studio Free Tier** (`Gemini` API free tier)
     - **Groq Free Tier** (`Llama` vision free tier)
     - **Local Offline Models** (`Ollama` / `LM Studio` with zero API keys)
4. **Compare Before / After & Export**
   - Every AI prompt automatically saves a checkpoint. Use **Before / After Compare** to inspect PBR material and lighting changes side by side, or **Revert AI Changes** at any time.

---

## Security & Privacy Notes

- Provider credentials stay encrypted locally inside **Windows Credential Manager**.
- Local file paths and client model filenames are masked (`M01`, `L01`) before sending scene telemetry to any cloud provider.
- This repository hosts the public release showcase and documentation only.
