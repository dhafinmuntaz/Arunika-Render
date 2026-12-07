# Arunika Render — Live Architectural Rendering for SketchUp

![Arunika Render Studio](media/demo_ai_prompt_poster_1080p.webp)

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

- **Official Windows App & Installer Icons:** Arunika now displays its brand icon on the Windows taskbar, desktop shortcut, Start Menu, and installers.
- **Faster Large-Model Live Sync:** Upgraded memory caching and shared SketchUp component instancing prevent GPU crashes on heavy scenes, and Arunika automatically closes when host SketchUp exits.
- **Clean 2D SketchUp Lights & Dedicated Tag:** Light proxies in SketchUp are clean flat 2D symbols placed on the **`Arunika Lights`** tag, paired with properly sized toolbar icons, shared component editing, multi-select & `Ctrl+G` grouping, and default **Shadows Off / Light Only Off**.
- **Responsive Interface & Controls Guide:** Drag or resize the borderless window smoothly, work cleanly in narrow or portrait layouts with scrolling marquee text for long names, press `F1` anytime for the startup **Controls & Shortcuts** guide, and get cleaner **Ultra** renders.

### Verify SHA-256 Checksums

Run `Get-FileHash` in PowerShell before running your downloaded files:

```powershell
Get-FileHash .\ArunikaRender-Setup-0.3.0-alpha.exe -Algorithm SHA256
Get-FileHash .\ArunikaLiveSync-SketchUp-Setup-0.3.0-alpha.exe -Algorithm SHA256
Get-FileHash .\ArunikaLiveSync.rbz -Algorithm SHA256
```

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.3.0-alpha.exe` | `cac17fc86af01456805e4d1ac101cb11ac8467e3c85b5508b3b985871a1b1eb8` |
| `ArunikaLiveSync-SketchUp-Setup-0.3.0-alpha.exe` | `ca8d33b118888bde19defccc2f3fde0a21f16ada1572afe8af3bb12f8a9203be` |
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
