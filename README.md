# Arunika Render — Live Architectural Rendering for SketchUp

![Arunika Render Studio](media/demo_ai_prompt_poster_1080p.webp)

**Arunika Render** pairs with **SketchUp 2020 to latest** on Windows for real-time PBR look development, physical sunlight and sky studies, interior fixtures, live section planes, and `$0` AI lighting and material direction.

- **Release Page:** https://dhafinmuntaz.github.io/Arunika-Render/
- **Releases & Installers:** https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/ArunikaRender

---

## Downloads (`v0.2.0-alpha`)

Download the installers directly from the [GitHub Releases page](https://github.com/dhafinmuntaz/Arunika-Render/releases/tag/ArunikaRender):

| Package | Size | Purpose |
| --- | --- | --- |
| [`ArunikaRender-Setup-0.2.0-alpha.exe`](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/ArunikaRender/ArunikaRender-Setup-0.2.0-alpha.exe) | 68.4 MB | Full Windows desktop render studio installer |
| [`ArunikaLiveSync-SketchUp-Setup-0.2.0-alpha.exe`](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/ArunikaRender/ArunikaLiveSync-SketchUp-Setup-0.2.0-alpha.exe) | 121.6 KB | Standalone SketchUp extension installer (auto-detects SketchUp 2020 to latest) |
| [`ArunikaLiveSync.rbz`](https://github.com/dhafinmuntaz/Arunika-Render/releases/download/ArunikaRender/ArunikaLiveSync.rbz) | 40.6 KB | Manual SketchUp plugin package for Extension Manager |

### Verify SHA-256 Checksums

Run `Get-FileHash` in PowerShell before running your downloaded files:

```powershell
Get-FileHash .\ArunikaRender-Setup-0.2.0-alpha.exe -Algorithm SHA256
Get-FileHash .\ArunikaLiveSync-SketchUp-Setup-0.2.0-alpha.exe -Algorithm SHA256
Get-FileHash .\ArunikaLiveSync.rbz -Algorithm SHA256
```

| File | SHA-256 |
| --- | --- |
| `ArunikaRender-Setup-0.2.0-alpha.exe` | `11640b5f08114d01201e04b4d88039dfd6509eff8305764191ab086673f6c7e4` |
| `ArunikaLiveSync-SketchUp-Setup-0.2.0-alpha.exe` | `354162f962977f7e191a98e20f18f171d5875e05681e97243c933e0a3c3670d7` |
| `ArunikaLiveSync.rbz` | `32c8f8f53b7bd1a05267efae097f80754c7a6653410ac1ffc6a2030ab4ae7f94` |

---

## Quick Start in 4 Steps

1. **Install Arunika Render & SketchUp LiveSync**
   - Run `ArunikaRender-Setup-0.2.0-alpha.exe` to install the Windows render studio.
   - Run `ArunikaLiveSync-SketchUp-Setup-0.2.0-alpha.exe` to automatically detect all installed SketchUp versions from **2020 to latest** and install the extension (or install `ArunikaLiveSync.rbz` manually in SketchUp via **Extensions → Extension Manager → Install Extension**).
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
