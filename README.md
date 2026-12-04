# Kinetic Lyric Video & Live Stream Visualizer

Audio-reactive kinetic lyric engine and live visualizer built with Python (`faster-whisper`, `librosa`, `FFmpeg`) and a zero-dependency HTML5 Web Audio API client. Designed around the **Structural Clarity & Dynamic Resonance** visual identity system (`#0F172A`, `#0D9488`, `#D97706`, `#F8FAFC`).

---

## Key Features

1. **AI Word-Level Timestamp Extraction (`faster-whisper`)**:
   - Quantized INT8 CTranslate2 execution on CPU.
   - Extracts exact sub-second word alignments for complex lyrics and chants.
2. **Audio-Reactive Kinetic Typography & Strobe-Free Engine**:
   - **Grounded Contrast:** Deep Slate (`#0F172A`) base with crisp Chalk White (`#F8FAFC`) typography. Zero full-frame strobing or harsh polarity flips.
   - **Elastic Spring Scaling:** Text pulses smoothly to kick drum and bass transients using gentle ease-out physics.
   - **Soft Ambient Radial Breathing:** Low-opacity Signal Teal (`#0D9488`) and Resonant Amber (`#D97706`) atmospheric glow.
   - **Harmonic Lattice Waveform:** Real-time audio spectrum contour at the canvas base (*Node = Structure, Connection = Relationship, Flow = Resonance*).
   - **Sensory Controls:** In-app toggles for `Strobe-Free`, `Ambient Aura`, and `Subtle Glitch`, plus a Shake Damping slider (default 0% rock-steady).
3. **Dual Form Factors**:
   - **Live Web Visualizer (`index.html`):** Runs purely in the browser with Web Audio API for interactive playback and live microphone audio reactivity.
   - **Offline Video Renderer (`render_video.py`):** Pipes frames directly to FFmpeg with `yuv420p` and `+faststart` moov atoms for instant cloud streaming.

---

## Unified Generative Video Studio & Adobe Capture Color Harmony (`generator/`)

Built on top of the sensory-safe, no-strobe v3 music-reactive engine (`CCA macro-spirals`, `Gray-Scott Reaction-Diffusion`, `Kaleidoscopic Crystal Automaton`, `Chladni Guitar Cymatics + 6 Polyphonic Strings`, `Truchet Ribbons`, `Guilloché Harmonics`, and collision-free kinetic lyric placards):

- **Adobe Capture–Style Multi-Color Harmony Selector (`generator/color_harmony.py` & `generator/studio/index.html`):**
  - Choose **2, 3, 4, or 5** swatch schemes across **10 harmony rules** (`analogous`, `complementary`, `split_complementary`, `triad`, `tetrad_square`, `tetrad_rectangle`, `compound`, `monochromatic`, `shades`, `custom` free pins).
  - Switch between **RYB Artist Wheel** and **RGB Digital Wheel**, and edit any swatch across synchronized **HSB/Wheel, RGB, HSL, CMYK, CIELAB, and HEX** schemas.
  - Extract 2–5 swatch mood palettes (`luminous`, `colorful`, `bright`, `muted`, `deep`) directly from cover art or film stills.
  - Enforces **WCAG ≥ 4.5:1 lyric contrast** and **100% no-strobe sensory safety** across `lifted`, `slate`, and `chalk` canvas groundings.
- **Whisper Auto-Lyrics (`generator/lyrics.py` + Studio UI):**
  - Automatic CPU INT8 `faster-whisper` word or 2–4 word phrase alignment (runs automatically whenever `--lyrics` is omitted, or via one-click **Auto-Extract Lyrics (Whisper)** inside the Studio UI).
  - Music-aware default (`vad_filter=False` so singing over loud guitars isn't clipped), optional lyrics/title vocabulary hints (`--whisper-prompt`), live editable timestamp table, real-time audio-synced lyric preview, and one-click MP4 rendering.

```bash
# Launch the interactive Adobe Capture Color Harmony + Whisper Auto-Lyrics Studio
.venv/bin/python -m generator.studio_server --port 8787

# Render a 6-world contact sheet in any Adobe Capture harmony
.venv/bin/python -m generator.render --preview-grid output/harmony_sheet.png \
  --harmony split_complementary --count 4 --wheel ryb --base "#0D9488" --spread 32

# Auto-transcribe with Whisper + render MP4 in one command (no manual lyrics.json needed!)
.venv/bin/python -m generator.render --audio track.mp3 \
  --whisper-model base --lyric-granularity phrase \
  --harmony tetrad_square --count 4 --wheel ryb --base "#8E3BE0" -o output/video.mp4
```

## Local Development & Live Server

To run the dual HTTP (`8090`) and HTTPS (`8443`) local server:

```bash
python3 server.py --http-port 8090 --https-port 8443
```

Visit:
- HTTP: `http://localhost:8090`
- HTTPS: `https://localhost:8443` (unlocks `getUserMedia` microphone access on mobile/LAN)

---

## Vercel Deployment

Deploy directly with Vercel CLI:

```bash
vercel --prod
```

Or connect the repository on GitHub (`erikssonaicloud-gif/kinetic-lyric-visualizer`).
