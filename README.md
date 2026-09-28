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
