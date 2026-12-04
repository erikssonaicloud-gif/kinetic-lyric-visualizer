"""
Unified Musical Expression & Beat Feature Extractor (NumPy + SciPy, zero Numba stall).

Accepts any audio file (.mp3, .m4a, .wav, .flac), decodes cleanly to 16 kHz mono WAV
via ffmpeg, and extracts frame-accurate musical expression curves:
  - Fitzgerald (2010) Median-Filter Harmonic/Percussive Spectrogram Separation
  - Harmonic Product Spectrum (HPS) Lead Guitar / Vocal Pitch Contour (f0)
  - Melodic Velocity / String-Bend Speed (`pitch_vel`)
  - 12-Note Pitch-Class Chroma -> Circle-of-Fifths Continuous Harmony Hue (`tonal_hue`)
  - Spectral Centroid Brightness (`brightness`)
  - 6 Polyphonic Harmonic String Envelopes (`strings[0..5]`)
  - Percussive Beat Onset Times (`beats`)
  - Integrated Monotonic Musical Phase `Phi(t)`
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


def _decode_to_mono_16k(audio_path: str | Path) -> tuple[int, np.ndarray]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(audio_path),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            str(wav_path),
        ]
        subprocess.run(cmd, check=True)
        with wave.open(str(wav_path), "rb") as w:
            sr = w.getframerate()
            y = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        return sr, y
    finally:
        if wav_path.exists():
            wav_path.unlink()


def extract_musical_features(
    audio_path: str | Path,
    fps: int = 24,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Extract multi-dimensional musical reactivity features for any audio track."""
    sr, y = _decode_to_mono_16k(audio_path)
    duration = len(y) / sr
    n_frames = max(1, int(np.ceil(duration * fps)))
    n_fft = 2048
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Frame-aligned STFT magnitude spectrogram (F, T)
    S = np.zeros((len(freqs), n_frames), dtype=np.float32)
    for i in range(n_frames):
        c = int(i * sr / fps)
        s0 = max(0, c - n_fft // 2)
        chunk = y[s0:s0 + n_fft]
        if len(chunk) < n_fft:
            chunk = np.pad(chunk, (0, n_fft - len(chunk)))
        S[:, i] = np.abs(np.fft.rfft(chunk * win))

    # 1. Fitzgerald (2010) HPSS
    H_med = median_filter(S, size=(1, 17))
    P_med = median_filter(S, size=(17, 1))
    denom = H_med ** 2 + P_med ** 2 + 1e-8
    S_harm = S * ((H_med ** 2) / denom)
    S_perc = S * ((P_med ** 2) / denom)

    harm_rms = np.sqrt(np.mean(S_harm ** 2, axis=0))
    perc_rms = np.sqrt(np.mean(S_perc ** 2, axis=0))

    # 2. Lead Guitar / Melody Pitch Contour via Harmonic Product Spectrum (180..2200 Hz)
    f_min_bin = int(180 / (sr / n_fft))
    f_max_bin = int(2200 / (sr / n_fft))
    hps = S_harm[f_min_bin:f_max_bin, :].copy()
    for h_mult in (2, 3):
        ds = S_harm[::h_mult, :]
        limit = min(hps.shape[0], ds.shape[0] - f_min_bin)
        if limit > 0:
            hps[:limit, :] *= (0.35 + ds[f_min_bin:f_min_bin + limit, :])

    peak_bins = f_min_bin + np.argmax(hps, axis=0)
    f0_hz = freqs[peak_bins]
    midi_raw = 69.0 + 12.0 * np.log2(np.maximum(f0_hz, 180.0) / 440.0)

    valid = harm_rms > np.percentile(harm_rms, 15)
    midi_held = midi_raw.copy()
    last_m = 64.0
    for i in range(n_frames):
        if valid[i]:
            last_m = float(midi_held[i])
        else:
            midi_held[i] = last_m

    midi_smooth = gaussian_filter1d(midi_held, sigma=1.8)
    pitch_norm = np.clip((midi_smooth - 55.0) / 28.0, 0.0, 1.0)
    pitch_vel = np.abs(np.gradient(midi_smooth)) if n_frames > 1 else np.zeros(n_frames)
    pitch_vel_smooth = np.clip(gaussian_filter1d(pitch_vel, sigma=1.8) / 1.6, 0.0, 1.0)

    # 3. Spectral Brightness
    spec_sum = np.sum(S_harm, axis=0) + 1e-6
    centroid = np.sum(freqs[:, None] * S_harm, axis=0) / spec_sum
    cent_norm = np.clip((gaussian_filter1d(centroid, sigma=1.8) - 650.0) / 2100.0, 0.0, 1.0)

    # 4. 12-Note Pitch-Class Chroma -> Circle-of-Fifths Harmony Angle
    chroma = np.zeros((12, n_frames), dtype=np.float32)
    mus_mask = (freqs >= 80.0) & (freqs <= 4200.0)
    mus_bins = np.where(mus_mask)[0]
    bin_midis = np.round(69.0 + 12.0 * np.log2(freqs[mus_bins] / 440.0)).astype(np.int32) % 12
    for pc in range(12):
        pc_bins = mus_bins[bin_midis == pc]
        if len(pc_bins):
            chroma[pc, :] = np.sum(S_harm[pc_bins, :], axis=0)

    fifths = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]
    ang = np.array([2.0 * np.pi * k / 12.0 for k in range(12)])[:, None]
    cw = chroma[fifths, :]
    vx = gaussian_filter1d(np.sum(cw * np.cos(ang), axis=0), sigma=4.5)
    vy = gaussian_filter1d(np.sum(cw * np.sin(ang), axis=0), sigma=4.5)
    tonal_hue = (np.arctan2(vy, vx) / (2.0 * np.pi)) % 1.0

    # 5. 6 Polyphonic Harmonic String Bands
    band_edges = [(80, 180), (180, 360), (360, 700), (700, 1350), (1350, 2500), (2500, 5200)]
    strings = []
    for f_lo, f_hi in band_edges:
        bm = (freqs >= f_lo) & (freqs < f_hi)
        env = gaussian_filter1d(np.mean(S_harm[bm, :], axis=0), sigma=1.3)
        p96 = float(np.percentile(env, 96)) or 1.0
        strings.append([round(float(x), 4) for x in np.clip(env / p96, 0.0, 1.0)])

    harm_n = np.clip(gaussian_filter1d(harm_rms, sigma=1.3) / (np.percentile(harm_rms, 97) or 1.0), 0.0, 1.0)
    perc_n = np.clip(gaussian_filter1d(perc_rms, sigma=1.2) / (np.percentile(perc_rms, 97) or 1.0), 0.0, 1.0)

    # 6. Percussive Beat Peak Picking (lightweight, deterministic)
    onset_flux = np.maximum(0.0, np.diff(perc_n, prepend=perc_n[0]))
    thr = float(np.percentile(onset_flux, 82)) if len(onset_flux) > 10 else 0.05
    min_gap = max(1, int(0.32 * fps))
    beats: list[float] = []
    last_b = -min_gap
    for i in range(1, n_frames - 1):
        if (i - last_b) >= min_gap and onset_flux[i] > thr and onset_flux[i] >= onset_flux[i - 1] and onset_flux[i] >= onset_flux[i + 1]:
            beats.append(round(i / fps, 3))
            last_b = i

    out = {
        "fps": fps,
        "duration": round(duration, 3),
        "total_frames": n_frames,
        "harm_energy": [round(float(x), 4) for x in harm_n],
        "perc_energy": [round(float(x), 4) for x in perc_n],
        "pitch_norm": [round(float(x), 4) for x in pitch_norm],
        "pitch_vel": [round(float(x), 4) for x in pitch_vel_smooth],
        "brightness": [round(float(x), 4) for x in cent_norm],
        "tonal_hue": [round(float(x), 4) for x in tonal_hue],
        "strings": strings,
        "beats": beats,
    }
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out), encoding="utf-8")
    return out


def build_musical_phase_array(feats: dict[str, Any]) -> np.ndarray:
    """Integrate instantaneous harmonic energy + melodic velocity into monotonic phase Phi(t)."""
    n = feats["total_frames"]
    dt = 1.0 / feats["fps"]
    phi = np.zeros(n, dtype=np.float64)
    cur = 0.0
    for i in range(n):
        speed = 0.22 + 2.65 * feats["harm_energy"][i] + 1.75 * feats["pitch_vel"][i]
        cur += speed * dt
        phi[i] = cur
    return phi


def frame_features(feats: dict[str, Any], i: int) -> dict[str, Any]:
    idx = min(i, feats["total_frames"] - 1)
    return {
        "harm": feats["harm_energy"][idx],
        "perc": feats["perc_energy"][idx],
        "pitch": feats["pitch_norm"][idx],
        "pvel": feats["pitch_vel"][idx],
        "bright": feats["brightness"][idx],
        "hue": feats["tonal_hue"][idx],
        "strings": [feats["strings"][s][idx] for s in range(6)],
    }
