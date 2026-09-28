"""Kinetic Lyric Video Renderer with audio-reactive typography and post-punk glitch fx."""

import argparse
import json
import math
import os
import subprocess
import numpy as np
import librosa
from PIL import Image, ImageDraw, ImageFont


SYSTEM_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/ttf-bitstream-vera/VeraBd.ttf",
    "/usr/share/fonts/truetype/ttf-bitstream-vera/Vera.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def resolve_font(preferred_font: str | None = None, font_size: int = 120) -> ImageFont.FreeTypeFont:
    """Finds an available bold sans-serif font."""
    candidates = []
    if preferred_font:
        candidates.append(preferred_font)
    candidates.extend(SYSTEM_FONTS)

    for path in candidates:
        if path and os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue
    return ImageFont.load_default()


def analyze_audio(audio_path: str):
    """Extracts beat track, dynamic tempos, and guitar harmonic onsets (>2500Hz)."""
    print(f"[Librosa] Loading audio from '{audio_path}'...")
    y, sr = librosa.load(audio_path, sr=22050)
    duration = float(librosa.get_duration(y=y, sr=sr))

    print("[Librosa] Analyzing dynamic beats and tempo...")
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    if hasattr(tempo, "__len__"):
        tempo = float(tempo[0]) if len(tempo) > 0 else 120.0
    print(f"[Librosa] Estimated base tempo: {tempo:.1f} BPM, detected {len(beat_times)} beats")

    print("[Librosa] Isolating high-frequency transients (>2500 Hz guitar harmonics)...")
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, fmin=2500)
    harmonic_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
    harmonic_times = librosa.frames_to_time(harmonic_frames, sr=sr)
    print(f"[Librosa] Detected {len(harmonic_times)} harmonic/treble transients")

    return {
        "duration": duration,
        "tempo": tempo,
        "beat_times": beat_times,
        "harmonic_times": harmonic_times,
    }


def build_phrase_textures(
    lyrics: list[dict],
    base_font_size: int = 130,
    font_path: str | None = None,
    max_w: int = 1500,
    text_color: tuple[int, int, int, int] = (248, 250, 252, 255),
    padding: int = 30,
) -> list[dict]:
    """Pre-renders lyric texts to alpha-transparent RGBA image textures."""
    cache = []
    scratch = Image.new("RGBA", (1, 1))
    draw = ImageDraw.Draw(scratch)
    base_font = resolve_font(font_path, font_size=base_font_size)

    for item in lyrics:
        text = str(item.get("text", "")).strip().upper()
        if not text:
            continue

        item_font = base_font
        bbox = draw.textbbox((0, 0), text, font=item_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        # Auto-fit long words to max allowed width
        if text_w > max_w:
            scale_factor = max_w / max(1, text_w)
            fitted_size = max(24, int(base_font_size * scale_factor))
            item_font = resolve_font(font_path, font_size=fitted_size)
            bbox = draw.textbbox((0, 0), text, font=item_font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

        w = max(1, text_w + padding * 2)
        h = max(1, text_h + padding * 2)

        txt_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(txt_img)
        d.text((padding - bbox[0], padding - bbox[1]), text, fill=text_color, font=item_font)

        cache.append({
            "start": float(item["start"]),
            "end": float(item["end"]),
            "text": text,
            "image": txt_img,
            "w": w,
            "h": h,
        })

    return cache


def apply_glitch_fx(frame_arr: np.ndarray, harmonic_pop: float, beat_pop: float, strobe_safe: bool = True) -> np.ndarray:
    """Applies sensory-safe visual resonance without rapid full-frame strobing."""
    h, w, _ = frame_arr.shape

    if strobe_safe:
        # Subtle, smooth chromatic edge fringing on sharp transients (max 5px, soft)
        if harmonic_pop > 0.3:
            shift = int(5 * harmonic_pop)
            if 0 < shift < w:
                frame_arr[:, shift:, 0] = frame_arr[:, :-shift, 0]
                frame_arr[:, :-shift, 2] = frame_arr[:, shift:, 2]
        # NO frame inversion (255 - frame_arr), NO black scanline slits
        return frame_arr

    # Retro high-energy mode (only if strobe_safe is explicitly False)
    if harmonic_pop > 0.15:
        shift = int(14 * harmonic_pop)
        if 0 < shift < w:
            frame_arr[:, shift:, 0] = frame_arr[:, :-shift, 0]
            frame_arr[:, :-shift, 2] = frame_arr[:, shift:, 2]

    if harmonic_pop > 0.35:
        num_slits = min(30, int(20 * harmonic_pop))
        row_indices = np.random.randint(0, h, size=num_slits)
        frame_arr[row_indices, :, :] = 0

    if beat_pop > 0.88:
        frame_arr[:] = 255 - frame_arr

    return frame_arr


def render_kinetic_video(
    audio_file: str,
    lyrics_file: str,
    output_file: str,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    font_path: str | None = None,
    font_size: int = 130,
    bg_color: tuple[int, int, int] = (15, 23, 42),
    strobe_safe: bool = True,
):
    """Renders the full kinetic lyric video piping frames directly into FFmpeg."""
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    if not os.path.exists(lyrics_file):
        raise FileNotFoundError(f"Lyrics file not found: {lyrics_file}")

    audio_meta = analyze_audio(audio_file)
    with open(lyrics_file, "r", encoding="utf-8") as f:
        lyrics = json.load(f)

    phrase_textures = build_phrase_textures(
        lyrics,
        base_font_size=font_size,
        font_path=font_path,
        max_w=int(width * 0.82),
        text_color=(248, 250, 252, 255),
    )
    total_frames = int(audio_meta["duration"] * fps)
    print(f"[Renderer] Rendering {total_frames} frames ({audio_meta['duration']:.2f}s) at {fps} fps ({width}x{height})...")

    # Direct FFmpeg rawvideo pipe
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",               # Video stream from stdin
        "-i", audio_file,        # Audio source
        "-c:v", "libx264",
        "-preset", "ultrafast",  # Low CPU overhead
        "-crf", "18",            # Crisp quality
        "-pix_fmt", "yuv420p",   # Wide compatibility (iOS, Android, web, QuickTime)
        "-movflags", "+faststart", # Move moov atom to front for instant web/GDrive playback
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        output_file,
    ]

    os.makedirs(os.path.dirname(os.path.abspath(output_file)) or ".", exist_ok=True)
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    beat_times = audio_meta["beat_times"]
    harmonic_times = audio_meta["harmonic_times"]

    # Pre-build background canvas
    base_bg = Image.new("RGBA", (width, height), (*bg_color, 255))

    last_pct = -1
    for frame_idx in range(total_frames):
        t = frame_idx / fps

        # Physics pop multipliers
        if len(beat_times) > 0:
            closest_beat = min([abs(t - b) for b in beat_times])
            beat_pop = math.exp(-closest_beat * 10.0)
        else:
            beat_pop = 0.0

        if len(harmonic_times) > 0:
            closest_harmonic = min([abs(t - h) for h in harmonic_times])
            harmonic_pop = math.exp(-closest_harmonic * 14.0)
        else:
            harmonic_pop = 0.0

        # Create canvas for this frame
        canvas = base_bg.copy()

        # Find active lyric item (hold up to 0.3s after end for smoother reading)
        active = None
        for item in phrase_textures:
            if item["start"] <= t <= (item["end"] + 0.30):
                active = item
                break

        if active:
            # Beat pulse and treble expansion
            # Smooth spring scale: gentle 1.0 to 1.15 scale on beat (no harsh flashing or jarring zoom)
            scale = 1.0 + (0.14 * beat_pop) + (0.06 * harmonic_pop)
            new_w = max(1, int(active["w"] * scale))
            new_h = max(1, int(active["h"] * scale))

            # Resample smoothly or with nearest
            scaled_txt = active["image"].resize((new_w, new_h), resample=Image.BILINEAR if strobe_safe else Image.NEAREST)

            # Minimal organic drift when strobe_safe, avoiding dizzying high-frequency jitter
            jitter_factor = 4 if strobe_safe else 32
            jitter_x = int((np.random.rand() - 0.5) * jitter_factor * harmonic_pop)
            jitter_y = int((np.random.rand() - 0.5) * jitter_factor * harmonic_pop)

            pos_x = (width - new_w) // 2 + jitter_x
            pos_y = (height - new_h) // 2 + jitter_y

            canvas.paste(scaled_txt, (pos_x, pos_y), scaled_txt)

        # Convert to NumPy array for low-level glitch manipulation
        frame_rgb = np.array(canvas.convert("RGB"))
        frame_glitched = apply_glitch_fx(frame_rgb, harmonic_pop, beat_pop, strobe_safe=strobe_safe)

        # Pipe raw frame bytes
        pipe.stdin.write(frame_glitched.tobytes())

        # Progress reporting
        pct = int((frame_idx + 1) / total_frames * 100)
        if pct != last_pct and pct % 10 == 0:
            print(f"[Renderer] Progress: {pct}% ({frame_idx + 1}/{total_frames} frames)")
            last_pct = pct

    pipe.stdin.close()
    pipe.wait()
    print(f"[Renderer] Complete! Exported video to '{output_file}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render kinetic lyric video.")
    parser.add_argument("audio", help="Input audio path")
    parser.add_argument("lyrics", help="Lyrics JSON path")
    parser.add_argument("-o", "--output", default="output.mp4", help="Output MP4 path")
    parser.add_argument("-w", "--width", type=int, default=1920, help="Video width")
    parser.add_argument("-H", "--height", type=int, default=1080, help="Video height")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate")
    parser.add_argument("--font-size", type=int, default=130, help="Font size")
    parser.add_argument("--flash", action="store_true", help="Enable high-energy flash/inversion (default: strobe-safe disabled)")
    args = parser.parse_args()

    render_kinetic_video(
        audio_file=args.audio,
        lyrics_file=args.lyrics,
        output_file=args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        font_size=args.font_size,
        strobe_safe=not args.flash,
    )
