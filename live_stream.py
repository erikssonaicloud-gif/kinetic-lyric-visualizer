#!/usr/bin/env python3
"""Real-time live kinetic lyric visualizer streamer.

Streams raw video frames directly into ffplay (for native desktop visualizer)
or into an RTMP stream / virtual webcam (v4l2loopback) for OBS Studio and Discord.
"""

import argparse
import json
import math
import os
import subprocess
import time
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw
from render_video import apply_glitch_fx, build_phrase_textures, resolve_font


def run_live_visualizer(
    audio_path: str,
    lyrics_json: str,
    sink: str = "ffplay",
    rtmp_url: str | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
):
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio not found: {audio_path}")
    if not os.path.exists(lyrics_json):
        raise FileNotFoundError(f"Lyrics JSON not found: {lyrics_json}")

    with open(lyrics_json, "r", encoding="utf-8") as f:
        lyrics = json.load(f)

    # Load audio data for real-time energy lookup
    data, sr = sf.read(audio_path)
    if len(data.shape) > 1:
        mono = data.mean(axis=1)
    else:
        mono = data
    duration = len(mono) / sr

    font = resolve_font(font_size=int(height * 0.14))
    phrase_textures = build_phrase_textures(lyrics, font=font)

    # Launch audio player in background
    print(f"[Live] Starting real-time audio playback for '{audio_path}'...")
    audio_player = subprocess.Popen(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", audio_path])

    # Setup video sink
    if sink == "ffplay":
        cmd = [
            "ffplay",
            "-f", "rawvideo",
            "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}",
            "-framerate", str(fps),
            "-window_title", "Kinetic Lyric Live Visualizer",
            "-autoexit",
            "-i", "-",
        ]
    elif sink == "rtmp":
        if not rtmp_url:
            raise ValueError("RTMP URL must be provided when sink is 'rtmp'")
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-tune", "zerolatency",
            "-f", "flv",
            rtmp_url,
        ]
    else:
        raise ValueError(f"Unknown sink: {sink}")

    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    base_bg = Image.new("RGBA", (width, height), (14, 14, 18, 255))

    start_wall_clock = time.time()
    frame_interval = 1.0 / fps

    print(f"[Live] Visualizer live streaming at {fps} FPS ({width}x{height})!")
    print(f"[Live] Press Ctrl+C in terminal or close window to stop.")

    try:
        while True:
            t = time.time() - start_wall_clock
            if t >= duration:
                break

            # Fast rolling audio energy calculation for beat & harmonic pops
            sample_idx = int(t * sr)
            window_size = int(sr * 0.05)  # 50ms window
            start_s = max(0, sample_idx - window_size // 2)
            end_s = min(len(mono), sample_idx + window_size // 2)
            chunk = mono[start_s:end_s]

            if len(chunk) > 0:
                rms = np.sqrt(np.mean(chunk**2))
                # Normalized beat impulse
                beat_pop = min(1.0, float(rms * 4.5))
                # High frequency estimate via consecutive difference (high-pass filter)
                diff = np.diff(chunk)
                harmonic_pop = min(1.0, float(np.sqrt(np.mean(diff**2)) * 8.0))
            else:
                beat_pop = 0.0
                harmonic_pop = 0.0

            # Render frame
            canvas = base_bg.copy()
            active = None
            for item in phrase_textures:
                if item["start"] <= t <= item["end"]:
                    active = item
                    break

            if active:
                scale = 1.0 + (0.35 * beat_pop) + (0.15 * harmonic_pop)
                new_w = max(1, int(active["w"] * scale))
                new_h = max(1, int(active["h"] * scale))
                scaled_txt = active["image"].resize((new_w, new_h), resample=Image.NEAREST)

                jitter_x = int((np.random.rand() - 0.5) * 32 * harmonic_pop)
                jitter_y = int((np.random.rand() - 0.5) * 32 * harmonic_pop)
                pos_x = (width - new_w) // 2 + jitter_x
                pos_y = (height - new_h) // 2 + jitter_y
                canvas.paste(scaled_txt, (pos_x, pos_y), scaled_txt)

            frame_rgb = np.array(canvas.convert("RGB"))
            frame_glitched = apply_glitch_fx(frame_rgb, harmonic_pop, beat_pop)

            try:
                pipe.stdin.write(frame_glitched.tobytes())
            except (BrokenPipeError, OSError):
                break

            # Sleep to match real-time clock
            expected_next = start_wall_clock + (int(t * fps) + 1) * frame_interval
            delay = expected_next - time.time()
            if delay > 0:
                time.sleep(delay)

    except KeyboardInterrupt:
        print("\n[Live] Stopped by user.")
    finally:
        audio_player.terminate()
        pipe.terminate()
        print("[Live] Playback ended.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time live kinetic lyric visualizer.")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("lyrics", help="Path to lyrics.json")
    parser.add_argument("--sink", choices=["ffplay", "rtmp"], default="ffplay", help="Video output sink")
    parser.add_argument("--rtmp", default=None, help="RTMP streaming URL (if sink=rtmp)")
    parser.add_argument("--fps", type=int, default=30, help="Framerate")
    parser.add_argument("-w", "--width", type=int, default=1280, help="Width")
    parser.add_argument("-H", "--height", type=int, default=720, help="Height")
    args = parser.parse_args()

    run_live_visualizer(
        audio_path=args.audio,
        lyrics_json=args.lyrics,
        sink=args.sink,
        rtmp_url=args.rtmp,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
