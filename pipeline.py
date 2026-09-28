#!/usr/bin/env python3
"""End-to-end kinetic lyric video generation pipeline.

Integrates:
1. faster-whisper (CPU INT8) for automated word-level timestamp alignment.
2. librosa for dynamic tempo, beat tracking, and harmonic transient detection.
3. Pillow + NumPy for kinetic typography scaling, jitter, and glitch effects.
4. Direct FFmpeg streaming for high-speed video export.
"""

import argparse
import os
import sys
from extract_words import extract_word_timestamps
from render_video import render_kinetic_video


RESOLUTIONS = {
    "landscape": (1920, 1080, 130),   # 16:9 Widescreen (width, height, default font size)
    "vertical": (1080, 1920, 110),    # 9:16 Shorts / Reels / TikTok
    "square": (1080, 1080, 110),      # 1:1 Square
}


import shutil
import subprocess

RCLONE_BIN = "/home/annika/.local/bin/rclone"
LOCAL_GDRIVE_INTAKE = os.path.expanduser("~/google_drive_intake")


def resolve_audio_file(audio_path: str) -> str:
    """Finds the audio file locally, in ~/google_drive_intake, or pulls from gdrive:."""
    if os.path.exists(audio_path):
        return audio_path

    # Check ~/google_drive_intake
    intake_path = os.path.join(LOCAL_GDRIVE_INTAKE, os.path.basename(audio_path))
    if os.path.exists(intake_path):
        print(f"[Pipeline] Found audio in google_drive_intake: {intake_path}")
        return intake_path

    # Try downloading from gdrive: root using rclone
    if os.path.exists(RCLONE_BIN):
        filename = os.path.basename(audio_path)
        print(f"[Pipeline] Searching for '{filename}' on Google Drive...")
        try:
            dest_dir = "downloads"
            os.makedirs(dest_dir, exist_ok=True)
            res = subprocess.run(
                [RCLONE_BIN, "copy", f"gdrive:{filename}", dest_dir],
                capture_output=True,
                text=True,
            )
            downloaded = os.path.join(dest_dir, filename)
            if res.returncode == 0 and os.path.exists(downloaded) and os.path.getsize(downloaded) > 0:
                print(f"[Pipeline] Successfully downloaded '{filename}' from Google Drive.")
                return downloaded
        except Exception as e:
            print(f"[Pipeline] Notice: Failed to pull from gdrive via rclone ({e})")

    return audio_path


def sync_to_gdrive(files: list[str], folder_name: str = "Kinetic_Lyric_Videos"):
    """Uploads output deliverables to Google Drive and local ~/google_drive_intake/ folder."""
    print(f"\n[G-Drive] Uploading outputs to Google Drive folder '{folder_name}'...")

    # 1. Local google_drive_intake copy
    local_target = os.path.join(LOCAL_GDRIVE_INTAKE, folder_name)
    try:
        os.makedirs(local_target, exist_ok=True)
        for f in files:
            if os.path.exists(f):
                shutil.copy2(f, local_target)
        print(f"[G-Drive] Synced to local intake: {local_target}")
    except Exception as e:
        print(f"[G-Drive] Warning: Could not copy to local intake folder ({e})")

    # 2. Remote gdrive: upload using rclone
    if os.path.exists(RCLONE_BIN):
        for f in files:
            if not os.path.exists(f):
                continue
            fname = os.path.basename(f)
            print(f"[G-Drive] Uploading {fname} to gdrive:{folder_name}/...")
            try:
                res = subprocess.run(
                    [RCLONE_BIN, "copy", f, f"gdrive:{folder_name}/"],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    print(f"[G-Drive] Uploaded '{fname}' successfully!")
                else:
                    print(f"[G-Drive] rclone warning: {res.stderr.strip()}")
            except Exception as e:
                print(f"[G-Drive] Upload error: {e}")
    else:
        print(f"[G-Drive] Warning: rclone not found at {RCLONE_BIN}, skipping remote upload.")


def run_pipeline(
    audio_path: str,
    output_path: str | None = None,
    lyrics_json: str | None = None,
    format_type: str = "landscape",
    model_size: str = "base",
    fps: int = 30,
    font_size: int | None = None,
    prompt: str | None = None,
    threads: int = 4,
    upload_gdrive: bool = True,
    gdrive_folder: str = "Kinetic_Lyric_Videos",
):
    audio_path = resolve_audio_file(audio_path)
    if not os.path.exists(audio_path):
        print(f"Error: Audio file '{audio_path}' not found.", file=sys.stderr)
        sys.exit(1)

    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    out_dir = os.path.dirname(output_path) if output_path else "output"
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if not output_path:
        output_path = os.path.join(out_dir, f"{base_name}_kinetic.mp4")

    # Step 1: Word-level timestamps
    if lyrics_json and os.path.exists(lyrics_json):
        print(f"[Pipeline] Using existing lyrics timestamps from '{lyrics_json}'")
    else:
        lyrics_json = os.path.join(out_dir, f"{base_name}_lyrics.json")
        print(f"[Pipeline] Step 1/2: Extracting word-level timestamps with Whisper ({model_size})...")
        extract_word_timestamps(
            audio_path=audio_path,
            output_json=lyrics_json,
            model_size=model_size,
            cpu_threads=threads,
            initial_prompt=prompt,
        )

    # Step 2: Kinetic Video Rendering
    width, height, default_font_size = RESOLUTIONS.get(format_type, RESOLUTIONS["landscape"])
    final_font_size = font_size if font_size else default_font_size

    print(f"[Pipeline] Step 2/2: Rendering kinetic video ({format_type} {width}x{height} at {fps} fps)...")
    render_kinetic_video(
        audio_file=audio_path,
        lyrics_file=lyrics_json,
        output_file=output_path,
        width=width,
        height=height,
        fps=fps,
        font_size=final_font_size,
    )

    print(f"\n=======================================================")
    print(f"SUCCESS: Video rendered to {output_path}")
    print(f"=======================================================\n")

    # Step 3: Google Drive Sync
    if upload_gdrive:
        sync_to_gdrive([output_path, lyrics_json], folder_name=gdrive_folder)

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end kinetic lyric video pipeline for post-punk & audio-reactive typography."
    )
    parser.add_argument("audio", help="Path to input audio file (.mp3, .wav, .m4a)")
    parser.add_argument("-o", "--output", default=None, help="Output MP4 file path")
    parser.add_argument("-l", "--lyrics", default=None, help="Existing lyrics.json file (skips Whisper if provided)")
    parser.add_argument("-f", "--format", choices=["landscape", "vertical", "square"], default="landscape", help="Video aspect ratio")
    parser.add_argument("-m", "--model", choices=["tiny", "base", "small", "medium"], default="base", help="Whisper model size")
    parser.add_argument("--fps", type=int, default=30, help="Video frame rate (default: 30)")
    parser.add_argument("--font-size", type=int, default=None, help="Override font size")
    parser.add_argument("-p", "--prompt", default=None, help="Lyrics text prompt or hints for Whisper alignment")
    parser.add_argument("-t", "--threads", type=int, default=4, help="CPU threads for Whisper")
    parser.add_argument("--gdrive-folder", default="Kinetic_Lyric_Videos", help="Google Drive destination folder name")
    parser.add_argument("--no-gdrive", action="store_true", help="Disable automatic upload to Google Drive")

    args = parser.parse_args()
    run_pipeline(
        audio_path=args.audio,
        output_path=args.output,
        lyrics_json=args.lyrics,
        format_type=args.format,
        model_size=args.model,
        fps=args.fps,
        font_size=args.font_size,
        prompt=args.prompt,
        threads=args.threads,
        upload_gdrive=not args.no_gdrive,
        gdrive_folder=args.gdrive_folder,
    )


if __name__ == "__main__":
    main()
