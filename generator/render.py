#!/usr/bin/env python3
"""
Unified Sensory-Safe Generative & Kinetic Lyric Video Renderer with Adobe Capture Color Harmony.

Examples:
  # 1. Instant 6-world contact-sheet preview using a 4-color RYB Split-Complementary scheme
  python3 -m generator.render --preview-grid output/harmony_preview.png \
      --harmony split_complementary --count 4 --wheel ryb --base "#0D9488" --spread 32

  # 2. Extract a 4-color Luminous palette from album cover art & render a 15s MP4 preview
  python3 -m generator.render --audio deconstructing_darkness.mp3 \
      --lyrics deconstructing_darkness_lyrics_clean.json \
      --from-image cover_art.png --mood luminous --count 4 \
      --limit 15 -o output/demo_luminous.mp4

  # 3. Render full track directly from an Adobe Capture Studio exported palette.json
  python3 -m generator.render --audio song.mp3 --lyrics lyrics.json \
      --palette-json palette.json -o output/full_video.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .audio_features import build_musical_phase_array, extract_musical_features, frame_features
from .color_harmony import (
    CANVAS_MODES,
    HARMONY_MODES,
    MOOD_MODES,
    PRESETS,
    WHEEL_MODELS,
    ColorScheme,
    CompiledVideoPalette,
    compile_video_palette,
    extract_palette_from_image,
    generate_harmony,
    get_preset,
    rgb_to_hex,
)
from .engines import (
    ENGINE_MODES,
    GenerativeSceneBank,
    get_font,
    precompute_lyric_stamps,
    smoothstep,
)
from .lyrics import extract_lyrics_whisper

FORMATS = {
    "landscape": (1280, 720, "1920:1080"),
    "vertical": (720, 1280, "1080:1920"),
    "square": (720, 720, "1080:1080"),
}

DEFAULT_CHAPTER_CYCLE = [
    "cca_spirals",
    "truchet",
    "rd_turing",
    "crystal_ca",
    "guitar_cymatics",
    "guilloche",
    "bridge_seed",
]


def resolve_scheme_from_args(args: argparse.Namespace) -> ColorScheme:
    if getattr(args, "palette_json", None):
        return ColorScheme.from_json(args.palette_json)
    if getattr(args, "from_image", None):
        return extract_palette_from_image(
            args.from_image,
            count=args.count,
            mood=args.mood,
            canvas_mode=args.canvas_mode,
        )
    if getattr(args, "preset", None):
        scheme = get_preset(args.preset)
        if args.canvas_mode:
            scheme.canvas_mode = args.canvas_mode
        return scheme
    if getattr(args, "colors", None):
        raw = [c.strip() for c in args.colors.split(",") if c.strip()]
        return generate_harmony(
            harmony="custom",
            count=len(raw),
            wheel=args.wheel,
            canvas_mode=args.canvas_mode,
            custom_colors=raw,
        )
    return generate_harmony(
        base_color=args.base,
        harmony=args.harmony,
        count=args.count,
        wheel=args.wheel,
        spread_deg=args.spread,
        canvas_mode=args.canvas_mode,
    )


def render_preview_contact_sheet(
    palette: CompiledVideoPalette,
    output_path: str | Path,
    sample_lyric: str = "DYNAMIC RESONANCE",
) -> Path:
    """Render a 6-panel contact sheet showing all generative worlds + lyric placard + swatch strip."""
    tw, th = 640, 360
    bank = GenerativeSceneBank(palette, width=tw, height=th, fast_preview=True)
    mf = {
        "harm": 0.72,
        "perc": 0.45,
        "pitch": 0.62,
        "pvel": 0.55,
        "bright": 0.68,
        "hue": 0.35,
        "strings": [0.55, 0.72, 0.64, 0.85, 0.78, 0.52],
    }

    panels = [
        ("1 · CHLADNI GUITAR CYMATICS + 6 STRINGS", "guitar_cymatics"),
        ("2 · CYCLIC CELLULAR AUTOMATON SPIRALS", "cca_spirals"),
        ("3 · GRAY-SCOTT TURING REACTION-DIFFUSION", "rd_turing"),
        ("4 · KALEIDOSCOPIC CRYSTAL AUTOMATON", "crystal_ca"),
        ("5 · MUSICAL TRUCHET RIBBON MEANDERS", "truchet"),
        ("6 · PITCH-BENDING GUILLOCHÉ HARMONICS", "guilloche"),
    ]

    header_h = 96
    cols, rows = 3, 2
    sheet = Image.new("RGBA", (tw * cols, header_h + th * rows), (*palette.canvas_bg, 255))
    d = ImageDraw.Draw(sheet)

    # Header bar with scheme metadata & Adobe Capture swatch strip
    hdr_bg = (15, 23, 42, 255)
    d.rectangle([0, 0, tw * cols, header_h], fill=hdr_bg)
    f_title = get_font("spartan", 28)
    f_meta = get_font("mono", 16)
    sc = palette.scheme
    d.text((24, 16), f"GEN-LYRIC STUDIO  //  {sc.name.upper()}", font=f_title, fill=(248, 250, 252, 255))
    d.text(
        (24, 54),
        f"HARMONY: {sc.harmony}  |  SWATCHES: {sc.count}  |  WHEEL: {sc.wheel.upper()}  |  CANVAS: {sc.canvas_mode}  |  MIN WCAG: {palette.min_lyric_wcag}:1  |  NO-STROBE",
        font=f_meta,
        fill=(148, 163, 184, 255),
    )

    # Swatch pills on right of header
    sw_w = 108
    sw_x0 = tw * cols - 24 - len(sc.swatches) * (sw_w + 10)
    for idx, rgb in enumerate(sc.swatches):
        sx = sw_x0 + idx * (sw_w + 10)
        hx = rgb_to_hex(rgb)
        d.rounded_rectangle([sx, 16, sx + sw_w, 76], radius=8, fill=(*rgb, 255), outline=(248, 250, 252, 200), width=2)
        d.rounded_rectangle([sx + 8, 52, sx + sw_w - 8, 72], radius=4, fill=(15, 23, 42, 200))
        d.text((sx + 16, 54), hx, font=get_font("mono", 13), fill=(248, 250, 252, 255))

    sample_stamps = precompute_lyric_stamps(
        [{"text": sample_lyric, "start": 0.0, "end": 4.0}],
        palette=palette,
        width=tw,
        height=th,
    )

    for idx, (label, mode) in enumerate(panels):
        r, c = divmod(idx, cols)
        px, py = c * tw, header_h + r * th
        frame = bank.render_mode(mode, music_phi=4.2 + idx * 1.1, mf=mf, u=0.55)
        tile_im = Image.fromarray(frame).convert("RGBA")
        # Overlay sample kinetic lyric stamp on panel 0 and panel 5 to verify WCAG legibility
        if idx in (0, 5) and sample_stamps:
            st = sample_stamps[0]
            tile_im.alpha_composite(st["patch"], (min(tw - st["bw"] - 16, 28), max(16, th - st["bh"] - 44)))
        # Clean label pill
        td = ImageDraw.Draw(tile_im)
        td.rounded_rectangle([14, 12, 14 + len(label) * 9 + 20, 38], radius=6, fill=(15, 23, 42, 205))
        td.text((24, 17), label, font=get_font("mono", 13), fill=(248, 250, 252, 255))
        sheet.paste(tile_im, (px, py))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out, quality=92)
    return out


def build_auto_chapters(duration: float, scene_sec: float = 14.0, modes: list[str] | None = None) -> list[tuple[float, float, str]]:
    seq = modes or DEFAULT_CHAPTER_CYCLE
    chapters: list[tuple[float, float, str]] = []
    t = 0.0
    idx = 0
    while t < duration:
        nxt = min(duration, t + scene_sec)
        chapters.append((t, nxt, seq[idx % len(seq)]))
        t = nxt
        idx += 1
    return chapters


def render_video(
    audio_path: str | Path,
    output_path: str | Path,
    palette: CompiledVideoPalette,
    lyrics_path: str | Path | None = None,
    lyrics_data: list[dict[str, Any]] | None = None,
    auto_whisper: bool = True,
    whisper_model: str = "base",
    lyric_granularity: str = "phrase",
    whisper_vad: bool = False,
    whisper_prompt: str | None = None,
    whisper_lang: str | None = None,
    save_lyrics_path: str | Path | None = None,
    format_name: str = "landscape",
    fps: int = 24,
    start_time: float = 0.0,
    time_limit: float | None = None,
    scene_sec: float = 14.0,
    modes: list[str] | None = None,
    title: str | None = None,
    artist: str | None = None,
    fast_preview: bool = False,
) -> Path:
    t0 = time.time()
    w, h, out_scale = FORMATS.get(format_name, FORMATS["landscape"])
    print(f"[Studio] Extracting multi-dimensional musical expression features ({fps} fps)...")
    feats = extract_musical_features(audio_path, fps=fps)
    phi_arr = build_musical_phase_array(feats)
    beat_times = feats["beats"]
    total_duration = feats["duration"]

    end_time = min(total_duration, start_time + time_limit) if time_limit else total_duration
    start_frame = max(0, int(start_time * fps))
    end_frame = min(feats["total_frames"], int(end_time * fps))
    n_render = max(1, end_frame - start_frame)

    print(f"[Studio] Compiling generative banks for scheme '{palette.scheme.name}' (min WCAG {palette.min_lyric_wcag}:1)...")
    bank = GenerativeSceneBank(palette, width=w, height=h, fast_preview=fast_preview)

    raw_lyrics: list[dict[str, Any]] = []
    if lyrics_data is not None:
        raw_lyrics = list(lyrics_data)
    elif lyrics_path and Path(lyrics_path).exists():
        raw_lyrics = json.loads(Path(lyrics_path).read_text(encoding="utf-8"))
    elif auto_whisper:
        cache_out = Path(save_lyrics_path) if save_lyrics_path else Path(output_path).with_name(
            f"{Path(audio_path).stem}_whisper_{whisper_model}_{lyric_granularity}.json"
        )
        if cache_out.exists() and not save_lyrics_path:
            print(f"[Whisper] Using cached auto-lyrics from {cache_out}")
            raw_lyrics = json.loads(cache_out.read_text(encoding="utf-8"))
        else:
            res = extract_lyrics_whisper(
                audio_path=audio_path,
                output_json=cache_out,
                model_size=whisper_model,
                granularity=lyric_granularity,
                language=whisper_lang,
                initial_prompt=whisper_prompt,
                vad_filter=whisper_vad,
            )
            raw_lyrics = res["lyrics"]

    lyric_items: list[dict[str, Any]] = []
    if raw_lyrics:
        lyric_items = precompute_lyric_stamps(raw_lyrics, palette=palette, width=w, height=h)
        print(f"[Studio] Placed {len(lyric_items)} collision-free kinetic lyric stamps.")

    chapters = build_auto_chapters(total_duration, scene_sec=scene_sec, modes=modes)
    fade_w = 1.5

    def eval_backdrop(t: float, m_phi: float, mf: dict[str, Any]) -> np.ndarray:
        for idx, (s, e, mode) in enumerate(chapters):
            if s <= t < e or idx == len(chapters) - 1:
                u = (t - s) / max(0.01, e - s)
                cur = bank.render_mode(mode, m_phi, mf, u=u)
                if (e - t) < fade_w and idx + 1 < len(chapters):
                    _, _, nmode = chapters[idx + 1]
                    alpha = smoothstep(1.0 - (e - t) / fade_w)
                    nxt = bank.render_mode(nmode, m_phi, mf, u=0.0)
                    cur = np.clip(cur.astype(np.float32) * (1.0 - alpha) + nxt.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                if t - start_time < 1.0:
                    cur = (cur.astype(np.float32) * smoothstep((t - start_time) / 1.0)).astype(np.uint8)
                return cur
        return np.full((h, w, 3), palette.canvas_bg, dtype=np.uint8)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-ss", str(start_time), "-t", str(end_time - start_time), "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", f"scale={out_scale}:flags=lanczos",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "224k",
        "-movflags", "+faststart",
        "-shortest",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    beat_idx = 0
    n_beats = len(beat_times)

    try:
        for rel_i, i in enumerate(range(start_frame, end_frame)):
            t = i / fps
            mf = frame_features(feats, i)
            m_phi = float(phi_arr[min(i, len(phi_arr) - 1)])

            while beat_idx + 1 < n_beats and abs(beat_times[beat_idx + 1] - t) <= abs(beat_times[beat_idx] - t):
                beat_idx += 1
            dist_beat = abs(t - beat_times[beat_idx]) if n_beats else 1.0
            beat_pop = math.exp(-dist_beat * 8.5)

            bg_arr = eval_backdrop(t, m_phi, mf)
            canvas = Image.fromarray(bg_arr).convert("RGBA")

            for item in lyric_items:
                if item["start"] <= t <= (item["start"] + item["life"]):
                    age = t - item["start"]
                    entry_ease = smoothstep(min(1.0, age / 0.22))
                    scale = (0.93 + 0.07 * entry_ease) + 0.045 * beat_pop + 0.025 * mf["harm"]
                    sw = max(1, int(item["bw"] * scale))
                    sh = max(1, int(item["bh"] * scale))
                    patch = item["patch"].resize((sw, sh), Image.Resampling.BILINEAR) if abs(scale - 1.0) > 0.012 else item["patch"]

                    alpha_mult = entry_ease
                    rem = (item["start"] + item["life"]) - t
                    if rem < 0.65:
                        alpha_mult *= smoothstep(rem / 0.65)
                    if alpha_mult < 0.99:
                        r, g, b, a = patch.split()
                        a = a.point(lambda p: int(p * alpha_mult))
                        patch = Image.merge("RGBA", (r, g, b, a))

                    px = max(0, item["x"] - (sw - item["bw"]) // 2)
                    py = max(0, item["y"] - (sh - item["bh"]) // 2 - int(4.0 * beat_pop))
                    canvas.alpha_composite(patch, (px, py))

            proc.stdin.write(np.array(canvas.convert("RGB")).tobytes())
            if rel_i % max(1, fps * 4) == 0 or rel_i == n_render - 1:
                print(f"  Frame {rel_i + 1:4d}/{n_render} ({100.0 * (rel_i + 1) / n_render:5.1f}%)", flush=True)
    finally:
        proc.stdin.close()

    stderr = proc.stderr.read().decode(errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg failed ({ret}): {stderr[-1200:]}")
    print(f"[Studio] Exported {out} ({out.stat().st_size / (1024 * 1024):.2f} MB) in {time.time() - t0:.1f}s.")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sensory-Safe Generative Lyric Video Generator (Adobe Capture Harmony Mode)")
    p.add_argument("--audio", help="Input audio file (.mp3, .wav, .m4a)")
    p.add_argument("--lyrics", help="Word/phrase timestamp JSON file")
    p.add_argument("-o", "--output", default="output/generative_lyric_video.mp4", help="Output MP4 path")
    p.add_argument("--preview-grid", default=None, help="Render a fast 6-world contact-sheet PNG instead of full MP4")
    p.add_argument("--format", choices=list(FORMATS.keys()), default="landscape")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--limit", type=float, default=None, help="Optional render duration limit in seconds")
    p.add_argument("--scene-sec", type=float, default=14.0, help="Seconds per generative visual world")
    p.add_argument("--modes", default=None, help=f"Comma-separated visual worlds from {list(ENGINE_MODES)}")
    p.add_argument("--fast-preview", action="store_true", help="Shorter CA warmup for rapid preview iterations")

    # Whisper Auto-Lyrics Flags
    w = p.add_argument_group("Whisper Auto-Lyrics Alignment")
    w.add_argument("--whisper-model", choices=["tiny", "base", "small", "medium"], default="base", help="Whisper model size (default: base)")
    w.add_argument("--lyric-granularity", choices=["phrase", "word"], default="phrase", help="Phrase (2-4 words) or word-by-word stamps")
    w.add_argument("--whisper-vad", action="store_true", help="Enable Silero VAD filter (off by default so singing over loud guitars isn't clipped)")
    w.add_argument("--whisper-prompt", default=None, help="Optional song title or written lyrics hint to guide Whisper vocabulary")
    w.add_argument("--whisper-lang", default=None, help="Optional language code (e.g. en)")
    w.add_argument("--save-lyrics", default=None, help="Save Whisper-extracted lyrics JSON to this path")
    w.add_argument("--no-lyrics", action="store_true", help="Skip Whisper auto-lyrics when no --lyrics file is provided")

    # Adobe Capture Multi-Color Scheme Flags
    g = p.add_argument_group("Adobe Capture Multi-Color Harmony Selection")
    g.add_argument("--harmony", choices=HARMONY_MODES, default="split_complementary")
    g.add_argument("--count", type=int, choices=[2, 3, 4, 5], default=4, help="Number of colors in the scheme (2, 3, 4, or 5)")
    g.add_argument("--wheel", choices=WHEEL_MODELS, default="ryb", help="Color wheel model: ryb (artist) or rgb (digital)")
    g.add_argument("--base", default="#0D9488", help="Base color in HEX, rgb(), hsb(), hsl(), cmyk(), or lab()")
    g.add_argument("--spread", type=float, default=30.0, help="Harmony angle spread in degrees (10..60)")
    g.add_argument("--colors", default=None, help="Comma-separated custom 2-5 colors in any schema")
    g.add_argument("--preset", choices=list(PRESETS.keys()), default=None, help="Load a curated preset scheme")
    g.add_argument("--from-image", default=None, help="Extract palette from cover art or photo (Adobe Capture style)")
    g.add_argument("--mood", choices=MOOD_MODES, default="luminous", help="Extraction mood when using --from-image")
    g.add_argument("--palette-json", default=None, help="Load exported palette.json from the Studio Web UI")
    g.add_argument("--canvas-mode", choices=CANVAS_MODES, default="lifted", help="Canvas grounding: lifted, slate, or chalk")
    g.add_argument("--export-palette", default=None, help="Save resolved palette JSON to path")
    return p


def main(argv: list[str] | None = None):
    args = build_arg_parser().parse_args(argv)
    scheme = resolve_scheme_from_args(args)
    palette = compile_video_palette(scheme)

    if args.export_palette:
        scheme.save_json(args.export_palette)
        print(f"[Palette] Exported scheme JSON -> {args.export_palette}")

    if args.preview_grid:
        out = render_preview_contact_sheet(palette, args.preview_grid)
        print(f"[Preview] Saved 6-world contact sheet -> {out}")
        return

    if not args.audio:
        raise SystemExit("Provide --audio <file> to render video, or --preview-grid <out.png> for a 6-world palette preview.")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else None
    render_video(
        audio_path=args.audio,
        output_path=args.output,
        palette=palette,
        lyrics_path=args.lyrics,
        auto_whisper=not args.no_lyrics,
        whisper_model=args.whisper_model,
        lyric_granularity=args.lyric_granularity,
        whisper_vad=args.whisper_vad,
        whisper_prompt=args.whisper_prompt,
        whisper_lang=args.whisper_lang,
        save_lyrics_path=args.save_lyrics,
        format_name=args.format,
        fps=args.fps,
        start_time=args.start,
        time_limit=args.limit,
        scene_sec=args.scene_sec,
        modes=modes,
        fast_preview=args.fast_preview,
    )


if __name__ == "__main__":
    main()
