#!/usr/bin/env python3
"""
Local Studio Server for the Adobe Capture Color Harmony, Whisper Auto-Lyrics & Generative Video Studio.

Serves `generator/studio/index.html` and exposes live Python backend endpoints:
  - POST /api/compile-palette   -> compiles ColorScheme + WCAG contrast report
  - POST /api/preview-grid      -> renders a true 6-world Python PIL/NumPy contact sheet PNG
  - POST /api/transcribe-lyrics -> runs `faster-whisper` auto-lyrics on uploaded audio (base64 or local track)
  - POST /api/render-video      -> renders an MP4 video using uploaded audio + edited lyrics + active Adobe Capture palette
  - GET  /output/<filename>     -> streams/downloads rendered videos & contact sheets

Usage:
    cd ~/kinetic_lyric_video
    .venv/bin/python -m generator.studio_server --port 8787
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import tempfile
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .color_harmony import ColorScheme, compile_video_palette, generate_harmony, parse_color
from .lyrics import extract_lyrics_whisper
from .render import render_preview_contact_sheet, render_video

STUDIO_DIR = Path(__file__).resolve().parent / "studio"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
UPLOAD_CACHE_DIR = OUTPUT_DIR / "_studio_uploads"


def _scheme_from_payload(payload: dict) -> ColorScheme:
    if payload.get("harmony") == "custom" or payload.get("swatches"):
        swatches = [parse_color(c["hex"] if isinstance(c, dict) else c) for c in payload["swatches"]]
        return ColorScheme(
            name=payload.get("name", "Studio Harmony"),
            harmony=payload.get("harmony", "custom"),
            wheel=payload.get("wheel", "ryb"),
            count=len(swatches),
            swatches=swatches,
            spread_deg=float(payload.get("spread_deg", 30.0)),
            canvas_mode=payload.get("canvas_mode", "lifted"),
        )
    return generate_harmony(
        base_color=payload.get("base_color", "#0D9488"),
        harmony=payload.get("harmony", "split_complementary"),
        count=int(payload.get("count", 4)),
        wheel=payload.get("wheel", "ryb"),
        spread_deg=float(payload.get("spread_deg", 30.0)),
        canvas_mode=payload.get("canvas_mode", "lifted"),
    )


def _safe_filename(name: str, fallback: str = "track.mp3") -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name or fallback).name)
    return clean or fallback


def _resolve_audio_upload(payload: dict) -> Path:
    """Save base64 uploaded audio (or reuse cached audio_id) inside UPLOAD_CACHE_DIR."""
    UPLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if payload.get("audio_b64"):
        raw_b64 = payload["audio_b64"]
        if "," in raw_b64 and raw_b64.startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1]
        fname = _safe_filename(payload.get("filename", "upload.mp3"))
        audio_id = f"{int(time.time())}_{fname}"
        dest = UPLOAD_CACHE_DIR / audio_id
        dest.write_bytes(base64.b64decode(raw_b64))
        return dest
    if payload.get("audio_id"):
        cand = (UPLOAD_CACHE_DIR / Path(payload["audio_id"]).name).resolve()
        if cand.parent == UPLOAD_CACHE_DIR.resolve() and cand.exists():
            return cand
    raise ValueError("Missing audio upload (audio_b64 or cached audio_id).")


class StudioHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STUDIO_DIR), **kwargs)

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/healthz":
            self._send_json({"status": "ok", "engine": "kinetic-lyric-studio"})
            return
        if self.path.startswith("/output/"):
            rel = Path(self.path[len("/output/"):].split("?", 1)[0]).name
            target = (OUTPUT_DIR / rel).resolve()
            if target.parent == OUTPUT_DIR.resolve() and target.is_file():
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404, "Output artifact not found")
            return
        return super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=400)
            return

        if self.path == "/api/transcribe-lyrics":
            try:
                audio_path = _resolve_audio_upload(payload)
                model_size = str(payload.get("model_size", "base"))
                if model_size not in ("tiny", "base", "small", "medium"):
                    model_size = "base"
                granularity = str(payload.get("granularity", "phrase"))
                if granularity not in ("word", "phrase"):
                    granularity = "phrase"
                vad_filter = bool(payload.get("vad_filter", False))
                prompt = payload.get("initial_prompt") or None
                lang = payload.get("language") or None

                lyrics_out = OUTPUT_DIR / f"{audio_path.stem}_lyrics.json"
                res = extract_lyrics_whisper(
                    audio_path=audio_path,
                    output_json=lyrics_out,
                    model_size=model_size,
                    granularity=granularity,
                    language=lang,
                    initial_prompt=prompt,
                    vad_filter=vad_filter,
                )
                res["audio_id"] = audio_path.name
                res["saved_path"] = str(lyrics_out)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if self.path == "/api/render-video":
            try:
                audio_path = _resolve_audio_upload(payload)
                scheme = _scheme_from_payload(payload.get("palette", payload))
                compiled = compile_video_palette(scheme)
                lyrics_data = payload.get("lyrics")
                fmt = str(payload.get("format", "landscape"))
                fps = int(payload.get("fps", 24))
                limit = payload.get("limit")
                limit_val = float(limit) if limit not in (None, "", 0, "0") else None
                start_val = float(payload.get("start", 0.0) or 0.0)
                fast_preview = bool(payload.get("fast_preview", limit_val is not None))

                out_name = _safe_filename(f"studio_{audio_path.stem}_{int(time.time())}.mp4", "studio_render.mp4")
                out_path = OUTPUT_DIR / out_name
                render_video(
                    audio_path=audio_path,
                    output_path=out_path,
                    palette=compiled,
                    lyrics_data=lyrics_data if isinstance(lyrics_data, list) else None,
                    auto_whisper=bool(payload.get("auto_whisper", True)),
                    whisper_model=str(payload.get("whisper_model", "base")),
                    lyric_granularity=str(payload.get("granularity", "phrase")),
                    whisper_vad=bool(payload.get("vad_filter", False)),
                    whisper_prompt=payload.get("initial_prompt") or None,
                    format_name=fmt,
                    fps=fps,
                    start_time=start_val,
                    time_limit=limit_val,
                    fast_preview=fast_preview,
                )
                self._send_json({
                    "filename": out_name,
                    "url": f"/output/{out_name}",
                    "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
                    "min_lyric_wcag": compiled.min_lyric_wcag,
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        try:
            scheme = _scheme_from_payload(payload)
            compiled = compile_video_palette(scheme)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        if self.path == "/api/compile-palette":
            self._send_json({
                "scheme": scheme.to_dict(),
                "min_lyric_wcag": compiled.min_lyric_wcag,
                "lyric_styles": compiled.lyric_styles,
            })
            return

        if self.path == "/api/preview-grid":
            lyric = str(payload.get("sample_lyric", "DYNAMIC RESONANCE"))[:48]
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                render_preview_contact_sheet(compiled, tmp_path, sample_lyric=lyric)
                b64 = base64.b64encode(tmp_path.read_bytes()).decode("ascii")
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()
            self._send_json({
                "min_lyric_wcag": compiled.min_lyric_wcag,
                "image_data_url": f"data:image/png;base64,{b64}",
            })
            return

        self._send_json({"error": "Not found"}, status=404)


def main():
    default_port = int(os.environ.get("PORT", "8787"))
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    ap = argparse.ArgumentParser(description="Run the Generative Lyric Video Color Harmony + Whisper Studio")
    ap.add_argument("--host", default=default_host)
    ap.add_argument("--port", type=int, default=default_port)
    args = ap.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Adobe Capture + Whisper Video Studio running at http://{args.host}:{args.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down studio server.")


if __name__ == "__main__":
    main()
