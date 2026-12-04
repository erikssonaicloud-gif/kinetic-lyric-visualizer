"""
Whisper Auto-Lyrics Engine (`faster-whisper` CPU INT8) for Kinetic Lyric Videos.

Features:
  - Lazy-loaded, thread-safe cached `WhisperModel` (avoids reloading weights on repeated Studio calls)
  - Supports both `word` (individual kinetic word stamps) and `phrase` (2-4 word musical phrases)
  - Music-aware default (`vad_filter=False` so singing over loud guitars/synths isn't clipped)
  - Optional `initial_prompt` (song title or pasted lyrics hint) to dramatically improve accuracy
  - Deterministic varied lyric placard style assignment matching `CompiledVideoPalette`
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

STYLE_CYCLE = (
    "cream_spartan",
    "primary_serif",
    "accent_cond",
    "third_mono",
    "fourth_spartan",
    "serif_italic",
)

_MODEL_CACHE: dict[tuple[str, int], Any] = {}
_MODEL_LOCK = threading.Lock()


def _get_whisper_model(model_size: str = "base", cpu_threads: int = 4):
    key = (model_size, cpu_threads)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            from faster_whisper import WhisperModel

            print(f"[Whisper] Loading '{model_size}' model (CPU int8, threads={cpu_threads})...", flush=True)
            _MODEL_CACHE[key] = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
            )
        return _MODEL_CACHE[key]


def group_words_into_phrases(
    words: list[dict[str, Any]],
    max_words: int = 4,
    max_chars: int = 26,
    max_gap_sec: float = 0.65,
) -> list[dict[str, Any]]:
    """Group word-level Whisper tokens into natural, readable 2-4 word kinetic lyric phrases."""
    if not words:
        return []

    phrases: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def flush():
        if not buf:
            return
        text = " ".join(w["text"] for w in buf).strip()
        confs = [float(w.get("confidence", 1.0)) for w in buf]
        phrases.append({
            "text": text,
            "start": round(float(buf[0]["start"]), 3),
            "end": round(max(float(buf[0]["start"]) + 0.12, float(buf[-1]["end"])), 3),
            "confidence": round(sum(confs) / len(confs), 2),
        })
        buf.clear()

    for w in words:
        if not buf:
            buf.append(w)
            continue
        gap = float(w["start"]) - float(buf[-1]["end"])
        proj_len = sum(len(x["text"]) for x in buf) + len(buf) + len(w["text"])
        if gap > max_gap_sec or len(buf) >= max_words or proj_len > max_chars:
            flush()
        buf.append(w)
    flush()
    return phrases


def assign_lyric_styles(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign balanced kinetic typography styles to each lyric stamp if not already specified."""
    out: list[dict[str, Any]] = []
    for idx, entry in enumerate(items):
        row = dict(entry)
        if not row.get("style"):
            row["style"] = STYLE_CYCLE[idx % len(STYLE_CYCLE)]
        out.append(row)
    return out


def extract_lyrics_whisper(
    audio_path: str | Path,
    output_json: str | Path | None = None,
    model_size: str = "base",
    granularity: str = "phrase",
    cpu_threads: int = 4,
    language: str | None = None,
    initial_prompt: str | None = None,
    vad_filter: bool = False,
    max_words_per_phrase: int = 4,
    max_gap_sec: float = 0.65,
    uppercase: bool = False,
) -> dict[str, Any]:
    """
    Transcribe audio with `faster-whisper` and return aligned kinetic lyric stamps.

    Returns:
        {
          "language": "en",
          "language_probability": 0.99,
          "model_size": "base",
          "granularity": "phrase",
          "word_count": 142,
          "count": 48,
          "lyrics": [{"text": "...", "start": 1.24, "end": 2.18, "confidence": 0.94, "style": "..."}, ...]
        }
    """
    audio_p = Path(audio_path)
    if not audio_p.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_p}")
    if granularity not in ("word", "phrase"):
        raise ValueError("granularity must be 'word' or 'phrase'")

    model = _get_whisper_model(model_size=model_size, cpu_threads=cpu_threads)

    transcribe_kwargs: dict[str, Any] = {
        "word_timestamps": True,
        "vad_filter": bool(vad_filter),
    }
    if vad_filter:
        transcribe_kwargs["vad_parameters"] = {"min_silence_duration_ms": 400}
    if language:
        transcribe_kwargs["language"] = language.strip()
    if initial_prompt and initial_prompt.strip():
        transcribe_kwargs["initial_prompt"] = initial_prompt.strip()

    print(f"[Whisper] Transcribing '{audio_p.name}' (model={model_size}, granularity={granularity}, vad={vad_filter})...", flush=True)
    segments, info = model.transcribe(str(audio_p), **transcribe_kwargs)

    raw_words: list[dict[str, Any]] = []
    for segment in segments:
        if not segment.words:
            continue
        for w in segment.words:
            clean = re.sub(r"[^\w\s'\-]", "", w.word).strip()
            if not clean:
                continue
            if uppercase:
                clean = clean.upper()
            start = float(w.start)
            end = max(start + 0.05, float(w.end))
            raw_words.append({
                "text": clean,
                "start": round(start, 3),
                "end": round(end, 3),
                "confidence": round(float(w.probability), 2),
            })

    if granularity == "phrase":
        stamps = group_words_into_phrases(
            raw_words,
            max_words=max_words_per_phrase,
            max_gap_sec=max_gap_sec,
        )
    else:
        stamps = raw_words

    stamps = assign_lyric_styles(stamps)

    if output_json:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(stamps, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Whisper] Saved {len(stamps)} lyric stamps ({len(raw_words)} words) -> {out_p}", flush=True)

    return {
        "language": getattr(info, "language", language or "unknown"),
        "language_probability": round(float(getattr(info, "language_probability", 0.0)), 3),
        "model_size": model_size,
        "granularity": granularity,
        "word_count": len(raw_words),
        "count": len(stamps),
        "lyrics": stamps,
    }
