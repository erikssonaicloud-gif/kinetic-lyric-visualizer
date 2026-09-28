"""Word-level timestamp extraction using faster-whisper on CPU with INT8 quantization."""

import argparse
import json
import os
import re
from faster_whisper import WhisperModel


def extract_word_timestamps(
    audio_path: str,
    output_json: str = "lyrics.json",
    model_size: str = "base",
    cpu_threads: int = 4,
    language: str | None = None,
    initial_prompt: str | None = None,
) -> list[dict]:
    """Transcribes audio and extracts word-level timestamps using faster-whisper.

    Args:
        audio_path: Path to the audio file (.mp3, .wav, etc.)
        output_json: Path to save the extracted word timestamps JSON
        model_size: Whisper model size ('tiny', 'base', 'small', 'medium')
        cpu_threads: Number of CPU threads to utilize for CTranslate2
        language: Optional language code (e.g. 'en')
        initial_prompt: Optional prompt (e.g., song title, lyrics hint) to steer vocabulary

    Returns:
        List of dicts with keys 'text', 'start', 'end', 'confidence'
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    print(f"[Whisper] Loading '{model_size}' Whisper model on CPU (int8 quantized, threads={cpu_threads})...")
    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
    )

    print(f"[Whisper] Transcribing and aligning tokens for '{audio_path}'...")
    transcribe_kwargs = {
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": dict(min_silence_duration_ms=400),
    }
    if language:
        transcribe_kwargs["language"] = language
    if initial_prompt:
        transcribe_kwargs["initial_prompt"] = initial_prompt

    segments, info = model.transcribe(audio_path, **transcribe_kwargs)
    print(f"[Whisper] Detected language: {info.language} with probability {info.language_probability:.2f}")

    lyrics_data = []
    for segment in segments:
        if not segment.words:
            continue
        for w in segment.words:
            # Keep letters, digits, apostrophes, hyphens
            clean_word = re.sub(r"[^\w\s\'-]", "", w.word).strip()
            if clean_word:
                lyrics_data.append({
                    "text": clean_word,
                    "start": round(w.start, 3),
                    "end": round(max(w.start + 0.05, w.end), 3),
                    "confidence": round(w.probability, 2),
                })

    # Save to disk
    os.makedirs(os.path.dirname(os.path.abspath(output_json)) or ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(lyrics_data, f, indent=2, ensure_ascii=False)

    print(f"[Whisper] Extracted {len(lyrics_data)} words into '{output_json}'.")
    return lyrics_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract word-level timestamps from audio.")
    parser.add_argument("audio", help="Path to input audio file")
    parser.add_argument("-o", "--output", default="lyrics.json", help="Path to output JSON")
    parser.add_argument("-m", "--model", default="base", choices=["tiny", "base", "small", "medium"], help="Whisper model size")
    parser.add_argument("-t", "--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("-l", "--lang", default=None, help="Language code (e.g. en)")
    parser.add_argument("-p", "--prompt", default=None, help="Initial prompt / lyric context")
    args = parser.parse_args()

    extract_word_timestamps(
        audio_path=args.audio,
        output_json=args.output,
        model_size=args.model,
        cpu_threads=args.threads,
        language=args.lang,
        initial_prompt=args.prompt,
    )
