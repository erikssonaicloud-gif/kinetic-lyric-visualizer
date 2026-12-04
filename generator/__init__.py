"""Unified Sensory-Safe Generative & Kinetic Lyric Video Generator with Adobe Capture Color Harmony."""

from .color_harmony import (
    HARMONY_MODES,
    ColorScheme,
    CompiledVideoPalette,
    compile_video_palette,
    extract_palette_from_image,
    generate_harmony,
    parse_color,
)
from .lyrics import assign_lyric_styles, extract_lyrics_whisper, group_words_into_phrases

__all__ = [
    "HARMONY_MODES",
    "ColorScheme",
    "CompiledVideoPalette",
    "assign_lyric_styles",
    "compile_video_palette",
    "extract_lyrics_whisper",
    "extract_palette_from_image",
    "generate_harmony",
    "group_words_into_phrases",
    "parse_color",
]
