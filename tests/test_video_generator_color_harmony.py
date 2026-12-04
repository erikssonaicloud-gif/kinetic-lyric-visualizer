"""
Verification tests for the Unified Generative Video Generator & Adobe Capture Color Harmony Engine.
"""
from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generator.color_harmony import (
    CANVAS_MODES,
    HARMONY_MODES,
    MOOD_MODES,
    PRESETS,
    ColorScheme,
    cmyk_to_rgb,
    compile_video_palette,
    extract_palette_from_image,
    generate_harmony,
    get_preset,
    hsb_to_rgb,
    hsl_to_rgb,
    lab_to_rgb,
    parse_color,
    rgb_hue_to_ryb_hue,
    rgb_to_cmyk,
    rgb_to_hex,
    rgb_to_hsb,
    rgb_to_hsl,
    rgb_to_lab,
    ryb_hue_to_rgb_hue,
)
from generator.lyrics import assign_lyric_styles, extract_lyrics_whisper, group_words_into_phrases
from generator.render import render_preview_contact_sheet


def test_color_space_roundtrips():
    samples = [(13, 148, 136), (217, 119, 6), (138, 48, 212), (248, 250, 252), (15, 23, 42), (232, 74, 106)]
    for rgb in samples:
        assert parse_color(rgb_to_hex(rgb)) == rgb
        assert hsb_to_rgb(*rgb_to_hsb(rgb)) == rgb
        assert hsl_to_rgb(*rgb_to_hsl(rgb)) == rgb
        c_rgb = cmyk_to_rgb(*rgb_to_cmyk(rgb))
        assert all(abs(a - b) <= 1 for a, b in zip(rgb, c_rgb)), (rgb, c_rgb)
        l_rgb = lab_to_rgb(*rgb_to_lab(rgb))
        assert all(abs(a - b) <= 2 for a, b in zip(rgb, l_rgb)), (rgb, l_rgb)

    # Multi-schema parser check
    assert parse_color("rgb(13, 148, 136)") == (13, 148, 136)
    assert parse_color("#0d9488") == (13, 148, 136)
    assert all(abs(a - b) <= 2 for a, b in zip(parse_color("hsb(175, 91, 58)"), (13, 148, 136)))
    assert all(abs(a - b) <= 2 for a, b in zip(parse_color("cmyk(91, 0, 8, 42)"), (13, 148, 136)))

    # RYB <-> RGB wheel bijection check
    for deg in range(0, 360, 15):
        back = rgb_hue_to_ryb_hue(ryb_hue_to_rgb_hue(float(deg)))
        diff = min(abs(back - deg), 360.0 - abs(back - deg))
        assert diff < 1e-6, (deg, back)
    print("  ok   test_color_space_roundtrips (HEX, RGB, HSB, HSL, CMYK, CIELAB, RYB)")


def test_all_harmonies_and_counts():
    for harmony in HARMONY_MODES:
        if harmony == "custom":
            continue
        for wheel in ("ryb", "rgb"):
            for count in (2, 3, 4, 5):
                sc = generate_harmony(base_color="#0D9488", harmony=harmony, count=count, wheel=wheel)
                assert len(sc.swatches) == count
                pal = compile_video_palette(sc)
                assert pal.min_lyric_wcag >= 4.5, f"WCAG failed for {harmony}/{wheel}/{count}: {pal.min_lyric_wcag}"
                assert len(pal.cca_ramp) == 8
                assert len(pal.crystal_ramp) == 6
                assert len(pal.guitar_strings) == 6
    print(f"  ok   test_all_harmonies_and_counts ({(len(HARMONY_MODES) - 1) * 2 * 4} combinations, all WCAG >= 4.5:1)")


def test_random_wcag_and_json_roundtrip():
    rng = random.Random(20261126)
    for _ in range(50):
        base = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        harm = rng.choice([h for h in HARMONY_MODES if h != "custom"])
        cnt = rng.choice([2, 3, 4, 5])
        cm = rng.choice(CANVAS_MODES)
        sc = generate_harmony(base_color=base, harmony=harm, count=cnt, canvas_mode=cm)
        pal = compile_video_palette(sc)
        assert pal.min_lyric_wcag >= 4.5, f"Low WCAG {pal.min_lyric_wcag} on {base}/{harm}/{cm}"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "scheme.json"
        sc = get_preset("solstice_tetrad")
        sc.save_json(p)
        loaded = ColorScheme.from_json(p)
        assert loaded.swatches == sc.swatches
        assert loaded.harmony == sc.harmony
    print("  ok   test_random_wcag_and_json_roundtrip (50 random schemes + JSON roundtrip)")


def test_image_extraction_and_contact_sheet():
    cover = ROOT / "cover_art.png"
    if cover.exists():
        for mood in MOOD_MODES:
            sc = extract_palette_from_image(cover, count=4, mood=mood)
            assert len(sc.swatches) == 4
            assert compile_video_palette(sc).min_lyric_wcag >= 4.5
        print("  ok   test_image_extraction (cover_art.png across all 5 Adobe Capture moods)")

    out_sheet = ROOT / "output" / "studio_harmony_preview_sheet.png"
    sc = generate_harmony(base_color="#0D9488", harmony="split_complementary", count=4, wheel="ryb", spread_deg=32)
    pal = compile_video_palette(sc)
    saved = render_preview_contact_sheet(pal, out_sheet, sample_lyric="STRUCTURAL CLARITY")
    assert saved.exists() and saved.stat().st_size > 20_000
    print(f"  ok   test_contact_sheet_render -> {saved} ({saved.stat().st_size / 1024:.1f} KB)")


def test_whisper_auto_lyrics():
    # 1. Pure unit test for phrase grouping + style assignment
    sample_words = [
        {"text": "Disorienting", "start": 1.0, "end": 1.4, "confidence": 0.92},
        {"text": "trajectories", "start": 1.45, "end": 1.9, "confidence": 0.88},
        {"text": "dimensional", "start": 3.2, "end": 3.7, "confidence": 0.95},
        {"text": "descent", "start": 3.75, "end": 4.1, "confidence": 0.91},
    ]
    phrases = assign_lyric_styles(group_words_into_phrases(sample_words, max_words=4, max_gap_sec=0.65))
    assert len(phrases) == 2
    assert phrases[0]["text"] == "Disorienting trajectories"
    assert phrases[1]["text"] == "dimensional descent"
    assert all("style" in p for p in phrases)

    # 2. Live faster-whisper smoke test on a short 12-second slice of deconstructing_darkness.mp3
    src_mp3 = ROOT / "deconstructing_darkness.mp3"
    if src_mp3.exists():
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            clip = Path(td) / "clip12s.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", "6", "-t", "12", "-i", str(src_mp3), "-ac", "1", "-ar", "16000", str(clip)],
                check=True,
            )
            out_json = Path(td) / "auto_lyrics.json"
            res = extract_lyrics_whisper(
                clip,
                output_json=out_json,
                model_size="tiny",
                granularity="phrase",
                vad_filter=False,
                initial_prompt="Disorienting trajectories, dimensional descent",
            )
            assert res["word_count"] > 0 and res["count"] > 0
            assert out_json.exists()
            print(f"  ok   test_whisper_auto_lyrics (tiny live clip: {res['word_count']} words -> {res['count']} phrases, lang={res['language']})")
    else:
        print("  ok   test_whisper_auto_lyrics (unit checks)")


def main():
    print("Running Generative Video Studio & Adobe Capture Color Harmony tests...")
    test_color_space_roundtrips()
    test_all_harmonies_and_counts()
    test_random_wcag_and_json_roundtrip()
    test_image_extraction_and_contact_sheet()
    test_whisper_auto_lyrics()
    print("\nAll video generator & color harmony tests passed.")


if __name__ == "__main__":
    main()
