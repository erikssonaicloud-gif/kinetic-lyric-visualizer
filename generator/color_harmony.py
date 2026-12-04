"""
Adobe Capture–Style Multi-Color-Harmony & Multi-Schema Color Engine.

Supports:
  - Swatch counts: 2, 3, 4, or 5 colors per scheme
  - Harmony modes: analogous, complementary, split_complementary, triad,
    tetrad_square, tetrad_rectangle, compound, monochromatic, shades, custom
  - Color wheel spaces: 'ryb' (painterly artist wheel) and 'rgb' (digital wheel)
  - Bidirectional color schemas: HEX, RGB (0-255), HSB/HSV, HSL, CMYK, CIELAB (D65)
  - Image mood extraction: colorful, bright, luminous, muted, deep (Adobe Capture style)
  - Sensory-safe WCAG >= 4.5:1 video palette compiler for all 6 generative engines
    and kinetic lyric placards.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

RGB = tuple[int, int, int]

HARMONY_MODES = (
    "analogous",
    "complementary",
    "split_complementary",
    "triad",
    "tetrad_square",
    "tetrad_rectangle",
    "compound",
    "monochromatic",
    "shades",
    "custom",
)

WHEEL_MODELS = ("ryb", "rgb")
CANVAS_MODES = ("lifted", "slate", "chalk")
MOOD_MODES = ("colorful", "bright", "luminous", "muted", "deep")


# ============================================================================
# 1. BIDIRECTIONAL COLOR SPACE CONVERSIONS (RGB, HEX, HSB, HSL, CMYK, CIELAB)
# ============================================================================

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def rgb_to_hex(rgb: RGB) -> str:
    r, g, b = (int(clamp(round(c), 0, 255)) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(hx: str) -> RGB:
    s = hx.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        raise ValueError(f"Invalid hex color: {hx!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def rgb_to_hsb(rgb: RGB) -> tuple[float, float, float]:
    """RGB (0..255) -> HSB/HSV (H: 0..360, S: 0..100, B: 0..100)."""
    r, g, b = (c / 255.0 for c in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d == 0:
        h = 0.0
    elif mx == r:
        h = 60.0 * (((g - b) / d) % 6.0)
    elif mx == g:
        h = 60.0 * (((b - r) / d) + 2.0)
    else:
        h = 60.0 * (((r - g) / d) + 4.0)
    s = 0.0 if mx == 0 else (d / mx) * 100.0
    v = mx * 100.0
    return (h % 360.0, s, v)


def hsb_to_rgb(h: float, s: float, b: float) -> RGB:
    """HSB/HSV (H: 0..360, S: 0..100, B: 0..100) -> RGB (0..255)."""
    h = h % 360.0
    s_n = clamp(s, 0.0, 100.0) / 100.0
    v_n = clamp(b, 0.0, 100.0) / 100.0
    c = v_n * s_n
    x = c * (1.0 - abs(((h / 60.0) % 2.0) - 1.0))
    m = v_n - c
    if h < 60:
        rp, gp, bp = c, x, 0.0
    elif h < 120:
        rp, gp, bp = x, c, 0.0
    elif h < 180:
        rp, gp, bp = 0.0, c, x
    elif h < 240:
        rp, gp, bp = 0.0, x, c
    elif h < 300:
        rp, gp, bp = x, 0.0, c
    else:
        rp, gp, bp = c, 0.0, x
    return (
        int(clamp(round((rp + m) * 255.0), 0, 255)),
        int(clamp(round((gp + m) * 255.0), 0, 255)),
        int(clamp(round((bp + m) * 255.0), 0, 255)),
    )


def rgb_to_hsl(rgb: RGB) -> tuple[float, float, float]:
    """RGB (0..255) -> HSL (H: 0..360, S: 0..100, L: 0..100)."""
    r, g, b = (c / 255.0 for c in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    l = (mx + mn) / 2.0
    d = mx - mn
    if d == 0:
        h = 0.0
        s = 0.0
    else:
        s = d / (1.0 - abs(2.0 * l - 1.0))
        if mx == r:
            h = 60.0 * (((g - b) / d) % 6.0)
        elif mx == g:
            h = 60.0 * (((b - r) / d) + 2.0)
        else:
            h = 60.0 * (((r - g) / d) + 4.0)
    return (h % 360.0, s * 100.0, l * 100.0)


def hsl_to_rgb(h: float, s: float, l: float) -> RGB:
    """HSL (H: 0..360, S: 0..100, L: 0..100) -> RGB (0..255)."""
    h = h % 360.0
    s_n = clamp(s, 0.0, 100.0) / 100.0
    l_n = clamp(l, 0.0, 100.0) / 100.0
    c = (1.0 - abs(2.0 * l_n - 1.0)) * s_n
    x = c * (1.0 - abs(((h / 60.0) % 2.0) - 1.0))
    m = l_n - c / 2.0
    if h < 60:
        rp, gp, bp = c, x, 0.0
    elif h < 120:
        rp, gp, bp = x, c, 0.0
    elif h < 180:
        rp, gp, bp = 0.0, c, x
    elif h < 240:
        rp, gp, bp = 0.0, x, c
    elif h < 300:
        rp, gp, bp = x, 0.0, c
    else:
        rp, gp, bp = c, 0.0, x
    return (
        int(clamp(round((rp + m) * 255.0), 0, 255)),
        int(clamp(round((gp + m) * 255.0), 0, 255)),
        int(clamp(round((bp + m) * 255.0), 0, 255)),
    )


def rgb_to_cmyk(rgb: RGB) -> tuple[float, float, float, float]:
    """RGB (0..255) -> CMYK (0..100 each)."""
    r, g, b = (c / 255.0 for c in rgb)
    k = 1.0 - max(r, g, b)
    if k >= 0.999999:
        return (0.0, 0.0, 0.0, 100.0)
    c = (1.0 - r - k) / (1.0 - k) * 100.0
    m = (1.0 - g - k) / (1.0 - k) * 100.0
    y = (1.0 - b - k) / (1.0 - k) * 100.0
    return (c, m, y, k * 100.0)


def cmyk_to_rgb(c: float, m: float, y: float, k: float) -> RGB:
    """CMYK (0..100 each) -> RGB (0..255)."""
    cn, mn, yn, kn = (clamp(v, 0.0, 100.0) / 100.0 for v in (c, m, y, k))
    r = 255.0 * (1.0 - cn) * (1.0 - kn)
    g = 255.0 * (1.0 - mn) * (1.0 - kn)
    b = 255.0 * (1.0 - yn) * (1.0 - kn)
    return (int(clamp(round(r), 0, 255)), int(clamp(round(g), 0, 255)), int(clamp(round(b), 0, 255)))


def _srgb_to_linear(u: float) -> float:
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(u: float) -> float:
    u = clamp(u, 0.0, 1.0)
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1.0 / 2.4)) - 0.055


def rgb_to_lab(rgb: RGB) -> tuple[float, float, float]:
    """RGB (0..255) -> CIELAB (D65: L* 0..100, a* -128..127, b* -128..127)."""
    r, g, b = (_srgb_to_linear(c / 255.0) for c in rgb)
    # sRGB -> XYZ (D65)
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t) + (16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return (L, a, bb)


def lab_to_rgb(L: float, a: float, bb: float) -> RGB:
    """CIELAB (D65) -> RGB (0..255)."""
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - bb / 200.0

    def finv(t: float) -> float:
        t3 = t ** 3
        return t3 if t3 > 0.008856 else (t - 16.0 / 116.0) / 7.787

    x = finv(fx) * 0.95047
    y = finv(fy) * 1.00000
    z = finv(fz) * 1.08883

    r_lin = x * 3.2404542 + y * -1.5371385 + z * -0.4985314
    g_lin = x * -0.9692660 + y * 1.8760108 + z * 0.0415560
    b_lin = x * 0.0556434 + y * -0.2040259 + z * 1.0572252

    return (
        int(clamp(round(_linear_to_srgb(r_lin) * 255.0), 0, 255)),
        int(clamp(round(_linear_to_srgb(g_lin) * 255.0), 0, 255)),
        int(clamp(round(_linear_to_srgb(b_lin) * 255.0), 0, 255)),
    )


# ============================================================================
# 2. RYB ARTIST WHEEL <-> RGB DIGITAL WHEEL HUE MAPPING (Adobe Color / Itten)
# ============================================================================
# Anchors map RYB artist wheel angles (0=Red, 120=Yellow, 240=Blue) to RGB hue:
_RYB_TO_RGB_ANCHORS = [
    (0.0, 0.0),      # Red
    (60.0, 30.0),    # Orange
    (120.0, 60.0),   # Yellow
    (180.0, 120.0),  # Green
    (240.0, 240.0),  # Blue
    (300.0, 285.0),  # Violet
    (360.0, 360.0),  # Red
]


def ryb_hue_to_rgb_hue(ryb_h: float) -> float:
    h = ryb_h % 360.0
    for i in range(len(_RYB_TO_RGB_ANCHORS) - 1):
        x0, y0 = _RYB_TO_RGB_ANCHORS[i]
        x1, y1 = _RYB_TO_RGB_ANCHORS[i + 1]
        if x0 <= h <= x1:
            t = (h - x0) / (x1 - x0)
            return (y0 + t * (y1 - y0)) % 360.0
    return h


def rgb_hue_to_ryb_hue(rgb_h: float) -> float:
    h = rgb_h % 360.0
    for i in range(len(_RYB_TO_RGB_ANCHORS) - 1):
        x0, y0 = _RYB_TO_RGB_ANCHORS[i]
        x1, y1 = _RYB_TO_RGB_ANCHORS[i + 1]
        if y0 <= h <= y1:
            t = (h - y0) / (y1 - y0)
            return (x0 + t * (x1 - x0)) % 360.0
    return h


def parse_color(spec: str | Sequence[int | float]) -> RGB:
    """
    Parse any supported color schema string or tuple into RGB (0..255):
      - '#0D9488'
      - 'rgb(13, 148, 136)'
      - 'hsb(175, 91, 58)' or 'hsv(175, 91, 58)'
      - 'hsl(175, 84, 32)'
      - 'cmyk(91, 0, 8, 42)'
      - 'lab(55, -36, -3)'
      - (13, 148, 136)
    """
    if not isinstance(spec, str):
        vals = list(spec)
        if len(vals) < 3:
            raise ValueError(f"Expected 3 RGB channels, got {spec!r}")
        return (int(clamp(round(vals[0]), 0, 255)), int(clamp(round(vals[1]), 0, 255)), int(clamp(round(vals[2]), 0, 255)))

    s = spec.strip()
    if s.startswith("#") or re.fullmatch(r"[0-9a-fA-F]{6}|[0-9a-fA-F]{3}", s):
        return hex_to_rgb(s)

    m = re.fullmatch(r"([a-zA-Z]+)\s*\(([^)]+)\)", s)
    if not m:
        raise ValueError(f"Unrecognized color specification: {spec!r}")
    fn = m.group(1).lower()
    nums = [float(tok.strip().rstrip("%")) for tok in m.group(2).split(",")]

    if fn == "rgb" and len(nums) == 3:
        return (int(clamp(round(nums[0]), 0, 255)), int(clamp(round(nums[1]), 0, 255)), int(clamp(round(nums[2]), 0, 255)))
    if fn in ("hsb", "hsv") and len(nums) == 3:
        return hsb_to_rgb(nums[0], nums[1], nums[2])
    if fn == "hsl" and len(nums) == 3:
        return hsl_to_rgb(nums[0], nums[1], nums[2])
    if fn == "cmyk" and len(nums) == 4:
        return cmyk_to_rgb(nums[0], nums[1], nums[2], nums[3])
    if fn == "lab" and len(nums) == 3:
        return lab_to_rgb(nums[0], nums[1], nums[2])
    raise ValueError(f"Unsupported color schema or arg count: {spec!r}")


# ============================================================================
# 3. WCAG CONTRAST & PERCEPTUAL HELPERS
# ============================================================================

def relative_luminance(rgb: RGB) -> float:
    r, g, b = (_srgb_to_linear(c / 255.0) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(c1: RGB, c2: RGB) -> float:
    l1, l2 = relative_luminance(c1), relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def best_text_color(bg: RGB, light: RGB = (250, 248, 244), dark: RGB = (15, 23, 42)) -> RGB:
    """Choose whichever foreground yields higher WCAG contrast (guaranteed readable)."""
    return light if contrast_ratio(bg, light) >= contrast_ratio(bg, dark) else dark


def blend_rgb(a: RGB, b: RGB, t: float) -> RGB:
    t = clamp(t, 0.0, 1.0)
    return (
        int(clamp(round(a[0] * (1.0 - t) + b[0] * t), 0, 255)),
        int(clamp(round(a[1] * (1.0 - t) + b[1] * t), 0, 255)),
        int(clamp(round(a[2] * (1.0 - t) + b[2] * t), 0, 255)),
    )


def ensure_placard_contrast(bg: RGB, light: RGB = (252, 250, 246), dark: RGB = (12, 16, 28), min_ratio: float = 4.8) -> tuple[RGB, RGB]:
    """
    Guarantee WCAG >= min_ratio for a lyric placard by selecting the optimal ink
    and, for mid-luminance swatches (~0.18 lum) where neither pure white nor pure
    black clears min_ratio, gently deepening or lifting the placard background.
    """
    fg = best_text_color(bg, light=light, dark=dark)
    if contrast_ratio(fg, bg) >= min_ratio:
        return bg, fg
    # Push placard bg gently away from fg until contrast >= min_ratio
    push_target = dark if fg == light else light
    for step in range(1, 25):
        cand_bg = blend_rgb(bg, push_target, step / 25.0)
        if contrast_ratio(fg, cand_bg) >= min_ratio:
            return cand_bg, fg
    return push_target, fg


# ============================================================================
# 4. ADOBE CAPTURE MULTI-COLOR HARMONY GENERATOR (2, 3, 4, or 5 SWATCHES)
# ============================================================================

@dataclass
class ColorScheme:
    name: str
    harmony: str
    wheel: str
    count: int
    swatches: list[RGB]
    spread_deg: float = 30.0
    canvas_mode: str = "lifted"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "harmony": self.harmony,
            "wheel": self.wheel,
            "count": len(self.swatches),
            "spread_deg": self.spread_deg,
            "canvas_mode": self.canvas_mode,
            "swatches": [
                {
                    "hex": rgb_to_hex(rgb),
                    "rgb": list(rgb),
                    "hsb": [round(x, 1) for x in rgb_to_hsb(rgb)],
                    "hsl": [round(x, 1) for x in rgb_to_hsl(rgb)],
                    "cmyk": [round(x, 1) for x in rgb_to_cmyk(rgb)],
                    "lab": [round(x, 1) for x in rgb_to_lab(rgb)],
                }
                for rgb in self.swatches
            ],
            "metadata": self.metadata,
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "ColorScheme":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        swatches = [parse_color(item["hex"] if isinstance(item, dict) else item) for item in data["swatches"]]
        return cls(
            name=data.get("name", "Imported Scheme"),
            harmony=data.get("harmony", "custom"),
            wheel=data.get("wheel", "ryb"),
            count=len(swatches),
            swatches=swatches,
            spread_deg=float(data.get("spread_deg", 30.0)),
            canvas_mode=data.get("canvas_mode", "lifted"),
            metadata=data.get("metadata", {}),
        )


def _wheel_color(base_wheel_h: float, dh: float, s: float, b: float, wheel: str) -> RGB:
    wh = (base_wheel_h + dh) % 360.0
    rgb_h = ryb_hue_to_rgb_hue(wh) if wheel == "ryb" else wh
    return hsb_to_rgb(rgb_h, clamp(s, 8.0, 98.0), clamp(b, 18.0, 99.0))


def generate_harmony(
    base_color: str | RGB = "#0D9488",
    harmony: str = "triad",
    count: int = 4,
    wheel: str = "ryb",
    spread_deg: float = 30.0,
    canvas_mode: str = "lifted",
    custom_colors: Sequence[str | RGB] | None = None,
    name: str | None = None,
) -> ColorScheme:
    """
    Generate a 2-, 3-, 4-, or 5-color Adobe Capture harmony scheme from a base color.
    """
    harmony = harmony.lower().strip()
    wheel = wheel.lower().strip()
    if harmony not in HARMONY_MODES:
        raise ValueError(f"Unknown harmony {harmony!r}; expected one of {HARMONY_MODES}")
    if wheel not in WHEEL_MODELS:
        raise ValueError(f"Unknown wheel {wheel!r}; expected one of {WHEEL_MODELS}")
    if count not in (2, 3, 4, 5):
        raise ValueError(f"Swatch count must be 2, 3, 4, or 5 (got {count})")

    if harmony == "custom":
        if not custom_colors or len(custom_colors) < 2:
            raise ValueError("Custom harmony requires at least 2 colors in custom_colors")
        swatches = [parse_color(c) for c in custom_colors[:5]]
        return ColorScheme(
            name=name or "Custom Harmony",
            harmony="custom",
            wheel=wheel,
            count=len(swatches),
            swatches=swatches,
            spread_deg=spread_deg,
            canvas_mode=canvas_mode,
        )

    base_rgb = parse_color(base_color)
    rgb_h, s, b = rgb_to_hsb(base_rgb)
    # Lift base saturation/brightness slightly only if near-gray when building wheel harmonies
    s_eff = max(s, 35.0)
    b_eff = clamp(b, 42.0, 94.0)
    wh = rgb_hue_to_ryb_hue(rgb_h) if wheel == "ryb" else rgb_h

    sp = clamp(spread_deg, 10.0, 60.0)

    # Define ordered (dh, s_delta, b_delta) templates per harmony & swatch count
    if harmony == "analogous":
        if count == 2:
            specs = [(0, 0, 0), (sp, -4, 6)]
        elif count == 3:
            specs = [(-sp, -4, 4), (0, 0, 0), (sp, -4, 6)]
        elif count == 4:
            specs = [(-sp * 1.5, -6, 6), (-sp * 0.5, 0, 2), (sp * 0.5, 0, 0), (sp * 1.5, -6, 8)]
        else:
            specs = [(-sp * 2, -8, 8), (-sp, -3, 4), (0, 0, 0), (sp, -3, 4), (sp * 2, -8, 8)]

    elif harmony == "complementary":
        if count == 2:
            specs = [(0, 0, 0), (180, 0, 4)]
        elif count == 3:
            specs = [(0, 0, 0), (0, -24, 14), (180, 4, 4)]
        elif count == 4:
            specs = [(0, 0, 0), (0, -24, 14), (180, 0, 4), (180, -22, 14)]
        else:
            specs = [(0, 8, -14), (0, 0, 0), (0, -28, 16), (180, 0, 4), (180, -24, 14)]

    elif harmony == "split_complementary":
        if count == 2:
            specs = [(0, 0, 0), (180 - sp, 0, 4)]
        elif count == 3:
            specs = [(0, 0, 0), (180 - sp, -2, 6), (180 + sp, -2, 4)]
        elif count == 4:
            specs = [(0, 0, 0), (0, -26, 15), (180 - sp, -2, 6), (180 + sp, -2, 4)]
        else:
            specs = [(0, 6, -12), (0, 0, 0), (0, -28, 16), (180 - sp, -2, 6), (180 + sp, -2, 4)]

    elif harmony == "triad":
        if count == 2:
            specs = [(0, 0, 0), (120, -2, 4)]
        elif count == 3:
            specs = [(0, 0, 0), (120, -4, 4), (240, -4, 6)]
        elif count == 4:
            specs = [(0, 0, 0), (120, -4, 4), (240, -4, 6), (0, -28, 16)]
        else:
            specs = [(0, 0, 0), (0, -26, 15), (120, -4, 4), (240, -4, 6), (240, -22, 16)]

    elif harmony == "tetrad_square":
        full = [(0, 0, 0), (90, -4, 6), (180, 0, 4), (270, -4, 4), (0, -28, 16)]
        specs = full[:count]

    elif harmony == "tetrad_rectangle":
        full = [(0, 0, 0), (sp * 1.4, -4, 6), (180, 0, 4), (180 + sp * 1.4, -4, 6), (0, -28, 16)]
        specs = full[:count]

    elif harmony == "compound":
        # Adobe Capture signature Compound: adjacent pair + opposite contrast + soft highlight
        full = [(0, 0, 0), (sp * 0.85, -8, 10), (180 - sp * 0.6, 2, 4), (180 + sp * 0.4, -18, 14), (-sp * 0.7, 6, -10)]
        specs = full[:count]

    elif harmony == "monochromatic":
        if count == 2:
            specs = [(0, 0, 0), (0, -34, 18)]
        elif count == 3:
            specs = [(0, 8, -18), (0, 0, 0), (0, -34, 18)]
        elif count == 4:
            specs = [(0, 10, -22), (0, 0, 0), (0, -22, 12), (0, -44, 24)]
        else:
            specs = [(0, 12, -26), (0, 6, -12), (0, 0, 0), (0, -24, 14), (0, -46, 26)]

    elif harmony == "shades":
        # Constant hue & saturation, stepped brightness
        steps = np.linspace(-26.0, 22.0, count)
        specs = [(0, 0, float(db)) for db in steps]
    else:
        specs = [(0, 0, 0), (180, 0, 0)]

    swatches = []
    for idx, (dh, ds, db) in enumerate(specs):
        if dh == 0 and ds == 0 and db == 0:
            swatches.append(base_rgb)
        else:
            swatches.append(_wheel_color(wh, dh, s_eff + ds, b_eff + db, wheel))

    scheme_name = name or f"{harmony.replace('_', ' ').title()} ({count} · {wheel.upper()})"
    return ColorScheme(
        name=scheme_name,
        harmony=harmony,
        wheel=wheel,
        count=len(swatches),
        swatches=swatches,
        spread_deg=sp,
        canvas_mode=canvas_mode,
        metadata={"base_hex": rgb_to_hex(base_rgb)},
    )


# ============================================================================
# 5. ADOBE CAPTURE IMAGE / COVER-ART MOOD PALETTE EXTRACTOR
# ============================================================================

def extract_palette_from_image(
    image_path: str | Path,
    count: int = 4,
    mood: str = "colorful",
    canvas_mode: str = "lifted",
) -> ColorScheme:
    """
    Extract a 2–5 swatch color scheme from an image (album cover / film still)
    using Adobe Capture–inspired mood weighting + k-means++ clustering.
    """
    if count not in (2, 3, 4, 5):
        raise ValueError("count must be 2, 3, 4, or 5")
    mood = mood.lower().strip()
    if mood not in MOOD_MODES:
        raise ValueError(f"Unknown mood {mood!r}; expected one of {MOOD_MODES}")

    im = Image.open(image_path).convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32).reshape(-1, 3)

    # Score pixels by mood preference (fast vectorized HSB approximations)
    mx = arr.max(axis=1) / 255.0
    mn = arr.min(axis=1) / 255.0
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)
    val = mx

    if mood == "colorful":
        mask = (sat > 0.28) & (val > 0.22)
    elif mood == "bright":
        mask = (val > 0.55) & (sat > 0.20)
    elif mood == "luminous":
        mask = (val > 0.45) & (sat > 0.35)
    elif mood == "muted":
        mask = (sat >= 0.08) & (sat <= 0.48) & (val > 0.25)
    else:  # deep
        mask = (val >= 0.14) & (val <= 0.65) & (sat > 0.20)

    pts = arr[mask] if np.sum(mask) >= count * 20 else arr

    # Deterministic farthest-point seeding + 12 k-means iterations
    rng = np.random.default_rng(42)
    centers = [pts[int(np.argmax(pts.std(axis=1)))]]
    for _ in range(1, count):
        d2 = np.min(np.stack([np.sum((pts - c) ** 2, axis=1) for c in centers], axis=0), axis=0)
        centers.append(pts[int(np.argmax(d2))])
    C = np.stack(centers, axis=0)

    for _ in range(12):
        dists = np.sum((pts[:, None, :] - C[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for k in range(count):
            members = pts[labels == k]
            if len(members) > 0:
                C[k] = members.mean(axis=0)

    swatches: list[RGB] = []
    for row in C:
        rgb = (int(clamp(round(row[0]), 0, 255)), int(clamp(round(row[1]), 0, 255)), int(clamp(round(row[2]), 0, 255)))
        if mood == "luminous":
            h, s, b = rgb_to_hsb(rgb)
            rgb = hsb_to_rgb(h, clamp(s * 1.12, 35, 92), clamp(max(b, 62), 62, 95))
        swatches.append(rgb)

    return ColorScheme(
        name=f"Extracted ({Path(image_path).stem} · {mood})",
        harmony="custom",
        wheel="ryb",
        count=len(swatches),
        swatches=swatches,
        canvas_mode=canvas_mode,
        metadata={"source_image": str(image_path), "mood": mood},
    )


# ============================================================================
# 6. SENSORY-SAFE VIDEO PALETTE COMPILER (MAPS ANY 2-5 SWATCHES -> FULL ENGINE)
# ============================================================================

@dataclass
class CompiledVideoPalette:
    scheme: ColorScheme
    canvas_bg: RGB
    canvas_secondary: RGB
    ink_dark: RGB
    ink_light: RGB
    cca_ramp: list[RGB]             # 8 states for Cyclic Cellular Automaton
    rd_stops: tuple[RGB, RGB, RGB]  # (bg, mid, peak) for Gray-Scott Turing
    crystal_ramp: list[RGB]         # 6 states for Modulo-Rug Crystal Automaton
    cymatics_primary: RGB
    cymatics_secondary: RGB
    cymatics_core: RGB
    guitar_strings: list[RGB]       # 6 polyphonic string colors
    truchet_ground: RGB
    truchet_grid: RGB
    truchet_bands: list[RGB]        # 3 concentric arc ribbon colors
    guilloche_top: RGB
    guilloche_bot: RGB
    guilloche_lines: list[tuple[int, int, int, int]]
    lyric_styles: dict[str, dict[str, Any]]
    min_lyric_wcag: float


def compile_video_palette(scheme: ColorScheme) -> CompiledVideoPalette:
    """
    Compile any 2-, 3-, 4-, or 5-swatch ColorScheme into a sensory-safe,
    WCAG-verified palette driving all 6 generative engines & kinetic lyric styles.
    """
    sw = list(scheme.swatches)
    if len(sw) < 2:
        raise ValueError("ColorScheme must contain at least 2 swatches")

    def sw_at(i: int) -> RGB:
        return sw[i % len(sw)]

    # Grounding canvas mode (never harsh pitch-black strobe horror)
    if scheme.canvas_mode == "slate":
        canvas_bg: RGB = (15, 23, 42)          # Deep Slate (#0F172A — DESIGN_SYSTEM.md)
        canvas_secondary: RGB = (30, 41, 59)   # Slate Surface (#1E293B)
    elif scheme.canvas_mode == "chalk":
        canvas_bg = (248, 250, 252)            # Chalk White (#F8FAFC)
        canvas_secondary = blend_rgb(canvas_bg, sw_at(0), 0.10)
    else:  # 'lifted' default — warm luminous ivory-tinted paper
        canvas_bg = blend_rgb((250, 246, 238), sw_at(0), 0.04)
        canvas_secondary = blend_rgb((244, 238, 246), sw_at(-1), 0.08)

    ink_dark: RGB = (22, 18, 36)
    ink_light: RGB = (250, 248, 244)

    # Expand 2..5 swatches smoothly into 8-state CCA macro-spiral ramp
    s0, s1 = sw_at(0), sw_at(1)
    s2, s3 = sw_at(2), sw_at(3)
    s4 = sw_at(4) if len(sw) >= 5 else blend_rgb(s1, s2, 0.5)

    cca_ramp = [
        canvas_bg,
        blend_rgb(canvas_bg, s0, 0.42),
        s0,
        blend_rgb(s0, s1, 0.50),
        s1,
        blend_rgb(canvas_bg, s2, 0.52),
        s2,
        s3 if len(sw) >= 4 else blend_rgb(s2, s0, 0.55),
    ]

    # 3-stop Gray-Scott Reaction-Diffusion gradient
    rd_stops = (canvas_bg, s0, s1)

    # 6-state Kaleidoscopic Crystal ramp
    crystal_ramp = [
        canvas_bg,
        s0,
        s1,
        s2,
        s3,
        blend_rgb(canvas_bg, s4, 0.55),
    ]

    # Chladni Guitar Cymatics + 6 polyphonic strings
    cym_primary = s0
    cym_secondary = s1
    cym_core = s2 if len(sw) >= 3 else blend_rgb(s1, (252, 220, 120), 0.45)

    guitar_strings = [
        s0,
        s1,
        blend_rgb(s0, s2, 0.45),
        s2,
        s3,
        blend_rgb(s1, s4, 0.50),
    ]

    # Truchet ribbons
    truchet_ground = canvas_bg
    truchet_grid = blend_rgb(canvas_bg, ink_dark if scheme.canvas_mode != "slate" else ink_light, 0.08)
    truchet_bands = [s0, s2, s1]

    # Guilloche gradients & wire harmonics
    guilloche_top = blend_rgb(canvas_bg, s0, 0.14)
    guilloche_bot = blend_rgb(canvas_bg, s1, 0.16)
    guilloche_lines = [
        (*s0, 175),
        (*s1, 175),
        (*s2, 165),
        (*s3, 160),
    ]

    # 6 WCAG-verified kinetic lyric placard & stroke styles
    raw_placards = [
        ("cream_spartan", "spartan", True, canvas_bg, s0, s1, 4),
        ("primary_serif", "serif", True, s0, ink_light, s2, 4),
        ("accent_cond", "cond", True, s1, ink_dark, s0, 4),
        ("third_mono", "mono", True, s2, ink_light, canvas_bg, 3),
        ("fourth_spartan", "spartan", True, s3, ink_light, s1, 4),
    ]

    lyric_styles: dict[str, dict[str, Any]] = {}
    min_ratio = 21.0
    for key, font_key, is_placard, bg_c, pref_fg, border_c, bw in raw_placards:
        bg_safe, fg_safe = ensure_placard_contrast(bg_c, light=ink_light, dark=ink_dark, min_ratio=4.8)
        cr = contrast_ratio(fg_safe, bg_safe)
        min_ratio = min(min_ratio, cr)
        lyric_styles[key] = {
            "font": font_key,
            "placard": is_placard,
            "bg": (*bg_safe, 242),
            "fg": (*fg_safe, 255),
            "border": (*border_c, 255),
            "bw": bw,
            "wcag_contrast": round(cr, 2),
        }

    # Outlined italic style (high contrast stroke against light text)
    stroke_c, _ = ensure_placard_contrast(blend_rgb(s0, ink_dark, 0.65), light=ink_light, dark=ink_dark, min_ratio=7.0)
    cr_it = contrast_ratio(ink_light, stroke_c)
    min_ratio = min(min_ratio, cr_it)
    lyric_styles["serif_italic"] = {
        "font": "serif_italic",
        "placard": False,
        "fg": (*ink_light, 255),
        "stroke": (*stroke_c, 255),
        "sw": 6,
        "wcag_contrast": round(cr_it, 2),
    }

    return CompiledVideoPalette(
        scheme=scheme,
        canvas_bg=canvas_bg,
        canvas_secondary=canvas_secondary,
        ink_dark=ink_dark,
        ink_light=ink_light,
        cca_ramp=cca_ramp,
        rd_stops=rd_stops,
        crystal_ramp=crystal_ramp,
        cymatics_primary=cym_primary,
        cymatics_secondary=cym_secondary,
        cymatics_core=cym_core,
        guitar_strings=guitar_strings,
        truchet_ground=truchet_ground,
        truchet_grid=truchet_grid,
        truchet_bands=truchet_bands,
        guilloche_top=guilloche_top,
        guilloche_bot=guilloche_bot,
        guilloche_lines=guilloche_lines,
        lyric_styles=lyric_styles,
        min_lyric_wcag=round(min_ratio, 2),
    )


# ============================================================================
# 7. CURATED STARTING PRESETS
# ============================================================================

PRESETS: dict[str, dict[str, Any]] = {
    "structural_clarity": {
        "name": "Structural Clarity (Visual Identity)",
        "harmony": "custom",
        "wheel": "ryb",
        "canvas_mode": "slate",
        "custom_colors": ["#0D9488", "#D97706", "#38BDF8", "#F8FAFC"],
    },
    "luminous_pattern": {
        "name": "Luminous Pattern (v3 Signature)",
        "harmony": "custom",
        "wheel": "ryb",
        "canvas_mode": "lifted",
        "custom_colors": ["#8A30D4", "#18A69E", "#F8B430", "#E84A6A"],
    },
    "orchid_gold_comp": {
        "name": "Orchid & Sunlit Gold (RYB Complement)",
        "harmony": "complementary",
        "wheel": "ryb",
        "count": 4,
        "base_color": "#8E3BE0",
        "canvas_mode": "lifted",
    },
    "teal_coral_split": {
        "name": "Signal Teal Split-Complement",
        "harmony": "split_complementary",
        "wheel": "ryb",
        "count": 3,
        "base_color": "#0D9488",
        "spread_deg": 32.0,
        "canvas_mode": "lifted",
    },
    "solstice_tetrad": {
        "name": "Solstice Square Tetrad",
        "harmony": "tetrad_square",
        "wheel": "ryb",
        "count": 4,
        "base_color": "#D97706",
        "canvas_mode": "lifted",
    },
    "botanical_adjacent": {
        "name": "Botanical Analogous (Adjacent)",
        "harmony": "analogous",
        "wheel": "ryb",
        "count": 4,
        "base_color": "#10B981",
        "spread_deg": 28.0,
        "canvas_mode": "chalk",
    },
}


def get_preset(key: str) -> ColorScheme:
    if key not in PRESETS:
        raise KeyError(f"Unknown preset {key!r}; available: {list(PRESETS)}")
    cfg = PRESETS[key]
    return generate_harmony(
        base_color=cfg.get("base_color", "#0D9488"),
        harmony=cfg["harmony"],
        count=cfg.get("count", len(cfg.get("custom_colors", [])) or 4),
        wheel=cfg.get("wheel", "ryb"),
        spread_deg=cfg.get("spread_deg", 30.0),
        canvas_mode=cfg.get("canvas_mode", "lifted"),
        custom_colors=cfg.get("custom_colors"),
        name=cfg["name"],
    )
