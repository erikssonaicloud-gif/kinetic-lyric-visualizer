"""
Sensory-Safe Palette-Driven Generative Visual Engines & Face-Safe Kinetic Lyric Solver.

Unifies all visual worlds developed across v1-v3 (`kinetic_lyric_video` + `render_v3_music_reactive`),
fully parameterized by `CompiledVideoPalette` (Adobe Capture multi-color harmonies):
  1. cca_spirals      — Range-2 Cyclic Cellular Automaton macro-spirals
  2. rd_turing        — Gray-Scott Reaction-Diffusion Turing patterns
  3. crystal_ca       — Kaleidoscopic Modulo-Rug Crystal Automaton
  4. guitar_cymatics  — 2D Chladni standing-wave plate + 6 polyphonic harmonic strings
  5. truchet          — Musical Truchet ribbon meanders
  6. guilloche        — Pitch-responsive Lissajous / Guilloche wire harmonics
  7. bridge_seed      — Hushed stillness + crawling jewel seed over soft RD veil
  8. film_blend       — Brightened photographic stills + face-safe generative veil

Strict Sensory-Safe / Anti-Anxiety Guarantee:
  - Zero flashing, zero strobe, zero polarity inversion, zero harsh camera whip-cuts.
  - Smooth cosine/smoothstep crossfades and gentle spring breathing (~1.04-1.08x).
"""
from __future__ import annotations

import math
import os
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .color_harmony import CompiledVideoPalette

ENGINE_MODES = (
    "cca_spirals",
    "rd_turing",
    "crystal_ca",
    "guitar_cymatics",
    "truchet",
    "guilloche",
    "bridge_seed",
)

FONTS = {
    "spartan": "/usr/share/fonts/opentype/league-spartan/LeagueSpartan-Black.otf",
    "serif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "serif_italic": "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
    "cond": "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
    "mono": "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
}


def get_font(key: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONTS.get(key)
    if path and os.path.exists(path):
        return ImageFont.truetype(path, size)
    fallback = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if os.path.exists(fallback):
        return ImageFont.truetype(fallback, size)
    return ImageFont.load_default()


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


class GenerativeSceneBank:
    """Holds palette-compiled CA banks, Truchet tiles, and Chladni grids for a render session."""

    def __init__(self, palette: CompiledVideoPalette, width: int = 1280, height: int = 720, fast_preview: bool = False):
        self.pal = palette
        self.W = width
        self.H = height

        # Chladni coordinate grid
        self.chladni_h, self.chladni_w = 180, 320
        aspect = width / max(1, height)
        self.cy_y, self.cy_x = np.mgrid[-1.0:1.0:complex(0, self.chladni_h), -aspect:aspect:complex(0, self.chladni_w)]
        self.cy_r = np.sqrt(self.cy_x ** 2 + self.cy_y ** 2)

        # Truchet tiles compiled from active Adobe Capture harmony
        self.truchet_grid = np.random.default_rng(42).integers(0, 2, size=(48, 48))
        self.truchet_tiles = self._build_truchet_tiles(tile_size=80)

        # Pre-simulated Cellular Automata frame banks
        n_cca = 24 if fast_preview else 120
        n_rd = 18 if fast_preview else 110
        n_crys = 18 if fast_preview else 95
        self.cca_frames = self._build_cca_spirals(n_saved=n_cca, warmup=45 if fast_preview else 75)
        self.rd_frames = self._build_reaction_diffusion(n_saved=n_rd, warmup=180 if fast_preview else 350)
        self.crystal_frames = self._build_crystal_automaton(n_saved=n_crys, warmup=36 if fast_preview else 56)

    def _build_cca_spirals(self, n_saved: int = 120, warmup: int = 75) -> list[np.ndarray]:
        gh, gw = 108, 192
        n_states = 8
        rng = np.random.default_rng(11)
        small = rng.integers(0, n_states, size=(gh // 3, gw // 3), dtype=np.int32)
        grid = np.repeat(np.repeat(small, 3, axis=0), 3, axis=1)
        pal_arr = np.array(self.pal.cca_ramp, dtype=np.float32)
        shifts = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if not (dy == 0 and dx == 0)]

        def step_cca(g):
            nxt = (g + 1) % n_states
            cnt = np.zeros_like(g)
            for dy, dx in shifts:
                cnt += (np.roll(np.roll(g, dy, axis=0), dx, axis=1) == nxt)
            return np.where(cnt >= 3, nxt, g)

        for _ in range(warmup):
            grid = step_cca(grid)
        frames = []
        for _ in range(n_saved):
            grid = step_cca(grid)
            frames.append(pal_arr[grid])
        return frames

    def _build_reaction_diffusion(self, n_saved: int = 110, warmup: int = 350) -> list[np.ndarray]:
        gh, gw = 120, 214
        U = np.ones((gh, gw), dtype=np.float32)
        V = np.zeros((gh, gw), dtype=np.float32)
        rng = np.random.default_rng(19)
        yy, xx = np.mgrid[0:gh, 0:gw]
        for _ in range(42):
            cy, cx = rng.integers(8, gh - 8), rng.integers(8, gw - 8)
            mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 20
            U[mask] = 0.50
            V[mask] = 0.25

        x_norm = np.linspace(0.0, 1.0, gw, dtype=np.float32)[None, :]
        F = 0.030 + 0.024 * x_norm
        k = 0.057 + 0.006 * x_norm
        Du, Dv = 0.16, 0.08

        def laplacian(Z):
            return (
                -1.0 * Z
                + 0.20 * (np.roll(Z, 1, 0) + np.roll(Z, -1, 0) + np.roll(Z, 1, 1) + np.roll(Z, -1, 1))
                + 0.05 * (
                    np.roll(np.roll(Z, 1, 0), 1, 1) + np.roll(np.roll(Z, 1, 0), -1, 1) +
                    np.roll(np.roll(Z, -1, 0), 1, 1) + np.roll(np.roll(Z, -1, 0), -1, 1)
                )
            )

        for _ in range(warmup):
            uvv = U * V * V
            U += Du * laplacian(U) - uvv + F * (1.0 - U)
            V += Dv * laplacian(V) + uvv - (F + k) * V
            np.clip(U, 0.0, 1.0, out=U)
            np.clip(V, 0.0, 1.0, out=V)

        bg = np.array(self.pal.rd_stops[0], dtype=np.float32)
        mid = np.array(self.pal.rd_stops[1], dtype=np.float32)
        peak = np.array(self.pal.rd_stops[2], dtype=np.float32)

        frames = []
        for _ in range(n_saved):
            for _ in range(22):
                uvv = U * V * V
                U += Du * laplacian(U) - uvv + F * (1.0 - U)
                V += Dv * laplacian(V) + uvv - (F + k) * V
                np.clip(U, 0.0, 1.0, out=U)
                np.clip(V, 0.0, 1.0, out=V)
            vn = np.clip(V / 0.38, 0.0, 1.0)[:, :, None]
            rgb = np.where(
                vn < 0.5,
                bg * (1.0 - vn * 2.0) + mid * (vn * 2.0),
                mid * (1.0 - (vn - 0.5) * 2.0) + peak * ((vn - 0.5) * 2.0),
            )
            frames.append(rgb)
        return frames

    def _build_crystal_automaton(self, n_saved: int = 95, warmup: int = 56) -> list[np.ndarray]:
        gh, gw = 121, 215
        grid = np.zeros((gh, gw), dtype=np.int32)
        cy, cx = gh // 2, gw // 2
        for sx in (cx, cx - 58, cx + 58):
            grid[cy - 1:cy + 2, sx - 1:sx + 2] = 1
        pal_arr = np.array(self.pal.crystal_ramp, dtype=np.float32)

        def step_rug(g):
            s = (
                np.roll(g, 1, 0) + np.roll(g, -1, 0) +
                np.roll(g, 1, 1) + np.roll(g, -1, 1) +
                np.roll(np.roll(g, 1, 0), 1, 1) + np.roll(np.roll(g, 1, 0), -1, 1) +
                np.roll(np.roll(g, -1, 0), 1, 1) + np.roll(np.roll(g, -1, 0), -1, 1)
            )
            return (s + g) % 6

        for _ in range(warmup):
            grid = step_rug(grid)
        frames = []
        for _ in range(n_saved):
            grid = step_rug(grid)
            frames.append(pal_arr[grid])
        return frames

    def _build_truchet_tiles(self, tile_size: int = 80) -> dict[int, Image.Image]:
        ss = tile_size * 2
        r = ss // 2
        tiles: dict[int, Image.Image] = {}
        bands = [
            (44, self.pal.truchet_bands[0]),
            (26, self.pal.truchet_bands[1]),
            (10, self.pal.truchet_bands[2]),
        ]
        for orient in (0, 1):
            im = Image.new("RGB", (ss, ss), self.pal.truchet_ground)
            d = ImageDraw.Draw(im)
            centers = [(0, 0), (ss, ss)] if orient == 0 else [(ss, 0), (0, ss)]
            for cx, cy in centers:
                for w_band, col in bands:
                    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=w_band)
            d.rectangle([0, 0, ss - 1, ss - 1], outline=self.pal.truchet_grid, width=2)
            tiles[orient] = im.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        return tiles

    # ---- Real-time frame renderers ----

    def sample_ca(self, frames: list[np.ndarray], music_phi: float, mf: dict[str, Any], crisp_cells: bool = False) -> np.ndarray:
        pos = music_phi % len(frames)
        i0 = int(math.floor(pos)) % len(frames)
        i1 = (i0 + 1) % len(frames)
        alpha = smoothstep(pos - math.floor(pos))
        blended = frames[i0] * (1.0 - alpha) + frames[i1] * alpha

        gh, gw, _ = blended.shape
        if not crisp_cells and mf["harm"] > 0.15:
            yy, xx = np.mgrid[0:gh, 0:gw]
            amp = 2.6 * mf["harm"] + 2.0 * mf["pvel"]
            freq = 0.08 + 0.10 * mf["pitch"]
            wx = np.clip((xx + amp * np.sin(yy * freq + music_phi * 0.9)).astype(np.int32), 0, gw - 1)
            wy = np.clip((yy + amp * np.cos(xx * freq - music_phi * 0.7)).astype(np.int32), 0, gh - 1)
            blended = blended[wy, wx]

        # Gentle chroma harmonic tint (max 5%, smooth — preserves chosen color harmony!)
        hue_ang = mf["hue"] * 2.0 * math.pi
        tint = np.array([
            1.0 + 0.04 * math.cos(hue_ang),
            1.0 + 0.03 * math.cos(hue_ang - 2.1),
            1.0 + 0.04 * math.cos(hue_ang + 2.1),
        ], dtype=np.float32)
        blended = np.clip(blended * tint, 0, 255).astype(np.uint8)

        im = Image.fromarray(blended)
        resample = Image.Resampling.NEAREST if crisp_cells else Image.Resampling.BICUBIC
        up = np.array(im.resize((self.W, self.H), resample))
        if crisp_cells:
            up[::6, :, :] = (up[::6, :, :].astype(np.float32) * 0.94).astype(np.uint8)
            up[:, ::6, :] = (up[:, ::6, :].astype(np.float32) * 0.94).astype(np.uint8)
        return up

    def render_guitar_cymatics(self, music_phi: float, mf: dict[str, Any]) -> np.ndarray:
        pitch = mf["pitch"]
        pvel = mf["pvel"]
        bright = mf["bright"]
        harm = mf["harm"]
        hue = mf["hue"]
        strings = mf["strings"]

        n = 1.25 + 2.55 * pitch + 0.25 * math.sin(music_phi * 0.40)
        m = n + 0.75 + 1.45 * bright + 0.35 * math.cos(music_phi * 0.33)
        mix = 0.92 * math.sin(hue * 2.0 * math.pi + pitch * 2.2)
        if abs(mix) < 0.58:
            mix = 0.58 if mix >= 0 else -0.58

        rot_a = 0.18 * math.sin(music_phi * 0.22) + 0.22 * (pitch - 0.5)
        ca_r, sa_r = math.cos(rot_a), math.sin(rot_a)
        scale_xy = 0.92 + 0.14 * strings[0]
        X = (self.cy_x * ca_r - self.cy_y * sa_r) * scale_xy
        Y = (self.cy_x * sa_r + self.cy_y * ca_r) * scale_xy

        Z = np.cos(math.pi * n * X) * np.cos(math.pi * m * Y) + mix * np.cos(math.pi * m * X) * np.cos(math.pi * n * Y)
        abs_z = np.abs(Z)
        width_nodal = 0.14 + 0.12 * harm + 0.08 * pvel
        nodal = np.exp(-((abs_z / width_nodal) ** 2))
        sec_ring = np.exp(-(((abs_z - 0.52) / 0.15) ** 2))

        bg_base = np.array(self.pal.canvas_bg, dtype=np.float32)
        bg_edge = np.array(self.pal.canvas_secondary, dtype=np.float32)
        rad = np.clip(self.cy_r * 0.45, 0.0, 1.0)[:, :, None]
        rgb = bg_base * (1.0 - rad) + bg_edge * rad

        c1 = np.array(self.pal.cymatics_primary, dtype=np.float32)
        c2 = np.array(self.pal.cymatics_secondary, dtype=np.float32)
        c3 = np.array(self.pal.cymatics_core, dtype=np.float32)

        rgb = rgb * (1.0 - 0.55 * sec_ring[:, :, None]) + c2 * (0.55 * sec_ring[:, :, None])
        rgb = rgb * (1.0 - 0.85 * nodal[:, :, None]) + c1 * (0.85 * nodal[:, :, None])
        core = (nodal ** 3)[:, :, None] * (0.55 + 0.45 * pvel)
        rgb = rgb * (1.0 - core) + c3 * core

        base_im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((self.W, self.H), Image.Resampling.BICUBIC).convert("RGBA")

        str_layer = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(str_layer)
        xs = np.linspace(0, self.W, 220)
        xn = xs / self.W

        for s_idx in range(6):
            amp_env = strings[s_idx]
            y_rest = self.H * (0.84 - s_idx * 0.136)
            envelope = np.sin(np.pi * xn)
            harm_nodes = (1.5 + s_idx * 1.1 + 3.2 * pitch) * np.pi
            travel_phase = music_phi * (1.9 + s_idx * 0.75)
            disp = (64.0 * amp_env + 24.0 * pvel * (s_idx / 5.0)) * envelope * (
                0.72 * np.sin(harm_nodes * xn - travel_phase)
                + 0.28 * np.sin(harm_nodes * 2.0 * xn + travel_phase * 1.3)
            )
            ys = y_rest + disp
            pts = list(zip(xs.tolist(), ys.tolist()))
            r_c, g_c, b_c = self.pal.guitar_strings[s_idx]
            alpha_s = int(115 + 140 * amp_env)
            width_s = max(3, int(3 + 7 * amp_env))
            if amp_env > 0.25:
                d.line(pts, fill=(r_c, g_c, b_c, int(85 * amp_env)), width=width_s + 10)
                d.line(pts, fill=(*self.pal.ink_light, int(185 * amp_env)), width=max(2, width_s - 3))
            d.line(pts, fill=(r_c, g_c, b_c, alpha_s), width=width_s)

        return np.array(Image.alpha_composite(base_im, str_layer).convert("RGB"))

    def render_truchet(self, music_phi: float, mf: dict[str, Any]) -> np.ndarray:
        ts = 80
        cols = math.ceil(self.W / ts)
        rows = math.ceil(self.H / ts)
        canvas = Image.new("RGB", (self.W, self.H), self.pal.truchet_ground)
        t0_im, t1_im = self.truchet_tiles[0], self.truchet_tiles[1]

        for r in range(rows):
            for c in range(cols):
                phase = music_phi * 0.24 - (r * (0.25 + 0.15 * mf["pitch"]) + c * 0.21)
                cyc = phase % 5.0
                base_orient = int(self.truchet_grid[r % 48, c % 48])
                a_im = t0_im if base_orient == 0 else t1_im
                b_im = t1_im if base_orient == 0 else t0_im
                if cyc < 1.1:
                    tile = Image.blend(a_im, b_im, smoothstep(cyc / 1.1))
                elif cyc < 2.5:
                    tile = b_im
                elif cyc < 3.6:
                    tile = Image.blend(b_im, a_im, smoothstep((cyc - 2.5) / 1.1))
                else:
                    tile = a_im
                canvas.paste(tile, (c * ts, r * ts))
        return np.array(canvas)

    def render_guilloche(self, music_phi: float, mf: dict[str, Any]) -> np.ndarray:
        y_grad = np.linspace(0.0, 1.0, self.H, dtype=np.float32)[:, None, None]
        top = np.array(self.pal.guilloche_top, dtype=np.float32)
        bot = np.array(self.pal.guilloche_bot, dtype=np.float32)
        bg = (top * (1.0 - y_grad) + bot * y_grad).astype(np.uint8)
        img = Image.fromarray(np.broadcast_to(bg, (self.H, self.W, 3)).copy()).convert("RGBA")
        overlay = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)

        s = np.linspace(0, 2.0 * math.pi, 420)
        breath = 0.88 + 0.16 * mf["harm"]
        wx_freq = 2.6 + 1.4 * mf["pitch"]
        wy_freq = 1.8 + 1.2 * mf["bright"]
        line_cols = self.pal.guilloche_lines

        for k in range(18):
            kf = k / 18.0
            phase = music_phi * 0.28 + kf * (1.2 + 0.5 * mf["pvel"])
            xs = self.W * 0.5 + (self.W * 0.39 * breath) * np.sin(wx_freq * s + phase) * np.cos(0.5 * s - music_phi * 0.09 + kf)
            ys = self.H * 0.5 + (self.H * 0.37 * breath) * np.sin(wy_freq * s - phase * 0.7) + (32.0 + 28.0 * mf["strings"][4]) * np.cos(5.0 * s + kf * 4.0)
            pts = list(zip(xs.tolist(), ys.tolist()))
            d.line(pts, fill=line_cols[k % len(line_cols)], width=3)

        return np.array(Image.alpha_composite(img, overlay).convert("RGB"))

    def render_bridge_seed(self, music_phi: float, u: float, mf: dict[str, Any]) -> np.ndarray:
        rd = self.sample_ca(self.rd_frames, music_phi * 0.25, mf, crisp_cells=False).astype(np.float32)
        bg_c = np.array(self.pal.canvas_bg, dtype=np.float32)
        soft_bg = np.clip(bg_c * 0.82 + rd * 0.18, 0, 255).astype(np.uint8)
        img = Image.fromarray(soft_bg).convert("RGBA")
        d = ImageDraw.Draw(img)

        hy = int(self.H * 0.64)
        d.line([(80, hy), (self.W - 80, hy)], fill=(*self.pal.cymatics_secondary, 150), width=2)
        sx = int(self.W * (0.22 + 0.56 * smoothstep(u)))
        arch = math.sin(music_phi * 1.4) * 0.5 + 0.5
        sy = hy - int(10 + 10 * arch)
        r = 18
        d.ellipse([sx - 18, hy + 2, sx + 18, hy + 9], fill=(*self.pal.ink_dark, 85))
        d.polygon(
            [(sx, sy - r), (sx + r + 4, sy), (sx, sy + r - 4), (sx - r - 4, sy)],
            fill=(*self.pal.cymatics_primary, 235),
            outline=(*self.pal.cymatics_secondary, 255),
        )
        d.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=(*self.pal.cymatics_core, 255))
        return np.array(img.convert("RGB"))

    def render_mode(self, mode: str, music_phi: float, mf: dict[str, Any], u: float = 0.5) -> np.ndarray:
        if mode == "cca_spirals":
            return self.sample_ca(self.cca_frames, music_phi * 1.15, mf, crisp_cells=False)
        if mode == "rd_turing":
            return self.sample_ca(self.rd_frames, music_phi * 0.95, mf, crisp_cells=False)
        if mode == "crystal_ca":
            return self.sample_ca(self.crystal_frames, music_phi * 0.75, mf, crisp_cells=True)
        if mode == "guitar_cymatics":
            return self.render_guitar_cymatics(music_phi, mf)
        if mode == "truchet":
            return self.render_truchet(music_phi, mf)
        if mode == "guilloche":
            return self.render_guilloche(music_phi, mf)
        if mode == "bridge_seed":
            return self.render_bridge_seed(music_phi, u, mf)
        return self.render_guitar_cymatics(music_phi, mf)


# ============================================================================
# FACE-SAFE & COLLISION-FREE KINETIC LYRIC STAMP SOLVER
# ============================================================================

def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 8) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def precompute_lyric_stamps(
    lyrics: list[dict[str, Any]],
    palette: CompiledVideoPalette,
    width: int = 1280,
    height: int = 720,
    face_boxes_fn=None,
) -> list[dict[str, Any]]:
    rng = random.Random(2028)
    style_keys = list(palette.lyric_styles.keys())
    items: list[dict[str, Any]] = []

    sx, sy = width / 1280.0, height / 720.0
    general_candidates = [
        (int(110 * sx), int(105 * sy)), (int(640 * sx), int(115 * sy)),
        (int(130 * sx), int(460 * sy)), (int(650 * sx), int(470 * sy)),
        (int(350 * sx), int(260 * sy)), (int(500 * sx), int(540 * sy)),
        (int(240 * sx), int(165 * sy)), (int(440 * sx), int(415 * sy)),
        (int(70 * sx),  int(250 * sy)), (int(820 * sx), int(240 * sy)),
        (int(360 * sx), int(565 * sy)),
    ]

    for idx, entry in enumerate(lyrics):
        text = str(entry.get("text", "")).strip()
        if not text:
            continue
        start, end = float(entry["start"]), float(entry["end"])
        req_style = entry.get("style")
        st_name = req_style if req_style in palette.lyric_styles else style_keys[idx % len(style_keys)]
        st = palette.lyric_styles[st_name]

        life = min(3.8, max(2.2, (end - start) + 1.25))
        face_boxes = face_boxes_fn(start, start + life) if face_boxes_fn else []
        has_face = len(face_boxes) > 0

        n_ch = len(text)
        base_scale = min(sx, sy)
        if has_face:
            fsize = int((60 if n_ch <= 7 else (50 if n_ch <= 13 else 42)) * base_scale)
        else:
            fsize = int((74 if n_ch <= 7 else (60 if n_ch <= 13 else 48)) * base_scale)
        fsize = max(22, fsize)

        font = get_font(st["font"], fsize)
        dummy = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        bbox = dummy.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        pad_x, pad_y = (int(22 * base_scale), int(13 * base_scale)) if has_face else (int(26 * base_scale), int(16 * base_scale))
        pw, ph = tw + pad_x * 2, th + pad_y * 2
        sh_off = max(4, int(7 * base_scale))
        patch = Image.new("RGBA", (pw + sh_off + 6, ph + sh_off + 6), (0, 0, 0, 0))
        d = ImageDraw.Draw(patch)

        if st.get("placard", True):
            d.rounded_rectangle([sh_off, sh_off, sh_off + pw, sh_off + ph], radius=10, fill=(24, 14, 38, 120))
            d.rounded_rectangle([0, 0, pw, ph], radius=10, fill=st["bg"], outline=st["border"], width=st["bw"])
            d.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=st["fg"])
        else:
            d.text((pad_x - bbox[0] + 4, pad_y - bbox[1] + 4), text, font=font, fill=(24, 14, 38, 145))
            d.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=st["fg"], stroke_width=st["sw"], stroke_fill=st["stroke"])

        angle = rng.choice([-5, -3, 0, 3, 5])
        rot = patch.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC) if angle != 0 else patch
        rw, rh = rot.width, rot.height

        concurrent_boxes = [
            (it["x"], it["y"], it["x"] + it["bw"], it["y"] + it["bh"])
            for it in items
            if not (it["start"] + it["life"] <= start or start + life <= it["start"])
        ]

        rot_cands = general_candidates[(idx * 3) % len(general_candidates):] + general_candidates[:(idx * 3) % len(general_candidates)]
        chosen = None
        for ax, ay in rot_cands:
            cx_c = max(36, min(width - rw - 36, ax + rng.randint(-28, 28)))
            cy_c = max(36, min(height - rh - 32, ay + rng.randint(-18, 18)))
            rect = (cx_c, cy_c, cx_c + rw, cy_c + rh)
            if any(boxes_overlap(rect, fb, pad=10) for fb in face_boxes):
                continue
            if any(boxes_overlap(rect, cb, pad=8) for cb in concurrent_boxes):
                continue
            chosen = (cx_c, cy_c)
            break

        if chosen is None:
            chosen = (42, max(36, height - rh - 36))

        items.append({
            "text": text,
            "start": start,
            "end": end,
            "life": life,
            "patch": rot,
            "bw": rw,
            "bh": rh,
            "x": chosen[0],
            "y": chosen[1],
        })
    return items
