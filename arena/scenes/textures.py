"""Procedural textures (PIL) for the built-in office scene. Written to assets/textures/generated."""
from __future__ import annotations

import os
import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "assets", "textures", "generated")


def _save(img: Image.Image, name: str) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name + ".png")
    img.convert("RGB").save(path)
    return path


def _noise(w: int, h: int, amp: float, blur: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = Image.fromarray((rng.random((h, w)) * 255).astype(np.uint8))
    if blur:
        n = n.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(n, dtype=np.float32) / 255.0 - 0.5
    return a * amp


def _font(size: int, bold: bool = True):
    names = (["arialbd.ttf", "seguisb.ttf", "DejaVuSans-Bold.ttf"] if bold
             else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _px(meters: float, ppm: int, cap: int = 2048) -> int:
    return int(max(16, min(cap, meters * ppm)))


def wall(name: str = "wall", base_rgb=(232, 228, 218), baseboard_rgb=(90, 84, 78)) -> str:
    """Plaster wall, image top = top of the wall, dark baseboard at the bottom 4%."""
    w, h = 256, 512
    img = np.ones((h, w, 3), np.float32) * np.array(base_rgb, np.float32)
    img += _noise(w, h, 18, 1.5, 1)[..., None]
    bb = int(h * 0.04)
    img[h - bb:, :] = np.array(baseboard_rgb, np.float32)
    img[h - bb - 2:h - bb, :] *= 0.8
    return _save(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), name)


def floor_tiles(name: str, size_m: Tuple[float, float], tile_m: float = 0.6,
                a=(205, 205, 200), b=(185, 186, 182), grout=(120, 120, 118), ppm: int = 96) -> str:
    w, h = _px(size_m[0], ppm), _px(size_m[1], ppm)
    sx, sy = w / size_m[0], h / size_m[1]
    img = Image.new("RGB", (w, h), grout)
    d = ImageDraw.Draw(img)
    nx, ny = int(np.ceil(size_m[0] / tile_m)), int(np.ceil(size_m[1] / tile_m))
    for i in range(nx):
        for j in range(ny):
            c = a if (i + j) % 2 == 0 else b
            x0, y0 = i * tile_m * sx + 1, j * tile_m * sy + 1
            d.rectangle([x0, y0, x0 + tile_m * sx - 2, y0 + tile_m * sy - 2], fill=c)
    arr = np.asarray(img, np.float32) + _noise(w, h, 10, 0.8, 2)[..., None]
    return _save(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), name)


def wood_floor(name: str, size_m: Tuple[float, float], plank_w: float = 0.18,
               base=(150, 104, 66), ppm: int = 96) -> str:
    w, h = _px(size_m[0], ppm), _px(size_m[1], ppm)
    rng = random.Random(3)
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    rows = int(np.ceil(size_m[1] / plank_w))
    ph = h / rows
    for r in range(rows):
        x = -rng.uniform(0, 1.2) * w / size_m[0]
        while x < w:
            L = rng.uniform(0.8, 1.6) * w / size_m[0]
            k = rng.uniform(0.85, 1.12)
            c = tuple(int(v * k) for v in base)
            d.rectangle([x + 1, r * ph + 1, x + L - 1, (r + 1) * ph - 1], fill=c)
            x += L
    arr = np.asarray(img, np.float32)
    grain = _noise(w, h, 22, 0, 4)
    grain = np.asarray(Image.fromarray(((grain + 0.5 * 22) * 5).clip(0, 255).astype(np.uint8))
                       .filter(ImageFilter.BoxBlur(3)).resize((w, h)), np.float32) / 5 - 11
    arr += grain[..., None]
    return _save(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), name)


def carpet(name: str, size_m: Tuple[float, float], base=(78, 92, 118), ppm: int = 64) -> str:
    w, h = _px(size_m[0], ppm), _px(size_m[1], ppm)
    img = np.ones((h, w, 3), np.float32) * np.array(base, np.float32)
    img += _noise(w, h, 40, 0.6, 5)[..., None]
    img += _noise(w, h, 25, 6, 6)[..., None]
    # subtle square pattern every 0.5 m
    step = int(ppm * 0.5)
    img[::step, :] *= 0.85
    img[:, ::step] *= 0.85
    return _save(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), name)


def sign(name: str, title: str, subtitle: str = "", bg=(24, 72, 140), fg=(255, 255, 255),
         size_px: Tuple[int, int] = (640, 320), arrow: Optional[str] = None) -> str:
    """Door / room sign. Image is drawn the right way up (as a person reads it)."""
    w, h = size_px
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    m = int(h * 0.06)
    d.rectangle([m, m, w - m, h - m], outline=fg, width=max(3, h // 40))
    text = title + (f"  {arrow}" if arrow else "")
    size = int(h * (0.42 if subtitle else 0.5))
    big = _font(size)
    while d.textbbox((0, 0), text, font=big)[2] > w * 0.86 and size > 10:   # shrink to fit
        size -= 4
        big = _font(size)
    ssize = int(h * 0.2)
    small = _font(ssize, bold=False)
    while subtitle and d.textbbox((0, 0), subtitle, font=small)[2] > w * 0.86 and ssize > 8:
        ssize -= 2
        small = _font(ssize, bold=False)
    tb = d.textbbox((0, 0), text, font=big)
    ty = h * (0.18 if subtitle else 0.25)
    d.text(((w - (tb[2] - tb[0])) / 2 - tb[0], ty - tb[1] * 0.5), text, font=big, fill=fg)
    if subtitle:
        sb = d.textbbox((0, 0), subtitle, font=small)
        d.text(((w - (sb[2] - sb[0])) / 2 - sb[0], h * 0.66 - sb[1]), subtitle, font=small, fill=fg)
    return _save(img, name)


def whiteboard(name: str, lines, size_px=(800, 450)) -> str:
    w, h = size_px
    img = Image.new("RGB", size_px, (246, 246, 244))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w - 1, h - 1], outline=(160, 160, 165), width=14)
    f = _font(int(h * 0.15), bold=True)
    colors = [(30, 60, 160), (180, 30, 30), (20, 120, 50), (30, 30, 30)]
    for i, line in enumerate(lines):
        d.text((40, 30 + i * h * 0.22), line, font=f, fill=colors[i % len(colors)])
    return _save(img, name)


def solid_noise(name: str, rgb, amp: float = 14, blur: float = 1.0, size=(256, 256)) -> str:
    img = np.ones((size[1], size[0], 3), np.float32) * np.array(rgb, np.float32)
    img += _noise(size[0], size[1], amp, blur, hash(name) % 1000)[..., None]
    return _save(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), name)
