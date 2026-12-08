"""Glyph atlas: character masks sampled at the cell sample size.

Text glyphs are rendered from a TTF font; block elements and sextants are
generated procedurally because terminals draw them as exact geometric shapes.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Windows\Fonts\CascadiaMono.ttf"),
    r"C:\Windows\Fonts\consola.ttf",
]

# Sample size (width, height) in pixels per terminal cell, per charset.
SAMPLE_SIZE = {
    "ascii": (4, 8),
    "blocks": (2, 2),    # one pixel per sub-block
    "sextants": (2, 3),
    "braille": (2, 4),
}

ASCII = [chr(c) for c in range(32, 127)]  # index 0 is space

# Block elements as 2x2 grids (rows: top, bottom; cols: left, right).
BLOCKS_2X2 = {
    "\u2580": [[1, 1], [0, 0]],  # upper half
    "\u2584": [[0, 0], [1, 1]],  # lower half
    "\u258c": [[1, 0], [1, 0]],  # left half
    "\u2590": [[0, 1], [0, 1]],  # right half
    "\u2588": [[1, 1], [1, 1]],  # full
    "\u2596": [[0, 0], [1, 0]],
    "\u2597": [[0, 0], [0, 1]],
    "\u2598": [[1, 0], [0, 0]],
    "\u2599": [[1, 0], [1, 1]],
    "\u259a": [[1, 0], [0, 1]],
    "\u259b": [[1, 1], [1, 0]],
    "\u259c": [[1, 1], [0, 1]],
    "\u259d": [[0, 1], [0, 0]],
    "\u259e": [[0, 1], [1, 0]],
    "\u259f": [[0, 1], [1, 1]],
}
SHADES = {"\u2591": 0.25, "\u2592": 0.5, "\u2593": 0.75}


def _sextants():
    """Sextant characters U+1FB00..U+1FB3B as 3x2 grids."""
    out = {}
    for p in range(1, 63):
        if p in (21, 42):  # left/right half already exist as U+258C/U+2590
            continue
        cp = 0x1FB00 + (p - 1) - (p > 21) - (p > 42)
        grid = [[(p >> (r * 2 + c)) & 1 for c in range(2)] for r in range(3)]
        out[chr(cp)] = grid
    return out


def _grid_mask(grid, sw, sh):
    g = np.asarray(grid, np.float32)
    gh, gw = g.shape
    hi = np.kron(g, np.ones((sh, sw), np.float32))  # (gh*sh, gw*sw)
    return hi.reshape(sh, gh, sw, gw).mean(axis=(1, 3)).ravel()


def find_font(path=None):
    for p in ([path] if path else []) + FONT_CANDIDATES:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("No se encontró ninguna fuente monoespaciada")


def _font_masks(chars, sw, sh, font_path):
    font = ImageFont.truetype(font_path, 64)
    asc, desc = font.getmetrics()
    w = int(round(font.getlength("M")))
    h = asc + desc
    masks = []
    for ch in chars:
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((0, 0), ch, fill=255, font=font)
        im = im.resize((sw, sh), Image.Resampling.BOX)
        masks.append(np.asarray(im, np.float32).ravel() / 255.0)
    return masks


class Atlas:
    def __init__(self, chars, masks, sw, sh):
        self.chars = chars
        self.sw, self.sh = sw, sh
        self.M = np.ascontiguousarray(np.stack(masks).astype(np.float32))  # (G, P)
        self.MT = np.ascontiguousarray(self.M.T)  # (P, G) for lum @ MT
        self.mbin = (self.M >= 0.5).astype(np.uint8)
        self.m2half = 0.5 * (self.M * self.M).sum(1)
        self.cov = self.M.mean(1)
        self.max_density = float(self.cov.max()) if len(chars) else 1.0
        self.n1 = self.M.sum(1)
        self.n0 = self.M.shape[1] - self.n1
        self.inv1 = np.where(self.n1 > 0, 1.0 / np.maximum(self.n1, 1e-9), 0).astype(np.float32)
        self.inv0 = np.where(self.n0 > 0, 1.0 / np.maximum(self.n0, 1e-9), 0).astype(np.float32)
        self.space = 0
        self.kind = "glyph"
        g = len(chars)
        self.utf8 = np.zeros((g, 4), np.uint8)
        self.ulen = np.zeros(g, np.int32)
        for i, ch in enumerate(chars):
            b = ch.encode("utf-8")
            self.utf8[i, : len(b)] = list(b)
            self.ulen[i] = len(b)


def _pattern_atlas(charset):
    """Block charsets: glyph index == sub-block bit pattern (bit = row * 2 + col)."""
    sw, sh = SAMPLE_SIZE[charset]
    k = sw * sh
    table = {0: " "}
    if sh == 2:
        for ch, grid in BLOCKS_2X2.items():
            table[sum(grid[r][c] << (r * 2 + c) for r in range(2) for c in range(2))] = ch
    elif sh == 4:
        # Braille dot bits by (row, col): dots 1-3 left column, 4-6 right, 7-8 bottom row.
        dot = {(0, 0): 0x01, (1, 0): 0x02, (2, 0): 0x04, (0, 1): 0x08,
               (1, 1): 0x10, (2, 1): 0x20, (3, 0): 0x40, (3, 1): 0x80}
        for p in range(1, 256):
            table[p] = chr(0x2800 + sum(v for (r, c), v in dot.items() if (p >> (r * 2 + c)) & 1))
    else:
        table[0b010101] = "▌"
        table[0b101010] = "▐"
        table[63] = "█"
        for ch, grid in _sextants().items():
            table[sum(grid[r][c] << (r * 2 + c) for r in range(3) for c in range(2))] = ch
    chars = [table[p] for p in range(1 << k)]
    masks = [np.array([(p >> b) & 1 for b in range(k)], np.float32) for p in range(1 << k)]
    a = Atlas(chars, masks, sw, sh)
    a.kind = "pattern"
    return a


def build_atlas(charset, dual, font_path, chars=None):
    """ascii: glyph atlas matched by masks. blocks/sextants: pattern atlas."""
    if charset != "ascii":
        return _pattern_atlas(charset)
    sw, sh = SAMPLE_SIZE[charset]
    chars = list(chars or ASCII)
    masks = _font_masks(chars, sw, sh, font_path)

    if dual:
        masks = [(m >= 0.5).astype(np.float32) for m in masks]

    # Drop duplicate masks (keep first) and empty non-space glyphs.
    seen = set()
    keep_c, keep_m = [], []
    for i, (ch, m) in enumerate(zip(chars, masks)):
        key = np.round(m, 3).tobytes()
        if key in seen or (ch != " " and m.max() == 0):
            continue
        seen.add(key)
        keep_c.append(ch)
        keep_m.append(m)
    a = Atlas(keep_c, keep_m, sw, sh)
    a.space = keep_c.index(" ") if " " in keep_c else -2  # -1 is "never drawn" for the encoder
    return a
