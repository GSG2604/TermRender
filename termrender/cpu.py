"""CPU backend (numpy + numba). A backend turns a prepared frame into glyphs and colors;
everything else (layout, what changed, ANSI) is the same whoever does that work.

A backend has:
    sample                      (width, height) pixels per cell of the current charset
    atlas                       glyphs (utf8, ulen, space, cov)
    configure(charset, dual, glyphs)  another alphabet
    reset(rows, cols)
    prepare(frame, fmt, size)   whatever convert() wants; size = (width, height) of the grid in pixels
    convert(img, st, mode, full) -> (gi, fg, bg, cells converted); the caller only reads the arrays, and
                                they are used again RING - 1 calls later at the earliest
    close()
"""
import threading

import cv2
import numba
import numpy as np

from .config import THREADS
from .converter import Converter
from .converter import warmup as _warm_converter
from .encoder import warmup as _warm_encoder
from .kernels import warmup as _warm_kernels
from .glyphs import build_atlas, find_font

RING = 4  # frames that can be alive at once: converting, waiting, encoding, and one to spare
_local = threading.local()
TO_RGB = {"rgb": None, "bgr": cv2.COLOR_BGR2RGB, "rgba": cv2.COLOR_RGBA2RGB, "bgra": cv2.COLOR_BGRA2RGB,
          "gray": cv2.COLOR_GRAY2RGB}


def use_threads(n=THREADS):
    """numba's thread count is kept per thread: set it once in each one that calls the kernels."""
    if getattr(_local, "n", None) != n:
        numba.set_num_threads(max(1, min(n, numba.config.NUMBA_NUM_THREADS)))
        _local.n = n


class CpuBackend:
    name = "cpu"

    def __init__(self, font=None):
        self._font = font
        self._conv = Converter()
        self.key = None
        self.atlas = None

    @staticmethod
    def warmup():
        use_threads()
        _warm_encoder()
        _warm_converter()
        _warm_kernels()

    def configure(self, charset, dual, glyphs):
        key = (charset, dual, glyphs if charset == "ascii" else None)
        if self.key != key:
            self.atlas = build_atlas(charset, dual, find_font(self._font) if charset == "ascii" else None, glyphs)
            self.key = key

    @property
    def sample(self):
        return self.atlas.sw, self.atlas.sh

    def reset(self, rows, cols):
        self._conv.reset(rows, cols)

    def prepare(self, frame, fmt, size):
        h, w = frame.shape[:2]
        if (w, h) != size:
            shrink = size[0] <= w and size[1] <= h
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        if TO_RGB[fmt] is not None:
            frame = cv2.cvtColor(frame, TO_RGB[fmt])
        return np.ascontiguousarray(frame, dtype=np.uint8)

    def close(self):
        pass

    def convert(self, img, st, mode, full):
        use_threads()
        gi, fg, bg, n = self._conv.run(img, self.atlas, st, mode, full)
        # the converter reuses its arrays for the next frame
        return gi.copy(), fg.copy(), bg.copy(), n


def make_backend(name, font=None, prefer=None):
    """"cpu", "gpu" (OSError if there is none) or "auto": the GPU if it can be used."""
    if name not in ("auto", "cpu", "gpu"):
        raise ValueError(f"backend={name!r}: expected auto, cpu or gpu")
    if name != "cpu":
        try:
            from .gpu import GpuBackend
            return GpuBackend(font, prefer=prefer)
        except (OSError, AttributeError):  # no card, no Direct3D, not Windows
            if name == "gpu":
                raise
    return CpuBackend(font)
