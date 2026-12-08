"""Frames -> ANSI text, only what changed since the previous frame."""
import time
from collections import namedtuple

import cv2
import numpy as np

from .config import LIGHT_THREADS
from .cpu import make_backend, use_threads
from .encoder import change_scores, change_scores_send, encode, encode_parts, select_send
from .settings import COLORS, Settings

AGE_W = 32  # score bonus per frame a pending cell has waited
# first guess of bytes per sent cell, by (color mode, dual); refined as frames go out
BPC_GUESS = {(0, False): 6.0, (1, False): 14.0, (1, True): 24.0, (2, False): 22.0, (2, True): 40.0}
BEGIN, END = b"\x1b[?2026h\x1b[0m", b"\x1b[0m\x1b[?2026l"  # synchronized update
CHANNELS = {"rgb": 3, "bgr": 3, "rgba": 4, "bgra": 4, "gray": 1}
# what forces: another alphabet / another layout / converting everything again
ATLAS_KEYS = ("charset", "dual", "color", "glyphs")
LAYOUT_KEYS = ("scale", "cell_aspect", "native", "fit")
FULL_KEYS = ("color", "quant", "contrast", "gamma", "boost", "invert", "dither")


class Grid:
    """Cells of one layout and what the terminal shows in them."""

    def __init__(self, rows, cols, top, left):
        self.rows, self.cols, self.top, self.left = rows, cols, top, left
        self.pg = np.full((rows, cols), -1, np.int32)
        self.pfg = np.zeros((rows, cols, 3), np.uint8)
        self.pbg = np.zeros((rows, cols, 3), np.uint8)
        self.scores = np.zeros((rows, cols), np.int32)
        self.send = np.zeros((rows, cols), np.uint8)
        self.rowcnt = np.zeros(rows, np.int32)  # cells to send in each row (the encoder skips rows with 0)
        self.ages = np.zeros((rows, cols), np.int32)
        self.aged = False  # some cell is waiting
        self.out = np.empty(rows * cols * 64 + 4096, np.uint8)
        # encode(view=True) hands out the text where it was made (pieces of these, Parts), not a copy: it takes
        # turns among them so that the frame still being written is not overwritten (Stream keeps at most 2 in
        # use; the 3rd is a margin). Made on first use; Windows only backs with memory the bytes really written.
        self.scratch = [None, None, None]
        self.ring_i = 0
        self.cache = {}


NO_BLOCKS = np.zeros((1, 1), np.uint32)
USE_GPU_BLOCKS = True  # compare only the cells the GPU converted again (tests/test_blocks.py checks it changes nothing)


class Parts:
    """A frame's text as pieces in order, written one after another (joining them was a full copy).
    len() is the bytes; bytes() joins them (for who wants one block)."""
    __slots__ = ("parts", "n")

    def __init__(self, parts):
        self.parts = parts
        self.n = sum(len(p) for p in parts)

    def __len__(self):
        return self.n

    def __bytes__(self):
        return b"".join(bytes(p) for p in self.parts)


# a copy of termrender.ui's Overlay inside its box: premultiplied RGB, inverse alpha, and both packed in one
# uint per pixel for the card (Renderer.set_overlay)
OverlaySnap = namedtuple("OverlaySnap", "id size box pre inv packed")


class StaleFrame(Exception):
    """A SharedTexture already given back to its owner, with no copy of ours left (e.g. redrawn after
    changing to the CPU): nothing to draw from; the next frame will come."""


class Cells:
    """A converted frame, waiting to be encoded."""
    __slots__ = ("grid", "atlas", "mode", "dual", "gi", "fg", "bg", "full", "clear", "thr", "gap", "budget",
                 "converted", "ms", "blocks")


class Renderer:
    """cols x rows: terminal cells it may use, from cell (top, left) counting from 0.

    render() does everything. convert() and encode() are its two halves, for who wants to run them in
    different threads (see Stream); convert() is called by one thread, encode() by one thread, in order.
    """

    def __init__(self, cols, rows, settings=None, *, top=0, left=0, backend="auto", font=None, **overrides):
        self.settings = settings if settings is not None else Settings()
        if overrides:
            unknown = set(overrides) - set(self.settings.as_dict())
            if unknown:
                raise TypeError(f"unknown settings: {', '.join(sorted(unknown))}")
            self.settings.update(overrides)
        self._font = font
        self._auto = backend == "auto"
        self.backend = make_backend(backend, font, self._prefer()) if isinstance(backend, str) else backend
        self.stats = {}        # last frame: ms per stage, bytes, shares of the cells
        self.pending = 0       # changed cells that did not fit in the budget
        self._bpc = {}         # bytes per sent cell
        self._applied = None
        self._grid = None
        self._src = None
        self._area = None
        self._full = True
        self._clear = None     # area to blank before the next frame (a new layout)
        self.resize(cols, rows, top, left)

    def _prefer(self):
        """The card that suits the alphabet best (see gpu.py)."""
        return "big" if self.settings.charset == "ascii" else "small"

    def use_backend(self, name):
        """Who converts: "cpu", "gpu" or "auto". Not while convert() is running in another thread."""
        new = make_backend(name, self._font, self._prefer())
        self._auto = name == "auto"
        self.backend.close()
        self.backend = new
        self._applied = self._src = None

    # ---- geometry
    def resize(self, cols, rows, top=0, left=0):
        """Another area of the terminal. The new one is blanked; what it leaves uncovered is the program's.
        Who gives frames already at the target size calls target() again after this."""
        area = (max(1, int(cols)), max(1, int(rows)), max(0, int(top)), max(0, int(left)))
        if area != self._area:
            self._area = area
            self._grid, self._src = None, None

    def invalidate(self):
        """The terminal may have lost what it showed: send everything in the next frame."""
        self._full = True

    @property
    def grid(self):
        """(cols, rows, top, left) really used, or None before the first frame."""
        g = self._grid
        return g and (g.cols, g.rows, g.top, g.left)

    def target(self, src_w, src_h):
        """Pixels (width, height) a frame of that size ends up with. Who makes the frames can give them
        already at this size (and draw its own interface there, sharp) to save the scaling."""
        self._prepare(src_w, src_h)
        sw, sh = self.backend.sample
        return self._grid.cols * sw, self._grid.rows * sh

    def cell_to_frame(self, col, row, width, height):
        """Terminal cell -> point of a width x height frame (center of the cell), or None outside."""
        g = self._grid
        if g is None or not (0 <= col - g.left < g.cols and 0 <= row - g.top < g.rows):
            return None
        return (col - g.left + 0.5) * width / g.cols, (row - g.top + 0.5) * height / g.rows

    def _layout(self, w, h):
        st = self.settings
        acols, arows, top, left = self._area
        cols, rows = max(1, int(acols * st.scale)), max(1, int(arows * st.scale))
        if st.fit == "contain":
            sw, sh = self.backend.sample
            if st.native:
                cols, rows = max(1, min(cols, w // sw)), max(1, min(rows, h // sh))
            aspect = w / max(1, h)
            avail_c, avail_r = cols, rows
            rows = max(1, round(cols / aspect / st.cell_aspect))
            if rows > avail_r:
                rows = avail_r
                cols = max(1, min(avail_c, round(rows * aspect * st.cell_aspect)))
        return rows, cols, top + (arows - rows) // 2, left + (acols - cols) // 2

    def _prepare(self, w, h):
        """Brings alphabet, grid and flags up to date with the settings and the frame's size."""
        now = self.settings.as_dict()
        old = self._applied
        if now != old:
            self.settings.check()
            now = self.settings.as_dict()
            self._applied = now
            changed = {k for k in now if old is None or now[k] != old[k]}
            if self._auto and getattr(self.backend, "choices", 1) > 1 and self.backend.prefer != self._prefer():
                new = make_backend("auto", self._font, self._prefer())
                self.backend.close()
                self.backend = new
                changed = set(now)
            if changed & set(ATLAS_KEYS):
                self.backend.configure(now["charset"], now["dual"] and now["color"] != "mono", now["glyphs"])
                self._src = None
            if changed & set(LAYOUT_KEYS):
                self._src = None
            if changed & set(FULL_KEYS):
                self._full = True
        if self._src != (w, h):
            same = self._src is not None and self._grid is not None
            self._src = (w, h)
            rows, cols, top, left = self._layout(w, h)
            g = self._grid
            if same and (rows, cols, top, left) == (g.rows, g.cols, g.top, g.left):
                return  # frames of another size, but the same picture on screen
            self._grid = Grid(rows, cols, top, left)
            self.backend.reset(rows, cols)
            self._full = True
            self._clear = self._area

    # ---- an interface over the frames
    def set_overlay(self, overlay):
        """termrender.ui's Overlay (ui.layer()), or None: laid over every frame after scaling, by the card's
        scaling shader when there is one (a SharedTexture never comes down to the CPU for it), or by the CPU.
        Takes a copy of its box: call it again when the UI changed (ui.render() returned True), then
        refresh the frame if nothing new is coming."""
        if overlay is None or overlay.box is None:
            self._overlay = None
            return
        y0, y1, x0, x1 = overlay.box
        pre = np.ascontiguousarray(overlay.pre[y0:y1, x0:x1])
        inv = np.ascontiguousarray(overlay.inv[y0:y1, x0:x1])
        p = pre.astype(np.uint32)
        packed = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16) | (inv[..., 0].astype(np.uint32) << 24)
        self._overlay_id = getattr(self, "_overlay_id", 0) + 1
        self._overlay = OverlaySnap(self._overlay_id, overlay.size, (y0, y1, x0, x1), pre, inv,
                                    np.ascontiguousarray(packed))

    # ---- frames
    def convert(self, frame, fmt="rgb", full=False):
        """frame: HxWx3 / HxWx4 / HxW uint8, any size, or a SharedTexture (a picture on the card, BGRA).
        Returns Cells for encode()."""
        if getattr(frame, "is_shared_texture", False):
            fmt = "bgra"
            if not getattr(self.backend, "takes_shared", False):
                try:
                    arr = frame.to_numpy()  # the CPU converts it: read back once
                except OSError as e:
                    raise StaleFrame(str(e)) from None
                frame.done()
                frame = arr
        if fmt not in CHANNELS:
            raise ValueError(f"fmt={fmt!r}: expected one of {tuple(CHANNELS)}")
        t0 = time.perf_counter()
        if not getattr(frame, "is_shared_texture", False):
            frame = np.asarray(frame)
            if (1 if frame.ndim == 2 else frame.shape[2] if frame.ndim == 3 else 0) != CHANNELS[fmt] or frame.dtype != np.uint8:
                raise ValueError(f"a {fmt} frame cannot be {frame.shape} {frame.dtype}")
        h, w = frame.shape[:2]
        try:
            return self._convert(frame, w, h, fmt, full, t0)
        except OSError:
            if self.backend.name == "cpu":
                raise
            self.use_backend("cpu")  # the card was lost
            if getattr(frame, "is_shared_texture", False):
                try:
                    arr = frame.to_numpy()
                except OSError as e:
                    raise StaleFrame(str(e)) from None
                frame.done()
                frame = arr
            return self._convert(frame, w, h, fmt, full, t0)

    def _convert(self, frame, w, h, fmt, full, t0):
        tw, th = self._target_of(w, h)
        img = self.backend.prepare(frame, fmt, (tw, th))
        snap = getattr(self, "_overlay", None)
        if snap is not None and snap.size != (tw, th):
            snap = None  # drawn for another grid: wait for the next one
        if hasattr(self.backend, "set_overlay"):
            self.backend.set_overlay(snap)  # the card lays it while scaling
        elif snap is not None:
            if np.shares_memory(img, frame):
                img = img.copy()  # the caller's frame is not ours to change
            y0, y1, x0, x1 = snap.box
            part = img[y0:y1, x0:x1]
            img[y0:y1, x0:x1] = cv2.add(cv2.multiply(part, snap.inv, scale=1 / 255), snap.pre)
        t1 = time.perf_counter()
        st = self._applied
        c = Cells()
        c.grid, c.atlas = self._grid, self.backend.atlas
        c.mode = COLORS.index(st["color"])
        c.dual = bool(st["dual"] and c.mode != 0)
        c.full = bool(full or self._full)
        c.clear, self._clear, self._full = self._clear, None, False
        c.thr = int(st["thr"]) if c.mode == 2 else 0
        c.gap, c.budget = int(st["gap"]), st["budget"] * 1024
        c.gi, c.fg, c.bg, c.converted = self.backend.convert(img, st, c.mode, c.full)
        c.blocks = getattr(self.backend, "blocks", None)  # GPU: which cells were converted again (a bit each)
        t2 = time.perf_counter()
        c.ms = {"scale": (t1 - t0) * 1000, "convert": (t2 - t1) * 1000}
        for k, v in getattr(self.backend, "times", {}).items():  # GPU: up / wait / unpack of this frame
            c.ms["gpu_" + k] = v
        return c

    def _target_of(self, w, h):
        # a frame that comes at the target size must not be taken for a source of that size. Also right after a
        # settings change (an app drawing its own panel over the picture while the user changes things in it):
        # the layout stays the real source's, and this frame (made for the old target) is scaled to the new one.
        # Taken as a source, it gave a grid with another shape: stretched until the panel closed.
        if self._grid is not None and self._src is not None and self._src != (w, h):
            sw, sh = self.backend.sample
            if (w, h) == (self._grid.cols * sw, self._grid.rows * sh):
                return self.target(*self._src)
        return self.target(w, h)

    def encode(self, c, view=False):
        """Cells -> bytes for the terminal (empty when nothing changed).

        view=True: Parts, the text where it was made (bands of rows in the renderer's own buffers) instead of
        one copy: no joining the rows nor copying the whole text, up to tens of MB a frame. It stays valid
        while no more than 2 newer frames are encoded: for who writes it at once, like Stream with a Terminal."""
        use_threads(LIGHT_THREADS)
        t0 = time.perf_counter()
        g, a = c.grid, c.atlas
        if c.full:
            g.pg.fill(-1)
            g.ages.fill(0)
            g.aged = False
        # only the runs of cells the converter touched, when nothing is pending from before (GPU)
        blocks = c.blocks
        use_blocks = (USE_GPU_BLOCKS and blocks is not None and not c.full and not g.aged and blocks.shape[0] == g.rows
                      and blocks.shape[1] == (g.cols + 31) // 32)
        if not use_blocks:
            blocks = NO_BLOCKS
        # one pass: scores, the cells to send (all changed; a budget picks again below) and changes per row
        nchg = change_scores_send(c.gi, c.fg, c.bg, g.pg, g.pfg, g.pbg, c.mode, c.dual, c.thr, int(a.space), a.cov,
                                  g.ages, AGE_W, g.scores, blocks, use_blocks, g.send, g.rowcnt)
        t1 = time.perf_counter()
        key = (c.mode, c.dual)
        bpc = self._bpc.get(key, BPC_GUESS[key])
        over = c.budget and nchg * bpc > c.budget
        if over:  # a subset of the changed cells: rowcnt stays an upper bound (a row with 0 has none to send)
            select_send(g.scores, g.send, max(1, int(c.budget / bpc)))
        if view:
            g.ring_i = (g.ring_i + 1) % len(g.scratch)
            if g.scratch[g.ring_i] is None:
                g.scratch[g.ring_i] = np.empty(g.rows * (g.cols * 64 + 64), np.uint8)
            scratch = g.scratch[g.ring_i]
            spans, n, sent = encode_parts(c.gi, c.fg, c.bg, g.pg, g.pfg, g.pbg, g.send, c.mode, c.dual,
                                          int(a.space), a.utf8, a.ulen, int(g.top), int(g.left), c.gap, scratch,
                                          g.rowcnt)
        else:
            buf = g.out
            n, sent = encode(c.gi, c.fg, c.bg, g.pg, g.pfg, g.pbg, g.send, c.mode, c.dual, int(a.space), a.utf8,
                             a.ulen, int(g.top), int(g.left), c.gap, buf[len(BEGIN):], g.cache)
        t2 = time.perf_counter()
        self.pending = int(nchg) - sent
        if self.pending or g.aged:
            waiting = (g.scores > 0) & (g.send == 0)
            g.ages += 1
            g.ages *= waiting
            g.aged = self.pending > 0
        if sent:
            self._bpc[key] = bpc * 0.7 + (n / sent) * 0.3
        data = b""
        if view and (n or c.clear):
            # the pieces where they were made, between BEGIN and END: nothing is copied
            mv = memoryview(scratch)
            data = Parts([BEGIN] + ([self._blank(c.clear)] if c.clear else []) + [mv[s:e] for s, e in spans] + [END])
        elif n or c.clear:
            # the text is between BEGIN and END already: a single copy
            end = len(BEGIN) + n
            buf[:len(BEGIN)] = np.frombuffer(BEGIN, np.uint8)
            buf[end:end + len(END)] = np.frombuffer(END, np.uint8)
            data = buf[:end + len(END)].tobytes()
            if c.clear:  # rare (the area changed): a copy is fine
                data = BEGIN + self._blank(c.clear) + data[len(BEGIN):]
        cells = max(1, g.rows * g.cols)
        self.stats = {**c.ms, "full": c.full, "encode": (time.perf_counter() - t0) * 1000,
                      "compare": (t1 - t0) * 1000, "ansi": (t2 - t1) * 1000, "bytes": len(data),
                      "gpu_blocks": bool(use_blocks), "parts": len(data.parts) if hasattr(data, "parts") else 1,
                      "converted": c.converted / cells, "changed": sent / cells, "pending": self.pending / cells}
        return data

    @staticmethod
    def _blank(area):
        """Erases only its own area: the rest of the screen belongs to the program."""
        if not area:
            return b""
        cols, rows, top, left = area
        return b"".join(b"\x1b[%d;%dH\x1b[%dX" % (top + r + 1, left + 1, cols) for r in range(rows))

    def render(self, frame, fmt="rgb", full=False):
        return self.encode(self.convert(frame, fmt, full))
