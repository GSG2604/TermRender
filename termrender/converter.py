"""Image -> glyph indices + quantized colors.

Per frame:
  1. tile_diff: which cells' pixels changed since the last converted frame
     (only those are converted again).
  2a. ASCII (glyph atlas): luminance via LUT (contrast/gamma/invert) + color
      sums gathered straight from the image, one BLAS matmul per chunk against
      the glyph masks, numba argmax.
  2b. Blocks/sextants (pattern atlas): one pixel per sub-block; the bit pattern
      is the glyph index, chosen by the best 2-group split (dual) or a
      mid-range threshold (single).
  3. Colors quantized per converted cell (24-bit: N bits per channel; 256:
     xterm palette via a 32^3 LUT).
"""
import numpy as np
from numba import njit, prange

MODE_MONO, MODE_256, MODE_24 = 0, 1, 2
CHUNK = 16384


@njit(parallel=True, cache=True, nogil=True)
def tile_diff(img, prev, rows, cols, sw, sh, thr, mask):
    """prev holds, per cell, the pixels that cell was last converted from.

    A changed cell gets its tile copied into prev (it is converted this frame),
    so slow fades cannot accumulate unnoticed: the error stays below thr.
    """
    for r in prange(rows):
        y0 = r * sh
        for c in range(cols):
            x0 = c * sw
            ch = False
            for y in range(sh):
                for x in range(sw):
                    for k in range(3):
                        if abs(np.int32(img[y0 + y, x0 + x, k]) - np.int32(prev[y0 + y, x0 + x, k])) > thr:
                            ch = True
                            break
                    if ch:
                        break
                if ch:
                    break
            mask[r * cols + c] = ch
            if ch:
                for y in range(sh):
                    for x in range(sw):
                        for k in range(3):
                            prev[y0 + y, x0 + x, k] = img[y0 + y, x0 + x, k]


@njit(parallel=True, cache=True, nogil=True)
def gather(img, idxs, cols, sw, sh, lut, lum, csum):
    for i in prange(idxs.shape[0]):
        cell = idxs[i]
        y0 = (cell // cols) * sh
        x0 = (cell % cols) * sw
        p = 0
        sr = 0.0
        sg = 0.0
        sb = 0.0
        for y in range(sh):
            for x in range(sw):
                rr = np.int32(img[y0 + y, x0 + x, 0])
                gg = np.int32(img[y0 + y, x0 + x, 1])
                bb = np.int32(img[y0 + y, x0 + x, 2])
                lum[i, p] = lut[(77 * rr + 150 * gg + 29 * bb) >> 8]
                p += 1
                sr += rr
                sg += gg
                sb += bb
        csum[i, 0] = sr
        csum[i, 1] = sg
        csum[i, 2] = sb


@njit(parallel=True, cache=True, nogil=True)
def select_single(s, m2half, sel, off):
    for i in prange(s.shape[0]):
        best = -1e30
        bi = 0
        for g in range(s.shape[1]):
            v = s[i, g] - m2half[g]
            if v > best:
                best = v
                bi = g
        sel[off + i] = bi


@njit(parallel=True, cache=True, nogil=True)
def select_dual(s, lum, inv1, inv0, sel, off):
    for i in prange(s.shape[0]):
        tot = 0.0
        for p in range(lum.shape[1]):
            tot += lum[i, p]
        best = -1e30
        bi = 0
        for g in range(s.shape[1]):
            a = s[i, g]
            d = tot - a
            v = a * a * inv1[g] + d * d * inv0[g]
            if v > best:
                best = v
                bi = g
        sel[off + i] = bi


@njit(parallel=True, cache=True, nogil=True)
def colors_dual(img, idxs, sel, mbin, cols, sw, sh, fg, bg):
    for i in prange(idxs.shape[0]):
        cell = idxs[i]
        y0 = (cell // cols) * sh
        x0 = (cell % cols) * sw
        g = sel[i]
        on0 = 0.0
        on1 = 0.0
        on2 = 0.0
        of0 = 0.0
        of1 = 0.0
        of2 = 0.0
        n1 = 0
        p = 0
        for y in range(sh):
            for x in range(sw):
                rr = img[y0 + y, x0 + x, 0]
                gg = img[y0 + y, x0 + x, 1]
                bb = img[y0 + y, x0 + x, 2]
                if mbin[g, p]:
                    on0 += rr
                    on1 += gg
                    on2 += bb
                    n1 += 1
                else:
                    of0 += rr
                    of1 += gg
                    of2 += bb
                p += 1
        n0 = p - n1
        if n0 > 0:
            bg[i, 0] = of0 / n0
            bg[i, 1] = of1 / n0
            bg[i, 2] = of2 / n0
        if n1 > 0:
            fg[i, 0] = on0 / n1
            fg[i, 1] = on1 / n1
            fg[i, 2] = on2 / n1
        else:
            fg[i, 0] = bg[i, 0]
            fg[i, 1] = bg[i, 1]
            fg[i, 2] = bg[i, 2]
        if n0 == 0:
            bg[i, 0] = fg[i, 0]
            bg[i, 1] = fg[i, 1]
            bg[i, 2] = fg[i, 2]


@njit(cache=True, nogil=True)
def _lum(img, y, x, lut):
    return lut[(77 * np.int32(img[y, x, 0]) + 150 * np.int32(img[y, x, 1]) + 29 * np.int32(img[y, x, 2])) >> 8]


BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   np.float32) + 0.5) / 16.0


@njit(cache=True, nogil=True, inline="always")
def _fit_cell(img, cell, cols, gw, gh, lut, dual, dither):
    """One cell of blocks_fit: returns (pattern, fg r, g, b, bg r, g, b) as floats."""
    k = gw * gh
    y0 = (cell // cols) * gh
    x0 = (cell % cols) * gw
    t0 = 0.0
    t1 = 0.0
    t2 = 0.0
    lmin = 2.0
    lmax = -1.0
    for p in range(k):
        y = y0 + p // gw
        x = x0 + p % gw
        t0 += img[y, x, 0]
        t1 += img[y, x, 1]
        t2 += img[y, x, 2]
        lv = _lum(img, y, x, lut)
        if lv < lmin:
            lmin = lv
        if lv > lmax:
            lmax = lv
    pat = 0
    if dual:
        best = (t0 * t0 + t1 * t1 + t2 * t2) / k
        for q in range(k):
            th = _lum(img, y0 + q // gw, x0 + q % gw, lut)
            if th <= lmin:
                continue
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            n1 = 0
            bits = 0
            for p in range(k):
                y = y0 + p // gw
                x = x0 + p % gw
                if _lum(img, y, x, lut) >= th:
                    s0 += img[y, x, 0]
                    s1 += img[y, x, 1]
                    s2 += img[y, x, 2]
                    n1 += 1
                    bits |= 1 << p
            n0 = k - n1
            o0 = t0 - s0
            o1 = t1 - s1
            o2 = t2 - s2
            v = (s0 * s0 + s1 * s1 + s2 * s2) / n1 + (o0 * o0 + o1 * o1 + o2 * o2) / n0
            if v > best + 1e-3:
                best = v
                pat = bits
        if pat == 0:
            m0 = t0 / k
            m1 = t1 / k
            m2 = t2 / k
            return 0, m0, m1, m2, m0, m1, m2
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        n1 = 0
        for p in range(k):
            if (pat >> p) & 1:
                y = y0 + p // gw
                x = x0 + p % gw
                s0 += img[y, x, 0]
                s1 += img[y, x, 1]
                s2 += img[y, x, 2]
                n1 += 1
        n0 = k - n1
        return pat, s0 / n1, s1 / n1, s2 / n1, (t0 - s0) / n0, (t1 - s1) / n0, (t2 - s2) / n0
    th = (lmin + lmax) * 0.5 if lmax - lmin > 0.1 else -1.0  # uniform: all on
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    n1 = 0
    for p in range(k):
        y = y0 + p // gw
        x = x0 + p % gw
        if dither:
            on = _lum(img, y, x, lut) > BAYER4[y & 3, x & 3]
        else:
            on = _lum(img, y, x, lut) >= th
        if on:
            s0 += img[y, x, 0]
            s1 += img[y, x, 1]
            s2 += img[y, x, 2]
            n1 += 1
            pat |= 1 << p
    if lmax < 0.03 or n1 == 0:
        pat = 0
        n1 = 1
    return pat, s0 / n1, s1 / n1, s2 / n1, 0.0, 0.0, 0.0


@njit(parallel=True, cache=True, nogil=True)
def blocks_fit(img, idxs, cols, gw, gh, lut, dual, dither, sel, fg, bg):
    """One pixel per sub-block. Picks the bit pattern (glyph index) and its colors.

    dual: best 2-group split along luminance (max |S1|^2/n1 + |S0|^2/n0 in RGB).
    single: pixels above mid-range luminance are on; dark ones stay background.
    single + dither: ordered (Bayer 4x4) threshold per pixel, so gray becomes dot
    density; stable between frames, unlike error diffusion.
    """
    for i in prange(idxs.shape[0]):
        pat, f0, f1, f2, b0, b1, b2 = _fit_cell(img, idxs[i], cols, gw, gh, lut, dual, dither)
        sel[i] = pat
        fg[i, 0] = f0
        fg[i, 1] = f1
        fg[i, 2] = f2
        bg[i, 0] = b0
        bg[i, 1] = b1
        bg[i, 2] = b2


@njit(cache=True, nogil=True, inline="always")
def _q8(v, keep, half):
    """float 0..255 -> uint8 truncated like astype, then quantized to the kept bits."""
    if v < 0.0:
        v = 0.0
    elif v > 255.0:
        v = 255.0
    q = np.int32(v)
    if keep != 255:
        q = (q & keep) | half
    return np.uint8(q)


@njit(parallel=True, cache=True, nogil=True)
def blocks_store(img, mask, rows, cols, gw, gh, lut, dual, dither, bits, gi, fgq, bgq):
    """24-bit fast path: fit every cell marked in mask and store glyph + quantized
    colors straight into the converter's arrays (no index list, no numpy passes).
    Returns how many cells were converted."""
    step = 1 << (8 - bits) if bits < 8 else 1
    keep = 256 - step if bits < 8 else 255
    half = step >> 1 if bits < 8 else 0
    n = 0
    for r in prange(rows):
        for c in range(cols):
            cell = r * cols + c
            if not mask[cell]:
                continue
            n += 1
            pat, f0, f1, f2, b0, b1, b2 = _fit_cell(img, cell, cols, gw, gh, lut, dual, dither)
            gi[cell] = pat
            fgq[cell, 0] = _q8(f0, keep, half)
            fgq[cell, 1] = _q8(f1, keep, half)
            fgq[cell, 2] = _q8(f2, keep, half)
            if dual:
                bgq[cell, 0] = _q8(b0, keep, half)
                bgq[cell, 1] = _q8(b1, keep, half)
                bgq[cell, 2] = _q8(b2, keep, half)
    return n


@njit(parallel=True, cache=True, nogil=True)
def glyph_colors_store(img, idxs, sel, csum, mbin, cov, cols, sw, sh, dual, boost, bits, gi, fgq, bgq):
    """After the glyph match of a chunk: colors (same math as colors_dual / the
    single-color mean with boost, float32 like the old arrays), quantize, store."""
    step = 1 << (8 - bits) if bits < 8 else 1
    keep = 256 - step if bits < 8 else 255
    half = step >> 1 if bits < 8 else 0
    P = sw * sh
    inv_p = np.float32(1.0 / P)
    for i in prange(idxs.shape[0]):
        cell = idxs[i]
        g = sel[i]
        gi[cell] = g
        if dual:
            y0 = (cell // cols) * sh
            x0 = (cell % cols) * sw
            on0 = 0.0
            on1 = 0.0
            on2 = 0.0
            of0 = 0.0
            of1 = 0.0
            of2 = 0.0
            n1 = 0
            p = 0
            for y in range(sh):
                for x in range(sw):
                    rr = img[y0 + y, x0 + x, 0]
                    gg = img[y0 + y, x0 + x, 1]
                    bb = img[y0 + y, x0 + x, 2]
                    if mbin[g, p]:
                        on0 += rr
                        on1 += gg
                        on2 += bb
                        n1 += 1
                    else:
                        of0 += rr
                        of1 += gg
                        of2 += bb
                    p += 1
            n0 = p - n1
            b0 = np.float32(0.0)
            b1 = np.float32(0.0)
            b2 = np.float32(0.0)
            if n0 > 0:
                b0 = np.float32(of0 / n0)
                b1 = np.float32(of1 / n0)
                b2 = np.float32(of2 / n0)
            if n1 > 0:
                f0 = np.float32(on0 / n1)
                f1 = np.float32(on1 / n1)
                f2 = np.float32(on2 / n1)
            else:
                f0 = b0
                f1 = b1
                f2 = b2
            if n0 == 0:
                b0 = f0
                b1 = f1
                b2 = f2
            fgq[cell, 0] = _q8(f0, keep, half)
            fgq[cell, 1] = _q8(f1, keep, half)
            fgq[cell, 2] = _q8(f2, keep, half)
            bgq[cell, 0] = _q8(b0, keep, half)
            bgq[cell, 1] = _q8(b1, keep, half)
            bgq[cell, 2] = _q8(b2, keep, half)
        else:
            k = np.float32(1.0)
            if boost > 0:
                cv = cov[g]
                if cv < np.float32(0.1):
                    cv = np.float32(0.1)
                k = np.float32(1.0) + np.float32(boost) * (np.float32(1.0) / cv - np.float32(1.0))
            fgq[cell, 0] = _q8(np.float32(csum[i, 0] * inv_p) * k, keep, half)
            fgq[cell, 1] = _q8(np.float32(csum[i, 1] * inv_p) * k, keep, half)
            fgq[cell, 2] = _q8(np.float32(csum[i, 2] * inv_p) * k, keep, half)


@njit(cache=True, nogil=True)
def lum_histogram(img, step, hist):
    """256-bin luminance histogram of every step-th pixel (for auto levels)."""
    hist[:] = 0
    h, w = img.shape[0], img.shape[1]
    for y in range(0, h, step):
        for x in range(0, w, step):
            v = (77 * np.int32(img[y, x, 0]) + 150 * np.int32(img[y, x, 1]) + 29 * np.int32(img[y, x, 2])) >> 8
            hist[v] += 1


def make_lut(st, mode, lo=0.0, hi=1.0, scale=1.0):
    """Luminance LUT used only to choose glyphs.

    lo/hi: auto levels (stretch the frame's real range to 0..1).
    scale: max ink a glyph can give (ascii single-color), so white maps to the
    densest glyph instead of saturating everything above mid gray.
    """
    v = np.arange(256, dtype=np.float32) / 255.0
    if lo > 0.0 or hi < 1.0:
        v = np.clip((v - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
    if st["contrast"] != 1.0:
        v = np.clip((v - 0.5) * st["contrast"] + 0.5, 0.0, 1.0)
    if st["gamma"] != 1.0:
        v = v ** st["gamma"]
    if st["invert"] and mode == MODE_MONO:
        v = 1.0 - v
    return (v * scale).astype(np.float32)


class Converter:
    """Keeps the last converted result per cell so only changed cells are redone."""

    def __init__(self):
        self.reset(0, 0)

    def reset(self, rows, cols):
        n = rows * cols
        self.rows, self.cols = rows, cols
        self.prev = None
        self.gi = np.zeros(n, np.int32)
        self.mask = np.zeros(n, np.bool_)
        self.fgq = np.zeros((n, 3), np.uint8)
        self.bgq = np.zeros((n, 3), np.uint8)
        self.levels = (0.0, 1.0)  # levels used for the cells currently converted
        self.levels_ema = None
        self.levels_fulls = 0  # full re-conversions caused by auto levels
        self._hist = np.zeros(256, np.int64)

    def _auto_levels(self, img):
        hist = self._hist
        lum_histogram(img, 4, hist)
        cum = np.cumsum(hist)
        total = cum[-1]
        lo = np.searchsorted(cum, total * 0.02) / 255.0
        hi = np.searchsorted(cum, total * 0.98) / 255.0
        if hi - lo < 0.1:  # nearly flat frame: do not amplify noise
            mid = (lo + hi) / 2
            lo, hi = max(0.0, mid - 0.05), min(1.0, mid + 0.05)
        if self.levels_ema is None:
            self.levels_ema = (lo, hi)
        else:
            a = 0.2
            self.levels_ema = (self.levels_ema[0] * (1 - a) + lo * a, self.levels_ema[1] * (1 - a) + hi * a)
        return self.levels_ema

    def run(self, img, atlas, st, mode, full):
        """img: (rows*sh, cols*sw, 3) uint8 RGB.

        Returns (gi (rows,cols), fg (rows,cols,3) u8, bg (rows,cols,3) u8, cells converted).
        Colors are already quantized; in 256 mode the palette index is in channel 0.
        """
        rows, cols = self.rows, self.cols
        sw, sh = atlas.sw, atlas.sh
        n = rows * cols
        # Dual pattern fitting depends only on the brightness order of the
        # sub-pixels, which a level stretch does not change: skip it there, it
        # would only trigger full re-conversions (whole-screen redraws).
        pattern_dual = atlas.kind == "pattern" and st["dual"] and mode != MODE_MONO
        if st.get("levels") and not pattern_dual:
            lo, hi = self._auto_levels(img)
            # Re-convert everything only when the levels moved noticeably.
            if abs(lo - self.levels[0]) > 0.02 or abs(hi - self.levels[1]) > 0.02:
                self.levels = (lo, hi)
                full = True
                self.levels_fulls += 1
        elif self.levels != (0.0, 1.0):
            self.levels = (0.0, 1.0)
            full = True
        full = full or self.prev is None or self.prev.shape != img.shape
        if full:
            self.prev = img.copy()
        else:
            tile_diff(img, self.prev, rows, cols, sw, sh, int(st["tile_thr"]), self.mask)
        dual = st["dual"] and mode != MODE_MONO
        scale = atlas.max_density if (atlas.kind == "glyph" and not dual) else 1.0
        lut = make_lut(st, mode, self.levels[0], self.levels[1], scale)
        sh3 = (rows, cols, 3)
        if atlas.kind == "pattern" and mode == MODE_24:
            # one parallel pass: fit + quantize + store, only where the mask says
            if full:
                self.mask.fill(True)
            m = blocks_store(img, self.mask, rows, cols, sw, sh, lut, dual, bool(st.get("dither", False)),
                             int(st["quant"]), self.gi, self.fgq, self.bgq)
            return self.gi.reshape(rows, cols), self.fgq.reshape(sh3), self.bgq.reshape(sh3), m
        if atlas.kind == "glyph" and mode == MODE_24:
            # chunks with reused buffers: same math as below (BLAS match), no
            # per-frame arrays the size of the whole screen
            idxs = np.arange(n, dtype=np.int64) if full else np.flatnonzero(self.mask)
            m = idxs.shape[0]
            P = sw * sh
            G = atlas.MT.shape[1]
            bufs = getattr(self, "_gbufs", None)
            if bufs is None or bufs[0].shape[1] != P or bufs[2].shape[1] != G:
                bufs = self._gbufs = (np.empty((CHUNK, P), np.float32), np.empty((CHUNK, 3), np.float32),
                                      np.empty((CHUNK, G), np.float32), np.empty(CHUNK, np.int64))
            lum, csum, sc, sel = bufs
            boost = float(st["boost"]) if not dual else 0.0
            for a in range(0, m, CHUNK):
                b = min(m, a + CHUNK)
                k = b - a
                ii = idxs[a:b]
                gather(img, ii, cols, sw, sh, lut, lum[:k], csum[:k])
                np.matmul(lum[:k], atlas.MT, out=sc[:k])
                if dual:
                    select_dual(sc[:k], lum[:k], atlas.inv1, atlas.inv0, sel, 0)
                else:
                    select_single(sc[:k], atlas.m2half, sel, 0)
                glyph_colors_store(img, ii, sel[:k], csum[:k], atlas.mbin, atlas.cov, cols, sw, sh, dual, boost,
                                   int(st["quant"]), self.gi, self.fgq, self.bgq)
            return self.gi.reshape(rows, cols), self.fgq.reshape(sh3), self.bgq.reshape(sh3), m
        idxs = np.arange(n, dtype=np.int64) if full else np.flatnonzero(self.mask)
        m = idxs.shape[0]
        if m and atlas.kind == "pattern":
            sel = np.empty(m, np.int64)
            fg = np.empty((m, 3), np.float32)
            bg = np.empty((m, 3), np.float32)
            blocks_fit(img, idxs, cols, sw, sh, lut, dual, bool(st.get("dither", False)), sel, fg, bg)
            self.gi[idxs] = sel
            if mode != MODE_MONO:
                self.fgq[idxs] = quantize(fg, mode, st["quant"])
                if dual:
                    self.bgq[idxs] = quantize(bg, mode, st["quant"])
        elif m:
            p = sw * sh
            lum = np.empty((m, p), np.float32)
            csum = np.empty((m, 3), np.float32)
            gather(img, idxs, cols, sw, sh, lut, lum, csum)
            sel = np.empty(m, np.int64)
            for a in range(0, m, CHUNK):
                b = min(m, a + CHUNK)
                s = lum[a:b] @ atlas.MT  # (k, G)
                if dual:
                    select_dual(s, lum[a:b], atlas.inv1, atlas.inv0, sel, a)
                else:
                    select_single(s, atlas.m2half, sel, a)
            self.gi[idxs] = sel
            if mode != MODE_MONO:
                if dual:
                    fg = np.empty((m, 3), np.float32)
                    bg = np.empty((m, 3), np.float32)
                    colors_dual(img, idxs, sel, atlas.mbin, cols, sw, sh, fg, bg)
                    self.bgq[idxs] = quantize(bg, mode, st["quant"])
                else:
                    fg = csum * (1.0 / p)
                    boost = st["boost"]
                    if boost > 0:
                        cov = atlas.cov[sel]
                        fg *= (1.0 + boost * (1.0 / np.maximum(cov, 0.1) - 1.0))[:, None]
                self.fgq[idxs] = quantize(fg, mode, st["quant"])
        return self.gi.reshape(rows, cols), self.fgq.reshape(sh3), self.bgq.reshape(sh3), m


_LEVELS = np.array([0, 95, 135, 175, 215, 255], np.float32)


def _to_xterm256(c):
    ci = np.where(c < 48, 0, np.where(c < 115, 1, (c - 35) // 40)).astype(np.int32)
    np.clip(ci, 0, 5, out=ci)
    cube = _LEVELS[ci]
    dc = ((cube - c) ** 2).sum(1)
    gi = np.clip(np.round((c.mean(1) - 8) / 10), 0, 23).astype(np.int32)
    gv = (8 + 10 * gi).astype(np.float32)
    dg = ((gv[:, None] - c) ** 2).sum(1)
    return np.where(dg < dc, 232 + gi, 16 + 36 * ci[:, 0] + 6 * ci[:, 1] + ci[:, 2])


def _xterm_lut():
    v = np.arange(32, dtype=np.float32) * 8 + 4
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    c = np.stack([r.ravel(), g.ravel(), b.ravel()], 1)
    return _to_xterm256(c).astype(np.uint8)


XTERM_LUT = _xterm_lut()  # index: (r>>3)<<10 | (g>>3)<<5 | b>>3


def quantize(c, mode, bits):
    """float colors (m,3) 0..255 -> uint8 (m,3). In 256 mode the palette index is in channel 0."""
    q = np.clip(c, 0, 255).astype(np.uint8)
    if mode == MODE_256:
        qi = q.astype(np.int32) >> 3
        out = np.zeros_like(q)
        out[:, 0] = XTERM_LUT[(qi[:, 0] << 10) | (qi[:, 1] << 5) | qi[:, 2]]
        return out
    if bits < 8:
        step = 1 << (8 - bits)
        q &= np.uint8(256 - step)
        q |= np.uint8(step >> 1)
    return q


def warmup():
    """Compile the numba kernels once (cached on disk afterwards)."""
    from .glyphs import _pattern_atlas
    st = {"contrast": 1.0, "gamma": 1.0, "invert": False, "dual": False, "boost": 0.5,
          "quant": 6, "tile_thr": 6}

    class _A:  # minimal glyph atlas
        kind = "glyph"
        sw, sh = 2, 2
        M = np.eye(2, 4, dtype=np.float32)
        MT = np.ascontiguousarray(M.T)
        m2half = np.ones(2, np.float32)
        inv1 = np.ones(2, np.float32)
        inv0 = np.ones(2, np.float32)
        cov = np.ones(2, np.float32)
        max_density = 1.0
        mbin = M.astype(np.uint8)

    img = np.zeros((4, 4, 3), np.uint8)
    for atlas in (_A(), _pattern_atlas("blocks")):
        for dual in (False, True):
            st["dual"] = dual
            c = Converter()
            c.reset(2, 2)
            c.run(img, atlas, st, MODE_24, True)
            c.run(img, atlas, st, MODE_24, False)
