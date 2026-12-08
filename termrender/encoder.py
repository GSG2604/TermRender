"""Delta encoder: compares against what is on screen and emits only changes.

Like curses' refresh: per changed cell, jump with CUP or rewrite a short gap
of unchanged cells when that is cheaper; SGR is emitted only on color change.
Emission is written in a single place inside the loop (a helper function
call per cell was ~50x slower in numba).
"""
import numpy as np
from numba import njit, prange

ESC = 27
LBR = 91  # '['
SEMI = 59
CH_M = 109
CH_H = 72
CH_C = 67
SPAN = 8  # budget picks whole spans of this many cells per row, not loose cells


@njit(cache=True, nogil=True)
def _put_int(out, n, v):
    if v >= 1000:
        out[n] = 48 + (v // 1000) % 10
        n += 1
    if v >= 100:
        out[n] = 48 + (v // 100) % 10
        n += 1
    if v >= 10:
        out[n] = 48 + (v // 10) % 10
        n += 1
    out[n] = 48 + v % 10
    return n + 1


def _dec_table():
    t = np.zeros((256, 4), np.uint8)  # digits..., length in column 3
    for v in range(256):
        s = str(v).encode()
        t[v, : len(s)] = list(s)
        t[v, 3] = len(s)
    return t


DEC = _dec_table()


@njit(cache=True, nogil=True)
def _put_byte(out, n, v):
    ln = DEC[v, 3]
    for j in range(ln):
        out[n + j] = DEC[v, j]
    return n + ln


@njit(cache=True, nogil=True)
def _put_color(out, n, base, mode, c0, c1, c2):
    out[n] = 48 + base // 10  # '3' or '4'
    out[n + 1] = 56           # '8'
    out[n + 2] = SEMI
    n += 3
    if mode == 2:
        out[n] = 50  # '2'
        out[n + 1] = SEMI
        n = _put_byte(out, n + 2, c0)
        out[n] = SEMI
        n = _put_byte(out, n + 1, c1)
        out[n] = SEMI
        n = _put_byte(out, n + 1, c2)
    else:
        out[n] = 53  # '5'
        out[n + 1] = SEMI
        n = _put_byte(out, n + 2, c0)
    return n


def _palette256():
    lv = [0, 95, 135, 175, 215, 255]
    pal = np.zeros((256, 3), np.int32)
    base = [(0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128), (128, 0, 128),
            (0, 128, 128), (192, 192, 192), (128, 128, 128), (255, 0, 0), (0, 255, 0),
            (255, 255, 0), (0, 0, 255), (255, 0, 255), (0, 255, 255), (255, 255, 255)]
    pal[:16] = base
    i = 16
    for r in range(6):
        for g in range(6):
            for b in range(6):
                pal[i] = (lv[r], lv[g], lv[b])
                i += 1
    for k in range(24):
        pal[232 + k] = 8 + 10 * k
    return pal


PAL256 = _palette256()


@njit(parallel=True, cache=True, nogil=True)
def _scores(gi, fg, bg, pg, pfg, pbg, mode, dual, thr, space, cov, ages, age_w, out, blocks, use_blocks, send, rowcnt,
            mark):
    """How much each cell differs from what is on screen (0 = nothing to send).

    Glyph change: 128 + ink difference (up to 255; 255 for never-drawn cells),
    plus the color change (max channel difference). Pending cells get
    age * age_w extra so nothing waits forever. Returns the number of changed cells.

    use_blocks: blocks[r, c // 32] bit c % 32 = 0 says the converter left that cell as it was last frame (the GPU
    knows it); with nothing pending from before, its score is 0 again and it is not compared at all.
    """
    rows, cols = gi.shape
    nchg = 0
    nb = (cols + 31) // 32
    for r in prange(rows):
        rc = 0
        for blk in range(nb):
            c0 = blk * 32
            c1 = min(cols, c0 + 32)
            word = np.uint32(0xFFFFFFFF)
            if use_blocks:
                word = np.uint32(blocks[r, blk])
                if word == 0:
                    for c in range(c0, c1):
                        out[r, c] = 0
                        if mark:
                            send[r, c] = False
                    continue
            every = word == np.uint32(0xFFFFFFFF)
            for c in range(c0, c1):
                if not every and not (word >> np.uint32(c - c0)) & np.uint32(1):
                    out[r, c] = 0
                    if mark:
                        send[r, c] = False
                    continue
                g = gi[r, c]
                p = pg[r, c]
                s = 0
                if p < 0:
                    s = 255
                else:
                    if g != p:
                        s = 128 + int(abs(cov[g] - cov[p]) * 127.0)
                    if mode > 0 and (dual or g != space or p != space):
                        d = 0
                        if mode == 2:
                            for k in range(3):
                                x = abs(np.int32(fg[r, c, k]) - np.int32(pfg[r, c, k]))
                                if x > d:
                                    d = x
                                if dual:
                                    x = abs(np.int32(bg[r, c, k]) - np.int32(pbg[r, c, k]))
                                    if x > d:
                                        d = x
                            if d <= thr:
                                d = 0
                        else:
                            a = fg[r, c, 0]
                            b = pfg[r, c, 0]
                            if a != b:
                                for k in range(3):
                                    x = abs(PAL256[a, k] - PAL256[b, k])
                                    if x > d:
                                        d = x
                                if d == 0:
                                    d = 1
                            if dual:
                                a = bg[r, c, 0]
                                b = pbg[r, c, 0]
                                if a != b:
                                    for k in range(3):
                                        x = abs(PAL256[a, k] - PAL256[b, k])
                                        if x > d:
                                            d = x
                                    if d == 0:
                                        d = 1
                        if g == p and not dual and g == space:
                            d = 0
                        s += d
                if s > 0:
                    s += min(ages[r, c], 1000) * age_w
                    nchg += 1
                    rc += 1
                out[r, c] = s
                if mark:
                    send[r, c] = s > 0
        if mark:
            rowcnt[r] = rc
    return nchg


NO_SEND = np.zeros((1, 1), np.uint8)
NO_ROWCNT = np.zeros(1, np.int32)


def change_scores(gi, fg, bg, pg, pfg, pbg, mode, dual, thr, space, cov, ages, age_w, out, blocks, use_blocks):
    """How much each cell differs from what is on screen; see _scores."""
    return _scores(gi, fg, bg, pg, pfg, pbg, mode, dual, thr, space, cov, ages, age_w, out, blocks, use_blocks,
                   NO_SEND, NO_ROWCNT, False)


def change_scores_send(gi, fg, bg, pg, pfg, pbg, mode, dual, thr, space, cov, ages, age_w, out, blocks, use_blocks,
                       send, rowcnt):
    """change_scores that also marks send (score > 0, as select_send with no budget) and counts the changed cells
    of each row in rowcnt, in the same pass: no second pass over every cell, and the encoder skips empty rows."""
    return _scores(gi, fg, bg, pg, pfg, pbg, mode, dual, thr, space, cov, ages, age_w, out, blocks, use_blocks,
                   send, rowcnt, True)


@njit(cache=True, nogil=True)
def _put3(out, n, v):
    """0-255 in decimal: always 3 stores (the table pads with zeros) and moves on only the digits; what
    is past them is overwritten by what comes next. Needs 3 bytes of room (rows have plenty)."""
    out[n] = DEC[v, 0]
    out[n + 1] = DEC[v, 1]
    out[n + 2] = DEC[v, 2]
    return n + DEC[v, 3]


@njit(cache=True, nogil=True)
def _put_rgb(out, n, base, c0, c1, c2):
    """base;2;r;g;b (base 38 = text, 48 = background) with fixed stores, no loops."""
    out[n] = 48 + base // 10  # '3' or '4'
    out[n + 1] = 56           # '8'
    out[n + 2] = SEMI
    out[n + 3] = 50           # '2'
    out[n + 4] = SEMI
    n = _put3(out, n + 5, c0)
    out[n] = SEMI
    n = _put3(out, n + 1, c1)
    out[n] = SEMI
    return _put3(out, n + 1, c2)


@njit(cache=True, nogil=True)
def _encode_row(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen,
                offr, offc, gap_max, out, r, n):
    """Row r of the frame, written into out from byte n (colors start unknown, so each
    row is self-contained). Returns (end byte, cells sent).

    Updates pg/pfg/pbg (what is on screen) only for the cells sent; the rest
    stay pending for the next frames.

    Same bytes as before (tests/test_encoder_equal.py), written faster: numbers and glyphs with fixed
    stores instead of short loops, and the cell being sent emitted from its new values instead of
    reading back what was just stored.
    """
    rows, cols = gi.shape
    s0 = -1
    s1 = -1
    s2 = -1
    s3 = -1
    s4 = -1
    s5 = -1
    changed = 0
    cur = -1
    for c in range(cols):
        if not send[r, c]:
            continue
        g = gi[r, c]
        changed += 1
        n0 = np.int32(fg[r, c, 0])
        n1 = np.int32(fg[r, c, 1])
        n2 = np.int32(fg[r, c, 2])
        n3 = np.int32(bg[r, c, 0])
        n4 = np.int32(bg[r, c, 1])
        n5 = np.int32(bg[r, c, 2])
        pg[r, c] = g
        pfg[r, c, 0] = n0
        pfg[r, c, 1] = n1
        pfg[r, c, 2] = n2
        pbg[r, c, 0] = n3
        pbg[r, c, 1] = n4
        pbg[r, c, 2] = n5

        # Where to start writing: continue, rewrite a short gap, or jump.
        start = c
        if cur != c:
            gap_ok = cur >= 0 and c - cur <= gap_max
            if gap_ok:
                for k in range(cur, c):
                    if pg[r, k] < 0:  # never drawn: nothing valid to rewrite
                        gap_ok = False
                        break
            if gap_ok:
                start = cur
            elif cur >= 0:
                # same row: relative move forward (ESC[nC) is shorter than CUP
                out[n] = ESC
                out[n + 1] = LBR
                n = _put_int(out, n + 2, c - cur)
                out[n] = CH_C
                n += 1
            else:
                out[n] = ESC
                out[n + 1] = LBR
                n = _put_int(out, n + 2, offr + r + 1)
                out[n] = SEMI
                n = _put_int(out, n + 1, offc + c + 1)
                out[n] = CH_H
                n += 1

        for k in range(start, c + 1):
            if k == c:  # the cell being sent: its new values (already stored)
                gk = g
                f0 = n0
                f1 = n1
                f2 = n2
                b0 = n3
                b1 = n4
                b2 = n5
            else:       # a gap cell rewritten as it is on screen
                gk = pg[r, k]
                f0 = np.int32(pfg[r, k, 0])
                f1 = np.int32(pfg[r, k, 1])
                f2 = np.int32(pfg[r, k, 2])
                b0 = np.int32(pbg[r, k, 0])
                b1 = np.int32(pbg[r, k, 1])
                b2 = np.int32(pbg[r, k, 2])
            if mode > 0 and (dual or gk != space):
                needf = f0 != s0 or f1 != s1 or f2 != s2
                needb = dual and (b0 != s3 or b1 != s4 or b2 != s5)
                if needf or needb:
                    out[n] = ESC
                    out[n + 1] = LBR
                    n += 2
                    if needf:
                        if mode == 2:
                            n = _put_rgb(out, n, 38, f0, f1, f2)
                        else:
                            n = _put_color(out, n, 38, mode, f0, f1, f2)
                        s0 = f0
                        s1 = f1
                        s2 = f2
                    if needb:
                        if needf:
                            out[n] = SEMI
                            n += 1
                        if mode == 2:
                            n = _put_rgb(out, n, 48, b0, b1, b2)
                        else:
                            n = _put_color(out, n, 48, mode, b0, b1, b2)
                        s3 = b0
                        s4 = b1
                        s5 = b2
                    out[n] = CH_M
                    n += 1
            # the glyph's UTF-8: 4 fixed stores, move on by its length
            out[n] = utf8[gk, 0]
            out[n + 1] = utf8[gk, 1]
            out[n + 2] = utf8[gk, 2]
            out[n + 3] = utf8[gk, 3]
            n += ulen[gk]
        cur = c + 1
    return n, changed


@njit(parallel=True, cache=True, nogil=True)
def _encode_rows(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen,
                 offr, offc, gap_max, scratch, rowcap, lens, sent):
    rows = gi.shape[0]
    for r in prange(rows):
        start = r * rowcap
        end, ch = _encode_row(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen,
                              offr, offc, gap_max, scratch, r, start)
        lens[r] = end - start
        sent[r] = ch


@njit(parallel=True, cache=True, nogil=True)
def _encode_blocks(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen,
                   offr, offc, gap_max, scratch, rowcap, starts, rowcnt, ends, sent):
    """Rows in bands (band b = rows starts[b] .. starts[b + 1]), one after another inside each band: every band is
    contiguous text that can go to the terminal as it is (no copy to join the rows). Rows with rowcnt 0 have
    nothing to send and are not looked at."""
    nblocks = starts.shape[0] - 1
    for b in prange(nblocks):
        r0 = starts[b]
        r1 = starts[b + 1]
        n = r0 * rowcap
        s = 0
        for r in range(r0, r1):
            if rowcnt[r] == 0:
                continue
            n, ch = _encode_row(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen,
                                offr, offc, gap_max, scratch, r, n)
            s += ch
        ends[b] = n
        sent[b] = s


NBLOCKS = 16  # bands of rows per frame: enough for the threads to share, few writes for the terminal


def bands(rowcnt, nb):
    """Row starts of nb contiguous bands with about the same work each (changed cells, and a little per row):
    a game changes the middle of the screen, and bands of equal rows left most threads idle."""
    rows = rowcnt.shape[0]
    w = np.cumsum(rowcnt.astype(np.int64) * 16 + 1)
    starts = np.searchsorted(w, w[-1] * np.arange(1, nb) / nb, side="left") + 1
    return np.concatenate(([0], np.minimum(starts, rows), [rows])).astype(np.int64)


def encode_parts(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen, offr, offc, gap_max, scratch,
                 rowcnt=None):
    """Like encode(), but the text stays in scratch (rows * (cols * 64 + 64) bytes) as up to NBLOCKS contiguous
    pieces, in order: returns ([(start, end)], bytes, cells sent). Joining the rows copied the whole text
    byte by byte (20 ms for 34 MB): who writes the pieces one after another does not need it.
    rowcnt: cells to send in each row (0 = skip the row); None = look at every row."""
    rows, cols = gi.shape
    rowcap = cols * 64 + 64
    nb = min(NBLOCKS, max(1, rows))
    if rowcnt is None:
        rowcnt = np.ones(rows, np.int32)
    starts = bands(rowcnt, nb)
    ends = np.zeros(nb, np.int64)
    sent = np.zeros(nb, np.int64)
    _encode_blocks(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen, offr, offc, gap_max,
                   scratch, rowcap, starts, rowcnt, ends, sent)
    spans = [(int(starts[b]) * rowcap, int(ends[b])) for b in range(nb) if ends[b] > starts[b] * rowcap]
    return spans, sum(e - s for s, e in spans), int(sent.sum())


@njit(parallel=True, cache=True, nogil=True)
def _join_rows(scratch, rowcap, lens, out):
    rows = lens.shape[0]
    offs = np.empty(rows + 1, np.int64)
    offs[0] = 0
    for r in range(rows):
        offs[r + 1] = offs[r] + lens[r]
    for r in prange(rows):
        o = offs[r]
        s = r * rowcap
        for i in range(lens[r]):
            out[o + i] = scratch[s + i]
    return offs[rows]


_scratch = {}


def encode(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen, offr, offc, gap_max, out, cache=None):
    """Emits the cells marked in send. Returns (bytes written, cells sent).

    Updates pg/pfg/pbg (what is on screen) only for the cells sent; the rest
    stay pending for the next frames. Rows are encoded in parallel.
    """
    rows, cols = gi.shape
    rowcap = cols * 64 + 64
    key = (rows, cols)
    cache = _scratch if cache is None else cache  # one per renderer: two may encode at once
    bufs = cache.get(key)
    if bufs is None:
        cache.clear()
        bufs = (np.empty(rows * rowcap, np.uint8), np.zeros(rows, np.int64), np.zeros(rows, np.int64))
        cache[key] = bufs
    scratch, lens, sent = bufs
    _encode_rows(gi, fg, bg, pg, pfg, pbg, send, mode, dual, space, utf8, ulen,
                 offr, offc, gap_max, scratch, rowcap, lens, sent)
    n = _join_rows(scratch, rowcap, lens, out)
    return int(n), int(sent.sum())


def select_send(sc, send, budget_cells=None, span=SPAN):
    """Marks in send the cells to emit this frame.

    budget_cells None: every changed cell. Otherwise whole spans (span cells of a
    row) are taken by their highest score until about budget_cells changed cells,
    so what goes out is contiguous runs instead of scattered cells (fewer cursor
    jumps, and the terminal gets longer runs to parse).
    """
    if budget_cells is None:
        np.greater(sc, 0, out=send)
        return
    rows, cols = sc.shape
    pad = (-cols) % span
    s = np.pad(sc, ((0, 0), (0, pad))) if pad else sc
    blocks = s.reshape(rows, -1, span)
    smax = blocks.max(-1).ravel()
    scnt = (blocks > 0).sum(-1).ravel()
    nz = np.flatnonzero(smax)
    order = nz[np.argsort(-smax[nz], kind="stable")]
    cum = np.cumsum(scnt[order])
    take = order[: max(1, int(np.searchsorted(cum, budget_cells, side="right")))]
    sel = np.zeros(smax.size, np.bool_)
    sel[take] = True
    mask = np.repeat(sel.reshape(rows, -1), span, axis=1)[:, :cols]
    send[:] = (sc > 0) & mask


def warmup():
    gi = np.zeros((2, 2), np.int32)
    fg = np.zeros((2, 2, 3), np.uint8)
    utf8 = np.full((1, 4), 32, np.uint8)
    ulen = np.ones(1, np.int32)
    out = np.zeros(1024, np.uint8)
    pg = np.full((2, 2), -1, np.int32)
    sc = np.zeros((2, 2), np.int32)
    cov = np.zeros(1, np.float32)
    change_scores(gi, fg, fg, pg, fg, fg, 2, True, 4, 0, cov, sc, 32, sc, np.zeros((2, 1), np.uint32), False)
    send = np.ones((2, 2), np.uint8)
    encode(gi, fg, fg.copy(), pg, fg.copy(), fg.copy(), send, 2, True, 0,
           utf8, ulen, 0, 0, 4, out)
