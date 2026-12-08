"""The encoder against its frozen copy (tests/encoder_ref.py): same bytes, same cells sent, same screen
state afterwards, over many frames in every mode; then how long each takes on a full-size frame.

    run_encoder_test.bat
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from termrender import encoder as new  # noqa: E402  (first: it sets numba's threads)
import encoder_ref as ref  # noqa: E402
from termrender.cpu import use_threads  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(f"  {'OK ' if ok else 'MAL'} {name}{(' - ' + info) if info else ''}")
    if not ok:
        FAILS.append(name)


def glyph_table(rng):
    """Glyphs of 1, 2 and 3 UTF-8 bytes (like ASCII, Latin and the block characters); index 0 = space."""
    chars = [" "] + [chr(c) for c in range(33, 90)] + list("áéíñü¿¡") + [chr(c) for c in range(0x2580, 0x25A0)]
    utf8 = np.zeros((len(chars), 4), np.uint8)
    ulen = np.zeros(len(chars), np.int32)
    for i, ch in enumerate(chars):
        b = ch.encode()
        utf8[i, :len(b)] = list(b)
        ulen[i] = len(b)
    return utf8, ulen


def frame(rng, rows, cols, ng, mode, prev=None, change=0.4):
    """Glyphs and colors with flat regions (so colors repeat and SGR is skipped) and noise."""
    if prev is None or rng.random() < 0.15:
        gi = rng.integers(0, ng, (rows, cols)).astype(np.int32)
        fg = rng.integers(0, 256, (rows, cols, 3)).astype(np.uint8)
        bg = rng.integers(0, 256, (rows, cols, 3)).astype(np.uint8)
        for _ in range(6):  # flat patches
            r0, c0 = rng.integers(0, rows), rng.integers(0, cols)
            r1, c1 = r0 + rng.integers(1, rows), c0 + rng.integers(1, cols)
            fg[r0:r1, c0:c1] = rng.integers(0, 256, 3)
            bg[r0:r1, c0:c1] = rng.integers(0, 256, 3)
            gi[r0:r1, c0:c1] = rng.integers(0, ng)
    else:
        gi, fg, bg = (a.copy() for a in prev)
        m = rng.random((rows, cols)) < change
        gi[m] = rng.integers(0, ng, int(m.sum()))
        fg[m] = rng.integers(0, 256, (int(m.sum()), 3))
        m2 = rng.random((rows, cols)) < change
        bg[m2] = rng.integers(0, 256, (int(m2.sum()), 3))
    if mode == 1:  # 256 colors: the index in channel 0
        fg[..., 1:] = 0
        bg[..., 1:] = 0
    return gi, fg, bg


def send_mask(rng, rows, cols):
    """Runs of cells, scattered cells and short gaps (the gap rewrite), sometimes everything."""
    if rng.random() < 0.1:
        return np.ones((rows, cols), np.uint8)
    s = (rng.random((rows, cols)) < rng.choice([0.05, 0.3, 0.7])).astype(np.uint8)
    for _ in range(rows // 2):
        r, c = rng.integers(0, rows), rng.integers(0, cols)
        s[r, c:c + rng.integers(1, 40)] = 1
    return s


def equality():
    rng = np.random.default_rng(1234)
    utf8, ulen = glyph_table(rng)
    ng, space = len(ulen), 0
    cases = 0
    for rows, cols in ((3, 5), (17, 61), (48, 160)):
        for mode in (0, 1, 2):
            for dual in (False, True):
                for gap in (0, 4):
                    same = True
                    pg = np.full((rows, cols), -1, np.int32)
                    pg[rng.random((rows, cols)) < 0.5] = 1  # some cells already drawn
                    pfg = rng.integers(0, 256, (rows, cols, 3)).astype(np.uint8)
                    pbg = rng.integers(0, 256, (rows, cols, 3)).astype(np.uint8)
                    st_ref = [pg.copy(), pfg.copy(), pbg.copy()]
                    st_new = [pg.copy(), pfg.copy(), pbg.copy()]
                    st_par = [pg.copy(), pfg.copy(), pbg.copy()]
                    scratch = np.zeros(rows * (cols * 64 + 64), np.uint8)
                    out_ref = np.zeros(rows * cols * 64 + 4096, np.uint8)
                    out_new = np.zeros_like(out_ref)
                    prev = None
                    for k in range(12):
                        prev = frame(rng, rows, cols, ng, mode, prev)
                        gi, fg, bg = prev
                        send = send_mask(rng, rows, cols)
                        offr, offc = int(rng.integers(0, 9)), int(rng.integers(0, 9))
                        n1, s1 = ref.encode(gi, fg, bg, *st_ref, send, mode, dual, space, utf8, ulen, offr, offc, gap,
                                            out_ref, {})
                        n2, s2 = new.encode(gi, fg, bg, *st_new, send, mode, dual, space, utf8, ulen, offr, offc, gap,
                                            out_new, {})
                        spans, n3, s3 = new.encode_parts(gi, fg, bg, *st_par, send, mode, dual, space, utf8, ulen, offr,
                                                         offc, gap, scratch)
                        joined = b"".join(bytes(scratch[a:b]) for a, b in spans)
                        ok = (n1 == n2 == n3 and s1 == s2 == s3 and bytes(out_ref[:n1]) == bytes(out_new[:n2]) == joined
                              and all(np.array_equal(a, b) for a, b in zip(st_ref, st_new))
                              and all(np.array_equal(a, b) for a, b in zip(st_ref, st_par)))
                        if not ok and same:
                            a, b = bytes(out_ref[:n1]), bytes(out_new[:n2])
                            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                            print(f"    frame {k}: {n1} vs {n2} bytes, {s1} vs {s2} cells; first difference at {i}: "
                                  f"{a[max(0, i - 20):i + 20]!r} / {b[max(0, i - 20):i + 20]!r}")
                        same &= ok
                        cases += 1
                    check(f"{rows}x{cols} modo {mode} {'2 colores' if dual else '1 color'} hueco {gap}", same)
    print(f"  ({cases} frames comparados)")


def timing():
    rows, cols = 482, 1916  # TermBrowser at the smallest font
    rng = np.random.default_rng(7)
    utf8, ulen = glyph_table(rng)
    print(f"\nTiempos, {cols}x{rows}, 24 bits y 2 colores, ~45 % de celdas cambiadas (mediana de 15):")
    prev = frame(rng, rows, cols, len(ulen), 2)
    prev = frame(rng, rows, cols, len(ulen), 2, prev, 0.45)
    gi, fg, bg = prev
    send = (rng.random((rows, cols)) < 0.45).astype(np.uint8)
    out = np.empty(rows * cols * 64 + 4096, np.uint8)
    use_threads(4)  # what Renderer.encode uses (LIGHT_THREADS)
    res = {}
    scratch = np.empty(rows * (cols * 64 + 64), np.uint8)
    for name, mod in (("antes", ref), ("ahora", new), ("bloques", None)):
        cache = {}
        times = []
        for _ in range(16):
            pg = np.full((rows, cols), 3, np.int32)  # all drawn: the gap rewrite applies
            pfg, pbg = np.zeros((rows, cols, 3), np.uint8), np.zeros((rows, cols, 3), np.uint8)
            t = time.perf_counter()
            if mod is None:  # encode_parts: no join
                _, n, sent = new.encode_parts(gi, fg, bg, pg, pfg, pbg, send, 2, True, 0, utf8, ulen, 0, 0, 4, scratch)
            else:
                n, sent = mod.encode(gi, fg, bg, pg, pfg, pbg, send, 2, True, 0, utf8, ulen, 0, 0, 4, out, cache)
            times.append((time.perf_counter() - t) * 1000)
        times = sorted(times[1:])
        res[name] = times[len(times) // 2]
        print(f"  {name}: {res[name]:.1f} ms  ({n / 1e6:.1f} MB, {sent} celdas, {n / max(1, sent):.1f} bytes/celda)")
    print(f"  -> ahora x{res['antes'] / res['ahora']:.2f}, bloques sin juntar x{res['antes'] / res['bloques']:.2f}")


if __name__ == "__main__":
    print("Igualdad byte a byte con la copia congelada:")
    equality()
    timing()
    print(f"\n{'TODO BIEN' if not FAILS else str(len(FAILS)) + ' FALLOS: ' + ', '.join(FAILS)}")
