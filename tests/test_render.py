"""Headless: no window, nothing is drawn. Checks the library against WindowAscii's own modules
and reads its text back with a small VT emulator.
    run_tests.bat"""
import importlib
import os
import re
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

import functools  # noqa: E402

import termrender as tr  # noqa: E402

tr.Renderer = functools.partial(tr.Renderer, backend="cpu")  # the GPU has its own test

SEQ = re.compile(rb"\x1b\[(\??)([0-9;]*)([A-Za-z])")
results = []


def check(name, ok, note=""):
    results.append(ok)
    print(("bien " if ok else "MAL  ") + name + (f"  ({note})" if note else ""))


class Screen:
    """Cells by (row, col) -> (glyph, fg, bg)"""

    def __init__(self):
        self.cells = {}

    def feed(self, data):
        r = c = i = 0
        fg = bg = None
        while i < len(data):
            if data[i] == 0x1B:
                m = SEQ.match(data, i)
                assert m, data[i:i + 20]
                p, f = m.group(2), m.group(3)
                if f == b"H":
                    a, b = p.split(b";")
                    r, c = int(a) - 1, int(b) - 1
                elif f == b"C":
                    c += int(p or b"1")
                elif f == b"X":
                    for k in range(int(p)):
                        self.cells.pop((r, c + k), None)
                elif f == b"m" and not m.group(1):
                    v = [int(x) for x in p.split(b";")] if p else [0]
                    k = 0
                    while k < len(v):
                        if v[k] in (38, 48):
                            n = 5 if v[k + 1] == 2 else 3
                            col = tuple(v[k + 2:k + n])
                            fg, bg = (col, bg) if v[k] == 38 else (fg, col)
                            k += n
                        else:
                            if v[k] == 0:
                                fg = bg = None
                            k += 1
                i = m.end()
            else:
                b0 = data[i]
                ln = 1 if b0 < 0x80 else 2 if b0 < 0xE0 else 3 if b0 < 0xF0 else 4
                self.cells[(r, c)] = (data[i:i + ln], fg, bg)
                c += 1
                i += ln


def movie(w, h, n):
    """Moving gradient with a bright block."""
    y, x = np.mgrid[0:h, 0:w]
    for k in range(n):
        f = np.stack([(x * 255 // w + k * 9) % 256, y * 255 // h, (x + y + k * 5) % 256], -1).astype(np.uint8)
        f[h // 4:h // 2, (k * 11) % max(1, w - 20):(k * 11) % max(1, w - 20) + 20] = (255, 240, 20)
        yield f


def against_windowascii():
    folder = os.path.join(os.path.dirname(os.path.dirname(HERE)), "WindowAscii")
    if not os.path.isdir(folder):
        return print("(WindowAscii no está: me salto la comparación)")
    sys.path.insert(0, folder)
    conv, enc, gly = (importlib.import_module(m) for m in ("converter", "encoder", "glyphs"))
    sys.path.remove(folder)
    rows, cols = 40, 100
    for charset in tr.CHARSETS:
        for color in tr.COLORS:
            for dual in (False, True):
                d = dual and color != "mono"
                r = tr.Renderer(cols, rows, charset=charset, color=color, dual=dual, fit="stretch", budget=0)
                atlas = gly.build_atlas(charset, d, gly.find_font(None) if charset == "ascii" else None)
                c = conv.Converter()
                c.reset(rows, cols)
                pg = np.full((rows, cols), -1, np.int32)
                pf, pb = np.zeros((rows, cols, 3), np.uint8), np.zeros((rows, cols, 3), np.uint8)
                sc, ages = np.zeros((rows, cols), np.int32), np.zeros((rows, cols), np.int32)
                send, out = np.zeros((rows, cols), np.uint8), np.empty(rows * cols * 64 + 4096, np.uint8)
                mode, same = tr.COLORS.index(color), True
                for k, f in enumerate(movie(cols * atlas.sw, rows * atlas.sh, 6)):
                    mine = r.render(f)
                    gi, fg, bg, _ = c.run(f, atlas, r.settings.as_dict(), mode, k == 0)
                    enc.change_scores(gi, fg, bg, pg, pf, pb, mode, d, 8 if mode == 2 else 0, int(atlas.space),
                                      atlas.cov, ages, 32, sc)
                    enc.select_send(sc, send, None)
                    n, _ = enc.encode(gi, fg, bg, pg, pf, pb, send, mode, d, int(atlas.space), atlas.utf8, atlas.ulen,
                                      0, 0, 4, out)
                    ref = bytes(out[:n])
                    if k == 0:
                        same &= ref in mine
                    else:
                        same &= mine == ((b"\x1b[?2026h\x1b[0m" + ref + b"\x1b[0m\x1b[?2026l") if n else b"")
                check(f"mismos bytes que WindowAscii: {charset} {color} {'2 colores' if dual else '1 color'}", same)


def picture():
    frame = np.zeros((40, 80, 3), np.uint8)
    frame[:, :40] = (200, 40, 40)
    frame[:, 40:] = (40, 40, 200)
    s = Screen()
    r = tr.Renderer(20, 5, quant=8, levels=False, top=3, left=10, native=False)
    s.feed(r.render(frame))
    cols, rows, top, left = r.grid
    check("cada celda de su zona y ninguna más", set(s.cells) == {(top + a, left + b) for a in range(rows) for b in range(cols)},
          f"{cols}x{rows} en {top},{left}")
    vis = lambda cell: cell[2] if cell[0] == b" " else cell[1]
    check("izquierda roja, derecha azul", all(vis(s.cells[(top + a, left + 1)])[0] > 180 for a in range(rows))
          and all(vis(s.cells[(top + a, left + cols - 2)])[2] > 180 for a in range(rows)))
    check("el mismo fotograma no manda nada", r.render(frame) == b"")
    r.invalidate()
    check("invalidate manda todo", len(r.render(frame)) > 100)
    bgr = tr.Renderer(20, 5, quant=8, levels=False, top=3, left=10, native=False)
    t = Screen()
    t.feed(bgr.render(frame[:, :, ::-1], "bgr"))
    check("bgr = rgb", t.cells == s.cells)
    bgra = np.dstack([frame[:, :, ::-1], np.full(frame.shape[:2], 255, np.uint8)])
    u = Screen()
    u.feed(tr.Renderer(20, 5, quant=8, levels=False, top=3, left=10, native=False).render(bgra, "bgra"))
    check("bgra = rgb", u.cells == s.cells)
    check("gris", len(tr.Renderer(20, 5).render(frame[:, :, 0], "gray")) > 0)
    r.resize(30, 8)
    s.feed(r.render(frame))
    cols, rows, top, left = r.grid
    inside = {k for k in s.cells if k[0] < 8 and k[1] < 30}
    check("al cambiar de zona la borra antes", inside == {(top + a, left + b) for a in range(rows) for b in range(cols)})
    w, h = r.target(80, 40)
    small = np.zeros((h, w, 3), np.uint8)
    n = r.grid
    r.render(small)
    check("un fotograma ya al tamaño final no cambia la rejilla", r.grid == n, str(n))
    # a panel drawn over the picture while the user changes settings (TermScreen, TermBrowser): the frames keep
    # coming at the old target size; the grid must stay the real source's (it got stretched before)
    r.settings.update({"quant": 6})
    r.render(small)
    check("tras cambiar un ajuste, el fotograma al tamaño final no cambia la rejilla", r.grid == n, f"{r.grid} {n}")
    r.settings.update({"cell_aspect": 1.5})
    expect = tr.Renderer(30, 8, native=False, quant=6, cell_aspect=1.5, levels=False)  # as r after resize(30, 8)
    expect.target(80, 40)
    r.render(small)
    check("al cambiar la forma de celda, la rejilla sale del origen, no del fotograma", r.grid == expect.grid,
          f"{r.grid} {expect.grid}")
    r.settings.update({"cell_aspect": 2.0})
    r.target(80, 40)
    check("celda -> punto del fotograma", r.cell_to_frame(left, top, 80, 40) is not None and r.cell_to_frame(left - 1, top, 80, 40) is None)
    for bad in (dict(charset="x"), dict(nada=1)):
        try:
            tr.Renderer(10, 5, **bad)
            check(f"rechaza {bad}", False)
        except (ValueError, TypeError):
            check(f"rechaza {bad}", True)


def budget():
    full = Screen()
    r0 = tr.Renderer(120, 40, budget=0, fit="stretch")
    r1 = tr.Renderer(120, 40, budget=20, fit="stretch")
    part = Screen()
    for f in movie(240, 80, 5):
        full.feed(r0.render(f))
        part.feed(r1.render(f))
    early = r1.pending
    for _ in range(60):
        part.feed(r1.render(f))
    check("con cupo queda algo pendiente y al final llega todo", early > 0 and r1.pending == 0, f"{early} pendientes")
    check("y la pantalla acaba igual", sum(part.cells[k][0] != full.cells[k][0] for k in full.cells) < len(full.cells) * .02)


def settings():
    r = tr.Renderer(60, 20, fit="stretch")
    f = next(movie(240, 160, 1))
    for k, v in (("charset", "sextants"), ("color", "256"), ("dual", False), ("charset", "ascii"), ("color", "mono"),
                 ("charset", "braille"), ("scale", .5), ("fit", "contain"), ("gamma", 1.4)):
        setattr(r.settings, k, v)
        check(f"cambiar {k} a {v} en marcha redibuja", len(r.render(f)) > 50, f"{len(r.render(f))} B después")


class Sink:
    def __init__(self):
        self.pending, self.data = 0, []

    def write(self, data, t_src=0):
        self.data.append(data)


def dictionary():
    f = next(movie(200, 80, 1))
    for text in (" .:-=+*#%@", ".:+#@", " ░▒▓█"):
        for dual in (False, True):
            s = Screen()
            r = tr.Renderer(50, 20, glyphs=text, dual=dual, fit="stretch")
            s.feed(r.render(f))
            used = {c[0].decode() for c in s.cells.values()}
            check(f"diccionario {text!r} {'2 colores' if dual else '1 color'}", used <= set(text) and len(s.cells) == 1000, f"usa {''.join(sorted(used))!r}")
    r.settings.glyphs = " xX"
    s.feed(r.render(f))
    check("cambiarlo en marcha", {c[0].decode() for c in s.cells.values()} <= set(" xX"))
    for bad in ("a", "ab\n", "a漢"):
        try:
            tr.Renderer(10, 5, glyphs=bad)
            check(f"rechaza {bad!r}", False)
        except ValueError:
            check(f"rechaza {bad!r}", True)


def stream():
    import time
    out, frames = Sink(), list(movie(200, 100, 40))
    r = tr.Renderer(100, 30, budget=0, fit="stretch")
    with tr.Stream(r, out, fps=200) as s:
        for f in frames:
            s.push(f)
            time.sleep(0.01)
        time.sleep(0.5)
        s.resize(50, 20)
        time.sleep(0.5)
        n = s.frames
        s.renderer.settings.color = "256"
        s.refresh()
        time.sleep(0.5)
        check("redibuja al cambiar ajustes sin fotogramas nuevos", s.frames > n)
        check("sin errores", s.error is None, repr(s.error))
        check("dibuja y descarta los atrasados", 0 < s.frames <= s.received + 4, f"{s.frames} de {s.received}")
    check("los hilos terminan", not any(t.is_alive() for t in s._threads))
    a, b = Screen(), Screen()
    for d in out.data:
        a.feed(d)
    ref = tr.Renderer(50, 20, budget=0, fit="stretch", color="256")
    b.feed(ref.render(frames[-1]))
    check("la pantalla final es la del último fotograma", {k: v for k, v in a.cells.items() if k in b.cells} == b.cells)
    with tr.Stream(tr.Renderer(20, 5), out) as s:
        s.push(np.zeros((4, 4, 2), np.uint8))
        time.sleep(0.4)
        try:
            s.push(np.zeros((4, 4, 3), np.uint8))
            check("un fotograma imposible avisa", False)
        except Exception:
            check("un fotograma imposible avisa", True)


def two_at_once():
    frames = list(movie(160, 80, 12))
    want = []
    r = tr.Renderer(80, 20, fit="stretch")
    for f in frames:
        want.append(r.render(f))
    got = [None, None]

    def work(i):
        x = tr.Renderer(80, 20, fit="stretch")
        got[i] = [x.render(f) for f in frames]

    ts = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    check("dos a la vez no se mezclan", got == [want, want])


print("Preparando (la primera vez compila, ~1 min)...")
tr.warmup()
for f in (against_windowascii, picture, budget, settings, dictionary, stream, two_at_once):
    f()
print(f"\n{sum(results)}/{len(results)} bien")
sys.exit(0 if all(results) else 1)
