"""GPU against CPU: same cells? how much time and CPU does each one take? No window.
    run_gpu_test.bat"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import termrender as tr  # noqa: E402

import numpy as np  # noqa: E402

from termrender.gpu import GpuBackend, adapters  # noqa: E402

results = []


def check(name, ok, note=""):
    results.append(bool(ok))
    print(("bien " if ok else "MAL  ") + name + (f"  ({note})" if note else ""), flush=True)


def movie(w, h, n, seed=3):
    """Smooth colors, sharp shapes, text-like detail and noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = rng.integers(0, 40, (h, w, 3))
    for k in range(n):
        v = np.sin(x / 19 + k / 5) + np.sin(y / 13 - k / 7) + np.sin((x + y) / 29)
        f = np.stack([(np.sin(v + p) + 1) * 105 for p in (0, 2.1, 4.2)], -1)
        f += noise * (x > w * 0.6)[..., None]
        f[(y.astype(int) // 6 + x.astype(int) // 5) % 4 == 0, 1] *= 0.4
        a = (k * 9) % max(1, w - w // 5)
        f[h // 3:h // 2, a:a + w // 5] = (250, 245, 20)
        yield np.clip(f, 0, 255).astype(np.uint8)


def same_cells(name):
    rows, cols = 50, 140
    for charset in tr.CHARSETS:
        for color in tr.COLORS:
            for dual in (False, True):
                if dual and color == "mono":
                    continue
                for dither in ((False, True) if not dual and charset not in ("ascii",) else (False,)):
                    kw = dict(charset=charset, color=color, dual=dual, dither=dither, levels=False, fit="stretch", budget=0)
                    c, g = tr.Renderer(cols, rows, backend="cpu", **kw), tr.Renderer(cols, rows, backend=GpuBackend(adapter=name), **kw)
                    w, h = c.target(10, 10)
                    total = glyph = color_off = conv = 0
                    for f in movie(w, h, 5):
                        a, b = c.convert(f), g.convert(f)
                        total += a.gi.size
                        diff = a.gi != b.gi
                        glyph += int(diff.sum())
                        color_off += int(((abs(a.fg.astype(int) - b.fg) > 0).any(-1) | (abs(a.bg.astype(int) - b.bg) > 0).any(-1))[~diff].sum())
                        conv += abs(a.converted - b.converted)
                        c.encode(a)
                        g.encode(b)
                    g.backend.close()
                    worst = 0.02 if charset == "ascii" else 0.002
                    check(f"{charset} {color} {'2 colores' if dual else '1 color'}{' tramado' if dither else ''}",
                          glyph / total < worst and color_off / total < 0.005 and conv == 0,
                          f"carácter distinto {glyph / total:.3%}, color {color_off / total:.3%}, convertidas de más/menos {conv}")


def scaling(name):
    for size, text in (((1920, 1080), "reducir"), ((100, 60), "ampliar"), ((427, 240), "mezcla")):
        f = next(movie(*size, 1))
        kw = dict(quant=8, levels=False, fit="stretch", budget=0, charset="blocks")
        for fmt, g in (("rgb", f), ("bgr", f[..., ::-1]), ("bgra", np.dstack([f[..., ::-1], f[..., :1]])), ("rgba", np.dstack([f, f[..., :1]])), ("gray", f[..., 1])):
            c = tr.Renderer(140, 50, backend="cpu", **kw).convert(g, fmt)
            b = GpuBackend(adapter=name)
            d = tr.Renderer(140, 50, backend=b, **kw).convert(g, fmt)
            mix = lambda q: q.fg.astype(float) + q.bg
            err = abs(mix(c) - mix(d)).mean() / 2
            b.close()
            check(f"escala: {text} {fmt}", err < 3, f"diferencia media {err:.2f} de 255")


def behavior(name):
    b = GpuBackend(adapter=name)
    r = tr.Renderer(80, 24, backend=b)
    f = next(movie(640, 360, 1))
    check("primer fotograma", len(r.render(f)) > 1000)
    check("el mismo no manda nada", r.render(f) == b"" and r.stats["converted"] == 0)
    for k, v in (("charset", "sextants"), ("color", "256"), ("dual", False), ("charset", "ascii"), ("glyphs", " .:-=+*#%@"),
                 ("color", "mono"), ("charset", "braille"), ("color", "24bit"), ("dual", True)):
        setattr(r.settings, k, v)
        check(f"cambiar {k} a {v!r}", len(r.render(f)) > 50)
    r.resize(200, 60)
    check("otro tamaño", len(r.render(f)) > 1000)
    check("otro tamaño de fotograma", len(r.render(next(movie(320, 200, 1)))) > 1000)
    r.use_backend("cpu")
    check("pasar a CPU en marcha", len(r.render(f)) > 1000 and r.backend.name == "cpu")


class Broken(GpuBackend):
    def convert(self, *a):
        raise OSError("perdida")


def lost(name):
    r = tr.Renderer(80, 24, backend=Broken(adapter=name))
    check("si se pierde la tarjeta sigue con la CPU", len(r.render(next(movie(320, 200, 1)))) > 500 and r.backend.name == "cpu")


def bench(names):
    print("\nTiempos: fotogramas de 1920x1080 que cambian enteros, sin terminal. ms de reloj y núcleos de CPU ocupados.")
    frames = list(movie(1920, 1080, 6))
    for cols, rows in ((240, 60), (700, 190), (1300, 345)):
        for charset, dual in (("blocks", True), ("ascii", False)):
            line = f"{cols}x{rows} {charset:7}"
            for who in ["cpu", *names]:
                try:
                    b = "cpu" if who == "cpu" else GpuBackend(adapter=who)
                    r = tr.Renderer(cols, rows, backend=b, charset=charset, dual=dual, native=False, fit="stretch", budget=0, levels=False)
                    for f in frames[:3]:
                        r.encode(r.convert(f))
                    n, t, conv = 24, 0.0, 0.0
                    cpu = time.process_time()
                    t0 = time.perf_counter()
                    for i in range(n):
                        a = time.perf_counter()
                        cells = r.convert(frames[i % 6])
                        conv += time.perf_counter() - a
                        del cells
                    t = time.perf_counter() - t0
                    cpu = time.process_time() - cpu
                    if who != "cpu":
                        b.close()
                    line += f" | {who.split()[0]:6} {conv / n * 1000:6.1f} ms {cpu / t:4.1f} núcl. {cpu / n * 1000:6.1f} ms CPU"
                except OSError as e:
                    line += f" | {who}: {e}"
            print(line, flush=True)


print("Preparando...")
tr.warmup()
names = adapters()
print("GPU:", ", ".join(names) or "ninguna")
if len(names) > 1:
    a = tr.Renderer(20, 5)
    first = a.backend.adapter
    f0 = next(movie(80, 40, 1))
    ok = len(a.render(f0)) > 50
    a.settings.charset = "ascii"
    ok = ok and len(a.render(f0)) > 50
    print("bloques:", first, "| ascii:", a.backend.adapter)
    check("auto elige tarjeta según el alfabeto", ok)
check("auto usa la GPU", tr.Renderer(20, 5).backend.name == ("gpu" if names else "cpu"))
for n in names:
    print(f"\n--- {n}")
    for test in (same_cells, scaling, behavior, lost):
        try:
            test(n)
        except Exception as e:
            check(f"{test.__name__}", False, repr(e)[:600])
bench(names)
print(f"\n{sum(results)}/{len(results)} bien")
sys.exit(0 if all(results) else 1)
