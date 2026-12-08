"""The UI overlay laid by the renderer (Renderer.set_overlay): on the CPU it must give exactly what composing the
frame first gives; on the GPU (blended by the scaling shader) the same cells as the CPU. And the time it saves.
No window.
    python tests\\test_overlay.py"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import termrender as tr  # noqa: E402

import numpy as np  # noqa: E402

from termrender.ui import UI, Button, Label, Panel, Toggle  # noqa: E402


def movie(w, h, n, seed=3):
    """Smooth colors, sharp shapes and noise (as in test_gpu.py, which runs its tests when imported)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = rng.integers(0, 40, (h, w, 3))
    for k in range(n):
        v = np.sin(x / 19 + k / 5) + np.sin(y / 13 - k / 7) + np.sin((x + y) / 29)
        f = np.stack([(np.sin(v + p) + 1) * 105 for p in (0, 2.1, 4.2)], -1)
        f += noise * (x > w * 0.6)[..., None]
        a = (k * 9) % max(1, w - w // 5)
        f[h // 3:h // 2, a:a + w // 5] = (250, 245, 20)
        yield np.clip(f, 0, 255).astype(np.uint8)

results = []


def check(name, ok, note=""):
    results.append(bool(ok))
    print(("bien " if ok else "MAL  ") + name + (f"  ({note})" if note else ""), flush=True)


COLS, ROWS = 160, 50
KW = dict(charset="blocks", color="24bit", dual=True, levels=False, fit="stretch", budget=0, quant=8)


def ui_for(renderer):
    ui = UI()
    ui.sync(renderer)
    ui.show(Panel(Label("Ajustes de prueba"), Toggle("Dos colores", True), Button("Guardar"), title="Panel"),
            anchor="center")
    ui.render()
    return ui


frames = list(movie(1280, 720, 4))

# ---------------------------------------------------------------- CPU: the same as composing first
cpu, plain = tr.Renderer(COLS, ROWS, backend="cpu", **KW), tr.Renderer(COLS, ROWS, backend="cpu", **KW)
cpu.target(1280, 720)
plain.target(1280, 720)
ui = ui_for(cpu)
cpu.set_overlay(ui.layer())
same = True
for f in frames:
    a, b = cpu.convert(f), plain.convert(ui.compose(f))
    same &= bool(np.array_equal(a.gi, b.gi) and np.array_equal(a.fg, b.fg) and np.array_equal(a.bg, b.bg))
    cpu.encode(a)
    plain.encode(b)
check("CPU: la capa por el renderer da lo mismo que componer antes", same)
f0 = frames[0].copy()
cpu.convert(f0)
check("CPU: el fotograma de quien llama no se toca", np.array_equal(f0, frames[0]))
bare = tr.Renderer(COLS, ROWS, backend="cpu", **KW)
bare.target(1280, 720)
a, b = cpu.convert(frames[0], full=True), bare.convert(frames[0], full=True)
y0, y1, x0, x1 = ui.overlay.box
sw, sh = cpu.backend.sample
rs, cs = slice(y0 // sh, (y1 + sh - 1) // sh), slice(x0 // sw, (x1 + sw - 1) // sw)
inside = (a.fg[rs, cs] != b.fg[rs, cs]).any(-1).mean()
outside_a = np.delete(np.delete(a.fg, np.r_[rs], 0), np.r_[cs], 1)
outside_b = np.delete(np.delete(b.fg, np.r_[rs], 0), np.r_[cs], 1)
check("CPU: cambia las celdas del panel y solo esas", inside > 0.5 and np.array_equal(outside_a, outside_b),
      f"{inside:.0%} del recuadro distinto")
cpu.set_overlay(None)
a, b = cpu.convert(frames[0], full=True), bare.convert(frames[0], full=True)
check("CPU: set_overlay(None) la quita", np.array_equal(a.fg, b.fg) and np.array_equal(a.gi, b.gi))

# ---------------------------------------------------------------- GPU: the same cells as the CPU
try:
    from termrender.gpu import GpuBackend
    gpu_backend = GpuBackend()
except OSError as e:
    gpu_backend = None
    print("sin GPU:", e)
if gpu_backend is not None:
    cpu = tr.Renderer(COLS, ROWS, backend="cpu", **KW)
    gpu = tr.Renderer(COLS, ROWS, backend=gpu_backend, **KW)
    cpu.target(1280, 720)
    gpu.target(1280, 720)
    ui = ui_for(cpu)
    cpu.set_overlay(ui.layer())
    gpu.set_overlay(ui.layer())
    total = glyph = color_off = 0
    for f in frames:
        a, b = cpu.convert(f), gpu.convert(f)
        total += a.gi.size
        diff = a.gi != b.gi
        glyph += int(diff.sum())
        color_off += int(((abs(a.fg.astype(int) - b.fg) > 1).any(-1) | (abs(a.bg.astype(int) - b.bg) > 1).any(-1))[~diff].sum())
        cpu.encode(a)
        gpu.encode(b)
    check("GPU: con la capa, las mismas celdas que la CPU", glyph / total < 0.002 and color_off / total < 0.005,
          f"carácter distinto {glyph / total:.3%}, color {color_off / total:.3%}")
    # a change of the UI: a new upload, and the cells follow
    ui.handle(("key", "Tab", 0))
    ui.render()
    gpu.set_overlay(ui.layer())
    cpu.set_overlay(ui.layer())
    a, b = cpu.convert(frames[1]), gpu.convert(frames[1])
    check("GPU: un cambio de la interfaz llega a la tarjeta", (a.gi != b.gi).mean() < 0.002)
    gpu.set_overlay(None)
    bare_g = tr.Renderer(COLS, ROWS, backend=GpuBackend(), **KW)
    bare_g.target(1280, 720)
    b2, c2 = gpu.convert(frames[2], full=True), bare_g.convert(frames[2], full=True)  # full: no cells kept from before
    check("GPU: set_overlay(None) la quita", np.array_equal(b2.gi, c2.gi) and np.array_equal(b2.fg, c2.fg))

    # ---- time: overlay on the card vs. composing on the CPU first (as TermBrowser did), big grid
    big = dict(KW)
    r = tr.Renderer(960, 270, backend=gpu_backend, **big)
    tw, th = r.target(1920, 1080)
    ui = ui_for(r)
    big_frames = list(movie(1920, 1080, 6))
    r.set_overlay(ui.layer())
    r.convert(big_frames[0])
    t = time.perf_counter()
    for f in big_frames:
        r.convert(f)
    t_card = (time.perf_counter() - t) / len(big_frames) * 1000
    r.set_overlay(None)
    t = time.perf_counter()
    for f in big_frames:
        r.convert(ui.compose(f))
    t_cpu = (time.perf_counter() - t) / len(big_frames) * 1000
    print(f"\n960x270 celdas ({tw}x{th}): capa en la tarjeta {t_card:.1f} ms | componer en la CPU antes {t_cpu:.1f} ms "
          "por fotograma (convertir; sin contar bajar la textura, que con la capa en la tarjeta ya no hace falta)")
    check("GPU: la capa en la tarjeta cuesta menos que componer en la CPU", t_card < t_cpu)

print(f"\n{sum(results)}/{len(results)} bien")
sys.exit(0 if all(results) else 1)
