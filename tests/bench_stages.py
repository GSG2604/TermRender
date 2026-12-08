"""Where the time of a frame goes, stage by stage, from the frame to the bytes. No terminal, no window.
    bench_stages.bat [video]
Also written to tests\\bench_stages.txt"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "showcase")]
sys.stdout.reconfigure(encoding="utf-8")

import termrender as tr  # noqa: E402

import numpy as np  # noqa: E402

import termrender.renderer as rmod  # noqa: E402
from termrender.config import THREADS  # noqa: E402
from termrender.cpu import use_threads  # noqa: E402
from termrender.gpu import GpuBackend, adapters  # noqa: E402

OUT = open(os.path.join(HERE, "bench_stages.txt"), "w", encoding="utf-8")


def say(text=""):
    print(text, flush=True)
    OUT.write(text + "\n")
    OUT.flush()


def movie(w, h, n):
    """Everything changes in every frame."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = rng.integers(0, 40, (h, w, 3))
    frames = []
    for k in range(n):
        v = np.sin(x / 19 + k / 2) + np.sin(y / 13 - k) + np.sin((x + y) / 29)
        f = np.stack([(np.sin(v + p) + 1) * 105 for p in (0, 2.1, 4.2)], -1) + noise * (x > w * 0.6)[..., None]
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def mostly_still(w, h, n):
    """A picture with a moving block of 1/30 of the screen."""
    base = movie(w, h, 1)[0]
    frames = []
    for k in range(n):
        f = base.copy()
        a = k * (w - w // 6) // max(1, n - 1)
        f[h // 3:h // 3 + h // 5, a:a + w // 6] = (250, 240, 30 + k * 8)
        frames.append(f)
    return frames


def from_video(path, n=72):
    from source import Video, probe
    m = probe(path)
    v = Video(m, min(60.0, m.duration / 4), 1920, 30)
    frames = []
    try:
        while len(frames) < n and not (v.ended and v.q.empty()):
            if v.q.empty():
                time.sleep(0.005)
                continue
            frames.append(v.q.get()[1])
    finally:
        v.stop()
    return frames


def measure(frames, cols, rows, backend, **kw):
    r = tr.Renderer(cols, rows, backend=backend, native=False, fit="stretch", budget=0, levels=False, quant=5, **kw)
    r.render(frames[-1])
    for f in frames[:4]:
        r.render(f)
    n = max(24, len(frames))
    s = {}
    cpu_c = cpu_e = wall_c = wall_e = 0.0
    for i in range(n):
        p0, t0 = time.process_time(), time.perf_counter()
        cells = r.convert(frames[i % len(frames)])
        p1, t1 = time.process_time(), time.perf_counter()
        r.encode(cells)
        p2, t2 = time.process_time(), time.perf_counter()
        wall_c, wall_e, cpu_c, cpu_e = wall_c + t1 - t0, wall_e + t2 - t1, cpu_c + p1 - p0, cpu_e + p2 - p1
        for k, v in {**r.stats, **getattr(r.backend, "times", {})}.items():
            s[k] = s.get(k, 0.0) + v / n
    s.update(convert_all=wall_c / n * 1000, encode_all=wall_e / n * 1000, cpu_convert=cpu_c / n * 1000, cpu_encode=cpu_e / n * 1000)
    return s


def row(name, s):
    inside = (f"subir {s['up']:5.1f} GPU {s['wait']:5.1f} desemp {s['unpack']:5.1f}" if "up" in s
              else f"escalar {s['scale']:5.1f} convertir {s['convert']:5.1f}      ")
    worst = max(s["convert_all"], s["encode_all"])
    return (f"  {name:7} convertir {s['convert_all']:6.1f} ms ({inside}) | codificar {s['encode_all']:6.1f} ms (comparar {s['compare']:5.1f} "
            f"ansi {s['ansi']:5.1f}) | CPU {s['cpu_convert']:6.1f} + {s['cpu_encode']:6.1f} ms | {s['bytes'] / 1e6:6.2f} MB "
            f"cambian {s['changed'] * 100:3.0f}% | máx {1000 / max(0.01, worst):5.0f} fps")


def main():
    say("Preparando...")
    tr.warmup()
    names = adapters()
    say(f"{os.cpu_count()} núcleos, {THREADS} hilos; GPU: {', '.join(names) or 'ninguna'}")
    say("CPU = ms de trabajo por fotograma (convertir + codificar). máx = fps sin terminal, con las dos etapas en paralelo.")
    sources = [("todo cambia (1920x1080)", movie(1920, 1080, 6)), ("casi quieto (1920x1080)", mostly_still(1920, 1080, 12))]
    if len(sys.argv) > 1:
        try:
            frames = from_video(sys.argv[1])
            if frames:
                sources.append((f"vídeo ({frames[0].shape[1]}x{frames[0].shape[0]}, {len(frames)} fotogramas)", frames))
        except (SystemExit, Exception) as e:
            say(f"(sin vídeo: {e})")
    for title, frames in sources:
        for cols, rows in ((240, 60), (700, 190), (1300, 345)):
            for look, kw in (("bloques 2col", dict(charset="blocks", dual=True)), ("ascii 1col", dict(charset="ascii", dual=False))):
                say(f"\n{title} -> {cols}x{rows} {look}")
                for who in ["cpu", *names]:
                    backend = "cpu"
                    try:
                        if who != "cpu":
                            backend = GpuBackend(adapter=who)
                        say(row(who.split()[0].replace("(R)", ""), measure(frames, cols, rows, backend, **kw)))
                    except Exception as e:
                        say(f"  {who}: {e!r}")
                    finally:
                        if backend != "cpu":
                            backend.close()
    say("\nCodificar con menos hilos (todo cambia, bloques 2col):")
    for (cols, rows), n in [(g, k) for g in ((700, 190), (1300, 345)) for k in sorted({1, 2, 4, 6, THREADS})]:
        if n > THREADS:
            continue
        rmod.use_threads = lambda _=None, n=n: use_threads(n)
        s = measure(sources[0][1], cols, rows, "cpu", charset="blocks", dual=True)
        say(f"  {cols}x{rows} {n:2} hilos: {s['encode_all']:6.1f} ms (comparar {s['compare']:5.1f} ansi {s['ansi']:5.1f}), CPU {s['cpu_encode']:6.1f} ms")
    say("\nfin")


main()
