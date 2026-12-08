"""The GPU's marks of converted cells (USE_GPU_BLOCKS: one bit per cell) must not change a byte: the same frames are encoded with
and without them, frame by frame, at TermBrowser's size, in moving, partly moving and still sequences.
Then how long the comparison takes with each.

    python tests\test_blocks.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from termrender import Renderer  # noqa: E402
from termrender import renderer as R  # noqa: E402

COLS, ROWS, W, H = 1916, 482, 1920, 966
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
U, V = X / W, Y / H


def plasma(t):
    v = (np.sin(U * 9 + t * 2.1) + np.sin(V * 7 - t * 1.7) + np.sin((U + V) * 6 + t * 1.3)
         + np.sin(np.hypot(U - 0.5, V - 0.5) * 14 - t * 2.5))
    return np.stack([(0.5 + 0.5 * np.sin(v * 1.7 + k)) * 255 for k in (0.0, 2.1, 4.2)], -1).astype(np.uint8)


def frames(mode, n):
    rng = np.random.default_rng(3)
    still = plasma(0.3)
    for k in range(n):
        t = k / 60
        if mode == "half":
            f = plasma(t)
            f[:, W // 2:] = (31, 36, 51)
        elif mode == "still":
            f = still.copy()
            if k % 5 == 0:  # a small box changes now and then
                f[100:140, 200 + k * 7:260 + k * 7] = rng.integers(0, 256, 3)
        elif mode == "sparse":  # like a game on a still background: ~40 small things move (a few % of cells)
            f = still.copy()
            for j in range(40):
                x = int((j * 211 + k * (7 + j % 5) * 6) % (W - 60))
                y = int((j * 97 + k * (3 + j % 4) * 5) % (H - 60))
                f[y:y + 48, x:x + 48] = ((j * 53) % 256, (j * 101) % 256, (j * 29) % 256)
        elif mode == "noise":
            f = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        else:
            f = plasma(t)
        yield f


def run(mode, use):
    R.USE_GPU_BLOCKS = use
    r = Renderer(COLS, ROWS, color="24bit", charset="blocks", dual=True, quant=8, thr=8, budget=0, gap=4,
                 fit="stretch", native=False, backend="gpu")
    outs, times = [], []
    for f in frames(mode, 20):
        c = r.convert(f)
        t = time.perf_counter()
        outs.append(r.encode(c))
        times.append((r.stats["compare"], r.stats.get("gpu_unpack", 0.0)))
    med = lambda k: sorted(t[k] for t in times[3:])[len(times[3:]) // 2]  # noqa: E731
    return outs, (med(0), med(1))


def main():
    bad = 0
    for mode in ("plasma", "half", "still", "sparse", "noise"):
        a, ta = run(mode, False)
        b, tb = run(mode, True)
        same = len(a) == len(b) and all(x == y for x, y in zip(a, b))
        bad += not same
        print(f"{mode:7} {'IGUAL' if same else 'DISTINTO'}  comparar: sin marcas {ta[0]:5.2f} ms, con marcas {tb[0]:5.2f} ms"
              f" | desempaquetar: {ta[1]:5.2f} -> {tb[1]:5.2f} ms")
    print("TODO BIEN" if not bad else f"{bad} MODOS DISTINTOS")
    return bad


if __name__ == "__main__":
    sys.exit(main())
