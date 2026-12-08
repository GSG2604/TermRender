"""Smallest program that uses the library: it only makes frames. Ctrl+C ends it."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from termrender import Renderer, Stream, Terminal, warmup  # noqa: E402

import numpy as np  # noqa: E402

warmup()
y, x = np.mgrid[0:180, 0:320].astype(np.float32)
with Terminal() as term:
    size = term.size()
    with Stream(Renderer(*size), term, fps=60) as out:
        t0 = time.perf_counter()
        try:
            while True:
                t = time.perf_counter() - t0
                v = np.sin(x / 23 + t) + np.sin(y / 17 - t * 1.3) + np.sin((x + y) / 31 + t * .7)
                out.push(np.stack([(np.sin(v + k) + 1) * 127 for k in (0, 2.1, 4.2)], -1).astype(np.uint8), copy=False)
                if term.size() != size:
                    size = term.size()
                    out.resize(*size)
                time.sleep(1 / 60)
        except KeyboardInterrupt:
            pass
