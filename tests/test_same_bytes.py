"""Hashes of the text of 20 cases (gpu/cpu, budget 0/300 KB, 5 scenes of test_blocks) into a JSON: run it
before and after a change to the encoder and compare the files (same hashes = same bytes).
    python tests\test_same_bytes.py before.json"""
import os, sys, hashlib, json
TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TESTS)); sys.path.insert(0, TESTS)
import numpy as np
from termrender import Renderer
import test_blocks as T
out = {}
for backend in ("gpu", "cpu"):
    for budget in (0, 300):
        for mode in ("plasma", "half", "still", "sparse", "noise"):
            r = Renderer(1916, 482, color="24bit", charset="blocks", dual=True, quant=8, thr=8, budget=budget, gap=4,
                         fit="stretch", native=False, backend=backend)
            h = hashlib.sha256()
            for f in T.frames(mode, 10 if backend == "cpu" else 20):
                d = r.encode(r.convert(f), view=True)
                h.update(b"".join(bytes(p) for p in d.parts) if hasattr(d, "parts") else bytes(d))
                h.update(b"|")
            out[f"{backend} {budget} {mode}"] = h.hexdigest()
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out), "casos")
