"""Threads. Must be read before numpy / numba are loaded for the first time."""
import os

# two cores stay free for the terminal and the program that makes the frames
THREADS = int(os.environ.get("TERMRENDER_THREADS", str(max(1, (os.cpu_count() or 8) - 2))))
# unpacking what the card gives and writing ANSI: more threads hardly go faster and cost more CPU
LIGHT_THREADS = int(os.environ.get("TERMRENDER_LIGHT_THREADS", str(min(4, THREADS))))
os.environ.setdefault("NUMBA_NUM_THREADS", str(THREADS))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, str(THREADS))
# workers sleep between frames instead of spinning
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
