"""Continuous video: push() frames as they come; the newest one is drawn, as fast as the terminal takes them."""
import queue
import threading
import time

import numpy as np

from .renderer import StaleFrame


class Stream:
    """with Stream(renderer, terminal) as s: s.push(frame)

    Two threads: one converts frame N+1 while the other encodes and hands over frame N. Frames that
    arrive while it is busy replace each other, so there is never a queue of old ones. `output` is a
    Terminal or anything with write(data, t_src) and `pending` (writes not finished yet).
    """

    MAX_IN_FLIGHT = 1  # frames encoding or writing while the next one is converted: more is only latency

    def __init__(self, renderer, output, fps=30):
        self.renderer, self.output, self.fps = renderer, output, fps
        self.lock = threading.Lock()   # held while converting: take it to change the renderer's area
        self.frames = 0                # drawn
        self.received = 0
        self.error = None
        self.on_frame = None           # called with each drawn frame's stats (from another thread)
        self._new = threading.Condition()
        self._last = None              # (frame, fmt, t_src, trace)
        self._seq = 0
        self._stop = False
        self._q = queue.Queue(maxsize=1)
        self._busy = 0                 # frames between convert and the end of encode
        self._threads = [threading.Thread(target=f, daemon=True, name=n) for f, n in ((self._convert, "convert"), (self._encode, "encode"))]

    def __enter__(self):
        for t in self._threads:
            t.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def push(self, frame, fmt="rgb", t_src=None, copy=True, trace=None):
        """copy=False: the caller promises not to touch that array again.
        trace: optional dict that travels with the frame; each stage writes its perf_counter() times in it
        (c0/c1 converting, e0/e1 encoding, w0/w1 writing, plus the ms of the sub-steps) and the output
        keeps it when the frame is written (Terminal.traces)."""
        if self.error:
            raise self.error
        shared = getattr(frame, "is_shared_texture", False)
        frame = np.array(frame, copy=True) if copy and not shared else frame
        with self._new:
            old = self._last[0] if self._last else None
            if old is not None and old is not frame and getattr(old, "is_shared_texture", False):
                old.discard()  # replaced before it was converted: its owner gets it back (no-op if taken)
            self._last = (frame, fmt, time.perf_counter() if t_src is None else t_src, trace)
            self._seq += 1
            self.received += 1
            self._new.notify()

    def resize(self, cols, rows, top=0, left=0):
        """Safe from any thread; the last frame is drawn again with the new size."""
        with self.lock:
            self.renderer.resize(cols, rows, top, left)
        self.refresh()

    def refresh(self):
        """Draws the last frame again (after changing settings with no new frames)."""
        with self._new:
            self._seq += 1
            self._new.notify()

    def close(self):
        with self._new:
            self._stop = True
            self._new.notify_all()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=5)

    def _in_flight(self):
        return self._busy + getattr(self.output, "pending", 0)

    def _convert(self):
        done = -1
        due = 0.0
        try:
            while not self._stop:
                with self._new:
                    # a new frame, or cells of the last one that did not fit in the budget
                    while not self._stop and (self._last is None or (self._seq == done and not self.renderer.pending)):
                        self._new.wait(0.05)
                # at most fps on average, but a frame that comes a little early (a 60 Hz source jitters
                # around our own 60) goes at once: waiting for a fixed tick cost half a frame of latency
                period = 1.0 / max(1, self.fps)
                wait = due - period / 2 - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                while not self._stop and self._in_flight() > self.MAX_IN_FLIGHT:
                    time.sleep(0.001)
                if self._stop:
                    break
                with self._new:
                    (frame, fmt, t_src, trace), done = self._last, self._seq
                    if getattr(frame, "is_shared_texture", False):
                        frame.taken = True  # from now on the converter gives it back
                if trace is not None and "c0" in trace:
                    trace = None  # the same frame again (refresh, budget): traced once
                due = max(due, time.perf_counter()) + period  # when this frame was due + one period (GCRA)
                if trace is not None:
                    trace["c0"], tc0 = time.perf_counter(), time.thread_time()
                try:
                    with self.lock:
                        cells = self.renderer.convert(frame, fmt)
                except StaleFrame:
                    continue  # a shared texture already given back: the next frame will come
                if trace is not None:
                    trace["c1"] = time.perf_counter()
                    trace["convert_cpu"] = (time.thread_time() - tc0) * 1000  # this thread's CPU, not numba's
                    trace["conv_ms"] = dict(cells.ms)
                with self._new:
                    self._busy += 1
                self._q.put((cells, t_src, trace))
        except Exception as e:  # shown to who pushes
            self.error = e
        finally:
            self._q.put(None)

    def _encode(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                if not self.error:
                    cells, t_src, trace = item
                    if trace is not None:
                        trace["e0"], te0 = time.perf_counter(), time.thread_time()
                    # a view, not a copy, when the output writes it before we encode 2 more (Terminal)
                    data = self.renderer.encode(cells, view=getattr(self.output, "zero_copy", False))
                    t = time.perf_counter()
                    if trace is not None:
                        trace["e1"] = t
                        trace["encode_cpu"] = (time.thread_time() - te0) * 1000
                        st = self.renderer.stats
                        trace["enc_ms"] = {k: st[k] for k in ("compare", "ansi") if k in st}
                        trace["gpu_blocks"] = st.get("gpu_blocks", False)
                        trace["converted"] = st.get("converted", 0.0)  # share of cells converted again
                        trace["changed"] = st.get("changed", 0.0)      # share of cells sent
                        trace["bytes"] = len(data)
                    if data:
                        if trace is not None and hasattr(self.output, "traces"):
                            self.output.write(data, t_src, trace=trace)
                        else:
                            self.output.write(data, t_src)
                    self.frames += 1
                    if self.on_frame:
                        self.on_frame({**self.renderer.stats, "wait": (time.perf_counter() - t) * 1000, "t_src": t_src})
            except Exception as e:
                self.error = e
                self._stop = True
            finally:
                with self._new:
                    self._busy -= 1
