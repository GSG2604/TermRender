"""Optional helper: prepares the console and writes on its own thread. Any terminal that understands
ANSI will do; who has its own output (a socket, a file, a pty) does not need this."""
import os
import collections
import ctypes
import queue
import sys
import threading
import time

import numpy as np

if os.name == "nt":
    import msvcrt

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.WriteFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                               ctypes.c_void_p]
    _k32.WriteFile.restype = ctypes.c_int

# CPython cuts every os.write to a Windows console to 32767 bytes (an old console limit, bpo-11395): a frame of
# 8 MB became ~256 writes, each one a round trip through the console driver. WriteFile straight to the handle
# takes big pieces; if a console refuses one (not enough memory, as old conhost did), the piece is halved.
BIG_WRITE = 4 << 20
SMALL_WRITE = 32767


class Terminal:
    """with Terminal() as term: ...  Alternate screen, hidden cursor, everything back at the end.

    Nothing written is ever dropped (each frame only has what changed since the previous one): who
    produces looks at `pending` and waits instead.
    """

    def __init__(self, fd=None, alt_screen=True):
        self.fd = sys.stdout.fileno() if fd is None else fd
        self.alt = alt_screen
        self.lock = threading.Lock()
        self.pending = 0        # writes queued or in progress
        self.zero_copy = True   # Stream may hand us views of the renderer's buffer: written before it is reused
        self._handle = None     # Windows console: WriteFile in big pieces instead of os.write (see BIG_WRITE)
        self._chunk = BIG_WRITE
        if os.name == "nt" and os.environ.get("TERMRENDER_SMALL_WRITES") != "1":  # 1 = os.write as before (to compare)
            try:
                if os.isatty(self.fd):
                    self._handle = msvcrt.get_osfhandle(self.fd)
            except OSError:
                self._handle = None
        self.last_ms = 0.0      # what the last write took
        self.latency_ms = 0.0   # from t_src to the end of the write
        self._reset_stats()
        self.error = None
        self._q = queue.Queue(maxsize=4)
        self.traces = collections.deque(maxlen=1024)  # traces of written frames (Stream.push(trace=...))
        self._thread = None
        self._mode = None

    def _reset_stats(self):
        self._w = [0.0, 0.0, 0]   # sum, max, count
        self._l = [0.0, 0.0, 0]

    def take_stats(self):
        """(write avg ms, max, count, latency avg ms, max) since the last call."""
        with self.lock:
            w, lat = self._w, self._l
            self._reset_stats()
        return w[0] / max(1, w[2]), w[1], w[2], lat[0] / max(1, lat[2]), lat[1]

    def __enter__(self):
        self._console(True)
        self._thread = threading.Thread(target=self._run, daemon=True, name="term-write")
        self._thread.start()
        if self.alt:
            self.write(b"\x1b[?1049h\x1b[?25l\x1b[0m\x1b[2J")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._thread is None:
            return
        if self.alt:
            self.write(b"\x1b[0m\x1b[?25h\x1b[?1049l")
        self._q.put(None)
        self._thread.join(timeout=5)
        self._thread = None
        self._console(False)

    def _console(self, on):
        if os.name != "nt":
            return
        import ctypes
        import msvcrt
        k32 = ctypes.windll.kernel32
        try:
            h = ctypes.c_void_p(msvcrt.get_osfhandle(self.fd))
        except OSError:
            return
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return  # not a console: a file or a pipe
        if on:
            self._mode = (mode.value, k32.GetConsoleOutputCP())
            k32.SetConsoleOutputCP(65001)
            k32.SetConsoleMode(h, mode.value | 0x0004 | 0x0008)  # VT, no automatic return
        elif self._mode:
            k32.SetConsoleMode(h, self._mode[0])
            k32.SetConsoleOutputCP(self._mode[1])

    def size(self):
        """(cols, rows)"""
        try:
            s = os.get_terminal_size(self.fd)
            return s.columns, s.lines
        except OSError:
            return 80, 24

    def write(self, data, t_src=0.0, trace=None):
        """Queues data (waits if the terminal is several writes behind)."""
        if self.error:
            raise self.error
        if not data:
            return
        with self.lock:
            self.pending += 1
        self._q.put((data, t_src, trace))

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            data, t_src, trace = item
            t = time.perf_counter()
            tt = time.thread_time()
            try:
                self._write_all(data)
            except OSError as e:  # the terminal is gone
                self.error = e
            now = time.perf_counter()
            with self.lock:
                self.pending -= 1
                self.last_ms = (now - t) * 1000
                self._add(self._w, self.last_ms)
                if t_src:
                    self.latency_ms = (now - t_src) * 1000
                    self._add(self._l, self.latency_ms)
            if trace is not None:
                trace["w0"], trace["w1"] = t, now
                trace["write_cpu"] = (time.thread_time() - tt) * 1000
                self.traces.append(trace)

    def _write_all(self, data):
        if hasattr(data, "parts"):  # Parts: the pieces one after another
            for part in data.parts:
                if len(part) and not self.error:
                    self._write_one(part)
            return
        self._write_one(data)

    def _write_one(self, data):
        mv = memoryview(data).cast("B")
        if self._handle is None:
            while len(mv) and not self.error:
                mv = mv[os.write(self.fd, mv):]
            return
        # one address for bytes and for views of the renderer's buffer alike (no copy)
        base = np.frombuffer(mv, np.uint8).ctypes.data if len(mv) else 0
        done, total = 0, len(mv)
        written = ctypes.c_uint32()
        while done < total and not self.error:
            n = min(self._chunk, total - done)
            if _k32.WriteFile(self._handle, base + done, n, ctypes.byref(written), None):
                done += written.value
                continue
            err = ctypes.get_last_error()
            if err in (8, 1450) and self._chunk > SMALL_WRITE:  # not enough memory / resources: smaller pieces
                self._chunk = max(SMALL_WRITE, self._chunk // 2)
                continue
            raise OSError(err, ctypes.FormatError(err))

    @staticmethod
    def _add(s, ms):
        s[0] += ms
        s[1] = max(s[1], ms)
        s[2] += 1
