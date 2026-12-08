"""Sound with waveOut (part of Windows: nothing to install). Its position is the clock of the video."""
import ctypes as C
import threading
import time

import numpy as np

from source import CHANNELS, RATE, Pipe

FRAMES, BUFFERS = 2048, 6  # ~43 ms each
DONE = 1


class FORMAT(C.Structure):
    _pack_ = 1
    _fields_ = [("tag", C.c_uint16), ("channels", C.c_uint16), ("rate", C.c_uint32), ("bytes_sec", C.c_uint32),
                ("align", C.c_uint16), ("bits", C.c_uint16), ("extra", C.c_uint16)]


class HEADER(C.Structure):
    _fields_ = [("data", C.c_void_p), ("length", C.c_uint32), ("recorded", C.c_uint32), ("user", C.c_size_t),
                ("flags", C.c_uint32), ("loops", C.c_uint32), ("next", C.c_void_p), ("reserved", C.c_size_t)]


class TIME(C.Structure):
    _fields_ = [("type", C.c_uint32), ("value", C.c_uint32), ("pad", C.c_uint32)]


def _api():
    w = C.WinDLL("winmm")
    h = C.c_void_p
    w.waveOutOpen.argtypes = [C.POINTER(h), C.c_uint32, C.POINTER(FORMAT), C.c_size_t, C.c_size_t, C.c_uint32]
    for n in ("waveOutPrepareHeader", "waveOutUnprepareHeader", "waveOutWrite"):
        getattr(w, n).argtypes = [h, C.POINTER(HEADER), C.c_uint32]
    w.waveOutGetPosition.argtypes = [h, C.POINTER(TIME), C.c_uint32]
    for n in ("waveOutPause", "waveOutRestart", "waveOutReset", "waveOutClose"):
        getattr(w, n).argtypes = [h]
    return w


class Audio:
    """Starts paused. position() is None once everything has been heard."""

    def __init__(self, media, start):
        self._w = _api()
        self._h = C.c_void_p()
        fmt = FORMAT(1, CHANNELS, RATE, RATE * CHANNELS * 2, CHANNELS * 2, 16, 0)
        if self._w.waveOutOpen(C.byref(self._h), 0xFFFFFFFF, C.byref(fmt), 0, 0, 0):
            raise OSError("no hay salida de sonido")
        self._w.waveOutPause(self._h)
        self._start = start
        self.volume = 1.0
        self._eof = self._stop = False
        self._data = [np.zeros(FRAMES * CHANNELS, np.int16) for _ in range(BUFFERS)]
        self._heads = []
        for d in self._data:
            hd = HEADER(data=d.ctypes.data, length=d.nbytes)
            self._w.waveOutPrepareHeader(self._h, C.byref(hd), C.sizeof(hd))
            hd.flags |= DONE
            self._heads.append(hd)
        seek = ["-ss", f"{start:.3f}"] if start > 0 else []
        self._pipe = Pipe([*seek, *media.inp, "-map", "0:a:0", "-vn", "-f", "s16le", "-ar", str(RATE), "-ac", str(CHANNELS)])
        self._thread = threading.Thread(target=self._feed, daemon=True)
        self._thread.start()

    def _feed(self):
        chunk = np.empty(FRAMES * CHANNELS, np.int16)
        i = 0
        while not self._stop:
            hd = self._heads[i]
            if not hd.flags & DONE:
                time.sleep(0.004)
                continue
            try:
                if not self._pipe.read_into(chunk):
                    break
            except (OSError, ValueError):
                break
            if self._stop:
                break
            v = self.volume
            self._data[i][:] = chunk if v == 1.0 else np.clip(chunk * v, -32768, 32767)
            hd.flags &= ~DONE
            self._w.waveOutWrite(self._h, C.byref(hd), C.sizeof(hd))
            i = (i + 1) % BUFFERS
        self._eof = True

    def ready(self):
        """Something to hear already (or nothing at all)."""
        return self._eof or any(not h.flags & DONE for h in self._heads)

    def position(self):
        if self._eof and all(h.flags & DONE for h in self._heads):
            return None
        t = TIME(type=2)  # samples
        self._w.waveOutGetPosition(self._h, C.byref(t), C.sizeof(t))
        n = t.value if t.type == 2 else t.value // (CHANNELS * 2)  # the driver may answer in bytes
        return self._start + n / RATE

    def pause(self, on):
        (self._w.waveOutPause if on else self._w.waveOutRestart)(self._h)

    def stop(self):
        self._stop = True
        self._pipe.stop()
        self._thread.join(timeout=2)
        self._pipe.proc.stdout.close()
        self._w.waveOutReset(self._h)
        for hd in self._heads:
            self._w.waveOutUnprepareHeader(self._h, C.byref(hd), C.sizeof(hd))
        self._w.waveOutClose(self._h)
