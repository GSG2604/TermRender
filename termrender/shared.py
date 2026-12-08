"""SharedTexture: a frame that lives on the graphics card, as a Direct3D 11 texture another process shares
with us (an NT handle already duplicated into this process). Electron's offscreen rendering hands its
frames out like that (webPreferences.offscreen.useSharedTexture).

Renderer.convert / Stream.push take one like an array (fmt "bgra"):
- the GPU backend opens it on its own card and copies it there: the picture never goes through the CPU;
- otherwise (CPU backend, or the texture lives on another card) it is read back once: to_numpy().

The owner (who made the texture) wants it back soon: done() closes our handle and tells the owner, once.
The library calls it as soon as the picture is safe in its own copy; a frame that was replaced before
anyone used it is given back with discard().
"""
import ctypes as C
import threading
import uuid

import numpy as np

_k32 = C.WinDLL("kernel32") if hasattr(C, "WinDLL") else None
if _k32:
    _k32.CloseHandle.argtypes = [C.c_void_p]

IID_DEVICE1 = uuid.UUID("a04bfb29-08ef-43d6-a49c-a9bdbdcbe686").bytes_le
IID_TEX2D = uuid.UUID("6f15aaf2-d208-4e89-9ab4-489535d34f9c").bytes_le


class TEX2D_DESC(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ("width", "height", "mips", "array", "format", "samples", "quality",
                                          "usage", "bind", "cpu", "misc")]


class SharedTexture:
    is_shared_texture = True
    ndim = 3
    dtype = np.dtype(np.uint8)

    def __init__(self, handle, width, height, on_done=None):
        self.handle = handle      # NT handle in this process
        self.width, self.height = int(width), int(height)
        self._on_done = on_done
        self._lock = threading.Lock()
        self._done = False
        self._array = None        # once read back
        self.taken = False        # a converter took it (Stream): it gives it back itself
        self.pushed = False       # the program handed it on (so its source must not drop it)

    @property
    def shape(self):
        return self.height, self.width, 4

    @property
    def nbytes(self):
        return self.width * self.height * 4

    @property
    def alive(self):
        return not self._done

    def to_numpy(self):
        """HxWx4 BGRA, read back from the card once (then kept). Raises OSError once given back unread."""
        if self._array is None:
            if self._done:
                raise OSError("la textura ya se devolvió")
            self._array = _readback.read(self)
        return self._array

    def done(self):
        """Gives the texture back to its owner (once)."""
        with self._lock:
            if self._done:
                return
            self._done = True
        if _k32 and self.handle:
            _k32.CloseHandle(C.c_void_p(self.handle))
        if self._on_done:
            try:
                self._on_done()
            except Exception:
                pass

    def discard(self):
        """Replaced before anyone converted it."""
        if not self.taken:
            self.done()


class _Readback:
    """Reads a shared texture into memory with a device of our own on the card it lives on (tried in turn,
    the last one that worked first)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._devices = None      # [(name, dev, dev1, ctx)]
        self._last = 0
        self._staging = {}        # (card, w, h, fmt) -> staging texture

    def _open_devices(self):
        from . import gpu as G
        fn = C.WinDLL("d3d11").D3D11CreateDevice
        fn.argtypes = [G.VP, G.UINT, G.VP, G.UINT, G.VP, G.UINT, G.UINT, G.PV, G.VP, G.PV]
        fn.restype = C.HRESULT
        out = []
        for name, a in G._adapters():
            try:
                level, dev, ctx, dev1 = G.UINT(0xB000), G.VP(), G.VP(), G.VP()
                fn(a, 0, None, 0, C.byref(level), 1, 7, C.byref(dev), None, C.byref(ctx))
                G._qi(dev, IID_DEVICE1, C.byref(dev1))
                out.append((name, dev, dev1, ctx))
            except OSError:
                pass
            finally:
                G._release(a)
        return out

    def read(self, frame):
        from . import gpu as G
        with self._lock:
            if self._devices is None:
                self._devices = self._open_devices()
            order = [self._last] + [i for i in range(len(self._devices)) if i != self._last]
            for i in order:
                name, dev, dev1, ctx = self._devices[i]
                tex = G.VP()
                try:
                    G._open_shared1(dev1, C.c_void_p(frame.handle), IID_TEX2D, C.byref(tex))
                except OSError:
                    continue  # lives on another card
                try:
                    self._last = i
                    d = TEX2D_DESC()
                    G._tex_desc(tex, C.byref(d))
                    key = (i, d.width, d.height, d.format)
                    stg = self._staging.get(key)
                    if stg is None:
                        s = TEX2D_DESC(d.width, d.height, 1, 1, d.format, 1, 0, G.USAGE_STAGING, 0, G.CPU_READ, 0)
                        stg = G.VP()
                        G._create_tex2d(dev, C.byref(s), None, C.byref(stg))
                        self._staging[key] = stg
                    G._copy(ctx, stg, tex)
                    m = G.SUBRESOURCE()
                    G._map(ctx, stg, 0, G.MAP_READ, 0, C.byref(m))  # waits for the copy
                    try:
                        rows = np.ctypeslib.as_array(C.cast(m.data, C.POINTER(C.c_uint8)), (d.height, m.row))
                        return rows[:, :d.width * 4].reshape(d.height, d.width, 4).copy()
                    finally:
                        G._unmap(ctx, stg, 0)
                finally:
                    G._release(tex)
            raise OSError("ninguna GPU puede abrir la textura")


_readback = _Readback()
