"""Small kernels of the GPU path (apart from converter.py: touching it compiles everything again)."""
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True, nogil=True)
def unpack(src, gi, fg, bg, wide):
    """Cells as the card gives them (fg | glyph << 24, bg | glyph high << 24) -> separate arrays."""
    rows, cols = gi.shape
    for r in prange(rows):
        i = r * cols * 2
        for c in range(cols):
            a = src[i]
            b = src[i + 1]
            i += 2
            g = np.int32(a >> np.uint32(24))
            if wide:
                g |= np.int32(b >> np.uint32(24)) << 8
            gi[r, c] = g
            fg[r, c, 0] = np.uint8(a & np.uint32(255))
            fg[r, c, 1] = np.uint8((a >> np.uint32(8)) & np.uint32(255))
            fg[r, c, 2] = np.uint8((a >> np.uint32(16)) & np.uint32(255))
            bg[r, c, 0] = np.uint8(b & np.uint32(255))
            bg[r, c, 1] = np.uint8((b >> np.uint32(8)) & np.uint32(255))
            bg[r, c, 2] = np.uint8((b >> np.uint32(16)) & np.uint32(255))


def warmup():
    z = np.zeros((1, 1, 3), np.uint8)
    unpack(np.zeros(2, np.uint32), np.zeros((1, 1), np.int32), z, z.copy(), False)
