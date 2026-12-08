"""TermRender: frames in, ANSI text out. It knows nothing about who makes the frames nor about
which terminal shows the text.

    r = Renderer(cols=200, rows=50)
    sys.stdout.buffer.write(r.render(frame))      # frame: HxWx3 uint8
"""
from . import config  # noqa: F401  (first: thread settings)
from .cpu import CpuBackend
from .renderer import Cells, Parts, Renderer, StaleFrame
from .shared import SharedTexture
from .settings import ASCII, CHARSETS, COLORS, Settings
from .stream import Stream
from .terminal import Terminal

warmup = CpuBackend.warmup
__all__ = ["Renderer", "Settings", "Stream", "Terminal", "Cells", "SharedTexture", "StaleFrame", "warmup", "COLORS", "CHARSETS", "ASCII"]
__version__ = "0.1.0"
