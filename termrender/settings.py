"""What can be adjusted in the conversion. Can be changed at any time: the renderer notices."""
import unicodedata
from dataclasses import asdict, dataclass, fields

COLORS = ("mono", "256", "24bit")
CHARSETS = ("ascii", "blocks", "sextants", "braille")
FITS = ("contain", "stretch")
ASCII = "".join(chr(c) for c in range(32, 127))  # default dictionary of charset="ascii"


def check_glyphs(text):
    """The dictionary without repeated characters; each must take exactly one cell."""
    chars = "".join(dict.fromkeys(text))
    if len(chars) < 2:
        raise ValueError("glyphs: at least two different characters")
    for ch in chars:
        if not ch.isprintable() or unicodedata.combining(ch) or unicodedata.east_asian_width(ch) in "WF":
            raise ValueError(f"glyphs: {ch!r} does not take exactly one cell")
    return chars


@dataclass
class Settings:
    color: str = "24bit"
    charset: str = "blocks"
    glyphs: str = ASCII        # dictionary of charset="ascii": chosen by the shape they have in the font
    dual: bool = True          # two colors per cell (text + background)
    quant: int = 5             # 24-bit: bits kept per channel
    thr: int = 8               # 24-bit: a cell is sent again only if a channel moved more than this
    tile_thr: int = 6          # a cell is converted again only if a pixel channel moved more than this
    contrast: float = 1.0
    gamma: float = 1.0
    boost: float = 0.5         # one color: brighten sparse glyphs
    invert: bool = False       # mono
    dither: bool = True        # blocks/sextants/braille with one color
    levels: bool = True        # stretch the frame's real gray range before choosing glyphs
    gap: int = 4               # rewrite up to this many unchanged cells instead of jumping
    budget: int = 800          # KB per frame (0 = no limit); the rest goes in the next ones
    fit: str = "contain"       # contain = keep the proportions, stretch = fill the area
    cell_aspect: float = 2.0   # cell height / width
    scale: float = 1.0         # fraction of the area used
    native: bool = True        # contain: no more detail than the frame has

    def __post_init__(self):
        self.check()

    def check(self):
        for name, allowed in (("color", COLORS), ("charset", CHARSETS), ("fit", FITS)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}: expected one of {allowed}")
        self.glyphs = check_glyphs(self.glyphs)
        self.quant = min(8, max(2, int(self.quant)))
        self.scale = min(1.0, max(0.05, float(self.scale)))
        self.cell_aspect = max(0.1, float(self.cell_aspect))
        self.budget = max(0, int(self.budget))

    def update(self, values):
        """From a dict (a config file); unknown keys are ignored."""
        known = {f.name for f in fields(self)}
        if "glyphs" in values and "charset" not in values:
            self.charset = "ascii"  # a dictionary of its own is no use with the others
        for k, v in values.items():
            if k in known:
                setattr(self, k, v)
        self.check()
        return self

    def as_dict(self):
        return asdict(self)
