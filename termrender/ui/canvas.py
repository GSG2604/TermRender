"""Drawing for widgets: a PIL picture plus an offset, so that a widget always draws in the coordinates
of the whole UI while the kit only redraws (and clips to) the part that changed."""
from PIL import Image, ImageDraw, ImageFont

_fonts = {}


def font(path, size):
    size = max(6, int(round(size)))
    key = (path, size)
    f = _fonts.get(key)
    if f is None:
        try:
            f = ImageFont.truetype(path, size)
        except OSError:
            f = ImageFont.load_default(size)
        _fonts[key] = f
    return f


def composite(dst, src, x, y):
    """alpha_composite of src at (x, y) in dst, cutting what falls outside (PIL refuses negative places)."""
    x, y = int(x), int(y)
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(src.width, dst.width - x), min(src.height, dst.height - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    part = src if (sx0, sy0, sx1, sy1) == (0, 0, src.width, src.height) else src.crop((sx0, sy0, sx1, sy1))
    dst.alpha_composite(part, (x + sx0, y + sy0))


def _alpha(c):
    return 255 if len(c) < 4 else c[3]


def _clean(c):
    """None for a colour that would draw nothing."""
    return None if c is None or _alpha(c) == 0 else c


def _translucent(*colors):
    return any(c is not None and _alpha(c) < 255 for c in colors)


def intersect(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


class Canvas:
    """img covers the UI rectangle (ox, oy, ox + width, oy + height); what falls outside is cut."""

    def __init__(self, img, ox=0, oy=0):
        self.img = img
        self.ox, self.oy = ox, oy
        self.d = ImageDraw.Draw(img)

    @property
    def area(self):
        return (self.ox, self.oy, self.ox + self.img.width, self.oy + self.img.height)

    def _box(self, r):
        return [r[0] - self.ox, r[1] - self.oy, r[2] - self.ox, r[3] - self.oy]

    # PIL draws by replacing pixels: a translucent colour would punch a hole in what is under it (a
    # control over its panel). Translucent shapes are drawn apart and blended over instead.
    def _shape(self, kind, r, fill, outline, width, radius=0):
        fill, outline = _clean(fill), _clean(outline)
        if fill is None and outline is None:
            return
        x0, y0, x1, y1 = (int(round(v)) for v in r)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return
        w = max(1, int(round(width))) if outline else 0
        if _translucent(fill, outline):
            tmp = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
            d, box = ImageDraw.Draw(tmp), [0, 0, x1 - x0 - 1, y1 - y0 - 1]
        else:
            tmp, d, box = None, self.d, [x0 - self.ox, y0 - self.oy, x1 - self.ox - 1, y1 - self.oy - 1]
        if kind == "ellipse":
            d.ellipse(box, fill=fill, outline=outline, width=w)
        elif radius >= 1:
            d.rounded_rectangle(box, radius=min(radius, (x1 - x0) / 2, (y1 - y0) / 2), fill=fill, outline=outline,
                                width=w)
        else:
            d.rectangle(box, fill=fill, outline=outline, width=w)
        if tmp is not None:
            composite(self.img, tmp, x0 - self.ox, y0 - self.oy)

    def rect(self, r, fill=None, outline=None, width=1, radius=0):
        self._shape("rect", r, fill, outline, width, max(0, radius))

    def ellipse(self, r, fill=None, outline=None, width=1):
        self._shape("ellipse", r, fill, outline, width)

    def line(self, points, fill, width=1):
        self.d.line([(x - self.ox, y - self.oy) for x, y in points], fill=fill, width=max(1, int(round(width))))

    def polygon(self, points, fill):
        self.d.polygon([(x - self.ox, y - self.oy) for x, y in points], fill=fill)

    def text(self, x, y, s, f, fill, anchor="lm"):
        if s:
            self.d.text((x - self.ox, y - self.oy), s, font=f, fill=fill, anchor=anchor)

    @staticmethod
    def text_width(s, f):
        return f.getlength(s) if s else 0.0

    @staticmethod
    def fit_text(s, f, width, ellipsis="…"):
        """s cut (with an ellipsis) so that it fits in width."""
        if f.getlength(s) <= width:
            return s
        while s and f.getlength(s + ellipsis) > width:
            s = s[:-1]
        return s + ellipsis if s else ""

    def image(self, picture, r):
        """An RGBA PIL image, scaled into r and blended over what is there."""
        x0, y0, x1, y1 = (int(round(v)) for v in r)
        if x1 <= x0 or y1 <= y0:
            return
        pic = picture if picture.size == (x1 - x0, y1 - y0) else picture.resize((x1 - x0, y1 - y0), Image.LANCZOS)
        composite(self.img, pic, x0 - self.ox, y0 - self.oy)

    def sub(self, r):
        """A transparent canvas for the part r of this one (to draw clipped); put it back with blend()."""
        return Canvas(Image.new("RGBA", (max(1, int(r[2] - r[0])), max(1, int(r[3] - r[1]))), (0, 0, 0, 0)),
                      int(r[0]), int(r[1]))

    def blend(self, other):
        """Puts a sub() canvas back, blended over what is here."""
        composite(self.img, other.img, other.ox - self.ox, other.oy - self.oy)
