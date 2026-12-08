"""The basic widgets. All of them are ordinary subclasses of Widget / Container: a program's own
widgets are written the same way."""
import math

import numpy as np
from PIL import Image

from .canvas import Canvas
from .widget import Container, Widget

# ======================================================================================== containers


class Column(Container):
    """Children one below the other, as wide as the column. Children with grow share the spare height."""

    def natural_size(self, max_w, max_h):
        p, g = self.pad, self.gap
        kids = self.shown()
        w = h = 0
        for c in kids:
            cw, ch = c.measure(max_w - 2 * p, max(0, max_h - 2 * p - h))
            w, h = max(w, cw), h + ch
        h += g * max(0, len(kids) - 1)
        return w + 2 * p, h + 2 * p

    def arrange(self, rect):
        super().arrange(rect)
        x0, y0, x1, y1 = self.rect
        self._place((x0 + self.pad, y0 + self.pad, x1 - self.pad, y1 - self.pad))

    def _place(self, inner):
        x0, y0, x1, y1 = inner
        kids, g = self.shown(), self.gap
        sizes = [c.measure(x1 - x0, y1 - y0)[1] for c in kids]
        spare = (y1 - y0) - sum(sizes) - g * max(0, len(kids) - 1)
        grow = sum(c.grow for c in kids)
        y = y0
        for c, h in zip(kids, sizes):
            if spare > 0 and grow:
                h += spare * c.grow / grow
            c.arrange((x0, y, x1, y + h))
            y += h + g


class Row(Container):
    """Children side by side, centred in height. Children with grow share the spare width."""

    def natural_size(self, max_w, max_h):
        p, g = self.pad, self.gap
        kids = self.shown()
        w = h = 0
        for c in kids:
            cw, ch = c.measure(max(0, max_w - 2 * p - w), max_h - 2 * p)
            w, h = w + cw, max(h, ch)
        w += g * max(0, len(kids) - 1)
        return w + 2 * p, h + 2 * p

    def arrange(self, rect):
        super().arrange(rect)
        x0, y0, x1, y1 = self.rect
        p, g = self.pad, self.gap
        x0, y0, x1, y1 = x0 + p, y0 + p, x1 - p, y1 - p
        kids = self.shown()
        sizes = [c.measure(x1 - x0, y1 - y0) for c in kids]
        spare = (x1 - x0) - sum(s[0] for s in sizes) - g * max(0, len(kids) - 1)
        grow = sum(c.grow for c in kids)
        x = x0
        for c, (w, h) in zip(kids, sizes):
            if spare > 0 and grow:
                w += spare * c.grow / grow
            top = y0 + ((y1 - y0) - h) / 2
            c.arrange((x, top, x + w, top + h))
            x += w + g


class Stack(Container):
    """Children one over the other, all in the same rectangle (the last one on top)."""

    def natural_size(self, max_w, max_h):
        p = self.pad
        sizes = [c.measure(max_w - 2 * p, max_h - 2 * p) for c in self.shown()] or [(0, 0)]
        return max(s[0] for s in sizes) + 2 * p, max(s[1] for s in sizes) + 2 * p

    def arrange(self, rect):
        super().arrange(rect)
        x0, y0, x1, y1 = self.rect
        p = self.pad
        for c in self.shown():
            c.arrange((x0 + p, y0 + p, x1 - p, y1 - p))


class Panel(Column):
    """A card with an optional title. closable: Esc (or a click outside, if the UI says so) closes it."""

    def __init__(self, *children, title="", footer="", closable=False, padding=1.0, **kw):
        super().__init__(*children, padding=padding, **kw)
        self.title = title
        self.footer = footer
        self.closable = closable

    def _head(self):
        return 2.6 * self.u if self.title else 0

    def _foot(self):
        return 2.0 * self.u if self.footer else 0

    def natural_size(self, max_w, max_h):
        w, h = super().natural_size(max_w, max_h - self._head() - self._foot())
        if self.title:
            w = max(w, Canvas.text_width(self.title, self.font(1.3, True)) + 2.4 * self.u)
        if self.footer:
            w = max(w, Canvas.text_width(self.footer, self.font(0.85)) + 2.4 * self.u)
        return w, h + self._head() + self._foot()

    def arrange(self, rect):
        Widget.arrange(self, rect)
        x0, y0, x1, y1 = self.rect
        p = self.pad
        self._place((x0 + p, y0 + self._head() + (p if not self.title else p * 0.5), x1 - p, y1 - self._foot() - p))

    def draw(self, canvas):
        u, r = self.u, self.rect
        canvas.rect(r, fill=self.color("surface"), outline=self.color("line"), width=max(1, u / 10),
                    radius=self.theme.radius * 2 * u)
        if self.title:
            x0, y0, x1, _ = r
            canvas.text(x0 + 1.2 * u, y0 + 1.35 * u, Canvas.fit_text(self.title, self.font(1.3, True), x1 - x0 - 2.4 * u),
                        self.font(1.3, True), self.color("text"))
            hy = y0 + self._head() - 1
            canvas.line([(x0 + 0.6 * u, hy), (x1 - 0.6 * u, hy)], self.color("line"), max(1, u / 12))
        if self.footer:
            x0, _, x1, y1 = r
            canvas.text((x0 + x1) / 2, y1 - self._foot() / 2 - 0.2 * u,
                        Canvas.fit_text(self.footer, self.font(0.85), x1 - x0 - 2 * u), self.font(0.85),
                        self.color("muted"), anchor="mm")

    def on_escape(self):
        if self.closable:
            self.close()
            return True
        return False

    def close(self):
        ui = self.ui
        if ui:
            ui.hide(self)
        self.emit("close")


class ScrollView(Container):
    """One child that may be taller than the room it gets: the wheel scrolls it."""
    clips = True

    def __init__(self, child, max_height=12.0, **kw):
        super().__init__(child, **kw)
        self.max_height = max_height  # units
        self.offset = 0.0
        self._content_h = 0.0

    def natural_size(self, max_w, max_h):
        cw, ch = self.children[0].measure(max_w - 0.8 * self.u, 10 ** 6)
        return cw + 0.8 * self.u, min(ch, self.max_height * self.u, max_h)

    def arrange(self, rect):
        super().arrange(rect)
        x0, y0, x1, y1 = self.rect
        child = self.children[0]
        self._content_h = child.measure(x1 - x0 - 0.8 * self.u, 10 ** 6)[1]
        self.offset = max(0.0, min(self.offset, self._content_h - (y1 - y0)))
        child.arrange((x0, y0 - self.offset, x1 - 0.8 * self.u, y0 - self.offset + self._content_h))

    def scroll_to(self, offset):
        self.offset = offset
        self.arrange(self.rect)
        self.invalidate()

    def can_scroll(self):
        return bool(self.rect) and self._content_h > self.rect[3] - self.rect[1] + 0.5

    def reveal(self, w):
        """Scroll just enough for w (somewhere inside) to be in view."""
        if not w.rect or not self.rect:
            return
        _, y0, _, y1 = self.rect
        _, wy0, _, wy1 = w.rect
        margin = 0.3 * self.u
        if wy0 < y0:
            self.scroll_to(self.offset - (y0 - wy0) - margin)
        elif wy1 > y1:
            self.scroll_to(self.offset + (wy1 - y1) + margin)

    def on_wheel(self, ev):
        if self._content_h <= self.rect[3] - self.rect[1]:
            return False
        self.scroll_to(self.offset + ev.dy * 3 * self.u)
        return True

    def draw(self, canvas):
        x0, y0, x1, y1 = self.rect
        view = y1 - y0
        if self._content_h > view:
            u = self.u
            bar = max(u, view * view / self._content_h)
            top = y0 + (view - bar) * self.offset / max(1, self._content_h - view)
            canvas.rect((x1 - 0.45 * u, top, x1 - 0.15 * u, top + bar), fill=self.color("line"), radius=0.15 * u)


# ======================================================================================== content


class Label(Widget):
    def __init__(self, text="", size=1.0, bold=False, color="text", align="left", wrap=False, **kw):
        super().__init__(**kw)
        self._text = text
        self.size, self.bold, self.tone, self.align, self.wrap = size, bold, color, align, wrap
        self._lines = [text]

    @property
    def text(self):
        return self._text

    @text.setter
    def text(self, v):
        if v != self._text:
            self._text = v
            self.relayout()

    def _wrap(self, max_w):
        f = self.font(self.size, self.bold)
        lines = []
        for para in self._text.split("\n"):
            if not self.wrap:
                lines.append(para)
                continue
            line = ""
            for word in para.split(" "):
                cand = (line + " " + word) if line else word
                if line and f.getlength(cand) > max_w + 2:  # +2: whole-pixel rectangles must not add a line
                    lines.append(line)
                    line = word
                else:
                    line = cand
            lines.append(line)
        return lines

    def natural_size(self, max_w, max_h):
        f = self.font(self.size, self.bold)
        self._lines = self._wrap(max_w)
        w = max((f.getlength(s) for s in self._lines), default=0)
        return math.ceil(w) + 1, 1.45 * self.size * self.u * max(1, len(self._lines))

    def arrange(self, rect):
        super().arrange(rect)
        self._lines = self._wrap(self.rect[2] - self.rect[0])

    def draw(self, canvas):
        f = self.font(self.size, self.bold)
        x0, y0, x1, y1 = self.rect
        lh = 1.45 * self.size * self.u
        color = self.color(self.tone if self.enabled else "muted")
        for i, line in enumerate(self._lines):
            cy = y0 + lh * (i + 0.5)
            s = Canvas.fit_text(line, f, x1 - x0)
            if self.align == "center":
                canvas.text((x0 + x1) / 2, cy, s, f, color, anchor="mm")
            elif self.align == "right":
                canvas.text(x1, cy, s, f, color, anchor="rm")
            else:
                canvas.text(x0, cy, s, f, color)


class Separator(Widget):
    def natural_size(self, max_w, max_h):
        return 0, 0.6 * self.u

    def draw(self, canvas):
        x0, y0, x1, y1 = self.rect
        canvas.line([(x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2)], self.color("line"), max(1, self.u / 12))


def _to_pil(image):
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image.convert("RGBA")
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[2] == 3:
        a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    return Image.fromarray(a.astype(np.uint8), "RGBA")


class Icon(Widget):
    """A picture (PIL image or RGBA/RGB array) at size x size units."""

    def __init__(self, image=None, size=1.2, **kw):
        super().__init__(**kw)
        self.size = size
        self._pic = _to_pil(image)

    def set(self, image):
        self._pic = _to_pil(image)
        self.invalidate()

    def natural_size(self, max_w, max_h):
        return self.size * self.u, self.size * self.u

    def draw(self, canvas):
        if self._pic is not None:
            canvas.image(self._pic, self.rect)


class Layer(Widget):
    """An RGBA picture made by someone else (the SideViewer layer Electron paints), usually anchored
    "fill". The pointer is on it only where it has paint."""

    def __init__(self, image=None, **kw):
        super().__init__(**kw)
        self._pic = None
        self._alpha = None
        self.set(image, redraw=False)

    def set(self, image, redraw=True):
        self._pic = _to_pil(image)
        self._alpha = None if self._pic is None else np.asarray(self._pic)[..., 3]
        if redraw:
            self.invalidate()

    def natural_size(self, max_w, max_h):
        return (self._pic.size if self._pic else (0, 0))

    def draw(self, canvas):
        if self._pic is not None:
            canvas.image(self._pic, self.rect)

    def hit(self, x, y):
        if not super().hit(x, y) or self._alpha is None:
            return False
        x0, y0, x1, y1 = self.rect
        h, w = self._alpha.shape
        ix = int((x - x0) * w / max(1, x1 - x0))
        iy = int((y - y0) * h / max(1, y1 - y0))
        return 0 <= ix < w and 0 <= iy < h and self._alpha[iy, ix] > 8


class ProgressBar(Widget):
    def __init__(self, value=0.0, **kw):
        super().__init__(**kw)
        self._value = value

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        v = max(0.0, min(1.0, float(v)))
        if v != self._value:
            self._value = v
            self.invalidate()

    def natural_size(self, max_w, max_h):
        return 10 * self.u, 0.7 * self.u

    def draw(self, canvas):
        x0, y0, x1, y1 = self.rect
        r = (y1 - y0) / 2
        canvas.rect(self.rect, fill=self.color("surface_alt"), radius=r)
        if self._value > 0:
            canvas.rect((x0, y0, x0 + max(2 * r, (x1 - x0) * self._value), y1), fill=self.color("accent"), radius=r)


# ======================================================================================== controls


class Control(Widget):
    """Base of the focusable controls: a box that changes colour under the pointer and when held."""
    focusable = True
    hover_redraw = True

    def box_fill(self):
        if not self.enabled:
            return self.color("surface_alt")
        if self.pressed:
            return self.color("pressed")
        return self.color("hover" if self.hovered else "surface_alt")

    def draw_box(self, canvas, r=None, fill=None):
        canvas.rect(r or self.rect, fill=fill or self.box_fill(), radius=self.theme.radius * self.u)
        self.focus_ring(canvas, r)

    def on_press(self, ev):
        self.pressed = True
        self.invalidate()
        return True

    def on_release(self, ev):
        self.pressed = False
        self.invalidate()
        return True

    def takes_wheel(self):
        """The wheel changes the value only when it cannot be meant for scrolling: the control has the focus, or
        nothing around it scrolls. Otherwise scrolling a panel over it would change values by accident."""
        if self.focused:
            return True
        p = self.parent
        while p is not None:
            if getattr(p, "can_scroll", lambda: False)():
                return False
            p = p.parent
        return True

    @staticmethod
    def is_activate(ev):
        return ev.kind == "key" and ev.key == "Enter" or ev.kind == "text" and ev.text == " "


class Button(Control):
    """kind: "normal", "accent" or "danger". emits click."""

    def __init__(self, text="", kind="normal", **kw):
        super().__init__(**kw)
        self.text, self.kind = text, kind

    def natural_size(self, max_w, max_h):
        return Canvas.text_width(self.text, self.font()) + 2.4 * self.u, 2.1 * self.u

    def box_fill(self):
        if self.kind != "normal" and self.enabled and not self.pressed:
            c = self.color("accent" if self.kind == "accent" else "danger")
            return tuple(min(255, int(v * (1.12 if self.hovered else 1.0))) for v in c[:3]) + (255,)
        return super().box_fill()

    def draw(self, canvas):
        self.draw_box(canvas)
        x0, y0, x1, y1 = self.rect
        tone = "accent_text" if self.kind != "normal" else ("text" if self.enabled else "muted")
        canvas.text((x0 + x1) / 2, (y0 + y1) / 2, Canvas.fit_text(self.text, self.font(), x1 - x0 - self.u),
                    self.font(), self.color(tone), anchor="mm")

    def on_click(self, ev):
        self.emit("click")
        return True

    def on_key(self, ev):
        if self.is_activate(ev):
            self.emit("click")
            return True
        return False

    def on_text(self, text):
        if text == " ":
            self.emit("click")
            return True
        return False


class Toggle(Control):
    """Yes/no with a label. emits change(value)."""

    def __init__(self, text="", value=False, **kw):
        super().__init__(**kw)
        self.text = text
        self._value = bool(value)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        if bool(v) != self._value:
            self._value = bool(v)
            self.invalidate()

    def set(self, v):
        if bool(v) != self._value:
            self.value = v
            self.emit("change", self._value)

    def natural_size(self, max_w, max_h):
        return Canvas.text_width(self.text, self.font()) + 4.2 * self.u, 2.1 * self.u

    def box_fill(self):
        return self.color("hover") if self.hovered and self.enabled else (0, 0, 0, 0)

    def draw(self, canvas):
        u = self.u
        x0, y0, x1, y1 = self.rect
        if self.hovered and self.enabled:
            canvas.rect(self.rect, fill=self.color("hover"), radius=self.theme.radius * u)
        self.focus_ring(canvas)
        cy = (y0 + y1) / 2
        canvas.text(x0 + 0.6 * u, cy, Canvas.fit_text(self.text, self.font(), x1 - x0 - 4 * u), self.font(),
                    self.color("text" if self.enabled else "muted"))
        tw, th = 2.4 * u, 1.3 * u
        tr = (x1 - 0.6 * u - tw, cy - th / 2, x1 - 0.6 * u, cy + th / 2)
        on = self._value and self.enabled  # a disabled toggle keeps its position but loses the accent colour
        canvas.rect(tr, fill=self.color("accent" if on else "line"), radius=th / 2)
        k = th * 0.78
        kx = tr[2] - th / 2 - k / 2 if self._value else tr[0] + th / 2 - k / 2
        canvas.ellipse((kx, cy - k / 2, kx + k, cy + k / 2), fill=self.color("text" if self.enabled else "muted"))

    def on_click(self, ev):
        self.set(not self._value)
        return True

    def on_key(self, ev):
        if self.is_activate(ev):
            self.set(not self._value)
            return True
        if ev.key in ("ArrowLeft", "ArrowRight"):
            self.set(ev.key == "ArrowRight")
            return True
        return False

    def on_text(self, text):
        if text == " ":
            self.set(not self._value)
            return True
        return False


def _options(options):
    """[(value, label)] from a list of values, of (value, label) pairs, or a dict."""
    if isinstance(options, dict):
        return list(options.items())
    return [o if isinstance(o, tuple) else (o, str(o)) for o in options]


class RadioGroup(Control):
    """One of several options, all in view. emits change(value)."""
    hover_redraw = True

    def __init__(self, options, value=None, **kw):
        super().__init__(**kw)
        self.options = _options(options)
        self._value = value if value is not None else (self.options[0][0] if self.options else None)
        self._hot = None

    @property
    def value(self):
        return self._value

    def set(self, v):
        if v != self._value:
            self._value = v
            self.invalidate()
            self.emit("change", v)

    def _row_h(self):
        return 1.9 * self.u

    def natural_size(self, max_w, max_h):
        f = self.font()
        w = max((f.getlength(lbl) for _, lbl in self.options), default=0)
        return w + 3 * self.u, self._row_h() * len(self.options)

    def _index_at(self, y):
        i = int((y - self.rect[1]) // self._row_h())
        return i if 0 <= i < len(self.options) else None

    def draw(self, canvas):
        u, rh = self.u, self._row_h()
        x0, y0, x1, _ = self.rect
        for i, (v, lbl) in enumerate(self.options):
            ry = y0 + i * rh
            if i == self._hot and self.enabled:
                canvas.rect((x0, ry, x1, ry + rh), fill=self.color("hover"), radius=self.theme.radius * u)
            cy = ry + rh / 2
            r = 0.55 * u
            canvas.ellipse((x0 + 0.5 * u, cy - r, x0 + 0.5 * u + 2 * r, cy + r), outline=self.color("muted"),
                           width=max(1, u / 9))
            if v == self._value:
                k = r * 0.55
                cx = x0 + 0.5 * u + r
                canvas.ellipse((cx - k, cy - k, cx + k, cy + k), fill=self.color("accent"))
            canvas.text(x0 + 2 * u, cy, Canvas.fit_text(lbl, self.font(), x1 - x0 - 2.4 * u), self.font(),
                        self.color("text" if self.enabled else "muted"))
        self.focus_ring(canvas)

    def on_move(self, ev):
        i = self._index_at(ev.y)
        if i != self._hot:
            self._hot = i
            self.invalidate()
        return True

    def on_hover(self, inside):
        if not inside:
            self._hot = None
        self.invalidate()
        return False

    def on_click(self, ev):
        i = self._index_at(ev.y)
        if i is not None:
            self.set(self.options[i][0])
        return True

    def _step(self, d):
        vals = [v for v, _ in self.options]
        i = vals.index(self._value) if self._value in vals else 0
        self.set(vals[max(0, min(len(vals) - 1, i + d))])

    def on_key(self, ev):
        if ev.key in ("ArrowUp", "ArrowDown"):
            self._step(-1 if ev.key == "ArrowUp" else 1)
            return True
        return False

    def on_wheel(self, ev):
        if not self.takes_wheel():
            return False
        self._step(ev.dy)
        return True


class Spinner(Control):
    """Base of Select and Stepper: ‹ value › with the arrows, the wheel and ← →."""

    def label(self):
        return ""

    def step(self, d):
        pass

    def natural_size(self, max_w, max_h):
        return self.min_width() + 4.4 * self.u, 2.1 * self.u

    def min_width(self):
        return Canvas.text_width(self.label(), self.font(1.0, True))

    def _part(self, x):
        x0, _, x1, _ = self.rect
        if x < x0 + 2.2 * self.u:
            return -1
        if x >= x1 - 2.2 * self.u:
            return 1
        return 0

    def draw(self, canvas):
        self.draw_box(canvas)
        u = self.u
        x0, y0, x1, y1 = self.rect
        cy = (y0 + y1) / 2
        f, fb = self.font(1.2, True), self.font(1.0, True)
        arrow = self.color("accent" if self.enabled else "muted")
        canvas.text(x0 + 1.1 * u, cy, "‹", f, arrow, anchor="mm")
        canvas.text(x1 - 1.1 * u, cy, "›", f, arrow, anchor="mm")
        canvas.text((x0 + x1) / 2, cy, Canvas.fit_text(self.label(), fb, x1 - x0 - 4.4 * u), fb,
                    self.color("text" if self.enabled else "muted"), anchor="mm")

    def on_click(self, ev):
        part = self._part(ev.x)
        if part:
            self.step(part)
        else:
            self.activate()
        return True

    def activate(self):
        self.step(1)

    def on_wheel(self, ev):
        if not self.takes_wheel():
            return False
        self.step(-ev.dy or ev.dx)
        return True

    def on_key(self, ev):
        if ev.key in ("ArrowLeft", "ArrowRight"):
            self.step(-1 if ev.key == "ArrowLeft" else 1)
            return True
        if self.is_activate(ev):
            self.activate()
            return True
        return False


class Select(Spinner):
    """One of several options: ‹ › cycle them; a click in the middle (or Enter) opens the list.
    emits change(value)."""

    def __init__(self, options, value=None, **kw):
        super().__init__(**kw)
        self.options = _options(options)
        self._value = value if value is not None else (self.options[0][0] if self.options else None)

    @property
    def value(self):
        return self._value

    def set(self, v):
        if v != self._value:
            self._value = v
            self.invalidate()
            self.emit("change", v)

    def label(self):
        return next((lbl for v, lbl in self.options if v == self._value), str(self._value))

    def min_width(self):
        fb = self.font(1.0, True)
        return max((Canvas.text_width(lbl, fb) for _, lbl in self.options), default=0)

    def step(self, d):
        vals = [v for v, _ in self.options]
        if not vals:
            return
        i = vals.index(self._value) if self._value in vals else 0
        self.set(vals[(i + d) % len(vals)])

    def activate(self):
        ui = self.ui
        if not ui or len(self.options) < 2:
            self.step(1)
            return
        vals = [v for v, _ in self.options]
        lst = List([lbl for _, lbl in self.options], selected=vals.index(self._value) if self._value in vals else 0,
                   rows=min(10, len(vals)))

        def pick(_w, i):
            ui.hide(lst)
            self.set(vals[i])
            self.focus()

        lst.on("activate", pick).on("pick", pick)
        lst.pick_on_click = True
        ui.popup(lst, self)


class Stepper(Spinner):
    """A number: ‹ › change it by step. emits change(value)."""

    def __init__(self, value=0, minimum=0, maximum=100, step=1, fmt="{:g}", **kw):
        super().__init__(**kw)
        self.minimum, self.maximum, self.step_size, self.fmt = minimum, maximum, step, fmt
        self._value = value

    @property
    def value(self):
        return self._value

    def set(self, v):
        v = min(self.maximum, max(self.minimum, v))
        if isinstance(self.step_size, float):
            v = round(v, 6)
        if v != self._value:
            self._value = v
            self.invalidate()
            self.emit("change", v)

    def label(self):
        return self.fmt(self._value) if callable(self.fmt) else self.fmt.format(self._value)

    def min_width(self):
        fb = self.font(1.0, True)
        f = self.fmt if callable(self.fmt) else self.fmt.format
        return max(Canvas.text_width(f(v), fb) for v in (self.minimum, self.maximum, self._value))

    def step(self, d):
        self.set(self._value + d * self.step_size)


class Slider(Control):
    """A value between minimum and maximum, dragging. emits change(value)."""

    def __init__(self, value=0.0, minimum=0.0, maximum=1.0, step=None, **kw):
        super().__init__(**kw)
        self.minimum, self.maximum = minimum, maximum
        self.step_size = step or (maximum - minimum) / 20
        self._value = value

    @property
    def value(self):
        return self._value

    def set(self, v):
        v = min(self.maximum, max(self.minimum, v))
        if v != self._value:
            self._value = v
            self.invalidate()
            self.emit("change", v)

    def natural_size(self, max_w, max_h):
        return 10 * self.u, 1.8 * self.u

    def _track(self):
        x0, y0, x1, y1 = self.rect
        return x0 + 0.8 * self.u, x1 - 0.8 * self.u, (y0 + y1) / 2

    def _from_x(self, x):
        a, b, _ = self._track()
        f = max(0.0, min(1.0, (x - a) / max(1, b - a)))
        v = self.minimum + f * (self.maximum - self.minimum)
        if self.step_size:
            v = self.minimum + round((v - self.minimum) / self.step_size) * self.step_size
        self.set(v)

    def draw(self, canvas):
        u = self.u
        a, b, cy = self._track()
        f = (self._value - self.minimum) / max(1e-9, self.maximum - self.minimum)
        kx = a + (b - a) * f
        canvas.rect((a, cy - 0.18 * u, b, cy + 0.18 * u), fill=self.color("line"), radius=0.18 * u)
        canvas.rect((a, cy - 0.18 * u, kx, cy + 0.18 * u), fill=self.color("accent"), radius=0.18 * u)
        k = 0.65 * u * (1.15 if self.hovered or self.pressed else 1.0)
        canvas.ellipse((kx - k, cy - k, kx + k, cy + k), fill=self.color("text"))
        self.focus_ring(canvas)

    def on_press(self, ev):
        super().on_press(ev)
        self._from_x(ev.x)
        return True

    def on_drag(self, ev):
        self._from_x(ev.x)
        return True

    def on_wheel(self, ev):
        if not self.takes_wheel():
            return False
        self.set(self._value - ev.dy * self.step_size)
        return True

    def on_key(self, ev):
        if ev.key in ("ArrowLeft", "ArrowRight"):
            self.set(self._value + (self.step_size if ev.key == "ArrowRight" else -self.step_size))
            return True
        if ev.key in ("Home", "End"):
            self.set(self.minimum if ev.key == "Home" else self.maximum)
            return True
        return False


class TextInput(Control):
    """One line of text: cursor, ← → Home End, Backspace Delete (Ctrl: a word), Ctrl+U clears, paste.
    emits change(text) and submit(text) (Enter)."""

    def __init__(self, value="", placeholder="", **kw):
        super().__init__(**kw)
        self._value = value
        self.placeholder = placeholder
        self.cursor = len(value)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        self._value = v
        self.cursor = len(v)
        self.invalidate()

    def _set(self, v, cursor):
        changed = v != self._value
        self._value, self.cursor = v, max(0, min(len(v), cursor))
        self.invalidate()
        if changed:
            self.emit("change", v)

    def natural_size(self, max_w, max_h):
        return 14 * self.u, 2.2 * self.u

    def box_fill(self):
        return self.color("hover") if (self.hovered or self.focused) and self.enabled else self.color("surface_alt")

    def draw(self, canvas):
        self.draw_box(canvas)
        u = self.u
        x0, y0, x1, y1 = self.rect
        f = self.font()
        cy = (y0 + y1) / 2
        room = x1 - x0 - 1.6 * u
        if not self._value and not self.focused:
            canvas.text(x0 + 0.8 * u, cy, Canvas.fit_text(self.placeholder, f, room), f, self.color("muted"))
            return
        # keep the cursor in view: show the end of what is before it if needed
        before = self._value[:self.cursor]
        start = 0
        while start < len(before) and f.getlength(before[start:]) > room - u:
            start += 1
        shown = self._value[start:]
        canvas.text(x0 + 0.8 * u, cy, Canvas.fit_text(shown, f, room, ellipsis=""), f, self.color("text"))
        if self.focused:
            cx = x0 + 0.8 * u + f.getlength(self._value[start:self.cursor])
            canvas.rect((cx, cy - 0.65 * u, cx + max(2, u / 7), cy + 0.65 * u), fill=self.color("accent"))

    def on_press(self, ev):
        super().on_press(ev)
        # cursor where the click is
        f = self.font()
        x = ev.x - self.rect[0] - 0.8 * self.u
        best = len(self._value)
        for i in range(len(self._value) + 1):
            if f.getlength(self._value[:i]) >= x:
                best = i
                break
        self.cursor = best
        self.invalidate()
        return True

    @staticmethod
    def _word_left(s, i):
        while i > 0 and s[i - 1] == " ":
            i -= 1
        while i > 0 and s[i - 1] != " ":
            i -= 1
        return i

    @staticmethod
    def _word_right(s, i):
        while i < len(s) and s[i] == " ":
            i += 1
        while i < len(s) and s[i] != " ":
            i += 1
        return i

    def on_key(self, ev):
        s, c, k = self._value, self.cursor, ev.key
        if k == "Enter":
            self.emit("submit", s)
            return True
        if k == "Backspace" and c:
            j = self._word_left(s, c) if ev.ctrl else c - 1
            self._set(s[:j] + s[c:], j)
            return True
        if k == "Delete" and c < len(s):
            j = self._word_right(s, c) if ev.ctrl else c + 1
            self._set(s[:c] + s[j:], c)
            return True
        if k in ("ArrowLeft", "ArrowRight"):
            if ev.ctrl:
                c = self._word_left(s, c) if k == "ArrowLeft" else self._word_right(s, c)
            else:
                c += -1 if k == "ArrowLeft" else 1
            self.cursor = max(0, min(len(s), c))
            self.invalidate()
            return True
        if k in ("Home", "End"):
            self.cursor = 0 if k == "Home" else len(s)
            self.invalidate()
            return True
        if ev.ctrl and k == "u":
            self._set("", 0)
            return True
        return k in ("Backspace", "Delete")  # at the ends: used, nothing to do

    def on_text(self, text):
        text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        s, c = self._value, self.cursor
        self._set(s[:c] + text + s[c:], c + len(text))
        return True


class List(Control):
    """Rows to choose from: items are text or (text, subtitle). Wheel scrolls, ↑ ↓ move, Enter or a
    double click activate. emits select(index) and activate(index) (pick(index) on one click if
    pick_on_click, as in a drop-down)."""

    def __init__(self, items=(), selected=None, rows=8, **kw):
        super().__init__(**kw)
        self.items = list(items)
        self.selected = selected
        self.rows = rows
        self.top = 0
        self._hot = None
        self.pick_on_click = False
        if selected is not None:
            self._reveal(selected)

    def set_items(self, items, selected=None):
        self.items = list(items)
        self.selected = selected
        self.top = 0
        self.relayout()

    def _two_lines(self):
        return any(isinstance(it, tuple) for it in self.items)

    def _row_h(self):
        return (2.9 if self._two_lines() else 1.9) * self.u

    def natural_size(self, max_w, max_h):
        f = self.font()
        w = max((f.getlength(it[0] if isinstance(it, tuple) else str(it)) for it in self.items), default=4 * self.u)
        return w + 2.4 * self.u, self._row_h() * max(1, min(self.rows, len(self.items)))

    def _visible_rows(self):
        # +1: the rectangle is in whole pixels and may come out a hair short of n rows
        return max(1, int((self.rect[3] - self.rect[1] + 1) // self._row_h()))

    def _reveal(self, i):
        if self.rect[3] > self.rect[1]:
            n = self._visible_rows()
        else:
            n = self.rows
        if i < self.top:
            self.top = i
        elif i >= self.top + n:
            self.top = i - n + 1

    def _index_at(self, y):
        i = self.top + int((y - self.rect[1]) // self._row_h())
        return i if 0 <= i < len(self.items) else None

    def draw(self, canvas):
        u, rh = self.u, self._row_h()
        x0, y0, x1, y1 = self.rect
        canvas.rect(self.rect, fill=self.color("surface_alt"), radius=self.theme.radius * u)
        n = self._visible_rows()
        f, fs = self.font(), self.font(0.82)
        for k in range(n):
            i = self.top + k
            if i >= len(self.items):
                break
            ry = y0 + k * rh
            r = (x0 + 0.15 * u, ry + 0.1 * u, x1 - 0.15 * u, ry + rh - 0.1 * u)
            if i == self.selected:
                canvas.rect(r, fill=self.color("selection"), radius=self.theme.radius * u)
                canvas.rect((r[0], r[1] + 0.3 * u, r[0] + max(2, u / 6), r[3] - 0.3 * u), fill=self.color("accent"))
            elif i == self._hot:
                canvas.rect(r, fill=self.color("hover"), radius=self.theme.radius * u)
            it = self.items[i]
            room = x1 - x0 - 1.8 * u
            if isinstance(it, tuple):
                canvas.text(x0 + 0.8 * u, ry + rh * 0.36, Canvas.fit_text(str(it[0]), f, room), f, self.color("text"))
                canvas.text(x0 + 0.8 * u, ry + rh * 0.7, Canvas.fit_text(str(it[1]), fs, room), fs, self.color("muted"))
            else:
                canvas.text(x0 + 0.8 * u, ry + rh / 2, Canvas.fit_text(str(it), f, room), f, self.color("text"))
        if len(self.items) > n:  # scroll bar
            view = y1 - y0
            bar = max(u, view * n / len(self.items))
            top = y0 + (view - bar) * self.top / max(1, len(self.items) - n)
            canvas.rect((x1 - 0.4 * u, top, x1 - 0.15 * u, top + bar), fill=self.color("line"), radius=0.12 * u)
        self.focus_ring(canvas)

    def box_fill(self):
        return self.color("surface_alt")

    def on_move(self, ev):
        i = self._index_at(ev.y)
        if i != self._hot:
            self._hot = i
            self.invalidate()
        return True

    def on_hover(self, inside):
        if not inside:
            self._hot = None
        self.invalidate()
        return False

    def select(self, i, emit=True):
        if i is None or not self.items:
            return
        i = max(0, min(len(self.items) - 1, i))
        self._reveal(i)
        if i != self.selected:
            self.selected = i
            if emit:
                self.emit("select", i)
        self.invalidate()

    def on_press(self, ev):
        super().on_press(ev)
        self.select(self._index_at(ev.y))
        return True

    def on_click(self, ev):
        i = self._index_at(ev.y)
        if i is not None and self.pick_on_click:
            self.emit("pick", i)
        return True

    def on_double_click(self, ev):
        i = self._index_at(ev.y)
        if i is not None:
            self.emit("activate", i)
        return True

    def on_wheel(self, ev):
        n = self._visible_rows()
        top = max(0, min(max(0, len(self.items) - n), self.top + ev.dy * 3))
        if top != self.top:
            self.top = top
            self.invalidate()
        return True

    def on_key(self, ev):
        k = ev.key
        cur = self.selected if self.selected is not None else -1
        n = self._visible_rows()
        moves = {"ArrowUp": cur - 1, "ArrowDown": cur + 1, "Home": 0, "End": len(self.items) - 1,
                 "PageUp": cur - n, "PageDown": cur + n}
        if k in moves:
            self.select(moves[k])
            return True
        if k == "Enter" and self.selected is not None:
            self.emit("activate", self.selected)
            return True
        return False


class Dialog(Panel):
    """A modal question: text and buttons. emits result(label) (None on Esc) and closes itself.
    ui.show(Dialog(...), modal=True)."""

    def __init__(self, title="", text="", buttons=("Aceptar",), default=0, **kw):
        super().__init__(title=title, closable=True, **kw)
        self.add(Label(text, wrap=True))
        row = Row(spacing=0.6)
        self.buttons = []
        for i, lbl in enumerate(buttons):
            b = Button(lbl, kind="accent" if i == default else "normal")
            b.on("click", lambda _w, lbl=lbl: self._answer(lbl))
            self.buttons.append(b)
            row.add(b)
        self.add(row)
        self.default = default

    def natural_size(self, max_w, max_h):
        w, h = super().natural_size(min(max_w, 30 * self.u), max_h)
        return max(w, 18 * self.u), h

    def _answer(self, label):
        ui = self.ui
        if ui:
            ui.hide(self)
        self.emit("result", label)

    def on_escape(self):
        self._answer(None)
        return True


# ======================================================================================== kit-managed


class ToastBox(Widget):
    """The pill of UI.toast()."""

    def __init__(self, text, until):
        super().__init__()
        self.text, self.until = text, until

    def natural_size(self, max_w, max_h):
        return Canvas.text_width(self.text, self.font(1.05)) + 2.4 * self.u, 2.4 * self.u

    def draw(self, canvas):
        x0, y0, x1, y1 = self.rect
        canvas.rect(self.rect, fill=self.color("surface"), outline=self.color("line"), width=max(1, self.u / 10),
                    radius=(y1 - y0) / 2)
        canvas.text((x0 + x1) / 2, (y0 + y1) / 2, Canvas.fit_text(self.text, self.font(1.05), x1 - x0 - self.u),
                    self.font(1.05), self.color("text"), anchor="mm")

    def hit(self, x, y):
        return False  # never in the way


class TooltipBox(ToastBox):
    def __init__(self, text):
        super().__init__(text, 0)

    def natural_size(self, max_w, max_h):
        return Canvas.text_width(self.text, self.font(0.85)) + 1.4 * self.u, 1.7 * self.u

    def draw(self, canvas):
        x0, y0, x1, y1 = self.rect
        canvas.rect(self.rect, fill=self.color("surface_alt"), outline=self.color("line"), width=1,
                    radius=self.theme.radius * self.u)
        canvas.text((x0 + x1) / 2, (y0 + y1) / 2, self.text, self.font(0.85), self.color("text"), anchor="mm")


__all__ = ["Column", "Row", "Stack", "Panel", "ScrollView", "Label", "Separator", "Icon", "Layer", "ProgressBar",
           "Control", "Button", "Toggle", "RadioGroup", "Spinner", "Select", "Stepper", "Slider", "TextInput", "List",
           "Dialog", "ToastBox", "TooltipBox"]
