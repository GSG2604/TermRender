"""UI: the root of the kit. It places what is shown, routes the input, keeps the focus and the hover,
and draws only what changed into an Overlay at the grid's size.

    ui = UI()                                   # Theme.blue() unless another is given
    panel = ui.show(Panel(..., title="Ajustes"), anchor="center")
    ui.sync(renderer)                           # grid and pixel shape, after each layout change
    used = ui.handle(event)                     # terminal tuples or Event; False = give it to the content
    ui.tick()                                   # toasts and tooltips (each loop turn; cheap)
    frame = ui.compose(frame)                   # frame at the grid's size with the UI over it
"""
import math
import time

import cv2
import numpy as np
from PIL import Image

from .canvas import Canvas, intersect
from .events import ALT, CTRL, Event
from .layer import Overlay
from .theme import Theme
from .widgets import ToastBox, TooltipBox

ANCHORS = ("center", "top", "bottom", "left", "right", "top-left", "top-right", "bottom-left", "bottom-right",
           "fill", "free", "below", "at")
TOOLTIP_DELAY = 0.6
DOUBLE_CLICK = 0.45


class Slot:
    def __init__(self, widget, anchor, margin, pos, modal, popup, owner):
        self.widget, self.anchor, self.margin, self.pos = widget, anchor, margin, pos
        self.modal, self.popup, self.owner = modal, popup, owner


class UI:
    def __init__(self, theme=None):
        self._theme = theme or Theme.blue()
        self.slots = []
        self.focus_widget = None
        self.capture = None
        self.hover = []
        self.pointer = (-1.0, -1.0)
        self._last_click = (0.0, None)
        self._layout_needed = True
        self._full = True
        self._damages = []
        self._painted = None              # union of what the last full redraw painted (to clear it next time)
        self.cell_px = None               # one terminal cell in screen pixels, when the terminal says
        self._fit = 1.0                   # < 1 when what is shown would not fit at the theme's scale
        self._registry = {}
        # view: the grid in cells and the picture in pixels
        self.cols = self.rows = 1
        self.top = self.left = 0
        self.tw = self.th = self.ph = 0   # target width/height (grid pixels) and square-pixel height
        self._img = None
        self.overlay = None
        self._toasts = []                 # (ToastBox)
        self._tip_widget = None
        self._tip_since = 0.0
        self._tip_box = None

    # ======================================================================== view
    @property
    def theme(self):
        return self._theme

    @theme.setter
    def theme(self, t):
        self._theme = t
        for s in self.slots:
            for w in s.widget.walk():
                w._theme_cache = None
        self._relayout()

    @property
    def unit(self):
        if not self.ph:
            return 16.0 * self._theme.scale
        t = self._theme
        if t.sizing == "cells":
            base = t.unit_cells * self.ph / self.rows  # square pixels per grid row
        elif t.sizing == "screen":  # a share of the picture
            base = min(self.ph / t.screen_lines, self.tw / (t.screen_lines * 46 / 22))
        else:  # "physical": unit_px pixels of the real screen, whatever the font size (1:1 at a 1 px font)
            base = t.unit_px / self.screen_px_per_px()
        return max(2.0, base * t.scale * self._fit)

    def screen_px_per_px(self):
        """Real screen pixels per pixel of the UI's picture: from the terminal's cell size in pixels
        (query_pixels / set_cell_pixels) or, without it, assuming the picture is ui_width pixels wide."""
        if self.cell_px and self.ph:
            return self.cell_px[1] * self.rows / self.ph  # square pixels: the height says it
        return self._theme.ui_width / max(1, self.tw)

    def set_cell_pixels(self, width, height):
        """One terminal cell in screen pixels (the reply to CSI 16 t; termrender.input gives it as an event)."""
        px = (int(width), int(height)) if width and height else None
        if px != self.cell_px:
            self.cell_px = px
            self._relayout()

    @staticmethod
    def query_pixels(term):
        """Asks the terminal for its cell size in pixels; the reply arrives as an input event that handle()
        takes. Terminals that do not answer leave the UI on the ui_width assumption."""
        term.write(b"\x1b[16t")

    def _fit_to_view(self):
        """The theme's scale is the largest the UI gets. A panel taller than the picture scrolls (its ScrollView
        takes the height there is); only if it still does not fit (too wide, or nothing in it scrolls) every
        unit shrinks together until it fits, as a last resort instead of spilling off the screen."""
        self._fit = 1.0
        need = 1.0
        for s in self.slots:
            if s.anchor == "fill" or s.popup or isinstance(s.widget, ToastBox):
                continue
            m = 2 * s.margin * self.unit
            w, h = s.widget.measure(10 ** 6, 10 ** 6)  # its whole size, nothing clipped
            # sized in cells: shrinking costs legibility, so ScrollViews give up what they can by scrolling
            # first (each keeps ~3 units in view). Sized as a share of the screen: the whole panel fits, like
            # TermBrowser's first overlay (shrinking keeps the proportions).
            slack = 0.0
            if self._theme.sizing != "screen":  # cells and physical: scroll first, like an app
                slack = sum(max(0.0, sv.measure(10 ** 6, 10 ** 6)[1] - 3 * self.unit)
                            for sv in s.widget.walk() if hasattr(sv, "can_scroll"))
            room = self.ph - m
            if w > 0:
                need = min(need, (self.tw - m) / w)
            if h - slack > room > 0:
                need = min(need, room / (h - slack))
        if need < 1.0:
            self._fit = max(0.15, need * 0.97)
            for s in self.slots:
                for w in s.widget.walk():
                    w._theme_cache = None

    def set_view(self, cols, rows, top, left, width, height, sub_aspect=1.0):
        """The grid (cells and where it starts) and its picture: width x height pixels, each pixel
        sub_aspect times taller than wide (the kit draws on square pixels and squeezes at the end)."""
        self.cols, self.rows, self.top, self.left = max(1, cols), max(1, rows), top, left
        ph = max(1, int(round(height * sub_aspect)))
        if (width, height, ph) != (self.tw, self.th, self.ph):
            self.tw, self.th, self.ph = int(width), int(height), ph
            self._img = Image.new("RGBA", (self.tw, self.ph), (0, 0, 0, 0))
            self.overlay = Overlay(self.tw, self.th)
            self._relayout()

    def sync(self, renderer):
        """Takes the grid from a termrender.Renderer (call it after each resize / settings change)."""
        g = renderer.grid
        if not g:
            return False
        cols, rows, top, left = g
        sw, sh = renderer.backend.sample
        self.set_view(cols, rows, top, left, cols * sw, rows * sh, renderer.settings.cell_aspect * sw / sh)
        return True

    def cell_to_xy(self, col, row):
        return ((col - self.left + 0.5) * self.tw / self.cols, (row - self.top + 0.5) * self.ph / self.rows)

    # ======================================================================== showing
    def register(self, name, cls):
        """A widget type by name, for build()."""
        self._registry[name] = cls

    def build(self, spec):
        """A widget tree from a dict: {"type": "panel", "title": ..., "children": [...], ...}."""
        from . import widgets as W
        spec = dict(spec)
        kind = spec.pop("type")
        children = [self.build(c) for c in spec.pop("children", [])]
        cls = self._registry.get(kind) or getattr(W, kind[:1].upper() + kind[1:], None)
        if cls is None:
            raise ValueError(f"widget desconocido: {kind}")
        w = cls(**spec)
        if children:
            w.add(*children)
        return w

    def show(self, widget, anchor="center", margin=1.0, pos=None, modal=False, focus=True, popup=False, owner=None):
        if anchor not in ANCHORS:
            raise ValueError(f"anchor={anchor!r}")
        self.hide(widget, refocus=False)
        widget.parent = None
        widget._ui = self
        self.slots.append(Slot(widget, anchor, margin, pos, modal, popup, owner))
        self._relayout()
        if focus:
            first = next((w for w in widget.walk() if w.focusable and w.visible and w.enabled), None)
            if first is not None:
                self.set_focus(first)
        return widget

    def popup(self, widget, owner):
        """A drop-down under (or over) owner; a click outside closes it."""
        return self.show(widget, anchor="below", owner=owner, popup=True)

    def hide(self, widget, refocus=True):
        slot = next((s for s in self.slots if s.widget is widget), None)
        if slot is None:
            return
        self._forget(widget)
        self.slots.remove(slot)
        self._damage(widget.rect, all_layers=True)
        if slot.modal:
            self._full = True
        if refocus and self.focus_widget is None:
            if slot.owner is not None and self.shown(slot.owner):
                self.set_focus(slot.owner)

    def shown(self, widget):
        """widget, or the top widget it belongs to, is on screen."""
        while widget.parent is not None:
            widget = widget.parent
        return any(s.widget is widget for s in self.slots)

    @property
    def visible(self):
        return any(not isinstance(s.widget, ToastBox) for s in self.slots)

    @property
    def wants_keyboard(self):
        """The keyboard is the kit's: something of it has the focus, or a modal is open."""
        return self.focus_widget is not None or self._modal_index() is not None

    def toast(self, text, seconds=2.5):
        for t in self._toasts:
            self.hide(t)
        box = ToastBox(text, time.monotonic() + seconds)
        self._toasts = [box]
        self.show(box, anchor="bottom", margin=1.2, focus=False)
        return box

    # ======================================================================== focus
    def set_focus(self, w):
        if w is self.focus_widget:
            return
        old, self.focus_widget = self.focus_widget, w
        if old is not None:
            old.focused = False
            old.on_focus(False)
        if w is not None:
            w.focused = True
            w.on_focus(True)
            # a control reached with the keyboard inside a ScrollView must be visible: scroll just enough
            p = w.parent
            while p is not None:
                if hasattr(p, "reveal"):
                    p.reveal(w)
                p = p.parent

    def _scope(self):
        """Slots the pointer and keyboard can reach: from the top modal up (or all)."""
        m = self._modal_index()
        return self.slots[m:] if m is not None else self.slots

    def _modal_index(self):
        for i in range(len(self.slots) - 1, -1, -1):
            if self.slots[i].modal:
                return i
        return None

    def _focusables(self):
        scope = self._scope()
        top = None
        if self.focus_widget is not None:
            root = self.focus_widget
            while root.parent is not None:
                root = root.parent
            top = next((s for s in scope if s.widget is root), None)
        if top is None:
            top = next((s for s in reversed(scope) if not isinstance(s.widget, ToastBox)), None)
        if top is None:
            return []
        return [w for w in top.widget.walk() if w.focusable and w.visible and w.enabled and self._really_visible(w)]

    @staticmethod
    def _really_visible(w):
        while w is not None:
            if not w.visible:
                return False
            w = w.parent
        return True

    def _focus_step(self, d):
        ws = self._focusables()
        if not ws:
            return False
        i = ws.index(self.focus_widget) if self.focus_widget in ws else (-1 if d > 0 else 0)
        self.set_focus(ws[(i + d) % len(ws)])
        return True

    # ======================================================================== changes
    def _relayout(self):
        self._layout_needed = True

    def _damage(self, rect, all_layers=False):
        x0, y0, x1, y1 = rect
        if x1 > x0 and y1 > y0:
            self._damages.append(rect)

    def _forget(self, top):
        for w in top.walk():
            if w is self.focus_widget:
                self.set_focus(None)
            if w is self.capture:
                self.capture = None
            if w in self.hover:
                w.hovered = False
                self.hover.remove(w)
            if w is self._tip_widget:
                self._tip_widget = None

    @property
    def dirty(self):
        return self._layout_needed or self._full or bool(self._damages)

    # ======================================================================== layout and drawing
    def _place(self, slot):
        w, W, H, u = slot.widget, self.tw, self.ph, self.unit
        m = slot.margin * u
        if slot.anchor == "fill":
            w.arrange((m, m, W - m, H - m))
            return
        ww, hh = w.measure(max(1, W - 2 * m), max(1, H - 2 * m))
        a = slot.anchor
        if a == "below" and slot.owner is not None:
            ox0, oy0, ox1, oy1 = slot.owner.rect
            ww = max(ww, ox1 - ox0)
            x, y = ox0, oy1 + 0.2 * u
            if y + hh > H - m and oy0 - hh - 0.2 * u >= m:
                y = oy0 - hh - 0.2 * u
        elif a in ("free", "at") and slot.pos is not None:
            if a == "free":  # pos = centre as fractions of the picture
                x, y = slot.pos[0] * W - ww / 2, slot.pos[1] * H - hh / 2
            else:            # pos = top-left in pixels
                x, y = slot.pos
        else:
            x = {"left": m, "top-left": m, "bottom-left": m,
                 "right": W - ww - m, "top-right": W - ww - m, "bottom-right": W - ww - m}.get(a, (W - ww) / 2)
            y = {"top": m, "top-left": m, "top-right": m,
                 "bottom": H - hh - m, "bottom-left": H - hh - m, "bottom-right": H - hh - m}.get(a, (H - hh) / 2)
        x = max(0, min(W - ww, x))
        y = max(0, min(H - hh, y))
        w.arrange((x, y, x + ww, y + hh))

    def _draw_tree(self, w, canvas, clip):
        if not w.visible:
            return
        if intersect(w.rect, clip):
            w.draw(canvas)
        if not w.children:
            return
        if w.clips:
            inner = intersect(clip, w.rect)
            if not inner:
                return
            sub = canvas.sub(inner)
            for c in w.children:
                self._draw_tree(c, sub, inner)
            canvas.blend(sub)
        else:
            for c in w.children:
                self._draw_tree(c, canvas, clip)

    def render(self):
        """Brings the Overlay up to date (only the part that changed). Returns True if it changed."""
        if not self.tw:
            return False
        if self._layout_needed:
            self._layout_needed = False
            self._fit_to_view()
            for s in self.slots:
                self._place(s)
            self._full = True
        if self._full:
            # only where something is now, and where something was (to clear it): not the whole picture
            if self._modal_index() is not None:
                now = (0, 0, self.tw, self.ph)
            else:
                rects = [s.widget.rect for s in self.slots if s.widget.visible]
                now = (min(r[0] for r in rects), min(r[1] for r in rects),
                       max(r[2] for r in rects), max(r[3] for r in rects)) if rects else None
            parts = [r for r in (now, self._painted) if r]
            self._painted = now
            if not parts:
                self._full = False
                return False
            region = intersect((min(r[0] for r in parts) - 2, min(r[1] for r in parts) - 2,
                                max(r[2] for r in parts) + 2, max(r[3] for r in parts) + 2), (0, 0, self.tw, self.ph))
        elif self._damages:
            xs0, ys0, xs1, ys1 = zip(*self._damages)
            region = intersect((min(xs0) - 2, min(ys0) - 2, max(xs1) + 2, max(ys1) + 2), (0, 0, self.tw, self.ph))
        else:
            return False
        self._full = False
        self._damages = []
        if not region:
            return False
        x0, y0, x1, y1 = (int(v) for v in region)
        canvas = Canvas(Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0)), x0, y0)
        m = self._modal_index()
        for i, s in enumerate(self.slots):
            if i == m:
                canvas.rect((0, 0, self.tw, self.ph), fill=self._theme.backdrop)
            self._draw_tree(s.widget, canvas, (x0, y0, x1, y1))
        self._img.paste(canvas.img, (x0, y0))
        # the region at the grid's size (squeezed back from square pixels)
        if self.ph == self.th:
            ty0, ty1, part = y0, y1, np.asarray(canvas.img)
        else:
            ty0 = int(y0 * self.th / self.ph)
            ty1 = min(self.th, math.ceil(y1 * self.th / self.ph))
            sy0 = int(ty0 * self.ph / self.th)
            sy1 = min(self.ph, math.ceil(ty1 * self.ph / self.th))
            src = np.asarray(self._img.crop((x0, sy0, x1, sy1)))
            part = cv2.resize(src, (x1 - x0, max(1, ty1 - ty0)), interpolation=cv2.INTER_AREA)
        self.overlay.update(part, x0, ty0)
        return True

    def layer(self):
        """The Overlay, up to date."""
        self.render()
        return self.overlay

    def compose(self, frame):
        """frame (RGB) at the grid's size with the UI over it (a new array; frame is not touched)."""
        out = frame if frame.shape[1] == self.tw and frame.shape[0] == self.th else None
        if out is None:
            out = cv2.resize(frame, (self.tw, self.th), interpolation=cv2.INTER_AREA)
        else:
            out = out.copy()
        return self.layer().apply(out)

    # ======================================================================== time
    def tick(self, now=None):
        """Toasts that end and tooltips that are due. Returns True if something changed."""
        now = time.monotonic() if now is None else now
        changed = False
        for t in list(self._toasts):
            if now >= t.until:
                self.hide(t)
                self._toasts.remove(t)
                changed = True
        w = self._tip_widget
        if w is not None and self._tip_box is None and self.capture is None and w.hovered \
                and now - self._tip_since >= TOOLTIP_DELAY and w.tooltip:
            u = self.unit
            self._tip_box = TooltipBox(w.tooltip)
            self.show(self._tip_box, anchor="at", pos=(self.pointer[0] + 0.8 * u, self.pointer[1] + 1.2 * u),
                      margin=0.2, focus=False)
            changed = True
        return changed

    def _hide_tip(self):
        if self._tip_box is not None:
            self.hide(self._tip_box)
            self._tip_box = None

    # ======================================================================== input
    def _path_at(self, x, y):
        for s in reversed(self._scope()):
            w = s.widget
            if not w.hit(x, y):
                continue
            path = [w]
            while True:
                nxt = next((c for c in reversed(w.children) if c.visible and c.hit(x, y)), None)
                if nxt is None:
                    return path
                path.append(nxt)
                w = nxt
        return []

    def _set_hover(self, path):
        for w in [w for w in self.hover if w not in path]:
            w.hovered = False
            w.on_hover(False)
        for w in [w for w in path if w not in self.hover]:
            w.hovered = True
            w.on_hover(True)
        self.hover = list(path)

    def _from_term(self, t):
        kind = t[0]
        if kind == "mouse":
            _, k, button, col, row, mods = t
            x, y = self.cell_to_xy(col, row)
            return Event({"move": "move", "press": "press", "release": "release"}[k], x, y, button, mods)
        if kind == "wheel":
            _, dx, dy, col, row, mods = t
            x, y = self.cell_to_xy(col, row)
            return Event("wheel", x, y, mods=mods, dx=dx, dy=dy)
        if kind == "key":
            return Event("key", key=t[1], mods=t[2])
        if kind == "ctrl":
            return Event("key", key=t[1], mods=t[2] | CTRL)
        if kind == "text":
            if t[2] & ALT:
                return Event("key", key=t[1], mods=t[2])
            return Event("text", text=t[1], mods=t[2])
        if kind == "paste":
            return Event("paste", text=t[1])
        return None

    def handle(self, ev):
        """An input event (terminal tuple or Event). True = the kit used it; False = it is the content's."""
        if isinstance(ev, tuple) and ev and ev[0] == "report":
            if ev[1] == "cell_px":  # the terminal's answer to query_pixels(): the UI's real size on screen
                self.set_cell_pixels(ev[2], ev[3])
            return True
        if not isinstance(ev, Event):
            ev = self._from_term(ev)
            if ev is None:
                return False
        if ev.kind in ("move", "press", "release", "wheel"):
            return self._pointer(ev)
        return self._keyboard(ev)

    def _inside_popup(self, path):
        pops = [s for s in self.slots if s.popup]
        if not pops:
            return True
        return bool(path) and path[0] is pops[-1].widget

    def _pointer(self, ev):
        self.pointer = (ev.x, ev.y)
        modal = self._modal_index() is not None
        if ev.kind == "move":
            if self.capture is not None:
                self.capture.on_drag(ev)
                return True
            path = self._path_at(ev.x, ev.y)
            self._set_hover(path)
            for w in reversed(path):
                if w.enabled and w.on_move(ev):
                    break
            tip = next((w for w in reversed(path) if w.tooltip), None)
            if tip is not self._tip_widget:
                self._hide_tip()
                self._tip_widget, self._tip_since = tip, time.monotonic()
            return bool(path) or modal
        self._hide_tip()
        if ev.kind == "press":
            path = self._path_at(ev.x, ev.y)
            if not self._inside_popup(path):
                for s in [s for s in self.slots if s.popup]:
                    self.hide(s.widget)
                return True  # the click that closes a drop-down does nothing else
            if not path:
                if not modal:
                    self.set_focus(None)
                return modal
            target = next((w for w in reversed(path) if w.focusable and w.enabled), None)
            self.set_focus(target)  # a click on a panel's background or a label takes the focus away too
            for w in reversed(path):
                if w.enabled and w.on_press(ev):
                    self.capture = w
                    w.pressed = True
                    break
            return True
        if ev.kind == "release":
            cap, self.capture = self.capture, None
            if cap is None:
                return bool(self._path_at(ev.x, ev.y)) or modal
            cap.pressed = False
            cap.on_release(ev)
            if cap.enabled and cap.hit(ev.x, ev.y) and self.shown(cap):
                now = time.monotonic()
                t, last = self._last_click
                ev.clicks = 2 if last is cap and now - t < DOUBLE_CLICK else 1
                self._last_click = (now if ev.clicks == 1 else 0.0, cap)
                cap.on_click(ev)
                if ev.clicks == 2 and self.shown(cap):
                    cap.on_double_click(ev)
            return True
        # wheel
        path = self._path_at(ev.x, ev.y)
        for w in reversed(path):
            if w.enabled and w.on_wheel(ev):
                return True
        return bool(path) or modal

    def _keyboard(self, ev):
        w = self.focus_widget
        while w is not None:
            if w.enabled:
                if ev.kind == "key" and w.on_key(ev):
                    return True
                if ev.kind in ("text", "paste") and w.on_text(ev.text):
                    return True
            w = w.parent
        if ev.kind == "key":
            k = ev.key
            if k == "Tab":
                return self._focus_step(-1 if ev.shift else 1) or self.wants_keyboard
            if k in ("ArrowUp", "ArrowDown") and self.focus_widget is not None:
                self._focus_step(-1 if k == "ArrowUp" else 1)
                return True
            if k == "Escape":
                pops = [s for s in self.slots if s.popup]
                if pops:
                    self.hide(pops[-1].widget)
                    return True
                w = self.focus_widget
                while w is not None:
                    if w.on_escape():
                        return True
                    w = w.parent
                for s in reversed(self._scope()):
                    if s.widget.on_escape():
                        return True
        return self.wants_keyboard
