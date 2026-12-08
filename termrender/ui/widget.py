"""Widget: what every piece of the kit is, ours and each program's. A custom widget inherits from it
(or from Container if it has children) and overrides only what it needs:

    measure(max_w, max_h) -> (w, h)    how big it wants to be (pixels)
    arrange(rect)                      where it goes (containers place their children here)
    draw(canvas)                       paint itself in self.rect (children are drawn by the kit)
    hit(x, y)                          is the point on it (default: its rectangle)
    on_hover(inside), on_move(ev), on_press(ev), on_release(ev), on_click(ev), on_double_click(ev),
    on_drag(ev), on_wheel(ev), on_key(ev), on_text(text), on_focus(focused), on_escape()
                                       return True when the event was used (it then stops there)

The kit sets hovered / pressed / focused. A widget calls invalidate() when it must be drawn again and
relayout() when its size may have changed. Programs listen without inheriting: widget.on("click", fn).
"""


class Widget:
    focusable = False     # gets the keyboard (Tab stops here)
    hover_redraw = False  # looks different under the pointer: redraw on enter/leave
    clips = False         # children are cut to this widget's rectangle (ScrollView)

    def __init__(self, *, style=None, tooltip=None, visible=True, enabled=True, grow=0, width=None, height=None,
                 name=None):
        self.parent = None
        self.children = []
        self.style = dict(style or {})   # theme tokens of this widget only
        self.tooltip = tooltip
        self._visible = visible
        self._enabled = enabled
        self.grow = grow                  # share of the spare room in a Row / Column
        self.width = width                # fixed size in units (None = its natural size)
        self.height = height
        self.name = name
        self.rect = (0, 0, 0, 0)
        self.hovered = self.pressed = self.focused = False
        self._handlers = {}
        self._ui = None                   # set on the top widget by UI.show
        self._theme_cache = None

    # ---- tree
    @property
    def ui(self):
        w = self
        while w.parent is not None:
            w = w.parent
        return w._ui

    def add(self, *widgets):
        for w in widgets:
            if w.parent is not None:
                w.parent.remove(w)
            w.parent = self
            self.children.append(w)
        self.relayout()
        return self

    def remove(self, w):
        if w in self.children:
            ui = self.ui
            if ui:
                ui._forget(w)
            self.children.remove(w)
            w.parent = None
            self.relayout()

    def walk(self):
        """This widget and all below it, in drawing order."""
        yield self
        for c in self.children:
            yield from c.walk()

    # ---- state
    @property
    def visible(self):
        return self._visible

    @visible.setter
    def visible(self, v):
        if v != self._visible:
            self._visible = v
            self.relayout()

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, v):
        if v != self._enabled:
            self._enabled = v
            self.invalidate()

    # ---- metrics
    @property
    def theme(self):
        ui = self.ui
        base = ui.theme if ui else None
        if base is None:
            from .theme import Theme
            base = Theme.blue()
        if not self.style:
            return base
        if self._theme_cache is None or self._theme_cache[0] is not base:
            self._theme_cache = (base, base.with_(**self.style))
        return self._theme_cache[1]

    @property
    def u(self):
        """One unit in pixels (about a line of body text)."""
        ui = self.ui
        return ui.unit if ui else 16.0

    def font(self, size=1.0, bold=False):
        from .canvas import font
        return font(self.theme.font_path(bold), size * self.u)

    def color(self, token):
        return getattr(self.theme, token)

    # ---- changes
    def invalidate(self):
        ui = self.ui
        if ui:
            ui._damage(self.rect)

    def relayout(self):
        """Its size may have changed. Inside a ScrollView that keeps its own size (a log that grows),
        only that view is placed and drawn again, not the whole UI."""
        ui = self.ui
        if not ui:
            return
        node = self
        while node.parent is not None:
            p = node.parent
            if p.clips and p.rect[2] > p.rect[0]:
                x0, y0, x1, y1 = p.rect
                if abs(p.measure(x1 - x0, 10 ** 6)[1] - (y1 - y0)) < 1:
                    p.arrange(p.rect)
                    p.invalidate()
                    return
            node = p
        ui._relayout()

    # ---- events to the program
    def on(self, name, fn):
        self._handlers.setdefault(name, []).append(fn)
        return self

    def emit(self, name, *args):
        for fn in list(self._handlers.get(name, ())):
            fn(self, *args)

    # ---- geometry (override)
    def natural_size(self, max_w, max_h):
        return 0, 0

    def measure(self, max_w, max_h):
        w, h = self.natural_size(max_w, max_h)
        if self.width is not None:
            w = self.width * self.u
        if self.height is not None:
            h = self.height * self.u
        return min(w, max_w), min(h, max_h)

    def arrange(self, rect):
        self.rect = tuple(int(round(v)) for v in rect)

    def draw(self, canvas):
        pass

    def hit(self, x, y):
        x0, y0, x1, y1 = self.rect
        return self._visible and x0 <= x < x1 and y0 <= y < y1

    # ---- events (override; True = used)
    def on_hover(self, inside):
        if self.hover_redraw:
            self.invalidate()
        return False

    def on_press(self, ev):
        return bool(self._handlers.get("click"))  # clickable as soon as someone listens to "click"

    def on_release(self, ev):
        return False

    def on_click(self, ev):
        if self._handlers.get("click"):
            self.emit("click")
            return True
        return False

    def on_double_click(self, ev):
        return False

    def on_drag(self, ev):
        return False

    def on_move(self, ev):
        """The pointer moved over this widget (the deepest one under it), no button held."""
        return False

    def on_wheel(self, ev):
        return False

    def on_key(self, ev):
        return False

    def on_text(self, text):
        return False

    def on_focus(self, focused):
        if self.focusable:
            self.invalidate()

    def on_escape(self):
        """Esc reached this widget without anyone using it: True = handled (e.g. a panel closes)."""
        return False

    # ---- helpers for drawing
    def focus_ring(self, canvas, r=None, radius=None):
        if self.focused:
            u = self.u
            canvas.rect(r or self.rect, outline=self.color("accent"), width=max(1, u * 0.12),
                        radius=self.theme.radius * u if radius is None else radius)

    def focus(self):
        ui = self.ui
        if ui:
            ui.set_focus(self)

    def __repr__(self):
        return f"<{type(self).__name__}{' ' + self.name if self.name else ''} {self.rect}>"


class Container(Widget):
    """A widget with children. The kit draws and routes events to the children itself; a container
    only says how big it is (measure) and where each child goes (arrange)."""

    def __init__(self, *children, padding=0.0, spacing=None, **kw):
        super().__init__(**kw)
        self.padding = padding      # units
        self.spacing = spacing      # units (None = theme spacing)
        if children:
            self.add(*children)

    @property
    def gap(self):
        return (self.theme.spacing if self.spacing is None else self.spacing) * self.u

    @property
    def pad(self):
        return self.padding * self.u

    def shown(self):
        return [c for c in self.children if c.visible]
