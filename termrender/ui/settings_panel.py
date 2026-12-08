"""The library's settings panel: built from a Settings object, one row per field, plus the program's own rows.

    panel = settings_panel(renderer.settings, extra=[("FPS", Stepper(60, 5, 120, 5)), Button("Guardar")])
    ui.show(panel, anchor="center")

Changing a control changes the Settings object, which the renderer already watches (it compares them on
every frame). If something else changes the settings (a key shortcut), panel.sync() brings the controls up
to date. emits change(name, value) on the panel after every change.
"""
from .widgets import Label, Panel, Row, ScrollView, Select, Separator, Stepper, Toggle, Column

# Settings field -> (label, kind, spec). kind: "choice" (spec: value -> label), "bool", "num" (spec: minimum,
# maximum, step, format). The order here is the order in the panel.
FIELDS = {
    "color": ("Color", "choice", {"24bit": "24 bits", "256": "256 colores", "mono": "Un color"}),
    "charset": ("Alfabeto", "choice", {"blocks": "Bloques", "sextants": "Sextantes", "braille": "Braille",
                                       "ascii": "ASCII"}),
    "dual": ("Dos colores por celda", "bool", None),
    "fit": ("Ajuste", "choice", {"contain": "Proporción", "stretch": "Llenar"}),
    "scale": ("Tamaño de la imagen", "num", (0.1, 1.0, 0.05, lambda v: f"{v * 100:.0f} %")),
    "cell_aspect": ("Aspecto de celda", "num", (1.0, 3.0, 0.05, "{:.2f}")),
    "contrast": ("Contraste", "num", (0.1, 3.0, 0.1, "{:.1f}")),
    "gamma": ("Gamma", "num", (0.1, 3.0, 0.1, "{:.1f}")),
    "levels": ("Autoniveles", "bool", None),
    "dither": ("Tramado (un color)", "bool", None),
    "invert": ("Invertir (un color)", "bool", None),
    "boost": ("Realce (un color)", "num", (0.0, 2.0, 0.1, "{:.1f}")),
    "quant": ("Cuantización 24 bits", "num", (2, 8, 1, "{:.0f} bits")),
    "thr": ("Umbral de redibujado", "num", (0, 64, 2, "{:.0f}")),
    "budget": ("Cupo por fotograma", "num", (0, 5000, 100, lambda v: "sin límite" if v == 0 else f"{v:.0f} KB")),
    "native": ("Sin más detalle que el fotograma", "bool", None),
}
# what makes sense to change while watching; the rest stays available with fields=...
COMMON = ("color", "charset", "dual", "scale", "contrast", "gamma", "levels", "dither", "quant", "budget")


def _applies(name, st):
    """Is this field used with the current settings? (the rest are shown disabled)"""
    one_colour = st.color == "mono" or not st.dual
    if name in ("dither", "boost"):
        return one_colour
    if name == "invert":
        return st.color == "mono"
    if name == "quant":
        return st.color == "24bit"
    return True


def settings_panel(settings, extra=(), fields=COMMON, title="Ajustes", footer="", max_height=1000.0, **kw):
    """A Panel with one row per Settings field (fields: names from FIELDS, in that order) and, after a separator,
    the program's own rows: widgets, or (label, control) pairs. Scrolls if it does not fit."""
    rows, controls, labels = [], {}, {}
    for name in fields:
        label, kind, spec = FIELDS[name]
        value = getattr(settings, name)
        if kind == "choice":
            ctrl = Select(list(spec.items()), value=value)
        elif kind == "bool":
            ctrl = Toggle("", value=value)
        else:
            lo, hi, step, fmt = spec
            ctrl = Stepper(value, lo, hi, step, fmt=fmt)
        controls[name] = ctrl
        labels[name] = Label(label, grow=1)
        rows.append(Row(labels[name], ctrl, spacing=0.6))
    if extra:
        rows.append(Separator())
        for item in extra:
            rows.append(Row(Label(item[0], grow=1), item[1], spacing=0.6) if isinstance(item, tuple) else item)
    panel = Panel(ScrollView(Column(*rows, spacing=0.45), max_height=max_height), title=title, footer=footer,
                  closable=True, **kw)
    panel.settings, panel.controls = settings, controls

    def enable():
        for n, c in controls.items():
            on = _applies(n, settings)
            c.enabled = on
            c.invalidate()
            labels[n].tone = "text" if on else "muted"  # the row's label dims with its control
            labels[n].invalidate()

    def changed(name):
        def fn(_w, value):
            if getattr(settings, name) == value:
                return
            settings.update({name: value})
            enable()
            panel.emit("change", name, value)
        return fn

    for name, ctrl in controls.items():
        ctrl.on("change", changed(name))

    def sync():
        """Controls from the Settings object (after it changed outside the panel)."""
        for n, c in controls.items():
            v = getattr(settings, n)
            if isinstance(c, Toggle):
                c.value = v
            elif c.value != v:
                c._value = v
                c.invalidate()
        enable()

    panel.sync = sync
    enable()
    return panel
