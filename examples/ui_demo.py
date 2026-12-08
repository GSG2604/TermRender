"""termrender.ui with every widget, over a moving background. Ctrl+Q quits.

Everything is connected: the left panel drives the background (pause, shape, palette, speed, zoom),
the right one is a list and a log of what happens. Hover, click, wheel, drag, Tab, arrows, Enter and
Esc all work, with the mouse or without it.
    run_ui_demo.bat
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from termrender import Renderer, Stream, Terminal, warmup  # noqa: E402

import numpy as np  # noqa: E402

from termrender.input import TermInput  # noqa: E402
from termrender.ui import (UI, Button, Column, Dialog, Icon, Label, Layer, List, Panel, ProgressBar,  # noqa: E402
                           RadioGroup, Row, ScrollView, Select, Separator, Slider, Stepper, TextInput, Theme, Toggle)

W, H = 320, 180
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
PALETTES = {
    "arcoiris": (0.0, 2.1, 4.2),
    "fuego": (0.0, 0.9, 1.8),
    "hielo": (3.6, 2.4, 1.2),
    "grises": (0.0, 0.0, 0.0),
}


def background(t, shape, palette, zoom):
    x, y = X / zoom, Y / zoom
    if shape == "anillos":
        v = np.sin(np.hypot(x - W / zoom / 2, y - H / zoom / 2) / 9 - t * 2)
    elif shape == "rayas":
        v = np.sin((x + y) / 11 + t) + np.sin(x / 37 - t * 0.6)
    else:
        v = np.sin(x / 23 + t) + np.sin(y / 17 - t * 1.3) + np.sin((x + y) / 31 + t * .7)
    return np.stack([(np.sin(v + k) + 1) * 127 for k in PALETTES[palette]], -1).astype(np.uint8)


def round_picture(size, inner, outer):
    """An RGBA disc with a gradient and a ring, transparent around it."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    img = np.zeros((size, size, 4), np.uint8)
    for c in range(3):
        img[..., c] = (inner[c] * (1 - r) + outer[c] * r).clip(0, 255)
    img[..., 3] = np.where(r < 0.82, 255, np.where(r < 0.95, 160, 0))
    return img


def main():
    warmup()
    # the theme's scale is the largest the UI gets: if a panel does not fit, the kit shrinks everything
    # until it does ("Tamaño de la interfaz" changes it live)
    ui = UI(Theme.blue().with_(scale=1.0))
    state = {"t": 0.0}

    # ---------------------------------------------------------------- the log (right panel)
    log_col = Column(spacing=0.15)
    log_view = ScrollView(log_col, max_height=7)

    def log(text):
        log_col.add(Label(text, size=0.85, color="muted"))
        while len(log_col.children) > 40:
            log_col.remove(log_col.children[0])
        log_view.scroll_to(10 ** 9)

    # ---------------------------------------------------------------- left panel: controls
    pause = Toggle("Pausar el fondo", False, tooltip="Para la animación")
    side = Toggle("Panel de la derecha", True)
    shape = RadioGroup([("ondas", "Ondas"), ("anillos", "Anillos"), ("rayas", "Rayas")], "ondas")
    palette = Select([(k, k.capitalize()) for k in PALETTES], "arcoiris", tooltip="Clic en el centro: lista")
    speed = Slider(1.0, 0.0, 3.0, step=0.1, tooltip="Arrastra, rueda o ← →")
    zoom = Stepper(1, 1, 5, 1, fmt="x{:g}")
    ui_size = Stepper(1.0, 0.3, 2.0, 0.05, fmt=lambda v: f"{v:.2f}", tooltip="Escala del tema: todo crece o encoge")
    level = ProgressBar(1 / 3)
    entry = TextInput(placeholder="Escribe algo y pulsa Enter")
    b_dialog = Button("Diálogo", kind="accent", tooltip="Una pregunta modal")
    b_toast = Button("Aviso", tooltip="Un aviso que se va solo")
    b_clear = Button("Borrar", kind="danger", tooltip="Vacía el registro (pregunta antes)")
    badge = Icon(round_picture(64, (120, 170, 255), (40, 60, 140)), size=2.0)

    left = Panel(
        Row(badge, Column(Label("termrender.ui", size=1.2, bold=True),
                          Label("todos los widgets", size=0.85, color="muted"), spacing=0.1), spacing=0.8),
        Separator(),
        Row(b_dialog, b_toast, b_clear, spacing=0.5),
        pause, side,
        Label("Forma", size=0.85, color="muted"), shape,
        Row(Label("Paleta", grow=1), palette),
        Row(Label("Velocidad", grow=1), speed),
        Row(Label("Zoom", grow=1), zoom),
        Row(Label("Tamaño de la interfaz", grow=1), ui_size),
        level,
        entry,
        title="Controles", footer="Ctrl+Q salir · Tab, flechas, Enter, Esc · ratón", width=30)

    # ---------------------------------------------------------------- right panel: list + log
    tabs = List([("YouTube", "m.youtube.com"), ("Spotify", "open.spotify.com"), ("Wikipedia", "es.wikipedia.org"),
                 ("GitHub", "github.com"), ("Noticias", "elpais.com"), ("Mapas", "maps.google.com"),
                 ("Correo", "mail.google.com"), ("Tiempo", "aemet.es")], selected=0, rows=5)
    right = Panel(Label("Lista (rueda, doble clic, ↑ ↓ Enter)", size=0.85, color="muted"), tabs,
                  Separator(), Label("Registro", size=0.85, color="muted"), log_view,
                  title="Lista y registro", width=24)

    # an RGBA picture made elsewhere: clickable only where it has paint
    layer = Layer(round_picture(160, (255, 200, 90), (200, 60, 40)), tooltip="Capa externa: solo su círculo es clic")

    # ---------------------------------------------------------------- wiring
    def ask():
        d = Dialog("Una pregunta", "¿Te gusta cómo queda el kit? Esc también responde.", buttons=("Sí", "No"))
        d.on("result", lambda _w, r: (log(f"diálogo: {r}"), ui.toast(f"Respuesta: {r}")))
        ui.show(d, modal=True)

    def clear():
        d = Dialog("Borrar el registro", "Se vaciará el registro de la derecha.", buttons=("Borrar", "Cancelar"),
                   default=1)
        d.on("result", lambda _w, r: [log_col.remove(c) for c in list(log_col.children)] if r == "Borrar" else None)
        ui.show(d, modal=True)

    b_dialog.on("click", lambda _w: ask())
    b_toast.on("click", lambda _w: ui.toast("Esto es un aviso"))
    b_clear.on("click", lambda _w: clear())
    pause.on("change", lambda _w, v: log(f"pausa: {'sí' if v else 'no'}"))
    side.on("change", lambda _w, v: ui.show(right, anchor="top-right", focus=False) if v else ui.hide(right))
    shape.on("change", lambda _w, v: log(f"forma: {v}"))
    palette.on("change", lambda _w, v: log(f"paleta: {v}"))
    speed.on("change", lambda _w, v: level.__setattr__("value", v / 3))
    zoom.on("change", lambda _w, v: log(f"zoom: x{v:g}"))

    def resize_ui(_w, v):
        ui.theme = ui.theme.with_(scale=v)
        log(f"tamaño: {v:.2f}")

    ui_size.on("change", resize_ui)
    entry.on("submit", lambda w, v: (tabs.set_items(tabs.items + [(v, "añadido a mano")], len(tabs.items)),
                                     log(f"añadido: {v}"), setattr(w, "value", "")) if v.strip() else None)
    tabs.on("select", lambda _w, i: log(f"lista: {tabs.items[i][0]}"))
    tabs.on("activate", lambda _w, i: ui.toast(f"Abrir {tabs.items[i][1]}"))
    layer.on("click", lambda _w: ui.toast("Clic en la capa externa"))

    ui.show(left, anchor="top-left")
    ui.show(right, anchor="top-right", focus=False)
    ui.show(layer, anchor="bottom-right", margin=1.5, focus=False)
    log("listo")

    # ---------------------------------------------------------------- loop
    tin = TermInput()
    try:
        with Terminal() as term:
            term.write(b"\x1b[?1003h\x1b[?1006h\x1b[?2004h")  # mouse with motion (hover), SGR, paste
            size = term.size()
            # the whole terminal: native=False (more cells than the 320x180 background has pixels) and
            # stretch (no bands). The kit draws on square pixels whatever the grid, so it is not deformed.
            renderer = Renderer(*size, native=False, fit="stretch")
            with Stream(renderer, term, fps=24) as out:  # the background changes every cell: that is the weight
                def layout():
                    with out.lock:
                        renderer.resize(*size)
                        renderer.target(W, H)
                        ui.sync(renderer)
                    out.refresh()

                layout()
                last = time.perf_counter()
                try:
                    while True:
                        for ev in tin.events():
                            if ev[0] == "ctrl" and ev[1] == "q":
                                return
                            ui.handle(ev)
                        ui.tick()
                        now = time.perf_counter()
                        if not pause.value:
                            state["t"] += (now - last) * speed.value
                        last = now
                        frame = background(state["t"], shape.value, palette.value, zoom.value)
                        out.push(ui.compose(frame), copy=False)
                        if term.size() != size:
                            size = term.size()
                            term.write(b"\x1b[0m\x1b[2J")
                            layout()
                        time.sleep(1 / 48)
                except KeyboardInterrupt:
                    pass
                finally:
                    term.write(b"\x1b[?2004l\x1b[?1006l\x1b[?1003l")
    finally:
        tin.restore()


if __name__ == "__main__":
    main()
