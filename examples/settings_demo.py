"""The library's settings panel (termrender.ui.settings_panel) over a moving picture: every change shows at once.
Ctrl+G shows or hides the panel, Ctrl+Q quits. Mouse, wheel, Tab, arrows and Enter all work.
    run_settings_demo.bat
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from termrender import Renderer, Stream, Terminal, warmup  # noqa: E402

import numpy as np  # noqa: E402

from termrender.input import TermInput  # noqa: E402
from termrender.ui import UI, Button, Stepper, Toggle, settings_panel  # noqa: E402
from termrender.ui.settings_panel import FIELDS  # noqa: E402

W, H = 480, 270
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)


def picture(t):
    """Soft plasma with sharp rings on top: smooth gradients and fine edges, so every setting shows."""
    v = np.sin(X / 37 + t) + np.sin(Y / 23 - t * 1.3) + np.sin((X + Y) / 51 + t * .7)
    img = np.stack([(np.sin(v + k) + 1) * 110 + 20 for k in (0.0, 2.1, 4.2)], -1)
    rings = np.sin(np.hypot(X - W * (0.5 + 0.25 * np.sin(t * .4)), Y - H / 2) / 3.2 - t * 3) > 0.92
    img[rings] = 245
    return img.astype(np.uint8)


def main():
    warmup()
    ui = UI()
    fps = Stepper(30, 5, 60, 5, fmt="{:.0f} fps")
    pause = Toggle("", False)
    quit_btn = Button("Salir", kind="danger")
    state = {"quit": False, "t": 0.0}
    quit_btn.on("click", lambda _w: state.__setitem__("quit", True))

    tin = TermInput()
    try:
        with Terminal() as term:
            term.write(b"\x1b[?1003h\x1b[?1006h\x1b[?2004h")
            size = term.size()
            renderer = Renderer(*size, native=False, fit="stretch")
            panel = settings_panel(renderer.settings,
                                   fields=("color", "charset", "dual", "contrast", "gamma", "levels", "dither",
                                           "invert", "boost", "quant", "thr", "budget"),
                                   extra=[("FPS", fps), ("Pausa", pause), quit_btn],
                                   footer="Ctrl+G ocultar   Ctrl+Q salir")
            panel.on("change", lambda _w, n, v: ui.toast(f"{FIELDS[n][0]}: {v}"))
            shown = {"panel": True}

            def show_panel(on):
                shown["panel"] = on
                if on:
                    panel.sync()
                    ui.show(panel, anchor="top-left")
                else:
                    ui.hide(panel)

            panel.on("close", lambda _w: show_panel(False))
            ui.show(panel, anchor="top-left")
            with Stream(renderer, term, fps=fps.value) as out:
                def layout():
                    with out.lock:
                        renderer.resize(*size)
                        renderer.target(W, H)
                        ui.sync(renderer)
                    out.refresh()

                fps.on("change", lambda _w, v: setattr(out, "fps", v))
                layout()
                last = time.perf_counter()
                try:
                    while not state["quit"]:
                        for ev in tin.events():
                            if ev[0] == "ctrl" and ev[1] == "q":
                                return
                            if ev[0] == "ctrl" and ev[1] == "g":
                                show_panel(not shown["panel"])
                                continue
                            ui.handle(ev)
                        ui.tick()
                        now = time.perf_counter()
                        if not pause.value:
                            state["t"] += now - last
                        last = now
                        out.push(ui.compose(picture(state["t"])), copy=False)
                        if term.size() != size:
                            size = term.size()
                            term.write(b"\x1b[0m\x1b[2J")
                            layout()
                        time.sleep(1 / 60)
                except KeyboardInterrupt:
                    pass
                finally:
                    term.write(b"\x1b[?2004l\x1b[?1006l\x1b[?1003l")
    finally:
        tin.restore()


if __name__ == "__main__":
    main()
