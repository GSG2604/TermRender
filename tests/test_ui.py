"""termrender.ui without a terminal: synthetic events against real widgets, then times.
    run_ui_test.bat"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402

from termrender.ui import (CTRL, SHIFT, UI, Button, Column, Dialog, Event, Label, List, Panel, Row,  # noqa: E402
                           ScrollView, Select, Slider, Stepper, TextInput, Theme, Toggle, Widget)

results = []


def check(name, ok, note=""):
    results.append(bool(ok))
    print(("bien " if ok else "MAL  ") + name + (f"  ({note})" if note else ""), flush=True)


def center(w):
    x0, y0, x1, y1 = w.rect
    return (x0 + x1) / 2, (y0 + y1) / 2


def move(ui, w=None, xy=None):
    x, y = xy if xy else center(w)
    return ui.handle(Event("move", x, y))


def click(ui, w=None, xy=None, button="left"):
    x, y = xy if xy else center(w)
    ui.handle(Event("move", x, y))
    a = ui.handle(Event("press", x, y, button))
    b = ui.handle(Event("release", x, y, button))
    return a and b


def key(ui, k, mods=0):
    return ui.handle(Event("key", key=k, mods=mods))


def text(ui, s):
    return ui.handle(Event("text", text=s))


def fresh():
    ui = UI()
    ui.set_view(200, 60, 0, 0, 400, 120, sub_aspect=2.0)  # 400 x 240 square pixels
    return ui


# ---------------------------------------------------------------- drawing and the overlay
ui = fresh()
clicks = []
btn = Button("Aceptar")
btn.on("click", lambda w: clicks.append(1))
tog = Toggle("Dos colores", False)
changes = []
tog.on("change", lambda w, v: changes.append(v))
panel = Panel(Label("Hola"), btn, tog, title="Prueba", closable=True)
ui.show(panel)
ui.render()
ov = ui.overlay
check("la capa tiene contenido y una caja", ov.box is not None, f"caja {ov.box}")
frame = np.full((120, 400, 3), 40, np.uint8)
out = ui.compose(frame)
y0, y1, x0, x1 = ov.box
outside = out.copy()
outside[y0:y1, x0:x1] = 40
check("compose: tamaño de la rejilla y fuera de la caja intacto", out.shape == (120, 400, 3) and (outside == 40).all())
check("compose no toca el fotograma original", (frame == 40).all())

# ---------------------------------------------------------------- hover
check("el primer widget enfocable recibe el foco", ui.focus_widget is btn)
move(ui, btn)
check("hover sobre el botón", btn.hovered and panel.hovered)
ui.render()
move(ui, btn, (center(btn)[0], center(btn)[1] + 0.5))
check("moverse dentro del botón no redibuja nada", not ui.dirty)
move(ui, tog)
check("hover pasa al interruptor", tog.hovered and not btn.hovered)
damaged = list(ui._damages)
check("solo se redibujan los dos widgets", len(damaged) == 2 and all(r in (btn.rect, tog.rect) for r in damaged))

# ---------------------------------------------------------------- click and capture
check("clic usado por el kit", click(ui, btn))
check("clic en el botón emite una vez", clicks == [1])
x, y = center(btn)
ui.handle(Event("press", x, y, "left"))
check("pulsar deja el botón pulsado", btn.pressed and ui.capture is btn)
ui.handle(Event("move", x + 3000, y))
ui.handle(Event("release", x + 3000, y, "left"))
check("soltar fuera cancela el clic", clicks == [1] and not btn.pressed and ui.capture is None)
click(ui, tog)
check("clic en el interruptor lo cambia", tog.value is True and changes == [True])

# ---------------------------------------------------------------- outside, not ours
check("clic fuera de todo no es del kit", click(ui, xy=(2, 2)) is False)
check("y quita el foco", ui.focus_widget is None)
check("una tecla sin foco no es del kit", key(ui, "ArrowLeft") is False)

# ---------------------------------------------------------------- keyboard and focus
btn.focus()
check("Tab pasa al siguiente", key(ui, "Tab") and ui.focus_widget is tog)
key(ui, "Tab", SHIFT)
check("Shift+Tab vuelve", ui.focus_widget is btn)
key(ui, "Enter")
check("Enter en un botón es un clic", clicks == [1, 1])
key(ui, "Escape")
check("Esc cierra el panel que se puede cerrar", not ui.shown(panel) and ui.focus_widget is None)

# ---------------------------------------------------------------- text input
ui = fresh()
submitted = []
ti = TextInput(placeholder="URL o búsqueda...")
ti.on("submit", lambda w, v: submitted.append(v))
ui.show(Panel(ti, title="Ir a"))
for ch in "hola mundo":
    text(ui, ch)
check("escribir", ti.value == "hola mundo")
key(ui, "Backspace", CTRL)
check("Ctrl+Retroceso borra una palabra", ti.value == "hola ")
key(ui, "Home")
text(ui, "¡")
check("Inicio y escribir delante", ti.value == "¡hola ")
ui.handle(Event("paste", text="a\nb"))
check("pegar sin saltos de línea", ti.value == "¡a bhola ")
key(ui, "u", CTRL)
check("Ctrl+U vacía", ti.value == "")
text(ui, "x")
key(ui, "Enter")
check("Enter envía", submitted == ["x"])

# ---------------------------------------------------------------- stepper, select, slider
ui = fresh()
st = Stepper(5, 0, 10, 1)
sel = Select([("24bit", "24 bits"), ("256", "256 col"), ("mono", "mono")], "24bit")
sl = Slider(0.5, 0.0, 1.0, step=0.1)
ui.show(Panel(st, sel, sl, title="Valores"))
ui.render()
st.focus()
key(ui, "ArrowRight")
check("→ sube el número", st.value == 6)
for _ in range(20):
    ui.handle(Event("wheel", *center(st), dy=-1))
check("la rueda sube y se para en el máximo", st.value == 10)
x0, y0, x1, y1 = st.rect
click(ui, xy=(x0 + 2, (y0 + y1) / 2))
check("clic en ‹ baja", st.value == 9)
click(ui, xy=((sel.rect[0] + sel.rect[2]) / 2, center(sel)[1]))
pops = [s for s in ui.slots if s.popup]
check("clic en el centro del desplegable abre la lista", len(pops) == 1)
lst = pops[0].widget if pops else None
ui.render()
if lst:
    rh = lst._row_h()
    click(ui, xy=(center(lst)[0], lst.rect[1] + rh * 2.5))
check("elegir en la lista cambia el valor y la cierra", sel.value == "mono" and not any(s.popup for s in ui.slots))
click(ui, xy=((sel.rect[0] + sel.rect[2]) / 2, center(sel)[1]))
key(ui, "Escape")
check("Esc cierra la lista sin cambiar nada", sel.value == "mono" and not any(s.popup for s in ui.slots))
sx0, sy0, sx1, sy1 = sl.rect
ui.handle(Event("press", sx0 + 1, (sy0 + sy1) / 2, "left"))
ui.handle(Event("move", sx1 + 50, (sy0 + sy1) / 2))
ui.handle(Event("release", sx1 + 50, (sy0 + sy1) / 2, "left"))
check("arrastrar el deslizador hasta el final", abs(sl.value - 1.0) < 1e-9)

# ---------------------------------------------------------------- list
ui = fresh()
acts = []
li = List([(f"Pestaña {i}", f"sitio{i}.com") for i in range(30)], rows=5)
li.on("activate", lambda w, i: acts.append(i))
ui.show(Panel(li, title="Pestañas"))
ui.render()
ui.handle(Event("wheel", *center(li), dy=1))
check("la rueda desplaza la lista", li.top == 3)
li.focus()
key(ui, "ArrowDown")
key(ui, "End")
check("Fin va al último y lo deja a la vista", li.selected == 29 and li.top == 25)
x, y = center(li)
click(ui, xy=(x, y))
click(ui, xy=(x, y))
check("doble clic activa", len(acts) == 1)

# ---------------------------------------------------------------- scroll view
ui = fresh()
inner = Column(*[Button(f"Fila {i}") for i in range(30)])
sv = ScrollView(inner, max_height=6)
ui.show(Panel(sv, title="Mucho contenido"))
ui.render()
first = inner.children[0]
before = first.rect[1]
ui.handle(Event("wheel", *center(sv), dy=1))
check("la rueda desplaza el contenido", first.rect[1] < before)
last = inner.children[-1]
path = ui._path_at(*center(last))
check("lo que queda fuera no se puede pulsar", not path or path[-1] is not last)

# ---------------------------------------------------------------- modal dialog
ui = fresh()
under = Button("Debajo")
ui.show(Panel(under, title="Fondo"), anchor="top-left")
answers = []
dlg = Dialog("¿Salir?", "Se perderá lo que no esté guardado.", buttons=("Salir", "Cancelar"))
dlg.on("result", lambda w, r: answers.append(r))
ui.show(dlg, modal=True)
ui.render()
pressed = []
under.on("click", lambda w: pressed.append(1))
check("con un diálogo modal, el clic fuera es del kit", click(ui, under) is True and not pressed)
check("y las teclas también", key(ui, "x") is True)
key(ui, "Escape")
check("Esc responde None y cierra", answers == [None] and not ui.shown(dlg))

# ---------------------------------------------------------------- custom widget + registry + theme
class Knob(Widget):
    """A widget of a program: a dial that turns while dragged."""
    focusable = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.angle = 0.0

    def natural_size(self, max_w, max_h):
        return 3 * self.u, 3 * self.u

    def draw(self, canvas):
        canvas.ellipse(self.rect, fill=self.color("accent"))

    def on_press(self, ev):
        self._y = ev.y
        return True

    def on_drag(self, ev):
        self.angle += ev.y - self._y
        self._y = ev.y
        self.invalidate()
        return True


ui = fresh()
ui.register("knob", Knob)
built = ui.build({"type": "panel", "title": "Propio", "children": [{"type": "knob"}, {"type": "label", "text": "x"}]})
ui.show(built)
ui.render()
knob = built.children[0]
kx, ky = center(knob)
ui.handle(Event("press", kx, ky, "left"))
ui.handle(Event("move", kx, ky + 7))
ui.handle(Event("release", kx, ky + 7, "left"))
check("widget propio por herencia y registro: recibe el arrastre", isinstance(knob, Knob) and knob.angle == 7)
orange = Theme.from_dict({"accent": [255, 120, 60]})
check("tema desde un dict", orange.accent == (255, 120, 60, 255) and orange.text == Theme.blue().text)

# ---------------------------------------------------------------- terminal tuples
ui = fresh()
tb = Button("Terminal")
hits = []
tb.on("click", lambda w: hits.append(1))
ui.show(tb, anchor="top-left", margin=0)
ui.render()
cx, cy = center(tb)
col, row = int(cx * 200 / 400), int(cy * 60 / 240)
ui.handle(("mouse", "move", "none", col, row, 0))
ui.handle(("mouse", "press", "left", col, row, 0))
ui.handle(("mouse", "release", "left", col, row, 0))
check("eventos de la terminal (celdas)", hits == [1])

# ---------------------------------------------------------------- times (grid of the osu! sessions)
ui = UI()
ui.set_view(1369, 385, 0, 0, 2738, 770, sub_aspect=2.0)
rows = [Toggle(f"Opción {i}", i % 2 == 0) for i in range(8)] + [Stepper(i, 0, 99) for i in range(8)]
big = Panel(*rows, Row(Button("Guardar", kind="accent"), Button("Cerrar")), title="Ajustes", footer="↑↓ elegir")
t = time.perf_counter()
ui.show(big)
ui.render()
t_full = (time.perf_counter() - t) * 1000
move(ui, rows[3])
t = time.perf_counter()
ui.render()
t_hover = (time.perf_counter() - t) * 1000
frame = np.random.default_rng(1).integers(0, 255, (770, 2738, 3), np.uint8)
ov = ui.layer()
# medians of many runs: one busy moment of the PC must not decide the number
work = [frame.copy() for _ in range(60)]
ov.apply(work[0])
ts = []
for img in work[1:]:
    t = time.perf_counter()
    ov.apply(img)
    ts.append(time.perf_counter() - t)
t_apply = sorted(ts)[len(ts) // 2] * 1000
t_copy = 0.0
print(f"\n2738x770 (1369x385 celdas): dibujar todo {t_full:.1f} ms | un hover {t_hover:.1f} ms | "
      f"mezclar {max(0.0, t_apply - t_copy):.2f} ms por fotograma (caja {ov.box})")
check("un hover cuesta menos que dibujar todo", t_hover < t_full)

# ---------------------------------------------------------------- the library's settings panel
from termrender import Settings  # noqa: E402
from termrender.ui import Stepper, settings_panel  # noqa: E402
from termrender.ui.settings_panel import COMMON  # noqa: E402
from termrender.ui import Theme  # noqa: E402
CELLS = Theme().with_(sizing="cells")  # sized in cells the panel scrolls in these small views (what is tested)

ui = fresh()
ui.theme = CELLS
st = Settings()
fps = Stepper(60, 5, 120, 5)
saved = []
save_btn = Button("Guardar")
save_btn.on("click", lambda w: saved.append(1))
sp = settings_panel(st, extra=[("FPS", fps), save_btn])
seen = []
sp.on("change", lambda w, n, v: seen.append((n, v)))
ui.show(sp)
ui.render()
check("panel de ajustes: una fila por campo", set(sp.controls) == set(COMMON), f"{len(sp.controls)} controles")
check("panel de ajustes: valores de Settings", sp.controls["color"].value == "24bit" and sp.controls["dual"].value is True)
check("panel de ajustes: cuantización activa con 24 bits", sp.controls["quant"].enabled)
sp.controls["color"].focus()
key(ui, "ArrowRight")
check("panel de ajustes: → cambia Settings", st.color == "256", st.color)
check("panel de ajustes: avisa del cambio", seen[-1:] == [("color", "256")], str(seen))
check("panel de ajustes: cuantización apagada fuera de 24 bits", not sp.controls["quant"].enabled)
check("panel de ajustes: tramado apagado con dos colores", not sp.controls["dither"].enabled)
ui.render()
click(ui, sp.controls["dual"])
check("panel de ajustes: clic en el interruptor", st.dual is False, str(st.dual))
check("panel de ajustes: tramado activo con un color", sp.controls["dither"].enabled)
sp.controls["budget"].focus()
key(ui, "ArrowRight")
check("panel de ajustes: cupo +100", st.budget == 900, str(st.budget))
st.charset = "braille"
sp.sync()
check("panel de ajustes: sync tras un cambio de fuera", sp.controls["charset"].value == "braille")
ui.render()
sv = sp.children[0]
hidden = save_btn.rect[3] > sv.rect[3]
save_btn.focus()  # below the panel's edge in this small view: focus scrolls the panel until it shows
ui.render()
shown = sv.rect[1] <= save_btn.rect[1] and save_btn.rect[3] <= sv.rect[3]
check("el foco desplaza el ScrollView hasta el control", hidden and shown, f"botón {save_btn.rect}, vista {sv.rect}")
click(ui, save_btn)
key(ui, "Enter")
check("panel de ajustes: filas del programa (clic y Enter)", saved == [1, 1] and fps.parent is not None, f"guardar {saved}")

# the wheel over a control inside a panel that scrolls: it scrolls the panel unless the control has the focus
ui = fresh()
ui.theme = CELLS
st = Settings()
sp = settings_panel(st)
ui.show(sp)
ui.render()
sv = sp.children[0]
sel = sp.controls["charset"]
before, off = st.charset, sv.offset
ui.set_focus(None)
x, y = center(sel)
ui.handle(Event("wheel", x, y, dy=1))
check("rueda sobre un selector sin foco: desplaza el panel", st.charset == before and sv.offset > off,
      f"alfabeto {st.charset}, desplazamiento {off} -> {sv.offset}")
ui.render()
sel.focus()
ui.render()
x, y = center(sel)
ui.handle(Event("wheel", x, y, dy=1))
check("rueda sobre un selector con foco: cambia el valor", st.charset != before, st.charset)

# sized in cells, shrinking is the last resort: a panel that scrolls keeps its size (only the height is short)
ui = UI()
ui.theme = CELLS
ui.set_view(600, 120, 0, 0, 1200, 240, sub_aspect=2.0)  # 1200 x 480 square pixels
sp = settings_panel(Settings())
ui.show(sp)
ui.render()
check("en celdas, un panel que se desplaza no encoge", ui._fit == 1.0 and sp.children[0].can_scroll(), f"fit {ui._fit}")
# sized as a share of the screen: the whole panel fits, like TermBrowser's first overlay
ui = UI()
ui.theme = Theme().with_(sizing="screen")
ui.set_view(600, 120, 0, 0, 1200, 240, sub_aspect=2.0)
sp = settings_panel(Settings())
ui.show(sp)
ui.render()
x0, y0, x1, y1 = sp.rect
check("en pantalla, el panel cabe entero", y0 >= 0 and y1 <= ui.ph and not sp.children[0].can_scroll(),
      f"panel {sp.rect}, alto {ui.ph}, fit {ui._fit:.2f}")
ui = fresh()
tall = Panel(*[Label(f"fila {i}") for i in range(40)], title="Alto")
ui.show(tall)
ui.render()
check("panel alto sin desplazamiento: encoge para caber", ui._fit < 1.0, f"fit {ui._fit:.2f}")

# a click on a panel's background or a label takes the focus away
ui = fresh()
lbl = Label("Texto")
b = Button("Uno")
ui.show(Panel(lbl, b, title="Foco"))
ui.render()
click(ui, b)
had = ui.focus_widget is b
click(ui, lbl)
check("clic fuera de un control quita el foco", had and ui.focus_widget is None, str(ui.focus_widget))

# sized in screen pixels (default): 1:1 with the screen when the terminal says its cell size
from termrender.input import TermInput  # noqa: E402
ui = UI()
ui.set_view(960, 270, 0, 0, 960, 270, sub_aspect=2.0)  # half blocks: 960 x 540 square pixels
t = ui.theme
check("físico sin respuesta: la imagen se toma como 1920 de ancho", abs(ui.unit - t.unit_px * 960 / 1920) < 0.01,
      f"unidad {ui.unit:.2f}")
rep = TermInput._csi(None, "6;4;2", "t")
check("la respuesta CSI 6;alto;ancho t se lee como evento", rep == ("report", "cell_px", 2, 4), str(rep))
ui.handle(rep)  # a 2x4 px cell: 270 rows of 4 px = 1080 screen px over 540 square px = 2 screen px per px
check("físico con respuesta: 1:1 con la pantalla", ui.cell_px == (2, 4) and abs(ui.unit - t.unit_px / 2) < 0.01,
      f"unidad {ui.unit:.2f}")
ui.handle(("report", "cell_px", 1, 2))  # a 1 px font: 1 screen px per px
check("con letra de 1 px la interfaz va a 1:1", abs(ui.unit - t.unit_px) < 0.01, f"unidad {ui.unit:.2f}")

print(f"\n{sum(results)}/{len(results)} bien")
sys.exit(0 if all(results) else 1)
