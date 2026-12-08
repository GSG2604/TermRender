"""termrender.ui: a small interface kit drawn over the frame before it is converted (optional).

    from termrender.ui import UI, Panel, Button, Toggle
    ui = UI()
    panel = ui.show(Panel(Toggle("Dos colores", True), Button("Cerrar"), title="Ajustes", closable=True))
    ui.sync(renderer); ui.handle(event); frame = ui.compose(frame)

Every widget inherits from Widget (or Container); a program's own widgets too.
settings_panel(settings, extra=[...]): the library's settings panel, built from a Settings object.
"""
from .canvas import Canvas
from .events import ALT, CTRL, META, SHIFT, Event
from .layer import Overlay
from .root import UI
from .settings_panel import settings_panel
from .theme import Theme
from .widget import Container, Widget
from .widgets import (Button, Column, Control, Dialog, Icon, Label, Layer, List, Panel, ProgressBar, RadioGroup,
                      Row, ScrollView, Select, Separator, Slider, Spinner, Stack, Stepper, TextInput, Toggle)

__all__ = ["UI", "Theme", "Event", "Overlay", "Canvas", "Widget", "Container", "Control", "Column", "Row", "Stack",
           "Panel", "ScrollView", "Label", "Separator", "Icon", "Layer", "ProgressBar", "Button", "Toggle",
           "RadioGroup", "Spinner", "Select", "Stepper", "Slider", "TextInput", "List", "Dialog",
           "ALT", "CTRL", "META", "SHIFT", "settings_panel"]
