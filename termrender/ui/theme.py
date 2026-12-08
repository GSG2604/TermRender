"""Colors and metrics of the kit. The blue of the old settings panels is the default; every token can be
changed (Theme.blue().with_(accent=(255, 120, 60))) or loaded from a dict (a config.json)."""
import os
from dataclasses import dataclass, fields, replace

FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
COLOR_TOKENS = ("backdrop", "surface", "surface_alt", "hover", "pressed", "selection", "accent", "accent_text",
                "text", "muted", "line", "danger")


def rgba(c):
    """(r, g, b) or (r, g, b, a) -> (r, g, b, a)."""
    c = tuple(int(v) for v in c)
    return c if len(c) == 4 else c + (255,)


@dataclass(frozen=True)
class Theme:
    # colors (r, g, b, a). Controls drawn on a panel must be opaque: the kit draws without blending
    # inside its own picture, so only backdrop and surface are translucent.
    backdrop: tuple = (0, 0, 0, 110)          # dims what is behind a modal dialog
    surface: tuple = (30, 33, 42, 248)        # panels
    surface_alt: tuple = (40, 44, 56, 255)    # controls on a panel: buttons, inputs, lists
    hover: tuple = (52, 58, 74, 255)
    pressed: tuple = (62, 80, 128, 255)
    selection: tuple = (44, 60, 100, 255)     # selected row
    accent: tuple = (96, 148, 255, 255)
    accent_text: tuple = (255, 255, 255, 255)
    text: tuple = (236, 239, 245, 255)
    muted: tuple = (148, 156, 175, 255)
    line: tuple = (62, 68, 84, 255)
    danger: tuple = (255, 95, 87, 255)
    # type and metrics (radius and spacing in units: one unit is about a line of body text)
    font: str = "segoeui.ttf"
    font_bold: str = "seguisb.ttf"
    radius: float = 0.45
    spacing: float = 0.5
    # size: one unit is about a line of body text. sizing:
    #   "physical" (default): unit_px pixels of the real screen, like a desktop app: the same size whatever the
    #     terminal's font, sharp at a 1 px font (1:1), rougher with a big one. The real size comes from the
    #     terminal (CSI 16 t: cell size in pixels); without it the picture is taken as ui_width pixels wide.
    #   "screen": a share of the picture, like TermBrowser's first overlay: the picture's height
    #     holds screen_lines units (and its width 46/22 of that), so the UI always takes the same part of
    #     the screen; with few cells it looks rougher, but it fits.
    #   "cells": unit_cells rows of the grid, the same detail (legibility) whatever the font size, but with
    #     few cells it takes most of the screen. (Adaptive sizing between both: later.)
    sizing: str = "physical"
    unit_px: float = 16.0     # "physical": one unit in screen pixels (Gabriel: 80 % of 20 read best)
    ui_width: float = 1920.0  # "physical" without the terminal's answer: assumed width of the picture
    screen_lines: float = 22.0
    unit_cells: float = 6.4  # "cells": legible at 1.60 x the old 4 cells
    scale: float = 1.0

    @staticmethod
    def blue():
        return Theme()

    def with_(self, **tokens):
        """A copy with some tokens changed (colors may be given with 3 or 4 values)."""
        return replace(self, **{k: (rgba(v) if k in COLOR_TOKENS else v) for k, v in tokens.items()})

    @staticmethod
    def from_dict(values, base=None):
        """From a dict such as a config.json section; unknown keys are ignored."""
        known = {f.name for f in fields(Theme)}
        return (base or Theme.blue()).with_(**{k: v for k, v in (values or {}).items() if k in known})

    def font_path(self, bold=False):
        name = self.font_bold if bold else self.font
        return name if os.path.isabs(name) else os.path.join(FONT_DIR, name)
