"""What the kit receives: one Event type for mouse and keyboard, in pixels of the kit's picture.

UI.handle() also takes the tuples of termrender.input / TermBrowser's terminput (terminal cells), and
turns them into Events with the grid it was given."""
from dataclasses import dataclass

ALT, CTRL, META, SHIFT = 1, 2, 4, 8  # modifier bits (same as the terminal input helpers)


@dataclass
class Event:
    kind: str                 # move, press, release, wheel, key, text, paste
    x: float = 0.0            # pixels of the kit's picture (square pixels)
    y: float = 0.0
    button: str = "none"      # left, middle, right
    mods: int = 0
    dx: int = 0               # wheel: -1, 0, 1 (dy -1 = up)
    dy: int = 0
    key: str = ""             # Enter, Tab, Escape, ArrowUp... or a letter with CTRL in mods
    text: str = ""            # text and paste
    clicks: int = 1           # set by the kit on click: 2 = double click

    @property
    def ctrl(self):
        return bool(self.mods & CTRL)

    @property
    def shift(self):
        return bool(self.mods & SHIFT)

    @property
    def alt(self):
        return bool(self.mods & ALT)
