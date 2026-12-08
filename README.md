# TermRender

Frames in, ANSI text out. TermRender turns images (video, a game, a browser, a screen capture) into
standard ANSI text that any terminal can show. It knows nothing about who makes the frames, and it does
not need a special terminal: no image protocol and no binary channel, only text.

```
program -> frames -> TermRender -> ANSI text -> any terminal
```

![The showcase drawing an ffmpeg Mandelbrot zoom as half blocks](docs/showcase.gif)

*`showcase.bat`: an ffmpeg Mandelbrot zoom as half blocks with 24-bit color, converted on the GPU, in
[FastTerm](https://github.com/GSG2604/FastTerm).*

![A video as text with a 1 px font](docs/termbrowser-1px.gif)

*With a 1 px terminal font the text reads as video: 1478x407 cells at 60 fps in
[TermBrowser](https://github.com/GSG2604/TermBrowser). The video is Big Buck Bunny
(© Blender Foundation, CC BY 3.0).*

## Features

- **Character sets**: half blocks, sextants, braille and ASCII. ASCII glyphs are chosen by their real
  shape in the font, and you can pass your own glyph set.
- **Colors**: 24-bit, 256 colors or mono, with two colors per cell (text and background).
- **Only what changed is sent**: cells are compared with the previous frame, and there is an optional
  size budget per frame. The rest goes in the next frames.
- **GPU backend** (Direct3D 11 through ctypes, nothing to install). It falls back to the CPU backend (numba)
  if there is no GPU or the device is lost. Both produce the same text.
- **`Stream`**: conversion and encoding run on two threads, with no queue of old frames. The newest frame
  always wins.
- **`termrender.ui`**: a small widget kit (panels, buttons, toggles, sliders, lists, text input, dialogs)
  drawn over the frame before it is converted, sized in terminal cells.
- **Pipe input**: any program can feed raw RGB frames from another language.

## Requirements

- Python 3.12 or newer, with numpy, numba, opencv-python and pillow.
- Windows 10/11. The `Terminal` helper and the GPU backend use Windows APIs. It is only tested on
  Windows 11.
- A terminal with 24-bit color is best, for example Windows Terminal.
- ffmpeg, only for the showcase.

## Install

```
python -m venv venv
venv\Scripts\pip install -e .
```

From another project: `venv\Scripts\pip install git+https://github.com/GSG2604/TermRender`.

## Use

```python
import sys
from termrender import Renderer, Stream, Terminal

r = Renderer(cols=200, rows=50)                  # the minimum: one frame -> bytes
sys.stdout.buffer.write(r.render(frame))         # HxWx3 uint8; also "bgr", "rgba", "bgra", "gray"

with Terminal() as term:                         # continuous video
    with Stream(Renderer(*term.size()), term, fps=60) as out:
        out.push(frame)                          # the newest frame is always the one drawn
```

- **`Renderer`**
  - `render(frame)`, or `convert` and `encode` separately. `settings` can change while it runs.
  - `resize(cols, rows, top, left)` draws only in that area of the screen.
  - `target(w, h)` sets the final size in pixels. If the program already gives frames of that size (with
    its own interface drawn on top), they are not rescaled.
  - `cell_to_frame` maps the terminal mouse position to frame pixels.
- **`Settings`**
  - `color`: `"24bit"`, `"256"` or `"mono"`.
  - `charset`: `"blocks"`, `"sextants"`, `"braille"` or `"ascii"`.
  - `glyphs`: your own glyph set, for example `Renderer(cols, rows, glyphs=" .:-=+*#%@")`. Each character
    must take one cell.
  - `fit`: `"contain"` or `"stretch"`.
  - Also `contrast`, `gamma`, `dither` and `budget` (KB per frame, 0 = no limit). See
    `termrender/settings.py`.
- **Backend**
  - `Renderer(..., backend="auto")` is the default: GPU if there is one, otherwise CPU.
  - `"cpu"` and `"gpu"` force one, and `r.use_backend(...)` switches while running.
  - The `TERMRENDER_GPU` environment variable picks the adapter.
- **Threads**: `TERMRENDER_THREADS` (default: cores - 2). Import termrender before numpy so the setting
  also applies to BLAS.
- **`Terminal`** is optional. Any output with `write(data, t_src)` and `pending` works.
- **From other languages**:

  ```
  ffmpeg -i video.mp4 -f rawvideo -pix_fmt rgb24 -s 1280x720 - | python -m termrender 1280x720
  ```

### Interface kit

```python
from termrender.ui import UI, Panel, Button, Toggle

ui = UI()
ui.show(Panel(Toggle("Two colors", True), Button("Close"), title="Settings", closable=True))
ui.sync(renderer)            # cell size and grid from the renderer
ui.handle(event)             # keyboard / mouse events from the terminal
frame = ui.compose(frame)    # draws the interface over the frame
```

All widgets inherit from `Widget` or `Container`, so your own widgets work the same way.
`examples/ui_demo.py` shows every widget.

The library also has its own settings panel, built from a `Settings` object. Each field gets a row with the
right control, rows that do not apply (dithering with two colours per cell) are dimmed, and a program adds
its own rows at the end:

```python
from termrender.ui import Button, Stepper, settings_panel

panel = settings_panel(renderer.settings, extra=[("FPS", Stepper(30, 5, 60, 5)), Button("Save")])
ui.show(panel, anchor="top-left")   # changes go straight to renderer.settings
```

`run_settings_demo.bat` shows it over a moving picture.

## Showcase

```
showcase.bat                     demos made by ffmpeg, no files needed
showcase.bat video.mp4 [more]    files or URLs, with sound (or drop a file on the .bat)
showcase.bat desktop             the screen
showcase.bat "window:Title"      one window (exact title)
```

`h` shows the keys. ffmpeg is found through `FFMPEG_DIR`, `tools\ffmpeg*\bin` or the PATH.

## Tests

All of them run without a window:

| Script | What it checks |
| --- | --- |
| `run_tests.bat` | renderer |
| `run_gpu_test.bat` | GPU against CPU, same text |
| `run_ui_test.bat` | interface kit with synthetic events |
| `run_encoder_test.bat` | encoder against a frozen reference |
| `bench_stages.bat` | time per stage |

The .bat files use `venv\Scripts\python.exe` if it exists, otherwise `python`.

## Performance

These are measurements on one laptop (RTX-class GPU and Intel iGPU), not guarantees. For a 1300x345
cell video in half blocks:

| Backend | Convert | Encode |
| --- | --- | --- |
| CPU | 12.1 ms | 7.0 ms |
| GPU | 4.4 ms | 5.9 ms |

With a full-screen change, writing the text and the terminal itself are the limit.

## Projects using it

- [TermBrowser](https://github.com/GSG2604/TermBrowser): a Chromium browser in the terminal.

## License

MIT, see [LICENSE](LICENSE).
