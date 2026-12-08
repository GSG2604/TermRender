"""Raw frames from stdin, drawn in this terminal: for programs in any language.

    ffmpeg -re -i video.mp4 -f rawvideo -pix_fmt rgb24 -s 1280x720 - | python -m termrender 1280x720
"""
import argparse
import sys

import numpy as np

from . import CHARSETS, COLORS, Renderer, Settings, Stream, Terminal, warmup

CHANNELS = {"rgb": 3, "bgr": 3, "rgba": 4, "bgra": 4, "gray": 1}


def main():
    ap = argparse.ArgumentParser(prog="termrender", description="Dibuja como texto los fotogramas crudos que llegan por la entrada")
    ap.add_argument("size", help="tamaño de los fotogramas: 1280x720")
    ap.add_argument("--format", choices=CHANNELS, default="rgb")
    ap.add_argument("--color", choices=COLORS)
    ap.add_argument("--charset", choices=CHARSETS)
    ap.add_argument("--one-color", action="store_true", help="un solo color por celda")
    ap.add_argument("--stretch", action="store_true", help="llenar la terminal sin guardar la proporción")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    ap.add_argument("--budget", type=int, help="KB por fotograma (0 = sin límite)")
    args = ap.parse_args()
    try:
        w, h = (int(x) for x in args.size.lower().split("x"))
    except ValueError:
        ap.error("el tamaño va como 1280x720")
    values = {k: getattr(args, k) for k in ("color", "charset", "budget") if getattr(args, k) is not None}
    if args.one_color:
        values["dual"] = False
    if args.stretch:
        values["fit"] = "stretch"
    st = Settings().update(values)
    ch = CHANNELS[args.format]
    shape = (h, w) if ch == 1 else (h, w, ch)
    print("Preparando (la primera vez tarda)...", file=sys.stderr)
    warmup()
    with Terminal() as term:
        size = term.size()
        with Stream(Renderer(*size, settings=st, backend=args.backend), term, fps=args.fps) as stream:
            try:
                while True:
                    buf = np.empty(w * h * ch, np.uint8)
                    mv, got = memoryview(buf), 0
                    while got < len(mv):
                        n = sys.stdin.buffer.readinto(mv[got:])
                        if not n:
                            return
                        got += n
                    if term.size() != size:
                        size = term.size()
                        stream.resize(*size)
                    stream.push(buf.reshape(shape), args.format, copy=False)
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
