"""Showcase of TermRender: ffmpeg gives frames, the library turns them into text.

    showcase.bat                     demos made by ffmpeg itself
    showcase.bat video.mp4 [more]    files or addresses, with sound
    showcase.bat desktop             the screen
    showcase.bat "window:Title"      one window
"""
import argparse
import msvcrt
import os
import queue
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from termrender import ASCII, CHARSETS, COLORS, Renderer, Settings, Stream, Terminal, warmup  # noqa: E402  (before numpy)

from audio import Audio  # noqa: E402
from source import Video, open_media  # noqa: E402

# what 'c' goes through: (name, settings)
LOOKS = [("bloques", dict(charset="blocks")), ("sextantes", dict(charset="sextants")), ("braille", dict(charset="braille")),
         ("ascii", dict(charset="ascii", glyphs=ASCII)), ("rampa", dict(charset="ascii", glyphs=" .:-=+*#%@")),
         ("sombras", dict(charset="ascii", glyphs=" ░▒▓█"))]
COLOR_LABEL = {"mono": "mono", "256": "256", "24bit": "24 bits"}
HELP = ("espacio pausa | ← → 5 s | RePág AvPág 1 min | ↑ ↓ volumen | n siguiente | c alfabeto | m color | d 2 colores | + - bits | "
        "[ ] umbral | b B cupo (0 sin cupo) | p CPU/GPU | , . fps | x tramado | l niveles | s ajuste | h barra | q salir")


def clock_text(t):
    t = max(0, int(t))
    return f"{t // 3600}:{t // 60 % 60:02}:{t % 60:02}" if t >= 3600 else f"{t // 60}:{t % 60:02}"


class Player:
    """One Media at a time: decoding, sound and clock. frame() says what must be on screen now."""

    def __init__(self, limit, max_fps):
        self.limit, self.max_fps = limit, max_fps
        self.volume = 1.0
        self.paused = False
        self.media = self.video = self.audio = None
        self.dropped = 0

    def open(self, media, at=0.0):
        self.close()
        self.media = media
        self.at = self._base = at
        self.video = Video(media, at, self.limit, self.max_fps)
        if media.audio:
            try:
                self.audio = Audio(media, at)
                self.audio.volume = self.volume
            except OSError:
                self.audio = None
        self._next = None       # decoded, not yet its time
        self._running = False   # the clock waits for the first frame
        self._t0 = time.perf_counter()

    def close(self):
        for x in (self.video, self.audio):
            if x:
                x.stop()
        self.video = self.audio = None

    def seek(self, to):
        if self.media and not self.media.live:
            end = self.media.duration or to
            self.open(self.media, min(max(0.0, to), max(0.0, end - 0.5)))

    def set_volume(self, v):
        self.volume = min(1.0, max(0.0, round(v, 2)))
        if self.audio:
            self.audio.volume = self.volume

    def pause(self, on):
        self.now()
        self.paused = on
        self._t0 = time.perf_counter()
        if self.audio and self._running:
            self.audio.pause(on)

    def now(self):
        if not self._running:
            return self._base
        p = self.audio.position() if self.audio else None
        t = time.perf_counter()
        if p is not None:
            self._base = p
        elif not self.paused:  # no sound, or it ended before the picture
            self._base += t - self._t0
        self._t0 = t
        return self._base

    def frame(self):
        """The newest frame whose time has come, or None."""
        if not self._running:
            # both at once; while paused only the picture
            if self.video.q.empty() or (self.audio and not self.audio.ready() and not self.paused):
                return None
            t, f = self.video.q.get_nowait()
            self._running = True
            self._t0 = time.perf_counter()
            if self.audio and not self.paused:
                self.audio.pause(False)
            self.at = t
            return f
        now, best = self.now(), None
        while True:
            if self._next is None:
                try:
                    self._next = self.video.q.get_nowait()
                except queue.Empty:
                    break
            # live sources: whatever is newest
            if not self.media.live and self._next[0] > now:
                break
            if best is not None:
                self.dropped += 1
            self.at, best = self._next
            self._next = None
        return best

    def ended(self):
        return bool(self.video and self.video.ended and self.video.q.empty() and self._next is None)


class App:
    def __init__(self, items, player, settings, fps):
        self.items, self.player, self.st = items, player, settings
        self.i, self.look, self.hud, self.quit = 0, 0, 1, False
        self.fps = fps
        self.msg, self.msg_t = "", 0.0

    def say(self, text):
        self.msg, self.msg_t = text, time.perf_counter()

    def play(self, i):
        self.i = i % len(self.items)
        self.player.open(self.items[self.i])
        self.say(self.items[self.i].name)

    def keys(self, stream):
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            p, st = self.player, self.st
            if ch in ("\x00", "\xe0"):
                code = msvcrt.getwch()
                jump = {"K": -5, "M": 5, "I": -60, "Q": 60}.get(code)
                if jump:
                    p.seek(p.now() + jump)
                elif code in "HP":
                    p.set_volume(p.volume + (0.05 if code == "H" else -0.05))
                    self.say(f"volumen {p.volume * 100:.0f}%")
                continue
            if ch in "q\x1b\x03":
                self.quit = True
            elif ch == " ":
                p.pause(not p.paused)
            elif ch in "n\t":
                self.play(self.i + 1)
            elif ch == "c":
                self.look = (self.look + 1) % len(LOOKS)
                name, values = LOOKS[self.look]
                st.update(values)
                self.say(name)
            elif ch == "m":
                st.color = COLORS[(COLORS.index(st.color) + 1) % len(COLORS)]
                self.say(COLOR_LABEL[st.color])
            elif ch == "d":
                st.dual = not st.dual
                self.say("2 colores por celda" if st.dual else "1 color por celda")
            elif ch in "+=-":
                st.quant = min(8, max(2, st.quant + (-1 if ch == "-" else 1)))
                self.say(f"{st.quant} bits por canal")
            elif ch in "[]":
                st.thr = min(64, max(0, st.thr + (2 if ch == "]" else -2)))
                self.say(f"umbral {st.thr}")
            elif ch in "bB":
                st.budget = min(8000, max(0, st.budget + (100 if ch == "B" else -100)))
                self.say(f"cupo {st.budget} KB" if st.budget else "sin cupo")
            elif ch in ",.":
                self.fps = stream.fps = min(120, max(5, self.fps + (5 if ch == "." else -5)))
                self.say(f"hasta {self.fps} fps")
            elif ch == "0":
                st.budget = 0 if st.budget else 800
                self.say(f"cupo {st.budget} KB" if st.budget else "sin cupo")
            elif ch == "p":
                want = "cpu" if stream.renderer.backend.name == "gpu" else "gpu"
                try:
                    with stream.lock:
                        stream.renderer.use_backend(want)
                    self.say(getattr(stream.renderer.backend, "adapter", "CPU"))
                except OSError as e:
                    self.say(f"sin GPU: {e}")
            elif ch == "x":
                st.dither = not st.dither
                self.say("tramado" if st.dither else "sin tramado")
            elif ch == "l":
                st.levels = not st.levels
                self.say("autoniveles" if st.levels else "sin autoniveles")
            elif ch == "s":
                st.fit = "stretch" if st.fit == "contain" else "contain"
                self.say("llenar" if st.fit == "stretch" else "proporción")
            elif ch == "h":
                self.hud = (self.hud + 1) % 3
            stream.refresh()

    def bar(self, cols, stream, fps):
        p, st, r = self.player, self.st, stream.renderer
        if self.hud == 2:
            text = " " + HELP
        else:
            m, s = p.media, r.stats
            if m.live:
                left = f" {m.name} "
            else:
                w = 24
                at = int(w * min(1.0, p.at / m.duration)) if m.duration else 0
                left = f" {'||' if p.paused else '>'} {clock_text(p.at)} {'━' * at}{'─' * (w - at)} {clock_text(m.duration)} "
            g = r.grid or (0, 0)
            kb = s.get("bytes", 0) / 1024
            text = (f"{left}| {r.backend.name} | {LOOKS[self.look][0]} {COLOR_LABEL[st.color]}{' 2col' if st.dual and st.color != 'mono' else ''} | {g[0]}x{g[1]} | "
                    f"{fps:4.1f} fps | conv {s.get('scale', 0) + s.get('convert', 0):4.1f} cod {s.get('encode', 0):4.1f} "
                    f"esc {stream.output.last_ms:4.1f} ms | {kb:5.0f} KB {kb * fps / 1024:4.1f} MB/s | {self.msg or 'h ayuda'}")
        return f"\x1b[0m\x1b[7m{text[:max(0, cols - 1)]:<{max(0, cols - 1)}}\x1b[0m"


def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Demostración de TermRender con ffmpeg")
    ap.add_argument("what", nargs="*", default=["demo"], help="archivos o direcciones, demo, desktop o window:TÍTULO")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--decode-width", type=int, default=960, help="ancho máximo al que decodifica ffmpeg")
    ap.add_argument("--color", choices=COLORS, default="24bit")
    ap.add_argument("--charset", choices=CHARSETS, default="blocks")
    ap.add_argument("--quant", type=int, default=5, help="bits por canal (2-8)")
    ap.add_argument("--budget", type=int, default=800, help="KB por fotograma (0 = sin cupo)")
    ap.add_argument("--scale", type=float, default=1.0, help="parte de la terminal que ocupa (0-1)")
    ap.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto", help="quién convierte")
    ap.add_argument("--once", action="store_true", help="no repetir al acabar")
    args = ap.parse_args()

    items = [m for w in args.what for m in open_media(w, args.decode_width, args.fps)]
    st = Settings(color=args.color, charset=args.charset, quant=args.quant, budget=args.budget, scale=args.scale)
    print("Preparando (la primera vez tarda alrededor de un minuto)...")
    warmup()
    player = Player(args.decode_width, args.fps)
    app = App(items, player, st, args.fps)
    app.look = next(i for i, (_, v) in enumerate(LOOKS) if v["charset"] == args.charset)
    error = ""
    try:
        with Terminal() as term:
            size, hud = term.size(), bool(app.hud)
            with Stream(Renderer(size[0], max(1, size[1] - hud), settings=st, backend=args.backend), term, fps=args.fps) as stream:
                app.play(0)
                got = False     # this item has shown something
                shown = -1
                fps_t, fps_n, fps, bar_t = time.perf_counter(), 0, 0.0, 0.0
                while not app.quit:
                    app.keys(stream)
                    if shown != app.i:
                        shown, got = app.i, False
                    f = player.frame()
                    if f is not None:
                        got = True
                        stream.push(f, copy=False)
                    elif player.ended():
                        if not got:
                            error = player.video.pipe.error() or "ffmpeg no dio ningún fotograma"
                            break
                        if args.once and app.i == len(items) - 1:
                            break
                        app.play(app.i + 1)
                        got = False
                    if stream.error:
                        raise stream.error
                    now = time.perf_counter()
                    if term.size() != size or hud != bool(app.hud):
                        size, hud = term.size(), bool(app.hud)
                        term.write(b"\x1b[0m\x1b[2J")
                        stream.resize(size[0], max(1, size[1] - hud))
                        bar_t = 0.0
                    if now - fps_t >= 0.5:
                        fps, fps_t, fps_n = (stream.frames - fps_n) / (now - fps_t), now, stream.frames
                    if app.msg and now - app.msg_t > 2:
                        app.msg = ""
                    if app.hud and now - bar_t >= 0.2 and term.pending <= 1:  # never queued behind a slow frame
                        bar_t = now
                        term.write(b"\x1b[%d;1H" % size[1] + app.bar(size[0], stream, fps).encode())
                    time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        player.close()
    if error:
        raise SystemExit(error)


if __name__ == "__main__":
    main()
