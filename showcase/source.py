"""ffmpeg as a source of raw frames and sound."""
import glob
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
RATE, CHANNELS = 48000, 2  # sound

# pictures made by ffmpeg itself, to show something without any file
DEMOS = [
    ("mandelbrot", "mandelbrot=size={w}x{h}:rate={fps}"),
    ("gradientes", "gradients=size={w}x{h}:rate={fps}:nb_colors=6:speed=0.02:duration=100000"),
    ("vida", "life=size=320x180:rate={fps}:mold=12:life_color=#00FFC8:death_color=#301060:ratio=0.12,scale={w}:{h}:flags=neighbor"),
    ("carta de ajuste", "testsrc2=size={w}x{h}:rate={fps}"),
    ("autómata", "cellauto=size=320x180:rate={fps}:rule=110:scroll=1,scale={w}:{h}:flags=neighbor"),
]


def find_tool(name):
    """FFMPEG_DIR, a copy in tools\\ffmpeg*\\bin (next to the repository's README), or the PATH."""
    root = os.path.dirname(HERE)
    for folder in [os.environ.get("FFMPEG_DIR"), *glob.glob(os.path.join(root, "tools", "ffmpeg*", "bin"))]:
        if folder and os.path.isfile(os.path.join(folder, name + ".exe")):
            return os.path.join(folder, name + ".exe")
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"No encuentro {name}. Pon su carpeta en la variable FFMPEG_DIR.")
    return path


class Media:
    """What to play. `inp`: ffmpeg's input options; live = no seeking, no end."""

    def __init__(self, name, inp, width, height, fps, duration=0.0, audio=False, live=False):
        self.name, self.inp = name, inp
        self.width, self.height, self.fps = width, height, fps
        self.duration, self.audio, self.live = duration, audio, live


def fit(w, h, limit):
    """Same proportions, not wider than `limit`, even sizes."""
    k = min(1.0, limit / max(1, w))
    return max(2, round(w * k / 2) * 2), max(2, round(h * k / 2) * 2)


def probe(path):
    cmd = [find_tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path]
    p = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    if p.returncode:
        raise SystemExit(f"No puedo abrir {path}:\n{p.stderr.decode(errors='replace').strip()}")
    info = json.loads(p.stdout)
    # covers of music files are "video" too
    video = next((s for s in info["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise SystemExit(f"{path}: no tiene vídeo")
    w, h = video["width"], video["height"]
    num, _, den = (video.get("sample_aspect_ratio") or "1:1").partition(":")
    if num.isdigit() and den.isdigit() and int(num) and int(den):
        w = round(w * int(num) / int(den))  # pixels that are not square
    turn = next((d["rotation"] for d in video.get("side_data_list", []) if "rotation" in d), 0)
    if abs(int(turn)) % 180 == 90:
        w, h = h, w
    a, _, b = video.get("avg_frame_rate", "25/1").partition("/")
    fps = float(a) / float(b) if b and float(b) and float(a) else 25.0
    return Media(os.path.basename(path) or path, ["-i", path], w, h, fps, float(info["format"].get("duration") or 0),
                 any(s["codec_type"] == "audio" for s in info["streams"]))


def open_media(what, limit, fps):
    """A file or address, "demo" (several), "desktop" or "window:TITLE" -> list of Media."""
    if what == "demo":
        w, h = fit(1280, 720, limit)
        return [Media(n, ["-re", "-f", "lavfi", "-i", src.format(w=w, h=h, fps=fps)], w, h, fps, live=True) for n, src in DEMOS]
    if what == "desktop" or what.startswith("window:"):
        target = "desktop" if what == "desktop" else "title=" + what[7:]
        inp = ["-f", "gdigrab", "-framerate", str(fps), "-i", target]
        p = subprocess.run([find_tool("ffprobe"), "-v", "error", *inp[:-2], "-print_format", "json", "-show_streams", target],
                           capture_output=True, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        if p.returncode:
            raise SystemExit(f"No puedo capturar {target}:\n{p.stderr.decode(errors='replace').strip()}")
        v = json.loads(p.stdout)["streams"][0]
        return [Media(what, inp, v["width"], v["height"], fps, live=True)]
    return [probe(what)]


class Pipe:
    """One ffmpeg writing to us."""

    def __init__(self, args):
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen([find_tool("ffmpeg"), "-v", "error", "-nostdin", *args, "-"], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=self._err, creationflags=NO_WINDOW, bufsize=0)

    def read_into(self, buf):
        """False when there is not enough left to fill it."""
        mv, got = memoryview(buf).cast("B"), 0
        while got < len(mv):
            n = self.proc.stdout.readinto(mv[got:])
            if not n:
                return False
            got += n
        return True

    def error(self):
        self._err.seek(0)
        return self._err.read().decode(errors="replace").strip()

    def stop(self):
        self.proc.kill()
        self.proc.wait(timeout=5)


class Video:
    """Frames with their time, decoded ahead on a thread."""

    def __init__(self, media, start, limit, max_fps):
        self.fps = min(media.fps, max_fps)
        self.w, self.h = fit(media.width, media.height, limit)
        self.q = queue.Queue(maxsize=8)
        self.ended = False
        self._stop = False
        seek = ["-ss", f"{start:.3f}"] if start > 0 else []
        self.pipe = Pipe([*seek, *media.inp, "-map", "0:v:0", "-vf", f"fps={self.fps:.6f},scale={self.w}:{self.h}:flags=area,setsar=1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24"])
        self._start = start
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        n = 0
        while not self._stop:
            frame = np.empty((self.h, self.w, 3), np.uint8)
            try:
                if not self.pipe.read_into(frame):
                    break
            except (OSError, ValueError):
                break
            item = (self._start + n / self.fps, frame)
            n += 1
            while not self._stop:
                try:
                    self.q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    pass
        self.ended = True

    def stop(self):
        self._stop = True
        self.pipe.stop()
        self._thread.join(timeout=2)
        self.pipe.proc.stdout.close()
