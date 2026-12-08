# Security

## Reporting

Please report vulnerabilities through GitHub's private vulnerability reporting ("Security" tab ->
"Report a vulnerability") rather than in a public issue.

## Threat model

TermRender is a library: it receives frames and text from the application and writes ANSI to the
terminal. What is not trusted is the content of the frames, text that ends up drawn (it may come from
web pages, titles or file names), and what arrives through the terminal input.

## Review (2026-12)

- **Text in the interface kit** is drawn as pixels into the frame, never written to the terminal as
  text. A string with escape sequences cannot reach the terminal. The library emits no OSC sequences
  of its own.
- **Input parser** (`termrender/input.py`) is bounded. A bracketed paste with no end grows until the
  end arrives, which only affects the application itself.
- **Showcase** runs ffmpeg/ffprobe with an argument list, with no shell.

Known open item: size limits on shared textures that come from another process
(`termrender/shared.py`, `termrender/gpu.py`). Today only cooperating processes of the same user
provide them.
