"""Show the possible goals in a browser, one at a time, for a person to keep or discard.

A small web server runs on this computer only, for as long as the review
takes. Each answer is saved as it is given, so a review that is interrupted
carries on where it stopped.
"""

from __future__ import annotations

import csv
import json
import subprocess
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .analyze import Candidate, clock, parse_time

PREVIEW_WIDTH = 1280


# ---------------------------------------------------------------- answers

def load_answers(path: Path) -> dict[float, dict]:
    """Answers given so far, by candidate time: {"goal": bool, "at": film time of the goal}."""
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {float(r["time"]): {"goal": r["goal"] == "1", "at": float(r["at"]) if r["at"] else None}
                for r in csv.DictReader(fh)}


def save_answers(path: Path, answers: dict[float, dict]) -> None:
    tmp = path.with_suffix(".part")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "clock", "goal", "at"])
        for t in sorted(answers):
            a = answers[t]
            w.writerow([t, clock(t), int(a["goal"]), "" if a["at"] is None else round(a["at"], 2)])
    tmp.replace(path)


def goal_times(answers: dict[float, dict]) -> list[float]:
    return sorted(a["at"] if a["at"] is not None else t for t, a in answers.items() if a["goal"])


def unanswered(candidates: list[Candidate], answers: dict[float, dict]) -> list[Candidate]:
    return [c for c in candidates if c.time not in answers]


# ---------------------------------------------------------------- preview clips

def preview_path(folder: Path, time: float) -> Path:
    return folder / f"{int(round(time)):06d}.mp4"


def _make_preview(film: Path, start: float, length: float, out: Path) -> None:
    tmp = out.with_suffix(".part.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-hwaccel", "auto", "-ss", f"{start:.2f}", "-t", f"{length:.2f}", "-i", str(film),
         "-vf", f"fps=30,scale={PREVIEW_WIDTH}:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(tmp)],
        check=True,
    )
    tmp.replace(out)


def make_previews(film: Path, candidates: list[Candidate], folder: Path, before: float, after: float,
                  stop: threading.Event | None = None) -> None:
    """A small copy of the film around each candidate, for the browser to play.
    Made one at a time, in the order they will be watched: each takes about as
    long to make as to judge, so this can run while the review goes on."""
    folder.mkdir(parents=True, exist_ok=True)
    for c in candidates:
        if stop is not None and stop.is_set():
            return
        out = preview_path(folder, c.time)
        if not out.exists():
            _make_preview(film, max(0.0, c.time - before), before + after, out)


# ---------------------------------------------------------------- the page

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Review goals</title>
<style>
  body { margin: 0; background: #111; color: #eee; font: 16px -apple-system, system-ui, sans-serif; text-align: center; }
  video { width: 100%; max-height: 78vh; background: #000; display: block; }
  #bar { padding: 10px 16px; display: flex; gap: 16px; align-items: center; justify-content: center; flex-wrap: wrap; }
  button { font: inherit; padding: 8px 18px; border: 0; border-radius: 6px; cursor: pointer; color: #fff; }
  #goal { background: #1a7f37; } #no { background: #9a2a2a; } #back, #done, #add { background: #444; }
  kbd { background: #333; border-radius: 4px; padding: 1px 6px; }
  #where { font-variant-numeric: tabular-nums; min-width: 14em; }
  #help { color: #aaa; font-size: 14px; padding-bottom: 8px; }
  #end { padding: 40px 16px; } #end input { font: inherit; padding: 6px; width: 7em; }
  li { list-style: none; padding: 2px; }
</style></head><body>
<div id="review">
  <video id="v" autoplay loop muted playsinline></video>
  <div id="wait" hidden style="padding:8px;color:#aaa">Getting this clip ready...</div>
  <div id="bar">
    <span id="where"></span>
    <button id="goal">Goal <kbd>G</kbd></button>
    <button id="no">Not a goal <kbd>X</kbd></button>
    <button id="back">Back <kbd>&larr;</kbd></button>
    <span id="speed"></span>
  </div>
  <div id="help">Press <kbd>G</kbd> as the ball goes in: the highlight is cut around that moment.
    <kbd>X</kbd> as soon as you can tell it is not a goal. <kbd>Space</kbd> pauses, <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> set the speed, <kbd>S</kbd> turns the sound on.</div>
</div>
<div id="end" hidden>
  <h2 id="count"></h2>
  <ul id="kept"></ul>
  <p>A goal that was not shown? Type when it happened in the film (such as 23:10):
    <input id="when" placeholder="m:ss"> <button id="add">Add</button></p>
  <p><button id="back2" style="background:#444">Back to the clips</button>
     <button id="done" style="background:#1a7f37">Done: make the highlights</button></p>
</div>
<script>
let items = [], i = 0, speed = 1.5;
const v = document.getElementById('v');
const clock = t => { t = Math.round(t); const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = t % 60;
  return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(s).padStart(2, '0'); };
async function load() {
  items = await (await fetch('/items')).json();
  i = items.findIndex(c => c.goal === null); if (i < 0) i = items.length;
  show();
}
function show() {
  const end = i >= items.length;
  document.getElementById('review').hidden = end; document.getElementById('end').hidden = !end;
  if (end) { v.pause(); return summary(); }
  const c = items[i];
  v.src = c.clip; v.playbackRate = speed; v.play().catch(() => {});
  const was = c.goal === null ? '' : (c.goal ? ' — marked goal' : ' — marked not a goal');
  document.getElementById('where').textContent = `${i + 1} of ${items.length} · ${clock(c.time)} in the film${was}`;
  document.getElementById('speed').textContent = speed + '× speed';
}
async function answer(goal) {
  if (i >= items.length) return;
  const c = items[i];
  c.goal = goal; c.at = goal ? c.start + v.currentTime : null;
  await fetch('/answer', {method: 'POST', body: JSON.stringify({time: c.time, goal: c.goal, at: c.at})});
  i += 1; show();
}
function summary() {
  const goals = items.filter(c => c.goal).map(c => c.at ?? c.time).sort((a, b) => a - b);
  document.getElementById('count').textContent = goals.length + ' goals marked';
  document.getElementById('kept').innerHTML = goals.map(t => '<li>' + clock(t) + '</li>').join('');
}
document.getElementById('goal').onclick = () => answer(true);
document.getElementById('no').onclick = () => answer(false);
const back = () => { if (i > 0) { i -= 1; show(); } };
document.getElementById('back').onclick = back; document.getElementById('back2').onclick = back;
document.getElementById('add').onclick = async () => {
  const box = document.getElementById('when');
  const r = await fetch('/add', {method: 'POST', body: JSON.stringify({when: box.value})});
  if (r.ok) { items = await (await fetch('/items')).json(); i = items.length; box.value = ''; summary(); }
  else alert('Could not read that time. Type it like 23:10 or 1:02:45.');
};
document.getElementById('done').onclick = async () => {
  await fetch('/done', {method: 'POST'});
  document.body.innerHTML = '<h2 style="padding:60px">Making the highlights. You can close this page.</h2>';
};
v.onloadedmetadata = () => { v.playbackRate = speed; document.getElementById('wait').hidden = true; };
v.onerror = () => {             // the clip is still being made: try again shortly
  if (i >= items.length) return;
  document.getElementById('wait').hidden = false;
  const want = items[i].clip;
  setTimeout(() => { if (i < items.length && items[i].clip === want) { v.src = want + '?' + Date.now(); v.play().catch(() => {}); } }, 1500);
};
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  const k = e.key.toLowerCase();
  if (k === 'g') answer(true); else if (k === 'x') answer(false);
  else if (e.key === 'ArrowLeft') back();
  else if (k === ' ') { e.preventDefault(); v.paused ? v.play() : v.pause(); }
  else if (k === 's') v.muted = !v.muted;
  else if ('123'.includes(k)) { speed = {1: 1, 2: 1.5, 3: 2}[k]; v.playbackRate = speed; document.getElementById('speed').textContent = speed + '× speed'; }
});
load();
</script></body></html>
"""


# ---------------------------------------------------------------- the server

class Session:
    """What the page needs to know and what it has been told so far."""

    def __init__(self, candidates: list[Candidate], answers_path: Path, previews: Path, before: float):
        self.candidates = candidates
        self.answers_path = answers_path
        self.previews = previews
        self.before = before
        self.answers = load_answers(answers_path)
        self.finished = threading.Event()
        self.lock = threading.Lock()

    def items(self) -> list[dict]:
        out = []
        for c in self.candidates:
            a = self.answers.get(c.time)
            out.append({"time": c.time, "start": max(0.0, c.time - self.before),
                        "clip": f"/clip/{preview_path(self.previews, c.time).name}",
                        "goal": None if a is None else a["goal"], "at": None if a is None else a["at"]})
        shown = {c.time for c in self.candidates}
        for t, a in sorted(self.answers.items()):     # goals typed in by hand
            if t not in shown and a["goal"]:
                out.append({"time": t, "start": t, "clip": "", "goal": True, "at": a["at"]})
        return out

    def record(self, time: float, goal: bool, at: float | None) -> None:
        with self.lock:
            self.answers[float(time)] = {"goal": bool(goal), "at": None if at is None else float(at)}
            save_answers(self.answers_path, self.answers)


def _handler(session: Session):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _clip(self, name: str) -> None:
            path = session.previews / Path(name.partition("?")[0]).name      # no wandering outside the folder
            if not path.is_file() or path.name.endswith(".part.mp4"):
                return self._send(404, b"{}")
            size = path.stat().st_size
            first, last = 0, size - 1
            asked = self.headers.get("Range", "")
            if asked.startswith("bytes="):                 # browsers fetch video in pieces
                lo, _, hi = asked[6:].partition("-")
                if lo:
                    first = int(lo)
                    last = min(int(hi), size - 1) if hi else size - 1
                elif hi:
                    first = max(0, size - int(hi))
                if first > last or first >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if asked else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            if asked:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            with open(path, "rb") as fh:
                fh.seek(first)
                try:
                    self.wfile.write(fh.read(last - first + 1))
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/items":
                self._send(200, json.dumps(session.items()).encode())
            elif self.path.startswith("/clip/"):
                self._clip(self.path[6:])
            else:
                self._send(404, b"{}")

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                data = json.loads(body or b"{}")
                if self.path == "/answer":
                    session.record(data["time"], data["goal"], data.get("at"))
                elif self.path == "/add":
                    when = parse_time(data["when"])
                    session.record(when, True, when)
                elif self.path == "/done":
                    session.finished.set()
                else:
                    return self._send(404, b"{}")
            except (KeyError, ValueError, TypeError):
                return self._send(400, b"{}")
            self._send(200, b"{}")

    return Handler


def serve(session: Session) -> tuple[ThreadingHTTPServer, str]:
    """Start the review server on this computer only; returns it and its address."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(session))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def run(film: Path, candidates: list[Candidate], work: Path, before: float, after: float) -> list[float]:
    """Ask the person about every candidate not yet answered; return the goal times."""
    previews = work / "previews"
    session = Session(candidates, work / "review.csv", previews, before)
    stop = threading.Event()
    maker = threading.Thread(target=make_previews, args=(film, candidates, previews, before, after, stop), daemon=True)
    maker.start()
    server, address = serve(session)
    left = len(unanswered(candidates, session.answers))
    print(f"{left} possible goals to look at. Opening {address}")
    print("Press G or X for each, then Done on the last page. (Ctrl-C stops; your answers so far are kept.)", flush=True)
    webbrowser.open(address)
    try:
        session.finished.wait()
    finally:
        stop.set()
        server.shutdown()
        maker.join()
    return goal_times(session.answers)
