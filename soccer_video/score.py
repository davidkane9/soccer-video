"""Mark the tool's candidates against a highlights video made by hand from the same film.

The hand-made video is a string of clips cut from the film. Each clip is found
in the film by its sound, which gives the times the person chose; the moments
this tool would offer for review are then compared with them.
"""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analyze import clock

RATE = 4000          # sound is compared at this many samples a second
WINDOW_S = 2         # length of each piece of the reel that is looked for in the film
MIN_MATCH = 0.5      # how alike (0..1) a piece and the film must sound
GOAL_BEFORE_END_S = 3.0   # in a hand-made clip, the goal comes about this long before the end


@dataclass
class Clip:
    reel_at: float     # where the clip starts in the hand-made video, seconds
    start: float       # where it starts and ends in the film
    end: float


def _sound(path: str | Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    sound = np.frombuffer(raw, np.int16).astype(np.float32)
    if len(sound) < RATE * WINDOW_S:
        raise SystemExit(f"{path} has no sound to match with.")
    return sound


def match_offsets(film: np.ndarray, reel: np.ndarray) -> list[tuple[float, float, float]]:
    """For each second of the reel: (time in reel, time in film, how alike 0..1),
    from the best match of the WINDOW_S seconds starting there."""
    from scipy import fft
    w = RATE * WINDOW_S
    n = fft.next_fast_len(len(film) + w, real=True)
    spectrum = fft.rfft(film, n)
    squares = np.r_[0.0, np.cumsum(film.astype(np.float64) ** 2)]
    loudness = np.sqrt(squares[w:] - squares[:-w]) + 1e-6
    out = []
    for k in range(0, len(reel) - w + 1, RATE):
        piece = reel[k:k + w] - reel[k:k + w].mean()
        alike = fft.irfft(spectrum * np.conj(fft.rfft(piece, n)), n)[:len(loudness)]
        alike = alike / loudness / (np.linalg.norm(piece) + 1e-6)
        i = int(np.argmax(alike))
        out.append((k / RATE, i / RATE, float(alike[i])))
    return out


def clips_from_offsets(matches: list[tuple[float, float, float]]) -> list[Clip]:
    """Runs of seconds that sit the same distance into the film are one clip."""
    clips: list[Clip] = []
    shift = None
    for reel_t, film_t, alike in matches:
        if alike < MIN_MATCH:
            continue
        if clips and shift is not None and abs((film_t - reel_t) - shift) < 0.1:
            clips[-1].end = film_t + WINDOW_S
        else:
            clips.append(Clip(reel_t, film_t, film_t + WINDOW_S))
            shift = film_t - reel_t
    return [c for c in clips if c.end - c.start > WINDOW_S]   # a lone second is a false match


def find_clips(film: str | Path, reel: str | Path) -> list[Clip]:
    return clips_from_offsets(match_offsets(_sound(film), _sound(reel)))


def reel_clips(film: Path, reel: Path, work: Path) -> list[Clip]:
    """The reel's clips, worked out once and kept in the working folder."""
    path = work / "reel_clips.csv"
    stamp = f"{reel.name} {reel.stat().st_size}"
    if path.exists():
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows and rows[0].get("reel") == stamp:
            return [Clip(float(r["reel_at"]), float(r["start"]), float(r["end"])) for r in rows]
    print("Finding the hand-made clips in the film...", flush=True)
    clips = find_clips(film, reel)
    if not clips:
        raise SystemExit(f"None of {reel.name} could be found in {film.name}. Was it cut from this film?")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "reel_at", "start", "end", "start_clock", "end_clock", "reel"])
        for i, c in enumerate(clips, 1):
            w.writerow([i, c.reel_at, round(c.start, 2), round(c.end, 2), clock(c.start), clock(c.end), stamp])
    return clips


def compare(clips: list[Clip], times: list[float], before: float, after: float) -> dict:
    """times: the candidates, in film order. A clip is covered if its goal would be
    on screen when some candidate is shown (from `before` s before it to `after` s
    after). Returns, for each clip, the number of the candidate that covers it
    (from 1) or None, and how many candidates cover no clip."""
    rows = []
    used: set[int] = set()
    for c in clips:
        goal = c.end - GOAL_BEFORE_END_S
        inside = [i for i, t in enumerate(times) if t - before <= goal <= t + after]
        used.update(inside)
        rows.append(inside[0] + 1 if inside else None)
    return {"rows": rows, "covered": sum(r is not None for r in rows), "other": len(times) - len(used)}


def report(clips: list[Clip], candidates, before: float, after: float) -> dict:
    result = compare(clips, [c.time for c in candidates], before, after)
    print(f"\n{'clip':>4}  {'in the film':<19}  result")
    for i, (c, n) in enumerate(zip(clips, result["rows"]), 1):
        span = f"{clock(c.start)}-{clock(c.end)}"
        verdict = "NOT OFFERED" if n is None else f"offered  as candidate {n}, at {clock(candidates[n - 1].time)}"
        print(f"{i:>4}  {span:<19}  {verdict}")
    print(f"\nThe {len(candidates)} candidates include {result['covered']} of the {len(clips)} hand-picked clips; "
          f"{result['other']} candidates are something else.")
    return result
