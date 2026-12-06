"""Turn detections into stretches of play and goal times.

Everything here works on one-second summaries of the film, so it runs in a
moment and can be re-run freely while tuning config.yaml.
"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------- loading

def load_detections(path: Path) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray | None]]:
    """Return frame times, player positions per frame, ball position per frame."""
    players: dict[float, list] = defaultdict(list)
    ball: dict[float, tuple] = {}
    times: set[float] = set()
    with gzip.open(path, "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            t = float(row["t"])
            times.add(t)
            if row["kind"] == "p":
                players[t].append((float(row["x"]), float(row["y"])))
            elif row["kind"] == "b":
                ball[t] = (float(row["x"]), float(row["y"]))
    order = np.array(sorted(times))
    return (
        order,
        [np.array(players.get(t, []), dtype=float).reshape(-1, 2) for t in order],
        [np.array(ball[t]) if t in ball else None for t in order],
    )


# ---------------------------------------------------------------- per-second summary

@dataclass
class Seconds:
    t0: float             # film time of the first second
    players: np.ndarray   # players on court
    speed: np.ndarray     # upper-quartile player speed, metres per second
    cx: np.ndarray        # mean player position along the court, 0..1
    ball: np.ndarray      # (n, 2) ball position, NaN where unseen

    def __len__(self) -> int:
        return len(self.players)


def _frame_speed(a: np.ndarray, b: np.ndarray, dt: float, scale: np.ndarray, max_mps: float) -> float:
    if len(a) < 3 or len(b) < 3:
        return np.nan
    dist = np.linalg.norm((a[:, None, :] - b[None, :, :]) * scale, axis=2)
    rows, cols = linear_sum_assignment(dist)
    speeds = dist[rows, cols] / dt
    speeds = speeds[speeds <= max_mps]
    return float(np.percentile(speeds, 75)) if len(speeds) >= 3 else np.nan


def summarize(times: np.ndarray, players: list[np.ndarray], ball: list, cfg: dict) -> Seconds:
    scale = np.array([cfg["court"]["length_m"], cfg["court"]["width_m"]])
    if len(times) < 2:
        raise SystemExit("No frames in the detections file.")
    step = float(np.median(np.diff(times)))
    lag = max(1, round(1.0 / step))  # compare frames about one second apart

    t0 = float(np.floor(times[0]))
    n = int(np.floor(times[-1]) - t0) + 1
    bucket = np.clip((times - t0).astype(int), 0, n - 1)

    count = [[] for _ in range(n)]
    speed = [[] for _ in range(n)]
    cx = [[] for _ in range(n)]
    bx = [[] for _ in range(n)]
    for i, s in enumerate(bucket):
        count[s].append(len(players[i]))
        if len(players[i]):
            cx[s].append(players[i][:, 0].mean())
        if ball[i] is not None:
            bx[s].append(ball[i])
        if i + lag < len(times):
            v = _frame_speed(players[i], players[i + lag], times[i + lag] - times[i], scale, 10.0)
            if not np.isnan(v):
                speed[s].append(v)

    def med(values, default):
        return float(np.median(values)) if len(values) else default

    ball_s = np.full((n, 2), np.nan)
    for s in range(n):
        if bx[s]:
            ball_s[s] = np.median(np.array(bx[s]), axis=0)
    return Seconds(
        t0=t0,
        players=np.array([med(c, 0.0) for c in count]),
        speed=np.array([med(v, 0.0) for v in speed]),
        cx=np.array([med(c, 0.5) for c in cx]),
        ball=ball_s,
    )


# ---------------------------------------------------------------- runs of True

def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) index ranges where mask is True."""
    padded = np.r_[False, mask.astype(bool), False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    return median_filter(x, size=max(1, int(window)), mode="nearest")


def moving(sec: Seconds, cfg: dict) -> np.ndarray:
    p = cfg["play"]
    enough = _smooth(sec.players, p["smooth_s"]) >= p["min_players"]
    fast = _smooth(sec.speed, p["smooth_s"]) >= p["speed_mps"]
    return enough & fast


# ---------------------------------------------------------------- play

def play_mask(sec: Seconds, cfg: dict) -> np.ndarray:
    """True for each second that belongs in the cleaned game."""
    p = cfg["play"]
    mask = moving(sec, cfg).copy()
    for a, b in runs(~mask):  # short pauses stay in
        if 0 < a and b < len(mask) and b - a < p["max_pause_kept_s"]:
            mask[a:b] = True
    for a, b in runs(mask):   # stray bursts of movement go
        if b - a < p["min_play_s"]:
            mask[a:b] = False
    return mask


def play_segments(sec: Seconds, cfg: dict) -> list[tuple[float, float]]:
    pad = cfg["play"]["pad_s"]
    out: list[list[float]] = []
    for a, b in runs(play_mask(sec, cfg)):
        start, end = max(0, a - pad), min(len(sec), b + pad)
        if out and start <= out[-1][1]:
            out[-1][1] = end
        else:
            out.append([start, end])
    return [(sec.t0 + a, sec.t0 + b) for a, b in out]


# ---------------------------------------------------------------- goals

@dataclass
class Candidate:
    time: float        # film time of the likely goal, seconds
    lull_s: int        # length of the pause that followed
    score: float
    ball_at_goal: float | None
    ball_at_center: float | None
    players_reset: float
    end: int           # which goal, 0 or 1 (index into court.goals)


def _near(ball: np.ndarray, point, radius_m: float, scale: np.ndarray) -> np.ndarray:
    d = np.linalg.norm((ball - np.asarray(point, dtype=float)) * scale, axis=1)
    return np.nan_to_num(d, nan=np.inf) <= radius_m


def goal_candidates(sec: Seconds, cfg: dict) -> list[Candidate]:
    """Score every short pause in play for how much it looks like the pause after a goal.

    The pattern: the ball ends up at a goal, play stops, and play restarts
    from the middle of the court.
    """
    g, c = cfg["goals"], cfg["court"]
    scale = np.array([c["length_m"], c["width_m"]])
    goals = [np.array(pt, dtype=float) for pt in c["goals"]]
    mov = moving(sec, cfg)
    in_game = play_mask(sec, cfg)
    n = len(sec)
    out = []
    for a, b in runs(~mov):
        if not (g["min_lull_s"] <= b - a <= g["max_lull_s"]):
            continue
        if a == 0 or b >= n or not in_game[a - 1]:
            continue  # only pauses that interrupt play and are followed by more of it

        # Ball at a goal as play stops.
        w0, w1 = max(0, a - 3), min(n, a + 5)
        at_goal = [_near(sec.ball[w0:w1], pt, g["goal_radius_m"], scale) for pt in goals]
        hits = [int(x.sum()) for x in at_goal]
        # Ball at the centre spot before the restart.
        r0, r1 = max(a, b - 8), min(n, b + 2)
        at_center = _near(sec.ball[r0:r1], (0.5, 0.5), g["center_radius_m"], scale)
        ball_seen = bool(np.isfinite(sec.ball[w0:r1, 0]).any())

        # Players bunched toward one end before the pause, spread about the middle after it.
        pre = float(sec.cx[max(0, a - 4):a].mean())
        post = float(sec.cx[max(a, b - 3):b].mean())
        attack = float(np.clip((abs(pre - 0.5) - 0.03) / 0.10, 0, 1))
        centred = float(np.clip(1 - abs(post - 0.5) / 0.12, 0, 1))
        players_reset = (attack + centred) / 2

        end = int(np.argmax(hits)) if max(hits) else int(pre > 0.5)
        if ball_seen:
            ball_goal = min(1.0, max(hits) / 2)
            ball_center = min(1.0, int(at_center.sum()) / 2)
            # The restart from the middle carries the most weight: it is what
            # separates a goal from a save or a goal kick.
            score = 0.30 * ball_goal + 0.50 * ball_center + 0.20 * players_reset
        else:
            ball_goal = ball_center = None
            score = players_reset

        when = a
        if max(hits):
            when = w0 + int(np.argmax(at_goal[end]))
        out.append(Candidate(sec.t0 + when, b - a, round(score, 3), ball_goal, ball_center,
                             round(players_reset, 3), end))
    return out


# ---------------------------------------------------------------- files

def clock(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def parse_time(text: str) -> float:
    """Accept seconds ("754.5") or a clock time ("12:34" or "1:02:03")."""
    parts = [float(p) for p in str(text).strip().split(":")]
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def write_outputs(out_dir: Path, sec: Seconds, cfg: dict) -> dict:
    segments = play_segments(sec, cfg)
    candidates = goal_candidates(sec, cfg)
    goals = [c for c in candidates if c.score >= cfg["goals"]["threshold"]]
    in_game = play_mask(sec, cfg)

    with open(out_dir / "seconds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "clock", "players", "speed_mps", "cx", "ball_x", "ball_y", "play"])
        for i in range(len(sec)):
            bx, by = sec.ball[i]
            w.writerow([sec.t0 + i, clock(sec.t0 + i), sec.players[i], round(sec.speed[i], 2),
                        round(sec.cx[i], 3), "" if np.isnan(bx) else round(bx, 3),
                        "" if np.isnan(by) else round(by, 3), int(in_game[i])])

    with open(out_dir / "segments.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["start", "end", "start_clock", "end_clock"])
        for a, b in segments:
            w.writerow([a, b, clock(a), clock(b)])

    def rows(items):
        yield ["time", "clock", "score", "goal", "lull_s", "ball_at_goal", "ball_at_center", "players_reset"]
        for c in items:
            yield [c.time, clock(c.time), c.score, c.end, c.lull_s,
                   "" if c.ball_at_goal is None else c.ball_at_goal,
                   "" if c.ball_at_center is None else c.ball_at_center, c.players_reset]

    for name, items in (("candidates.csv", candidates), ("goals.csv", goals)):
        with open(out_dir / name, "w", newline="") as fh:
            csv.writer(fh).writerows(rows(items))

    kept = sum(b - a for a, b in segments)
    return {"segments": len(segments), "kept_s": kept, "film_s": len(sec),
            "candidates": len(candidates), "goals": len(goals)}


def read_segments(path: Path) -> list[tuple[float, float]]:
    with open(path, newline="") as fh:
        return [(parse_time(r["start"]), parse_time(r["end"])) for r in csv.DictReader(fh)]


def read_goal_times(path: Path) -> list[float]:
    with open(path, newline="") as fh:
        return sorted(parse_time(r["time"]) for r in csv.DictReader(fh) if r.get("time", "").strip())


def run(out_dir: Path, cfg: dict) -> dict:
    times, players, ball = load_detections(out_dir / "detections.csv.gz")
    return write_outputs(out_dir, summarize(times, players, ball, cfg), cfg)
