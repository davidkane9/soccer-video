"""Turn detections into goal times.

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

from . import court


# ---------------------------------------------------------------- loading

def load_detections(path: Path) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Return frame times, player positions per frame, and every ball-like
    object per frame as rows of (x, y, confidence)."""
    players: dict[float, list] = defaultdict(list)
    balls: dict[float, list] = defaultdict(list)
    times: set[float] = set()
    with gzip.open(path, "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            t = float(row["t"])
            times.add(t)
            if row["kind"] == "p":
                players[t].append((float(row["x"]), float(row["y"])))
            elif row["kind"] == "b":
                balls[t].append((float(row["x"]), float(row["y"]), float(row["conf"] or 0)))
    order = np.array(sorted(times))
    return (
        order,
        [np.array(players.get(t, []), dtype=float).reshape(-1, 2) for t in order],
        [np.array(balls.get(t, []), dtype=float).reshape(-1, 3) for t in order],
    )


# ---------------------------------------------------------------- the game ball

# Cones, bottles and spare balls are often taken for a ball, and with more
# confidence than the game ball. They stay put, so anything seen within
# STATIC_RADIUS of the same spot in at least STATIC_FRAC of the frames of a
# STATIC_WINDOW_S window is ignored. The window is much longer than a pause
# in play, so the game ball waiting for a restart is kept. The radius is a
# fraction of the frame, not metres: a detection wobbles by a pixel or two,
# which at the far end of the court is well over a metre.
STATIC_WINDOW_S = 180.0
STATIC_FRAC = 0.2
STATIC_RADIUS = 0.004


def game_ball(times: np.ndarray, balls: list[np.ndarray], corners) -> list[np.ndarray | None]:
    """Pick the game ball in each frame: the most confident object that is not static."""
    frame = np.concatenate([np.full(len(b), i) for i, b in enumerate(balls)] + [np.zeros(0, int)]).astype(int)
    if len(frame) == 0:
        return [None] * len(times)
    det = np.concatenate([b for b in balls if len(b)])
    t = times[frame]
    in_image = court.to_court(np.linalg.inv(court.homography(corners)), det[:, :2])
    cell = np.floor(in_image / STATIC_RADIUS).astype(int)
    by_cell: dict[tuple, list] = defaultdict(list)
    for (cx, cy), when in zip(map(tuple, cell), t):
        by_cell[(cx, cy)].append(when)
    by_cell = {k: np.unique(v) for k, v in by_cell.items()}

    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    half = STATIC_WINDOW_S / 2
    static = np.zeros(len(det), bool)
    usual = np.zeros(len(det), int)   # how many objects are normally seen at this spot
    for k, ((cx, cy), when) in enumerate(zip(map(tuple, cell), t)):
        lo, hi = max(times[0], when - half), min(times[-1], when + half)
        seen = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near = by_cell.get((cx + dx, cy + dy))
                if near is not None:
                    seen += np.searchsorted(near, hi, "right") - np.searchsorted(near, lo, "left")
        frames_in_window = (hi - lo) / step + 1
        static[k] = seen >= STATIC_FRAC * frames_in_window
        usual[k] = max(1, round(seen / frames_in_window))

    # The game ball beside a cone (say, one marking the restart spot) shares its
    # spot. If a static spot shows more objects than usual in a frame, the
    # least confident of them is taken to be the ball.
    for i in np.unique(frame[static]):
        here = np.flatnonzero(frame == i)
        for k in here[static[here]]:
            group = here[(np.abs(cell[here] - cell[k]) <= 1).all(axis=1)]
            if len(group) > usual[k] and static[group].all():
                static[group[np.argmin(det[group, 2])]] = False

    out: list[np.ndarray | None] = [None] * len(times)
    best = np.full(len(times), -1.0)
    for k in np.flatnonzero(~static):
        i = frame[k]
        if det[k, 2] > best[i]:
            best[i] = det[k, 2]
            out[i] = det[k, :2].copy()
    return out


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


def summarize(times: np.ndarray, players: list[np.ndarray], balls: list[np.ndarray], cfg: dict) -> Seconds:
    scale = np.array([cfg["court"]["length_m"], cfg["court"]["width_m"]])
    if len(times) < 2:
        raise SystemExit("No frames in the detections file.")
    ball = game_ball(times, balls, cfg["court"]["corners"])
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
    """True for each second that is part of a game in progress (short pauses included)."""
    p = cfg["play"]
    mask = moving(sec, cfg).copy()
    for a, b in runs(~mask):  # short pauses stay in
        if 0 < a and b < len(mask) and b - a < p["max_pause_kept_s"]:
            mask[a:b] = True
    for a, b in runs(mask):   # stray bursts of movement go
        if b - a < p["min_play_s"]:
            mask[a:b] = False
    return mask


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
    centre = (goals[0] + goals[1]) / 2          # the restart spot: halfway between the goals
    span = max(abs(goals[1][0] - goals[0][0]), 1e-6)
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
        # Ball at the centre spot before the restart. The window covers only
        # the pause itself: it starts 2 s in, because smoothing marks the
        # pause a little before play has really stopped, and it ends at the
        # restart. In open play the ball often crosses the middle, which made
        # saves and goal kicks look like goals.
        r0, r1 = max(a + 2, b - 8), b
        at_center = _near(sec.ball[r0:r1], centre, g["center_radius_m"], scale)
        ball_seen = bool(np.isfinite(sec.ball[w0:r1, 0]).any())

        # Players bunched toward one end before the pause, spread about the middle after it.
        # Measured from the centre, as a share of the distance between the goals.
        pre = (float(sec.cx[max(0, a - 4):a].mean()) - centre[0]) / span
        post = (float(sec.cx[max(a, b - 3):b].mean()) - centre[0]) / span
        attack = float(np.clip((abs(pre) - 0.03) / 0.10, 0, 1))
        centred = float(np.clip(1 - abs(post) / 0.12, 0, 1))
        players_reset = (attack + centred) / 2

        end = int(np.argmax(hits)) if max(hits) else int((pre > 0) == (goals[1][0] > goals[0][0]))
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

    def rows(items):
        yield ["time", "clock", "score", "goal", "lull_s", "ball_at_goal", "ball_at_center", "players_reset"]
        for c in items:
            yield [c.time, clock(c.time), c.score, c.end, c.lull_s,
                   "" if c.ball_at_goal is None else c.ball_at_goal,
                   "" if c.ball_at_center is None else c.ball_at_center, c.players_reset]

    for name, items in (("candidates.csv", candidates), ("goals.csv", goals)):
        with open(out_dir / name, "w", newline="") as fh:
            csv.writer(fh).writerows(rows(items))

    return {"candidates": len(candidates), "goals": len(goals)}


def read_goal_times(path: Path) -> list[float]:
    with open(path, newline="") as fh:
        return sorted(parse_time(r["time"]) for r in csv.DictReader(fh) if r.get("time", "").strip())


def run(out_dir: Path, cfg: dict) -> dict:
    times, players, ball = load_detections(out_dir / "detections.csv.gz")
    return write_outputs(out_dir, summarize(times, players, ball, cfg), cfg)
