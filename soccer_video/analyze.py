"""Turn detections into a short list of moments that may be goals.

No single sign of a goal is dependable from this camera: the ball is often
hidden in a crowd at the goal mouth, and play barely pauses afterwards. So
every second of the game is scored on several weak signs together, and the
best-scoring moments are offered to a person to keep or discard (see review).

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

def load_detections(path: Path, court_cfg: dict) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Return frame times, player positions per frame, and every ball-like
    object per frame as rows of (x, y, confidence).

    The file holds positions in the picture; here they are turned into court
    positions, and anything off the court is dropped."""
    rows: dict[str, list] = {"p": [], "b": []}
    times: set[float] = set()
    with gzip.open(path, "rt", newline="") as fh:
        reader = csv.DictReader(fh)
        if "u" not in (reader.fieldnames or []):
            raise SystemExit(f"{path} was written by an older version of this tool. Run again with --redo.")
        for row in reader:
            t = float(row["t"])
            times.add(t)
            if row["kind"] in rows:
                rows[row["kind"]].append((t, float(row["u"]), float(row["v"]), float(row["conf"] or 0)))
    order = np.array(sorted(times))
    index = {t: i for i, t in enumerate(order)}
    h = court.homography(court_cfg["corners"])
    margin = court_cfg["margin"]
    out = {}
    for kind, extra in (("p", 0.0), ("b", 0.05)):
        data = np.array(rows[kind], dtype=float).reshape(-1, 4)
        pos = court.to_court(h, data[:, 1:3])
        keep = court.on_court(pos, margin + extra) if len(pos) else np.zeros(0, bool)
        table = np.c_[pos, data[:, 3]][keep]
        frame = np.array([index[t] for t in data[keep, 0]], dtype=int)
        cols = 2 if kind == "p" else 3
        out[kind] = _split(table[:, :cols], frame, len(order))
    return order, out["p"], out["b"]


def _split(table: np.ndarray, frame: np.ndarray, n: int) -> list[np.ndarray]:
    """Rows of table grouped by frame number, one array per frame."""
    by = np.argsort(frame, kind="stable")
    cuts = np.searchsorted(frame[by], np.arange(1, n))
    return np.split(table[by], cuts)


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
    off: np.ndarray       # how far the players' middle is from halfway between the goals, metres
    lopsided: np.ndarray  # share of players by which one side of halfway outnumbers the other
    midshare: np.ndarray  # share of players within MID_M of halfway
    loud: np.ndarray      # loudness of the voices in the film's sound (log scale); zeros if it has none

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


MID_M = 6.0   # players this close to halfway (along the court) count as "in the middle"


def summarize(times: np.ndarray, players: list[np.ndarray], balls: list[np.ndarray], cfg: dict,
              loud: np.ndarray | None = None) -> Seconds:
    """loud: loudness of each second of the film from its start, if it has sound."""
    scale = np.array([cfg["court"]["length_m"], cfg["court"]["width_m"]])
    halfway = float(np.mean([g[0] for g in cfg["court"]["goals"]]))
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
    shape = [[] for _ in range(n)]
    for i, s in enumerate(bucket):
        count[s].append(len(players[i]))
        if len(players[i]):
            cx[s].append(players[i][:, 0].mean())
        if len(players[i]) >= 6:
            x = (players[i][:, 0] - halfway) * scale[0]
            shape[s].append((abs(x.mean()), abs((x > 0).sum() - (x < 0).sum()) / len(x), (np.abs(x) < MID_M).mean()))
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
    # Seconds with too few players to judge take the film's typical value.
    form = np.array([np.mean(v, axis=0) if v else [np.nan] * 3 for v in shape])
    typical = np.where(np.isfinite(form).any(axis=0), np.nanmedian(np.where(np.isfinite(form), form, np.nan), axis=0)
                       if np.isfinite(form).any() else 0.0, 0.0)
    form = np.where(np.isfinite(form), form, typical)
    sound = np.zeros(n)
    if loud is not None and len(loud):
        sound = np.asarray(loud, float)[int(t0):int(t0) + n]
        sound = np.pad(sound, (0, n - len(sound)), mode="edge") if len(sound) else np.zeros(n)
    return Seconds(
        off=form[:, 0], lopsided=form[:, 1], midshare=form[:, 2], loud=sound,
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


# ---------------------------------------------------------------- moments that may be goals

def _mean_over(x: np.ndarray, a: int, c: int) -> np.ndarray:
    """For each second t, the mean of x over seconds t+a up to (not including) t+c."""
    x = np.asarray(x, float)
    n = len(x)
    lo, hi = min(a, 0), max(c, 0)
    padded = np.r_[np.full(-lo, x[0]), x, np.full(hi, x[-1])]
    total = np.r_[0.0, np.cumsum(padded)]
    start = np.arange(n) + a - lo
    return (total[start + (c - a)] - total[start]) / (c - a)


def signs(sec: Seconds, cfg: dict) -> dict[str, np.ndarray]:
    """The signs of a goal, each measured for every second as if a goal had just
    been scored then."""
    g, c = cfg["goals"], cfg["court"]
    scale = np.array([c["length_m"], c["width_m"]])
    goals = [np.array(pt, dtype=float) for pt in c["goals"]]
    centre = (goals[0] + goals[1]) / 2
    at_goal = np.any([_near(sec.ball, pt, g["goal_radius_m"], scale) for pt in goals], axis=0)
    at_centre = _near(sec.ball, centre, g["center_radius_m"], scale)
    loud_now = np.max([np.roll(sec.loud, k) for k in range(-3, 4)], axis=0)
    return {
        # afterwards, players walk back rather than run
        "slow_after": -_mean_over(sec.speed, 2, 10),
        # then line up for the restart: evenly either side of halfway, many near it
        "even_soon": -_mean_over(sec.lopsided, 6, 14),
        "middle_soon": _mean_over(sec.midshare, 6, 14),
        "middle_later": _mean_over(sec.midshare, 14, 26),
        "centred_soon": -_mean_over(sec.off, 6, 14),
        # a shout
        "loud_now": loud_now,
        "loud_after": _mean_over(sec.loud, 0, 6),
        # the ball seen at a goal, then lost (in the net, or carried), then at the centre
        "ball_at_goal": _mean_over(at_goal, -4, 8),
        "ball_lost_after": _mean_over(np.isnan(sec.ball[:, 0]), 0, 10),
        "ball_at_centre_later": _mean_over(at_centre, 8, 30),
    }


# How much each sign counts: all the same. Weights fitted to the answers from
# four reviewed games (88 goals) found fewer of a held-out game's goals than
# equal weights did, however they were fitted, and no re-weighting tried found
# more of the goals in the one game with a reel cut by hand.
WEIGHTS = {
    "slow_after": 1.0, "even_soon": 1.0, "middle_soon": 1.0, "middle_later": 1.0, "centred_soon": 1.0,
    "loud_now": 1.0, "loud_after": 1.0, "ball_at_goal": 1.0, "ball_lost_after": 1.0, "ball_at_centre_later": 1.0,
}


# The signs that only mean something when play restarts from the middle after a goal.
RESTART_SIGNS = ("even_soon", "middle_soon", "middle_later", "centred_soon", "ball_at_centre_later")


def weights(cfg: dict) -> np.ndarray:
    """How much each sign counts in this film. Players cannot be counted on to
    take the ball back to the middle after a goal, so the signs of such a
    restart are left out unless the settings say this game was played that way:
    otherwise they only favour moments when players happened to be in the middle."""
    restart = cfg["goals"].get("restart_from_centre", False)
    return np.array([w if restart or name not in RESTART_SIGNS else 0.0 for name, w in WEIGHTS.items()])


def standardized(sec: Seconds, cfg: dict) -> np.ndarray:
    """One column per sign, each put on a common scale within this film."""
    table = signs(sec, cfg)
    cols = np.stack([table[name] for name in WEIGHTS], axis=1)
    spread = cols.std(axis=0)
    return (cols - cols.mean(axis=0)) / np.where(spread > 0, spread, 1.0)


def moment_scores(sec: Seconds, cfg: dict) -> np.ndarray:
    """For each second, how much it looks like the moment of a goal."""
    score = standardized(sec, cfg) @ weights(cfg)
    return _mean_over(score, -2, 3)     # a goal's signs agree for a few seconds running


@dataclass
class Candidate:
    time: float        # film time of the possible goal, seconds
    score: float


def _near(ball: np.ndarray, point, radius_m: float, scale: np.ndarray) -> np.ndarray:
    d = np.linalg.norm((ball - np.asarray(point, dtype=float)) * scale, axis=1)
    return np.nan_to_num(d, nan=np.inf) <= radius_m


def goal_candidates(sec: Seconds, cfg: dict) -> list[Candidate]:
    """The best-scoring moments during play, at least goals.apart_s apart, in film order."""
    g = cfg["goals"]
    score = moment_scores(sec, cfg)
    in_game = play_mask(sec, cfg)
    chosen: list[int] = []
    for i in np.argsort(-score):
        if len(chosen) >= g["candidates"]:
            break
        if in_game[i] and all(abs(i - j) >= g["apart_s"] for j in chosen):
            chosen.append(int(i))
    return [Candidate(sec.t0 + i, round(float(score[i]), 3)) for i in sorted(chosen)]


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


def write_outputs(out_dir: Path, sec: Seconds, cfg: dict) -> list[Candidate]:
    candidates = goal_candidates(sec, cfg)
    in_game = play_mask(sec, cfg)

    with open(out_dir / "seconds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "clock", "players", "speed_mps", "cx", "ball_x", "ball_y", "play"])
        for i in range(len(sec)):
            bx, by = sec.ball[i]
            w.writerow([sec.t0 + i, clock(sec.t0 + i), sec.players[i], round(sec.speed[i], 2),
                        round(sec.cx[i], 3), "" if np.isnan(bx) else round(bx, 3),
                        "" if np.isnan(by) else round(by, 3), int(in_game[i])])

    with open(out_dir / "candidates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "clock", "score"])
        w.writerows([c.time, clock(c.time), c.score] for c in candidates)
    return candidates


def run(out_dir: Path, cfg: dict, loud: np.ndarray | None = None) -> list[Candidate]:
    times, players, ball = load_detections(out_dir / "detections.csv.gz", cfg["court"])
    return write_outputs(out_dir, summarize(times, players, ball, cfg, loud), cfg)
