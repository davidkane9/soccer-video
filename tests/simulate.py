"""Write a made-up detections file with known play, breaks and goals.

The film it imitates, in seconds:
    0-60     nobody on court
    60-200   play
    200      GOAL at end 0, 15 s pause, restart from the centre
    215-320  play
    320      save at end 1, 8 s pause, restart from that goal (not a goal)
    328-420  play
    420-520  water break
    520-640  play
    640      GOAL at end 1, 20 s pause, restart from the centre
    660-720  play
    720-780  everyone leaves
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np

GOALS = [200.0, 640.0]
BREAK = (420.0, 520.0)
END_OF_PLAY = 720.0
LENGTH, WIDTH = 28.0, 15.0


def phase(t: float):
    """Return (players on court, speed m/s, where players drift to, ball position or None)."""
    if t < 60 or t >= 720:
        return 0, 0.0, 0.5, None
    if 200 <= t < 215:   # after goal at end 0
        ball = (0.01, 0.5) if t < 207 else (0.5, 0.5)
        return 12, 0.35, 0.5, ball
    if 320 <= t < 328:   # keeper holds the ball at end 1
        return 12, 0.35, 0.62, (0.95, 0.5)
    if 420 <= t < 520:   # water break: a few people wander about
        return 4, 0.3, 0.5, None
    if 640 <= t < 660:   # after goal at end 1
        ball = (0.99, 0.5) if t < 650 else (0.5, 0.5)
        return 12, 0.35, 0.5, ball
    # Play. Just before each stoppage the action is at one end.
    target = 0.5 + 0.12 * np.sin(t / 17.0)
    if 190 <= t < 200:
        target = 0.3
    if 310 <= t < 320 or 630 <= t < 640:
        target = 0.7
    return 12, 2.6, target, "play"


def write(path: Path, fps: int = 4, with_ball: bool = True, seed: int = 1,
          cones: list[tuple[float, float]] = ()) -> None:
    """cones: fixed spots the detector mistakes for a ball, more confidently than the real one."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.1, 0.9, size=(12, 2))
    heading = rng.uniform(0, 2 * np.pi, size=12)
    dt = 1.0 / fps
    with gzip.open(path, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "kind", "u", "v", "conf"])   # the tests' court fills the picture
        for i in range(int(780 * fps)):
            t = i * dt
            n, speed, target, ball = phase(t)
            w.writerow([f"{t:.2f}", "f", "", "", ""])
            # Each player wanders at the phase's speed, pulled toward the target.
            heading += rng.normal(0, 0.5, size=12)
            step = speed * dt * np.c_[np.cos(heading) / LENGTH, np.sin(heading) / WIDTH]
            pull = np.c_[(target - pos[:, 0]) * 0.06 * (speed > 1) + (target - pos[:, 0]) * 0.02, np.zeros(12)]
            pos = np.clip(pos + step + pull, 0.02, 0.98)
            jitter = rng.normal(0, 0.003, size=(12, 2))  # detector noise
            for x, y in (pos + jitter)[:n]:
                w.writerow([f"{t:.2f}", "p", f"{x:.4f}", f"{y:.4f}", "0.80"])
            for cx, cy in cones:
                w.writerow([f"{t:.2f}", "b", f"{cx + rng.normal(0, 0.0005):.4f}", f"{cy + rng.normal(0, 0.0005):.4f}", "0.85"])
            if with_ball and ball is not None and rng.random() < 0.6:  # the ball is often missed
                if ball == "play":
                    ball = (float(np.clip(target + rng.normal(0, 0.12), 0.2, 0.8)), float(rng.uniform(0.1, 0.9)))
                w.writerow([f"{t:.2f}", "b", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "0.30"])
