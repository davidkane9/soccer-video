"""Map image positions to court coordinates.

Court coordinates: x runs 0..1 from the first goal line to the other one,
y runs 0..1 across the court. Image positions are fractions of the frame.
"""

from __future__ import annotations

import numpy as np

# Where the four clicked corners land in court coordinates. The first two
# clicks are the two ends of one goal line; the rest continue round the court.
_COURT_CORNERS = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float64)


def homography(corners: list[list[float]]) -> np.ndarray:
    """3x3 matrix taking image fractions to court coordinates."""
    src = np.asarray(corners, dtype=np.float64)
    if src.shape != (4, 2):
        raise SystemExit("court.corners must be four [x, y] pairs. Run: soccer-video calibrate FILM")
    rows = []
    for (x, y), (u, v) in zip(src, _COURT_CORNERS):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def to_court(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Convert an (n, 2) array of image fractions to court coordinates."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return points
    homog = np.c_[points, np.ones(len(points))] @ h.T
    return homog[:, :2] / homog[:, 2:3]


def on_court(points: np.ndarray, margin: float) -> np.ndarray:
    points = np.asarray(points).reshape(-1, 2)
    return ((points >= -margin) & (points <= 1 + margin)).all(axis=1)
