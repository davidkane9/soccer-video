"""Find the floor and the two goals in a film, with no help from the user.

Games are played at a few known venues, each with a rectangular floor of known
size and colour (see venues in the settings). The film is matched to a venue
by the colour of its floor. The camera is put somewhere different for every
game, so for each film we work out where it is: we look for the edge of the
floor and search for the camera position, direction and focal length that put
the floor's sides (walls, or the strip round a gym floor) on that edge. Players' heights settle
how far away the camera is. A plain pinhole camera is used; a wide lens bends
the walls a little, which costs some accuracy at the edges of the picture.

The goals are white frames that stay put while players move, so they stand out
in the median of frames taken a few seconds apart. A far goal is small and
often hidden by players, so when one cannot be seen it is taken to be where
it usually stands.

Arena coordinates: along runs 0..length from the left end wall to the right
one, across runs 0..width from the far wall to the near one, and the third
axis points down, so heights are negative.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import video

ANALYSIS_WIDTH = 1920        # frames are scaled to this width to find the arena
CORNER_M = 2.5               # wall ends left out of the fit: the corners are rounded
GOAL_MERGE_M = 3.0           # white pieces this close together are one goal


@dataclass
class View:
    """A pinhole camera: focal length in pixels, rotation (Rodrigues vector)
    and translation, for an image ANALYSIS_WIDTH wide and `height` tall."""
    f: float
    rvec: np.ndarray
    t: np.ndarray
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, ANALYSIS_WIDTH / 2], [0, self.f, self.height / 2], [0, 0, 1]])

    @property
    def R(self) -> np.ndarray:
        import cv2
        return cv2.Rodrigues(np.asarray(self.rvec, float))[0]

    def camera_coords(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, float).reshape(-1, 3)
        return points @ self.R.T + self.t

    def project(self, points: np.ndarray) -> np.ndarray:
        """Arena points (along, across, down) to pixels."""
        x = self.camera_coords(points) @ self.K.T
        return x[:, :2] / x[:, 2:3]

    def floor_homography(self) -> np.ndarray:
        """3x3 matrix taking floor points (along, across, 1) to pixels."""
        rt = np.c_[self.R[:, :2], self.t]
        return self.K @ rt

    def to_floor(self, pixels: np.ndarray) -> np.ndarray:
        """Pixels to floor points (along, across), assuming they lie on the floor."""
        p = np.c_[np.asarray(pixels, float).reshape(-1, 2), np.ones(len(np.asarray(pixels).reshape(-1, 2)))]
        q = p @ np.linalg.inv(self.floor_homography()).T
        return q[:, :2] / q[:, 2:3]

    def floor_in_picture(self, shape: tuple[int, int], length: float, width: float, margin: float) -> np.ndarray:
        """Which pixels show the arena floor, `margin` metres in from the walls.
        Right even when part of the arena is beside or behind the camera."""
        h, w = shape
        xs, ys = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        q = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)], axis=1) @ np.linalg.inv(self.floor_homography()).T
        with np.errstate(divide="ignore", invalid="ignore"):
            along, across = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
            ahead = along * self.R[2, 0] + across * self.R[2, 1] + self.t[2] > 0
            inside = ahead & (along > margin) & (along < length - margin) & (across > margin) & (across < width - margin)
        return inside.reshape(h, w).astype(np.uint8)

    def params(self) -> np.ndarray:
        return np.r_[self.f, self.rvec, self.t]

    @classmethod
    def from_params(cls, p: np.ndarray, height: int) -> "View":
        return cls(float(p[0]), np.array(p[1:4]), np.array(p[4:7]), height)


# ---------------------------------------------------------------- frames

def sample_frames(film: str | Path, start: float, span: float, count: int) -> list[np.ndarray]:
    """count frames spread over span seconds from start, ANALYSIS_WIDTH wide."""
    rate = count / span
    out = []
    for _, frame in video.frames(film, rate, ANALYSIS_WIDTH, start, start + span):
        out.append(frame.copy())
        if len(out) == count:
            break
    if len(out) < 3:
        raise SystemExit(f"Could not read enough frames from {film} to find the arena.")
    return out


TURF = {"hue": [26, 89], "min_saturation": 61, "min_brightness": 0}


def floor_mask(image: np.ndarray, floor: dict = TURF) -> np.ndarray:
    """The largest region of the floor's colour: the floor, with painted lines
    and goals closed over. All zeros if nothing in the picture has that colour."""
    import cv2
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lo, hi = floor["hue"]
    same = ((hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) & (hsv[..., 1] >= floor["min_saturation"])
            & (hsv[..., 2] >= floor["min_brightness"])).astype(np.uint8)
    same = cv2.morphologyEx(same, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    same = cv2.morphologyEx(same, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(same)
    if n < 2:
        return np.zeros(image.shape[:2], np.uint8)
    whole = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    return _without_outside(whole, hsv)


OUTSIDE_SHARE = 0.05         # a strip beyond a wall is at most this much of the floor


def _without_outside(mask: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """The floor without any strip of the same colour lying beyond a wall.

    When a wall runs along the side of the picture, floor of the same colour
    outside it can show past the wall's white top, and closing over painted
    lines joins it to the floor. Such a strip is a small piece, cut off from
    the rest by white, that runs off the picture; it is removed along with
    the white beside it, so that the floor ends at the wall."""
    import cv2
    white = cv2.dilate(((hsv[..., 1] < 70) & (hsv[..., 2] > 180)).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask & (1 - white))
    if n < 3:
        return mask
    h, w = mask.shape
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    outside = np.zeros_like(mask)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        at_side = x == 0 or y == 0 or x + bw == w or y + bh == h
        if i != main and at_side and 200 <= area < OUTSIDE_SHARE * stats[main, cv2.CC_STAT_AREA]:
            outside |= (labels == i).astype(np.uint8)
    if not outside.any():
        return mask
    beside = white & cv2.dilate(outside, np.ones((41, 41), np.uint8))
    kept = mask & (1 - (outside | beside))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(kept)
    return (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)


MIN_FLOOR_SHARE = 0.15       # a venue's floor fills at least this much of the picture


def which_venue(image: np.ndarray, venues: dict) -> tuple[str, np.ndarray]:
    """The venue whose floor colour covers the most of the picture, and that floor."""
    masks = {name: floor_mask(image, venue["floor"]) for name, venue in venues.items()}
    name = max(masks, key=lambda k: masks[k].mean())
    if masks[name].mean() < MIN_FLOOR_SHARE:
        raise SystemExit(f"No floor of a known venue ({', '.join(venues)}) found in the film. "
                         "Is the camera pointing at the game?")
    return name, masks[name]


def floor_edge(mask: np.ndarray, step: int = 3) -> np.ndarray:
    """Points on the outline of the floor, leaving out the edges of the picture."""
    import cv2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(contours, key=len).reshape(-1, 2)[::step].astype(float)
    h, w = mask.shape
    away = (pts[:, 0] > 4) & (pts[:, 0] < w - 5) & (pts[:, 1] > 4) & (pts[:, 1] < h - 5)
    return pts[away]


# ---------------------------------------------------------------- fitting the walls

def _walls(length: float, width: float) -> list[np.ndarray]:
    """Each wall as a densely sampled line of floor points, rounded corners left out."""
    c = CORNER_M
    ends = [((c, 0), (length - c, 0)),            # far
            ((length, c), (length, width - c)),   # right end
            ((length - c, width), (c, width)),    # near
            ((0, width - c), (0, c))]             # left end
    out = []
    for (x0, y0), (x1, y1) in ends:
        s = np.linspace(0, 1, 60)[:, None]
        out.append(np.c_[x0 + s * (x1 - x0), y0 + s * (y1 - y0), np.zeros(len(s))])
    return out


def _wall_lines(view: View, walls: list[np.ndarray], shape: tuple[int, int]):
    """For each wall: its line in the picture (a, b, c with a^2 + b^2 = 1) and the
    projected samples that land in or near the picture, or None if it is out of view."""
    h, w = shape
    out = []
    for wall in walls:
        z = view.camera_coords(wall)[:, 2]
        px = view.project(wall)[z > 0.5]
        near = px[(px[:, 0] > -0.2 * w) & (px[:, 0] < 1.2 * w) & (px[:, 1] > -0.2 * h) & (px[:, 1] < 1.2 * h)]
        if len(near) < 2:
            out.append(None)
            continue
        p0, p1 = near[0], near[-1]
        d = p1 - p0
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        out.append((np.r_[n, -n @ p0], near))
    return out


def _assign(view: View, walls, edge: np.ndarray, shape, tol: float) -> np.ndarray:
    """Index of the wall each edge point lies on (-1 for none within tol pixels)."""
    lines = _wall_lines(view, walls, shape)
    best = np.full(len(edge), np.inf)
    which = np.full(len(edge), -1)
    for k, item in enumerate(lines):
        if item is None:
            continue
        _, samples = item
        a, b = samples[0], samples[-1]                  # the wall's segment in the picture
        ab = b - a
        s = np.clip((edge - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
        d = np.linalg.norm(edge - (a + s[:, None] * ab), axis=1)
        closer = d < best
        best[closer], which[closer] = d[closer], k
    which[best > tol] = -1
    return which


def _residuals(pose: np.ndarray, f: float, walls, edge: np.ndarray, which: np.ndarray, shape) -> np.ndarray:
    view = View.from_params(np.r_[f, pose], shape[0])
    lines = _wall_lines(view, walls, shape)
    res = np.zeros(len(edge))
    for k, item in enumerate(lines):
        mine = which == k
        if not mine.any():
            continue
        if item is None:
            res[mine] = 50.0
            continue
        line, _ = item
        res[mine] = edge[mine] @ line[:2] + line[2]
    return res


def fit_quality(view: View, walls, edge: np.ndarray, shape) -> tuple[float, int]:
    """How well the walls sit on the floor's edge: of the edge points within 20
    pixels of a wall, the share within 4; and how many walls have 30 such points.
    Some of the edge is never a wall (a painted line, a bag against the boards),
    so only the edge near a wall is judged."""
    near = _assign(view, walls, edge, shape, 20.0)
    on = _assign(view, walls, edge, shape, 4.0)
    share = float((on >= 0).sum() / max(1, (near >= 0).sum()))
    return share, int((np.bincount(on[on >= 0], minlength=4) >= 30).sum())


def edge_lines(edge: np.ndarray, tol: float = 2.0, min_points: int = 30, max_lines: int = 8,
               seed: int = 0) -> list[np.ndarray]:
    """The straight stretches of the floor's edge, longest first, as arrays of points.

    The walls are straight; most other things on the edge (players against the
    boards, a bag, the end of a painted line) are not, so working from straight
    stretches keeps them out of the fit."""
    rng = np.random.default_rng(seed)
    pts = edge.copy()
    out = []
    for _ in range(max_lines):
        if len(pts) < min_points:
            break
        best = None
        for _ in range(400):
            i, j = rng.choice(len(pts), 2, replace=False)
            d = pts[j] - pts[i]
            if np.linalg.norm(d) < 20:
                continue
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            inl = np.abs((pts - pts[i]) @ n) < tol
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_points:
            break
        m = pts[best].mean(0)
        _, _, vt = np.linalg.svd(pts[best] - m)
        inl = np.abs((pts - m) @ vt[1]) < tol
        # keep the longest unbroken run along the line, so collinear scraps do not join up
        along = (pts[inl] - m) @ vt[0]
        order = np.argsort(along)
        runs = np.split(order, np.flatnonzero(np.diff(along[order]) > 40) + 1)
        run = max(runs, key=len)
        if len(run) >= min_points and np.ptp(along[run]) > 80:
            out.append(pts[inl][run])
        pts = pts[~inl]
    return out


def _match_lines(view: View, walls, segments: list[np.ndarray], shape, tol: float) -> list[int]:
    """The wall each straight stretch lies along, or -1: the nearest wall in the
    picture, if it runs the same way (within 10 degrees) and lies within tol pixels."""
    lines = _wall_lines(view, walls, shape)
    out = []
    for seg in segments:
        d = seg[-1] - seg[0]
        direction = d / max(np.linalg.norm(d), 1e-9)
        best, which = np.inf, -1
        for k, item in enumerate(lines):
            if item is None:
                continue
            line, samples = item
            if abs(direction @ line[:2]) > np.sin(np.radians(10)):
                continue
            a, b = samples[0], samples[-1]
            ab = b - a
            s = np.clip((seg - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
            dist = float(np.median(np.linalg.norm(seg - (a + s[:, None] * ab), axis=1)))
            if dist < best:
                best, which = dist, k
        out.append(which if best <= tol else -1)
    return out


def fit_view(edge: np.ndarray, shape: tuple[int, int], start: View, length: float, width: float) -> tuple[View, float, int]:
    """Camera near `start`, with its focal length, that puts the arena walls on
    the floor's edge; with its fit_quality.

    The straight stretches of the floor's edge are matched to walls from a range
    of starting directions around `start`, and the fit that explains the most of
    them is kept."""
    import cv2
    from scipy.optimize import least_squares
    walls = _walls(length, width)
    segments = edge_lines(edge)
    if len(segments) < 2:
        raise SystemExit("Could not find the arena walls in the film: the floor has no straight edges.")
    best = None
    yaws = np.radians([0, -4, 4, -8, 8, -12, 12])
    pitches = np.radians([0, -4, 4, -8, 8])
    for dyaw in yaws:
        for dpitch in pitches:
            turn = cv2.Rodrigues(np.array([dpitch, 0.0, 0.0]))[0] @ cv2.Rodrigues(np.array([0.0, dyaw, 0.0]))[0]
            pose = np.r_[cv2.Rodrigues(turn @ start.R)[0].ravel(), turn @ start.t]
            for tol in (80, 30, 10, 4):
                view = View.from_params(np.r_[start.f, pose], shape[0])
                match = _match_lines(view, walls, segments, shape, tol)
                if len({m for m in match if m >= 0}) < 2:
                    break
                pts = np.concatenate([seg for seg, m in zip(segments, match) if m >= 0])
                which = np.concatenate([np.full(len(seg), m) for seg, m in zip(segments, match) if m >= 0])
                pose = least_squares(_residuals, pose, args=(start.f, walls, pts, which, shape),
                                     loss="soft_l1", f_scale=2.0, x_scale="jac").x
            view = View.from_params(np.r_[start.f, pose], shape[0])
            match = _match_lines(view, walls, segments, shape, 4.0)
            explained = sum(len(seg) for seg, m in zip(segments, match) if m >= 0)
            n_walls = len({m for m in match if m >= 0})
            # More walls matched beats more edge explained: a wrong view can explain a
            # lot of edge by taking a painted line for a wall, but not find all four.
            if n_walls >= 3 and (best is None or (n_walls, explained) > best[0]):
                best = ((n_walls, explained), view)
    if best is None:
        raise SystemExit("Could not find the arena walls in the film.")
    share, n_walls = fit_quality(best[1], walls, edge, shape)
    return best[1], share, n_walls


# ---------------------------------------------------------------- searching for the camera

# The camera is put somewhere different for every game and its lens setting
# can change too, so nothing is assumed about the view: these directions,
# turned from the usual view, and these focal lengths (pixels) are all tried.
SEARCH_TURNS_DEG = (-45, -30, -15, 0, 15, 30, 45)
SEARCH_FOCALS = range(500, 1500, 100)
PERSON_M = 1.75                       # a standing player, head to foot


def height_ratios(view: View, people: np.ndarray) -> np.ndarray:
    """For each player, how tall they look compared with how tall this view says
    a standing player should look where they stand: 1 when the view has the
    scale right. people: rows of (x, top, bottom) in pixels."""
    feet = view.to_floor(people[:, [0, 2]])
    expected = np.linalg.norm(view.project(np.c_[feet, np.full(len(feet), -PERSON_M)])
                              - view.project(np.c_[feet, np.zeros(len(feet))]), axis=1)
    return (people[:, 2] - people[:, 1]) / np.maximum(expected, 1e-6)


def height_ratio(view: View, people: np.ndarray) -> float:
    return float(np.median(height_ratios(view, people)))


def _height_misfit(view: View, people: np.ndarray, length: float, width: float) -> float:
    """How far, on average, the players on the floor are from the right size."""
    feet = view.to_floor(people[:, [0, 2]])
    on = (feet[:, 0] > 0) & (feet[:, 0] < length) & (feet[:, 1] > 0) & (feet[:, 1] < width)
    if on.sum() < 20:
        return np.inf
    return float(np.mean(np.abs(np.log(np.clip(height_ratios(view, people[on]), 0.05, 20)))))


def search_view(edge: np.ndarray, shape: tuple[int, int], usual: View, length: float, width: float,
                people: np.ndarray | None = None) -> tuple[View, float, int]:
    """The camera that puts the arena walls on the floor's edge, looking in every
    direction the camera could plausibly point; with its fit_quality.

    The walls alone cannot tell a long lens far away from a wide one close up:
    both put the walls in the same place. Players are of a known height, so of
    the views that fit the walls about equally well, those that make the
    players the right size are preferred."""
    import cv2
    found = []
    for f in SEARCH_FOCALS:
        for yaw in SEARCH_TURNS_DEG:
            for pitch in SEARCH_TURNS_DEG:
                turn = cv2.Rodrigues(np.radians([pitch, 0.0, 0.0]))[0] @ cv2.Rodrigues(np.radians([0.0, yaw, 0.0]))[0]
                start = View(float(f), cv2.Rodrigues(turn @ usual.R)[0].ravel(), turn @ usual.t, shape[0])
                try:
                    view, share, n_walls = fit_view(edge, shape, start, length, width)
                except SystemExit:
                    continue
                found.append((n_walls, share, view))
    if not found:
        raise SystemExit("Could not find the arena walls in the film.")
    most_walls = max(n for n, _, _ in found)
    best_share = max(share for n, share, _ in found if n == most_walls)
    good = [(share, view) for n, share, view in found if n == most_walls and share >= best_share - 0.05]
    # Players' heights narrow the choice but several lenses can suit them about
    # equally; among those, and when no players were seen, the view from nearest
    # to where the camera usually goes is taken.
    if people is not None and len(people) >= 20:
        misfit = [_height_misfit(view, people, length, width) for _, view in good]
        if np.isfinite(min(misfit)):
            good = [item for item, m in zip(good, misfit) if m <= min(misfit) + 0.01]
    home = -usual.R.T @ usual.t
    share, view = min(good, key=lambda item: np.linalg.norm(-item[1].R.T @ item[1].t - home))
    return view, share, most_walls


def standing_people(frames: list[np.ndarray], model_file: str, device: str | None) -> np.ndarray:
    """Players standing fully in view in the sampled frames, as (x, top, bottom) pixels."""
    from ultralytics import YOLO
    model = YOLO(model_file)
    out = []
    for frame in frames:
        h, w = frame.shape[:2]
        boxes = model.predict(frame, imgsz=w, conf=0.4, classes=[0], device=device, verbose=False)[0].boxes
        for x0, y0, x1, y1 in boxes.xyxy.cpu().numpy():
            upright = (y1 - y0) > 1.8 * (x1 - x0)
            whole = x0 > 4 and y0 > 4 and x1 < w - 5 and y1 < h - 5
            if upright and whole:
                out.append(((x0 + x1) / 2, y0, y1))
    return np.array(out, float).reshape(-1, 3)


# ---------------------------------------------------------------- the goals

def find_goals(median: np.ndarray, view: View, length: float, width: float) -> list[np.ndarray | None]:
    """Floor position (along, across) of the goal in each half of the arena, or
    None for a half where none can be seen.

    A goal is a cluster of white that stays put. Painted lines are long and thin;
    cones, balls and bags are small or not white. The goal's position is where its
    lowest white pixels meet the floor.
    """
    import cv2
    h, w = median.shape[:2]
    hsv = cv2.cvtColor(median, cv2.COLOR_BGR2HSV)
    inside = view.floor_in_picture((h, w), length, width, 0.3)
    white = ((hsv[..., 1] < 70) & (hsv[..., 2] > 150)).astype(np.uint8) & inside
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(white, np.ones((5, 5), np.uint8)))
    found: list[tuple[float, np.ndarray, bool]] = []   # (white pixels, base on the floor, stands up)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        ys, xs = np.nonzero((labels == i) & (white > 0))
        if len(xs) < 40:
            continue
        # The base of whatever this is: read as if on the floor, a standing object's
        # higher parts land further from the camera, so the base is the part that
        # lands nearest to it.
        on = view.to_floor(np.c_[xs, ys])
        foot = (-view.R.T @ view.t)[:2]
        reach = np.linalg.norm(on - foot, axis=1)
        base = on[reach <= np.percentile(reach, 15)]
        spot = np.median(base, axis=0)
        spread = np.ptp(base, axis=0).max()
        # Ignore the foot of the white boards round the edge, which can show inside
        # the arena's outline when the fit is a few pixels out.
        on_floor = (1.0 < spot[0] < length - 1.0) and (1.0 < spot[1] < width - 1.0)
        if not on_floor:
            continue
        # A goal is a metre or few wide; its outline is a compact cluster, not a line.
        thin = len(xs) / float(bw * bh) < 0.04 or max(bw, bh) > 6 * min(bw, bh)
        if thin or not (0.5 < spread < 6):
            found.append((float(len(xs)), spot, False))   # can still be part of a goal
            continue
        # A goal stands up: in the picture it must rise from its base by at least
        # half of what a metre's height looks like there, and stay close to the
        # upright line through its base (a painted line running away from the
        # camera also rises in the picture, but drifts off to the side).
        foot_px = view.project(np.array([[spot[0], spot[1], 0.0]]))[0]
        metre_px = view.project(np.array([[spot[0], spot[1], -1.0]]))[0] - foot_px
        up = metre_px / max(np.linalg.norm(metre_px), 1e-9)
        rel = np.c_[xs, ys] - foot_px
        rise = rel @ up
        side = np.abs(rel @ np.array([-up[1], up[0]]))
        width_px = np.linalg.norm(view.project(np.array([[spot[0] + 1.5, spot[1], 0.0]]))[0] - foot_px) + \
            np.linalg.norm(view.project(np.array([[spot[0], spot[1] + 1.5, 0.0]]))[0] - foot_px)
        # A goal in front of the far boards shows only its feet on the floor (its top
        # is lost against the white boards), and one at the top of the picture is cut
        # off by its edge: either way its rise cannot be judged.
        cut_off = bool((inside[np.clip(ys - 6, 0, h - 1), xs] == 0).any()) or ys.min() <= 6
        stands = np.percentile(side, 90) <= width_px and (cut_off or rise.max() >= 0.5 * np.linalg.norm(metre_px))
        found.append((float(len(xs)), spot, stands))
    # Only something standing up can be a goal. But a goal far away can show as
    # separate pieces (its two feet, say), and a small piece may not look upright on
    # its own: every piece within GOAL_MERGE_M of an upright one counts as part of
    # that goal, which is placed at their middle, weighted by size.
    best: dict[int, tuple[float, np.ndarray]] = {}
    for half in (0, 1):
        pieces = [(n, spot, up) for n, spot, up in found if int(spot[0] > length / 2) == half]
        for n, spot, up in pieces:
            if not up:
                continue
            group = [(m, q) for m, q, _ in pieces if np.linalg.norm(q - spot) <= GOAL_MERGE_M]
            weight = sum(m for m, _ in group)
            middle = np.sum([m * q for m, q in group], axis=0) / weight
            if half not in best or weight > best[half][0]:
                best[half] = (weight, middle)
    return [best[half][1] if half in best else None for half in (0, 1)]


GOAL_SEARCH_M = 6.0     # a goal seen this far from its usual spot is something else


def place_goals(median: np.ndarray, view: View, length: float, width: float, usual,
                look: bool = True, must_show: bool = True) -> tuple[list[np.ndarray], list[bool]]:
    """Each goal's floor position, and whether it was seen (True) or assumed to
    be at its usual spot (False). look: whether the goals are white frames that
    can be looked for. must_show: whether each must be in the picture, wherever
    it is taken to be."""
    h, w = median.shape[:2]
    seen = find_goals(median, view, length, width) if look else [None, None]
    goals, was_seen = [], []
    for spot, normal in zip(seen, np.asarray(usual, float)):
        ok = spot is not None and np.linalg.norm(spot - normal) <= GOAL_SEARCH_M
        goal = spot if ok else normal
        point = np.array([[goal[0], goal[1], 0.0]])
        x, y = view.project(point)[0]
        if must_show and (view.camera_coords(point)[0, 2] <= 0 or not (0 <= x < w and 0 <= y < h)):
            raise SystemExit("One of the goals is out of the picture. The camera must see both goals.")
        goals.append(goal)
        was_seen.append(bool(ok))
    return goals, was_seen


# ---------------------------------------------------------------- putting it together

def default_view(venue: dict, height: int) -> View:
    v = venue["view"]
    return View(float(v["f"]), np.array(v["rvec"], float), np.array(v["t"], float), height)


def locate(film: str | Path, cfg: dict, check_image: Path | None = None) -> dict:
    """Work out the court settings for one film: corners, size and goals."""
    from . import detect
    info = video.probe(film)
    start = min(max(60.0, info["duration"] * 0.25), max(0.0, info["duration"] - 200))
    frames = sample_frames(film, start, 180, 15)
    median = np.median(np.stack(frames), axis=0).astype(np.uint8)
    shape = median.shape[:2]

    name, floor = which_venue(median, cfg["venues"])
    acfg = cfg["venues"][name]
    length, width = acfg["length_m"], acfg["width_m"]
    print(f"  the venue is: {name}")
    edge = floor_edge(floor)
    people = standing_people(frames, detect.model_path(cfg["detect"]["model"]), detect.device(cfg["detect"]["device"]))
    view, share, n_walls = search_view(edge, shape, default_view(acfg, shape[0]), length, width, people)
    if share < 0.5 or n_walls < 3:
        raise SystemExit(f"Could not match the sides of the floor to the picture ({n_walls} sides found, "
                         f"{share:.0%} of the floor's edge on them). Is the camera pointing at the game?")
    goals, seen = place_goals(median, view, length, width, acfg["goals_m"],
                              look=acfg["white_goals"], must_show=acfg["goals_in_view"])
    for end, was_seen in zip(("left", "right"), seen):
        if acfg["white_goals"] and not was_seen:
            print(f"  the goal at the {end} end could not be made out: taken to be at its usual spot")

    # The rest of the tool describes the court by where its four corners appear in
    # the picture, as fractions of the frame: left end first, then round.
    size = np.array([ANALYSIS_WIDTH, shape[0]])
    corners = view.project(np.array([[0, 0, 0], [0, width, 0], [length, width, 0], [length, 0, 0]], float))
    court = {
        "venue": name,
        "corners": [[round(float(x), 5), round(float(y), 5)] for x, y in corners / size],
        "length_m": length,
        "width_m": width,
        "goals": [[round(float(g[0] / length), 4), round(float(g[1] / width), 4)] for g in goals],
        "fit": round(share, 3),
    }
    if check_image is not None:
        draw_check(median, view, goals, length, width, check_image)
    return court


def draw_check(image: np.ndarray, view: View, goals, length: float, width: float, path: Path) -> None:
    """Save a picture with the arena outline, a 5 m grid and the goals drawn on it."""
    import cv2
    img = image.copy()

    def line(points, colour, thick):
        pts = np.asarray(points, float)
        z = view.camera_coords(pts)[:, 2]
        px = view.project(pts[z > 0.5])
        if len(px) > 1:
            cv2.polylines(img, [np.clip(px, -10000, 10000).astype(np.int32)], False, colour, thick)

    s = np.linspace(0, 1, 100)[:, None]
    for a in np.arange(0, length + 0.01, 5):
        line(np.c_[np.full(len(s), a), s[:, 0] * width, np.zeros(len(s))], (0, 255, 255), 2)
    for b in np.arange(0, width + 0.01, 5):
        line(np.c_[s[:, 0] * length, np.full(len(s), b), np.zeros(len(s))], (0, 255, 255), 2)
    for (x0, y0), (x1, y1) in (((0, 0), (length, 0)), ((length, 0), (length, width)),
                               ((length, width), (0, width)), ((0, width), (0, 0))):
        line(np.c_[x0 + s[:, 0] * (x1 - x0), y0 + s[:, 0] * (y1 - y0), np.zeros(len(s))], (0, 0, 255), 4)
    for g in goals:
        p = view.project(np.array([[g[0], g[1], 0]]))[0]
        cv2.circle(img, (int(p[0]), int(p[1])), 14, (255, 0, 255), -1)
    mid = np.mean(goals, axis=0)
    p = view.project(np.array([[mid[0], mid[1], 0]]))[0]
    cv2.circle(img, (int(p[0]), int(p[1])), 14, (255, 128, 0), -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
