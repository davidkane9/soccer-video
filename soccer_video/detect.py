"""Find players and the ball in sampled frames and write them as court positions.

This is the slow step (it reads the whole film), so its output is saved to
detections.csv.gz and every later step works from that file.
"""

from __future__ import annotations

import csv
import gzip
import time
from pathlib import Path

import numpy as np

from . import court, video

PERSON, BALL = 0, 32  # COCO class ids


def _device(requested: str | None) -> str:
    if requested:
        return requested
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def model_path(name: str) -> str:
    """Where the detection model lives. A bare name such as yolo11n.pt is kept in
    ~/.cache/soccer-video (downloaded there on first use), so running the tool
    from any folder neither clutters it nor downloads the model again."""
    path = Path(name).expanduser()
    if path.is_absolute() or path.exists():
        return str(path)
    return str(Path.home() / ".cache" / "soccer-video" / name)


def run(film: str, out_path: Path, cfg: dict) -> None:
    from ultralytics import YOLO

    dcfg, ccfg, pcfg = cfg["detect"], cfg["court"], cfg["play"]
    h = court.homography(ccfg["corners"])
    info = video.probe(film)
    start = float(pcfg["trim_start"])
    end = info["duration"] - float(pcfg["trim_end"])
    model = YOLO(model_path(dcfg["model"]))
    device = _device(dcfg["device"])
    conf = min(dcfg["player_conf"], dcfg["ball_conf"])
    margin = ccfg["margin"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part")
    began = time.time()
    last_report = began
    with gzip.open(tmp, "wt", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "kind", "x", "y", "conf"])
        for t, frame in video.frames(film, dcfg["fps"], dcfg["width"], start, end):
            fh_, fw_ = frame.shape[:2]
            result = model.predict(frame, imgsz=dcfg["width"], conf=conf, classes=[PERSON, BALL],
                                   device=device, verbose=False)[0]
            boxes = result.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            # A row with kind "f" marks every analysed frame, so frames with
            # nobody in them are still counted.
            writer.writerow([f"{t:.2f}", "f", "", "", ""])

            people = (cls == PERSON) & (confs >= dcfg["player_conf"])
            if people.any():
                b = xyxy[people]
                feet = np.c_[(b[:, 0] + b[:, 2]) / 2 / fw_, b[:, 3] / fh_]
                pos = court.to_court(h, feet)
                keep = court.on_court(pos, margin)
                for (x, y), c in zip(pos[keep], confs[people][keep]):
                    writer.writerow([f"{t:.2f}", "p", f"{x:.4f}", f"{y:.4f}", f"{c:.2f}"])

            # Every ball-like object is kept, not just the likeliest: cones and
            # spare balls often outscore the game ball, and analyze removes
            # them because they do not move.
            balls = (cls == BALL) & (confs >= dcfg["ball_conf"])
            if balls.any():
                b = xyxy[balls]
                mid = np.c_[(b[:, 0] + b[:, 2]) / 2 / fw_, (b[:, 1] + b[:, 3]) / 2 / fh_]
                pos = court.to_court(h, mid)
                keep = court.on_court(pos, margin + 0.05)
                for (x, y), c in zip(pos[keep], confs[balls][keep]):
                    writer.writerow([f"{t:.2f}", "b", f"{x:.4f}", f"{y:.4f}", f"{c:.2f}"])

            now = time.time()
            if now - last_report > 30:
                done = (t - start) / max(end - start, 1)
                eta = (now - began) * (1 - done) / max(done, 1e-6)
                print(f"  detect: {done:5.1%} of film, about {eta / 60:.0f} min left", flush=True)
                last_report = now
    tmp.replace(out_path)
    print(f"Wrote {out_path} in {(time.time() - began) / 60:.1f} min")
