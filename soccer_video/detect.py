"""Find players and the ball in sampled frames and write where they are in the picture.

This is the slow step (it reads the whole film), so its output is saved to
detections.csv.gz and every later step works from that file. Positions are
fractions of the frame, not places on the court: where the court lies in the
picture is applied later, in analyze, so it can be corrected without detecting
again.
"""

from __future__ import annotations

import csv
import gzip
import time
from pathlib import Path

from . import video

PERSON, BALL = 0, 32  # COCO class ids


def device(requested: str | None) -> str:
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

    dcfg, pcfg = cfg["detect"], cfg["play"]
    info = video.probe(film)
    start = float(pcfg["trim_start"])
    end = info["duration"] - float(pcfg["trim_end"])
    model = YOLO(model_path(dcfg["model"]))
    dev = device(dcfg["device"])
    conf = min(dcfg["player_conf"], dcfg["ball_conf"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part")
    began = time.time()
    last_report = began
    with gzip.open(tmp, "wt", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "kind", "u", "v", "conf"])
        for t, frame in video.frames(film, dcfg["fps"], dcfg["width"], start, end):
            fh_, fw_ = frame.shape[:2]
            result = model.predict(frame, imgsz=dcfg["width"], conf=conf, classes=[PERSON, BALL],
                                   device=dev, verbose=False)[0]
            boxes = result.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            # A row with kind "f" marks every analysed frame, so frames with
            # nobody in them are still counted.
            writer.writerow([f"{t:.2f}", "f", "", "", ""])

            # A player is placed at the feet (bottom middle of the box), the ball
            # at its middle. Every ball-like object is kept, not just the
            # likeliest: cones and spare balls often outscore the game ball, and
            # analyze removes them because they do not move.
            people = (cls == PERSON) & (confs >= dcfg["player_conf"])
            balls = (cls == BALL) & (confs >= dcfg["ball_conf"])
            for kind, mask, v_of in (("p", people, lambda b: b[:, 3]),
                                     ("b", balls, lambda b: (b[:, 1] + b[:, 3]) / 2)):
                b = xyxy[mask]
                for u, v, c in zip((b[:, 0] + b[:, 2]) / 2 / fw_, v_of(b) / fh_, confs[mask]):
                    writer.writerow([f"{t:.2f}", kind, f"{u:.5f}", f"{v:.5f}", f"{c:.2f}"])

            now = time.time()
            if now - last_report > 30:
                done = (t - start) / max(end - start, 1)
                eta = (now - began) * (1 - done) / max(done, 1e-6)
                print(f"  detect: {done:5.1%} of film, about {eta / 60:.0f} min left", flush=True)
                last_report = now
    tmp.replace(out_path)
    print(f"Wrote {out_path} in {(time.time() - began) / 60:.1f} min")
