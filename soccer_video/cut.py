"""Cut ranges out of the film and join them into one video."""

from __future__ import annotations

import platform
import subprocess
import tempfile
from pathlib import Path


def merge(ranges: list[tuple[float, float]], lo: float = 0.0, hi: float | None = None) -> list[tuple[float, float]]:
    """Clip ranges to [lo, hi], sort them and join any that overlap."""
    out: list[list[float]] = []
    for a, b in sorted(ranges):
        a = max(lo, a)
        b = b if hi is None else min(hi, b)
        if b - a <= 0:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def goal_ranges(times: list[float], pre: float, post: float, duration: float) -> list[tuple[float, float]]:
    return merge([(t - pre, t + post) for t in times], 0.0, duration)


def _codec_args(reencode: bool) -> list[str]:
    if not reencode:
        return ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    if platform.system() == "Darwin":
        video = ["-c:v", "h264_videotoolbox", "-b:v", "8M"]
    else:
        video = ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast"]
    return video + ["-c:a", "aac", "-b:a", "160k"]


def output_suffix(film: str | Path) -> str:
    suffix = Path(film).suffix.lower()
    return suffix if suffix in (".mp4", ".mov", ".mkv") else ".mp4"


def cut(film: str | Path, ranges: list[tuple[float, float]], out: Path, reencode: bool = False) -> None:
    if not ranges:
        raise ValueError("nothing to cut")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_suffix(film)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        parts = []
        for i, (a, b) in enumerate(ranges):
            part = Path(tmp) / f"part{i:04d}{suffix}"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(film),
                 *_codec_args(reencode), str(part)],
                check=True,
            )
            parts.append(part)
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-c", "copy", str(out)],
            check=True,
        )
