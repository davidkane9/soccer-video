"""Thin wrappers around ffmpeg and ffprobe."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Iterator

import numpy as np


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found. Install it with: brew install ffmpeg")


def probe(path: str | Path) -> dict:
    """Return width, height and duration (seconds) of the first video stream."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height:stream_side_data=rotation:format=duration",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout
    info = json.loads(out)
    stream = info["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    rotation = 0
    for side in stream.get("side_data_list", []):
        rotation = int(side.get("rotation", 0) or 0)
    if abs(rotation) in (90, 270):  # phone footage stored sideways
        width, height = height, width
    return {"width": width, "height": height, "duration": float(info["format"]["duration"])}


VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv")


def _describe(path: Path) -> tuple[str, str, int, int]:
    """When a clip was recorded (empty if it does not say), its codec and its size."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height:format_tags=creation_time", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    info = json.loads(out.stdout or "{}")
    if out.returncode != 0 or not info.get("streams"):
        raise SystemExit(f"{path} could not be read as a video.")
    stream = info["streams"][0]
    when = info.get("format", {}).get("tags", {}).get("creation_time", "")
    return when, stream["codec_name"], int(stream["width"]), int(stream["height"])


def clips_in(folder: Path) -> list[Path]:
    """The clips of one game in a folder, in the order they were filmed: by the
    recording time each carries, or by name if any of them has none. Videos
    this tool wrote there (highlights...) are not clips."""
    found = [p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
             and not p.name.startswith(".") and not p.name.lower().startswith("highlights")]
    if not found:
        raise SystemExit(f"No video files in {folder}")
    about = {p: _describe(p) for p in found}
    if len({a[1:] for a in about.values()}) > 1:
        listing = ", ".join(f"{p.name} ({a[1]} {a[2]}x{a[3]})" for p, a in sorted(about.items()))
        raise SystemExit(f"The videos in {folder} are not all of one kind, so they cannot be one game's clips: {listing}")
    if all(a[0] for a in about.values()):
        return sorted(found, key=lambda p: (about[p][0], p.name))
    return sorted(found, key=lambda p: p.name)


def join(clips: list[Path], out: Path) -> None:
    """Put the clips end to end in one file, without re-encoding: picture and sound only."""
    codec = _describe(clips[0])[1]
    listing = out.with_suffix(".txt")
    listing.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in clips))
    tmp = out.with_name("part-" + out.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
             *(["-tag:v", "hvc1"] if codec == "hevc" else []),      # so QuickTime will play it
             str(tmp)],
            check=True,
        )
        tmp.replace(out)
    finally:
        listing.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def scaled_size(width: int, height: int, target_width: int) -> tuple[int, int]:
    target_width = min(target_width, width)
    target_width -= target_width % 2
    target_height = round(height * target_width / width / 2) * 2
    return target_width, target_height


def frames(path: str | Path, fps: float, target_width: int,
           start: float = 0.0, end: float | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time_in_seconds, BGR frame) at a fixed rate, decoded by ffmpeg."""
    info = probe(path)
    w, h = scaled_size(info["width"], info["height"], target_width)
    cmd = ["ffmpeg", "-v", "error"]
    if platform.system() == "Darwin":
        # Decode on the Mac's media engine: about 6x faster for 4K HEVC, with
        # identical frames. ffmpeg falls back to software if it cannot be used.
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"]
    cmd += ["-i", str(path), "-an", "-vf", f"fps={fps},scale={w}:{h}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    index = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield start + index / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            index += 1
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()


def grab_frame(path: str | Path, at: float, target_width: int) -> np.ndarray:
    for _, frame in frames(path, 1, target_width, start=at, end=at + 2):
        return frame.copy()
    raise SystemExit(f"Could not read a frame at {at:.0f}s from {path}")


VOICE_HZ = (500, 3000)    # where a shout is loudest; the thud of a ball on the boards is mostly below


def loudness(path: str | Path, rate: int = 8000) -> np.ndarray:
    """How loud the voices are in each second of the film's sound, on a log scale;
    empty if it has none. Only the range of a shouting voice is measured, so a
    shout stands out from kicks and from the ball hitting the boards."""
    from scipy.signal import butter, sosfilt
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True,
    )
    sound = np.frombuffer(done.stdout, np.int16).astype(np.float32)
    seconds = len(sound) // rate
    if done.returncode != 0 or seconds == 0:
        return np.zeros(0)
    sound = sosfilt(butter(4, VOICE_HZ, "bandpass", fs=rate, output="sos"), sound)
    return np.log(np.sqrt((sound[:seconds * rate].reshape(seconds, rate) ** 2).mean(axis=1)) + 1.0)
