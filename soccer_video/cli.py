"""soccer-video FILM: write a highlights video of every goal next to the film.

Working files go in a hidden .soccer-video folder beside the film, so a second
run reuses the slow steps (finding the arena and detecting players and ball).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from . import analyze, config, cut, video


def work_dir(film: Path) -> Path:
    path = film.parent / ".soccer-video" / film.stem
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_path(film: Path, work: Path) -> Path:
    """highlights.<ext> beside the film, unless a file of that name is there that
    this tool did not write; then highlights-2, -3 and so on. Nothing is ever
    overwritten except the tool's own earlier output."""
    record = work / "output.json"
    ours = json.loads(record.read_text()).get("path") if record.exists() else None
    suffix = cut.output_suffix(film)
    n = 1
    while True:
        candidate = film.parent / (f"highlights{suffix}" if n == 1 else f"highlights-{n}{suffix}")
        # The disk may ignore case, so compare against what is actually there.
        same_name = [p for p in film.parent.iterdir() if p.name.lower() == candidate.name.lower()]
        if not same_name or (ours and str(same_name[0]) == ours):
            return same_name[0] if same_name else candidate
        n += 1


def find_court(film: Path, work: Path, cfg: dict, redo: bool) -> None:
    from . import arena

    path = work / "court.yaml"
    if redo or not path.exists():
        print("Finding the arena and the goals...", flush=True)
        court = arena.locate(film, cfg, check_image=work / "court.jpg")
        path.write_text(yaml.safe_dump(court, sort_keys=False))
        print(f"  found (check picture: {work / 'court.jpg'})")
    cfg["court"].update(yaml.safe_load(path.read_text()))


def detect_players(film: Path, work: Path, cfg: dict, redo: bool) -> None:
    from . import detect

    target = work / "detections.csv.gz"
    if redo or not target.exists():
        print("Finding players and the ball (the slow part)...", flush=True)
        detect.run(str(film), target, cfg)


def make_highlights(film: Path, work: Path, cfg: dict) -> Path | None:
    stats = analyze.run(work, cfg)
    print(f"Goals: {stats['goals']} found ({stats['candidates']} pauses in play considered)")
    duration = video.probe(film)["duration"]
    g = cfg["goals"]
    ranges = cut.goal_ranges(analyze.read_goal_times(work / "goals.csv"), g["pre_s"], g["post_s"], duration)
    if not ranges:
        print("No goals found, so no highlights were written.")
        return None
    out = output_path(film, work)
    cut.cut(film, ranges, out, cfg["cut"]["reencode"])
    (work / "output.json").write_text(json.dumps({"path": str(out)}))
    print(f"Wrote {out} ({len(ranges)} clips)")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="soccer-video", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("film", help="the raw video file")
    parser.add_argument("--redo", action="store_true",
                        help="find the arena and detect players again instead of reusing earlier work")
    parser.add_argument("--config", default="config.yaml", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    video.require_ffmpeg()
    film = Path(args.film).expanduser().resolve()
    if not film.exists():
        raise SystemExit(f"{film} not found")
    cfg = config.load(args.config)
    work = work_dir(film)
    find_court(film, work, cfg, args.redo)
    detect_players(film, work, cfg, args.redo)
    make_highlights(film, work, cfg)


if __name__ == "__main__":
    main()
