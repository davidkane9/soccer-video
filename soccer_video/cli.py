"""soccer-video FILM: write a highlights video of every goal next to the film.

FILM is the film of one game, or a folder holding that game's clips: they are
joined in the order they were filmed, and the highlights go in the folder.

The tool picks out the moments most likely to be goals and shows them to you
in your browser; you press G or X for each, and the highlights are cut from
the ones you keep.

Working files go in a hidden .soccer-video folder beside the film, so a second
run reuses the slow steps (finding the arena and detecting players and ball)
and your answers.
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


def output_path(film: Path, work: Path, folder: Path) -> Path:
    """highlights.<ext> in folder (beside the film), unless a file of that name is there that
    this tool did not write; then highlights-2, -3 and so on. Nothing is ever
    overwritten except the tool's own earlier output."""
    record = work / "output.json"
    ours = json.loads(record.read_text()).get("path") if record.exists() else None
    suffix = cut.output_suffix(film)
    n = 1
    while True:
        candidate = folder / (f"highlights{suffix}" if n == 1 else f"highlights-{n}{suffix}")
        # The disk may ignore case, so compare against what is actually there.
        same_name = [p for p in folder.iterdir() if p.name.lower() == candidate.name.lower()]
        if not same_name or (ours and str(same_name[0]) == ours):
            return same_name[0] if same_name else candidate
        n += 1


def stamp(source: Path, clips: list[Path] | None) -> dict:
    """What tells one film from another of the same name: its size and date, or
    for a folder of clips, their names and sizes."""
    if clips is not None:
        return {"clips": [[p.name, p.stat().st_size] for p in clips]}
    stat = source.stat()
    return {"size": stat.st_size, "modified": int(stat.st_mtime)}


def film_changed(now: dict, work: Path) -> bool:
    """True if the working folder was made from a different film of the same name
    (or different clips). Its working files are then removed, so nothing from
    the old film is reused."""
    record = work / "film.json"
    if record.exists():
        changed = json.loads(record.read_text()) != now
    else:
        changed = (work / "detections.csv.gz").exists()   # made before films were recorded
    if changed:
        for path in work.iterdir():
            if path.is_file() and path.name != "output.json":   # still says which highlights are ours
                path.unlink()
    record.write_text(json.dumps(now))
    return changed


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


def loudness(film: Path, work: Path):
    """How loud the voices in the film are, second by second, worked out once and kept."""
    import numpy as np
    path = work / "voices.npy"
    if not path.exists():
        np.save(path, video.loudness(film))
    return np.load(path)


def find_candidates(film: Path, work: Path, cfg: dict) -> list[analyze.Candidate]:
    return analyze.run(work, cfg, loudness(film, work))


def make_highlights(film: Path, work: Path, cfg: dict, again: bool, folder: Path) -> Path | None:
    from . import review

    g = cfg["goals"]
    candidates = find_candidates(film, work, cfg)
    answers = review.load_answers(work / "review.csv")
    if again or review.unanswered(candidates, answers):
        goals = review.run(film, candidates, work, g["before_s"], g["after_s"])
    else:
        goals = review.goal_times(answers)
        print(f"Using your earlier review ({len(goals)} goals). Add --review to go through the clips again.")
    with open(work / "goals.csv", "w", newline="") as fh:
        fh.write("time,clock\n" + "".join(f"{t:.2f},{analyze.clock(t)}\n" for t in goals))

    duration = video.probe(film)["duration"]
    ranges = cut.goal_ranges(goals, g["pre_s"], g["post_s"], duration)
    if not ranges:
        print("No goals were marked, so no highlights were written.")
        return None
    out = output_path(film, work, folder)
    cut.cut(film, ranges, out, cfg["cut"]["reencode"])
    (work / "output.json").write_text(json.dumps({"path": str(out)}))
    print(f"Wrote {out} ({len(goals)} goals)")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="soccer-video", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("film", help="the raw video file, or a folder holding one game's clips")
    parser.add_argument("--redo", action="store_true",
                        help="find the arena and detect players again instead of reusing earlier work")
    parser.add_argument("--redo-arena", action="store_true",
                        help="find the arena and goals again, keeping the players and ball already found (quick)")
    parser.add_argument("--review", action="store_true",
                        help="go through the clips again, even if every one has an answer")
    parser.add_argument("--score", metavar="REEL",
                        help="a highlights video cut by hand from this film: instead of a review, show "
                             "which of its clips are among the moments the tool would offer")
    parser.add_argument("--config", default="config.yaml", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    video.require_ffmpeg()
    source = Path(args.film).expanduser().resolve()
    if not source.exists():
        raise SystemExit(f"{source} not found")
    clips = None
    if source.is_dir():
        # A folder of clips: they are joined into one film in the working folder,
        # which is only needed while this runs and is removed at the end.
        clips = video.clips_in(source)
        work = source / ".soccer-video" / "joined"
        work.mkdir(parents=True, exist_ok=True)
        film = work / f"film{cut.output_suffix(clips[0])}"
    else:
        film = source
        work = work_dir(film)
    cfg = config.load(args.config)
    redo = args.redo
    if film_changed(stamp(source, clips), work):
        print("This is not the film that was here last time: starting again.")
        redo = True
    if clips is not None and not film.exists():
        print(f"Joining {len(clips)} clips: {', '.join(p.name for p in clips)}", flush=True)
        video.join(clips, film)
    try:
        run(film, work, cfg, args, redo, source if clips is not None else film.parent)
    finally:
        if clips is not None:
            film.unlink(missing_ok=True)


def run(film: Path, work: Path, cfg: dict, args, redo: bool, folder: Path) -> None:
    find_court(film, work, cfg, redo or args.redo_arena)
    detect_players(film, work, cfg, redo)
    if args.score:
        from . import score
        reel = Path(args.score).expanduser().resolve()
        if not reel.exists():
            raise SystemExit(f"{reel} not found")
        clips = score.reel_clips(film, reel, work)
        g = cfg["goals"]
        score.report(clips, find_candidates(film, work, cfg), g["before_s"], g["after_s"])
    else:
        make_highlights(film, work, cfg, args.review, folder)


if __name__ == "__main__":
    main()
