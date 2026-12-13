"""Command line: soccer-video <step> FILM."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import analyze, config, cut, video


def out_dir(film: str, base: str) -> Path:
    path = Path(base) / Path(film).stem
    path.mkdir(parents=True, exist_ok=True)
    return path


def need_corners(cfg: dict) -> None:
    if not cfg["court"]["corners"]:
        raise SystemExit("The court has not been marked yet. Run: soccer-video calibrate FILM")


def step_detect(args, cfg) -> None:
    from . import detect

    need_corners(cfg)
    target = out_dir(args.film, args.out) / "detections.csv.gz"
    if target.exists() and not args.force:
        print(f"{target} exists; skipping detection (use --force to redo it)")
        return
    detect.run(args.film, target, cfg)


def step_analyze(args, cfg) -> None:
    need_corners(cfg)
    folder = out_dir(args.film, args.out)
    if not (folder / "detections.csv.gz").exists():
        raise SystemExit(f"{folder / 'detections.csv.gz'} not found. Run: soccer-video detect FILM")
    stats = analyze.run(folder, cfg)
    print(f"Goals: {stats['goals']} found ({stats['candidates']} pauses considered) -> {folder / 'goals.csv'}")


def step_cut(args, cfg) -> None:
    folder = out_dir(args.film, args.out)
    if not (folder / "goals.csv").exists():
        raise SystemExit(f"{folder / 'goals.csv'} not found. Run: soccer-video analyze FILM")
    duration = video.probe(args.film)["duration"]
    g = cfg["goals"]
    ranges = cut.goal_ranges(analyze.read_goal_times(folder / "goals.csv"), g["pre_s"], g["post_s"], duration)
    highlights = folder / f"highlights{cut.output_suffix(args.film)}"
    if ranges:
        cut.cut(args.film, ranges, highlights, cfg["cut"]["reencode"])
        print(f"Wrote {highlights} ({len(ranges)} clips)")
    else:
        highlights.unlink(missing_ok=True)
        print("No goals listed in goals.csv, so no highlights were written.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="soccer-video", description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="settings file (default: config.yaml)")
    parser.add_argument("--out", default="out", help="folder for results (default: out)")
    sub = parser.add_subparsers(dest="step", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("film", help="the raw video file")
        return p

    p = add("calibrate", "mark the four corners of the court (once per camera position)")
    p.add_argument("--at", type=float, default=60, help="second of the film to show (default: 60)")
    p = add("detect", "find players and the ball (slow; done once per film)")
    p.add_argument("--force", action="store_true")
    add("analyze", "work out when the goals were scored")
    add("cut", "write the highlights video from goals.csv")
    p = add("run", "detect, analyze and cut: raw film in, highlights out")
    p.add_argument("--force", action="store_true", help="redo detection even if already done")

    args = parser.parse_args(argv)
    cfg = config.load(args.config)
    video.require_ffmpeg()
    if not Path(args.film).exists():
        raise SystemExit(f"{args.film} not found")

    if args.step == "calibrate":
        from . import calibrate

        calibrate.run(args.film, args.config, args.at, cfg["detect"]["width"])
    elif args.step == "detect":
        step_detect(args, cfg)
    elif args.step == "analyze":
        step_analyze(args, cfg)
    elif args.step == "cut":
        step_cut(args, cfg)
    elif args.step == "run":
        step_detect(args, cfg)
        step_analyze(args, cfg)
        step_cut(args, cfg)


if __name__ == "__main__":
    main()
