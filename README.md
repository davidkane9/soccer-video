# soccer-video

Takes one raw film of a pick-up soccer game, shot from a fixed camera that sees the whole court, and produces a **highlights** video: every goal, with the 30 seconds before it.

Everything runs on your own computer with free tools.

## Status

First version. The cutting and the detection code run, and the analysis passes its tests on simulated games, but nothing has been tuned on real film yet. Expect to adjust `config.yaml` after the first game. See [Tuning](#tuning).

## Setup (once)

```
brew install ffmpeg
git clone https://github.com/davidkane9/soccer-video.git
cd soccer-video
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run later commands from this folder with the environment active (`source .venv/bin/activate`).

## Each game

```
soccer-video calibrate ~/Movies/2026-12-10.mp4     # only when the camera has moved
soccer-video run ~/Movies/2026-12-10.mp4
```

`calibrate` shows one frame. Click the four corners of the court: first the two ends of one goal line, then carry on round the court. Press Enter to save. The corners go into `config.yaml` and are reused until you calibrate again.

`run` does three steps, which can also be run one at a time:

| Step | What it does | Time for a 90 minute film |
|------|--------------|---------------------------|
| `detect` | Finds players and the ball four times a second | The slow one. Tens of minutes on an Apple Silicon Mac. |
| `analyze` | Works out when the goals were scored | Seconds |
| `cut` | Writes the highlights video | A minute or two |

Results go in `out/<film name>/`:

| File | Contents |
|------|----------|
| `highlights.mp4` | The highlights video |
| `goals.csv` | The goals that were found. **Edit this to fix mistakes.** |
| `candidates.csv` | Every pause that was considered as a goal, with its score |
| `seconds.csv` | Second-by-second player count, speed and ball position |
| `detections.csv.gz` | Raw output of `detect` |

The video keeps the film's own format, so a `.mov` film gives `highlights.mov`.

## Fixing a wrong highlight reel

1. Open `out/<film name>/goals.csv`. Delete the row of a false goal, or add a row for a missed one. Only the `time` column matters, and it accepts `754`, `12:34` or `1:02:03` (time into the raw film).
2. Run `soccer-video cut FILM`.

`cut` never re-runs the analysis, so your edits are kept. Running `analyze` or `run` again overwrites `goals.csv`.

## How goals are found

The ball is small and often hidden, so a goal is not detected directly. Instead, every short pause in play is scored on three things:

1. The ball was at a goal as play stopped.
2. The ball was at the middle of the court before play restarted.
3. The players were bunched toward one end before the pause and spread around the middle after it.

The restart from the middle counts most, because it is what separates a goal from a save or a goal kick. A goal that is restarted quickly from somewhere else will be missed. If the ball is never detected around a pause, only the third signal is used.

The detector often mistakes cones, bottles and spare balls for the ball, and is surer about them than about the real one. Anything that stays in the same place for a long time is therefore ignored, so cones can stay out, including one marking the restart spot.

## Tuning

Copy the settings you want to change from `soccer_video/default_config.yaml` into `config.yaml`. Then re-run `soccer-video analyze FILM` (seconds) and look at the CSV files. The ones most likely to need changing:

| Setting | Change it when |
|---------|----------------|
| `play.speed_mps` | Compare with `speed_mps` in `seconds.csv`. Lower it if the pause after a goal is not seen; raise it if the `play` column is 1 during breaks |
| `play.min_players` | Lower it for small-sided games |
| `play.max_pause_kept_s` | Pauses shorter than this count as part of play, so they can be goal candidates |
| `play.trim_start`, `play.trim_end` | Seconds to drop from the ends of the film, such as a warm-up that looks like play |
| `goals.goal_radius_m` | How close the ball must come to a goal. Raise it if the goals are placed roughly or the camera is far away. |
| `goals.threshold` | Lower it if goals are missed; raise it if there are false ones. Compare with the scores in `candidates.csv`. |
| `court.length_m`, `court.width_m` | Set to the real size of the court |
| `court.goals` | Move these if the goals are not at the middle of each end |
| `cut.reencode` | Set to `true` for cuts exact to the frame (slower). The default cuts on keyframes, within a second or two. |

## Tests

```
pip install -e ".[dev]"
pytest
```

## Licence note

Player detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is free under the AGPL-3.0 licence.
