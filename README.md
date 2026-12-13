# soccer-video

Give it the raw film of a pick-up game and it puts a highlights video, every goal with the 30 seconds before it, in the same folder:

```
soccer-video ~/Desktop/soccer/raw.MP4
```

→ `~/Desktop/soccer/highlights.mp4`

Nothing to click or set up per game. Everything runs on your own computer with free tools.

## Setup (once)

```
brew install ffmpeg
git clone https://github.com/davidkane9/soccer-video.git
cd soccer-video
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Run `soccer-video` with that environment active (`source .venv/bin/activate` in the project folder).

## Each game

1. Film the game with the camera up high, seeing the whole floor and both goals.
2. After a goal, **restart from the middle**, halfway between the goals. This is how the tool tells a goal from a save.
3. Run `soccer-video FILM`.

A 90-minute 4K film takes about half an hour on an Apple Silicon Mac, nearly all of it spent finding players and the ball. The highlights are written as `highlights.mp4` (or `.mov`, matching the film) beside the film. If a file of that name is already there and the tool did not write it, the new one is called `highlights-2.mp4` instead: nothing of yours is overwritten.

Working files go in a hidden `.soccer-video` folder beside the film. Running the command again reuses the slow steps; add `--redo` to do them again. Among the working files:

| File | Contents |
|------|----------|
| `court.jpg` | The picture the arena was found in, with the walls, a 5 m grid and the goals drawn on. Look here first if the results seem wrong. |
| `goals.csv` | The goals found |
| `candidates.csv` | Every pause in play that was considered as a goal, with its score |
| `seconds.csv` | Second by second: players, their speed, the ball's position |
| `detections.csv.gz` | Every player and ball-like object found |

## How it works

**The arena.** The tool knows the arena: a walled rectangle 40.6 m by 23.1 m. The camera moves from game to game, so for each film it works out where the camera is. It matches the film against a reference picture from an earlier game (`soccer_video/reference.jpg`), using the arena's fixed features such as the roof, banners and posts, to see how the camera has turned. Then it checks that the walls in that view sit on the edge of the green floor. If they don't (the camera was moved further, say), it fits the walls itself. The camera's lens records straight lines as straight, so a simple camera model is enough.

**The goals.** The goals are white frames that stay put while players move, so they stand out in the median of frames taken over three minutes. The tool looks for one in each half of the arena that stands up from the floor, which painted lines, cones and bags don't. It finds them wherever they are placed.

**Players and ball.** YOLO finds players and ball-like objects four times a second. Cones, bottles and spare balls are often taken for the ball, so anything that stays in one place for a long time is ignored.

**Goals.** The ball is small and often hidden, so a goal is not detected directly. Every pause in play is scored on three things:

1. The ball was at a goal as play stopped.
2. The ball was at the middle, halfway between the goals, before play restarted.
3. The players were bunched toward one end before the pause and spread around the middle after it.

The restart from the middle counts most. A goal that is restarted quickly from somewhere else will be missed.

## When it can't find the arena

If the camera points somewhere very different, or a goal is out of the picture, the command stops and says so rather than guessing. If the camera's new position becomes the usual one, replace `soccer_video/reference.jpg` with a picture of the new view and update `arena.view` in `soccer_video/default_config.yaml` to match.

## Settings

Settings live in `soccer_video/default_config.yaml`. To change one for yourself, copy it into a `config.yaml` in the folder you run from. The ones most likely to matter:

| Setting | Change it when |
|---------|----------------|
| `goals.threshold` | Lower it if goals are missed; raise it if there are false ones. Compare with the scores in `candidates.csv`. |
| `goals.goal_radius_m` | How close the ball must come to a goal. Raise it if the camera is far from the goals. |
| `goals.pre_s`, `goals.post_s` | How much of each goal to show |
| `play.speed_mps` | Compare with `speed_mps` in `seconds.csv`. Lower it if the pause after a goal is not seen. |
| `play.min_players` | Lower it for small games |
| `cut.reencode` | Set to `true` for cuts exact to the frame (slower). The default cuts on keyframes, within a second or two. |

## Tests

```
pytest
```

## Licence note

Player detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is free under the AGPL-3.0 licence.
