# soccer-video

Give it the raw film of a pick-up game and it puts a highlights video, every goal with the 10 seconds before it, in the same folder:

```
soccer-video ~/Desktop/soccer/raw.MP4
```

→ `~/Desktop/soccer/highlights.mp4`

If the camera saved the game as several clips, give it the folder they are in instead:

```
soccer-video ~/Desktop/soccer/tuesday
```

→ `~/Desktop/soccer/tuesday/highlights.mp4`

The clips are joined in the order they were filmed (by the recording time each one carries, or by name if they have none). The joined film is only kept while the command runs. Every video in the folder counts as a clip of the game, except ones whose names start with `highlights`, so keep other videos out of it.

The tool cannot tell a goal from a near miss well enough on its own, so it picks out the 80 moments most likely to be goals and shows them to you in your browser. You press one key for each. That takes about seven minutes for a game. Everything runs on your own computer with free tools.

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
2. Run `soccer-video FILM` (or `soccer-video FOLDER`).
3. When your browser opens, go through the clips (see below), then press **Done**.

A 75-minute 4K film takes about 20 minutes on an Apple Silicon Mac before the review opens, nearly all of it spent finding players and the ball. The highlights are written as `highlights.mp4` (or `.mov`, matching the film) beside the film. If a file of that name is already there and the tool did not write it, the new one is called `highlights-2.mp4` instead: nothing of yours is overwritten.

## The review

Each clip runs from 14 seconds before a possible goal to 8 seconds after, and repeats until you answer.

| Key | What it does |
|-----|--------------|
| `G` | It is a goal. Press it **as the ball goes in**: the highlight is cut from 10 seconds before that moment to 5 seconds after. |
| `X` | Not a goal. Press it as soon as you can tell. |
| `←` | Go back to the previous clip and answer it again. |
| `Space` | Pause or play |
| `1` `2` `3` | Speed: normal, 1.5 times (the default), double |
| `S` | Sound on or off |

After the last clip you see the goals you marked. If you remember a goal that was not shown, type when it happened in the film and press **Add**. Then press **Done**.

Your answers are saved as you give them. If you stop part-way, running the command again carries on where you left off; once every clip has an answer it rebuilds the highlights without asking. `--review` goes through the clips again.

In the one game checked so far, the 80 clips included 20 of the 21 goals in a reel cut by hand.

Working files go in a hidden `.soccer-video` folder beside the film (inside the folder, if you gave a folder of clips). Running the command again reuses the slow steps; add `--redo` to do them again, or `--redo-arena` to find only the arena and goals again (quick: the players and ball already found are kept). A new film with the same name as an old one is noticed and done from the start. Among the working files:

| File | Contents |
|------|----------|
| `court.jpg` | The picture the arena was found in, with the walls, a 5 m grid and the goals drawn on. Look here first if the results seem wrong. |
| `goals.csv` | The goals you marked |
| `review.csv` | Your answer for each clip |
| `candidates.csv` | The moments offered for review, with their scores |
| `previews/` | The small clips shown in the browser |
| `seconds.csv` | Second by second: players, their speed, the ball's position |
| `detections.csv.gz` | Every player and ball-like object found, by where it is in the picture |

## How it works

**The arena.** The tool knows the arena: a walled rectangle 40.6 m by 23.1 m. The camera is put somewhere different for every game, so for each film it searches for the camera position, direction and lens that put the arena's walls on the edge of the green floor. The walls alone cannot tell a long lens far away from a wide one close up, so the players' heights are used to settle the scale. It is still the least exact part: positions near the camera can be a few metres out.

**The goals.** The goals are white frames that stay put while players move, so they stand out in the median of frames taken over three minutes. The tool looks for one in each half of the arena that stands up from the floor, which painted lines, cones and bags don't. A far goal is small and often hidden by players; when one cannot be made out, it is taken to be at its usual spot (`arena.goals_m` in the settings), and the tool says so.

**Players and ball.** YOLO finds players and ball-like objects four times a second. Cones, bottles and spare balls are often taken for the ball, so anything that stays in one place for a long time is ignored.

**Possible goals.** No single sign of a goal is dependable from this camera: the ball is often hidden in a crowd at the goal mouth, and play barely pauses afterwards. So every second of the game is scored on several weak signs together:

1. The ball was seen at a goal, then lost from view.
2. There was a shout. Loudness is measured only in the range of a shouting voice, so a shout stands out from kicks and the ball hitting the boards.
3. The players slowed down afterwards.

Players cannot be counted on to take the ball back to the middle after a goal, so the line-up for a restart is not looked for. For a game where they did restart from the middle every time, set `goals.restart_from_centre` to `true` and it is used as well.

The best-scoring moments, at least 20 seconds apart, are the ones you review.

## When it can't find the arena

If the walls cannot be matched, or a goal is out of the picture, the command stops and says so rather than guessing. Look at `court.jpg`: the red outline should sit on the foot of the walls and the pink dots on the goals. If the goals are usually set up somewhere else, change `arena.goals_m`.

## Settings

Settings live in `soccer_video/default_config.yaml`. To change one for yourself, copy it into a `config.yaml` in the folder you run from. The ones most likely to matter:

| Setting | Change it when |
|---------|----------------|
| `goals.restart_from_centre` | Set to `true` for a game where play restarted from the middle after every goal. |
| `goals.candidates` | Raise it if goals are missing from the review; lower it for a shorter review. |
| `goals.pre_s`, `goals.post_s` | How much to keep before and after the moment you press `G` |
| `goals.before_s`, `goals.after_s` | How much of each possible goal the review shows |
| `arena.goals_m` | Where the goals usually stand, if that changes |
| `play.min_players` | Lower it for small games |
| `cut.reencode` | Set to `true` for cuts exact to the frame (slower). The default cuts on keyframes, within a second or two. |

## Checking it against a video you cut by hand

If you have made a highlights video from the same film yourself, the tool can check its list of possible goals against yours:

```
soccer-video ~/Desktop/soccer/raw.MP4 --score ~/Desktop/soccer/highlights.MP4
```

It finds each of your clips in the film by its sound, then lists which of them are among the moments it would offer for review and which are not. No review is opened and no highlights are written. After changing a setting, run it again: it takes a few seconds, and the count shows whether the change helped.

## Tests

```
pytest
```

## Licence note

Player detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is free under the AGPL-3.0 licence.
