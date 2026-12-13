import numpy as np
import pytest

from soccer_video import analyze, config, court, cut

from . import simulate


@pytest.fixture
def cfg():
    c = config.defaults()
    c["court"]["corners"] = [[0, 0], [0, 1], [1, 1], [1, 0]]
    return c


def summary(tmp_path, cfg, **kw):
    path = tmp_path / "detections.csv.gz"
    simulate.write(path, **kw)
    return analyze.summarize(*analyze.load_detections(path), cfg)


def test_runs():
    assert analyze.runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert analyze.runs(np.zeros(3, bool)) == []


def test_parse_time():
    assert analyze.parse_time("90.5") == 90.5
    assert analyze.parse_time("12:34") == 754
    assert analyze.parse_time("1:02:03") == 3723


def test_homography_maps_corners():
    corners = [[0.2, 0.3], [0.1, 0.8], [0.9, 0.85], [0.8, 0.25]]
    h = court.homography(corners)
    got = court.to_court(h, np.array(corners))
    assert np.allclose(got, [[0, 0], [0, 1], [1, 1], [1, 0]], atol=1e-6)


def test_play_excludes_breaks_and_empty_court(tmp_path, cfg):
    sec = summary(tmp_path, cfg)
    mask = analyze.play_mask(sec, cfg)
    assert mask[70:195].all() and mask[230:315].all() and mask[530:635].all()
    assert not mask[10:50].any()      # before anyone arrives
    assert not mask[435:505].any()    # water break
    assert not mask[735:].any()       # after the game
    assert mask[200:215].all()        # the short pause after a goal stays in the game


@pytest.mark.parametrize("seed", range(1, 11))
def test_goals_found_and_save_rejected(tmp_path, cfg, seed):
    sec = summary(tmp_path, cfg, seed=seed)
    candidates = analyze.goal_candidates(sec, cfg)
    goals = [c for c in candidates if c.score >= cfg["goals"]["threshold"]]
    assert len(goals) == 2
    for found, true in zip(goals, simulate.GOALS):
        assert abs(found.time - true) <= 5
    assert [g.end for g in goals] == [0, 1]
    save = [c for c in candidates if abs(c.time - 320) <= 6]
    assert save and save[0].score < cfg["goals"]["threshold"]


def test_static_objects_are_not_taken_for_the_ball(tmp_path, cfg):
    # A cone beside goal 0 and one on the centre spot, both detected more
    # confidently than the ball: if taken for it, every pause would look like a goal.
    sec = summary(tmp_path, cfg, cones=[(0.03, 0.55), (0.5, 0.5)])
    candidates = analyze.goal_candidates(sec, cfg)
    goals = [c for c in candidates if c.score >= cfg["goals"]["threshold"]]
    assert [round(g.time / 10) for g in goals] == [round(t / 10) for t in simulate.GOALS]
    assert not np.isfinite(sec.ball[10:50, 0]).any()   # empty court: only the cones are there


def test_runs_without_any_ball_detections(tmp_path, cfg):
    sec = summary(tmp_path, cfg, with_ball=False)
    candidates = analyze.goal_candidates(sec, cfg)
    assert all(c.ball_at_goal is None for c in candidates)
    # With players only, both goal pauses must at least be candidates.
    for true in simulate.GOALS:
        assert any(abs(c.time - true) <= 6 for c in candidates)


def test_outputs_round_trip(tmp_path, cfg):
    sec = summary(tmp_path, cfg)
    stats = analyze.write_outputs(tmp_path, sec, cfg)
    assert stats["goals"] == 2
    assert len(analyze.read_goal_times(tmp_path / "goals.csv")) == 2
    assert not (tmp_path / "segments.csv").exists()


def test_goal_ranges_merge_and_clip():
    assert cut.goal_ranges([10, 100, 110], 30, 5, 112) == [(0, 15), (70, 112)]
