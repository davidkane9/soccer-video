import numpy as np
import pytest

from soccer_video import analyze, config, court, cut

from . import simulate


@pytest.fixture
def cfg():
    c = config.defaults()
    c["court"]["corners"] = [[0, 0], [0, 1], [1, 1], [1, 0]]
    c["goals"]["candidates"] = 6      # the made-up film is 13 minutes long
    return c


def summary(tmp_path, cfg, **kw):
    path = tmp_path / "detections.csv.gz"
    simulate.write(path, **kw)
    return analyze.summarize(*analyze.load_detections(path, cfg["court"]), cfg)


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


def near(candidates, t, within=8):
    return [c for c in candidates if abs(c.time - t) <= within]


@pytest.mark.parametrize("seed", range(1, 11))
def test_goals_are_among_the_candidates(tmp_path, cfg, seed):
    sec = summary(tmp_path, cfg, seed=seed)
    candidates = analyze.goal_candidates(sec, cfg)
    assert len(candidates) <= cfg["goals"]["candidates"]
    assert [c.time for c in candidates] == sorted(c.time for c in candidates)
    gaps = np.diff([c.time for c in candidates])
    assert (gaps >= cfg["goals"]["apart_s"]).all()
    assert all(near(candidates, t) for t in simulate.GOALS)


def test_candidates_come_only_from_play(tmp_path, cfg):
    sec = summary(tmp_path, cfg)
    for c in analyze.goal_candidates(sec, cfg):
        assert 60 <= c.time < 420 or 520 <= c.time < 720


def test_static_objects_are_not_taken_for_the_ball(tmp_path, cfg):
    # A cone beside goal 0 and one on the centre spot, both detected more
    # confidently than the ball: if taken for it, the ball would seem never to move.
    sec = summary(tmp_path, cfg, cones=[(0.03, 0.55), (0.5, 0.5)])
    assert not np.isfinite(sec.ball[10:50, 0]).any()   # empty court: only the cones are there
    candidates = analyze.goal_candidates(sec, cfg)
    assert all(near(candidates, t) for t in simulate.GOALS)


def test_runs_without_any_ball_detections(tmp_path, cfg):
    sec = summary(tmp_path, cfg, with_ball=False)
    candidates = analyze.goal_candidates(sec, cfg)
    assert all(near(candidates, t) for t in simulate.GOALS)


def test_loudness_is_lined_up_with_the_film(tmp_path, cfg):
    path = tmp_path / "detections.csv.gz"
    simulate.write(path)
    loud = np.zeros(900)
    loud[200] = 5.0
    sec = analyze.summarize(*analyze.load_detections(path, cfg["court"]), cfg, loud)
    assert len(sec.loud) == len(sec) and sec.loud.argmax() == 200 - int(sec.t0)


def test_outputs_are_written(tmp_path, cfg):
    sec = summary(tmp_path, cfg)
    candidates = analyze.write_outputs(tmp_path, sec, cfg)
    lines = (tmp_path / "candidates.csv").read_text().splitlines()
    assert len(lines) == len(candidates) + 1 and (tmp_path / "seconds.csv").exists()


def test_goal_ranges_merge_and_clip():
    assert cut.goal_ranges([10, 100, 110], 30, 5, 112) == [(0, 15), (70, 112)]


def test_restart_signs_are_ignored_when_play_did_not_restart_from_the_centre(cfg):
    by_name = dict(zip(analyze.WEIGHTS, analyze.weights(cfg)))
    assert all(by_name[name] == 0 for name in analyze.RESTART_SIGNS)
    assert by_name["ball_at_goal"] == 1 and by_name["loud_now"] == 1
    cfg["goals"]["restart_from_centre"] = True
    assert (analyze.weights(cfg) == 1).all()
