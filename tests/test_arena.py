import json

import cv2
import numpy as np
import pytest

from soccer_video import arena, cli, config

LENGTH, WIDTH = 40.6, 23.1
# Where the goals were in the reference picture, in metres (along, across).
REFERENCE_GOALS = [(3.15, 11.3), (37.0, 12.1)]


@pytest.fixture(scope="module")
def reference():
    image = arena.reference_image()
    return image, arena.default_view(config.defaults(), image.shape[0])


def test_floor_round_trip(reference):
    _, view = reference
    floor = np.array([[3.0, 10.0], [20.0, 5.0], [37.0, 12.0]])
    pixels = view.project(np.c_[floor, np.zeros(3)])
    assert np.allclose(view.to_floor(pixels), floor, atol=1e-6)


def test_goals_found_in_the_reference_picture(reference):
    image, view = reference
    goals = arena.find_goals(image, view, LENGTH, WIDTH)
    for found, expected in zip(goals, REFERENCE_GOALS):
        assert np.linalg.norm(found - np.array(expected)) < 0.5


@pytest.mark.parametrize("yaw_pitch_roll", [(8, 0, 0), (-5, -3, 2), (12, -6, -3), (-8, 4, -2)])
def test_turned_camera_is_recovered(reference, yaw_pitch_roll):
    image, view = reference
    yaw, pitch, roll = np.radians(yaw_pitch_roll)
    turn = cv2.Rodrigues(np.array([pitch, yaw, roll]))[0]
    h, w = image.shape[:2]
    turned = cv2.warpPerspective(image, view.K @ turn @ np.linalg.inv(view.K), (w, h))
    found = arena.turn_from_reference(turned, image, view.f)
    error_deg = np.degrees(np.linalg.norm(cv2.Rodrigues(found @ turn.T)[0]))
    assert error_deg < 0.2
    new_view = arena.View(view.f, cv2.Rodrigues(found @ view.R)[0].ravel(), found @ view.t, h)
    goals = arena.find_goals(turned, new_view, LENGTH, WIDTH)
    for g, expected in zip(goals, REFERENCE_GOALS):
        assert np.linalg.norm(g - np.array(expected)) < 0.5


def test_a_goal_out_of_the_picture_is_reported_not_guessed(reference):
    image, view = reference
    turn = cv2.Rodrigues(np.radians([4, -5, 2]))[0]       # tilts the far goal out of view
    h, w = image.shape[:2]
    turned = cv2.warpPerspective(image, view.K @ turn @ np.linalg.inv(view.K), (w, h))
    turned_view = arena.View(view.f, cv2.Rodrigues(turn @ view.R)[0].ravel(), turn @ view.t, h)
    assert turned_view.project(np.array([[*REFERENCE_GOALS[0], 0.0]]))[0][1] < 0
    with pytest.raises(SystemExit):
        arena.find_goals(turned, turned_view, LENGTH, WIDTH)


def test_walls_fit_the_reference_picture(reference):
    image, view = reference
    edge = arena.floor_edge(arena.floor_mask(image))
    fitted, share, n_walls = arena.fit_view(edge, image.shape[:2], view, LENGTH, WIDTH, search=False)
    assert n_walls == 4 and share > 0.6
    corners = np.array([[0, 0, 0], [LENGTH, 0, 0], [LENGTH, WIDTH, 0]], float)
    assert np.abs(fitted.project(corners[:2]) - view.project(corners[:2])).max() < 5


def test_highlights_never_overwrite_someone_elses_file(tmp_path):
    film = tmp_path / "game.MP4"
    film.write_bytes(b"")
    work = tmp_path / ".soccer-video" / "game"
    work.mkdir(parents=True)
    (tmp_path / "highlights.MP4").write_bytes(b"made by hand")
    first = cli.output_path(film, work)
    assert first.name == "highlights-2.mp4"
    first.write_bytes(b"ours")
    (work / "output.json").write_text(json.dumps({"path": str(first)}))
    assert cli.output_path(film, work) == first          # its own earlier output is replaced
    assert (tmp_path / "highlights.MP4").read_bytes() == b"made by hand"
