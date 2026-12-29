"""The arena finder, tried on a picture from each of two films: the camera was
in a different place for each, pointing much higher in the second."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from soccer_video import arena, cli, config

HERE = Path(__file__).parent
LENGTH, WIDTH = 40.6, 23.1
# Where the goals were in the first film, in metres (along, across).
FIRST_GOALS = [(3.15, 11.3), (37.0, 12.1)]
# Where three things are in the second film's picture, placed by eye.
SECOND_FAR_CORNER = (829, 533)
SECOND_GOALS_PX = [(568, 582), (1840, 1022)]


@pytest.fixture(scope="module")
def first():
    image = cv2.imread(str(HERE / "first_film.jpg"))
    return image, arena.default_view(config.defaults()["venues"]["arena"], image.shape[0])


@pytest.fixture(scope="module")
def second():
    image = cv2.imread(str(HERE / "second_film.jpg"))
    people = np.loadtxt(HERE / "second_film_people.csv", delimiter=",")
    edge = arena.floor_edge(arena.floor_mask(image))
    usual = arena.default_view(config.defaults()["venues"]["arena"], image.shape[0])
    view, share, n_walls = arena.search_view(edge, image.shape[:2], usual, LENGTH, WIDTH, people)
    return image, people, view, share, n_walls


def test_floor_round_trip(first):
    _, view = first
    floor = np.array([[3.0, 10.0], [20.0, 5.0], [37.0, 12.0]])
    pixels = view.project(np.c_[floor, np.zeros(3)])
    assert np.allclose(view.to_floor(pixels), floor, atol=1e-6)


def test_goals_found_in_the_first_film(first):
    image, view = first
    goals = arena.find_goals(image, view, LENGTH, WIDTH)
    for found, expected in zip(goals, FIRST_GOALS):
        assert np.linalg.norm(found - np.array(expected)) < 0.5


def test_a_turned_camera_is_found_by_the_search(first):
    image, view = first
    turn = cv2.Rodrigues(np.radians([-6.0, 12.0, -3.0]))[0]
    h, w = image.shape[:2]
    turned = cv2.warpPerspective(image, view.K @ turn @ np.linalg.inv(view.K), (w, h))
    edge = arena.floor_edge(arena.floor_mask(turned))
    truth = arena.View(view.f, cv2.Rodrigues(turn @ view.R)[0].ravel(), turn @ view.t, h)
    # Players standing about the floor, as the turned camera would see them: the
    # walls in view do not give the scale along the arena, the players' heights do.
    spots = np.random.default_rng(0).uniform([2, 2], [LENGTH - 2, WIDTH - 2], (200, 2))
    feet = truth.project(np.c_[spots, np.zeros(len(spots))])
    heads = truth.project(np.c_[spots, np.full(len(spots), -arena.PERSON_M)])
    seen = (feet[:, 0] > 0) & (feet[:, 0] < w) & (feet[:, 1] > 0) & (feet[:, 1] < h) & (heads[:, 1] > 0)
    people = np.c_[feet[seen, 0], heads[seen, 1], feet[seen, 1]]
    found, share, n_walls = arena.search_view(edge, (h, w), view, LENGTH, WIDTH, people)
    assert n_walls >= 3 and share > 0.6
    # The goals are found where they stand in the picture, whatever lens the search
    # settled on. (The walls in view do not fix the scale along the arena well, so
    # where a spot given in metres lands is not compared.)
    goals, was_seen = arena.place_goals(turned, found, LENGTH, WIDTH, config.defaults()["venues"]["arena"]["goals_m"])
    assert was_seen == [True, True]
    placed = found.project(np.array([[*g, 0.0] for g in goals]))
    assert np.abs(placed - truth.project(np.array([[*g, 0.0] for g in FIRST_GOALS]))).max() < 60


def test_second_film_walls_and_scale(second):
    image, people, view, share, n_walls = second
    assert n_walls >= 3 and share > 0.7
    assert np.linalg.norm(view.project(np.array([[0.0, 0.0, 0.0]]))[0] - SECOND_FAR_CORNER) < 15
    assert 0.9 < arena.height_ratio(view, people) < 1.1


def test_second_film_goals_are_near_their_usual_spots(second):
    image, _, view, _, _ = second
    usual = config.defaults()["venues"]["arena"]["goals_m"]
    goals, _ = arena.place_goals(image, view, LENGTH, WIDTH, usual)
    for goal, by_eye in zip(goals, SECOND_GOALS_PX):
        assert np.linalg.norm(goal - view.to_floor(np.array([by_eye]))[0]) < 2.5


def test_a_goal_out_of_the_picture_is_reported_not_guessed(first):
    image, view = first
    turn = cv2.Rodrigues(np.radians([4, -5, 2]))[0]       # tilts the far goal out of view
    h, w = image.shape[:2]
    turned = cv2.warpPerspective(image, view.K @ turn @ np.linalg.inv(view.K), (w, h))
    turned_view = arena.View(view.f, cv2.Rodrigues(turn @ view.R)[0].ravel(), turn @ view.t, h)
    assert turned_view.project(np.array([[*FIRST_GOALS[0], 0.0]]))[0][1] < 0
    with pytest.raises(SystemExit):
        arena.place_goals(turned, turned_view, LENGTH, WIDTH, FIRST_GOALS)


def test_highlights_never_overwrite_someone_elses_file(tmp_path):
    film = tmp_path / "game.MP4"
    film.write_bytes(b"")
    work = tmp_path / ".soccer-video" / "game"
    work.mkdir(parents=True)
    (tmp_path / "highlights.MP4").write_bytes(b"made by hand")
    first = cli.output_path(film, work, tmp_path)
    assert first.name == "highlights-2.mp4"
    first.write_bytes(b"ours")
    (work / "output.json").write_text(json.dumps({"path": str(first)}))
    assert cli.output_path(film, work, tmp_path) == first          # its own earlier output is replaced
    assert (tmp_path / "highlights.MP4").read_bytes() == b"made by hand"


def test_a_new_film_of_the_same_name_is_noticed(tmp_path):
    film = tmp_path / "game.MP4"
    film.write_bytes(b"first")
    work = tmp_path / "work"
    work.mkdir()
    assert not cli.film_changed(cli.stamp(film, None), work)
    assert not cli.film_changed(cli.stamp(film, None), work)
    (work / "court.yaml").write_text("from the first film")
    film.write_bytes(b"a second, longer film")
    assert cli.film_changed(cli.stamp(film, None), work)
    assert not (work / "court.yaml").exists()


# ---------------------------------------------------------------- the Cooper gym

def test_each_film_is_matched_to_its_venue():
    venues = config.defaults()["venues"]
    for picture, venue in (("first_film.jpg", "arena"), ("second_film.jpg", "arena"), ("cooper_film.jpg", "cooper")):
        name, floor = arena.which_venue(cv2.imread(str(HERE / picture)), venues)
        assert name == venue
    with pytest.raises(SystemExit):
        arena.which_venue(np.full((1080, 1920, 3), 128, np.uint8), venues)     # a grey picture is no venue


def test_wooden_gym_floor_is_found_at_the_right_scale():
    venue = config.defaults()["venues"]["cooper"]
    length, width = venue["length_m"], venue["width_m"]
    image = cv2.imread(str(HERE / "cooper_film.jpg"))
    people = np.loadtxt(HERE / "cooper_film_people.csv", delimiter=",")
    _, floor = arena.which_venue(image, config.defaults()["venues"])
    view, share, sides = arena.search_view(arena.floor_edge(floor), image.shape[:2],
                                           arena.default_view(venue, image.shape[0]), length, width, people)
    assert sides == 3 and share > 0.85           # the end under the camera is out of the picture
    assert 0.9 < arena.height_ratio(view, people) < 1.1
    # the basketball lane nearest the camera is 12 feet wide; its corners were placed by eye
    lane = view.to_floor(np.array([[676, 702], [1170, 702]], float))
    assert np.linalg.norm(lane[1] - lane[0]) == pytest.approx(3.66, abs=0.3)
    # the goal under the camera is out of the picture, which is allowed here
    goals, seen = arena.place_goals(image, view, length, width, venue["goals_m"],
                                    look=venue["white_goals"], must_show=venue["goals_in_view"])
    assert seen == [False, False] and np.allclose(goals, venue["goals_m"])
