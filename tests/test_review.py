import json
import urllib.error
import urllib.request

import pytest

from soccer_video import review
from soccer_video.analyze import Candidate


def test_answers_are_kept_and_give_goal_times(tmp_path):
    path = tmp_path / "review.csv"
    answers = {100.0: {"goal": True, "at": 97.5}, 200.0: {"goal": False, "at": None}, 300.0: {"goal": True, "at": None}}
    review.save_answers(path, answers)
    assert review.load_answers(path) == answers
    assert review.goal_times(answers) == [97.5, 300.0]
    candidates = [Candidate(100.0, 1.0), Candidate(200.0, 0.5), Candidate(400.0, 0.2)]
    assert [c.time for c in review.unanswered(candidates, answers)] == [400.0]


@pytest.fixture
def running(tmp_path):
    previews = tmp_path / "previews"
    previews.mkdir()
    review.preview_path(previews, 100.0).write_bytes(bytes(range(200)))
    (tmp_path / "secret.txt").write_text("not a clip")
    session = review.Session([Candidate(100.0, 1.0), Candidate(200.0, 0.5)], tmp_path / "review.csv", previews, 14)
    server, address = review.serve(session)
    yield session, address
    server.shutdown()


def post(address, path, data=None):
    request = urllib.request.Request(address + path, data=json.dumps(data or {}).encode(), method="POST")
    return urllib.request.urlopen(request).status


def test_the_page_records_answers_as_they_are_given(running, tmp_path):
    session, address = running
    assert b"Review goals" in urllib.request.urlopen(address).read()
    items = json.load(urllib.request.urlopen(address + "items"))
    assert [(i["time"], i["start"], i["goal"]) for i in items] == [(100.0, 86.0, None), (200.0, 186.0, None)]

    post(address, "answer", {"time": 100.0, "goal": True, "at": 96.2})
    post(address, "answer", {"time": 200.0, "goal": False, "at": None})
    post(address, "add", {"when": "12:05"})
    assert review.goal_times(review.load_answers(tmp_path / "review.csv")) == [96.2, 725.0]
    assert len(json.load(urllib.request.urlopen(address + "items"))) == 3     # the typed-in goal is listed too

    with pytest.raises(urllib.error.HTTPError):
        post(address, "add", {"when": "half past nine"})
    assert not session.finished.is_set()
    post(address, "done")
    assert session.finished.is_set()


def test_clips_are_served_in_pieces_and_nothing_else_is(running):
    _, address = running
    clip = address + "clip/000100.mp4"
    assert urllib.request.urlopen(clip).read() == bytes(range(200))
    piece = urllib.request.urlopen(urllib.request.Request(clip, headers={"Range": "bytes=10-19"}))
    assert piece.status == 206 and piece.read() == bytes(range(10, 20))
    assert piece.headers["Content-Range"] == "bytes 10-19/200"
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(address + "clip/..%2Fsecret.txt")
    with pytest.raises(urllib.error.HTTPError):       # not made yet: the page tries again
        urllib.request.urlopen(address + "clip/000200.mp4?123")
    assert urllib.request.urlopen(clip + "?123").read() == bytes(range(200))
