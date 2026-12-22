import subprocess

import pytest

from soccer_video import cli, video


def make_clip(path, seconds, recorded, size="64x48"):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=10:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-pix_fmt", "yuv420p", "-shortest",
         *(["-metadata", f"creation_time={recorded}"] if recorded else []), str(path)],
        check=True,
    )


def test_clips_are_joined_in_the_order_they_were_filmed(tmp_path):
    # the names say one order, the recording times another: the times win
    make_clip(tmp_path / "a.mp4", 3, "2026-12-22T13:00:00Z")
    make_clip(tmp_path / "b.MP4", 2, "2026-12-22T12:00:00Z")
    make_clip(tmp_path / "highlights.mp4", 1, "2026-12-22T11:00:00Z")    # the tool's own output is not a clip
    (tmp_path / "notes.txt").write_text("not a video")
    clips = video.clips_in(tmp_path)
    assert [p.name for p in clips] == ["b.MP4", "a.mp4"]
    out = tmp_path / "joined.mp4"
    video.join(clips, out)
    assert video.probe(out)["duration"] == pytest.approx(5, abs=0.3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.mp4", "b.MP4", "highlights.mp4", "joined.mp4", "notes.txt"]


def test_clips_without_a_recording_time_go_by_name(tmp_path):
    make_clip(tmp_path / "2.mp4", 1, None)
    make_clip(tmp_path / "1.mp4", 1, "2026-12-22T13:00:00Z")
    assert [p.name for p in video.clips_in(tmp_path)] == ["1.mp4", "2.mp4"]


def test_a_folder_of_mixed_videos_is_refused(tmp_path):
    make_clip(tmp_path / "1.mp4", 1, None)
    make_clip(tmp_path / "2.mp4", 1, None, size="96x48")
    with pytest.raises(SystemExit):
        video.clips_in(tmp_path)
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        video.clips_in(tmp_path / "empty")


def test_changed_clips_are_noticed(tmp_path):
    make_clip(tmp_path / "1.mp4", 1, None)
    work = tmp_path / "work"
    work.mkdir()
    assert not cli.film_changed(cli.stamp(tmp_path, video.clips_in(tmp_path)), work)
    (work / "detections.csv.gz").write_text("from the first clips")
    make_clip(tmp_path / "2.mp4", 1, None)
    assert cli.film_changed(cli.stamp(tmp_path, video.clips_in(tmp_path)), work)
    assert not (work / "detections.csv.gz").exists()
