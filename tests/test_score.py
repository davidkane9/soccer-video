import numpy as np

from soccer_video import score


def test_clips_are_found_by_their_sound():
    rng = np.random.default_rng(0)
    film = rng.normal(0, 1000, 120 * score.RATE).astype(np.float32)
    cuts = [(20.0, 28.0), (71.5, 80.5)]
    reel = np.concatenate([film[int(a * score.RATE):int(b * score.RATE)] for a, b in cuts])
    clips = score.clips_from_offsets(score.match_offsets(film, reel))
    assert len(clips) == 2
    for clip, (a, b) in zip(clips, cuts):
        assert abs(clip.start - a) <= 1 and abs(clip.end - b) <= 1


def test_compare_counts_clips_covered_by_candidates():
    clips = [score.Clip(0, 100, 115), score.Clip(15, 300, 320), score.Clip(35, 500, 510)]
    times = [110.0, 330.0, 700.0, 800.0]       # goals are taken to be at 112, 317 and 507
    result = score.compare(clips, times, before=14, after=8)
    assert result["rows"] == [1, 2, None]
    assert result["covered"] == 2 and result["other"] == 2
