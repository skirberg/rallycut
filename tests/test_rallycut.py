"""Finding the rally, checked on a court made here: clicks for the ball, a stick player for the swing.  python -m pytest"""
import subprocess, sys
from pathlib import Path

import numpy as np, pytest, scipy.io.wavfile as wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rallycut as r  # noqa: E402

HITS = [3.0, 5.0, 7.0, 9.0, 20.0]  # four shots in a rally, then one stray ball


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    d = tmp_path_factory.mktemp("court")
    sr, rng = 24000, np.random.default_rng(3)
    a = rng.normal(0, 0.002, sr * 25)
    for t in HITS:
        i, n = int(t * sr), int(0.02 * sr)
        a[i : i + n] += 0.6 * np.sin(2 * np.pi * 3000 * np.arange(n) / sr) * np.exp(-np.arange(n) / (0.004 * sr))
    wavfile.write(d / "a.wav", sr, (a * 32767).astype(np.int16))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=green:s=640x360:r=30:d=25", "-i", str(d / "a.wav"),
                    "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(d / "v.mp4")], check=True)
    return d / "v.mp4"


def pose(fps=15, seconds=25, swings=HITS[:4]):
    """One player on the baseline whose right wrist whips across at each swing, and a smaller one across the net."""
    frames = []
    for i in range(fps * seconds):
        t = i / fps
        reach = sum(0.25 * np.exp(-(((t - s) / 0.08) ** 2)) for s in swings)
        kp = np.tile([0.5, 0.7, 0.9], (17, 1))
        kp[10, 0] += reach
        frames.append({"dets": [{"box": [0.45, 0.5, 0.55, 0.9], "conf": 0.9, "kp": kp.tolist()},
                                {"box": [0.48, 0.2, 0.52, 0.3], "conf": 0.9, "kp": kp.tolist()}]})
    return {"fps": fps, "frames": frames}


def test_every_ball_is_heard_and_nothing_else(video, tmp_path):
    t, _ = r.strikes(video, tmp_path)
    assert len(t) == len(HITS)
    assert np.abs(t - HITS).max() < 0.1


def test_the_near_player_is_followed():
    box, _ = r.track_player(pose())
    assert np.allclose(box, [0.45, 0.5, 0.55, 0.9])


def test_one_rally_comes_out_and_the_stray_ball_does_not(video, tmp_path):
    p = pose()
    box, kp = r.track_player(p)
    t_sw, s_sw, _, move = r.swings(p, box, kp)
    t, c = r.strikes(video, tmp_path)
    found = r.rallies(t, c, t_sw, s_sw, move, p["fps"])
    assert len(found) == 1
    assert found[0]["his_shots"] == 4
    assert found[0]["start"] < HITS[0] and HITS[3] < found[0]["end"] < HITS[4]


def test_a_swing_with_no_sound_is_not_a_rally():
    assert r.rallies(np.array([]), np.array([]), np.array([3.0, 5.0]), np.array([4.0, 4.0]), np.zeros(200), 15) == []


def test_probe_reads_the_size_and_length(video):
    w, h, fps, d = r.probe(video)
    assert (w, h, fps) == (640, 360, 30)
    assert d == pytest.approx(25, abs=0.2)
