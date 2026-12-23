import numpy as np
from image_distortion_correction.simulation.config import read_config, cases
from image_distortion_correction.simulation.motion import ar_series, trajectory, accepted


def test_matrix():
    c = read_config("configs/simulation.json")
    pilot, full = (set(cases(c, s)) for s in ("pilot", "expand"))
    assert pilot < full and len(pilot) == 720 and len(full) == 3120
    assert sum(k[0] == "control" for k in full) == 120
    assert c["size"]*c["dwell_s"]+c["flyback_s"] == 0.001124


def test_replay_timing_and_drift():
    c = dict(read_config("configs/simulation.json"), size=32, frames=4)
    u, retry = accepted(c, "jitter", 0)
    np.testing.assert_array_equal(u, trajectory(c, "jitter", 0, retry))
    assert not np.array_equal(u, trajectory(c, "jitter", 1))
    assert not trajectory(c, "control", 0).any()
    c["regimes"]["drift"] = [.5, 0, 0, 0]
    d = trajectory(c, "drift", 0)*10000/32
    assert np.isclose(np.linalg.norm(d[1,:,0,0]-d[0,:,0,0]), 50*32*.000132)
    assert np.isclose(np.linalg.norm(d[0,:,1,0]-d[0,:,0,-1]), 50*.000101)


def test_stationary_jitter():
    x = ar_series(np.random.default_rng(12), 100000, 1, 1, 25)
    assert abs(x.std()-25) < .25
    assert abs(np.corrcoef(x[:-1], x[1:])[0,1]-np.exp(-1)) < .01
