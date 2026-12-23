import hashlib
import numpy as np
import pytest
from image_distortion_correction.simulation import runner
from image_distortion_correction.simulation.config import read_config, save


def test_checkpoint_resume(tmp_path, monkeypatch):
    c = dict(read_config("configs/simulation.json"), frames=2, size=16, reference_size=40)
    for m in c["angles"]:
        ref = np.full((40,40), .5, dtype="f")
        save(tmp_path/"references"/(m+".npy"), ref)
        save(tmp_path/"references"/(m+".json"), dict(material=m, width_A=160,
             configs=16, source_seed=c["seed"], sha256=hashlib.sha256(ref).hexdigest(), stem=c["stem"]))
    calls = []

    def fake(a, model, device, options, init):
        calls.append(model)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return np.zeros((2,2,16,16), dtype="f"), .01, 0

    monkeypatch.setattr(runner, "fit_one", fake)
    with pytest.raises(KeyboardInterrupt):
        runner.run(c, tmp_path, "pilot", limit=1)
    runner.run(c, tmp_path, "pilot", limit=1)
    assert len(calls) == 8
    assert runner.report(tmp_path) == (7,0)
    with pytest.raises(ValueError, match="Incompatible"):
        runner.run(dict(c, seed_offset=1), tmp_path, "pilot", limit=1)
