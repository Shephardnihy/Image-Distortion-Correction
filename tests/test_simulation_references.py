from types import SimpleNamespace

import numpy as np
import pytest
from image_distortion_correction.simulation.references import scan_grid, interpolate


def test_grid_rounds_up():
    p = SimpleNamespace(aperture=SimpleNamespace(nyquist_sampling=.251))
    g, dx = scan_grid(p, 160)
    assert dx <= .251 < 160/(g-1)
    assert scan_grid(p, 160, fine=True)[0] == 2*g


def test_microscope_grid():
    abtem = pytest.importorskip("abtem")
    p = abtem.Probe(energy=200e3, semiangle_cutoff=25)
    g, dx = scan_grid(p, 160)
    assert g == 638
    assert dx == pytest.approx(.25078, abs=.00001)
    raw = np.full((g,g), .01, dtype="f")
    for n in [1024,2048]:
        result = interpolate(raw, n)
        assert result.shape == (n,n)
        np.testing.assert_allclose(result, .01)


def test_saved_scan_reusable_at_both_resolutions(tmp_path, monkeypatch):
    abtem = pytest.importorskip("abtem")
    from image_distortion_correction.simulation.config import read_config
    from image_distortion_correction.simulation.references import save_measurement, simulate
    c = read_config("configs/simulation.json")
    target = tmp_path/"STO"
    raw = np.arange(64, dtype="f").reshape(8, 8)/100 + .02
    meta = dict(material="STO", width_A=160, grid=8, scan_step_A=20, configs=16,
                patch=False, fine=False, source_seed=c["seed"], stem=c["stem"])
    archive = save_measurement(target, raw, meta)
    before = archive.read_bytes()
    saved = abtem.from_zarr(str(archive)).compute()
    np.testing.assert_array_equal(saved.array, raw.T)
    monkeypatch.setattr(abtem.Probe, "scan", lambda *a, **kw: pytest.fail("Repeated scan"))
    for n in (1024, 2048):
        image = simulate(dict(c, reference_size=n), "STO", target)
        np.testing.assert_array_equal(image, interpolate(raw, n))
    assert archive.read_bytes() == before
    with pytest.raises(ValueError, match="Incompatible"):
        simulate(dict(c, phonons=32), "STO", target)
