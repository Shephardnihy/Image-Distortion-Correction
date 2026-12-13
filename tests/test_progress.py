from io import StringIO

import pytest
import torch

from image_distortion_correction import JointRegistration, OptimizerConfig, RegistrationConfig
from image_distortion_correction.progress import TerminalProgress


@pytest.mark.parametrize("mode,live", [("auto", True), ("auto", False), ("always", False), ("never", True)])
def test_terminal_progress(mode, live):
    stream = StringIO()
    stream.isatty = lambda: live
    frames = torch.rand(3, 1, 8, 8)
    config = RegistrationConfig(levels=((8, 8),), extra_stages=0, optimizer=OptimizerConfig(iterations=1))
    with TerminalProgress(config, frames, mode, stream) as monitor:
        JointRegistration(config).fit(
            frames, level_callback=monitor.level_done,
            stage_callback=lambda number, result: monitor.checkpoint(number),
        )
    text = stream.getvalue()
    assert monitor.steps == monitor.total
    if mode == "never":
        assert not text
        return
    assert "100%" in text and text.endswith("\n")
    assert ("\r" in text) == live
    assert ("8x8" in text) == (live or mode == "always")
    assert "Checkpoint saved" in text


def test_terminal_interrupted():
    stream = StringIO()
    with pytest.raises(KeyboardInterrupt):
        with TerminalProgress(RegistrationConfig(), torch.rand(3, 1, 8, 8), stream=stream):
            raise KeyboardInterrupt
    assert "interrupted" in stream.getvalue()
    assert "100%" not in stream.getvalue()


@pytest.mark.parametrize("accumulate", [True, False])
def test_mean_initial_reference(accumulate):
    frames = torch.rand(5, 1, 12, 10)
    config = RegistrationConfig(
        initial_reference="mean", normalize=False, accumulate=accumulate,
        discretization="quocmesh", extra_stages=1, optimizer=OptimizerConfig(iterations=1),
    )
    with TerminalProgress(config, frames, "never") as monitor:
        result = JointRegistration(config).fit(
            frames, level_callback=monitor.level_done,
            stage_callback=lambda number, result: monitor.checkpoint(number),
        )
    assert monitor.steps == monitor.total
    torch.testing.assert_close(result.stages[0].target, frames.mean(0, keepdim=True))
    torch.testing.assert_close(result.stages[1].target, result.stages[0].median)
    first = [d for d in result.diagnostics if d.stage == 1]
    assert next(d for d in first if d.operation == "shared").frame_indices == tuple(range(5))
    assert {i for d in first if d.operation in ("initial", "direct", "refinement")
            for i in d.frame_indices} == set(range(5))
