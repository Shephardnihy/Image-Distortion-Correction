"""Progress accounting shared by the notebook and terminal displays."""

import shutil
import sys
from math import ceil
from time import perf_counter

from .pyramid import default_levels
from .registration import LevelDiagnostics, RegistrationConfig


def total_steps(cfg: RegistrationConfig, frames) -> int:
    """Count level solves, shared corrections, stage targets and the final mean."""
    stages = cfg.extra_stages + 1
    count = len(frames)
    levels = len(cfg.levels or default_levels(frames.shape[-2:]))
    fine = len(cfg.refine_levels) if cfg.refine_levels else min(2, levels)
    batches = ceil((count - 1) / cfg.batch_size)
    fixed_first = int(cfg.initial_reference == "first")
    if cfg.accumulate:
        solves = batches * levels * (1 if cfg.reuse_adjacent else stages)
        solves += (stages - fixed_first) * levels
        solves += (stages * (count - 1) - fixed_first * int(count > 1)) * fine
    else:
        solves = (fixed_first * batches + (stages - fixed_first) * ceil(count / cfg.batch_size)) * levels
    return solves + stages * (1 + int(cfg.reduce_deformations and count > 1)) + 1


class TerminalProgress:
    """Render a single updating terminal line or plain progress records."""

    def __init__(self, config, frames, mode="auto", stream=None):
        self.stream = sys.stderr if stream is None else stream
        self.live = self.stream.isatty()
        self.enabled = mode != "never"
        self.verbose = self.live or mode == "always"
        self.total = total_steps(config, frames)
        self.stages = config.extra_stages + 1
        self.steps = self.width = 0
        self.stage = 1

    def _show(self, detail, *, final=False):
        if not self.enabled:
            return
        seconds = int(perf_counter() - self.started)
        pct = self.steps * 100 // self.total
        text = (f"{pct:3}% {self.steps}/{self.total} | Stage {self.stage}/{self.stages}"
                f" | {seconds // 60:02}:{seconds % 60:02} | {detail}")
        if self.live:
            limit = max(1, shutil.get_terminal_size().columns - 1)
            size = min(24, limit - len(text) - 3)
            if size >= 5:
                filled = size * self.steps // self.total
                text = f"[{'#' * filled}{'-' * (size - filled)}] {text}"
            self.width = min(limit, max(self.width, len(text)))
            text = "\r" + text[:limit].ljust(self.width)
        print(text, file=self.stream, end="\n" if final or not self.live else "", flush=True)

    def __enter__(self):
        self.started = perf_counter()
        self._show("Preparing registration")
        return self

    def level_done(self, level: LevelDiagnostics):
        self.steps += 1
        self.stage = level.stage
        if self.enabled and self.verbose:
            first, last = level.frame_indices[0] + 1, level.frame_indices[-1] + 1
            frames = str(first) if first == last else f"{first}-{last}"
            h, w = level.size
            self._show(f"{level.operation} {frames} | {h}x{w} | {len(level.history.step)} it")

    def checkpoint(self, stage):
        self.stage = stage
        self.steps += 1
        self._show("Checkpoint saved")

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.steps += 1
            self._show("Registration complete", final=True)
        else:
            self._show("Registration interrupted", final=True)
