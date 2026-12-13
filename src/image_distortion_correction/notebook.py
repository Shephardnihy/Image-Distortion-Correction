"""Optional notebook display for the classical registration workflow."""

from time import perf_counter

from .progress import total_steps
from .registration import JointRegistration, LevelDiagnostics


def fit_with_progress(solver: JointRegistration, frames):
    """Run a stack and update one inline display after each completed solve."""
    from IPython.display import HTML, display

    started = perf_counter()
    cfg = solver.config
    stages = cfg.extra_stages + 1
    total = total_steps(cfg, frames)
    steps = 0
    completed = 0
    handle = display(HTML("Preparing registration…"), display_id=True)

    def show(stage, detail):
        seconds = perf_counter() - started
        panel = HTML(
            f'<div style="max-width:620px;padding:8px 0">'
            f'<b>Stage {stage} of {stages}</b> · {steps}/{total} steps · {seconds:.1f} s elapsed'
            f'<progress style="display:block;width:100%;accent-color:#0d9488;margin:6px 0" '
            f'value="{steps}" max="{total}"></progress>{detail}</div>'
        )
        if handle is not None:
            handle.update(panel)

    def level_done(level: LevelDiagnostics):
        nonlocal steps
        steps += 1
        first, last = level.frame_indices[0] + 1, level.frame_indices[-1] + 1
        label = f"Frame {first}" if first == last else f"Frames {first}–{last}"
        h, w = level.size
        show(level.stage, f"{label} · {level.operation} · {h} × {w} · "
             f"{len(level.history.step)} iterations completed")

    def stage_done(number, result):
        nonlocal completed, steps
        steps += 1
        completed = number
        if number < stages:
            show(number + 1, f"Stage {number} complete · updating reference…")
        else:
            show(number, "Reconstructing mean…")

    show(1, "Preparing image pyramid…")
    try:
        result = solver.fit(frames, level_callback=level_done, stage_callback=stage_done)
    except BaseException:
        show(min(completed + 1, stages), "Registration stopped before completion.")
        raise
    steps += 1
    show(stages, "Registration complete")
    return result
