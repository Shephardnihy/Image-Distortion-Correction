"""Wrapper reconstruction and the iterative registration targets."""

import torch
from torch import Tensor

from .deformation import pull


@torch.no_grad()
def wrapper_reconstruction(
    images: Tensor,
    fields: Tensor,
    *,
    batch_size: int = 8,
    return_aligned: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Match the wrapper's nearest-neighbor sampling and padded-mean convention."""
    if images.ndim != 4 or fields.shape != (images.shape[0], 2, *images.shape[-2:]):
        raise ValueError("Images and fields must be corresponding four-dimensional stacks.")
    if images.shape[0] < 1 or batch_size < 1:
        raise ValueError("At least one frame and a positive batch size are required.")
    total = torch.zeros_like(images[:1])
    counts = torch.zeros_like(total[:, :1], dtype=torch.int32)
    collected = []
    for frames, offsets in zip(images.split(batch_size), fields.split(batch_size), strict=True):
        warped, valid = pull(frames, offsets, mode="nearest")
        for frame in warped:
            total += frame
        counts += valid.sum(dim=0, keepdim=True).to(counts.dtype)
        if return_aligned:
            collected.append(warped)
    return total / images.shape[0], counts, torch.cat(collected) if return_aligned else None


@torch.no_grad()
def registration_target(
    images: Tensor,
    fields: Tensor,
    shared: Tensor,
    *,
    batch_size: int,
    tile_rows: int,
    apply_shared_first: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Stream means/counts and tile the exact valid median across all frames."""
    h, w = images.shape[-2:]
    mean = torch.empty_like(images[:1])
    median = torch.empty_like(mean)
    counts = torch.empty_like(mean, dtype=torch.int32)
    fill_value = images[-1].mean()

    # C++ applies the shared warp to the source before sampling with the
    # frame-specific field. Cache that intermediate to preserve two interpolations.
    source = images
    if apply_shared_first:
        source = torch.empty_like(images)
        shared_valid = None
        for batch in range(0, images.shape[0], batch_size):
            view = slice(batch, batch + batch_size)
            source[view], valid = pull(images[view], shared, padding="border")
            if shared_valid is None:
                shared_valid = valid[:1].to(images.dtype)

    for row in range(0, h, tile_rows):
        tile = slice(row, min(row + tile_rows, h))
        origin = row, 0
        samples = []
        summed = torch.zeros_like(mean[..., tile, :])
        coverage = torch.zeros_like(summed, dtype=torch.int32)
        for frames, offsets in zip(source.split(batch_size), fields.split(batch_size), strict=True):
            offsets = offsets[..., tile, :]
            warped, valid = pull(frames, offsets, padding="border", origin=origin)
            if apply_shared_first:
                first_support, _ = pull(shared_valid, offsets, padding="border", origin=origin)
                valid = valid & (first_support >= 1 - 1e-6)
            for frame in torch.where(valid, warped, 0):
                summed += frame
            coverage += valid.sum(dim=0, keepdim=True).to(coverage.dtype)
            samples.append(torch.where(valid, warped, torch.inf))

        ordered = torch.cat(samples).sort(dim=0).values
        lower = ((coverage - 1).clamp_min(0) // 2).long()
        upper = (coverage // 2).long()
        middle = (ordered.gather(0, lower) + ordered.gather(0, upper)) / 2
        mean[..., tile, :] = torch.where(coverage > 0, summed / coverage.clamp_min(1), fill_value)
        median[..., tile, :] = torch.where(coverage > 0, middle, fill_value)
        counts[..., tile, :] = coverage

    return mean, median, counts
