"""Image restriction and registration preprocessing."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .deformation import resize_field


def gaussian_smooth(images: Tensor, sigma: float) -> Tensor:
    if sigma <= 0:
        return images
    radius = max(1, int(3 * sigma + 0.5))
    samples = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-0.5 * (samples / sigma).square())
    kernel = kernel / kernel.sum()
    original = images.shape
    images = images.reshape(-1, 1, *original[-2:])
    images = F.conv2d(F.pad(images, (radius, radius, 0, 0), mode="replicate"), kernel[None, None, None, :])
    images = F.conv2d(F.pad(images, (0, 0, radius, radius), mode="replicate"), kernel[None, None, :, None])
    return images.reshape(original)


def preprocess(
    images: Tensor,
    *,
    saturation: float | None = 0.15,
    normalize: bool = True,
    normalize_min_to_zero: bool = True,
    smooth_sigma: float = 0,
) -> Tensor:
    """Clip by the reference C++ order statistics, normalize per frame, and smooth."""
    if normalize:
        values = images.flatten(2)
        if saturation is None:
            lo = values.amin(dim=-1, keepdim=True)
            hi = values.amax(dim=-1, keepdim=True)
            if not normalize_min_to_zero:
                lo = lo.clamp_max(0)
        else:
            tail = saturation / 200
            span = values.shape[-1] - 1
            lo = values.kthvalue(int(tail * span) + 1, dim=-1, keepdim=True).values
            hi = values.kthvalue(int((1 - tail) * span) + 1, dim=-1, keepdim=True).values
            values = torch.maximum(torch.minimum(values, hi), lo)
        width = hi - lo
        images = ((values - lo) / torch.where(width > 0, width, 1)).reshape_as(images)
    return gaussian_smooth(images, smooth_sigma)


def default_levels(size: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    """Use up to three distinct, approximately dyadic, coarse-to-fine sizes."""
    h, w = size
    levels = ((max(2, h // ratio), max(2, w // ratio)) for ratio in (4, 2, 1))
    return tuple(dict.fromkeys(levels))


def image_pyramid(
    images: Tensor, levels: tuple[tuple[int, int], ...], *, cell_centered: bool = False
) -> dict[tuple[int, int], Tensor]:
    """Build a pyramid with anti-aliasing, or C++ block averaging on dyadic grids."""
    result = {images.shape[-2:]: images}
    for size in reversed(levels):
        h, w = images.shape[-2:]
        if size != (h, w):
            nh, nw = size
            if cell_centered and h % nh == 0 and w % nw == 0:
                ratio = h // nh, w // nw
                images = F.avg_pool2d(images, kernel_size=ratio, stride=ratio)
            else:
                images = F.interpolate(
                    images, size=size, mode="bilinear", align_corners=True, antialias=True,
                )
        result[size] = images
    return result


def restrict_field(field: Tensor, size: tuple[int, int]) -> Tensor:
    """Box-restrict a C++ field initialization while preserving its physical displacement."""
    h, w = field.shape[-2:]
    nh, nw = size
    if (h, w) == size:
        return field
    if h % nh or w % nw:
        return resize_field(field, size)
    blocks = h // nh, w // nw
    scales = field.new_tensor([(nw - 1) / (w - 1), (nh - 1) / (h - 1)])
    return F.avg_pool2d(field, kernel_size=blocks, stride=blocks) * scales[None, :, None, None]
