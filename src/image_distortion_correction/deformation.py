"""Dense pull maps in Float32 pixels, with x in the first channel."""

import torch
from torch import Tensor
from torch.nn.functional import grid_sample, interpolate, pad


def normalized_to_pixels(offsets: Tensor) -> Tensor:
    """Convert QuOcMesh offsets relative to the longest grid span."""
    return offsets * (max(offsets.shape[-2:]) - 1)


def _coordinates(field: Tensor, source_size: tuple[int, int], origin: tuple[int, int]):
    rows, cols = field.shape[-2:]
    y0, x0 = origin
    h, w = source_size
    x = torch.arange(x0, x0 + cols, device=field.device, dtype=field.dtype)
    y = torch.arange(y0, y0 + rows, device=field.device, dtype=field.dtype)[:, None]
    dx, dy = field.unbind(dim=1)
    valid = (dx >= -x) & (dx <= w - 1 - x) & (dy >= -y) & (dy <= h - 1 - y)
    return x, y, dx, dy, valid.unsqueeze(1)


def pull(
    images: Tensor,
    field: Tensor,
    *,
    mode: str = "bilinear",
    padding: str = "zeros",
    origin: tuple[int, int] = (0, 0),
) -> tuple[Tensor, Tensor]:
    """Sample images at output grid coordinates plus field, returning continuous validity.

    The optional origin locates a spatial tile in the same output lattice.
    Nearest uses the same positive half-pixel ties and constant extension as SciPy.
    """
    if images.ndim != 4 or field.ndim != 4 or field.shape[1] != 2:
        raise ValueError("Expected images [N,C,H,W] and field [N,2,h,w].")
    h, w = images.shape[-2:]
    if min(h, w) < 2:
        raise ValueError("Each source dimension must contain at least two pixels.")
    x, y, dx, dy, valid = _coordinates(field, (h, w), origin)
    batch = max(images.shape[0], field.shape[0])
    if images.shape[0] not in (1, batch) or field.shape[0] not in (1, batch):
        raise ValueError("Image and field batches must match or have size one.")
    images = images.expand(batch, -1, -1, -1)
    if mode == "nearest":
        # Add the integer pixel index after rounding the offset to avoid rounding
        # away an offset's fractional part at the far end of a large image.
        dx = dx.clamp(min=-x, max=w - 1 - x)
        dy = dy.clamp(min=-y, max=h - 1 - y)
        floor_dx, floor_dy = dx.floor(), dy.floor()
        ix = (x.long() + floor_dx.long() + (dx - floor_dx >= 0.5)).clamp(0, w - 1)
        iy = (y.long() + floor_dy.long() + (dy - floor_dy >= 0.5)).clamp(0, h - 1)
        indices = (iy * w + ix).flatten(1).unsqueeze(1)
        values = images.flatten(2).gather(2, indices.expand(batch, images.shape[1], -1))
        values = values.reshape(batch, images.shape[1], *field.shape[-2:])
        if padding == "zeros":
            values = torch.where(valid, values, 0)
        elif padding != "border":
            raise ValueError(f"Unsupported padding {padding!r}.")
    elif mode == "bilinear":
        grid = torch.stack((2 * (x + dx) / (w - 1) - 1, 2 * (y + dy) / (h - 1) - 1), -1)
        values = grid_sample(
            images, grid.expand(batch, -1, -1, -1), mode=mode,
            padding_mode=padding, align_corners=True,
        )
    else:
        raise ValueError(f"Unsupported interpolation {mode!r}.")
    return values, valid.expand(batch, -1, -1, -1)


def compose(outer: Tensor, inner: Tensor, *, harmonic: bool = False) -> Tensor:
    """Return the offset of outer ∘ inner with a defined boundary extension."""
    sampled, valid = pull(outer, inner, padding="border")
    result = inner + sampled
    if harmonic:
        return _harmonic_extension(result, valid)
    return result


@torch.no_grad()
def _harmonic_extension(field: Tensor, valid: Tensor) -> Tensor:
    """Extend a composed field by minimizing its Q1 Dirichlet energy."""
    if valid.all():
        return field
    h, w = field.shape[-2:]
    yc = field.new_full((h, 1), 2)
    xc = field.new_full((w,), 2)
    yc[[0, -1]], xc[[0, -1]] = 1, 1
    diagonal = 4 * yc * xc

    def stiffness(x: Tensor) -> Tensor:
        p = pad(x, (1, 1, 1, 1))
        horizontal = p[..., 1:-1, :-2] + p[..., 1:-1, 2:]
        vertical = p[..., :-2, 1:-1] + p[..., 2:, 1:-1]
        corners = p[..., :-2, :-2] + p[..., :-2, 2:] + p[..., 2:, :-2] + p[..., 2:, 2:]
        return diagonal * x - yc * horizontal - xc * vertical - 2 * corners

    unknown = ~valid
    result = field
    residual = torch.where(unknown, -stiffness(result), 0)
    direction = residual / diagonal
    axes = (-2, -1)
    product = (residual * direction).sum(dim=axes, keepdim=True)
    minimum = torch.maximum(product * 1e-12, product.new_tensor(1e-16))
    for _ in range(200):
        if (product <= minimum).all():
            break
        applied = torch.where(unknown, stiffness(direction), 0)
        step = product / (direction * applied).sum(dim=axes, keepdim=True).clamp_min(1e-20)
        result = result + step * direction
        residual = residual - step * applied
        z = residual / diagonal
        updated = (residual * z).sum(dim=axes, keepdim=True)
        direction = z + updated / product.clamp_min(1e-20) * direction
        product = updated
    return result


def resize_field(field: Tensor, size: tuple[int, int]) -> Tensor:
    """Resample a field and preserve normalized offsets along each axis."""
    h, w = field.shape[-2:]
    if (h, w) == size:
        return field
    if min(h, w, *size) < 2:
        raise ValueError("Each grid dimension must contain at least two pixels.")
    y, x = size
    factors = field.new_tensor([(x - 1) / (w - 1), (y - 1) / (h - 1)])
    return interpolate(field, size=size, mode="bilinear", align_corners=True) * factors[None, :, None, None]
