"""
LTXV Grow Mask by Cells
=======================

Grows every mask in a batch outward by whole LTX latent cells (32 pixels per
cell): first a solid growth that copies values outward unchanged, then a
sloped growth whose values fade smoothly to nothing.

Inputs (both integers >= 0):
  solid_cells   grow by S = 32 x solid_cells pixels, copying values outward
                unchanged (a 1.0 region becomes a bigger 1.0 region)
  sloped_cells  then grow by a further X = 32 x sloped_cells pixels, fading:
                the pixels 1..X past the solid growth fall from just under 1.0
                to just over 0, and pixels farther than X are 0 (along a row
                or column, pixel X+1 is the first at 0)

Shape: growth follows true straight-line (Euclidean) distance, so a single
pixel grows into a disc, convex corners grow into circular arcs, and nothing
reaches farther than S + X in any direction.

Fade curve: corner-free at both ends (its slope rises smoothly from 0, holds
steady through the middle and eases back to 0), with a steepest slope only
1.25x that of a straight ramp. See fade_profile().

Guarantees:
  - No pixel's value ever decreases. Each output pixel is the largest of its
    own value and every value that grew onto it, so the fade never cuts into
    the mask and a lower-valued pixel next to a higher-valued one is grown
    over by it.
  - Gray masks work the same way: a value v spreads as v times the growth
    profile (solidly to S, then fading over X), so a 0.5 region grows a 0.5
    solid band and then a fade half as tall as a 1.0 region's.
  - With both counts 0, the input is returned as is, with no processing.

Method: for each mask value v present, the exact distance from every pixel to
the nearest pixel valued >= v is computed (a fast scan along rows, then a
windowed pass down columns, all whole-tensor GPU operations), turned into
v x profile(distance), and the largest result is kept. A 0/1 mask needs one
such pass. Masks with other values are checked for in one cheap pass; their
values are taken on a grid of 1/16 steps (exactly, when every value is already
on that grid; otherwise rounded down for the growth, so growth is never
overstated, with every original pixel still kept at its exact value).

Runs on ComfyUI's main torch device (normally the GPU) in 32-bit float, with
no 8-bit rounding; the result is returned on ComfyUI's intermediate device in
the input's dtype.
"""

import torch
from comfy import model_management
from comfy_api.latest import io

LTX_PIXELS_PER_LATENT = 32

# Upper bound for each widget: 128 cells is 4096 pixels.
MAX_CELLS = 128

# Gray masks are grown on a grid of 1/GRAY_LEVELS steps (see module docstring).
GRAY_LEVELS = 16

# Fraction of the fade, at each end, over which its slope eases to/from 0.
# The middle slope is 1 / (1 - FADE_EASE) times a straight ramp's: 1.25x here
# (smoothstep's is 1.5x).
FADE_EASE = 0.2

# Rough cap on the elements processed at once, to bound memory use (a few
# 32-bit copies of each chunk are held). Ordinary video batches fit in one.
MAX_CHUNK_ELEMENTS = 1 << 27


def fade_curve(t, ease=FADE_EASE):
    """Corner-free ease curve on t in [0, 1]: 0 -> 0, 1 -> 1.

    Its slope rises from 0 to c = 1 / (1 - ease) along a smoothstep over the
    first `ease` of the range, stays at c through the middle, and falls back
    to 0 symmetrically, so the curve meets flat regions at both ends without
    a corner. Works on floats or tensors (t outside [0, 1] is not expected).
    """
    a, c = ease, 1.0 / (1.0 - ease)
    if not torch.is_tensor(t):
        t = torch.tensor(float(t))
    lo = torch.clamp(t / a, 0.0, 1.0)            # position within the low ease
    hi = torch.clamp((1.0 - t) / a, 0.0, 1.0)    # position within the high ease
    low_part = c * a * (lo ** 3 - 0.5 * lo ** 4)       # integral of smoothstep slope
    high_part = 1.0 - c * a * (hi ** 3 - 0.5 * hi ** 4)
    mid_part = c * (0.5 * a + (t - a))
    return torch.where(t < a, low_part, torch.where(t > 1.0 - a, high_part, mid_part))


def growth_profile(dist, solid_pixels, sloped_pixels):
    """Value (for a 1.0 source) at straight-line distance `dist` from it:
    1 up to the solid distance, then the fade over the sloped distance, then 0.
    The fade's t runs from 1 at the solid edge to 0 at sloped_pixels + 1, so
    every pixel within reach gets a nonzero value; beyond reach is exactly 0.
    """
    reach = solid_pixels + sloped_pixels
    if sloped_pixels == 0:
        return (dist <= solid_pixels).to(torch.float32)
    t = (sloped_pixels + 1 - (dist - solid_pixels)) / (sloped_pixels + 1)
    faded = fade_curve(torch.clamp(t, 0.0, 1.0))
    return torch.where(dist <= solid_pixels, torch.ones_like(faded),
                       torch.where(dist <= reach, faded, torch.zeros_like(faded)))


def squared_distance(inside, reach):
    """Exact squared straight-line distance from every pixel of an (N, H, W)
    boolean tensor to its nearest True pixel, as int32. Distances greater than
    `reach` come out as (reach + 1)^2 or more; nothing beyond reach is needed.
    """
    n, h, w = inside.shape
    far = reach + 1
    device = inside.device

    # Pass 1, along rows: distance to the nearest True pixel in the same row,
    # from a running max (from the left) and a running min (from the right) of
    # the True pixels' column indices.
    col = torch.arange(w, device=device, dtype=torch.int32).expand(n, h, w)
    left = torch.where(inside, col, torch.full_like(col, -(w + far)))
    left = torch.cummax(left, dim=2).values
    right = torch.where(inside, col, torch.full_like(col, w + far))
    right = torch.flip(torch.cummin(torch.flip(right, dims=[2]), dim=2).values, dims=[2])
    row_dist = torch.minimum(col - left, right - col).clamp_max_(far)
    row_sq = row_dist * row_dist
    del col, left, right, row_dist

    # Pass 2, down columns: best of (row distance^2 + dy^2) over |dy| <= reach.
    radius = min(reach, h - 1)
    padded = torch.full((n, h + 2 * radius, w), far * far, dtype=torch.int32, device=device)
    padded[:, radius:radius + h] = row_sq
    best = row_sq
    step = torch.empty_like(best)
    for dy in range(1, radius + 1):
        torch.minimum(padded[:, radius - dy:radius - dy + h],
                      padded[:, radius + dy:radius + dy + h], out=step)
        step.add_(dy * dy)
        torch.minimum(best, step, out=best)
    return best


def grow_masks(masks, solid_pixels, sloped_pixels):
    """Grow an (N, H, W) float32 tensor; see the module docstring."""
    reach = solid_pixels + sloped_pixels
    out = masks.clone()

    is_binary = not bool(((masks > 0) & (masks < 1)).any())
    if is_binary:
        levels = [1.0]
        source = masks
    else:
        # Snap down to the 1/GRAY_LEVELS grid (exact if already on it), then
        # grow only the levels that occur.
        steps = torch.floor(torch.clamp(masks, 0.0, 1.0) * GRAY_LEVELS)
        present = torch.bincount(steps.flatten().to(torch.int64), minlength=GRAY_LEVELS + 1).tolist()
        levels = [i / GRAY_LEVELS for i in range(1, GRAY_LEVELS + 1) if present[i] > 0]
        source = steps / GRAY_LEVELS

    for level in levels:
        inside = source >= level
        if not bool(inside.any()):
            continue
        dist = torch.sqrt(squared_distance(inside, reach).to(torch.float32))
        torch.maximum(out, level * growth_profile(dist, solid_pixels, sloped_pixels), out=out)
        del inside, dist
    return out


class LTXVGrowMaskByCells(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LTXVGrowMaskByCells",
            display_name="LTXV Grow Mask by Cells",
            category="mask/ltxv",
            description=(
                "Grows each mask by whole LTX latent cells (32 pixels each), in true circles: "
                "first a solid growth that copies values outward unchanged, then a sloped "
                "growth that fades smoothly to 0 over exactly 32 x sloped_cells pixels. No "
                "pixel's value ever decreases."
            ),
            inputs=[
                io.Mask.Input(
                    "masks",
                    tooltip="Mask or mask batch.",
                ),
                io.Int.Input(
                    "solid_cells",
                    default=0,
                    min=0,
                    max=MAX_CELLS,
                    step=1,
                    tooltip="Latent cells (32 pixels each) of solid growth: values are copied "
                            "outward unchanged.",
                ),
                io.Int.Input(
                    "sloped_cells",
                    default=1,
                    min=0,
                    max=MAX_CELLS,
                    step=1,
                    tooltip="Latent cells (32 pixels each) of further growth that fades to 0. "
                            "With X = 32 x this value, the pixels 1..X past the solid growth "
                            "slope down on a gentle, corner-free S-curve and pixel X+1 is the "
                            "first at 0.",
                ),
            ],
            outputs=[
                io.Mask.Output(
                    display_name="masks",
                    tooltip="The grown masks, same size as the input.",
                ),
            ],
        )

    @classmethod
    def execute(cls, masks, solid_cells, sloped_cells) -> io.NodeOutput:
        solid_pixels = solid_cells * LTX_PIXELS_PER_LATENT
        sloped_pixels = sloped_cells * LTX_PIXELS_PER_LATENT
        if solid_pixels == 0 and sloped_pixels == 0:
            return io.NodeOutput(masks)

        squeeze = masks.ndim == 2  # a single (H, W) mask
        batch = masks.unsqueeze(0) if squeeze else masks
        if batch.ndim != 3:
            raise ValueError(f"masks must be a mask batch, got shape {tuple(masks.shape)}.")
        n, h, w = batch.shape
        if n == 0 or h == 0 or w == 0:
            return io.NodeOutput(masks)

        device = model_management.get_torch_device()
        out_device = model_management.intermediate_device()
        chunk = max(1, MAX_CHUNK_ELEMENTS // (h * w))
        pieces = []
        for start in range(0, n, chunk):
            part = batch[start:start + chunk].to(device=device, dtype=torch.float32)
            grown = grow_masks(part, solid_pixels, sloped_pixels)
            pieces.append(grown.to(device=out_device, dtype=batch.dtype))
        out = torch.cat(pieces, dim=0)
        if squeeze:
            out = out.squeeze(0)
        return io.NodeOutput(out)
