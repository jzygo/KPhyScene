"""Instance-mask visual prompts that preserve the original room context."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

RED = (255, 35, 35)
BLUE = (35, 100, 255)


def mark_instances(rgb, red_mask, blue_mask=None, *, alpha=.28, outline_width=2,
                   max_side=None):
    """Translucent fill plus a thin saturated contour, without hiding texture.

    Masks describe visible instance pixels only. Disjoint segmentation masks
    cannot overlap; rejecting overlaps catches accidental self-pairs. Resizing
    happens after marking so all original visible pixels contribute to input.
    """
    rgb = np.asarray(rgb)
    red = np.asarray(red_mask, dtype=bool)
    blue = np.zeros_like(red) if blue_mask is None else np.asarray(blue_mask, dtype=bool)
    if rgb.dtype != np.uint8 or rgb.shape != (*red.shape, 3) or blue.shape != red.shape:
        raise ValueError("expected aligned uint8 RGB and 2D instance masks")
    if np.any(red & blue) or not 0 <= alpha <= 1 or outline_width < 0:
        raise ValueError("invalid or overlapping instance markers")
    marked = rgb.astype(np.float32).copy()
    for mask, color in ((red, RED), (blue, BLUE)):
        if not mask.any():
            continue
        marked[mask] = (1-alpha) * marked[mask] + alpha * np.asarray(color)
        if outline_width:
            contour = binary_dilation(mask, iterations=outline_width) & ~binary_erosion(mask)
            # A contour must not paint over the other target's visible surface.
            contour &= ~(blue if color == RED else red)
            marked[contour] = color
    image = Image.fromarray(np.rint(marked).clip(0, 255).astype(np.uint8))
    if max_side and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image
