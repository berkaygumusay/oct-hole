"""Refine a predicted cavity and measure its area on one B-scan."""

import cv2
import numpy as np
from skimage.filters import threshold_niblack


def expand_mask(mask, iterations=1):
    """Dilate the predicted mask with the 2x2 kernel used in the experiments."""
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.ndim != 2 or not all(mask.shape):
        raise ValueError("Expected a non-empty 2D mask array.")
    kernel = np.ones((2, 2), dtype=np.uint8)
    return cv2.dilate(mask, kernel, iterations=iterations).astype(bool)


def refine_mask(image, region, *, method="otsu"):
    """Keep low-intensity pixels inside the candidate region."""
    region = np.asarray(region, dtype=bool)
    if region.ndim != 2 or image.shape != (*region.shape, 3):
        raise ValueError("Expected an RGB image and a matching 2D mask.")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if method == "otsu":
        samples = gray[region]
        if np.unique(samples).size <= 1:
            return region.copy()
        _, binary = cv2.threshold(samples.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        refined = np.zeros_like(region)
        refined[region] = binary.ravel() != 0
        return refined
    if method == "niblack":
        threshold = threshold_niblack(gray, window_size=15, k=0.2)
        return region & (gray <= threshold)
    raise ValueError("method must be otsu or niblack.")


def pixel_area(mask, *, spacing_um=None):
    """Return foreground pixel count and, when calibrated, square millimeters."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("Expected a 2D mask.")

    count = np.count_nonzero(mask)
    if spacing_um is None:
        return count, None

    dx, dy = spacing_um
    if not (np.isfinite(dx) and np.isfinite(dy) and dx > 0 and dy > 0):
        raise ValueError("Pixel spacing must be positive and finite.")
    return count, count * dx * dy / 1_000_000
