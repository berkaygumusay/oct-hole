"""Pair OCT B-scans with binary reference masks and evaluate overlap."""

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = (256, 256)
IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _index_images(directory):
    paths = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in paths:
                raise ValueError(f"Duplicate file stems in {directory}.")
            paths[path.stem] = path
    return paths


def load_split(data_root, split, *, crop=None, pad_crop=False, channel_order="RGB"):
    """Return uint8 images, boolean masks, and matching stems in sorted order."""
    if channel_order not in {"RGB", "BGR"}:
        raise ValueError("channel_order must be RGB or BGR.")

    data_root = Path(data_root)
    image_paths = _index_images(data_root / split)
    mask_paths = _index_images(data_root / f"{split}_masks")
    if image_paths.keys() != mask_paths.keys():
        raise ValueError(
            f"Unpaired files in {split}: "
            f"{len(image_paths.keys() - mask_paths.keys())} scans without masks, "
            f"{len(mask_paths.keys() - image_paths.keys())} masks without scans."
        )
    if not image_paths:
        raise ValueError(f"No scan/mask pairs found in {split}.")

    images, masks = [], []
    names = sorted(image_paths)
    for name in names:
        with Image.open(image_paths[name]) as scan, Image.open(mask_paths[name]) as mask:
            if scan.size != mask.size:
                raise ValueError(f"Scan and mask dimensions do not match in {split}.")
            scan = scan.convert("RGB")
            mask = mask.convert("L")
            if crop is not None:
                left, top, right, bottom = crop
                if not (0 <= left < right and 0 <= top < bottom):
                    raise ValueError("Invalid crop coordinates.")
                if not pad_crop and (right > scan.width or bottom > scan.height):
                    raise ValueError(f"Crop exceeds scan dimensions in {split}.")
                scan, mask = scan.crop(crop), mask.crop(crop)
            pixels = np.asarray(scan.resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
            images.append(pixels if channel_order == "RGB" else pixels[..., ::-1])
            mask = np.asarray(mask.resize(IMAGE_SIZE, Image.Resampling.NEAREST))
            masks.append((mask >= 128)[..., None])
    return np.stack(images), np.stack(masks), names


def mask_iou(reference, prediction):
    """Compute foreground IoU per scan; a pair of empty masks has no assigned score."""
    reference = np.asarray(reference, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    if reference.shape != prediction.shape or reference.ndim < 3:
        raise ValueError("Expected matching batches of at least two-dimensional masks.")

    axes = tuple(range(1, reference.ndim))
    intersection = np.count_nonzero(reference & prediction, axis=axes)
    union = np.count_nonzero(reference | prediction, axis=axes)
    return np.divide(
        intersection, union, out=np.full(union.shape, np.nan), where=union != 0
    )


def show_iou(reference, predictions):
    """Report mean foreground IoU and the count of scored scans."""
    scores = mask_iou(reference, predictions)
    valid = np.isfinite(scores)
    score = scores[valid].mean() if valid.any() else float("nan")
    print(f"Mean foreground IoU: {score:.3f} ({valid.sum()}/{scores.size} scans)")
