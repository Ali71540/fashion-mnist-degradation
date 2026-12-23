"""Deterministic stress transformations applied to COPIES of uint8 images."""
import numpy as np
from scipy.ndimage import gaussian_filter

import config as C


def blur(x, sigma):
    out = gaussian_filter(x.astype(np.float32), sigma=(0, sigma, sigma))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def occlude(x, size, seed):
    """One grey square per image. The position depends only on (seed, size, index),
    so every model sees exactly the same corrupted image (paired design)."""
    rng = np.random.default_rng([seed, size])
    pos = rng.integers(0, 28 - size + 1, size=(len(x), 2))
    out = x.copy()
    for img, (r, c) in zip(out, pos):
        img[r:r + size, c:c + size] = C.OCCLUDER_VALUE
    return out


def stressed_copies(x, levels, seed):
    """levels = {"blur": [mild, strong], "occlusion": [mild, strong]}"""
    out = {"clean": x}
    for name, sigma in zip(("blur_mild", "blur_strong"), levels["blur"]):
        out[name] = blur(x, sigma)
    for name, size in zip(("occ_mild", "occ_strong"), levels["occlusion"]):
        out[name] = occlude(x, size, seed)
    return out
