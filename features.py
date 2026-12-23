"""Hand-made image descriptors for the decision tree."""
import numpy as np
from skimage.feature import hog


def _one(img):
    f = img.astype(np.float32) / 255.0
    h = hog(f, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2))
    grid = f.reshape(4, 7, 4, 7).mean(axis=(1, 3)).ravel()
    fg = f > 0.1
    rows, cols = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
    height = (rows[-1] - rows[0] + 1) / 28 if len(rows) else 0.0
    width = (cols[-1] - cols[0] + 1) / 28 if len(cols) else 0.0
    stats = [f.mean(), f.std(), fg.mean(), height, width, height / (width + 1e-6),
             np.abs(f - f[:, ::-1]).mean()]
    return np.concatenate([h, grid, stats]).astype(np.float32)


def descriptors(x):
    return np.stack([_one(im) for im in x])
