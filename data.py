"""Loading (Kaggle CSV or original IDX files) and the stratified split."""
import gzip
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C


def _read_csv(path):
    df = pd.read_csv(path, dtype=np.uint8)
    y = df.pop("label").to_numpy()
    return df.to_numpy().reshape(-1, 28, 28), y


def _read_idx(images, labels):
    with gzip.open(images) as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(labels) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8)
    return x.copy(), y.copy()


def load_official():
    """Return the official 60k training set and 10k test set."""
    csv = [C.DATA / f"fashion-mnist_{s}.csv" for s in ("train", "test")]
    if all(p.exists() for p in csv):
        return (*_read_csv(csv[0]), *_read_csv(csv[1]))
    out = []
    for s in ("train", "t10k"):
        img = C.DATA / f"{s}-images-idx3-ubyte.gz"
        lab = C.DATA / f"{s}-labels-idx1-ubyte.gz"
        if not img.exists():
            raise FileNotFoundError(f"No data in {C.DATA}. See README.md, section 'Get the data'.")
        out += _read_idx(img, lab)
    return tuple(out)


def image_hashes(x):
    return np.array([hashlib.sha1(im.tobytes()).hexdigest() for im in x])


def load_splits():
    """Stratified train/validation split of the official training set.

    Exact duplicates are removed so that no image is shared between splits:
    training/validation images identical to a test image are dropped, then
    validation images identical to a training image. The test set is untouched.
    """
    x, y, x_test, y_test = load_official()
    tr, va = train_test_split(np.arange(len(y)), test_size=C.VAL_SIZE,
                              stratify=y, random_state=C.SPLIT_SEED)
    h, h_test = image_hashes(x), set(image_hashes(x_test))
    tr = np.array([i for i in tr if h[i] not in h_test])
    train_h = set(h[tr])
    va = np.array([i for i in va if h[i] not in h_test and h[i] not in train_h])
    return {"train": (x[tr], y[tr]), "val": (x[va], y[va]), "test": (x_test, y_test)}
