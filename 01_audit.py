"""Class balance, duplicates across splits and visually similar classes."""
import json

import numpy as np
from sklearn.model_selection import train_test_split

import config as C
import data

x, y, x_test, y_test = data.load_official()
tr, va = train_test_split(np.arange(len(y)), test_size=C.VAL_SIZE,
                          stratify=y, random_state=C.SPLIT_SEED)
h, h_test = data.image_hashes(x), data.image_hashes(x_test)
sets = {"train": set(h[tr]), "val": set(h[va]), "test": set(h_test)}
label_of = {}
for hv, lab in zip(np.concatenate([h, h_test]), np.concatenate([y, y_test])):
    label_of.setdefault(hv, set()).add(int(lab))

clean = data.load_splits()
audit = {
    "official_train": len(y), "official_test": len(y_test),
    "exact_duplicates_within": {"train": len(tr) - len(sets["train"]),
                                "val": len(va) - len(sets["val"]),
                                "test": len(h_test) - len(sets["test"])},
    "exact_duplicates_across": {"train_val": len(sets["train"] & sets["val"]),
                                "train_test": len(sets["train"] & sets["test"]),
                                "val_test": len(sets["val"] & sets["test"])},
    "images_with_conflicting_labels": sum(len(v) > 1 for v in label_of.values()),
    "final_sizes": {k: len(v[1]) for k, v in clean.items()},
    "class_counts": {k: np.bincount(v[1], minlength=10).tolist() for k, v in clean.items()},
}

# cosine similarity between training class-mean images
x_tr, y_tr = clean["train"]
means = np.stack([x_tr[y_tr == c].mean(0).ravel() for c in range(10)])
unit = means / np.linalg.norm(means, axis=1, keepdims=True)
sim = unit @ unit.T
pairs = sorted(((float(sim[i, j]), C.CLASSES[i], C.CLASSES[j])
                for i in range(10) for j in range(i + 1, 10)), reverse=True)[:5]
audit["most_similar_class_means"] = pairs
# near-duplicates: nearest training image of every test image (mean absolute grey-level difference)
A = clean["train"][0].reshape(len(clean["train"][1]), -1).astype(np.float32)
B = x_test.reshape(len(x_test), -1).astype(np.float32)
norm_a, nearest = (A * A).sum(1), []
for i in range(0, len(B), 500):
    b = B[i:i + 500]
    j = ((b * b).sum(1)[:, None] + norm_a[None] - 2 * b @ A.T).argmin(1)
    nearest += list(np.abs(b - A[j]).mean(1))
audit["test_images_with_near_duplicate_in_train"] = {
    f"mean_abs_diff<{t}": int(np.sum(np.array(nearest) < t)) for t in (1, 2, 5)}
(C.RESULTS / "audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
