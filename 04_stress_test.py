"""Final evaluation on paired clean/blurred/occluded copies of the test set."""
import json

import joblib
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score

import config as C
import data
from corruptions import stressed_copies
from features import descriptors
from models import CNN, MLP, Scaler, predict

splits = data.load_splits()
scaler = Scaler(splits["train"][0])
x, y = splits["test"]
levels = json.loads((C.RESULTS / "calibration.json").read_text())["chosen"]
copies = stressed_copies(x, levels, C.TEST_OCCLUSION_SEED)
NAMES = {"tree": "Tree", "mlp": "MLP", "cnn": "CNN", "cnn_aug": "CNN + aug"}
COND = {"clean": "Clean", "blur_mild": "Blur mild", "blur_strong": "Blur strong",
        "occ_mild": "Occl. mild", "occ_strong": "Occl. strong"}


def load(name, seed):
    ckpt = torch.load(C.CHECKPOINTS / f"{name}_seed{seed}.pt", weights_only=True)
    model = (MLP if name == "mlp" else CNN)(**ckpt["arch"])
    model.load_state_dict(ckpt["state"])
    return model


preds = {}          # preds[model][condition] = list (one array per seed)
tree = joblib.load(C.CHECKPOINTS / "tree.joblib")
preds["tree"] = {c: [tree.predict(descriptors(z))] for c, z in copies.items()}
for name in ("mlp", "cnn", "cnn_aug"):
    models = [load(name, s) for s in C.SEEDS]
    preds[name] = {c: [predict(m, z, scaler).argmax(1) for m in models]
                   for c, z in copies.items()}

res = {"levels": levels, "metrics": {}}
for m, by_cond in preds.items():
    res["metrics"][m] = {}
    for c, runs in by_cond.items():
        f1 = [f1_score(y, p, average="macro") for p in runs]
        rec = np.mean([recall_score(y, p, average=None) for p in runs], axis=0)
        res["metrics"][m][c] = {
            "macro_f1": float(np.mean(f1)),
            "macro_f1_sd": float(np.std(f1, ddof=1)) if len(f1) > 1 else None,
            "recall": rec.tolist(),
            "confusion_seed0": confusion_matrix(y, runs[0]).tolist()}

# Paired bootstrap over test images: CNN+aug minus CNN (mean over seeds)
rng = np.random.default_rng(0)
boot = rng.integers(0, len(y), size=(1000, len(y)))


def fast_f1(t, p):
    cm = np.bincount(t * 10 + p, minlength=100).reshape(10, 10)
    return np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1))


res["augmentation_effect"] = {}
for c in copies:
    diffs = []
    for idx in boot:
        a = np.mean([fast_f1(y[idx], p[idx]) for p in preds["cnn_aug"][c]])
        b = np.mean([fast_f1(y[idx], p[idx]) for p in preds["cnn"][c]])
        diffs.append(a - b)
    res["augmentation_effect"][c] = {
        "diff": res["metrics"]["cnn_aug"][c]["macro_f1"] - res["metrics"]["cnn"][c]["macro_f1"],
        "ci95": np.percentile(diffs, [2.5, 97.5]).tolist()}
(C.RESULTS / "stress.json").write_text(json.dumps(res, indent=2))
for m in preds:
    print(m, {c: round(v["macro_f1"], 4) for c, v in res["metrics"][m].items()})
print(res["augmentation_effect"])

