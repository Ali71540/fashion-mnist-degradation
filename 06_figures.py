"""All figures, drawn from the saved results and checkpoints."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

import config as C
import data
from corruptions import stressed_copies
from models import CNN, Scaler, predict

splits = data.load_splits()
x_tr, y_tr = splits["train"]
x, y = splits["test"]
res = json.loads((C.RESULTS / "stress.json").read_text())
NAMES = {"tree": "Tree", "mlp": "MLP", "cnn": "CNN", "cnn_aug": "CNN + aug"}
COND = {"clean": "Clean", "blur_mild": "Blur mild", "blur_strong": "Blur strong",
        "occ_mild": "Occl. mild", "occ_strong": "Occl. strong"}


def save(name):
    plt.savefig(C.FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close()


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])


# 1. similar classes
rng = np.random.default_rng(0)
show = [0, 2, 4, 6, 5, 9]
fig, axes = plt.subplots(len(show), 12, figsize=(8, 4))
for row, c in zip(axes, show):
    for ax, i in zip(row, rng.choice(np.where(y_tr == c)[0], 12, replace=False)):
        ax.imshow(x_tr[i], cmap="gray"); bare(ax)
    row[0].set_ylabel(C.CLASSES[c], rotation=0, ha="right", va="center", fontsize=9)
plt.subplots_adjust(wspace=0.05, hspace=0.05)
save("similar_classes.png")

# 2. macro F1 per condition
colors = ["#7f7f7f", "#e69f00", "#0072b2", "#009e73"]
fig, ax = plt.subplots(figsize=(7, 3.4))
pos = np.arange(len(COND))
for i, (m, label) in enumerate(NAMES.items()):
    vals = [res["metrics"][m][c]["macro_f1"] for c in COND]
    err = [res["metrics"][m][c]["macro_f1_sd"] or 0 for c in COND]
    ax.bar(pos + (i - 1.5) * 0.2, vals, 0.2, yerr=err, label=label, color=colors[i])
ax.set_xticks(pos, COND.values()); ax.set_ylabel("Test macro F1"); ax.set_ylim(0, 1)
ax.legend(ncols=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
ax.spines[["top", "right"]].set_visible(False)
save("macro_f1.png")

# 3. the corruptions on one test image
copies = stressed_copies(x, res["levels"], C.TEST_OCCLUSION_SEED)
ex = int(np.where(y == 6)[0][0])
fig, axes = plt.subplots(1, 5, figsize=(7, 1.6))
for ax, (c, label) in zip(axes, COND.items()):
    ax.imshow(copies[c][ex], cmap="gray", vmin=0, vmax=255); ax.set_title(label, fontsize=9); ax.axis("off")
save("corruptions.png")


# 4. confusion matrices
def draw(ax, model, cond, ylabels, xlabels):
    cm = np.array(res["metrics"][model][cond]["confusion_seed0"], float)
    cm /= cm.sum(1, keepdims=True)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{100 * cm[i, j]:.0f}", ha="center", va="center",
                        fontsize=5, color="white" if cm[i, j] > 0.5 else "black")
    ax.set_title(f"{NAMES[model]}, {COND[cond].lower()}", fontsize=8)
    ax.set_xticks(range(10), C.CLASSES if xlabels else [""] * 10, rotation=90, fontsize=6)
    ax.set_yticks(range(10), C.CLASSES if ylabels else [""] * 10, fontsize=6)


fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.2))
for k, (ax, m) in enumerate(zip(axes.ravel(), NAMES)):
    draw(ax, m, "clean", ylabels=k % 2 == 0, xlabels=k >= 2)
plt.tight_layout(); save("confusion_clean.png")

fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.4))
for r, cond in enumerate(("clean", "blur_strong", "occ_strong")):
    for k, m in enumerate(("mlp", "cnn", "cnn_aug")):
        draw(axes[r, k], m, cond, ylabels=k == 0, xlabels=r == 2)
plt.tight_layout(); save("confusion_networks.png")

# 5. randomly drawn (not hand-picked) errors of the clean CNN, seed 0
ckpt = torch.load(C.CHECKPOINTS / "cnn_seed0.pt", weights_only=True)
model = CNN(**ckpt["arch"]); model.load_state_dict(ckpt["state"])
p = predict(model, x, Scaler(x_tr)).argmax(1)
cm = confusion_matrix(y, p); np.fill_diagonal(cm, 0)
top = np.dstack(np.unravel_index(np.argsort(cm, axis=None)[::-1][:4], cm.shape))[0]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(4, 10, figsize=(8, 3.3))
for row, (t, q) in zip(axes, top):
    ids = np.where((y == t) & (p == q))[0]
    for ax, i in zip(row, rng.choice(ids, min(10, len(ids)), replace=False)):
        ax.imshow(x[i], cmap="gray")
    for ax in row:
        bare(ax)
    row[0].set_ylabel(f"{C.CLASSES[t]} → {C.CLASSES[q]} (n={cm[t, q]})",
                      rotation=0, ha="right", va="center", fontsize=8)
plt.subplots_adjust(wspace=0.05, hspace=0.05)
save("confusions_examples.png")
