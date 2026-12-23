"""Hyperparameter search (seed 0, validation only), then 3 seeds per network."""
import json
import time

import torch

import config as C
import data
from models import CNN, MLP, Scaler, fit, n_params

splits = data.load_splits()
scaler = Scaler(splits["train"][0])
MLP_EPOCHS, CNN_EPOCHS = 20, 12


def train(cls, arch, lr, seed, epochs, aug=False):
    torch.manual_seed(seed)
    model = cls(**arch)
    t = time.time()
    score, history = fit(model, splits, scaler, seed, epochs, lr, aug=aug)
    print(f"{cls.__name__} {arch} lr={lr} seed={seed} aug={aug} "
          f"val_f1={score:.4f} ({time.time() - t:.0f}s)", flush=True)
    return model, score, history


GRIDS = {
    "mlp": (MLP, MLP_EPOCHS, [({"hidden": h, "dropout": d}, 1e-3)
                              for h in ((256, 128), (512, 256)) for d in (0.2, 0.4)]),
    "cnn": (CNN, CNN_EPOCHS, [({"width": 16, "dropout": 0.3}, 2e-3),
                              ({"width": 32, "dropout": 0.3}, 2e-3),
                              ({"width": 32, "dropout": 0.3}, 5e-4)]),
}

log = {"scaler": {"mean": scaler.mean, "std": scaler.std}}
chosen = {}
for name, (cls, epochs, grid) in GRIDS.items():
    rows = []
    for arch, lr in grid:
        _, score, _ = train(cls, arch, lr, 0, epochs)
        rows.append({"arch": arch, "lr": lr, "val_macro_f1": score})
    best = max(rows, key=lambda r: r["val_macro_f1"])
    chosen[name] = (cls, best["arch"], best["lr"], epochs)
    log[name] = {"search": rows, "best": best, "epochs": epochs}
chosen["cnn_aug"] = chosen["cnn"]     # identical settings: only augmentation differs

for name, (cls, arch, lr, epochs) in chosen.items():
    aug = name == "cnn_aug"
    log.setdefault(name, {"epochs": epochs})
    log[name]["seeds"] = []
    for seed in C.SEEDS:
        model, score, history = train(cls, arch, lr, seed, epochs, aug)
        log[name]["seeds"].append({"seed": seed, "val_macro_f1": score, "history": history})
        log[name]["params"] = n_params(model)
        torch.save({"arch": arch, "state": model.state_dict()},
                   C.CHECKPOINTS / f"{name}_seed{seed}.pt")
    (C.RESULTS / "networks.json").write_text(json.dumps(log, indent=2))
