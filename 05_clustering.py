"""k-means fitted on training representations; held-out images assigned to centroids."""
import json

import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

import config as C
import data
from models import CNN, Scaler, predict

splits = data.load_splits()
scaler = Scaler(splits["train"][0])
(x_tr, _), (x_va, y_va), (x_te, y_te) = splits["train"], splits["val"], splits["test"]


def evaluate(F_tr, F_va, F_te, seed):
    km = KMeans(10, n_init=10, random_state=seed).fit(F_tr)
    out = {}
    for name, F, y in (("val", F_va, y_va), ("test", F_te, y_te)):
        lab = km.predict(F)
        out[name] = {"silhouette": float(silhouette_score(F, lab)),
                     "ari": float(adjusted_rand_score(y, lab))}
    return out


res = {}
flat = lambda x: x.reshape(len(x), -1).astype("float32") / 255.0
search = {}
for n in (10, 30, 50, 100):
    pca = PCA(n, random_state=0).fit(flat(x_tr))
    search[n] = evaluate(*(pca.transform(flat(x)) for x in (x_tr, x_va, x_te)), seed=0)
    print("pca", n, search[n], flush=True)
best = max(search, key=lambda n: search[n]["val"]["silhouette"])   # label-free choice
res["pca_search"] = search
res["pca_chosen"] = best

pca = PCA(best, random_state=0).fit(flat(x_tr))
F = [pca.transform(flat(x)) for x in (x_tr, x_va, x_te)]
res["pca_pixels"] = [evaluate(*F, seed=s)["test"] for s in C.SEEDS]

for name in ("cnn", "cnn_aug"):
    runs = []
    for s in C.SEEDS:
        ckpt = torch.load(C.CHECKPOINTS / f"{name}_seed{s}.pt", weights_only=True)
        model = CNN(**ckpt["arch"])
        model.load_state_dict(ckpt["state"])
        F = [predict(model, x, scaler, embed=True) for x in (x_tr, x_va, x_te)]
        runs.append(evaluate(*F, seed=s)["test"])
    res[name + "_embeddings"] = runs
    print(name, runs, flush=True)
(C.RESULTS / "clustering.json").write_text(json.dumps(res, indent=2))
