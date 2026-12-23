"""Decision tree on image descriptors, cost-complexity pruning chosen on validation."""
import json

import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier

import config as C
import data
from features import descriptors
from models import macro_f1

splits = data.load_splits()
(x_tr, y_tr), (x_va, y_va) = splits["train"], splits["val"]
F_tr, F_va = descriptors(x_tr), descriptors(x_va)

search, best = [], None
for min_leaf in (1, 5, 20):
    for alpha in (0.0, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4):
        tree = DecisionTreeClassifier(min_samples_leaf=min_leaf, ccp_alpha=alpha,
                                      random_state=0).fit(F_tr, y_tr)
        score = macro_f1(y_va, tree.predict(F_va))
        row = {"min_samples_leaf": min_leaf, "ccp_alpha": alpha, "val_macro_f1": score,
               "leaves": int(tree.get_n_leaves()), "depth": int(tree.get_depth())}
        search.append(row)
        print(row, flush=True)
        if best is None or score > best[0]:
            best = (score, tree, row)

joblib.dump(best[1], C.CHECKPOINTS / "tree.joblib", compress=3)
(C.RESULTS / "tree_search.json").write_text(json.dumps(
    {"n_features": int(F_tr.shape[1]), "best": best[2],
     "nodes": int(best[1].tree_.node_count), "search": search}, indent=2))
