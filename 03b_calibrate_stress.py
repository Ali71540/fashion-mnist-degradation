"""Fix blur and occlusion strengths using VALIDATION images and the clean CNN."""
import json

import torch

import config as C
import data
from corruptions import blur, occlude
from models import CNN, Scaler, macro_f1, predict

splits = data.load_splits()
scaler = Scaler(splits["train"][0])
x, y = splits["val"]
ckpt = torch.load(C.CHECKPOINTS / "cnn_seed0.pt", weights_only=True)
model = CNN(**ckpt["arch"])
model.load_state_dict(ckpt["state"])

score = lambda z: macro_f1(y, predict(model, z, scaler).argmax(1))
clean = score(x)
sweep = {"clean": clean,
         "blur": {s: score(blur(x, s)) for s in C.BLUR_CANDIDATES},
         "occlusion": {s: score(occlude(x, s, C.VAL_OCCLUSION_SEED))
                       for s in C.OCCLUSION_CANDIDATES}}


def pick(curve, drop):
    hits = [k for k, v in curve.items() if clean - v >= drop]
    return hits[0] if hits else list(curve)[-1]


sweep["chosen"] = {k: [pick(sweep[k], C.MILD_DROP), pick(sweep[k], C.STRONG_DROP)]
                   for k in ("blur", "occlusion")}
(C.RESULTS / "calibration.json").write_text(json.dumps(sweep, indent=2))
print(json.dumps(sweep, indent=2))
