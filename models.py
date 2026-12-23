"""Networks, training loop and inference."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn


class MLP(nn.Module):
    def __init__(self, hidden=(256, 128), dropout=0.2):
        super().__init__()
        a, b = hidden
        self.body = nn.Sequential(
            nn.Flatten(), nn.Linear(784, a), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(b, 10)

    def forward(self, x):
        return self.head(self.body(x))


class CNN(nn.Module):
    def __init__(self, width=32, dropout=0.3):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                    nn.ReLU(), nn.MaxPool2d(2)]

        self.body = nn.Sequential(
            *block(1, width), *block(width, 2 * width), *block(2 * width, 4 * width),
            nn.Flatten(), nn.Linear(4 * width * 9, 128), nn.ReLU())  # 128-d embedding
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.drop(self.body(x)))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Scaler:
    """Mean/std of the TRAINING pixels only."""
    def __init__(self, x_train):
        f = x_train.astype(np.float32) / 255.0
        self.mean, self.std = float(f.mean()), float(f.std())

    def __call__(self, x01):
        return (x01 - self.mean) / self.std


def to_tensor(x):
    return torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)


def augment(x):
    """Training-time blur and occlusion on a batch in [0, 1]. Each is applied to
    about half of the images, independently, with random strength."""
    n = len(x)
    x = x.clone()
    idx = torch.nonzero(torch.rand(n) < 0.5).squeeze(1)
    for part in idx.chunk(4):                     # four random sigmas per batch
        if len(part) == 0:
            continue
        sigma = 0.3 + 1.5 * torch.rand(1).item()
        r = torch.arange(-4, 5, dtype=torch.float32)
        k = torch.exp(-r ** 2 / (2 * sigma ** 2))
        k /= k.sum()
        b = F.conv2d(F.pad(x[part], (4, 4, 4, 4), mode="reflect"), k.view(1, 1, 1, 9))
        x[part] = F.conv2d(b, k.view(1, 1, 9, 1))
    size = torch.randint(4, 17, (n, 1))
    top = (torch.rand(n, 1) * (29 - size)).floor()
    left = (torch.rand(n, 1) * (29 - size)).floor()
    g = torch.arange(28).view(1, 28)
    rows = (g >= top) & (g < top + size)
    cols = (g >= left) & (g < left + size)
    mask = rows.unsqueeze(2) & cols.unsqueeze(1) & (torch.rand(n, 1, 1) < 0.5)
    fill = torch.rand(n, 1, 1)                    # random grey level
    return torch.where(mask.unsqueeze(1), fill.unsqueeze(1), x)


@torch.no_grad()
def predict(model, x, scaler, embed=False):
    model.eval()
    net = model.body if embed else model
    return torch.cat([net(scaler(to_tensor(x[i:i + 1000])))
                      for i in range(0, len(x), 1000)]).numpy()


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro")


def fit(model, splits, scaler, seed, epochs, lr, weight_decay=1e-4, aug=False, batch=128):
    """Train with AdamW + cosine schedule; keep the epoch with the best CLEAN
    validation macro F1. The caller must seed torch before building the model."""
    x_tr, y_tr = splits["train"]
    x_va, y_va = splits["val"]
    X, Y = to_tensor(x_tr), torch.from_numpy(y_tr.astype(np.int64))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = (len(Y) // batch) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, history = -1.0, None, []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Y), generator=gen)
        for i in range(len(Y) // batch):
            j = perm[i * batch:(i + 1) * batch]
            xb = augment(X[j]) if aug else X[j]
            loss = F.cross_entropy(model(scaler(xb)), Y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        score = macro_f1(y_va, predict(model, x_va, scaler).argmax(1))
        history.append(score)
        if score > best:
            best = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best, history
