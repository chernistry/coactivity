"""Small CPU networks for four joint outcomes encoded as 2*A + B."""

from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BATCH = 512
WIDTH = 16


class _TCN(nn.Module):
    """Last state of a two-tap causal TCN with a 16-step receptive field."""

    dilations = (1, 2, 4, 8)

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(8, WIDTH)
        self.layers = nn.ModuleList(nn.Linear(2 * WIDTH, WIDTH) for _ in self.dilations)

    def forward(self, seq):
        x = self.project(seq)
        for d, layer in zip(self.dilations, self.layers, strict=True):
            # Only compute ancestors of t=15. Each pair is (x[t-d], x[t])
            # on the original time axis, with the same kernel at every t.
            pairs = x.reshape(len(x), 16 // (2 * d), 2 * WIDTH)
            x = pairs[:, :, WIDTH:] + F.silu(layer(pairs))
        return x[:, -1]


class _Joint(nn.Module):
    def __init__(self, kind, p):
        super().__init__()
        self.encoder = nn.GRU(8, WIDTH, batch_first=True) if kind == "gru" else _TCN()
        self.head = nn.Sequential(
            nn.Linear(WIDTH + p, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 4)
        )

    def forward(self, seq, context):
        encoded = self.encoder(seq)
        if isinstance(self.encoder, nn.GRU):
            encoded = encoded[0][:, -1]
        return self.head(torch.cat((encoded, context), dim=1))


@contextmanager
def _deterministic_cpu(seed):
    mode = torch.get_deterministic_debug_mode()
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        try:
            torch.use_deterministic_algorithms(True)
            torch.random.default_generator.manual_seed(seed)
            yield
        finally:
            torch.set_deterministic_debug_mode(mode)


@torch.inference_mode()
def _predict(model, seq, context):
    model.eval()
    parts = []
    for x, c in zip(seq.split(BATCH), context.split(BATCH), strict=True):
        parts.append(model(x, c).double().softmax(1))
    probs = torch.cat(parts).numpy()
    if not np.isfinite(probs).all():
        raise FloatingPointError("Nonfinite joint probabilities")
    return probs


def fit_net(kind, seq, context, y, train, valid, *, seed=17, epochs=10):
    """Use pre-normalized, strictly past features. Minimize class-3 validation
    Brier with earliest-epoch tie breaking, then predict for all rows.
    """
    n = len(y)
    if kind not in ("gru", "tcn") or epochs < 1:
        raise ValueError("Expected gru or tcn and at least one epoch")
    if seq.shape != (n, 16, 8) or context.ndim != 2 or len(context) != n:
        raise ValueError("Expected (N,16,8) history and (N,p) context")
    if any(m.shape != (n,) or m.dtype != bool or not m.any() for m in (train, valid)):
        raise ValueError("Expected nonempty boolean train and validation masks")
    if (train & valid).any():
        raise ValueError("Training and validation rows overlap")
    if y.shape != (n,) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Expected a vector of integer class codes")
    if not np.isin(y[train | valid], (0, 1, 2, 3)).all():
        raise ValueError("Invalid class code")

    def features(mask):
        return tuple(torch.tensor(a[mask], dtype=torch.float32) for a in (seq, context))

    with _deterministic_cpu(int(seed)):
        x, c = features(train)
        target = torch.tensor(y[train], dtype=torch.long)
        vx, vc = features(valid)
        event = y[valid] == 3
        model = _Joint(kind, context.shape[1]).float()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
        validation = []
        best_score = np.inf
        for epoch in range(1, epochs + 1):
            model.train()
            for idx in torch.randperm(len(x)).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x[idx], c[idx]), target[idx])
                loss.backward()
                optimizer.step()
            pred = _predict(model, vx, vc)[:, 3]
            score = float(np.mean((pred - event) ** 2))
            validation.append(score)
            if score < best_score:
                best_score = score
                best_epoch = epoch
                checkpoint = deepcopy(model.state_dict())

        model.load_state_dict(checkpoint)
        info = {
            "best_epoch": best_epoch,
            "validation": validation,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seed": int(seed),
        }
        return _predict(model, *features(slice(None))), info
