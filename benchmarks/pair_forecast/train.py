"""Offline research harness. See docs/pair-forecast.md for the protocol."""

from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import torch
from torch import nn
from simulation import generate, REGIMES

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coactivity.forecast import _features, _probabilities, VERSION, LINEAR
from coactivity.provenance import content_hash


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n")


def scores(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    bins = (p * 10).astype(int)
    reliability = []
    for i in range(10):
        sel = bins == i
        if sel.any():
            reliability.append(
                dict(
                    bin=i,
                    n=int(sel.sum()),
                    p=float(p[sel].mean()),
                    y=float(y[sel].mean()),
                )
            )
    return dict(
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
        ece=sum(b["n"] * abs(b["p"] - b["y"]) for b in reliability) / len(y),
        reliability=reliability,
    )


def paired_delta(y, p, baseline, group):
    # Resample independent streams, keeping all overlapping windows together.
    r = np.random.default_rng(3201)
    ids = np.unique(group)
    loss = (p - y) ** 2 - (baseline - y) ** 2
    sums = np.bincount(group, weights=loss)[ids]
    sizes = np.bincount(group)[ids]
    idx = r.integers(0, len(ids), size=(2000, len(ids)))
    dist = sums[idx].sum(1) / sizes[idx].sum(1)
    return dict(
        delta=float(loss.mean()), interval95=np.quantile(dist, [0.025, 0.975]).tolist()
    )


def baselines(x, global_rate):
    obs = np.isfinite(x)
    v = np.where(obs, x, 0)
    prior = (v.sum(1) + 0.5) / (obs.sum(1) + 1)
    pred = dict(constant=np.full(len(x), global_rate), history=prior)
    for half in (1, 4, 16):
        w = 0.5 ** (np.arange(63, -1, -1) / half)
        pred[f"recent{half}"] = (v @ w + prior) / (obs @ w + 1)
    for lag in (4, 8, 12, 16):
        pred[f"cycle{lag}"] = (v[:, -lag::-lag].sum(1) + 2 * prior) / (
            obs[:, -lag::-lag].sum(1) + 2
        )
    return pred


def fit(x, y, vx, vy, method, folder, pretrained=None):
    torch.manual_seed(433)
    device = "cpu"

    def tensors(a):
        return torch.tensor(a, dtype=torch.float32, device=device)

    features = _features(x)
    mean = features.mean(0)
    scale = np.maximum(features.std(0), 0.01)
    width = features.shape[1]
    encoder = None
    frozen = method == "probe"
    if pretrained:
        from bolt import load_base

        encoder = load_base(pretrained)
        enc = encoder
        encoder.requires_grad_(False)
        if not frozen:
            encoder.encoder.block[-1].requires_grad_(True)
        width += enc.config.d_model
        initial = (
            encoder.encoder.block[-1]
            .layer[-1]
            .DenseReluDense.wo.weight.detach()
            .clone()
        )

    def encode(batch):
        return encoder.encode(context=batch)[0][:, -1, :]

    def inputs(a):
        t = tensors((_features(a) - mean) / scale)
        if encoder is None:
            return t, None
        if not frozen:
            return t, tensors(a)
        with torch.no_grad():
            return torch.cat(
                [t, torch.cat([encode(b) for b in tensors(a).split(128)])], dim=1
            ), None

    def combine(t, raw):
        return t if raw is None else torch.cat([t, encode(raw)], dim=1)

    tx, raw = inputs(x)
    target = tensors(y)
    val, vraw = inputs(vx)
    linear = method == "linear"
    head = (
        nn.Linear(width, 1)
        if linear
        else nn.Sequential(nn.Linear(width, 24), nn.Tanh(), nn.Linear(24, 1))
    )
    optim = [{"params": head.parameters(), "lr": 0.004 if pretrained else 0.008}]
    if encoder and not frozen:
        optim.append({"params": encoder.encoder.block[-1].parameters(), "lr": 0.00007})
    optimizer = torch.optim.AdamW(optim, weight_decay=0.02)
    criterion = nn.BCEWithLogitsLoss()
    best = float("inf")
    history = []
    best_epoch = 0
    for epoch in range(8 if pretrained else 22):
        head.train()
        for i in torch.randperm(len(tx)).split(128):
            z = combine(tx[i], raw[i] if raw is not None else None)
            loss = criterion(head(z).flatten(), target[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            head.eval()
            vp = (
                torch.cat(
                    [
                        head(combine(val[i], vraw[i] if vraw is not None else None))
                        for i in torch.arange(len(vx)).split(128)
                    ]
                )
                .flatten()
                .sigmoid()
                .numpy()
            )
        value = scores(vy, vp)["brier"]
        history.append(value)
        if value < best:
            best, best_epoch = value, epoch + 1
            state = {
                "head." + k: v.detach().clone() for k, v in head.state_dict().items()
            }
            if encoder and not frozen:
                state.update(
                    {
                        "block." + k: v.detach().clone()
                        for k, v in encoder.encoder.block[-1].state_dict().items()
                    }
                )
    head.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})
    if encoder and not frozen:
        encoder.encoder.block[-1].load_state_dict(
            {k[6:]: v for k, v in state.items() if k.startswith("block.")}
        )
        assert (
            initial - encoder.encoder.block[-1].layer[-1].DenseReluDense.wo.weight
        ).abs().max() > 0
    if encoder:
        from bolt import BASE, REVISION
        from safetensors.torch import save_file

        weights_file = folder / (method + ".safetensors")
        save_file(
            state,
            str(weights_file),
            metadata={"base": "amazon/chronos-bolt-tiny", "format": VERSION},
        )
        save(
            folder / (method + ".json"),
            dict(
                weights_sha256=hashlib.sha256(weights_file.read_bytes()).hexdigest(),
                mean=mean.tolist(),
                scale=scale.tolist(),
                base_sha256=BASE,
                revision=REVISION,
                format=VERSION,
            ),
        )
    if method == "scratch":
        model = dict(
            format=VERSION,
            mean=mean.tolist(),
            scale=scale.tolist(),
            hidden=state["head.0.weight"].T.tolist(),
            bias=state["head.0.bias"].tolist(),
            output=state["head.2.weight"].flatten().tolist(),
            intercept=state["head.2.bias"].item(),
        )
        save(folder / "scratch.json", model)

    @torch.no_grad()
    def predict(a):
        t, r = inputs(a)
        probs = (
            torch.cat(
                [
                    head(combine(t[i], r[i] if r is not None else None))
                    for i in torch.arange(len(t)).split(128)
                ]
            )
            .flatten()
            .sigmoid()
            .numpy()
        )
        if method == "scratch":
            native = _probabilities(model, a)
            np.testing.assert_allclose(native, probs, atol=1e-6, rtol=1e-5)
            return native
        return probs.astype(float)

    extra = (
        {
            "weight": state["head.weight"].flatten().tolist(),
            "bias": state["head.bias"].item(),
        }
        if linear
        else {}
    )
    return predict, dict(
        epoch=best_epoch,
        validation=history,
        **extra,
        trainable=sum(t.numel() for t in state.values()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bolt", type=Path, help="Verified local weights directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    settings = {
        "train": (291, 480, 64, 12, False),
        "validation": (722, 144, 88, 12, False),
        "test": (941, 300, 112, 16, False),
        "shift": (927, 180, 112, 16, True),
    }
    sets = {k: generate(*s) for k, s in settings.items()}
    x, y = sets["train"][:2]
    vx, vy = sets["validation"][:2]
    preds = {k: baselines(v[0], y.mean()) for k, v in sets.items() if k != "train"}
    baseline = min(
        preds["validation"],
        key=lambda name: scores(vy, preds["validation"][name])["brier"],
    )
    trainings = {}
    for method in ["linear", "scratch"] + (["probe", "tuned"] if args.bolt else []):
        predictor, record = fit(
            x,
            y,
            vx,
            vy,
            method,
            args.out,
            args.bolt if method in ("probe", "tuned") else None,
        )
        trainings[method] = record
        for k in preds:
            preds[k][method] = predictor(sets[k][0])
        if method in ("probe", "tuned"):
            from bolt import load_adapter

            replay = load_adapter(args.bolt, args.out, method)
            np.testing.assert_allclose(
                replay(sets["test"][0]), preds["test"][method], atol=1e-6
            )
        if method == "linear":
            save(
                args.out / "linear.json",
                dict(
                    format=LINEAR,
                    mean=_features(x).mean(0).tolist(),
                    scale=np.maximum(_features(x).std(0), 0.01).tolist(),
                    weight=record.pop("weight"),
                    bias=record.pop("bias"),
                ),
            )
        print(method, record["trainable"], record["epoch"], flush=True)
    report = dict(
        settings=settings,
        reference=baseline,
        training=trainings,
        results={},
        seed=433,
        model_digest=content_hash(json.loads((args.out / "scratch.json").read_text())),
    )
    for k, table in preds.items():
        _, labels, stream, fam, total = sets[k]
        report["results"][k] = dict(
            total=total, scored=len(labels), positive=int(labels.sum()), models={}
        )
        for name, p in table.items():
            rec = scores(labels, p)
            rec["versus_reference"] = paired_delta(labels, p, table[baseline], stream)
            rec["by_regime"] = {
                s: float(np.mean((p[fam == s] - labels[fam == s]) ** 2))
                for s in REGIMES
            }
            if name == "tuned":
                rec["versus_probe"] = paired_delta(labels, p, table["probe"], stream)
                rec["versus_scratch"] = paired_delta(
                    labels, p, table["scratch"], stream
                )
            report["results"][k]["models"][name] = rec
        print(
            k,
            total,
            len(labels),
            {
                n: round(scores(labels, p)["brier"], 5)
                for n, p in table.items()
                if n in [baseline, *trainings]
            },
            flush=True,
        )
    save(args.out / "scores.json", report)


if __name__ == "__main__":
    main()
