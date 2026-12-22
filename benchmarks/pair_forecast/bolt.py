"""Explicit opt-in inference against a pinned local Chronos-Bolt Tiny checkpoint."""

import hashlib
import json

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from coactivity.forecast import _features, VERSION

BASE = "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32"
CONFIG = "278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0"
REVISION = "b2a474ce261ca45f27a2113e01fc731cf34f9095"


def load_base(folder):
    from chronos import ChronosBoltPipeline

    for name, digest in (("config.json", CONFIG), ("model.safetensors", BASE)):
        path = folder / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(
                "Expected pinned Chronos-Bolt Tiny weights and configuration"
            )
    return ChronosBoltPipeline.from_pretrained(
        str(folder),
        device_map="cpu",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    ).model.eval()


def load_adapter(base, folder, mode="tuned"):
    if mode not in ("probe", "tuned"):
        raise ValueError("Unknown adaptation")
    encoder = load_base(base)
    settings = json.loads((folder / (mode + ".json")).read_text())
    if (
        settings.get("format") != VERSION
        or settings.get("revision") != REVISION
        or settings.get("base_sha256") != BASE
    ):
        raise ValueError("Incompatible adapter")
    path = folder / (mode + ".safetensors")
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings["weights_sha256"]:
        raise ValueError("Adapter weight mismatch")
    state = load_file(str(path), device="cpu")
    mean, scale = (np.asarray(settings[k], dtype=float) for k in ("mean", "scale"))
    if (
        any(x.shape != (46,) or not np.isfinite(x).all() for x in (mean, scale))
        or (scale < 1e-6).any()
    ):
        raise ValueError("Invalid normalization")
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Invalid weights")
    head = nn.Sequential(
        nn.Linear(46 + encoder.config.d_model, 24), nn.Tanh(), nn.Linear(24, 1)
    ).eval()
    head.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("head.")})
    if mode == "tuned":
        encoder.encoder.block[-1].load_state_dict(
            {k[6:]: v for k, v in state.items() if k.startswith("block.")}
        )
    elif any(k.startswith("block.") for k in state):
        raise ValueError("Unexpected encoder update")

    @torch.no_grad()
    def predict(a):
        raw = torch.tensor(a, dtype=torch.float32)
        f = torch.tensor((_features(a) - mean) / scale, dtype=torch.float32)
        embed = torch.cat(
            [encoder.encode(context=batch)[0][:, -1, :] for batch in raw.split(128)]
        )
        return (
            head(torch.cat([f, embed], dim=1)).flatten().sigmoid().numpy().astype(float)
        )

    return predict
