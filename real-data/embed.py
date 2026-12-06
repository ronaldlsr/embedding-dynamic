"""SleepFM-Clinical base model embeddings with Liu et al.'s sliding centre-token readout.

SetTransformer.forward = per-channel tokenizer -> attention pooling over channels
-> + positional encoding -> LayerNorm -> 6-layer transformer over 60 tokens.
The first two steps act on each 5-s token separately, so we compute them once per
token and then run only the position-dependent part on every 60-token window.
This gives exactly what running the full model on each window would give.

Two readouts per token, each 4 x 128 = 512-d (BAS, RESP, EKG, EMG):
  centre: window of 60 tokens slid at 5-s stride, token kept at window index 30
          (Liu et al.: sliding 5-min window, centre token only)
  chunk:  non-overlapping 5-min chunks from the record start (SleepFM default);
          this carries the chunk-position clock artefact Liu et al. removed.
A missing modality is set to zero in embedding space, as in Liu et al.
"""
import os
import sys
import numpy as np
import torch

SLEEPFM_DIR = os.environ.get("SLEEPFM_DIR", "/tmp/sleepfm-clinical/sleepfm")
sys.path.insert(0, SLEEPFM_DIR)
from models.models import SetTransformer  # noqa: E402

from channel_map import MODALITIES  # noqa: E402

WIN = 60
CENTRE = 30
PATCH = 640


def load_model():
    m = SetTransformer(1, PATCH, 128, 8, 6, pooling_head=8, dropout=0.0)
    ck = torch.load(os.path.join(SLEEPFM_DIR, "checkpoints/model_base/best.pt"),
                    map_location="cpu", weights_only=False)
    m.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()})
    return m.eval()


@torch.no_grad()
def token_features(model, x, batch=512):
    """x: (C, n_tok*640) float16 -> (n_tok, 128) after channel pooling."""
    C = x.shape[0]
    n = x.shape[1] // PATCH
    xt = torch.from_numpy(x.astype(np.float32)).view(C, n, PATCH)
    out = []
    for a in range(0, n, batch):
        seg = xt[:, a:a + batch]                       # (C, b, 640)
        b = seg.shape[1]
        z = model.patch_embedding.tokenizer(seg.reshape(-1, 1, PATCH)).view(C, b, 128)
        z = z.permute(1, 0, 2)                         # (b, C, 128)
        mask = torch.zeros(b, C, dtype=torch.bool)
        out.append(model.spatial_pooling(z, mask))
    return torch.cat(out)


@torch.no_grad()
def contextualise(model, f, starts, batch=256):
    """Run PE + LayerNorm + transformer on windows f[s:s+60] for each start s."""
    pe = model.positional_encoding
    outs = []
    for a in range(0, len(starts), batch):
        idx = torch.as_tensor(starts[a:a + batch])[:, None] + torch.arange(WIN)[None]
        w = model.layer_norm(pe(f[idx]))
        outs.append(model.transformer_encoder(w))
    return torch.cat(outs)                             # (n_win, 60, 128)


@torch.no_grad()
def embed_record(model, sig, n_tok):
    """Return centre (n_tok, 512), chunk (n_tok, 512) as float16; edges without a full window are NaN."""
    centre = np.full((n_tok, 512), np.nan, np.float32)
    chunk = np.full((n_tok, 512), np.nan, np.float32)
    n_c = n_tok - WIN + 1
    for k, m in enumerate(MODALITIES):
        sl = slice(128 * k, 128 * (k + 1))
        if sig[m] is None:
            centre[CENTRE:CENTRE + n_c, sl] = 0.0
            chunk[: (n_tok // WIN) * WIN, sl] = 0.0
            continue
        f = token_features(model, sig[m])
        if n_c > 0:
            centre[CENTRE:CENTRE + n_c, sl] = contextualise(model, f, np.arange(n_c))[:, CENTRE].numpy()
        nb = n_tok // WIN
        if nb:
            chunk[: nb * WIN, sl] = contextualise(model, f, np.arange(nb) * WIN).reshape(-1, 128).numpy()
    return centre.astype(np.float16), chunk.astype(np.float16)


@torch.no_grad()
def reference_forward(model, sig, start):
    """Full SleepFM forward on one 60-token window (for the equivalence test)."""
    out = []
    for m in MODALITIES:
        x = torch.from_numpy(sig[m][:, start * PATCH:(start + WIN) * PATCH].astype(np.float32))[None]
        mask = torch.zeros(1, x.shape[1], dtype=torch.bool)
        out.append(model(x, mask)[1][0])
    return torch.cat(out, 1).numpy()                   # (60, 512)
