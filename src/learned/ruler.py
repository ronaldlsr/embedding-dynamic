"""Apply a frozen ruler (PCA16 -> scale -> NIS+ -> sign -> pooled standardisation) to SleepFM embeddings.

The formula is the one in ``real-data/run_stage2.py`` (``pcs``, ``readout``, ``readout_std``) and in
``level2/readouts.py::apply_real``. It is restated here because importing either script runs it.
Nothing is fitted: every constant comes from the ruler folder and from a sidecar file that records
the constants those scripts keep in code (seed, signs, centring).
"""
import json
import os
from dataclasses import dataclass

import numpy as np

N_PC = 16
KINDS = ("psi", "pc1", "psi_chunk")


@dataclass(frozen=True)
class Ruler:
    name: str
    mu: np.ndarray            # (512,) mean embedding of the fitting cohort
    components: np.ndarray    # (16, 512) principal axes
    zm: np.ndarray            # (16,) mean of the scores
    zs: np.ndarray            # (16,) scale of the scores
    night_centred: bool       # subtract each record's own mean embedding first
    sign: dict                # {"psi": +-1, "pc1": +-1}
    pooled: dict              # {"psi": (mean, sd), "pc1": ..., "psi_chunk": ...}
    model: object             # NISPlusNN with a one-dimensional latent

    def scores(self, emb):
        """(n, 512) embeddings -> (n, 16) scaled principal-component scores; NaN rows stay NaN."""
        e = np.asarray(emb, np.float32)
        if self.night_centred:
            e = centre_record(e)
        z = ((e.astype(np.float64) - self.mu) @ self.components.T - self.zm) / self.zs
        return z.astype(np.float32)

    def encode(self, z):
        """NIS+ latent for finite rows of z, shape (n,)."""
        import torch
        self.model.eval()
        with torch.no_grad():
            out = [self.model.encode(torch.from_numpy(z[a:a + 8192])) for a in range(0, len(z), 8192)]
        return torch.cat(out).numpy()[:, 0] if out else np.zeros(0, np.float32)

    def apply(self, emb, kind="psi"):
        """Standardised readout per token for one record.

        kind "psi" and "pc1" take the centre-token embeddings, "psi_chunk" the chunk embeddings.
        Returns (readout (n,), scores (n, 16)). Tokens without a full context window are NaN.
        """
        if kind not in KINDS:
            raise ValueError(f"unknown readout {kind!r}")
        z = self.scores(emb)
        good = np.isfinite(z).all(1)
        raw = np.full(len(z), np.nan)
        if kind == "pc1":
            raw[good] = self.sign["pc1"] * z[good, 0]
        else:
            raw[good] = self.sign["psi"] * self.encode(z[good])
        mean, sd = self.pooled[kind]
        return (raw - mean) / sd, z


def centre_record(e):
    """Subtract the record's mean embedding, taken over tokens that have a full context window."""
    e = np.array(e, np.float32)
    e -= np.nanmean(e[np.isfinite(e).all(1)], 0)
    return e


def load_ruler(sidecar_path, repo_root):
    """Build a Ruler from a sidecar file. Paths in the sidecar are relative to the repository root."""
    import torch
    from nisplus import NISPlusNN

    with open(sidecar_path) as f:
        side = json.load(f)
    folder = os.path.join(repo_root, side["ruler_dir"])
    arrays = np.load(os.path.join(folder, "ruler.npz"))
    with open(os.path.join(folder, "summary.json")) as f:
        pooled = json.load(f)["pooled_readout_mean_sd"]
    model = NISPlusNN(x_dim=N_PC, h_dim=1, hidden_dim=side["nis_hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(folder, side["nis_weights"]), map_location="cpu"))
    return Ruler(name=side["name"], mu=arrays["mu"], components=arrays["C"], zm=arrays["zm"], zs=arrays["zs"],
                 night_centred=bool(side["night_centred"]), sign=dict(side["sign"]),
                 pooled={k: (float(a), float(b)) for k, (a, b) in pooled.items()}, model=model.eval())
