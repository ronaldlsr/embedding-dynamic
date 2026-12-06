"""NIS+ bottleneck on the 16-PC state, using the `nisplus` package (NIS+ group core library).

Liu et al. train NIS+ on consecutive micro-state pairs (x_t, x_t+dt), estimate the
dimension-averaged effective information eff(q) for q in {1, 2, 3, 4, 6, 8, 12, 16},
take Delta_eff(q) = eff(q) - eff(16), find q* = 1 and use the 1-D encoder as psi(t).
They do not give the architecture or training settings, so we use the package
defaults: MLP encoder with tanh output in (-1, 1), residual forward and backward
latent dynamics, stage 1 (L1 prediction + 0.1 reconstruction), then stage 2 with
KDE inverse-density weights (bandwidth 0.05, max 10) and the backward loss.
The package KDE is O(N^2), so weights use a 4,000-point reference subsample.
"""
import math

import numpy as np
import torch
from nisplus import NISPlusNN, estimate_dei, stage1_loss, stage2_loss

QS = [1, 2, 3, 4, 6, 8, 12, 16]


def kde_weights(h, ref, bandwidth=0.05, max_weight=10.0, L=1.0):
    """Same density-ratio weights as nisplus.compute_weights, with KDE on a reference subsample."""
    d = h.shape[1]
    out = []
    for a in range(0, len(h), 4096):
        sq = torch.cdist(h[a:a + 4096], ref) ** 2
        lk = -0.5 * d * math.log(2 * math.pi) - d * math.log(bandwidth) - sq / (2 * bandwidth ** 2)
        out.append(torch.logsumexp(lk, 1) - math.log(len(ref)))
    log_ratio = -d * math.log(2 * L) - torch.cat(out)
    w = torch.softmax(log_ratio, 0) * len(h)
    return torch.clamp(w, max=max_weight)


def train(x_t, x_tp1, q, seed=0, hidden=64, epochs1=10, epochs2=10, batch=512, lr=1e-3,
          reweight_every=2, n_ref=4000, log=None):
    """x_t, x_tp1: float32 arrays (N, 16), already standardised. Returns model and diagnostics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X0, X1 = torch.from_numpy(x_t), torch.from_numpy(x_tp1)
    N = len(X0)
    model = NISPlusNN(x_dim=X0.shape[1], h_dim=q, hidden_dim=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = torch.ones(N)
    for ep in range(epochs1 + epochs2):
        stage2 = ep >= epochs1
        if stage2 and (ep - epochs1) % reweight_every == 0:
            with torch.no_grad():
                h = torch.cat([model.encode(X0[a:a + 8192]) for a in range(0, N, 8192)])
                w = kde_weights(h, h[torch.from_numpy(rng.choice(N, min(n_ref, N), replace=False))])
        perm = torch.from_numpy(rng.permutation(N))
        tot = 0.0
        for a in range(0, N, batch):
            idx = perm[a:a + batch]
            out = model(X0[idx], X1[idx])
            if stage2:
                loss, _ = stage2_loss(out, X0[idx], X1[idx], w, idx)
            else:
                loss, _ = stage1_loss(out, X0[idx], X1[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if log:
            log(f"q={q} seed={seed} epoch {ep + 1} stage {2 if stage2 else 1} loss {tot / N:.4f}")
    return model, w


@torch.no_grad()
def encode(model, x, batch=8192):
    model.eval()
    return torch.cat([model.encode(torch.from_numpy(x[a:a + batch])) for a in range(0, len(x), batch)]).numpy()


def dei(model, x_t, x_tp1, w, n_eval=20000, n_jac=300, seed=0):
    """Dimension-averaged EI of the learned macro dynamics (nisplus.estimate_dei) on a held-out subsample."""
    rng = np.random.default_rng(seed)
    i = rng.choice(len(x_t), min(n_eval, len(x_t)), replace=False)
    model.eval()
    with torch.no_grad():
        h0 = model.encode(torch.from_numpy(x_t[i]))
        h1 = model.encode(torch.from_numpy(x_tp1[i]))
        hp = model.latent_forward(h0)
    ref = h0[torch.from_numpy(rng.choice(len(h0), min(4000, len(h0)), replace=False))]
    ww = kde_weights(h0, ref)
    val, info = estimate_dei(model, h0, h1, hp, ww, num_jacobian_samples=n_jac)
    return val, {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in info.items()}
