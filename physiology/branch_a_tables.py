"""Branch A output tables for the two locked front ends: one file per participant with every
readout per 5 s token and its support. No slow-wave quantity is read.

    python branch_a_tables.py [ID ...]

Reads $PHYSIO_CACHE/anphy/<variant>/emb/<id>.npz (embed_local.py) for the primary and the robustness
front end named in channel_map.json. Writes $PHYSIO_CACHE/anphy/<variant>/tokens/<id>.npz:
  t                 token start, seconds from the start of the recording
  support_start, support_end, valid     signal behind the centre readout (src/learned/support.py)
  stage             staging code per token
  psi, pc1, scores  night-centred CAP ruler (primary): psi, PC1, 16 scaled PCA scores
  psi_uncentred, pc1_uncentred, scores_uncentred     uncentred CAP ruler (secondary)
  psi_chunk         night-centred ruler on the chunk readout (diagnostic only)
"""
import os
import sys

import numpy as np

import common
from src.learned import support
from src.learned.ruler import load_ruler


def main(requested):
    cmap = common.channel_map()["branch_a"]
    rulers = {name: load_ruler(os.path.join(common.REPO, cmap[key]), common.REPO)
              for name, key in (("nc", "ruler_primary"), ("unc", "ruler_secondary"))}
    for role in ("primary", "robustness"):
        variant = cmap[role]["variant"]
        folder = os.path.join(common.CACHE, "anphy", variant)
        os.makedirs(os.path.join(folder, "tokens"), exist_ok=True)
        for p in common.participants(requested):
            d = np.load(os.path.join(folder, "emb", f"{p}.npz"))
            n_tok, t0 = len(d["stage"]), float(d["t_start"])
            start, end, valid = support.centre_support(n_tok, t0)
            psi, scores = rulers["nc"].apply(d["centre"], "psi")
            pc1, _ = rulers["nc"].apply(d["centre"], "pc1")
            psi_u, scores_u = rulers["unc"].apply(d["centre"], "psi")
            pc1_u, _ = rulers["unc"].apply(d["centre"], "pc1")
            chunk, _ = rulers["nc"].apply(d["chunk"], "psi_chunk")
            if not np.array_equal(np.isfinite(psi), valid):
                sys.exit(f"{p} {variant}: readout validity differs from the computed support")
            np.savez(os.path.join(folder, "tokens", f"{p}.npz"), t=support.token_starts(n_tok, t0),
                     support_start=start, support_end=end, valid=valid, stage=d["stage"],
                     psi=psi, pc1=pc1, scores=scores, psi_uncentred=psi_u, pc1_uncentred=pc1_u,
                     scores_uncentred=scores_u, psi_chunk=chunk)
            print(variant, p, n_tok, int(valid.sum()), round(float(np.nanstd(psi)), 3), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
