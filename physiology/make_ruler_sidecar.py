"""Write one sidecar file per frozen CAP ruler.

The ruler folders under real-data/ hold the arrays and weights. The seed, the signs and the
centring switch live only in code (level2/readouts.py: REAL, REAL_SIGN). The sidecar records them
with file hashes, so the ruler can be applied without reading that script. Existing files are not
changed. The pooled mean and SD are read from each folder's summary.json, where they are rounded
to four decimals; unrounded values were not kept.

    python make_ruler_sidecar.py
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SLEEPFM_DIR = os.environ.get("SLEEPFM_DIR", "/home/ronald/research/sleepfm-clinical/sleepfm")

# name: (folder, NIS+ seed, night-centred, sign of psi, sign of PC1); from level2/readouts.py
RULERS = {
    "cap_uncentred": ("real-data/stage2_cap_global_v3", 1, False, -1.0, -1.0),
    "cap_nightcentred": ("real-data/stage2_cap_global_v3_nightcentred", 2, True, -1.0, 1.0),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    os.makedirs(os.path.join(HERE, "rulers"), exist_ok=True)
    checkpoint = os.path.join(SLEEPFM_DIR, "checkpoints/model_base/best.pt")
    for name, (folder, seed, centred, s_psi, s_pc1) in RULERS.items():
        weights = f"nis_q1_seed{seed}.pt"
        with open(os.path.join(REPO, folder, "summary.json")) as f:
            pooled = json.load(f)["pooled_readout_mean_sd"]
        side = {
            "name": name,
            "ruler_dir": folder,
            "nis_weights": weights,
            "nis_seed": seed,
            "nis_hidden_dim": 64,
            "night_centred": centred,
            "sign": {"psi": s_psi, "pc1": s_pc1},
            "sign_source": "level2/readouts.py REAL_SIGN; checked by physiology/regress_telemetry.py",
            "pooled_readout_mean_sd_rounded": pooled,
            "pooled_source": f"{folder}/summary.json, four decimals",
            "fitted_on": "65 CAP nights (real-data/README.md)",
            "sha256": {
                "ruler.npz": sha256(os.path.join(REPO, folder, "ruler.npz")),
                weights: sha256(os.path.join(REPO, folder, weights)),
                "summary.json": sha256(os.path.join(REPO, folder, "summary.json")),
                "sleepfm_model_base_best.pt": sha256(checkpoint),
            },
        }
        out = os.path.join(HERE, "rulers", f"{name}.json")
        with open(out, "w") as f:
            json.dump(side, f, indent=1)
        print("wrote", os.path.relpath(out, REPO))


if __name__ == "__main__":
    main()
