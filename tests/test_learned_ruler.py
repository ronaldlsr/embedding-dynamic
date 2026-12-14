import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.learned.ruler import Ruler, centre_record  # noqa: E402


class FakeNis:
    """Stands in for the NIS+ encoder: latent = tanh of the first score."""

    def eval(self):
        return self

    def encode(self, z):
        return torch.tanh(z[:, :1])


def make_ruler(night_centred=False, sign_psi=-1.0, sign_pc1=1.0):
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(512, 16)))
    return Ruler(name="test", mu=rng.normal(size=512), components=q.T, zm=rng.normal(size=16),
                 zs=np.full(16, 2.0), night_centred=night_centred, sign={"psi": sign_psi, "pc1": sign_pc1},
                 pooled={"psi": (0.1, 0.5), "pc1": (-0.2, 1.5), "psi_chunk": (0.0, 1.0)}, model=FakeNis())


def embeddings(n=50, nan_edge=5):
    e = np.random.default_rng(1).normal(size=(n, 512)).astype(np.float32)
    e[:nan_edge] = np.nan
    e[-nan_edge:] = np.nan
    return e


def test_scores_follow_the_stage2_formula():
    r, e = make_ruler(), embeddings()
    z = r.scores(e)
    good = np.isfinite(e).all(1)
    expected = ((e[good].astype(np.float64) - r.mu) @ r.components.T - r.zm) / r.zs
    assert np.allclose(z[good], expected, atol=1e-5)
    assert np.isnan(z[~good]).all()


def test_night_centring_removes_the_record_mean_before_projection():
    e = embeddings()
    shifted = e + 7.0
    r = make_ruler(night_centred=True)
    assert np.allclose(r.scores(e)[10], r.scores(shifted)[10], atol=1e-3)
    assert not np.allclose(make_ruler().scores(e)[10], make_ruler().scores(shifted)[10], atol=1e-3)
    assert np.isfinite(e[10]).all() and np.isnan(e[0]).all()   # input is not modified
    assert np.allclose(np.nanmean(centre_record(e), 0), 0.0, atol=1e-5)


def test_readouts_apply_sign_and_pooled_standardisation():
    r, e = make_ruler(sign_psi=-1.0, sign_pc1=1.0), embeddings()
    psi, z = r.apply(e, "psi")
    pc1, _ = r.apply(e, "pc1")
    good = np.isfinite(z).all(1)
    assert np.allclose(psi[good], (-np.tanh(z[good, 0]) - 0.1) / 0.5, atol=1e-6)
    assert np.allclose(pc1[good], (z[good, 0] + 0.2) / 1.5, atol=1e-6)
    assert np.isnan(psi[~good]).all() and np.isnan(pc1[~good]).all()


def test_unknown_readout_is_refused():
    with pytest.raises(ValueError):
        make_ruler().apply(embeddings(), "pc2")
