import numpy as np

from src.stats import inference, models, nulls
from src.stats.models import Data, Model


def ar1(n, phi, rng):
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def simulate(n_groups=12, n=150, effect=0.0, seed=0):
    """Participants with a baseline predictor, an added predictor and 16 penalised columns."""
    rng = np.random.default_rng(seed)
    y, base, added, extra, night, t = [], [], [], [], [], []
    for g in range(n_groups):
        b, a = rng.normal(size=n), rng.normal(size=n)
        y.append(5.0 * g + 0.8 * b + effect * a + rng.normal(size=n))
        base.append(b), added.append(a), extra.append(rng.normal(size=(n, 16)))
        night.append(np.full(n, g)), t.append(np.linspace(0, 7, n))
    night = np.concatenate(night)
    return Data(np.concatenate(y), np.ones(len(night)), night, night.copy(),
                {"base": np.concatenate(base), "added": np.concatenate(added), "extra": np.concatenate(extra),
                 "t": np.concatenate(t)})


M1 = Model("M1", columns=("base",), spline=(("t", 3),))
M2 = Model("M2", columns=("base", "added"), spline=(("t", 3),))
M3 = Model("M3", columns=("base",), ridge=("extra",), spline=(("t", 3),))
GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def test_no_effect_gives_delta_near_zero_and_ridge_shrinks_noise_columns():
    losses = models.evaluate(simulate(effect=0.0), [M1, M2, M3], grid=GRID)
    for b in ("M2", "M3"):
        _, d = models.delta_r2(losses, "M1", b)
        assert abs(d.mean()) < 0.01


def test_planted_effect_is_recovered():
    # y = 0.8 b + 0.5 a + e: variance 0.64 + 0.25 + 1; the added predictor explains 0.25 / 1.89
    losses = models.evaluate(simulate(effect=0.5, n=400), [M1, M2], grid=GRID)
    _, d = models.delta_r2(losses, "M1", "M2")
    assert abs(d.mean() - 0.25 / 1.89) < 0.02
    assert inference.sign_flip(d) < 0.01 and (d > 0).all()


def test_sign_flip_keeps_its_level_under_no_effect():
    rng = np.random.default_rng(1)
    p = np.array([inference.sign_flip(rng.normal(size=12)) for _ in range(400)])
    assert 0.02 < (p < 0.05).mean() < 0.09


def test_autocorrelated_series_break_an_epoch_level_test_but_not_the_participant_level_one():
    from scipy.stats import pearsonr
    rng = np.random.default_rng(2)
    part, epoch = [], []
    for _ in range(150):
        r, xs, ys = [], [], []
        for _ in range(10):
            x, y = ar1(300, 0.97, rng), ar1(300, 0.97, rng)       # independent of each other
            r.append(np.corrcoef(x, y)[0, 1]), xs.append(x - x.mean()), ys.append(y - y.mean())
        part.append(inference.sign_flip(r) < 0.05)
        epoch.append(pearsonr(np.concatenate(xs), np.concatenate(ys)).pvalue < 0.05)
    assert np.mean(part) < 0.11
    assert np.mean(epoch) > 0.4


def test_held_out_participant_does_not_influence_what_is_fitted():
    data = simulate(n_groups=6, effect=0.3)
    held = data.group == 0
    train = ~held
    x1, _ = models._prepare(data, M2, train)
    changed = Data(data.y.copy(), data.w, data.night, data.group, {k: v.copy() for k, v in data.x.items()})
    changed.x["added"][held] *= 7.0
    changed.x["t"][held] += 3.0
    changed.y[held] += 100.0
    x2, _ = models._prepare(changed, M2, train)
    assert np.allclose(x1[train], x2[train])                         # knots and scales unchanged
    a = models.evaluate(data, [M2], grid=GRID, held_out=[1])
    b = models.evaluate(changed, [M2], grid=GRID, held_out=[1])
    assert not np.isclose(a[1]["M2"], b[1]["M2"])                    # group 0 is training data for group 1
    a0 = models.evaluate(data, [M2], grid=GRID, held_out=[0])
    y2 = Data(data.y.copy(), data.w, data.night, data.group, data.x)
    y2.y[held] += 100.0                                              # a constant: removed by night centring
    assert np.isclose(a0[0]["M2"], models.evaluate(y2, [M2], grid=GRID, held_out=[0])[0]["M2"])


def test_exact_sign_flip_matches_enumeration():
    d = np.array([0.3, -0.1, 0.25, 0.4, -0.05, 0.2, 0.15])
    signs = np.array(np.meshgrid(*[[-1, 1]] * len(d))).reshape(len(d), -1).T
    expected = (np.abs((signs * d).sum(1)) >= abs(d.sum()) - 1e-12).mean()
    assert np.isclose(inference.sign_flip(d), expected)
    assert inference.sign_flip(np.zeros(5)) == 1.0


def test_bootstrap_interval_and_holm():
    d = np.random.default_rng(0).normal(0.5, 1.0, 200)
    lo, hi = inference.bootstrap_ci(d, rng=0)
    assert lo < d.mean() < hi and 0.2 < hi - lo < 0.4
    assert np.allclose(inference.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_spline_basis_is_linear_beyond_the_end_knots():
    knots = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.array([5.0, 6.0, 7.0, 8.0])
    b = models.spline_basis(x, knots)
    assert b.shape == (4, 3)
    assert np.allclose(np.diff(b, 2, axis=0), 0.0, atol=1e-9)
    assert np.allclose(models.spline_basis(np.array([0.0, 0.5]), knots)[:, 1:], 0.0)


def test_weights_enter_the_loss():
    assert np.isclose(models.loss(np.array([1.0, 3.0]), 0.0, np.array([3.0, 1.0])), (3 * 1 + 9) / 4)


def test_circular_shift_and_swap_nulls_are_centred_on_zero():
    data = simulate(n_groups=8, n=200, effect=0.0, seed=5)
    rng = np.random.default_rng(0)
    shifts, swaps = [], []
    for _ in range(20):
        a = data.x["added"].copy()
        for g in range(8):
            rows = data.night == g
            a[rows] = nulls.circular_shift(a[rows], 60, rng)
        d = Data(data.y, data.w, data.night, data.group, {**data.x, "added": a})
        shifts.append(models.delta_r2(models.evaluate(d, [M1, M2]), "M1", "M2")[1].mean())
        perm = nulls.derangement(8, rng)
        b = data.x["added"].copy()
        for g in range(8):
            b[data.night == g] = nulls.swap(b[data.night == g], 0, data.x["added"][data.night == perm[g]], 0)
        d = Data(data.y, data.w, data.night, data.group, {**data.x, "added": b})
        swaps.append(models.delta_r2(models.evaluate(d, [M1, M2]), "M1", "M2")[1].mean())
    assert abs(np.mean(shifts)) < 0.005 and abs(np.mean(swaps)) < 0.005


def test_shift_respects_the_minimum_and_swap_aligns_at_onset():
    rng = np.random.default_rng(0)
    s = np.arange(200.0)
    for _ in range(50):
        k = int(nulls.circular_shift(s, 60, rng)[0])            # value now at position 0
        assert 60 <= (200 - k) % 200 <= 140
    out = nulls.swap(np.zeros(5), 2, np.arange(10.0, 14.0), 0)   # epoch 2 here is the donor's epoch 0
    assert np.isnan(out[:2]).all() and out[2:].tolist() == [10.0, 11.0, 12.0]
    assert not np.any(nulls.derangement(6, rng) == np.arange(6))


def test_coinciding_quantiles_reduce_the_spline():
    x = np.r_[np.ones(90), 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    knots = models.spline_knots(x, 4)
    assert len(knots) < 5 and np.all(np.diff(knots) > 0)
    assert models.spline_basis(x, knots).shape == (100, len(knots) - 1)
    assert models.spline_basis(x, np.array([1.0, 2.0])).shape == (100, 1)
