"""Nested linear models compared on held-out participants.

Rows are epochs. Every column, and the outcome, is centred within its night, so the models describe
within-night covariation. A whole group (participant) is held out at a time; knots, scales, the
ridge penalty and the coefficients come from the other groups only.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Model:
    name: str
    columns: tuple = ()          # unpenalised predictors
    ridge: tuple = ()            # penalised predictors
    spline: tuple = ()           # (column, df) pairs entered as natural cubic splines (unpenalised)


@dataclass
class Data:
    """Epoch table as arrays. ``x`` maps column name to (n,) or (n, k) array."""
    y: np.ndarray
    w: np.ndarray
    night: np.ndarray
    group: np.ndarray
    x: dict = field(default_factory=dict)

    def take(self, rows):
        return Data(self.y[rows], self.w[rows], self.night[rows], self.group[rows],
                    {k: v[rows] for k, v in self.x.items()})


def centre_within(a, night):
    """Subtract each night's mean from the rows of that night."""
    a = np.array(a, float)
    for n in np.unique(night):
        rows = night == n
        a[rows] -= a[rows].mean(0)
    return a


def spline_knots(x, df=3):
    """``df + 1`` knots at evenly spaced quantiles between the 5th and 95th percentile.

    Quantiles that coincide (a column with few distinct values) are merged, which lowers the
    number of basis functions.
    """
    return np.unique(np.quantile(np.asarray(x, float), np.linspace(0.05, 0.95, df + 1)))


def spline_basis(x, knots):
    """Natural cubic spline basis without intercept, (n, len(knots) - 1); linear beyond the end knots.

    With fewer than three knots the basis is the column itself.
    """
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    if np.any(np.diff(k) <= 0):
        raise ValueError("knots must increase")
    if len(k) < 3:
        return x[:, None]

    def d(j):
        return (np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-1], 0) ** 3) / (k[-1] - k[j])

    cols = [x] + [d(j) - d(len(k) - 2) for j in range(len(k) - 2)]
    return np.stack(cols, 1)


def design(data, model, knots):
    """(X, penalised) for the rows of ``data``; not yet centred or scaled."""
    blocks, pen = [], []
    for name in model.columns:
        a = np.asarray(data.x[name], float).reshape(len(data.y), -1)
        blocks.append(a)
        pen += [False] * a.shape[1]
    for name, _ in model.spline:
        a = spline_basis(data.x[name], knots[name])
        blocks.append(a)
        pen += [False] * a.shape[1]
    for name in model.ridge:
        a = np.asarray(data.x[name], float).reshape(len(data.y), -1)
        blocks.append(a)
        pen += [True] * a.shape[1]
    if not blocks:
        return np.zeros((len(data.y), 0)), np.zeros(0, bool)
    return np.concatenate(blocks, 1), np.array(pen)


def solve(x, y, w, penalised, lam):
    """Weighted least squares with a ridge penalty ``lam`` on the penalised columns."""
    if x.shape[1] == 0:
        return np.zeros(0)
    xw = x * w[:, None]
    a = x.T @ xw + np.diag(np.where(penalised, lam, 1e-8 * w.sum()))
    return np.linalg.solve(a, xw.T @ y)


def loss(y, pred, w):
    return float((w * (y - pred) ** 2).sum() / w.sum())


def _prepare(data, model, train):
    """Centred, scaled design for all rows, using knots and scales from the training rows."""
    knots = {name: spline_knots(data.x[name][train], df) for name, df in model.spline}
    x, pen = design(data, model, knots)
    x = centre_within(x, data.night)
    scale = x[train].std(0)
    scale[scale == 0] = 1.0
    return x / scale, pen


def _folds(groups, k):
    """Assign each distinct group to one of at most ``k`` folds, in sorted order."""
    names = np.unique(groups)
    fold = {g: i % min(k, len(names)) for i, g in enumerate(names)}
    return np.array([fold[g] for g in groups])


def choose_lambda(x, y, w, pen, groups, grid, k=5):
    """Penalty from ``grid`` with the lowest pooled held-out loss over group folds."""
    if not pen.any() or len(grid) == 1:
        return grid[0]
    fold = _folds(groups, k)
    total = np.zeros(len(grid))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        for i, lam in enumerate(grid):
            beta = solve(x[tr], y[tr], w[tr], pen, lam)
            total[i] += (w[te] * (y[te] - x[te] @ beta) ** 2).sum()
    return grid[int(np.argmin(total))]


def evaluate(data, models, grid=(1.0,), held_out=None, inner_folds=5):
    """Leave-one-group-out losses.

    Returns {group: {"null": L, model name: L, ...}}. ``held_out`` limits which groups are tested;
    all other groups are always used for training. ``grid`` holds ridge penalties per 1000 training
    rows.
    """
    yc = centre_within(data.y, data.night)
    out = {}
    for g in (np.unique(data.group) if held_out is None else held_out):
        test = data.group == g
        train = ~test
        if not test.any() or not train.any():
            continue
        res = {"null": loss(yc[test], 0.0, data.w[test]), "n": int(test.sum())}
        for m in models:
            x, pen = _prepare(data, m, train)
            lams = [v * train.sum() / 1000.0 for v in grid]
            lam = choose_lambda(x[train], yc[train], data.w[train], pen, data.group[train], lams, inner_folds)
            beta = solve(x[train], yc[train], data.w[train], pen, lam)
            res[m.name] = loss(yc[test], x[test] @ beta, data.w[test])
        out[g] = res
    return out


def delta_r2(losses, a, b):
    """Per group: (L(a) - L(b)) / L(null). Positive when model b predicts better than model a."""
    groups = sorted(losses)
    return groups, np.array([(losses[g][a] - losses[g][b]) / losses[g]["null"] for g in groups])
