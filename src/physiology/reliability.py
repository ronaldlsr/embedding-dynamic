"""Split-half reliability of per-epoch measures built from events or from parts of an epoch."""
import numpy as np


def spearman_brown(r):
    """Reliability of the whole measure from the correlation of its two halves."""
    return 2.0 * r / (1.0 + r)


def centred(x, groups):
    """x minus the mean of its group."""
    x = np.array(x, float)
    for g in np.unique(groups):
        x[groups == g] -= x[groups == g].mean()
    return x


def split_half(a, b, groups=None):
    """(correlation of the halves, Spearman-Brown reliability), over rows where both are finite.

    With ``groups``, each group's mean is removed from both halves first.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan, np.nan
    a, b = a[ok], b[ok]
    if groups is not None:
        g = np.asarray(groups)[ok]
        a, b = centred(a, g), centred(b, g)
    if a.std() == 0 or b.std() == 0:
        return np.nan, np.nan
    r = float(np.corrcoef(a, b)[0, 1])
    return r, spearman_brown(r)


def event_halves(values, epoch, n_epochs, use=None, half_window=0, total=False):
    """Per-epoch mean (or sum) of an event value from the odd-numbered and the even-numbered events.

    Events are numbered in the order given (time order). With ``half_window`` h the mean is taken
    over the epochs e - h .. e + h. Returns (odd, even, n_odd, n_even); a mean is NaN where its
    half has no event.
    """
    values, epoch = np.asarray(values, float), np.asarray(epoch, int)
    ok = np.isfinite(values) if use is None else (np.asarray(use, bool) & np.isfinite(values))
    parity = np.arange(len(values)) % 2
    kernel = np.ones(2 * half_window + 1)
    out = []
    for k in (0, 1):
        sel = ok & (parity == k)
        s = np.convolve(np.bincount(epoch[sel], weights=values[sel], minlength=n_epochs), kernel, "same")
        n = np.convolve(np.bincount(epoch[sel], minlength=n_epochs).astype(float), kernel, "same")
        n = np.round(n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((s if total else np.where(n > 0, s / n, np.nan), n))
    return out[0][0], out[1][0], out[0][1], out[1][1]
