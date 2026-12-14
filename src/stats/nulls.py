"""Nulls that keep the temporal structure of the learned series.

Both act on whole-night series indexed by epoch (NaN where the series is undefined) and return
series of the same shape. Rows that become NaN are dropped by the caller for that draw.
"""
import numpy as np


def circular_shift(series, min_shift, rng):
    """Shift a night's series (epochs on axis 0) by a random offset, wrapping around.

    The offset is uniform on [min_shift, n - min_shift]. A night shorter than 2 * min_shift is
    shifted by half its length.
    """
    n = len(series)
    k = n // 2 if n < 2 * min_shift else int(rng.integers(min_shift, n - min_shift + 1))
    return np.roll(series, k, axis=0)


def derangement(n, rng):
    """A random permutation of range(n) with no fixed point."""
    if n < 2:
        raise ValueError("need at least two nights")
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def swap(series, onset, donor_series, donor_onset):
    """A donor night's series placed on this night's epochs, aligned at sleep onset.

    Epoch e of this night receives the donor's value at donor_onset + (e - onset); NaN where the
    donor has no such epoch.
    """
    n = len(series)
    src = donor_onset + (np.arange(n) - onset)
    ok = (src >= 0) & (src < len(donor_series))
    out = np.full(np.shape(series), np.nan)
    out[ok] = np.asarray(donor_series, float)[src[ok]]
    return out
