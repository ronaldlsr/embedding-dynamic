"""Which stretch of signal each learned readout depends on.

A token is 5 s of signal. The encoder contextualises tokens in windows of 60, so a readout at one
token depends on signal well outside that token:

  centre  window slid by one token, value kept at window index 30:
          token k depends on tokens k-30 .. k+29, that is 150 s before its start to 150 s after it.
  chunk   non-overlapping windows from the segment start: token k depends on the whole chunk k // 60.

Times are seconds from the start of the recording. ``segment_start`` is where the embedded stretch
begins. Two further dependencies are not local and are not expressed here: the per-channel z-score
over the embedded stretch, and the record mean subtracted by a night-centred ruler. Both use the
whole stretch, so no readout is causal.
"""
import numpy as np

TOKEN_S = 5.0
WIN = 60
CENTRE = 30


def token_starts(n_tok, segment_start=0.0):
    return segment_start + TOKEN_S * np.arange(n_tok)


def centre_support(n_tok, segment_start=0.0):
    """(start, end, valid) of the signal behind the centre readout of each token."""
    k = np.arange(n_tok)
    valid = (k >= CENTRE) & (k <= n_tok - (WIN - CENTRE))
    start = segment_start + TOKEN_S * (k - CENTRE)
    end = segment_start + TOKEN_S * (k + WIN - CENTRE)
    return _mask(start, valid), _mask(end, valid), valid


def chunk_support(n_tok, segment_start=0.0):
    """(start, end, valid) of the signal behind the chunk readout of each token."""
    k = np.arange(n_tok)
    j = k // WIN
    valid = k < (n_tok // WIN) * WIN
    start = segment_start + TOKEN_S * WIN * j
    return _mask(start, valid), _mask(start + TOKEN_S * WIN, valid), valid


def window_support(start, end, valid, first, n):
    """Support of a mean over tokens first .. first+n-1: the union of their supports.

    Valid only if every token in the window is valid.
    """
    sl = slice(first, first + n)
    if first < 0 or first + n > len(valid) or not valid[sl].all():
        return np.nan, np.nan, False
    return float(start[sl].min()), float(end[sl].max()), True


def overlaps(a_start, a_end, b_start, b_end):
    """True where the half-open intervals [a_start, a_end) and [b_start, b_end) share signal."""
    return (np.asarray(a_start) < np.asarray(b_end)) & (np.asarray(b_start) < np.asarray(a_end))


def embargo(target_start, target_end, support_end):
    """True where a readout's support ends at or before the target interval begins.

    Only such readouts could be called prospective for the target, and only with respect to the
    local window: the whole-stretch steps named in the module docstring still apply.
    """
    del target_end
    return np.asarray(support_end) <= np.asarray(target_start)


def _mask(x, valid):
    out = x.astype(float)
    out[~valid] = np.nan
    return out
