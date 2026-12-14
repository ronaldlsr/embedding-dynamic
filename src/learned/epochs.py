"""Learned readouts per 30 s scoring epoch: the mean of the six centre tokens inside the epoch."""
import numpy as np

from src.learned import support

TOKENS_PER_EPOCH = 6


def epoch_means(values, t_start, n_epochs, epoch_s=30.0):
    """Mean over the six tokens of each epoch, on the recording's epoch grid.

    ``values`` is (n_tok,) or (n_tok, k), token 0 starting ``t_start`` seconds into the recording;
    ``t_start`` must be a multiple of ``epoch_s``. Epoch e covers [e * epoch_s, (e + 1) * epoch_s).
    Returns (mean, support_start, support_end, valid), each with n_epochs rows. An epoch is valid
    only if all six of its tokens have a full context window; otherwise its values are NaN.
    """
    values = np.asarray(values, float)
    first = t_start / epoch_s
    if abs(first - round(first)) > 1e-9:
        raise ValueError("the embedded stretch does not start on an epoch boundary")
    first = int(round(first))
    n_tok = len(values)
    start, end, ok = support.centre_support(n_tok, t_start)
    ok = ok & np.isfinite(values.reshape(n_tok, -1)).all(1)
    mean = np.full((n_epochs,) + values.shape[1:], np.nan)
    s0, s1 = np.full(n_epochs, np.nan), np.full(n_epochs, np.nan)
    valid = np.zeros(n_epochs, bool)
    for e in range(first, min(n_epochs, first + n_tok // TOKENS_PER_EPOCH)):
        k = (e - first) * TOKENS_PER_EPOCH
        a, b, good = support.window_support(start, end, ok, k, TOKENS_PER_EPOCH)
        if good:
            mean[e], s0[e], s1[e], valid[e] = values[k:k + TOKENS_PER_EPOCH].mean(0), a, b, True
    return mean, s0, s1, valid
