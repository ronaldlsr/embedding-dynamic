"""Per-channel slow-wave detection by zero crossings.

Criteria of Massimini et al. 2004 (J Neurosci 24:6862), applied to each channel: a negative-going
zero crossing and the next positive-going zero crossing 0.3 to 1.0 s apart; a negative peak between
them below -80 uV; and a negative-to-positive peak-to-peak amplitude above 140 uV, the positive peak
being the maximum of the positive half-wave that follows. The signal must already be re-referenced
and band-limited (see DetectorSpec.band).
"""
from dataclasses import dataclass, replace

import numpy as np

FIELDS = ("t_peak", "t_down", "t_up", "neg", "p2p")


@dataclass(frozen=True)
class DetectorSpec:
    band: tuple = (0.5, 4.0)       # Hz, zero-phase band-pass applied before detection
    filter_order: int = 2          # Butterworth order per edge
    min_duration: float = 0.3      # s, between the two zero crossings
    max_duration: float = 1.0
    neg_peak: float = -80.0        # uV; the negative peak must lie below it
    p2p: float = 140.0             # uV; the peak-to-peak amplitude must exceed it
    span: float = 0.4              # s, cross-electrode matching span (events.match)

    def scaled(self, factor):
        """The same detector with both amplitude thresholds multiplied by ``factor``."""
        return replace(self, neg_peak=self.neg_peak * factor, p2p=self.p2p * factor)


def half_waves(x, fs, t0=0.0, spec=None):
    """Negative half-waves that are followed by a complete positive half-wave.

    Returns a dict of arrays: ``t_peak`` (time of the negative peak), ``t_down`` and ``t_up`` (the
    zero crossings, linearly interpolated), ``neg`` (negative peak value), ``p2p`` (following
    positive peak minus negative peak). Times are seconds, ``t0`` being the time of sample 0.
    With ``spec``, only half-waves meeting its duration and amplitude criteria are returned.
    """
    x = np.asarray(x, float)
    pos = x >= 0
    c = np.flatnonzero(pos[:-1] != pos[1:])           # sign changes between samples c and c + 1
    if c.size < 3:
        return {k: np.zeros(0) for k in FIELDS}
    starts = c + 1                                     # segment k is samples starts[k] .. c[k + 1]
    seg_min = np.minimum.reduceat(x, starts)[:-1]
    seg_max = np.maximum.reduceat(x, starts)[:-1]
    cross = c + x[c] / (x[c] - x[c + 1])               # fractional sample of each zero crossing
    k = np.flatnonzero(~pos[starts[:-2]])              # negative segments with a full positive one after
    out = {"t_down": t0 + cross[k] / fs, "t_up": t0 + cross[k + 1] / fs,
           "neg": seg_min[k], "p2p": seg_max[k + 1] - seg_min[k]}
    if spec is not None:
        keep = meets(out, spec)
        k, out = k[keep], {name: v[keep] for name, v in out.items()}
    arg = np.array([starts[i] + np.argmin(x[starts[i]: c[i + 1] + 1]) for i in k], dtype=float)
    out["t_peak"] = t0 + arg / fs
    return out


def meets(waves, spec):
    """Boolean mask: which half-waves meet the duration and amplitude criteria of ``spec``."""
    d = waves["t_up"] - waves["t_down"]
    return ((d >= spec.min_duration) & (d <= spec.max_duration)
            & (waves["neg"] < spec.neg_peak) & (waves["p2p"] > spec.p2p))


def detect(x, fs, spec, t0=0.0):
    """Slow waves in one band-limited channel."""
    return half_waves(x, fs, t0, spec)
