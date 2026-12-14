"""Channel-epoch artifact flags from four per-epoch measures.

The measures are computed on the re-referenced 100 Hz signal:
  peak   largest absolute value of the 0.5-4 Hz signal in the epoch, uV
  step   largest absolute difference between successive samples of the 0.5-30 Hz signal, uV
  broad  power in 0.5-30 Hz, uV^2
  fast   power in 20-30 Hz, uV^2
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArtifactRule:
    max_peak: float = 500.0        # uV
    max_step: float = 100.0        # uV between samples 10 ms apart
    min_sd: float = 0.5            # uV; below it the channel is flat in the epoch
    fast_mad: float = 5.0          # robust SDs of log fast power above the channel's reference median
    bad_channel_share: float = 0.2  # channel dropped for the night if flagged in more of its reference epochs


def robust_z(log_power, reference):
    """(log_power - median) / (1.4826 MAD), both taken over the ``reference`` epochs of each channel."""
    ref = np.where(reference[None, :], log_power, np.nan)
    med = np.nanmedian(ref, axis=1, keepdims=True)
    mad = 1.4826 * np.nanmedian(np.abs(ref - med), axis=1, keepdims=True)
    return (log_power - med) / np.maximum(mad, 1e-12)


def flags(peak, step, broad, fast, reference, rule):
    """Bool (channels, epochs): True where the channel-epoch is flagged.

    ``reference`` marks the epochs (bool, per epoch) that define each channel's usual level of fast
    activity: the scored NREM epochs.
    """
    with np.errstate(divide="ignore"):
        z = robust_z(np.log10(np.maximum(fast, 1e-30)), reference)
    return ((peak > rule.max_peak) | (step > rule.max_step) | (np.sqrt(broad) < rule.min_sd)
            | (z > rule.fast_mad) | ~np.isfinite(peak))


def bad_channels(flagged, reference, rule):
    """Bool per channel: flagged in more than ``bad_channel_share`` of the reference epochs."""
    return flagged[:, reference].mean(1) > rule.bad_channel_share
