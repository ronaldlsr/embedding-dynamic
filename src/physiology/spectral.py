"""Filters, decimation and band power per epoch."""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(x, fs, lo, hi, order=2):
    """Zero-phase Butterworth band-pass (``order`` per edge, applied forwards and backwards)."""
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def lowpass_decimate(x, fs, cutoff, q, order=8):
    """Zero-phase low-pass at ``cutoff`` Hz, then every ``q``-th sample. Returns (y, fs / q)."""
    if cutoff >= fs / q / 2:
        raise ValueError("cutoff must lie below the new Nyquist frequency")
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)[..., ::q], fs / q


def epochs(x, fs, epoch_s, n_epochs=None):
    """View of x as (..., n_epochs, samples per epoch); a trailing part epoch is dropped."""
    n = int(round(epoch_s * fs))
    k = x.shape[-1] // n if n_epochs is None else n_epochs
    if k * n > x.shape[-1]:
        raise ValueError("signal shorter than the requested epochs")
    return x[..., : k * n].reshape(*x.shape[:-1], k, n)


def band_power(x, fs, bands, epoch_s, n_epochs=None):
    """Power (signal units squared) of each epoch within each band.

    ``bands`` is a list of (lo, hi). Hann-windowed periodogram of the epoch, scaled so that a
    sinusoid of amplitude A inside a band contributes A**2 / 2. Returns (len(bands), ..., n_epochs).
    """
    e = epochs(np.asarray(x), fs, epoch_s, n_epochs)
    n = e.shape[-1]
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft((e - e.mean(-1, keepdims=True)) * w, axis=-1)) ** 2
    spec *= 2.0 / (n * (w ** 2).sum())
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return np.stack([spec[..., (f >= lo) & (f <= hi)].sum(-1) for lo, hi in bands])
