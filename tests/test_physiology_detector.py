import numpy as np

from src.physiology import spectral
from src.physiology.slow_waves import DetectorSpec, detect, half_waves

FS = 100.0
SPEC = DetectorSpec()


def planted(n_s, times, neg=-120.0, pos=90.0, half=0.5, seed=0, noise=3.0):
    """Coloured noise with slow waves: a negative half-sine of ``half`` s, then a positive one."""
    rng = np.random.default_rng(seed)
    n = int(n_s * FS)
    x = spectral.bandpass(rng.normal(0, 1, n), FS, 0.5, 4.0)
    x *= noise / x.std()
    k = int(half * FS)
    shape = np.concatenate([neg * np.sin(np.pi * np.arange(k) / k), pos * np.sin(np.pi * np.arange(k) / k)])
    for t in times:
        i = int(t * FS)
        x[i:i + 2 * k] = shape
    return x


def test_planted_waves_are_recovered_and_noise_alone_gives_none():
    times = np.arange(10.0, 290.0, 7.0)
    x = planted(300, times)
    found = detect(x, FS, SPEC)
    assert len(found["t_peak"]) == len(times)
    assert np.allclose(found["t_peak"], times + 0.25, atol=0.02)      # peak in the middle of the half-wave
    assert np.allclose(found["neg"], -120.0, atol=0.5)
    assert np.allclose(found["p2p"], 210.0, atol=1.0)
    assert np.allclose(found["t_up"] - found["t_down"], 0.5, atol=0.03)
    assert len(detect(planted(300, []), FS, SPEC)["t_peak"]) == 0


def test_each_threshold_accepts_just_inside_and_rejects_just_outside():
    def count(**kw):
        return len(detect(planted(60, [20.0], noise=0.5, **kw), FS, SPEC)["t_peak"])

    assert count(neg=-81.0, pos=80.0) == 1 and count(neg=-79.0, pos=80.0) == 0          # negative peak
    assert count(neg=-90.0, pos=51.0) == 1 and count(neg=-90.0, pos=49.0) == 0          # peak to peak
    assert count(half=0.32) == 1 and count(half=0.28) == 0                              # shortest
    assert count(half=0.98) == 1 and count(half=1.04) == 0                              # longest


def test_thresholds_scale_together():
    x = planted(60, [20.0], neg=-90.0, pos=70.0, noise=0.5)
    assert len(detect(x, FS, SPEC)["t_peak"]) == 1
    assert len(detect(x, FS, SPEC.scaled(1.2))["t_peak"]) == 0        # needs -96 and 168
    assert len(detect(x, FS, SPEC.scaled(0.8))["t_peak"]) == 1


def test_detection_does_not_depend_on_where_the_array_starts():
    times = np.arange(10.0, 290.0, 7.0)
    x = planted(300, times, seed=3)
    whole = detect(x, FS, SPEC)
    cut = int(33.3 * FS)
    part = detect(x[cut:], FS, SPEC, t0=cut / FS)
    later = whole["t_peak"] > cut / FS + 2
    assert np.allclose(part["t_peak"], whole["t_peak"][later])
    assert np.allclose(part["p2p"], whole["p2p"][later])


def test_half_waves_need_a_following_positive_half_wave():
    t = np.arange(0, 3.0, 1 / FS)
    x = -np.sin(2 * np.pi * 1.0 * t + 1e-3)
    # negative half-waves at 0-0.5 s (no crossing before it), 1-1.5 s, and 2-2.5 s (the positive
    # half-wave after it runs off the end): only the middle one is complete
    w = half_waves(x, FS)
    assert len(w["t_peak"]) == 1
    assert abs(w["t_peak"][0] - 1.25) < 0.011 and abs(w["p2p"][0] - 2.0) < 1e-3


def test_band_power_of_a_sinusoid_is_half_its_squared_amplitude():
    t = np.arange(0, 90.0, 1 / FS)
    x = 30.0 * np.sin(2 * np.pi * 2.0 * t) + 5.0 * np.sin(2 * np.pi * 25.0 * t)
    p = spectral.band_power(x, FS, [(0.5, 4.0), (20.0, 30.0), (8.0, 12.0)], 30.0)
    assert p.shape == (3, 3)
    assert np.allclose(p[0], 450.0, rtol=1e-3)
    assert np.allclose(p[1], 12.5, rtol=1e-3)
    assert np.all(p[2] < 1e-6)


def test_decimation_keeps_a_slow_wave_and_removes_line_noise():
    fs = 1000.0
    t = np.arange(0, 60.0, 1 / fs)
    slow = 75.0 * np.sin(2 * np.pi * 1.0 * t)
    y, fs2 = spectral.lowpass_decimate(slow + 200.0 * np.sin(2 * np.pi * 60.0 * t), fs, 30.0, 10)
    assert fs2 == 100.0
    inner = slice(500, -500)
    assert np.abs(y[inner] - slow[::10][inner]).max() < 0.05
