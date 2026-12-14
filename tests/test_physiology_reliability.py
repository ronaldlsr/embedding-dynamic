import numpy as np

from src.physiology import reliability as rel


def simulate(n_epochs, events_per_epoch, sd_epoch, sd_event, seed=0):
    """Event values = epoch effect + event noise; returns (values, epoch) in time order."""
    rng = np.random.default_rng(seed)
    epoch = np.repeat(np.arange(n_epochs), events_per_epoch)
    values = np.repeat(rng.normal(0, sd_epoch, n_epochs), events_per_epoch) + rng.normal(0, sd_event, len(epoch))
    return values, epoch


def test_planted_epoch_signal_is_recovered():
    # reliability of a mean of n events: n rho / (1 + (n - 1) rho), rho = share of variance between epochs
    n, rho = 8, 0.2
    v, e = simulate(4000, n, np.sqrt(rho), np.sqrt(1 - rho))
    odd, even, n_odd, n_even = rel.event_halves(v, e, 4000)
    assert np.all(n_odd == 4) and np.all(n_even == 4)
    _, sb = rel.split_half(odd, even)
    assert abs(sb - n * rho / (1 + (n - 1) * rho)) < 0.03


def test_no_epoch_signal_gives_no_reliability_even_with_wide_windows():
    v, e = simulate(3000, 5, 0.0, 1.0, seed=1)
    for half in (0, 2, 5):
        odd, even, _, _ = rel.event_halves(v, e, 3000, half_window=half)
        assert abs(rel.split_half(odd, even)[1]) < 0.12


def test_slow_signal_becomes_reliable_when_the_window_widens():
    rng = np.random.default_rng(2)
    n_ep = 3000
    slow = np.convolve(rng.normal(size=n_ep + 200), np.ones(60) / np.sqrt(60), "same")[100:-100]
    epoch = np.repeat(np.arange(n_ep), 2)
    v = 0.3 * slow[epoch] + rng.normal(size=len(epoch))
    r = [rel.split_half(*rel.event_halves(v, epoch, n_ep, half_window=h)[:2])[1] for h in (0, 5)]
    assert r[0] < 0.25 and r[1] > 0.6


def test_group_means_are_removed():
    rng = np.random.default_rng(3)
    g = np.repeat([0, 1], 500)
    a, b = 5.0 * g + rng.normal(size=1000), 5.0 * g + rng.normal(size=1000)
    assert rel.split_half(a, b)[0] > 0.8                       # the group difference alone
    assert abs(rel.split_half(a, b, g)[0]) < 0.1


def test_halves_alternate_in_time_order_and_can_be_summed():
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    e = np.array([0, 0, 0, 1, 1])
    odd, even, n_odd, n_even = rel.event_halves(v, e, 3)
    assert odd[:2].tolist() == [2.0, 5.0] and even[:2].tolist() == [2.0, 4.0]
    assert np.isnan(odd[2]) and n_odd.tolist() == [2, 1, 0] and n_even.tolist() == [1, 1, 0]
    total = rel.event_halves(v, e, 3, total=True)
    assert total[0].tolist() == [4.0, 5.0, 0.0] and total[1].tolist() == [2.0, 4.0, 0.0]
    assert np.isclose(rel.spearman_brown(0.5), 2 / 3)
