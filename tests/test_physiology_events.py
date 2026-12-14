import numpy as np

from src.physiology import artifacts, events, reference, weights


def ring(n=12, z=0.3):
    a = 2 * np.pi * np.arange(n) / n
    return np.c_[np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), np.full(n, z)]


def make(det, n_channels=4, span=0.4):
    """det: list of (channel, t_peak, neg, p2p)."""
    ch, t, ng, pp = (np.array(v) for v in zip(*det))
    return events.match(ch, t, ng, pp, n_channels, span)


def test_participation_is_the_weight_share_of_the_planted_subset():
    w = np.array([0.1, 0.2, 0.3, 0.4])
    ev = make([(0, 10.00, -90, 150), (2, 10.10, -100, 160)])
    valid = np.ones((2, 4), bool)
    tab = events.epoch_table(ev, valid, w, 30.0, 2)
    assert tab["n_events"].tolist() == [1, 0]
    assert np.isclose(tab["q_w"][0], 0.4)                 # electrodes 0 and 2: 0.1 + 0.3
    assert np.isnan(tab["q_w"][1])                        # no event: missing, not zero
    assert np.isclose(tab["amplitude"][0], 155.0)


def test_invalid_electrodes_leave_the_denominator_and_poor_epochs_are_missing():
    w = np.array([0.1, 0.2, 0.3, 0.4])
    ev = make([(0, 10.0, -90, 150), (2, 10.1, -100, 160), (0, 40.0, -90, 150)])
    valid = np.array([[True, True, True, False],          # epoch 0: electrode 3 invalid, valid weight 0.6
                      [True, True, True, True]])
    tab = events.epoch_table(ev, valid, w, 30.0, 2, min_valid_weight=0.5)
    assert np.isclose(tab["q_w"][0], 0.4 / 0.6)
    assert np.isclose(tab["q_w"][1], 0.1)
    strict = events.epoch_table(ev, valid, w, 30.0, 2, min_valid_weight=0.8)
    assert np.isnan(strict["q_w"][0]) and strict["n_events"][0] == -1
    assert np.isclose(strict["q_w"][1], 0.1)


def test_a_member_on_an_invalid_electrode_does_not_count():
    w = np.full(4, 0.25)
    ev = make([(0, 10.0, -90, 150), (3, 10.1, -100, 160), (3, 20.0, -100, 160)])
    valid = np.array([[True, True, True, False]])
    tab = events.epoch_table(ev, valid, w, 30.0, 1, min_valid_weight=0.5)
    assert tab["n_events"][0] == 1                        # the event at 20 s has no valid member
    assert np.isclose(tab["q_w"][0], 1 / 3)


def test_matching_span_merges_and_separates_exactly_as_stated():
    ev = make([(0, 10.00, -90, 150), (1, 10.40, -90, 150), (2, 10.41, -90, 150), (3, 10.80, -90, 150)])
    assert len(ev.time) == 2                              # 10.40 joins the first event, 10.41 opens the next
    assert ev.member[0].tolist() == [True, True, False, False]
    assert ev.member[1].tolist() == [False, False, True, True]
    assert np.isclose(ev.time[0], 10.2)


def test_one_detection_per_channel_per_event_keeps_the_deepest():
    ev = make([(0, 10.0, -90, 150), (0, 10.3, -130, 200), (1, 10.1, -95, 155)])
    assert len(ev.time) == 1 and ev.member[0].tolist() == [True, True, False, False]
    assert ev.p2p[0, 0] == 200 and np.isclose(ev.time[0], 10.2)


def test_odd_and_even_events_split_an_epoch():
    w = np.full(4, 0.25)
    det = [(0, 1.0, -90, 150), (0, 5.0, -90, 150), (1, 5.1, -90, 150), (0, 9.0, -90, 150), (1, 9.1, -90, 150),
           (2, 9.2, -90, 150)]
    tab = events.epoch_table(make(det), np.ones((1, 4), bool), w, 30.0, 1)
    assert tab["n_events"][0] == 3
    assert np.isclose(tab["q_odd"][0], (0.25 + 0.75) / 2) and np.isclose(tab["q_even"][0], 0.5)
    assert np.isclose(tab["q_w"][0], (0.25 + 0.5 + 0.75) / 3)


def test_minimum_members_removes_small_events():
    w = np.full(4, 0.25)
    det = [(0, 1.0, -90, 150), (0, 5.0, -90, 150), (1, 5.1, -90, 150), (2, 5.2, -90, 150)]
    tab = events.epoch_table(make(det), np.ones((1, 4), bool), w, 30.0, 1, min_members=3)
    assert tab["n_events"][0] == 1 and np.isclose(tab["q_w"][0], 0.75)


def test_no_detection_at_all():
    ev = events.match(np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0), 4, 0.4)
    tab = events.epoch_table(ev, np.ones((3, 4), bool), np.full(4, 0.25), 30.0, 3)
    assert tab["n_events"].tolist() == [0, 0, 0] and np.isnan(tab["q_w"]).all()


def test_weights_are_positive_sum_to_one_and_respect_symmetry():
    xyz = np.r_[ring(12, 0.3), ring(6, 0.8), [[0, 0, 1.0]]] * 9.0 + np.array([0.5, -0.2, 3.0])
    w = weights.spherical_weights(xyz)
    assert np.all(w > 0) and np.isclose(w.sum(), 1.0)
    # every second electrode of the outer ring lies under one of the inner ring
    assert np.allclose(w[0:12:2], w[0]) and np.allclose(w[1:12:2], w[1]) and np.allclose(w[12:18], w[12])


def test_weights_clip_the_cells_that_reach_over_the_uncovered_sphere():
    xyz = np.r_[ring(4, -0.1), ring(12, 0.6), ring(8, 0.9), [[0, 0, 1.0]]]
    loose = weights.spherical_weights(xyz, clip=1e9)
    assert loose.max() / np.median(loose) > 4.0
    area = loose / np.median(loose)                       # in units of the median cell
    expected = np.minimum(area, 2.0)
    assert np.allclose(weights.spherical_weights(xyz, clip=2.0), expected / expected.sum())


def test_sphere_fit_recovers_centre_and_radius():
    xyz = np.r_[ring(12, 0.3), ring(6, 0.8), ring(5, -0.2)] * 9.0 + np.array([0.5, -0.2, 3.0])
    centre, radius = weights.fit_sphere(xyz)
    assert np.allclose(centre, [0.5, -0.2, 3.0]) and np.isclose(radius, 9.0)


def test_halves_are_balanced_and_neighbours_are_split():
    xyz = ring(12, 0.3)
    half = weights.interleaved_halves(xyz)
    assert sorted(np.bincount(half).tolist()) == [6, 6]
    assert half[0] != half[1]


def test_regions_from_labels():
    names = ["Fp1", "AF3", "F11", "SO1", "FC3", "Cz", "CP5", "FT9", "T3", "TP7", "Zy1", "P11", "PO7", "Oz",
             "F3-Ref"]
    assert weights.regions(names) == ["frontal"] * 4 + ["central"] * 3 + ["temporal"] * 4 + \
        ["parietal", "occipital", "occipital", "frontal"]


def test_rereferencing():
    rng = np.random.default_rng(0)
    source, ref = rng.normal(size=(5, 100)), rng.normal(size=100)
    stored = source - ref                                  # any common recording reference cancels
    out = reference.to_channels(stored, [3, 4])
    assert np.allclose(out, source - source[[3, 4]].mean(0))
    assert np.allclose(reference.to_average(stored).mean(0), 0.0)
    assert np.allclose(reference.bipolar(stored, 0, 1), source[0] - source[1])


def test_artifact_flags():
    rule = artifacts.ArtifactRule()
    n_ch, n_ep = 3, 40
    rng = np.random.default_rng(0)
    peak = np.full((n_ch, n_ep), 60.0)
    step = np.full((n_ch, n_ep), 10.0)
    broad = np.full((n_ch, n_ep), 100.0)
    fast = 10 ** rng.normal(0.0, 0.1, (n_ch, n_ep))
    ref = np.ones(n_ep, bool)
    assert not artifacts.flags(peak, step, broad, fast, ref, rule).any()
    peak[0, 1], step[0, 2], broad[0, 3], fast[0, 4] = 501.0, 101.0, 0.2, 1000.0
    assert np.flatnonzero(artifacts.flags(peak, step, broad, fast, ref, rule)[0]).tolist() == [1, 2, 3, 4]
    flagged = np.zeros((n_ch, n_ep), bool)
    flagged[1, :9] = True                                   # 22.5% of the reference epochs
    flagged[2, :8] = True                                   # 20%: not more than the share
    assert artifacts.bad_channels(flagged, ref, rule).tolist() == [False, True, False]


def test_kept_events_carry_their_time_and_amplitude():
    w = np.full(4, 0.25)
    ev = make([(0, 10.0, -90, 150), (3, 10.1, -100, 170), (3, 20.0, -100, 160), (1, 40.0, -90, 180)])
    valid = np.array([[True, True, True, False], [True, True, True, True]])
    tab = events.epoch_table(ev, valid, w, 30.0, 2, min_valid_weight=0.5)
    assert tab["event_time"].tolist() == [10.05, 40.0]          # the event at 20 s has no valid member
    assert tab["event_amplitude"].tolist() == [150.0, 180.0]    # electrode 3 does not count in epoch 0
    assert tab["event_epoch"].tolist() == [0, 1]
