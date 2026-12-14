import numpy as np

from src.learned import support


def test_centre_validity_matches_the_encoder_edges():
    # real-data/embed.py::embed_record fills centre[30 : 30 + n_tok - 59]
    n_tok = 200
    _, _, valid = support.centre_support(n_tok)
    expected = np.zeros(n_tok, bool)
    expected[30:30 + n_tok - 59] = True
    assert np.array_equal(valid, expected)


def test_centre_support_is_150_s_either_side_of_the_token_start():
    start, end, valid = support.centre_support(100, segment_start=1000.0)
    t = support.token_starts(100, segment_start=1000.0)
    assert np.allclose((t - start)[valid], 150.0)
    assert np.allclose((end - t)[valid], 150.0)
    assert np.isnan(start[~valid]).all() and np.isnan(end[~valid]).all()
    assert start[valid].min() == 1000.0          # never reaches before the segment
    assert end[valid].max() == 1000.0 + 100 * 5  # nor past its end


def test_centre_support_too_short_segment_has_no_valid_token():
    assert not support.centre_support(59)[2].any()
    assert support.centre_support(60)[2].sum() == 1


def test_chunk_support_covers_whole_chunks_only():
    start, end, valid = support.chunk_support(130, segment_start=10.0)
    assert valid.sum() == 120
    assert np.allclose(start[:60], 10.0) and np.allclose(end[:60], 310.0)
    assert np.allclose(start[60:120], 310.0) and np.allclose(end[60:120], 610.0)
    assert np.isnan(start[120:]).all()


def test_window_support_is_the_union_and_needs_every_token():
    start, end, valid = support.centre_support(200)
    a, b, ok = support.window_support(start, end, valid, first=60, n=6)   # one 30 s epoch at 300 s
    assert ok and a == 150.0 and b == 475.0
    assert not support.window_support(start, end, valid, first=26, n=6)[2]
    assert not support.window_support(start, end, valid, first=198, n=6)[2]


def test_overlaps_uses_half_open_intervals():
    assert support.overlaps(0, 10, 9, 20)
    assert not support.overlaps(0, 10, 10, 20)


def test_embargo_requires_support_to_end_before_the_target():
    start, end, valid = support.centre_support(200)
    target_start, target_end = 600.0, 630.0
    ok = support.embargo(target_start, target_end, end) & valid
    # the last admissible token starts 150 s before the target
    assert np.flatnonzero(ok).max() == int((target_start - 150.0) / 5.0)
