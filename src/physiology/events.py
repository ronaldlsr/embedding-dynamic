"""Cross-electrode matching of slow waves and spatial participation per event and per epoch.

    Q_e = sum_i w_i I_ie / sum_i w_i      over electrodes valid in the event's epoch
    Q_w = mean of Q_e over the N_w events of the epoch

An epoch without an event has Q_w missing, never zero.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Events:
    time: np.ndarray        # (n,) median negative-peak time of the member detections, seconds
    member: np.ndarray      # (n, channels) bool: channel has a qualifying detection in the event
    p2p: np.ndarray         # (n, channels) peak-to-peak amplitude of that detection, NaN elsewhere


def match(channel, t_peak, neg, p2p, n_channels, span):
    """Group per-channel detections into events.

    Detections are taken in order of negative-peak time. An event opens at the earliest detection
    not yet assigned and takes every detection whose peak lies within ``span`` seconds of that
    first peak (the bound included). If a channel has several detections in an event, the one with
    the most negative peak is kept and the others are discarded.
    """
    channel = np.asarray(channel, int)
    order = np.argsort(t_peak, kind="stable")
    t, ch, ng, pp = np.asarray(t_peak, float)[order], channel[order], np.asarray(neg, float)[order], \
        np.asarray(p2p, float)[order]
    times, member, amp = [], [], []
    i = 0
    while i < len(t):
        j = int(np.searchsorted(t, t[i] + span, side="right"))
        a = np.full(n_channels, np.nan)
        peak = np.full(n_channels, np.nan)
        best = np.full(n_channels, np.inf)
        for q in range(i, j):
            c = ch[q]
            if ng[q] < best[c]:
                best[c], a[c], peak[c] = ng[q], pp[q], t[q]
        times.append(float(np.nanmedian(peak)))
        member.append(np.isfinite(peak))
        amp.append(a)
        i = j
    if not times:
        return Events(np.zeros(0), np.zeros((0, n_channels), bool), np.zeros((0, n_channels)))
    return Events(np.array(times), np.array(member), np.array(amp))


def participation(member, valid, weights, subset=None):
    """Q_e per event. ``valid`` is (n, channels): electrodes valid in each event's epoch.

    ``subset`` restricts numerator and denominator to some electrodes. Events in which no valid
    electrode of the subset exists get NaN.
    """
    w = np.asarray(weights, float)
    if subset is not None:
        w = np.where(subset, w, 0.0)
    den = valid @ w
    num = (member & valid) @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def epoch_mean(values, epoch, n_epochs, which=None):
    """Mean of a per-event value within each epoch, NaN where the epoch has none.

    ``which`` selects events (bool). Returns (mean, count).
    """
    values, epoch = np.asarray(values, float), np.asarray(epoch, int)
    ok = np.isfinite(values) & (epoch >= 0) & (epoch < n_epochs)
    if which is not None:
        ok &= which
    count = np.bincount(epoch[ok], minlength=n_epochs)
    total = np.bincount(epoch[ok], weights=values[ok], minlength=n_epochs)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan), count


def epoch_table(events, valid, weights, epoch_s, n_epochs, t0=0.0, min_valid_weight=0.8, min_members=1):
    """Per-epoch slow-wave quantities.

    ``valid`` is (n_epochs, channels) bool. The caller should already have removed detections on
    invalid channel-epochs before matching; here a member that is invalid in the event's epoch does
    not count, and an event with fewer than ``min_members`` members is dropped. An epoch whose
    valid weight is below ``min_valid_weight`` is ineligible: every quantity is NaN, the count -1.

    Returns a dict of (n_epochs,) arrays: valid_weight, n_events, q_w, q_odd, q_even (Q_w from
    every second kept event of the night, numbered in time order), amplitude (mean over events of the median peak-to-peak
    amplitude of the members); and per kept event: event_epoch, event_q, event_member, event_valid,
    event_time, event_amplitude.
    """
    w = np.asarray(weights, float)
    w = w / w.sum()
    valid_weight = valid @ w
    eligible = valid_weight >= min_valid_weight
    epoch = np.floor((events.time - t0) / epoch_s).astype(int)
    inside = (epoch >= 0) & (epoch < n_epochs)
    epoch = np.where(inside, epoch, 0)
    v = valid[epoch]
    member = events.member & v
    keep = inside & eligible[epoch] & (member.sum(1) >= min_members)
    member, v, epoch, time = member[keep], v[keep], epoch[keep], events.time[keep]
    q = participation(member, v, w)
    amp = np.nanmedian(np.where(member, events.p2p[keep], np.nan), axis=1) if len(q) else np.zeros(0)
    rank = np.arange(len(q))          # kept events are in time order: every second one of the night
    q_w, n = epoch_mean(q, epoch, n_epochs)
    out = {
        "valid_weight": valid_weight,
        "n_events": np.where(eligible, n, -1),
        "q_w": np.where(eligible, q_w, np.nan),
        "q_odd": epoch_mean(q, epoch, n_epochs, rank % 2 == 0)[0],
        "q_even": epoch_mean(q, epoch, n_epochs, rank % 2 == 1)[0],
        "amplitude": epoch_mean(amp, epoch, n_epochs)[0],
        "event_epoch": epoch, "event_q": q, "event_member": member, "event_valid": v,
        "event_time": time, "event_amplitude": amp,
    }
    return out
