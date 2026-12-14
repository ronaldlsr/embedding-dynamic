"""Spatial weights, regions and electrode halves, from electrode positions and names only."""
import re

import numpy as np
from scipy.spatial import SphericalVoronoi

REGIONS = ("frontal", "central", "temporal", "parietal", "occipital")
_PREFIX = (("FP", "frontal"), ("AF", "frontal"), ("SO", "frontal"), ("FT", "temporal"), ("FC", "central"),
           ("F", "frontal"), ("CP", "central"), ("C", "central"), ("TP", "temporal"), ("T", "temporal"),
           ("ZY", "temporal"), ("PO", "occipital"), ("P", "parietal"), ("O", "occipital"))


def fit_sphere(xyz):
    """Centre and radius of the least-squares sphere through the points."""
    xyz = np.asarray(xyz, float)
    a = np.c_[2 * xyz, np.ones(len(xyz))]
    sol, *_ = np.linalg.lstsq(a, (xyz ** 2).sum(1), rcond=None)
    centre = sol[:3]
    return centre, float(np.sqrt(sol[3] + centre @ centre))


def spherical_weights(xyz, clip=2.0):
    """Weight of each electrode: area of its Voronoi cell on the fitted sphere.

    Cells of the lowest electrodes extend over the uncovered part of the sphere, so areas are
    clipped at ``clip`` times the median before normalising to sum to one.
    """
    xyz = np.asarray(xyz, float)
    centre, _ = fit_sphere(xyz)
    unit = xyz - centre
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    area = SphericalVoronoi(unit, radius=1.0).calculate_areas()
    area = np.minimum(area, clip * np.median(area))
    return area / area.sum()


def regions(names, xyz=None):
    """Region of each electrode from its label (10-10 letters; T3..T6 are the old temporal names)."""
    del xyz
    out = []
    for name in names:
        key = re.sub(r"-REF$", "", name.strip().upper())
        hit = next((r for p, r in _PREFIX if key.startswith(p)), None)
        if hit is None:
            raise ValueError(f"no region for electrode {name!r}")
        out.append(hit)
    return out


def interleaved_halves(xyz):
    """Split electrodes into two spatially interleaved halves (0 or 1 per electrode).

    Electrodes are paired with their nearest unpaired neighbour, taking them in file order; the two
    members of a pair go to different halves, and the half that receives the first member alternates.
    """
    xyz = np.asarray(xyz, float)
    half = np.full(len(xyz), -1)
    first = 0
    for i in range(len(xyz)):
        if half[i] >= 0:
            continue
        half[i] = first
        free = np.flatnonzero(half < 0)
        if free.size:
            j = free[np.argmin(np.linalg.norm(xyz[free] - xyz[i], axis=1))]
            half[j] = 1 - first
        first = 1 - first
    return half
