"""
kspace.py -- High-symmetry paths and uniform meshes in the Brillouin zone.

Physics summary
---------------
Bands are conventionally displayed along straight segments joining the high-
symmetry points of the BZ (Gamma, X, M, K, L, ...). These points and lines are
special because their *little group* (the point operations R with R k = k + G)
is larger than for a generic k: this is where group theory predicts
degeneracies and selection rules (Temas 7-8 of the notes).

For integrals over the BZ (density of states, electron counting) we use a
uniform Monkhorst-Pack-type mesh

    k = sum_j (m_j + 1/2 * shift) / N_j  b_j ,   m_j = 0, ..., N_j - 1 ,

which is the discrete version of the Born-von Karman quantisation
theta_j = 2 pi n_j / N_j of Sec. 1.3: a finite crystal of N = N_1 N_2 N_3 cells
has exactly N allowed k-points in the BZ.

Data-type choices
-----------------
* Points are given in *reduced* coordinates (fractions of b_j), which is the
  language of crystallographic tables (Bilbao Crystallographic Server, seekpath),
  and converted to Cartesian (1/Angstrom) internally.
* A path is returned as three arrays: Cartesian k-points (N_k, 3), the
  cumulative path length (N_k,) used as the horizontal axis of band plots, and
  the tick positions/labels of the vertices.
"""

from __future__ import annotations

from itertools import product
from typing import Mapping, Sequence

import numpy as np

from .lattice import Crystal


def k_path(crystal: Crystal, points: Mapping[str, Sequence[float]], path: Sequence[str],
           n_per_inv_angstrom: float = 120.0, min_points: int = 12):
    """Piecewise-linear path through labelled high-symmetry points.

    The number of samples on each segment is proportional to its length, so
    that the slope of eps(k) is not visually distorted.

    Returns
    -------
    kcart : (N_k, 3) array of Cartesian k-points
    kdist : (N_k,) cumulative distance along the path
    ticks : list of (distance, label)
    """
    kcart, kdist, ticks = [], [], []
    s0 = 0.0
    for a, b in zip(path[:-1], path[1:]):
        ka = crystal.frac_to_cart_k(points[a])
        kb = crystal.frac_to_cart_k(points[b])
        L = np.linalg.norm(kb - ka)
        npts = max(min_points, int(np.ceil(L * n_per_inv_angstrom)))
        t = np.linspace(0.0, 1.0, npts, endpoint=False)
        if not ticks:
            ticks.append((s0, a))
        for ti in t:
            kcart.append(ka + ti * (kb - ka))
            kdist.append(s0 + ti * L)
        s0 += L
        ticks.append((s0, b))
    kcart.append(crystal.frac_to_cart_k(points[path[-1]]))
    kdist.append(s0)
    return np.array(kcart), np.array(kdist), ticks


def cart_units_to_frac(crystal: Crystal, k_cart_2pi_over_a, a: float) -> np.ndarray:
    """Convert a k-point given in Cartesian units of 2 pi / a (the usual way of
    quoting cubic high-symmetry points, e.g. X = (0, 0, 1) for FCC) into
    reduced coordinates x_j = k . a_j / (2 pi)."""
    k = np.asarray(k_cart_2pi_over_a, float) * 2 * np.pi / a
    return crystal.lattice_vectors @ k / (2 * np.pi)


def uniform_mesh(crystal: Crystal, n: int | Sequence[int], shift: bool = False) -> np.ndarray:
    """Uniform (Monkhorst-Pack-like) mesh of Cartesian k-points covering one PUC
    of reciprocal space. Every point carries weight 1/N_k."""
    d = crystal.dim
    ns = [n] * d if isinstance(n, int) else list(n)
    grids = [(np.arange(N) + (0.5 if shift else 0.0)) / N for N in ns]
    frac = np.array(list(product(*grids)))
    return frac @ crystal.reciprocal_vectors()


# ---------------------------------------------------------------------------
# Standard high-symmetry points (reduced coordinates)
# ---------------------------------------------------------------------------
POINTS_CHAIN = {"Γ": [0.0], "X": [0.5]}
POINTS_SQUARE = {"Γ": [0, 0], "X": [0.5, 0], "M": [0.5, 0.5]}
# Honeycomb with a1=a(-√3/2,3/2), a2=a(√3/2,3/2): K = (1/3)(b1 + 2 b2)?  We take
# K = (1/3, 2/3) and M = (1/2, 1/2); both are verified numerically in the tests
# (|f(K)| = 0 for graphene, and K is a BZ corner).
POINTS_HONEYCOMB = {"Γ": [0, 0], "M": [0.5, 0.5], "K": [1 / 3, 2 / 3], "K'": [2 / 3, 1 / 3]}
# FCC (diamond) in the basis b1, b2, b3 conjugate to a1=a/2(0,1,1), a2=a/2(1,0,1), a3=a/2(1,1,0).
POINTS_FCC = {
    "Γ": [0, 0, 0],
    "X": [0.5, 0.5, 0.0],     # = (2pi/a)(0,0,1)
    "L": [0.5, 0.5, 0.5],     # = (2pi/a)(1/2,1/2,1/2)
    "W": [0.5, 0.75, 0.25],   # = (2pi/a)(1/2,0,1)
    "K": [0.375, 0.75, 0.375],  # = (2pi/a)(3/4,3/4,0)
    "U": [0.625, 0.625, 0.25],
}

# Cubic Bravais lattices, high-symmetry points in Cartesian units of 2 pi / a
POINTS_CUBIC_CART = {
    "sc": {"Γ": [0, 0, 0], "X": [0, 0, 0.5], "M": [0.5, 0.5, 0], "R": [0.5, 0.5, 0.5]},
    "bcc": {"Γ": [0, 0, 0], "H": [0, 0, 1], "N": [0.5, 0.5, 0], "P": [0.5, 0.5, 0.5]},
    "fcc": {"Γ": [0, 0, 0], "X": [0, 0, 1], "L": [0.5, 0.5, 0.5], "W": [0.5, 0, 1], "K": [0.75, 0.75, 0]},
}
