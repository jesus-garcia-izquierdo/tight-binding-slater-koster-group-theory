"""
slater_koster.py -- Two-centre Slater-Koster (SK) hopping integrals for s, p, d
(and s*) orbitals, obtained by *rotating* the bond-frame integrals.

Physics summary (Palacios notes, Chap. 4)
-----------------------------------------
In the two-centre approximation the matrix element

    E_{alpha beta}(d) = < phi_alpha(r) | H | phi_beta(r - d) >

depends only on the bond vector d = |d| (l, m, n). If the bond lies along +z,
the axial symmetry of the two-atom problem makes H diagonal in |m| (the
projection of the orbital angular momentum on the bond): this defines the few
SK parameters V_{ss sigma}, V_{sp sigma}, V_{pp sigma}, V_{pp pi},
V_{sd sigma}, V_{pd sigma}, V_{pd pi}, V_{dd sigma}, V_{dd pi}, V_{dd delta}
(Table 4.2 of the notes). For an arbitrary direction we rotate the orbitals:
if Q is any rotation with Q z = d/|d| and D(Q) the matrix representing Q on
the orbital basis,

    E(d) = D_a(Q)  E_bond  D_b(Q)^T .                                   (1)

This reproduces *all* entries of the SK table (Eq. 4.4-4.5 of the notes) with a
single, symmetry-based formula, and it is the same machinery that the group-
theory module uses to represent point-group operations on the orbitals.

Representation of a rotation on the orbitals
--------------------------------------------
An operation R (proper or improper, 3x3 orthogonal matrix) acts on functions
actively, (O_R f)(r) = f(R^{-1} r), and on a shell of real orbitals as

    O_R phi_mu(r) = phi_mu(R^{-1} r) = sum_alpha phi_alpha(r) D_{alpha mu}(R).

Because every real orbital is (radial part) x (homogeneous polynomial of degree
l), D(R) is found *numerically and exactly* by evaluating the polynomials at a
few random points and solving a tiny linear system. For p orbitals this gives
D(R) = R (they transform as the components of a polar vector).
"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from .lattice import ORBITAL_L, ORBITAL_SHELL

# ---------------------------------------------------------------------------
# Angular polynomials of the real orbitals (normalised up to a common factor
# per shell, so that the representation matrices come out orthogonal).
# ---------------------------------------------------------------------------
_SQ3 = np.sqrt(3.0)
ORBITAL_POLY: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "s": lambda r: np.ones(r.shape[0]),
    "s*": lambda r: np.ones(r.shape[0]),
    "px": lambda r: r[:, 0],
    "py": lambda r: r[:, 1],
    "pz": lambda r: r[:, 2],
    "dxy": lambda r: r[:, 0] * r[:, 1],
    "dyz": lambda r: r[:, 1] * r[:, 2],
    "dzx": lambda r: r[:, 2] * r[:, 0],
    "dx2-y2": lambda r: 0.5 * (r[:, 0] ** 2 - r[:, 1] ** 2),
    "d3z2-r2": lambda r: (3 * r[:, 2] ** 2 - np.sum(r ** 2, axis=1)) / (2 * _SQ3),
}

# Canonical ordering of the members of each shell (used for the bond frame).
SHELL_MEMBERS: dict[str, tuple[str, ...]] = {
    "s": ("s",), "s*": ("s*",),
    "p": ("px", "py", "pz"),
    "d": ("dxy", "dyz", "dzx", "dx2-y2", "d3z2-r2"),
}

# In the bond frame (bond along +z) each real orbital carries |m| and a parity
# label "c" (cos m*phi) or "s" (sin m*phi). Only orbitals with identical
# (|m|, c/s) couple: sigma (|m|=0), pi (|m|=1), delta (|m|=2).
BOND_FRAME_M: dict[str, tuple[int, str]] = {
    "s": (0, "c"), "s*": (0, "c"),
    "pz": (0, "c"), "px": (1, "c"), "py": (1, "s"),
    "d3z2-r2": (0, "c"), "dzx": (1, "c"), "dyz": (1, "s"),
    "dx2-y2": (2, "c"), "dxy": (2, "s"),
}
BOND_NAME = {0: "sigma", 1: "pi", 2: "delta"}

_RNG_POINTS = np.random.default_rng(12345).normal(size=(16, 3))  # fixed sample points


def orbital_representation(orbitals: Sequence[str], R: np.ndarray) -> np.ndarray:
    """Matrix D(R) of the operation R on an ordered list of orbitals.

    Parameters
    ----------
    orbitals : sequence of orbital names on ONE atom (any order; shells must
        be complete for the result to be a representation, e.g. all three p).
    R : (3, 3) orthogonal matrix (det = +1 proper, -1 improper).

    Returns
    -------
    D : (n, n) real array with  O_R phi_mu = sum_alpha phi_alpha D[alpha, mu].
    """
    orbitals = list(orbitals)
    n = len(orbitals)
    D = np.zeros((n, n))
    Rinv = np.linalg.inv(R)
    r = _RNG_POINTS
    r_rot = r @ Rinv.T  # rows are R^{-1} r_m
    # Group orbitals by shell: each shell is an invariant subspace.
    shells: dict[str, list[int]] = {}
    for idx, orb in enumerate(orbitals):
        shells.setdefault(ORBITAL_SHELL[orb], []).append(idx)
    for shell, idxs in shells.items():
        F = np.column_stack([ORBITAL_POLY[orbitals[i]](r) for i in idxs])        # phi_beta(r_m)
        T = np.column_stack([ORBITAL_POLY[orbitals[i]](r_rot) for i in idxs])    # phi_mu(R^-1 r_m)
        sol, *_ = np.linalg.lstsq(F, T, rcond=None)
        if np.max(np.abs(F @ sol - T)) > 1e-8:
            raise ValueError(f"Shell '{shell}' incomplete in {orbitals}: not invariant under R.")
        D[np.ix_(idxs, idxs)] = sol
    return D


def rotation_taking_z_to(direction: np.ndarray) -> np.ndarray:
    """A proper rotation Q with Q z_hat = direction/|direction|.

    Any such Q works in Eq. (1) because E_bond is invariant under rotations
    about the bond axis (it is diagonal in |m| with equal sigma/pi/delta
    entries for the two partners of each |m| > 0 pair).
    """
    n_hat = np.asarray(direction, float) / np.linalg.norm(direction)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, n_hat)
    s = np.linalg.norm(v)
    c = float(np.dot(z, n_hat))
    if s < 1e-12:  # parallel or antiparallel to z
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])  # C2 about x
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)  # Rodrigues formula


class SKParameters:
    """Container of SK two-centre integrals between two species.

    The dictionary keys are tuples (shell_a, shell_b, bond) with bond in
    {"sigma", "pi", "delta"}. The value is the integral

        V = < shell_a, m (on atom of species_a at the origin) | H |
              shell_b, m (on atom of species_b at +z) >

    for the *canonical* sign convention of Slater and Koster (e.g. V_{sp sigma}
    = <s|H|p_z(+z)>, Table 4.2 of the notes). Swapping the two orbitals
    reverses the bond, which multiplies the integral by (-1)^(l_a + l_b):
    that is how <p_z|H|s(+z)> = -V_{sp sigma} arises.

    Example (homonuclear, sp3 Si):
        SKParameters({("s","s","sigma"): -2.075, ("s","p","sigma"): 2.481,
                      ("p","p","sigma"): 2.716, ("p","p","pi"): -0.715})
    """

    def __init__(self, values: Mapping[tuple[str, str, str], float]):
        self.values = dict(values)

    def get(self, shell_a: str, shell_b: str, bond: str) -> float | None:
        return self.values.get((shell_a, shell_b, bond))


def _shell_l(shell: str) -> int:
    return {"s": 0, "s*": 0, "p": 1, "d": 2}[shell]


def bond_frame_matrix(orbs_a: Sequence[str], orbs_b: Sequence[str],
                      params_ab: SKParameters, params_ba: SKParameters | None = None) -> np.ndarray:
    """E_bond: hopping matrix for a bond along +z (Table 4.2 of the notes).

    params_ab holds integrals with shell_a on species a (origin) and shell_b on
    species b (+z); params_ba the reversed assignment (species b at the origin).
    For homonuclear bonds params_ba = params_ab.
    """
    params_ba = params_ab if params_ba is None else params_ba
    E = np.zeros((len(orbs_a), len(orbs_b)))
    for i, oa in enumerate(orbs_a):
        ma = BOND_FRAME_M[oa]
        sa = ORBITAL_SHELL[oa]
        for j, ob in enumerate(orbs_b):
            if BOND_FRAME_M[ob] != ma:
                continue  # different |m| (or cos/sin partner): zero by axial symmetry
            sb = ORBITAL_SHELL[ob]
            bond = BOND_NAME[ma[0]]
            val = params_ab.get(sa, sb, bond)
            if val is None:
                # Use the reversed bond: <a|H|b(+z)> = (-1)^(la+lb) <b|H|a(+z)>.
                rev = params_ba.get(sb, sa, bond)
                val = 0.0 if rev is None else (-1) ** (_shell_l(sa) + _shell_l(sb)) * rev
            # Partners with |m| > 0 and l_a, l_b both odd/even carry the same sign;
            # the overall (-1)^(la+lb) asymmetry is already contained in the
            # convention above. The pi integral is identical for the "c" and "s"
            # partners (rotation by 90 deg about z maps one onto the other).
            E[i, j] = val
    return E


def sk_block(orbs_a: Sequence[str], orbs_b: Sequence[str], d: np.ndarray,
             params_ab: SKParameters, params_ba: SKParameters | None = None) -> np.ndarray:
    """Hopping block <phi_alpha^a(r)|H|phi_beta^b(r - d)> in the laboratory frame.

    Implements Eq. (1): E(d) = D_a(Q) E_bond D_b(Q)^T with Q z_hat = d_hat.

    The rotation Q mixes all members of a shell, so the calculation is done on
    *complete* shells (e.g. px, py, pz even if only pz is requested) and the
    requested rows/columns are extracted at the end. This is exact: dropping
    orbitals from the basis is a projection performed after the two-centre
    integrals have been evaluated.
    """
    full_a, full_b = _complete_shells(orbs_a), _complete_shells(orbs_b)
    Q = rotation_taking_z_to(d)
    Da = orbital_representation(full_a, Q)
    Db = orbital_representation(full_b, Q)
    Eb = bond_frame_matrix(full_a, full_b, params_ab, params_ba)
    E = Da @ Eb @ Db.T
    ia = [full_a.index(o) for o in orbs_a]
    ib = [full_b.index(o) for o in orbs_b]
    return E[np.ix_(ia, ib)]


def _complete_shells(orbs: Sequence[str]) -> list[str]:
    """Ordered list containing every member of every shell present in `orbs`."""
    out: list[str] = []
    for o in orbs:
        for member in SHELL_MEMBERS[ORBITAL_SHELL[o]]:
            if member not in out:
                out.append(member)
    return out


# ---------------------------------------------------------------------------
# Closed-form SK expressions quoted in the notes (Eq. 4.4 and part of 4.5).
# They are NOT used to build Hamiltonians; they serve as an independent check
# of the rotation formula in the test-suite and in the documentation.
# ---------------------------------------------------------------------------

def sk_table_sp(l: float, m: float, n: float, Vsss: float, Vsps: float,
                Vpps: float, Vppp: float) -> dict[str, float]:
    """Eq. (4.4): the five independent sp integrals for direction cosines (l,m,n)."""
    return {
        "s,s": Vsss,
        "s,x": l * Vsps,
        "x,x": l ** 2 * Vpps + (1 - l ** 2) * Vppp,
        "x,y": l * m * (Vpps - Vppp),
        "x,z": l * n * (Vpps - Vppp),
    }


def sk_table_some_d(l: float, m: float, n: float, Vsds: float, Vpds: float, Vpdp: float,
                    Vdds: float, Vddp: float, Vddd: float) -> dict[str, float]:
    """A selection of Eq. (4.5) entries involving d orbitals."""
    s3 = np.sqrt(3.0)
    return {
        "s,xy": s3 * l * m * Vsds,
        "s,3z2-r2": (n ** 2 - (l ** 2 + m ** 2) / 2) * Vsds,
        "x,xy": s3 * l ** 2 * m * Vpds + m * (1 - 2 * l ** 2) * Vpdp,
        "x,yz": s3 * l * m * n * Vpds - 2 * l * m * n * Vpdp,
        "z,3z2-r2": n * (n ** 2 - (l ** 2 + m ** 2) / 2) * Vpds + s3 * n * (l ** 2 + m ** 2) * Vpdp,
        "xy,xy": 3 * l ** 2 * m ** 2 * Vdds + (l ** 2 + m ** 2 - 4 * l ** 2 * m ** 2) * Vddp
                 + (n ** 2 + l ** 2 * m ** 2) * Vddd,
        "3z2-r2,3z2-r2": (n ** 2 - (l ** 2 + m ** 2) / 2) ** 2 * Vdds
                         + 3 * n ** 2 * (l ** 2 + m ** 2) * Vddp + 0.75 * (l ** 2 + m ** 2) ** 2 * Vddd,
    }
