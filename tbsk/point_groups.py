"""
point_groups.py -- Symmetry operations and character tables of the point
groups needed for the materials studied here.

Physics summary (Palacios notes, Temas 5 and 7-8)
-------------------------------------------------
A point group is a finite set of proper and improper rotations R in O(3) that
leave a point fixed. Its elements are distributed in *conjugacy classes*; the
number of irreducible representations (irreps) equals the number of classes,
the dimensions satisfy Burnside's theorem sum_mu l_mu^2 = h, and the characters
obey the two orthogonality theorems

    sum_k n_k chi_mu(C_k) chi_nu(C_k)^* = h delta_{mu nu}        (rows)
    sum_mu   chi_mu(C_k) chi_mu(C_k')^* = (h/n_k) delta_{kk'}      (columns).

A reducible representation with characters chi_r decomposes as
N_mu = (1/h) sum_R chi_mu(R)^* chi_r(R)                (Eq. 2.10 of Temas 7-8).

Implementation choices
----------------------
* Every operation is a 3x3 orthogonal matrix acting *actively* on vectors,
  r -> R r (right-hand rule, counter-clockwise for positive angles).
* A character table is an object holding the class labels, the class sizes,
  the characters, and -- crucially -- a *classifier* function that assigns any
  matrix R of the group to its class from its geometry (determinant, rotation
  angle, orientation of the axis or mirror plane with respect to a reference
  in-plane direction). This makes the convention explicit (e.g. sigma_v vs
  sigma_d) instead of hiding it in an element ordering.
* Groups with a horizontal mirror are built as direct products
  G x C_s = G x {E, M_h} (Sec. 5.3: D_nh = D_n x C_s, and D_nh is isomorphic
  to C_nv x C_s with C2' <-> M_h M_v). Their irreps are first built as Gamma'
  (even under M_h) and Gamma'' (odd) and then renamed to the standard
  Mulliken labels (g/u for D2h, D4h, D6h; '/'' for D3h, C3h).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Sequence

import numpy as np

TOL = 1e-6


# ---------------------------------------------------------------------------
# Elementary operations
# ---------------------------------------------------------------------------

def rotation(axis: Sequence[float], angle: float) -> np.ndarray:
    """Active proper rotation by `angle` (radians, counter-clockwise) about `axis`."""
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def mirror(normal: Sequence[float]) -> np.ndarray:
    """Reflection through the plane perpendicular to `normal`: r -> r - 2 (r.n) n."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    return np.eye(3) - 2 * np.outer(n, n)


INVERSION = -np.eye(3)
MIRROR_Z = mirror([0, 0, 1])  # M_h for layered (2D) crystals


def generate_group(generators: Sequence[np.ndarray], max_order: int = 96) -> list[np.ndarray]:
    """Closure of a set of 3x3 matrices under multiplication (finite group)."""
    elems = [np.eye(3)]
    frontier = [np.eye(3)]
    gens = [np.asarray(g, float) for g in generators]
    while frontier:
        new = []
        for a in frontier:
            for g in gens:
                c = g @ a
                if not any(np.allclose(c, e, atol=1e-8) for e in elems):
                    elems.append(c)
                    new.append(c)
        frontier = new
        if len(elems) > max_order:
            raise RuntimeError("Group is not finite (or max_order too small).")
    return elems


# ---------------------------------------------------------------------------
# Geometry of an orthogonal matrix
# ---------------------------------------------------------------------------

def decompose(R: np.ndarray) -> tuple[int, float, np.ndarray]:
    """Return (det, theta, axis) with R = det * C_axis(theta), theta in [0, pi].

    For an improper operation (det = -1) the proper part P = -R is a rotation;
    e.g. a mirror is -C(pi) about its normal, an S_n axis is -C(pi + 2pi/n).
    """
    det = int(round(np.linalg.det(R)))
    P = det * R
    cos_t = np.clip((np.trace(P) - 1) / 2, -1, 1)
    theta = float(np.arccos(cos_t))
    w, v = np.linalg.eig(P)
    axis = np.real(v[:, np.argmin(np.abs(w - 1))])
    axis /= np.linalg.norm(axis)
    return det, theta, axis


def _close(x: float, y: float, tol: float = 1e-5) -> bool:
    return abs(x - y) < tol


def _mirror_plane_angle(R: np.ndarray) -> float:
    """In-plane angle (deg, mod 180) of a *vertical* mirror plane (contains z)."""
    det, theta, n = decompose(R)  # n: normal of the plane (axis of -R)
    return float(np.degrees(np.arctan2(n[1], n[0])) + 90.0) % 180.0


def _angle_mod(x: float, period: float) -> float:
    r = x % period
    return min(r, period - r)


# ---------------------------------------------------------------------------
# Character tables
# ---------------------------------------------------------------------------

@dataclass
class CharacterTable:
    name: str
    classes: list[str]
    class_sizes: list[int]
    irreps: dict[str, list[complex]]
    classify: Callable[[np.ndarray], str]

    @property
    def order(self) -> int:
        return int(sum(self.class_sizes))

    def character(self, irrep: str, cls: str) -> complex:
        return self.irreps[irrep][self.classes.index(cls)]

    def check_orthogonality(self) -> float:
        """Max deviation from the row-orthogonality theorem (should be ~0)."""
        h, n = self.order, np.array(self.class_sizes)
        chi = np.array(list(self.irreps.values()), complex)
        G = (chi * n) @ chi.conj().T / h
        return float(np.max(np.abs(G - np.eye(len(chi)))))


def _cs_product(base: CharacterTable, name: str, irrep_names: dict[str, str] | None = None,
                class_names: dict[str, str] | None = None) -> CharacterTable:
    """Direct product base x C_s with C_s = {E, M_h} and M_h = mirror(z).

    An element R of the product is M_h^p g with g in `base`; p = 1 iff R
    sends z -> -z. Characters: chi_{Gamma'}(M_h^p g) = chi_Gamma(g) and
    chi_{Gamma''}(M_h^p g) = (-1)^p chi_Gamma(g).

    `irrep_names` / `class_names` translate the systematic labels (Gamma',
    Gamma'', "σh·g") into the standard Mulliken / Schoenflies names of the
    product group (e.g. A1'' of C4v x Cs is A2u of D4h, σh·C2 is the
    inversion i). The translation tables follow from the product structure of the groups.
    """
    irrep_names = irrep_names or {}
    class_names = class_names or {}
    sys_classes = base.classes + [f"σh·{c}" for c in base.classes]
    classes = [class_names.get(c, c) for c in sys_classes]
    sizes = base.class_sizes * 2
    irreps = {}
    for lab, chi in base.irreps.items():
        irreps[irrep_names.get(lab + "'", lab + "'")] = list(chi) + list(chi)
        irreps[irrep_names.get(lab + "''", lab + "''")] = list(chi) + [-c for c in chi]

    def classify(R: np.ndarray) -> str:
        if R[2, 2] < -0.5:
            c = "σh·" + base.classify(R @ MIRROR_Z)
        else:
            c = base.classify(R)
        return class_names.get(c, c)

    return CharacterTable(name, classes, sizes, irreps, classify)


def table_C2v(ref_angle_deg: float = 0.0) -> CharacterTable:
    """C2v: E, C2(z), sigma_v (plane containing the reference direction), sigma_v'."""
    def classify(R):
        det, th, ax = decompose(R)
        if det == 1:
            return "E" if _close(th, 0) else "C2"
        a = _angle_mod(_mirror_plane_angle(R) - ref_angle_deg, 180.0)
        return "σv" if _close(a, 0, 1e-3) else "σv'"
    return CharacterTable("C2v", ["E", "C2", "σv", "σv'"], [1, 1, 1, 1],
                          {"A1": [1, 1, 1, 1], "A2": [1, 1, -1, -1],
                           "B1": [1, -1, 1, -1], "B2": [1, -1, -1, 1]}, classify)


def table_C3v() -> CharacterTable:
    def classify(R):
        det, th, ax = decompose(R)
        if det == 1:
            return "E" if _close(th, 0) else "C3"
        return "σv"
    return CharacterTable("C3v", ["E", "C3", "σv"], [1, 2, 3],
                          {"A1": [1, 1, 1], "A2": [1, 1, -1], "E": [2, -1, 0]}, classify)


def table_C4v(ref_angle_deg: float = 0.0) -> CharacterTable:
    """C4v with sigma_v planes containing ref and ref+90 deg, sigma_d at +-45 deg."""
    def classify(R):
        det, th, ax = decompose(R)
        if det == 1:
            if _close(th, 0):
                return "E"
            return "C4" if _close(th, np.pi / 2) else "C2"
        a = _angle_mod(_mirror_plane_angle(R) - ref_angle_deg, 90.0)
        return "σv" if _close(a, 0, 1e-3) else "σd"
    return CharacterTable("C4v", ["E", "C4", "C2", "σv", "σd"], [1, 2, 1, 2, 2],
                          {"A1": [1, 1, 1, 1, 1], "A2": [1, 1, 1, -1, -1],
                           "B1": [1, -1, 1, 1, -1], "B2": [1, -1, 1, -1, 1],
                           "E": [2, 0, -2, 0, 0]}, classify)


def table_C6v(ref_angle_deg: float = 0.0) -> CharacterTable:
    """C6v with sigma_v planes at ref + 60 n deg and sigma_d planes at ref + 30 + 60 n deg."""
    def classify(R):
        det, th, ax = decompose(R)
        if det == 1:
            if _close(th, 0):
                return "E"
            if _close(th, np.pi / 3):
                return "C6"
            if _close(th, 2 * np.pi / 3):
                return "C3"
            return "C2"
        a = _angle_mod(_mirror_plane_angle(R) - ref_angle_deg, 60.0)
        return "σv" if _close(a, 0, 1e-3) else "σd"
    return CharacterTable("C6v", ["E", "C6", "C3", "C2", "σv", "σd"], [1, 2, 2, 1, 3, 3],
                          {"A1": [1, 1, 1, 1, 1, 1], "A2": [1, 1, 1, 1, -1, -1],
                           "B1": [1, -1, 1, -1, 1, -1], "B2": [1, -1, 1, -1, -1, 1],
                           "E1": [2, 1, -1, -2, 0, 0], "E2": [2, -1, -1, 2, 0, 0]}, classify)


def table_C3() -> CharacterTable:
    """Cyclic group C3 = {E, C3, C3^2}; complex irreps E^(1), E^(2) (omega = e^{2 pi i/3}).

    C3 is the *counter-clockwise* rotation by +120 deg about +z.
    E^(1) and E^(2) are complex-conjugate (complex inequivalent, Frobenius-Schur
    indicator 0): time reversal pairs them, which is why they are often
    written together as a 'physically irreducible' 2D E.
    """
    w = np.exp(2j * np.pi / 3)

    def classify(R):
        det, th, ax = decompose(R)
        if _close(th, 0):
            return "E"
        ang = np.degrees(np.arctan2(R[1, 0], R[0, 0])) % 360
        return "C3" if _close(ang, 120, 1e-3) else "C3²"
    return CharacterTable("C3", ["E", "C3", "C3²"], [1, 1, 1],
                          {"A": [1, 1, 1], "E(1)": [1, w, w.conjugate()],
                           "E(2)": [1, w.conjugate(), w]}, classify)


def table_Td() -> CharacterTable:
    """Td (tetrahedral site symmetry of the diamond structure), cube axes x, y, z."""
    def classify(R):
        det = int(round(np.linalg.det(R)))
        tr = np.trace(R)
        if det == 1:
            if _close(tr, 3):
                return "E"
            return "C3" if _close(tr, 0) else "C2"
        return "S4" if _close(tr, -1) else "σd"
    return CharacterTable("Td", ["E", "C3", "C2", "S4", "σd"], [1, 8, 3, 6, 6],
                          {"A1": [1, 1, 1, 1, 1], "A2": [1, 1, 1, -1, -1],
                           "E": [2, -1, 2, 0, 0], "T1": [3, 0, -1, 1, -1],
                           "T2": [3, 0, -1, -1, 1]}, classify)


# Translation C_nv x C_s labels -> standard labels (parity under the horizontal mirror decides the label).
# For D2h the reference direction defines x'; sigma_v contains x' and z.
_D2H_IRREPS = {"A1'": "Ag", "A1''": "B1u", "A2'": "B1g", "A2''": "Au",
               "B1'": "B3u", "B1''": "B2g", "B2'": "B2u", "B2''": "B3g"}
_D2H_CLASSES = {"C2": "C2z", "σv": "σ(x'z)", "σv'": "σ(y'z)", "σh·E": "σh",
                "σh·C2": "i", "σh·σv": "C2x'", "σh·σv'": "C2y'"}
_D4H_IRREPS = {"A1'": "A1g", "A1''": "A2u", "A2'": "A2g", "A2''": "A1u",
               "B1'": "B1g", "B1''": "B2u", "B2'": "B2g", "B2''": "B1u",
               "E'": "Eu", "E''": "Eg"}
_D4H_CLASSES = {"σh·E": "σh", "σh·C4": "S4", "σh·C2": "i", "σh·σv": "C2'", "σh·σd": "C2''"}
_D6H_IRREPS = {"A1'": "A1g", "A1''": "A2u", "A2'": "A2g", "A2''": "A1u",
               "B1'": "B1u", "B1''": "B2g", "B2'": "B2u", "B2''": "B1g",
               "E1'": "E1u", "E1''": "E1g", "E2'": "E2g", "E2''": "E2u"}
_D6H_CLASSES = {"σh·E": "σh", "σh·C6": "S6", "σh·C3": "S3", "σh·C2": "i",
                "σh·σv": "C2'", "σh·σd": "C2''"}
_D3H_IRREPS = {"A1''": "A2''", "A2''": "A1''"}
_D3H_CLASSES = {"σh·E": "σh", "σh·C3": "S3", "σh·σv": "C2'"}
_C3H_CLASSES = {"σh·E": "σh", "σh·C3": "S3", "σh·C3²": "S3⁵"}


def table_D2h(ref_angle_deg: float = 0.0) -> CharacterTable:
    return _cs_product(table_C2v(ref_angle_deg), "D2h", _D2H_IRREPS, _D2H_CLASSES)


def table_D3h() -> CharacterTable:
    return _cs_product(table_C3v(), "D3h", _D3H_IRREPS, _D3H_CLASSES)


def table_D4h(ref_angle_deg: float = 0.0) -> CharacterTable:
    return _cs_product(table_C4v(ref_angle_deg), "D4h", _D4H_IRREPS, _D4H_CLASSES)


def table_D6h(ref_angle_deg: float = 0.0) -> CharacterTable:
    """D6h; with ref = sigma_v through atoms, C2' axes pass through atoms."""
    return _cs_product(table_C6v(ref_angle_deg), "D6h", _D6H_IRREPS, _D6H_CLASSES)


def table_C3h() -> CharacterTable:
    return _cs_product(table_C3(), "C3h", None, _C3H_CLASSES)


def table_O() -> CharacterTable:
    """O: the 24 proper rotations of the cube (axes x, y, z = cube axes).

    Classes: E, 8C3 (body diagonals), 3C2 (= C4^2, cube axes), 6C4 (cube axes),
    6C2' (face diagonals). Both C2 and C2' have trace -1; they are told apart by
    the orientation of the axis.
    """
    def classify(R):
        det, th, ax = decompose(R)
        if det != 1:
            raise ValueError("O contains proper rotations only")
        tr = np.trace(R)
        if _close(tr, 3):
            return "E"
        if _close(tr, 0):
            return "C3"
        if _close(tr, 1):
            return "C4"
        return "C2" if _close(np.max(np.abs(ax)), 1.0, 1e-4) else "C2'"
    return CharacterTable("O", ["E", "C3", "C2", "C4", "C2'"], [1, 8, 3, 6, 6],
                          {"A1": [1, 1, 1, 1, 1], "A2": [1, 1, 1, -1, -1], "E": [2, -1, 2, 0, 0],
                           "T1": [3, 0, -1, 1, -1], "T2": [3, 0, -1, -1, 1]}, classify)


def _ci_product(base: CharacterTable, name: str, class_names: dict[str, str]) -> CharacterTable:
    """Direct product base x C_i with C_i = {E, P} (P = inversion, commutes with everything).

    An improper element is R = P R' with R' = -R proper; chi_{Gamma_g}(P R') = chi(R'),
    chi_{Gamma_u}(P R') = -chi(R').
    """
    sys_classes = base.classes + [f"i·{c}" for c in base.classes]
    classes = [class_names.get(c, c) for c in sys_classes]
    irreps = {}
    for lab, chi in base.irreps.items():
        irreps[lab + "g"] = list(chi) + list(chi)
        irreps[lab + "u"] = list(chi) + [-c for c in chi]

    def classify(R: np.ndarray) -> str:
        c = base.classify(R) if np.linalg.det(R) > 0 else "i·" + base.classify(-R)
        return class_names.get(c, c)

    return CharacterTable(name, classes, base.class_sizes * 2, irreps, classify)


def table_Oh() -> CharacterTable:
    """Oh = O x Ci, full symmetry of the cube (rock-salt, perovskite B site, SC/BCC/FCC lattices).

    i·C3 = S6, i·C2 = sigma_h (cube-face mirrors), i·C4 = S4, i·C2' = sigma_d.
    """
    return _ci_product(table_O(), "Oh", {"i·E": "i", "i·C3": "S6", "i·C2": "σh", "i·C4": "S4", "i·C2'": "σd"})


# ---------------------------------------------------------------------------
# Generators of the concrete groups (vertical mirrors through a reference angle)
# ---------------------------------------------------------------------------

def vertical_mirror(plane_angle_deg: float) -> np.ndarray:
    """Mirror whose plane contains z and the in-plane direction at plane_angle_deg."""
    phi = np.radians(plane_angle_deg)
    return mirror([-np.sin(phi), np.cos(phi), 0.0])


def group_Cnv(n: int, ref_angle_deg: float = 0.0, with_mh: bool = False) -> list[np.ndarray]:
    gens = [rotation([0, 0, 1], 2 * np.pi / n), vertical_mirror(ref_angle_deg)]
    if with_mh:
        gens.append(MIRROR_Z)
    return generate_group(gens)


def group_Td() -> list[np.ndarray]:
    """Td generated by C3 about [111] and S4 about z (S4 = M_z C4)."""
    return generate_group([rotation([1, 1, 1], 2 * np.pi / 3), MIRROR_Z @ rotation([0, 0, 1], np.pi / 2)])


def group_Oh() -> list[np.ndarray]:
    """Oh (48 operations) generated by C4 about z, C3 about [111] and the inversion."""
    return generate_group([rotation([0, 0, 1], np.pi / 2), rotation([1, 1, 1], 2 * np.pi / 3), INVERSION])
