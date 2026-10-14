"""
lattice.py -- Crystal geometry: Bravais lattice, motif (basis) and reciprocal lattice.

Physics summary
---------------
A crystal is a Bravais lattice of translation vectors

    R = n1 a1 + n2 a2 + n3 a3 ,   n_i integers,

decorated with a motif of atoms placed at positions t_i inside the primitive
unit cell (PUC). The reciprocal lattice is spanned by the vectors b_j defined by

    a_i . b_j = 2 pi delta_ij ,

so that exp(i G.R) = 1 for every pair (R, G). This duality is what makes the
crystal momentum k a good quantum number (Bloch theorem) and restricts the
inequivalent values of k to the first Brillouin zone (BZ).

Data-type choices
-----------------
* All vectors live in R^3 (numpy arrays of shape (3,)) even for 1D/2D systems.
  A 2D crystal simply has two lattice vectors; the third Cartesian direction
  is "empty". This keeps the Slater-Koster direction cosines (l, m, n) and the
  point-group matrices (3x3, including the horizontal mirror M_h) uniform.
* Lattice vectors are stored as rows of a (d, 3) float array, with d = number
  of periodic directions (1, 2 or 3).
* Sites are small dataclasses: name (unique label), species (chemical label,
  used to pick Slater-Koster parameters), position (Cartesian, Angstrom) and an
  ordered tuple of orbital names. The order of the orbitals fixes the order of
  the rows/columns of every Hamiltonian matrix built later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Orbital bookkeeping
# ---------------------------------------------------------------------------
# Angular-momentum quantum number of every real orbital supported by the code.
# 's*' is the excited s-like orbital of the sp3s* model of Vogl et al. (1983);
# it transforms exactly like 's' under rotations (l = 0).
ORBITAL_L: dict[str, int] = {
    "s": 0, "s*": 0,
    "px": 1, "py": 1, "pz": 1,
    "dxy": 2, "dyz": 2, "dzx": 2, "dx2-y2": 2, "d3z2-r2": 2,
}

# The "shell" of an orbital: the label of the irreducible SO(3) multiplet it
# belongs to. Two orbitals with the same shell share a radial function and are
# mixed among themselves by rotations (s and s* are *different* shells).
ORBITAL_SHELL: dict[str, str] = {
    "s": "s", "s*": "s*",
    "px": "p", "py": "p", "pz": "p",
    "dxy": "d", "dyz": "d", "dzx": "d", "dx2-y2": "d", "d3z2-r2": "d",
}


@dataclass
class Site:
    """One atom of the motif.

    Attributes
    ----------
    name : str
        Unique label of the site inside the unit cell (e.g. "A", "B").
    species : str
        Chemical species (e.g. "C", "B", "N", "Si"). Slater-Koster parameter
        sets are indexed by pairs of species.
    position : np.ndarray, shape (3,)
        Cartesian position t_i of the atom (Angstrom).
    orbitals : tuple[str, ...]
        Ordered list of atomic orbitals phi_alpha centred on this atom.
    """

    name: str
    species: str
    position: np.ndarray
    orbitals: tuple[str, ...] = ("s",)

    def __post_init__(self) -> None:
        pos = np.zeros(3)
        given = np.asarray(self.position, dtype=float).ravel()
        pos[: given.size] = given  # allow 1D/2D positions, pad with zeros
        self.position = pos
        self.orbitals = tuple(self.orbitals)
        for orb in self.orbitals:
            if orb not in ORBITAL_L:
                raise ValueError(f"Unknown orbital '{orb}'. Allowed: {list(ORBITAL_L)}")


@dataclass
class Crystal:
    """Bravais lattice + motif.

    Parameters
    ----------
    lattice_vectors : array_like, shape (d, <=3)
        Primitive vectors a_1..a_d as rows (Angstrom). They are padded to 3D.
    sites : sequence of Site
        The motif. The first site is conventionally placed at the origin.
    """

    lattice_vectors: np.ndarray
    sites: list[Site] = field(default_factory=list)

    def __post_init__(self) -> None:
        a = np.atleast_2d(np.asarray(self.lattice_vectors, dtype=float))
        padded = np.zeros((a.shape[0], 3))
        padded[:, : a.shape[1]] = a
        self.lattice_vectors = padded
        self.sites = list(self.sites)

    # ------------------------------------------------------------------ basic
    @property
    def dim(self) -> int:
        """Number of periodic directions d (1, 2 or 3)."""
        return self.lattice_vectors.shape[0]

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    def site_index(self, name: str) -> int:
        for i, s in enumerate(self.sites):
            if s.name == name:
                return i
        raise KeyError(name)

    def cell_measure(self) -> float:
        """Length (1D), area (2D) or volume (3D) Omega of the PUC.

        Computed as sqrt(det(A A^T)), the Gram determinant, which reduces to
        |a1 . (a2 x a3)| in 3D and is valid for any d <= 3.
        """
        a = self.lattice_vectors
        return float(np.sqrt(np.linalg.det(a @ a.T)))

    # ------------------------------------------------------------ reciprocal
    def reciprocal_vectors(self) -> np.ndarray:
        """Reciprocal primitive vectors b_j (rows), with a_i . b_j = 2 pi delta_ij.

        Using the Moore-Penrose pseudo-inverse, B = 2 pi (A^+)^T, gives the
        unique set of b_j lying in the span of the a_i. For d = 3 this is the
        textbook formula b_1 = 2 pi (a_2 x a_3) / [a_1 . (a_2 x a_3)], etc.
        """
        a = self.lattice_vectors
        return 2.0 * np.pi * np.linalg.pinv(a).T

    def frac_to_cart_k(self, k_frac: Sequence[float]) -> np.ndarray:
        """k = sum_j x_j b_j  (x_j: reduced coordinates)."""
        x = np.asarray(k_frac, dtype=float)
        return x @ self.reciprocal_vectors()

    def lattice_point(self, n: Sequence[int]) -> np.ndarray:
        """Cartesian Bravais vector R = sum_i n_i a_i."""
        return np.asarray(n, dtype=float) @ self.lattice_vectors

    def cart_to_frac(self, r: np.ndarray) -> np.ndarray:
        """Reduced coordinates of a Cartesian vector along the a_i."""
        return np.asarray(r, dtype=float) @ self.reciprocal_vectors().T / (2.0 * np.pi)

    # -------------------------------------------------------------- helpers
    def lattice_search_box(self, cutoff: float) -> list[tuple[int, ...]]:
        """All integer tuples n with |R(n)| small enough to host a neighbour
        within `cutoff` of any motif atom (generous box, filtered later)."""
        b = self.reciprocal_vectors()
        # |n_i| <= cutoff * |b_i| / (2 pi) + 1 guarantees completeness.
        nmax = [int(np.ceil((cutoff + self._motif_span()) * np.linalg.norm(bi) / (2 * np.pi))) + 1
                for bi in b]
        ranges = [range(-m, m + 1) for m in nmax]
        return [tuple(n) for n in product(*ranges)]

    def _motif_span(self) -> float:
        if self.n_sites < 2:
            return 0.0
        pos = np.array([s.position for s in self.sites])
        return float(np.max(np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)))

    def find_equivalent_site(self, r: np.ndarray, tol: float = 1e-5) -> tuple[int, np.ndarray]:
        """Find (j, n) such that r = t_j + R(n). Raises if r is not a lattice site.

        Used by the symmetry module: a space-group operation {R|tau} maps the
        atom at t_i onto R t_i + tau, which must coincide with an equivalent
        atom t_j translated by a Bravais vector L_i.
        """
        r = np.asarray(r, dtype=float)
        for j, s in enumerate(self.sites):
            frac = self.cart_to_frac(r - s.position)
            n = np.round(frac)
            back = s.position + n @ self.lattice_vectors
            if np.linalg.norm(back - r) < tol:
                return j, n.astype(int)
        raise ValueError(f"Position {r} is not equivalent to any site of the motif.")

    def neighbour_shells(self, i: int, cutoff: float, decimals: int = 5) -> list[float]:
        """Sorted list of distinct distances from site i to all atoms within cutoff."""
        d_all = set()
        for n in self.lattice_search_box(cutoff):
            R = self.lattice_point(n)
            for s in self.sites:
                d = np.linalg.norm(R + s.position - self.sites[i].position)
                if 1e-8 < d <= cutoff:
                    d_all.add(round(float(d), decimals))
        return sorted(d_all)


# ---------------------------------------------------------------------------
# Ready-made crystals used in the scripts (lengths in Angstrom)
# ---------------------------------------------------------------------------

def chain_1d(a: float = 1.0, orbitals: Iterable[str] = ("s",), n_atoms: int = 1) -> Crystal:
    """Monatomic chain; with n_atoms > 1 an artificial supercell (band folding)."""
    sites = [Site(f"A{i}", "X", [i * a, 0, 0], tuple(orbitals)) for i in range(n_atoms)]
    return Crystal([[n_atoms * a, 0, 0]], sites)


def square_lattice(a: float = 1.0, orbitals: Iterable[str] = ("s", "px", "py", "pz")) -> Crystal:
    """Square lattice with one atom per PUC (Palacios notes, Sec. 4.1)."""
    return Crystal([[a, 0, 0], [0, a, 0]], [Site("A", "X", [0, 0, 0], tuple(orbitals))])


def honeycomb(a_cc: float = 1.42, species: tuple[str, str] = ("C", "C"),
              orbitals: Iterable[str] = ("pz",)) -> Crystal:
    """Honeycomb lattice with the orientation used in the notes (Sec. 2.4).

    a1 = a(-sqrt3/2, 3/2), a2 = a(sqrt3/2, 3/2), with a the C-C distance;
    atom A at the origin and atom B at t_B = delta_3 = (0, -a).
    """
    a = a_cc
    a1 = [-np.sqrt(3) / 2 * a, 1.5 * a, 0]
    a2 = [np.sqrt(3) / 2 * a, 1.5 * a, 0]
    sA = Site("A", species[0], [0, 0, 0], tuple(orbitals))
    sB = Site("B", species[1], [0, -a, 0], tuple(orbitals))
    return Crystal([a1, a2], [sA, sB])


def diamond(a_cubic: float = 5.431, species: tuple[str, str] = ("Si", "Si"),
            orbitals: Iterable[str] = ("s", "px", "py", "pz", "s*")) -> Crystal:
    """Diamond structure: FCC Bravais lattice + two-atom motif at 0 and a/4(1,1,1)."""
    a = a_cubic
    lat = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    sA = Site("A", species[0], [0, 0, 0], tuple(orbitals))
    sB = Site("B", species[1], [a / 4, a / 4, a / 4], tuple(orbitals))
    return Crystal(lat, [sA, sB])


def cubic(kind: str = "sc", a: float = 1.0, orbitals: Iterable[str] = ("s",), species: str = "X") -> Crystal:
    """Simple cubic, body-centred cubic or face-centred cubic Bravais lattice
    with one atom per primitive cell (conventional cube edge a)."""
    vecs = {
        "sc": a * np.eye(3),
        "bcc": 0.5 * a * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float),
        "fcc": 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float),
    }[kind]
    return Crystal(vecs, [Site("A", species, [0, 0, 0], tuple(orbitals))])


NEAREST_NEIGHBOUR = {"sc": (1.0, 6), "bcc": (np.sqrt(3) / 2, 8), "fcc": (1 / np.sqrt(2), 12)}
"""(distance in units of a, coordination number z) for the three cubic lattices."""
