"""
hamiltonian.py -- Tight-binding (LCAO) Bloch Hamiltonian in the lattice and
atom gauges, with optional non-orthogonal overlap.

Physics summary (Palacios notes, Chap. 2 and Sec. 4.4)
-----------------------------------------------------
Bloch basis in the *lattice gauge* (Eq. 2.1):

    chi_{i alpha k}(r) = N^{-1/2} sum_R e^{i k.R} phi_alpha(r - R - t_i).

The Hamiltonian matrix is a lattice Fourier sum (Eq. 2.4),

    H(k) = sum_R H(R) e^{i k.R},
    H(R)_{i alpha, j beta} = < phi_alpha(r - t_i) | H | phi_beta(r - R - t_j) >,

and the variational Bloch states follow from H(k) C^n(k) = eps_n(k) S(k) C^n(k)
(Eq. 4.6), with S(k) built exactly like H(k) from the overlaps S(R). For an
orthonormal (Wannier-like) basis S(k) = 1.

In the *atom gauge* (Eq. 2.3) each Bloch function carries the extra phase
e^{i k.t_i}; this is a local U(1) transformation of the basis,

    H^a(k)_{ij} = e^{-i k.t_i} H^l(k)_{ij} e^{+i k.t_j}    (Eq. 2.8),

which leaves the spectrum invariant but changes the coefficients:
C^l = e^{i k.t_i} C^a (Eq. 2.9). The atom-gauge coefficients are the discrete
analogue of the cell-periodic function u_{nk}(r) (Eq. 2.12) and are the right
objects for position-dependent (geometric) quantities; the lattice-gauge
ones are periodic in k.

Data-type choices
-----------------
* H(R) and S(R) are stored in a dict mapping an integer tuple n (R = n.A) to a
  complex (N_orb x N_orb) numpy array. A dict is natural because only a few R
  (neighbour cells) carry non-zero hoppings: it is a sparse Fourier series.
* N_orb is the total number of orbitals in the PUC; the global orbital index
  is obtained from (site index, orbital name) through `self.index`.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.linalg import eigh

from .lattice import Crystal
from .slater_koster import SKParameters, sk_block


class TightBindingModel:
    """Generic tight-binding model on a `Crystal`.

    Typical use
    -----------
    >>> model = TightBindingModel(crystal)
    >>> model.set_onsite("A", {"pz": 0.0})
    >>> model.add_slater_koster(distance=1.42, params={("C","C"): SKParameters({...})})
    >>> eps, C = model.solve(k)
    """

    def __init__(self, crystal: Crystal):
        self.crystal = crystal
        # (site index, orbital) -> global index, and the inverse list.
        self.orbital_list: list[tuple[int, str]] = []
        for i, site in enumerate(crystal.sites):
            for orb in site.orbitals:
                self.orbital_list.append((i, orb))
        self.index = {key: n for n, key in enumerate(self.orbital_list)}
        self.n_orb = len(self.orbital_list)
        zero = tuple([0] * crystal.dim)
        self.H_R: dict[tuple[int, ...], np.ndarray] = {zero: np.zeros((self.n_orb, self.n_orb), complex)}
        self.S_R: dict[tuple[int, ...], np.ndarray] = {zero: np.eye(self.n_orb, dtype=complex)}
        self.orthogonal = True
        # Positions of every orbital (= position of its atom): used by the atom gauge.
        self.orbital_positions = np.array([crystal.sites[i].position for i, _ in self.orbital_list])

    # ------------------------------------------------------------ utilities
    def site_slice(self, site: int | str) -> list[int]:
        i = site if isinstance(site, int) else self.crystal.site_index(site)
        return [n for n, (j, _) in enumerate(self.orbital_list) if j == i]

    def _block(self, store: dict, n: tuple[int, ...]) -> np.ndarray:
        if n not in store:
            store[n] = np.zeros((self.n_orb, self.n_orb), complex)
        return store[n]

    # ------------------------------------------------------- model building
    def set_onsite(self, site: int | str, energies: Mapping[str, float]) -> None:
        """On-site energies eps_alpha of the orbitals of one site (diagonal of H(R=0))."""
        i = site if isinstance(site, int) else self.crystal.site_index(site)
        zero = tuple([0] * self.crystal.dim)
        for orb, e in energies.items():
            a = self.index[(i, orb)]
            self.H_R[zero][a, a] = e

    def add_hopping(self, n: Sequence[int], site_i: int | str, orb_i: str,
                    site_j: int | str, orb_j: str, value: complex,
                    hermitian_partner: bool = True) -> None:
        """Add <phi_{orb_i}(r - t_i)|H|phi_{orb_j}(r - R(n) - t_j)> = value.

        With hermitian_partner=True the conjugate element of H(-R) is added
        automatically, guaranteeing H(-R) = H(R)^dagger and hence a Hermitian H(k).
        """
        i = site_i if isinstance(site_i, int) else self.crystal.site_index(site_i)
        j = site_j if isinstance(site_j, int) else self.crystal.site_index(site_j)
        n = tuple(int(x) for x in n)
        a, b = self.index[(i, orb_i)], self.index[(j, orb_j)]
        self._block(self.H_R, n)[a, b] += value
        if hermitian_partner:
            mn = tuple(-x for x in n)
            if not (mn == n and a == b):
                self._block(self.H_R, mn)[b, a] += np.conj(value)

    def add_slater_koster(self, distance: float,
                          params: Mapping[tuple[str, str], SKParameters],
                          overlap: Mapping[tuple[str, str], SKParameters] | None = None,
                          tol: float = 1e-3) -> int:
        """Fill H(R) (and S(R)) for every bond of length `distance` (+- tol).

        params[(species_a, species_b)] gives the SK integrals for bonds going
        from an atom of species_a (at the origin) to one of species_b. If only
        one ordering is supplied it is used for both (homonuclear-like).

        Every ordered pair (i, j, R) is visited explicitly, so no hermitian
        completion is needed: the rotation formula already satisfies
        E_ba(-d) = E_ab(d)^T.

        Returns the number of bonds added (useful to check coordination).
        """
        cr = self.crystal
        count = 0
        for n in cr.lattice_search_box(distance + tol):
            R = cr.lattice_point(n)
            for i, si in enumerate(cr.sites):
                for j, sj in enumerate(cr.sites):
                    d = R + sj.position - si.position
                    dist = np.linalg.norm(d)
                    if dist < 1e-8 or abs(dist - distance) > tol:
                        continue
                    pab = params.get((si.species, sj.species))
                    pba = params.get((sj.species, si.species), pab)
                    if pab is None:
                        pab = pba
                    if pab is None:
                        continue
                    block = sk_block(si.orbitals, sj.orbitals, d, pab, pba)
                    rows, cols = self.site_slice(i), self.site_slice(j)
                    self._block(self.H_R, n)[np.ix_(rows, cols)] += block
                    if overlap is not None:
                        oab = overlap.get((si.species, sj.species))
                        oba = overlap.get((sj.species, si.species), oab)
                        oab = oba if oab is None else oab
                        if oab is not None:
                            sblock = sk_block(si.orbitals, sj.orbitals, d, oab, oba)
                            self._block(self.S_R, n)[np.ix_(rows, cols)] += sblock
                            self.orthogonal = False
                    count += 1
        return count

    # --------------------------------------------------------- k-space
    def h_k(self, k: np.ndarray, gauge: str = "lattice") -> np.ndarray:
        """Bloch Hamiltonian H(k) (Eq. 2.4 lattice gauge, Eq. 2.8 atom gauge)."""
        return self._fourier(self.H_R, k, gauge)

    def s_k(self, k: np.ndarray, gauge: str = "lattice") -> np.ndarray:
        """Overlap matrix S(k) (Eq. 4.7)."""
        return self._fourier(self.S_R, k, gauge)

    def _fourier(self, store: dict, k: np.ndarray, gauge: str) -> np.ndarray:
        k = np.asarray(k, float)
        M = np.zeros((self.n_orb, self.n_orb), complex)
        for n, block in store.items():
            R = self.crystal.lattice_point(n)
            M += block * np.exp(1j * np.dot(k, R))
        if gauge == "atom":
            ph = np.exp(1j * self.orbital_positions @ k)       # e^{i k.t_i}
            M = np.conj(ph)[:, None] * M * ph[None, :]
        elif gauge != "lattice":
            raise ValueError("gauge must be 'lattice' or 'atom'")
        return M

    def solve(self, k: np.ndarray, gauge: str = "lattice") -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues eps_n(k) (ascending) and S-orthonormal eigenvectors C^n(k) (columns).

        For a non-orthogonal basis this is the generalised problem H C = eps S C,
        solved by scipy (Cholesky reduction, equivalent to Loewdin's S^{-1/2}
        orthogonalisation discussed in Appendix D of the notes).
        """
        H = self.h_k(k, gauge)
        if self.orthogonal:
            return np.linalg.eigh(H)
        return eigh(H, self.s_k(k, gauge))

    def bands(self, kpoints: Iterable[np.ndarray], gauge: str = "lattice", chunk: int = 20000) -> np.ndarray:
        """Band energies for many Cartesian k-points: array (N_k, N_orb).

        Vectorised implementation: the Fourier sums for a chunk of k-points are
        evaluated at once, H[k] = sum_R H(R) exp(i k.R) with numpy broadcasting,
        and diagonalised with batched LAPACK calls. For a non-orthogonal basis
        the generalised problem is reduced with the Cholesky factor S = L L^dagger:
        H' = L^{-1} H L^{-dagger} has the same eigenvalues (the spectrum does
        not depend on the gauge either, so `gauge` only matters for vectors).
        """
        k_all = np.atleast_2d(np.asarray(list(kpoints), float))
        keys = list(self.H_R.keys())
        Rs = np.array([self.crystal.lattice_point(n) for n in keys])          # (N_R, 3)
        Hb = np.array([self.H_R[n] for n in keys])                             # (N_R, n, n)
        if not self.orthogonal:
            Sb = np.array([self.S_R.get(n, np.zeros_like(self.H_R[n])) for n in keys])
            for n in self.S_R:  # overlaps on R not present in H_R (rare)
                if n not in self.H_R:
                    raise ValueError("S(R) defined on a cell without H(R); add a zero hopping there.")
        out = []
        for start in range(0, len(k_all), chunk):
            k = k_all[start:start + chunk]
            ph = np.exp(1j * k @ Rs.T)                                         # (N_k, N_R)
            H = np.einsum("kr,rij->kij", ph, Hb)
            if self.orthogonal:
                out.append(np.linalg.eigvalsh(H))
            else:
                S = np.einsum("kr,rij->kij", ph, Sb)
                L = np.linalg.cholesky(S)
                Li = np.linalg.inv(L)
                Ht = Li @ H @ np.conj(np.swapaxes(Li, 1, 2))
                out.append(np.linalg.eigvalsh(Ht))
        return np.concatenate(out, axis=0)

    # --------------------------------------------------------- sanity
    def is_hermitian(self, k: np.ndarray, tol: float = 1e-10) -> bool:
        H = self.h_k(k)
        return bool(np.max(np.abs(H - H.conj().T)) < tol)

    def coordination(self, site: int | str, cutoff: float) -> dict[float, int]:
        """Number of neighbours per shell (handy to validate geometries)."""
        i = site if isinstance(site, int) else self.crystal.site_index(site)
        shells: dict[float, int] = {}
        cr = self.crystal
        for n in cr.lattice_search_box(cutoff):
            R = cr.lattice_point(n)
            for s in cr.sites:
                d = np.linalg.norm(R + s.position - cr.sites[i].position)
                if 1e-8 < d <= cutoff:
                    key = round(float(d), 4)
                    shells[key] = shells.get(key, 0) + 1
        return dict(sorted(shells.items()))
