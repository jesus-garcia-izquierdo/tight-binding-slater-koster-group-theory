"""
symmetry.py -- Space-group operations acting on tight-binding Bloch states,
little groups of k, and automatic labelling of bands by irreducible
representations.

Physics summary
---------------
A space-group operation g = {R | tau} maps r -> R r + tau and acts on wave
functions as (O_g psi)(r) = psi(R^{-1}(r - tau)). If [H, O_g] = 0, O_g maps
the eigenspace eps_n(k) onto eps_n(R k) (Appendix A of the notes: commuting
operators leave eigensubspaces globally invariant). The *little group* (group
of the wave vector) G_k contains the operations with R k = k + G; for those,
every degenerate eigenspace at k carries a representation of G_k, which is
generically irreducible: degeneracies are *forced* by multidimensional irreps.

Action on the tight-binding Bloch basis (lattice gauge). Writing
R t_i + tau = t_j + L_i (atom i is sent onto atom j of the motif, displaced
by the Bravais vector L_i), a short calculation gives

    O_g chi_{i alpha, k} = e^{-i (R k).L_i} sum_beta D_{beta alpha}(R) chi_{j beta, R k},

with D(R) the orbital representation (slater_koster.orbital_representation).
For R k = k + G the lattice-gauge basis is periodic, chi_{Rk} = chi_k, so the
operation is represented at k by the matrix

    U(g)_{(j beta),(i alpha)} = e^{-i (R k).L_i} D_{beta alpha}(R),       (1)

which satisfies U H(k) U^dagger = H(k). If C (N_orb x d) holds a degenerate
multiplet, the representation it carries is Gamma(g) = C^dagger S U C and its
character chi(g) = Tr Gamma(g). The multiplicity of each irrep follows from
N_mu = (1/h) sum_g chi_mu(g)^* chi(g).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hamiltonian import TightBindingModel
from .point_groups import CharacterTable
from .slater_koster import orbital_representation


@dataclass
class SymOp:
    """Space-group element {R | tau}: r -> R r + tau (tau in Angstrom)."""

    R: np.ndarray
    tau: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @staticmethod
    def about_point(R: np.ndarray, center) -> "SymOp":
        """Point operation R with fixed point `center`: tau = c - R c."""
        c = np.zeros(3)
        c[: len(center)] = center
        return SymOp(np.asarray(R, float), c - R @ c)


def ops_about_point(matrices, center) -> list[SymOp]:
    return [SymOp.about_point(R, center) for R in matrices]


def leaves_k_invariant(crystal, R: np.ndarray, k: np.ndarray, tol: float = 1e-6) -> bool:
    """True iff R k = k + G with G a reciprocal-lattice vector (projected on the
    periodic directions; the non-periodic component must be conserved too)."""
    dk = R @ np.asarray(k, float) - np.asarray(k, float)
    # Reduced coordinates of dk along the b_j: x_j = dk . a_j / (2 pi).
    x = crystal.lattice_vectors @ dk / (2 * np.pi)
    G = np.round(x) @ crystal.reciprocal_vectors()
    return bool(np.linalg.norm(dk - G) < tol)


def little_group(crystal, ops: list[SymOp], k: np.ndarray) -> list[SymOp]:
    """Subset of `ops` belonging to the group of the wave vector k."""
    return [g for g in ops if leaves_k_invariant(crystal, g.R, k)]


def bloch_representation(model: TightBindingModel, g: SymOp, k: np.ndarray) -> np.ndarray:
    """Matrix U(g) of Eq. (1) on the lattice-gauge Bloch basis at k."""
    cr = model.crystal
    U = np.zeros((model.n_orb, model.n_orb), complex)
    Rk = g.R @ np.asarray(k, float)
    for i, site in enumerate(cr.sites):
        j, nL = cr.find_equivalent_site(g.R @ site.position + g.tau)
        if cr.sites[j].orbitals != site.orbitals:
            raise ValueError("Operation maps atoms with different orbital sets.")
        L = cr.lattice_point(nL)
        D = orbital_representation(site.orbitals, g.R)
        phase = np.exp(-1j * np.dot(Rk, L))
        rows, cols = model.site_slice(j), model.site_slice(i)
        U[np.ix_(rows, cols)] = phase * D
    return U


def commutation_error(model: TightBindingModel, g: SymOp, k: np.ndarray) -> float:
    """|| U H(k) U^dagger - H(k) || for an element of the little group (should be ~0)."""
    U = bloch_representation(model, g, k)
    H = model.h_k(k)
    return float(np.max(np.abs(U @ H @ U.conj().T - H)))


@dataclass
class Multiplet:
    energy: float
    degeneracy: int
    characters: dict[str, complex]
    decomposition: dict[str, float]

    def label(self) -> str:
        parts = [f"{int(round(n.real))}{lab}" if round(n.real) > 1 else lab
                 for lab, n in self.decomposition.items() if abs(n) > 0.5]
        return " ⊕ ".join(parts) if parts else "?"


def classify_multiplets(model: TightBindingModel, k: np.ndarray, ops: list[SymOp],
                        table: CharacterTable, tol_e: float = 1e-6) -> list[Multiplet]:
    """Group the eigenstates at k into degenerate multiplets and decompose each
    into irreps of the little group `ops` described by `table`.

    The characters are averaged over each conjugacy class; the spread inside a
    class is checked to be negligible (a strong test of both the operations
    and the classifier).
    """
    k = np.asarray(k, float)
    for g in ops:
        if not leaves_k_invariant(model.crystal, g.R, k):
            raise ValueError("An operation does not belong to the little group of k.")
    if len(ops) != table.order:
        raise ValueError(f"{len(ops)} operations supplied but |{table.name}| = {table.order}.")
    eps, C = model.solve(k)
    S = model.s_k(k)
    Us = [bloch_representation(model, g, k) for g in ops]
    cls_of = [table.classify(g.R) for g in ops]
    for c in table.classes:  # every class must be populated with the right size
        if cls_of.count(c) != table.class_sizes[table.classes.index(c)]:
            raise ValueError(f"Class {c} of {table.name} has {cls_of.count(c)} members.")

    out: list[Multiplet] = []
    start = 0
    while start < len(eps):
        stop = start + 1
        while stop < len(eps) and abs(eps[stop] - eps[start]) < tol_e:
            stop += 1
        Cm = C[:, start:stop]
        chis = [np.trace(Cm.conj().T @ S @ U @ Cm) for U in Us]
        by_class: dict[str, list[complex]] = {}
        for c, x in zip(cls_of, chis):
            by_class.setdefault(c, []).append(x)
        spread = max(np.ptp(np.real(v)) + np.ptp(np.imag(v)) for v in by_class.values())
        if spread > 1e-5:
            raise RuntimeError("Characters not constant within a class: check operations.")
        char = {c: complex(np.mean(by_class[c])) for c in table.classes}
        h = table.order
        dec = {}
        for lab, chi_mu in table.irreps.items():
            n_mu = sum(np.conj(chi_mu[ic]) * char[c] * table.class_sizes[ic]
                       for ic, c in enumerate(table.classes)) / h
            dec[lab] = complex(n_mu)
        dec_real = {lab: float(np.real(v)) for lab, v in dec.items()}
        out.append(Multiplet(float(eps[start]), stop - start, char, dec_real))
        start = stop
    return out
