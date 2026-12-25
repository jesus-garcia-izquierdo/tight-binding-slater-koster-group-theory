"""
models.py -- The concrete materials of the project, each one a few lines on
top of the generic machinery, together with the symmetry setting (group
generators, fixed point, character tables) needed to label its bands.

Units: energies in eV, lengths in Angstrom.

Parameter sources (see documents_*/ for the full references)
------------------------------------------------------------
* Graphene p_z: t = -2.7 eV (Castro Neto et al., RMP 81, 109 (2009));
  optional overlap s = 0.129 (Saito, Dresselhaus & Dresselhaus, "Physical
  Properties of Carbon Nanotubes", 1998).
* Graphene s, p (sigma + pi): Saito et al. (1998) two-centre parameters,
  converted to the canonical Slater-Koster sign convention (lobes oriented
  along +z for both atoms): V_ss_sigma = -6.769, V_sp_sigma = +5.580,
  V_pp_sigma = +5.037, V_pp_pi = -3.033 eV, S_ss = 0.212, S_sp = -0.102,
  S_pp_sigma = -0.146, S_pp_pi = 0.129, eps_2s = -8.868, eps_2p = 0.
* h-BN p_z: on-site energies eps_B - eps_N = 4.6 eV, t = -2.7 eV: a minimal
  model whose K-point gap equals |eps_B - eps_N| (illustrative values).
* C, Si, Ge sp3s*: Vogl, Hjalmarson & Dow, J. Phys. Chem. Solids 44, 365 (1983),
  converted from their (V_ss, V_sp, V_xx, V_xy, V_s*p) to two-centre SK
  integrals using the tetrahedral direction cosines l = m = n = 1/sqrt(3):
      V_ss = 4 V_ss_sigma, V_sp = (4/sqrt3) V_sp_sigma,
      V_xx = (4/3)(V_pp_sigma + 2 V_pp_pi), V_xy = (4/3)(V_pp_sigma - V_pp_pi).
"""

from __future__ import annotations

import numpy as np

from .hamiltonian import TightBindingModel
from .lattice import NEAREST_NEIGHBOUR, chain_1d, cubic, diamond, honeycomb, square_lattice
from .point_groups import (group_Cnv, group_Oh, group_Td, table_C3h, table_D2h, table_D3h, table_D4h,
                           table_D6h, table_Oh, table_Td)
from .slater_koster import SKParameters
from .symmetry import SymOp, little_group, ops_about_point

# ---------------------------------------------------------------------------
# 1D chains
# ---------------------------------------------------------------------------

def chain_model(t: float = -1.0, eps0: float = 0.0, a: float = 1.0, n_atoms: int = 1) -> TightBindingModel:
    """Monatomic s-chain with nearest-neighbour hopping t; n_atoms > 1 builds a
    supercell of the *same* physical system (band folding, Sec. 2.5)."""
    cr = chain_1d(a, ("s",), n_atoms)
    m = TightBindingModel(cr)
    for i in range(n_atoms):
        m.set_onsite(i, {"s": eps0})
    for i in range(n_atoms):
        j = (i + 1) % n_atoms
        cell = 1 if j == 0 else 0  # bond leaving the supercell
        m.add_hopping([cell], i, "s", j, "s", t)
    return m


def dimerized_chain(t1: float = -1.2, t2: float = -0.8, a: float = 1.0) -> TightBindingModel:
    """Chain with alternating hoppings (Peierls dimerisation / SSH model):
    the doubled cell opens a gap 2|t1 - t2| at the folded zone edge."""
    cr = chain_1d(a, ("s",), 2)
    m = TightBindingModel(cr)
    m.add_hopping([0], 0, "s", 1, "s", t1)   # intra-cell
    m.add_hopping([1], 1, "s", 0, "s", t2)   # inter-cell
    return m


# ---------------------------------------------------------------------------
# Square lattice with s, px, py, pz (Sec. 4.1 of the notes)
# ---------------------------------------------------------------------------
SQUARE_SP_DEFAULT = dict(eps_s=-4.0, eps_p=2.0, Vsss=-1.0, Vsps=1.2, Vpps=1.5, Vppp=-0.4)


def square_sp_model(a: float = 1.0, **kw) -> TightBindingModel:
    p = {**SQUARE_SP_DEFAULT, **kw}
    cr = square_lattice(a)
    m = TightBindingModel(cr)
    m.set_onsite(0, {"s": p["eps_s"], "px": p["eps_p"], "py": p["eps_p"], "pz": p["eps_p"]})
    sk = SKParameters({("s", "s", "sigma"): p["Vsss"], ("s", "p", "sigma"): p["Vsps"],
                       ("p", "p", "sigma"): p["Vpps"], ("p", "p", "pi"): p["Vppp"]})
    m.add_slater_koster(a, {("X", "X"): sk})
    return m


def square_sp_analytic(kx_frac: np.ndarray, ky_frac: np.ndarray, **kw) -> dict[str, np.ndarray]:
    """Closed-form blocks of Eq. (4.2): A, B, C, D, E (k in units of pi/a)."""
    p = {**SQUARE_SP_DEFAULT, **kw}
    cx, cy = np.cos(np.pi * kx_frac), np.cos(np.pi * ky_frac)
    return {
        "A": p["eps_s"] + 2 * p["Vsss"] * (cx + cy),
        "B": 2j * p["Vsps"] * np.sin(np.pi * kx_frac),
        "C": p["eps_p"] + 2 * p["Vpps"] * cx + 2 * p["Vppp"] * cy,
        "D": p["eps_p"] + 2 * p["Vppp"] * cx + 2 * p["Vpps"] * cy,
        "E": p["eps_p"] + 2 * p["Vppp"] * (cx + cy),
    }


# ---------------------------------------------------------------------------
# Honeycomb: graphene and h-BN
# ---------------------------------------------------------------------------
A_CC = 1.42  # C-C distance (Angstrom)


def graphene_pz(t: float = -2.7, s: float = 0.0, t2: float = 0.0, eps_p: float = 0.0,
                a_cc: float = A_CC) -> TightBindingModel:
    """pi-band model of graphene: p_z on A and B, NN hopping t (= V_pp_pi),
    optional NN overlap s (non-orthogonal basis) and NNN hopping t2."""
    cr = honeycomb(a_cc, ("C", "C"), ("pz",))
    m = TightBindingModel(cr)
    m.set_onsite("A", {"pz": eps_p})
    m.set_onsite("B", {"pz": eps_p})
    hop = {("C", "C"): SKParameters({("p", "p", "pi"): t})}
    ovl = {("C", "C"): SKParameters({("p", "p", "pi"): s})} if s != 0 else None
    nb = m.add_slater_koster(a_cc, hop, ovl)
    assert nb == 6, "each of the 2 atoms must have 3 nearest neighbours"
    if t2 != 0:
        m.add_slater_koster(np.sqrt(3) * a_cc, {("C", "C"): SKParameters({("p", "p", "pi"): t2})})
    return m


def hbn_pz(eps_B: float = 2.3, eps_N: float = -2.3, t: float = -2.7, a_bn: float = 1.45) -> TightBindingModel:
    """Minimal p_z model of hexagonal boron nitride (site A = B, site B = N)."""
    cr = honeycomb(a_bn, ("B", "N"), ("pz",))
    m = TightBindingModel(cr)
    m.set_onsite("A", {"pz": eps_B})
    m.set_onsite("B", {"pz": eps_N})
    sk = SKParameters({("p", "p", "pi"): t})
    m.add_slater_koster(a_bn, {("B", "N"): sk, ("N", "B"): sk})
    return m


GRAPHENE_SP_SAITO = dict(
    eps_s=-8.868, eps_p=0.0,
    H={("s", "s", "sigma"): -6.769, ("s", "p", "sigma"): 5.580,
       ("p", "p", "sigma"): 5.037, ("p", "p", "pi"): -3.033},
    S={("s", "s", "sigma"): 0.212, ("s", "p", "sigma"): -0.102,
       ("p", "p", "sigma"): -0.146, ("p", "p", "pi"): 0.129},
)


def graphene_sp(non_orthogonal: bool = True, a_cc: float = A_CC) -> TightBindingModel:
    """Four-orbital (2s, 2px, 2py, 2pz) Slater-Koster model of graphene:
    sigma (sp2) and pi (pz) bands. M_h symmetry decouples pz from s, px, py."""
    p = GRAPHENE_SP_SAITO
    cr = honeycomb(a_cc, ("C", "C"), ("s", "px", "py", "pz"))
    m = TightBindingModel(cr)
    for site in ("A", "B"):
        m.set_onsite(site, {"s": p["eps_s"], "px": p["eps_p"], "py": p["eps_p"], "pz": p["eps_p"]})
    ovl = {("C", "C"): SKParameters(p["S"])} if non_orthogonal else None
    m.add_slater_koster(a_cc, {("C", "C"): SKParameters(p["H"])}, ovl)
    return m


# ---------------------------------------------------------------------------
# Tetrahedral semiconductors C, Si, Ge: sp3s* model of Vogl et al. (1983)
# ---------------------------------------------------------------------------
# Parameters (eV) of Table I of Vogl, Hjalmarson & Dow, J. Phys. Chem. Solids 44, 365 (1983);
# a = cubic lattice constant (Angstrom).
VOGL = {
    "C": dict(Es=-4.5450, Ep=3.8400, Es_star=11.3700, Vss=-22.7250, Vxx=3.8400, Vxy=11.6700,
              Vsp=15.2206, Vs_star_p=8.2109, a=3.567),
    "Si": dict(Es=-4.2000, Ep=1.7150, Es_star=6.6850, Vss=-8.3000, Vxx=1.7150, Vxy=4.5750,
               Vsp=5.7292, Vs_star_p=5.3749, a=5.431),
    "Ge": dict(Es=-5.8800, Ep=1.6100, Es_star=6.3900, Vss=-6.7800, Vxx=1.6100, Vxy=4.9000,
               Vsp=5.4649, Vs_star_p=5.2191, a=5.658),
}
VOGL_SI = VOGL["Si"]
# Experimental fundamental gaps at low T (eV) and position of the conduction minimum
EXPERIMENTAL_GAPS = {"C": (5.48, "Δ (near X)"), "Si": (1.17, "Δ (near X)"), "Ge": (0.74, "L")}


def vogl_to_slater_koster(v: dict) -> dict:
    s3 = np.sqrt(3.0)
    pp_sum = 0.75 * v["Vxx"]   # V_pps + 2 V_ppp
    pp_dif = 0.75 * v["Vxy"]   # V_pps - V_ppp
    Vppp = (pp_sum - pp_dif) / 3.0
    return {
        ("s", "s", "sigma"): v["Vss"] / 4.0,
        ("s", "p", "sigma"): s3 * v["Vsp"] / 4.0,
        ("s*", "p", "sigma"): s3 * v["Vs_star_p"] / 4.0,
        ("p", "p", "sigma"): pp_dif + Vppp,
        ("p", "p", "pi"): Vppp,
    }


def tetrahedral_semiconductor(element: str = "Si") -> TightBindingModel:
    """Diamond-structure C, Si or Ge with the sp3s* basis (10 orbitals per cell)."""
    v = VOGL[element]
    cr = diamond(v["a"], (element, element), ("s", "px", "py", "pz", "s*"))
    m = TightBindingModel(cr)
    for site in ("A", "B"):
        m.set_onsite(site, {"s": v["Es"], "px": v["Ep"], "py": v["Ep"], "pz": v["Ep"], "s*": v["Es_star"]})
    nb = m.add_slater_koster(np.sqrt(3) / 4 * v["a"],
                             {(element, element): SKParameters(vogl_to_slater_koster(v))})
    assert nb == 8, "diamond: 4 nearest neighbours per atom"
    return m


def silicon_sp3s_star(a_cubic: float = 5.431) -> TightBindingModel:
    return tetrahedral_semiconductor("Si")


# ---------------------------------------------------------------------------
# Simple metals: one s band on the three cubic lattices
# ---------------------------------------------------------------------------

def cubic_s_band(kind: str = "sc", t: float = -1.0, a: float = 1.0) -> TightBindingModel:
    """One s orbital per site, nearest-neighbour hopping t (V_ss_sigma).

    Band bottom at Gamma, eps(Gamma) = z t; band width W = 2 z |t| (SC, BCC)
    or 16|t| (FCC, whose band is asymmetric: geometric frustration).
    """
    cr = cubic(kind, a, ("s",))
    m = TightBindingModel(cr)
    d, z = NEAREST_NEIGHBOUR[kind]
    nb = m.add_slater_koster(d * a, {("X", "X"): SKParameters({("s", "s", "sigma"): t})})
    assert nb == z
    return m


# ---------------------------------------------------------------------------
# Cubic perovskites ABO3: d orbitals of the B ion on a simple cubic lattice
# ---------------------------------------------------------------------------
# Effective d-d model: the B-O-B hopping through oxygen is folded into effective
# Slater-Koster integrals between neighbouring B ions. Values are representative
# of SrVO3 (t2g band width ~2 eV; 10Dq ~ 3 eV); see part 8 of the lecture notes.
PEROVSKITE_DEFAULT = dict(eps_t2g=0.0, eps_eg=3.0, Vdds=-0.60, Vddp=-0.27, Vddd=0.03, a=3.84)


def perovskite_d_model(**kw) -> TightBindingModel:
    p = {**PEROVSKITE_DEFAULT, **kw}
    d = ("dxy", "dyz", "dzx", "dx2-y2", "d3z2-r2")
    cr = cubic("sc", p["a"], d, species="B")
    m = TightBindingModel(cr)
    m.set_onsite(0, {"dxy": p["eps_t2g"], "dyz": p["eps_t2g"], "dzx": p["eps_t2g"],
                     "dx2-y2": p["eps_eg"], "d3z2-r2": p["eps_eg"]})
    sk = SKParameters({("d", "d", "sigma"): p["Vdds"], ("d", "d", "pi"): p["Vddp"],
                       ("d", "d", "delta"): p["Vddd"]})
    nb = m.add_slater_koster(p["a"], {("B", "B"): sk})
    assert nb == 6
    return m


# ---------------------------------------------------------------------------
# Symmetry settings: (operations of the little group, character table)
# ---------------------------------------------------------------------------

def honeycomb_center(a_cc: float) -> np.ndarray:
    """Centre of a hexagon, the fixed point of the D6h (graphene) / D3h (h-BN) operations."""
    return np.array([np.sqrt(3) / 2 * a_cc, -a_cc / 2, 0.0])


def symmetry_square(model: TightBindingModel, k: np.ndarray, point: str):
    ops_all = ops_about_point(group_Cnv(4, 0.0, with_mh=True), [0, 0, 0])  # D4h, 16 ops
    ops = little_group(model.crystal, ops_all, k)
    table = {"Γ": table_D4h(0.0), "M": table_D4h(0.0), "X": table_D2h(0.0)}[point]
    return ops, table


def symmetry_graphene(model: TightBindingModel, k: np.ndarray, point: str, a_cc: float = A_CC):
    # D6h about the hexagon centre; sigma_v planes contain atoms (30 deg + 60 n).
    ops_all = ops_about_point(group_Cnv(6, 30.0, with_mh=True), honeycomb_center(a_cc))
    ops = little_group(model.crystal, ops_all, k)
    table = {"Γ": table_D6h(30.0), "K": table_D3h(), "K'": table_D3h(),
             "M": table_D2h(90.0)}[point]
    return ops, table


def symmetry_hbn(model: TightBindingModel, k: np.ndarray, point: str, a_bn: float = 1.45):
    # D3h about the hexagon centre: the vertical mirrors contain one B and one N.
    ops_all = ops_about_point(group_Cnv(3, 30.0, with_mh=True), honeycomb_center(a_bn))
    ops = little_group(model.crystal, ops_all, k)
    table = {"Γ": table_D3h(), "K": table_C3h(), "K'": table_C3h()}[point]
    return ops, table


def symmetry_silicon_gamma(model: TightBindingModel):
    """Td site symmetry of an Si atom (origin at atom A) acting at Gamma."""
    ops = [SymOp(R) for R in group_Td()]
    return ops, table_Td()


def symmetry_cubic(model: TightBindingModel, k: np.ndarray, point: str):
    """Oh about the atom at the origin (SC/BCC/FCC with one atom per cell, or the
    B site of a cubic perovskite). Little groups: Oh at Gamma (and R, H), D4h at
    X, M (taken with the four-fold axis along z), otherwise an error is raised."""
    ops = little_group(model.crystal, [SymOp(R) for R in group_Oh()], k)
    table = {48: table_Oh(), 16: table_D4h(0.0)}.get(len(ops))
    if table is None:
        raise ValueError(f"little group of order {len(ops)} not tabulated for point {point}")
    return ops, table
