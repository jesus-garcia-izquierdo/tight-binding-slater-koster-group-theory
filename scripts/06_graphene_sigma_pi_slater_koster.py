"""
06_graphene_sigma_pi_slater_koster.py -- Graphene with the full valence basis
(2s, 2px, 2py, 2pz): sigma (sp2) and pi bands from Slater-Koster integrals.

Physics (Chap. 3-4 of the notes)
--------------------------------
Each carbon contributes four orbitals: the Bloch Hamiltonian is 8x8. Two
symmetry facts organise the spectrum before any diagonalisation:

1. The horizontal mirror M_h (z -> -z) is a symmetry of the flat layer.
   s, px, py are even and pz is odd, so H(k) is block diagonal for every k:
   a 6x6 sigma block (the sp2 "chemical" bonds) and a 2x2 pi block. In the
   language of group theory the pi states carry irreps with a double prime
   ('', odd under sigma_h), the sigma states single-prime irreps.
2. Because of (1), the pi bands of this 4-orbital model coincide *exactly*
   with those of the p_z-only model with t = V_pp_pi and s = S_pp_pi. The
   minimal model of script 03 is not an approximation within this level of
   theory, it is a symmetry-exact reduction.

The sigma bands (three bonding, three antibonding) are the extended-crystal
counterpart of the three sp2 bonds per atom; the strong head-on overlap gives a
large bonding-antibonding splitting, whereas the lateral pz-pz overlap gives the
narrower pi bands that cross at the Fermi level (Sec. 3.5, "a chemistry view of
solids").

Orbital character: for a non-orthogonal basis the Mulliken weight of orbital a
in state n is w_a = Re[ C_a^* (S C)_a ], with sum_a w_a = 1.

Data types: (N_k, 8) energies, (N_k, 8) pz weights (floats in [0, 1]).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_HONEYCOMB, k_path  # noqa: E402
from tbsk.models import graphene_pz, graphene_sp, symmetry_graphene  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, band_axes, plt, save  # noqa: E402
from tbsk.symmetry import classify_multiplets  # noqa: E402


def mulliken_weights(model, k, orbital: str) -> tuple[np.ndarray, np.ndarray]:
    eps, C = model.solve(k)
    S = model.s_k(k)
    idx = [n for n, (_, o) in enumerate(model.orbital_list) if o == orbital]
    W = np.real(np.conj(C) * (S @ C))  # W[a, n]
    return eps, W[idx, :].sum(axis=0)


def main() -> None:
    apply_style()
    gs = graphene_sp(non_orthogonal=True)
    gpz = graphene_pz(t=-3.033, s=0.129)
    cr = gs.crystal
    kc, kd, ticks = k_path(cr, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 80)

    E, Wpz = [], []
    for k in kc:
        e, w = mulliken_weights(gs, k, "pz")
        E.append(e)
        Wpz.append(w)
    E, Wpz = np.array(E), np.array(Wpz)

    # the pi bands of the 8x8 model = bands of the 2x2 pz model
    Epi = np.array([np.sort(e[w > 0.5]) for e, w in zip(E, Wpz)])
    err = np.max(np.abs(Epi - gpz.bands(kc)))
    print(f"pz-character bands of the sp model vs pz-only model: max diff = {err:.2e} eV")
    print(f"pz weights are exactly 0 or 1 (M_h decoupling): max min(w,1-w) = "
          f"{np.max(np.minimum(Wpz, 1 - Wpz)):.1e}")

    for P in ["Γ", "K"]:
        k = cr.frac_to_cart_k(POINTS_HONEYCOMB[P])
        ops, table = symmetry_graphene(gs, k, P)
        print(f"\n{P}: {table.name}")
        for mu in classify_multiplets(gs, k, ops, table, tol_e=1e-5):
            print(f"   eps = {mu.energy:8.3f} eV  g = {mu.degeneracy}  {mu.label()}")

    fig, ax = plt.subplots(figsize=(6.4, 5))
    Esig = np.array([np.sort(e[w < 0.5]) for e, w in zip(E, Wpz)])  # 6 sigma bands
    for n in range(Esig.shape[1]):
        ax.plot(kd, Esig[:, n], color=SERIES[0], lw=1.3)
    for n in range(Epi.shape[1]):
        ax.plot(kd, Epi[:, n], color=SERIES[1], lw=1.8)
    ax.plot([], [], color=SERIES[0], label=r"$\sigma$ (s, p$_x$, p$_y$; even under $M_h$)")
    ax.plot([], [], color=SERIES[1], label=r"$\pi$ (p$_z$; odd under $M_h$)")
    ax.axhline(0, color=INK2, lw=0.8, ls="--")
    band_axes(ax, kd, ticks)
    ax.set_ylim(-20, 22)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax.set_title(r"Graphene, basis $\{2s,2p_x,2p_y,2p_z\}$: $\sigma$ + $\pi$ bands (non-orthogonal SK)")
    save(fig, "06_graphene_sigma_pi.png")


if __name__ == "__main__":
    main()
