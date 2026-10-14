"""
08_tetrahedral_semiconductors_C_Si_Ge.py -- Diamond, silicon and germanium:
same structure, same model, gaps from 5.5 eV to 0.7 eV.

Physics in one paragraph
------------------------
C, Si and Ge (group IV) crystallise in the diamond structure: every atom has
four neighbours at the corners of a tetrahedron, the geometry of the sp3
hybrids. Chemist's picture: each pair of facing sp3 hybrids forms a bonding
and an antibonding orbital; the 4 valence electrons per atom fill exactly the
bonding states (valence bands) and leave the antibonding ones empty
(conduction bands). The gap is a "smeared" bonding-antibonding splitting.
Going down the column (C -> Si -> Ge) the atoms get bigger, the bonds longer
and the hoppings weaker: the splitting, and the gap, shrink.

We use the sp3s* model of Vogl, Hjalmarson and Dow (1983): s, px, py, pz plus
an excited s* orbital that brings down the conduction band away from Gamma and
reproduces the *indirect* gaps:
    C : ~5.3 eV, minimum along Gamma-X   (exp. 5.48 eV)
    Si: ~1.17 eV, minimum along Gamma-X  (exp. 1.17 eV)
    Ge: ~0.77 eV, minimum at L           (exp. 0.74 eV)

Group theory at Gamma (site symmetry T_d of each atom): the top of the valence
band is a three-fold degenerate T2 multiplet (p-like, "Gamma_25'" in the
classic Bouckaert-Smoluchowski-Wigner notation), the lowest valence state is
A1 (s-like bonding, Gamma_1). The degeneracy 3 is not an accident: three p
orbitals pointing along x, y, z are equivalent under the cubic rotations.

Data types: (N_k, 10) energies; dict of gaps.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_FCC, k_path, uniform_mesh  # noqa: E402
from tbsk.models import EXPERIMENTAL_GAPS, VOGL, symmetry_silicon_gamma, tetrahedral_semiconductor  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, band_axes, plot_bands, plt, save  # noqa: E402
from tbsk.statistics import dos_gaussian  # noqa: E402
from tbsk.symmetry import classify_multiplets  # noqa: E402


def main() -> None:
    apply_style()
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 4.0), gridspec_kw={"width_ratios": [1, 1, 1, 0.75]})
    gaps_tb = {}
    for i, el in enumerate(["C", "Si", "Ge"]):
        m = tetrahedral_semiconductor(el)
        cr = m.crystal
        kc, kd, ticks = k_path(cr, POINTS_FCC, ["L", "Γ", "X", "W", "K", "Γ"], 70)
        E = m.bands(kc)
        vbm = E[:, 3].max()
        E -= vbm
        icb = int(np.argmin(E[:, 4]))
        gaps_tb[el] = E[icb, 4]
        k_cbm = kc[icb] / (2 * np.pi / VOGL[el]["a"])

        ops, table = symmetry_silicon_gamma(m)
        mult = classify_multiplets(m, np.zeros(3), ops, table, tol_e=1e-5)
        labels = ", ".join(f"{mu.energy - vbm:+.2f} {mu.label()}" for mu in mult[:4])
        mesh = uniform_mesh(cr, 14, shift=True)
        nval = 2 * np.sum(m.bands(mesh) - vbm < 1e-6) / len(mesh)
        print(f"{el:2s}: gap = {gaps_tb[el]:.3f} eV (exp {EXPERIMENTAL_GAPS[el][0]} eV), CBM at k = "
              f"{np.round(k_cbm, 2)} 2pi/a; valence electrons/cell = {nval:.0f}; Gamma (Td): {labels}")

        a_ = ax[i]
        plot_bands(a_, kd, E[:, :4], color=SERIES[0])
        plot_bands(a_, kd, E[:, 4:], color=SERIES[1])
        a_.axhspan(0, gaps_tb[el], color="#eeeeec", zorder=0)
        a_.plot(kd[icb], gaps_tb[el], "v", color=INK2, ms=5)
        g0 = [x for x, l_ in ticks if l_ == "Γ"][0]
        a_.annotate("T$_2$ (Γ$_{25'}$)", (g0, 0), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK2)
        band_axes(a_, kd, ticks)
        a_.set_ylim(-14 if el != "C" else -25, 8 if el != "C" else 14)
        a_.set_ylabel(r"$\varepsilon-E_{VBM}$ (eV)")
        a_.set_title(f"({'abc'[i]}) {el}: gap {gaps_tb[el]:.2f} eV")
    ax[0].plot([], [], color=SERIES[0], label="valence (bonding)")
    ax[0].plot([], [], color=SERIES[1], label="conduction (antibonding)")
    ax[0].legend(fontsize=7, loc="lower right")

    els = ["C", "Si", "Ge"]
    x = np.arange(3)
    ax[3].bar(x - 0.18, [gaps_tb[e] for e in els], 0.34, color=SERIES[0], label="tight-binding")
    ax[3].bar(x + 0.18, [EXPERIMENTAL_GAPS[e][0] for e in els], 0.34, color=SERIES[1], label="experiment")
    ax[3].set_xticks(x)
    ax[3].set_xticklabels(els)
    ax[3].set_ylabel("gap (eV)")
    ax[3].legend(fontsize=8)
    ax[3].set_title("(d) gap down group IV")
    ax[3].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "08_tetrahedral_semiconductors_C_Si_Ge.png")


if __name__ == "__main__":
    main()
