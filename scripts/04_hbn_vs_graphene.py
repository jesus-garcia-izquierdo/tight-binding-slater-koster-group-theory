"""
04_hbn_vs_graphene.py -- Same lattice, different atoms: graphene (semimetal)
versus hexagonal boron nitride (insulator, "white graphene").

Physics in one paragraph
------------------------
h-BN has exactly the honeycomb geometry of graphene, but the two sublattices
are occupied by different atoms: boron (less electronegative, p_z level
higher) and nitrogen (p_z level lower). The minimal model only changes the
diagonal of the 2x2 Hamiltonian,

    H(k) = [[eps_B, f(k)], [f(k)^*, eps_N]],
    eps_pm(k) = (eps_B + eps_N)/2 +- sqrt( ((eps_B - eps_N)/2)^2 + |f(k)|^2 ).

At K, f = 0 and the two levels are simply eps_B and eps_N: a gap
Delta = |eps_B - eps_N| opens exactly where graphene had its Dirac point.
Intuition: in graphene an electron at K "cannot decide" between the A and B
sites because both cost the same energy; in h-BN the N site is cheaper, so the
valence band lives mostly on N and the conduction band mostly on B
(script prints the sublattice weights).

Group theory: graphene's little group at K is D3h and the two states form the
2D irrep E''. Exchanging B and N is no longer a symmetry of h-BN, so the little
group of K shrinks to C3h, whose irreps are all one-dimensional
(E(1)'', E(2)''). Nothing forces the two states to stay together: they split.

Data types: (N_k, 2) energies; 1D scans of Delta; (N_E,) DOS arrays.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_HONEYCOMB, k_path, uniform_mesh  # noqa: E402
from tbsk.models import graphene_pz, hbn_pz, symmetry_graphene, symmetry_hbn  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, band_axes, plot_bands, plt, save  # noqa: E402
from tbsk.statistics import dos_gaussian  # noqa: E402
from tbsk.symmetry import classify_multiplets  # noqa: E402


def main() -> None:
    apply_style()
    t, a = -2.7, 1.45
    gr = graphene_pz(t=t, a_cc=a)                      # same geometry for a clean comparison
    bn = hbn_pz(eps_B=2.3, eps_N=-2.3, t=t, a_bn=a)    # Delta = 4.6 eV (illustrative)
    cr = bn.crystal
    kc, kd, ticks = k_path(cr, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 80)
    K = cr.frac_to_cart_k(POINTS_HONEYCOMB["K"])

    Egr, Ebn = gr.bands(kc), bn.bands(kc)
    gap = Ebn[:, 1].min() - Ebn[:, 0].max()
    print(f"h-BN gap = {gap:.4f} eV (theory |eps_B - eps_N| = 4.6 eV; experiment ~6 eV, see part 8 of the notes)")

    # where do the electrons live? sublattice weights at K
    for P in ["Γ", "K"]:
        eps, C = bn.solve(cr.frac_to_cart_k(POINTS_HONEYCOMB[P]))
        for n, lab in enumerate(["valence", "conduction"]):
            w = np.abs(C[:, n]) ** 2
            print(f"   {lab:10s} band at {P}: weight on B = {w[0]:.2f}, on N = {w[1]:.2f}")

    # --- group theory at K -----------------------------------------------------
    for name, model, sym in [("graphene", gr, symmetry_graphene), ("h-BN", bn, symmetry_hbn)]:
        ops, table = sym(model, K, "K", a)
        out = ", ".join(f"{m.energy:+.2f} eV {m.label()} (g={m.degeneracy})"
                        for m in classify_multiplets(model, K, ops, table))
        print(f"{name:8s}: little group of K = {table.name:4s} -> {out}")

    # --- gap vs Delta ---------------------------------------------------------------
    deltas = np.linspace(0, 6, 25)
    gaps = np.array([np.diff(hbn_pz(D / 2, -D / 2, t, a).bands([K])[0])[0] for D in deltas])
    print(f"max |gap(K) - Delta| over the scan = {np.max(np.abs(gaps - deltas)):.2e} eV")

    # --- DOS ----------------------------------------------------------------------
    mesh = uniform_mesh(cr, 200)
    eg = np.linspace(-9.5, 9.5, 761)
    dgr = dos_gaussian(gr.bands(mesh), eg, 0.07)
    dbn = dos_gaussian(bn.bands(mesh), eg, 0.07)

    fig = plt.figure(figsize=(13, 4.0))
    gsp = fig.add_gridspec(1, 3, width_ratios=[1.8, 0.8, 1.1])
    ax0 = fig.add_subplot(gsp[0])
    plot_bands(ax0, kd, Egr, color=SERIES[0], label="graphene (C–C)", lw=1.2)
    plot_bands(ax0, kd, Ebn, color=SERIES[1], label="h-BN (B–N)")
    ax0.axhspan(Ebn[:, 0].max(), Ebn[:, 1].min(), color="#eeeeec", zorder=0)
    band_axes(ax0, kd, ticks)
    ax0.annotate(r"E$''$ (D$_{3h}$): forced degeneracy", xy=(ticks[1][0], 0), xytext=(ticks[1][0] + 0.12, -1.6),
                 fontsize=8, arrowprops=dict(arrowstyle="->", color=INK2))
    ax0.annotate(r"E$^{(1)}{}''$ / E$^{(2)}{}''$ (C$_{3h}$): free to split", xy=(ticks[1][0], 2.3),
                 xytext=(ticks[1][0] + 0.12, 5.6), fontsize=8, arrowprops=dict(arrowstyle="->", color=INK2))
    ax0.legend(fontsize=8, loc="lower center")
    ax0.set_title("(a) one lattice, two materials")

    ax1 = fig.add_subplot(gsp[1], sharey=ax0)
    ax1.plot(dgr, eg, color=SERIES[0], lw=1.2)
    ax1.plot(dbn, eg, color=SERIES[1])
    ax1.tick_params(labelleft=False)
    ax1.set_xlabel("DOS (states/eV/cell)")
    ax1.set_title("(b) DOS: gap in h-BN")

    ax2 = fig.add_subplot(gsp[2])
    ax2.plot(deltas, deltas, color=SERIES[0], label=r"$\Delta$")
    ax2.plot(deltas[::2], gaps[::2], "o", ms=4, color=SERIES[1], label="numerical gap at K")
    ax2.set_xlabel(r"$\Delta=\varepsilon_B-\varepsilon_N$ (eV)")
    ax2.set_ylabel("gap (eV)")
    ax2.legend(fontsize=8)
    ax2.set_title("(c) the gap equals the on-site difference")
    fig.tight_layout()
    save(fig, "04_hbn_vs_graphene.png")


if __name__ == "__main__":
    main()
