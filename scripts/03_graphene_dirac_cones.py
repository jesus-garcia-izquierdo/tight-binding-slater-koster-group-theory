"""
03_graphene_dirac_cones.py -- Graphene: the pi bands, the Dirac cones and why
graphene is a semimetal.

Physics in one paragraph
------------------------
Each carbon of the honeycomb lattice keeps one electron in a p_z orbital
(the other three form the sp2 sigma bonds of the plane). With one p_z per
atom and two atoms (A, B) per cell, H(k) is a 2x2 matrix

    H(k) = [[0, f(k)], [f(k)^*, 0]],   f(k) = t (1 + e^{-i k.a1} + e^{-i k.a2}),

i.e. a two-state system at every k: eps_pm(k) = +- |f(k)|. Two electrons per
cell fill the lower band exactly, so the Fermi level sits at eps = 0. At the
corners K and K' of the Brillouin zone the three phases of f(k) add up to zero
(three unit vectors at 120 degrees): both bands touch, and close to K the
dispersion is a cone, eps = +- hbar v_F |q| with hbar v_F = (3/2)|t| a.
No gap and no Fermi surface (only two points): a *semimetal*.

Group theory (little group of K = D3h): the two degenerate states at K carry
the 2D irrep E''. The touching is therefore not an accident of the value of t:
it is protected as long as the symmetry that exchanges the A and B sublattices
survives (compare with h-BN in script 04).

Data types
----------
* band energies: (N_k, 2) arrays; 2D maps: (N, N) arrays on a (kx, ky) grid
* irreps: list of tbsk.symmetry.Multiplet
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_HONEYCOMB, k_path, uniform_mesh  # noqa: E402
from tbsk.models import A_CC, graphene_pz, symmetry_graphene  # noqa: E402
from tbsk.plotting import INK, INK2, SERIES, apply_style, band_axes, plot_bands, plt, save  # noqa: E402
from tbsk.statistics import chemical_potential, dos_gaussian  # noqa: E402
from tbsk.symmetry import classify_multiplets  # noqa: E402

HBAR_EV_S = 6.582119569e-16  # hbar (eV s)


def main() -> None:
    apply_style()
    t, a = -2.7, A_CC
    g = graphene_pz(t=t)
    cr = g.crystal

    # --- bands and the analytic formula +-|f(k)| -----------------------------
    kc, kd, ticks = k_path(cr, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 80)
    E = g.bands(kc)
    fabs = np.array([abs(g.h_k(k)[0, 1]) for k in kc])
    print(f"max |numerical - (+-|f|)| = {np.max(np.abs(E - np.column_stack([-fabs, fabs]))):.2e} eV")
    print(f"band edges: Gamma = +-3|t| = +-{3 * abs(t):.2f} eV, M (van Hove) = +-|t| = +-{abs(t):.2f} eV")

    K = cr.frac_to_cart_k(POINTS_HONEYCOMB["K"])
    print(f"eps(K) = {np.round(g.bands([K])[0], 12)} eV -> the two bands touch (Dirac point)")

    # Fermi level for 2 electrons per cell (one p_z electron per carbon)
    mesh = uniform_mesh(cr, 240)
    Em = g.bands(mesh)
    print(f"Fermi level (2 e-/cell, T = 0): {chemical_potential(Em, 2.0, 0.0):+.3f} eV")

    # Fermi velocity from the slope of the cone
    dq = 1e-4
    slope = (g.bands([K + np.array([dq, 0, 0])])[0, 1] - g.bands([K])[0, 1]) / dq
    print(f"hbar v_F: numerical {slope:.4f} eV A, theory 3|t|a/2 = {1.5 * abs(t) * a:.4f} eV A"
          f"  -> v_F = {slope / HBAR_EV_S * 1e-10:.2e} m/s (~ c/340)")

    # --- group theory labels ---------------------------------------------------
    labels = {}
    for P in ["Γ", "M", "K"]:
        k = cr.frac_to_cart_k(POINTS_HONEYCOMB[P])
        ops, table = symmetry_graphene(g, k, P)
        mult = classify_multiplets(g, k, ops, table)
        labels[P] = [(m.energy, m.label()) for m in mult]
        print(f"{P}: little group {table.name:4s} -> " + ", ".join(f"{e:+.2f} eV {lab}" for e, lab in labels[P]))

    # --- DOS and 2D map of the conduction band ----------------------------------
    eg = np.linspace(-9, 9, 721)
    dos = dos_gaussian(Em, eg, sigma=0.06)
    kmax = 1.15 * np.linalg.norm(K)
    kx = np.linspace(-kmax, kmax, 301)
    KX, KY = np.meshgrid(kx, kx)
    kgrid = np.column_stack([KX.ravel(), KY.ravel(), 0 * KX.ravel()])
    Ec = g.bands(kgrid)[:, 1].reshape(KX.shape)

    fig = plt.figure(figsize=(13, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.9, 0.8, 1.25])
    ax0 = fig.add_subplot(gs[0])
    plot_bands(ax0, kd, E, color=SERIES[0], label="tight-binding")
    ax0.plot(kd[::12], -fabs[::12], "o", ms=3, color=SERIES[1])
    ax0.plot(kd[::12], fabs[::12], "o", ms=3, color=SERIES[1], label=r"$\pm|f(\mathbf{k})|$")
    ax0.axhline(0, color=INK2, lw=0.8, ls="--")
    ax0.text(kd[-1], 0.3, r"$E_F$", ha="right", fontsize=9, color=INK2)
    band_axes(ax0, kd, ticks)
    xpos = {lab: x for x, lab in ticks}
    for P, items in labels.items():
        for i, (e, lab) in enumerate(items):
            ax0.annotate(lab, (xpos[P], e), xytext=(4, 4 if e >= 0 else -11), textcoords="offset points",
                         fontsize=8, color=INK2)
    ax0.legend(fontsize=8, loc="lower center")
    ax0.set_title(r"(a) $\pi$ bands: valence full, conduction empty")

    ax1 = fig.add_subplot(gs[1], sharey=ax0)
    ax1.fill_betweenx(eg, 0, dos, where=eg <= 0, color=SERIES[0], alpha=0.25, lw=0)
    ax1.plot(dos, eg, color=SERIES[0])
    ax1.axhline(0, color=INK2, lw=0.8, ls="--")
    ax1.set_xlabel("DOS (states/eV/cell)")
    ax1.set_title(r"(b) DOS $\to0$ at $E_F$")
    ax1.tick_params(labelleft=False)

    ax2 = fig.add_subplot(gs[2])
    im = ax2.contourf(KX, KY, Ec, levels=24, cmap="Blues_r")
    ax2.contour(KX, KY, Ec, levels=[0.5, 1.0, 1.5], colors="white", linewidths=0.6)
    corners = np.array([cr.frac_to_cart_k(p) for p in ([1 / 3, 2 / 3], [-1 / 3, 1 / 3], [-2 / 3, -1 / 3],
                                                       [-1 / 3, -2 / 3], [1 / 3, -1 / 3], [2 / 3, 1 / 3],
                                                       [1 / 3, 2 / 3])])
    ax2.plot(corners[:, 0], corners[:, 1], color=INK, lw=1)
    for p, lab in [([1 / 3, 2 / 3], "K"), ([2 / 3, 1 / 3], "K'"), ([0, 0], "Γ")]:
        kk = cr.frac_to_cart_k(p)
        ax2.annotate(lab, kk[:2], xytext=(4, 4), textcoords="offset points", color=INK, fontsize=9)
    ax2.set_aspect("equal")
    ax2.grid(False)
    ax2.set_xlabel(r"$k_x$ (Å$^{-1}$)")
    ax2.set_ylabel(r"$k_y$ (Å$^{-1}$)")
    ax2.set_title(r"(c) $\varepsilon_+(\mathbf{k})$: cones at the 6 corners")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="eV")
    fig.tight_layout()
    save(fig, "03_graphene_dirac_cones.png")


if __name__ == "__main__":
    main()
