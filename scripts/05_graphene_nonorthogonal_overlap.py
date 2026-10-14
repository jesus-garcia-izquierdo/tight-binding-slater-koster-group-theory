"""
05_graphene_nonorthogonal_overlap.py -- What a non-orthogonal LCAO basis does
to the bands: the generalised eigenproblem H C = eps S C.

Physics (Sec. 4.4 and Appendix D of the notes)
----------------------------------------------
Real atomic orbitals centred on neighbouring atoms overlap,
<phi_A|phi_B> = s != 0. For graphene with NN hopping t and overlap s,

    H(k) = [[eps_p, t g(k)], [t g^*(k), eps_p]],   S(k) = [[1, s g(k)], [s g^*(k), 1]],

with the geometric structure factor g(k) = sum_j e^{-i k.delta_j}. The secular
equation det(H - eps S) = 0 gives

    eps_pm(k) = (eps_p +- t|g|) / (1 +- s|g|),

so the bonding (valence) band is compressed and the antibonding band is
stretched: the basis non-orthogonality breaks electron-hole symmetry, an effect
visible in ARPES and in first-principles bands of graphene.

The generalised problem can be reduced to an ordinary one by Loewdin's
symmetric orthogonalisation X = S^{-1/2}:  H' = X^dagger H X,  H' C' = eps C'
(Appendix D). We check that both routes give the same eigenvalues.

Data types: (N_k, 2) arrays of energies; 2x2 complex matrices H(k), S(k).
"""

import os
import sys

import numpy as np
from scipy.linalg import fractional_matrix_power

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_HONEYCOMB, k_path  # noqa: E402
from tbsk.models import graphene_pz  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, band_axes, plot_bands, plt, save  # noqa: E402


def main() -> None:
    apply_style()
    t, s = -3.033, 0.129          # Saito-Dresselhaus pi parameters
    g0 = graphene_pz(t=t, s=0.0)  # orthogonal reference
    g1 = graphene_pz(t=t, s=s)    # non-orthogonal
    cr = g1.crystal
    kc, kd, ticks = k_path(cr, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 80)
    E0, E1 = g0.bands(kc), g1.bands(kc)

    # analytic formula with |g| = |f_l| / |t|
    gabs = np.array([abs(g0.h_k(k)[0, 1]) / abs(t) for k in kc])
    Ean = np.column_stack([(t * gabs) / (1 + s * gabs), (-t * gabs) / (1 - s * gabs)])
    Ean = np.sort(Ean, axis=1)
    print(f"max |numerical - (eps_p +- t|g|)/(1 +- s|g|)| = {np.max(np.abs(E1 - Ean)):.2e} eV")

    # Loewdin orthogonalisation check at a generic k
    k = cr.frac_to_cart_k([0.17, 0.41])
    H, S = g1.h_k(k), g1.s_k(k)
    X = fractional_matrix_power(S, -0.5)
    e_low = np.linalg.eigvalsh(X.conj().T @ H @ X)
    print(f"Loewdin S^(-1/2) vs generalised eigh: max diff = {np.max(np.abs(e_low - g1.solve(k)[0])):.2e} eV")

    w0 = (E0[:, 1].max(), -E0[:, 0].min())
    w1 = (E1[:, 1].max(), -E1[:, 0].min())
    print(f"orthogonal:     conduction width {w0[0]:.3f}, valence width {w0[1]:.3f} eV (symmetric)")
    print(f"non-orthogonal: conduction width {w1[0]:.3f}, valence width {w1[1]:.3f} eV (e-h asymmetric)")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    plot_bands(ax[0], kd, E0, color=SERIES[0], label="s = 0", lw=1.2)
    plot_bands(ax[0], kd, E1, color=SERIES[1], label=f"s = {s}")
    ax[0].plot(kd[::14], Ean[::14], "o", ms=3, color=SERIES[2])
    ax[0].plot([], [], "o", ms=3, color=SERIES[2], label="analytic")
    band_axes(ax[0], kd, ticks)
    ax[0].axhline(0, color=INK2, lw=0.8, ls="--")
    ax[0].legend(fontsize=8, loc="lower center")
    ax[0].set_title(r"(a) $\pi$ bands with and without overlap")

    ax[1].plot(kd, E1[:, 1] + E1[:, 0], color=SERIES[1])
    ax[1].plot(kd, E0[:, 1] + E0[:, 0], color=SERIES[0])
    band_axes(ax[1], kd, ticks, ylabel=r"$\varepsilon_+ + \varepsilon_-$ (eV)")
    ax[1].set_title("(b) electron-hole asymmetry  ($=0$ if $s=0$)")
    fig.tight_layout()
    save(fig, "05_graphene_nonorthogonal.png")


if __name__ == "__main__":
    main()
