"""
02_square_lattice_sp_slater_koster.py -- s, px, py, pz on a square lattice:
Slater-Koster bands, analytic check (Table 4.1) and symmetry-protected
degeneracies (D4h at Gamma and M, D2h at X).

Physics
-------
With one atom per cell and orbitals {s, px, py, pz}, the Bloch Hamiltonian has
the block form of Eq. (4.2) of the notes,

        | A   B   0  0 |
H(k) =  | B*  C   0  0 |      along Gamma-X (k = (k,0) pi/a),
        | 0   0   D  0 |
        | 0   0   0  E |

with A = eps_s + 2V_ss_sigma (cos k_x a + cos k_y a), B = 2i V_sp_sigma sin k_x a,
C = eps_p + 2V_pp_sigma cos k_x a + 2V_pp_pi cos k_y a, etc. The zeros are not
an accident of the parameters but of symmetry: p_z is odd under the horizontal
mirror M_h and decouples everywhere (A1''/odd irreps); along Gamma-X the mirror
y -> -y separates p_y from (s, p_x).

Changing the SK parameters (panel b) moves the bands around but the
degeneracies at Gamma and M (two-dimensional irrep E_u carried by px, py)
survive: they are dictated by the little group, not by the numbers.

Data types
----------
* SK parameters: dict of floats (eV) -> tbsk.SKParameters
* symmetry: list of SymOp (3x3 matrix R, translation tau), CharacterTable
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_SQUARE, k_path  # noqa: E402
from tbsk.models import square_sp_analytic, square_sp_model, symmetry_square  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, band_axes, plot_bands, plt, save  # noqa: E402
from tbsk.symmetry import classify_multiplets  # noqa: E402


def analytic_bands_gamma_x(kfrac: np.ndarray, **p) -> np.ndarray:
    """Eigenvalues from the 2x2 (s, px) block plus the decoupled py and pz."""
    blk = square_sp_analytic(kfrac, 0 * kfrac, **p)
    A, B, C = blk["A"], blk["B"], blk["C"]
    disc = np.sqrt((A - C) ** 2 + 4 * np.abs(B) ** 2)
    e = np.column_stack([(A + C - disc) / 2, (A + C + disc) / 2, blk["D"], blk["E"]])
    return np.sort(e.real, axis=1)


def main() -> None:
    apply_style()
    model = square_sp_model()
    cr = model.crystal
    kc, kd, ticks = k_path(cr, POINTS_SQUARE, ["Γ", "X", "M", "Γ"], n_per_inv_angstrom=60)
    E = model.bands(kc)

    # --- analytic check along Gamma-X (Table 4.1, Delta line) --------------
    kfrac = np.linspace(0, 1, 41)  # k in units of pi/a
    kcart = np.column_stack([kfrac * np.pi, 0 * kfrac, 0 * kfrac])
    err = np.max(np.abs(model.bands(kcart) - analytic_bands_gamma_x(kfrac)))
    print(f"Gamma-X: max |numerical - Table 4.1| = {err:.2e} eV")

    # --- irreps at the high-symmetry points ---------------------------------
    labels = {}
    for P in ["Γ", "X", "M"]:
        k = cr.frac_to_cart_k(POINTS_SQUARE[P])
        ops, table = symmetry_square(model, k, P)
        print(f"\n{P}: little group {table.name} ({len(ops)} operations)")
        for mu in classify_multiplets(model, k, ops, table):
            print(f"   eps = {mu.energy:8.3f} eV   g = {mu.degeneracy}   {mu.label()}")
            labels.setdefault(P, []).append((mu.energy, mu.label()))

    # --- figure --------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    plot_bands(ax[0], kd, E, color=SERIES[0], label="SK numerical")
    sel = (kd <= ticks[1][0] + 1e-9)
    kk = kd[sel] / ticks[1][0]
    ax[0].plot(kd[sel][::10], analytic_bands_gamma_x(kk)[::10], "o", ms=3, color=SERIES[1])
    ax[0].plot([], [], "o", ms=3, color=SERIES[1], label="Table 4.1 (analytic)")
    band_axes(ax[0], kd, ticks)
    xpos = {lab: x for x, lab in ticks}
    for P, items in labels.items():
        for idx, (e, lab) in enumerate(items):
            ax[0].annotate(lab, (xpos[P], e), xytext=(4, 2 if idx % 2 == 0 else -10),
                           textcoords="offset points", fontsize=7, color=INK2)
    ax[0].set_title("(a) square lattice, s + p, Slater-Koster")
    ax[0].legend(fontsize=8, loc="lower right")

    # Panel b: vary V_sp_sigma -> bands change, degeneracies at Gamma, M persist
    for c, vsps in zip(SERIES[:3], [0.4, 1.2, 2.0]):
        Ev = square_sp_model(Vsps=vsps).bands(kc)
        plot_bands(ax[1], kd, Ev, color=c, label=rf"$V_{{sp\sigma}}={vsps}$ eV", lw=1.2)
    band_axes(ax[1], kd, ticks)
    ax[1].set_title(r"(b) changing $V_{sp\sigma}$: E$_u$ degeneracies survive")
    ax[1].legend(fontsize=8, loc="lower right")
    save(fig, "02_square_lattice_sp.png")


if __name__ == "__main__":
    main()
