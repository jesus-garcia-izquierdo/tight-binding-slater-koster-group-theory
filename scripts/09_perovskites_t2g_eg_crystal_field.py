"""
09_perovskites_t2g_eg_crystal_field.py -- Cubic perovskites ABO3 (SrTiO3,
SrVO3): crystal-field splitting t2g / eg, quasi-2D d bands and how the number
of d electrons decides insulator vs metal.

Physics in one paragraph
------------------------
In a cubic perovskite the transition-metal ion B sits at the centre of an
octahedron of six oxygens, and the B ions form a simple cubic lattice. The
five d orbitals of B are degenerate in the free ion, but inside the octahedron
they are not equivalent any more: d(x2-y2) and d(3z2-r2) point *towards* the
negative oxygens (higher energy, "eg"), while dxy, dyz, dzx point *between*
them (lower energy, "t2g"). The splitting is called 10Dq.
Moreover each t2g orbital lives in a plane (dxy in the xy plane...) and, via
pi bonds, can only hop to neighbours inside that plane: its band is flat along
the perpendicular direction -> quasi-two-dimensional bands and a DOS with a
logarithmic van Hove peak in the middle and sharp steps at the edges.

Counting electrons:
    SrTiO3: Ti4+ is d0 -> t2g band empty -> band insulator (gap O-2p -> Ti-3d,
            not in this d-only model: E_F sits at the bottom of the t2g band)
    SrVO3 : V4+  is d1 -> 1 electron in 6 t2g states (3 orbitals x 2 spins):
            1/6 filling -> metal (indeed SrVO3 is a correlated metal)

Group theory
------------
The five d orbitals carry the l = 2 representation of the rotation group. In
the octahedron only the 48 operations of Oh survive, and the 5-dimensional
representation is *reducible*. Its characters, computed numerically from the
real d orbitals, decompose as

    Gamma_d = Eg (+) T2g        (dimension 5 = 2 + 3)

This IS the crystal-field splitting: group theory tells us *which* orbitals
stay together (degeneracy 2 and 3) without any calculation of energies; the
value 10Dq is chemistry (it is an input parameter here). In the crystal the
same labels appear at k = Gamma (little group Oh), and at X, M (little group
D4h, four-fold axis along z) the T2g triplet splits into Eg (+) B2g.

Data-type schema
----------------
* model: TightBindingModel (1 site, 5 d orbitals, simple cubic, 6 neighbours)
* E: (N_k, 5) float array, W: (N_k, 5) t2g weight of every band (0..1)
* chi_d: dict class -> character of the d representation (float)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_CUBIC_CART, cart_units_to_frac, k_path, uniform_mesh  # noqa: E402
from tbsk.models import PEROVSKITE_DEFAULT, perovskite_d_model, symmetry_cubic  # noqa: E402
from tbsk.plotting import INK, INK2, apply_style, band_axes, plt, save  # noqa: E402
from tbsk.point_groups import group_Oh, table_Oh  # noqa: E402
from tbsk.slater_koster import orbital_representation  # noqa: E402
from tbsk.statistics import chemical_potential, dos_gaussian  # noqa: E402
from tbsk.symmetry import classify_multiplets  # noqa: E402

D_ORBITALS = ("dxy", "dyz", "dzx", "dx2-y2", "d3z2-r2")  # same order as in perovskite_d_model
T2G = [0, 1, 2]  # indices of dxy, dyz, dzx
C_T2G, C_EG = "#3b4cc0", "#b40426"  # ends of the 'coolwarm' map used to colour the bands
EG = [3, 4]      # indices of dx2-y2, d3z2-r2


def crystal_field_decomposition():
    """Characters of the 5 real d orbitals under Oh and their decomposition.

    chi(R) = Tr D^(d)(R), averaged over each class (it must be constant inside
    a class: a check of the representation). Then the reduction formula
    n_mu = (1/h) sum_C |C| chi_mu(C)^* chi(C) gives how many times each irrep
    appears.
    """
    table = table_Oh()
    chi = {}
    for R in group_Oh():
        c = table.classify(R)
        chi.setdefault(c, []).append(np.trace(orbital_representation(D_ORBITALS, R)))
    chi_d = {c: float(np.mean(chi[c])) for c in table.classes}
    dec = {}
    for lab, chi_mu in table.irreps.items():
        n = sum(np.conj(chi_mu[i]) * chi_d[c] * table.class_sizes[i] for i, c in enumerate(table.classes))
        n = round(float(np.real(n)) / table.order)
        if n:
            dec[lab] = n
    return table, chi_d, dec


def t2g_weights(model, kpts):
    """Fraction of each eigenstate living on the t2g orbitals (orthogonal basis).

    Vectorised: H(k) = sum_R H(R) e^{ik.R} for all k at once, shape (N_k, 5, 5),
    then a batched eigh. The weight of band n is sum_{alpha in t2g} |C_alpha^n|^2.
    """
    kpts = np.atleast_2d(kpts)
    keys = list(model.H_R)
    Rs = np.array([model.crystal.lattice_point(n) for n in keys])         # (N_R, 3)
    HR = np.array([model.H_R[n] for n in keys])                           # (N_R, 5, 5)
    phases = np.exp(1j * kpts @ Rs.T)                                     # (N_k, N_R)
    Hk = np.einsum("kr,rab->kab", phases, HR)
    _, C = np.linalg.eigh(Hk)                                             # columns = eigenvectors
    return np.sum(np.abs(C[:, T2G, :]) ** 2, axis=1)                      # (N_k, 5)


def main() -> None:
    apply_style()
    p = PEROVSKITE_DEFAULT
    a = p["a"]
    m = perovskite_d_model()
    cr = m.crystal

    # --- 1. pure group theory: d -> Eg + T2g -----------------------------------
    table, chi_d, dec = crystal_field_decomposition()
    print("characters of the d orbitals under Oh:")
    print("   " + "  ".join(f"{c:>3s}" for c in table.classes))
    print("   " + "  ".join(f"{chi_d[c]:+3.0f}" for c in table.classes))
    print("decomposition: Gamma_d = " + " (+) ".join(f"{n if n > 1 else ''}{lab}" for lab, n in dec.items()))

    # --- 2. bands along Gamma-X-M-Gamma-R-X with irreps --------------------------
    pts = {lab: cart_units_to_frac(cr, kc, a) for lab, kc in POINTS_CUBIC_CART["sc"].items()}
    kc, kd, ticks = k_path(cr, pts, ["Γ", "X", "M", "Γ", "R", "X"], 90)
    E = m.bands(kc)
    W = t2g_weights(m, kc)

    labels = {}
    for P in ["Γ", "X", "M", "R"]:
        k = cr.frac_to_cart_k(pts[P])
        ops, tab = symmetry_cubic(m, k, P)
        mult = classify_multiplets(m, k, ops, tab, tol_e=1e-6)
        labels[P] = [(mu.energy, mu.label()) for mu in mult]
        print(f"{P}: little group {tab.name:3s} -> " + ", ".join(f"{e:+.2f} {lab}" for e, lab in labels[P]))

    # --- 3. DOS (projected) and the two fillings ---------------------------------
    mesh = uniform_mesh(cr, 48, shift=True)
    Em = m.bands(mesh)
    Wm = t2g_weights(m, mesh)
    eg_grid = np.linspace(-2.5, 6.5, 901)
    sigma = 0.05
    # projected DOS: each state contributes with its t2g (or eg) weight
    dos_t2g = dos_gaussian(Em, eg_grid, sigma, weights=Wm)
    dos_eg = dos_gaussian(Em, eg_grid, sigma, weights=1 - Wm)
    dos_tot = dos_gaussian(Em, eg_grid, sigma)
    print(f"sum rule: integral of PDOS = {np.trapezoid(dos_t2g, eg_grid):.3f} (t2g, expect 6), "
          f"{np.trapezoid(dos_eg, eg_grid):.3f} (eg, expect 4); "
          f"max |pDOS_t2g + pDOS_eg - DOS| = {np.max(np.abs(dos_t2g + dos_eg - dos_tot)):.1e}")

    fill = {"SrTiO$_3$ (d$^0$)": 0.0, "SrVO$_3$ (d$^1$)": 1.0}
    eF = {}
    for name, n in fill.items():
        eF[name] = chemical_potential(Em, n, 0.0) if n > 0 else Em[:, T2G].min()
    w_t2g = Em[:, :3].max() - Em[:, :3].min()
    print(f"t2g band width = {w_t2g:.2f} eV; E_F(SrVO3, 1 e-) = {eF['SrVO$_3$ (d$^1$)']:+.2f} eV"
          f" -> metal (partially filled t2g band)")

    # --- 4. figure ---------------------------------------------------------------
    fig = plt.figure(figsize=(14, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.9, 0.8])

    # (a) crystal-field level diagram, built from the group-theory result
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(0, 3)
    ax0.set_ylim(-1.2, 4.2)
    ax0.axis("off")
    e_free = (3 * p["eps_t2g"] + 2 * p["eps_eg"]) / 5  # barycentre is conserved
    ax0.hlines(e_free, 0.2, 1.0, color=INK, lw=2)
    ax0.text(0.6, e_free + 0.18, "free ion\n$d$ (5)", ha="center", va="bottom", fontsize=9)
    for e, lab, n, col in [(p["eps_eg"], r"$E_g$ (2): $d_{x^2-y^2}, d_{3z^2-r^2}$", 2, C_EG),
                           (p["eps_t2g"], r"$T_{2g}$ (3): $d_{xy}, d_{yz}, d_{zx}$", 3, C_T2G)]:
        ax0.hlines(e, 1.6, 2.4, color=col, lw=2)
        ax0.plot([1.0, 1.6], [e_free, e], color=INK2, lw=0.7, ls=":")
        ax0.text(2.0, e + (0.15 if e > e_free else -0.18), lab, ha="center",
                 va="bottom" if e > e_free else "top", fontsize=8)
    ax0.annotate("", (2.7, p["eps_eg"]), (2.7, p["eps_t2g"]), arrowprops=dict(arrowstyle="<->", color=INK2))
    ax0.text(2.78, 0.5 * (p["eps_eg"] + p["eps_t2g"]), "10$Dq$", fontsize=9, va="center")
    row = "  ".join(f"{chi_d[c]:+.0f}" for c in ["E", "C3", "C2", "C4", "C2'", "i"])
    ax0.text(1.5, -0.95, r"$\chi_d$(E,C$_3$,C$_2$,C$_4$,C$_2'$,i) = " + row.replace("+", "") +
             "\n" + r"$\Rightarrow\ \Gamma_d = E_g \oplus T_{2g}$", ha="center", fontsize=8, color=INK2)
    ax0.set_title("(a) octahedron: Oh splits $d$")

    # (b) bands coloured by orbital character
    ax1 = fig.add_subplot(gs[1])
    for n in range(5):
        ax1.scatter(kd, E[:, n], c=W[:, n], cmap="coolwarm_r", vmin=0, vmax=1, s=3, lw=0)
    for name, ls in zip(fill, ["--", "-."]):
        ax1.axhline(eF[name], color=INK2, lw=0.9, ls=ls)
    band_axes(ax1, kd, ticks)
    xpos = {lab: x for x, lab in ticks}
    for P, items in labels.items():
        for j, (e, lab) in enumerate(items):
            dy = 4 if j % 2 == 0 else -11
            ax1.annotate(lab, (xpos[P], e), xytext=(3, dy), textcoords="offset points", fontsize=7, color=INK)
    ax1.set_ylim(-2.5, 6.5)
    ax1.plot([], [], "o", color=C_T2G, ms=4, label="$t_{2g}$ character")
    ax1.plot([], [], "o", color=C_EG, ms=4, label="$e_g$ character")
    ax1.legend(fontsize=8, loc="upper center", ncol=2)
    ax1.set_title(r"(b) bands: $t_{2g}$ flat along $\Gamma$X ($d_{xy}$ cannot hop along $z$)")

    # (c) projected DOS
    ax2 = fig.add_subplot(gs[2], sharey=ax1)
    ax2.plot(dos_t2g, eg_grid, color=C_T2G, label="$t_{2g}$")
    ax2.plot(dos_eg, eg_grid, color=C_EG, label="$e_g$")
    ax2.fill_betweenx(eg_grid, 0, dos_t2g, where=eg_grid <= eF["SrVO$_3$ (d$^1$)"], color=C_T2G, alpha=0.3,
                      lw=0)
    for (name, ls), dy in zip(zip(fill, ["--", "-."]), [-0.12, 0.08]):
        ax2.axhline(eF[name], color=INK2, lw=0.9, ls=ls)
        ax2.text(0.97, eF[name] + dy, r"$E_F$ " + name, transform=ax2.get_yaxis_transform(), ha="right",
                 va="top" if dy < 0 else "bottom", fontsize=8, color=INK2)
    ax2.set_xlabel("PDOS (states/eV/f.u.)")
    ax2.tick_params(labelleft=False)
    ax2.legend(fontsize=8)
    ax2.set_title("(c) quasi-2D DOS: steps + log peak")
    fig.tight_layout()
    save(fig, "09_perovskites_t2g_eg_crystal_field.png")


if __name__ == "__main__":
    main()
