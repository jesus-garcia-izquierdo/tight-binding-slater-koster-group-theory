"""
10_dos_fermi_dirac_sommerfeld.py -- From bands to thermodynamics: density of
states, Fermi-Dirac statistics, Sommerfeld expansion and the electronic heat
capacity of a 2D metal and of graphene.

Physics (Tema 6, "Estadisticas cuanticas", of the statistical-physics notes)
---------------------------------------------------------------------------
Independent band electrons form an ideal Fermi system. Given the one-particle
DOS rho_1(eps) (per cell, both spins), the macrocanonical relations

    N = int rho_1 f_FD d eps ,   <E> = int eps rho_1 f_FD d eps

fix mu(T) at constant N and give <E>(T), hence c_V = d<E>/dT.

1) Square lattice, one s band, eps(k) = 2t (cos k_x a + cos k_y a). The DOS has
   a logarithmic van Hove singularity at eps = 0 (saddle points at X); exactly,
   rho_1(eps) = g_s K(m) / (2 pi^2 |t|) with m = 1 - (eps/4t)^2. Away from
   it, with n = 0.6 electrons per cell, T << Theta_F and the Sommerfeld formula

       mu(T) ~= eps_F - (pi^2/6)(k_B T)^2 rho_1'(eps_F)/rho_1(eps_F),
       c_V   ~= (pi^2/3) k_B^2 T rho_1(eps_F)       (linear in T)

   must be reproduced by the exact (numerical) Fermi-Dirac sums.

2) Graphene at neutrality: rho_1(eps) = A|eps| near eps_F = 0, with
   A = 4 sqrt(3) / (3 pi t^2) per cell (two spins, two valleys). Here
   rho_1(eps_F) = 0 and the linear Sommerfeld term vanishes; the exact result is

       c_V = 9 zeta(3) A k_B^3 T^2   (quadratic in T).

Data types: energies on uniform meshes (N_k, N_bands); temperature grids 1D
float arrays (K); the DOS on an energy grid (states/eV/cell).
"""

import os
import sys

import numpy as np
from scipy.special import ellipk, zeta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import uniform_mesh  # noqa: E402
from tbsk.hamiltonian import TightBindingModel  # noqa: E402
from tbsk.models import graphene_pz  # noqa: E402
from tbsk.lattice import square_lattice  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, plt, save  # noqa: E402
from tbsk.statistics import (K_B, chemical_potential, dos_gaussian, fermi_dirac,  # noqa: E402
                             heat_capacity, sommerfeld_cv, sommerfeld_mu)


def square_s_band(t: float = -1.0) -> TightBindingModel:
    m = TightBindingModel(square_lattice(1.0, ("s",)))
    m.add_hopping([1, 0], 0, "s", 0, "s", t)
    m.add_hopping([0, 1], 0, "s", 0, "s", t)
    return m


def main() -> None:
    apply_style()

    # ---------------- 1) 2D square-lattice metal ---------------------------
    t, n_el = -1.0, 0.6
    sq = square_s_band(t)
    E = sq.bands(uniform_mesh(sq.crystal, 500, shift=True))
    eg = np.linspace(-4.5, 4.5, 1801)
    dos = dos_gaussian(E, eg, sigma=0.03)
    print(f"integral of the DOS = {np.trapezoid(dos, eg):.3f} states/cell (expected 2)")
    # Exact 2D square-lattice DOS: rho_1 = g_s/(2 pi^2 |t|) K(m), m = 1 - (eps/4t)^2 (complete elliptic integral)
    inside = np.abs(eg) < 4 * abs(t) - 1e-9
    dos_exact = np.zeros_like(eg)
    dos_exact[inside] = 2 / (2 * np.pi ** 2 * abs(t)) * ellipk(1 - (eg[inside] / (4 * t)) ** 2)
    sel = inside & (np.abs(eg) > 0.3) & (np.abs(eg) < 3.7)
    print(f"DOS vs elliptic-integral formula (away from singularities): max rel. dev. = "
          f"{np.max(np.abs(dos[sel] / dos_exact[sel] - 1)) * 100:.2f} %")
    eF = chemical_potential(E, n_el, 0.0)
    i = np.argmin(abs(eg - eF))
    rho_F = dos[i]
    drho_F = (dos[i + 5] - dos[i - 5]) / (eg[i + 5] - eg[i - 5])
    theta_F = (eF - E.min()) / K_B
    print(f"eps_F = {eF:.4f} eV, rho(eps_F) = {rho_F:.4f} /eV/cell, Theta_F ~ {theta_F:.3g} K")

    Ts = np.linspace(100, 3000, 15)
    mu_num = np.array([chemical_potential(E, n_el, T) for T in Ts])
    mu_som = np.array([sommerfeld_mu(eF, rho_F, drho_F, T) for T in Ts])
    cv_num = np.array([heat_capacity(E, n_el, T) for T in Ts])
    cv_som = np.array([sommerfeld_cv(rho_F, T) for T in Ts])
    low = Ts <= 1000
    print(f"mu(T <= 1000 K): max |numerical - Sommerfeld| = {np.max(np.abs(mu_num - mu_som)[low]) * 1e3:.3f} meV")
    print("c_V / Sommerfeld:", np.round(cv_num / cv_som, 3))
    print("   (deviations grow as (k_B T / distance to the van Hove peak)^2: next Sommerfeld order)")

    # ---------------- 2) graphene at neutrality -----------------------------
    tg = -2.7
    gr = graphene_pz(t=tg)
    Eg = gr.bands(uniform_mesh(gr.crystal, 900))
    A = 4 * np.sqrt(3) / (3 * np.pi * tg ** 2)
    Tg = np.linspace(300, 1500, 9)
    cv_g = np.array([heat_capacity(Eg, 2.0, T) for T in Tg])
    cv_g_th = 9 * zeta(3) * A * K_B ** 3 * Tg ** 2
    print(f"graphene: mu(T=1000 K) = {chemical_potential(Eg, 2.0, 1000):.2e} eV (particle-hole symmetry)")
    print(f"graphene: c_V/(9 zeta(3) A k_B^3 T^2) = {np.round(cv_g / cv_g_th, 3)}")
    slope = np.polyfit(np.linspace(0.15, 0.4, 51), dos_gaussian(Eg, np.linspace(0.15, 0.4, 51), 0.03), 1)[0]
    print(f"graphene DOS slope near 0: numerical {slope:.4f}, theory A = {A:.4f} /eV^2/cell")

    # ---------------- figure ------------------------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.7))
    ax[0].plot(eg, dos, color=SERIES[0], label="numerical (Gaussian)")
    ax[0].plot(eg[inside][::12], dos_exact[inside][::12], "o", ms=2.5, color=SERIES[2], label=r"$\frac{1}{\pi^2|t|}K(m)$")
    ax[0].axvline(eF, color=INK2, ls="--", lw=1)
    ax[0].fill_between(eg, 0, dos * fermi_dirac(eg, eF, 3000), color=SERIES[1], alpha=0.35, lw=0,
                       label=r"$\rho_1 f_{FD}$, $T$ = 3000 K")
    ax[0].set_xlabel(r"$\varepsilon$ (eV)")
    ax[0].set_ylabel(r"$\rho_1(\varepsilon)$ (states/eV/cell)")
    ax[0].set_title("(a) square lattice: van Hove log peak")
    ax[0].legend(fontsize=7, loc="upper right")

    ax[1].plot(Ts, (mu_som - eF) * 1e3, color=SERIES[0], label="Sommerfeld")
    ax[1].plot(Ts, (mu_num - eF) * 1e3, "o", ms=4, color=SERIES[1], label="exact FD sums")
    ax[1].set_xlabel("T (K)")
    ax[1].set_ylabel(r"$\mu(T)-\varepsilon_F$ (meV)")
    ax[1].legend(fontsize=8)
    ax[1].set_title(r"(b) chemical potential")

    ax[2].plot(Ts, cv_som / K_B, color=SERIES[0], label=r"$(\pi^2/3)k_B^2 T\rho_1(\varepsilon_F)$")
    ax[2].plot(Ts, cv_num / K_B, "o", ms=4, color=SERIES[1], label="numerical")
    ax[2].set_xlabel("T (K)")
    ax[2].set_ylabel(r"$c_V/k_B$ (per cell)")
    ax[2].legend(fontsize=8)
    ax[2].set_title(r"(c) metal: $c_V\propto T$")

    ax[3].plot(Tg, cv_g_th / K_B, color=SERIES[0], label=r"$9\zeta(3)A k_B^3T^2$")
    ax[3].plot(Tg, cv_g / K_B, "o", ms=4, color=SERIES[1], label="numerical")
    ax[3].set_xlabel("T (K)")
    ax[3].set_ylabel(r"$c_V/k_B$ (per cell)")
    ax[3].legend(fontsize=8)
    ax[3].set_title(r"(d) graphene: $c_V\propto T^2$")
    fig.tight_layout()
    save(fig, "10_dos_fermi_dirac_sommerfeld.png")


if __name__ == "__main__":
    main()
