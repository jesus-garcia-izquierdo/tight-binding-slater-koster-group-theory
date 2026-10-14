"""
statistics.py -- Density of states and Fermi-Dirac statistics of the band
electrons: chemical potential, Sommerfeld expansion, electronic heat capacity.

Physics summary (Termodinamica y Fisica Estadistica II, Tema 6)
---------------------------------------------------------------
Band electrons are an *ideal* fermionic system once the one-particle spectrum
{eps_n(k)} is known. In the grand-canonical (macrocanonical) ensemble the mean
occupation of a level is the Fermi function

    f_FD(eps) = 1 / (e^{beta (eps - mu)} + 1),

and the macroscopic number of particles and internal energy are

    N = int rho_1(eps) f_FD(eps) d eps ,   <E> = int eps rho_1(eps) f_FD(eps) d eps ,

where rho_1(eps) is the one-particle density of states (DOS). For a crystal

    rho_1(eps) = g_s sum_n int_BZ d^dk / Omega_BZ  delta(eps - eps_n(k))
              ~= (g_s / N_k) sum_{n,k} delta_sigma(eps - eps_n(k))   (per unit cell),

with g_s = 2 the spin degeneracy and delta_sigma a normalised Gaussian.

In the strongly degenerate regime T << Theta_F the Sommerfeld formula gives

    mu(T)  ~= eps_F - (pi^2/6) (k_B T)^2 rho_1'(eps_F) / rho_1(eps_F),
    c_V(T) ~= (pi^2/3) k_B^2 T rho_1(eps_F),

i.e. the electronic heat capacity is linear in T. For graphene at charge
neutrality rho_1(eps_F) = 0 and the Sommerfeld result predicts nothing: an
exact calculation with the Dirac DOS rho_1 = A|eps| gives instead

    <E>(T) - <E>(0) = 3 zeta(3) A (k_B T)^3   =>   c_V = 9 zeta(3) A k_B^3 T^2 .

Data-type choices
-----------------
* Band energies are passed as a (N_k, N_bands) float array (output of
  TightBindingModel.bands on a uniform mesh); every k carries weight 1/N_k.
* Temperatures in Kelvin, energies in eV; K_B is in eV/K.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

K_B = 8.617333262e-5  # Boltzmann constant (eV/K)


def fermi_dirac(eps: np.ndarray, mu: float, T: float) -> np.ndarray:
    """f_FD(eps) with the T -> 0 limit Theta(mu - eps). Uses expit for overflow safety."""
    eps = np.asarray(eps, float)
    if T <= 0:
        return np.where(eps < mu, 1.0, np.where(eps > mu, 0.0, 0.5))
    return expit(-(eps - mu) / (K_B * T))


def dos_gaussian(energies: np.ndarray, egrid: np.ndarray, sigma: float, g_s: float = 2.0,
                 weights: np.ndarray | None = None) -> np.ndarray:
    """DOS per unit cell (states / eV / cell) by Gaussian broadening,

        rho(E) = (g_s / N_k) sum_{n,k} w_nk  exp[-(E - eps_nk)^2 / 2 sigma^2] / (sqrt(2 pi) sigma).

    With w_nk = 1, integrating over all energies returns g_s * N_bands, the
    total number of one-electron states per cell (counting spin). With
    w_nk = projection of the state on a group of orbitals (e.g. the t2g ones)
    one gets the *projected* DOS (PDOS); the PDOS of complementary groups add
    up to the total DOS.

    Implementation: instead of summing one Gaussian per state at every grid
    energy (cost N_states x N_E), the eigenvalues are first counted in a fine
    histogram (bin = sigma/10) which is then convolved with the Gaussian and
    interpolated onto `egrid`. The binning error is O((bin/sigma)^2) ~ 1e-3.
    """
    e = np.asarray(energies, float).ravel()
    nk = np.asarray(energies).shape[0]
    w = None if weights is None else np.asarray(weights, float).ravel()
    egrid = np.asarray(egrid, float)
    de = sigma / 10.0
    lo, hi = egrid.min() - 6 * sigma, egrid.max() + 6 * sigma
    nbin = int(np.ceil((hi - lo) / de))
    edges = lo + de * np.arange(nbin + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    hist, _ = np.histogram(e, bins=edges, weights=w)              # number of states per bin
    x = de * np.arange(-int(6 * sigma / de), int(6 * sigma / de) + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    smooth = np.convolve(hist, kernel, mode="same")
    return g_s * np.interp(egrid, centres, smooth) / nk


def electron_count(energies: np.ndarray, mu: float, T: float, g_s: float = 2.0) -> float:
    """N(mu, T) per unit cell = (g_s/N_k) sum_{n,k} f_FD(eps_nk)."""
    return g_s * float(np.sum(fermi_dirac(energies, mu, T))) / energies.shape[0]


def chemical_potential(energies: np.ndarray, n_electrons: float, T: float, g_s: float = 2.0) -> float:
    """Solve N(mu, T) = n_electrons (per cell) for mu with Brent's method.

    N(mu) is monotonic in mu, so the root is unique and bracketing is safe.
    At T = 0 we return the midpoint of the gap/level where the count jumps,
    which for a metal is the Fermi energy eps_F.
    """
    lo, hi = energies.min() - 1.0, energies.max() + 1.0
    if T <= 0:
        e = np.sort(energies.ravel())
        nfill = n_electrons / g_s * energies.shape[0]  # number of occupied (n,k) states
        idx = int(np.round(nfill))
        if idx <= 0:
            return float(e[0])
        if idx >= e.size:
            return float(e[-1])
        return float(0.5 * (e[idx - 1] + e[idx]))
    return float(brentq(lambda mu: electron_count(energies, mu, T, g_s) - n_electrons, lo, hi, xtol=1e-12))


def internal_energy(energies: np.ndarray, mu: float, T: float, g_s: float = 2.0) -> float:
    """<E>(T) per unit cell = (g_s/N_k) sum eps f_FD(eps)."""
    return g_s * float(np.sum(energies * fermi_dirac(energies, mu, T))) / energies.shape[0]


def heat_capacity(energies: np.ndarray, n_electrons: float, T: float, g_s: float = 2.0,
                  dT_rel: float = 0.02) -> float:
    """c_V = d<E>/dT at fixed N (per cell, in units of eV/K) by centred finite differences.

    mu(T) is re-adjusted at each temperature so that N is conserved, exactly as
    required by the canonical constraint (the grand-canonical formulas are used
    with the identification <N> = N in the thermodynamic limit).
    """
    dT = dT_rel * T
    def E(Tx: float) -> float:
        mu = chemical_potential(energies, n_electrons, Tx, g_s)
        return internal_energy(energies, mu, Tx, g_s)
    return (E(T + dT) - E(T - dT)) / (2 * dT)


def sommerfeld_mu(eps_F: float, rho_F: float, drho_F: float, T: float) -> float:
    """mu(T) ~= eps_F - (pi^2/6)(k_B T)^2 rho'(eps_F)/rho(eps_F)."""
    return eps_F - (np.pi ** 2 / 6) * (K_B * T) ** 2 * drho_F / rho_F


def sommerfeld_cv(rho_F: float, T: float) -> float:
    """c_V ~= (pi^2/3) k_B^2 T rho(eps_F)  (eV/K per cell)."""
    return (np.pi ** 2 / 3) * K_B ** 2 * T * rho_F
