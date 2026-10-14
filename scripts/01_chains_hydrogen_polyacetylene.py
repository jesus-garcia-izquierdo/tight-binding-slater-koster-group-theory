"""
01_chains_hydrogen_polyacetylene.py -- How a band is born, and why a chain of
atoms prefers to dimerise (hydrogen chain and polyacetylene).

Physics in one paragraph
------------------------
Two identical atoms -> two levels (bonding / antibonding, splitting 2|t|).
N atoms in a row -> N levels, eps_m = 2t cos(m pi / (N+1)) (the "N-state
system" of an introductory QM course): as N grows they fill densely the
interval [-2|t|, 2|t|], a *band*. For a long chain (or a ring) the index m
becomes the crystal momentum k and eps(k) = 2t cos(k a).

Hydrogen chain: one electron per atom fills the band up to half -> the Fermi
level is in the middle of the band: a metal. But this metal is unstable
(Peierls instability): if the bonds alternate (short, long, short...), i.e.
the hoppings alternate t1, t2, the unit cell doubles, the band folds and a gap
Delta = 2|t1 - t2| opens exactly at the Fermi level. The occupied states are
pushed down, so the electrons *gain* energy by dimerising. For hydrogen this
ends in isolated H2 molecules; for polyacetylene (CH)_x, a chain of carbon
p_z orbitals with one electron each, it gives alternating single/double bonds
and a semiconductor with a gap of ~1.5 eV.

Symmetry: the uniform chain has translations by a; the dimerised chain only by
2a. Losing a symmetry is what *allows* the gap (the crossing at k = pi/2a is
protected only by the translation by a).

Data types: (N_k, N_bands) energies; 1D arrays for the energy scan.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.models import chain_model, dimerized_chain  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, plt, save  # noqa: E402


def molecule_levels(N: int, t: float) -> np.ndarray:
    """Exact spectrum of an open chain of N atoms (H2, H3, ... polyenes) by
    brute-force diagonalisation. Analytic result: 2t cos(m pi/(N+1)), m = 1..N."""
    H = np.zeros((N, N))
    for i in range(N - 1):
        H[i, i + 1] = H[i + 1, i] = t
    return np.linalg.eigvalsh(H)


def electronic_energy_per_atom(t1: float, t2: float, nk: int = 4000) -> float:
    """Ground-state energy per atom of the half-filled dimerised chain (2 spins).

    The lower band eps_-(k) = -|t1 + t2 e^{2ika}| is completely full."""
    k = (np.arange(nk) + 0.5) / nk * np.pi  # k*2a in (0, pi): half the reduced BZ (eps even in k)
    eps_minus = -np.abs(t1 + t2 * np.exp(1j * k))
    return 2 * eps_minus.mean() / 2  # 2 spins, 2 atoms per cell


def main() -> None:
    apply_style()
    t0 = -2.5   # p_z - p_z hopping of a C-C bond in polyacetylene (eV)

    # (a) from molecule to band
    Ns = [1, 2, 3, 4, 6, 10, 30]
    for N in Ns:
        m_idx = np.arange(1, N + 1)
        assert np.allclose(molecule_levels(N, t0), np.sort(2 * t0 * np.cos(m_idx * np.pi / (N + 1))))
    print("open chain of N atoms: eigenvalues = 2t cos(m pi/(N+1)) exactly; N = 2 is H2: +-|t|")

    # (b) uniform chain: one electron per atom -> half filled metal
    m1 = chain_model(t=t0)
    k = np.linspace(-np.pi, np.pi, 401)
    E1 = m1.bands(np.column_stack([k, 0 * k, 0 * k]))[:, 0]
    print(f"uniform chain: band width = {E1.max() - E1.min():.2f} eV (4|t| = {4 * abs(t0):.2f}); "
          f"E_F = 0 (half filling) -> metal")

    # (c) polyacetylene: alternating bonds
    t1, t2 = -2.85, -2.15  # double (short) and single (long) bond
    m2 = dimerized_chain(t1, t2)
    kf = np.linspace(-np.pi / 2, np.pi / 2, 301)
    E2 = m2.bands(np.column_stack([kf, 0 * kf, 0 * kf]))
    gap = E2[:, 1].min() - E2[:, 0].max()
    print(f"polyacetylene: gap = {gap:.3f} eV (2|t1-t2| = {2 * abs(t1 - t2):.3f} eV; experiment ~1.5 eV)")

    # (d) Peierls: electrons always gain energy by dimerising
    deltas = np.linspace(0, 1.2, 25)
    dE = np.array([electronic_energy_per_atom(t0 - d / 2, t0 + d / 2) for d in deltas])
    dE -= dE[0]
    print(f"energy gained by the electrons at delta = 0.7 eV: {dE[np.argmin(abs(deltas - 0.7))] * 1e3:.1f} meV/atom")

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    for i, N in enumerate(Ns):
        lev = molecule_levels(N, t0)
        ax[0].hlines(lev, i - 0.32, i + 0.32, color=SERIES[0], lw=1.2)
    ax[0].axhspan(2 * t0, -2 * t0, color="#eeeeec", zorder=0)
    ax[0].set_xticks(range(len(Ns)))
    ax[0].set_xticklabels([str(N) for N in Ns])
    ax[0].set_xlabel("number of atoms N (molecule)")
    ax[0].set_ylabel(r"$\varepsilon$ (eV)")
    ax[0].set_title("(a) N levels fill a band of width 4|t|")
    ax[0].grid(axis="x", visible=False)

    ax[1].plot(k / np.pi, E1, color=SERIES[0])
    ax[1].fill_between(k / np.pi, E1.min(), E1, where=E1 <= 0, color=SERIES[0], alpha=0.2, lw=0)
    ax[1].axhline(0, color=INK2, ls="--", lw=0.9)
    ax[1].text(0.98, 0.25, r"$E_F$", transform=ax[1].get_yaxis_transform(), ha="right", color=INK2)
    ax[1].set_xlabel(r"$k\,a/\pi$")
    ax[1].set_title("(b) H chain: half-filled band = metal")

    for n in range(2):
        ax[2].plot(kf / np.pi, E2[:, n], color=SERIES[1])
    ax[2].plot(kf / np.pi, -np.abs(2 * t0 * np.cos(kf)), color=SERIES[0], ls="--", lw=0.9)
    ax[2].plot(kf / np.pi, np.abs(2 * t0 * np.cos(kf)), color=SERIES[0], ls="--", lw=0.9, label="uniform (folded)")
    ax[2].fill_between(kf / np.pi, E2[:, 0].min(), E2[:, 0], color=SERIES[1], alpha=0.2, lw=0)
    ax[2].annotate(rf"gap $2|t_1-t_2|$ = {gap:.1f} eV", xy=(0.5, 0), xytext=(-0.25, 0.12), fontsize=8,
                   arrowprops=dict(arrowstyle="->", color=INK2))
    ax[2].set_xlabel(r"$k\,a/\pi$ (cell $2a$)")
    ax[2].set_title("(c) polyacetylene: alternating bonds")
    ax[2].legend(fontsize=8, loc="upper left")

    ax[3].plot(deltas, dE * 1e3, color=SERIES[1])
    ax[3].plot(deltas, 0 * deltas, color=INK2, lw=0.8)
    ax[3].set_xlabel(r"dimerisation $|t_1-t_2|$ (eV)")
    ax[3].set_ylabel(r"$\Delta E_{el}$ (meV/atom)")
    ax[3].set_title("(d) Peierls: electrons gain energy")
    fig.tight_layout()
    save(fig, "01_chains_hydrogen_polyacetylene.png")


if __name__ == "__main__":
    main()
