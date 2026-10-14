"""
07_cubic_s_band_metals.py -- The simplest metals: one s orbital per atom on the
three cubic lattices (simple cubic ~ Po, body-centred ~ Na, K, face-centred ~ Cu, Ag 4s/5s band).

Physics in one paragraph
------------------------
With one s orbital per atom and hopping t to the z nearest neighbours d_j,

    eps(k) = eps_s + t sum_j cos(k . d_j).

Near Gamma, cos x ~ 1 - x^2/2 gives a parabola, eps ~ z t + |t| z d^2 k^2 / 6:
the electrons behave as *free electrons with an effective mass*
m*/m = (hbar^2/2m) / (|t| z d^2 / 6). Far from Gamma the lattice is felt:
the band bends, saddle points create van Hove peaks in the DOS and the band
has a finite width (2 z |t| for SC and BCC). The FCC band is *asymmetric*
(width 16|t|, not 24|t|): on a lattice with triangles an electron cannot make
all its bonds antibonding at the same time (geometric frustration).

One electron per atom (alkali metals, noble-metal s band) fills half of the
band: the Fermi level falls in a region of large DOS -> good metal.

Group theory: with one orbital per cell there is a single band, so every
state is non-degenerate at a given k; at Gamma it transforms as A1g of Oh
(totally symmetric, like the s orbital). Symmetry still shapes the band: the
dispersion is identical along all directions related by Oh (e.g. the six
Gamma-X lines of SC) and the van Hove singularities sit at high-symmetry
points (X, M in SC; N in BCC; X, W, L in FCC).

Data types: (N_k, 1) energies along paths; (N_E,) DOS arrays.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_CUBIC_CART, cart_units_to_frac, k_path, uniform_mesh  # noqa: E402
from tbsk.lattice import NEAREST_NEIGHBOUR  # noqa: E402
from tbsk.models import cubic_s_band, symmetry_cubic  # noqa: E402
from tbsk.plotting import INK2, SERIES, apply_style, band_axes, plt, save  # noqa: E402
from tbsk.statistics import chemical_potential, dos_gaussian  # noqa: E402
from tbsk.symmetry import classify_multiplets  # noqa: E402

HBAR2_2M = 3.80998  # hbar^2 / 2 m_e in eV Angstrom^2

LATTICES = [  # (kind, cube edge a in Angstrom, example element, path)
    ("sc", 3.35, "Po", ["Γ", "X", "M", "Γ", "R", "X"]),
    ("bcc", 4.23, "Na", ["Γ", "H", "N", "Γ", "P", "H"]),
    ("fcc", 3.61, "Cu (s band)", ["Γ", "X", "W", "L", "Γ", "K"]),
]


def main() -> None:
    apply_style()
    t = -1.0
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    eg = np.linspace(-13, 9, 881)
    for i, (kind, a, element, path) in enumerate(LATTICES):
        m = cubic_s_band(kind, t, a)
        cr = m.crystal
        pts = {lab: cart_units_to_frac(cr, kc, a) for lab, kc in POINTS_CUBIC_CART[kind].items()}
        kc, kd, ticks = k_path(cr, pts, path, 70)
        E = m.bands(kc)[:, 0]

        mesh = uniform_mesh(cr, 60, shift=True)
        Em = m.bands(mesh)
        eF = chemical_potential(Em, 1.0, 0.0)  # one electron per atom
        dos = dos_gaussian(Em, eg, 0.12)

        d, z = NEAREST_NEIGHBOUR[kind]
        mstar = HBAR2_2M / (abs(t) * z * (d * a) ** 2 / 6)
        # numerical curvature at Gamma along x
        dk = 1e-3
        curv = (m.bands([np.array([dk, 0, 0])])[0, 0] - m.bands([np.zeros(3)])[0, 0]) / dk ** 2
        ops, table = symmetry_cubic(m, np.zeros(3), "Γ")
        lab = classify_multiplets(m, np.zeros(3), ops, table)[0].label()
        print(f"{kind.upper():3s} ({element:11s}): z = {z:2d}, width = {Em.max() - Em.min():5.2f} eV, "
              f"E_F(1 e-) = {eF:+.2f} eV, m*/m = {HBAR2_2M / curv:.3f} (formula {mstar:.3f}), state at Γ: {lab}")

        a_ = ax[i]
        a_.plot(kd, E, color=SERIES[i])
        a_.fill_between(kd, E.min(), E, where=E <= eF, color=SERIES[i], alpha=0.18, lw=0)
        a_.axhline(eF, color=INK2, ls="--", lw=0.9)
        # free-electron parabola with the same effective mass around Gamma
        g0 = [x for x, l_ in ticks if l_ == "Γ"][0]
        kk = np.linspace(-0.45, 0.45, 50) * 2 * np.pi / a
        a_.plot(g0 + kk, z * t + HBAR2_2M / mstar * kk ** 2, color=INK2, lw=0.8, ls=":")
        band_axes(a_, kd, ticks)
        a_.set_ylim(-13, 9)
        a_.set_title(f"({'abc'[i]}) {kind.upper()} ({element}), z = {z}")
        ax[3].plot(dos, eg, color=SERIES[i], label=kind.upper())
    ax[0].plot([], [], color=INK2, ls=":", lw=0.8, label="free electron, $m^*$")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[3].set_xlabel("DOS (states/eV/atom)")
    ax[3].set_title("(d) same orbital, different lattice")
    ax[3].legend(fontsize=8)
    ax[3].set_ylim(-13, 9)
    fig.tight_layout()
    save(fig, "07_cubic_s_band_metals.png")


if __name__ == "__main__":
    main()
