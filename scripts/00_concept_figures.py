"""
00_concept_figures.py -- Pictures used in the theory guide (no band
calculation): crystal lattices with their unit cells, Brillouin zones with the
high-symmetry points, and cartoons of the Slater-Koster two-centre bonds.

Why these pictures
------------------
* A band structure is drawn along lines joining Gamma, X, M, K, ... in the
  Brillouin zone (BZ). The BZ is the Wigner-Seitz cell of the reciprocal
  lattice: the set of k closer to Gamma = 0 than to any other reciprocal
  vector G. We compute it numerically with a Voronoi construction.
* The Slater-Koster integrals V_{ll'm} classify a bond by the angular momentum
  m of the orbitals *around the bond axis*: sigma (m = 0, head-on), pi
  (|m| = 1, side by side), delta (|m| = 2). Symmetry kills the rest: an s
  orbital and a p orbital perpendicular to the bond have zero overlap because
  the + and - lobes cancel exactly (the integrand is odd under a mirror).

Data-type schema
----------------
* lattice vectors: (d, 3) arrays (tbsk.lattice.Crystal)
* BZ polygon: (N_vertices, 2) array ordered counter-clockwise
* orbital cartoons: matplotlib patches (Circle) coloured by the sign of the lobe
"""

import os
import sys

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
from scipy.spatial import Voronoi

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tbsk.kspace import POINTS_HONEYCOMB, POINTS_SQUARE  # noqa: E402
from tbsk.lattice import honeycomb, square_lattice  # noqa: E402
from tbsk.plotting import INK, INK2, SERIES, apply_style, plt, save  # noqa: E402

PLUS, MINUS = SERIES[0], SERIES[1]  # colour of positive / negative lobes


# ---------------------------------------------------------------------------
# Brillouin zone = Wigner-Seitz cell of the reciprocal lattice
# ---------------------------------------------------------------------------
def brillouin_zone_2d(b: np.ndarray) -> np.ndarray:
    """Vertices (ordered by angle) of the first BZ of a 2D lattice with
    reciprocal vectors b (rows, only x, y used)."""
    pts = np.array([i * b[0, :2] + j * b[1, :2] for i in range(-2, 3) for j in range(-2, 3)])
    vor = Voronoi(pts)
    origin = int(np.argmin(np.linalg.norm(pts, axis=1)))
    region = vor.regions[vor.point_region[origin]]
    poly = vor.vertices[region]
    order = np.argsort(np.arctan2(poly[:, 1], poly[:, 0]))
    return poly[order]


def draw_lattice(ax, crystal, ncell=3, title=""):
    """Atoms of a few unit cells, the primitive vectors and the PUC."""
    a = crystal.lattice_vectors[:, :2]
    cols = [INK, SERIES[1]]
    # nearest-neighbour bonds (thin grey lines), useful for the honeycomb
    pos = np.array([i * a[0] + j * a[1] + s.position[:2] for i in range(-ncell - 1, ncell + 2)
                    for j in range(-ncell - 1, ncell + 2) for s in crystal.sites])
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    dmin = np.min(dist[dist > 1e-6])
    for i_, j_ in zip(*np.where(np.abs(dist - dmin) < 1e-6)):
        if i_ < j_:
            ax.plot(*pos[[i_, j_]].T, color="#bdbcb8", lw=0.8, zorder=1)
    for i in range(-ncell, ncell + 1):
        for j in range(-ncell, ncell + 1):
            R = i * a[0] + (j * a[1] if len(a) > 1 else 0)
            for s_i, s in enumerate(crystal.sites):
                r = R + s.position[:2]
                ax.plot(*r, "o", color=cols[s_i % 2], ms=5, zorder=3)
    # primitive unit cell (parallelogram)
    if len(a) == 2:
        cell = np.array([[0, 0], a[0], a[0] + a[1], a[1], [0, 0]])
        ax.fill(cell[:, 0], cell[:, 1], color=SERIES[0], alpha=0.12, lw=0)
        ax.plot(cell[:, 0], cell[:, 1], color=SERIES[0], lw=0.8)
    for n, v in enumerate(a):
        ax.add_patch(FancyArrowPatch((0, 0), tuple(v), arrowstyle="-|>", mutation_scale=10, color=SERIES[0], lw=1.4))
        ax.text(*(0.55 * v + np.array([0.12, 0.08])), f"$\\mathbf{{a}}_{n + 1}$", color=SERIES[0], fontsize=10)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")


def draw_bz(ax, crystal, points, title=""):
    b = crystal.reciprocal_vectors()
    poly = brillouin_zone_2d(b)
    closed = np.vstack([poly, poly[:1]])
    ax.fill(closed[:, 0], closed[:, 1], color=SERIES[2], alpha=0.12, lw=0)
    ax.plot(closed[:, 0], closed[:, 1], color=SERIES[2], lw=1.2)
    for n, v in enumerate(b[:, :2]):
        ax.add_patch(FancyArrowPatch((0, 0), tuple(v), arrowstyle="-|>", mutation_scale=10, color=INK2, lw=1))
        ax.text(*(1.02 * v), f"$\\mathbf{{b}}_{n + 1}$", color=INK2, fontsize=9)
    for lab, frac in points.items():
        k = np.asarray(frac, float) @ b[:, :2]
        ax.plot(*k, "o", color=INK, ms=4, zorder=4)
        ax.annotate(lab, k, xytext=(4, 4), textcoords="offset points", fontsize=10, color=INK)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.axis("off")


def figure_lattices() -> None:
    sq = square_lattice(1.0, ("s",))
    hc = honeycomb(1.0, ("C", "C"), ("pz",))
    fig, ax = plt.subplots(2, 2, figsize=(8.5, 8))
    draw_lattice(ax[0, 0], sq, 2, "(a) square lattice: 1 atom / cell")
    draw_lattice(ax[0, 1], hc, 2, "(b) honeycomb: 2 atoms (A, B) / cell")
    for x in ax[0]:
        x.set_xlim(-2.6, 2.6)
        x.set_ylim(-2.6, 2.9)
    draw_bz(ax[1, 0], sq, POINTS_SQUARE, "(c) BZ of the square lattice")
    draw_bz(ax[1, 1], hc, {k: v for k, v in POINTS_HONEYCOMB.items()}, "(d) BZ of the honeycomb (hexagon)")
    fig.tight_layout()
    save(fig, "00_lattices_and_brillouin_zones.png")


# ---------------------------------------------------------------------------
# Slater-Koster bond cartoons
# ---------------------------------------------------------------------------
def s_orbital(ax, x, y, r=0.32, sign=+1):
    ax.add_patch(Circle((x, y), r, color=PLUS if sign > 0 else MINUS, alpha=0.75, lw=0))


def p_orbital(ax, x, y, angle_deg, r=0.28):
    """Two lobes along `angle_deg`: + lobe in that direction, - lobe opposite."""
    u = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    ax.add_patch(Circle((x + r * u[0], y + r * u[1]), r, color=PLUS, alpha=0.75, lw=0))
    ax.add_patch(Circle((x - r * u[0], y - r * u[1]), r, color=MINUS, alpha=0.75, lw=0))


def bond_panel(ax, title, verdict):
    ax.plot([-1, 1], [0, 0], color=INK2, lw=0.6, ls=":")
    ax.plot([-1, 1], [0, 0], "o", color=INK, ms=2.5)
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    ax.text(0, -1.0, verdict, ha="center", fontsize=8.5, color=INK2)


def figure_bonds() -> None:
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.6))
    # 1) s-s sigma
    bond_panel(ax[0], r"$V_{ss\sigma}<0$", "same sign overlap\n→ bonding")
    s_orbital(ax[0], -1, 0)
    s_orbital(ax[0], 1, 0)
    # 2) s-p sigma
    bond_panel(ax[1], r"$V_{sp\sigma}>0$", "s faces the − lobe of $p_x$\nhead-on (m = 0)")
    s_orbital(ax[1], -1, 0)
    p_orbital(ax[1], 1, 0, 0)
    # 3) p-p sigma
    bond_panel(ax[2], r"$V_{pp\sigma}>0$", "lobes along the bond\n(m = 0)")
    p_orbital(ax[2], -1, 0, 0)
    p_orbital(ax[2], 1, 0, 0)
    # 4) p-p pi
    bond_panel(ax[3], r"$V_{pp\pi}<0$", "side by side (|m| = 1)\nweaker than σ")
    p_orbital(ax[3], -1, 0, 90)
    p_orbital(ax[3], 1, 0, 90)
    # 5) symmetry zero
    bond_panel(ax[4], r"$\langle s|H|p_\perp\rangle = 0$", "+ and − cancel:\nzero by symmetry")
    s_orbital(ax[4], -1, 0)
    p_orbital(ax[4], 1, 0, 90)
    ax[4].plot([-1.7, 1.7], [0, 0], color=SERIES[2], lw=1.2)
    ax[4].text(1.75, 0.05, "mirror", fontsize=7, color=SERIES[2], ha="right", va="bottom")
    # 6) a p orbital at an angle = sigma part + pi part
    bond_panel(ax[5], r"$p_x$ at angle: $l\,\sigma + \sqrt{1-l^2}\,\pi$",
               r"$E_{x,x}=l^2V_{pp\sigma}+(1-l^2)V_{pp\pi}$")
    th = 40
    p_orbital(ax[5], -1, 0, th)
    p_orbital(ax[5], 1, 0, th)
    for x in ax:
        x.set_xlim(-1.8, 1.8)
    fig.text(0.5, 0.01, "blue = positive lobe, orange = negative lobe", ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "00_slater_koster_bonds.png")


def main() -> None:
    apply_style()
    figure_lattices()
    figure_bonds()


if __name__ == "__main__":
    main()
