"""
12_lecture_notes_figures.py -- One-idea-per-figure plots for the lecture notes,
in Spanish (documents_spanish/latex/figs) and English (documents_english/latex/figs).

Author: Jesús García Izquierdo

Logical structure
-----------------
Every function fig_xxx() follows the same three steps:
    1. build a model from tbsk.models (a TightBindingModel object),
    2. evaluate it on a path or on a mesh of the Brillouin zone,
    3. draw ONE result and print the numbers quoted in the notes.

Data types
----------
* E  : float array (N_k, N_bands). Rows are k-points, columns are bands, so that
       E[:, n] is directly the curve eps_n(k) and E.ravel() the full spectrum.
* kd : float array (N_k,), length walked along the path (horizontal axis).
* tk : list of (position, label) of the high-symmetry points.

Colour code (same as in the notes): blue = occupied / bonding states,
red = empty / antibonding states, gold = Fermi level and gaps,
green = lattice and reference curves, purple = symmetry labels.

Labels are written in Spanish in the code and passed through tr(), which looks
them up in the dictionary EN (str -> str) when the English set is being drawn.

Usage: python scripts/12_lecture_notes_figures.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.optimize import brentq
from scipy.special import ellipk, zeta

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from tbsk.kspace import (POINTS_CUBIC_CART, POINTS_FCC, POINTS_HONEYCOMB, POINTS_SQUARE,  # noqa: E402
                         cart_units_to_frac, k_path, uniform_mesh)
from tbsk.lattice import NEAREST_NEIGHBOUR  # noqa: E402
from tbsk.models import (A_CC, EXPERIMENTAL_GAPS, chain_model, cubic_s_band, dimerized_chain,  # noqa: E402
                         graphene_pz, graphene_sp, hbn_pz, perovskite_d_model, square_sp_model,
                         tetrahedral_semiconductor)
from tbsk.statistics import (K_B, chemical_potential, dos_gaussian, fermi_dirac, heat_capacity,  # noqa: E402
                             sommerfeld_cv)

OUT_DIRS = {"es": os.path.join(ROOT, "documents_spanish", "latex", "figs"),
            "en": os.path.join(ROOT, "documents_english", "latex", "figs")}
LANG = "es"             # current language, changed by the main loop
OCC, EMP, LAT, FER, SYM, GREY = "#1D4FBF", "#C8322B", "#2B8A3E", "#B97A00", "#7A35A8", "#6B7280"
HBAR2_2M = 3.80998      # hbar^2/2m_e  (eV Angstrom^2)
HARTREE, RY = 27.2114, 13.6057

FONTS = os.path.join(ROOT, "documents_spanish", "latex", "fonts")   # Inter ships with the LaTeX sources
for style in ("Regular", "Bold", "Italic"):
    font_manager.fontManager.addfont(os.path.join(FONTS, f"Inter-{style}.otf"))
plt.rcdefaults()        # ignore styles set by other scripts when launched from run_all.py
plt.rcParams.update({
    "font.family": "Inter", "font.size": 7, "mathtext.fontset": "stix", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "legend.fontsize": 6.5, "axes.labelsize": 7, "figure.constrained_layout.use": True,
})


EN = {
    "temperatura (K)": "temperature (K)", "cadena (1D)": "chain (1D)", "cuadrada (2D)": "square (2D)",
    "cúbica (3D)": "cubic (3D)", "fórmula de Sommerfeld": "Sommerfeld formula",
    "suma numérica sobre la banda": "numerical sum over the band", "suma numérica": "numerical sum",
    r"$c_V/k_B$ por celda": r"$c_V/k_B$ per cell", r"$10^3\,c_V/k_B$ por celda": r"$10^3\,c_V/k_B$ per cell",
    "antienlazante": "antibonding", "enlazante": "bonding", "solo término diagonal": "diagonal term only",
    "distancia entre núcleos (Å)": "distance between nuclei (Å)", "energía (eV)": "energy (eV)",
    "número de átomos $N$": "number of atoms $N$", "saltos iguales, celda doble": "equal hoppings, double cell",
    "valencia": "valence", "conducción": "conduction", "electrones": "electrons", "red elástica": "elastic lattice",
    r"dimerización $\delta=|t_1-t_2|$ (eV)": r"dimerization $\delta=|t_1-t_2|$ (eV)", "meV por átomo": "meV per atom",
    "parábola con masa $m^*$": "parabola with mass $m^*$", "cúbica simple": "simple cubic",
    r"$\rho_1$ (estados/eV celda)": r"$\rho_1$ (states/eV cell)", "sitios iguales": "equal sites",
    "modelo $sp^3s^*$": "$sp^3s^*$ model", "experimento": "experiment", "C (diamante)": "C (diamond)",
    r"$\varepsilon_F$ con $d^1$": r"$\varepsilon_F$ with $d^1$",
}


def tr(text):
    """Label in the current language."""
    return text if LANG == "es" else EN[text]


def num(text):
    """Number written with a decimal comma in Spanish and a decimal point in English."""
    return text.replace(".", ",") if LANG == "es" else text


def new(h=47, w=84, **kw):
    """Figure that fits one text column of the notes (width and height in mm)."""
    return plt.subplots(figsize=(w / 25.4, h / 25.4), **kw)


def save(fig, name):
    """Write the PDF, with the decimal separator of the current language on the axes."""
    comma = lambda v, _: num(f"{v:g}").replace("-", "\u2212")
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()).__name__ == "ScalarFormatter":
                axis.set_major_formatter(comma)
    fig.savefig(os.path.join(OUT_DIRS[LANG], name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def path_axes(ax, kd, tk):
    """Vertical guides and labels at the high-symmetry points of a band plot."""
    ax.set_xlim(kd[0], kd[-1])
    ax.set_xticks([x for x, _ in tk], [l_ for _, l_ in tk])
    for x, _ in tk:
        ax.axvline(x, color="#D8DBE0", lw=0.6, zorder=0)
    ax.set_ylabel(tr("energía (eV)"))


def fermi_line(ax, e, text=r"$\varepsilon_F$"):
    ax.axhline(e, color=FER, lw=0.9, ls="--")
    ax.text(1.0, e, text, transform=ax.get_yaxis_transform(), color=FER, ha="right", va="bottom", fontsize=7.5)


# ------------------------------------------------------------------ theory --
def fig_fermi():
    """Fermi function for three temperatures, in units of mu."""
    fig, ax = new(40)
    x = np.linspace(0, 2, 600)
    for r, c, lab in [(0.002, OCC, r"$k_BT\ll\mu$"), (0.05, LAT, num("$k_BT$ = 0.05 $\\mu$")), (0.15, EMP, num("$k_BT$ = 0.15 $\\mu$"))]:
        ax.plot(x, 1 / (np.exp(np.clip((x - 1) / r, -500, 500)) + 1), color=c, label=lab)
    ax.axvline(1, color=FER, lw=0.8, ls="--")
    ax.set_xlabel(r"$\varepsilon/\mu$"); ax.set_ylabel(r"$f_{FD}(\varepsilon)$"); ax.legend(loc="upper right")
    save(fig, "fermi")


def fig_dos_dim():
    """DOS of an s band on the chain, square and simple cubic lattices (|t| = 1)."""
    fig, axs = new(38, sharey=False, ncols=3)
    e = np.linspace(-1, 1, 801)
    x = e[np.abs(e) < 0.9995] * 2
    axs[0].plot(x, 2 / (np.pi * np.sqrt(4 - x ** 2)), color=OCC); axs[0].set_ylim(0, 1.6)
    y = e * 4; ok = (np.abs(y) < 3.999) & (np.abs(y) > 1e-3)
    axs[1].plot(y[ok], ellipk(1 - (y[ok] / 4) ** 2) / np.pi ** 2, color=OCC); axs[1].set_ylim(0, 0.9)
    m = cubic_s_band("sc", -1.0, 1.0)
    z = np.linspace(-6.4, 6.4, 500)
    d3 = dos_gaussian(m.bands(uniform_mesh(m.crystal, 100, shift=True)), z, 0.06)
    axs[2].plot(z, d3, color=OCC); axs[2].set_ylim(0, 0.36)
    for a, tt in zip(axs, (tr("cadena (1D)"), tr("cuadrada (2D)"), tr("cúbica (3D)"))):
        a.set_title(tt, fontsize=7); a.set_xlabel(r"$\varepsilon/|t|$"); a.set_yticks([])
    axs[0].set_ylabel(r"$\rho_1(\varepsilon)$")
    save(fig, "dos_dim")


def fig_cv_metal():
    """Exact heat capacity of a simple-cubic s band (0.6 electrons per atom) vs the linear Sommerfeld law."""
    m = cubic_s_band("sc", -1.0, 1.0)
    E = m.bands(uniform_mesh(m.crystal, 130, shift=True))
    n = 0.6
    eF = chemical_potential(E, n, 0.0)
    rho = dos_gaussian(E, np.array([eF - 0.1, eF, eF + 0.1]), 0.05)[1]
    T = np.linspace(300, 3000, 10)
    cv = np.array([heat_capacity(E, n, t) for t in T])
    print(f"[cv_metal] eF={eF:.3f} rho={rho:.4f} T_F={(eF - E.min()) / K_B:.0f} K, ratio={np.round(cv / [sommerfeld_cv(rho, t) for t in T], 3)}")
    fig, ax = new(40)
    ax.plot([0, 3000], [0, sommerfeld_cv(rho, 3000) / K_B], color=LAT, label=tr("fórmula de Sommerfeld"))
    ax.plot(T, cv / K_B, "o", ms=3, color=OCC, label=tr("suma numérica sobre la banda"))
    ax.set_xlabel(tr("temperatura (K)")); ax.set_ylabel(tr(r"$c_V/k_B$ por celda")); ax.set_xlim(0); ax.set_ylim(0); ax.legend()
    save(fig, "cv_metal")


def fig_h2plus():
    """LCAO energies of H2+ with two unscaled 1s orbitals (exact integrals, R in Bohr radii)."""
    R = np.linspace(0.9, 8, 1500)
    S = np.exp(-R) * (1 + R + R ** 2 / 3)
    J = HARTREE * np.exp(-2 * R) * (1 + 1 / R)          # Coulomb part, internuclear repulsion included
    K = HARTREE * (S / R - np.exp(-R) * (1 + R))        # off-diagonal (hopping) part, repulsion included
    Eb, Ea = (J + K) / (1 + S), (J - K) / (1 - S)       # energies relative to H(1s) + H+
    i = Eb.argmin()
    print(f"[h2plus] R_min={R[i]:.2f} a0={R[i] * 0.529177:.2f} A, D_e={-Eb[i]:.2f} eV")
    fig, ax = new(45)
    ax.plot(R * 0.529177, Ea, color=EMP, label=tr("antienlazante"))
    ax.plot(R * 0.529177, J, color=GREY, ls="--", lw=1, label=tr("solo término diagonal"))
    ax.plot(R * 0.529177, Eb, color=OCC, label=tr("enlazante"))
    ax.axhline(0, color=GREY, lw=0.5); ax.set_ylim(-3, 8)
    ax.plot(R[i] * 0.529177, Eb[i], "o", ms=3, color=FER)
    ax.set_xlabel(tr("distancia entre núcleos (Å)")); ax.set_ylabel(tr("energía (eV)")); ax.legend(loc="upper right")
    save(fig, "h2plus")


# ----------------------------------------------------- results: chains, metals --
def fig_molecule():
    t = -2.5; Ns = [1, 2, 3, 4, 6, 10, 20, 40]
    fig, ax = new(45)
    for i, N in enumerate(Ns):
        H = t * (np.eye(N, k=1) + np.eye(N, k=-1)); e = np.linalg.eigvalsh(H)
        assert np.allclose(e, np.sort(2 * t * np.cos(np.arange(1, N + 1) * np.pi / (N + 1))))
        for x in e:
            ax.hlines(x, i - .35, i + .35, color=OCC if x < -1e-9 else EMP if x > 1e-9 else FER, lw=0.9)
    ax.axhspan(-5, 5, color="#EEF0F3", zorder=0)
    ax.set_xticks(range(len(Ns)), Ns); ax.set_xlabel(tr("número de átomos $N$")); ax.set_ylabel(tr("energía (eV)"))
    save(fig, "molecula")


def fig_chain():
    t = -2.5; m = chain_model(t=t); k = np.linspace(-np.pi, np.pi, 401)
    E = m.bands(np.column_stack([k, 0 * k, 0 * k]))[:, 0]
    fig, ax = new(45)
    ax.plot(k / np.pi, np.where(E <= 0.02, E, np.nan), color=OCC, lw=2); ax.plot(k / np.pi, np.where(E >= -0.02, E, np.nan), color=EMP)
    ax.fill_between(k / np.pi, -5, E, where=E <= 0, color=OCC, alpha=.12, lw=0)
    fermi_line(ax, 0); ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -.5, 0, .5, 1], [r"$-\pi/a$", r"$-\pi/2a$", "0", r"$\pi/2a$", r"$\pi/a$"]); ax.set_ylabel(tr("energía (eV)"))
    save(fig, "cadena")


def fig_dimer():
    t1, t2, t0 = -2.85, -2.15, -2.5; m = dimerized_chain(t1, t2); k = np.linspace(-np.pi / 2, np.pi / 2, 401)
    E = m.bands(np.column_stack([k, 0 * k, 0 * k]))
    print(f"[dimer] gap={E[:, 1].min() - E[:, 0].max():.3f} eV")
    fig, ax = new(47)
    f = 2 * abs(t0) * np.cos(k)
    ax.plot(k / np.pi, f, color=LAT, ls="--", lw=0.9, label=tr("saltos iguales, celda doble")); ax.plot(k / np.pi, -f, color=LAT, ls="--", lw=0.9)
    ax.plot(k / np.pi, E[:, 0], color=OCC, label=tr("valencia")); ax.plot(k / np.pi, E[:, 1], color=EMP, label=tr("conducción"))
    ax.axhspan(-0.7, 0.7, color=FER, alpha=.15, lw=0); ax.text(0, 0, num("gap 1.4 eV"), color=FER, ha="center", va="center")
    ax.set_xticks([-.5, 0, .5], [r"$-\pi/2a$", "0", r"$\pi/2a$"]); ax.set_ylabel(tr("energía (eV)")); ax.set_xlim(-.5, .5); ax.set_ylim(-5.6, 8.2)
    ax.legend(ncols=2, loc="upper center")
    save(fig, "dimero")


def fig_peierls():
    """Electronic energy gained by dimerising plus an elastic cost K delta^2/2."""
    t0 = -2.5; q = (np.arange(20000) + .5) / 20000 * np.pi
    Eel = lambda d: -np.abs((t0 - d / 2) + (t0 + d / 2) * np.exp(1j * q)).mean()
    d = np.linspace(0, 1.2, 121); e = np.array([Eel(x) for x in d]) - Eel(0)
    d0, h = 0.7, 1e-3
    K = -(Eel(d0 + h) - Eel(d0 - h)) / (2 * h) / d0        # stationarity at delta = 0.7 eV
    tot = e + K * d ** 2 / 2
    print(f"[peierls] electronic gain at 0.7 = {1e3 * (Eel(.7) - Eel(0)):.1f} meV/atom, K={K:.3f} 1/eV, net={1e3 * tot[70]:.1f} meV/atom")
    fig, ax = new(42)
    ax.plot(d, 1e3 * e, color=OCC, label=tr("electrones")); ax.plot(d, 1e3 * K * d ** 2 / 2, color=LAT, label=tr("red elástica"))
    ax.plot(d, 1e3 * tot, color="#1C1F24", label="total"); ax.plot(.7, 1e3 * tot[70], "o", ms=3.5, color=FER); ax.axhline(0, color=GREY, lw=.5)
    ax.set_ylim(-110, 110); ax.set_xlabel(tr(r"dimerización $\delta=|t_1-t_2|$ (eV)")); ax.set_ylabel(tr("meV por átomo")); ax.legend(loc="lower left")
    save(fig, "peierls")


def fig_square():
    m = square_sp_model(); kc, kd, tk = k_path(m.crystal, POINTS_SQUARE, ["Γ", "X", "M", "Γ"], 90)
    # Eigenvector weights identify the orbital character of every band point.
    fig, ax = new(56)
    cols = np.array([[0x1D, 0x4F, 0xBF], [0xC8, 0x32, 0x2B], [0x2B, 0x8A, 0x3E]]) / 255  # s, (px,py), pz
    for x, k in zip(kd, kc):
        e, c = np.linalg.eigh(m.h_k(k)); w = np.abs(c) ** 2
        rgb = np.stack([w[0], w[1] + w[2], w[3]], 1) @ cols
        ax.scatter([x] * 4, e, c=rgb, s=2.2, lw=0)
    for c, l_ in zip(cols, ("$s$", "$p_x,p_y$", "$p_z$")):
        ax.plot([], [], color=c, label=l_)
    path_axes(ax, kd, tk); ax.set_ylim(-9, 9); ax.legend(ncols=3, loc="upper center")
    pos = {l_: x for x, l_ in tk}
    for P, items in {"Γ": [(-8, "$A_{1g}$"), (.4, "$A_{2u}$"), (4.2, "$E_u$")], "M": [(-.2, "$E_u$"), (.9, "$A_{1g}$"), (3.6, "$A_{2u}$")]}.items():
        for e, l_ in items:
            ax.annotate(l_, (pos[P] if P == "M" else 0, e), xytext=(3, 5 if e != -.2 else -10), textcoords="offset points", color=SYM, fontsize=7)
    save(fig, "cuadrada")


def cubic(kind, a, path, t=-1.0):
    m = cubic_s_band(kind, t, a)
    pts = {l_: cart_units_to_frac(m.crystal, kc, a) for l_, kc in POINTS_CUBIC_CART[kind].items()}
    return (m, *k_path(m.crystal, pts, path, 90))


def fig_na():
    a, t = 4.23, -1.0; m, kc, kd, tk = cubic("bcc", a, ["Γ", "H", "N", "Γ"])
    E = m.bands(kc)[:, 0]; Em = m.bands(uniform_mesh(m.crystal, 60, shift=True)); eF = chemical_potential(Em, 1., 0.)
    d, z = NEAREST_NEIGHBOUR["bcc"]; A = abs(t) * z * (d * a) ** 2 / 6
    print(f"[na] d={d * a:.3f} A, m*/m={HBAR2_2M / A:.3f}, eF={eF:.3f}; |t| for m*=m: {HBAR2_2M / (A):.3f} eV")
    fig, ax = new(45)
    ax.plot(kd, np.where(E <= eF, E, np.nan), color=OCC, lw=2); ax.plot(kd, np.where(E >= eF, E, np.nan), color=EMP)
    q = np.linspace(0, .75, 60)
    ax.plot(q, -8 + A * q ** 2, color=LAT, ls=":", lw=1.2, label=tr("parábola con masa $m^*$")); ax.plot(kd[-1] - q, -8 + A * q ** 2, color=LAT, ls=":", lw=1.2)
    path_axes(ax, kd, tk); fermi_line(ax, eF); ax.set_ylim(-9, 9.5); ax.set_ylabel(r"$\varepsilon/|t|$"); ax.legend(loc="upper right")
    save(fig, "sodio")


def fig_dos_cubic():
    e = np.linspace(-13, 9, 900); fig, axs = new(56, nrows=3, sharex=True)
    for ax, kind, n, zz in zip(axs, ("sc", "bcc", "fcc"), (tr("cúbica simple"), "BCC", "FCC"), (6, 8, 12)):
        m = cubic_s_band(kind, -1.0, 1.0); Em = m.bands(uniform_mesh(m.crystal, 90, shift=True)); r = dos_gaussian(Em, e, .08)
        eF = chemical_potential(Em, 1., 0.); print(f"[cubic] {kind} min={Em.min():.2f} max={Em.max():.2f} eF={eF:.2f}")
        ax.plot(e, r, color=OCC); ax.fill_between(e, 0, r, where=e <= eF, color=OCC, alpha=.2, lw=0); ax.axvline(eF, color=FER, ls="--", lw=.9)
        ax.set_yticks([]); ax.set_ylim(0, .6 if kind != "sc" else .4); ax.text(.02, .72, f"{n}, $z={zz}$", transform=ax.transAxes)
    axs[1].set_ylabel(r"$\rho_1(\varepsilon)$"); axs[2].set_xlabel(r"$\varepsilon/|t|$")
    save(fig, "dos_cubicas")


# -------------------------------------------------- results: graphene and h-BN --
def fig_graphene():
    m = graphene_pz(); kc, kd, tk = k_path(m.crystal, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 90); E = m.bands(kc)
    fig, ax = new(50); ax.plot(kd, E[:, 0], color=OCC); ax.plot(kd, E[:, 1], color=EMP); path_axes(ax, kd, tk); fermi_line(ax, 0)
    pos = {l_: x for x, l_ in tk}
    ax.annotate("$E''$", (pos["K"], 0), xytext=(-13, 4), textcoords="offset points", color=SYM, fontsize=8)
    save(fig, "grafeno")


def fig_graphene_dos():
    m = graphene_pz(); Em = m.bands(uniform_mesh(m.crystal, 600, shift=True)); e = np.linspace(-9, 9, 900); r = dos_gaussian(Em, e, .05)
    fig, ax = new(42); ax.plot(e, r, color=GREY, lw=.8)
    ax.fill_between(e, 0, r, where=e <= 0, color=OCC, alpha=.3, lw=0); ax.fill_between(e, 0, r, where=e >= 0, color=EMP, alpha=.12, lw=0)
    A = 4 * np.sqrt(3) / (3 * np.pi * 2.7 ** 2); x = np.linspace(-2, 2, 50); ax.plot(x, A * abs(x), color=LAT, ls="--", lw=1, label=r"$A|\varepsilon|$")
    ax.axvline(0, color=FER, ls="--", lw=.9); ax.set_xlabel(tr("energía (eV)")); ax.set_ylabel(tr(r"$\rho_1$ (estados/eV celda)")); ax.legend(); ax.set_ylim(0, 1.2)
    save(fig, "grafeno_dos")


def fig_graphene_cv():
    m = graphene_pz(); Em = m.bands(uniform_mesh(m.crystal, 900)); T = np.linspace(300, 1500, 9); A = 4 * np.sqrt(3) / (3 * np.pi * 2.7 ** 2)
    cv = np.array([heat_capacity(Em, 2., t) for t in T]); th = lambda t: 9 * zeta(3) * A * K_B ** 3 * t ** 2
    print(f"[graphene cv] ratio={np.round(cv / th(T), 3)}, A={A:.4f}, n_thermal")
    x = np.linspace(0, 1500, 100); fig, ax = new(40); ax.plot(x, 1e3 * th(x) / K_B, color=LAT, label=r"$9\zeta(3)A\,k_B^3T^2$")
    ax.plot(T, 1e3 * cv / K_B, "o", ms=3, color=OCC, label=tr("suma numérica")); ax.set_xlabel(tr("temperatura (K)")); ax.set_ylabel(tr(r"$10^3\,c_V/k_B$ por celda")); ax.legend()
    ax.set_xlim(0); ax.set_ylim(0); save(fig, "grafeno_cv")


def fig_hbn():
    m, g = hbn_pz(), graphene_pz(a_cc=1.45); kc, kd, tk = k_path(m.crystal, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 90); E, G = m.bands(kc), g.bands(kc)
    fig, ax = new(50); ax.plot(kd, G, color=LAT, ls="--", lw=.9); ax.plot([], [], color=LAT, ls="--", lw=.9, label=tr("sitios iguales"))
    ax.plot(kd, E[:, 0], color=OCC); ax.plot(kd, E[:, 1], color=EMP); ax.axhspan(-2.3, 2.3, color=FER, alpha=.15, lw=0)
    ax.text(.97, 0, num("gap 4.6 eV"), color=FER, ha="right", va="center", transform=ax.get_yaxis_transform()); path_axes(ax, kd, tk); ax.legend(loc="lower center")
    save(fig, "hbn")


def fig_sigma_pi():
    m = graphene_sp(); kc, kd, tk = k_path(m.crystal, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 90)
    fig, ax = new(56)
    from scipy.linalg import eigh
    ip = [i for i, o in enumerate(["s", "px", "py", "pz"] * 2) if o == "pz"]
    pi, sg = [], []
    for k in kc:   # block-diagonalisation: pz (odd under z -> -z) never mixes with s, px, py (even)
        H, S = m.h_k(k), m.s_k(k); r = [i for i in range(8) if i not in ip]
        assert np.abs(H[np.ix_(ip, r)]).max() < 1e-12
        pi.append(eigh(H[np.ix_(ip, ip)], S[np.ix_(ip, ip)], eigvals_only=True)); sg.append(eigh(H[np.ix_(r, r)], S[np.ix_(r, r)], eigvals_only=True))
    pi, sg = np.array(pi), np.array(sg)
    ax.plot(kd, sg, color=OCC); ax.plot(kd, pi, color=EMP); ax.plot([], [], color=OCC, label=r"$\sigma$ ($s,p_x,p_y$)"); ax.plot([], [], color=EMP, label=r"$\pi$ ($p_z$)")
    path_axes(ax, kd, tk); fermi_line(ax, 0); ax.set_ylim(-20, 25); ax.legend(ncols=2, loc="upper center")
    print(f"[sigma-pi] sigma top={sg[:, 2].max():.2f}, sigma* bottom={sg[:, 3].min():.2f}, pi width val={-pi[:, 0].min():.2f}, cond={pi[:, 1].max():.2f}")
    save(fig, "sigma_pi")


# -------------------------------------------- results: semiconductors, perovskites --
def fig_semis():
    gaps = {}
    for el in ("C", "Si", "Ge"):
        m = tetrahedral_semiconductor(el); kc, kd, tk = k_path(m.crystal, POINTS_FCC, ["L", "Γ", "X", "W", "K", "Γ"], 90)
        E = m.bands(kc); E -= E[:, 3].max(); i = E[:, 4].argmin(); gaps[el] = E[i, 4]
        gi = [x for x, l_ in tk if l_ == "Γ"][0]; direct = E[np.argmin(abs(kd - gi)), 4]
        print(f"[{el}] gap={gaps[el]:.3f}, direct at Γ={direct:.2f}, valence width={-E[:, 0].min():.2f}")
        if el == "C":
            continue
        fig, ax = new(54); ax.plot(kd, E[:, :4], color=OCC); ax.plot(kd, E[:, 4:], color=EMP); ax.axhspan(0, gaps[el], color=FER, alpha=.2, lw=0)
        path_axes(ax, kd, tk); ax.set_ylim(-13.5, 6.5); ax.plot(kd[i], gaps[el], "v", ms=4, color=FER); ax.plot(gi, 0, "^", ms=4, color=FER)
        ax.annotate("$T_2$", (gi, 0), xytext=(4, -9), textcoords="offset points", color=SYM, fontsize=8); ax.annotate("$A_1$", (gi, E[:, 0].min()), xytext=(4, 3), textcoords="offset points", color=SYM, fontsize=8)
        save(fig, el.lower())
    fig, ax = new(38); x = np.arange(3)
    for s, v, c, l_ in [(-.18, list(gaps.values()), OCC, tr("modelo $sp^3s^*$")), (.18, [EXPERIMENTAL_GAPS[e][0] for e in gaps], LAT, tr("experimento"))]:
        b = ax.bar(x + s, v, .34, color=c, label=l_); ax.bar_label(b, [num(f"{y:.2f}") for y in v], fontsize=6.5)
    ax.set_xticks(x, [tr("C (diamante)"), "Si", "Ge"]); ax.set_ylabel("gap (eV)"); ax.set_ylim(0, 6.3); ax.legend(); save(fig, "gaps")


def fig_perovskite():
    m = perovskite_d_model(); a = 3.84; pts = {l_: cart_units_to_frac(m.crystal, kc, a) for l_, kc in POINTS_CUBIC_CART["sc"].items()}
    kc, kd, tk = k_path(m.crystal, pts, ["Γ", "X", "M", "Γ", "R"], 90); fig, ax = new(56)
    for x, k in zip(kd, kc):
        e, c = np.linalg.eigh(m.h_k(k)); w = (np.abs(c[:3]) ** 2).sum(0)[:, None]
        ax.scatter([x] * 5, e, c=w * np.array([[.114, .31, .749]]) + (1 - w) * np.array([[.784, .196, .169]]), s=2.2, lw=0)
    Em = m.bands(uniform_mesh(m.crystal, 60, shift=True)); eF = chemical_potential(Em, 1., 0.); e2 = chemical_potential(Em, 0.001, 0.0)
    print(f"[perovskite] eF(d1)={eF:.3f}, t2g bottom={Em.min():.3f}")
    path_axes(ax, kd, tk); ax.axhline(eF, color=FER, lw=.9, ls="--", label=tr(r"$\varepsilon_F$ con $d^1$")); ax.set_ylim(-2, 6.8)
    ax.plot([], [], color=OCC, label="$t_{2g}$"); ax.plot([], [], color=EMP, label="$e_g$"); ax.legend(ncols=3, loc="upper center")
    ax.annotate("$T_{2g}$", (0, -1.02), xytext=(2, -8), textcoords="offset points", color=SYM); ax.annotate("$E_g$", (0, 1.29), xytext=(2, 3), textcoords="offset points", color=SYM)
    save(fig, "perovskita")


if __name__ == "__main__":
    for LANG in OUT_DIRS:
        print(f"--- language: {LANG}")
        os.makedirs(OUT_DIRS[LANG], exist_ok=True)
        for name, f in list(globals().items()):
            if name.startswith("fig_"):
                f()
