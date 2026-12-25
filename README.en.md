# Electronic Structure of Solids in Python: Tight-Binding, Slater–Koster and Group Theory (Graphene, h-BN, Silicon, Metals and Perovskites)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Topics](https://img.shields.io/badge/topics-tight--binding%20%7C%20slater--koster%20%7C%20group--theory%20%7C%20condensed--matter-2a78d6)](https://github.com/topics/tight-binding)
[![Tests](https://img.shields.io/badge/tests-28%20passing-1baf7a)](tests/test_physics.py)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory/blob/main/notebooks/tight_binding_tutorial_en.ipynb)

**Author:** [Jesús García Izquierdo](https://github.com/jesus-garcia-izquierdo) | Physicist and Researcher (M.Sc. student in Condensed Matter Physics).

**Language:** [versión en español](README.md) | English

---

## The Physical Problem

Why does copper conduct, why does diamond not, and why does graphene lie at the limit between the two? All three are made of the same things, nuclei and electrons that attract and repel each other through the electric force. This repository starts from that common description and arrives, step by step, at the energy bands of specific materials. Only an introductory course in quantum mechanics is needed.

**1. The starting point.** Every solid has the same Hamiltonian, with the kinetic energy of nuclei and electrons and their Coulomb energies.

$$\hat H=\hat T_n+\hat T_e+\hat V_{nn}+\hat V_{ne}+\hat V_{ee}$$

It cannot be solved directly. The wave function of $N$ electrons depends on $3N$ coordinates at once, and with 10 points per coordinate $10^{3N}$ numbers would be needed to store it.

**2. From N electrons to one.** The nuclei are thousands of times heavier than the electrons, and are considered fixed (Born-Oppenheimer). The repulsion between electrons is replaced by its average (mean field). The Hamiltonian becomes a sum of equal terms, one per electron.

$$\hat H\approx\sum_{i=1}^{N}\hat h(i),\qquad \hat h\,\psi_n=\varepsilon_n\psi_n,\qquad E=\sum_{n\sigma}n_{n\sigma}\,\varepsilon_n$$

It is enough to solve one equation for a single electron and occupy the levels from the bottom up, with two electrons in each.

**3. From a solid to a cell.** In a crystal the potential repeats, so the state only changes by a phase from one cell to another (Bloch's theorem).

$$\psi_{n\mathbf k}(\mathbf r+\mathbf R)=e^{i\mathbf k\cdot\mathbf R}\,\psi_{n\mathbf k}(\mathbf r)$$

The problem is solved in one cell, once for each $\mathbf k$. The energies $\varepsilon_n(\mathbf k)$ are the bands.

**4. From a differential equation to a matrix.** The state is written as a sum of atomic orbitals. Each neighbor contributes a hopping multiplied by its phase (tight-binding), and the hoppings are obtained from a few numbers and the orientation of the bond (Slater–Koster).

$$H_{ij}(\mathbf k)=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}\,t_{ij}(\mathbf R)$$

**5. What is known without computing.** The symmetry of the crystal determines which levels have the same energy and which orbitals do not mix (group theory).

**6. The answer.** The bands are filled and the Fermi level is located. If it cuts a band, the solid is a metal. If it falls in a gap, it is an insulator or a semiconductor. If the bands only touch at a point, it is a semimetal, like graphene.

## Models and Results

The column "Part" indicates where each result is explained in the lecture notes.

| Part | Script | Material or concept | Result |
|---|---|---|---|
| 3 | `10_dos_fermi_dirac_sommerfeld.py` | Density of states, Fermi-Dirac, Sommerfeld | $c_V\propto T$ in a metal and $c_V\propto T^2$ in graphene |
| 5 | `11_group_theory_projection_operators.py` | Bloch representation and projectors | Predicted irreps equal to the numerical ones in 15 cases |
| 6 | `01_chains_hydrogen_polyacetylene.py` | H chain and polyacetylene, Peierls instability | Levels $2t\cos\frac{m\pi}{N+1}$; gap $2\lvert t_1-t_2\rvert=1.4$ eV (experiment, about 1.5 eV) |
| 6 | `02_square_lattice_sp_slater_koster.py` | Square lattice with $s$ and $p$ orbitals | Levels $A_{1g}$, $A_{2u}$ and doublet $E_u$ at $\Gamma$ |
| 6 | `07_cubic_s_band_metals.py` | $s$ band in the SC, BCC and FCC lattices | $m^*=3\hbar^2/(z\lvert t\rvert d^2)$; asymmetric FCC band |
| 7 | `03_graphene_dirac_cones.py` | $\pi$ bands of graphene, Dirac cones | $\hbar v_F=\tfrac32\lvert t\rvert a=5.75$ eV Å; doublet $E''$ at $K$ |
| 7 | `04_hbn_vs_graphene.py` | Boron nitride: two different sites | Gap $=\varepsilon_B-\varepsilon_N$, located at $K$ |
| 7 | `05_graphene_nonorthogonal_overlap.py` | Non-orthogonal basis | The empty bands are wider than the occupied ones |
| 7 | `06_graphene_sigma_pi_slater_koster.py` | $\sigma$ and $\pi$ bands of graphene | They do not mix, because of the reflection in the plane |
| 8 | `08_tetrahedral_semiconductors_C_Si_Ge.py` | C, Si and Ge with the $sp^3s^*$ model | Gaps 5.32, 1.17 and 0.76 eV (experiment, 5.48, 1.17 and 0.74); fitted parameters |
| 8 | `09_perovskites_t2g_eg_crystal_field.py` | SrTiO₃ and SrVO₃, crystal field | $\Gamma_d=E_g\oplus T_{2g}$; insulator ($d^0$) and metal ($d^1$) |
| 2, 4 | `00_concept_figures.py` | Lattices, Brillouin zones, $\sigma$ and $\pi$ bonds | Concept figures |
| 1-8 | `12_lecture_notes_figures.py` | All the plots of the lecture notes, in both languages | One idea per figure |

The symmetry labels are computed by the code. The main analytic results are checked with 28 tests. One of them checks step 2: it compares the exact energy of several electrons, obtained in the full Fock space, with the sum of levels.

<!-- ESPACIO PARA GIF/IMAGEN: inserta aquí una previsualización, por ejemplo
     ![Dirac cones of graphene](figures/03_graphene_dirac_cones.png)
     o un GIF del gap del h-BN abriéndose al aumentar la diferencia entre sitios. -->

## Quick Start

Requirements: Python 3.10 or later, `numpy`, `scipy` and `matplotlib`. `pytest` is optional. XeLaTeX is needed to recompile the notes.

```bash
git clone https://github.com/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory.git
cd tight-binding-slater-koster-group-theory
pip install -r requirements.txt

python scripts/03_graphene_dirac_cones.py    # one simulation
python run_all.py                            # all figures and checks
python -m unittest -v                        # 28 tests
```

Minimal use of the package:

```python
import numpy as np
from tbsk.models import graphene_pz, symmetry_graphene
from tbsk.kspace import POINTS_HONEYCOMB
from tbsk.symmetry import classify_multiplets

g = graphene_pz(t=-2.7)                                  # pi bands of graphene
K = g.crystal.frac_to_cart_k(POINTS_HONEYCOMB["K"])
ops, table = symmetry_graphene(g, K, "K")               # little group of K: D3h
print([m.label() for m in classify_multiplets(g, K, ops, table)])   # ["E''"] -> Dirac point
```

Structure of the repository:

```
tbsk/                package: lattices, Slater-Koster, Hamiltonians, symmetry, statistics
scripts/             one simulation per material or concept
tests/               checks of the analytic results
notebooks/           tutorial for Google Colab, in Spanish and English
figures/             figures of the scripts and table of irreps
documents_spanish/   notes in PDF, LaTeX source and guide to databases, in Spanish
documents_english/   the same documents in English
```

## Theoretical Documentation

The lecture notes have 27 pages and eight parts. The first five develop the theory in the order above and the last three apply it to materials. Every concept follows the same path: what it is, what it is made of, what follows from it, what it connects to and which doubts it raises. Each part starts with a summary and ends with worked exercises.

- [Lecture notes (PDF)](documents_english/electronic_structure_lecture_notes.pdf) and their [LaTeX source](documents_english/latex)
- [Guide to compare with materials databases](documents_english/materials_databases.md)
- [Interactive notebook](notebooks/tight_binding_tutorial_en.ipynb)

## How to cite

```bibtex
@software{garcia_izquierdo_2026_tight_binding,
  author    = {García Izquierdo, Jesús},
  title     = {Electronic Structure of Solids in Python: Tight-Binding, Slater--Koster and Group Theory},
  year      = {2026},
  version   = {3.0.0},
  publisher = {GitHub},
  url       = {https://github.com/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory}
}
```
