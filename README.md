# Tight-Binding Band Structures with Slater–Koster and Group Theory in Python: Graphene, h-BN, Silicon, Germanium, Cubic Metals and Perovskites

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Topics](https://img.shields.io/badge/topics-tight--binding%20%7C%20slater--koster%20%7C%20group--theory%20%7C%20condensed--matter-2a78d6)](https://github.com/topics/tight-binding)
[![Tests](https://img.shields.io/badge/tests-24%20passing-1baf7a)](tests/test_physics.py)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory/blob/main/notebooks/tight_binding_tutorial.ipynb)

**Autor:** [Jesús García Izquierdo](https://github.com/jesus-garcia-izquierdo) | Físico e Investigador (M.Sc. student in Condensed Matter Physics).

---

## El Problema Físico

¿Por qué el grafeno es un semimetal con conos de Dirac y el nitruro de boro hexagonal (h-BN), con la misma red, es
aislante? ¿Por qué el gap disminuye de diamante a silicio y a germanio? ¿Por qué los orbitales $d$ de una perovskita se
separan exactamente en un triplete $t_{2g}$ y un doblete $e_g$? ¿Qué degeneraciones de una estructura de bandas son
accidentales y cuáles son **obligatorias**? Este repositorio responde a estas preguntas con materiales sencillos,
modelos **tight-binding (LCAO)** con integrales de **Slater–Koster**, **teoría de grupos** aplicada a los estados de
Bloch y la **mecánica estadística** de los electrones en bandas. Está pensado para quien solo ha cursado un curso
introductorio de mecánica cuántica.

Marco teórico (de lo general a lo particular):

1. **Del enlace a la banda.** Dos átomos acoplados dan un par enlazante/antienlazante separado $2|t|$; $N$ átomos dan $N$ niveles en una banda de anchura finita.
2. **Teorema de Bloch.** Las traslaciones conmutan con $\hat H$: $\psi_{n\mathbf k}(\mathbf r+\mathbf R)=e^{i\mathbf k\cdot\mathbf R}\psi_{n\mathbf k}(\mathbf r)$, y $\mathbf k$ vive en la zona de Brillouin.
3. **Tight-binding.** $H(\mathbf k)=\sum_{\mathbf R}H(\mathbf R)\,e^{i\mathbf k\cdot\mathbf R}$ (“salto × fase”), con $HC=\varepsilon SC$ en base no ortogonal.
4. **Slater–Koster.** Todos los saltos entre orbitales $s,p,d$ salen de unos pocos parámetros ($V_{ss\sigma}, V_{pp\sigma}, V_{pp\pi}, V_{dd\sigma},\dots$) **rotando** la matriz del enlace: $E(\mathbf d)=D_a(Q)\,E_{\rm enlace}\,D_b(Q)^T$.
5. **Teoría de grupos.** Las operaciones del grupo pequeño de $\mathbf k$ actúan sobre las sumas de Bloch como $U(g)_{(j\beta),(i\alpha)}=e^{-i(R\mathbf k)\cdot\mathbf L_i}D_{\beta\alpha}(R)$; sus caracteres predicen niveles, degeneraciones y mezclas **antes de diagonalizar** (p. ej. $d\to E_g\oplus T_{2g}$ en $O_h$, $E''$ de $D_{3h}$ en el punto de Dirac).
6. **Estadística de Fermi–Dirac.** De la densidad de estados se obtienen $\varepsilon_F$, $\mu(T)$ y el calor específico electrónico (Sommerfeld, $c_V\propto T$; grafeno, $c_V\propto T^2$).

Todo el código está escrito desde cero en Python/NumPy (paquete `tbsk/`), profusamente comentado, y **cada fórmula
analítica de los apuntes se verifica con un test automático**. Las etiquetas de simetría de todas las figuras se
calculan con el código, no se escriben a mano.

## Modelos y Resultados

| Script | Material y concepto físico | Resultado clave (verificado numéricamente) |
|---|---|---|
| `00_concept_figures.py` | Redes, zonas de Brillouin, enlaces $\sigma/\pi/$ cero por simetría | Vocabulario visual de los apuntes (ZB por construcción de Voronoi) |
| `01_chains_hydrogen_polyacetylene.py` | Cadena de H y poliacetileno; inestabilidad de Peierls | Niveles $2t\cos\frac{m\pi}{N+1}$ exactos; gap $2\lvert t_1-t_2\rvert=1.4$ eV (exp. ≈1.5 eV) |
| `02_square_lattice_sp_slater_koster.py` | Red cuadrada $s,p_x,p_y,p_z$ con Slater–Koster | Fórmula analítica (error $5\times10^{-15}$ eV); irreps $A_{1g},A_{2u},E_u$ ($D_{4h}$) |
| `03_graphene_dirac_cones.py` | Grafeno $\pi$: conos de Dirac, semimetal | $\hbar v_F=\tfrac32\lvert t\rvert a=5.75$ eV Å; doblete $E''$ de $D_{3h}$ en $K$ |
| `04_hbn_vs_graphene.py` | h-BN: romper la simetría A↔B abre un gap | Gap $=\varepsilon_B-\varepsilon_N$; $E''\to E^{(1)\prime\prime}\oplus E^{(2)\prime\prime}$ ($C_{3h}$) |
| `05_graphene_nonorthogonal_overlap.py` | Base no ortogonal, Löwdin | $\varepsilon_\pm=(\varepsilon_p\pm t\lvert g\rvert)/(1\pm s\lvert g\rvert)$: asimetría electrón-hueco |
| `06_graphene_sigma_pi_slater_koster.py` | Grafeno con base $\{2s,2p\}$: bandas $\sigma$ y $\pi$ | Desacoplo exacto por $\sigma_h$: bandas $\pi$ idénticas al modelo $p_z$ ($10^{-14}$ eV) |
| `07_cubic_s_band_metals.py` | Banda $s$ en SC (Po), BCC (Na), FCC (Cu) | $\hbar^2/2m^*=\lvert t\rvert z d^2/6$; frustración FCC; singularidades de van Hove |
| `08_tetrahedral_semiconductors_C_Si_Ge.py` | C, Si, Ge con $sp^3s^*$ (Vogl 1983) | Gaps **5.32 / 1.17 / 0.77 eV** (exp. 5.48 / 1.17 / 0.74); triplete $T_2$ en la valencia |
| `09_perovskites_t2g_eg_crystal_field.py` | SrTiO₃ (d⁰) vs SrVO₃ (d¹): campo cristalino | Caracteres en $O_h$ → $\Gamma_d=E_g\oplus T_{2g}$; bandas $t_{2g}$ cuasi-2D; aislante vs metal |
| `10_dos_fermi_dirac_sommerfeld.py` | DOS, Fermi–Dirac, Sommerfeld | DOS con integral elíptica (<0.3 %); $c_V\propto T$ (metal) y $9\zeta(3)Ak_B^3T^2$ (grafeno) |
| `11_group_theory_projection_operators.py` | Representación de Bloch y operadores de proyección | Predicción de irreps = resultado numérico en 15 casos; $H(\Gamma)$ diagonal por bloques |

<!-- ESPACIO PARA GIF/IMAGEN: inserta aquí una previsualización, p. ej.
     ![Graphene Dirac cones](figures/03_graphene_dirac_cones.png)  o
     ![C, Si, Ge band structures](figures/08_tetrahedral_semiconductors_C_Si_Ge.png)  o
     ![Perovskite t2g/eg bands](figures/09_perovskites_t2g_eg_crystal_field.png)
     Un GIF del gap del h-BN abriéndose al aumentar Δ = ε_B − ε_N también funciona muy bien. -->

## Quick Start

Requisitos: Python ≥ 3.10, `numpy ≥ 2.0`, `scipy`, `matplotlib` (opcional: `pytest`). Para recompilar los apuntes: XeLaTeX.

```bash
git clone https://github.com/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory.git
cd tight-binding-slater-koster-group-theory
pip install -r requirements.txt

python scripts/03_graphene_dirac_cones.py    # una simulación concreta
python run_all.py                            # todas las figuras y comprobaciones (~15 s)
python -m unittest -v                        # 24 tests (o: pytest -q)
```

Uso mínimo del paquete:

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

Estructura del repositorio:

```
tbsk/                lattice · kspace · slater_koster · hamiltonian · models · point_groups · symmetry · statistics · plotting
scripts/             00–11: una simulación por material o concepto físico
tests/               verificación automática de cada resultado analítico (24 tests)
notebooks/           tutorial interactivo (Google Colab)
figures/             figuras generadas + irreps_summary.md
documents_spanish/   apuntes (PDF + fuente LaTeX)
documents_english/   lecture notes (PDF + LaTeX source)
```

## Documentación Teórica

Apuntes de ≈46 páginas escritos para quien solo ha cursado un curso introductorio de mecánica cuántica: cada idea se
presenta primero con una imagen intuitiva, después con las ecuaciones mínimas y finalmente con el script que la
comprueba, con recuadros de *idea clave*, *teoría de grupos*, *en el código* y *para pensar*. Incluyen la teoría de
grupos desde cero (operaciones, clases, caracteres, fórmula de reducción, grupo pequeño de $\mathbf k$, ejemplos resueltos
a mano), un **catálogo de materiales** con bandas e interpretación (cadenas, red cuadrada, grafeno, h-BN, metales
cúbicos, C/Si/Ge, perovskitas), mecánica estadística de los electrones, un **mapa de bases de datos para comparar
materiales** (Materials Project, JARVIS, C2DB, Topological Materials Database, Bilbao Crystallographic Server…), un
protocolo de comparación, 18 ejercicios y más de 80 referencias. Las demostraciones formales están en apéndices.

- 🇪🇸 [Apuntes (PDF)](documents_spanish/guia_teorica_tight_binding_slater_koster_teoria_de_grupos.pdf) · [fuente LaTeX](documents_spanish/guia_teorica_tight_binding_slater_koster_teoria_de_grupos.tex)
- 🇬🇧 [Lecture notes (PDF)](documents_english/theory_guide_tight_binding_slater_koster_group_theory.pdf) · [LaTeX source](documents_english/theory_guide_tight_binding_slater_koster_group_theory.tex)

## Cómo citar

```bibtex
@software{garcia_izquierdo_2026_tight_binding,
  author    = {García Izquierdo, Jesús},
  title     = {Tight-Binding Band Structures with Slater--Koster and Group Theory in Python:
               Graphene, h-BN, Silicon, Germanium, Cubic Metals and Perovskites},
  year      = {2026},
  version   = {2.0.0},
  publisher = {GitHub},
  url       = {https://github.com/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory}
}
```
