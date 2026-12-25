# Estructura electrónica de sólidos en Python: tight-binding, Slater–Koster y teoría de grupos (grafeno, h-BN, silicio, metales y perovskitas)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Topics](https://img.shields.io/badge/topics-tight--binding%20%7C%20slater--koster%20%7C%20group--theory%20%7C%20condensed--matter-2a78d6)](https://github.com/topics/tight-binding)
[![Tests](https://img.shields.io/badge/tests-28%20passing-1baf7a)](tests/test_physics.py)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory/blob/main/notebooks/tight_binding_tutorial.ipynb)

**Autor:** [Jesús García Izquierdo](https://github.com/jesus-garcia-izquierdo) | Físico e Investigador (M.Sc. student in Condensed Matter Physics).

**Idioma:** español | [English version](README.en.md)

---

## El Problema Físico

¿Por qué el cobre conduce, el diamante no y el grafeno queda en el límite entre ambos? Los tres están hechos de lo mismo, núcleos y electrones que se atraen y se repelen por la fuerza eléctrica. En este repositorio partimos de esa descripción común y llegamos, paso a paso, hasta las bandas de energía de materiales concretos. Solo se necesita un curso introductorio de mecánica cuántica.

El punto de partida es el mismo para cualquier sólido, un hamiltoniano con la energía cinética de núcleos y electrones y sus energías de Coulomb,

$$\hat H=\hat T_n+\hat T_e+\hat V_{nn}+\hat V_{ne}+\hat V_{ee}$$

Este problema no se puede resolver directamente, porque la función de onda de $N$ electrones depende de $3N$ coordenadas a la vez. Si guardásemos 10 puntos por coordenada necesitaríamos $10^{3N}$ números. Tenemos que reducirlo, y lo hacemos en dos pasos. Primero aprovechamos que los núcleos son miles de veces más pesados que los electrones y los consideramos fijos, que es la aproximación de Born-Oppenheimer. Después sustituimos la repulsión entre electrones por su promedio, que es la aproximación de campo medio. El hamiltoniano queda entonces como una suma de términos iguales, uno por electrón,

$$\hat H\approx\sum_{i=1}^{N}\hat h(i),\qquad \hat h\,\psi_n=\varepsilon_n\psi_n,\qquad E=\sum_{n\sigma}n_{n\sigma}\,\varepsilon_n$$

de modo que basta resolver la ecuación de un solo electrón y ocupar los niveles de abajo arriba, con dos electrones en cada uno.

Falta utilizar que el sólido es un cristal. Como el potencial se repite de una celda a otra, el estado del electrón solo puede cambiar en una fase, y este resultado es el teorema de Bloch,

$$\psi_{n\mathbf k}(\mathbf r+\mathbf R)=e^{i\mathbf k\cdot\mathbf R}\,\psi_{n\mathbf k}(\mathbf r)$$

Gracias a él resolvemos el problema en una sola celda, una vez para cada $\mathbf k$, y las energías $\varepsilon_n(\mathbf k)$ que obtenemos son las bandas. Para calcularlas escribimos el estado como suma de orbitales atómicos. Cada vecino aporta un salto multiplicado por su fase, y la ecuación diferencial se convierte en una matriz pequeña, que es el método tight-binding,

$$H_{ij}(\mathbf k)=\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}\,t_{ij}(\mathbf R)$$

Los saltos se obtienen de unos pocos números y de la orientación de cada enlace, con las reglas de Slater–Koster. Además, la simetría del cristal nos dice, antes de diagonalizar, qué niveles tienen la misma energía y qué orbitales no se mezclan. De esto se ocupa la teoría de grupos.

Por último llenamos las bandas y vemos dónde queda el nivel de Fermi. Si corta una banda, el sólido es un metal. Si cae en un gap, es un aislante o un semiconductor. Si las bandas solo se tocan en un punto, es un semimetal, y este es el caso del grafeno.

## Modelos y Resultados

La columna «Parte» indica dónde se explica cada resultado en los apuntes.

| Parte | Script | Material o concepto | Resultado |
|---|---|---|---|
| 3 | `10_dos_fermi_dirac_sommerfeld.py` | Densidad de estados, Fermi-Dirac, Sommerfeld | $c_V\propto T$ en un metal y $c_V\propto T^2$ en el grafeno |
| 5 | `11_group_theory_projection_operators.py` | Representación de Bloch y proyectores | Irreps predichas iguales a las numéricas en 15 casos |
| 6 | `01_chains_hydrogen_polyacetylene.py` | Cadena de H y poliacetileno, inestabilidad de Peierls | Niveles $2t\cos\frac{m\pi}{N+1}$; gap $2\lvert t_1-t_2\rvert=1.4$ eV (experimento, unos 1.5 eV) |
| 6 | `02_square_lattice_sp_slater_koster.py` | Red cuadrada con orbitales $s$ y $p$ | Niveles $A_{1g}$, $A_{2u}$ y doblete $E_u$ en $\Gamma$ |
| 6 | `07_cubic_s_band_metals.py` | Banda $s$ en las redes SC, BCC y FCC | $m^*=3\hbar^2/(z\lvert t\rvert d^2)$; banda FCC asimétrica |
| 7 | `03_graphene_dirac_cones.py` | Bandas $\pi$ del grafeno, conos de Dirac | $\hbar v_F=\tfrac32\lvert t\rvert a=5.75$ eV Å; doblete $E''$ en $K$ |
| 7 | `04_hbn_vs_graphene.py` | Nitruro de boro: dos sitios distintos | Gap $=\varepsilon_B-\varepsilon_N$, situado en $K$ |
| 7 | `05_graphene_nonorthogonal_overlap.py` | Base no ortogonal | Las bandas vacías son más anchas que las ocupadas |
| 7 | `06_graphene_sigma_pi_slater_koster.py` | Bandas $\sigma$ y $\pi$ del grafeno | No se mezclan, por la reflexión en el plano |
| 8 | `08_tetrahedral_semiconductors_C_Si_Ge.py` | C, Si y Ge con el modelo $sp^3s^*$ | Gaps 5.32, 1.17 y 0.76 eV (experimento, 5.48, 1.17 y 0.74); parámetros ajustados |
| 8 | `09_perovskites_t2g_eg_crystal_field.py` | SrTiO₃ y SrVO₃, campo cristalino | $\Gamma_d=E_g\oplus T_{2g}$; aislante ($d^0$) y metal ($d^1$) |
| 2, 4 | `00_concept_figures.py` | Redes, zonas de Brillouin, enlaces $\sigma$ y $\pi$ | Figuras de concepto |
| 1-8 | `12_lecture_notes_figures.py` | Todas las gráficas de los apuntes, en los dos idiomas | Una idea por figura |

Las etiquetas de simetría las calcula el código. Los resultados analíticos principales se comprueban con 28 tests. Uno de ellos comprueba la reducción a un solo electrón, comparando la energía exacta de varios electrones, obtenida en el espacio de Fock completo, con la suma de niveles.

<!-- ESPACIO PARA GIF/IMAGEN: inserta aquí una previsualización, por ejemplo
     ![Conos de Dirac del grafeno](figures/03_graphene_dirac_cones.png)
     o un GIF del gap del h-BN abriéndose al aumentar la diferencia entre sitios. -->

## Quick Start

Requisitos: Python 3.10 o posterior, `numpy`, `scipy` y `matplotlib`. `pytest` es opcional. Para recompilar los apuntes, XeLaTeX.

```bash
git clone https://github.com/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory.git
cd tight-binding-slater-koster-group-theory
pip install -r requirements.txt

python scripts/03_graphene_dirac_cones.py    # una simulación concreta
python run_all.py                            # todas las figuras y comprobaciones
python -m unittest -v                        # 28 tests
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
tbsk/                paquete: redes, Slater-Koster, hamiltonianos, simetría, estadística
scripts/             una simulación por material o concepto
tests/               comprobación de los resultados analíticos
notebooks/           tutorial para Google Colab, en español y en inglés
figures/             figuras de los scripts y tabla de irreps
documents_spanish/   apuntes en PDF, fuente LaTeX y guía de bases de datos
documents_english/   los mismos documentos en inglés
```

## Documentación Teórica

Los apuntes tienen 27 páginas y ocho partes. Las cinco primeras desarrollan la teoría en el orden anterior y las tres últimas la aplican a materiales. Cada concepto sigue el mismo recorrido: qué es, de qué se compone, qué se deduce, con qué enlaza y qué dudas plantea. Cada parte empieza con un esquema y termina con ejercicios resueltos.

| Documento | Español | English |
|---|---|---|
| Apuntes | [PDF](documents_spanish/apuntes_estructura_electronica.pdf) | [PDF](documents_english/electronic_structure_lecture_notes.pdf) |
| Fuente LaTeX | [carpeta](documents_spanish/latex) | [folder](documents_english/latex) |
| Comparar con bases de datos de materiales | [guía](documents_spanish/bases_de_datos_de_materiales.md) | [guide](documents_english/materials_databases.md) |
| Cuaderno interactivo | [notebook](notebooks/tight_binding_tutorial.ipynb) | [notebook](notebooks/tight_binding_tutorial_en.ipynb) |

## Cómo citar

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
