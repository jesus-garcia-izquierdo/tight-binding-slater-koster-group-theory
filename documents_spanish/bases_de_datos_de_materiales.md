# Jesús García Izquierdo - https://github.com/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory

## Comparar un modelo con un material real

Un modelo tight-binding contiene parámetros que él mismo no determina. Para saber si describe un material hay que contrastarlo con estructuras, bandas y medidas independientes. Este documento reúne dónde encontrarlas y en qué orden utilizarlas. La teoría está en [`apuntes_estructura_electronica.pdf`](apuntes_estructura_electronica.pdf).

## Bases de datos

| Recurso | Contenido | Uso con este repositorio |
|---|---|---|
| [Materials Project](https://materialsproject.org) | Estructuras, bandas y densidades de estados calculadas con DFT | Si `mp-149`, Ge `mp-32`, C `mp-66`, SrTiO₃ `mp-5229` |
| [JARVIS-DFT](https://jarvis.nist.gov) | Gaps con un funcional más preciso que GGA | C, Si, Ge y SrTiO₃ |
| [C2DB](https://c2db.fysik.dtu.dk) | Materiales bidimensionales: bandas, masas efectivas, gaps | Grafeno y h-BN |
| [Materials Cloud MC2D](https://www.materialscloud.org/discover/mc2d) | Monocapas que pueden exfoliarse, bandas y fonones | Grafeno y h-BN |
| [Topological Materials Database](https://www.topologicalquantumchemistry.org) | Representaciones irreducibles de las bandas en los puntos de alta simetría | Comparar con `figures/irreps_summary.md` |
| [Bilbao Crystallographic Server](https://www.cryst.ehu.es) | Grupos espaciales, posiciones de Wyckoff, tablas de caracteres | Comprobar el grupo de **k** |
| [COD](https://www.crystallography.net/cod) | Estructuras experimentales en abierto | Vectores de red y motivo |
| [NOMAD](https://nomad-lab.eu) | Entradas y salidas completas de cálculos | Reproducir una banda de referencia |

## Procedimiento

1. **Estructura.** Descargar el archivo CIF y obtener la celda primitiva y el grupo espacial, por ejemplo con `spglib`.
2. **Cristal del modelo.** Traducir la celda a un objeto `Crystal` y comprobar el número de vecinos y sus distancias con `Crystal.neighbour_shells`.
3. **Camino en la zona de Brillouin.** Usar los mismos puntos y en el mismo orden que la base de datos.
4. **Predicción de simetría.** Calcular las irreps en cada punto antes de diagonalizar, como en el script 11. Fijan el número de niveles y sus degeneraciones.
5. **Parámetros.** Partir de valores publicados y, si hace falta, ajustarlos por mínimos cuadrados a las bandas de referencia.
6. **Origen de energías.** Situar el cero en el mismo lugar en ambos cálculos, en el nivel de Fermi o en el máximo de la valencia. Es la causa más frecuente de desacuerdo aparente.
7. **Magnitudes.** Comparar gaps, anchuras de banda, masas efectivas y densidad de estados en el nivel de Fermi.
8. **Diagnóstico.** Si falta una degeneración prevista, hay un error en la geometría o en un signo. Si aparece una no prevista, es accidental o existe una simetría que no se había considerado.

## Precauciones

- El gap de los cálculos DFT con funcionales LDA o GGA suele ser menor que el experimental. Una base de datos no equivale a una medida.
- El gap óptico y el electrónico son distintos. El primero incluye la atracción entre el electrón excitado y el hueco que deja.
- Un parámetro ajustado a una magnitud no puede usarse después como predicción de esa misma magnitud.

## Parámetros publicados

- P. Vogl, H. P. Hjalmarson y J. D. Dow, J. Phys. Chem. Solids 44, 365 (1983). Semiconductores, base sp³s*.
- J.-M. Jancu y otros, Phys. Rev. B 57, 6493 (1998). Semiconductores, base sp³d⁵s*.
- D. A. Papaconstantopoulos, *Handbook of the Band Structure of Elemental Solids* (Springer, 2015). Casi todos los elementos.
- W. A. Harrison, *Electronic Structure and the Properties of Solids* (1980). Reglas generales de variación con la distancia.

## Programas relacionados

| Programa | Uso |
|---|---|
| spglib, SeeK-path | Simetría del cristal y caminos estándar en la zona de Brillouin |
| pymatgen, ASE | Manejo de estructuras y descarga de datos |
| PythTB, Kwant | Otros programas de tight-binding en Python, el segundo para transporte |
| Wannier90 | Saltos obtenidos a partir de un cálculo DFT |
| Quantum ESPRESSO, SIESTA | Cálculos DFT de referencia |
