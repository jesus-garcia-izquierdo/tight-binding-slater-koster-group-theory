# Jesús García Izquierdo - https://github.com/jesus-garcia-izquierdo/tight-binding-slater-koster-group-theory

## Comparing a model with a real material

A tight-binding model contains parameters that it does not determine by itself. To know whether it describes a material, it must be contrasted with independent structures, bands and measurements. This document lists where to find them and in which order to use them. The theory is in [`electronic_structure_lecture_notes.pdf`](electronic_structure_lecture_notes.pdf).

## Databases

| Resource | Content | Use with this repository |
|---|---|---|
| [Materials Project](https://materialsproject.org) | Structures, bands and densities of states computed with DFT | Si `mp-149`, Ge `mp-32`, C `mp-66`, SrTiO₃ `mp-5229` |
| [JARVIS-DFT](https://jarvis.nist.gov) | Gaps with a functional more accurate than GGA | C, Si, Ge and SrTiO₃ |
| [C2DB](https://c2db.fysik.dtu.dk) | Two-dimensional materials: bands, effective masses, gaps | Graphene and h-BN |
| [Materials Cloud MC2D](https://www.materialscloud.org/discover/mc2d) | Exfoliable monolayers, bands and phonons | Graphene and h-BN |
| [Topological Materials Database](https://www.topologicalquantumchemistry.org) | Irreducible representations of the bands at high-symmetry points | Compare with `figures/irreps_summary.md` |
| [Bilbao Crystallographic Server](https://www.cryst.ehu.es) | Space groups, Wyckoff positions, character tables | Check the group of **k** |
| [COD](https://www.crystallography.net/cod) | Open experimental structures | Lattice vectors and basis |
| [NOMAD](https://nomad-lab.eu) | Complete inputs and outputs of calculations | Reproduce a reference band structure |

## Procedure

1. **Structure.** Download the CIF file and obtain the primitive cell and the space group, for example with `spglib`.
2. **Crystal of the model.** Translate the cell into a `Crystal` object and check the number of neighbors and their distances with `Crystal.neighbour_shells`.
3. **Path in the Brillouin zone.** Use the same points in the same order as the database.
4. **Symmetry prediction.** Compute the irreps at each point before diagonalizing, as in script 11. They fix the number of levels and their degeneracies.
5. **Parameters.** Start from published values and, if necessary, fit them by least squares to the reference bands.
6. **Origin of energies.** Place the zero at the same position in both calculations, at the Fermi level or at the valence maximum. This is the most frequent cause of apparent disagreement.
7. **Quantities.** Compare gaps, bandwidths, effective masses and density of states at the Fermi level.
8. **Diagnosis.** If a predicted degeneracy is missing, there is an error in the geometry or in a sign. If an unpredicted one appears, it is accidental or there is a symmetry that had not been considered.

## Precautions

- The gap of DFT calculations with LDA or GGA functionals is usually smaller than the experimental one. A database is not equivalent to a measurement.
- The optical gap and the electronic gap are different. The former includes the attraction between the excited electron and the hole it leaves.
- A parameter fitted to a quantity cannot be used afterwards as a prediction of that same quantity.

## Published parameters

- P. Vogl, H. P. Hjalmarson and J. D. Dow, J. Phys. Chem. Solids 44, 365 (1983). Semiconductors, sp³s* basis.
- J.-M. Jancu and others, Phys. Rev. B 57, 6493 (1998). Semiconductors, sp³d⁵s* basis.
- D. A. Papaconstantopoulos, *Handbook of the Band Structure of Elemental Solids* (Springer, 2015). Almost all the elements.
- W. A. Harrison, *Electronic Structure and the Properties of Solids* (1980). General rules for the variation with distance.

## Related software

| Program | Use |
|---|---|
| spglib, SeeK-path | Crystal symmetry and standard paths in the Brillouin zone |
| pymatgen, ASE | Handling structures and downloading data |
| PythTB, Kwant | Other tight-binding programs in Python, the second one for transport |
| Wannier90 | Hoppings obtained from a DFT calculation |
| Quantum ESPRESSO, SIESTA | Reference DFT calculations |
