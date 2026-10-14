"""
tbsk -- Tight-Binding, Slater-Koster and group theory for simple crystals.

Author: Jesús García Izquierdo (https://github.com/jesus-garcia-izquierdo)

Package layout (one physical idea per module)
--------------------------------------------
lattice        Bravais lattice, motif, reciprocal lattice, ready-made crystals
slater_koster  two-centre integrals by rotation of the bond-frame matrix
hamiltonian    H(R), S(R) -> H(k), S(k) in lattice / atom gauge; eigenproblem
kspace         high-symmetry paths and uniform BZ meshes
statistics     DOS, Fermi-Dirac statistics, Sommerfeld expansion, c_V(T)
point_groups   symmetry matrices and character tables
symmetry       space-group action on Bloch states, little groups, irreps
models         the concrete materials (chain, square lattice, graphene, hBN, Si)
plotting       consistent matplotlib figures
"""

from .lattice import Crystal, Site, chain_1d, square_lattice, honeycomb, diamond
from .slater_koster import SKParameters, sk_block, orbital_representation
from .hamiltonian import TightBindingModel
from .kspace import k_path, uniform_mesh

__all__ = [
    "Crystal", "Site", "chain_1d", "square_lattice", "honeycomb", "diamond",
    "SKParameters", "sk_block", "orbital_representation",
    "TightBindingModel", "k_path", "uniform_mesh",
]
__version__ = "1.0.0"
