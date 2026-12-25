import numpy as np

# Data types
#   k    : float array (Nk,)     one entry per cell
#   H    : complex array (Nk,M,M) one M x M matrix per k
#   E    : float array (Nk,M)    row = k, column = band
t1, t2 = -2.85, -2.15        # hoppings (eV)
Nk, electrons = 400, 2       # cells, electrons per cell

# 1. Allowed k values (Born-von Karman), cell length L = 1
k = 2 * np.pi * np.arange(Nk) / Nk

# 2. H_ij(k): one term per neighbour, with its phase
f = t1 + t2 * np.exp(-1j * k)          # A -> B
H = np.zeros((Nk, 2, 2), complex)
H[:, 0, 1], H[:, 1, 0] = f, f.conj()   # Hermitian

# 3. Diagonalise every matrix (sorted real energies)
E = np.linalg.eigvalsh(H)

# 4. Fill from the bottom, two electrons per level
levels = np.sort(E.ravel())
n_occ = electrons * Nk // 2
homo, lumo = levels[n_occ - 1], levels[n_occ]
print(f"gap = {lumo - homo:.3f} eV")   # gap = 1.400 eV
