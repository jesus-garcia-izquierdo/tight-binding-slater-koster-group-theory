"""
Test-suite: every analytic result quoted in the lecture notes is checked
against the numerical machinery. Run with

    python -m pytest -q          (if pytest is installed)
    python -m unittest -v        (standard library only)
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tbsk.hamiltonian import TightBindingModel  # noqa: E402
from tbsk.kspace import POINTS_FCC, POINTS_HONEYCOMB, k_path, uniform_mesh  # noqa: E402
from tbsk.lattice import diamond, honeycomb, square_lattice  # noqa: E402
from tbsk.models import (chain_model, dimerized_chain, graphene_pz, graphene_sp, hbn_pz,  # noqa: E402
                         silicon_sp3s_star, square_sp_analytic, square_sp_model, symmetry_graphene,
                         symmetry_hbn, symmetry_silicon_gamma, symmetry_square)
from tbsk.point_groups import (group_Cnv, group_Td, table_C3h, table_C4v, table_C6v, table_D2h,  # noqa: E402
                               table_D3h, table_D4h, table_D6h, table_Td)
from tbsk.slater_koster import (SKParameters, orbital_representation, sk_block,  # noqa: E402
                                sk_table_some_d, sk_table_sp)
from tbsk.statistics import (K_B, chemical_potential, dos_gaussian, heat_capacity,  # noqa: E402
                             sommerfeld_cv)
from tbsk.symmetry import classify_multiplets, commutation_error  # noqa: E402

RNG = np.random.default_rng(7)


class TestLattice(unittest.TestCase):
    def test_reciprocal_duality(self):
        for cr in [square_lattice(2.0), honeycomb(1.42), diamond(5.431)]:
            A, B = cr.lattice_vectors, cr.reciprocal_vectors()
            np.testing.assert_allclose(A @ B.T, 2 * np.pi * np.eye(cr.dim), atol=1e-12)

    def test_honeycomb_K_is_bz_corner(self):
        cr = honeycomb(1.42)
        K = cr.frac_to_cart_k(POINTS_HONEYCOMB["K"])
        self.assertAlmostEqual(np.linalg.norm(K), 4 * np.pi / (3 * np.sqrt(3) * 1.42), places=12)

    def test_fcc_points(self):
        cr = diamond(1.0)
        two_pi = 2 * np.pi
        np.testing.assert_allclose(cr.frac_to_cart_k(POINTS_FCC["X"]), [0, 0, two_pi], atol=1e-12)
        np.testing.assert_allclose(cr.frac_to_cart_k(POINTS_FCC["L"]), [np.pi] * 3, atol=1e-12)
        np.testing.assert_allclose(cr.frac_to_cart_k(POINTS_FCC["W"]), [np.pi, 0, two_pi], atol=1e-12)


class TestSlaterKoster(unittest.TestCase):
    P = SKParameters({("s", "s", "sigma"): -1.1, ("s", "p", "sigma"): 1.3, ("p", "p", "sigma"): 2.1,
                      ("p", "p", "pi"): -0.7, ("s", "d", "sigma"): -0.9, ("p", "d", "sigma"): -1.5,
                      ("p", "d", "pi"): 0.8, ("d", "d", "sigma"): -1.2, ("d", "d", "pi"): 0.6,
                      ("d", "d", "delta"): -0.2})
    ORBS = ["s", "px", "py", "pz", "dxy", "dyz", "dzx", "dx2-y2", "d3z2-r2"]

    def test_rotation_reproduces_tables(self):
        for _ in range(20):
            d = RNG.normal(size=3)
            l, m, n = d / np.linalg.norm(d)
            E = sk_block(self.ORBS, self.ORBS, d, self.P)
            i = {o: j for j, o in enumerate(self.ORBS)}
            t = sk_table_sp(l, m, n, -1.1, 1.3, 2.1, -0.7)
            self.assertAlmostEqual(E[i["s"], i["s"]], t["s,s"])
            self.assertAlmostEqual(E[i["s"], i["px"]], t["s,x"])
            self.assertAlmostEqual(E[i["px"], i["s"]], -t["s,x"])  # V_xs = -l V_sps
            self.assertAlmostEqual(E[i["px"], i["px"]], t["x,x"])
            self.assertAlmostEqual(E[i["px"], i["py"]], t["x,y"])
            self.assertAlmostEqual(E[i["px"], i["pz"]], t["x,z"])
            td = sk_table_some_d(l, m, n, -0.9, -1.5, 0.8, -1.2, 0.6, -0.2)
            self.assertAlmostEqual(E[i["s"], i["dxy"]], td["s,xy"])
            self.assertAlmostEqual(E[i["s"], i["d3z2-r2"]], td["s,3z2-r2"])
            self.assertAlmostEqual(E[i["px"], i["dxy"]], td["x,xy"])
            self.assertAlmostEqual(E[i["px"], i["dyz"]], td["x,yz"])
            self.assertAlmostEqual(E[i["pz"], i["d3z2-r2"]], td["z,3z2-r2"])
            self.assertAlmostEqual(E[i["dxy"], i["dxy"]], td["xy,xy"])
            self.assertAlmostEqual(E[i["d3z2-r2"], i["d3z2-r2"]], td["3z2-r2,3z2-r2"])

    def test_reversed_bond_is_transpose(self):
        d = RNG.normal(size=3)
        np.testing.assert_allclose(sk_block(self.ORBS, self.ORBS, d, self.P),
                                   sk_block(self.ORBS, self.ORBS, -d, self.P).T, atol=1e-12)

    def test_orbital_representation_is_orthogonal_and_p_equals_R(self):
        for R in group_Td():
            D = orbital_representation(self.ORBS, R)
            np.testing.assert_allclose(D @ D.T, np.eye(len(self.ORBS)), atol=1e-10)
            np.testing.assert_allclose(D[1:4, 1:4], R, atol=1e-10)


class TestBands(unittest.TestCase):
    def test_hermiticity(self):
        for m in [square_sp_model(), graphene_pz(), graphene_sp(), hbn_pz(), silicon_sp3s_star()]:
            k = RNG.normal(size=3)
            self.assertTrue(m.is_hermitian(k))
            for n, H in m.H_R.items():
                mn = tuple(-x for x in n)
                np.testing.assert_allclose(m.H_R[mn], H.conj().T, atol=1e-12)

    def test_chain_and_folding(self):
        k = np.linspace(-np.pi / 2, np.pi / 2, 31)
        kc = np.column_stack([k, 0 * k, 0 * k])
        E1 = np.sort(np.column_stack([2 * -1 * np.cos(k), 2 * -1 * np.cos(k + np.pi)]), axis=1)
        np.testing.assert_allclose(chain_model(n_atoms=2).bands(kc), E1, atol=1e-12)
        e = dimerized_chain(-1.2, -0.8).bands([np.array([np.pi / 2, 0, 0])])[0]
        self.assertAlmostEqual(e[1] - e[0], 2 * 0.4, places=12)

    def test_square_table_4_1(self):
        m = square_sp_model()
        for _ in range(10):
            kx, ky = RNG.uniform(-1, 1, 2)
            H = m.h_k(np.array([kx * np.pi, ky * np.pi, 0]))
            ana = square_sp_analytic(kx, ky)
            self.assertAlmostEqual(H[0, 0].real, ana["A"])
            self.assertAlmostEqual(H[0, 1], ana["B"])
            self.assertAlmostEqual(H[1, 1].real, ana["C"])
            self.assertAlmostEqual(H[2, 2].real, ana["D"])
            self.assertAlmostEqual(H[3, 3].real, ana["E"])
            self.assertAlmostEqual(abs(H[3, :3]).max(), 0.0)  # pz decoupled (M_h)

    def test_graphene_dirac_and_gauges(self):
        g = graphene_pz(t=-2.7)
        K = g.crystal.frac_to_cart_k(POINTS_HONEYCOMB["K"])
        np.testing.assert_allclose(g.bands([K])[0], [0, 0], atol=1e-12)
        k = RNG.normal(size=3) * [1, 1, 0]
        Hl, Ha = g.h_k(k, "lattice"), g.h_k(k, "atom")
        P = np.diag(np.exp(1j * g.orbital_positions @ k))
        np.testing.assert_allclose(Ha, P.conj().T @ Hl @ P, atol=1e-12)        # Eq. 2.8
        np.testing.assert_allclose(np.linalg.eigvalsh(Hl), np.linalg.eigvalsh(Ha), atol=1e-12)
        # H_AB = f^*(k) with f as in the notes; f_a = f_l e^{i k_y a}  <=>  H^a_AB = H^l_AB e^{-i k_y a}
        self.assertAlmostEqual(Ha[0, 1], Hl[0, 1] * np.exp(-1j * k[1] * 1.42))
        # lattice-gauge H is periodic in k, atom-gauge H is not (Eq. 2.10-2.11)
        G = g.crystal.reciprocal_vectors()[0]
        np.testing.assert_allclose(g.h_k(k + G), Hl, atol=1e-12)
        self.assertGreater(np.max(np.abs(g.h_k(k + G, "atom") - Ha)), 1e-3)

    def test_nonorthogonal_formula(self):
        t, s = -3.033, 0.129
        g0, g1 = graphene_pz(t=t), graphene_pz(t=t, s=s)
        for _ in range(5):
            k = RNG.normal(size=3) * [1, 1, 0]
            gabs = abs(g0.h_k(k)[0, 1]) / abs(t)
            ana = np.sort([t * gabs / (1 + s * gabs), -t * gabs / (1 - s * gabs)])
            np.testing.assert_allclose(g1.solve(k)[0], ana, atol=1e-12)
            np.testing.assert_allclose(g1.bands([k])[0], ana, atol=1e-12)  # batched path

    def test_graphene_sp_pi_bands_equal_pz_model(self):
        gs, gp = graphene_sp(), graphene_pz(t=-3.033, s=0.129)
        kc, _, _ = k_path(gs.crystal, POINTS_HONEYCOMB, ["Γ", "K", "M", "Γ"], 20)
        Es, Ep = gs.bands(kc), gp.bands(kc)
        for es, ep in zip(Es, Ep):
            for e in ep:
                self.assertLess(np.min(np.abs(es - e)), 1e-9)

    def test_hbn_gap(self):
        for D in [0.5, 2.0, 4.6]:
            m = hbn_pz(eps_B=D / 2, eps_N=-D / 2)
            K = m.crystal.frac_to_cart_k(POINTS_HONEYCOMB["K"])
            e = m.bands([K])[0]
            self.assertAlmostEqual(e[1] - e[0], D, places=10)

    def test_silicon(self):
        si = silicon_sp3s_star()
        self.assertEqual(si.coordination("A", 2.5), {2.3517: 4})
        kc, _, _ = k_path(si.crystal, POINTS_FCC, ["Γ", "X"], 200)
        E = si.bands(kc)
        self.assertAlmostEqual(E[:, 3].max(), 0.0, places=8)           # VBM at Gamma = E_p - V_xx = 0
        self.assertAlmostEqual(E[:, 4].min(), 1.171, delta=0.005)      # indirect gap (Vogl 1983)
        X = si.crystal.frac_to_cart_k(POINTS_FCC["X"])
        eX = si.bands([X])[0]
        np.testing.assert_allclose(eX[0::2], eX[1::2], atol=1e-9)      # band sticking at X


class TestGroupTheory(unittest.TestCase):
    def test_tables(self):
        for tab, h in [(table_C4v(), 8), (table_C6v(), 12), (table_D2h(), 8), (table_D3h(), 12),
                       (table_D4h(), 16), (table_D6h(), 24), (table_C3h(), 6), (table_Td(), 24)]:
            self.assertEqual(tab.order, h)
            self.assertLess(tab.check_orthogonality(), 1e-12)
            self.assertEqual(len(tab.irreps), len(tab.classes))          # irreps = classes
            self.assertAlmostEqual(sum(abs(c[0]) ** 2 for c in tab.irreps.values()), h)  # Burnside

    def test_classifier_populates_classes(self):
        for mats, tab in [(group_Cnv(4, 0, True), table_D4h()), (group_Cnv(6, 30, True), table_D6h(30)),
                          (group_Cnv(3, 30, True), table_D3h()), (group_Td(), table_Td())]:
            labels = [tab.classify(R) for R in mats]
            for c, n in zip(tab.classes, tab.class_sizes):
                self.assertEqual(labels.count(c), n)

    def test_commutation_and_labels(self):
        g = graphene_pz()
        K = g.crystal.frac_to_cart_k(POINTS_HONEYCOMB["K"])
        ops, tab = symmetry_graphene(g, K, "K")
        self.assertEqual(len(ops), 12)
        self.assertLess(max(commutation_error(g, o, K) for o in ops), 1e-12)
        mult = classify_multiplets(g, K, ops, tab)
        self.assertEqual([m.label() for m in mult], ["E''"])

        b = hbn_pz()
        Kb = b.crystal.frac_to_cart_k(POINTS_HONEYCOMB["K"])
        ops, tab = symmetry_hbn(b, Kb, "K")
        self.assertEqual(len(ops), 6)
        self.assertEqual(sorted(m.label() for m in classify_multiplets(b, Kb, ops, tab)),
                         ["E(1)''", "E(2)''"])

        g0 = np.zeros(3)
        ops, tab = symmetry_graphene(g, g0, "Γ")
        self.assertEqual([m.label() for m in classify_multiplets(g, g0, ops, tab)], ["A2u", "B2g"])

        sq = square_sp_model()
        ops, tab = symmetry_square(sq, g0, "Γ")
        self.assertEqual(sorted(m.label() for m in classify_multiplets(sq, g0, ops, tab)),
                         ["A1g", "A2u", "Eu"])

        si = silicon_sp3s_star()
        ops, tab = symmetry_silicon_gamma(si)
        labs = [(round(m.energy, 3), m.label()) for m in classify_multiplets(si, g0, ops, tab, 1e-5)]
        self.assertIn((0.0, "T2"), labs)


class TestStatistics(unittest.TestCase):
    def test_dos_normalisation_and_sommerfeld(self):
        m = TightBindingModel(square_lattice(1.0, ("s",)))
        m.add_hopping([1, 0], 0, "s", 0, "s", -1.0)
        m.add_hopping([0, 1], 0, "s", 0, "s", -1.0)
        E = m.bands(uniform_mesh(m.crystal, 300, shift=True))
        eg = np.linspace(-4.5, 4.5, 1801)
        dos = dos_gaussian(E, eg, 0.03)
        self.assertAlmostEqual(np.trapezoid(dos, eg), 2.0, places=3)
        eF = chemical_potential(E, 0.6, 0.0)
        rho = dos[np.argmin(abs(eg - eF))]
        T = 300.0
        self.assertAlmostEqual(heat_capacity(E, 0.6, T) / sommerfeld_cv(rho, T), 1.0, delta=0.02)

    def test_graphene_T2_heat_capacity(self):
        from scipy.special import zeta
        g = graphene_pz(t=-2.7)
        E = g.bands(uniform_mesh(g.crystal, 600))
        A = 4 * np.sqrt(3) / (3 * np.pi * 2.7 ** 2)
        T = 800.0
        ratio = heat_capacity(E, 2.0, T) / (9 * zeta(3) * A * K_B ** 3 * T ** 2)
        self.assertAlmostEqual(ratio, 1.0, delta=0.02)


class TestMaterials(unittest.TestCase):
    """New material examples: cubic metals, group-IV semiconductors, perovskites."""

    def test_cubic_s_band_effective_mass_and_width(self):
        from tbsk.lattice import NEAREST_NEIGHBOUR
        from tbsk.models import cubic_s_band
        for kind, width in [("sc", 12.0), ("bcc", 16.0), ("fcc", 16.0)]:
            m = cubic_s_band(kind, -1.0, 1.0)
            E = m.bands(uniform_mesh(m.crystal, 24))
            self.assertAlmostEqual(E.max() - E.min(), width, delta=0.05)
            d, z = NEAREST_NEIGHBOUR[kind]
            dk = 1e-3
            curv = (m.bands([[dk, 0, 0]])[0, 0] - m.bands([[0, 0, 0]])[0, 0]) / dk ** 2
            self.assertAlmostEqual(curv, z * d ** 2 / 6, places=4)  # hbar^2/2m* = |t| z d^2 / 6

    def test_group_IV_gaps(self):
        from tbsk.models import tetrahedral_semiconductor
        expected = {"C": (5.32, "X"), "Si": (1.17, "X"), "Ge": (0.765, "L")}
        for el, (gap, where) in expected.items():
            m = tetrahedral_semiconductor(el)
            kc, _, _ = k_path(m.crystal, POINTS_FCC, ["L", "Γ", "X"], 60)
            E = m.bands(kc)
            g = E[:, 4].min() - E[:, 3].max()
            self.assertAlmostEqual(g, gap, delta=0.02, msg=el)
            icb = int(np.argmin(E[:, 4]))
            if where == "L":
                self.assertEqual(icb, 0)  # first point of the path is L
            else:
                self.assertGreater(icb, len(kc) // 2)  # minimum on the Gamma-X segment

    def test_crystal_field_d_to_eg_t2g(self):
        from tbsk.point_groups import group_Oh, table_Oh
        tab = table_Oh()
        self.assertLess(tab.check_orthogonality(), 1e-12)
        d = ("dxy", "dyz", "dzx", "dx2-y2", "d3z2-r2")
        chi = {}
        for R in group_Oh():
            chi.setdefault(tab.classify(R), []).append(np.trace(orbital_representation(d, R)))
        n = {lab: round(sum(np.conj(c[i]) * np.mean(chi[cl]) * tab.class_sizes[i]
                            for i, cl in enumerate(tab.classes)).real / 48) for lab, c in tab.irreps.items()}
        self.assertEqual({k: v for k, v in n.items() if v}, {"Eg": 1, "T2g": 1})

    def test_perovskite_irreps(self):
        from tbsk.kspace import POINTS_CUBIC_CART, cart_units_to_frac
        from tbsk.models import PEROVSKITE_DEFAULT, perovskite_d_model, symmetry_cubic
        m = perovskite_d_model()
        a = PEROVSKITE_DEFAULT["a"]
        want = {"Γ": ["T2g", "Eg"], "R": ["T2g", "Eg"], "X": ["B2g", "Eg", "B1g", "A1g"]}
        for P, labs in want.items():
            k = m.crystal.frac_to_cart_k(cart_units_to_frac(m.crystal, POINTS_CUBIC_CART["sc"][P], a))
            ops, tab = symmetry_cubic(m, k, P)
            self.assertEqual([mu.label() for mu in classify_multiplets(m, k, ops, tab)], labs)
            for g in ops:
                self.assertLess(commutation_error(m, g, k), 1e-10)

    def test_weighted_dos_is_projected(self):
        E = np.random.default_rng(1).normal(size=(4000, 2))
        W = np.random.default_rng(2).uniform(size=E.shape)
        eg = np.linspace(-5, 5, 501)
        tot = dos_gaussian(E, eg, 0.1)
        self.assertLess(np.max(np.abs(dos_gaussian(E, eg, 0.1, weights=W)
                                      + dos_gaussian(E, eg, 0.1, weights=1 - W) - tot)), 1e-12)
        self.assertAlmostEqual(np.trapezoid(tot, eg), 4.0, places=3)


class TestLectureNotes(unittest.TestCase):
    """Results quoted in documents_spanish/ and documents_english/."""

    @staticmethod
    def fock_hamiltonian(h):
        """Many-electron matrix of sum_ij h_ij c_i^+ c_j in the full Fock space (Jordan-Wigner signs)."""
        n = len(h)
        dim = 2 ** n                                   # one bit per one-electron state
        H, number = np.zeros((dim, dim)), np.array([bin(s).count("1") for s in range(dim)])
        for s in range(dim):
            for j in range(n):
                if not s >> j & 1:
                    continue                           # nothing to annihilate
                s1, sign = s ^ (1 << j), (-1) ** bin(s & ((1 << j) - 1)).count("1")
                for i in range(n):
                    if s1 >> i & 1:
                        continue                       # exclusion principle
                    H[s1 | (1 << i), s] += h[i, j] * sign * (-1) ** bin(s1 & ((1 << i) - 1)).count("1")
        return H, number

    def test_non_interacting_electrons_are_a_sum_of_levels(self):
        # Part 1: triangle with t = 1. The exact many-electron spectrum must equal the filled levels.
        h1 = -(np.ones((3, 3)) - np.eye(3))
        H, number = self.fock_hamiltonian(np.kron(np.eye(2), h1))        # two spins
        for N, E0 in [(1, -2.0), (2, -4.0), (3, -3.0)]:
            idx = np.flatnonzero(number == N)
            E = np.linalg.eigvalsh(H[np.ix_(idx, idx)])
            self.assertAlmostEqual(E[0], E0, places=10)
            if N == 2:                                                   # first excited level: -t, 8 states
                self.assertEqual(int(np.isclose(E, -1.0).sum()), 8)

    def test_h2_plus_lcao(self):
        # Part 4: minimum of the bonding curve, and no minimum in the diagonal term alone.
        R = np.linspace(0.9, 8, 5000)
        S = np.exp(-R) * (1 + R + R ** 2 / 3)
        J, K = 27.2114 * np.exp(-2 * R) * (1 + 1 / R), 27.2114 * (S / R - np.exp(-R) * (1 + R))
        E = (J + K) / (1 + S)
        self.assertAlmostEqual(R[E.argmin()] * 0.529177, 1.32, delta=0.01)
        self.assertAlmostEqual(-E.min(), 1.76, delta=0.01)
        self.assertTrue(np.all(np.diff(J) < 0))

    def test_reduction_of_s_and_p_orbitals_in_C4v(self):
        # Part 5: characters (4, 2, 0, 2, 2) reduce to 2 A1 + E.
        size, chi = np.array([1, 2, 1, 2, 2]), np.array([4, 2, 0, 2, 2])
        irreps = {"A1": [1, 1, 1, 1, 1], "A2": [1, 1, 1, -1, -1], "B1": [1, -1, 1, 1, -1],
                  "B2": [1, -1, 1, -1, 1], "E": [2, 0, -2, 0, 0]}
        n = {k: int(size @ (np.array(v) * chi)) / 8 for k, v in irreps.items()}
        self.assertEqual(n, {"A1": 2, "A2": 0, "B1": 0, "B2": 0, "E": 1})

    def test_peierls_balance(self):
        # Part 6: the electrons always gain by dimerising; K = 0.303 1/eV puts the minimum at 0.7 eV.
        q = (np.arange(20000) + 0.5) / 20000 * np.pi
        d = np.linspace(0, 1.2, 241)
        Eel = np.array([-np.abs((-2.5 - x / 2) + (-2.5 + x / 2) * np.exp(1j * q)).mean() for x in d])
        self.assertTrue(np.all(np.diff(Eel) < 0))
        self.assertAlmostEqual(d[np.argmin(Eel + 0.303 * d ** 2 / 2)], 0.7, delta=0.011)


if __name__ == "__main__":
    unittest.main()
