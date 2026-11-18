"""Checks independent of any built-in metric presets."""
import unittest
import sympy as sp
from einstein_euler.core import Chart, EinsteinEuler


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.t, self.x, self.y, self.z = self.coords = sp.symbols("t x y z", real=True)
        self.flat = Chart(self.coords, sp.diag(-1, 1, 1, 1))

    def test_local_fluid_residuals_off_shell(self):
        t, x, y, z = self.coords
        rho, p, n = [sp.Function(f)(*self.coords) for f in ("rho", "p", "n")]
        lam, coupling = sp.symbols("Lambda kappa")
        eq = EinsteinEuler(self.flat, [1, 0, 0, 0], rho, p, number_density=n,
                           coupling=coupling, cosmological_constant=lam)
        self.assertEqual(eq.stress_contravariant, sp.diag(rho, p, p, p))
        self.assertEqual(eq.euler_residual, sp.Matrix([rho.diff(t), p.diff(x), p.diff(y), p.diff(z)]))
        self.assertEqual(eq.number_residual, n.diff(t))
        self.assertEqual(eq.einstein_residual, lam*self.flat.metric - coupling*sp.diag(rho, p, p, p))
        self.assertIsNone(EinsteinEuler(self.flat, [1, 0, 0, 0], rho, p).number_residual)

    def test_unit_sphere_product_curvature_and_sign(self):
        t, x, theta, phi = self.coords
        chart = Chart((t, x, theta, phi), sp.diag(-1, 1, 1, sp.sin(theta)**2))
        self.assertEqual((chart.ricci - sp.diag(0, 0, 1, sp.sin(theta)**2)).applyfunc(sp.simplify),
                         sp.zeros(4))
        self.assertEqual(chart.scalar_curvature, 2)
        self.assertEqual(chart.einstein, sp.diag(1, -1, 0, 0))
        self.assertEqual(chart.christoffel[3, 2, 3], chart.christoffel[3, 3, 2])
        self.assertEqual(sp.simplify(chart.christoffel[3, 2, 3]-sp.cot(theta)), 0)

    def test_chart_validation_and_immutable_data(self):
        g = sp.diag(-1, 1, 1, 1)
        chart = Chart(self.coords, g)
        g[0, 0] = 7
        self.assertEqual(chart.metric[0, 0], -1)
        with self.assertRaises(ValueError):
            Chart((self.t,) * 4, g)
        with self.assertRaises(ValueError):
            Chart(self.coords, sp.zeros(4))
        g[1, 0] = 3
        with self.assertRaises(ValueError):
            Chart(self.coords, g)
        with self.assertRaises(ValueError):
            EinsteinEuler(chart, [1, 0, 0], 0, 0)

    def test_coupling_and_lambda_are_constants(self):
        for parameter in ("coupling", "cosmological_constant"):
            with self.subTest(parameter=parameter), self.assertRaises(ValueError):
                EinsteinEuler(self.flat, [1, 0, 0, 0], 1, 0,
                              **{parameter: sp.Function("f")(self.x)})

    def test_normalization_policy(self):
        with self.assertRaises(ValueError):
            EinsteinEuler(self.flat, [0, 1, 0, 0], 1, 0, assume_normalized=True)
        u = sp.Function("u")(self.t)
        with self.assertRaises(ValueError):
            EinsteinEuler(self.flat, [u, 0, 0, 0], 1, 0)
        eq = EinsteinEuler(self.flat, [u, 0, 0, 0], 1, 0, assume_normalized=True)
        self.assertEqual(eq.velocity_norm, -u**2)


if __name__ == "__main__":
    unittest.main()
