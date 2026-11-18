"""Check cosmic/conformal time both on and off a coupled radiation solution."""
import unittest
import sympy as sp

from einstein_euler import CoordinateChange, EinsteinEuler
from einstein_euler.charts import flrw_cosmic, flrw_conformal


class CosmicConformalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.eta, cls.r = sp.symbols("t eta r", positive=True)
        theta, phi = sp.symbols("theta phi", real=True)
        cls.old = (cls.t, cls.r, theta, phi)
        cls.new = (cls.eta, cls.r, theta, phi)
        # dt/deta = a(t) = sqrt(t) on the positive-time branch.
        cls.change = CoordinateChange(cls.old, cls.new, (cls.eta**2/4, *cls.new[1:]))

    def assert_zero(self, expr):
        self.assertEqual(sp.simplify(sp.trigsimp(expr)), 0)

    def test_coupled_flat_radiation_solution_and_metric(self):
        t, eta = self.t, self.eta
        rho = 3/(32*sp.pi*t**2)
        model = EinsteinEuler(flrw_cosmic(self.old, sp.sqrt(t)), [1,0,0,0], rho, rho/3)
        new = self.change.transform(model)
        reference = flrw_conformal(self.new, eta/2)
        for expr in new.chart.metric - reference.metric:
            self.assert_zero(expr)
        for fluid in (model, new):
            self.assertTrue(fluid.energy_density.is_positive)
            for expr in list(fluid.einstein_residual) + list(fluid.euler_residual):
                self.assert_zero(expr)
        self.assert_zero(new.energy_density - 3/(2*sp.pi*eta**4))
        self.assert_zero(new.velocity[0] - 2/eta)

    def test_nonzero_tensor_and_vector_residuals_transform(self):
        t, eta = self.t, self.eta
        rho = sp.Function("epsilon")(t)
        model = EinsteinEuler(flrw_cosmic(self.old, sp.sqrt(t), curvature=-1),
                              [1,0,0,0], rho, rho/5, number_density=t**2)
        new = self.change.transform(model)
        for expr in new.einstein_residual - self.change.covariant_2(model.einstein_residual):
            self.assert_zero(expr)
        for expr in new.euler_residual - self.change.contravariant_vector(model.euler_residual):
            self.assert_zero(expr)
        self.assert_zero(new.number_residual - self.change.scalar(model.number_residual))
        # Independent written-out formula, before imposing conservation.
        composed_density = rho.subs(t, eta**2/4)
        expected_q = 4/eta**2 * (sp.diff(composed_density,eta) + 18*composed_density/(5*eta))
        self.assert_zero(new.euler_residual[0] - expected_q)
        self.assert_zero(new.number_residual - 7*eta**2/8)
        self.assertNotEqual(sp.simplify(new.einstein_residual[0,0]), 0)


if __name__ == "__main__":
    unittest.main()
