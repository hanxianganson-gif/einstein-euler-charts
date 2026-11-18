import unittest

import sympy as sp

from einstein_euler.charts import (
    bianchi_i, flrw_conformal, flrw_cosmic, ingoing_eddington_finkelstein,
    ingoing_painleve_gullstrand, schwarzschild, schwarzschild_to_ef,
    schwarzschild_to_pg,
)
from einstein_euler.core import EinsteinEuler


def assert_tensor_equal(test, actual, target):
    delta = sp.Matrix(actual)-sp.Matrix(target)
    for component in delta:
        test.assertEqual(sp.simplify(component), 0)


class BlackHoleCharts(unittest.TestCase):
    def setUp(self):
        self.t, self.v, self.T, self.theta, self.phi = sp.symbols('t v T theta phi', real=True)
        self.r, self.M = sp.symbols('r M', positive=True)
        self.old = (self.t, self.r, self.theta, self.phi)

    def test_exterior_pullbacks_and_vacuum(self):
        # Pull back actual metric. Direct analytic targets below come from the
        # advanced EF and ingoing PG line elements, not from the Jacobians.
        static = schwarzschild(self.old, self.M)
        f = 1-2*self.M/self.r
        expected_cross_terms = (1, sp.sqrt(2*self.M/self.r))
        expected_radial_terms = (0, 1)
        transitions = (
            (self.v, schwarzschild_to_ef, ingoing_eddington_finkelstein),
            (self.T, schwarzschild_to_pg, ingoing_painleve_gullstrand),
        )
        assert_tensor_equal(self, static.ricci, sp.zeros(4))
        for (time, change, preset), cross, radial in zip(
            transitions, expected_cross_terms, expected_radial_terms
        ):
            with self.subTest(chart=preset.__name__):
                new = (time, *self.old[1:])
                target = sp.diag(-f, radial, self.r**2, self.r**2*sp.sin(self.theta)**2)
                target[0, 1] = target[1, 0] = cross
                mapped = change(self.old, new, self.M).covariant_2(static.metric)
                regular = preset(new, self.M)
                assert_tensor_equal(self, mapped, target)
                assert_tensor_equal(self, regular.metric, target)
                assert_tensor_equal(self, regular.ricci, sp.zeros(4))
                # The direct metric is finite and nondegenerate at the horizon
                # except for the usual spherical polar axis.
                det_horizon = regular.metric.det().subs(self.r, 2*self.M)
                self.assertEqual(sp.simplify(det_horizon+16*self.M**4*sp.sin(self.theta)**2), 0)

    def test_radial_dust_transformed_to_both_regular_charts(self):
        # Nonzero off-shell matter on the fixed Schwarzschild background.
        # This dust is freely falling; its arbitrary density makes div(nu)
        # nonzero, so the current and Euler comparisons test actual values.
        r, M = self.r, self.M
        f, speed = 1-2*M/r, sp.sqrt(2*M/r)
        fluid = EinsteinEuler(schwarzschild(self.old, M), (1/f,-speed,0,0),
                              1/r, 0, number_density=1/r)
        current_div = -speed/(2*r**2)
        self.assertEqual(sp.simplify(fluid.number_residual-current_div), 0)
        assert_tensor_equal(self, fluid.euler_residual, current_div*fluid.velocity)
        self.assertNotEqual(fluid.einstein_residual[0,0], 0)
        for time, transition in ((self.T, schwarzschild_to_pg), (self.v, schwarzschild_to_ef)):
            with self.subTest(transition=transition.__name__):
                change = transition(self.old, (time,*self.old[1:]), M)
                new = change.transform(fluid)
                assert_tensor_equal(self, new.einstein_residual, change.covariant_2(fluid.einstein_residual))
                assert_tensor_equal(self, new.euler_residual, change.contravariant_vector(fluid.euler_residual))
                self.assertEqual(sp.simplify(new.number_residual-current_div), 0)

    def test_zero_mass_limits(self):
        flat = schwarzschild(self.old, 0)
        advanced = (self.v, *self.old[1:])
        pg = (self.T, *self.old[1:])
        for new, change, preset in ((advanced, schwarzschild_to_ef, ingoing_eddington_finkelstein),
                                    (pg, schwarzschild_to_pg, ingoing_painleve_gullstrand)):
            mapped = change(self.old, new, 0).covariant_2(flat.metric)
            assert_tensor_equal(self, mapped, preset(new, 0).metric)


class CosmologyCharts(unittest.TestCase):
    def setUp(self):
        self.t, self.r, self.theta, self.phi = sp.symbols('t r theta phi', positive=True)
        self.coords = self.t, self.r, self.theta, self.phi
        self.a = sp.Function('a', positive=True)(self.t)
        self.k = sp.Symbol('k', real=True)

    def test_curved_flrw_cosmic(self):
        a, k, t, r = self.a, self.k, self.t, self.r
        rho, p, n = (sp.Function(name)(t) for name in ('rho', 'p', 'n'))
        L = sp.Symbol('Lambda')
        model = EinsteinEuler(flrw_cosmic(self.coords, a, k), (1,0,0,0), rho, p,
                              number_density=n, cosmological_constant=L)
        H = a.diff(t)/a
        expected_E_tt = 3*(H**2+k/a**2)-L-8*sp.pi*rho
        expected_E_rr = (-2*a*a.diff(t,2)-a.diff(t)**2-k
                         +a**2*(L-8*sp.pi*p))/(1-k*r**2)
        self.assertEqual(sp.simplify(model.einstein_residual[0,0]-expected_E_tt), 0)
        self.assertEqual(sp.simplify(model.einstein_residual[1,1]-expected_E_rr), 0)
        assert_tensor_equal(self, model.euler_residual, [rho.diff(t)+3*H*(rho+p), 0, 0, 0])
        self.assertEqual(sp.simplify(model.number_residual-n.diff(t)-3*H*n), 0)

    def test_curved_flrw_conformal(self):
        a, k, eta = self.a, self.k, self.t
        rho, p = (sp.Function(name)(eta) for name in ('rho', 'p'))
        model = EinsteinEuler(flrw_conformal(self.coords, a, k), (1/a,0,0,0), rho, p)
        Hcal = a.diff(eta)/a
        self.assertEqual(sp.simplify(model.einstein_residual[0,0]
                                     -(3*(Hcal**2+k)-8*sp.pi*a**2*rho)), 0)
        expected = (rho.diff(eta)+3*Hcal*(rho+p))/a**2
        assert_tensor_equal(self, model.euler_residual, [expected,0,0,0])

    def test_anisotropic_stiff_fluid_exact_solution(self):
        t = self.t
        coords = (t, *sp.symbols('x y z', real=True))
        powers = (sp.Rational(1,2), sp.Rational(1,3), sp.Rational(1,6))
        metric = bianchi_i(coords, [t**p for p in powers])
        rho = 11/(288*sp.pi*t**2)
        model = EinsteinEuler(metric, [1,0,0,0], rho, rho, number_density=1/t)
        assert_tensor_equal(self, model.einstein_residual, sp.zeros(4))
        assert_tensor_equal(self, model.euler_residual, sp.zeros(4,1))
        self.assertEqual(sp.simplify(model.number_residual), 0)

    def test_parameter_domains(self):
        with self.assertRaises(ValueError):
            flrw_cosmic(self.coords, self.a*self.r)
        with self.assertRaises(ValueError):
            flrw_conformal(self.coords, self.a, self.r)
        with self.assertRaises(ValueError):
            bianchi_i(self.coords, [1, 2])
        with self.assertRaises(ValueError):
            ingoing_painleve_gullstrand(self.coords, -1)


if __name__ == '__main__':
    unittest.main()
