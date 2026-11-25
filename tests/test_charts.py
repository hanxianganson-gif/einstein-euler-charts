import unittest

import sympy as sp

from einstein_euler.charts import (
    bianchi_i, flrw_conformal, flrw_cosmic, ingoing_eddington_finkelstein,
    ingoing_painleve_gullstrand, schwarzschild, schwarzschild_to_ef,
    schwarzschild_to_pg,
    kerr_boyer_lindquist, milne, minkowski, geometry_catalog,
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

    def test_general_radial_perfect_fluid_components(self):
        # V(t,r) is arbitrary: normalization fixes only the temporal component.
        # In particular E=sqrt(f+V**2) is a field, not a conserved geodesic energy.
        from unittest.mock import patch

        q, r, M = self.t, self.r, self.M
        f, w = 1-2*M/r, sp.sqrt(2*M/r)
        V = sp.Function('V')(q, r)
        E = sp.sqrt(f+V**2)
        rho, p, n = (sp.Function(name)(q, r) for name in ('rho', 'p', 'n'))
        h = rho+p
        cases = (
            ('static', schwarzschild, E/f),
            ('advanced EF', ingoing_eddington_finkelstein, (E+V)/f),
            ('ingoing PG', ingoing_painleve_gullstrand, (E+w*V)/f),
        )
        # Postpone only algebraic reduction; all derivatives use the library.
        with patch('einstein_euler.core._reduce', lambda value: value):
            for name, preset, U in cases:
                with self.subTest(chart=name):
                    model = EinsteinEuler(preset(self.old, M), (U,V,0,0),
                                          rho, p, number_density=n)
                    self.assertEqual(model.velocity_norm, -1)
                    if name == 'static':
                        tt, tr = h*E**2/f**2-p/f, h*E*V/f
                        time_source = (2/r+2*M/(r**2*f))*tr
                    elif name == 'advanced EF':
                        tt, tr = h*(E+V)**2/f**2, h*(E+V)*V/f+p
                        time_source = M*tt/r**2+2*h*(E+V)*V/(r*f)
                    else:
                        tt, tr = h*U**2-p, h*U*V+p*w
                        time_source = 2*h*U*V/r+w*(h*U**2-rho)/(2*r)
                    rr = h*V**2+p*f
                    target = sp.diag(tt, rr, p/r**2, p/(r**2*sp.sin(self.theta)**2))
                    target[0,1] = target[1,0] = tr
                    for actual, expected in zip(model.stress_contravariant, target):
                        self.assertEqual(sp.factor(actual-expected), 0)
                    expected_divergence = (
                        sp.diff(tt,q)+sp.diff(tr,r)+time_source,
                        sp.diff(tr,q)+sp.diff(rr,r)+2*h*V**2/r+M*(rho-p)/r**2,
                        0, 0,
                    )
                    for actual, expected in zip(model.euler_residual, expected_divergence):
                        self.assertEqual(sp.factor(actual-expected), 0)
                    expected_current = sp.diff(n*U,q)+sp.diff(n*V,r)+2*n*V/r
                    self.assertEqual(sp.factor(model.number_residual-expected_current), 0)
        # Time- and radial-velocity derivatives have not been set to zero.
        self.assertIn(sp.diff(V,q), expected_divergence[0].atoms(sp.Derivative))
        self.assertIn(sp.diff(V,r), expected_divergence[0].atoms(sp.Derivative))

    def test_accelerated_radial_flow_covariance(self):
        # A spatially varying radial velocity, pressure and nonstationary density
        # give nonzero residuals. Rebuild in the direct EF/PG metrics and compare
        # with the tensor and scalar transformation laws on r>2M.
        from unittest.mock import patch

        t, r, M = self.t, self.r, self.M
        f, w = 1-2*M/r, sp.sqrt(2*M/r)
        V = r
        E = sp.sqrt(f+V**2)
        with patch('einstein_euler.core._reduce', lambda value: value):
            old = EinsteinEuler(schwarzschild(self.old,M), (E/f,V,0,0),
                                1+t**2/r, 1+t*r, number_density=1+t**2+r)
            acceleration_r = sum(old.velocity[i]*sp.diff(old.velocity[1],self.old[i])
                                 for i in range(4)) + sum(
                old.chart.christoffel[1,i,j]*old.velocity[i]*old.velocity[j]
                for i in range(4) for j in range(4))
            self.assertEqual(sp.factor(acceleration_r-r-M/r**2), 0)
            self.assertNotEqual(sp.factor(old.number_residual), 0)
            for time, change_fn, preset, shift_derivative in (
                (self.v, schwarzschild_to_ef, ingoing_eddington_finkelstein, 1/f),
                (self.T, schwarzschild_to_pg, ingoing_painleve_gullstrand, w/f),
            ):
                with self.subTest(chart=preset.__name__):
                    coords = (time,r,self.theta,self.phi)
                    change = change_fn(self.old,coords,M)
                    old_time = change.old_as_new[0]
                    jacobian_inverse = sp.eye(4)
                    jacobian_inverse[0,1] = shift_derivative
                    velocity = jacobian_inverse*old.velocity
                    new = EinsteinEuler(preset(coords,M),velocity,
                                        old.energy_density.subs(t,old_time),
                                        old.pressure.subs(t,old_time),
                                        number_density=old.number_density.subs(t,old_time))
                    expected_stress = jacobian_inverse*old.stress_contravariant.subs(
                        t,old_time)*jacobian_inverse.T
                    for actual, expected in zip(new.stress_contravariant,expected_stress):
                        self.assertEqual(sp.factor(sp.expand(actual-expected)),0)
                    expected_div = jacobian_inverse*old.euler_residual.subs(t,old_time)
                    for actual, expected in zip(new.euler_residual,expected_div):
                        self.assertEqual(sp.factor(sp.expand(actual-expected)),0)
                    self.assertEqual(sp.factor(sp.expand(new.number_residual-
                                                        old.number_residual.subs(t,old_time))),0)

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


class AddedCharts(unittest.TestCase):
    def test_kerr_nonzero_spin_vacuum_rational_angle(self):
        from unittest.mock import patch
        from einstein_euler.core import Chart

        # Fixed nonzero spin M=1, a=1/2; r and the angle remain symbolic.
        # z=tan(theta/2)>0 covers 0<theta<pi. Work off Delta=0 and Sigma=0.
        # Rechart before differentiating, rather than fixing an angle in g.
        t, r, theta, phi = sp.symbols('t r theta phi', real=True)
        z = sp.Symbol('z', positive=True)
        old = kerr_boyer_lindquist((t, r, theta, phi), 1, sp.Rational(1, 2))
        mapping = sp.Matrix([t, r, 2*sp.atan(z), phi])
        jacobian = mapping.jacobian((t, r, z, phi))
        angular_substitution = {
            sp.sin(theta): 2*z/(1+z**2),
            sp.cos(theta): (1-z**2)/(1+z**2),
        }
        metric = (jacobian.T * old.metric.subs(
            angular_substitution, simultaneous=True) * jacobian).applyfunc(sp.factor)

        # Rational factoring controls expression size; the curvature formulas
        # are unchanged and no vacuum tensor values are supplied to Chart.
        # The patch is scoped, so all other tests use the default reducer.
        with patch('einstein_euler.core._reduce', sp.factor):
            chart = Chart((t, r, z, phi), metric)
            assert_tensor_equal(self, chart.ricci, sp.zeros(4))
            assert_tensor_equal(self, chart.einstein, sp.zeros(4))

        omega = sp.Symbol('Omega', real=True)
        norm = -(metric[0, 0]+2*omega*metric[0, 3]+omega**2*metric[3, 3])
        # The circular velocity is real timelike on the subdomain norm>0.
        velocity = sp.Matrix([1, 0, 0, omega])/sp.sqrt(norm)
        self.assertEqual(sp.cancel((velocity.T*metric*velocity)[0]+1), 0)

    def test_milne_pullback_and_curvature(self):
        tau = sp.Symbol('tau', positive=True)
        x, y, xi = sp.symbols('x y xi', real=True)
        coords = (tau, x, y, xi)
        mapping = sp.Matrix([tau*sp.cosh(xi), x, y, tau*sp.sinh(xi)])
        jacobian = mapping.jacobian(coords)
        chart = milne(coords)
        assert_tensor_equal(self, chart.metric,
                            jacobian.T*minkowski(coords).metric*jacobian)
        assert_tensor_equal(self, chart.einstein, sp.zeros(4))

    def test_kerr_limits_and_inverse_block(self):
        t, theta, phi = sp.symbols('t theta phi', real=True)
        r, mass = sp.symbols('r M', positive=True)
        spin = sp.Symbol('a_K', real=True)
        coords = (t, r, theta, phi)
        chart = kerr_boyer_lindquist(coords, mass, spin)
        assert_tensor_equal(self, chart.metric.subs(spin, 0),
                            schwarzschild(coords, mass).metric)
        sigma = r**2 + spin**2*sp.cos(theta)**2
        delta = r**2-2*mass*r+spin**2
        area = (r**2+spin**2)**2-spin**2*delta*sp.sin(theta)**2
        # Independent standard inverse tests the rotation block and its signs.
        inverse = sp.diag(-area/(sigma*delta), delta/sigma, 1/sigma,
                          (delta-spin**2*sp.sin(theta)**2)/(sigma*delta*sp.sin(theta)**2))
        inverse[0,3] = inverse[3,0] = -2*mass*spin*r/(sigma*delta)
        assert_tensor_equal(self, chart.metric*inverse, sp.eye(4))
        # A time-dependent parameter is not a Kerr preset.
        with self.assertRaises(ValueError):
            kerr_boyer_lindquist(coords, sp.Function('M')(t), spin)

    def test_catalog_covers_current_thesis(self):
        catalog = geometry_catalog()
        self.assertEqual(sum(len(v) for k,v in catalog.items()
                             if k != 'Flat benchmark charts'), 11)
        self.assertIn('Boyer-Lindquist', catalog['Kerr'])


if __name__ == '__main__':
    unittest.main()
