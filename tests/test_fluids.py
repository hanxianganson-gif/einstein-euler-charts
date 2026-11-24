"""Independent component benchmarks for all six constitutive models.

Literature targets (equation numbers refer to the linked versions):
* ON17: Okamoto--Nonaka, EPJC 77, 383 (2017), Sec. 4.1, Eqs. 46--50,
  https://doi.org/10.1140/epjc/s10052-017-4944-0
* DKS15: Disconzi--Kephart--Scherrer, PRD 91, 043532 (2015), Eqs. 6--12,
  https://arxiv.org/pdf/1409.4918v2
* BDNS23: Bemfica--Disconzi--Noronha--Scherrer, PRD 107, 023512 (2023),
  Eqs. 3 and 5--7, https://arxiv.org/pdf/2210.13372v2
* MV17: Montani--Venanzi, EPJC 77, 486 (2017), Eqs. 14--18 and 22,
  https://arxiv.org/pdf/1609.09461v3

These are symbolic component checks, not numerical evolutions or causality
proofs. Homogeneous benchmarks do not exercise heat/diffusion; separate
inhomogeneous tests below address those constitutive terms. The cosmology
papers normalize the Einstein coupling to one, which is selected explicitly.
"""

import unittest

import sympy as sp

from einstein_euler.charts import bianchi_i, flrw_cosmic, flrw_conformal, milne, minkowski
from einstein_euler.core import Chart
from einstein_euler.fluids import Fluid
from einstein_euler.transform import CoordinateChange


class FluidBenchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t, cls.x, cls.y, cls.z = cls.coords = sp.symbols("t x y z", real=True)
        cls.tau = sp.Symbol("tau", positive=True)
        cls.milne = milne((cls.tau, cls.x, cls.y, cls.z))
        cls.flat = minkowski(cls.coords)
        cls.a = sp.Function("a", positive=True)(cls.t)
        cls.flrw = bianchi_i(cls.coords, [cls.a] * 3)
        cls.rho, cls.p, cls.n = [sp.Function(f)(cls.t) for f in ("rho", "p", "n")]
        cls.rest_velocity = [1, 0, 0, 0]

    def assertScalarZero(self, expression):
        self.assertEqual(sp.simplify(expression), 0)

    def assertComponents(self, actual, expected):
        actual, expected = sp.Matrix(actual), sp.Matrix(expected)
        self.assertEqual(actual.shape, expected.shape)
        for i in range(actual.rows):
            for j in range(actual.cols):
                with self.subTest(component=(i, j)):
                    self.assertScalarZero(actual[i, j] - expected[i, j])

    def milne_fluid(self):
        tau = self.tau
        rho, n = [sp.Function(f)(tau) for f in ("rho", "n")]
        return Fluid(self.milne, self.rest_velocity, rho, rho/3, number_density=n)

    def test_perfect_flrw_curvature_and_friedmann_residual(self):
        """FLRW Friedmann equations, including spatial curvature and current."""
        t, a, rho, p, n = self.t, self.a, self.rho, self.p, self.n
        r, theta, phi = sp.symbols("r theta phi", real=True)
        k = sp.Symbol("k", real=True)
        chart = flrw_cosmic((t, r, theta, phi), a, k)
        fluid = Fluid(chart, self.rest_velocity, rho, p, number_density=n)
        eq = fluid.perfect()
        H = a.diff(t)/a
        self.assertComponents(eq.stress_mixed, sp.diag(-rho, p, p, p))
        self.assertComponents(eq.conservation, [rho.diff(t)+3*H*(rho+p), 0, 0, 0])
        self.assertScalarZero(eq.number_residual - n.diff(t)-3*H*n)
        expected = sp.diag(3*(H**2+k/a**2)-rho, *[
            chart.metric[i, i]*(-2*a.diff(t, 2)/a-H**2-k/a**2-p)
            for i in range(1, 4)
        ])
        self.assertComponents(eq.einstein_residual(coupling=1), expected)

    def test_milne_eckart_and_landau_shear_components(self):
        """ON17 Eqs. 46--47, with their shear stress pi=-2*eta*our sigma.

        A positive passive number density allows the Eckart specialization;
        ON17 itself uses the energy frame with vanishing net charge.
        """
        tau = self.tau
        fluid = self.milne_fluid()
        rho, n = fluid.energy_density, fluid.number_density
        eta = sp.Function("eta")(tau)
        self.assertScalarZero(fluid.expansion-1/tau)
        self.assertComponents(fluid.shear_contravariant,
                              sp.diag(0, -1/(3*tau), -1/(3*tau), 2/(3*tau**3)))
        expected_stress = sp.diag(-rho, rho/3+2*eta/(3*tau),
                                  rho/3+2*eta/(3*tau), rho/3-4*eta/(3*tau))
        expected_div = [rho.diff(tau)+4*rho/(3*tau)-4*eta/(3*tau**2), 0, 0, 0]
        for method in (fluid.eckart, fluid.landau_lifshitz):
            with self.subTest(model=method.__name__):
                eq = method(eta=eta)
                self.assertComponents(eq.stress_mixed, expected_stress)
                self.assertComponents(eq.conservation, expected_div)
                self.assertScalarZero(eq.number_residual-n.diff(tau)-n/tau)

    def test_bjorken_exact_constant_eta_over_entropy_solution(self):
        """ON17 Eq. 48 inserted into the computed LL energy equation."""
        tau = self.tau
        tau0, T0, ratio, C = sp.symbols("tau0 T0 eta_over_s C", positive=True)
        temperature = (tau0/tau)**sp.Rational(1, 3)*(T0 + 2*ratio/(3*tau0)*
                       (1-(tau0/tau)**sp.Rational(2, 3)))
        fluid = self.milne_fluid()
        eta = sp.Function("eta")(tau)
        actual = fluid.landau_lifshitz(eta=eta).conservation[0]
        actual = actual.subs({fluid.energy_density: C*temperature**4,
                             eta: 4*ratio*C*temperature**3/3}).doit()
        self.assertScalarZero(actual)
        self.assertScalarZero(temperature.subs(tau, tau0)-T0)
        self.assertScalarZero(temperature.subs(ratio, 0)-T0*(tau0/tau)**sp.Rational(1, 3))

    def test_israel_stewart_bjorken_exact_bulk_relaxation(self):
        """ON17 Eq. 50; its adjacent +Pi_NS sign is inconsistent with this solution.

        Differentiating Eq. 50 gives tau_R*Pi'+Pi=-zeta/tau. Only lambda=0
        and constant tau_R,zeta are covered by this published exact solution.
        """
        tau = self.tau
        tau0, tau_R, zeta = sp.symbols("tau0 tau_R zeta", positive=True)
        Pi0 = sp.Symbol("Pi0", real=True)
        Pi = sp.Function("Pi")(tau)
        fluid = self.milne_fluid()
        eq = fluid.israel_stewart(Pi, tau_R, zeta)
        rho = fluid.energy_density
        self.assertComponents(eq.conservation, [rho.diff(tau)+(4*rho/3+Pi)/tau, 0, 0, 0])
        exact = (Pi0*sp.exp(-(tau-tau0)/tau_R) + zeta/tau_R*sp.exp(-tau/tau_R)*
                 (sp.Ei(tau0/tau_R)-sp.Ei(tau/tau_R)))
        residual = eq.extra_equations["bulk_relaxation"]
        self.assertScalarZero(residual-tau_R*Pi.diff(tau)-Pi-zeta/tau)
        self.assertScalarZero(residual.subs(Pi, exact).doit())
        self.assertScalarZero(exact.subs(tau, tau0)-Pi0)

    def test_israel_stewart_nonlinear_term_is_retained(self):
        """Internal off-shell check of the full Pi^2 term, beyond ON17's limit."""
        t, x = self.t, self.x
        rho, p, Pi = [sp.Function(f)(t, x) for f in ("rho", "p", "Pi")]
        tau_R, zeta, nonlinear, n0 = sp.symbols("tau_R zeta lambda n0", positive=True)
        eq = Fluid(self.flat, self.rest_velocity, rho, p, number_density=n0).israel_stewart(
            Pi, tau_R, zeta, nonlinear=nonlinear)
        self.assertComponents(eq.stress_mixed, sp.diag(-rho, p+Pi, p+Pi, p+Pi))
        self.assertComponents(eq.conservation, [rho.diff(t), (p+Pi).diff(x), 0, 0])
        self.assertScalarZero(eq.extra_equations["bulk_relaxation"]-
                              (tau_R*Pi.diff(t)+Pi+nonlinear*Pi**2))

    def test_bdnk_flrw_matches_chi_coefficient_form(self):
        """BDNS23 Eqs. 6--7, restricted to the charged thesis model's mapping.

        chi1=chi2=tau_e*(rho+p), chi3=tau_p*(rho+p), chi4=chi3-zeta.
        No ideal Euler equation is imposed before differentiating the stress.
        """
        t, a, rho, p, n = self.t, self.a, self.rho, self.p, self.n
        te, tp, tq, eta, zeta = sp.symbols("tau_e tau_p tau_q eta zeta", positive=True)
        fluid = Fluid(self.flrw, self.rest_velocity, rho, p, number_density=n)
        eq = fluid.bdnk(eta=eta, zeta=zeta, tau_energy=te, tau_pressure=tp, tau_heat=tq)
        H, h = a.diff(t)/a, rho+p
        chi1, chi2, chi3, chi4 = te*h, te*h, tp*h, tp*h-zeta
        energy = rho+chi1*rho.diff(t)/h+3*chi2*H
        pressure = p+chi3*rho.diff(t)/h+3*chi4*H
        self.assertComponents(eq.stress_mixed, sp.diag(-energy, pressure, pressure, pressure))
        self.assertComponents(eq.conservation, [energy.diff(t)+3*H*(energy+pressure), 0, 0, 0])
        self.assertComponents(eq.einstein_residual(coupling=1), sp.diag(
            3*H**2-energy, *[a**2*(-2*a.diff(t, 2)/a-H**2-pressure)]*3))

    def test_lichnerowicz_bianchi_directional_stresses_and_einstein(self):
        """MV17 Eqs. 14--18: kappa_L=source zeta-2*eta/3, vartheta_L=eta."""
        t, rho, p = self.t, self.rho, self.p
        a1, a2, a3 = factors = [sp.Function(f, positive=True)(t) for f in ("a1", "a2", "a3")]
        chart = bianchi_i(self.coords, factors)
        mu = sp.Function("rho0", positive=True)(t)
        kappa, eta = sp.symbols("kappa_L vartheta_L", positive=True)
        fluid = Fluid(chart, self.rest_velocity, rho, p)
        eq = fluid.lichnerowicz(mu, kappa, eta)
        F = (rho+p)/mu
        rates = [a.diff(t)/a for a in factors]
        S = sum(rates)
        pressures = [p-kappa*(F.diff(t)+S*F)-2*eta*F*Hi for Hi in rates]
        self.assertComponents(eq.stress_mixed, sp.diag(-rho, *pressures))
        self.assertComponents(eq.conservation,
                              [rho.diff(t)+sum(Hi*(rho+Pi) for Hi, Pi in zip(rates, pressures)), 0, 0, 0])
        self.assertEqual(eq.current_kind, "rest_mass")
        self.assertScalarZero(eq.number_residual-mu.diff(t)-S*mu)
        expected = sp.zeros(4)
        expected[0, 0] = sum(rates[i]*rates[j] for i, j in ((0, 1), (0, 2), (1, 2)))-rho
        for i in range(3):
            j, k = [index for index in range(3) if index != i]
            expected[i+1, i+1] = factors[i]**2*(-factors[j].diff(t, 2)/factors[j]
                -factors[k].diff(t, 2)/factors[k]-rates[j]*rates[k]-pressures[i])
        self.assertComponents(eq.einstein_residual(coupling=1), expected)

    def test_lichnerowicz_flrw_bulk_and_mass_current(self):
        """DKS15 Eqs. 8,10,12; vartheta_L=0, source zeta=our kappa_L."""
        t, a, rho, p, n = self.t, self.a, self.rho, self.p, self.n
        mu = sp.Function("rho0", positive=True)(t)
        kappa = sp.Symbol("kappa_L", positive=True)
        fluid = Fluid(self.flrw, self.rest_velocity, rho, p, number_density=n)
        eq = fluid.lichnerowicz(mu, bulk_coefficient=kappa)
        H, F = a.diff(t)/a, (rho+p)/mu
        pressure = p-kappa*(F.diff(t)+3*H*F)
        self.assertComponents(eq.stress_mixed, sp.diag(-rho, pressure, pressure, pressure))
        self.assertComponents(eq.conservation, [rho.diff(t)+3*H*(rho+pressure), 0, 0, 0])
        self.assertScalarZero(eq.number_residual-n.diff(t)-3*H*n)
        self.assertScalarZero(eq.extra_equations["mass_conservation"]-mu.diff(t)-3*H*mu)

    def test_eckart_inhomogeneous_heat_flux(self):
        """Internal Minkowski heat-gradient check; spatial flux is nonzero."""
        t, x = self.t, self.x
        rho, p, T = [sp.Function(f)(t, x) for f in ("rho", "p", "T")]
        n, conductivity = sp.symbols("n kappa", positive=True)
        eq = Fluid(self.flat, self.rest_velocity, rho, p, number_density=n).eckart(
            conductivity=conductivity, temperature=T)
        q = -conductivity*T.diff(x)
        expected = sp.diag(rho, p, p, p)
        expected[0, 1] = expected[1, 0] = q
        self.assertComponents(eq.stress_contravariant, expected)
        self.assertComponents(eq.conservation, [rho.diff(t)-conductivity*T.diff(x, 2),
                                               p.diff(x)-conductivity*T.diff(t, x), 0, 0])
        self.assertComponents(eq.current, [n, 0, 0, 0])

    def test_landau_inhomogeneous_full_diffusive_current(self):
        """Internal nonconstant-temperature/chemical-potential diffusion check."""
        t, x = self.t, self.x
        rho, p, n, T, mu = [sp.Function(f)(t, x) for f in ("rho", "p", "n", "T", "mu")]
        conductivity = sp.Symbol("kappa_d", positive=True)
        eq = Fluid(self.flat, self.rest_velocity, rho, p, number_density=n).landau_lifshitz(
            conductivity=conductivity, temperature=T, chemical_potential=mu)
        current_x = -conductivity*(mu.diff(x)-mu*T.diff(x)/T)
        self.assertComponents(eq.current, [n, current_x, 0, 0])
        self.assertScalarZero(eq.number_residual-n.diff(t)-current_x.diff(x))
        self.assertComponents(eq.stress_contravariant, sp.diag(rho, p, p, p))
        self.assertComponents(eq.conservation, [rho.diff(t), p.diff(x), 0, 0])

    def test_bdnk_inhomogeneous_flux_and_off_shell_derivatives(self):
        """Internal charged BDNK check exercises both heat-gradient terms."""
        t, x = self.t, self.x
        rho, p, n, T, mu = [sp.Function(f)(t, x) for f in ("rho", "p", "n", "T", "mu")]
        te, tp, tq, conductivity = sp.symbols("tau_e tau_p tau_q kappa_d", positive=True)
        eq = Fluid(self.flat, self.rest_velocity, rho, p, number_density=n).bdnk(
            tau_energy=te, tau_pressure=tp, tau_heat=tq,
            conductivity=conductivity, temperature=T, chemical_potential=mu)
        energy, pressure = rho+te*rho.diff(t), p+tp*rho.diff(t)
        q = tq*p.diff(x)+conductivity*(rho+p)/n*(mu.diff(x)-mu*T.diff(x)/T)
        expected = sp.diag(energy, pressure, pressure, pressure)
        expected[0, 1] = expected[1, 0] = q
        self.assertComponents(eq.stress_contravariant, expected)
        self.assertComponents(eq.conservation, [rho.diff(t)+te*rho.diff(t, 2)+q.diff(x),
                                               p.diff(x)+tp*rho.diff(t, x)+q.diff(t), 0, 0])
        self.assertComponents(eq.current, [n, 0, 0, 0])

    def test_accelerated_eckart_tolman_equilibrium(self):
        """Internal Rindler check: temperature gradient cancels acceleration."""
        t, x, y, z = self.coords
        b, T0, rho, p, n, conductivity = sp.symbols("b T0 rho p n kappa", positive=True)
        lapse = 1+b*x  # Work on the patch lapse>0.
        chart = Chart(self.coords, sp.diag(-lapse**2, 1, 1, 1))
        fluid = Fluid(chart, [1/lapse, 0, 0, 0], rho, p, number_density=n)
        self.assertComponents(fluid.acceleration, [0, b/lapse, 0, 0])
        eq = fluid.eckart(conductivity=conductivity, temperature=T0/lapse)
        self.assertComponents(eq.stress_contravariant, sp.diag(rho/lapse**2, p, p, p))
        self.assertScalarZero(fluid.expansion)
        self.assertComponents(fluid.shear_contravariant, sp.zeros(4))

    def test_all_models_recover_perfect_components_without_dissipation(self):
        """Common zero-transport limit in an expanding chart with nonzero shear."""
        tau = self.tau
        fluid = self.milne_fluid()
        rho, p = fluid.energy_density, fluid.pressure
        models = [fluid.perfect(), fluid.eckart(), fluid.landau_lifshitz(),
                  fluid.israel_stewart(0, 1, 0), fluid.bdnk(),
                  fluid.lichnerowicz(sp.Function("rho0", positive=True)(tau))]
        for eq in models:
            with self.subTest(model=eq.name):
                self.assertComponents(eq.stress_contravariant, sp.diag(rho, p, p, p/tau**2))
                self.assertComponents(eq.conservation, [rho.diff(tau)+(rho+p)/tau, 0, 0, 0])

    def test_moving_minkowski_kinematics(self):
        """Nonuniform moving flow: independent expansion/acceleration and shear identities."""
        x = self.x
        velocity = sp.Matrix([sp.sqrt(1+x**2), x, 0, 0])
        fluid = Fluid(self.flat, velocity, 1, sp.Rational(1, 3))
        self.assertScalarZero(fluid.expansion-1)
        self.assertComponents(fluid.acceleration, [x**2/sp.sqrt(1+x**2), x, 0, 0])
        self.assertScalarZero((fluid.velocity_covariant.T*fluid.acceleration)[0])
        shear = fluid.shear_contravariant
        self.assertComponents(shear, shear.T)
        self.assertScalarZero(sp.trace(shear*self.flat.metric))
        self.assertComponents(shear*fluid.velocity_covariant, sp.zeros(4, 1))
        # Rest-frame eigenvalues of the spatial shear are (2/3,-1/3,-1/3).
        self.assertScalarZero(sp.trace((shear*self.flat.metric)**2)-sp.Rational(2, 3))

    def test_viscous_bdnk_cosmic_conformal_covariance(self):
        """Internal off-shell coordinate check with radial flux and variable coefficients.

        Rebuild the model after t=eta^2/4, a(t)=sqrt(t). Neither the Euler
        equations nor Einstein equations are imposed on manufactured fields.
        Both time and radial conservation components are deliberately nonzero.
        """
        t, eta, r = sp.symbols("t eta r", positive=True)
        theta, phi = sp.symbols("theta phi", real=True)
        old_coords, new_coords = (t, r, theta, phi), (eta, r, theta, phi)
        change = CoordinateChange(old_coords, new_coords, (eta**2/4, r, theta, phi))
        old_chart = flrw_cosmic(old_coords, sp.sqrt(t))
        new_chart = flrw_conformal(new_coords, eta/2)
        self.assertComponents(new_chart.metric, change.covariant_2(old_chart.metric))
        rho, p, n = t**2+r, t+r**2, t+r+1
        old_fluid = Fluid(old_chart, self.rest_velocity, rho, p, number_density=n)
        coefficients = dict(eta=t+1, zeta=t+2, tau_energy=t+1,
                            tau_pressure=t/2, tau_heat=t/3+1)
        old_eq = old_fluid.bdnk(**coefficients)
        new_fluid = Fluid(new_chart, change.contravariant_vector(old_fluid.velocity),
                          change.scalar(rho), change.scalar(p), number_density=change.scalar(n))
        new_eq = new_fluid.bdnk(**{key: change.scalar(value) for key, value in coefficients.items()})
        self.assertComponents(new_eq.stress_covariant, change.covariant_2(old_eq.stress_covariant))
        self.assertComponents(new_eq.conservation, change.contravariant_vector(old_eq.conservation))
        self.assertComponents(new_eq.current, change.contravariant_vector(old_eq.current))
        self.assertScalarZero(new_eq.number_residual-change.scalar(old_eq.number_residual))
        self.assertNotEqual(sp.simplify(old_eq.conservation[0]), 0)
        self.assertNotEqual(sp.simplify(old_eq.conservation[1]), 0)
        self.assertNotEqual(sp.simplify(old_eq.number_residual), 0)


if __name__ == "__main__":
    unittest.main()
