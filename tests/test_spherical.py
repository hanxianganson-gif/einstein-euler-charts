import unittest

import sympy as sp

from einstein_euler.charts import ingoing_eddington_finkelstein, schwarzschild
from einstein_euler.core import EinsteinEuler
from einstein_euler.spherical import polar_areal, spherical_advanced


class DynamicalSphericalMetrics(unittest.TestCase):
    def setUp(self):
        self.time, self.r, self.th, self.ph = sp.symbols("t r theta phi", positive=True)
        self.coords = self.time, self.r, self.th, self.ph

    def test_general_advanced_rr_and_number_current(self):
        t, r = self.time, self.r
        A, B, U = (sp.Function(s, positive=True)(t,r) for s in ("A", "B", "U"))
        rho, p, n = (sp.Function(s)(t,r) for s in ("rho", "p", "n"))
        # Parametrize the radial velocity by U=u^v; normalization fixes u^r.
        ur = (A*B**2*U**2-1)/(2*B*U)
        model = EinsteinEuler(spherical_advanced(self.coords,A,B), [U,ur,0,0],
                              rho, p, number_density=n)
        # Raychaudhuri/rr constraint; g_rr=0 and u_r=B u^v.
        expected_rr = 2*B.diff(r)/(r*B)-8*sp.pi*(rho+p)*B**2*U**2
        self.assertEqual(sp.simplify(model.einstein_residual[1,1]-expected_rr), 0)
        # Direct volume factor (sin(theta) cancels for a radial current).
        volume = B*r**2
        expected_current = (sp.diff(volume*n*U,t)+sp.diff(volume*n*ur,r))/volume
        self.assertEqual(sp.simplify(model.number_residual-expected_current), 0)

    def test_general_polar_mass_relation_and_energy(self):
        t, r = self.time, self.r
        alpha, X = (sp.Function(s,positive=True)(t,r) for s in ("alpha", "X"))
        rho, p = (sp.Function(s)(t,r) for s in ("rho", "p"))
        metric = polar_areal(self.coords,alpha,X)
        model = EinsteinEuler(metric, [1/alpha,0,0,0], rho, p)
        mass = r*(1-1/X**2)/2
        expected_tt = alpha**2*(2*mass.diff(r)/r**2-8*sp.pi*rho)
        self.assertEqual(sp.simplify(model.einstein_residual[0,0]-expected_tt), 0)
        # Contracting div T with -u_nu yields u(rho)+(rho+p)*div u.
        energy = alpha*model.euler_residual[0]
        expected = (rho.diff(t)+(rho+p)*X.diff(t)/X)/alpha
        self.assertEqual(sp.simplify(energy-expected), 0)

    def test_schwarzschild_specializations(self):
        M = sp.symbols("M", positive=True)
        f = 1-2*M/self.r
        self.assertEqual(spherical_advanced(self.coords,f,1).metric,
                         ingoing_eddington_finkelstein(self.coords,M).metric)
        delta = polar_areal(self.coords,sp.sqrt(f),1/sp.sqrt(f)).metric-schwarzschild(self.coords,M).metric
        self.assertEqual(delta.applyfunc(sp.simplify), sp.zeros(4))


if __name__ == '__main__':
    unittest.main()
