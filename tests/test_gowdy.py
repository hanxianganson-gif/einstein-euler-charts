"""Double-null Gowdy benchmarks for generic smooth fields and a longitudinal fluid."""

import unittest

import sympy as sp

from einstein_euler.core import EinsteinEuler
from einstein_euler.gowdy import gowdy_conformal, gowdy_double_null, gowdy_null_change


def canonical(expression):
    return sp.simplify(sp.expand(expression))


class GowdyTests(unittest.TestCase):
    def test_metric_velocity_and_density_change_coordinates(self):
        t, x, y, z, q, s = sp.symbols("t x y z q s", real=True)
        old_coords, new_coords = (t,x,y,z), (q,s,y,z)
        a, b, c, eta, rho = [sp.Function(name)(t,x) for name in ("a","b","c","eta","rho")]
        change = gowdy_null_change(old_coords, new_coords)
        old_chart = gowdy_conformal(old_coords,a,b,c)
        u = sp.Matrix([sp.cosh(eta),sp.sinh(eta),0,0])*sp.exp(-a)
        aq, bq, cq, etaq = (change.scalar(f) for f in (a,b,c,eta))
        null_chart = gowdy_double_null(new_coords,aq,bq,cq)
        self.assertEqual(null_chart.metric[0,1], -sp.exp(2*aq)/2)
        self.assertEqual(change.covariant_2(old_chart.metric),null_chart.metric)
        expected = sp.Matrix([sp.exp(-aq-etaq),sp.exp(-aq+etaq),0,0])
        observed = change.contravariant_vector(u)
        self.assertTrue(all(canonical((a-b).rewrite(sp.exp)) == 0
                            for a,b in zip(observed,expected)))
        self.assertEqual(change.scalar(rho), sp.Function("rho")((s+q)/2,(s-q)/2))

    def test_seven_published_equations_in_double_null_coordinates(self):
        # Independent targets follow by substituting d_t=d_q+d_s and
        # d_x=-d_q+d_s in Barnes et al. (3.9)–(3.13) and (3.18)–(3.19).
        # For H_qq take (H_tt-2H_tx+H_xx)/4. For D^q take D^t-D^x.
        q, s, y, z = coords = sp.symbols("q s y z", real=True)
        a, b, c, eta, rho = (sp.Function(name)(q,s) for name in ("a","b","c","eta","rho"))
        k = sp.symbols("k", positive=True)
        p, coupling = k**2*rho, 8*sp.pi
        chart = gowdy_double_null(coords, a, b, c)
        u = (sp.exp(-a-eta),sp.exp(-a+eta),0,0)
        m = EinsteinEuler(chart,u,rho,p,coupling=coupling)
        H, D = m.einstein_residual, m.euler_residual
        pressure = coupling*p
        h = rho+p
        pol = c.diff(q,s)+b.diff(q)*c.diff(s)+b.diff(s)*c.diff(q)
        common = -a.diff(q,s)-b.diff(q,s)-b.diff(q)*b.diff(s)-c.diff(q)*c.diff(s)

        def focusing(coord, sign):
            geom = 4*a.diff(coord)*b.diff(coord)-2*(b.diff(coord,2)+b.diff(coord)**2+c.diff(coord)**2)
            return geom-coupling*h*sp.exp(2*a+sign*2*eta)/4

        targets = {
            "H_qq": (H[0,0], focusing(q,+1)),
            "H_ss": (H[1,1], focusing(s,-1)),
            "H_qs": (H[0,1], 2*b.diff(q,s)+4*b.diff(q)*b.diff(s)-coupling*(rho-p)*sp.exp(2*a)/4),
            "H_yy/g_yy": (H[2,2]/chart.metric[2,2], 4*sp.exp(-2*a)*(common+pol)-pressure),
            "H_zz/g_zz": (H[3,3]/chart.metric[3,3], 4*sp.exp(-2*a)*(common-pol)-pressure),
        }
        for index, (coord, other, sign) in enumerate(((q,s,-1),(s,q,+1))):
            flux = h*sp.exp(sign*2*eta)
            expected = (flux.diff(coord)+(rho-p).diff(other)
                        +2*(a.diff(coord)+b.diff(coord))*flux+2*b.diff(other)*h)
            targets[f"exp(2a) D^{coord}"] = (sp.exp(2*a)*D[index],expected)
        for label, (direct, target) in targets.items():
            with self.subTest(component=label):
                self.assertEqual(canonical(direct-target),0)
        self.assertEqual(canonical((m.velocity.T*chart.metric*m.velocity)[0]),-1)
        self.assertEqual((D[2],D[3]),(0,0))
        self.assertEqual(canonical(sp.exp(2*a)*(H[2,2]/chart.metric[2,2]-H[3,3]/chart.metric[3,3])/8-pol),0)

    def test_reject_transverse_dependence(self):
        q,s,y,z = sp.symbols("q s y z",real=True)
        with self.assertRaises(ValueError):
            gowdy_double_null((q,s,y,z),0,sp.exp(y),0)


if __name__ == "__main__":
    unittest.main()
