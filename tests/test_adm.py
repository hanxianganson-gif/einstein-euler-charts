import unittest
import sympy as sp

from einstein_euler import Chart, CoordinateChange
from einstein_euler.adm import adm_chart


class AdmittedShift(unittest.TestCase):
    def test_all_directions_and_shift_via_nonuniform_spatial_shear(self):
        T, X, Y, Z = old = sp.symbols("T X Y Z", real=True)
        t, x, y, z = new = sp.symbols("t x y z", real=True)
        change = CoordinateChange(old, new, (t, x+t*y, y+z*t, z+t))
        cartesian = Chart(old, sp.diag(-1, 1, 1, 1))
        full = change.covariant_2(cartesian.metric)
        gamma = full[1:, 1:]
        # Explicit velocity of the new spatial coordinate lines, in the new basis.
        beta = sp.Matrix([y-t*z+t**2, z-t, 1])
        model_chart = adm_chart(new, 1, beta, gamma)
        self.assertEqual((model_chart.metric-full).applyfunc(sp.simplify), sp.zeros(4))
        self.assertEqual(model_chart.ricci, sp.zeros(4))
        with self.assertRaises(ValueError):
            adm_chart(new, 0, beta, gamma)
        with self.assertRaises(ValueError):
            adm_chart(new, 1, beta, sp.diag(1,-1,1))
