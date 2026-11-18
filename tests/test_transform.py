"""Coordinate-change signs, derivative slots, and covariance against direct recomputation."""
import unittest

import sympy as sp

from einstein_euler.core import Chart, EinsteinEuler
from einstein_euler.transform import CoordinateChange


class CoordinateChangeTests(unittest.TestCase):
    def test_indices_scalar_and_domains(self):
        t, x, T, X = sp.symbols("t x T X", real=True)
        change = CoordinateChange((t,x), (T,X), (T, X+T**2))
        self.assertEqual(change.jacobian, sp.Matrix([[1,0],[2*T,1]]))
        self.assertEqual(change.contravariant_vector([1,0]), sp.Matrix([1,-2*T]))
        self.assertEqual(change.covariant_2(sp.diag(-1,1)), sp.Matrix([[4*T**2-1,2*T],[2*T,1]]))
        self.assertEqual(change.scalar(t+x), T+X+T**2)
        with self.assertRaisesRegex(ValueError, "singular"):
            CoordinateChange((t,x), (T,X), (T,2*T))
        with self.assertRaisesRegex(ValueError, "new coordinates"):
            CoordinateChange((t,x), (T,X), (t,X))
        local = CoordinateChange((t,x), (T,X), (T,X**2))
        self.assertEqual(local.determinant, 2*X)

    def test_partial_derivative_slots_with_shared_coordinate_names(self):
        x,y = sp.symbols("x y", real=True)
        f = sp.Function("f")
        # Materialize f only after transforming the abstract partial. This
        # detects a wrong chain rule even when new and old symbol names agree.
        analytic = sp.Lambda((x,y), x**2*y + x*y**3)
        for old_as_new in [(y,x),(x+y,y)]:
            change = CoordinateChange((x,y), (x,y), old_as_new)
            for axes in [(x,), (y,), (x,y)]:
                old_partial = sp.diff(f(x,y), *axes)
                abstract_value = change.scalar(old_partial).replace(f, analytic).doit()
                expected = sp.diff(analytic(x,y), *axes).xreplace(dict(zip((x,y), old_as_new)))
                self.assertEqual(sp.simplify(abstract_value-expected), 0)

    def test_covariance_on_curved_metric_with_off_shell_fluid(self):
        t,x,y,z,T,X = sp.symbols("t x y z T X", real=True)
        scale = 1+t**2
        base = Chart((t,x,y,z), sp.diag(-1, scale**2, scale**2, scale**2))
        model = EinsteinEuler(base, [1,0,0,0], 2+t+x, 3+t*x,
                              number_density=2+x+t, cosmological_constant=1, coupling=2)
        change = CoordinateChange(base.coords, (T,X,y,z), (T, X+T**2, y, z))
        moved = change.transform(model)
        fields = [
            (moved.einstein_residual, change.covariant_2(model.einstein_residual)),
            (moved.euler_residual, change.contravariant_vector(model.euler_residual)),
        ]
        for computed, predicted in fields:
            self.assertTrue(any(v != 0 for v in predicted))
            self.assertEqual((computed-predicted).applyfunc(sp.simplify), sp.zeros(*computed.shape))
        self.assertNotEqual(model.number_residual, 0)
        self.assertEqual(sp.simplify(moved.number_residual-change.scalar(model.number_residual)), 0)
        self.assertEqual((moved.velocity.T*moved.chart.metric*moved.velocity)[0].simplify(), -1)
        self.assertEqual(moved.cosmological_constant, 1)
        with self.assertRaisesRegex(ValueError, "start"):
            change.transform(moved)

    def test_quadratures_keep_bound_symbols_private(self):
        t, x, y = sp.symbols("t x y", real=True)
        f = sp.Function("f")
        cases = [
            (CoordinateChange((t,x), (x,t), (x,t)), sp.Integral(f(t,x), (t,0,x))),
            (CoordinateChange((t,x), (t,y), (t,t+y)), sp.Integral(f(y,x), (y,0,x))),
        ]
        for change, expr in cases:
            evaluated = lambda e: e.replace(f, lambda a,b: a**2 + 2*a*b).doit()
            self.assertEqual(sp.simplify(evaluated(change.scalar(expr))-change.scalar(evaluated(expr))), 0)

    def test_preserves_explicit_external_normalization_assumption(self):
        coords = sp.symbols("t x y z", real=True)
        v0 = sp.Function("u0")(*coords)
        source = Chart(coords, sp.diag(-1, 1, 1, 1))
        model = EinsteinEuler(source, [v0,0,0,0], 1, 0, assume_normalized=True)
        identity = CoordinateChange(coords, coords, coords)
        self.assertTrue(identity.transform(model).assume_normalized)
