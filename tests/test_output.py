import unittest

import sympy as sp

from einstein_euler.core import Chart, EinsteinEuler
from einstein_euler.output import components
from einstein_euler.fluids import Fluid
from einstein_euler.transform import CoordinateChange


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.coords = sp.symbols('t x y z', real=True)
        self.chart = Chart(self.coords, sp.diag(-1, 1, 1, 1))

    def test_full_set_and_index_directions(self):
        t, x, _, _ = self.coords
        rho = sp.Function('e')(t)
        pressure = sp.Function('p')(x)
        density = sp.Function('n')(t)
        model = EinsteinEuler(self.chart, (1, 0, 0, 0), rho, pressure,
                              number_density=density, coupling=1)
        all_entries = components(model, include_zeros=True)
        self.assertEqual(len(all_entries), 15)
        self.assertNotIn("E[x,t]", all_entries)
        self.assertNotIn("D[y]", components(model))
        self.assertEqual(all_entries["E[t,t]"], -rho)
        self.assertEqual(all_entries["E[x,x]"], -pressure)
        self.assertEqual(all_entries["D[t]"], rho.diff(t))
        self.assertEqual(all_entries["D[x]"], pressure.diff(x))
        self.assertEqual(all_entries["N"], density.diff(t))

    def test_optional_current_and_identically_zero_system(self):
        model = EinsteinEuler(self.chart, (1, 0, 0, 0), 0, 0)
        self.assertEqual(components(model), {})
        full = components(model, include_zeros=True)
        self.assertEqual(len(full), 14)
        self.assertNotIn("N", full)

    def test_ambiguous_printed_coordinate_labels_are_rejected(self):
        t, x, _, z = self.coords
        other_x = sp.Symbol('x', positive=True)
        chart = Chart((t, x, other_x, z), sp.diag(-1, 1, 1, 1))
        model = EinsteinEuler(chart, (1, 0, 0, 0), 0, 0)
        with self.assertRaisesRegex(ValueError, 'distinct printable'):
            components(model)

    def test_viscous_pressure_current_and_extra_equation_are_retained(self):
        t, x, y, z = self.coords
        pi = sp.Function('Pi')(t)
        n = sp.Function('n')(t)
        flow = Fluid(self.chart, (1,0,0,0), 5, 2, number_density=n)
        model = flow.israel_stewart(pi, tau_bulk=3, zeta=0, nonlinear=2)
        result = components(model, include_zeros=True)
        self.assertEqual(result['E[x,x]'], -8*sp.pi*(2+pi))
        self.assertEqual(result['bulk_relaxation'], 3*pi.diff(t)+pi+2*pi**2)
        self.assertEqual(result['N'], n.diff(t))
        self.assertNotIn('E[t,t]', components(model, include_geometry=False))
        change = CoordinateChange(self.coords, self.coords, self.coords)
        with self.assertRaises(TypeError):
            change.transform(model)

    def test_mass_current_label(self):
        t = self.coords[0]
        mass = sp.Function('rho_0')(t)
        model = Fluid(self.chart, (1,0,0,0), 5, 2).lichnerowicz(mass)
        result = components(model, include_geometry=False)
        self.assertNotIn('N', result)
        self.assertEqual(result['Mass'], mass.diff(t))
