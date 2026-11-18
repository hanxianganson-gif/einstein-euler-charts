import unittest

import sympy as sp

from einstein_euler.core import Chart, EinsteinEuler
from einstein_euler.output import components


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
