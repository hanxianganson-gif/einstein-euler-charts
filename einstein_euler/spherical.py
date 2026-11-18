"""Dynamical spherically symmetric metric families in areal radius r.

Use local coordinates away from the spherical polar axis. Unlike the fixed
Schwarzschild presets, these metric coefficients can evolve with the fluid.
"""

import sympy as sp

from .charts import _coordinate_tuple, _independent_of
from .core import Chart


def spherical_advanced(coords, A, B):
    """Advanced areal (v,r,theta,phi), ds²=-A B² dv²+2B dv dr+r² dΩ².

    A and B are expressions in v and r, with B>0 on the advanced patch. A
    may vanish without degenerating the metric, provided B and r are nonzero.
    """
    coords = _coordinate_tuple(coords)
    A = _independent_of(A, coords[2:], "A")
    B = _independent_of(B, coords[2:], "B")
    _, r, theta, _ = coords
    g = sp.diag(-A*B**2, 0, r**2, r**2*sp.sin(theta)**2)
    g[0, 1] = g[1, 0] = B
    return Chart(coords, g)


def polar_areal(coords, lapse, radial_scale):
    """Polar–areal (t,r,theta,phi), ds²=-alpha² dt²+X² dr²+r² dΩ².

    Supply alpha(t,r)>0 and X(t,r)>0. The time lines and constant-time
    hypersurfaces are orthogonal in this chart.
    """
    coords = _coordinate_tuple(coords)
    alpha = _independent_of(lapse, coords[2:], "lapse")
    X = _independent_of(radial_scale, coords[2:], "radial_scale")
    _, r, theta, _ = coords
    return Chart(coords, sp.diag(-alpha**2, X**2, r**2, r**2*sp.sin(theta)**2))
