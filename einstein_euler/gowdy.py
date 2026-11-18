"""Polarized Gowdy charts for a perfect fluid with longitudinal velocity.

The conformal chart is Eq. (3.1) of Barnes, LeFloch, Schmidt & Stewart,
Class. Quantum Grav. 21 (2004), 5043, DOI 10.1088/0264-9381/21/22/003.
The double-null convention used here is q=t-x, s=t+x.
"""

import sympy as sp

from .core import Chart
from .transform import CoordinateChange


def _fields(coords, a, b, c):
    if len(coords) != 4:
        raise ValueError("A Gowdy chart needs two longitudinal and two transverse coordinates.")
    values = tuple(map(sp.sympify, (a, b, c)))
    if any(v.has(*coords[2:]) for v in values):
        raise ValueError("Polarized Gowdy metric functions must be independent of both transverse coordinates.")
    return values


def gowdy_conformal(coords, a, b, c):
    """Return the (t,x,y,z) chart with free longitudinal functions a,b,c."""
    coords = tuple(coords)
    a, b, c = _fields(coords, a, b, c)
    scale = sp.exp(2*a)
    g = sp.diag(-scale, scale, sp.exp(2*(b+c)), sp.exp(2*(b-c)))
    return Chart(coords, g, name="Polarized Gowdy, conformal coordinates")


def gowdy_double_null(coords, a, b, c):
    """Return the (q,s,y,z) chart with a,b,c already expressed in q,s."""
    coords = tuple(coords)
    a, b, c = _fields(coords, a, b, c)
    g = sp.diag(0, 0, sp.exp(2*(b+c)), sp.exp(2*(b-c)))
    g[0, 1] = g[1, 0] = -sp.exp(2*a)/2
    return Chart(coords, g, name="Polarized Gowdy, double-null coordinates")


def gowdy_null_change(old_coords, new_coords):
    """Change (t,x,y,z) to (q,s,Y,Z) with q=t-x, s=t+x, Y=y, Z=z."""
    q, s, Y, Z = new_coords
    return CoordinateChange(old_coords, (q,s,Y,Z), ((s+q)/2,(s-q)/2,Y,Z))
