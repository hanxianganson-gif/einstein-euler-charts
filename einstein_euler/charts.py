"""Classic four-dimensional metrics in signature (-,+,+,+), with c=G=1.

Give coordinates in the displayed order. Spatial angles in spherical charts
use 0 < theta < pi, with an azimuthal patch. All metrics are local. Choose
positive scale factors and a nondegenerate Lorentzian patch; the constructor
cannot infer the domain of arbitrary symbolic functions.
"""

import sympy as sp

from .core import Chart
from .transform import CoordinateChange


def _coordinate_tuple(coords):
    coords = tuple(coords)
    if len(coords) != 4 or any(not isinstance(x, sp.Symbol) for x in coords):
        raise ValueError("coords must contain four coordinate symbols")
    if len(set(coords)) != 4:
        raise ValueError("coordinate symbols must be distinct")
    return coords


def _independent_of(value, excluded_coords, label):
    expr = sp.sympify(value)
    if expr.free_symbols.intersection(excluded_coords):
        raise ValueError(f"{label} must be independent of {', '.join(map(str, excluded_coords))}")
    return expr


def _schwarzschild_data(coords, mass):
    coords = _coordinate_tuple(coords)
    mass = _independent_of(mass, coords, "mass")
    _, r, theta, _ = coords
    f = 1-2*mass/r
    return coords, r, theta, f


def schwarzschild(coords, mass):
    """Standard Schwarzschild (t,r,theta,phi) chart, f=1-2M/r.

    The static exterior patch has r>2M, M>0. Its diagonal components are
    singular at r=2M. M=0 gives Minkowski spacetime in spherical coordinates.
    """
    coords, r, theta, f = _schwarzschild_data(coords, mass)
    return Chart(coords, sp.diag(-f, 1/f, r**2, r**2*sp.sin(theta)**2))


def ingoing_eddington_finkelstein(coords, mass):
    """Advanced (v,r,theta,phi) coordinates, with g_vr=+1.

    The direct chart is regular through the future horizon at r=2M, M>0.
    """
    coords, r, theta, f = _schwarzschild_data(coords, mass)
    g = sp.diag(-f, 0, r**2, r**2*sp.sin(theta)**2)
    g[0, 1] = g[1, 0] = 1
    return Chart(coords, g)


def ingoing_painleve_gullstrand(coords, mass):
    """Ingoing (T,r,theta,phi) coordinates with g_Tr=+sqrt(2M/r).

    The direct chart has real components for M>=0, r>0; for M>0 it extends
    smoothly through the future horizon. T is the proper time of radial
    geodesics released from rest at infinity.
    """
    coords, r, theta, f = _schwarzschild_data(coords, mass)
    mass = sp.sympify(mass)
    if mass.is_negative:
        raise ValueError("the real ingoing Painleve-Gullstrand chart requires nonnegative mass")
    g = sp.diag(-f, 1, r**2, r**2*sp.sin(theta)**2)
    g[0, 1] = g[1, 0] = sp.sqrt(2*mass/r)
    return Chart(coords, g)


def _exterior_map_args(old_coords, new_coords, mass):
    old_coords, new_coords = map(_coordinate_tuple, (old_coords, new_coords))
    mass = _independent_of(mass, old_coords + new_coords, "mass")
    if mass.is_negative:
        raise ValueError("these exterior time maps require nonnegative mass")
    return old_coords, new_coords, mass


def schwarzschild_to_ef(old_coords, new_coords, mass):
    """Map the static exterior chart to advanced EF via t=v-r*(r).

    old_coords=(t,r,theta,phi), new_coords=(v,R,Theta,Phi), M>0, R>2M.
    For zero mass the exact limiting shift is r*=R. Outside this overlap use
    the EF chart constructor directly. The spatial symbols may be shared.
    """
    old_coords, new_coords, mass = _exterior_map_args(old_coords, new_coords, mass)
    v, r, theta, phi = new_coords
    tortoise = r if mass.is_zero else r + 2*mass*sp.log(r/(2*mass)-1)
    return CoordinateChange(old_coords, new_coords, (v-tortoise, r, theta, phi))


def schwarzschild_to_pg(old_coords, new_coords, mass):
    """Map the static exterior to ingoing PG via t=T-h(R).

    For R>2M>0, h'(R)=sqrt(2M/R)/(1-2M/R). At M=0 set h=0. The spatial
    symbols may be shared. The inverse time expression used here is only on
    the stated overlap; the direct PG preset extends to 0<R<=2M.
    """
    old_coords, new_coords, mass = _exterior_map_args(old_coords, new_coords, mass)
    time, r, theta, phi = new_coords
    if mass.is_zero:
        shift = sp.S.Zero
    else:
        root_r, root_mass = sp.sqrt(r), sp.sqrt(2*mass)
        shift = 2*root_r*root_mass + 2*mass*sp.log((root_r-root_mass)/(root_r+root_mass))
    return CoordinateChange(old_coords, new_coords, (time-shift, r, theta, phi))


def _flrw(coords, scale_factor, curvature, conformal_time):
    coords = _coordinate_tuple(coords)
    a = _independent_of(scale_factor, coords[1:], "scale_factor")
    k = _independent_of(curvature, coords, "curvature")
    _, r, theta, _ = coords
    lapse_sq = a**2 if conformal_time else 1
    return Chart(coords, sp.diag(-lapse_sq, a**2/(1-k*r**2), a**2*r**2,
                                 a**2*r**2*sp.sin(theta)**2))


def flrw_cosmic(coords, scale_factor, curvature=0):
    """FLRW in cosmic time and spherical comoving (t,r,theta,phi).

    Supply a(t)>0 as a SymPy expression, constant k, and use 1-k*r**2>0.
    The comoving unit four-velocity is (1,0,0,0).
    """
    return _flrw(coords, scale_factor, curvature, False)


def flrw_conformal(coords, scale_factor, curvature=0):
    """FLRW in conformal time and spherical comoving (eta,r,theta,phi).

    Supply A(eta)=a(t(eta))>0, with dt/deta=A. The comoving unit
    four-velocity is (1/A,0,0,0). Use 1-k*r**2>0.
    """
    return _flrw(coords, scale_factor, curvature, True)


def bianchi_i(coords, scale_factors):
    """Diagonal Bianchi I in comoving Cartesian (t,x,y,z).

    Pass three independent directional scale factors (a1(t),a2(t),a3(t)).
    Each must be positive on the patch. The metric is spatially homogeneous.
    """
    coords = _coordinate_tuple(coords)
    factors = tuple(scale_factors)
    if len(factors) != 3:
        raise ValueError("Bianchi I requires exactly three directional scale factors")
    factors = [_independent_of(a, coords[1:], "directional scale factor") for a in factors]
    return Chart(coords, sp.diag(-1, *(a**2 for a in factors)))
