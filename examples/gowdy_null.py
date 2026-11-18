"""Derive explicit double-null Einstein–Euler equations for a polarized Gowdy metric.

Run from an environment where the package is installed:
    python examples/gowdy_null.py

q=t-x, s=t+x, p=k^2 rho. The five fields a,b,c,eta,rho depend on q,s.
Here eta is the longitudinal fluid rapidity. H=G-8*pi*T is covariant and
D=div(T) is contravariant. Printed expressions are residuals set equal to zero.
"""

import sympy as sp

from einstein_euler.core import EinsteinEuler
from einstein_euler.gowdy import gowdy_double_null


def main():
    q, s, y, z = coords = sp.symbols("q s y z", real=True)
    a, b, c, eta, rho = (sp.Function(f)(q,s) for f in ("a","b","c","eta","rho"))
    k = sp.Symbol("k", positive=True)
    p = k**2*rho
    chart = gowdy_double_null(coords, a, b, c)
    u = (sp.exp(-a-eta), sp.exp(-a+eta), 0, 0)
    model = EinsteinEuler(chart, u, rho, p)
    H, D = model.einstein_residual, model.euler_residual
    transverse = sp.exp(2*a)*(H[2,2]/chart.metric[2,2]-H[3,3]/chart.metric[3,3])/8
    print("Null focusing constraint H_qq:")
    print(sp.expand(H[0,0]))
    print("Polarization equation, normalized difference of transverse components:")
    print(sp.simplify(transverse))
    print("Longitudinal Euler equation, exp(2a) D^q:")
    print(sp.simplify(sp.exp(2*a)*D[0]))


if __name__ == "__main__":
    main()
