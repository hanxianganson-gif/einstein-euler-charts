"""Optional cross-check with the original tensor backend.

Install the package and OGRePy==1.3.1, then run python examples/compare_ogre.py.
The new engine and OGRePy construct the tensors independently in a Gowdy chart.
"""
import sympy as sp

OGREPY_DISABLE_WELCOME = True
OGREPY_DISABLE_UPDATE_CHECK = True
import OGRePy as og
from OGRePy.abc import t, x, y, z, mu, nu
from einstein_euler.core import Chart, EinsteinEuler


def compare_ogre():
    coords = (t, x, y, z)
    a, b, c, v, rho, n = (og.func(name)(t, x) for name in ("a", "b", "c", "v", "rho", "n"))
    k, lam = og.sym("k"), og.sym("Lambda")
    p = k**2 * rho
    metric = sp.diag(-sp.exp(2*a), sp.exp(2*a), sp.exp(2*(b+c)), sp.exp(2*(b-c)))
    velocity = sp.exp(-a)*sp.Matrix([1, v, 0, 0])/sp.sqrt(1-v**2)
    ee = EinsteinEuler(Chart(coords, metric), velocity, rho, p,
                       number_density=n, cosmological_constant=lam)

    # Original Einstein–Euler construction; index variance is requested explicitly.
    chart = og.Coordinates(*coords)
    g = og.Metric(coords=chart, components=metric, symbol="g")
    u = og.Tensor(metric=g, coords=chart, indices=(1,), components=sp.Array(list(velocity)), symbol="u")
    stress = og.calc(formula=(rho+p) * (u(mu) @ u(nu)) + p*g(mu, nu), symbol="T")
    stress.default_indices = (1, 1)
    current = og.calc(formula=n*u(mu), symbol="J")
    current.default_indices = (1,)
    einstein = og.calc(formula=g.einstein(mu, nu) + lam*g(mu, nu) - 8*sp.pi*stress(mu, nu))
    euler = og.calc(formula=og.CovariantD(mu) @ stress(mu, nu))
    number = og.calc(formula=og.CovariantD(mu) @ current(mu))
    h = einstein.components(coords=chart, indices=(-1,-1), warn=False)
    d = euler.components(coords=chart, indices=(1,), warn=False)
    j = number.components(coords=chart, indices=(), warn=False).reshape(1)[0]

    def difference(a, b):
        return sp.simplify(sp.cancel(sp.expand(a-b)))

    groups = {
        "Einstein (10)": [difference(ee.einstein_residual[i,k], h[i,k])
                          for i in range(4) for k in range(i,4)],
        "Euler (4)": [difference(ee.euler_residual[i], d[i]) for i in range(4)],
        "Particle balance (1)": [difference(ee.number_residual, j)],
    }
    for name, values in groups.items():
        print(name, values)
        if any(value != 0 for value in values):
            raise AssertionError(name)
    return groups


if __name__ == "__main__":
    compare_ogre()
