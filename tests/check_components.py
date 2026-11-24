"""Check compact perfect-fluid component formulas and an optional second backend.

After installing the package, run from the repository root:
    python tests/check_components.py
    python tests/check_components.py --ogre  # additionally needs OGRePy==1.3.1

The 28 compact-form comparisons use signature (-,+,+,+), G=c=1 and Lambda=0.
They preserve the checks from the former coordinate catalog. They compare
equation residuals, not arbitrary-field solutions of the Einstein equations.

References and scope:
* Spherical advanced EF: Burtscher--LeFloch, arXiv:1411.3008, Sec. 2.
  Polar--areal mass constraint: Neilsen--Choptuik, gr-qc/9904052; the case
  below restricts the fluid to rest relative to the coordinate slices.
* Schwarzschild charts and E=1 geodesic velocity: Martel--Poisson,
  gr-qc/0001069, Sec. II. The stationary matter residuals below are our
  fixed-background calculation; that paper does not supply arbitrary-fluid
  solutions. Use the common exterior patch M>0, r>2M, 0<theta<pi.
* FLRW: Tong, GR notes, Sec. 4.6, with homogeneous comoving matter,
  a>0 and 1-k*r**2>0. https://www.damtp.cam.ac.uk/user/tong/gr/grhtml/S4.html
* Bianchi I: homogeneous comoving matter with three positive scale factors;
  directly entered targets check Einstein, energy and number components.
* Polarized Gowdy: Barnes--LeFloch--Schmidt--Stewart, CQG 21 (2004) 5043,
  doi:10.1088/0264-9381/21/22/003, Sec. 3. The null chart is q=t-x, s=t+x.
  The optional OGRePy check compares independently constructed tensors for
  longitudinal flow with p=k**2*rho and a constant cosmological term.
"""

import argparse

import sympy as sp

from einstein_euler.charts import (
    bianchi_i, flrw_conformal, flrw_cosmic, ingoing_eddington_finkelstein,
    ingoing_painleve_gullstrand, schwarzschild,
)
from einstein_euler.core import Chart, EinsteinEuler
from einstein_euler.gowdy import gowdy_conformal, gowdy_double_null
from einstein_euler.output import components
from einstein_euler.spherical import polar_areal, spherical_advanced


def verify(group, pairs):
    """Each tuple contains a label, a computed expression and an explicit target."""
    for label, actual, expected in pairs:
        difference = sp.simplify(sp.together(actual - expected))
        if difference != 0:
            raise AssertionError(f"{group}: {label}: {difference}")
    print(f"PASS {group}: {len(pairs)} exact comparisons", flush=True)
    return len(pairs)


def check_spherical():
    v, t, r, theta, phi = sp.symbols('v t r theta phi', real=True)
    A = sp.Function('A')(v, r)
    B, U = (sp.Function(f, positive=True)(v, r) for f in ('B', 'U'))
    e, p = (sp.Function(f)(v, r) for f in ('e', 'p'))
    ur = (A*B**2*U**2-1)/(2*B*U)
    advanced = EinsteinEuler(spherical_advanced((v,r,theta,phi), A, B),
                             (U,ur,0,0), e, p)
    rr = 2*B.diff(r)/(r*B)-8*sp.pi*(e+p)*B**2*U**2
    pairs = [('advanced E_rr', advanced.einstein_residual[1,1], rr)]

    alpha, X = (sp.Function(f, positive=True)(t,r) for f in ('alpha','X'))
    e, p = (sp.Function(f)(t,r) for f in ('e','p'))
    polar = EinsteinEuler(polar_areal((t,r,theta,phi), alpha, X),
                          (1/alpha,0,0,0), e, p)
    mass = r*(1-1/X**2)/2
    tt = alpha**2*(2*mass.diff(r)/r**2-8*sp.pi*e)
    pairs.append(('polar E_tt', polar.einstein_residual[0,0], tt))
    return verify('dynamical spherical metrics', pairs)


def check_schwarzschild():
    mass, r = sp.symbols('M r', positive=True)
    theta, phi = sp.symbols('theta phi', real=True)
    e, p, n = (sp.Function(name)(r) for name in ('e','p','n'))
    w, f = sp.sqrt(2*mass/r), 1-2*mass/r
    number = -w*(n.diff(r)+3*n/(2*r))
    radial = w**2*e.diff(r)+p.diff(r)+3*w**2*(e+p)/(2*r)
    # E=1 radial free fall is an additional flow assumption, not a property
    # imposed by the Schwarzschild geometry on every perfect fluid.
    cases = [
        ('static', 't', schwarzschild, 1/f, -8*sp.pi*(e+p)*w/f),
        ('ingoing EF', 'v', ingoing_eddington_finkelstein,
         1/(1+w), 8*sp.pi*((e+p)/(1+w)-p)),
        ('ingoing PG', 'T', ingoing_painleve_gullstrand, 1, -8*sp.pi*p*w),
    ]
    pairs = []
    for name, time_name, factory, u_time, time_radial in cases:
        time = sp.Symbol(time_name, real=True)
        chart = factory((time,r,theta,phi), mass)
        model = EinsteinEuler(chart, (u_time,-w,0,0), e, p, number_density=n)
        values = components(model, include_zeros=True)
        pairs.extend([
            (name+' normalization', (model.velocity.T*chart.metric*model.velocity)[0], -1),
            (name+' number', values['N'], number),
            (name+' radial Euler', values['D[r]'], radial),
            (name+' E_time,r', values[f'E[{time_name},r]'], time_radial),
        ])
    return verify('Schwarzschild E=1 infall in three charts', pairs)


def check_flrw():
    t, eta, r, theta, phi = sp.symbols('t eta r theta phi', real=True)
    k = sp.Symbol('k', real=True)
    pairs = []
    for time, factory in ((t,flrw_cosmic), (eta,flrw_conformal)):
        a = sp.Function('a', positive=True)(time)
        e, p = (sp.Function(f)(time) for f in ('e','p'))
        cosmic = time == t
        model = EinsteinEuler(factory((time,r,theta,phi), a, k),
                              (1 if cosmic else 1/a,0,0,0), e, p)
        rate = a.diff(time)/a
        tt = (3*(rate**2+k/a**2)-8*sp.pi*e if cosmic
              else 3*(rate**2+k)-8*sp.pi*a**2*e)
        energy = e.diff(time)+3*rate*(e+p)
        if not cosmic:
            energy /= a**2
        pairs.extend([
            (f'{time} Einstein', model.einstein_residual[0,0], tt),
            (f'{time} energy', model.euler_residual[0], energy),
        ])
    return verify('FLRW cosmic and conformal time', pairs)


def check_bianchi():
    t, x, y, z = coords = sp.symbols('t x y z', real=True)
    scale = [sp.Function(s)(t) for s in ('a','b','c')]
    e, p, n = (sp.Function(s)(t) for s in ('e','p','n'))
    model = EinsteinEuler(bianchi_i(coords,scale), (1,0,0,0), e, p, number_density=n)
    values = components(model, include_zeros=True)
    hx, hy, hz = (a.diff(t)/a for a in scale)
    qy, qz = (a.diff(t,2)/a for a in scale[1:])
    targets = {
        'E[t,t]': hx*hy+hy*hz+hz*hx-8*sp.pi*e,
        'E[x,x]': -scale[0]**2*(qy+qz+hy*hz+8*sp.pi*p),
        'D[t]': e.diff(t)+(e+p)*(hx+hy+hz),
        'N': n.diff(t)+n*(hx+hy+hz),
        'D[x]': 0, 'D[y]': 0, 'D[z]': 0,
    }
    return verify('comoving Bianchi I', [(key,values[key],target) for key,target in targets.items()])


def check_gowdy():
    t, x, q, s, y, z = sp.symbols('t x q s y z', real=True)
    pairs = []
    for is_null in (False,True):
        first, second = (q,s) if is_null else (t,x)
        a,b,c,e,p,eta = (sp.Function(f)(first,second) for f in ('a','b','c','e','p','eta'))
        if is_null:
            factory, factor = gowdy_double_null, 8
            u = (sp.exp(-a-eta),sp.exp(-a+eta),0,0)
            wave = c.diff(q,s)+b.diff(q)*c.diff(s)+b.diff(s)*c.diff(q)
        else:
            factory, factor = gowdy_conformal, 2
            u = (sp.exp(-a),0,0,0)
            wave = c.diff(t,2)-c.diff(x,2)+2*b.diff(t)*c.diff(t)-2*b.diff(x)*c.diff(x)
        chart = factory((first,second,y,z), a,b,c)
        field = EinsteinEuler(chart,u,e,p).einstein_residual
        transverse = field[2,2]/chart.metric[2,2]-field[3,3]/chart.metric[3,3]
        pairs.append((f'{first},{second} polarization', sp.exp(2*a)*transverse/factor, wave))
        if is_null:
            qq = (4*a.diff(q)*b.diff(q)-2*(b.diff(q,2)+b.diff(q)**2+c.diff(q)**2)
                  -2*sp.pi*(e+p)*sp.exp(2*a+2*eta))
            pairs.append(('null focusing E_qq', field[0,0], qq))
    return verify('polarized Gowdy conformal and double-null', pairs)


def compare_ogre():
    """Independently construct 10 Einstein, 4 Euler and 1 number components."""
    try:
        import OGRePy as og
        from OGRePy.abc import t, x, y, z, mu, nu
    except ImportError as error:
        raise SystemExit('The --ogre option requires OGRePy==1.3.1.') from error

    coords = (t,x,y,z)
    a,b,c,v,rho,n = (og.func(name)(t,x) for name in ('a','b','c','v','rho','n'))
    k, lam = og.sym('k'), og.sym('Lambda')
    p = k**2*rho
    metric = sp.diag(-sp.exp(2*a),sp.exp(2*a),sp.exp(2*(b+c)),sp.exp(2*(b-c)))
    velocity = sp.exp(-a)*sp.Matrix([1,v,0,0])/sp.sqrt(1-v**2)
    model = EinsteinEuler(Chart(coords,metric), velocity, rho, p,
                          number_density=n, cosmological_constant=lam)
    chart = og.Coordinates(*coords)
    g = og.Metric(coords=chart,components=metric,symbol='g')
    u = og.Tensor(metric=g,coords=chart,indices=(1,),components=sp.Array(list(velocity)),symbol='u')
    stress = og.calc(formula=(rho+p)*(u(mu) @ u(nu))+p*g(mu,nu),symbol='T')
    stress.default_indices = (1,1)
    current = og.calc(formula=n*u(mu),symbol='J')
    current.default_indices = (1,)
    einstein = og.calc(formula=g.einstein(mu,nu)+lam*g(mu,nu)-8*sp.pi*stress(mu,nu))
    euler = og.calc(formula=og.CovariantD(mu) @ stress(mu,nu))
    number = og.calc(formula=og.CovariantD(mu) @ current(mu))
    h = einstein.components(coords=chart,indices=(-1,-1),warn=False)
    d = euler.components(coords=chart,indices=(1,),warn=False)
    j = number.components(coords=chart,indices=(),warn=False).reshape(1)[0]
    pairs = [(f'Einstein {i},{k}',model.einstein_residual[i,k],h[i,k])
             for i in range(4) for k in range(i,4)]
    pairs += [(f'Euler {i}',model.euler_residual[i],d[i]) for i in range(4)]
    pairs.append(('number',model.number_residual,j))
    # Expanding the independently generated expressions before comparison
    # preserves the canonicalization used by the original OGRePy check.
    pairs = [(label,sp.cancel(sp.expand(actual-expected)),0)
             for label,actual,expected in pairs]
    return verify('independent OGRePy backend', pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ogre',action='store_true',help='also compare with optional OGRePy 1.3.1')
    args = parser.parse_args()
    total = sum(check() for check in (check_spherical,check_schwarzschild,check_flrw,check_bianchi,check_gowdy))
    if args.ogre:
        total += compare_ogre()
    print(f'All {total} component comparisons passed.')
