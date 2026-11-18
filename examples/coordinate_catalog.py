"""Compute a small reference table. Run after installing the package.

    python examples/coordinate_catalog.py --output examples/coordinate_catalog.md

Without --output the Markdown is written to stdout.
"""
import argparse
from pathlib import Path

import sympy as sp

from einstein_euler.charts import (
    bianchi_i, ingoing_eddington_finkelstein, ingoing_painleve_gullstrand,
    schwarzschild, flrw_cosmic, flrw_conformal,
)
from einstein_euler.core import EinsteinEuler
from einstein_euler.output import components
from einstein_euler.spherical import polar_areal, spherical_advanced
from einstein_euler.gowdy import gowdy_conformal, gowdy_double_null


def check_equal(actual, expected):
    difference = sp.simplify(sp.together(actual - expected))
    if difference != 0:
        raise AssertionError(f"Unexpected symbolic difference: {difference}")


def equation(label, expression, names=None):
    return f"$${label} = {sp.latex(expression, symbol_names=names or {})}.$$"


def schwarzschild_section():
    mass, r = sp.symbols('M r', positive=True)
    theta, phi = sp.symbols('theta phi', real=True)
    energy, pressure, density = [sp.Function(name)(r) for name in ('e', 'p', 'n')]
    speed = sp.sqrt(2*mass/r)
    metric_factor = 1 - 2*mass/r

    # Compact expressions are checked after replacing every abbreviation by
    # its defining field. The mathematical notation in the output uses primes.
    w, f, e, p, n, e_r, p_r, n_r = sp.symbols('w f e p n e_r p_r n_r')
    expand = {w: speed, f: metric_factor, e: energy, p: pressure, n: density,
              e_r: energy.diff(r), p_r: pressure.diff(r), n_r: density.diff(r)}
    names = {e_r: "e'", p_r: "p'", n_r: "n'"}
    number = -w*(n_r + 3*n/(2*r))
    radial_euler = w**2*e_r + p_r + 3*w**2*(e+p)/(2*r)

    # All three velocities describe unit-energy radial infall from rest at
    # infinity, evaluated on the exterior overlap r>2M at fixed r.
    cases = [
        ('Schwarzschild', 't', schwarzschild, 1/metric_factor, -8*sp.pi*(e+p)*w/f),
        ('Ingoing Eddington–Finkelstein', 'v', ingoing_eddington_finkelstein,
         1/(1+speed), 8*sp.pi*((e+p)/(1+w) - p)),
        ('Ingoing Painlevé–Gullstrand', 'T', ingoing_painleve_gullstrand,
         1, -8*sp.pi*p*w),
    ]
    table = [
        '| Chart | Time component of velocity | Covariant Einstein residual |',
        '| --- | --- | --- |',
    ]
    for name, time_name, factory, u_time, mixed_einstein in cases:
        time = sp.Symbol(time_name, real=True)
        chart = factory((time, r, theta, phi), mass)
        model = EinsteinEuler(chart, (u_time, -speed, 0, 0), energy,
                              pressure, number_density=density)
        check_equal((model.velocity.T*chart.metric*model.velocity)[0], -1)
        values = components(model, include_zeros=True)
        check_equal(values['N'], number.xreplace(expand))
        check_equal(values['D[r]'], radial_euler.xreplace(expand))
        label = f'E[{time_name},r]'
        check_equal(values[label], mixed_einstein.xreplace(expand))
        compact_u = u_time if u_time == 1 else (
            1/f if factory is schwarzschild else 1/(1+w))
        table.append(f'| {name} | $u^{{{time_name}}}={sp.latex(compact_u)}$ | '
                     f'$E_{{{time_name}r}}={sp.latex(mixed_einstein)}$ |')
    paragraphs = [
        '## Schwarzschild exterior in three charts',
        r'Let $M>0$, $r>2M$, $0<\theta<\pi$, $w=\sqrt{2M/r}$ and $f=1-2M/r$. '
        r'The stationary fields $e(r),p(r),n(r)$ are the proper energy density, '
        r'pressure and number density. Primes denote $d/dr$. For radial free fall '
        r'from rest at infinity, $u^r=-w$ in all three charts.',
        r'The Schwarzschild metric has $G_{\mu\nu}=0$. Inserting matter tests the '
        r'coordinate dependence of the residuals on this fixed vacuum geometry. '
        r'With nonzero matter these fields generally fail the coupled equations.',
        '\n'.join(table),
        r'The scalar number divergence and the radial Euler component simplify to '
        r'the following pair in all three charts. The same radial coordinate is '
        r'used in each case, so the contravariant radial component is preserved.',
        equation('N', number, names),
        equation('D^r', radial_euler, names),
        'K. Martel and E. Poisson derive the coordinate systems in '
        '[Regular coordinate systems for Schwarzschild and other spherical spacetimes]'
        '(https://arxiv.org/abs/gr-qc/0001069).',
    ]
    return '\n\n'.join(paragraphs)


def bianchi_section():
    t, x, y, z = coords = sp.symbols('t x y z', real=True)
    scale = [sp.Function(s)(t) for s in ('a', 'b', 'c')]
    energy, pressure, density = [sp.Function(s)(t) for s in ('e', 'p', 'n')]
    model = EinsteinEuler(bianchi_i(coords, scale), (1, 0, 0, 0), energy,
                          pressure, number_density=density)
    values = components(model, include_zeros=True)
    H = sp.symbols('H_x H_y H_z')
    a_x, q_y, q_z, e, p, n, de, dn = sp.symbols('a_x Q_y Q_z e p n de dn')
    expand = {h: a.diff(t)/a for h, a in zip(H, scale)}
    expand.update({q_y: scale[1].diff(t, 2)/scale[1], q_z: scale[2].diff(t, 2)/scale[2],
                   a_x: scale[0], e: energy, p: pressure, n: density,
                   de: energy.diff(t), dn: density.diff(t)})
    hx, hy, hz = H
    selected = [
        ('E[t,t]', 'E_{tt}', hx*hy + hy*hz + hz*hx - 8*sp.pi*e),
        ('E[x,x]', 'E_{xx}', -a_x**2*(q_y + q_z + hy*hz + 8*sp.pi*p)),
        ('D[t]', 'D^t', de + (e+p)*sum(H)),
        ('N', 'N', dn + n*sum(H)),
    ]
    rendered = []
    for key, label, compact in selected:
        check_equal(values[key], compact.xreplace(expand))
        rendered.append(equation(label, compact, {de: r'\dot{e}', dn: r'\dot{n}'}))
    for coord in (x, y, z):
        check_equal(values[f'D[{coord}]'], 0)
    paragraphs = [
        '## Bianchi I in comoving Cartesian coordinates',
        r'Here $ds^2=-dt^2+a_x(t)^2dx^2+a_y(t)^2dy^2+a_z(t)^2dz^2$, '
        r'the homogeneous fluid has $u=\partial_t$, and '
        r'$H_i=\dot a_i/a_i$, $Q_i=\ddot a_i/a_i$. These are selected '
        r'components with arbitrary positive scale factors and time-dependent '
        r'functions $e,p,n$. Setting the residuals to zero gives the corresponding '
        r'field equations.',
        *rendered,
        r'The $yy$ and $zz$ equations follow by cyclic permutation of the spatial '
        r'indices. All three spatial Euler residuals vanish for these comoving data.',
    ]
    return '\n\n'.join(paragraphs)


def compact_fields(expr, fields):
    """Print field arguments once in the prose and use coordinate subscripts."""
    names = {field: sp.Symbol(field.func.__name__) for field in fields}
    for derivative in expr.atoms(sp.Derivative):
        if derivative.expr in names:
            indices = ''.join(str(x) for x in derivative.variables)
            names[derivative] = sp.Symbol(f'{derivative.expr.func.__name__}_{{{indices}}}')
    return expr.xreplace(names)


def flrw_section():
    t, eta, r, theta, phi = sp.symbols('t eta r theta phi', real=True)
    k = sp.Symbol('k', real=True)
    paragraphs = [
        '## FLRW in cosmic and conformal time',
        r'The fluid is comoving. The spatial slices have constant curvature '
        r'parameter $k$ and scale factor $a>0$. The spherical chart uses '
        r'$1-kr^2>0$. Take $dt=a\,d\eta$. Denote the rates by '
        r'$H=a_t/a$ and $\mathcal H=a_\eta/a$.',
    ]
    for time, factory in ((t, flrw_cosmic), (eta, flrw_conformal)):
        a = sp.Function('a', positive=True)(time)
        energy, pressure = (sp.Function(f)(time) for f in ('e','p'))
        cosmic = time == t
        chart = factory((time, r, theta, phi), a, k)
        model = EinsteinEuler(chart, (1 if cosmic else 1/a, 0, 0, 0), energy, pressure)
        rate = sp.Symbol('H' if cosmic else 'Hc')
        density_derivative = sp.Symbol('de')
        A, e, p = sp.symbols('a e p')
        fields = {rate: a.diff(time)/a, A: a, e: energy, p: pressure,
                  density_derivative: energy.diff(time)}
        time_tex = 't' if cosmic else r'\eta'
        metric_density = (3*(rate**2+k/A**2) - 8*sp.pi*e if cosmic
                          else 3*(rate**2+k) - 8*sp.pi*A**2*e)
        conservation = density_derivative+3*rate*(e+p)
        if not cosmic:
            conservation = conservation/A**2
        check_equal(model.einstein_residual[0,0], metric_density.xreplace(fields))
        check_equal(model.euler_residual[0], conservation.xreplace(fields))
        names = {rate: 'H' if cosmic else r'\mathcal H', density_derivative: f'e_{{{time_tex}}}'}
        paragraphs.extend([
            '### Cosmic time' if cosmic else '### Conformal time',
            equation(f'E_{{{time_tex}{time_tex}}}', metric_density, names),
            equation(f'D^{{{time_tex}}}', conservation, names),
        ])
    return '\n\n'.join(paragraphs)


def spherical_section():
    v, t, r, theta, phi = sp.symbols('v t r theta phi', real=True)
    A = sp.Function('A')(v,r)
    B, U = (sp.Function(f,positive=True)(v,r) for f in ('B','U'))
    e, p = (sp.Function(f)(v,r) for f in ('e','p'))
    ur = (A*B**2*U**2-1)/(2*B*U)
    chart = spherical_advanced((v,r,theta,phi), A, B)
    model = EinsteinEuler(chart, (U,ur,0,0), e, p)
    rr = 2*B.diff(r)/(r*B)-8*sp.pi*(e+p)*B**2*U**2
    check_equal(model.einstein_residual[1,1], rr)
    radial_constraint = equation('E_{rr}', compact_fields(rr, (B,U,e,p)))

    alpha, X = (sp.Function(f,positive=True)(t,r) for f in ('alpha','X'))
    e, p = (sp.Function(f)(t,r) for f in ('e','p'))
    chart = polar_areal((t,r,theta,phi), alpha, X)
    model = EinsteinEuler(chart, (1/alpha,0,0,0), e, p)
    m = r*(1-1/X**2)/2
    m_r = sp.Symbol('m_r')
    tt = alpha**2*(2*m_r/r**2-8*sp.pi*e)
    check_equal(model.einstein_residual[0,0], tt.xreplace({m_r: m.diff(r)}))
    paragraphs = [
        '## Dynamical spherical metrics in areal radius',
        '### Advanced coordinates',
        r'For $ds^2=-AB^2dv^2+2B\,dv\,dr+r^2d\Omega^2$, the fields depend '
        r'on $(v,r)$ and $B>0$. Choose $U=u^v>0$, which fixes '
        r'$u^r=(AB^2U^2-1)/(2BU)$. A radial constraint is',
        radial_constraint,
        '### Polar–areal coordinates',
        r'Let $ds^2=-\alpha^2dt^2+X^2dr^2+r^2d\Omega^2$ with '
        r'$\alpha(t,r),X(t,r)>0$. For fluid at rest relative to the slices, '
        r'$u=\alpha^{-1}\partial_t$. Define $m=r(1-X^{-2})/2$. '
        r'The time-time residual gives the mass constraint $m_r=4\pi r^2 e$.',
        equation('E_{tt}', compact_fields(tt,(alpha,e))),
    ]
    return '\n\n'.join(paragraphs)


def gowdy_section():
    t, x, q, s, y, z = sp.symbols('t x q s y z', real=True)
    paragraphs = [
        '## Polarized Gowdy in conformal and double-null coordinates',
        r'The transverse metric is $e^{2b}(e^{2c}dy^2+e^{-2c}dz^2)$. '
        r'The fields $a,b,c,e,p$ depend on the two longitudinal coordinates. '
        r'Define $P=E_{yy}/g_{yy}-E_{zz}/g_{zz}$. '
        r'Isotropic pressure cancels from this difference for longitudinal flow.',
    ]
    for is_null in (False,True):
        first, second = (q,s) if is_null else (t,x)
        a,b,c,e,p,eta = (sp.Function(f)(first,second) for f in ('a','b','c','e','p','eta'))
        if is_null:
            factory = gowdy_double_null
            u = (sp.exp(-a-eta),sp.exp(-a+eta),0,0)
            factor = 8
            wave = c.diff(q,s)+b.diff(q)*c.diff(s)+b.diff(s)*c.diff(q)
        else:
            factory = gowdy_conformal
            # A velocity along x has no transverse components. Choosing the
            # comoving case here gives the same pressure-free difference.
            u = (sp.exp(-a),0,0,0)
            factor = 2
            wave = c.diff(t,2)-c.diff(x,2)+2*b.diff(t)*c.diff(t)-2*b.diff(x)*c.diff(x)
        chart = factory((first,second,y,z), a,b,c)
        field = EinsteinEuler(chart,u,e,p).einstein_residual
        transverse = field[2,2]/chart.metric[2,2]-field[3,3]/chart.metric[3,3]
        check_equal(sp.exp(2*a)*transverse/factor, wave)
        paragraphs.extend([
            '### Double-null coordinates' if is_null else '### Conformal coordinates',
            (r'Take $q=t-x$, $s=t+x$, so $g_{qs}=-e^{2a}/2$. '
             r'For rapidity $\eta(q,s)$ take $u^q=e^{-a-\eta}$ and $u^s=e^{-a+\eta}$.'
             if is_null else r'The longitudinal metric is $e^{2a}(-dt^2+dx^2)$.'),
            equation(r'\frac{e^{2a}}{'+str(factor)+'}P', compact_fields(wave, (b,c))),
        ])
        if is_null:
            rr = (4*a.diff(q)*b.diff(q)-2*(b.diff(q,2)+b.diff(q)**2+c.diff(q)**2)
                  -2*sp.pi*(e+p)*sp.exp(2*a+2*eta))
            check_equal(field[0,0], rr)
            paragraphs.extend([
                'The null focusing constraint couples longitudinal fluid motion to curvature.',
                equation('E_{qq}', compact_fields(rr,(a,b,c,e,p,eta))),
            ])
    paragraphs.append('The conformal metric and polarization equation appear in '
                      'Barnes, LeFloch, Schmidt and Stewart, §3, equations (3.1) and (3.16). '
                      '[Journal article](https://doi.org/10.1088/0264-9381/21/22/003)')
    return '\n\n'.join(paragraphs)


def build_catalog():
    header = (
        '# Selected Einstein–Euler components\n\n'
        r'These formulas use signature $(-,+,+,+)$, $G=c=1$ and $\Lambda=0$. '
        r'$E_{\mu\nu}=G_{\mu\nu}-8\pi T_{\mu\nu}$, '
        r'$D^\nu=\nabla_\mu T^{\mu\nu}$ and $N=\nabla_\mu(n\,u^\mu)$.' '\n\n'
        'The accompanying script computes the components and verifies each displayed '
        'residual against its compact form by exact symbolic subtraction.'
    )
    return '\n\n'.join((header, spherical_section(), schwarzschild_section(), flrw_section(),
                         bianchi_section(), gowdy_section())) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write Markdown to this path')
    output = parser.parse_args().output
    content = build_catalog()
    if output:
        output.write_text(content, encoding='utf-8')
    else:
        print(content, end='')
