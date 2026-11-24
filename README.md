# Einstein–Euler in local coordinates

This Python package uses SymPy to derive explicit component equations for six relativistic fluid models on four-dimensional metrics. It extends the original Einstein–Euler notebook workflow and retains the existing perfect-fluid interface. Given the metric, a normalized four-velocity, the total energy density in the fluid rest frame, and the pressure, it returns the left-hand side of each field equation in the chosen coordinates. You can also supply a coordinate transformation to express the same metric and fluid in a second chart and recompute the equations there. To obtain a particular solution, specify an equation of state, impose suitable initial or boundary conditions, and solve the resulting system.

## Fluid models: one implementation file

All six models live in [`einstein_euler/fluids.py`](einstein_euler/fluids.py). Start with shared fields, then select a constitutive law. The metric, connection, velocity derivatives and shear are reused.

| Model method on `Fluid` | Additional inputs | Current / extra equation |
| --- | --- | --- |
| `perfect()` | none | Optional `n*u` |
| `eckart(...)` | `eta`, `zeta`, `conductivity`, `temperature` | `n*u`; supply positive `n` |
| `landau_lifshitz(...)` | `eta`, `zeta`, `conductivity`, `temperature`, `chemical_potential` | Full diffusive number current |
| `israel_stewart(...)` | `bulk_pressure`, `tau_bulk`, `zeta`, `nonlinear` | Optional `n*u`; independent bulk relaxation equation |
| `bdnk(...)` | `eta`, `zeta`, `tau_energy`, `tau_pressure`, `tau_heat`, `conductivity`, thermodynamic fields | Charged 2022 formulation with `n*u`, `n>0` |
| `lichnerowicz(...)` | `rest_mass_density`, constant `bulk_coefficient`, constant `shear_coefficient` | Rest-mass conservation; optional separate number current |

The BDNK implementation is the particular charged closure in Bemfica–Disconzi–Noronha (2022), Eqs. (9)–(12). The original OGRePy notebook's general first-order frame coefficients are not interchangeable with this specialization. Israel–Stewart here is bulk-only. Lichnerowicz's projected symmetric derivative is not trace-free; the code does not silently replace it with the usual shear tensor.

```python
import sympy as sp
from einstein_euler import Fluid, components
from einstein_euler.charts import flrw_cosmic

t, r, theta, phi = coords = sp.symbols("t r theta phi", positive=True)
a = sp.Function("a", positive=True)(t)
rho, p, n, Pi = [sp.Function(s)(t) for s in ("rho", "p", "n", "Pi")]
chart = flrw_cosmic(coords, a)
flow = Fluid(chart, (1, 0, 0, 0), rho, p, number_density=n)
model = flow.israel_stewart(Pi, tau_bulk=sp.Symbol("tau_Pi", positive=True),
                            zeta=sp.Symbol("zeta", positive=True))
print(chart.metric)                    # g_mu_nu matrix
print(model.stress_contravariant)      # T^{mu nu} matrix
print(model.conservation)              # all four components of nabla_mu T^{mu nu}
print(model.number_residual)           # divergence of the actual full current
print(model.extra_equations)           # includes bulk_relaxation
print(model.einstein_residual())       # G_mu_nu - 8*pi*T_mu_nu
print(components(model, include_geometry=False))
```

The new [`fluid_models.ipynb`](examples/fluid_models.ipynb) contains the geometry catalog, matrices and executed fluid benchmarks. Only three files are new: this model module, that notebook, and `tests/test_fluids.py`; existing chart/export files are extended. The original coordinate notebook remains available.

## Getting started

Run the following commands from the repository root, where `pyproject.toml` is located. The package requires Python 3.10 or later and SymPy 1.14 or later in the 1.x series. The symbolic calculations were tested with Python 3.12 and SymPy 1.14.0.

```console
python -m pip install .
python -m unittest discover -s tests -v
```

The original [worked notebook](examples/coordinate_walkthrough.ipynb) derives a Gowdy constraint in double-null coordinates, compares the nonzero residuals of a dust flow in two charts, and checks the same radiation-dominated universe in cosmic and conformal time. The notebook includes its outputs. To rerun the notebooks, install the optional dependencies with `python -m pip install ".[notebook]"` and open JupyterLab. The package and its unit tests require only SymPy at runtime.

The [component catalog](examples/coordinate_catalog.md) lists selected equations in each chart. The first script below regenerates the catalog. The second prints the double-null Gowdy equations.

```console
python examples/coordinate_catalog.py
python examples/gowdy_null.py
```

## Energy conservation in a Bianchi I spacetime

Take three independent positive scale factors and a comoving perfect fluid with the linear equation of state $p=w\epsilon$. The example prints the energy conservation equation and exports the time-time Einstein residual as LaTeX.

```python
import sympy as sp
from einstein_euler import EinsteinEuler, components
from einstein_euler.charts import bianchi_i

t, x, y, z = coords = sp.symbols("t x y z", real=True)
ax, ay, az = [sp.Function(name, positive=True)(t) for name in ("a_x", "a_y", "a_z")]
epsilon = sp.Function("epsilon")(t)
w = sp.Symbol("w", real=True)
g = bianchi_i(coords, (ax, ay, az))
fluid = EinsteinEuler(g, (1, 0, 0, 0), epsilon, w * epsilon)
energy_equation = sp.Eq(fluid.euler_residual[0], 0, evaluate=False)
print(energy_equation)
all_rows = components(fluid, include_zeros=True)
print(sp.latex(all_rows["E[t,t]"]))
```

Writing $H_i=\dot a_i/a_i$ for the directional expansion rates, the time component is $\dot\epsilon+(\epsilon+p)(H_x+H_y+H_z)=0$. To leave the equation of state unspecified, pass `sp.Function("P")(epsilon)` as the pressure.

## Built-in metrics and coordinates

Each constructor takes the four coordinate symbols in the order shown. Supply its metric functions as SymPy expressions, for example `sp.Function("a")(t)` for $a(t)$. Choose positive scale factors, coordinate ranges, and a time orientation appropriate to the problem.

| Geometry or metric family | Coordinates in order | Constructors |
| --- | --- | --- |
| Dynamical spherical symmetry | Advanced Eddington–Finkelstein (EF) $(v,r,\theta,\phi)$ and polar–areal $(t,r,\theta,\phi)$ | `spherical.spherical_advanced(coords,A,B)`, `spherical.polar_areal(coords,lapse,radial_scale)` |
| Schwarzschild spacetime | Standard $(t,r,\theta,\phi)$, ingoing EF $(v,r,\theta,\phi)$, and ingoing Painlevé–Gullstrand (PG) $(T,r,\theta,\phi)$ | `charts.schwarzschild(coords,M)`, `charts.ingoing_eddington_finkelstein(coords,M)`, `charts.ingoing_painleve_gullstrand(coords,M)` |
| Friedmann–Lemaître–Robertson–Walker (FLRW) | Cosmic time $(t,r,\theta,\phi)$ and conformal time $(\eta,r,\theta,\phi)$ | `charts.flrw_cosmic(coords,a,k)`, `charts.flrw_conformal(coords,A,k)`, where $A(\eta)=a(t(\eta))=dt/d\eta$ |
| Kerr | Boyer–Lindquist $(t,r,\theta,\phi)$ | `charts.kerr_boyer_lindquist(coords,M,a_K)` |
| Flat benchmark charts | Cartesian $(t,x,y,z)$; Bjorken/Milne $(\tau,x,y,\xi)$ | `charts.minkowski(coords)`, `charts.milne(coords)` |
| Diagonal Bianchi I | Comoving Cartesian $(t,x,y,z)$ | `charts.bianchi_i(coords,(a_x,a_y,a_z))` |
| Polarized Gowdy | Longitudinal conformal $(t,x,y,z)$ and double-null $(q,s,y,z)$, with $q=t-x$ and $s=t+x$ | `gowdy.gowdy_conformal(coords,a,b,c)`, `gowdy.gowdy_double_null(coords,a,b,c)` |

`charts.geometry_catalog()` groups the eleven thesis charts and two additional flat benchmark charts. Every chart exposes `.metric`, `.inverse_metric`, `.christoffel`, `.ricci` and `.einstein`; curvature is evaluated lazily.

All modules in the table belong to `einstein_euler`. The constructor `spherical_advanced` accepts arbitrary metric functions $A(v,r),B(v,r)$. Setting $A=1-2M/r, B=1$ recovers the Schwarzschild metric in ingoing EF coordinates. A general time-dependent pair $A,B$ requires a coordinate transformation appropriate to that geometry.

## Custom coordinates, metrics, and fluids

- **Change coordinates (existing perfect-fluid interface).** Express the old coordinates as functions of the new ones, $x=X(q)$. Construct `change = CoordinateChange(old_coords, new_coords, old_as_new)` and call `new_model = change.transform(model)`. With $J^\mu{}_i=\partial_i X^\mu$, the transformation gives $g'=J^\top(g\circ X)J$, $u'=J^{-1}(u\circ X)$, and $\epsilon'=\epsilon\circ X$. Pressure and particle number density also transform as scalars. To compare individual results across charts, use `change.covariant_2`, `change.contravariant_vector`, or `change.scalar` according to the tensor type.
- **Specify a metric.** Pass the covariant matrix $g_{\mu\nu}$ to `Chart(coords, metric)`. The metric and fluid fields may depend on all four coordinates. For $3+1$ data, import `adm_chart` from `einstein_euler.adm` and call `adm_chart(coords, lapse, shift, spatial_metric)` to obtain a four-dimensional chart. Supply the contravariant shift components $\beta^i$.
- **Specify the fluid.** Call `EinsteinEuler(chart, velocity, energy_density, pressure, number_density=n, cosmological_constant=L, coupling=kappa)` with contravariant velocity components. By default the constructor checks $g(u,u)=-1$. If normalization relies on additional symbolic relations, verify it independently before setting `assume_normalized=True`. The signature is $(-,+,+,+)$, with defaults $\Lambda=0$ and $\kappa=8\pi$.
- **Extract components.** `chart.christoffel[i,j,k]` returns $\Gamma^i{}_{jk}$. Both `chart.ricci[i,j]` and `chart.einstein[i,j]` carry two lower indices. On the fluid model, `einstein_residual[i,j]` gives $G_{ij}+\Lambda g_{ij}-\kappa T_{ij}$, `euler_residual[j]` gives $\nabla_i T^{ij}$, and the optional `number_residual` gives $\nabla_i(nu^i)$. Use `components(model, include_zeros=True)` for the 10 independent entries of the symmetric Einstein residual, the four stress-energy divergence components, and the particle number residual if $n$ was supplied. By default, the output omits entries that simplify to zero. Use `sp.latex` to export any expression.
- **Choose a common domain.** Compare expressions on the overlap where the coordinate transformation is smooth and invertible. The built-in transformations from static Schwarzschild time to ingoing EF and PG time use the exterior branch $M>0,\ r>2M$. The direct EF and PG metric expressions extend across the future horizon. The spherical FLRW chart assumes $1-kr^2>0$. For a custom chart, check the signature, local invertibility of any coordinate map, and time orientation on the intended domain.

## Verification and references

The tests compare two calculations component by component. The first derives tensors in the original chart and transforms their components. The second computes them directly from the new metric and fluid. The results must agree even on data that give nonzero equation residuals. Benchmarks include an exact spatially flat FLRW radiation solution, an exact anisotropic Bianchi I stiff-fluid solution, the Schwarzschild vacuum, the general FLRW Friedmann equations, and published Gowdy components. The examples that place a fluid on a fixed Schwarzschild background test the transformation of residuals.

The optional [OGRePy comparison](examples/compare_ogre.py) independently constructs $G_{\mu\nu}+\Lambda g_{\mu\nu}-8\pi T_{\mu\nu}$, $\nabla_\mu T^{\mu\nu}$, and $\nabla_\mu(nu^\mu)$ in a Gowdy chart using the original project's tensor operations. To run it, install OGRePy 1.3.1 in the same environment and execute `python examples/compare_ogre.py`.

- Burtscher and LeFloch derive the equations in generalized Eddington–Finkelstein coordinates for dynamical spherically symmetric spacetimes. [Paper](https://arxiv.org/abs/1411.3008)
- Neilsen and Choptuik formulate relativistic fluid dynamics in polar–areal coordinates. [Paper](https://doi.org/10.1088/0264-9381/17/4/302)
- Martel and Poisson derive the transformations from the Schwarzschild exterior chart to ingoing EF and PG coordinates. [Paper](https://arxiv.org/abs/gr-qc/0001069)
- Barnes, LeFloch, Schmidt, and Stewart give the polarized Gowdy metric and its component equations in (3.1) and (3.9)–(3.19). This package derives the double-null components using $q=t-x, s=t+x$. [Paper](https://doi.org/10.1088/0264-9381/21/22/003)
- David Tong derives the fluid conservation and Friedmann equations in cosmic time in §4.6, equations (4.211)–(4.213). [Lecture notes](https://www.damtp.cam.ac.uk/user/tong/gr/grhtml/S4.html)


## Executed viscous benchmarks and scope

The new notebook prints explicit matrices and conservation residuals and runs the regression checks. The tests compare calculated components with formulas entered independently from the references below. A zero **comparison residual** means two formulas agree; it does not mean arbitrary chosen fluid fields solve the coupled Einstein equations.

| Geometry × model | What is checked | Independent reference |
| --- | --- | --- |
| FLRW × perfect | Friedmann components, energy and number conservation | [Tong, GR notes §4.6](https://www.damtp.cam.ac.uk/user/tong/gr/grhtml/S4.html) |
| Milne × Eckart / Landau–Lifshitz, shear-only | Transverse/longitudinal stresses, Bjorken energy equation, exact temperature solution | [Okamoto–Nonaka (2017), Eqs. (46)–(48)](https://doi.org/10.1140/epjc/s10052-017-4944-0) |
| Milne × bulk Israel–Stewart | Energy/current divergence and exact exponential-integral relaxation solution at `nonlinear=0` | [Okamoto–Nonaka, Eqs. (49)–(50)](https://doi.org/10.1140/epjc/s10052-017-4944-0) |
| Flat FLRW × charged BDNK specialization | Density/pressure corrections and Einstein equations through the restricted chi-coefficient mapping | [Bemfica et al. (2023), Eqs. (3), (5)–(7)](https://arxiv.org/abs/2210.13372) |
| Bianchi I × modified Lichnerowicz | Directional pressures, Einstein components and energy conservation | [Montani–Venanzi (2017), Eqs. (14)–(18), (22)](https://arxiv.org/abs/1609.09461) |
| Inhomogeneous flat spacetime | Nonzero Eckart heat flux, Landau diffusion and BDNK conductivity | Internal manufactured-field checks, not published physical solutions |

Conventions matter. We use signature `(-,+,+,+)` and default Einstein coupling `8*pi`. For papers using `8*pi*G=1`, tests explicitly choose coupling `1`. The BDNK cosmology comparison uses `chi1=chi2=tau_energy*(rho+p)`, `chi3=tau_pressure*(rho+p)`, and `chi4=tau_pressure*(rho+p)-zeta`; it does not cover every uncharged frame in that paper. For Montani–Venanzi, our `shear_coefficient=eta` and `bulk_coefficient=zeta-2*eta/3`, not `zeta`.

Okamoto–Nonaka's sentence next to Eq. (49) prints a positive bulk Navier–Stokes target, but their Eq. (50) differentiates to `tau_R*Pi' + Pi = -zeta/tau`. The tests use and explicitly check the latter formula, including the initial value. The nonzero quadratic relaxation coefficient is checked separately as an internal reduction.

The homogeneous benchmarks do not exercise heat transport or diffusion; the inhomogeneous tests supply that missing coverage. Passing these tests is not a proof of general causality, well-posedness, or stability. No EOS, initial-value PDE solution, or admissible transport parameter regime is chosen automatically. Schwarzschild and Kerr with nonzero matter are prescribed-background/test-fluid calculations; their Einstein residuals need not vanish.

The new `FluidEquations` exposes `stress_contravariant`, `stress_covariant`, `stress_mixed`, `current`, `conservation`, `number_residual`, `extra_equations`, and the **method** `einstein_residual(...)`. The original `EinsteinEuler.einstein_residual` remains a **property**. `components(...)` supports both; its default includes geometry, while `include_geometry=False` avoids curvature work. A Lichnerowicz rest-mass current is labeled `Mass` in component exports.

`CoordinateChange.transform(...)` remains restricted to the original perfect-fluid class. For a viscous calculation, transform the metric, normalized velocity, thermodynamic scalars and transport fields, then rebuild the same constitutive law. Do not reinterpret a hydrodynamic frame choice as a spacetime coordinate transformation. Unrestricted symbolic Kerr viscous expansions can be expensive; request only the components needed for a specified physical flow.

Verification recorded on 2026-11-24: Python 3.12.14, SymPy 1.14.0; all **50** repository tests passed. All **10** code cells in the new notebook were actually executed, including **24** selected regression tests. The workspace disallows socket-bound kernels, so the saved outputs were produced by sequential in-process IPython execution; the notebook remains a standard Jupyter notebook.

Kerr checks include the arbitrary-parameter inverse and Schwarzschild limit, plus exact Ricci/Einstein zero tensors for `M=1, a=1/2` after a regular half-angle rechart. That test uses a scoped algebraic factoring reducer to avoid costly trigonometric simplification. It verifies a selected nonzero-spin case, not all Kerr fluid combinations.
