# Relativistic fluids in local coordinates

A small SymPy library for explicit metric, curvature, stress-energy, and conservation-law components. It implements six fluid models and thirteen coordinate presets. The calculations return equation residuals; obtaining a solution also requires an equation of state, constitutive parameters, and suitable data.

## Project map

| Location | Purpose |
| --- | --- |
| [`einstein_euler/`](einstein_euler/) | Reusable calculation library. `core.py` handles tensors, `fluids.py` contains all six fluid models, and `charts.py` catalogs the metrics. Small spherical, Gowdy, ADM, transformation, and export modules retain their existing interfaces. |
| [`examples/`](examples/) | Three notebooks with formulas, assumptions, references, and saved outputs. |
| [`tests/`](tests/) | Unit tests and one additional component-check script, including an optional OGRePy comparison. |
| [`pyproject.toml`](pyproject.toml) | Package installation and dependencies. |

Choose a notebook by task:

| Notebook | What it contains |
| --- | --- |
| [`perfect_fluid.ipynb`](examples/perfect_fluid.ipynb) | All thirteen charts: metric matrices, Einstein tensors, perfect-fluid stress components, and covariant divergences. Existing formulas are collected with their provenance; the general radial Schwarzschild and Kerr calculations have executable exact checks. |
| [`fluid_models.ipynb`](examples/fluid_models.ipynb) | Six constitutive models, the geometry catalog, and selected perfect/viscous benchmarks against published equations. |
| [`coordinate_walkthrough.ipynb`](examples/coordinate_walkthrough.ipynb) | How to change coordinates: a Gowdy constraint, Schwarzschild dust residuals, and an exact FLRW radiation solution. |

## Install and run

From the repository root, using Python 3.10 or later:

```console
python -m pip install -e ".[notebook]"
python -m unittest discover -s tests -v
python tests/check_components.py
jupyter lab
```

The library and ordinary tests require only SymPy 1.14–1.x. The notebook extra installs Jupyter tools. Run each notebook from the repository root or `examples/`, in the environment where the package is installed.

## One calculation

```python
import sympy as sp
from einstein_euler import Fluid
from einstein_euler.charts import flrw_cosmic

t, r, theta, phi = coords = sp.symbols("t r theta phi", real=True)
a = sp.Function("a", positive=True)(t)
rho, p, n = [sp.Function(name)(t) for name in ("rho", "p", "n")]
chart = flrw_cosmic(coords, a)
flow = Fluid(chart, (1, 0, 0, 0), rho, p, number_density=n)
model = flow.perfect()

print(chart.metric)                  # g_{mu nu}, in coordinate order
print(chart.einstein)                # G_{mu nu}
print(model.stress_contravariant)    # T^{mu nu}
print(model.conservation)            # four components of nabla_mu T^{mu nu}
print(model.number_residual)         # nabla_mu J^mu
print(model.einstein_residual())     # G_{mu nu} - 8*pi*T_{mu nu}
```

Replace `flow.perfect()` with another constitutive law while keeping the same metric and fluid fields. Request only the components needed: symbolic expressions, especially in Kerr, can become large.

## Fluid models

All models are in [`fluids.py`](einstein_euler/fluids.py). Supply the four contravariant velocity components, thermodynamic energy density `rho`, pressure `p`, and number density when required.

| Method on `Fluid` | Additional inputs and scope |
| --- | --- |
| `perfect()` | Ideal fluid; optional conserved current `n*u`. |
| `eckart(...)` | `eta`, `zeta`, `conductivity`, `temperature`; particle frame with positive `n`. |
| `landau_lifshitz(...)` | Viscosities, conductivity, temperature, chemical potential; includes the full diffusive number current. |
| `israel_stewart(...)` | Independent `bulk_pressure`, `tau_bulk`, `zeta`, and optional `nonlinear`; bulk-only relaxation model. |
| `bdnk(...)` | Viscosities, `tau_energy`, `tau_pressure`, `tau_heat`, conductivity, and thermodynamic fields; the charged Bemfica–Disconzi–Noronha closure, with `n>0`. |
| `lichnerowicz(...)` | `rest_mass_density` and constant `bulk_coefficient`, `shear_coefficient`; differentiates enthalpy-weighted velocity. |

For BDNK, `rho` is the equilibrium thermodynamic density; the actual contraction of the stress tensor with the velocity includes a derivative correction. The Lichnerowicz projected symmetric derivative is not trace-free. Model definitions, coefficient conventions, and benchmark restrictions are explained in the fluid-model notebook and [`test_fluids.py`](tests/test_fluids.py).

## Geometry and flow assumptions

A metric constructor does not fix the fluid velocity. The perfect-fluid catalog uses the following explicitly stated choices:

| Geometry / metric family | Charts | Flow in the catalog |
| --- | --- | --- |
| Dynamical spherical symmetry | General advanced EF; polar–areal | Normalized radial flow with arbitrary longitudinal fields. |
| Schwarzschild | Static; ingoing EF; ingoing Painlevé–Gullstrand | Arbitrary normalized radial velocity `V=u^r`, with density, pressure, number density, and `V` depending on time and radius. No geodesic or free-fall condition is imposed. |
| FLRW | Cosmic time; conformal time | Homogeneous comoving fluid. |
| Bianchi I | Diagonal Cartesian | Homogeneous comoving fluid with three independent scale factors. |
| Polarized Gowdy | Conformal; double-null | Longitudinal flow; no transverse velocity. |
| Kerr | Boyer–Lindquist | Time-dependent axisymmetric fields and all four velocity components, subject to normalization; stationary circular flow is a separate benchmark. |
| Flat spacetime | Minkowski Cartesian; Bjorken/Milne | Coordinate-rest fluid; Milne fields depend only on proper time. |

These are eleven thesis charts plus two flat benchmarks. `charts.geometry_catalog()` lists their constructors. Every chart exposes `metric`, `inverse_metric`, `christoffel`, `ricci`, and `einstein`. Curvature is computed lazily. For an additional metric, pass its covariant matrix to `Chart(coords, metric)`; `adm.adm_chart(...)` accepts lapse, contravariant shift, and spatial metric.

Nonzero matter on a prescribed Schwarzschild or Kerr metric is a test-fluid calculation. A zero **comparison difference** verifies two expressions agree; it does not show arbitrary fields solve the fluid equations or the coupled Einstein equations. The Schwarzschild comparison starts on the common exterior domain, `r>2*M`; `E=sqrt(1-2*M/r+V**2)` is a varying field determined by normalization, not a prescribed constant energy. The separate coordinate-walkthrough notebook retains a pressureless free-fall example as a special-case transformation check.

## Conventions and transformations

We use signature `(-,+,+,+)`, `c=G=1`, default coupling `8*pi`, and default cosmological constant zero. The velocity must obey `g(u,u)=-1`; `assume_normalized=True` declares an externally imposed constraint and is not a normalization proof.

`chart.ricci` and `chart.einstein` have two lower indices. `model.conservation` has one upper index. `FluidEquations.einstein_residual()` is a **method**; the original perfect-fluid `EinsteinEuler.einstein_residual` remains a **property**. `components(model, include_zeros=True)` supports both interfaces; `include_geometry=False` skips curvature. Use `sp.latex(expression)` to export a result.

`CoordinateChange(old_coords, new_coords, old_as_new)` specifies the old coordinates as functions of the new ones. Its `transform(...)` helper accepts the original `EinsteinEuler` class. For viscous models, transform the metric, velocity, and all thermodynamic/transport fields, then rebuild the constitutive law. Compare on a common domain where the coordinate transformation is smooth and invertible. A hydrodynamic frame change is a different operation from changing spacetime coordinates.

## Verification and references

The unit tests cover tensor identities, coordinate covariance, known solutions, and independently entered component formulas. [`check_components.py`](tests/check_components.py) preserves the compact-form checks previously distributed among example scripts. The notebooks retain their stated assumptions and distinguish published comparisons from internal manufactured-field checks.

| Comparison | Reference |
| --- | --- |
| Spherical EF components | [Burtscher–LeFloch, Eqs. (2.1), (2.4), (2.14)–(2.15)](https://arxiv.org/abs/1411.3008) |
| Polar–areal fluid equations | [Neilsen–Choptuik (2000)](https://doi.org/10.1088/0264-9381/17/4/302) |
| Schwarzschild coordinate changes | [Martel–Poisson, Sec. II](https://arxiv.org/abs/gr-qc/0001069); general radial fluid components are derived directly in the notebook. |
| FLRW Friedmann and energy equations | [Tong, GR notes, Sec. 4.6](https://www.damtp.cam.ac.uk/user/tong/gr/grhtml/S4.html) |
| Polarized Gowdy components | [Barnes et al., Eqs. (3.9)–(3.19)](https://doi.org/10.1088/0264-9381/21/22/003) |
| Kerr stationary circular Euler balance | [Straub et al. (2012), Eq. (11)](https://arxiv.org/abs/1203.2618) |
| Milne shear and bulk-relaxation benchmarks | [Okamoto–Nonaka (2017), Eqs. (46)–(50)](https://doi.org/10.1140/epjc/s10052-017-4944-0) |
| FLRW BDNK specialization | [Bemfica et al. (2023), Eqs. (3), (5)–(7)](https://arxiv.org/abs/2210.13372) |
| Bianchi I modified Lichnerowicz | [Montani–Venanzi (2017), Eqs. (14)–(18), (22)](https://arxiv.org/abs/1609.09461) |

The Schwarzschild notebook checks normalization, stress components, curvature, covariant divergences, and coordinate covariance without imposing the fluid equations. The Kerr notebook checks the connection coefficients underlying all four mixed conservation balances for symbolic mass and spin; it also verifies the stationary circular reduction. Its normalization constraint is stated separately. The curvature unit test checks a selected nonzero-spin case (`M=1`, `a=1/2`), rather than claiming a new general Kerr vacuum proof.

For the viscous comparisons, the BDNK cosmology mapping is restricted to `chi1=chi2=tau_energy*(rho+p)`, `chi3=tau_pressure*(rho+p)`, and `chi4=tau_pressure*(rho+p)-zeta`. Montani–Venanzi's coefficients map to `shear_coefficient=eta`, `bulk_coefficient=zeta-2*eta/3`. The Okamoto–Nonaka bulk benchmark follows the sign obtained by differentiating their Eq. (50), `tau_R*Pi' + Pi = -zeta/tau`. The BDNK reference absorbs the Einstein coupling into its matter variables; Montani–Venanzi retain a coupling parameter, which our comparison sets to `1`. Inhomogeneous internal checks exercise heat flux and diffusion absent from the homogeneous benchmarks.

The optional original-backend comparison requires OGRePy 1.3.1:

```console
python -m pip install OGRePy==1.3.1
python tests/check_components.py --ogre
```

Symbolic checks support subsequent analysis and numerical implementation. They do not prove well-posedness, causality, numerical convergence, or solve a general initial-value problem.
