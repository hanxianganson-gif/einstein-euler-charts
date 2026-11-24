"""Six relativistic fluid constitutive models in signature (-,+,+,+).

The metric and normalized velocity are shared; each model supplies its actual
stress tensor, conserved current, and any extra evolution equations. All
returned equations are residuals, to be set to zero. No equation of state,
Einstein solution, transport inequalities, or well-posedness is inferred.

References: Eckart (1940); Kovtun, arXiv:1907.08191, Sec. 2.2;
Bemfica--Disconzi--Noronha, arXiv:1901.06701, Eqs. (1)--(3), and
arXiv:2009.11388, Eqs. (9)--(12); Disconzi, arXiv:1310.1954.
"""
from dataclasses import KW_ONLY, dataclass, field
from functools import cached_property

import sympy as sp

from .core import Chart, EinsteinEuler, _reduce


def _scalar(value, name):
    if value is None:
        raise ValueError(f"{name} must be supplied")
    value = sp.sympify(value)
    if not isinstance(value, sp.Expr) or value.is_commutative is not True:
        raise TypeError(f"{name} must be a scalar expression")
    return value


def divergence_vector(chart, vector):
    """Return the scalar covariant divergence of an upper-index vector."""
    vector = sp.ImmutableMatrix(vector)
    if vector.shape != (4, 1):
        raise ValueError("vector must be a four-component column")
    return _reduce(sum(vector[i].diff(x) + chart._connection_trace[i]*vector[i]
                       for i, x in enumerate(chart.coords)))


def divergence_tensor(chart, tensor):
    """Return the four components of nabla_mu T^{mu nu}."""
    tensor = sp.ImmutableMatrix(tensor)
    if tensor.shape != (4, 4):
        raise ValueError("tensor must have shape (4, 4) and two upper indices")
    gamma, trace = chart.christoffel, chart._connection_trace
    return sp.ImmutableMatrix([
        _reduce(sum(tensor[i, j].diff(chart.coords[i]) + trace[i]*tensor[i, j]
                    for i in range(4))
                + sum(gamma[j, i, k]*tensor[i, k]
                      for i in range(4) for k in range(4)))
        for j in range(4)
    ])


@dataclass(frozen=True, eq=False)
class FluidEquations:
    """A constitutive model and its component residuals.

    ``current`` has upper indices, or is None if no current was supplied.
    ``number_residual`` is a legacy-compatible alias for the divergence of
    that full current. Check ``current_kind``: Lichnerowicz uses a rest-mass
    current when no number density is supplied. Mixed stress indices are
    T^mu_nu, with the first index up. Curvature is computed only on request.
    """
    fluid: "Fluid"
    stress_contravariant: sp.ImmutableMatrix
    current: sp.ImmutableMatrix | None = None
    extra_equations: dict = field(default_factory=dict)
    name: str = "custom"
    current_kind: str = "number"

    def __post_init__(self):
        stress = sp.ImmutableMatrix(self.stress_contravariant)
        if stress.shape != (4, 4):
            raise ValueError("stress_contravariant must have shape (4, 4)")
        object.__setattr__(self, "stress_contravariant", stress)
        if self.current is not None:
            current = sp.ImmutableMatrix(self.current)
            if current.shape != (4, 1):
                raise ValueError("current must have shape (4, 1)")
            object.__setattr__(self, "current", current)
        object.__setattr__(self, "extra_equations", {
            key: _scalar(value, key) for key, value in self.extra_equations.items()
        })

    @property
    def chart(self):
        return self.fluid.chart

    @cached_property
    def stress_covariant(self):
        g = self.chart.metric
        return (g*self.stress_contravariant*g).applyfunc(_reduce)

    @cached_property
    def stress_mixed(self):
        return (self.stress_contravariant*self.chart.metric).applyfunc(_reduce)

    @cached_property
    def conservation(self):
        return divergence_tensor(self.chart, self.stress_contravariant)

    @cached_property
    def number_residual(self):
        return None if self.current is None else divergence_vector(self.chart, self.current)

    def einstein_residual(self, coupling=8*sp.pi, cosmological_constant=0):
        """G_mu_nu + Lambda*g_mu_nu - coupling*T_mu_nu for this actual T."""
        coupling = _scalar(coupling, "coupling")
        cosmological_constant = _scalar(cosmological_constant, "cosmological_constant")
        if any(value.diff(x) != 0 for value in (coupling, cosmological_constant)
               for x in self.chart.coords):
            raise ValueError("coupling and cosmological_constant must be coordinate-independent")
        return (self.chart.einstein + cosmological_constant*self.chart.metric
                - coupling*self.stress_covariant).applyfunc(_reduce)


@dataclass(frozen=True, eq=False)
class Fluid:
    """Shared fluid fields and cached kinematics in a given Chart.

    Density and pressure are thermodynamic scalars; transport coefficients
    may be scalar fields unless a model explicitly requires constants.
    Supply the EOS and thermodynamic dependencies as SymPy expressions.
    Normalization follows the existing EinsteinEuler validation policy.
    """
    chart: Chart
    velocity: sp.ImmutableMatrix
    energy_density: sp.Expr
    pressure: sp.Expr
    _: KW_ONLY
    number_density: sp.Expr | None = None
    assume_normalized: bool = False

    def __post_init__(self):
        validated = EinsteinEuler(self.chart, self.velocity, self.energy_density,
                                  self.pressure, number_density=self.number_density,
                                  assume_normalized=self.assume_normalized)
        for key in ("velocity", "energy_density", "pressure", "number_density"):
            object.__setattr__(self, key, getattr(validated, key))

    @cached_property
    def velocity_covariant(self):
        return (self.chart.metric*self.velocity).applyfunc(_reduce)

    @cached_property
    def projector_contravariant(self):
        return (self.chart.inverse_metric + self.velocity*self.velocity.T).applyfunc(_reduce)

    @cached_property
    def velocity_gradient_covariant(self):
        """Entry (alpha,beta) is nabla_alpha u_beta (both indices down)."""
        gamma, u = self.chart.christoffel, self.velocity_covariant
        return sp.ImmutableMatrix(4, 4, lambda a, b: _reduce(
            u[b].diff(self.chart.coords[a]) - sum(gamma[c, a, b]*u[c] for c in range(4))))

    @cached_property
    def expansion(self):
        return divergence_vector(self.chart, self.velocity)

    @cached_property
    def acceleration(self):
        """Contravariant four-acceleration u^alpha nabla_alpha u^mu."""
        return (self.chart.inverse_metric*self.velocity_gradient_covariant.T
                * self.velocity).applyfunc(_reduce)

    @cached_property
    def shear_contravariant(self):
        p, d = self.projector_contravariant, self.velocity_gradient_covariant
        return (p*(d+d.T)*p/2 - p*self.expansion/3).applyfunc(_reduce)

    def derivative_along_flow(self, expression):
        expression = _scalar(expression, "expression")
        return _reduce(sum(self.velocity[i]*expression.diff(x)
                           for i, x in enumerate(self.chart.coords)))

    def projected_gradient(self, expression):
        expression = _scalar(expression, "expression")
        return (self.projector_contravariant*sp.ImmutableMatrix([
            expression.diff(x) for x in self.chart.coords])).applyfunc(_reduce)

    def _number_current(self, required=False, positive=False):
        n = self.number_density
        if n is None:
            if required:
                raise ValueError("supply number_density explicitly for this model")
            return None
        if positive and n.is_nonpositive is True:
            raise ValueError("this model requires positive number_density on the chosen domain")
        return n*self.velocity

    def _stress(self, energy, isotropic_pressure, eta=0, flux=None):
        result = energy*self.velocity*self.velocity.T + isotropic_pressure*self.projector_contravariant
        if eta != 0:
            result -= 2*eta*self.shear_contravariant
        if flux is not None:
            result += self.velocity*flux.T + flux*self.velocity.T
        return result.applyfunc(_reduce)

    def perfect(self):
        return FluidEquations(self, self._stress(self.energy_density, self.pressure),
                              self._number_current(), name="perfect")

    def eckart(self, eta=0, zeta=0, conductivity=0, temperature=None):
        """Particle-frame first-order model, including the acceleration heat term."""
        current = self._number_current(required=True, positive=True)
        eta, zeta, conductivity = map(sp.sympify, (eta, zeta, conductivity))
        flux = None
        if conductivity != 0:
            temperature = _scalar(temperature, "temperature")
            flux = -conductivity*(self.projected_gradient(temperature) + temperature*self.acceleration)
        stress = self._stress(self.energy_density, self.pressure-zeta*self.expansion, eta, flux)
        return FluidEquations(self, stress, current, name="eckart")

    def landau_lifshitz(self, eta=0, zeta=0, conductivity=0,
                       temperature=None, chemical_potential=None):
        """Energy-frame first-order stress and the full diffusive number current."""
        current = self._number_current(required=True)
        eta, zeta, conductivity = map(sp.sympify, (eta, zeta, conductivity))
        if conductivity != 0:
            temperature = _scalar(temperature, "temperature")
            chemical_potential = _scalar(chemical_potential, "chemical_potential")
            if temperature.is_zero is True:
                raise ValueError("temperature cannot vanish in chemical_potential/temperature")
            current -= conductivity*temperature*self.projected_gradient(chemical_potential/temperature)
        stress = self._stress(self.energy_density, self.pressure-zeta*self.expansion, eta)
        return FluidEquations(self, stress, current.applyfunc(_reduce), name="landau_lifshitz")

    def israel_stewart(self, bulk_pressure, tau_bulk, zeta, nonlinear=0):
        """Bulk-only model of arXiv:1901.06701; Pi is an independent field."""
        bulk_pressure, tau_bulk, zeta, nonlinear = map(sp.sympify, (bulk_pressure, tau_bulk, zeta, nonlinear))
        relaxation = (tau_bulk*self.derivative_along_flow(bulk_pressure) + bulk_pressure
                      + nonlinear*bulk_pressure**2 + zeta*self.expansion)
        stress = self._stress(self.energy_density, self.pressure+bulk_pressure)
        return FluidEquations(self, stress, self._number_current(),
                              {"bulk_relaxation": _reduce(relaxation)}, "israel_stewart")

    def bdnk(self, eta=0, zeta=0, tau_energy=0, tau_pressure=0, tau_heat=0,
             conductivity=0, temperature=None, chemical_potential=None):
        """Charged 2022 formulation, Eqs. (9)--(12), not an arbitrary frame."""
        current = self._number_current(required=True, positive=True)
        eta, zeta, tau_energy, tau_pressure, tau_heat, conductivity = map(
            sp.sympify, (eta, zeta, tau_energy, tau_pressure, tau_heat, conductivity))
        enthalpy = self.energy_density + self.pressure
        ideal_energy = (sp.S.Zero if tau_energy == 0 and tau_pressure == 0 else
                        self.derivative_along_flow(self.energy_density) + enthalpy*self.expansion)
        flux = (sp.zeros(4, 1) if tau_heat == 0 else
                tau_heat*(enthalpy*self.acceleration + self.projected_gradient(self.pressure)))
        if conductivity != 0:
            temperature = _scalar(temperature, "temperature")
            chemical_potential = _scalar(chemical_potential, "chemical_potential")
            if temperature.is_zero is True:
                raise ValueError("temperature cannot vanish in chemical_potential/temperature")
            flux += (conductivity*temperature*enthalpy/self.number_density
                     * self.projected_gradient(chemical_potential/temperature))
        stress = self._stress(self.energy_density+tau_energy*ideal_energy,
                              self.pressure-zeta*self.expansion+tau_pressure*ideal_energy,
                              eta, flux)
        return FluidEquations(self, stress, current, name="bdnk")

    def lichnerowicz(self, rest_mass_density, bulk_coefficient=0, shear_coefficient=0):
        """Modified Lichnerowicz model; the projected symmetric term is not trace-free.

        The coefficients are coordinate-independent constants, as in the cited
        model. With number_density supplied, mass conservation is an extra
        equation; otherwise current is the conserved rest-mass current.
        No incompressibility or irrotationality condition is imposed here.
        """
        rest_mass_density = _scalar(rest_mass_density, "rest_mass_density")
        if rest_mass_density.is_nonpositive is True:
            raise ValueError("rest_mass_density must be positive on the chosen domain")
        bulk_coefficient, shear_coefficient = map(sp.sympify, (bulk_coefficient, shear_coefficient))
        if any(c.diff(x) != 0 for c in (bulk_coefficient, shear_coefficient) for x in self.chart.coords):
            raise ValueError("Lichnerowicz viscosity coefficients must be coordinate-independent")
        enthalpy = (self.energy_density+self.pressure)/rest_mass_density
        divergence_dynamic = (sp.S.Zero if bulk_coefficient == 0 else
                              self.derivative_along_flow(enthalpy) + enthalpy*self.expansion)
        stress = self._stress(self.energy_density, self.pressure-bulk_coefficient*divergence_dynamic)
        if shear_coefficient != 0:
            p, d = self.projector_contravariant, self.velocity_gradient_covariant
            # Double projection annihilates both terms containing derivatives of F.
            stress -= shear_coefficient*enthalpy*p*(d+d.T)*p
        mass_current = rest_mass_density*self.velocity
        current = self._number_current()
        extra = {} if current is None else {"mass_conservation": divergence_vector(self.chart, mass_current)}
        kind = "rest_mass" if current is None else "number"
        return FluidEquations(self, stress.applyfunc(_reduce),
                              mass_current if current is None else current,
                              extra, "lichnerowicz", kind)
