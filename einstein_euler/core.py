"""Four-dimensional Einstein–Euler equations in an arbitrary local chart.

Metric signature (-,+,+,+).  Ricci convention:
R_ij = d_k Γ^k_ij - d_j Γ^k_ik + Γ^k_kl Γ^l_ij - Γ^k_jl Γ^l_ik.
Units, equation of state and chart domain are specified by the caller.
"""
from dataclasses import KW_ONLY, dataclass
from functools import cached_property

import sympy as sp


def _reduce(expr):
    """Simplify small components; leave large symbolic expressions unexpanded."""
    if expr.is_Atom or sp.count_ops(expr) > 220:
        return expr
    return sp.simplify(expr)


def _symmetric_matrix(component):
    entries = {}
    for i in range(4):
        for j in range(i, 4):
            entries[i, j] = entries[j, i] = component(i, j)
    return sp.ImmutableMatrix(4, 4, lambda i, j: entries[i, j])


@dataclass(frozen=True, eq=False)
class Chart:
    """Four distinct coordinate symbols and the symmetric covariant matrix g_ij.

    Supply a real Lorentzian metric on the intended open patch. Symbolic sign
    and range assumptions on the patch are the caller's responsibility.
    Tensors are computed lazily. Christoffel indexing is gamma[upper,lower,lower].
    """
    coords: tuple
    metric: sp.ImmutableMatrix
    name: str | None = None

    def __post_init__(self):
        coords = tuple(self.coords)
        if len(coords) != 4 or not all(isinstance(x, sp.Symbol) for x in coords) or len(set(coords)) != 4:
            raise ValueError("coords must contain four distinct coordinate symbols")
        metric = sp.ImmutableMatrix(self.metric)
        if metric.shape != (4, 4):
            raise ValueError("the covariant metric must be a 4×4 matrix")
        for i in range(4):
            for j in range(i + 1, 4):
                if sp.simplify(metric[i, j] - metric[j, i]) != 0:
                    raise ValueError("the covariant metric must be symmetric")
        if metric.det().is_zero is True:
            raise ValueError("the metric is identically singular")
        object.__setattr__(self, "coords", coords)
        object.__setattr__(self, "metric", metric)

    @cached_property
    def inverse_metric(self):
        """Contravariant metric g^{ij} on the chart domain."""
        return self.metric.inv().applyfunc(_reduce)

    @cached_property
    def christoffel(self):
        """Levi-Civita connection coefficients Γ^i_jk in these coordinates."""
        coords, g, inv = self.coords, self.metric, self.inverse_metric
        derivatives = [g.diff(x) for x in coords]
        gamma = sp.MutableDenseNDimArray.zeros(4, 4, 4)
        for i in range(4):
            for j in range(4):
                for k in range(j, 4):
                    value = sum((inv[i, m] * (derivatives[j][m, k] + derivatives[k][m, j]
                                               - derivatives[m][j, k]) for m in range(4)), sp.S.Zero)
                    gamma[i, j, k] = gamma[i, k, j] = _reduce(value / 2)
        return gamma.as_immutable()

    @cached_property
    def _connection_trace(self):
        gamma = self.christoffel
        return tuple(_reduce(sum(gamma[i, i, k] for i in range(4))) for k in range(4))

    @cached_property
    def ricci(self):
        """Covariant Ricci tensor R_ij."""
        x, gamma, trace = self.coords, self.christoffel, self._connection_trace

        def component(i, j):
            divergence = sum(gamma[k, i, j].diff(x[k]) for k in range(4))
            trace_product = sum(trace[k] * gamma[k, i, j] for k in range(4))
            product = sum(gamma[k, j, m] * gamma[m, i, k] for k in range(4) for m in range(4))
            return _reduce(divergence - trace[i].diff(x[j]) + trace_product - product)

        return _symmetric_matrix(component)

    @cached_property
    def scalar_curvature(self):
        """Ricci scalar R = g^{ij} R_ij."""
        return _reduce(sp.trace(self.inverse_metric * self.ricci))

    @cached_property
    def einstein(self):
        """Covariant Einstein tensor G_ij."""
        return _symmetric_matrix(lambda i, j: _reduce(
            self.ricci[i, j] - self.metric[i, j] * self.scalar_curvature / 2))


@dataclass(frozen=True, eq=False)
class EinsteinEuler:
    """Perfect fluid with four-velocity u^i and *rest-frame total energy density*.

    Residuals set to zero give the field and conservation equations. Supply
    pressure as a scalar expression, e.g. w*energy_density for a linear EOS.
    Coupling and cosmological constant must be spatially and temporally constant.
    By default g(u,u) must simplify to -1. Set assume_normalized=True only if
    a separate assumption establishes a symbolic normalization the algebra
    cannot verify. Known failures still raise. Real fields, time orientation and
    timelike coordinate branches are choices on the specified chart domain.
    """
    chart: Chart
    velocity: sp.ImmutableMatrix
    energy_density: sp.Expr
    pressure: sp.Expr
    _: KW_ONLY
    number_density: sp.Expr | None = None
    cosmological_constant: sp.Expr = sp.S.Zero
    coupling: sp.Expr = 8 * sp.pi
    assume_normalized: bool = False

    def __post_init__(self):
        if not isinstance(self.chart, Chart):
            raise TypeError("chart must be a Chart")
        velocity = sp.ImmutableMatrix(self.velocity)
        if velocity.shape != (4, 1):
            raise ValueError("velocity must have four contravariant components in a column")
        object.__setattr__(self, "velocity", velocity)
        for key in ("energy_density", "pressure", "cosmological_constant", "coupling", "number_density"):
            value = getattr(self, key)
            if key == "number_density" and value is None:
                continue
            value = sp.sympify(value)
            if not isinstance(value, sp.Expr) or value.is_commutative is not True:
                raise TypeError(f"{key} must be a scalar expression")
            if key in ("cosmological_constant", "coupling") and any(
                    sp.simplify(value.diff(coord)) != 0 for coord in self.chart.coords):
                raise ValueError(f"{key} must be independent of the chart coordinates")
            object.__setattr__(self, key, value)
        mismatch = sp.simplify(self.velocity_norm + 1)
        if mismatch.is_zero is False:
            raise ValueError(f"velocity must satisfy g(u,u)=-1; obtained {self.velocity_norm}")
        if mismatch.is_zero is not True and not self.assume_normalized:
            raise ValueError(f"unverified velocity normalization g(u,u)={self.velocity_norm}; "
                             "supply a normalized parameterization or assume_normalized=True")

    @cached_property
    def velocity_norm(self):
        return sp.simplify((self.velocity.T * self.chart.metric * self.velocity)[0])

    @cached_property
    def stress_contravariant(self):
        """T^{ij} = (energy_density + pressure) u^i u^j + pressure*g^{ij}."""
        return ((self.energy_density + self.pressure) * self.velocity * self.velocity.T
                + self.pressure * self.chart.inverse_metric).applyfunc(_reduce)

    @cached_property
    def einstein_residual(self):
        """G_ij + cosmological_constant*g_ij - coupling*T_ij."""
        g = self.chart.metric
        u_cov = g * self.velocity
        stress_cov = (self.energy_density + self.pressure) * u_cov * u_cov.T + self.pressure * g
        return (self.chart.einstein + self.cosmological_constant * g
                - self.coupling * stress_cov).applyfunc(_reduce)

    @cached_property
    def euler_residual(self):
        """Four contravariant components of ∇_i T^{ij}."""
        x, gamma = self.chart.coords, self.chart.christoffel
        stress, trace = self.stress_contravariant, self.chart._connection_trace
        return sp.ImmutableMatrix([
            _reduce(sum(stress[i, j].diff(x[i]) + trace[i] * stress[i, j] for i in range(4))
                    + sum(gamma[j, i, k] * stress[i, k] for i in range(4) for k in range(4)))
            for j in range(4)
        ])

    @cached_property
    def number_residual(self):
        """Scalar ∇_i(n u^i) if a proper number density n was supplied, else None."""
        if self.number_density is None:
            return None
        current = self.number_density * self.velocity
        trace = self.chart._connection_trace
        return _reduce(sum(current[i].diff(x) + trace[i] * current[i]
                           for i, x in enumerate(self.chart.coords)))
