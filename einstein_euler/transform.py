"""Coordinate changes for covariant metrics, contravariant velocities, and matter."""
from dataclasses import dataclass
from functools import cached_property

import sympy as sp

from .core import Chart, EinsteinEuler


@dataclass(frozen=True)
class CoordinateChange:
    """A local change of coordinates specified as old coordinates in the new.

    For x = X(q), jacobian[a,i] = dX^a/dq^i. Constants may occur in X.
    Use only on a patch where X is smooth and one-to-one, det(jacobian) != 0,
    and both chart expressions are defined. An identically singular map is
    rejected. Parameter restrictions and branch choices are the caller's.
    """
    old_coords: tuple
    new_coords: tuple
    old_as_new: tuple

    def __post_init__(self):
        for name in ("old_coords", "new_coords", "old_as_new"):
            object.__setattr__(self, name, tuple(sp.sympify(v) for v in getattr(self, name)))
        dim = len(self.old_coords)
        if not dim or len(self.new_coords) != dim or len(self.old_as_new) != dim:
            raise ValueError("Supply an expression for each coordinate; both charts need the same dimension.")
        for coords in (self.old_coords, self.new_coords):
            if not all(isinstance(c, sp.Symbol) for c in coords) or len(set(coords)) != len(coords):
                raise ValueError("Coordinates in each chart must be distinct SymPy symbols.")
        old_only = set(self.old_coords).difference(self.new_coords)
        if any(old_only.intersection(expr.free_symbols) for expr in self.old_as_new):
            raise ValueError("Write old coordinates as functions of new coordinates and parameters.")
        if self.determinant.is_zero is True:
            raise ValueError("Coordinate Jacobian is identically singular.")

    @cached_property
    def jacobian(self):
        """Matrix J with a source-coordinate row and destination-coordinate column."""
        return sp.ImmutableMatrix(self.old_as_new).jacobian(self.new_coords)

    @cached_property
    def determinant(self):
        return sp.simplify(self.jacobian.det())

    @cached_property
    def inverse_jacobian(self):
        return self.jacobian.inv().applyfunc(sp.simplify)

    @cached_property
    def _scoped_substitutions(self):
        # Protect the old coordinates and every symbol the new expressions can
        # introduce. An integral might already bind a new-chart name or a map
        # parameter. Keep that bound name private as the new free names enter.
        substitutions = dict(zip(self.old_coords, self.old_as_new))
        for component in self.old_as_new:
            for symbol in component.free_symbols:
                if isinstance(symbol, sp.Symbol):
                    substitutions.setdefault(symbol, symbol)
        renamed = {s: sp.Dummy(s.name, **s.assumptions0) for s in substitutions}
        values = {renamed[s]: v for s, v in substitutions.items()}
        return renamed, values

    def scalar(self, expression):
        """Evaluate an old-chart scalar at x = X(q), retaining partial derivative slots.

        Unevaluated integrals with coordinate-dependent endpoints are supported.
        Evaluate limits and apply symbolic lambdas before changing coordinates.
        """
        expression = sp.sympify(expression)
        if not set(self.old_coords).intersection(expression.free_symbols):
            return expression
        if expression.has(sp.Limit, sp.Lambda):
            raise ValueError("Evaluate limits and apply symbolic lambdas before transforming a scalar field.")
        if expression.has(sp.Derivative, sp.Subs, sp.Integral, sp.Sum, sp.Product):
            # Merely substituting x -> y in d_x f(x,y) may turn a partial
            # derivative into a derivative of the diagonal restriction f(y,y).
            renamed, values = self._scoped_substitutions
            return expression.xreplace(renamed).subs(values, simultaneous=True)
        return expression.xreplace(dict(zip(self.old_coords, self.old_as_new)))

    def covariant_2(self, tensor):
        """Pull back both lower indices. This also transforms a metric."""
        source = sp.ImmutableMatrix(tensor)
        dim = len(self.old_coords)
        if source.shape != (dim, dim):
            raise ValueError("Expected a square rank-two tensor with one row and column per coordinate.")
        return (self.jacobian.T * source.applyfunc(self.scalar) * self.jacobian).applyfunc(sp.simplify)

    def contravariant_vector(self, vector):
        """Re-express an upper-index vector in the new coordinate basis."""
        source = sp.ImmutableMatrix(vector)
        if source.shape != (len(self.old_coords), 1):
            raise ValueError("Expected a contravariant column vector with one entry per coordinate.")
        return (self.inverse_jacobian * source.applyfunc(self.scalar)).applyfunc(sp.simplify)

    def transform(self, model):
        """Re-express an EinsteinEuler perfect-fluid model, then rederive equations.

        For viscous models transform the metric, velocity and scalar fields
        explicitly, and rebuild the same constitutive law in the new chart.
        """
        if not isinstance(model, EinsteinEuler):
            raise TypeError("transform() accepts EinsteinEuler perfect fluids; rebuild a viscous "
                            "model after transforming its metric, velocity and scalar fields")
        if tuple(model.chart.coords) != self.old_coords:
            raise ValueError("The change must start from the model's coordinates in the same order.")
        chart = Chart(self.new_coords, self.covariant_2(model.chart.metric))
        number = model.number_density
        return EinsteinEuler(
            chart, self.contravariant_vector(model.velocity),
            self.scalar(model.energy_density), self.scalar(model.pressure),
            number_density=None if number is None else self.scalar(number),
            cosmological_constant=self.scalar(model.cosmological_constant),
            coupling=self.scalar(model.coupling), assume_normalized=model.assume_normalized,
        )
