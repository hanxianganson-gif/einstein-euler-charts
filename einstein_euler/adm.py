"""Construct a four-dimensional chart from general 3+1 metric data."""
import sympy as sp
from .core import Chart


def adm_chart(coords, lapse, shift, spatial_metric):
    """Construct ds²=-alpha² dt²+gamma_ij(dx^i+beta^i dt)(dx^j+beta^j dt).

    coords must start with time. Supply a positive lapse, an upper-index
    three-shift, and a positive-definite covariant spatial metric on the patch.
    Fields may depend on all four coordinates. The returned Chart computes
    the ordinary four-dimensional tensor components.
    """
    alpha = sp.sympify(lapse)
    beta = sp.ImmutableMatrix(shift)
    gamma = sp.ImmutableMatrix(spatial_metric)
    if not isinstance(alpha, sp.Expr) or alpha.is_commutative is not True or alpha.is_positive is False:
        raise ValueError("lapse must be a positive real scalar on the chosen patch")
    if beta.shape != (3, 1) or gamma.shape != (3, 3):
        raise ValueError("the shift must be a three-component column and the spatial metric must be 3×3")
    if gamma.is_positive_definite is False:
        raise ValueError("the spatial metric must be positive definite on the chosen patch")
    beta_cov = gamma*beta
    g = sp.zeros(4)
    g[0, 0] = -alpha**2 + beta.dot(beta_cov)
    g[0, 1:] = beta_cov.T
    g[1:, 0] = beta_cov
    g[1:, 1:] = gamma
    return Chart(coords, g, name="ADM spacetime chart")
