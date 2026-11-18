"""Symbolic component equations for relativistic perfect fluids in local charts."""
from .core import Chart, EinsteinEuler
from .output import components
from .transform import CoordinateChange

__all__ = ["Chart", "CoordinateChange", "EinsteinEuler", "components"]
__version__ = "0.1.0"
