"""Label relativistic fluid residuals by the coordinate names of the chart."""

from .fluids import FluidEquations

def components(model, *, include_zeros=False, include_geometry=True):
    """Return the left sides of the equations in chart order as a dictionary.

    With coordinates (t,x,y,z), E[t,x] is the covariant Einstein residual,
    D[x] is the contravariant stress-energy divergence, and N is the scalar
    number-current divergence. Only the upper triangle of E is returned.

    By default, omit entries that SymPy already recognizes as zero. Use
    include_zeros=True to retain zero components. FluidEquations also exports
    its extra evolution equations; a rest-mass current is labeled Mass.
    Set include_geometry=False for conservation laws without computing curvature.
    """
    coords = model.chart.coords
    if len({str(x) for x in coords}) != len(coords):
        raise ValueError("component labels require distinct printable coordinate names")
    viscous_interface = isinstance(model, FluidEquations)
    euler = model.conservation if viscous_interface else model.euler_residual
    entries = {}
    if include_geometry:
        einstein = model.einstein_residual() if viscous_interface else model.einstein_residual
        for i, first in enumerate(coords):
            for j in range(i, len(coords)):
                entries[f"E[{first},{coords[j]}]"] = einstein[i, j]
    for i, name in enumerate(coords):
        entries[f"D[{name}]"] = euler[i, 0]
    if model.number_residual is not None:
        key = "Mass" if viscous_interface and model.current_kind == "rest_mass" else "N"
        entries[key] = model.number_residual
    if viscous_interface:
        entries.update(model.extra_equations)
    if include_zeros:
        return entries
    return {key: value for key, value in entries.items() if value != 0}
