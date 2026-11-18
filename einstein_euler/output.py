"""Label Einstein–Euler residuals by the coordinate names of the chart."""

def components(model, *, include_zeros=False):
    """Return the left sides of the equations in chart order as a dictionary.

    With coordinates (t,x,y,z), E[t,x] is the covariant Einstein residual,
    D[x] is the contravariant stress-energy divergence, and N is the scalar
    number-current divergence. Only the upper triangle of E is returned.

    By default, omit entries that SymPy already recognizes as zero. Use
    include_zeros=True to request all 14 entries (15 with a number density).
    """
    coords = model.chart.coords
    if len({str(x) for x in coords}) != len(coords):
        raise ValueError("component labels require distinct printable coordinate names")
    einstein = model.einstein_residual
    euler = model.euler_residual
    entries = {}
    for i, first in enumerate(coords):
        for j in range(i, len(coords)):
            entries[f"E[{first},{coords[j]}]"] = einstein[i, j]
    for i, name in enumerate(coords):
        entries[f"D[{name}]"] = euler[i, 0]
    if model.number_density is not None:
        entries["N"] = model.number_residual
    if include_zeros:
        return entries
    return {key: value for key, value in entries.items() if value != 0}
