"""
NeuralFoil on an (alpha, Re) grid, as three interpolators.

rotor_uncertainty.Section, printed_rotor.KulfanSection and
hover_lowre_validation.Section all build the same table: lift, drag floored
at 1e-4, and confidence clipped to [0, 1], each linearly interpolated and
linearly extrapolated past the grid. This is that one build.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def interpolators(af, alphas, Res, model_size, **nf_kw):
    """CL, CD and confidence interpolators for airfoil `af` on the grid.

    nf_kw goes straight to get_aero_from_neuralfoil (n_crit, xtr_upper,
    xtr_lower). Each interpolator takes points as columns (alpha, Re)."""
    A, Rg = np.meshgrid(alphas, Res, indexing="ij")
    aero = af.get_aero_from_neuralfoil(alpha=A.ravel(), Re=Rg.ravel(),
                                       model_size=model_size, **nf_kw)
    grid = (alphas, Res)
    kw = dict(bounds_error=False, fill_value=None)      # linear extrapolation
    CL = RegularGridInterpolator(grid, aero["CL"].reshape(A.shape), **kw)
    CD = RegularGridInterpolator(grid, np.maximum(aero["CD"], 1e-4).reshape(A.shape), **kw)
    conf = RegularGridInterpolator(grid, np.clip(aero["analysis_confidence"], 0, 1).reshape(A.shape), **kw)
    return CL, CD, conf
