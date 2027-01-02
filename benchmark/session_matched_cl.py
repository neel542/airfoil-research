"""
Plan session-2026-12-04, entry 3: is the drag error lift error in disguise?

For each tunnel point, find the angle at which NeuralFoil gives the tunnel's measured CL, and take
NeuralFoil's drag there instead of at the measured angle. A diagnostic: a designer does not know the
tunnel's CL. Only points whose measured CL lies inside the lift range of NeuralFoil's monotone branch
(from its minimum CL below zero angle to its maximum CL above zero angle, -12 to 20 degrees, 0.05 degree
steps, n_crit 9, the same geometries and settings as the validations) are scored.

Inputs : data/xfoil_decomposition.csv, the geometries from nf_boundary_layer.py
Outputs: data/session_matched_cl_points.csv   one row per scored point
         data/session_matched_cl_summary.csv  headline, by CL band, by Re band, variance split
Run    : python benchmark/session_matched_cl.py
"""
import os
import warnings

import numpy as np
import pandas as pd

import testbench as tb
from nf_boundary_layer import kulfan_geometries
from residual_scatter import decompose

warnings.simplefilter("ignore")
DATA = tb.DATA
ALPHAS = np.round(np.arange(-12.0, 20.0 + 1e-9, 0.05), 3)


def matched_alpha(alpha_grid, cl_grid, target_cl):
    """Angle at which the monotone branch of the CL curve reaches target_cl; NaN outside its range.

    The branch runs from the minimum CL at angles <= 0 to the maximum CL at angles >= 0. Wiggles are
    removed by a running maximum, so the curve is non-decreasing and interpolation is well defined."""
    neg = alpha_grid <= 0
    pos = alpha_grid >= 0
    i0 = np.where(neg)[0][np.argmin(cl_grid[neg])]
    i1 = np.where(pos)[0][np.argmax(cl_grid[pos])]
    a, c = alpha_grid[i0:i1 + 1], np.maximum.accumulate(cl_grid[i0:i1 + 1])
    t = np.asarray(target_cl, float)
    out = np.interp(t, c, a)
    out[(t < c[0]) | (t > c[-1])] = np.nan
    return out


def main():
    d = tb.load()
    geoms = kulfan_geometries(d)
    mcd = np.full(len(d), np.nan)
    malpha = np.full(len(d), np.nan)
    for polar, g in d.groupby("polar", sort=False):
        kf = geoms[(g.tunnel.iloc[0], g.geom_key.iloc[0])]
        a = kf.get_aero_from_neuralfoil(alpha=ALPHAS, Re=float(g.Re.iloc[0]), model_size="large", n_crit=9.0,
                                        xtr_upper=1.0, xtr_lower=1.0)
        cl, cd = np.atleast_1d(a["CL"]), np.atleast_1d(a["CD"])
        am = matched_alpha(ALPHAS, cl, g.WT_CL.to_numpy(float))
        ok = np.isfinite(am)
        rows = d.index.get_indexer(g.index)
        malpha[rows[ok]] = am[ok]
        mcd[rows[ok]] = np.interp(am[ok], ALPHAS, cd)
    d["M_CD"], d["M_alpha"] = mcd, malpha
    s = d[np.isfinite(d.M_CD)].copy()
    s["err_fixed_alpha"] = (s.NF_CD - s.WT_CD).abs() / s.WT_CD
    s["err_matched_CL"] = (s.M_CD - s.WT_CD).abs() / s.WT_CD
    s["bias_fixed_alpha"] = (s.NF_CD - s.WT_CD) / s.WT_CD
    s["bias_matched_CL"] = (s.M_CD - s.WT_CD) / s.WT_CD
    keep = ["tunnel", "airfoil", "polar", "Re", "alpha", "WT_CL", "WT_CD", "NF_CL", "NF_CD", "M_alpha", "M_CD",
            "err_fixed_alpha", "err_matched_CL", "bias_fixed_alpha", "bias_matched_CL"]
    s[keep].to_csv(os.path.join(DATA, "session_matched_cl_points.csv"), index=False, float_format="%.6g")

    cuts = {"all": s, **{f"tunnel {t}": g for t, g in s.groupby("tunnel")}}
    for lo, hi in [(-9, 0.0), (0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 9)]:
        cuts[f"CL {lo} to {hi}"] = s[(s.WT_CL >= lo) & (s.WT_CL < hi)]
    for lo, hi in [(0, 80e3), (80e3, 130e3), (130e3, 250e3), (250e3, 1e9)]:
        cuts[f"Re {lo:.0f} to {hi:.0f}"] = s[(s.Re >= lo) & (s.Re < hi)]
    rows = [dict(group=k, n=len(g), coverage=len(g) / len(d), fixed=g.err_fixed_alpha.mean(), matched=g.err_matched_CL.mean(),
                 bias_fixed=g.bias_fixed_alpha.mean(), bias_matched=g.bias_matched_CL.mean()) for k, g in cuts.items()]
    for name, col in [("fixed alpha", "NF_CD"), ("matched CL", "M_CD")]:
        v = decompose(s.assign(r=np.log(s.WT_CD / s[col])))
        rows.append(dict(group=f"variance split, {name}", n=v["n_points"], between_airfoil=v["between_airfoil"],
                         between_polar=v["between_polar"], within_polar=v["within_polar"]))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DATA, "session_matched_cl_summary.csv"), index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
