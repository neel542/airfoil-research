"""
Two checks asked for in review, both made after the tests (nothing here was predicted first).

1. Ranking ceiling: on the airfoils both tunnels measured, how often does one tunnel name the other's lower-drag airfoil?
   NeuralFoil and XFoil cannot be expected to beat that. Same lift steps, sizes of promise and airfoil bootstrap as the
   ranking test; the curves are the 87 matched polar pairs.
2. XFoil at the same lift: the same-lift drag error for XFoil beside NeuralFoil's, both read from the converged points of
   each polar, so they can be compared with each other. Table 2 uses NeuralFoil's own fine sweep instead.

Inputs : data/cross_tunnel_comparison.csv, data/xfoil_decomposition.csv
Output : data/session_ranking_ceiling.csv, data/session_xfoil_same_lift.csv
Run    : python benchmark/session_review_followup.py
"""
import os

import numpy as np
import pandas as pd

from session_who_wins import LIFTS, drag_at_lifts, pairs, score

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def weights(names, n=1000):
    rng = np.random.default_rng(0)
    return [np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(n)]


def ceiling(gap=1.0):
    """gap: largest relative difference in Reynolds number allowed between the two polars of a matched pair."""
    d = pd.read_csv(os.path.join(DATA, "cross_tunnel_comparison.csv"))
    d = d[d.Re_relative_gap <= gap]
    sides = {"uiuc": ("CL_uiuc", "CD_uiuc"), "princeton": ("CL_princeton", "CD_princeton"),
             "nf_u": ("NF_CL_design_geom", "NF_CD_design_geom"), "nf_p": ("NF_CL_measured_geom", "NF_CD_measured_geom")}
    rows = []
    for (pid, band), g in d.groupby(["pair_id", "Re_bin"]):
        g = g.sort_values("alpha")
        c = {k: drag_at_lifts(g[cl].values, g[cd].values) for k, (cl, cd) in sides.items()}
        rows += [(pid, g.asb_name.iloc[0], band, x, *(c[s][k] for s in sides)) for k, x in enumerate(LIFTS)
                 if all(np.isfinite(c[s][k]) for s in sides)]
    q = pd.DataFrame(rows, columns=["polar", "airfoil", "band", "CL", *sides])
    names = np.array(sorted(q.airfoil.unique()))
    w, keep = weights(names), []
    for predictor, tools in (("other tunnel", {"princeton": "uiuc", "uiuc": "princeton"}), ("NeuralFoil", {"princeton": "nf_p", "uiuc": "nf_u"})):
        p = {judge: pairs(q.assign(wt=q[judge], nf=q[tool], xf=0.0)).query("a != b") for judge, tool in tools.items()}
        for judge, x in {**p, "both": pd.concat(p.values())}.items():
            x = x.reset_index(drop=True)
            s = score(x, "nf", w, np.searchsorted(names, x.a), np.searchsorted(names, x.b))
            keep.append(s.assign(predictor=predictor, judge=judge))
    print(q.airfoil.nunique(), "airfoils,", q.polar.nunique(), "matched polar pairs")
    return pd.concat(keep).assign(Re_gap=gap)


def same_lift():
    d = pd.read_csv(os.path.join(DATA, "xfoil_decomposition.csv"))
    d = d[d.xf_converged.astype(bool)]
    out = []
    for (tunnel, airfoil, polar), g in d.groupby(["tunnel", "airfoil", "polar"]):
        g = g.sort_values("alpha")
        part = pd.DataFrame({"tunnel": tunnel, "airfoil": airfoil, "top": g.WT_CL >= 0.8 * g.WT_CL.max()})
        for s in ("NF", "XF"):
            cl, cd = g[f"{s}_CL"].values, g[f"{s}_CD"].values
            i, j = cl.argmin(), cl.argmax()
            if j <= i:
                part[s] = np.nan
                continue
            c = np.maximum.accumulate(cl[i:j + 1])
            up = np.r_[True, np.diff(c) > 1e-6]
            t = g.WT_CL.values
            part[s] = np.where((t >= c[0]) & (t <= c[-1]), np.interp(t, c[up], cd[i:j + 1][up]) / g.WT_CD.values - 1, np.nan)
        out.append(part)
    p = pd.concat(out).dropna()
    rows = []
    for tunnel in ("UIUC", "Princeton", "Both"):
        for where, m in (("under 80%", ~p.top), ("top 20%", p.top), ("all", p.top | ~p.top)):
            x = p[m & ((p.tunnel == tunnel) | (tunnel == "Both"))]
            g = x.assign(NFa=x.NF.abs(), XFa=x.XF.abs(), n=1).groupby("airfoil")[["NF", "XF", "NFa", "XFa", "n"]].sum()
            w = np.array(weights(g.index))
            boot = {k: 100 * (w * g[k].values).sum(1) / (w * g.n.values).sum(1) for k in ("NF", "XF")}
            rows.append((tunnel, where, len(x), 100 * x.NF.abs().mean(), 100 * x.XF.abs().mean(), 100 * x.NF.mean(),
                         *np.percentile(boot["NF"], [2.5, 97.5]), 100 * x.XF.mean(), *np.percentile(boot["XF"], [2.5, 97.5])))
    return pd.DataFrame(rows, columns="tunnel lift points nf_error xf_error nf_bias nf_low nf_high xf_bias xf_low xf_high".split())


if __name__ == "__main__":
    a, b = pd.concat([ceiling(), ceiling(0.03)]), same_lift()
    a.to_csv(os.path.join(DATA, "session_ranking_ceiling.csv"), index=False, float_format="%.5g")
    b.to_csv(os.path.join(DATA, "session_xfoil_same_lift.csv"), index=False, float_format="%.5g")
    print(a.round(1).to_string(index=False)); print(b.round(1).to_string(index=False))
