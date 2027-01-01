"""
Plan session-2026-12-04, entry 4: does XFoil get the E387 separation bubble right?

Compares XFoil's laminar separation and turbulent reattachment on the upper surface with the oil-flow
measurements of NASA TM-4062 Figure 21 (data/langley_ltpt_e387/fig21_oilflow_digitized.csv), for n_crit 7 to 13.
Separation and reattachment are where the skin friction Cf from XFoil's boundary-layer dump crosses zero.

Outputs: data/session_xfoil_bubble.csv          one row per (Re, alpha, n_crit)
         data/session_xfoil_bubble_summary.csv  mean differences by Re and n_crit
Run    : python benchmark/session_xfoil_bubble.py
"""
import os
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
import aerosandbox as asb

from xfoil_runner import find_xfoil, write_dat, parse_polar

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
NCRITS = [7, 8, 9, 10, 11, 12, 13]


def bubble_from_dump(path):
    """(x_sep, x_reattach) of the longest Cf < 0 run on the upper surface, or (nan, nan) if none.

    The dump runs from the upper trailing edge round the leading edge, so the upper surface is the rows up to
    the smallest x. Along it x falls, so the run's last row is the separation side."""
    rows = []
    for line in open(path):
        p = line.split()
        try:
            rows.append([float(v) for v in p[:7]])
        except ValueError:
            continue
    a = np.array(rows)
    up = a[: int(np.argmin(a[:, 1])) + 1]
    x, cf = up[:, 1], up[:, 6]
    neg = cf < 0
    if not neg.any():
        return np.nan, np.nan
    edges = np.flatnonzero(np.diff(np.r_[False, neg, False]))  # where each run starts, and one past its end
    k = np.argmax(edges[1::2] - edges[::2])
    i, j = edges[2 * k], edges[2 * k + 1] - 1

    def cross(k0, k1):  # zero crossing of cf between rows k0 and k1, which have opposite signs
        return x[k0] - cf[k0] * (x[k1] - x[k0]) / (cf[k1] - cf[k0])

    x_re = cross(i - 1, i) if i > 0 else x[i]
    x_sep = cross(j, j + 1) if j + 1 < len(x) else x[j]
    return x_sep, x_re


def run_case(coords, Re, n_crit, alphas):
    """{alpha: (x_sep, x_reattach)} for the converged target angles; sweeps outward from 0 in 0.5 degree steps."""
    out = {}
    with tempfile.TemporaryDirectory() as d:
        write_dat(os.path.join(d, "af.dat"), coords, "kulfan")
        for sign in (1, -1):
            tg = sorted([a for a in alphas if a * sign >= 0], key=lambda a: a * sign)
            if not tg:
                continue
            steps = np.unique(np.round(np.concatenate([np.arange(0, tg[-1] * sign + 0.25, 0.5) * sign, tg]), 3))
            steps = sorted(steps, key=lambda a: a * sign)
            cmds = ["PLOP", "G F", "", "LOAD af.dat", "PANE", "OPER", f"VISC {Re:.0f}", "ITER 300",
                    "VPAR", f"N {n_crit}", "", "PACC", f"pol{sign}.txt", ""]
            for a in steps:
                cmds.append(f"ALFA {a:.3f}")
                if any(abs(a - t) < 1e-6 for t in tg):
                    cmds.append(f"DUMP dump_{sign}_{a:.3f}.txt")
            cmds += ["PACC", "", "QUIT"]
            try:
                subprocess.run([find_xfoil()], input="\n".join(cmds) + "\n", capture_output=True, text=True,
                               timeout=300, cwd=d)
            except subprocess.TimeoutExpired:
                pass
            pol = parse_polar(os.path.join(d, f"pol{sign}.txt"))
            for t in tg:
                f = os.path.join(d, f"dump_{sign}_{t:.3f}.txt")
                if os.path.exists(f) and np.isclose(pol.alpha, t, atol=2e-3).any():
                    out[t] = bubble_from_dump(f)
    return out


def main():
    meas = pd.read_csv(os.path.join(DATA, "langley_ltpt_e387", "fig21_oilflow_digitized.csv"))
    af = asb.Airfoil("e387")
    coords = asb.Airfoil(coordinates=af.to_kulfan_airfoil().coordinates).repanel(n_points_per_side=80).coordinates
    rows = []
    for Re, g in meas.groupby("Re"):
        for n in NCRITS:
            res = run_case(coords, float(Re), n, list(g.alpha.astype(float)))
            for _, r in g.iterrows():
                xs, xr = res.get(float(r.alpha), (np.nan, np.nan))
                rows.append(dict(Re=int(Re), alpha=r.alpha, n_crit=n, converged=float(r.alpha) in res,
                                 x_sep_meas=r.x_sep, x_re_meas=r.x_reattach, x_sep_xfoil=xs, x_re_xfoil=xr))
    d = pd.DataFrame(rows)
    d["d_sep"] = d.x_sep_xfoil - d.x_sep_meas
    d["d_re"] = d.x_re_xfoil - d.x_re_meas
    d.to_csv(os.path.join(DATA, "session_xfoil_bubble.csv"), index=False, float_format="%.5g")

    def summ(g):
        return pd.Series(dict(n=len(g), converged=g.converged.sum(), bubble_found=g.x_re_xfoil.notna().sum(),
                              mean_d_sep=g.d_sep.mean(), mean_abs_d_sep=g.d_sep.abs().mean(),
                              mean_d_re=g.d_re.mean(), mean_abs_d_re=g.d_re.abs().mean()))
    win = d[(d.alpha >= 0) & (d.alpha <= 7)]
    s = win.groupby(["Re", "n_crit"]).apply(summ).reset_index()
    s.to_csv(os.path.join(DATA, "session_xfoil_bubble_summary.csv"), index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
