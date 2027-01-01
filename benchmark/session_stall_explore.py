"""Checks made after the locked stall tests (exploratory: no rule was written first).

Four questions, all on the stuck rule of session_stuck_in_stall.py:
  1. Were blunt airfoils only swept further past stall?
  2. How far below stall did stuck runs come free, and does the lift lost after the peak predict sticking?
  3. Does nose height still sort once the older 9 percent thickness limit (Traub 2016) is applied?
  4. Exact label tests for the two locked sets, with each stuck blunt airfoil left out in turn.

Writes data/session_stall_explore_runs.csv. Run: .venv/bin/python benchmark/session_stall_explore.py   (about 10 s)
"""
import pathlib

import aerosandbox as asb
import numpy as np
import pandas as pd

from session_stall_illinois import thickness_and_camber
from session_stuck_in_stall import GROUPS, auc, exact_p, group, nose_height, read_run

D = pathlib.Path(__file__).resolve().parent.parent / "data"


def details(alpha, cl):
    """Degrees swept past stall, lift lost one degree past it, and how far below stall a stuck run comes free."""
    run = read_run(alpha, cl)
    if run is None:
        return None
    stall, a, gap = run
    top = alpha.argmax()
    up_a, up_cl = alpha[:top + 1], cl[:top + 1]
    order, bad, free = np.argsort(up_a), gap > 0.15, np.nan
    if bad.any():
        lower = a[a < a[bad].min()]
        free = stall - lower.max() if len(lower) else np.nan
    return dict(past=alpha[top] - stall, drop=up_cl.max() - np.interp(stall + 1, up_a[order], up_cl[order]),
                free=free, stuck=bool(bad.any()))


def older_sets():
    rows = []
    coords = {n: g[["x", "y"]].values for n, g in pd.read_csv(D / "soartech8_measured_coords.csv").groupby("dap_name")}
    lift = pd.read_csv(D / "soartech8_experimental_lift.csv")
    for _, g in lift[lift.model != "FLAT PLATE"].groupby("file", sort=False):
        c = coords.get(g.dap_name.iloc[0])
        r = None if c is None else details(g.alpha.values, g.CL.values)
        if r:
            n = g.asb_name.iloc[0]
            rows.append(dict(r, set="Princeton", shape=n if isinstance(n, str) else g.dap_name.iloc[0], Re=g.Re.iloc[0],
                             nose=nose_height(*c.T), thick=thickness_and_camber(*c.T)[0]))
    keep = set(pd.read_csv(D / "session_stall_illinois_runs.csv").airfoil)
    lift = pd.read_csv(D / "uiuc_experimental_lift.csv")
    lift = lift[(lift.config == "clean") & lift.asb_name.isin(keep)]
    shapes = {n: asb.Airfoil(n).coordinates for n in keep}
    for _, g in lift.groupby(["volume", "file", "run_file", "Re"], sort=False):
        r, c = details(g.alpha.values, g.CL.values), shapes[g.asb_name.iloc[0]]
        if r:
            rows.append(dict(r, set="Illinois", shape=g.asb_name.iloc[0], Re=g.Re.iloc[0],
                             nose=nose_height(*c.T), thick=thickness_and_camber(*c.T)[0]))
    return pd.DataFrame(rows)


def left_out_auc(t, columns):
    """Ridge logistic fit on all other airfoils, scored on the one left out. Returns the AUC over all runs."""
    z = t[columns].values.astype(float)
    x, y, out = np.c_[np.ones(len(t)), (z - z.mean(0)) / z.std(0)], t.stuck.values.astype(float), np.zeros(len(t))
    for h in t["shape"].unique():
        m, b = (t["shape"] == h).values, np.zeros(x.shape[1])
        for _ in range(25):
            with np.errstate(all="ignore"):  # Apple's BLAS raises false warnings here
                p = 1 / (1 + np.exp(-np.clip(x[~m] @ b, -30, 30)))
                hess = (x[~m].T * (p * (1 - p))) @ x[~m] + np.diag([1e-6] + [0.5] * (len(b) - 1))
                b += np.linalg.solve(hess, x[~m].T @ (y[~m] - p) - np.r_[0, 0.5 * b[1:]])
        out[m] = (x[m] * b).sum(1)
    return auc(t.stuck.values, out)


def tested_runs():
    """Illinois plus the new shapes of both locked sets: no airfoil twice."""
    i = pd.read_csv(D / "session_stall_illinois_runs.csv").rename(
        columns={"airfoil": "shape", "y125": "nose", "trap": "stuck"}).assign(set="Illinois")
    p = pd.read_csv(D / "session_stall_princeton_runs.csv").rename(columns={"thickness": "thick"})
    v = pd.read_csv(D / "session_stall_vol5_runs.csv")
    v = v[v.plain & ~v["shape"].isin(["e387", "s1223"])]
    c = pd.read_csv(D / "uiuc_vol5_coords.csv")
    c = c[c.kind.str.contains("meas|actual", case=False)]
    v = v.assign(thick=v["shape"].map({n: thickness_and_camber(g.x.values, g.y.values)[0] for n, g in c.groupby("shape")}))
    a = pd.concat([i, p[p.new].assign(set="Princeton new"), v.assign(set="Volume 5 new")])
    return a[["set", "shape", "Re", "nose", "thick", "stuck"]].reset_index(drop=True)


def count(d):
    return f"{int(d.stuck.sum())}/{len(d)} runs, {int(d.groupby('shape').stuck.max().sum())}/{d['shape'].nunique()} airfoils"


def difference_and_p(d):
    """Blunt minus other mean stuck share, and the share of all label choices at least that large."""
    s = d.groupby("shape").agg(x=("stuck", "mean"), nose=("nose", "first"))
    x, blunt = s.x.values.astype(float), (s.nose > 2).values
    return x[blunt].mean() - x[~blunt].mean(), exact_p(x, blunt)


if __name__ == "__main__":
    t = older_sets()
    t.round(4).to_csv(D / "session_stall_explore_runs.csv", index=False)
    t["g"], t["log_re"] = group(t.nose), np.log10(t.Re / 1e5)
    print(f"1. {len(t)} runs of the two older sets. Median degrees swept past stall:",
          t.groupby("g").past.median().round(1).to_dict())
    for c in (4, 6):
        print(f"   runs that went {c} degrees or more past stall:", {g: count(t[(t.past >= c) & (t.g == g)]) for g in GROUPS})
    k = t[t.stuck]
    print(f"2. {len(k)} stuck runs: median free {k.free.median():.1f} degrees below stall, by 4 degrees {(k.free <= 4).mean():.0%}, "
          f"by 6 {(k.free <= 6).mean():.0%}, worst {k.free.max():.0f}")
    for c in (["drop"], ["thick"], ["nose"], ["nose", "drop"], ["nose", "thick"], ["nose", "past"]):
        print("   AUC, airfoil left out, Re +", " + ".join(c), round(left_out_auc(t, ["log_re"] + c), 2))
    a = tested_runs()
    a["g"] = group(a.nose)
    print("3. nose 1.6 or less:", count(a[a.nose <= 1.6]), "| under 9 percent thick:", count(a[a.thick < 9]),
          "| either:", count(a[(a.nose <= 1.6) | (a.thick < 9)]))
    for s, d in [*a.groupby("set"), ("all", a)]:
        print(f"   9 percent or thicker, {s}:", {g: count(d[(d.thick >= 9) & (d.g == g)]) for g in GROUPS})
    for s in ("Princeton new", "Volume 5 new"):
        d = a[a.set == s]
        real, p = difference_and_p(d)
        print(f"4. {s}: difference {real:.3f}, exact p {p:.3f}; without",
              {h: round(difference_and_p(d[d["shape"] != h])[1], 3) for h in d[d.stuck & (d.nose > 2)]["shape"].unique()})
