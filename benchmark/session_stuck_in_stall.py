"""
Plan session-2027-01-01, entry 1: which wings stay stuck in stall?

Each Princeton (SoarTech 8) lift run goes up past stall and comes back. A run is STUCK if, more than 0.25 degrees below
the stall angle, a measured point on the way back has CL more than 0.15 under the way up. Tested on shapes the Illinois
data did not have, against the height of the nose (upper surface at 1.25% chord). Rules locked in the plan first.

Inputs : data/soartech8_experimental_lift.csv, data/soartech8_measured_coords.csv, data/soartech8_kulfan_fit.csv,
         data/session_stall_illinois_runs.csv (the exploring that the rules came from)
Output : data/session_stall_princeton_runs.csv, one row per usable run
Run    : python benchmark/session_stuck_in_stall.py
"""
import os
from itertools import combinations

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
GAPS = (0.10, 0.15, 0.20)
GROUPS = ["sharp", "middle", "blunt"]


def nose_height(x, y):
    """Upper surface at 1.25% chord above the nose point, percent of chord."""
    i = int(np.argmin(x))
    xs = (x - x.min()) / (x.max() - x.min())
    order = np.argsort(xs[:i + 1])
    return 100 * (np.interp(0.0125, xs[:i + 1][order], y[:i + 1][order]) - y[i])


def group(nose):
    return pd.cut(nose, [0, 1.6, 2.0, 99], labels=GROUPS).astype(str)


def read_run(alpha, cl):
    """None if the run is not usable, else stall angle and the lift missing at each way-back point below it."""
    k = int(alpha.argmax())
    ua, uc, da, dc = alpha[:k + 1], cl[:k + 1], alpha[k + 1:], cl[k + 1:]
    stall = ua[int(np.argmax(uc))]
    if len(ua) < 10 or len(da) < 6 or alpha[k] - stall < 1.0 or da.min() > stall - 3:
        return None
    order = np.argsort(ua, kind="stable")
    below = (da < stall - 0.25) & (da >= ua.min())
    if not below.any():
        return None
    return stall, da[below], np.interp(da[below], ua[order], uc[order]) - dc[below]


def exact_p(share, blunt):
    """Chance that a random pick of as many shapes has a mean share at least as high."""
    c = np.array(list(combinations(range(len(share)), int(blunt.sum()))))
    return (share[c].sum(1) >= share[blunt].sum() - 1e-9).mean()


def auc(stuck, score):
    rank = pd.Series(score).rank().values
    n = stuck.sum()
    return (rank[stuck].sum() - n * (n + 1) / 2) / (n * (len(stuck) - n))


def auc_range(t, score, n_boot=2000, seed=0):
    rng, rows = np.random.default_rng(seed), [np.flatnonzero((t["shape"] == s).values) for s in t["shape"].unique()]
    s, y, out = score.values, t.stuck.values, []
    for _ in range(n_boot):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        if 0 < y[i].sum() < len(i):
            out.append(auc(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    lift = pd.read_csv(os.path.join(DATA, "soartech8_experimental_lift.csv"))
    coords = pd.read_csv(os.path.join(DATA, "soartech8_measured_coords.csv"))
    fit = pd.read_csv(os.path.join(DATA, "soartech8_kulfan_fit.csv")).set_index("model")
    ill = pd.read_csv(os.path.join(DATA, "session_stall_illinois_runs.csv"))
    nose = {n: nose_height(g.x.values, g.y.values) for n, g in coords.groupby("dap_name", sort=False)}
    rows = []
    for f, g in lift.groupby("file", sort=False):
        if g.model.iloc[0] == "FLAT PLATE":
            continue
        run = read_run(g.alpha.values, g.CL.values)
        if run is None:
            continue
        stall, angle, gap = run
        asb, dap = g.asb_name.iloc[0], g.dap_name.iloc[0]
        bad = gap > 0.15
        rows.append({"file": f, "model": g.model.iloc[0], "shape": asb if isinstance(asb, str) else dap, "Re": g.Re.iloc[0],
                     "nose": nose.get(dap, np.nan), "thickness": 100 * fit.meas_thickness.get(g.model.iloc[0], np.nan),
                     "stall_angle": stall, "worst_gap": gap.max(), "points_stuck": int(bad.sum()),
                     "degrees_below_stall": stall - angle[bad].min() if bad.any() else 0.0,
                     **{f"stuck_{c:.2f}": bool((gap > c).any()) for c in GAPS}})
    t = pd.DataFrame(rows)
    t["stuck"] = t["stuck_0.15"]
    t["new"] = ~t["shape"].isin(set(ill.airfoil))
    t.to_csv(os.path.join(DATA, "session_stall_princeton_runs.csv"), index=False)

    n = t[t.new].reset_index(drop=True)
    s = n.groupby("shape").agg(nose=("nose", lambda v: v.groupby(n.model[v.index]).first().mean()), thickness=("thickness", "mean"),
                               runs=("stuck", "size"), stuck=("stuck", "sum"), worst=("worst_gap", "max"))
    s["group"] = pd.Categorical(group(s.nose), GROUPS)
    s["share"] = s.stuck / s.runs
    print(f"new shapes {len(s)}, runs {len(n)}, stuck runs {n.stuck.sum()}")
    print(s.groupby("group", observed=True).agg(shapes=("runs", "size"), runs=("runs", "sum"), stuck_runs=("stuck", "sum"),
                                                stuck_shapes=("stuck", lambda v: (v > 0).sum())).to_string())
    print(s[s.stuck > 0].sort_values("nose").round(2).to_string())
    blunt, share = (s.group == "blunt").values, s.share.values
    diff = lambda b: share[b].mean() - share[~b].mean()
    rng, T = np.random.default_rng(0), diff(blunt)
    p = (1 + sum(diff(rng.permutation(blunt)) >= T - 1e-12 for _ in range(20000))) / 20001
    print(f"MAIN: blunt minus others T = {T:.3f}, one-sided p = {p:.4f} -> {'PASS' if p < 0.05 else 'FAIL'}")
    lre = np.log10(n.Re / 1e5)
    for name, score in [("nose", -5.640 - 1.734 * lre + 1.967 * n.nose), ("thickness", -6.914 - 1.846 * lre + 0.485 * n.thickness)]:
        if 0 < n.stuck.sum() < len(n):
            lo, hi = auc_range(n, score)
            print(f"AUC, frozen Illinois {name} formula: {auc(n.stuck.values, score):.2f} ({lo:.2f} to {hi:.2f})")
    for c in GAPS:
        g = n.groupby("shape")[f"stuck_{c:.2f}"].sum().reindex(s.index)
        print(f"gap {c:.2f}: " + ", ".join(f"{k} {int(g[s.group == k].sum())} runs on {int((g[s.group == k] > 0).sum())} shapes" for k in GROUPS))
    both = pd.DataFrame({"illinois": ill.groupby("airfoil").trap.any(), "princeton": t[~t.new].groupby("shape").stuck.any()}).dropna()
    print("tested in both tunnels:", len(both)); print(pd.crosstab(both.illinois, both.princeton).to_string())
    print(both[both.illinois | both.princeton].to_string())


if __name__ == "__main__":
    main()
