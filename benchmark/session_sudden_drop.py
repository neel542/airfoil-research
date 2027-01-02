"""
Plan session-2027-01-01, entry 9: does a sudden lift loss on the way up warn of a run that stays stuck on the way back?

Sudden loss = the largest fall in lift coefficient within any one degree past the stall angle, going up. The limits (0.20 and
0.30) come from the 438 clean runs of entry 7. The test uses runs that were not among them: tripped Illinois runs, Princeton
runs on airfoils Illinois also tested, and the repeated, flapped, Gurney and tripped runs of Volume 5. Flat plates are left out.

Outputs: data/session_sudden_drop_runs.csv   one row per usable run, clean and held out
Run    : .venv/bin/python benchmark/session_sudden_drop.py
"""
import aerosandbox as asb
import numpy as np
import pandas as pd

from session_stall_cause import D, runs
from session_stuck_in_stall import auc, auc_range, group, nose_height, read_run
from session_stuck_vol5 import NEW, read_file

LIMITS = (0.20, 0.30)


def sudden_loss(alpha, cl):
    """(largest fall in CL within one degree, total fall) past the stall angle on the way up."""
    k = int(alpha.argmax())
    order = np.argsort(alpha[:k + 1], kind="stable")
    a, c = alpha[:k + 1][order], cl[:k + 1][order]
    stall = alpha[:k + 1][int(np.argmax(cl[:k + 1]))]
    grid = np.linspace(stall, a[-1] - 1, 200)  # a usable run goes at least one degree past stall
    return max((np.interp(grid, a, c) - np.interp(grid + 1, a, c)).max(), 0), c.max() - c[a >= stall].min()


def held_out():
    lift = pd.read_csv(D / "uiuc_experimental_lift.csv")
    for (*_, name, Re), g in lift[lift.config != "clean"].groupby(["volume", "file", "run_file", "asb_name", "Re"], sort=False):
        yield "Illinois, tripped", name, asb.Airfoil(name).coordinates, Re, g.alpha.values, g.CL.values
    done = set(pd.read_csv(D / "session_stall_princeton_runs.csv").query("new").file)
    coords = {n: g[["x", "y"]].values for n, g in pd.read_csv(D / "soartech8_measured_coords.csv").groupby("dap_name", sort=False)}
    lift = pd.read_csv(D / "soartech8_experimental_lift.csv")
    for _, g in lift[~lift.file.isin(done) & (lift.model != "FLAT PLATE")].groupby("file", sort=False):
        n = g.asb_name.iloc[0]
        yield ("Princeton, repeated airfoils", n if isinstance(n, str) else g.dap_name.iloc[0], coords.get(g.dap_name.iloc[0]),
               g.Re.iloc[0], g.alpha.values, g.CL.values)
    c = pd.read_csv(D / "uiuc_vol5_coords.csv")
    coords = {n: g[["x", "y"]].values for n, g in c[c.kind == "measured"].groupby("shape", sort=False)}
    for path in sorted((D / "uiuc_lsat_vol5").glob("*_lift.dat")):
        f = path.name[:-9]
        shape = f.split("_")[0]
        if shape != "fp" and not (shape in NEW and f in (shape, shape + "_fp0")):
            for Re, a in read_file(path):
                yield "Volume 5, modified or repeated", shape, coords.get(shape), Re, a[:, 0], a[:, 1]


def table(source):
    rows = []
    for where, name, c, Re, alpha, cl in source:
        run = read_run(alpha, cl)
        if run:
            drop, total = sudden_loss(alpha, cl)
            rows.append(dict(set=where, shape=name, Re=Re, nose=np.nan if c is None else nose_height(*c.T), gap=run[2].max(),
                             stuck=bool((run[2] > 0.15).any()), drop=drop, total=total))
    return pd.DataFrame(rows)


def score(t, name):
    a, (lo, hi) = auc(t.stuck.values, t["drop"]), auc_range(t, t["drop"])
    gentle, sudden = t[t["drop"] < LIMITS[0]], t[t["drop"] >= LIMITS[1]]
    lost = t[t.total >= 0.2].reset_index(drop=True)
    print(f"{name}: {len(t)} runs, {t['shape'].nunique()} airfoils, {int(t.stuck.sum())} stuck | AUC {a:.2f} ({lo:.2f} to {hi:.2f})"
          f" | gentle {int(gentle.stuck.sum())}/{len(gentle)} stuck | between {int((t.stuck & (t['drop'] >= LIMITS[0]) & (t['drop'] < LIMITS[1])).sum())}"
          f"/{len(t) - len(gentle) - len(sudden)} | sudden {int(sudden.stuck.sum())}/{len(sudden)} stuck"
          f" | among {len(lost)} runs that lost 0.2 or more: AUC {auc(lost.stuck.values, lost['drop']):.2f}")
    n = t[t.nose.notna()].reset_index(drop=True)
    print(f"    nose height on the same runs: AUC {auc(n.stuck.values, n.nose):.2f}")
    return a >= .8 and lo > .65, gentle.stuck.mean() <= .05, sudden.stuck.mean() >= .4, auc(lost.stuck.values, lost["drop"]) >= .7


def main():
    clean, test = table(runs()), table(held_out())
    pd.concat([clean.assign(used="explored"), test.assign(used="test")]).round(4).to_csv(D / "session_sudden_drop_runs.csv", index=False)
    score(clean, "clean runs, where the limits come from")
    ok = score(test, "held-out runs, the test")
    print("9a, 9b, 9c, 9d:", ["pass" if v else "FAIL" for v in ok])
    for s, g in test.groupby("set"):
        if g.stuck.any():
            score(g.reset_index(drop=True), "  " + s)
    t = test.assign(group=group(test.nose))
    print(t.groupby("group").stuck.agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
