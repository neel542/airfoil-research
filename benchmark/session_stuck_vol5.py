"""
Plan session-2027-01-01, entry 3: does the nose rule hold on Illinois Volume 5?

Same "stuck" rule and same nose height as entry 1, on the airfoils of Volume 5 that the project had never used. The rules
were locked before any lift value in these files was opened.

Inputs : data/uiuc_lsat_vol5/*_lift.dat   raw files from https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/
         data/uiuc_vol5_coords.csv        drawn and measured shapes, report pages 317 to 337
         data/session_stall_princeton_runs.csv, data/session_xfoil_loops_vol5.csv
Output : data/session_stall_vol5_runs.csv, one row per usable run
Run    : python benchmark/session_stuck_vol5.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from session_stuck_in_stall import DATA, GAPS, auc, exact_p, group, nose_height, read_run

NEW = ["ag12", "ag16", "ag24", "ag35-r", "ag40d-02r", "ag455ct-02r", "cal1215j", "cal2263m", "cal4014l", "ma409",
       "naca43012a", "s8064", "s9000"]


def read_file(path):
    """[(Re, rows of alpha, CL, CM)] in the order they were measured."""
    number, runs, want_re = re.compile(r"-?[\d.]+"), [], False
    for line in open(path, errors="replace").read().replace("\r", "").split("\n"):
        p = line.split()
        if line.strip().startswith("Average Reynolds"):
            want_re = True
        elif want_re:
            if len(p) == 1 and number.fullmatch(p[0]):
                runs.append((float(p[0]), []))
                want_re = False
        elif runs and len(p) == 3 and all(map(number.fullmatch, p)):
            runs[-1][1].append([float(v) for v in p])
    return [(Re, np.array(rows)) for Re, rows in runs if rows]


def both_sets_p(a, b, n=20000, seed=0):
    """Blunt minus others, Princeton and Volume 5 together, nose labels shuffled inside each set."""
    rng, f = np.random.default_rng(seed), lambda m1, m2: np.r_[a[0][m1], b[0][m2]].mean() - np.r_[a[0][~m1], b[0][~m2]].mean()
    T = f(a[1], b[1])
    return T, (1 + sum(f(rng.permutation(a[1]), rng.permutation(b[1])) >= T - 1e-12 for _ in range(n))) / (n + 1)


def main():
    c = pd.read_csv(os.path.join(DATA, "uiuc_vol5_coords.csv"))
    nose = {(s, k): nose_height(g.x.values, g.y.values) for (s, k), g in c.groupby(["shape", "kind"], sort=False)}
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA, "uiuc_lsat_vol5", "*_lift.dat"))):
        f = os.path.basename(path)[:-9]
        shape = f.split("_")[0]
        for Re, a in read_file(path):
            run = read_run(a[:, 0], a[:, 1])
            if run is None:
                continue
            stall, angle, gap = run
            bad = gap > 0.15
            rows.append({"file": f, "shape": shape, "Re": Re, "nose": nose.get((shape, "measured"), np.nan),
                         "nose_drawn": nose.get((shape, "design"), np.nan), "stall_angle": stall, "worst_gap": gap.max(),
                         "points_stuck": int(bad.sum()), "degrees_below_stall": stall - angle[bad].min() if bad.any() else 0.0,
                         **{f"stuck_{g:.2f}": bool((gap > g).any()) for g in GAPS}})
    t = pd.DataFrame(rows)
    t["stuck"] = t["stuck_0.15"]
    t["plain"] = t.file.isin(list(t["shape"]) + [s + "_fp0" for s in t["shape"]])
    t.to_csv(os.path.join(DATA, "session_stall_vol5_runs.csv"), index=False)

    n = t[t["shape"].isin(NEW) & t.plain].reset_index(drop=True)
    for kind, col in (("measured shapes (the test)", "nose"), ("drawn shapes", "nose_drawn")):
        s = n.groupby("shape").agg(nose=(col, "first"), runs=("stuck", "size"), stuck=("stuck", "sum"), worst=("worst_gap", "max"))
        s["group"], s["share"] = group(s.nose), s.stuck / s.runs
        print(f"\n{kind}: {len(s)} shapes, {len(n)} runs"); print(s.sort_values("nose").round(2).to_string())
        sharp, blunt = s.group == "sharp", (s.group == "blunt").values
        a, b = s.stuck[sharp].sum() == 0, (s.stuck[blunt] > 0).any()
        print(f"3a no sharp one sticks: {a} ({int(s.stuck[sharp].sum())} of {int(s.runs[sharp].sum())} runs) | 3b a blunt one sticks: {b} "
              f"({int((s.stuck[blunt] > 0).sum())} of {int(blunt.sum())} shapes) -> {'PASS' if a and b else 'FAIL'}")
        print(f"blunt minus others, this set alone: {s.share[blunt].mean() - s.share[~blunt].mean():+.3f}, exact p {exact_p(s.share.values, blunt):.3f}")
        if kind.startswith("measured"):
            pr = pd.read_csv(os.path.join(DATA, "session_stall_princeton_runs.csv"))
            q = pr[pr.new].groupby("shape").agg(nose=("nose", "mean"), share=("stuck", "mean"))
            T, p = both_sets_p((q.share.values, (q.nose > 2.0).values), (s.share.values, blunt))
            print(f"Princeton and Volume 5 together: {T:+.3f}, p {p:.4f}")
    lre = np.log10(n.Re / 1e5)
    if 0 < n.stuck.sum() < len(n):
        print(f"AUC of the frozen Illinois nose formula: {auc(n.stuck.values, -5.640 - 1.734 * lre + 1.967 * n.nose):.2f} on {n.stuck.sum()} stuck runs")
    for g in GAPS:
        print(f"gap {g:.2f}: stuck runs {int(n[f'stuck_{g:.2f}'].sum())} on {sorted(n['shape'][n[f'stuck_{g:.2f}']].unique())}")
    print("\nseen before:", {s: f"{int(x.stuck.sum())} of {len(x)}" for s, x in t[t.plain & t["shape"].isin(["e387", "s1223"])].groupby("shape")})
    other = t[~t.plain | t["shape"].eq("fp")]
    print("flaps, Gurney flaps, trips and flat plates:", {f: f"{int(x.stuck.sum())} of {len(x)}" for f, x in other.groupby("file")})
    if not os.path.exists(os.path.join(DATA, "session_xfoil_loops_vol5.csv")):
        return
    xf = pd.read_csv(os.path.join(DATA, "session_xfoil_loops_vol5.csv"))
    m = n.assign(k=n.Re.round(1)).merge(xf.assign(k=xf.Re.round(1))[["shape", "k", "xfoil_stuck"]], on=["shape", "k"], how="left")
    print("XFoil swept up and back (rows) against the tunnel:"); print(pd.crosstab(m.xfoil_stuck.fillna("no answer"), m.stuck).to_string())


if __name__ == "__main__":
    main()
