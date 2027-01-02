"""
Checks a reviewer asked for after the three locked stall tests (exploratory: no rule was written first).

  1. Third test, only the runs whose sticking nobody had counted before the lock (tripped Illinois runs).
  2. Does the total lift lost past stall warn as well as the sudden loss does?
  3. The four rules of the third test at other limits for "stuck".
  4. Each airfoil of the clean set predicted from all the others.
  5. The check by eye, in full.
  6. Stuck runs whose only low points are far below the stall angle, and how far down the others came free.
  7. Loops that close above the stall angle, which the stuck rule does not count.

Run: .venv/bin/python benchmark/session_stall_followup.py
"""
import numpy as np
import pandas as pd

from session_stall_cause import D, runs
from session_stall_explore import count, difference_and_p, left_out_auc, tested_runs
from session_stuck_in_stall import GROUPS, auc, auc_range, group, nose_height, read_run
from session_sudden_drop import LIMITS, held_out, sudden_loss


def counts(t):
    size = pd.cut(t["drop"], [-1, *LIMITS, 9], right=False, labels=["gentle", "between", "sudden"])
    return {k: f"{int(g.sum())} of {len(g)}" for k, g in t.stuck.groupby(size, observed=False)}


def sudden_against_total(t, n_boot=2000):
    """AUC of each measure, and the 95 percent range of the difference, whole airfoils resampled."""
    t = t.reset_index(drop=True)
    rng, rows, diff = np.random.default_rng(0), list(t.groupby("shape").indices.values()), []
    for _ in range(n_boot):
        b = t.iloc[np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])]
        if 0 < b.stuck.sum() < len(b):
            diff.append(auc(b.stuck.values, b["drop"]) - auc(b.stuck.values, b.total))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return f"sudden {auc(t.stuck.values, t['drop']):.3f}, total {auc(t.stuck.values, t.total):.3f}, difference {lo:+.3f} to {hi:+.3f}"


def stuck_runs():
    """Every stuck run: where the low lift starts and where lift is back, in degrees below the stall angle."""
    rows = []
    for used, source in (("explored", runs()), ("test", held_out())):
        for where, shape, _, Re, alpha, cl in source:
            run = read_run(alpha, cl)
            if run is None or not (run[2] > 0.15).any():
                continue
            order = np.argsort(-run[1], kind="stable")
            below, low = run[0] - run[1][order], run[2][order] > 0.15
            i = int(np.argmax(low))
            back = below[i:][~low[i:]]
            rows.append((used, where, shape, Re, below[i], back[0] if len(back) else np.nan, run[2].max(), sudden_loss(alpha, cl)[0]))
    return pd.DataFrame(rows, columns=["used", "set", "shape", "Re", "start", "free", "gap", "drop"])


def any_loop():
    """Every usable run, with the way-back points from 2 degrees below the stall angle to the top of the sweep that are 0.15 low."""
    rows = []
    for used, source in (("clean", runs()), ("test", held_out())):
        for where, shape, c, Re, alpha, cl in source:
            run = read_run(alpha, cl)
            if run is None:
                continue
            k = int(alpha.argmax())
            up = np.argsort(alpha[:k + 1], kind="stable")
            a, back = alpha[k + 1:], cl[k + 1:]
            near = (a > run[0] - 2) & (a >= alpha[:k + 1].min())
            low = np.interp(a[near], alpha[:k + 1][up], cl[:k + 1][up]) - back[near] > 0.15
            rows.append((used, where, shape, np.nan if c is None else nose_height(*c.T), (run[2] > 0.15).any(), low.any(), low.sum() > 1,
                         sudden_loss(alpha, cl)[0]))
    return pd.DataFrame(rows, columns=["used", "set", "shape", "nose", "stuck", "loop", "loop2", "drop"])


if __name__ == "__main__":
    t = pd.read_csv(D / "session_sudden_drop_runs.csv")
    clean, test = (t[t.used == u].reset_index(drop=True) for u in ("explored", "test"))
    blind = test[test.set == "Illinois, tripped"].reset_index(drop=True)
    lo, hi = auc_range(blind, blind["drop"])
    print(f"1. never counted before: {len(blind)} runs, {blind['shape'].nunique()} airfoils, {int(blind.stuck.sum())} stuck;",
          counts(blind), f"AUC {auc(blind.stuck.values, blind['drop']):.2f} ({lo:.2f} to {hi:.2f})")
    for name, d in (("clean", clean), ("test", test), ("test without S1223", test[test["shape"] != "s1223"])):
        print(f"2. {name}:", sudden_against_total(d))
    for g in (0.10, 0.15, 0.20):
        d = test.assign(stuck=test.gap > g)
        lost = d[d.total >= 0.2]
        print(f"3. stuck above {g:.2f}:", counts(d), f"AUC {auc(d.stuck.values, d['drop']):.2f},"
              f" among runs that lost 0.20 in all {auc(lost.stuck.values, lost['drop']):.2f}")
    lost = clean[clean.total >= 0.3]
    slow = lost[lost["drop"] < LIMITS[0]]
    print(f"   clean runs that lost 0.3 or more in all: {len(lost)}, AUC {auc(lost.stuck.values, lost['drop']):.2f};",
          f"never 0.20 within one degree: {len(slow)}, {int(slow.stuck.sum())} stuck")
    n = clean[clean.nose.notna()].assign(log_re=lambda x: np.log10(x.Re / 1e5)).reset_index(drop=True)
    print("4.", {" + ".join(c): round(left_out_auc(n, ["log_re", *c]), 3) for c in (["nose"], ["drop"], ["total"], ["nose", "drop"])})
    eye = pd.read_csv(D / "session_stall_by_eye.csv")
    print("5. L loop, D doubtful, N none\n", pd.crosstab(eye.stuck, eye.eye).to_string())
    s = stuck_runs()
    far = s[s.start > 2]
    print("6. counted as stuck only because of a point more than 2 degrees below the stall angle:\n", far.round(2).to_string(index=False))
    real = s[s.start <= 2]
    for k, g in [("the rest", real), ("sudden", real[real["drop"] >= LIMITS[1]]), ("S1223", real[real["shape"] == "s1223"]),
                 ("all but S1223", real[real["shape"] != "s1223"])]:
        print(f"   {k}: {len(g)} runs, free by", {d: f"{(g.free <= d).mean():.0%}" for d in (2, 4, 6, 8, 10)},
              f"degrees below stall, median {g.free.median():.1f}, worst {g.free.max():.1f}")
    fixed = test.assign(stuck=test.stuck & ~pd.MultiIndex.from_arrays([test["shape"], test.Re.round()]).isin(
        list(zip(far["shape"], far.Re.round()))))
    lo, hi = auc_range(fixed, fixed["drop"])
    print(f"   third test without them:", counts(fixed), f"AUC {auc(fixed.stuck.values, fixed['drop']):.2f} ({lo:.2f} to {hi:.2f})")
    a = tested_runs()
    a = a[a.set != "Illinois"]
    a.loc[a["shape"].isin(far[far.used == "explored"]["shape"]), "stuck"] = False  # its other runs are free
    print("   both nose tests without them:", {g: count(a[group(a.nose) == g]) for g in GROUPS})
    print("   Volume 5: difference, exact p", np.round(difference_and_p(a[a.set == "Volume 5 new"]), 3))
    w = any_loop()
    w["g"] = group(w.nose)
    c = w[w.used == "clean"]
    print("7. loops anywhere near or above stall, clean set (loop2: at least two low points)")
    print(c.groupby("g")[["stuck", "loop", "loop2"]].sum().assign(runs=c.groupby("g").size()).loc[GROUPS].to_string())
    print("   airfoils:", {g: {k: int(d.groupby("shape")[k].max().sum()) for k in ("stuck", "loop", "loop2")} | {"of": d["shape"].nunique()}
                          for g, d in c.groupby("g")})
    for name, d in w.groupby("used"):
        d = d.reset_index(drop=True)
        for k in ("loop", "loop2"):
            lo, hi = auc_range(d.assign(stuck=d[k]), d["drop"])
            print(f"   {name}, {k}:", counts(d.assign(stuck=d[k])), f"AUC {auc(d[k].values, d['drop']):.2f} ({lo:.2f} to {hi:.2f})")
    for s, d in c[c.set != "Illinois"].groupby("set"):
        print(f"   {s}:", {g: f"{int(x.loop.sum())} of {len(x)} runs, {int(x.groupby('shape').loop.max().sum())} of {x['shape'].nunique()} airfoils"
                            for g, x in d.groupby("g")})
