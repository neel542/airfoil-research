"""
Plan session-2027-01-01, entry 2: how big must a promised drag saving be before the tunnel agrees?

Every pair of different airfoils at the same lift and Reynolds band: does the tunnel name the same winner as
NeuralFoil (or XFoil), and how does that depend on how big a saving the tool promised? Explored on Princeton, tested on
the Illinois airfoils that Princeton never had. Rules locked in the plan first.

Inputs : data/xfoil_decomposition.csv
Output : data/session_who_wins.csv, one row per tool and size of promise (both tunnels, Princeton marked as exploring)
Run    : python benchmark/session_who_wins.py
"""
import os

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
LIFTS = np.round(np.arange(0.2, 1.21, 0.1), 2)
EDGES = [0, 0.02, 0.05, 0.10, 0.20, 0.40, 99]
LABELS = ["0-2%", "2-5%", "5-10%", "10-20%", "20-40%", "over 40%"]


def drag_at_lifts(cl, cd):
    """ln(CD) at LIFTS between the lowest and highest CL of the curve; NaN outside the range."""
    ok = np.isfinite(cl) & np.isfinite(cd) & (cd > 0)
    cl, cd = cl[ok], cd[ok]
    none = np.full(len(LIFTS), np.nan)
    if len(cl) < 4 or cl.argmax() <= cl.argmin():
        return none
    c, l = cl[cl.argmin():cl.argmax() + 1], np.log(cd[cl.argmin():cl.argmax() + 1])
    rising = np.r_[True, np.diff(np.maximum.accumulate(c)) > 1e-6]
    c, l = c[rising], l[rising]
    return np.where((LIFTS >= c[0]) & (LIFTS <= c[-1]), np.interp(LIFTS, c, l), np.nan)


def curves(d):
    rows = []
    for (polar, band), g in d.groupby(["polar", "Re_bin"]):
        g = g.sort_values("alpha")
        wt, nf, xf = (drag_at_lifts(g[f"{s}_CL"].values, g[f"{s}_CD"].values) for s in ("WT", "NF", "XF"))
        rows += [(polar, g.airfoil.iloc[0], band, c, wt[k], nf[k], xf[k]) for k, c in enumerate(LIFTS)
                 if np.isfinite(wt[k]) and np.isfinite(nf[k])]
    return pd.DataFrame(rows, columns="polar airfoil band CL wt nf xf".split())


def pairs(q):
    out = []
    for _, g in q.groupby(["band", "CL"]):
        i, j = np.triu_indices(len(g), 1)
        a = g.airfoil.values
        out.append(pd.DataFrame({"a": a[i], "b": a[j], **{s: g[s].values[i] - g[s].values[j] for s in ("wt", "nf", "xf")}}))
    return pd.concat(out, ignore_index=True)


def score(p, tool, weights, ia, ib):
    size = p[tool].abs().values
    right = (np.sign(p[tool]) == np.sign(p.wt)).values.astype(float)
    rows = []
    for name, lo, hi in list(zip(LABELS, EDGES[:-1], EDGES[1:])) + [("under 5%", 0, 0.05)]:
        m = (size >= lo) & (size < hi)
        boot = [np.average(right[m], weights=w[ia[m]] * w[ib[m]]) for w in weights if (w[ia[m]] * w[ib[m]]).sum() > 0]
        rows.append((name, int(m.sum()), 100 * right[m].mean(), *np.percentile(boot or [np.nan], [2.5, 97.5]) * 100,
                     100 * np.mean(p.wt.values[m] * np.sign(p[tool].values[m])) / size[m].mean()))
    return pd.DataFrame(rows, columns="promised pairs right low high real_share".split())


def favourite(q, rng, among=None, draws=400, n=10):
    """Pick the tool's favourite of n airfoils: saving promised and delivered against the average of the n."""
    got = []
    for _, g in q.sort_values("polar").drop_duplicates(["band", "CL", "airfoil"]).groupby(["band", "CL"]):
        if len(g) < 12:
            continue
        g = g if among is None else g[g.airfoil.isin(among)]
        if len(g) < n:
            continue
        nf, wt = g.nf.values, g.wt.values
        for _ in range(draws):
            k = rng.choice(len(g), n, replace=False)
            w = k[nf[k].argmin()]
            got.append((nf[k].mean() - nf[w], wt[k].mean() - wt[w], wt[w] == wt[k].min()))
    return np.mean(got, axis=0)


def main():
    d = pd.read_csv(os.path.join(DATA, "xfoil_decomposition.csv"))
    seen = set(d[d.tunnel == "Princeton"].airfoil)
    sets = {"Illinois (test)": d[(d.tunnel == "UIUC") & ~d.airfoil.isin(seen)], "Princeton (exploring)": d[d.tunnel == "Princeton"]}
    keep = []
    for where, x in sets.items():
        q = curves(x)
        p = pairs(q)
        same = p[p.a == p.b].wt.abs()
        p = p[p.a != p.b].reset_index(drop=True)
        names = np.array(sorted(set(p.a) | set(p.b)))
        ia, ib = np.searchsorted(names, p.a), np.searchsorted(names, p.b)
        rng = np.random.default_rng(0)
        w = [np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(1000)]
        print(f"\n{where}: {x.airfoil.nunique()} airfoils, {x.polar.nunique()} polars, {len(x)} rows; curves used {q.polar.nunique()} on {q.airfoil.nunique()} airfoils; "
              f"same airfoil measured again differs by {100 * same.median():.1f}% (median, n={len(same)})")
        for tool, label in (("nf", "NeuralFoil"), ("xf", "XFoil")):
            ok = p[tool].notna().values
            s = score(p[ok].reset_index(drop=True), tool, w, ia[ok], ib[ok])
            keep.append(s.assign(tool=label, tunnel=where))
            print(label); print(s.round(1).to_string(index=False))
        promised, real, best = favourite(q, np.random.default_rng(1))
        print(f"favourite of 10: promised {100 * promised:.1f}%, delivered {100 * real:.1f}% ({100 * real / promised:.0f}% of it), truly the best {100 * best:.0f}% of the time")
        if where.startswith("Illinois"):
            s = keep[0].set_index("promised").right
            print(f"MAIN: 2a under 5% right {s['under 5%']:.1f}% (needs < 65) | 2b 10-20% right {s['10-20%']:.1f}% (needs >= 80) -> "
                  f"{'PASS' if s['under 5%'] < 65 and s['10-20%'] >= 80 else 'FAIL'}")
    pd.concat(keep).to_csv(os.path.join(DATA, "session_who_wins.csv"), index=False)


if __name__ == "__main__":
    main()
