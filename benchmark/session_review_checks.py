"""
Numbers that two reviews of the journal draft (1 January 2027) asked for. Nothing here is a test with a rule.

  1. Drag error at matched lift, with airfoil-resampled intervals (the 4 December comparison had none).
  2. The two archives against each other, split by whether both list the same model name and the same builder. Those
     are most likely the same physical models, carried from Princeton to Illinois.
  3. NeuralFoil's error minus the disagreement between the archives, on the same points.
  4. The favourite of ten in the ranking test, with intervals.
  5. Princeton drag error when n_crit follows that tunnel's own turbulence through Mack's correlation.
  6. The n_crit that removes the mean drag bias, by tunnel and Reynolds band.
  7. Does confidence follow XFoil's error against the tunnel more closely than NeuralFoil's difference from XFoil?
  8. L/D bias below and above Re 80,000, and how far two builds of one Princeton airfoil differ in drag.

Inputs : data/session_matched_cl_points.csv, data/cross_tunnel_comparison.csv, data/soartech8_neuralfoil_validation.csv,
         data/uiuc_lsat (file headers), data/xfoil_decomposition.csv, data/session_ncrit_grid.npz
Output : data/session_review_checks.csv
Run    : python benchmark/session_review_checks.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from session_ncrit_re import interp_cd
from session_who_wins import DATA, curves, favourite, pairs

N_BOOT = 2000


def interval(d, cols, cluster, fn=None, seed=0):
    """Mean of each column (or fn of the means) and its 95 percent interval, resampling whole clusters."""
    g = d.groupby(cluster)
    s, n = g[cols].sum().values, g.size().values
    w = np.random.default_rng(seed).multinomial(len(n), np.full(len(n), 1 / len(n)), N_BOOT).astype(float)
    fn = fn or (lambda m: m[:, 0])
    boot = fn(np.einsum("bi,ij->bj", w, s) / np.einsum("bi,i->b", w, n)[:, None])  # einsum: Apple's BLAS raises false warnings on @
    return float(fn(d[cols].mean().values[None])[0]), *np.percentile(boot, [2.5, 97.5])


def same_model():
    """(princeton label, volume, file) pairs that carry the same airfoil name and builder in both archives."""
    c = pd.read_csv(os.path.join(DATA, "cross_tunnel_comparison.csv"))
    p = pd.read_csv(os.path.join(DATA, "soartech8_neuralfoil_validation.csv"), low_memory=False)
    builder = p.groupby("airfoil_label").builder.first()
    files = {(f.split(os.sep)[-2], f.split(os.sep)[-1].lower()): f for f in glob.glob(os.path.join(DATA, "uiuc_lsat", "*", "*"))}
    letter = lambda s: (re.findall(r"(?<=\d)([A-Z])\b", s.replace(" REPEAT", "").replace(" F0", "")) or [""])[0]
    out = set()
    for lab, vol, f in c[["princeton_label", "uiuc_volume", "uiuc_file"]].drop_duplicates().itertuples(index=False):
        head = [s.strip() for s in open(files[(vol, f.lower())], errors="replace").read().replace("\r", "").split("\n")[:12]]
        name = next(s for s in head if s.lower().startswith("airfoil"))
        by = next(s for s in head if s.lower().startswith("builder")).split(":")[1]
        surnames = lambda s: set(re.findall(r"[A-Z]{4,}", s.upper()))
        u = (re.findall(r"\(([A-Z])\)", name) or [""])[0]
        if surnames(by) == surnames(str(builder[lab])) and letter(lab) in ("", u) and (u in ("", "A") or letter(lab) == u):
            out.add((lab, vol, f))
    return out


def favourite_by_resample(q, boots=200):
    """Delivered over promised saving, and how often the pick is truly the best, resampling airfoils."""
    rng, names = np.random.default_rng(1), q.airfoil.unique()
    got = [favourite(q, rng)] + [favourite(q, rng, rng.choice(names, len(names)), draws=40) for _ in range(boots)]
    r = np.array([(100 * real / promised, 100 * best) for promised, real, best in got])
    return r[0], np.percentile(r[1:], [2.5, 97.5], axis=0)


def mack_error(x):
    """Mean drag error, percent, in Princeton at n_crit 9 and at Mack's n_crit for the two turbulence cut-offs (SoarTech 8, page 6)."""
    p = (x.tunnel == "Princeton").to_numpy()
    logcd = np.log(np.load(os.path.join(DATA, "session_ncrit_grid.npz"))["cd"][p].astype(float))
    error = lambda n: 100 * np.abs(interp_cd(logcd, n) / x.WT_CD[p].to_numpy() - 1).mean()
    out = {"n_crit 9": error(np.full(p.sum(), 9.0))}
    for cut, percent in {"above 0.01 Hz": (0.563, 0.358, 0.188, 0.170), "above 1 Hz": (0.050, 0.064, 0.017, 0.008)}.items():
        n = -8.43 - 2.4 * np.log(np.array(percent) / 100)
        out["Mack, " + cut] = error(np.interp(np.log(x.Re[p]), np.log([60e3, 100e3, 200e3, 300e3]), n))
    return p.sum(), out


def zero_bias_n(x):
    """(tunnel, band, points, n_crit at which the mean drag bias crosses zero)."""
    logcd, n = np.log(np.load(os.path.join(DATA, "session_ncrit_grid.npz"))["cd"].astype(float)), np.arange(3, 15.001, 0.05)
    edges = (40e3, 80e3, 130e3, 180e3, 250e3, 400e3, 550e3)
    for tunnel in ("Princeton", "UIUC"):
        for lo, hi in zip(edges, edges[1:]):
            k = ((x.tunnel == tunnel) & (x.Re >= lo) & (x.Re < hi)).to_numpy()
            if k.any():
                bias = np.array([(interp_cd(logcd[k], np.full(k.sum(), v)) / x.WT_CD[k].to_numpy() - 1).mean() for v in n])
                i = np.flatnonzero((bias[:-1] < 0) & (bias[1:] >= 0))[0]
                yield tunnel, f"{lo / 1e3:.0f} to {hi / 1e3:.0f}k", int(k.sum()), np.interp(0, bias[i:i + 2], n[i:i + 2])


def confidence_links(x, boots=300):
    """(measure, quantity, points, correlation with confidence, low, high) on converged points with |CL| > 0.1."""
    x = x[x.XF_CD.notna() & (x.WT_CL.abs() > 0.1)]
    e = pd.DataFrame({"airfoil": x.airfoil, "conf": x.NF_conf, "XFoil against tunnel": (x.XF_CD / x.WT_CD - 1).abs(),
                      "NeuralFoil against XFoil": (x.NF_CD / x.XF_CD - 1).abs()})
    groups, rng = [g for _, g in e.groupby("airfoil")], np.random.default_rng(0)
    draws = [pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(boots)]
    for method in ("pearson", "spearman"):
        both = lambda q: q[e.columns[2:]].corrwith(q.conf, method=method).to_numpy()
        value, boot = both(e), np.array([both(q) for q in draws])
        for k, name in enumerate(e.columns[2:]):
            yield method, name, len(e), value[k], *np.percentile(boot[:, k], [2.5, 97.5])
        yield method, "difference", len(e), value[0] - value[1], *np.percentile(boot[:, 0] - boot[:, 1], [2.5, 97.5])


def main():
    rows = []
    add = lambda part, group, what, n, v, scale=100: rows.append((part, group, what, n, *(scale * x for x in v)))
    d = pd.read_csv(os.path.join(DATA, "session_matched_cl_points.csv")).dropna(subset=["err_matched_CL"])
    d["cluster"] = d.tunnel + d.airfoil
    cuts = {"all": d.index == d.index, **{t: d.tunnel == t for t in ("UIUC", "Princeton")}}
    cuts |= {f"CL {a} to {b}": (d.WT_CL >= a) & (d.WT_CL < b) for a, b in ((-9, 0), (0, .3), (.3, .6), (.6, .9), (.9, 1.2), (1.2, 9))}
    cuts |= {f"Re {a} to {b}": (d.Re >= a) & (d.Re < b) for a, b in ((0, 80000), (80000, 130000), (130000, 250000), (250000, 10**9))}
    top = d.WT_CL >= 0.8 * d.groupby("polar").WT_CL.transform("max")  # not a ratio: a few polars have only negative lift
    cuts |= {"under 80% of top lift": ~top, "top 20% of lift": top, "UIUC, under 80%": ~top & (d.tunnel == "UIUC"), "UIUC, top 20%": top & (d.tunnel == "UIUC"),
             "Princeton, under 80%": ~top & (d.tunnel == "Princeton"), "Princeton, top 20%": top & (d.tunnel == "Princeton"), "rotor's lift, 0.1 to 0.5": (d.WT_CL >= 0.1) & (d.WT_CL <= 0.5)}
    for name, m in cuts.items():
        for col in ("err_fixed_alpha", "err_matched_CL", "bias_fixed_alpha", "bias_matched_CL"):
            add("matched lift", name, col, int(m.sum()), interval(d[m], [col], "cluster"))
    c = pd.read_csv(os.path.join(DATA, "cross_tunnel_comparison.csv"))
    same = same_model()
    c["same"] = [k in same for k in zip(c.princeton_label, c.uiuc_volume, c.uiuc_file)]
    print("same name and builder:", c[c.same].asb_name.nunique(), "airfoils", int(c.same.sum()), "of", len(c), "points", sorted(c[c.same].asb_name.unique()))
    cols = ["errCD_tunnels", "errCD_NF_vs_uiuc", "errCD_NF_vs_princeton"]
    c[["UIUC over Princeton", *cols]] = np.c_[c.errCD_tunnels, c[cols].abs()]  # the saved columns are signed
    fast, slow = c.Re_princeton >= 180000, c.Re_princeton < 130000
    for name, m in {"all": c.same | ~c.same, "same model": c.same, "other": ~c.same, "same model, Re 200,000 up": c.same & fast,
                    "other, Re 200,000 up": ~c.same & fast, "same model, Re to 100,000": c.same & slow, "Re 200,000 up": fast, "Re 300,000": c.Re_bin.astype(str).str.startswith("300")}.items():
        for col in ["UIUC over Princeton", *cols]:
            add("archives", name, col, int(m.sum()), interval(c[m], [col], "asb_name"))
        for k, col in enumerate(cols[1:]):
            add("archives", name, col + " minus archives", int(m.sum()), interval(c[m], [col, cols[0]], "asb_name", lambda z: z[:, 0] - z[:, 1]))
    x = pd.read_csv(os.path.join(DATA, "xfoil_decomposition.csv"))
    seen = set(x[x.tunnel == "Princeton"].airfoil)
    for name, q in {"UIUC (test)": x[(x.tunnel == "UIUC") & ~x.airfoil.isin(seen)], "Princeton": x[x.tunnel == "Princeton"]}.items():
        v, ci = favourite_by_resample(curves(q))
        for k, what in enumerate(("delivered share of promised", "truly the best")):
            add("favourite of ten", name, what, q.airfoil.nunique(), (v[k], ci[0][k], ci[1][k]), 1)
    n, errors = mack_error(x)
    for name, e in errors.items():
        add("Mack n_crit", name, "mean drag error, Princeton", int(n), (e, np.nan, np.nan), 1)
    for tunnel, band, n, v in zero_bias_n(x):
        add("zero-bias n_crit", f"{tunnel}, {band}", "n_crit", n, (v, np.nan, np.nan), 1)
    for method, name, n, *v in confidence_links(x):
        add("confidence follows", name, method, n, v, 1)
    lift = x[x.WT_CL > 0.2].assign(bias=lambda q: (q.NF_CL / q.NF_CD) / (q.WT_CL / q.WT_CD) - 1)
    for name, m in {"Re below 80,000": lift.Re < 80e3, "Re 80,000 up": lift.Re >= 80e3}.items():
        add("L/D bias", name, "mean", int(m.sum()), interval(lift[m], ["bias"], "airfoil"))
    model = x[x.tunnel == "Princeton"].groupby("polar").geom_key.first()
    q = curves(x[x.tunnel == "Princeton"])
    q["airfoil"] = q.airfoil + "|" + q.polar.map(model)
    p = pairs(q)
    a, b = p.a.str.rsplit("|", n=1).str, p.b.str.rsplit("|", n=1).str
    again = p.wt[(a[0] == b[0]) & (a[1] != b[1])].abs()
    add("same airfoil, another build", "Princeton", "median drag difference", len(again), (again.median(), np.nan, np.nan))
    t = pd.DataFrame(rows, columns="part group what n value low high".split())
    t.to_csv(os.path.join(DATA, "session_review_checks.csv"), index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
