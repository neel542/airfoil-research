"""Step 3 of 3: score the designs against the rules (agreement, share of the promise confirmed, 95 percent intervals)."""

import os, numpy as np, pandas as pd, itertools, warnings

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rng = np.random.default_rng(1)
NB = 2000
d = pd.read_csv(R + "/data/session_optimizer_check.csv")
s = d[d.level == 0].set_index(["airfoil", "Re"])
k = list(zip(d.airfoil, d.Re))
d["nf0"] = s.nf_cd.loc[k].values
d["xf0"] = s.xf_cd.loc[k].values
d["c0"] = s.conf.loc[k].values
d["prom"] = 1 - d.nf_cd / d.nf0
d["got"] = 1 - d.xf_cd / d.xf0
d["share"] = d.got / d.prom
d["dconf"] = d.conf - d.c0
# real pairs
q = pd.read_csv(R + "/data/xfoil_decomposition.csv")
q = q[((q.Re >= 9e4) & (q.Re <= 1.1e5)) | ((q.Re >= 2.7e5) & (q.Re <= 3.3e5))]
q["band"] = np.where(q.Re < 2e5, 1e5, 3e5)


def rd(a, c, cd, CL=0.6):
    i = np.argsort(a)
    a, c, cd = a[i], c[i], np.log(cd[i])
    for j in range(len(c) - 1):
        if c[j] <= CL <= c[j + 1] and a[j + 1] - a[j] < 2.6:
            return cd[j] + (CL - c[j]) / (c[j + 1] - c[j] + 1e-12) * (cd[j + 1] - cd[j])
    return np.nan


rows = []
for (t, b, a, p), g in q.groupby(["tunnel", "band", "airfoil", "polar"]):
    g = g.drop_duplicates("alpha")
    x = g.dropna(subset=["XF_CD"])
    w = g.sort_values("alpha")
    rows.append(
        (
            t,
            b,
            a,
            rd(g.alpha.values, g.NF_CL.values, g.NF_CD.values),
            rd(x.alpha.values, x.XF_CL.values, x.XF_CD.values) if len(x) > 1 else np.nan,
            rd(w.alpha.values, w.WT_CL.values, w.WT_CD.values),
        )
    )
P = pd.DataFrame(rows, columns="t b a nf xf wt".split()).dropna(subset=["nf"])
print("polars read at CL .6:", len(P), "airfoils", P.a.nunique(), "XF missing", P.xf.isna().sum())
L = []
for _, g in P.groupby(["t", "b"]):
    v = g.values
    for i, j in itertools.combinations(range(len(v)), 2):
        if v[i][2] == v[j][2]:
            continue
        u, w = (v[i], v[j]) if v[i][3] >= v[j][3] else (v[j], v[i])
        L.append((u[2], w[2], 1 - np.exp(w[3] - u[3]), 1 - np.exp(w[4] - u[4]), 1 - np.exp(w[5] - u[5])))
pr = pd.DataFrame(L, columns="a1 a2 prom got wt".split())
BN = {0.02: (0.01, 0.035), 0.05: (0.035, 0.075), 0.1: (0.075, 0.15), 0.2: (0.15, 0.25), 0.3: (0.25, 0.35)}


def wmed(x, w):
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return x[i][np.searchsorted(c, c[-1] / 2)] if c[-1] > 0 else np.nan


def st(x, w):
    ok = (x.got.notna()).values
    w = w * ok
    g = np.nan_to_num(x.got.values)
    p = x.prom.values
    return np.array([(w * (g > 0)).sum() / w.sum(), wmed(g / p, w), (w * g).sum() / (w * p).sum()])


def boot(x, pair=False, draws=None):
    names = sorted(set(x.a1) | set(x.a2)) if pair else sorted(x.airfoil.unique())
    ix = {n: i for i, n in enumerate(names)}
    A = x.a1.map(ix).values if pair else x.airfoil.map(ix).values
    A2 = x.a2.map(ix).values if pair else None
    o = []
    for _ in range(NB):
        c = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)).astype(float)
        w = c[A] * (c[A2] if pair else 1)
        o.append(st(x, w) if (w * x.got.notna().values).sum() > 0 else [np.nan] * 3)
    return st(x, np.ones(len(x))), np.array(o)


f = lambda m, o: f"{m:.2f} ({np.nanpercentile(o, 2.5):.2f},{np.nanpercentile(o, 97.5):.2f})"


def line(tag, x, pair=False):
    if len(x) < 3:
        print(tag, "n", len(x))
        return None
    m, o = boot(x, pair)
    n = x.got.notna().sum()
    print(
        f"{tag:26s} n={len(x)} scored={n} agree {f(m[0], o[:, 0])} medshare {f(m[1], o[:, 1])} ratio {f(m[2], o[:, 2])}"
        + (
            ""
            if pair
            else f" conf {x.c0.mean():.2f}->{x.conf.mean():.2f} med d{x.dconf.median():+.3f} <.5:{(x.conf < 0.5).sum()} noXF design={x.xf_cd.isna().sum()} start={x.xf0.isna().sum()} worse-if-missing={(x.got > 0).sum() / len(x):.2f}"
        )
    )
    return m, o


print(
    "starts: n",
    len(s),
    "XF missing",
    s.xf_cd.isna().sum(),
    "| NF/XF-1 at start: mean abs",
    (s.nf_cd / s.xf_cd - 1).abs().mean().round(3),
    "bias",
    (s.nf_cd / s.xf_cd - 1).mean().round(3),
)
for l, (a, b) in BN.items():
    u = line(f"OPT {l:.0%}", d[d.level == l])
    v = line(f"  real {a:.3f}-{b:.3f}", pr[(pr.prom >= a) & (pr.prom < b)], True)
    print(
        "     diff opt-real medshare",
        f(u[0][1] - v[0][1], u[1][:, 1] - v[1][:, 1]),
        "ratio",
        f(u[0][2] - v[0][2], u[1][:, 2] - v[1][:, 2]),
        "agree",
        f(u[0][0] - v[0][0], u[1][:, 0] - v[1][:, 0]),
    )
t = d[d.level.isin([0.1, 0.2, 0.3])]
u = line("OPT >=10% levels", t)
v = line("  real >=.075-.35", pr[(pr.prom >= 0.075) & (pr.prom < 0.35)], True)
line("OPT full", d[d.level == 9])
line("  real >.35", pr[pr.prom >= 0.35], True)
print("-- split, exploratory")
for r in (1e5, 3e5):
    line(f"OPT>=10 Re{r:.0f}", t[t.Re == r])
for l in (0.1, 0.2, 0.3, 9):
    x = d[d.level == l]
    line(f" L{l} conf>=.9", x[x.conf >= 0.9])
    line(f" L{l} conf<.9", x[x.conf < 0.9])
g = t[t.airfoil != "goe417a"]
line(">=10 no goe417a", g)
line(">=10 conf>=.9", t[t.conf >= 0.9])
line(">=10 conf<.5", t[t.conf < 0.5])
line(">=10 drop -conf>.1", t[t.dconf < -0.1])
print(
    "full promised median",
    d[d.level == 9].prom.median(),
    "tries2",
    (d.tries > 1).sum(),
    "timeouts",
    d.timed_out.sum(),
    "nonconv total",
    d.xf_cd.isna().sum(),
    "of",
    len(d),
)
print(
    pr.groupby(pd.cut(pr.prom, [0.01, 0.035, 0.075, 0.15, 0.25, 0.35])).agg(
        n=("wt", "size"), wt=("wt", lambda x: (x.dropna() > 0).mean())
    )
)
print("levels not reached", {l: 56 - int((d.level == l).sum()) for l in BN})
