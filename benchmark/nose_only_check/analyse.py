from common import *

x = pd.read_csv(D + "/sweeps.csv.gz", on_bad_lines="skip")
x = x[x.top.notna()]
q = pd.read_csv(D + "/shapes_check.csv")
key = ["base", "series", "target", "Re"]
a = pd.DataFrame(
    [
        dict(
            zip(key + ["rescue"], k),
            top=g.top.iloc[0],
            cut=bool(g.cut.iloc[0]),
            **judge(g.alpha, g.CL, top=g.top.iloc[0], cut=bool(g.cut.iloc[0])),
        )
        for k, g in x.sort_values("order").groupby(key + ["rescue"])
    ]
).merge(q[["base", "series", "target", "nose", "thick", "camber"]], on=["base", "series", "target"])
a.to_csv(D + "/series_results.csv", index=False)
first = a[a.rescue == 0]
fix = a.sort_values(["usable", "rescue"], ascending=[False, True]).drop_duplicates(key)


def rep(lab, t):
    u = t[t.usable]
    L = u[u.loop.astype(bool)]
    print(
        f"\n######## {lab}: sweeps {len(t)}, cut {int(t.cut.sum())}, usable {len(u)} ({len(u) / len(t):.0%}), shaky {int((u.shaky == True).sum())}, missing points near stall {int(u.miss_near.sum())} of {int(u.asked_near.sum())}, loops {len(L)}, single-point loops {int((L.points_stuck == 1).sum())}"
    )
    for s in ("nose", "thick"):
        g = u[u.series == s]
        if not len(g):
            continue
        g = g.assign(**{c: g[c].astype(bool) for c in ("loop10", "loop", "loop20")})
        g["multi"] = g.loop & (g.points_stuck > 1)
        g["clean"] = g.loop & (g.shaky != True)
        print(f"\n== {s}")
        print(
            t[t.series == s]
            .groupby("target")
            .agg(sweeps=("usable", "size"), usable=("usable", "sum"))
            .join(g.groupby("target")[["loop10", "loop", "loop20", "multi", "clean"]].sum())
            .to_string()
        )
        print(
            "loops/usable by Re:\n",
            g.groupby(["Re", "target"]).loop.agg(lambda v: f"{int(v.sum())}/{len(v)}").unstack().to_string(),
        )
        lo, hi = ((1.2, 1.6), (2.5, 3.0)) if s == "nose" else ((8, 10), (14, 16))
        for col, gg in (
            ("loop", g),
            ("multi", g),
            ("loop10", g),
            ("loop20", g),
            ("loop (not shaky)", g[g.shaky != True]),
        ):
            w = []
            for (b, r), h in gg.groupby(["base", "Re"]):
                c = col.split()[0]
                A, B = h[h.target.isin(lo)][c], h[h.target.isin(hi)][c]
                if len(A) and len(B):
                    w.append((b, r, B.mean() - A.mean(), A.mean(), B.mean()))
            w = pd.DataFrame(w, columns=["base", "Re", "d", "lo", "hi"])
            d = w.groupby("base").d.mean()
            print(
                f"{col}: high minus low {w.d.mean():+.3f} (low {w.lo.mean():.3f} high {w.hi.mean():.3f}), {len(w)} base-Re pairs, {len(d)} bases; up {list(d[d > 1e-9].index)} down {list(d[d < -1e-9].index)}"
                + (" | by Re " + ", ".join(f"{r:.0f} {h.d.mean():+.2f} n{len(h)}" for r, h in w.groupby("Re")))
            )
    return u


rep("FIRST TRY", first)
u = rep("WITH RESCUES", fix)
L = u[u.loop.astype(bool)]
print("\nLOOPS (with rescues)")
print(
    L[key + ["rescue", "top", "nose", "thick", "stall", "gap", "points_stuck", "width", "miss_near", "asked_near"]]
    .round(2)
    .sort_values(key)
    .to_string()
)
g = u[u.series == "base"]
print("\nbase shapes usable", len(g), "loops", int(g.loop.astype(bool).sum()))
