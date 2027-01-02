from common import *

out = []
for s in ("princeton", "illinois"):
    f = f"{D}/tunnel_runs_{s}.csv.gz"
    x = pd.read_csv(f, on_bad_lines="skip")
    x = x[pd.to_numeric(x.Re, errors="coerce").notna()].drop_duplicates(["shape", "Re", "order"])
    x["Re"] = x.Re.astype(float)
    J = pd.DataFrame(
        [
            dict(
                shape=a,
                Re=b,
                sec=g.sec.iloc[0],
                **judge(g.alpha, g.CL, cut=g.alpha.iloc[-1] > 2 or g.sec.iloc[0] >= 60),
            )
            for (a, b), g in x.sort_values("order").groupby(["shape", "Re"])
        ]
    )
    if s == "princeton":
        t = pd.read_csv(R + "/data/session_stall_princeton_runs.csv")[["shape", "Re", "nose", "thickness", "stuck"]]
        t = t.merge(J, on=["shape", "Re"], how="inner")
    else:
        t = pd.read_csv(R + "/data/session_stall_illinois_runs.csv").rename(
            columns=dict(airfoil="shape", trap="stuck", y125="nose", thick="thickness")
        )
        t["b"] = t.Re.round(-4)
        J["b"] = J.Re.round(-4)
        t = t[["shape", "b", "nose", "thickness", "stuck"]].merge(J, on=["shape", "b"], how="inner")
    t["set"] = s
    out.append(t)
t = pd.concat(out)
t.to_csv(D + "/fitness_runs.csv", index=False)


def show(n, t):
    u = t[t.usable]
    l = u.loop.astype(bool)
    k = u.stuck.astype(bool)
    print(
        f"{n}: runs {len(t)}, usable {len(u)} ({len(u) / max(len(t), 1):.0%}), stuck runs all {int(t.stuck.sum())}; HIT {int((l & k).sum())} MISS {int((~l & k).sum())} FALSE {int((l & ~k).sum())} CORRECT-NO {int((~l & ~k).sum())}; hit rate {l[k].mean():.2f}, false rate {l[~k].mean():.2f}; shaky {int(u.shaky.sum())}"
    )


for n, g in t.groupby("set"):
    show(n, g)
    show(n + " not shaky", g[g.shaky != True])
show("BOTH", t)
show("BOTH not shaky", t[t.shaky != True])
for lo, hi in [(0, 8e4), (8e4, 1.5e5), (1.5e5, 1e7)]:
    show(f"Re {lo:.0f}-{hi:.0f}", t[(t.Re >= lo) & (t.Re < hi)])
u = t[t.usable]
print(
    "XFoil loops at:",
    u[u.loop.astype(bool)]
    .groupby(["set", "shape"])
    .agg(runs=("loop", "size"), tunnel_stuck=("stuck", "sum"), nose=("nose", "mean"), gap=("gap", "max"))
    .round(2)
    .to_string(),
)
u["g"] = pd.cut(u.nose, [0, 1.6, 2, 9])
print(u.groupby("g").agg(n=("loop", "size"), xfoil=("loop", "sum"), tunnel=("stuck", "sum")))
