"""Do the nose-series loops survive a harmless numerical change? Same shape and speed, 0.4 degree steps instead of 0.5 (timeout 10 s, 4 at a time)."""

from common import *
import tempfile, xfoil_runner as xr
from multiprocessing import Pool
from shapes import build, coords


def one(j):
    k, Re, xy, was, top = j
    u = np.arange(0, top + 0.01, 0.4)
    al = np.r_[u, u[::-1][1:]]
    with tempfile.TemporaryDirectory() as d:
        xr.write_dat(d + "/af.dat", xy, "a")
        p = xr.run_sweep(d, Re, al, timeout=10, n_iter=80, n_crit=9)
    cut = p.attrs["timed_out"] or len(p) == 0 or p.alpha.iloc[-1] > 2
    r = judge(p.alpha, p.CL, top=top, step=0.4, cut=cut)
    return dict(
        base=k[0],
        series=k[1],
        target=k[2],
        Re=Re,
        was_loop=was,
        usable=r["usable"],
        loop=bool(r.get("loop", False)),
        points_stuck=r.get("points_stuck", 0),
    )


if __name__ == "__main__":
    o = build()
    t = pd.read_csv(D + "/series_results.csv")
    t = t[t.usable & (t.rescue == 0)]
    t["loop"] = t.loop.astype(str).eq("True")
    L = t[t.loop]
    N = t[~t.loop & (t.Re < 1.5e5)].sample(min(len(L), 20), random_state=0)
    J = [
        ((r.base, r.series, r.target), r.Re, coords(*o[r.base, r.series, r.target][:2]), r.loop, 20.0)
        for r in pd.concat([L, N]).itertuples()
    ]
    with Pool(4) as p:
        z = pd.DataFrame(p.map(one, J, chunksize=1))
    z.to_csv(D + "/robust.csv", index=False)
    u = z[z.usable]
    print(
        z.groupby("was_loop")
        .agg(n=("usable", "size"), usable=("usable", "sum"), loops_again=("loop", "sum"))
        .to_string()
    )
