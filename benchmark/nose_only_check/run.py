from common import *
import gzip, tempfile, time, xfoil_runner as xr
from multiprocessing import Pool
from shapes import build, coords

al = np.r_[np.arange(0, 20.01, 0.5), np.arange(19.5, -0.01, -0.5)]


def go(xy, Re, top):
    u = np.arange(0, top + 0.01, 0.5)
    al = np.r_[u, u[::-1][1:]]
    t = time.time()
    with tempfile.TemporaryDirectory() as d:
        xr.write_dat(d + "/af.dat", xy, "a")
        p = xr.run_sweep(d, Re, al, timeout=10, n_iter=80, n_crit=9)
    cut = p.attrs["timed_out"] or len(p) == 0 or p.alpha.iloc[-1] > 2.0  # hung, or died before coming back
    return p, round(time.time() - t, 1), cut


def one(j):
    (n, s, h), Re, xy = j
    out = []
    top = 20.0
    for k in (0, 1):
        p, sec, cut = go(xy, Re, top)
        out += [(n, s, h, Re, i, a, c, sec, cut, k, top) for i, (a, c) in enumerate(zip(p.alpha, p.CL))] or [
            (n, s, h, Re, -1, np.nan, np.nan, sec, cut, k, top)
        ]
        if not cut or not len(p):
            break
        top = np.round(2 * p.alpha.max()) / 2 - 0.5
        if top < 6:
            break
    return out


if __name__ == "__main__":
    o = build()
    J = [(k, Re, coords(v[0], v[1])) for k, v in o.items() if v[3] for Re in (1e5, 6e4, 2e5)]
    J.sort(key=lambda j: (j[0][1] == "thick") + (j[0][1] == "thick" and j[0][2] == 12))
    print(len(J), "sweeps", flush=True)
    t0 = time.time()
    with gzip.open(D + "/sweeps.csv.gz", "wt") as f, Pool(4) as p:
        f.write("base,series,target,Re,order,alpha,CL,sec,cut,rescue,top\n")
        for r in p.imap_unordered(one, J, chunksize=1):
            f.writelines(",".join(map(str, x)) + "\n" for x in r)
            f.flush()
    print("done", round(time.time() - t0), "s", flush=True)
