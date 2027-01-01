"""Step 2 of 3: run XFoil on every saved design and its start shape, at the same lift. Writes data/session_optimizer_check.csv."""

import os, sys, json, time, tempfile, warnings

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xfoil_runner import run_sweep, write_dat, VENV_XFOIL
from opt import kf, R as ROOT
import aerosandbox as asb
from multiprocessing import Pool


def read(pol, CL):
    if len(pol) < 2:
        return np.nan, np.nan
    q = pol.sort_values("alpha").drop_duplicates("alpha")
    c = q.CL.values
    f = np.log(q.CD.values)
    a = q.alpha.values
    for i in range(len(c) - 1):
        if c[i] <= CL <= c[i + 1] and a[i + 1] - a[i] <= 1.01:
            w = (CL - c[i]) / (c[i + 1] - c[i] + 1e-12)
            return float(np.exp(f[i] + w * (f[i + 1] - f[i]))), float(a[i] + w * (a[i + 1] - a[i]))
    return np.nan, np.nan


def go(j):
    name, Re, CL, o = j
    t = time.time()
    c = asb.Airfoil(coordinates=kf(np.array(o["p"]), o["te"]).coordinates).repanel(n_points_per_side=80).coordinates
    a = round(o["al"] * 4) / 4
    cd = al = np.nan
    tries = 0
    to = False
    for off, n, tm in (
        (np.r_[-2, -1.5, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.5, 2], 100, 6),
        (np.r_[-4:3.01:0.5], 200, 8),
        (np.r_[-1:0.76:0.25], 100, 5),
        (np.r_[3:-1.1:-0.5], 100, 6),
    ):
        tries += 1
        with tempfile.TemporaryDirectory() as d:
            write_dat(d + "/af.dat", c, "k")
            pol = run_sweep(d, Re, a + off, timeout=tm, n_iter=n, n_crit=9, xfoil=VENV_XFOIL)
        to |= pol.attrs["timed_out"]
        cd, al = read(pol, CL)
        if cd == cd:
            break
    return dict(
        airfoil=name,
        Re=Re,
        CL=CL,
        level=o["level"],
        nf_cd=o["CD"],
        conf=o["conf"],
        nf_alpha=o["al"],
        tmax=o["tmax"],
        xf_cd=cd,
        xf_alpha=al,
        tries=tries,
        timed_out=to,
        sec=time.time() - t,
    )


if __name__ == "__main__":
    R = json.load(open(ROOT + "/data/session_optimizer_designs.json"))
    J = [(r[0], r[1], r[2], o) for r in R for o in r[3]]
    print(len(J), flush=True)
    out = []
    t = time.time()
    with Pool(4) as p:
        for i, r in enumerate(p.imap_unordered(go, J), 1):
            out.append(r)
            if i % 20 == 0 or i == len(J):
                pd.DataFrame(out).to_csv(ROOT + "/data/session_optimizer_check.csv", index=False)
                print(i, round(time.time() - t), sum(x["xf_cd"] != x["xf_cd"] for x in out), flush=True)
