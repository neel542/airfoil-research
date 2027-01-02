"""
Plan session-2027-01-01, entry 3: does XFoil show the wings that stay stuck in stall?

Every usable tunnel run is swept in XFoil from 0 to 20 degrees and back, 0.5 degrees at a time and without a fresh start,
on the 17-number fit of the same shape. The sweep is then scored with the tunnel's own stuck rule. A sweep that stops
early or never stalls gives no answer.

Inputs : data/session_stall_{vol5,princeton,illinois}_runs.csv, data/uiuc_vol5_coords.csv,
         data/soartech8_measured_coords.csv, data/soartech8_experimental_lift.csv, the AeroSandbox shapes, XFoil 6.99
Outputs: data/session_xfoil_loops_{vol5,princeton,illinois}.csv, one row per sweep
Run    : python benchmark/session_xfoil_loops.py [vol5 princeton illinois]      (about 4 minutes a set, five processes)
         python benchmark/session_xfoil_loops.py score      (only compares the saved sweeps with the tunnel)
"""
import os
import sys
import tempfile
import warnings
from multiprocessing import Pool

import aerosandbox as asb
import numpy as np
import pandas as pd

import xfoil_runner
from session_stuck_in_stall import DATA, read_run

warnings.filterwarnings("ignore")
UP = np.arange(0, 20.01, 0.5)
ANGLES = np.r_[UP, UP[::-1][1:]]


def runs(which):
    """(shape, Re, coordinates) for every usable tunnel run of a set."""
    t = pd.read_csv(os.path.join(DATA, f"session_stall_{which}_runs.csv"))
    if which == "vol5":
        c = pd.read_csv(os.path.join(DATA, "uiuc_vol5_coords.csv"))
        c = {n: g[["x", "y"]].values for n, g in c[c.kind == "measured"].groupby("shape", sort=False)}
        return [(s, Re, c[s]) for s, Re in t[t.plain][["shape", "Re"]].itertuples(index=False)]
    if which == "princeton":
        c = pd.read_csv(os.path.join(DATA, "soartech8_measured_coords.csv"))
        c = {n: g[["x", "y"]].values for n, g in c.groupby("dap_name", sort=False)}
        dap = pd.read_csv(os.path.join(DATA, "soartech8_experimental_lift.csv")).groupby("file").dap_name.first()
        return [(s, Re, c[dap[f]]) for f, s, Re in t[["file", "shape", "Re"]].itertuples(index=False) if dap[f] in c]
    first = t.assign(band=t.Re.round(-4)).drop_duplicates(["airfoil", "band"])      # one sweep per shape and 10,000 in Re
    return [(s, Re, asb.Airfoil(s).coordinates) for s, Re in first[["airfoil", "Re"]].itertuples(index=False)]


def sweep(job):
    shape, Re, xy = job
    fit = asb.Airfoil("a", coordinates=xy).normalize().to_kulfan_airfoil().to_airfoil().repanel(n_points_per_side=80)
    with tempfile.TemporaryDirectory() as d:
        xfoil_runner.write_dat(os.path.join(d, "af.dat"), fit.coordinates, "a")
        p = xfoil_runner.run_sweep(d, Re, ANGLES, timeout=60, n_iter=80, n_crit=9)
    run = read_run(p.alpha.values, p.CL.values) if len(p) > 10 else None
    gap = np.nan if run is None else run[2].max()
    return dict(shape=shape, Re=Re, points=len(p), xfoil_stall=np.nan if run is None else run[0], xfoil_gap=gap,
                xfoil_stuck=None if run is None else bool(gap > 0.15))


def score(which):
    """Tunnel runs, stuck in the tunnel, of those found by XFoil, false alarms, no answer. Illinois runs share one sweep per band."""
    t = pd.read_csv(os.path.join(DATA, f"session_stall_{which}_runs.csv")).rename(columns={"airfoil": "shape", "trap": "stuck"})
    t = t[t.plain] if which == "vol5" else t
    x = pd.read_csv(os.path.join(DATA, f"session_xfoil_loops_{which}.csv"), dtype={"xfoil_stuck": str})
    band = -4 if which == "illinois" else 0
    m = t.assign(k=t.Re.round(band)).merge(x.assign(k=x.Re.round(band)).drop_duplicates(["shape", "k"])[["shape", "k", "xfoil_stuck"]],
                                           on=["shape", "k"], how="left")
    yes, no = m.xfoil_stuck == "True", m.xfoil_stuck == "False"
    return [len(m), int(m.stuck.sum()), int((yes & m.stuck).sum()), int((yes & ~m.stuck).sum()), int((~yes & ~no).sum())]


def main():
    if sys.argv[1:] == ["score"]:
        for which in ("illinois", "princeton", "vol5"):
            print(f"{which:10s} runs, stuck in the tunnel, found by XFoil, false alarms, no answer:", score(which))
        return
    for which in sys.argv[1:] or ["vol5", "princeton", "illinois"]:
        with Pool(5) as pool:
            t = pd.DataFrame(pool.map(sweep, runs(which), chunksize=1))
        t.to_csv(os.path.join(DATA, f"session_xfoil_loops_{which}.csv"), index=False)
        print(which, len(t), "sweeps:", t.xfoil_stuck.astype(object).fillna("no answer").value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
