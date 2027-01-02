"""
Plan session-2027-01-01, entry 1: the Illinois runs that the stuck-in-stall idea came from.

Scores every clean run of data/uiuc_experimental_lift.csv with the locked rule of session_stuck_in_stall.py and the nose
height of the published shape. This set was explored freely, so it cannot confirm the idea.

Inputs : data/uiuc_experimental_lift.csv, the AeroSandbox shapes
Output : data/session_stall_illinois_runs.csv, one row per usable run
Run    : python benchmark/session_stall_illinois.py
"""
import os

import aerosandbox as asb
import numpy as np
import pandas as pd

from session_stuck_in_stall import DATA, GROUPS, group, nose_height, read_run


def thickness_and_camber(x, y):
    """Largest gap between the surfaces and largest height of their middle above the nose, percent of chord."""
    i, xs, h, g = int(np.argmin(x)), (x - x.min()) / (x.max() - x.min()), y - y[np.argmin(x)], np.linspace(0, 1, 400)
    up, lo = np.interp(g, xs[:i + 1][::-1], h[:i + 1][::-1]), np.interp(g, xs[i:], h[i:])
    return 100 * (up - lo).max(), 100 * ((up + lo) / 2).max()


def main():
    d = pd.read_csv(os.path.join(DATA, "uiuc_experimental_lift.csv"))
    shape, rows = {}, []
    for (_, name, _, Re), g in d[d.config == "clean"].groupby(["file", "asb_name", "run_file", "Re"]):
        if not {"up", "down"} <= set(g.sweep):
            continue
        run = read_run(g.alpha.values, g.CL.values)
        if run is None:
            continue
        if name not in shape:
            xy = asb.Airfoil(name).coordinates.T
            shape[name] = (nose_height(*xy), *thickness_and_camber(*xy))
        stall, angle, gap = run
        bad = gap > 0.15
        y125, thick, camber = shape[name]
        rows.append(dict(airfoil=name, Re=Re, past=g.alpha.max() - stall, npts=int(bad.sum()), gap=gap.max(),
                         back=stall - angle[bad].min() if bad.any() else 0.0, y125=y125, thick=thick, camber=camber,
                         trap=bool(bad.any())))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(DATA, "session_stall_illinois_runs.csv"), index=False)
    t["nose"] = pd.Categorical(group(t.y125), GROUPS)
    print(t.groupby("nose", observed=True).agg(shapes=("airfoil", "nunique"), runs=("trap", "size"), stuck_runs=("trap", "sum")).to_string())
    print(t[t.trap].groupby("nose", observed=True).airfoil.nunique().rename("shapes stuck at least once").to_string())


if __name__ == "__main__":
    main()
