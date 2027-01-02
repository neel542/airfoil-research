"""Nose-only XFoil test: rules and results in plan/session-2027-01-01.md, entry 5. Kept as run on 1 January 2027; only the paths and the layout of the code are changed.

Order, from this folder: shapes.py (build and check the shapes), run.py (sweeps, about 10 min), analyse.py, robust.py, fitness.py.
"""

import sys, os, warnings, numpy as np, pandas as pd  # the scripts here import pd from this file

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = R + "/data/session_nose_only"
sys.path.insert(0, R + "/benchmark")
import session_stuck_in_stall as m


def judge(al, cl, top=20.0, step=0.5, cut=False):
    """usable / stall / loop flags / convergence near stall, for one sweep in the order XFoil gave it"""
    al, cl = np.asarray(al, float), np.asarray(cl, float)
    asked = 2 * int(top / step) + 1
    o = dict(points=len(al), asked=asked, usable=False)
    ok = np.isfinite(al) & np.isfinite(cl)
    al, cl = al[ok], cl[ok]
    if cut:
        return o
    r = m.read_run(al, cl) if len(al) > 14 else None
    if r is None or not len(r[2]):
        return o
    st, ang, gap = r
    req = np.arange(0, top + 1e-6, step)
    n = (np.abs(req - st) <= 4).sum()
    near = (np.abs(al - st) <= 4).sum()
    k = int(al.argmax())
    bad = gap > 0.15
    o.update(
        usable=True,
        stall=st,
        gap=gap.max(),
        loop10=(gap > 0.10).any(),
        loop=bad.any(),
        loop20=(gap > 0.20).any(),
        points_stuck=int(bad.sum()),
        width=st - ang[bad].min() if bad.any() else 0.0,
        miss_near=2 * n - near,
        asked_near=2 * n,
        top_reached=al[k],
    )
    o["shaky"] = o["miss_near"] > 0.2 * o["asked_near"]
    return o
