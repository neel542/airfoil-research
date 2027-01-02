"""
Plan session-2027-01-01, entry 7: why do blunt noses stay stuck in stall?

Four links, rules locked in the plan first: (a) stuck flow is fully separated, (b) blunt noses stall more suddenly,
(c) sudden stalls are the ones that stick, (d) the nose sets the suction peak.

Inputs : data/uiuc_experimental_lift.csv, data/soartech8_experimental_lift.csv, data/uiuc_lsat_vol5/*_lift.dat, shapes
Outputs: data/session_stall_cause_runs.csv    one row per usable run
         data/session_stall_cause_shapes.csv  one row per airfoil, with its frictionless suction peak
Run    : .venv/bin/python benchmark/session_stall_cause.py   (about 1 min; needs XFoil, used without friction)
"""
import pathlib
import subprocess
import tempfile

import aerosandbox as asb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from session_stall_illinois import thickness_and_camber
from session_stuck_in_stall import GROUPS, auc, auc_range, group, nose_height, read_run
from session_stuck_vol5 import NEW, read_file
from xfoil_runner import find_xfoil, write_dat

D = pathlib.Path(__file__).resolve().parent.parent / "data"


def runs():
    """(set, shape, coordinates, Re, alpha, CL) for every clean run of every airfoil, no airfoil in two sets."""
    ill = set(pd.read_csv(D / "session_stall_illinois_runs.csv").airfoil)
    lift = pd.read_csv(D / "uiuc_experimental_lift.csv")
    for (*_, name, Re), g in lift[(lift.config == "clean") & lift.asb_name.isin(ill)].groupby(
            ["volume", "file", "run_file", "asb_name", "Re"], sort=False):
        yield "Illinois", name, asb.Airfoil(name).coordinates, Re, g.alpha.values, g.CL.values
    new = set(pd.read_csv(D / "session_stall_princeton_runs.csv").query("new").file)
    coords = {n: g[["x", "y"]].values for n, g in pd.read_csv(D / "soartech8_measured_coords.csv").groupby("dap_name", sort=False)}
    lift = pd.read_csv(D / "soartech8_experimental_lift.csv")
    for _, g in lift[lift.file.isin(new)].groupby("file", sort=False):
        n, dap = g.asb_name.iloc[0], g.dap_name.iloc[0]
        yield "Princeton", n if isinstance(n, str) else dap, coords[dap], g.Re.iloc[0], g.alpha.values, g.CL.values
    c = pd.read_csv(D / "uiuc_vol5_coords.csv")
    coords = {n: g[["x", "y"]].values for n, g in c[c.kind == "measured"].groupby("shape", sort=False)}
    for path in sorted((D / "uiuc_lsat_vol5").glob("*_lift.dat")):
        f = path.name[:-9]
        shape = f.split("_")[0]
        if shape in NEW and f in (shape, shape + "_fp0"):
            for Re, a in read_file(path):
                yield "Volume 5", shape, coords[shape], Re, a[:, 0], a[:, 1]


def attached(alpha, cl, a, a0):
    """Kirchhoff's attached fraction of the top surface: CL = a (alpha - a0) ((1 + sqrt f) / 2)^2."""
    ratio = np.maximum(cl, 0) / (a * np.maximum(alpha - a0, 1e-6))
    return np.clip(2 * np.sqrt(ratio) - 1, 0, 1) ** 2


def measure(alpha, cl):
    run = read_run(alpha, cl)
    if run is None:
        return None
    stall, angle, gap = run
    k = int(alpha.argmax())
    up = np.argsort(alpha[:k + 1], kind="stable")
    ua, uc = alpha[:k + 1][up], cl[:k + 1][up]
    top, before = uc.max(), ua <= stall
    line = before & (uc > 0.2 * top) & (uc < 0.7 * top)
    if line.sum() < 3:
        return None
    a, b = np.polyfit(ua[line], uc[line], 1)
    w = angle[int(gap.argmax())]
    up_cl = np.interp(w, ua, uc)
    return dict(stall=stall, clmax=top, slope=a, gap=gap.max(), stuck=bool((gap > 0.15).any()), at=w,
                f_up=attached(w, up_cl, a, -b / a), f_back=attached(w, up_cl - gap.max(), a, -b / a),
                loss=1 - np.interp(stall + 1, ua, uc) / top)


def suction_peak(xfoil, coords, cl=1.0):
    """Highest -Cp on the top surface within 10% chord, without friction, on a smooth fit of the shape: raw points can be too
    rough for XFoil, which then gives a false spike (85.7 on SD5060, where 3.0 is right)."""
    coords = asb.Airfoil(name="a", coordinates=coords).normalize().to_kulfan_airfoil().to_airfoil(n_coordinates_per_side=100).coordinates
    with tempfile.TemporaryDirectory() as tmp:
        write_dat(f"{tmp}/a.dat", coords)
        keys = f"PLOP\nG F\n\nLOAD a.dat\nshape\nNORM\nPANE\nOPER\nCL {cl}\nCPWR cp.txt\n\nQUIT\n"
        subprocess.run([xfoil], input=keys, text=True, cwd=tmp, capture_output=True, timeout=20)
        x, *_, cp = np.array([[float(v) for v in l.split()] for l in open(f"{tmp}/cp.txt")
                              if l.split() and l.split()[0].lstrip("-").replace(".", "").isdigit()]).T
    i = int(x.argmin())
    return -cp[:i + 1][x[:i + 1] < 0.1].min()


def shuffled_p(x, blunt, n=20000, seed=0):
    rng, T = np.random.default_rng(seed), x[blunt].mean() - x[~blunt].mean()
    return T, (1 + sum(x[m].mean() - x[~m].mean() >= T - 1e-12 for m in (rng.permutation(blunt) for _ in range(n)))) / (n + 1)


def main():
    rows, shapes = [], {}
    for where, name, c, Re, alpha, cl in runs():
        r = measure(alpha, cl)
        if r:
            shapes.setdefault((where, name), []).append(c)
            thick, camber = thickness_and_camber(*c.T)
            rows.append(dict(set=where, shape=name, Re=Re, nose=nose_height(*c.T), thick=thick, camber=camber, **r))
    t = pd.DataFrame(rows)
    xfoil = find_xfoil()
    peaks = {k: np.mean([suction_peak(xfoil, c) for c in {len(v): v for v in cs}.values()]) for k, cs in shapes.items()}
    t["peak"] = [peaks[k] for k in zip(t.set, t["shape"])]
    t.round(4).to_csv(D / "session_stall_cause_runs.csv", index=False)
    s = t.groupby(["set", "shape"], sort=False).agg(nose=("nose", "mean"), thick=("thick", "mean"), camber=("camber", "mean"), runs=("stuck", "size"),
        stuck=("stuck", "sum"), loss=("loss", "mean"), clmax=("clmax", "mean"), peak=("peak", "first")).reset_index()
    s["group"], t["group"] = group(s.nose), group(t.nose)
    s.round(4).to_csv(D / "session_stall_cause_shapes.csv", index=False)
    print(len(t), "runs,", len(s), "airfoils,", int(t.stuck.sum()), "stuck runs")

    k = t[t.stuck]
    print(f"7a. attached fraction at the largest gap, {len(k)} stuck runs: way up {k.f_up.median():.2f}, way back {k.f_back.median():.2f} "
          f"(quarters {k.f_back.quantile(.25):.2f} to {k.f_back.quantile(.75):.2f}) -> {'PASS' if k.f_back.median() <= .3 and k.f_up.median() >= .6 else 'FAIL'}")
    print("    median by set", k.groupby("set")[["f_up", "f_back"]].median().round(2).to_dict("index"))
    sb = s[s.group != "middle"]
    T, p = shuffled_p(sb.loss.values, (sb.group == "blunt").values)
    th = sb[sb.thick >= 9]
    T9, p9 = shuffled_p(th.loss.values, (th.group == "blunt").values)
    print(f"7b. share of lift lost in one degree: {s.groupby('group').loss.mean().reindex(GROUPS).round(3).to_dict()}; blunt minus sharp {T:.3f}, "
          f"p {p:.4f}; 9% or thicker {T9:.3f}, p {p9:.4f} -> {'PASS' if p < .05 and T > 0 and T9 > 0 else 'FAIL'}")
    b = t[t.group == "blunt"].reset_index(drop=True)
    lo, hi = auc_range(b, b.loss)
    A = auc(b.stuck.values, b.loss.values)
    print(f"7c. blunt airfoils only, {len(b)} runs, {int(b.stuck.sum())} stuck: AUC of the loss {A:.2f} ({lo:.2f} to {hi:.2f}) -> {'PASS' if A >= .7 and lo > .5 else 'FAIL'}")
    r = spearmanr(s.nose, s.peak)[0]
    print(f"7d. nose height against suction peak at CL 1: Spearman {r:.2f} -> {'PASS' if r <= -.8 else 'FAIL'}; by group {s.groupby('group').peak.median().reindex(GROUPS).round(1).to_dict()};"
          f" camber against suction peak {spearmanr(s.camber, s.peak)[0]:.2f}")


if __name__ == "__main__":
    main()
