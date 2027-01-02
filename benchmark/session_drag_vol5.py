"""
Plan session-2027-01-01, entry 6: do the paper's drag findings hold on Illinois Volume 5 wings it never used?

Clean drag runs, flap at zero, of 13 wings. NeuralFoil from the drawn shape, as for Volumes 1 to 4. The pass rules were
written into the plan before any drag file of these wings was downloaded. With no such file present, the script only
shows how the same numbers behave on random sets of 13 older Illinois wings.

Inputs : data/uiuc_lsat_vol5/*_drag.dat   raw files from https://m-selig.ae.illinois.edu/pd/pub/lsat/vol5/
         data/uiuc_vol5_coords.csv, data/xfoil_decomposition.csv, data/session_matched_cl_points.csv
Output : data/session_drag_vol5_points.csv
Run    : python benchmark/session_drag_vol5.py
"""
import os
import warnings

import aerosandbox as asb
import numpy as np
import pandas as pd

from session_matched_cl import ALPHAS, matched_alpha
from session_stuck_vol5 import NEW
from session_who_wins import curves, pairs, score
from uiuc_lsat_parse import classify, parse_polar

warnings.simplefilter("ignore")
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FLAPPED = {"ag40d-02r", "ag455ct-02r", "s9000"}


def old_points():
    """Volumes 1 to 4: NeuralFoil and tunnel at the same angle, plus NeuralFoil's drag at the measured lift."""
    d = pd.read_csv(os.path.join(DATA, "xfoil_decomposition.csv"))
    m = pd.read_csv(os.path.join(DATA, "session_matched_cl_points.csv"))
    key = ["polar", "alpha", "WT_CL", "WT_CD"]
    return d[d.tunnel == "UIUC"].merge(m.loc[m.tunnel == "UIUC", key + ["M_CD"]].drop_duplicates(key), on=key, how="left")


def kulfan(name, xy):
    """17-number shape and the RMS distance from the drawn one, percent of chord."""
    base = asb.Airfoil(name=name, coordinates=xy)
    kf = base.to_kulfan_airfoil()
    dev = []
    for surface in ("upper_coordinates", "lower_coordinates"):
        c = getattr(base, surface)()
        dev.append(c[:, 1] - getattr(kf, surface)(x_over_c=np.clip(c[:, 0], 0, 1))[:, 1])
    return kf, 100 * np.sqrt(np.nanmean(np.concatenate(dev) ** 2))


def new_points(kind="design"):
    coords = pd.read_csv(os.path.join(DATA, "uiuc_vol5_coords.csv"))
    rows = []
    for shape in NEW:
        path = os.path.join(DATA, "uiuc_lsat_vol5", f"{shape}{'_fp0' if shape in FLAPPED else ''}_drag.dat")
        if not os.path.exists(path):
            continue
        header, blocks = parse_polar(path)
        comment = header.get("comment", "")
        kf, misfit = kulfan(shape, coords[(coords["shape"] == shape) & (coords.kind == kind)][["x", "y"]].values)
        print(f"  {shape:12s} shape misfit {misfit:.2f}% of chord | {len(blocks)} speeds | file says: {comment}")
        if classify(comment) == "tripped" or misfit >= 0.5:
            print("    left out")
            continue
        for b in blocks:
            if not b["rows"]:
                continue
            a = np.array(sorted(b["rows"]))
            at = dict(Re=float(b["Re"]), model_size="large", n_crit=9.0, xtr_upper=1.0, xtr_lower=1.0)
            nf, grid = kf.get_aero_from_neuralfoil(alpha=a[:, 0], **at), kf.get_aero_from_neuralfoil(alpha=ALPHAS, **at)
            angle = matched_alpha(ALPHAS, grid["CL"], a[:, 1])
            rows.append(pd.DataFrame({
                "airfoil": shape, "polar": f"{shape}|{b['Re']}", "Re": b["Re"], "alpha": a[:, 0], "WT_CL": a[:, 1],
                "WT_CD": a[:, 2], "NF_CL": nf["CL"], "NF_CD": nf["CD"], "NF_conf": nf["analysis_confidence"],
                "M_CD": np.where(np.isfinite(angle), np.interp(angle, ALPHAS, grid["CD"]), np.nan)}))
    if not rows:
        return None
    d = pd.concat(rows, ignore_index=True)
    d["Re_bin"] = pd.cut(d.Re, [0, 80e3, 150e3, 250e3, 400e3, 600e3],
                         labels=["40-60k", "100k", "200k", "300-400k", "400-500k"]).astype(str)
    return d


def ranking(d, boots=0):
    """The paper's pair test: how often the tunnel names NeuralFoil's winner, by size of the promised saving."""
    p = pairs(curves(d.assign(XF_CL=np.nan, XF_CD=np.nan)))
    p = p[p.a != p.b].reset_index(drop=True)
    names = np.array(sorted(set(p.a) | set(p.b)))
    rng = np.random.default_rng(0)
    weights = [np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(boots)]
    return score(p, "nf", weights or [np.ones(len(names))], np.searchsorted(names, p.a), np.searchsorted(names, p.b))


def numbers(d):
    same_angle = (d.NF_CD - d.WT_CD) / d.WT_CD
    same_lift = d.M_CD / d.WT_CD - 1
    top = d.WT_CL >= 0.8 * d.groupby("polar").WT_CL.transform("max")
    r = ranking(d).set_index("promised")
    return {"error": 100 * same_angle.abs().mean(), "median": 100 * same_angle.abs().median(),
            "bias": 100 * same_angle.mean(), "error_same_lift": 100 * same_lift.abs().mean(),
            "bias_top": 100 * same_lift[top].mean(), "bias_rest": 100 * same_lift[~top].mean(),
            "right_under5": r.right["under 5%"], "right_10_20": r.right["10-20%"],
            "pairs_under5": r.pairs["under 5%"], "pairs_10_20": r.pairs["10-20%"]}


def main():
    old = old_points()
    new = new_points()
    if new is None:
        rng = np.random.default_rng(0)
        names = np.array(sorted(old.airfoil.unique()))
        t = pd.DataFrame([numbers(old[old.airfoil.isin(rng.choice(names, 13, replace=False))]) for _ in range(500)])
        print(f"No Volume 5 drag file yet. All {len(names)} older wings, then 500 random sets of 13 of them:")
        print(pd.DataFrame({"all": numbers(old), **{f"{q}%": t.quantile(q / 100) for q in (2.5, 50, 97.5)}}).round(1).to_string())
        return
    new.to_csv(os.path.join(DATA, "session_drag_vol5_points.csv"), index=False, float_format="%.6g")
    got = numbers(new)
    share = new.Re_bin.value_counts(normalize=True)
    older = old.assign(e=100 * (old.NF_CD - old.WT_CD).abs() / old.WT_CD).groupby("Re_bin").e.mean()
    expected = float((share * older.reindex(share.index)).sum())
    print(f"\n{new.airfoil.nunique()} wings, {new.polar.nunique()} polars, {len(new)} points; with drag at the same lift "
          f"{int(new.M_CD.notna().sum())}; share by speed {share.round(2).to_dict()}")
    print(pd.Series(got).round(1).to_string())
    print(ranking(new, boots=1000).drop(columns="real_share").round(1).to_string(index=False))
    print(f"expected same-angle error at these speeds from Volumes 1 to 4: {expected:.1f}%")
    e = 100 * (new.NF_CD / new.WT_CD - 1).abs()
    print("\nAfterwards. Worst wings:", e.groupby(new.airfoil).mean().nlargest(3).round(0).to_dict(),
          f"| confidence under 0.9: {e[new.NF_conf < 0.9].mean():.0f}%, 0.95 or more: {e[new.NF_conf >= 0.95].mean():.0f}%")
    print("With the measured model shapes:")
    built = numbers(new_points("measured"))
    print(f"  error {built['error']:.1f}%, right at 10 to 20% {built['right_10_20']:.1f}%")


if __name__ == "__main__":
    main()
