"""
Plan session-2026-12-04, entry 2: does a Reynolds-dependent n_crit flatten the Re trend in the bias?

n_crit(Re) = N_ref + slope * ln(Re / 200,000), clipped to [3, 15]. Mack's correlation with turbulence that
scales as 1/speed gives slope 2.4 (candidate M). Candidate F also chooses the slope from a small grid.
N_ref (and the slope for F) is chosen on the training airfoils only, by lowest mean |error|.

NeuralFoil large, free transition, the same geometries as nf_boundary_layer.py. The expensive part is
NeuralFoil's drag at every point for n_crit 3 to 15 in steps of 0.5; it is computed once and cached in
data/session_ncrit_grid.npz. Drag at an in-between n_crit is interpolated linearly in log CD; the script
reports how far that is from a direct NeuralFoil call.

Outputs: data/session_ncrit_grid.npz            cached drag grid (float32)
         data/session_ncrit_re_bench.csv        bench results for the two candidates
         data/session_ncrit_re_bias_by_Re.csv   mean signed error by Re band and tunnel
Run    : python benchmark/session_ncrit_re.py
"""
import os
import warnings

import numpy as np
import pandas as pd

import testbench as tb
from nf_boundary_layer import kulfan_geometries

warnings.simplefilter("ignore")
DATA = tb.DATA
GRID = np.arange(3.0, 15.01, 0.5)
RE_REF = 2e5
NREF_GRID = np.arange(5.0, 13.01, 0.5)
SLOPES = [0.0, 0.8, 1.6, 2.4, 3.2, 4.0, 4.8]
RE_BANDS = [(40e3, 80e3, "40-80k"), (80e3, 130e3, "80-130k"), (130e3, 180e3, "130-180k"),
            (180e3, 250e3, "180-250k"), (250e3, 550e3, "250-550k")]
CACHE = os.path.join(DATA, "session_ncrit_grid.npz")


def n_of_re(Re, n_ref, slope):
    return np.clip(n_ref + slope * np.log(np.asarray(Re, float) / RE_REF), GRID[0], GRID[-1])


def interp_cd(logcd, n):
    """logcd: (rows, len(GRID)); n: (rows,). Linear interpolation in log CD along n_crit."""
    pos = (n - GRID[0]) / (GRID[1] - GRID[0])
    i = np.clip(np.floor(pos).astype(int), 0, len(GRID) - 2)
    w = pos - i
    r = np.arange(len(n))
    return np.exp((1 - w) * logcd[r, i] + w * logcd[r, i + 1])


def build_grid(d):
    geoms = kulfan_geometries(d)
    out = np.full((len(d), len(GRID)), np.nan, dtype=np.float32)
    for k, (polar, g) in enumerate(d.groupby("polar", sort=False), 1):
        kf = geoms[(g.tunnel.iloc[0], g.geom_key.iloc[0])]
        al = g.alpha.to_numpy(float)
        for j, n in enumerate(GRID):
            a = kf.get_aero_from_neuralfoil(alpha=al, Re=float(g.Re.iloc[0]), model_size="large", n_crit=float(n),
                                            xtr_upper=1.0, xtr_lower=1.0)
            out[d.index.get_indexer(g.index), j] = np.atleast_1d(a["CD"])
        if k % 100 == 0:
            print(f"  {k} polars", flush=True)
    return out


def load_grid(d):
    if os.path.exists(CACHE):
        z = np.load(CACHE)["cd"]
        assert z.shape == (len(d), len(GRID))
        return z
    z = build_grid(d)
    np.savez_compressed(CACHE, cd=z)
    return z


def check_interp(d, grid_cd):
    """Interpolated drag against a direct NeuralFoil call at n_crit 7.3 and 10.7, on 40 random polars."""
    geoms = kulfan_geometries(d)
    rng = np.random.default_rng(1)
    polars = list(d.groupby("polar", sort=False))
    errs = []
    for k in rng.choice(len(polars), 40, replace=False):
        _, g = polars[k]
        kf = geoms[(g.tunnel.iloc[0], g.geom_key.iloc[0])]
        rows = d.index.get_indexer(g.index)
        for n in (7.3, 10.7):
            direct = np.atleast_1d(kf.get_aero_from_neuralfoil(
                alpha=g.alpha.to_numpy(float), Re=float(g.Re.iloc[0]), model_size="large", n_crit=n,
                xtr_upper=1.0, xtr_lower=1.0)["CD"])
            approx = interp_cd(np.log(grid_cd[rows].astype(float)), np.full(len(rows), n))
            errs.append(np.abs(approx - direct) / direct)
    e = np.concatenate(errs)
    return dict(median=np.median(e), p95=np.percentile(e, 95), max=e.max())


def make_candidate(grid_cd, slopes):
    logcd = np.log(grid_cd.astype(float))

    def cand(train, test):
        def err_for(df, n_ref, slope):
            rows = df.index.to_numpy()
            p = interp_cd(logcd[rows], n_of_re(df.Re.to_numpy(float), n_ref, slope))
            return np.abs(p - df.WT_CD.to_numpy(float)) / df.WT_CD.to_numpy(float)
        best, best_e = None, np.inf
        for s in slopes:
            for n_ref in NREF_GRID:
                e = err_for(train, n_ref, s).mean()
                if e < best_e:
                    best, best_e = (n_ref, s), e
        cand.last = best
        rows = test.index.to_numpy()
        return interp_cd(logcd[rows], n_of_re(test.Re.to_numpy(float), *best))
    return cand


def bias_by_band(d, pred):
    rows = []
    e = (pred - d.WT_CD.to_numpy(float)) / d.WT_CD.to_numpy(float)
    for tunnel, g in d.groupby("tunnel"):
        out = {}
        for lo, hi, lab in RE_BANDS:
            m = (g.Re >= lo) & (g.Re < hi)
            out[lab] = e[g.index[m].to_numpy()].mean()
        rows.append(dict(tunnel=tunnel, **out))
    return pd.DataFrame(rows)


def main():
    d = tb.load()
    grid_cd = load_grid(d)
    print("interpolation check vs direct NeuralFoil:", {k: round(v, 5) for k, v in check_interp(d, grid_cd).items()})
    # the grid at n_crit 9 must reproduce the stored NeuralFoil drag
    nf9 = grid_cd[:, list(GRID).index(9.0)].astype(float)
    assert np.nanmax(np.abs(nf9 - d.NF_CD) / d.NF_CD) < 1e-4, "grid at n_crit 9 does not match stored NF_CD"

    cands = {"neuralfoil": tb.neuralfoil, "M_mack_slope_2.4": make_candidate(grid_cd, [2.4]),
             "F_free_slope": make_candidate(grid_cd, SLOPES)}
    rows, fits = [], []
    for name, cand in cands.items():
        for split, tr, te in tb.splits(d):
            rows.append(tb.score(name, split, te, cand(tr, te)))
            if hasattr(cand, "last"):
                fits.append(dict(candidate=name, split=split, n_ref=cand.last[0], slope=cand.last[1]))
        rows.append(tb.score(name, "airfoil-CV", d, tb.cv_predict(d, cand)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(DATA, "session_ncrit_re_bench.csv"), index=False, float_format="%.6g")
    fit = pd.DataFrame(fits)
    fit.to_csv(os.path.join(DATA, "session_ncrit_re_fits.csv"), index=False)

    # bias flattening, from airfoil-CV predictions (every point scored by a model that never saw its airfoil)
    out = []
    for name, cand in cands.items():
        pred = d.NF_CD.to_numpy(float) if name == "neuralfoil" else tb.cv_predict(d, cand)
        b = bias_by_band(d, pred)
        b["candidate"] = name
        b["spread_points"] = (b[[l for _, _, l in RE_BANDS]].max(axis=1) - b[[l for _, _, l in RE_BANDS]].min(axis=1)) * 100
        out.append(b)
    bias = pd.concat(out)
    bias.to_csv(os.path.join(DATA, "session_ncrit_re_bias_by_Re.csv"), index=False, float_format="%.6g")

    pd.set_option("display.width", 200)
    show = res.assign(**{c: (res[c] * 100).round(2) for c in
                         ["mean_abs_errCD", "ci_lo", "ci_hi", "vs_neuralfoil", "vs_nf_ci_lo", "vs_nf_ci_hi"]})
    print(show[["candidate", "split", "mean_abs_errCD", "vs_neuralfoil", "vs_nf_ci_lo", "vs_nf_ci_hi", "n_points"]]
          .to_string(index=False))
    print(fit.to_string(index=False))
    print(bias.set_index(["candidate", "tunnel"]).round(4).to_string())


if __name__ == "__main__":
    main()
