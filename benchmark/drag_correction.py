"""
A small learned correction to NeuralFoil's drag, tested the way plan/improve-neuralfoil.md set out.

NeuralFoil's drag is multiplied by exp(f), where f is a ridge-regression model of
log(CD_tunnel / CD_NeuralFoil) fitted on the training data only. Inputs are things known
when you make a prediction (never the measured lift):
  A  log Re, NeuralFoil CL, CL^2, log Re * CL
  B  A + camber + thickness
  C  B + NeuralFoil's confidence
Ridge strength is fixed at 1.0 on standardized inputs, chosen before any result was seen.

Step 1: score A, B and C on the test bench (two cross-tunnel splits and 10-fold airfoil CV).
Step 2: pick the best model that LTPT can use (A or B), fit it on both tunnels, and score it
        once on NASA Langley LTPT E387. That is the same airfoil in a third tunnel, not an
        unseen airfoil: E387 is in the training data (421 of 9,130 points). The result files
        were written once, on 29 Oct (entry 1) and 31 Oct (entry 2). A plain run leaves them
        alone; --rescore overwrites them and says so.

Inputs : data/xfoil_decomposition.csv (through testbench.py), data/uiuc_kulfan_fit.csv,
         data/soartech8_kulfan_fit.csv, data/ltpt_neuralfoil_validation.csv
Outputs: data/drag_correction_bench.csv     bench results for A, B, C and the baseline
         data/drag_correction_by_Re.csv     error by Reynolds-number band, before and after
         data/drag_correction_ltpt.csv      the one locked-test result (only with --rescore)
Run    : python benchmark/drag_correction.py [--rescore]
         python benchmark/drag_correction.py --size-check   (plan entry 6: training size against leakage)
"""

import os
import sys
import numpy as np
import pandas as pd

import testbench as tb

DATA = tb.DATA
RIDGE = 1.0
RE_GATE = 150000   # plan entry 2: correct only at Re <= 150,000
FEATURES = {
    "A": ["logRe", "CL", "CL2", "logRe_CL"],
    "B": ["logRe", "CL", "CL2", "logRe_CL", "camber", "thickness"],
    "C": ["logRe", "CL", "CL2", "logRe_CL", "camber", "thickness", "log_unconf"],
}


def shapes():
    """Camber and thickness (fraction of chord) for every geometry key."""
    u = pd.read_csv(os.path.join(DATA, "uiuc_kulfan_fit.csv")).set_index("asb_name")
    s = pd.read_csv(os.path.join(DATA, "soartech8_kulfan_fit.csv")).set_index("model")
    meas = s.primary_source == "measured"
    sc = pd.Series(np.where(meas, s.meas_camber, s.design_camber), index=s.index)
    st = pd.Series(np.where(meas, s.meas_thickness, s.design_thickness), index=s.index)
    return pd.concat([u.max_camber, sc]), pd.concat([u.max_thickness, st])


CAMBER, THICK = shapes()


def design_matrix(d):
    cl = d.NF_CL.to_numpy(float)
    lr = np.log10(d.Re.to_numpy(float) / 1e5)
    cols = dict(logRe=lr, CL=cl, CL2=cl ** 2, logRe_CL=lr * cl,
                camber=d.camber.to_numpy(float) * 100, thickness=d.thickness.to_numpy(float) * 100)
    if "NF_conf" in d:
        cols["log_unconf"] = np.log10(1.001 - np.clip(d.NF_conf.to_numpy(float), 0, 1))
    return pd.DataFrame(cols)


def with_shape(d):
    d = d.copy()
    if "camber" not in d:
        d["camber"] = d.geom_key.map(CAMBER)
        d["thickness"] = d.geom_key.map(THICK)
    return d


class Correction:
    """Ridge correction of log(CD_tunnel / CD_NeuralFoil). design(d) builds the input columns;
    every correction in the plan shares this class and differs only in its design function."""

    def __init__(self, feats, design=None):
        self.feats = feats
        self.design = design_matrix if design is None else design

    def fit(self, d):
        X = self.design(d)[self.feats].to_numpy()
        y = np.log(d.WT_CD.to_numpy(float) / d.NF_CD.to_numpy(float))
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        X, y = X[ok], y[ok]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        A = Z.T @ Z + RIDGE * np.eye(Z.shape[1])
        self.b0 = y.mean()
        self.b = np.linalg.solve(A, Z.T @ (y - self.b0))
        return self

    def predict(self, d):
        Z = (self.design(d)[self.feats].to_numpy() - self.mu) / self.sd
        return d.NF_CD.to_numpy(float) * np.exp(self.b0 + np.einsum("ij,j->i", Z, self.b))  # einsum: matmul raises false warnings on macOS numpy 2.0


def candidate(feats, re_max=None):
    """re_max: fit and apply only at Re <= re_max; everything above keeps NeuralFoil's drag."""
    def cand(train, test):
        if re_max is None:
            return Correction(feats).fit(with_shape(train)).predict(with_shape(test))
        m = Correction(feats).fit(with_shape(train[train.Re <= re_max]))
        out = test.NF_CD.to_numpy(float).copy()
        low = (test.Re <= re_max).to_numpy()
        out[low] = m.predict(with_shape(test[low]))
        return out
    return cand


def by_re(d, model, re_max=None):
    """Error by Re band, cross-tunnel predictions for every point."""
    out = []
    for split, tr, te in tb.splits(d):
        te = te.assign(cd_corr=candidate(FEATURES[model], re_max)(tr, te))
        out.append(te)
    p = pd.concat(out)
    p["err_nf"] = (p.NF_CD - p.WT_CD).abs() / p.WT_CD
    p["err_corr"] = (p.cd_corr - p.WT_CD).abs() / p.WT_CD
    return (p.groupby(["tunnel", "Re_bin"]).agg(n=("err_nf", "size"), neuralfoil=("err_nf", "mean"),
                                                 corrected=("err_corr", "mean")).reset_index())


def ltpt_test(model, re_max=None, drop_e387=False):
    """drop_e387: leave E387 out of the training data, to see how much seeing it in two tunnels helps."""
    d = tb.load()
    d = d if re_max is None else d[d.Re <= re_max]
    if drop_e387:
        d = d[d.airfoil != "e387"]
    m = Correction(FEATURES[model]).fit(with_shape(d))
    t = pd.read_csv(os.path.join(DATA, "ltpt_neuralfoil_validation.csv"))
    t = t[(t.cd > 0) & ~t.hysteresis.astype(bool) & ~t.turbulator.astype(bool)].copy()
    t["camber"], t["thickness"] = CAMBER["e387"], THICK["e387"]
    t["WT_CD"] = t.cd
    corr = m.predict(t)
    if re_max is not None:
        corr = np.where(t.Re <= re_max, corr, t.NF_CD.to_numpy(float))
    e_nf = np.abs(t.NF_CD - t.cd) / t.cd
    e_c = np.abs(corr - t.cd) / t.cd
    return pd.DataFrame([dict(model=model + ("" if re_max is None else f"_Re<={re_max}"), n_train=len(d), n_points=len(t), neuralfoil=e_nf.mean(), corrected=e_c.mean(),
                              neuralfoil_median=e_nf.median(), corrected_median=e_c.median(),
                              share_improved=(e_c < e_nf).mean())])


def size_check(n_draws=200, seed=1):
    """Plan entry 6: is the change from the clean split due to fewer training points? Train A on random
    whole-airfoil subsets of the full training tunnel (shared airfoils kept or dropped at random), each as
    big as the clean training set, and compare."""
    d = tb.load()
    cand = candidate(FEATURES["A"])
    rng = np.random.default_rng(seed)
    for a, b in [("UIUC", "Princeton"), ("Princeton", "UIUC")]:
        tr, te = d[d.tunnel == a], d[d.tunnel == b]
        clean = tr[~tr.airfoil.isin(set(te.airfoil))]
        cnt = tr.airfoil.value_counts()
        res = []
        for _ in range(n_draws):
            take, n = [], 0
            for af in rng.permutation(sorted(cnt.index)):
                if n >= len(clean):
                    break
                take.append(af); n += cnt[af]
            res.append(100 * tb.score("A", "", te, cand(tr[tr.airfoil.isin(take)], te))["vs_neuralfoil"])
        res = np.array(res)
        full = 100 * tb.score("A", "", te, cand(tr, te))["vs_neuralfoil"]
        cl = 100 * tb.score("A", "", te, cand(clean, te))["vs_neuralfoil"]
        print(f"{a}->{b}: all {len(tr)} points {full:+.2f}; clean {len(clean)} points {cl:+.2f}; "
              f"{n_draws} random subsets of the same size: mean {res.mean():+.2f}, middle 95% "
              f"{np.percentile(res, 2.5):+.2f} to {np.percentile(res, 97.5):+.2f}, {100 * np.mean(res >= cl):.1f}% as weak as clean")


def write_locked(df, name, rescore):
    """The LTPT files hold a result scored once. Rewrite them only when asked, and say so."""
    path = os.path.join(DATA, name)
    if os.path.exists(path) and not rescore:
        print(f"Kept {name} as recorded (pass --rescore to overwrite it). Stored result:")
        print(pd.read_csv(path).to_string(index=False))
        return
    if os.path.exists(path):
        print(f"WARNING: --rescore given. Overwriting the locked result in {name}. This is a re-look, not a clean test.")
    df.to_csv(path, index=False, float_format="%.6g")


if __name__ == "__main__":
    RESCORE = "--rescore" in sys.argv[1:]
    pd.set_option("display.width", 160)
    if "--size-check" in sys.argv[1:]:
        size_check()
        sys.exit()
    cands = {"neuralfoil": tb.neuralfoil, **{f"correction_{k}": candidate(v) for k, v in FEATURES.items()}}
    res = tb.run(cands)
    tb.check_baseline(res)
    res.to_csv(os.path.join(DATA, "drag_correction_bench.csv"), index=False, float_format="%.6g")
    pct = ["mean_abs_errCD", "ci_lo", "ci_hi", "vs_neuralfoil", "vs_nf_ci_lo", "vs_nf_ci_hi"]
    print(res.assign(**{c: (res[c] * 100).round(2) for c in pct})[["candidate", "split"] + pct].to_string(index=False))

    cross = res[res.split.isin(["UIUC->Princeton", "Princeton->UIUC"])]
    usable = cross[cross.candidate.isin(["correction_A", "correction_B"])]
    best = usable.groupby("candidate").mean_abs_errCD.mean().idxmin().split("_")[1]
    rb = by_re(tb.load(), best)
    rb.to_csv(os.path.join(DATA, "drag_correction_by_Re.csv"), index=False, float_format="%.6g")
    print(f"\nBy Re band, model {best} (cross-tunnel):")
    print(rb.assign(neuralfoil=(rb.neuralfoil * 100).round(1), corrected=(rb.corrected * 100).round(1)).to_string(index=False))

    print("\nNASA Langley LTPT E387, same airfoil in a third tunnel (scored once, entry 1):")
    write_locked(ltpt_test("A").drop(columns="n_train"), "drag_correction_ltpt.csv", RESCORE)
    print(f"Check, not a locked result: A with E387 left out of training (best on the bench now: {best})")
    print(ltpt_test("A", drop_e387=True).to_string(index=False))

    # Entry 2 of the plan (written before running): correction A at Re <= 150,000 only.
    gated = tb.run({"correction_A_Re<=150k": candidate(FEATURES["A"], RE_GATE)})
    gated = gated[gated.candidate != "neuralfoil"]
    gated.to_csv(os.path.join(DATA, "drag_correction_gated_bench.csv"), index=False, float_format="%.6g")
    print("\nEntry 2: correction A at Re <= 150,000 only")
    print(gated.assign(**{c: (gated[c] * 100).round(2) for c in pct})[["candidate", "split"] + pct].to_string(index=False))
    rg = by_re(tb.load(), "A", RE_GATE)
    rg.to_csv(os.path.join(DATA, "drag_correction_gated_by_Re.csv"), index=False, float_format="%.6g")
    print(rg.assign(neuralfoil=(rg.neuralfoil * 100).round(1), corrected=(rg.corrected * 100).round(1)).to_string(index=False))
    print("LTPT second look (not a clean test):")
    write_locked(ltpt_test("A", RE_GATE).drop(columns="n_train"), "drag_correction_gated_ltpt.csv", RESCORE)
