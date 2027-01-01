"""
Plan session-2026-12-04, entry 1: does the turbulence measured in the LTPT set the right n_crit?

n_crit comes from Mack's correlation, n_crit = -8.43 - 2.4 ln(Tu), with Tu taken from NASA TM-4062
(text and Figure 6) by the tunnel's total pressure. Nothing is fitted. Scored on the same 234 points as
data/ltpt_neuralfoil_validation.csv.

Outputs: data/session_ltpt_mack_ncrit.csv        mean error by n_crit scheme, and by pressure
         data/session_ltpt_mack_ncrit_Re100k.csv matched-angle drag ratio, tunnel against NeuralFoil
Run    : python benchmark/session_ltpt_mack_ncrit.py
"""
import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import aerosandbox as asb

from xfoil_runner import run_sweep, write_dat

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TU_PERCENT = {15: 0.06, 10: 0.075, 5: 0.16, 3: 0.18}   # fixed in the plan before the run
B = 2000


def mack(tu_percent):
    return -8.43 - 2.4 * np.log(tu_percent / 100.0)


MACK_N = {p: mack(t) for p, t in TU_PERCENT.items()}


def nf_cd(af, alpha, Re, n_crit):
    a = af.get_aero_from_neuralfoil(alpha=np.asarray(alpha, float), Re=float(Re), model_size="large", n_crit=float(n_crit))
    return np.atleast_1d(a["CD"])


def scheme_cd(d, af, ncrit_of_row):
    """NeuralFoil drag at every row with n_crit chosen per (Re, pressure) block by ncrit_of_row(psi)."""
    out = np.full(len(d), np.nan)
    for (re, psi), g in d.groupby(["Re", "ptinf_psi"]):
        out[d.index.get_indexer(g.index)] = nf_cd(af, g.alpha_deg, re, ncrit_of_row(psi))
    return out


def xfoil_cd(af, alphas, Re, n_crit):
    """XFoil drag at the given angles (NaN where it did not converge). Same geometry route as
    xfoil_decomposition.py: the Kulfan fit, repanelled to 80 points per side."""
    coords = asb.Airfoil(coordinates=af.to_kulfan_airfoil().coordinates).repanel(n_points_per_side=80).coordinates
    al = np.asarray(alphas, float)
    up = np.unique(np.round(np.concatenate([np.arange(0.0, al.max() + 0.25, 0.5), al[al >= 0]]), 3))
    with tempfile.TemporaryDirectory() as d:
        write_dat(os.path.join(d, "af.dat"), coords, "kulfan")
        pol = run_sweep(d, Re, up, timeout=300, n_iter=300, n_crit=n_crit)
    return np.array([pol.CD[np.isclose(pol.alpha, a, atol=2e-3)].mean() if np.isclose(pol.alpha, a, atol=2e-3).any()
                     else np.nan for a in al])


def block_boot(err, base, blocks):
    keys, inv = np.unique(blocks, return_inverse=True)
    s, sb, n = np.bincount(inv, err), np.bincount(inv, base), np.bincount(inv)
    idx = np.random.default_rng(0).integers(0, len(keys), size=(B, len(keys)))
    diff = (s[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    return np.percentile(diff, [2.5, 97.5])


def main():
    d = pd.read_csv(os.path.join(DATA, "ltpt_neuralfoil_validation.csv"))
    d = d[d.ptinf_psi.notna()].reset_index(drop=True)
    af = asb.Airfoil("e387")
    wt = d.cd.to_numpy(float)
    err = lambda cd: np.abs(cd - wt) / wt
    blocks = (d.Re.astype(int).astype(str) + "|" + d.ptinf_psi.astype(int).astype(str)).to_numpy()
    d["ptinf_psi"] = d.ptinf_psi.astype(int)

    base = err(scheme_cd(d, af, lambda p: 9.0))
    assert abs(base.mean() - d.err_CD.abs().mean()) < 1e-6, "does not reproduce the stored n_crit 9 error"
    rows = []

    def add(name, cd):
        e = err(cd)
        lo, hi = block_boot(e, base, blocks)
        r = dict(scheme=name, n=len(d), mean_abs_err=e.mean(), change_vs_ncrit9=e.mean() - base.mean(),
                 ci_lo=lo, ci_hi=hi)
        for p in (3, 5, 10, 15):
            m = (d.ptinf_psi == p).to_numpy()
            r[f"abs_err_{p}psi"] = e[m].mean()
            r[f"bias_{p}psi"] = ((cd - wt) / wt)[m].mean()
        rows.append(r)
        return e

    add("constant 9 (reference)", scheme_cd(d, af, lambda p: 9.0))
    e_mack = add("Mack from measured Tu", scheme_cd(d, af, lambda p: MACK_N[p]))
    consts = {}
    for n in (5, 6, 7, 8, 9, 10, 11, 12, 13):
        consts[n] = scheme_cd(d, af, lambda p, n=n: float(n))
        add(f"constant {n}", consts[n])
    res = pd.DataFrame(rows)

    # oracle: best constant per pressure (in-sample, not a test)
    orc = []
    for p in (3, 5, 10, 15):
        m = (d.ptinf_psi == p).to_numpy()
        errs = {n: err(c)[m].mean() for n, c in consts.items()}
        best = min(errs, key=errs.get)
        orc.append(dict(psi=p, n=int(m.sum()), mack_n_crit=MACK_N[p], oracle_best_constant=best,
                        err_at_oracle=errs[best], err_at_9=errs[9], err_at_mack=e_mack[m].mean()))
    orc = pd.DataFrame(orc)

    # P4: matched angle at Re = 100,000, three pressures
    rows4 = []
    sub = d[d.Re == 100000]
    pcs = {p: g.sort_values("alpha_deg") for p, g in sub.groupby("ptinf_psi")}
    for lo_p, hi_p in [(5, 15), (10, 15), (5, 10)]:
        a, b = pcs[lo_p], pcs[hi_p]
        al = np.arange(max(a.alpha_deg.min(), b.alpha_deg.min()), min(a.alpha_deg.max(), b.alpha_deg.max()) + 1e-9, 0.25)
        if len(al) < 3:
            continue
        cda = np.interp(al, a.alpha_deg, a.cd); cdb = np.interp(al, b.alpha_deg, b.cd)
        nfa = nf_cd(af, al, 1e5, MACK_N[lo_p]); nfb = nf_cd(af, al, 1e5, MACK_N[hi_p])
        rows4.append(dict(low_psi=lo_p, high_psi=hi_p, n_alpha=len(al), alpha_lo=al.min(), alpha_hi=al.max(),
                          mean_log_ratio_tunnel=np.mean(np.log(cda / cdb)),
                          mean_log_ratio_neuralfoil_mack=np.mean(np.log(nfa / nfb))))
    r4 = pd.DataFrame(rows4)

    # same check with XFoil itself, on the non-negative angles of the common range (alpha 0 to 8, step 0.5)
    ax = np.arange(0.0, 8.01, 0.5)
    xf = {p: xfoil_cd(af, ax, 1e5, MACK_N[p]) for p in (5, 10, 15)}
    nf = {p: nf_cd(af, ax, 1e5, MACK_N[p]) for p in (5, 10, 15)}
    for lo_p, hi_p in [(5, 15), (10, 15), (5, 10)]:
        ok = np.isfinite(xf[lo_p]) & np.isfinite(xf[hi_p])
        m = (r4.low_psi == lo_p) & (r4.high_psi == hi_p)
        r4.loc[m, "xfoil_alpha_0_to_8_n"] = int(ok.sum())
        ta, tb = pcs[lo_p], pcs[hi_p]
        r4.loc[m, "mean_log_ratio_tunnel_alpha_0_to_8"] = np.mean(
            np.log(np.interp(ax, ta.alpha_deg, ta.cd) / np.interp(ax, tb.alpha_deg, tb.cd))[ok])
        r4.loc[m, "mean_log_ratio_xfoil_mack"] = np.mean(np.log(xf[lo_p][ok] / xf[hi_p][ok]))
        r4.loc[m, "mean_log_ratio_neuralfoil_mack_same_alphas"] = np.mean(np.log(nf[lo_p][ok] / nf[hi_p][ok]))

    res.to_csv(os.path.join(DATA, "session_ltpt_mack_ncrit.csv"), index=False, float_format="%.6g")
    orc.to_csv(os.path.join(DATA, "session_ltpt_mack_ncrit_oracle.csv"), index=False, float_format="%.6g")
    r4.to_csv(os.path.join(DATA, "session_ltpt_mack_ncrit_Re100k.csv"), index=False, float_format="%.6g")
    pd.set_option("display.width", 200)
    print({p: round(v, 2) for p, v in MACK_N.items()})
    print(res.round(4).to_string(index=False))
    print(orc.round(4).to_string(index=False))
    print(r4.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
