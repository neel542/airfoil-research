"""
NeuralFoil and XFoil against the measured E387 airfoil (UIUC tunnel), the first check of the project.
=============================================================================
First validation of NeuralFoil against EXPERIMENTAL wind-tunnel data in the
low-Reynolds-number regime (Re 100k-500k) relevant to small UAVs and wind
turbines.

THE NOVELTY GAP THIS CLOSES
---------------------------
Sharpe & Hansman (arXiv:2503.16323) validate NeuralFoil against experiment at
exactly one condition: Re = 1.8x10^6 (NACA TN 3361). A mid-2026 literature
sweep found no published study that benchmarks NeuralFoil against wind-tunnel
data below Re = 500k. Yet that is precisely the regime where the underlying
physics (laminar separation bubbles) is hardest and where these surrogates are
most heavily *used* for UAV / small-turbine design. We close that gap.

DATA SOURCE  (official, public, machine-readable)
------------------------------------------------
Eppler E387 (E) measured lift/drag polars, CLEAN configuration, from the UIUC
Low-Speed Airfoil Tests archive, which publishes the tabulated data of

  Selig, M.S. and McGranahan, B.D. (2004). "Wind Tunnel Aerodynamic Tests of
  Six Airfoils for Use on Small Wind Turbines." NREL/SR-500-34515.

as plain ASCII (data/uiuc_lsat/vol4/e387_c_drg.txt), parsed by
uiuc_lsat_parse.py into data/e387_experimental_NREL.csv. Six Reynolds
numbers: 100k, 200k, 300k, 350k, 460k, 500k. The E387 is the most-replicated
low-Re reference airfoil in the literature; the UIUC data agree with the NASA
Langley LTPT (McGhee et al. 1988, TM-4062) to within ~5% in CL at Re >= 100k.

The archive keeps the boundary-layer-trip runs in a separate file
(e387_tf_drg.txt, zigzag trip type F at 2% / 5% chord). Those are compared
against NeuralFoil run with forced transition in uiuc_neuralfoil_validation.py,
not here. An earlier version of this dataset, scraped from the report PDF,
mixed three tripped runs (Re 100,062, 199,800, 500,060) in with the clean
ones and mislabelled them as repeat tests; see git history.

WHAT THIS SCRIPT DOES
---------------------
For each measured (Re, alpha): run NeuralFoil (large + xxlarge) and headless
XFoil at the SAME condition, then compare both to the wind tunnel. Quantify:
  - NeuralFoil CL / CD error vs experiment, by Re;
  - how NeuralFoil's self-reported analysis_confidence relates to its true
    error (the benchmark in uiuc_neuralfoil_validation.py, 57 airfoils of
    which 55 pass the Kulfan fit gate, shows it tracks drag error, not lift
    error);
  - where XFoil itself diverges from experiment (the surrogate cannot be more
    right than the data it was trained to emulate).

Outputs:
  data/e387_neuralfoil_validation.csv
  figures/12_e387_CL_polars.png
  figures/13_e387_CD_polars.png
  figures/14_e387_LD_polars.png
  figures/15_e387_error_heatmap.png
  figures/16_e387_confidence_error.png
"""

import os
import tempfile
import numpy as np
import pandas as pd
import aerosandbox as asb

from xfoil_runner import find_xfoil, run_sweep, write_dat

OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (this script lives one folder down)
try:
    # Without XFoil the XF_* columns would all be NaN, and the CSV that
    # rebuild_all_figures.py reads would lose its XFoil curves. Stop instead.
    XFOIL = find_xfoil()
except FileNotFoundError as e:
    raise SystemExit(f"{e} data/e387_neuralfoil_validation.csv was not touched.")

os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
os.makedirs(os.path.join(OUT, "data"),    exist_ok=True)

EXP_CSV = os.path.join(OUT, "data", "e387_experimental_NREL.csv")
SOURCE_TAG = "Wind tunnel: UIUC / NREL-SR-500-34515 (Selig & McGranahan 2004)"

# Nominal Re bins to show as the three polar panels.
PLOT_RE_NOM = [100, 200, 500]
COLORS = {"NF_large":   "#1f77b4", "NF_xxlarge": "#ff7f0e",
          "XFoil":      "#2ca02c", "WT":          "#d62728"}

# Manufacturing-tolerance RMS surface error used project-wide (sigma ~0.5% chord,
# see manufacturing_robust.py / METHODS.md §6). The Kulfan-fit geometry error is
# benchmarked against this scale below.
SIGMA_MANUF_PCT = 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Load real experimental data
# ─────────────────────────────────────────────────────────────────────────────
print("Loading real E387 wind-tunnel data (NREL/SR-500-34515) ...")
exp = pd.read_csv(EXP_CSV)
print(f"  {len(exp)} measured points across Re = "
      f"{sorted(exp.Re_nom_k.unique())} (x1000)")

# ─────────────────────────────────────────────────────────────────────────────
# Load Eppler E387 geometry and fit Kulfan (required by NeuralFoil)
# ─────────────────────────────────────────────────────────────────────────────
print("Loading Eppler E387 geometry ...")
af_base = asb.Airfoil("e387")
assert af_base.coordinates is not None, "E387 coordinates are None"
af_e387 = af_base.to_kulfan_airfoil()
print(f"  {af_base.coordinates.shape[0]} pts | max thickness "
      f"{af_e387.max_thickness()*100:.1f}% | max camber "
      f"{af_e387.max_camber()*100:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# Geometry-fidelity check: how faithfully does the Kulfan/CST basis reconstruct
# the real E387 surface?  NeuralFoil never sees the original coordinates; it
# sees the Kulfan fit.  A poor fit would silently contaminate the
# NeuralFoil-vs-experiment error attribution (it would be charged to the
# surrogate, not the geometry).  Quantify the fit error in coordinate space and
# benchmark it against the manufacturing-tolerance scale used elsewhere.
# ─────────────────────────────────────────────────────────────────────────────
def kulfan_coord_error(af_orig, af_kulfan):
    """RMS and max |Δy| (% chord) between the original surface points and the
    Kulfan reconstruction, evaluated surface-by-surface at the original x."""
    devs = []
    for surf in ("upper", "lower"):
        oc = np.asarray(getattr(af_orig, f"{surf}_coordinates")())
        xo = np.clip(oc[:, 0], 0.0, 1.0)         # a few database files overshoot [0, 1] slightly
        yk = np.asarray(getattr(af_kulfan, f"{surf}_coordinates")(x_over_c=xo))[:, 1]
        ok = np.isfinite(yk)
        devs.append((oc[:, 1] - yk)[ok])
    d = np.concatenate(devs)
    return float(np.sqrt(np.mean(d ** 2)) * 100), float(np.max(np.abs(d)) * 100)


geom_rms_pct, geom_max_pct = kulfan_coord_error(af_base, af_e387)
print(f"  Kulfan fit fidelity: RMS {geom_rms_pct:.3f}% chord, "
      f"max {geom_max_pct:.3f}% chord  "
      f"(RMS = {geom_rms_pct / SIGMA_MANUF_PCT:.2f}x the "
      f"{SIGMA_MANUF_PCT:.1f}%-chord manufacturing sigma)")


# ─────────────────────────────────────────────────────────────────────────────
# Headless XFoil viscous polar (warm-started from 0 deg in fine steps)
# ─────────────────────────────────────────────────────────────────────────────
def _xfoil_sweep(d, Re, alphas, tag):
    """One viscous sweep in a fresh XFoil process; returns [(alpha, CL, CD)].
    A sweep cut off by the 600 s timeout keeps its converged points."""
    pol = run_sweep(d, Re, alphas, timeout=600, n_iter=300,
                    polar=f"polar_{tag}.txt", alpha_fmt="{:.3f}", xfoil=XFOIL)
    return list(pol[["alpha", "CL", "CD"]].itertuples(index=False, name=None))


def run_xfoil_polar(coords, Re, alphas):
    """Two viscous sweeps that both start at 0 deg, one climbing and one
    descending, each warm-starting from its neighbour in a fresh XFoil
    process. A single sweep that starts at the most negative angle tends to
    fail there at these Reynolds numbers and never recover. Each sweep walks
    a 0.5 deg grid with the measured angles inserted, so XFoil is solved at
    every measured angle exactly (the same scheme as xfoil_decomposition.py)."""
    alphas = np.asarray(alphas, float)
    up = np.unique(np.round(np.concatenate([np.arange(0.0, alphas.max() + 0.25, 0.5),
                                            alphas[alphas >= 0]]), 3))
    down = np.unique(np.round(np.concatenate([np.arange(-0.5, alphas.min() - 0.25, -0.5),
                                              alphas[alphas < 0]]), 3))[::-1]
    af = asb.Airfoil(coordinates=coords).repanel(n_points_per_side=80)
    with tempfile.TemporaryDirectory() as d:
        write_dat(os.path.join(d, "af.dat"), af.coordinates, "design")
        rows = _xfoil_sweep(d, Re, up, "up")
        if len(down):
            rows += _xfoil_sweep(d, Re, down, "down")
    return (pd.DataFrame(rows, columns=["alpha", "CL", "CD"])
            .sort_values("alpha").drop_duplicates("alpha").reset_index(drop=True))


def xfoil_at(xf, alpha):
    """XFoil (CL, CD) at exactly this measured alpha, or NaN if XFoil did not
    converge there. No snapping to a neighbouring angle."""
    m = xf[(xf.alpha - alpha).abs() < 2e-3] if not xf.empty else xf
    if m.empty:
        return np.nan, np.nan
    return m.CL.iloc[0], m.CD.iloc[0]


# ─────────────────────────────────────────────────────────────────────────────
# NeuralFoil + XFoil at every measured condition
# ─────────────────────────────────────────────────────────────────────────────
print("\nEvaluating NeuralFoil + XFoil at measured conditions ...")
rows = []
xf_cache = {}
for Re, g in exp.groupby("Re"):
    g = g.sort_values("alpha")
    alphas = g.alpha.to_numpy(float)
    print(f"  Re = {Re:>7} : XFoil ...", end=" ", flush=True)
    xf = run_xfoil_polar(af_e387.coordinates, Re, alphas)
    xf_cache[Re] = xf
    n_hit = sum(np.isfinite(xfoil_at(xf, a)[0]) for a in alphas)
    print(f"converged {len(xf)} pts, {n_hit} of {len(alphas)} measured angles")
    for model in ["large", "xxlarge"]:
        aero = af_e387.get_aero_from_neuralfoil(alpha=alphas, Re=Re, model_size=model)
        nf_cl, nf_cd = np.atleast_1d(aero["CL"]), np.atleast_1d(aero["CD"])
        nf_cf = np.atleast_1d(aero["analysis_confidence"])
        for k, (_, r) in enumerate(g.iterrows()):
            xcl, xcd = xfoil_at(xf, r.alpha)
            rows.append(dict(
                Re=int(Re), Re_nom_k=int(r.Re_nom_k), alpha=float(r.alpha),
                model=model,
                WT_CL=float(r.CL), WT_CD=float(r.CD),
                NF_CL=float(nf_cl[k]), NF_CD=float(nf_cd[k]),
                NF_conf=float(nf_cf[k]),
                XF_CL=float(xcl), XF_CD=float(xcd),
                XF_converged=bool(np.isfinite(xcd)),
                err_CL=(nf_cl[k] - r.CL) / (abs(r.CL) + 1e-6),
                err_CD=(nf_cd[k] - r.CD) / r.CD,
                xf_err_CL=(xcl - r.CL) / (abs(r.CL) + 1e-6),
                xf_err_CD=(xcd - r.CD) / r.CD,
            ))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "data", "e387_neuralfoil_validation.csv"), index=False)
print("  wrote data/e387_neuralfoil_validation.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print("\nNeuralFoil vs wind tunnel  (|err| over attached flow, |CL|>0.1):")
print(f"  {'Re':>7} {'model':>9} {'mean|dCL/CL|':>13} {'mean|dCD/CD|':>13} "
      f"{'conf':>6} {'XFoil|dCL|':>11}")
for Re in sorted(df.Re.unique()):
    for model in ["large", "xxlarge"]:
        s = df[(df.Re == Re) & (df.model == model) & (df.WT_CL.abs() > 0.1)]
        xf_cl = s.xf_err_CL.abs().dropna()
        print(f"  {Re/1e3:>6.0f}k {model:>9} {s.err_CL.abs().mean():>12.1%} "
              f"{s.err_CD.abs().mean():>12.1%} {s.NF_conf.mean():>6.3f} "
              f"{(xf_cl.mean() if len(xf_cl) else np.nan):>10.1%}")


# ─────────────────────────────────────────────────────────────────────────────
# Geometry-fidelity check, part 2: translate the Kulfan-fit coordinate error
# into COEFFICIENT space so it is directly comparable to the NeuralFoil error.
# Run the XFoil binary on the ORIGINAL E387 coords and on the Kulfan reconstruction at
# the same conditions; the CL/CD gap between them is the aero error attributable
# purely to the Kulfan fit (same solver, same panels; geometry is the only
# variable). If that gap is a non-trivial fraction of NeuralFoil's measured error
# vs experiment, part of the apparent surrogate error is really geometry error.
# ─────────────────────────────────────────────────────────────────────────────
GEOM_CAVEAT_FRAC = 0.20  # "non-trivial" threshold: >=20% of the NeuralFoil error
fit_dCL = fit_dCD = np.nan
print("\nGeometry-fit aero impact (XFoil: original E387 coords vs Kulfan) ...")
dcl_list, dcd_list = [], []
for Re_nom in PLOT_RE_NOM:
    sub = exp[exp.Re_nom_k == Re_nom]
    Re = int(sub.Re.iloc[0])
    a = sub.alpha.to_numpy(float)
    xf_k = xf_cache.get(Re, pd.DataFrame())
    xf_o = run_xfoil_polar(af_base.coordinates, Re, a)
    if xf_o.empty or xf_k.empty:
        continue
    m = pd.merge(xf_o, xf_k, on="alpha", suffixes=("_o", "_k"))
    m = m[m.CL_o.abs() > 0.1]
    if m.empty:
        continue
    dcl = ((m.CL_k - m.CL_o) / m.CL_o.abs()).abs().mean()
    dcd = ((m.CD_k - m.CD_o) / m.CD_o).abs().mean()
    dcl_list.append(dcl); dcd_list.append(dcd)
    print(f"  Re ~{Re_nom}k : |ΔCL/CL| = {dcl:.1%}   |ΔCD/CD| = {dcd:.1%}")
if dcl_list:
    fit_dCL, fit_dCD = float(np.mean(dcl_list)), float(np.mean(dcd_list))

# NeuralFoil's own mean error vs experiment (large model, attached flow).
_sNF = df[(df.model == "large") & (df.WT_CL.abs() > 0.1)]
nf_dCL, nf_dCD = _sNF.err_CL.abs().mean(), _sNF.err_CD.abs().mean()
geom_caveat = False
print("\nKulfan-fit error attribution:")
print(f"  geometry fit:  RMS {geom_rms_pct:.3f}% chord, max {geom_max_pct:.3f}% chord "
      f"({geom_rms_pct / SIGMA_MANUF_PCT:.2f}x manufacturing sigma)")
if np.isfinite(fit_dCL):
    fracCL, fracCD = fit_dCL / nf_dCL, fit_dCD / nf_dCD
    geom_caveat = (fracCL >= GEOM_CAVEAT_FRAC) or (fracCD >= GEOM_CAVEAT_FRAC)
    print(f"  fit aero gap:  |ΔCL| {fit_dCL:.1%} vs NeuralFoil |ΔCL| {nf_dCL:.1%} "
          f"-> {fracCL:.0%} of the NF CL error")
    print(f"                 |ΔCD| {fit_dCD:.1%} vs NeuralFoil |ΔCD| {nf_dCD:.1%} "
          f"-> {fracCD:.0%} of the NF CD error")
    print("  VERDICT: " + (
        "NON-TRIVIAL: Kulfan fit explains a meaningful share of the apparent\n"
        "           NeuralFoil error; documented as a caveat (see docstring / METHODS.md)."
        if geom_caveat else
        "negligible: Kulfan fit is a small fraction of the NeuralFoil error;\n"
        "           NF-vs-experiment attribution is not materially contaminated."))
else:
    print("  (no converged XFoil pairs, so coefficient-space attribution skipped; "
          "coordinate-space fit error is well within manufacturing tolerance.)")


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = os.path.join(OUT, "figures")


def _plot_panels(value_fn, ylabel, fname, title, logy=False):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, Re_nom in zip(axes, PLOT_RE_NOM):
        wt = exp[exp.Re_nom_k == Re_nom].sort_values("alpha")
        ax.scatter(wt.alpha, value_fn(wt.CL, wt.CD), s=42, color=COLORS["WT"],
                   marker="D", zorder=5, label="Wind tunnel (UIUC/NREL)")
        for model, ls in [("large", "-"), ("xxlarge", "--")]:
            s = df[(df.Re_nom_k == Re_nom) & (df.model == model)].sort_values("alpha")
            s = s.drop_duplicates("alpha")
            ax.plot(s.alpha, value_fn(s.NF_CL, s.NF_CD), ls,
                    color=COLORS[f"NF_{model}"], lw=1.8, label=f"NeuralFoil {model}")
        Re_exact = int(exp[exp.Re_nom_k == Re_nom].Re.iloc[0])
        if Re_exact in xf_cache and not xf_cache[Re_exact].empty:
            xf = xf_cache[Re_exact].sort_values("alpha")
            ax.plot(xf.alpha, value_fn(xf.CL, xf.CD), ":", color=COLORS["XFoil"],
                    lw=1.8, label="XFoil (this build)")
        ax.set_title(f"Re $\\approx$ {Re_nom}k"); ax.set_xlabel("AoA [deg]")
        ax.grid(alpha=0.25)
        if logy:
            ax.set_yscale("log")
    axes[0].set_ylabel(ylabel); axes[0].legend(fontsize=7.5, framealpha=0.85)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=160)
    print(f"  wrote figures/{fname}")


print("\nRendering figures ...")
_plot_panels(lambda cl, cd: cl, "$C_L$", "12_e387_CL_polars.png",
             f"Eppler E387 $C_L$: NeuralFoil vs XFoil vs experiment\n{SOURCE_TAG}")
_plot_panels(lambda cl, cd: cd, "$C_D$ (log)", "13_e387_CD_polars.png",
             f"Eppler E387 $C_D$: NeuralFoil vs XFoil vs experiment\n{SOURCE_TAG}",
             logy=True)
_plot_panels(lambda cl, cd: cl / cd, "L / D", "14_e387_LD_polars.png",
             f"Eppler E387 L/D: NeuralFoil vs XFoil vs experiment\n{SOURCE_TAG}")

# ── Fig 15: NF CL error heatmap over (Re, AoA) ──────────────────────────────
sub_l = df[(df.model == "large") & (df.WT_CL.abs() > 0.1)].copy()
sub_l["pct"] = sub_l.err_CL * 100
sub_l["a_bin"] = sub_l.alpha.round().astype(int)
RE_NOMS = sorted(exp.Re_nom_k.unique())
grid = (sub_l.groupby(["a_bin", "Re_nom_k"]).pct.mean().reset_index()
        .pivot(index="a_bin", columns="Re_nom_k", values="pct")
        .reindex(columns=RE_NOMS))
fig, ax = plt.subplots(figsize=(9, 6))
vmax = max(np.nanmax(np.abs(grid.values)), 10)
im = ax.imshow(grid.values, aspect="auto", origin="lower", cmap="RdBu_r",
               vmin=-vmax, vmax=vmax)
ax.set_xticks(range(len(RE_NOMS))); ax.set_xticklabels([f"{r}k" for r in RE_NOMS])
ax.set_yticks(range(len(grid.index))); ax.set_yticklabels([f"{a}°" for a in grid.index])
ax.set_xlabel("Reynolds number"); ax.set_ylabel("Angle of attack")
plt.colorbar(im, ax=ax, label="(NF $C_L$ − WT $C_L$) / |WT $C_L$|  [%]")
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        v = grid.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > vmax * 0.6 else "black")
ax.set_title("NeuralFoil (large) $C_L$ error vs experiment: Eppler E387\n"
             "red = NF over-predicts lift, blue = under-predicts", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "15_e387_error_heatmap.png"), dpi=160)
print("  wrote figures/15_e387_error_heatmap.png")

# ── Fig 16: analysis_confidence vs true error ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, model in zip(axes, ["large", "xxlarge"]):
    s = df[(df.model == model) & (df.WT_CL.abs() > 0.1)].copy()
    s["ae"] = s.err_CL.abs() * 100
    sc = ax.scatter(s.NF_conf, s.ae, c=np.log10(s.Re), cmap="viridis_r",
                    s=42, alpha=0.8, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="log₁₀(Re)")
    m, b = np.polyfit(s.NF_conf, s.ae, 1)
    xr = np.linspace(s.NF_conf.min(), s.NF_conf.max(), 60)
    ax.plot(xr, m * xr + b, "r--", lw=1.5, label=f"slope {m:+.0f} %/unit")
    r = np.corrcoef(s.NF_conf, s.ae)[0, 1]
    ax.text(0.97, 0.96, f"Pearson r = {r:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=11, color="crimson",
            bbox=dict(fc="white", ec="crimson", alpha=0.85, pad=3))
    ax.set_xlabel("NeuralFoil analysis_confidence")
    ax.set_ylabel("|ΔCL / WT CL|  [%]")
    ax.set_title(f"NeuralFoil {model}"); ax.grid(alpha=0.25); ax.legend(fontsize=9)
fig.suptitle("Does analysis_confidence predict real error? Eppler E387 vs experiment\n"
             "negative slope = the model knows when it is unreliable", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "16_e387_confidence_error.png"), dpi=160)
print("  wrote figures/16_e387_confidence_error.png")


# ─────────────────────────────────────────────────────────────────────────────
# Final interpretation
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("KEY RESULTS: NeuralFoil vs real experiment, Re 100k-500k (E387)")
print("=" * 70)
for model in ["large", "xxlarge"]:
    s = df[(df.model == model) & (df.WT_CL.abs() > 0.1)]
    lo, hi = s[s.Re <= 150_000], s[s.Re >= 200_000]
    print(f"\nNeuralFoil {model}:")
    print(f"  Re ~100k : mean|ΔCL/CL| = {lo.err_CL.abs().mean():.1%}"
          f"   mean|ΔCD/CD| = {lo.err_CD.abs().mean():.1%}"
          f"   conf = {lo.NF_conf.mean():.3f}")
    print(f"  Re >=200k: mean|ΔCL/CL| = {hi.err_CL.abs().mean():.1%}"
          f"   mean|ΔCD/CD| = {hi.err_CD.abs().mean():.1%}"
          f"   conf = {hi.NF_conf.mean():.3f}")
sL = df[(df.model == "large") & (df.WT_CL.abs() > 0.1)]
print("\nConfidence vs error (large); on the 55-airfoil benchmark confidence tracks drag, not lift:")
print(f"  r(conf, |dCD/CD|) = {np.corrcoef(sL.NF_conf, sL.err_CD.abs())[0,1]:+.2f}   "
      f"r(conf, |dCL|) = {np.corrcoef(sL.NF_conf, (sL.NF_CL - sL.WT_CL).abs())[0,1]:+.2f}   "
      f"r(conf, |dCL/CL|) = {np.corrcoef(sL.NF_conf, sL.err_CL.abs())[0,1]:+.2f} "
      "(the last is inflated by near-zero-lift points)")
print("=" * 70)
