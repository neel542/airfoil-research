"""
True-XFoil validation of the finished designs.

Drives a headless XFoil binary directly (bypassing AeroSandbox's polar parser,
which is finicky about output-column formatting) and compares true viscous XFoil
polars against the NeuralFoil surrogate used for optimization. Because
NeuralFoil emulates XFoil, this is a parent-solver consistency check rather
than independent physical ground truth.
"""

import os
import numpy as np
import pandas as pd
import aerosandbox as asb

from airfoil_designer import xfoil_polar

OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (this script lives one folder down)
RE = 200e3
ALPHAS = np.arange(0, 9.5, 1.0)
XFOIL = os.path.join(OUT, ".venv", "bin", "xfoil")
if not os.path.exists(XFOIL):
    # without this every polar comes back empty and the CSV looks like XFoil
    # failed to converge everywhere
    raise SystemExit(f"XFoil not found at {XFOIL}. Build it first (THIRD_PARTY_XFOIL.md).")


def run_xfoil_polar(coords, Re, alphas):
    """DataFrame(alpha, CL, CD, CM) from an XFoil viscous sweep, 200 iterations."""
    return xfoil_polar(coords, Re, alphas, XFOIL, n_iter=200)


designs = {
    "B_nominal": pd.read_csv(os.path.join(OUT, "data", "mfg_B_nominal_coords.csv")).values,
    "B_mfg": pd.read_csv(os.path.join(OUT, "data", "mfg_B_mfg_coords.csv")).values,
}

print(f"Validating in XFoil at Re={RE:.0f} ...")
all_rows = []
for name, coords in designs.items():
    af = asb.Airfoil(coordinates=coords)
    xf = run_xfoil_polar(coords, RE, ALPHAS)
    nf_l = af.get_aero_from_neuralfoil(alpha=ALPHAS, Re=RE, model_size="large")
    nf_x = af.get_aero_from_neuralfoil(alpha=ALPHAS, Re=RE, model_size="xxlarge")
    for k, a in enumerate(ALPHAS):
        row = dict(design=name, alpha=float(a),
                   NF_large_LD=float(np.atleast_1d(nf_l["CL"])[k] / np.atleast_1d(nf_l["CD"])[k]),
                   NF_xxlarge_LD=float(np.atleast_1d(nf_x["CL"])[k] / np.atleast_1d(nf_x["CD"])[k]))
        m = xf[np.isclose(xf.alpha, a, atol=0.05)] if not xf.empty else pd.DataFrame()
        row["XFoil_LD"] = float(m.CL.iloc[0] / m.CD.iloc[0]) if len(m) else np.nan
        all_rows.append(row)
    n_conv = xf.shape[0] if not xf.empty else 0
    print(f"  {name}: XFoil converged at {n_conv}/{len(ALPHAS)} alphas")

df = pd.DataFrame(all_rows)
df.to_csv(os.path.join(OUT, "data", "xfoil_validation.csv"), index=False)
print("  wrote data/xfoil_validation.csv")

# Quantify the surrogate gap versus its parent solver
for name in designs:
    d = df[(df.design == name)].dropna(subset=["XFoil_LD"])
    if len(d):
        gap_l = (d.NF_large_LD - d.XFoil_LD).abs().mean()
        gap_x = (d.NF_xxlarge_LD - d.XFoil_LD).abs().mean()
        mean_xf = d.XFoil_LD.mean()
        print(f"  {name}: NeuralFoil vs parent XFoil  |large|={gap_l:.1f} "
              f"({100*gap_l/mean_xf:.0f}%)  |xxlarge|={gap_x:.1f} ({100*gap_x/mean_xf:.0f}%)  "
              f"[mean XFoil L/D={mean_xf:.0f}]")

# Figure: surrogate versus parent-solver reference
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, name in zip(axes, designs):
    d = df[df.design == name].sort_values("alpha")
    ax.plot(d.alpha, d.NF_large_LD, "-o", color="#1f77b4", ms=4, label="NeuralFoil large (opt model)")
    ax.plot(d.alpha, d.NF_xxlarge_LD, "--s", color="#ff7f0e", ms=4, label="NeuralFoil xxlarge")
    ax.plot(d.alpha, d.XFoil_LD, ":^", color="#2ca02c", ms=6, label="XFoil (parent solver)")
    ax.set_title(f"{name}  @ Re=200k"); ax.set_xlabel("AoA [deg]"); ax.grid(alpha=0.3)
axes[0].set_ylabel("L / D"); axes[0].legend()
fig.suptitle("Fidelity check: NeuralFoil surrogate vs parent XFoil solver")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figures", "9_fidelity_check.png"), dpi=160)
print("  updated figures/9_fidelity_check.png with parent XFoil reference")
