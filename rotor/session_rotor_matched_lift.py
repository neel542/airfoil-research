"""
The example rotor again, with the drag error a designer meets at a set lift.

The rotor study trims to a set thrust, so each blade section works at a set lift, but its drag error was fitted at a set
angle of attack. Here the same Gamma model is refitted to the error at matched lift (NeuralFoil's drag at the angle where
it gives the tunnel's lift) and pushed through the same rotor, the same draws and the same weight loop. The sign follows
the matched-lift bias of points with tunnel CL 0.1 to 0.5, which is where this blade works (0.15 to 0.42).

Inputs : data/xfoil_decomposition.csv, data/session_matched_cl_points.csv, the geometries from nf_boundary_layer.py
Outputs: data/session_rotor_matched_lift.csv
Run    : python rotor/session_rotor_matched_lift.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "benchmark")]
import fit_error_model as fem
import rotor_uncertainty as ru
import testbench as tb
from nf_boundary_layer import kulfan_geometries

DATA = ru.DATA


def points():
    """Matched-lift points with camber, thickness and NeuralFoil's confidence at the matched angle."""
    m = pd.read_csv(os.path.join(DATA, "session_matched_cl_points.csv"))
    d = tb.load()
    geoms = kulfan_geometries(d)
    key = d.drop_duplicates("polar").set_index("polar").geom_key
    out = []
    for polar, g in m.groupby("polar", sort=False):
        kf = geoms[(g.tunnel.iloc[0], key[polar])]
        a = kf.get_aero_from_neuralfoil(alpha=g.M_alpha.values, Re=float(g.Re.iloc[0]), model_size="large", n_crit=9.0)
        out.append(g.assign(NF_conf=np.atleast_1d(a["analysis_confidence"]), check=np.atleast_1d(a["CD"]),
                            camber=float(kf.max_camber()), thickness=float(kf.max_thickness())))
    t = pd.concat(out)
    print(f"{len(t)} points; NeuralFoil's drag at the matched angle reproduces the saved one to {100 * (t.check / t.M_CD - 1).abs().max():.2f}% at worst")
    return t[t.WT_CL.abs() > 0.1].assign(alpha=lambda x: x.M_alpha, y=lambda x: np.maximum(x.err_matched_CL, fem.Y_FLOOR))


class MatchedLiftError(ru.DragError):
    def __init__(self, t):
        X, names = fem.features(t, fem.SPECS["full"])
        beta, self.phi, _ = fem.fit_gamma(X, t.y.to_numpy())
        self.beta = dict(zip(names, beta))
        b = t[(t.WT_CL >= 0.1) & (t.WT_CL <= 0.5)]
        g = b.groupby(pd.cut(b.Re, np.geomspace(50e3, 550e3, 8)), observed=True).agg(Re=("Re", "mean"), bias=("bias_matched_CL", "mean"))
        self.bias_Re, self.bias_val = g.Re.to_numpy(), g.bias.to_numpy()


def main():
    section = ru.Section()
    rotor, nominal, st = ru.design_point(section)
    rows = []
    for label, err in (("same angle (the paper)", ru.DragError()), ("same lift", MatchedLiftError(points()))):
        conf = section.confidence(st.alpha_deg.values, st.Re.values)
        mu = err.expected_magnitude(conf, st.Re.values, st.alpha_deg.values, section.camber_pct, section.thickness_pct)
        rng = np.random.default_rng(ru.SEED)
        e = err.draw(mu, st.Re.values, ru.N_DRAWS, rng, signed=True, correlated=True)
        dP = np.array([100 * (nominal["P"] / rotor.trim(ru.THRUST_PER_ROTOR, cd_scale=ru.cd_scale_from_error(x))[0]["P"] - 1) for x in e])
        mean_e = e.mean(axis=1)
        print(f"\n{label}: expected drag error over the blade {100 * mu.mean():.1f}% (stations {100 * mu.min():.1f} to {100 * mu.max():.1f}), "
              f"bias at the blade's mean Re {100 * err.bias(st.Re.mean()):+.1f}%")
        print(f"  hover power error: mean {dP.mean():+.2f}, sd {dP.std(ddof=1):.2f}, 5th {np.percentile(dP, 5):+.2f}, 95th {np.percentile(dP, 95):+.2f}, mean size {np.abs(dP).mean():.2f}%")
        base = ru.closure(rotor)["m_total_kg"]
        for q in (5, 50, 95):
            x = np.percentile(mean_e, q)
            c = ru.closure(rotor, cd_scale=float(ru.cd_scale_from_error(x)))
            rows.append(dict(error=label, percentile=q, drag_error_pct=100 * x, mass_kg=c["m_total_kg"], mass_error_pct=100 * (base / c["m_total_kg"] - 1),
                             expected_error_pct=100 * mu.mean(), power_mean=dP.mean(), power_sd=dP.std(ddof=1), power_p05=np.percentile(dP, 5),
                             power_p95=np.percentile(dP, 95), power_abs=np.abs(dP).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(DATA, "session_rotor_matched_lift.csv"), index=False)
    print(); print(t.iloc[:, :5].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
