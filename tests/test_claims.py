"""
Pin the numbers quoted in PAPER.md / README.md to the data files, so prose
and data cannot drift apart silently. Run with `python tests/test_claims.py`
or `pytest tests/`.
"""
import os
import re
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def _csv(name):
    return pd.read_csv(os.path.join(DATA, name))


def _close(actual, expected, tol, what):
    assert abs(actual - expected) <= tol, f"{what}: {actual:.4f} vs quoted {expected} (tol {tol})"


def test_benchmark_set_and_kulfan_gate():
    fit = _csv("uiuc_kulfan_fit.csv")
    assert set(fit[~fit.fit_ok].asb_name) == {"a18", "be50"}
    assert fit.fit_ok.sum() == 55
    _close(float(fit[fit.asb_name == "e387"].kulfan_rms_pct.iloc[0]), 0.15, 0.01, "E387 Kulfan RMS %")


def test_headline_by_Re():
    r = _csv("uiuc_validation_by_Re.csv")
    L = r[r.model == "large"].set_index("Re_bin")
    assert int(L.n.sum()) == 4428
    v = _csv("uiuc_neuralfoil_validation.csv")
    c = v[(v.config == "clean") & (v.NF_mode == "free") & (v.model == "large") & v.fit_ok]
    _close(c.dCL.abs().mean(), 0.072, 0.002, "mean |dCL|")
    _close(c.err_CD.abs().mean(), 0.123, 0.004, "mean |dCD/CD|")
    _close(c.err_CD.abs().median(), 0.081, 0.004, "median |dCD/CD|")
    _close(c.err_CD.mean(), 0.004, 0.005, "CD bias")
    _close(L.loc["40-60k", "mean_abs_err_CD"], 0.22, 0.01, "60k drag error")
    _close(L.loc["40-60k", "mean_err_CD"], 0.13, 0.02, "60k drag bias")
    _close(L.loc["400-500k", "mean_err_CD"], -0.065, 0.01, "400-500k drag bias")
    _close(L.loc["200k", "median_abs_err_CD"], 0.07, 0.01, "200k median drag error")


def test_lift_error_camber_split():
    ba = _csv("uiuc_validation_by_airfoil.csv")
    b = ba[ba.fit_ok]
    hi = b[b.max_camber >= 0.05]
    assert len(hi) == 10 and {"s1223", "s1210", "fx63137", "naca6409"} <= set(hi.asb_name)
    _close(b[b.max_camber < 0.05].mean_abs_dCL.mean(), 0.066, 0.004, "|dCL| low camber")
    _close(hi.mean_abs_dCL.mean(), 0.113, 0.005, "|dCL| high camber")


def test_LD_error_band():
    v = _csv("uiuc_neuralfoil_validation.csv")
    d = v[(v.config == "clean") & (v.NF_mode == "free") & (v.model == "large") & v.fit_ok & (v.WT_CL > 0.2)]
    e = (d.NF_CL / d.NF_CD - d.WT_CL / d.WT_CD) / (d.WT_CL / d.WT_CD)
    assert len(d) == 3151
    _close(e.abs().median(), 0.15, 0.01, "median |dLD/LD|")
    _close(e.abs().mean(), 0.21, 0.01, "mean |dLD/LD|")
    _close(e.mean(), 0.15, 0.01, "L/D bias")
    em = pd.read_json(os.path.join(DATA, "error_model.json"), typ="series")
    _close(float(em.LD_band_pct) / 100, e.abs().median(), 0.01, "error_model LD_band_pct")


def test_tripped_forced_transition():
    v = _csv("uiuc_neuralfoil_validation.csv")
    t = v[(v.volume == "vol4") & (v.config == "tripped") & (v.model == "large")]
    assert len(t[t.NF_mode == "free"]) == 247
    _close(t[t.NF_mode == "free"].err_CD.mean(), -0.19, 0.01, "tripped, free-transition CD bias")
    _close(t[t.NF_mode == "forced"].err_CD.mean(), -0.02, 0.01, "tripped, forced-transition CD bias")
    assert t[t.NF_mode == "forced"].dCL.abs().mean() < 0.6 * t[t.NF_mode == "free"].dCL.abs().mean()
    # the 643-point subset the paper quotes: trips on both surfaces (from the
    # raw header positions, not the 1.0 NeuralFoil input) on the benchmark airfoils
    sub = _csv("uiuc_validation_tripped_subsets.csv").set_index(["subset", "NF_mode"])
    b = "all both-surface trips, benchmark airfoils"
    assert int(sub.loc[(b, "free"), "n"]) == 643 and int(sub.loc[(b, "free"), "n_airfoils"]) == 13
    _close(sub.loc[(b, "free"), "mean_err_CD"], -0.226, 0.01, "643 tripped, free-transition CD bias")
    _close(sub.loc[(b, "forced"), "mean_err_CD"], -0.060, 0.01, "643 tripped, forced-transition CD bias")
    _close(sub.loc[(b, "forced"), "mean_abs_dCL"] / sub.loc[(b, "free"), "mean_abs_dCL"], 0.67, 0.03,
           "643 tripped, lift error falls by a third")
    u = "upper-surface-only trips, benchmark airfoils"
    assert int(sub.loc[(u, "free"), "n"]) == 242 and int(sub.loc[(u, "free"), "n_files"]) == 6
    _close(sub.loc[(u, "free"), "mean_err_CD"], 0.063, 0.01, "242 aft trips, free CD bias")
    _close(sub.loc[(u, "forced"), "mean_err_CD"], -0.055, 0.01, "242 aft trips, forced CD bias")
    _close(sub.loc[(u, "free"), "mean_abs_err_CD"], 0.128, 0.01, "242 aft trips, free CD error")
    _close(sub.loc[(u, "forced"), "mean_abs_err_CD"], 0.147, 0.01, "242 aft trips, forced CD error")
    # and the two tunnels' tripped sets together are the 2,629 the abstract quotes
    a = "all tripped runs, benchmark airfoils"
    assert int(sub.loc[(a, "free"), "n"]) == int(sub.loc[(b, "free"), "n"]) + int(sub.loc[(u, "free"), "n"])
    pr = _csv("soartech8_validation_tripped.csv")
    assert int(sub.loc[(a, "free"), "n"]) + int(pr[pr.NF_mode == "free"].n.sum()) == 2629


def test_rotor_propagation():
    """Section 3.5: the drag error through a rotor and then through a design loop."""
    d = _csv("rotor_design.csv")
    assert len(d) == 24 and bool(d.inside_envelope.all()), \
        "every blade station must sit inside the benchmark's Reynolds range"
    _close(d.Re.min(), 117.5e3, 2e3, "root-cut Reynolds number")
    _close(d.Re.max(), 475.5e3, 3e3, "tip Reynolds number")
    _close(float(np.interp(0.75, d.x, d.Re)), 405.7e3, 3e3, "Reynolds number at 0.75R")

    # the verification gate: the induced share Govindarajan quoted
    P_i, P_p = d.dQ_i.sum(), d.dQ_p.sum()
    induced_frac = P_i / (P_i + P_p)
    _close(induced_frac, 0.631, 0.02, "induced share of hover power")
    assert 0.50 <= induced_frac <= 0.75, "rotor is not representative of the class"

    # the error the blade actually inherits, which is not the pooled headline
    _close(d.expected_errCD.mean(), 0.074, 0.004, "blade-average expected drag error")
    _close(d.expected_errCD.max(), 0.123, 0.006, "worst blade station (the root)")
    _close(d.expected_errCD.min(), 0.063, 0.004, "best blade station (mid-span)")
    assert d.expected_errCD.iloc[0] == d.expected_errCD.max(), \
        "the root cut should be the least trustworthy station"

    s = _csv("rotor_propagation_summary.csv").set_index("case")
    # correlated errors do not cancel along the blade; independent ones do
    assert s.loc["correlated_signed"].sd_dP > 3 * s.loc["independent_signed"].sd_dP
    _close(s.loc["correlated_signed"].mean_abs, 2.87, 0.25, "correlated mean power error")
    # and it agrees with the arithmetic: profile share x mean section drag error
    assert abs(s.loc["correlated_signed"].mean_abs - (1 - induced_frac) * 7.4) < 1.0, \
        "Monte Carlo disagrees with the analytic profile-share estimate"

    # the mechanism generalises across rotors even though the number does not
    sw = _csv("rotor_sizing_sweep.csv")
    ok = sw[sw.all_inside_envelope]
    assert len(sw) == 48 and len(ok) == 28
    ratio = ok.dP_pct_at_11p7 / ((1 - ok.induced_frac) * 11.7)
    _close(ratio.mean(), 0.93, 0.02, "power error / (profile share x drag error)")
    assert ratio.std() < 0.03, "the propagation law should hold across every rotor tested"
    assert ok.dP_pct_at_11p7.max() / ok.dP_pct_at_11p7.min() > 3, \
        "the propagated error should vary strongly with the rotor"

    # the deterministic rule sits about a tenth below the Monte Carlo, because
    # drawing the whole distribution is not the same as perturbing by its mean
    rule = 0.93 * (1 - induced_frac) * 100 * d.expected_errCD.mean()
    mc_sym = s.loc["correlated_symmetric"].mean_abs
    assert 1.0 < mc_sym / rule < 1.25, "the rule and the draw have drifted apart"

    # forward flight: the profile share, and the error with it, rise with speed
    ff = _csv("rotor_forward_flight.csv")
    assert ff.inflow_converged.all()
    assert ff.mu.max() <= 0.21, "the forward-flight model is not defensible past mu = 0.2"
    assert (ff.P_induced > 0).all(), "a negative induced power means the model has left its range"
    hover, peak = ff.iloc[0], ff.loc[ff.dP_pct.idxmax()]
    _close(hover.profile_frac, 0.407, 0.01, "profile share in hover")
    _close(peak.profile_frac, 0.678, 0.01, "peak profile share")
    _close(peak.dP_pct / hover.dP_pct, 1.71, 0.06, "forward flight vs hover")
    assert peak.V > hover.V, "the profile share must rise with airspeed"
    # the power bucket, and the unhappy coincidence in it
    assert abs(ff.loc[ff.P_shaft.idxmin()].V - peak.V) <= 4, \
        "least-power speed and worst-error speed should sit close together"
    # the propagation rule survives the change of flight condition
    assert 0.92 < ff.law_coeff.min() and ff.law_coeff.max() < 0.98

    w = _csv("rotor_weight_closure.csv").set_index("label")
    assert w.converged.all()
    _close(w.loc["model"].m_total_kg, 15.71, 0.05, "take-off mass the model predicts")
    for lab in ["5th percentile", "median", "95th percentile"]:
        r = w.loc[lab]
        assert 0.55 < r.amplification < 0.80, f"{lab}: amplification outside the reported band"
        assert abs(r.d_power_pct) > abs(r.d_power_pct_fixed_mass), \
            f"{lab}: the closure loop must grow the power error, not shrink it"
        assert 1.5 < r.loop_gain < 3.0, f"{lab}: loop gain outside the reported band"
        assert abs(r.d_mass_pct) < abs(r.e_pct), f"{lab}: weight error must be below drag error"
    _close(w.loc["5th percentile"].d_mass_g, -2573, 60, "5th-percentile take-off mass miss")


def test_bemt_inflow_bracket():
    """The inflow root-finder used to cap induced velocity at a quarter of the
    local rotational speed. The rotor study's design point sat at 0.977 of
    that cap without ever crossing it, and a fixed-pitch propeller root at 36
    degrees needs about twice it. An element that hit the cap fell back to
    zero inflow and sat fully stalled, silently. This test uses an analytic
    section so it runs in milliseconds rather than building a NeuralFoil table."""
    sys.path.insert(0, os.path.join(ROOT, "rotor"))
    import rotor_uncertainty as ru

    class Analytic:
        name, camber_pct, thickness_pct = "analytic", 0.0, 12.0
        def __call__(self, alpha, Re):
            cl = np.clip(2 * np.pi * np.deg2rad(np.atleast_1d(alpha)), -1.2, 1.2)
            return cl, 0.02 + 0.05 * cl ** 2

    rot = ru.Rotor(R=0.1143, n_blades=2, chord_root=0.02, taper=1.0, rpm=4000,
                   twist_rate_deg=0.0, root_cut=0.30, n_elem=12, section=Analytic())
    # a propeller-like pitch distribution, 38 degrees at the root and 13 at the tip
    rot.twist = np.deg2rad(np.interp(rot.x, [0.30, 1.0], [38.0, 13.4]))
    out, d = rot.solve(0.0)
    old_cap = 0.25 * rot.omega * rot.r
    assert (d.vi / old_cap).max() > 1.0, "the test blade must actually need more than the old cap"
    assert (d.vi > 1e-3).all(), "an element fell back to zero inflow"
    assert out["T"] > 0 and out["P"] > 0
    # every element actually balances momentum, not just returns something
    for i in range(len(rot.x)):
        phi = np.arctan2(d.vi[i], rot.omega * rot.r[i])
        res = rot._residual(phi, i, 0.0, 1.0)[0]
        assert abs(res) < 1e-6 * max(1.0, abs(d.dT[i] / d.dr[i])), f"element {i} unbalanced"

    # The first repair only moved the cap to 0.95 of the rotational speed.
    # A solid, steeply pitched four-blade root needs more than that, and
    # there must still be no cap.
    class Strong(Analytic):
        def __call__(self, alpha, Re):
            cl = np.clip(2 * np.pi * np.deg2rad(np.atleast_1d(alpha)), -2.0, 2.0)
            return cl, 0.02 + 0.05 * cl ** 2
    rot = ru.Rotor(R=0.1143, n_blades=4, chord_root=0.05, taper=1.0, rpm=4000,
                   twist_rate_deg=0.0, root_cut=0.30, n_elem=12, section=Strong())
    rot.twist = np.deg2rad(np.interp(rot.x, [0.30, 1.0], [75.0, 13.4]))
    out, d = rot.solve(0.0)
    assert (d.vi / (0.95 * rot.omega * rot.r)).max() > 1.0, "the test must exceed the second cap"
    assert out["T"] > 0

    # A lift curve with a stall dip balances momentum at more than one
    # inflow. The solver must take the lowest-inflow balance and say so.
    class Dip(Analytic):
        def __call__(self, alpha, Re):
            a = np.atleast_1d(alpha)
            cl = np.clip(2 * np.pi * np.deg2rad(a), -1.2, 1.2) - 0.9 * np.exp(-((a - 12.0) / 1.2) ** 2)
            return cl, 0.02 + 0.05 * cl ** 2
    rot = ru.Rotor(R=0.1143, n_blades=2, chord_root=0.02, taper=1.0, rpm=4000,
                   twist_rate_deg=0.0, root_cut=0.30, n_elem=12, section=Dip())
    rot.twist = np.full_like(rot.x, np.deg2rad(22.0))
    out, d = rot.solve(0.0)
    assert out["n_multiroot"] > 0, "the dip must produce multiple balances"
    for i in range(len(rot.x)):
        grid = np.linspace(1e-6, np.arctan2(d.vi[i], rot.omega * rot.r[i]), 400)[:-1]
        assert (rot._residual(grid, i, 0.0, 1.0) > 0).all(), \
            f"element {i}: a lower-inflow balance was skipped"

    # Iterative solvers must fail loudly when their iteration budget is
    # exhausted; returning the last iterate would make downstream CSVs look
    # converged when they are not.
    with pytest.raises(RuntimeError, match="weight closure did not converge"):
        ru.closure(rot, max_iter=0)
    ff = ru.ForwardFlight(rot, weight_N=100.0)
    with pytest.raises(RuntimeError, match="forward-flight inflow did not converge"):
        ff.solve(0.0, collective=0.0, max_iter=0)


def test_manufacturing_samples_are_physical_and_complete():
    """The declared validation population is paired and conditioned on a
    physical local-thickness constraint; no bad geometry may be scored or
    silently dropped after aerodynamic evaluation."""
    v = _csv("manufacturing_validation.csv")
    p = _csv("manufacturing_perturbations.csv")
    pert = v[v["sample"] == "perturbed"]
    assert len(p) == 40 and len(pert) == 80
    assert p.sample_id.tolist() == list(range(40))
    assert set(pert.design) == {"B_nominal", "B_mfg"}
    for _, g in pert.groupby("design"):
        assert g.sample_id.tolist() == list(range(40))
    assert pert.geometry_valid.all()
    assert pert.min_local_thickness.min() >= 0.004 - 1e-12
    assert p.min_thickness_B_nominal.min() >= 0.004 - 1e-12
    assert p.min_thickness_B_mfg.min() >= 0.004 - 1e-12
    assert p.total_attempts.nunique() == 1 and int(p.total_attempts.iloc[0]) == 145
    _close(p.acceptance_rate.iloc[0], 40 / 145, 1e-12, "manufacturing draw acceptance rate")
    _close(p.perturbation_rms_pct.mean(), 0.565, 0.01, "manufacturing perturbation RMS")
    b = pert.groupby("design").worst_case_LD
    _close(np.percentile(b.get_group("B_nominal"), 5), 9.71, 0.15, "nominal-design built p05 L/D")
    _close(np.percentile(b.get_group("B_mfg"), 5), 8.70, 0.15, "mfg-design built p05 L/D")
    assert np.percentile(b.get_group("B_mfg"), 5) < np.percentile(b.get_group("B_nominal"), 5), \
        "the corrected experiment is a null/negative result, not a 2x robustness gain"


def test_every_data_input_is_tracked():
    """A .gitignore rule meant for XFoil build artifacts (*.dat) silently
    swallowed data/uiuc_propdb/sda1075.dat, so validate_bemt.py worked here
    and would have crashed on a fresh clone. Nothing under data/ that a
    script reads may be untracked."""
    import subprocess
    r = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:                      # not a git checkout, nothing to check
        return
    tracked = set(r.stdout.split())
    untracked = []
    for dirpath, _, names in os.walk(DATA):
        for n in names:
            rel = os.path.relpath(os.path.join(dirpath, n), ROOT)
            # Volume 5 states no licence, so its files and the table made from its drag points are not shipped
            held = rel.startswith("data/uiuc_lsat_vol5/") or rel in ("data/uiuc_vol5_coords.csv", "data/session_drag_vol5_points.csv")
            if not n.startswith(".") and not held and rel not in tracked:
                untracked.append(rel)
    assert not untracked, "untracked files under data/: " + ", ".join(sorted(untracked))


def test_bemt_validation():
    """Section 3.5: the rotor solver against measured propellers with a known
    section. Pinned so the honest parts cannot drift: the clean window, the
    two families disagreeing in sign, the low-Re failure, and where the solver
    had to choose between inflow balances."""
    p = _csv("bemt_validation.csv")
    s = _csv("bemt_validation_summary.csv").set_index("label")
    assert (p.section == "neuralfoil").all()
    # a stall dip in the section polar gives some elements more than one
    # balance; the paper reports how many and where, so pin it
    mr = p[p.n_multiroot > 0]
    assert int(mr.n_multiroot.sum()) == 45 and len(mr) == 27
    assert (mr.D_in == 9).all() and (mr.pitch_in >= 6.75).all()
    assert (p.in_window == (p.Re_75 >= 40e3)).all(), "window definition drifted"
    assert len(p) == 261 and p.label.nunique() == 15

    nine = s.loc["all 9 in"]
    assert int(nine.n) == 130 and int(nine.n_window) == 87
    _close(nine.err_CT_mean_window, 0.01, 0.02, "9 in thrust bias, window")
    _close(nine.err_CT_abs_window, 0.09, 0.015, "9 in thrust mean abs error, window")
    _close(nine.err_CP_mean_window, 0.04, 0.02, "9 in power bias, window")
    _close(nine.err_CP_abs_window, 0.13, 0.015, "9 in power mean abs error, window")
    assert nine.Re75_max < 118e3, "no propeller reaches the rotor study's Reynolds range"

    # the two families miss in opposite directions, so the pooled bias is not the story
    for lab in ["DA4022 9x6.75 2b", "DA4022 9x6.75 3b", "DA4022 9x6.75 4b"]:
        assert s.loc[lab].err_CP_mean_window > 0.08, f"{lab} should over-predict power"
    assert s.loc["DA4002 9x8.95 2b"].err_CT_mean_window < -0.15, "steepest pitch should under-predict"
    # geometry is not what drives it: drawing and built article agree to a few percent
    assert abs(s.loc["DA4002 9x6.75 2b"].err_CT_mean_window
               - s.loc["DA4002 9x6.75 2b (drawn)"].err_CT_mean_window) < 0.05
    # below the window the section polar takes over and the solver fails badly
    five = s.loc["all 5 in"]
    assert int(five.n_window) <= 1 and five.err_CT_mean_all < -0.20

    # the blade-count series: same section, same pitch, the solver over-rewards
    # solidity by a few percent per added blade
    b = _csv("bemt_validation_blades.csv").set_index("blades")
    _close(b.loc[3].CT_meas_ratio, 1.353, 0.01, "measured 3/2 thrust ratio")
    _close(b.loc[3].CT_pred_ratio, 1.406, 0.01, "predicted 3/2 thrust ratio")
    _close(b.loc[4].CT_pred_ratio, 1.246, 0.01, "predicted 4/3 thrust ratio")
    for nb in [3, 4]:
        assert b.loc[nb].CT_pred_ratio > b.loc[nb].CT_meas_ratio
        assert b.loc[nb].CT_pred_ratio / b.loc[nb].CT_meas_ratio < 1.05, "a few percent per blade"


def test_bemt_validation_xfoil_split():
    """Section 3.5: swapping NeuralFoil for XFoil in the section table barely
    moves the propeller error, so the residual is not the network's emulation
    of XFoil. Pinned because it is the one candidate the paper rules out."""
    n = _csv("bemt_validation_summary.csv").set_index("label").loc["all 9 in"]
    x = _csv("bemt_validation_summary_xfoil.csv").set_index("label").loc["all 9 in"]
    assert int(n.n_window) == int(x.n_window) == 87, "the two runs must cover the same points"
    for col, quoted in [("err_CT_mean_window", 0.004), ("err_CT_abs_window", 0.090),
                        ("err_CP_mean_window", 0.047), ("err_CP_abs_window", 0.137)]:
        _close(x[col], quoted, 0.01, f"xfoil {col}")
        assert abs(x[col] - n[col]) < 0.015, f"{col}: the two section models should nearly agree"

    # point by point, not just in the mean
    pn = _csv("bemt_validation.csv"); px = _csv("bemt_validation_xfoil.csv")
    m = pn.merge(px, on=["label", "rpm"], suffixes=("_nf", "_xf"))
    w = m[m.in_window_nf & (m.D_in_nf == 9) & ~m.drawn_nf]
    assert len(w) == 87
    _close((w.err_CT_nf - w.err_CT_xf).abs().median(), 0.012, 0.002, "median |NF-XF| thrust")

    # the XFoil table is bumpier near stall, so the solver chooses between
    # inflow balances more often with it; the paper reports how often
    assert int(px.n_multiroot.sum()) == 232 and int((px.n_multiroot > 0).sum()) == 108
    assert int(px[px.in_window].n_multiroot.sum()) == 62


def test_profile_power_check():
    """Section 3.5: Govindarajan's two routes to profile power from a static
    thrust stand, and his reading of the validation error. Pinned so the
    limit stays stated as a limit."""
    e = _csv("bemt_error_split.csv").set_index("quantity")
    # the mean absolute error is propeller offsets, not the balance scattering
    _close(e.loc["thrust"].share_of_variance_between, 0.81, 0.02, "thrust variance between propellers")
    _close(e.loc["power"].share_of_variance_between, 0.97, 0.02, "power variance between propellers")
    _close(e.loc["thrust"].measured_scatter_mae, 0.006, 0.001, "measured thrust off its own curve")
    _close(e.loc["power"].measured_scatter_mae, 0.008, 0.001, "measured power off its own curve")
    _close(e.loc["thrust"].mae_within_propeller, 0.036, 0.002, "thrust scatter inside a propeller")
    _close(e.loc["power"].mae_within_propeller, 0.016, 0.002, "power scatter inside a propeller")
    for q in ["thrust", "power"]:
        assert e.loc[q].measured_scatter_mae < 0.1 * e.loc[q].mae, "the balance is not the scatter"

    s = _csv("profile_power_summary.csv").set_index("label")
    low = s.loc["DA4002 9x2.85 2b"]
    assert low.CT_rotor == s.CT_rotor.min(), "the lowest-thrust propeller changed"
    _close(low.CT_over_sigma, 0.14, 0.005, "lowest C_T/sigma")
    _close(low.FM_measured, 0.57, 0.01, "measured figure of merit, lowest thrust")
    _close(low.cd0_all_profile, 0.103, 0.002, "Cd0 read as all profile")
    _close(low.cd0_upper_bound, 0.044, 0.001, "model-free Cd0 upper bound")
    _close(low.cd0_kappa_typical, 0.035, 0.001, "Cd0 with kappa 1.15")
    _close(low.cd_eff_solver, 0.031, 0.001, "solver's power-weighted blade drag")
    for c in ["cd0_zero_lift_nf", "cd0_zero_lift_xf"]:
        _close(low[c], 0.021, 0.0006, c)
    # the check passes, and it is a factor of two wide
    assert low.cd0_zero_lift_nf < low.cd_eff_solver < low.cd0_upper_bound
    assert low.cd0_upper_bound / low.cd0_zero_lift_nf > 2.0
    # the solver respects the model-free bound on every propeller
    assert (s.cd_eff_solver < s.cd0_upper_bound).all()
    # zero-lift drag stops working as the pitch steepens
    fam = s[s.index.str.startswith("DA4002")].sort_values("pitch_in")
    assert fam.kappa_implied_nf.is_monotonic_increasing
    _close(fam.kappa_implied_nf.iloc[0], 1.39, 0.01, "implied kappa, lowest pitch")
    _close(fam.kappa_implied_nf.iloc[-1], 2.50, 0.02, "implied kappa, steepest pitch")
    # sigma over the blade alone understates the profile integral by about a quarter
    p = _csv("profile_power_points.csv")
    under = 1 - p.sigma_over_8 / p.profile_integral
    assert under.between(0.22, 0.27).all()


def test_laminar_run_length():
    """Section 3.3 is a null result and the point of pinning it is to keep it
    one. The correlation is NEGATIVE: longer laminar run, smaller drag error,
    which is the opposite of the hypothesis that prompted the test."""
    r = _csv("laminar_run_length.csv")
    xf = r[r.error == "XF_vs_tunnel"].set_index("band")
    _close(xf.loc["all"].rho_partial, -0.170, 0.02, "pooled partial rho")
    # a section measured in both tunnels is one bootstrap cluster, not two
    assert int(xf.loc["all"].airfoils) == 94, "airfoil clusters must be the 94 distinct sections"
    assert xf.loc["all"].partial_hi < 0, "pooled interval must exclude zero, below it"
    for band, quoted in [("40-80k", -0.28), ("80-130k", -0.26), ("130-180k", -0.21),
                         ("180-250k", -0.18), ("250-550k", -0.02)]:
        _close(xf.loc[band].rho_partial, quoted, 0.02, f"{band} partial rho")
    # the effect is strongest at low Re, which is where the bubble argument
    # predicted the opposite sign
    assert xf.loc["40-80k"].rho_partial < xf.loc["250-550k"].rho_partial
    assert xf.loc["250-550k"].partial_hi > 0, "top band should include zero"
    # no bootstrap draw may be silently discarded, or the interval is biased
    assert (r.boot_dropped == 0).all()

    # quartiles, without a correlation: shortest run is worst, and the absolute
    # error in counts falls too, so it is not a small-denominator effect
    b = _csv("laminar_run_bands.csv").set_index(["band", "quartile"])
    lo = b.loc["40-80k"]
    _close(lo.loc["Q1 shortest"].err_XF, 0.320, 0.01, "40-80k shortest-run error")
    _close(lo.loc["Q4 longest"].err_XF, 0.139, 0.01, "40-80k longest-run error")
    assert lo.loc["Q1 shortest"].abs_CD_err > 3 * lo.loc["Q4 longest"].abs_CD_err

    # the artefact guard: picking the upper surface regardless of the sign of
    # lift manufactures the positive result the hypothesis wanted, and it does
    # so only in the one window that contains points below zero lift
    a = _csv("laminar_run_alpha.csv")
    neg = a[(a.alpha_lo == -3) & (a.band == "40-130k")].iloc[0]
    assert neg.rho_upper > 0.15 and neg.rho_suction < -0.15, "the sign flip must survive"
    assert neg.n_negative_lift > 300
    same = a[a.n_negative_lift == 0]
    assert len(same) >= 6
    assert (same.rho_upper - same.rho_suction).abs().max() < 1e-9, \
        "with no negative-lift points the two definitions must be identical"

    # transition location has to exist at every converged point for any of this
    full = _csv("xfoil_decomposition.csv")
    assert full.XF_xtr_top.notna().sum() == int(full.xf_converged.sum())
    assert full.XF_xtr_bot.notna().sum() == int(full.xf_converged.sum())
    assert full.XF_xtr_top.dropna().between(0, 1).all()


def test_same_model_repeatability():
    """The tightest error bar the archives give: one model, one tunnel, twice."""
    r = _csv("repeatability_same_model.csv")
    p = r[r.model == "pooled"].iloc[0]
    assert int(p.n) == 95
    _close(p.mean_abs_errCD, 0.037, 0.003, "same-model drag repeatability")
    _close(p.mean_abs_dCL, 0.0087, 0.002, "same-model lift repeatability")
    # 3.7% is small in absolute terms and large only because CD is small. Barlow put
    # within-facility repeatability on a rigid model at a fraction of 1 percent, so
    # this figure is a remount at low Re and not the precision of the balance.
    _close(p.mean_abs_dCD_counts, 8.3, 0.5, "same-model drag repeatability, counts")
    _close(p.CD_mean, 0.0176, 0.001, "mean CD the repeatability is a fraction of")
    assert abs(p.bias_errCD) < 0.01, "the repeat disagreement is scatter, not an offset"
    pairs = r[r.model != "pooled"]
    # the tunnel repeats itself better as the air speeds up, same as the models do
    assert pairs[pairs.Re_run1 < 120e3].mean_abs_errCD.mean() > \
           pairs[pairs.Re_run1 > 280e3].mean_abs_errCD.mean()
    # and it is far tighter than the model error it is being compared against
    s = _csv("xfoil_decomposition_summary.csv").set_index("tunnel")
    assert p.mean_abs_errCD < 0.4 * s.loc["pooled"].mean_abs_errCD_NF_WT_all


def test_error_distribution():
    """Section 3.4 quotes the shape of the error, not only its mean."""
    d = _csv("xfoil_decomposition.csv")
    e = d.err_CD_NF_WT.abs() * 100
    for q, want in [(0.25, 3.6), (0.50, 7.8), (0.75, 14.8), (0.90, 26.6)]:
        _close(np.quantile(e, q), want, 0.3, f"drag error p{int(q * 100)}")
    _close(e.mean(), 11.7, 0.3, "drag error mean")
    _close((e < 10).mean(), 0.604, 0.02, "share within 10%")
    _close((e < 20).mean(), 0.838, 0.02, "share within 20%")
    _close((e > 30).mean(), 0.077, 0.02, "share above 30%")
    s = d.err_CD_NF_WT * 100
    _close(s.mean(), 0.85, 0.3, "signed drag bias")
    _close(np.quantile(s, 0.05), -21.6, 1.0, "signed drag error p05")
    _close(np.quantile(s, 0.95), 30.8, 1.0, "signed drag error p95")
    l = d.dCL_NF_WT.abs()
    for q, want in [(0.25, 0.035), (0.50, 0.069), (0.75, 0.110), (0.90, 0.154)]:
        _close(np.quantile(l, q), want, 0.004, f"lift error p{int(q * 100)}")


def test_confidence_tracks_drag_not_lift():
    v = _csv("uiuc_neuralfoil_validation.csv")
    s = v[(v.config == "clean") & (v.NF_mode == "free") & (v.model == "large") & v.fit_ok & (v.WT_CL.abs() > 0.1)]
    assert len(s) == 3995
    _close(np.corrcoef(s.NF_conf, s.err_CD.abs())[0, 1], -0.43, 0.03, "r(conf, |dCD/CD|)")
    _close(np.corrcoef(s.NF_conf, s.dCL.abs())[0, 1], 0.00, 0.03, "r(conf, |dCL|)")
    for _, d in s.groupby("Re_bin", observed=True):
        assert np.corrcoef(d.NF_conf, d.err_CD.abs())[0, 1] < -0.25, "drag correlation sign by Re band"
    cb = _csv("uiuc_validation_confidence_bins.csv")
    _close(cb.mean_abs_err_CD.iloc[0], 0.32, 0.01, "drag error, confidence < 0.5")
    _close(cb.mean_abs_err_CD.iloc[-1], 0.09, 0.01, "drag error, confidence > 0.95")
    assert (np.diff(cb.mean_abs_err_CD) < 0).all(), "drag error should fall monotonically with confidence"
    ba = _csv("uiuc_validation_by_airfoil.csv"); bo = ba[ba.fit_ok]
    from scipy import stats
    assert stats.spearmanr(bo.mean_conf, bo.mean_abs_err_CD).correlation < -0.5, "airfoil-level drag correlation"


def test_e387_per_Re():
    v = _csv("uiuc_neuralfoil_validation.csv")
    e = v[(v.asb_name == "e387") & (v.volume == "vol4") & (v.config == "clean") & (v.NF_mode == "free") & (v.model == "large")]
    assert len(e) == 112 and e.Re.nunique() == 6
    a = e[e.WT_CL.abs() > 0.1]
    r100 = a[a.Re < 150e3]; r200 = a[(a.Re > 150e3) & (a.Re < 250e3)]
    _close(r100.err_CL.abs().mean(), 0.11, 0.01, "E387 100k relative CL error")
    _close(e[e.Re < 150e3].err_CD.abs().mean(), 0.22, 0.01, "E387 100k CD error")
    _close(r200.err_CL.abs().mean(), 0.054, 0.005, "E387 200k relative CL error")
    _close(e[(e.Re > 150e3) & (e.Re < 250e3)].err_CD.abs().mean(), 0.12, 0.01, "E387 200k CD error")
    _close(e.err_CD.mean(), -0.03, 0.01, "E387 CD bias")


def test_stall():
    st = _csv("uiuc_stall_validation.csv")
    b = st[st.fit_ok & (st.config == "clean") & st.stall_captured]
    assert len(b) == 298 and b.asb_name.nunique() == 55
    _close(b.dCLmax.mean(), 0.06, 0.01, "mean dCLmax")
    _close(b.dalpha_CLmax.abs().median(), 1.35, 0.2, "median |dalpha|")
    _close(b.dalpha_CLmax.mean(), -0.9, 0.2, "mean stall-angle offset")
    _close(b.err_CL_prestall.mean(), 0.08, 0.01, "pre-stall CL error")
    _close(b.err_CL_poststall.mean(), 0.15, 0.01, "post-stall CL error")
    _close(b.conf_prestall.mean(), 0.89, 0.02, "pre-stall confidence")
    _close(b.conf_poststall.mean(), 0.52, 0.03, "post-stall confidence")
    # CM only where the file carries a measured CM (Vol 1-2 lift files hold one constant per run)
    assert int((~b.cm_valid).sum()) == 152 and int(b.err_CM_prestall.notna().sum()) == 145
    assert b[~b.cm_valid].err_CM_prestall.isna().all()
    _close(b.err_CM_prestall.mean(), 0.013, 0.001, "pre-stall CM error, measured-CM runs")
    _close(b.hysteresis_dCL.median(), 0.047, 0.01, "median hysteresis")
    assert b.hysteresis_dCL.quantile(0.9) > 0.4


def test_uncertainty_sweep():
    s = _csv("uncertainty_aware_sweep.csv").set_index("w_conf")
    if 0.5 not in s.index:
        print("  (skip: uncertainty_aware_sweep.csv is the old 3x3-grid sweep)"); return
    _close(s.loc[0.0, "worst_LD"], 38.5, 0.3, "w_conf=0 worst L/D")
    _close(s.loc[0.0, "mean_conf"], 0.16, 0.02, "w_conf=0 confidence")
    _close(s.loc[0.5, "worst_LD"], 37.7, 0.3, "w_conf=0.5 worst L/D")
    _close(s.loc[0.5, "mean_conf"], 0.96, 0.01, "w_conf=0.5 confidence")
    _close(s.loc[8.0, "worst_LD"], 35.2, 0.3, "w_conf=8 worst L/D")
    fam = _csv("tradeoff_family.csv").set_index("lam")
    _close(fam.loc[0.0, "worst_case_LD"], 38.2, 0.1, "airfoil B worst-case L/D")


def test_soartech8_second_tunnel():
    fit = _csv("soartech8_kulfan_fit.csv")
    assert fit.fit_ok.all() and len(fit) == 68 and fit.primary_rms_pct.max() < 0.07
    bd = fit.build_rms_pct.dropna()
    assert len(bd) == 56
    _close(bd.median(), 0.22, 0.02, "median build deviation % chord")
    _close(bd.max(), 0.68, 0.02, "max build deviation % chord")
    assert fit.loc[bd.idxmax(), "model"] == "E387B"
    v = _csv("soartech8_neuralfoil_validation.csv")
    c = v[(v.config == "clean") & (v.NF_mode == "free") & (v.nf == "large") & v.primary & v.fit_ok]
    assert len(c) == 4702 and c.model.nunique() == 68 and c.family.nunique() == 54
    _close(c.dCL.abs().mean(), 0.086, 0.002, "Princeton mean |dCL|")
    _close(c.dCL.mean(), 0.046, 0.005, "Princeton CL bias")
    _close(c.err_CD.abs().mean(), 0.111, 0.004, "Princeton mean |dCD/CD|")
    _close(c.err_CD.abs().median(), 0.075, 0.004, "Princeton median |dCD/CD|")
    _close(c.err_CD.mean(), 0.013, 0.005, "Princeton CD bias")
    r = _csv("soartech8_validation_by_Re.csv"); L = r[r.nf == "large"].set_index("Re_bin")
    _close(L.loc["60k", "mean_abs_err_CD"], 0.17, 0.01, "Princeton 60k drag error")
    _close(L.loc["60k", "mean_err_CD"], 0.12, 0.01, "Princeton 60k drag bias")
    _close(L.loc["300k", "mean_err_CD"], -0.04, 0.01, "Princeton 300k drag bias")
    d = c[c.WT_CL > 0.2]
    e = (d.NF_CL / d.NF_CD - d.WT_CL / d.WT_CD) / (d.WT_CL / d.WT_CD)
    _close(e.abs().median(), 0.15, 0.01, "Princeton median |dLD/LD|")
    _close(e.abs().mean(), 0.21, 0.01, "Princeton mean |dLD/LD|")
    _close(e.mean(), 0.15, 0.01, "Princeton L/D bias")
    nc = _csv("soartech8_ncrit_sensitivity.csv").set_index("n_crit")
    assert nc.mean_abs_err_CD.idxmin() == 9.0, "n_crit = 9 should be the best setting"
    _close(nc.loc[7.0, "mean_err_CD"], -0.05, 0.01, "n_crit 7 bias")
    assert nc.loc[11.0, "mean_abs_err_CD"] > 0.19


def test_soartech8_geometry_effect():
    ge = _csv("soartech8_geometry_effect.csv")
    assert len(ge) == 56 and int((ge.abs_errCD_measured < ge.abs_errCD_design).sum()) == 46
    v = _csv("soartech8_neuralfoil_validation.csv")
    b = v[(v.config == "clean") & (v.NF_mode == "free") & (v.nf == "large") & v.fit_ok & v.model.isin(ge.model)]
    piv = b.pivot_table(index=["model", "Re", "alpha"], columns="geom", values=["err_CD", "dCL", "NF_CD", "NF_CL"])
    assert len(piv) == 4010
    _close(piv["err_CD"]["design"].abs().mean(), 0.128, 0.004, "drag error, design coords")
    _close(piv["err_CD"]["measured"].abs().mean(), 0.111, 0.004, "drag error, measured coords")
    _close(piv["dCL"]["design"].abs().mean(), 0.091, 0.003, "lift error, design coords")
    _close(piv["dCL"]["measured"].abs().mean(), 0.081, 0.003, "lift error, measured coords")
    shift = ((piv["NF_CD"]["measured"] - piv["NF_CD"]["design"]) / piv["NF_CD"]["design"]).abs().mean()
    _close(shift, 0.051, 0.005, "NF drag shift from geometry alone")
    e = ge[ge.model == "E387B"].iloc[0]
    _close(e.abs_errCD_design, 0.13, 0.01, "E387B design"); _close(e.abs_errCD_measured, 0.08, 0.01, "E387B measured")


def test_cross_tunnel():
    ct = _csv("cross_tunnel_comparison.csv")
    assert len(ct) == 1241 and ct.asb_name.nunique() == 15
    assert ct.pair_id.nunique() == 87
    assert not ct.duplicated(["princeton_label", "Re_princeton", "alpha"]).any(), \
        "a Princeton point was repeated by matching it to multiple UIUC polars"
    # Reconstruct the eligible UIUC candidates and verify that every Princeton
    # polar was assigned to exactly one nearest-Re polar (with >=3 overlapping
    # alpha points), including the documented deterministic tie-breaks.
    uiuc = _csv("uiuc_neuralfoil_validation.csv")
    uiuc = uiuc[(uiuc.config == "clean") & (uiuc.NF_mode == "free") &
                (uiuc.model == "large") & uiuc.fit_ok]
    princeton = _csv("soartech8_neuralfoil_validation.csv")
    princeton = princeton[(princeton.config == "clean") & (princeton.NF_mode == "free") &
                          (princeton.nf == "large") & princeton.primary & princeton.fit_ok]
    for (name, label, re_p), chosen in ct.groupby(["asb_name", "princeton_label", "Re_princeton"]):
        gp = princeton[(princeton.airfoil_label == label) & (princeton.Re == re_p)]
        gp_alpha = np.sort(gp.alpha.unique())
        cand = uiuc[(uiuc.asb_name == name) & (uiuc.Re > 0.85 * re_p) & (uiuc.Re < 1.15 * re_p)]
        eligible = []
        for (vol, file, re_u), gu in cand.groupby(["volume", "file", "Re"]):
            a = np.sort(gu.alpha.unique())
            lo, hi = max(a.min(), gp_alpha.min()), min(a.max(), gp_alpha.max())
            n_overlap = int(((gp_alpha >= lo) & (gp_alpha <= hi)).sum())
            if n_overlap >= 3:
                eligible.append((abs(re_u - re_p) / re_p, -n_overlap,
                                 str(vol), str(file), int(re_u)))
        expected = min(eligible)
        assert np.isclose(float(chosen.Re_relative_gap.iloc[0]), expected[0])
        actual_tiebreak = (-len(chosen), str(chosen.uiuc_volume.iloc[0]),
                           str(chosen.uiuc_file.iloc[0]), int(chosen.Re_uiuc.iloc[0]))
        assert actual_tiebreak == expected[1:]
    _close(ct.errCD_tunnels.abs().mean(), 0.109, 0.005, "cross-archive |dCD/CD|")
    _close(ct.errCD_tunnels.mean(), 0.048, 0.005, "cross-archive CD bias (UIUC higher)")
    _close(ct.dCL_tunnels.abs().mean(), 0.044, 0.003, "cross-archive |dCL|")
    _close(ct.errCD_NF_vs_uiuc.abs().mean(), 0.105, 0.005, "NF vs UIUC on matched points")
    _close(ct.errCD_NF_vs_princeton.abs().mean(), 0.097, 0.005, "NF vs Princeton on matched points")
    _close(ct.dCL_NF_vs_uiuc.abs().mean(), 0.069, 0.003, "NF vs UIUC |dCL|")
    _close(ct.dCL_NF_vs_princeton.abs().mean(), 0.080, 0.003, "NF vs Princeton |dCL|")
    _close((ct.errCD_NF_vs_princeton.abs() < ct.errCD_tunnels.abs()).mean(), 0.518, 0.02, "fraction NF closer than other archive")
    hi = ct[ct.Re_princeton >= 175e3]
    assert hi.errCD_tunnels.abs().mean() < 0.09 and hi.errCD_NF_vs_princeton.abs().mean() < 0.08
    # the Re = 150,000 row of the paper table, which the All row had always included
    mid = ct[(ct.Re_princeton >= 126e3) & (ct.Re_princeton <= 156e3)]
    assert len(mid) == 161 and mid.asb_name.nunique() == 8
    _close(mid.errCD_tunnels.abs().mean(), 0.111, 0.005, "150k tunnel-vs-tunnel")
    _close(mid.errCD_NF_vs_uiuc.abs().mean(), 0.087, 0.005, "150k NF vs UIUC")
    _close(mid.errCD_NF_vs_princeton.abs().mean(), 0.099, 0.005, "150k NF vs Princeton")
    _close(mid.dCL_tunnels.abs().mean(), 0.037, 0.003, "150k tunnel-vs-tunnel lift")
    ci = _csv("cross_tunnel_clustered.csv").set_index("statistic")
    assert (ci.n_airfoils == 15).all() and (ci.n_points == 1241).all()
    _close(ci.loc["tunnels_abs_errCD"].ci_lo, 0.091, 0.004, "cross-archive clustered CI low")
    _close(ci.loc["tunnels_abs_errCD"].ci_hi, 0.129, 0.004, "cross-archive clustered CI high")


def test_soartech8_trips_stall_confidence():
    v = _csv("soartech8_neuralfoil_validation.csv")
    t = v[(v.config == "tripped") & (v.nf == "large") & v.primary & v.fit_ok]
    assert len(t[t.NF_mode == "free"]) == 1744 and t.airfoil_label.nunique() == 34 and t.model.nunique() == 18
    _close(t[t.NF_mode == "free"].err_CD.abs().mean(), 0.135, 0.005, "tripped free drag error")
    _close(t[t.NF_mode == "forced"].err_CD.abs().mean(), 0.118, 0.005, "tripped forced drag error")
    _close(t[t.NF_mode == "free"].dCL.abs().mean(), 0.084, 0.003, "tripped free |dCL|")
    _close(t[t.NF_mode == "forced"].dCL.abs().mean(), 0.071, 0.003, "tripped forced |dCL|")
    ts = _csv("soartech8_validation_tripped_subsets.csv").set_index(["subset", "NF_mode"])
    assert int(ts.xs("free", level="NF_mode").n.sum()) == 1744, "trip-position subsets must partition the tripped points"
    f = "upper strip at 10-31% chord"
    _close(ts.loc[(f, "free"), "mean_abs_err_CD"], 0.16, 0.005, "Princeton forward strips, free drag error")
    _close(ts.loc[(f, "forced"), "mean_abs_err_CD"], 0.13, 0.005, "Princeton forward strips, forced drag error")
    st = _csv("soartech8_stall_validation.csv")
    b = st[st.stall_captured & (st.Re >= 55e3)]
    assert len(b) == 115 and b.family.nunique() == 36
    _close(b.dCLmax.mean(), 0.11, 0.01, "Princeton mean dCLmax")
    _close(b.dalpha_CLmax.abs().median(), 1.3, 0.05, "Princeton median |dalpha|")
    s = v[(v.config == "clean") & (v.NF_mode == "free") & (v.nf == "large") & v.primary & v.fit_ok & (v.WT_CL.abs() > 0.1)]
    assert len(s) == 4216
    _close(np.corrcoef(s.NF_conf, s.err_CD.abs())[0, 1], -0.26, 0.03, "Princeton r(conf, |dCD/CD|)")
    _close(np.corrcoef(s.NF_conf, s.dCL.abs())[0, 1], -0.03, 0.03, "Princeton r(conf, |dCL|)")
    cb = _csv("soartech8_validation_confidence_bins.csv")
    _close(cb.mean_abs_err_CD.iloc[0], 0.30, 0.01, "Princeton drag error, confidence < 0.5")
    _close(cb.mean_abs_err_CD.iloc[-1], 0.10, 0.01, "Princeton drag error, confidence > 0.95")
    assert int(cb.n.iloc[-1]) == 3742
    from scipy import stats
    ba = _csv("soartech8_validation_by_airfoil.csv")
    rho = stats.spearmanr(ba.mean_conf, ba.mean_abs_err_CD)
    assert abs(rho.correlation) < 0.2 and rho.pvalue > 0.05, "airfoil-level correlation does not replicate on Princeton"


def test_xfoil_decomposition():
    d = _csv("xfoil_decomposition.csv")
    assert len(d) == 9130 and d.polar.nunique() == 667
    _close(d.xf_converged.mean(), 0.965, 0.01, "XFoil convergence fraction")
    s = _csv("xfoil_decomposition_summary.csv").set_index("tunnel")
    p = s.loc["pooled"]
    assert int(p.n_xfoil_converged) == 8814
    _close(p.mean_abs_errCD_NF_WT, 0.112, 0.004, "NF vs tunnel drag error (converged subset)")
    # NeuralFoil needs no XFoil run, so its error is also defined on all 9,130
    # points. That figure, not the converged one, is what the paper's headline
    # and the clustered statistics report.
    _close(p.mean_abs_errCD_NF_WT_all, 0.117, 0.004, "NF vs tunnel drag error (all 9,130)")
    _close(p.median_abs_errCD_NF_WT_all, 0.078, 0.004, "NF vs tunnel median drag error (all 9,130)")
    assert p.mean_abs_errCD_NF_WT_all > p.mean_abs_errCD_NF_WT, \
        "the points XFoil dropped are harder, so the all-points error must exceed the converged one"
    # the all-points figure must be the same number the clustered statistics
    # report on the same 9,130 points, or the paper carries two headlines
    cl = _csv("clustered_statistics.csv").set_index(["tunnel", "statistic"])
    for t in ["UIUC", "Princeton", "pooled"]:
        row = s.loc[t] if t != "pooled" else p
        _close(row.mean_abs_errCD_NF_WT_all, cl.loc[(t, "mean_abs_errCD"), "estimate"], 0.001,
               f"{t}: decomposition all-points mean vs clustered statistics")
        assert int(row.n) == int(cl.loc[(t, "mean_abs_errCD"), "n_points"])
    _close(p.mean_abs_errCD_XF_WT, 0.121, 0.004, "XFoil vs tunnel drag error")
    _close(p.mean_abs_errCD_NF_XF, 0.028, 0.003, "NF vs XFoil drag error (network only)")
    _close(p.median_abs_errCD_NF_XF, 0.017, 0.003, "median NF vs XFoil drag error")
    _close(p.corr_signed_NF_WT_vs_XF_WT, 0.946, 0.02, "correlation of signed NF and XFoil errors")
    _close(p.r2_signed_NF_WT_from_XF_WT, 0.895, 0.01, "centered R2 of signed NF error on XFoil error")
    _close(p.frac_NF_closer_than_XF, 0.549, 0.02, "fraction of points where NF is closer to tunnel than XFoil")
    _close(p.mean_abs_dCL_NF_WT, 0.079, 0.003, "NF lift error"); _close(p.mean_abs_dCL_XF_WT, 0.082, 0.003, "XFoil lift error")
    _close(p.mean_abs_dCL_NF_XF, 0.011, 0.002, "NF vs XFoil lift error")
    _close(p.corr_conf_abs_XF_WT, -0.384, 0.03, "r(conf, |XFoil error|)")
    _close(p.corr_conf_abs_NF_XF, -0.328, 0.03, "r(conf, |NF - XFoil|)")
    _close(p.corr_conf_abs_NF_WT, -0.322, 0.03, "r(conf, |NF error|)")
    for t, nfwt, xfwt in [("UIUC", 0.115, 0.129), ("Princeton", 0.109, 0.114)]:
        _close(s.loc[t].mean_abs_errCD_NF_WT, nfwt, 0.004, f"{t} NF error"); _close(s.loc[t].mean_abs_errCD_XF_WT, xfwt, 0.004, f"{t} XFoil error")
    r = _csv("xfoil_decomposition_by_Re.csv").set_index(["tunnel", "Re_bin"])
    _close(r.loc[("UIUC", "100k")].mean_abs_errCD_XF_WT, 0.149, 0.005, "UIUC 100k XFoil error")
    _close(r.loc[("UIUC", "100k")].mean_abs_errCD_NF_WT, 0.125, 0.005, "UIUC 100k NF error")
    _close(r.loc[("UIUC", "40-60k")].mean_abs_errCD_NF_XF, 0.033, 0.005, "UIUC 60k network error")
    assert (r.mean_abs_errCD_NF_XF < 0.045).all() and (r.mean_abs_errCD_NF_WT <= r.mean_abs_errCD_XF_WT + 0.005).all()
    cb = _csv("xfoil_decomposition_confidence.csv")
    _close(cb.mean_abs_errCD_XF_WT.iloc[0], 0.405, 0.01, "XFoil error, confidence < 0.5")
    _close(cb.mean_abs_errCD_NF_XF.iloc[0], 0.101, 0.01, "network error, confidence < 0.5")
    _close(cb.mean_abs_errCD_XF_WT.iloc[-1], 0.097, 0.005, "XFoil error, confidence > 0.95")
    _close(cb.mean_abs_errCD_NF_XF.iloc[-1], 0.020, 0.003, "network error, confidence > 0.95")
    assert int(cb.n.iloc[-1]) == 6742


def test_clustered_statistics():
    cs = _csv("clustered_statistics.csv").set_index(["tunnel", "statistic"])
    u = cs.loc["UIUC"]; p = cs.loc["Princeton"]; a = cs.loc["pooled"]
    assert int(u.n_clusters.iloc[0]) == 55 and int(p.n_clusters.iloc[0]) == 54 and int(a.n_clusters.iloc[0]) == 94
    _close(u.loc["mean_abs_errCD"].cluster_ci_lo, 0.113, 0.004, "UIUC drag error CI low")
    _close(u.loc["mean_abs_errCD"].cluster_ci_hi, 0.134, 0.004, "UIUC drag error CI high")
    _close(p.loc["mean_abs_errCD"].cluster_ci_lo, 0.103, 0.004, "Princeton drag error CI low")
    _close(p.loc["mean_abs_errCD"].cluster_ci_hi, 0.120, 0.004, "Princeton drag error CI high")
    _close(a.loc["mean_abs_errCD"].cluster_ci_lo, 0.110, 0.004, "pooled drag error CI low")
    _close(a.loc["mean_abs_errCD"].cluster_ci_hi, 0.124, 0.004, "pooled drag error CI high")
    for t in (u, p):
        assert t.loc["mean_abs_errCD"].ci_width_ratio > 2.0 and t.loc["mean_abs_dCL"].ci_width_ratio > 3.0
        assert t.loc["bias_LD"].cluster_ci_lo > 0.10, "L/D over-prediction survives clustering"
        assert t.loc["r_conf_absDCL"].cluster_ci_lo < 0 < t.loc["r_conf_absDCL"].cluster_ci_hi, "lift correlation includes zero"
    assert u.loc["bias_CD"].cluster_ci_lo < 0 < u.loc["bias_CD"].cluster_ci_hi
    assert 0 < p.loc["bias_CD"].cluster_ci_lo < 0.002, \
        "Princeton drag bias is weakly positive after physical-airfoil clustering"
    assert u.loc["r_conf_absErrCD"].cluster_ci_hi < -0.30 and p.loc["r_conf_absErrCD"].cluster_ci_hi < -0.15
    assert u.loc["rho_airfoil_conf_errCD"].cluster_ci_hi < -0.4
    assert p.loc["rho_airfoil_conf_errCD"].cluster_ci_lo < 0 < p.loc["rho_airfoil_conf_errCD"].cluster_ci_hi
    d = _csv("confidence_correlation_decomposition.csv").set_index("tunnel")
    _close(d.loc["UIUC"].r_between_airfoil, -0.687, 0.03, "UIUC between-airfoil r")
    _close(d.loc["UIUC"].r_within_polar, -0.450, 0.03, "UIUC within-polar r")
    assert abs(d.loc["Princeton"].r_between_airfoil) < 0.15
    _close(d.loc["Princeton"].r_within_polar, -0.305, 0.03, "Princeton within-polar r")
    _close(d.loc["UIUC"].conf_var_share_between_airfoil, 0.26, 0.03, "UIUC confidence variance between airfoils")
    _close(d.loc["Princeton"].conf_var_share_between_airfoil, 0.07, 0.03, "Princeton confidence variance between airfoils")


def test_fitted_error_model():
    import json
    cv = _csv("error_model_cv.csv")
    m = cv.groupby(["scheme", "model"]).mean(numeric_only=True)
    f = m.loc[("airfoil_10fold", "full")]
    _close(f.mae, 0.0742, 0.002, "full model held-out MAE")
    _close(m.loc[("airfoil_10fold", "constant")].mae, 0.0867, 0.002, "constant MAE")
    _close(m.loc[("airfoil_10fold", "six_bin_table")].mae, 0.0794, 0.002, "six-bin table MAE")
    _close(f.spearman, 0.39, 0.03, "full model rank correlation")
    _close(f.coverage_80, 0.80, 0.03, "80th percentile coverage"); _close(f.coverage_95, 0.95, 0.02, "95th percentile coverage")
    # cross-tunnel: training drops the 15 airfoils the test tunnel also measured (plan entry 6)
    _close(m.loc[("train_UIUC_test_Princeton", "full")].mae, 0.0706, 0.0005, "UIUC -> Princeton MAE")
    _close(m.loc[("train_UIUC_test_Princeton", "constant")].mae, 0.0827, 0.0005, "UIUC -> Princeton constant MAE")
    _close(m.loc[("train_Princeton_test_UIUC", "full")].mae, 0.0776, 0.0005, "Princeton -> UIUC MAE")
    _close(m.loc[("train_Princeton_test_UIUC", "constant")].mae, 0.0884, 0.0005, "Princeton -> UIUC constant MAE")
    em = json.load(open(os.path.join(DATA, "error_model_fit.json")))
    assert em["n_points"] == 8211 and em["n_airfoils"] == 94
    _close(em["beta"]["log_unconf"], 0.625, 0.03, "confidence coefficient"); _close(em["beta"]["log_Re"], -0.842, 0.03, "Re coefficient")
    _close(em["beta"]["camber"], 0.0345, 0.005, "camber coefficient"); assert abs(em["beta"]["thickness"]) < 0.01
    cal = _csv("error_model_calibration.csv")
    _close(cal.mean_pred.iloc[-1], 0.292, 0.01, "top-decile predicted"); _close(cal.mean_actual.iloc[-1], 0.287, 0.01, "top-decile actual")
    _close(cal.mean_pred.iloc[0], 0.057, 0.005, "bottom-decile predicted"); _close(cal.mean_actual.iloc[0], 0.069, 0.005, "bottom-decile actual")
    assert (cal.mean_actual.diff().dropna() > -0.01).all(), "actual error should rise with predicted error"
    ex = pd.DataFrame(em["worked_examples"]).set_index("NF_conf")
    _close(ex.loc[0.98].iloc[0].expected_abs_errCD if hasattr(ex.loc[0.98], "iloc") and ex.loc[0.98].ndim == 2 else ex.loc[0.98].expected_abs_errCD, 0.067, 0.005, "worked example, conf 0.98 Re 200k")
    top = json.load(open(os.path.join(DATA, "error_model.json")))
    assert top["fitted_error_model"] == "data/error_model_fit.json"


# ─────────────────────────────────────────────────────────────────────────────
# Exhaustive prose-claim checking
#
# `phrase in text` is not a regression test. A document can carry the corrected
# sentence twice and a stale one a hundred lines later and still pass, which is
# exactly how a "three kilograms" statement survived the weight-closure fix.
#
# A Claim instead matches the SENTENCE CONTEXT and captures the quoted value, so
# a stale sentence still matches the pattern and fails on its value rather than
# slipping past unmatched. Occurrence counts are declared per document, so a
# claim that is deleted, duplicated or newly added also fails until the count is
# updated deliberately.
# ─────────────────────────────────────────────────────────────────────────────

def _prose(doc):
    """One normalised line: HTML tags dropped, Markdown emphasis dropped,
    whitespace collapsed so a claim split across a line break still matches."""
    text = open(os.path.join(ROOT, doc), encoding="utf-8").read()
    if doc.endswith((".html", ".htm")):
        # Drop <style>/<script> bodies first. Stripping only the tags would
        # leave stylesheet text sitting in the "prose" that claim regexes scan.
        text = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", text)
        text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\*\*|__|`|\*", " ", text)
    return re.sub(r"\s+", " ", text)


def assert_claim(name, context, accepted, counts, stale=()):
    """Every prose occurrence of one reported result must quote the current value.

    name      what the claim is, for failure messages.
    context   regex matching the claim's context with a named `value` group. It
              must match stale wordings too, or they escape the check.
    accepted  the value strings derived from the source CSV. Anything else fails.
    counts    {document: exact number of occurrences}. Exhaustive by construction.
    stale     (regex, why) pairs that must appear nowhere.
    """
    rx = re.compile(context, re.I)
    accepted = {a.lower() for a in accepted}
    total = 0
    for doc, expected_n in counts.items():
        text = _prose(doc)
        found = list(rx.finditer(text))
        assert len(found) == expected_n, (
            f"{name}: {doc} has {len(found)} occurrences, expected {expected_n}. "
            f"Found: {[m.group('value').strip() for m in found]}. "
            "A new or deleted claim must be reflected here deliberately."
        )
        for m in found:
            got = m.group("value").strip().lower()
            assert got in accepted, (
                f"{name}: {doc} quotes '{got}' but the data supports "
                f"{sorted(accepted)}. Context: ...{text[max(0, m.start() - 70):m.end() + 30]}..."
            )
        total += len(found)
        for pattern, why in stale:
            hit = re.search(pattern, text, re.I)
            assert hit is None, f"{name}: {doc} still carries {why} ('{hit.group(0)}')"
    assert total == sum(counts.values())
    return total


# The rotor weight-closure claims, one regex each. A claim that is stated in two
# different shapes needs one pattern per shape, or the shape nobody wrote a
# pattern for is the one that goes stale. These are shared by the count checks
# and by the PAPER.html synchronisation check so the two cannot drift apart.
CLAIM_MASS_SPREAD = (r"worth\s+(?:about\s+)?(?P<value>[A-Za-z0-9. ]{1,24}?)\s*"
                     r"(?:kilograms|kg)\b\s*(?:of take-off mass|on a)")
CLAIM_AMP_RANGE = (r"amplification factor(?:[^.]{0,80}?)\bis\s+"
                   r"(?P<value>[0-9.]+\s*(?:-|to)\s*[0-9.]+)")
CLAIM_AMP_PERCENTILE = (r"percent error in section drag is\s+"
                        r"(?P<value>[0-9.]+ at the 5th percentile,"
                        r" [0-9.]+ at the median and [0-9.]+ at the 95th)")
CLAIM_GAIN_PAREN = r"doubles\s*\((?P<value>[0-9.]+\s*-\s*[0-9.]+)x\)"
CLAIM_GAIN_PROSE = (r"multiplies the power error by\s+"
                    r"(?P<value>[0-9.]+\s*(?:-|to)\s*[0-9.]+)\s*times")


def test_rotor_mass_spread_claim_is_current_everywhere():
    """The 90 percent take-off-mass interval, checked at every occurrence.

    The convergence fix moved this from 3.05 kg to 3.53 kg. PAPER.md's body was
    updated, its introduction was not, and a third sentence near the end kept
    the old wording through an earlier presence-only test.
    """
    w = _csv("rotor_weight_closure.csv").set_index("label").drop("model")
    spread = w.m_total_kg.max() - w.m_total_kg.min()
    _close(spread, 3.527, 0.06, "90 percent take-off-mass interval, kg")

    halves = {3.0: "three", 3.5: "three and a half", 4.0: "four",
              4.5: "four and a half", 2.5: "two and a half", 3.0 - 0.0: "three"}
    worded = halves[round(spread * 2) / 2]
    numeric = f"{spread:.1f}"
    assert worded == "three and a half" and numeric == "3.5", \
        "the spread no longer rounds to the wording these documents use"

    assert_claim(
        "rotor take-off-mass spread",
        # "worth about <value> kilograms of take-off mass" / "<value> kg on a".
        # The trailing clause keeps this off "three and a half TIMES", which is
        # a different result in the same paper.
        CLAIM_MASS_SPREAD,
        accepted={worded, numeric},
        counts={"PAPER.md": 3, "README.md": 1, "SUMMARY.md": 1,
                "METHODS.md": 0, "PAPER.html": 3},
        stale=[(r"worth\s+(?:about\s+)?three\s+kilograms", "the unconverged 3.05 kg spread"),
               (r"worth\s+(?:about\s+)?3(?:\.0)?\s*kg\b", "the unconverged 3.0 kg spread")],
    )


def test_paper_html_is_synchronized_with_paper_md():
    """PAPER.html is generated from PAPER.md, so every rotor claim must read
    identically in both, in the same order. If PAPER.md is edited and the HTML
    is not rebuilt, the two value lists diverge here. This pins the claims, not
    the whole document: it is a staleness guard, not a rebuild."""
    seen = 0
    for name, pattern in [("mass spread", CLAIM_MASS_SPREAD),
                          ("amplification range", CLAIM_AMP_RANGE),
                          ("amplification per percentile", CLAIM_AMP_PERCENTILE),
                          ("loop gain, parenthesised", CLAIM_GAIN_PAREN),
                          ("loop gain, paper wording", CLAIM_GAIN_PROSE)]:
        rx = re.compile(pattern, re.I)
        md = [m.group("value").strip().lower() for m in rx.finditer(_prose("PAPER.md"))]
        html = [m.group("value").strip().lower() for m in rx.finditer(_prose("PAPER.html"))]
        assert md == html, (
            f"{name}: PAPER.html is out of date with PAPER.md: {html} vs {md}. "
            "Run `python tools/build_paper_html.py`."
        )
        seen += len(md)
    assert seen >= 6, \
        "the rotor claims vanished from both files, which the count checks should have caught"


def test_rotor_amplification_and_loop_gain_claims_are_current():
    """The same paragraph carried two more ranges that the convergence fix moved."""
    w = _csv("rotor_weight_closure.csv").set_index("label").drop("model")
    amp_lo, amp_hi = w.amplification.min(), w.amplification.max()
    gain_lo, gain_hi = w.loop_gain.min(), w.loop_gain.max()
    _close(amp_lo, 0.633, 0.01, "amplification factor, low end")
    _close(amp_hi, 0.738, 0.01, "amplification factor, high end")
    _close(gain_lo, 2.272, 0.03, "closure loop gain, low end")
    _close(gain_hi, 2.536, 0.03, "closure loop gain, high end")
    amp_p05, amp_med, amp_p95 = (float(w.loc[l].amplification)
                                 for l in ["5th percentile", "median", "95th percentile"])

    assert_claim(
        "amplification factor range",
        CLAIM_AMP_RANGE,
        accepted={f"{amp_lo:.2f}-{amp_hi:.2f}", f"{amp_lo:.2f} to {amp_hi:.2f}"},
        counts={"PAPER.md": 1, "README.md": 1, "SUMMARY.md": 0,
                "METHODS.md": 0, "PAPER.html": 1},
        stale=[(r"0\.62\s*(?:-|to)\s*0\.68", "the unconverged amplification range")],
    )
    # The paper states the same three numbers a second time, one per percentile,
    # in a sentence the range pattern above cannot see. That is how a stale value
    # survives an update to the sentence beside it, so it gets its own pattern,
    # pinned per label rather than to the min and max.
    assert_claim(
        "amplification factor, per percentile",
        CLAIM_AMP_PERCENTILE,
        accepted={f"{amp_p05:.2f} at the 5th percentile, {amp_med:.2f} at the median "
                  f"and {amp_p95:.2f} at the 95th"},
        counts={"PAPER.md": 1, "README.md": 0, "SUMMARY.md": 0,
                "METHODS.md": 0, "PAPER.html": 1},
        stale=[(r"0\.72 at the 5th percentile", "the unconverged 5th-percentile amplification")],
    )
    assert_claim(
        "closure loop gain range",
        CLAIM_GAIN_PAREN,
        accepted={f"{gain_lo:.1f}-{gain_hi:.1f}"},
        counts={"README.md": 1, "PAPER.md": 0, "SUMMARY.md": 0,
                "METHODS.md": 0, "PAPER.html": 0},
        stale=[(r"1\.9\s*-\s*2\.5x", "the unconverged loop gain range")],
    )
    # and the paper's own wording of the loop gain, which the parenthesised
    # README form does not match
    assert_claim(
        "closure loop gain, paper wording",
        CLAIM_GAIN_PROSE,
        accepted={f"{gain_lo:.1f} to {gain_hi:.1f}", f"{gain_lo:.1f}-{gain_hi:.1f}"},
        counts={"PAPER.md": 1, "README.md": 0, "SUMMARY.md": 0,
                "METHODS.md": 0, "PAPER.html": 1},
        stale=[(r"power error by\s+1\.9\s*(?:-|to)\s*2\.5", "the unconverged loop gain range")],
    )


def test_pytest_is_a_declared_dependency():
    """The suite is the only guard on every number in the paper, so the runner
    itself has to be installable from the pinned requirements. It was missing,
    which meant a clean checkout could not run the tests at all."""
    req = open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8").read()
    lines = [l.split("#")[0].strip() for l in req.splitlines()]
    assert any(l.lower().startswith("pytest") for l in lines if l), \
        "pytest must be declared in requirements.txt"


def test_withdrawn_claims_do_not_return():
    """Regression guard for the four corrected claims. Each of these phrasings
    was wrong for a different reason, and prose is the easiest place for a
    corrected number to creep back in.

      - the 2x manufacturing-robustness claim came from scoring self-crossing
        geometries and is now a null/negative result;
      - '86% of the variance' was an uncentred 1:1 score, not a variance share;
      - XFoil is the parent solver NeuralFoil emulates, never ground truth;
      - the UIUC-Princeton gap is cross-archive disagreement, not a pure
        tunnel-reproducibility ceiling.
    """
    docs = ["README.md", "METHODS.md", "SUMMARY.md", "PAPER.md", "tutorial.ipynb"]
    banned = [
        ("2139", "superseded cross-archive point count"),
        ("86% of the variance", "uncentred 1:1 score quoted as a variance share"),
        ("86 percent of the variance", "uncentred 1:1 score quoted as a variance share"),
        ("more than 2x", "withdrawn manufacturing-robustness claim"),
        ("2x more reliable", "withdrawn manufacturing-robustness claim"),
        ("twice as reliable", "withdrawn manufacturing-robustness claim"),
    ]
    # These may appear only when explicitly negated, so they are checked
    # sentence by sentence rather than banned outright.
    negated = [
        ("independent ground truth", ("not ", "never ", "rather than", "no ")),
        ("reproducibility ceiling", ("not ", "never ", "isn't", "is not")),
    ]
    for doc in docs:
        text = open(os.path.join(ROOT, doc), encoding="utf-8").read()
        # Collapse whitespace first: a negation and the phrase it governs are
        # routinely split across a line break ("... check, not\n  independent
        # ground truth"), which a raw search would read as un-negated.
        low = re.sub(r"\s+", " ", text.lower())
        for phrase, why in banned:
            assert phrase.lower() not in low, f"{doc}: {why} ('{phrase}') has returned"
        for phrase, allowed in negated:
            idx = 0
            while True:
                i = low.find(phrase, idx)
                if i < 0:
                    break
                window = low[max(0, i - 160):i]
                assert any(a in window for a in allowed), \
                    f"{doc}: '{phrase}' near offset {i} is not negated"
                idx = i + len(phrase)


def test_solver_convergence_is_reported_not_assumed():
    """Every iterative result that reaches a published table must carry its own
    convergence flag. The 60-iteration weight closure used to stop short of its
    1e-6 mass tolerance and return the last iterate silently."""
    w = _csv("rotor_weight_closure.csv")
    ff = _csv("rotor_forward_flight.csv")
    assert "converged" in w.columns and bool(w.converged.all())
    assert "inflow_converged" in ff.columns and bool(ff.inflow_converged.all())
    # the tail case needs more than the old budget, which is why it was silently wrong
    assert int(w.set_index("label").loc["5th percentile"].iterations) > 60
    tail = w.set_index("label").loc["5th percentile"]
    _close(tail.d_power_pct, -18.23, 0.15, "converged tail power error")
    _close(tail.d_mass_g / 1000.0, -2.573, 0.06, "converged tail take-off mass impact, kg")


def test_hover_lowre():
    """hover_lowre_validation.py: the solver against Harris (2020) Appendix A,
    measured hover rotors at tip Re 139,528 to 548,274. Pinned: the parse,
    the zero-thrust departure from free-transition drag, and the power
    shortfall over the whole sweep below blade stall."""
    d = _csv("hover_lowre_rotors.csv")
    assert len(d) == 327
    assert d.experiment.value_counts().to_dict() == {
        "Landgrebe1971": 128, "Bhagwat2018": 91, "Ramasamy2015": 73, "Knight1937": 35}
    assert set(d[d.experiment == "Knight1937"].airfoil) == {"naca0015"}

    z = _csv("hover_zero_thrust.csv")
    z = z[z.measured]
    r = z["CP_sigma"] / z["NF free, n_crit 9"]
    k = r[z.experiment == "Knight1937"]
    _close(k.mean(), 1.05, 0.02, "Knight and Hefner zero thrust, measured over free NF")
    hi = r[(z.experiment != "Knight1937") & (z.Re_tip > 220e3)]
    assert hi.min() > 1.13 and hi.max() < 2.10, "above tip Re 220k every test reads 13-110% above"
    lo = r[(z.experiment == "Bhagwat2018") & (z.Re_tip < 150e3)]
    _close(lo.mean(), 0.99, 0.02, "Bhagwat 2018 at tip Re 139,528")
    # XFoil and NeuralFoil agree at zero thrust, so the gap is not the network
    xf = (z["XFoil free, n_crit 9"] / z["NF free, n_crit 9"] - 1).abs()
    assert xf.max() < 0.07
    # one rotor, four speeds: the measured power hardly moves while free-
    # transition drag falls, so the gap grows with Re. A fixed 3D or swirl
    # term would give a constant ratio.
    b6 = z[(z.experiment == "Bhagwat2018") & (z.n_blades == 6)].sort_values("Re_tip")
    assert list(b6.Re_tip) == [139528, 223244, 279055, 334866]
    ratio = (b6["CP_sigma"] / b6["NF free, n_crit 9"]).round(2).tolist()
    assert ratio == [0.99, 1.33, 1.52, 1.65], ratio
    _close(1 - b6.CP_sigma.iloc[-1] / b6.CP_sigma.iloc[0], 0.08, 0.005,
           "6-blade measured CP/sigma, change from tip Re 139,528 to 334,866")
    _close(b6.CP_sigma.iloc[-1] / b6["NF tripped at 5% chord"].iloc[-1], 0.98, 0.01,
           "6-blade at tip Re 334,866, measured over tripped")

    s = _csv("hover_lowre_summary.csv").set_index(["experiment", "band"])
    a = s.loc[("all", "CT/sigma <= 0.10")]
    assert int(a.n) == 177 and int(a.n_left_out) == 6
    _close(a.mean_err_free, -0.170, 0.005, "sweep power error, free transition")
    _close(a.mae_free, 0.174, 0.005, "sweep power MAE, free transition")
    _close(a.mean_err_tripped, 0.032, 0.005, "sweep power error, tripped")
    _close(a.mae_tripped, 0.098, 0.005, "sweep power MAE, tripped")
    # every point trims in both sections; a failed trim used to become a blank
    assert int(a.n_free) == 177 and int(a.n_tripped) == 177
    k = s.loc[("Knight1937", "CT/sigma <= 0.10")]
    assert int(k.n_tripped) == 28
    _close(k.mean_err_tripped, 0.145, 0.005, "Knight and Hefner sweep power error, tripped")
    p = _csv("hover_lowre_validation.csv")
    assert p.CP_free.notna().all() and p.CP_tripped.notna().all()
    for e in ("Bhagwat2018", "Knight1937", "Ramasamy2015"):
        assert s.loc[(e, "CT/sigma <= 0.10")].mean_err_free < -0.09, e


def test_hover_swirl():
    """hover_lowre_validation.py part 4: swirl sized from the solver's own wake
    angular momentum, against the free-transition power shortfall, on the 130
    swept points at CT/sigma 0.02 to 0.10."""
    w = _csv("hover_swirl.csv")
    assert len(w) == 130
    assert w.CT_sigma.min() >= 0.02 and w.CT_sigma.max() <= 0.10
    _close(w.swirl_disk.mean(), 0.0095, 0.0005, "swirl at the disk")
    assert np.allclose(w.swirl_contracted, 2 * w.swirl_disk), "contraction to r/sqrt(2) doubles it"
    _close(w.swirl_at_measured_power.mean(), 0.023, 0.001, "swirl, contracted, at measured power")
    assert w.swirl_at_measured_power.max() < 0.045
    _close(-w.CP_err_free.mean(), 0.166, 0.003, "free-transition shortfall on the same points")


def test_zero_thrust_physics():
    """zero_thrust_physics.py: three explanations for zero-thrust profile power
    above free-transition drag, each tested on the 28 measured points."""
    p = _csv("zero_thrust_physics.csv")
    h = _csv("zero_thrust_hub_fit.csv")
    assert len(p) == 28
    assert p.induced_bound_share.max() < 0.013, "induced power from residual thrust is negligible"
    lg = h[h.experiment == "Landgrebe1971"]
    assert (lg.hub_share_at_min_sigma.abs() < 0.02).all(), "no hub torque in Landgrebe"
    bh = h[h.experiment == "Bhagwat2018"]
    assert bh.hub_share_at_min_sigma.between(0.05, 0.08).all()
    hi = p[p.Re_tip > 220e3]
    hi = hi[hi.experiment != "Knight1937"]
    assert hi.ratio_ncrit_1.min() > 1.07, "n_crit 1 does not close the gap above tip Re 220,000"
    b6 = p[(p.experiment == "Bhagwat2018") & (p.n_blades == 6)].sort_values("Re_tip")
    assert np.all(np.diff(b6.x_tr_equiv) < 0), "matching transition moves forward as Re rises"
    _close(b6.x_tr_equiv.iloc[0], 0.373, 0.005, "x_tr at tip Re 139,528")
    _close(b6.x_tr_equiv.iloc[-1], 0.085, 0.005, "x_tr at tip Re 334,866")


def test_ltpt_e387():
    """ltpt_neuralfoil_validation.py: NeuralFoil against the E387 in a third
    tunnel, NASA Langley LTPT (TM-4062 Table B1), parsed by langley_ltpt_parse.py."""
    raw = _csv("langley_ltpt_e387/e387_ltpt.csv")
    assert len(raw) == 357
    p = _csv("ltpt_neuralfoil_validation.csv")
    assert len(p) == 234
    q = p[p.ptinf_psi == 15]
    _close(q.err_CD.abs().mean(), 0.134, 0.003, "LTPT 15 psi mean |CD error|")
    _close(q.err_CD.abs().median(), 0.108, 0.003, "LTPT 15 psi median |CD error|")
    for re, m in [(100000, 0.128), (200000, 0.135), (300000, 0.127), (460000, 0.159)]:
        _close(q[q.Re == re].err_CD.abs().mean(), m, 0.003, f"LTPT Re {re}")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS  {name}")
            except AssertionError as e:
                fails += 1; print(f"FAIL  {name}: {e}")
    sys.exit(1 if fails else 0)
