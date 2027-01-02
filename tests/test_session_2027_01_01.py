"""Results of 1 January 2027 (plan/session-2027-01-01.md): logic on hand-made runs, headline numbers from data/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
from session_stuck_in_stall import nose_height, read_run  # noqa: E402
from session_who_wins import LIFTS, drag_at_lifts  # noqa: E402

UP = np.arange(0.0, 13.0)
CL = np.where(UP <= 10, 0.1 * UP, 1.0 - 0.05 * (UP - 10))
BACK = np.arange(11.0, 3.0, -1.0)


def run(back_cl):
    return read_run(np.r_[UP, BACK], np.r_[CL, back_cl])


def test_stuck_and_recovered_runs():
    stall, _, gap = run(0.1 * BACK - 0.3)
    assert stall == 10 and (gap > 0.15).all()
    assert not (run(np.interp(BACK, UP, CL))[2] > 0.15).any()


def test_never_past_stall_is_unusable():
    assert read_run(np.r_[UP[:11], BACK[1:]], np.r_[CL[:11], 0.1 * BACK[1:]]) is None


def test_nothing_to_compare_is_unusable():
    way_back = np.r_[[9.9, 9.85, 9.8, 9.78, 9.76], -1.0]        # jumps from the stall angle to below the first angle
    assert read_run(np.r_[UP, way_back], np.r_[CL, np.zeros(6)]) is None


def test_volume_5_file_that_stops_early(tmp_path):
    from session_stuck_vol5 import read_file
    f = tmp_path / "x_lift.dat"
    f.write_text("Average Reynolds #:\n 99925.0\nangle Cl Cm\n 1.0 0.2 -0.1\n 2.0 0.3 -0.1\nAverage Reynolds #:\n")
    (Re, rows), = read_file(f)
    assert Re == 99925.0 and rows.shape == (2, 3)


def test_nose_height_of_a_known_shape():
    x = np.array([1.0, 0.0125, 0.0, 0.0125, 1.0])
    y = np.array([0.0, 0.02, 0.0, -0.02, 0.0])
    assert np.isclose(nose_height(x, y), 2.0)


def test_drag_curve_that_turns_back():
    out = drag_at_lifts(np.array([0.2, 0.6, 0.5, 0.8]), np.array([0.01, 0.02, 0.9, 0.03]))
    assert np.isclose(np.exp(out[np.isclose(LIFTS, 0.4)][0]), np.sqrt(0.01 * 0.02))
    assert np.exp(np.nanmax(out)) < 0.031 and np.isnan(out[-1])


def test_entry_1_headline():
    t = pd.read_csv(ROOT / "data/session_stall_princeton_runs.csv")
    s = t[t.new].groupby("shape").agg(nose=("nose", "mean"), share=("stuck", "mean"))
    blunt = s.nose > 2.0
    assert (len(s), blunt.sum(), (s.share[blunt] > 0).sum()) == (23, 7, 4)
    assert round(s.share[blunt].mean() - s.share[~blunt].mean(), 3) == 0.235


def test_entry_2_headline():
    t = pd.read_csv(ROOT / "data/session_who_wins.csv")
    s = t[(t.tool == "NeuralFoil") & (t.tunnel == "Illinois (test)")].set_index("promised").right
    assert (round(s["under 5%"], 1), round(s["10-20%"], 1)) == (59.5, 89.6)


def test_entry_3_no_sharp_new_shape_sticks():
    t = pd.read_csv(ROOT / "data/session_stall_vol5_runs.csv")
    from session_stuck_vol5 import NEW
    n = t[t["shape"].isin(NEW) & t.plain]
    assert len(n) and not n.stuck[n.nose <= 1.6].any() and n.stuck[n.nose > 2.0].any()


def test_xfoil_misses_the_stuck_runs():
    from session_xfoil_loops import score
    total = np.sum([score(w) for w in ("illinois", "princeton", "vol5")], axis=0)
    assert total.tolist() == [491, 62, 5, 9, 159]


@pytest.mark.skipif(not (ROOT / "data/uiuc_vol5_coords.csv").exists(), reason="Volume 5 states no licence, so its shapes are not shipped")
def test_nose_still_sorts_above_nine_percent_thickness():
    from session_stall_explore import tested_runs
    t = tested_runs()
    thick = t[t.thick >= 9]
    sharp, blunt = thick[thick.nose <= 1.6], thick[thick.nose > 2.0]
    assert (sharp.stuck.sum(), len(sharp), blunt.stuck.sum(), len(blunt)) == (0, 58, 43, 116)
    assert (t[t.thick < 9].stuck.sum(), (t.thick < 9).sum()) == (1, 107)


def test_optimizer_check_headline():
    d = pd.read_csv(ROOT / "data/session_optimizer_check.csv")
    start = d[d.level == 0].set_index(["airfoil", "Re"]).xf_cd
    d["better"] = d.xf_cd.values < start.loc[list(zip(d.airfoil, d.Re))].values
    s = d[d.level.isin([0.1, 0.2, 0.3]) & d.xf_cd.notna()]
    assert (s.better.sum(), len(s)) == (113, 128)
    promised = 1 - d.nf_cd.values / d[d.level == 0].set_index(["airfoil", "Re"]).nf_cd.loc[list(zip(d.airfoil, d.Re))].values
    sure = d[(d.level >= 0.1) & (promised > 0.0999) & d.xf_cd.notna() & (d.conf >= 0.9)]
    assert (sure.better.sum(), len(sure)) == (117, 117)


def test_volume_5_drag_numbers():
    import session_drag_vol5 as v
    cl = np.arange(0.1, 1.31, 0.1)
    wings = [pd.DataFrame(dict(airfoil=n, polar=n, Re_bin="100k", alpha=np.arange(len(cl)), WT_CL=cl, NF_CL=cl,
                               WT_CD=cd, NF_CD=0.9 * cd, M_CD=0.9 * cd)) for n, cd in (("a", 0.010), ("b", 0.0115))]
    got = v.numbers(pd.concat(wings, ignore_index=True))
    assert got["error"] == pytest.approx(10) and got["bias_top"] == pytest.approx(-10)
    assert got["right_10_20"] == 100 and got["pairs_10_20"] > 0


def test_mack_n_crit_does_not_lower_the_error():
    t = pd.read_csv(ROOT / "data/session_review_checks.csv")
    e = t[t.part == "Mack n_crit"].set_index("group").value
    assert [round(e[k], 1) for k in ("n_crit 9", "Mack, above 0.01 Hz", "Mack, above 1 Hz")] == [11.1, 12.8, 19.2]


def test_zero_bias_n_crit_rises_with_speed():
    t = pd.read_csv(ROOT / "data/session_review_checks.csv")
    n = t[t.part == "zero-bias n_crit"].set_index("group").value
    assert round(n["Princeton, 250 to 400k"] - n["Princeton, 40 to 80k"], 1) == 3.4
    assert round(n["UIUC, 400 to 550k"] - n["UIUC, 80 to 130k"], 1) == 3.8


def test_confidence_follows_both_errors():
    """Ordinary correlation cannot tell the two links apart, and rank correlation favours the copying error."""
    from session_review_checks import confidence_links
    x = pd.read_csv(ROOT / "data/xfoil_decomposition.csv")
    got = {(method, name): v for method, name, _, *v in confidence_links(x, boots=20)}
    pairs = [(m, e) for m in ("pearson", "spearman") for e in ("XFoil against tunnel", "NeuralFoil against XFoil")]
    assert [round(got[k][0], 2) for k in pairs] == [-0.40, -0.33, -0.21, -0.41]
    t = pd.read_csv(ROOT / "data/session_review_checks.csv")
    d = t[t.part.eq("confidence follows") & t.group.eq("difference")].set_index("what")
    assert d.low["pearson"] < 0 < d.high["pearson"] and d.low["spearman"] > 0


def test_e387_shape_description_shift():
    t = pd.read_csv(ROOT / "data/e387_fit_check.csv")
    assert t.mean_abs_dCL_pct.between(2, 3).all() and t.mean_abs_dCD_pct.between(3, 5.1).all()


def test_sudden_loss_finds_a_late_collapse():
    from session_sudden_drop import sudden_loss
    alpha = np.r_[UP, BACK]
    gentle = sudden_loss(alpha, np.r_[CL, 0.1 * BACK])
    level_then_falls = np.where(UP <= 10, 0.1 * UP, np.where(UP <= 11, 1.0, 0.5))
    assert np.allclose(gentle, (0.05, 0.10)) and np.allclose(sudden_loss(alpha, np.r_[level_then_falls, 0.1 * BACK]), (0.5, 0.5))


def test_attached_fraction_of_known_cases():
    from session_stall_cause import attached
    line = 0.1 * 12.0                                            # lift at 10 degrees with slope 0.1 and zero lift at -2
    assert np.allclose(attached(10.0, line * np.array([1, 0.5625, 0.25, 0.1]), 0.1, -2.0), [1, 0.25, 0, 0])


def test_suction_peak_of_a_rough_measured_shape():
    from session_stall_cause import suction_peak
    from xfoil_runner import find_xfoil
    assert pd.read_csv(ROOT / "data/session_stall_cause_shapes.csv").peak.max() < 20
    try:
        xfoil = find_xfoil()
    except FileNotFoundError:
        pytest.skip("no xfoil binary")
    c = pd.read_csv(ROOT / "data/soartech8_measured_coords.csv").query("dap_name == 'SD5060'")[["x", "y"]].values
    assert suction_peak(xfoil, c) == pytest.approx(3.0, abs=0.2)


def test_entry_7_attached_fraction():
    s = pd.read_csv(ROOT / "data/session_stall_cause_runs.csv").query("stuck")
    assert (len(s), round(s.f_up.median(), 2), round(s.f_back.median(), 2)) == (55, 0.68, 0.25)


def test_entry_8_other_tunnels():
    from session_other_tunnels import verdict
    d = pd.read_csv(ROOT / "data/session_other_tunnels.csv")
    a = verdict(d[d.nose.notna()], "test")
    assert {g: (int(v.sum()), len(v)) for g, v in a.groupby("group", observed=False).loop} == {"sharp": (0, 2), "middle": (4, 4), "blunt": (12, 13)}


@pytest.mark.parametrize("used, want", [("explored", [(3, 304), (8, 63), (44, 71)]), ("test", [(3, 109), (4, 22), (17, 23)])])
def test_entry_9_headline(used, want):
    from session_sudden_drop import LIMITS
    t = pd.read_csv(ROOT / "data/session_sudden_drop_runs.csv").query("used == @used")
    size = np.digitize(t["drop"], LIMITS)
    assert [(int(t.stuck[size == k].sum()), int((size == k).sum())) for k in range(3)] == want


def test_one_tunnel_picks_no_better_than_neuralfoil():
    t = pd.read_csv(ROOT / "data/session_ranking_ceiling.csv").query("judge == 'both' and Re_gap == 1")
    right = t.set_index(["predictor", "promised"]).right.round(1)
    assert [right[p, s] for p in ("other tunnel", "NeuralFoil") for s in ("under 5%", "10-20%")] == [57.1, 86.6, 59.5, 91.8]
