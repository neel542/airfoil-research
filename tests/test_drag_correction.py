"""The drag-correction result recorded in plan/improve-neuralfoil.md must reproduce.

No test here writes to data/: anything a script writes goes to a pytest tmp_path, and any
module attribute a test swaps is swapped through monkeypatch so it is put back afterwards.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
import testbench as tb
import drag_correction as dc


def _csv(name):
    return pd.read_csv(os.path.join(ROOT, "data", name))


def test_correction_A_matches_record():
    """Plan entry 6: on airfoil-disjoint splits A clears zero learning on UIUC, not learning on Princeton."""
    warnings.simplefilter("ignore")
    res = tb.run({"correction_A": dc.candidate(dc.FEATURES["A"])}).set_index("split")
    saved = _csv("drag_correction_bench.csv")
    saved = saved[saved.candidate == "correction_A"].set_index("split")
    for split in saved.index:
        assert abs(res.loc[split, "mean_abs_errCD"] - saved.loc[split, "mean_abs_errCD"]) < 1e-6
    assert res.loc["UIUC->Princeton", "vs_nf_ci_hi"] < 0      # whole interval below zero
    assert res.loc["Princeton->UIUC", "vs_nf_ci_hi"] > 0      # includes zero: entry 1's rule fails


def test_gated_correction_matches_record():
    """Entry 2 of the plan: correction A at Re <= 150,000 only. It was a recorded failure."""
    warnings.simplefilter("ignore")
    res = tb.run({"g": dc.candidate(dc.FEATURES["A"], dc.RE_GATE)}).set_index("split")
    saved = _csv("drag_correction_gated_bench.csv").set_index("split")
    for split in saved.index:
        assert abs(res.loc[split, "mean_abs_errCD"] - saved.loc[split, "mean_abs_errCD"]) < 1e-6


def test_residual_scatter_matches_record(tmp_path):
    """Plan entry 3: what the error is made of after correction A. Written to tmp_path, then compared."""
    import residual_scatter as rs
    warnings.simplefilter("ignore")
    rs.main(out_dir=str(tmp_path))
    t = pd.read_csv(tmp_path / "residual_scatter.csv").set_index("item")
    assert abs(t.loc["within_polar", "value"] - 0.78) < 0.01
    assert abs(t.loc["between_airfoil", "value"] - 0.083) < 0.005
    assert abs(t.loc["thickness", "value"] - 0.413) < 0.005
    for name in ["residual_scatter.csv", "drag_correction_E_bench.csv"]:
        new, rec = pd.read_csv(tmp_path / name), _csv(name)
        pd.testing.assert_frame_equal(new, rec, check_exact=False, rtol=1e-5)


def test_boundary_layer_state_matches_record(monkeypatch):
    """Plan entry 4: F and G reproduce, and the features cover every point."""
    import bl_state_experiment as bl
    bl_state = _csv("nf_bl_state.csv")
    assert len(bl_state) == 9130 and bl_state.notna().all().all()
    monkeypatch.setattr(tb, "load", bl.load)
    res = tb.run({"G": bl.cand(bl.G_FEATS)}).set_index("split")
    saved = _csv("bl_state_bench.csv")
    saved = saved[saved.candidate == "correction_G"].set_index("split")
    for split in saved.index:
        assert abs(res.loc[split, "mean_abs_errCD"] - saved.loc[split, "mean_abs_errCD"]) < 1e-6


def test_error_bar_experiment_matches_record():
    """Plan entry 5: the error-bar models reproduce, and the recorded success rule stays failed."""
    import bl_error_bar_experiment as eb
    d = eb.load()
    assert len(d) == 8211 and d.airfoil.nunique() == 94
    saved = _csv("bl_error_bar_bench.csv")
    for m in ["confidence_Re", "confidence_Re_BL"]:
        preds = eb.predictions(d, m)
        for split in ["airfoil-CV", "Princeton->UIUC"]:
            te, mu, _ = preds[split]
            row = saved[(saved.model == m) & (saved.split == split)].iloc[0]
            assert abs(eb.deviance(te.y.to_numpy(), mu).mean() - row.mean_deviance) < 1e-5
    rule = _csv("bl_error_bar_experiment.csv")
    assert rule[rule.analysis == "2 success rule"].value.iloc[0] == 0
    p2u = saved[(saved.model == "confidence_Re_BL") & (saved.split == "Princeton->UIUC")].iloc[0]
    assert p2u.vs_bar_hi > 0      # the interval includes zero, which is why the rule fails


def test_ltpt_files_are_not_rewritten_without_rescore(tmp_path, monkeypatch, capsys):
    """The LTPT result was scored once. A plain run keeps it; --rescore overwrites and warns."""
    monkeypatch.setattr(dc, "DATA", str(tmp_path))
    (tmp_path / "x.csv").write_text("model,corrected\nA,0.126\n")
    dc.write_locked(pd.DataFrame([dict(model="A", corrected=0.5)]), "x.csv", rescore=False)
    assert pd.read_csv(tmp_path / "x.csv").corrected.iloc[0] == 0.126
    dc.write_locked(pd.DataFrame([dict(model="A", corrected=0.5)]), "x.csv", rescore=True)
    assert pd.read_csv(tmp_path / "x.csv").corrected.iloc[0] == 0.5
    assert "WARNING" in capsys.readouterr().out


def test_ltpt_record_and_e387_held_out():
    """LTPT is the same airfoil in a third tunnel. The stored result reproduces, and leaving E387 out
    of training moves the corrected error from 12.62 to 12.69 percent."""
    warnings.simplefilter("ignore")
    lt = _csv("drag_correction_ltpt.csv").iloc[0]
    now = dc.ltpt_test("A").iloc[0]
    assert abs(now.corrected - lt.corrected) < 1e-6
    held = dc.ltpt_test("A", drop_e387=True).iloc[0]
    assert held.n_train == 9130 - 421
    assert abs(held.corrected * 100 - 12.69) < 0.005 and abs(lt.corrected * 100 - 12.62) < 0.005


def test_repeatability_pooled_median_is_one_median():
    """The pooled median is the median of every matched point, not an average of per-pair medians."""
    r = _csv("repeatability_same_model.csv")
    p = r[r.model == "pooled"].iloc[0]
    assert abs(p.median_abs_errCD - 0.0232) < 0.0005
    assert abs(p.mean_abs_errCD - 0.0369) < 0.0005
    assert p.median_abs_errCD < r[r.model != "pooled"].median_abs_errCD.max()


def test_error_model_json_is_strict():
    """No bare NaN: a strict JSON parser must read the fitted error model."""
    def refuse(c):
        raise ValueError(f"non-standard JSON constant {c}")
    for name in ["error_model_fit.json", "error_model.json"]:
        with open(os.path.join(ROOT, "data", name)) as f:
            json.load(f, parse_constant=refuse)


def test_paper_section_3_10_numbers_match_the_data():
    """Section 3.10 of PAPER.md quotes the bench files. Every number it gives must still come from them,
    and the same section must be in PAPER.html."""
    import re
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import test_claims as tc

    prose = tc._prose("PAPER.md")
    sec = prose[prose.index("3.10 Can a correction learned"):prose.index("4. Discussion")]
    html = tc._prose("PAPER.html")
    assert "3.10 Can a correction learned in one tunnel fix the other?" in html and "39_drag_correction" in open(
        os.path.join(ROOT, "PAPER.html"), encoding="utf-8").read()

    bench = pd.concat([_csv(f) for f in ["drag_correction_bench.csv", "drag_correction_gated_bench.csv",
                                         "drag_correction_E_bench.csv", "bl_state_bench.csv"]]).drop_duplicates(
        ["candidate", "split"]).set_index(["candidate", "split"])
    pts = lambda c, s, col="vs_neuralfoil": bench.loc[(c, s), col] * 100
    # the table: every cell
    rows = {"A: Re and lift": "correction_A", "B: A plus camber, thickness": "correction_B",
            "C: B plus confidence": "correction_C", "A below Re 150,000 only": "correction_A_Re<=150k",
            "E: more flexible Re and lift": "correction_E", "F: A plus boundary-layer state": "correction_F",
            "G: F plus transition movement": "correction_G"}
    splits = ["UIUC->Princeton", "Princeton->UIUC", "airfoil-CV"]
    for label, cand in rows.items():
        m = re.search(re.escape(label) + r" \| (−[\d.]+) \| (−[\d.]+) \| (−[\d.]+) \|", sec)
        assert m, label
        for cell, split in zip(m.groups(), splits):
            assert abs(-float(cell[1:]) - pts(cand, split)) < 0.006, (label, split)

    def quoted(text):
        assert text in sec, text

    # first test
    A = "correction_A"
    for text in ["11.10 to 9.89", "12.32 to 11.73", "from 11.69 to 10.48", "interval of 0.91 to 1.51",
                 "a gain of 1.30 to a loss of 0.16", "a change of 1.21 points", "a change of 0.59 points"]:
        quoted(text)
    assert abs(pts(A, "UIUC->Princeton", "mean_abs_errCD") - 9.89) < 0.006
    assert abs(pts(A, "Princeton->UIUC", "mean_abs_errCD") - 11.73) < 0.006
    assert abs(pts(A, "airfoil-CV", "mean_abs_errCD") - 10.48) < 0.006
    assert abs(pts(A, "UIUC->Princeton", "vs_nf_ci_lo") + 1.51) < 0.006
    assert abs(pts(A, "UIUC->Princeton", "vs_nf_ci_hi") + 0.91) < 0.006
    assert abs(pts(A, "Princeton->UIUC", "vs_nf_ci_lo") + 1.30) < 0.006
    assert abs(pts(A, "Princeton->UIUC", "vs_nf_ci_hi") - 0.16) < 0.006
    # "fails it on the UIUC side": the interval's upper end, from the data, is above zero
    assert pts(A, "Princeton->UIUC", "vs_nf_ci_hi") > 0 and pts(A, "UIUC->Princeton", "vs_nf_ci_hi") < 0
    for c, lo, hi in [("correction_B", -1.43, 0.28), ("correction_C", -1.52, 0.20)]:
        assert abs(pts(c, "Princeton->UIUC", "vs_nf_ci_lo") - lo) < 0.006
        assert abs(pts(c, "Princeton->UIUC", "vs_nf_ci_hi") - hi) < 0.006
    quoted("from −1.43 to +0.28 and from −1.52 to +0.20 points")
    g = "correction_A_Re<=150k"
    assert abs(pts(g, "UIUC->Princeton") - pts(A, "UIUC->Princeton") - 0.23) < 0.006
    quoted("0.23 points worse than A in Princeton")
    for s, lo, hi in [("UIUC->Princeton", -1.21, -0.75), ("Princeton->UIUC", -1.30, -0.51)]:
        assert abs(pts(g, s, "vs_nf_ci_lo") - lo) < 0.006 and abs(pts(g, s, "vs_nf_ci_hi") - hi) < 0.006
    quoted("(−1.21 to −0.75 and −1.30 to −0.51)")
    cross = ["UIUC->Princeton", "Princeton->UIUC"]
    both_below = [c for c in rows.values() if all(pts(c, s, "vs_nf_ci_hi") < 0 for s in cross)]
    assert both_below == [g]                                     # "the only correction with both ... below zero"
    for k, gain in [("F", 0.28), ("G", 0.46)]:
        assert abs(pts(A, "airfoil-CV") - pts(f"correction_{k}", "airfoil-CV") - gain) < 0.006
    assert abs(pts("correction_E", "airfoil-CV") - pts(A, "airfoil-CV") + 0.10) < 0.006
    assert abs(pts("correction_F", "UIUC->Princeton", "mean_abs_errCD") - 10.02) < 0.006
    assert abs(pts("correction_G", "UIUC->Princeton", "mean_abs_errCD") - 10.15) < 0.006
    for text in ["10.02 and 10.15 percent against 9.89", "0.28 and 0.46 points over A", "added 0.10 points"]:
        quoted(text)
    for s in cross:                                             # E: "under 0.1 either way"
        assert 0 < pts(A, s) - pts("correction_E", s) < 0.1
    assert abs(pts(A, "UIUC->Princeton") + 1.2) < 0.05 and abs(pts(A, "Princeton->UIUC") + 0.6) < 0.05
    quoted("(1.2 points) but not reliably back (0.6 points, interval past zero)")

    # by Reynolds band
    r = _csv("drag_correction_by_Re.csv").set_index(["tunnel", "Re_bin"])
    for key, (lo, hi) in {("Princeton", "60k"): (16.8, 13.0), ("UIUC", "40-60k"): (21.7, 18.0),
                          ("UIUC", "300-400k"): (9.8, 10.7), ("UIUC", "400-500k"): (9.2, 10.8)}.items():
        assert abs(r.loc[key, "neuralfoil"] * 100 - lo) < 0.06 and abs(r.loc[key, "corrected"] * 100 - hi) < 0.06, key
    for text in ["from 16.8 to 13.0 percent", "from 21.7 to 18.0", "9.8 to 10.7", "9.2 to 10.8"]:
        quoted(text)

    # LTPT
    lt = _csv("drag_correction_ltpt.csv").iloc[0]
    assert lt.n_points == 234 and abs(lt.neuralfoil * 100 - 13.0) < 0.05 and abs(lt.corrected * 100 - 12.6) < 0.05
    assert abs(lt.neuralfoil_median * 100 - 11.2) < 0.05 and abs(lt.corrected_median * 100 - 10.2) < 0.05
    assert abs(lt.share_improved * 100 - 53) < 0.5
    held = dc.ltpt_test("A", drop_e387=True).iloc[0]
    assert abs(held.corrected * 100 - 12.7) < 0.05
    for text in ["from 13.0 to 12.6 percent", "median from 11.2 to 10.2", "better on 53 percent of the 234 points",
                 "the mean still goes to 12.7 percent"]:
        quoted(text)

    # what is left
    t = _csv("residual_scatter.csv").set_index("item").value
    assert [round(t[k] * 100) for k in ["between_airfoil", "between_polar", "within_polar"]] == [8, 14, 78]
    assert round(float(t["points per polar"])) == 14
    assert abs(t["thickness"] - 0.41) < 0.005 and abs(t["camber"] - 0.23) < 0.005
    dec = _csv("xfoil_decomposition.csv")
    assert dec.polar.nunique() == 667
    for text in ["across 667 polars of about 14 points each", "0.41 against thickness and 0.23 against camber",
                 "8 percent of the squared error", "is 14 percent", "is 78 percent"]:
        quoted(text)
    d = dc.with_shape(tb.load())
    p = tb.cv_predict(d, dc.candidate(dc.FEATURES["A"]))
    wt = d.WT_CD.to_numpy(float)
    off = pd.Series(np.log(wt / p)).groupby(d.airfoil.to_numpy()).transform("mean").to_numpy()
    assert abs(np.mean(np.abs(p - wt) / wt) * 100 - 10.48) < 0.006
    assert abs(np.mean(np.abs(p * np.exp(off) - wt) / wt) * 100 - 10.22) < 0.006
    quoted("from 10.48 to 10.22 percent")

    # boundary-layer state, inside a polar, and noise
    e = _csv("bl_state_experiment.csv")
    sp = e[e.analysis == "4 within-polar spearman of |residual| with"].set_index("item").value
    assert abs(sp["xs"] + 0.22) < 0.005 and abs(sp["jump_s"] + 0.17) < 0.005
    assert abs(e[e.analysis.str.startswith("5 share")].value.iloc[0] - 0.05) < 0.01
    for text in ["correlation of −0.22", "transition moves slowly with angle, −0.17", "about 5 percent of the scatter inside a polar", "3.7 percent in drag"]:
        quoted(text)

    # error bar
    eb = _csv("bl_error_bar_bench.csv").set_index(["model", "split"])
    rel = lambda s: -eb.loc[("confidence_Re_BL", s), "vs_bar_rel"] * 100
    assert abs(rel("airfoil-CV") - 7.4) < 0.05 and abs(rel("UIUC->Princeton") - 8.5) < 0.05
    assert abs(rel("Princeton->UIUC") - 2.0) < 0.05
    assert eb.loc[("confidence_Re_BL", "Princeton->UIUC"), "vs_bar_hi"] > 0
    # post hoc: full_BL minus full, interval above zero in both cross-tunnel splits
    d5 = _csv("bl_error_bar_experiment.csv")
    ph = d5[d5.analysis.str.contains("full_BL minus full")].set_index("item").value
    for s in cross:
        assert ph[f"{s} interval low"] > 0
    for text in ["improved by 7.4 percent", "UIUC by 8.5 percent", "only 2.0 percent"]:
        quoted(text)

    # the bias that motivated it
    dec["se"] = (dec.NF_CD - dec.WT_CD) / dec.WT_CD
    by = dec.groupby(["tunnel", "Re_bin"]).se.mean() * 100
    assert 11.5 < by[("Princeton", "60k")] < 13.5 and 11.5 < by[("UIUC", "40-60k")] < 13.5
    assert -7 < by[("UIUC", "400-500k")] < -4 and -5 < by[("Princeton", "300k")] < -3.5
    low = dec[dec.WT_CL <= 0].groupby("tunnel").se.mean() * 100
    assert 9.5 < low.min() and low.max() < 14.5
