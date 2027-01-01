"""The test bench must reproduce the paper's NeuralFoil baseline exactly, and every split must be
airfoil-disjoint."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark"))
import testbench as tb


def test_baseline_matches_paper():
    res = tb.run({"neuralfoil": tb.neuralfoil})
    tb.check_baseline(res)
    cv = res[res.split == "airfoil-CV"].iloc[0]
    assert cv.n_points == 9130 and cv.n_airfoils == 94


def test_cross_tunnel_splits_are_airfoil_disjoint():
    """15 airfoils were measured in both tunnels. None of them may be learned from and then scored on."""
    d = tb.load()
    seen = []
    for name, tr, te in tb.splits(d):
        assert not set(tr.airfoil) & set(te.airfoil), name
        assert len(te) == (d.tunnel == name.split("->")[1]).sum()      # the test tunnel is scored whole
        assert tr.tunnel.nunique() == 1 and te.tunnel.nunique() == 1
        seen.append(name)
    assert seen == ["UIUC->Princeton", "Princeton->UIUC"]


def test_cv_folds_are_airfoil_disjoint():
    d = tb.load()
    calls = []

    def spy(train, test):
        calls.append((set(train.airfoil), set(test.airfoil), len(train) + len(test)))
        return test.NF_CD.to_numpy(float)

    tb.cv_predict(d, spy)
    assert len(calls) == tb.N_FOLDS
    for tr, te, n in calls:
        assert not tr & te and n == len(d)
    assert set().union(*[te for _, te, _ in calls]) == set(d.airfoil)
