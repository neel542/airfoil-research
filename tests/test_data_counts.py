"""
Row counts the docs quote, checked against the CSVs they come from, and a
guard that the prose still quotes them.

test_claims.py pins statistics. These are the plain sample sizes, which were
typed into PAPER.md and README.md by hand: a reviewer changed 7,762 to 7,263
in a copy of PAPER.md and no test noticed. Here every count is derived from
its CSV, then (1) it must appear in the docs that quote it, and (2) no number
in a count context ("... points", "... measurements") may sit within 10% of
it without being equal to it or to another known count.
"""
import os
import re
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DOCS = ["PAPER.md", "README.md", "METHODS.md", "SUMMARY.md"]


def _csv(name):
    return pd.read_csv(os.path.join(DATA, name))


def _doc(name):
    return open(os.path.join(ROOT, name), encoding="utf-8").read()


def counts():
    """Every quoted sample size, computed from its source CSV."""
    ud, ul = _csv("uiuc_experimental.csv"), _csv("uiuc_experimental_lift.csv")
    pd_, pl = _csv("soartech8_experimental.csv"), _csv("soartech8_experimental_lift.csv")
    kept = pd_[pd_.config.isin(["clean", "tripped"])]
    xd = _csv("xfoil_decomposition.csv")
    uv = _csv("uiuc_neuralfoil_validation.csv")
    uclean = uv[(uv.config == "clean") & (uv.NF_mode == "free") & (uv.model == "large") & uv.fit_ok]
    return {
        "UIUC drag points": len(ud),
        "UIUC lift points": len(ul),
        "UIUC clean benchmark points": len(uclean),
        "Princeton drag points": len(pd_),
        "Princeton lift points": len(pl),
        "Princeton clean-or-tripped drag points": len(kept),
        "Princeton kept points with coordinates": int((kept.geom_source != "none").sum()),
        "Princeton clean drag points": int((kept.config == "clean").sum()),
        "Princeton clean points run": int(((kept.config == "clean") & (kept.geom_source != "none")).sum()),
        "Princeton tripped drag points": int((kept.config == "tripped").sum()),
        "clean validation points": len(xd),
        "XFoil-converged points": int(xd.xf_converged.sum()),
    }


# The numbers the docs quote today. A change here is a change to the paper.
QUOTED = {
    "UIUC drag points": 5441,
    "UIUC lift points": 21462,
    "UIUC clean benchmark points": 4428,
    "Princeton drag points": 7762,
    "Princeton lift points": 15565,
    "Princeton clean-or-tripped drag points": 6481,
    "Princeton kept points with coordinates": 6446,
    "Princeton clean drag points": 4737,
    "Princeton clean points run": 4702,
    "Princeton tripped drag points": 1744,
    "clean validation points": 9130,
    "XFoil-converged points": 8814,
}

# Which docs must quote each count verbatim (with a thousands comma).
WHERE = {
    "UIUC drag points": ["PAPER.md", "README.md", "METHODS.md"],
    "UIUC lift points": ["README.md", "METHODS.md"],
    "Princeton drag points": ["PAPER.md", "README.md"],
    "Princeton lift points": ["PAPER.md", "README.md"],
    "Princeton clean-or-tripped drag points": ["PAPER.md", "README.md"],
    "Princeton kept points with coordinates": ["PAPER.md", "README.md"],
    "Princeton clean drag points": ["PAPER.md", "README.md"],
    "Princeton tripped drag points": ["PAPER.md", "README.md", "METHODS.md"],
    "clean validation points": ["PAPER.md", "README.md", "METHODS.md", "SUMMARY.md"],
    "XFoil-converged points": ["PAPER.md", "README.md", "METHODS.md"],
}

# Other sample sizes the docs quote that are not derived here; listed so the
# near-miss guard does not flag them.
OTHER_KNOWN = {8211, 4216, 3995, 3742, 3151, 2629, 1241,
               21000}   # 21,000 is the rounded UIUC lift count, checked below


def test_counts_match_csvs():
    got = counts()
    wrong = {k: (got[k], v) for k, v in QUOTED.items() if got[k] != v}
    assert not wrong, f"CSV count vs quoted count: {wrong}"


@pytest.mark.parametrize("key", sorted(WHERE))
def test_docs_quote_the_count(key):
    s = f"{QUOTED[key]:,}"
    missing = [d for d in WHERE[key] if s not in _doc(d)]
    assert not missing, f"{key} ({s}) not quoted in {missing}"


def test_paper_rounds_uiuc_lift_points():
    # PAPER.md section 2.6 rounds this one: "21,000 lift-run points"
    m = re.search(r"([\d,]+) lift-run points", _doc("PAPER.md"))
    assert m and int(m.group(1).replace(",", "")) == round(QUOTED["UIUC lift points"], -3)


COUNT_CONTEXT = re.compile(
    r"(?<![\d.,])(\d{1,2},\d{3})(?![\d,])(?:\*\*)?\s+(?:[\w-]+\s+){0,3}?"
    r"(?:points|measurements|conditions|rows)\b")


def near_misses(name, text):
    known = set(QUOTED.values()) | OTHER_KNOWN
    bad = []
    for m in COUNT_CONTEXT.finditer(text):
        n = int(m.group(1).replace(",", ""))
        if n in known:
            continue
        for k in QUOTED.values():
            if abs(n - k) / k < 0.10:
                bad.append(f"{name}: {m.group(0)!r} is within 10% of {k:,}")
    return bad


def test_no_near_miss_counts_in_docs():
    bad = [b for d in DOCS for b in near_misses(d, _doc(d))]
    assert not bad, "\n".join(bad)


def test_guard_catches_the_reviewer_edit():
    # the edit that slipped through before: 7,762 -> 7,263 in PAPER.md
    paper = _doc("PAPER.md")
    assert paper.count("7,762") == 1
    edited = paper.replace("7,762", "7,263")
    assert near_misses("PAPER.md", edited)
    assert "7,762" not in edited          # and the verbatim check fails too
