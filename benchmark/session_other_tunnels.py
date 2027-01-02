"""
Plan session-2027-01-01, entry 8: does the nose rule hold in tunnels other than Illinois and Princeton?

data/session_other_tunnels.csv lists every published up-and-back stall test an AI agent could find in a limited search
(Re 30,000 to 1,000,000, clean, two-dimensional), collected without knowing the rule. Nose heights were added
afterwards from published shapes with the locked formula; eight DU airfoils have no public shape that I found and are
not scored. An airfoil has a loop if any source shows one.

Run : python benchmark/session_other_tunnels.py
"""
import os

import pandas as pd
from scipy.stats import fisher_exact

from session_stuck_in_stall import GROUPS, group

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def verdict(rows, name):
    a = rows.groupby("airfoil").agg(nose=("nose", "first"), loop=("loop", lambda v: (v != "no").any()))
    a["group"] = pd.Categorical(group(a.nose), GROUPS)
    n = a.groupby("group", observed=False).loop.agg(["sum", "size"])
    b, rest = n.loc["blunt"], n.loc[["sharp", "middle"]].sum()
    p = fisher_exact([[b["sum"], b["size"] - b["sum"]], [rest["sum"], rest["size"] - rest["sum"]]], "greater")[1]
    print(f"\n{name}: {len(a)} airfoils; with a loop / tested:", {g: f"{r['sum']}/{r['size']}" for g, r in n.iterrows()})
    sharp = n.loc["sharp"]
    print("  8a", "not testable" if sharp["size"] < 3 else "PASS" if sharp["sum"] == 0 else "FAIL",
          "| 8b", "PASS" if b["sum"] > b["size"] / 2 else "FAIL", f"| 8c {'PASS' if p < 0.05 else 'FAIL'} (p {p:.3f})")
    return a


if __name__ == "__main__":
    d = pd.read_csv(os.path.join(DATA, "session_other_tunnels.csv"))
    print("no public shape, not scored:", ", ".join(d[d.nose.isna()].airfoil))
    d = d[d.nose.notna()]
    print(verdict(d, "As the rules were written").sort_values("nose").to_string())
    verdict(d[d.kind != "deep stall"], "Afterwards: without the loops well past maximum lift")
    verdict(d[(d.kind != "deep stall") & (d.evidence == "full text")], "Afterwards: also without the sources read only as abstracts")
