"""
How much does the 17-number shape description change the E387? XFoil on the published coordinates against XFoil on
the fitted ones, same angles, same settings. Gives the sentence in PAPER section 2.6 and in the README.

Needs  : the XFoil binary (THIRD_PARTY_XFOIL.md)
Output : data/e387_fit_check.csv
Run    : python benchmark/e387_fit_check.py   (a few seconds)
"""
import os
import tempfile

import aerosandbox as asb
import numpy as np
import pandas as pd

from xfoil_runner import REPO, run_sweep, write_dat

ANGLES = np.arange(0, 9.01, 0.5)


def polar(coordinates, Re):
    with tempfile.TemporaryDirectory() as d:
        write_dat(os.path.join(d, "af.dat"), coordinates)
        return run_sweep(d, Re, ANGLES, timeout=60).set_index("alpha")[["CL", "CD"]]


def main():
    drawn = asb.Airfoil("e387")
    rows = []
    for Re in (100e3, 200e3, 300e3, 350e3, 460e3):
        p = polar(drawn.coordinates, Re).join(polar(drawn.to_kulfan_airfoil().coordinates, Re), rsuffix="_fit", how="inner")
        rows.append((int(Re), len(p), 100 * (p.CL_fit / p.CL - 1).abs().mean(), 100 * (p.CD_fit / p.CD - 1).abs().mean()))
    t = pd.DataFrame(rows, columns="Re angles mean_abs_dCL_pct mean_abs_dCD_pct".split())
    t.to_csv(os.path.join(REPO, "data", "e387_fit_check.csv"), index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
