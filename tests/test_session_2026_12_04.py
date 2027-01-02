"""Small self-checks for the plan/session-2026-12-04.md scripts."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark"))
from session_ltpt_mack_ncrit import mack
from session_matched_cl import matched_alpha
from session_ncrit_re import interp_cd, GRID


def test_mack_reproduces_the_papers_numbers():
    assert abs(mack(0.070) - 9.0) < 0.05
    assert abs(mack(0.161) - 7.0) < 0.05


def test_matched_alpha_inverts_a_known_curve_and_flags_out_of_range():
    a = np.arange(-12, 20.01, 0.05)
    cl = 0.11 * a
    cl[a > 12] = 0.11 * 12 - 0.05 * (a[a > 12] - 12)   # stalled: falls after 12 degrees
    out = matched_alpha(a, cl, np.array([0.0, 0.55, 1.2, 1.5]))
    assert np.allclose(out[:3], [0.0, 5.0, 1.2 / 0.11], atol=0.06)
    assert np.isnan(out[3])   # above CLmax (1.32)


def test_n_crit_interpolation_is_exact_on_grid_and_between():
    cd = np.exp(np.linspace(-4, -3, len(GRID)))[None, :]
    assert abs(interp_cd(cd * 0 + np.log(cd), np.array([GRID[4]]))[0] - cd[0, 4]) < 1e-12
    mid = interp_cd(np.log(cd), np.array([(GRID[4] + GRID[5]) / 2]))[0]
    assert cd[0, 4] < mid < cd[0, 5]
