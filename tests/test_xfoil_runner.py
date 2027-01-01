"""benchmark/xfoil_runner.py: finding the binary, keeping partial polars on a
timeout, letting real errors through, and one real XFoil point."""
import os
import stat
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmark"))
import xfoil_runner as xr  # noqa: E402

POLAR_TEXT = """\
 XFOIL         Version 6.99

 Calculated polar for: fake

 1 1 Reynolds number fixed          Mach number fixed

 xtrf =   1.000 (top)        1.000 (bottom)
 Mach =   0.000     Re =     0.200 e 6     Ncrit =   9.000

  alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr
 ------ -------- --------- --------- -------- -------- --------
  0.000   0.0000   0.01000   0.00400   0.0000   0.6000   0.6000
  1.000   0.1100   0.01020   0.00420  -0.0010   0.5500   0.6500
  2.000   0.2200   0.01050   0.00450  -0.0020   0.5000   0.7000
"""


def _fake_xfoil(tmp_path, body, name="fake_xfoil"):
    """An executable stand-in for xfoil that runs `body` as Python. A shell
    wrapper, because the venv path has a space and a shebang cannot quote it."""
    py = tmp_path / f"{name}_body.py"
    py.write_text(body + "\n")
    p = tmp_path / name
    p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{py}"\n')
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def test_find_xfoil_prefers_path(tmp_path, monkeypatch):
    _fake_xfoil(tmp_path, "pass", name="xfoil")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert xr.find_xfoil() == str(tmp_path / "xfoil")


def test_find_xfoil_falls_back_to_venv(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))          # nothing called xfoil here
    venv = _fake_xfoil(tmp_path, "pass")
    monkeypatch.setattr(xr, "VENV_XFOIL", venv)
    assert xr.find_xfoil() == venv


def test_find_xfoil_missing_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(xr, "VENV_XFOIL", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="THIRD_PARTY_XFOIL"):
        xr.find_xfoil()


def test_timeout_keeps_partial_rows(tmp_path):
    """A sweep that writes three converged points and then hangs is cut off
    by the timeout, and the three points are kept."""
    body = ("import time, sys\n"
            "sys.stdin.read()\n"
            f"open('polar.txt', 'w').write({POLAR_TEXT!r})\n"
            "time.sleep(30)")
    fake = _fake_xfoil(tmp_path, body)
    work = tmp_path / "work"
    work.mkdir()
    df = xr.run_sweep(str(work), 200e3, [0, 1, 2, 3, 4], timeout=3, xfoil=fake)
    assert df.attrs["timed_out"]
    assert df.alpha.tolist() == [0.0, 1.0, 2.0]
    assert np.allclose(df.CD, [0.01, 0.0102, 0.0105])
    assert np.allclose(df.Top_Xtr, [0.6, 0.55, 0.5])


def test_real_errors_surface(tmp_path):
    with pytest.raises(FileNotFoundError):
        xr.run_sweep(str(tmp_path), 200e3, [0], timeout=5,
                     xfoil=str(tmp_path / "no_such_binary"))
    fake = _fake_xfoil(tmp_path, "pass")
    with pytest.raises((FileNotFoundError, NotADirectoryError)):
        xr.run_sweep(str(tmp_path / "missing_dir"), 200e3, [0], timeout=5, xfoil=fake)


def test_broken_xfoil_is_reported(tmp_path, capsys):
    """A binary that fails must not pass for a sweep where nothing converged."""
    fake = _fake_xfoil(tmp_path, "raise SystemExit(1)")
    assert xr.run_sweep(str(tmp_path), 200e3, [0], timeout=5, xfoil=fake).empty
    assert "exited with code 1" in capsys.readouterr().err


def test_parse_polar_skips_headers(tmp_path):
    p = tmp_path / "polar.txt"
    p.write_text(POLAR_TEXT)
    df = xr.parse_polar(str(p))
    assert list(df.columns) == xr.POLAR_COLUMNS and len(df) == 3
    assert xr.parse_polar(str(tmp_path / "absent.txt")).empty


def test_real_xfoil_naca0012():
    """Real viscous points: NACA 0012, Re = 1e6, n_crit 9. The commonly quoted
    XFoil value is CD = 0.0054 at alpha 0 (measured about 0.0055); this build
    gives CD 0.00540 at 0 deg and CL 0.428, CD 0.00729 at 4 deg."""
    try:
        exe = xr.find_xfoil()
    except FileNotFoundError:
        pytest.skip("no xfoil binary")
    import aerosandbox as asb
    import tempfile
    coords = asb.Airfoil("naca0012").repanel(n_points_per_side=80).coordinates
    with tempfile.TemporaryDirectory() as d:
        xr.write_dat(os.path.join(d, "af.dat"), coords, "naca0012")
        df = xr.run_sweep(d, 1e6, [0, 2, 4], timeout=60, xfoil=exe)
    assert not df.attrs["timed_out"]
    r0, r4 = df[np.isclose(df.alpha, 0.0)], df[np.isclose(df.alpha, 4.0)]
    assert len(r0) == 1 and len(r4) == 1, df
    assert abs(r0.CL.iloc[0]) < 1e-3
    assert abs(r0.CD.iloc[0] - 0.0054) < 0.0003
    assert abs(r4.CL.iloc[0] - 0.428) < 0.01
    assert abs(r4.CD.iloc[0] - 0.0073) < 0.0004
