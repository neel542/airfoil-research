"""
One shared way to find and drive the headless XFoil binary.

find_xfoil()  looks on PATH first, then at <repo>/.venv/bin/xfoil, and raises
              FileNotFoundError with the build instructions if neither exists.
write_dat()   writes coordinates as an XFoil .dat file.
run_sweep()   runs one viscous alpha sweep in a fresh XFoil process and parses
              the PACC polar file into a DataFrame.

A sweep that runs past its timeout is killed and whatever polar file it wrote
is still parsed, so a sweep that converged 6 of 9 angles reports those 6. Only
subprocess.TimeoutExpired is caught. A missing binary, a bad working directory
or any other error is raised to the caller.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_XFOIL = os.path.join(REPO, ".venv", "bin", "xfoil")
POLAR_COLUMNS = ["alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr"]


def find_xfoil():
    """Path to the xfoil binary: PATH first, then <repo>/.venv/bin/xfoil."""
    p = shutil.which("xfoil")
    if p:
        return p
    if os.path.isfile(VENV_XFOIL) and os.access(VENV_XFOIL, os.X_OK):
        return VENV_XFOIL
    raise FileNotFoundError(
        f"XFoil not found on PATH or at {VENV_XFOIL}. "
        "Build the headless binary first (see THIRD_PARTY_XFOIL.md).")


def write_dat(path, coords, name="airfoil"):
    """Write (x, y) coordinates as an XFoil .dat file with a name line."""
    with open(path, "w") as f:
        f.write(f"{name}\n")
        for x, y in coords:
            f.write(f"{x:.6f} {y:.6f}\n")


def parse_polar(path):
    """Parse an XFoil PACC polar file. Rows whose alpha, CL or CD is not a
    number (headers, separators) are skipped; other columns become NaN when
    missing or unreadable. Returns an empty frame if the file does not exist."""
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) < 5:
                    continue
                try:
                    head = [float(v) for v in p[:3]]
                except ValueError:
                    continue
                tail = []
                for v in p[3:len(POLAR_COLUMNS)]:
                    try:
                        tail.append(float(v))
                    except ValueError:
                        tail.append(np.nan)
                tail += [np.nan] * (len(POLAR_COLUMNS) - 3 - len(tail))
                rows.append(head + tail)
    return pd.DataFrame(rows, columns=POLAR_COLUMNS)


def run_sweep(workdir, Re, alphas, *, timeout, n_iter=300, n_crit=None,
              dat="af.dat", polar="polar.txt", alpha_fmt="{:.3f}", xfoil=None):
    """One viscous sweep in a fresh XFoil process, in the order given.

    workdir must already hold the airfoil file `dat`. Each angle warm-starts
    from the previous one. n_crit=None leaves XFoil's default (9) and sends no
    VPAR command. Returns a DataFrame with POLAR_COLUMNS, one row per converged
    angle; df.attrs["timed_out"] says whether the sweep was cut off."""
    xfoil = xfoil or find_xfoil()
    cmds = ["PLOP", "G F", "", f"LOAD {dat}", "PANE",
            "OPER", f"VISC {Re:.0f}", f"ITER {n_iter}"]
    if n_crit is not None:
        cmds += ["VPAR", f"N {n_crit}", ""]
    cmds += (["PACC", polar, ""]
             + [f"ALFA {alpha_fmt.format(a)}" for a in alphas]
             + ["PACC", "", "QUIT"])
    timed_out = False
    try:
        done = subprocess.run([xfoil], input="\n".join(cmds) + "\n",
                              capture_output=True, text=True, timeout=timeout, cwd=workdir)
    except subprocess.TimeoutExpired:
        timed_out = True   # a hung sweep is non-convergence; keep what it wrote
    df = parse_polar(os.path.join(workdir, polar))
    df.attrs["timed_out"] = timed_out
    if timed_out:
        print(f"    xfoil sweep at Re {Re:.0f} timed out after {timeout} s; "
              f"keeping {len(df)} converged points", file=sys.stderr)
    elif done.returncode and df.empty:   # otherwise a broken XFoil looks like a sweep where nothing converged
        print(f"    xfoil exited with code {done.returncode} at Re {Re:.0f} and wrote no points", file=sys.stderr)
    return df
