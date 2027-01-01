"""
The string parsing behind both wind-tunnel tables: trip positions, the
clean / tripped / other split, and the Princeton model and family keys.
Each case is a real header or label from the archive, picked because it
goes down a branch that has gone wrong once or could.
"""
import importlib.util
import math
import os
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "benchmark", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


uiuc = _load("uiuc_lsat_parse")
st8 = _load("soartech8_parse")


def _same(a, b):
    return all((math.isnan(x) and math.isnan(y)) or abs(x - y) < 1e-12 for x, y in zip(a, b))


# ── UIUC trip positions ─────────────────────────────────────────────────────
# The six single-surface aft trips that were once counted as both-surface:
# the upper position must parse and the lower must stay NaN, not 1.0.
SINGLE_SURFACE = [
    ("7075AT1.DRG", 'plain trip @ x/c = 68% (h/c = 0.17%; w/c = 2.0%)', 0.68),
    ("7075AT2.DRG", 'Zig-Zag trip type "D" @ x/c = 68% (h/c = 0.25%)', 0.68),
    ("7075AT3.DRG", 'Zig-Zag trip type "D" @ x/c = 68% (h/c = 0.39%)', 0.68),
    ("7075BT2.DRG", 'Zig-Zag trip type "D" @ x/c = 68% (h/c = 0.25%)', 0.68),
    ("S7075A0T.DRG", 'flap = 0 degs: Zig-Zag trip type "E" @ x/c = 58.3% (h = 0.017")', 0.583),
    ("SD8020T2.DRG", 'Zig-Zag trip type "B" @ x/c = 25% (h/c = 0.32%)', 0.25),
]


@pytest.mark.parametrize("file,comment,xu", SINGLE_SURFACE)
def test_uiuc_single_surface_trip(file, comment, xu):
    assert uiuc.classify(comment) == "tripped"
    up, lo = uiuc.trip_locations(comment)
    assert abs(up - xu) < 1e-12 and math.isnan(lo), f"{file}: {(up, lo)}"


@pytest.mark.parametrize("comment", [
    "'u.s.t. located at 2% chord, l.s.t. located at 5% chord'",           # Vol 4
    'Zigzag trip Type C (h = 0.023") @ 2% u.s. & 5% l.s.',               # Vol 3, number first
    'Zig-Zag trip type "C" @ u.s. x/c = 2% & l.s. x/c = 5% (h = 0.023")',  # Vol 3, surface first
    'flap = 0 degs; Zig-Zag trip type "C" @ u.s. x/c=2% & l.s. x/c=5% (h = 0.023")',
])
def test_uiuc_both_surface_trip(comment):
    assert _same(uiuc.trip_locations(comment), (0.02, 0.05))


def test_uiuc_trip_note_about_cm_does_not_move_the_trip():
    c = 'Zigzag trip Type C (h = 0.023") @ 2% u.s. & 5% l.s. (Cm @ 500,000 is incorrect)'
    assert uiuc.classify(c) == "tripped" and _same(uiuc.trip_locations(c), (0.02, 0.05))


def test_uiuc_leading_edge_tape():
    c = 'LE tape 0.0065" thick from 5% l.s. to 5% u.s.'
    assert uiuc.classify(c) == "tripped" and _same(uiuc.trip_locations(c), (0.05, 0.05))


# ── UIUC configuration split ────────────────────────────────────────────────
@pytest.mark.parametrize("comment,cfg", [
    ("clean", "clean"),
    ("'clean'", "clean"),
    ("clean (used for validating UIUC data against LTPT data)", "clean"),
    ("flap = 0 degs", "clean"),
    ("obechi surface: flap = 0 degs", "clean"),
    ("clean; open bay", "other"),                       # non-standard model
    ("with upper surface covering", "other"),
    ('Re = 300,000: clean & plain trip (h = 0.006") @ x/c = 5%, 15%, 25%, 35%, 45%', "other"),  # mixed file
])
def test_uiuc_classify(comment, cfg):
    assert uiuc.classify(comment) == cfg


def test_uiuc_block_row_count_is_read(tmp_path):
    # the parser keeps the file's own row count so a dropped row is caught
    f = tmp_path / "X.DRG"
    f.write_text("Airfoil: X\nBuilder: Y\nComment: clean\n\n"
                 "Average Reynolds #:\n 100000 \nNumber of angles of attack:\n 3 \n"
                 " alpha /   Cl   /  Cd\n 0.0 0.1 0.010\n 1.0 0.2 0.011\n"
                 "Tabulated from data in file A.DAT\n")
    hdr, blocks = uiuc.parse_polar(str(f))
    assert hdr["comment"] == "clean"
    assert blocks[0]["n_declared"] == 3 and len(blocks[0]["rows"]) == 2


# ── Princeton labels ────────────────────────────────────────────────────────
@pytest.mark.parametrize("label,key,fam", [
    ("E387A UST .020, .125, 20%", "E387A", "E387"),
    ("E214C F0, UST .020, .125, 20%", "E214C F0", "E214"),
    ("SD7032C F0", "SD7032C F0", "SD7032"),
    ("HQ2/9A LST .020, .125, 50%", "HQ2/9A", "HQ2/9"),
    ("FX63-137B", "FX63-137B", "FX63-137"),
    ("FX63-137", "FX63-137", "FX63-137"),            # the lift label with no model letter
    ("S2055 REPEAT", "S2055 REPEAT", "S2055"),
    ("SD6080 THICK T.E.", "SD6080 THICK T.E.", "SD6080 THICK T.E."),
    ("E193 MODIFIED", "E193 MODIFIED", "E193 MODIFIED"),
    ("NACA 6409", "NACA 6409", "NACA 6409"),
    ("MILEY BUMP SHOT TRIP 31%", "MILEY", "MILEY"),
    ("FLAT PLATE", "FLAT PLATE", "FLAT PLATE"),
])
def test_princeton_model_key_and_family(label, key, fam):
    assert st8.model_key(label) == key
    assert st8.family(key) == fam


@pytest.mark.parametrize("label,cfg", [
    ("E387A UST .020, .125, 20%", "tripped"),
    ("MILEY BUMP SHOT TRIP 31%", "tripped"),
    ("S2048 LST 60% UST 63% (.020, .125)", "tripped"),
    ("MILEY UST AT 200k", "other"),          # trip on some Re only: mixed block
    ("S4061B TWO UST AT 150k AND 300k", "other"),
    ("SD7090 VARIOUS TRIPS", "other"),
    ("E387A HIGH TURBULENCE", "other"),
    ("HQ2/9B BLOWING TYPE B, 50%", "other"),
    ("E374B THICK T.E.", "other"),           # no measured geometry for the thick edge
    ("SD6080 THICK T.E.", "clean"),          # this one has a measured block
    ("E214C NF3", "flap"),
    ("S2091B GFA", "flap"),
    ("E214C F0", "clean"),
    ("SD7003 REPEAT", "clean"),
])
def test_princeton_classify(label, cfg):
    assert st8.classify(label) == cfg


@pytest.mark.parametrize("label,xtr", [
    ("E387A UST .020, .125, 20%", (0.20, float("nan"))),
    ("HQ2/9A LST .020, .125, 50%", (float("nan"), 0.50)),     # lower surface only
    ("S2048 LST 60% UST 63% (.020, .125)", (0.63, 0.60)),
    ("MILEY BUMP SHOT TRIP 31%", (0.31, float("nan"))),
])
def test_princeton_trip_locations(label, xtr):
    assert _same(st8.trip_locations(label), xtr)


def test_princeton_short_row_count_fails(tmp_path):
    # a block that declares 2 rows but holds 3 must stop the parser
    f = tmp_path / "ALL.PD"
    f.write_text("Airfoil  X\nBuilder  Y\n1\n60000.\n2\n0.1 0.02 0.0\n0.2 0.02 1.0\n"
                 "0.3 0.03 2.0\nData file name PDX\nFig. 1\n")
    with pytest.raises(ValueError):
        st8.parse_all_pd(str(f))
    f.write_text("Airfoil  X\nBuilder  Y\n1\n60000.\n3\n0.1 0.02 0.0\n0.2 0.02 1.0\n"
                 "0.3 0.03 2.0\nData file name PDX\nFig. 1\n")
    df, n = st8.parse_all_pd(str(f))
    assert n == 1 and len(df) == 3
