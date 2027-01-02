"""The printed rotor files are the files the predictions were made for.

data/printed_rotor_design.json records, for every STL in hardware/printed_rotor/,
its SHA-256, volume and solid mass. These tests check the committed files
against that record, check each file is a closed solid that a slicer will read
the same way every time, and check the two unit conversions the predictions
lean on: air density and viscosity on the day, and rpm to rad/s.
"""

import hashlib
import json
import os
import struct
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGN = os.path.join(ROOT, "data", "printed_rotor_design.json")
RHO_PETG = 1270.0


def _design():
    with open(DESIGN) as f:
        return json.load(f)


def _parts():
    return [(name, a) for name, a in _design()["articles"].items()]


def _read_stl(path):
    """Triangles of a binary STL as an (n, 3, 3) float64 array, in mm."""
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + 50 * n, "binary STL length does not match its triangle count"
    rec = np.frombuffer(data[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return rec["v"].astype(np.float64)


@pytest.mark.parametrize("name,art", _parts(), ids=[n for n, _ in _parts()])
def test_stl_hash_matches_record(name, art):
    path = os.path.join(ROOT, art["file"])
    with open(path, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == art["sha256"], (
            f"{art['file']} differs from the SHA-256 in data/printed_rotor_design.json")


@pytest.mark.parametrize("name,art", _parts(), ids=[n for n, _ in _parts()])
def test_stl_is_closed_oriented_and_matches_mass(name, art):
    tri = _read_stl(os.path.join(ROOT, art["file"]))
    assert len(tri) == art["triangles"]

    # weld vertices by exact coordinates, then every directed edge must appear
    # once and its reverse once: closed, two faces per edge, and the faces on
    # both sides of every edge wound the same way
    verts, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    assert np.all((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])), \
        "degenerate triangle"
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = e[:, 0] * len(verts) + e[:, 1]
    rev = e[:, 1] * len(verts) + e[:, 0]
    assert len(np.unique(key)) == len(key), "an edge is used twice in the same direction"
    assert np.array_equal(np.sort(key), np.sort(rev)), "an edge has no opposite face"

    # Euler characteristic gives the genus on record (the bore makes it 1)
    V, E, F = len(verts), len(e) // 2, len(f)
    assert (2 - (V - E + F)) // 2 == art["genus"]

    # signed volume: positive means the normals point out
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol_cm3 = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0 / 1e3
    assert vol_cm3 > 0, "faces wound inward"
    assert abs(vol_cm3 - art["volume_cm3"]) <= 0.006, (vol_cm3, art["volume_cm3"])
    assert abs(vol_cm3 * RHO_PETG / 1e3 - art["mass_g"]) <= 0.06, (vol_cm3, art["mass_g"])

    # bounding box on record, and nothing below the bed
    lo, hi = tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)
    assert lo[2] > -1e-3
    assert np.allclose(np.round(hi - lo, 1), art["size_mm"], atol=0.051)


def test_design_records_the_bore_of_the_files():
    d = _design()
    assert d["blade"]["bore_mm"] == 6.0
    assert d["blade"]["hub_height_mm"] == 12.0
    assert set(d["articles"]) == {"Z-4.6", "Z-3.6", "Z-2.6", "L+4.0", "HUB"}


@pytest.fixture(scope="module")
def pr():
    """printed_rotor, imported without leaving its air on rotor_uncertainty."""
    sys.path.insert(0, os.path.join(ROOT, "rotor"))
    import rotor_uncertainty as ru
    saved = ru.RHO, ru.NU
    import printed_rotor
    yield printed_rotor
    ru.RHO, ru.NU = saved


def test_air(pr):
    # ISA sea level: 15 C, 101.325 kPa gives 1.2250 kg/m^3 and 1.461e-5 m^2/s
    rho, nu = pr.air(15.0, 101.325)
    assert rho == pytest.approx(1.2250, abs=2e-4)
    assert nu == pytest.approx(1.4607e-5, rel=2e-3)
    # density goes as pressure over temperature
    rho2, _ = pr.air(15.0, 2 * 101.325)
    assert rho2 == pytest.approx(2 * rho, rel=1e-12)
    # the day the predictions are referenced to, as recorded
    d = _design()["air"]
    rho_d, nu_d = pr.air(d["T_C"], d["p_kPa"])
    assert (d["T_C"], d["p_kPa"]) == (28.0, 99.2)
    assert rho_d == pytest.approx(d["rho"], rel=1e-12)
    assert nu_d == pytest.approx(d["nu"], rel=1e-12)
    assert rho_d == pytest.approx(1.1475, abs=1e-4)


def test_rpm_to_rad_per_s(pr):
    rot = pr.make_rotor(object(), 0.0, 6000)
    assert rot.omega == pytest.approx(6000 * 2 * np.pi / 60, rel=1e-15)
    assert rot.omega == pytest.approx(628.3185307, rel=1e-9)
    rot = pr.make_rotor(object(), 0.0, 60)
    assert rot.omega == pytest.approx(2 * np.pi, rel=1e-15)
