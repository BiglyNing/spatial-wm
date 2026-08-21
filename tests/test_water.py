"""
Gate G1 -- coastline calibration (§2.2 of IMPLEMENTATION.md).

Every downstream number is conditioned on the water mask being right, and a wrong mask
produces perfectly plausible-looking labels. These are the proposal's stated calibration
points; if they come out wildly different, the densification, the antimeridian split, or
the degree->km conversion is wrong.

    pytest tests/test_water.py -v          (or: python tests/test_water.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.geo import WaterMask, densify_great_circle, geodesic_length_km, split_antimeridian  # noqa: E402

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"


@pytest.fixture(scope="module")
def water() -> WaterMask:
    return WaterMask.load_or_build(RAW, CACHE, resolution="50m")


# (name, (lat1, lon1), (lat2, lon2), expected_km, tolerance_km)
#
# The proposal's §3.3 figures -- Gibraltar 14, Oresund 4, Dover 34, Bering 82 -- are
# *narrowest-point* strait widths, so these endpoints are the capes that define the
# narrows, not the nearby cities. (Copenhagen->Malmo is a 23 km wet crossing; the 4 km
# Oresund figure is Helsingor->Helsingborg, 60 km further north.) Tolerances are
# generous because a 1:50m coastline generalizes headlands by several km.
STRAITS = [
    ("Oresund   Helsingor->Helsingborg", (56.0361, 12.6136), (56.0465, 12.6945),  4.0,  4.0),
    ("Gibraltar Marroqui->Cires",        (36.0016, -5.6094), (35.9186, -5.4483), 14.0,  8.0),
    ("Dover     S.Foreland->Gris-Nez",   (51.1400,  1.3717), (50.8703,  1.5808), 34.0, 12.0),
    ("Bering    Dezhnev->Pr.of.Wales",   (66.0800, -169.65), (65.5900, -168.09), 82.0, 20.0),
]


@pytest.mark.parametrize("name,a,b,expected,tol", STRAITS,
                         ids=[s[0].split()[0] for s in STRAITS])
def test_strait_widths(water, name, a, b, expected, tol):
    """Named straits must come out near their real widths."""
    got = water.wet_km(a[0], a[1], b[0], b[1])
    assert abs(got - expected) <= tol, f"{name}: got {got:.1f} km, expected ~{expected}"


def test_land_pair_is_dry(water):
    """Kansas City -> Denver crosses no water at all."""
    assert water.wet_km(39.0997, -94.5786, 39.7392, -104.9903) == pytest.approx(0.0, abs=1e-6)


def test_ocean_pair_is_very_wet(water):
    """Lisbon -> New York is thousands of wet km -- far beyond any usable W."""
    assert water.wet_km(38.7223, -9.1393, 40.7128, -74.0060) > 4000


def test_panama_isthmus_survives(water):
    """
    The isthmus must not be washed away at 1:50m: Panama City -> Colon has to stay
    traversable at W=50, or the Americas split into two components and every
    North/South American detour statistic is wrong.
    """
    assert water.wet_km(8.9824, -79.5199, 9.3592, -79.9014) < 50.0


def test_antimeridian_not_the_long_way(water):
    """
    Nadi (Fiji, 177.4E) -> Apia (Samoa, 171.8W) is ~1150 km across open ocean.
    Without the antimeridian split this reads as a trip most of the way round Earth.
    """
    wet = water.wet_km(-17.7765, 177.4356, -13.8333, -171.7667)
    assert 800 < wet < 1600, f"got {wet:.0f} km -- antimeridian split is broken"


def test_densify_unwraps_longitude():
    """Densified longitudes stay monotone across the dateline (no 360-degree jumps)."""
    pts = densify_great_circle(177.4356, -17.7765, -171.7667, -13.8333, 25.0)
    assert abs(pts[:, 0].max() - pts[:, 0].min()) < 180


def test_split_antimeridian_preserves_length():
    """Splitting must not change the geodesic length of the path."""
    pts = densify_great_circle(177.4356, -17.7765, -171.7667, -13.8333, 25.0)
    whole = geodesic_length_km(pts)
    parts = sum(geodesic_length_km(s) for s in split_antimeridian(pts))
    assert parts == pytest.approx(whole, rel=1e-3)


def test_profile_max_never_exceeds_sum(water):
    """The longest single crossing is bounded above by the cumulative length."""
    for a, b, _, _, _ in [(s[1], s[2], 0, 0, 0) for s in STRAITS]:
        total, longest = water.wet_profile(a[0], a[1], b[0], b[1])
        assert longest <= total + 1e-9
        assert longest > 0 if total > 0 else longest == 0


def test_single_strait_has_sum_equal_to_max(water):
    """
    Gibraltar is one crossing, so the two rules must agree there. This is what makes
    the max rule a *relaxation* of the sum rule rather than a different geography: for
    any edge crossing water once, nothing changes.
    """
    total, longest = water.wet_profile(36.0016, -5.6094, 35.9186, -5.4483)
    assert longest == pytest.approx(total, rel=1e-6)


def test_grazing_route_is_penalized_only_by_sum(water):
    """
    Vancouver -> Seattle threads the Strait of Georgia and Puget Sound: four separate
    crossings totalling ~113 km, the longest ~42 km. The cumulative rule rejects this
    edge at W=50 and the max rule admits it, which is the entire distinction between
    them and the mechanism the corpus regeneration tests.
    """
    pieces = water.wet_pieces_km(49.2827, -123.1207, 47.6062, -122.3321)
    assert len(pieces) >= 3, f"expected several separate crossings, got {pieces}"
    assert sum(pieces) > 50.0 > max(pieces)


def test_dry_pair_has_no_pieces(water):
    assert water.wet_pieces_km(39.0997, -94.5786, 39.7392, -104.9903) == []
    assert water.wet_profile(39.0997, -94.5786, 39.7392, -104.9903) == (0.0, 0.0)


def test_symmetry(water):
    """wet_km must be symmetric -- the cache stores only i<j and relies on it."""
    fwd = water.wet_km(36.0128, -5.6065, 35.7595, -5.8340)
    rev = water.wet_km(35.7595, -5.8340, 36.0128, -5.6065)
    assert fwd == pytest.approx(rev, rel=0.02, abs=0.5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--no-header"]))
