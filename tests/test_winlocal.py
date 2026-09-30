"""
The window-referenced (`winlocal`) length cap, and the §26h operating point it defines.

Two kinds of test live here:

  * unit tests of the cap itself -- cheap, synthetic, no data dependency;
  * one end-to-end test that runs `scripts/build_dataset.py` at the selected operating
    point and asserts it reproduces the numbers the point was *selected on* (§26h:
    77.86% ± 0.39% acceptance, 494 km p95 hop). That test is the reason the cap was
    ported into `EdgeRules` at all: the sweep harnesses (`scripts/vocab_grid.py`,
    `scripts/sweep_nr.py`) could already produce those numbers, and the production
    generator could not, so the two could drift without anything noticing.

The end-to-end test needs the pop≥50k water-aware frame, the warm water cache and the
window-scale table; it skips rather than fails when they are absent.

    pytest tests/test_winlocal.py -v
    pytest tests/test_winlocal.py -v -m "not slow"     # unit tests only
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.generate import GenConfig, WindowScales  # noqa: E402
from swm.graph import (EdgeRules, build_subset_graph, cap_matrix,  # noqa: E402
                       candidate_mask, knn_union_mask, median_nn_distance,
                       reduce_pair, window_scale)

CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"
FRAME = CACHE / "cities_cities15000_wdedup_pop50000.parquet"
WINSTEM = RUNS / "aug21" / "win_pop50k_r3000_c4"
WETDB = CACHE / "wet_50m.sqlite"


# ---------------------------------------------------------------------------
# the cap itself
# ---------------------------------------------------------------------------

def test_reduce_pair_matches_its_definition():
    s = np.array([1.0, 4.0, 9.0])
    assert np.allclose(reduce_pair(s, "max"), np.maximum(s[:, None], s[None, :]))
    assert np.allclose(reduce_pair(s, "min"), np.minimum(s[:, None], s[None, :]))
    assert np.allclose(reduce_pair(s, "arith"), 0.5 * (s[:, None] + s[None, :]))
    assert np.allclose(reduce_pair(s, "geo"), np.sqrt(np.outer(s, s)))
    for f in ("max", "min", "arith", "geo"):
        m = reduce_pair(s, f)
        assert np.allclose(m, m.T), f"{f} is not symmetric"


def test_reduce_pair_rejects_unknown_reduction():
    with pytest.raises(ValueError):
        reduce_pair(np.ones(3), "median")


def test_edge_rules_validates_cap_fields():
    with pytest.raises(ValueError):
        EdgeRules(cap_mode="window")
    with pytest.raises(ValueError):
        EdgeRules(cap_mode="winlocal", cap_f="mean")
    with pytest.raises(ValueError):
        EdgeRules(cap_mode="winlocal", cap_c=0)


def test_from_meta_defaults_old_corpora_to_the_median_cap():
    """Shard metadata predating the window cap must not be re-capped (§19)."""
    r = EdgeRules.from_meta({"k": 6, "alpha": 3.0, "w_km": 50.0})
    assert r.cap_mode == "median"
    assert r.water_rule == "sum"      # the pre-existing guarantee, still held


def test_as_dict_round_trips_through_from_meta():
    r = EdgeRules(k=6, alpha=19.02, w_km=50.0, water_rule="max",
                  cap_mode="winlocal", cap_c=4, cap_f="max")
    assert EdgeRules.from_meta(r.as_dict()) == r


def test_winlocal_requires_window_scales_and_median_refuses_them():
    gc = np.zeros((4, 4))
    with pytest.raises(ValueError, match="s_win"):
        cap_matrix(gc, EdgeRules(cap_mode="winlocal"), 1.0, None)
    # and the reverse: silently ignoring a supplied s_win is the dangerous direction
    latlon = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="does not use it"):
        build_subset_graph(np.arange(4), latlon, lambda i, j: (0.0, 0.0),
                           EdgeRules(cap_mode="median"), s_win=np.ones(4))


def test_cap_matrix_is_linear_in_alpha():
    """The calibration solves alpha from one pass; that is only valid if this holds."""
    rng = np.random.default_rng(0)
    gc = np.zeros((6, 6))
    s = rng.uniform(10, 100, 6)
    base = cap_matrix(gc, EdgeRules(cap_mode="winlocal", alpha=1.0), 1.0, s)
    for a in (0.5, 3.0, 19.0247):
        got = cap_matrix(gc, EdgeRules(cap_mode="winlocal", alpha=a), 1.0, s)
        assert np.allclose(got, a * base)


def test_median_mode_ignores_the_subset_scale_argument():
    gc = np.zeros((3, 3))
    r = EdgeRules(cap_mode="median", alpha=3.0)
    assert np.allclose(cap_matrix(gc, r, 100.0), 300.0)


def test_window_scale_drops_self_and_measures_the_pool_not_the_subset():
    """
    s_i is the mean distance to the c nearest *pool* members, self excluded.

    Four cities on a line 1 degree apart. Querying the pool with the subset included
    returns self at distance 0 first; if that were kept, s would be halved at c=1.
    """
    deg = np.deg2rad(np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]]))
    s = window_scale(deg, deg[:1], c=1)
    one_deg_km = 6371.0088 * np.deg2rad(1.0)
    assert np.isclose(s[0], one_deg_km, rtol=1e-3), s


def test_winlocal_cap_does_not_move_with_n():
    """
    The property the whole cap mode exists for (§21b): the median cap tightens as the
    subset grows because its reference is the subset; the window cap does not, because
    its reference is the pool.
    """
    rng = np.random.default_rng(7)
    pool_deg = rng.uniform(-5, 5, size=(400, 2))
    pool_rad = np.deg2rad(pool_deg)
    rules_w = EdgeRules(cap_mode="winlocal", alpha=3.0, cap_c=4, cap_f="max")
    rules_m = EdgeRules(cap_mode="median", alpha=3.0)

    caps_w, caps_m = [], []
    for n in (25, 50, 100, 200):
        rows = rng.choice(len(pool_deg), size=n, replace=False)
        g = build_subset_graph(rows, pool_deg[rows], lambda i, j: (0.0, 0.0),
                               rules_w, s_win=window_scale(pool_rad, pool_rad[rows], 4))
        caps_w.append(g.realized_cap_km)
        gm = build_subset_graph(rows, pool_deg[rows], lambda i, j: (0.0, 0.0), rules_m)
        caps_m.append(gm.realized_cap_km)

    swing_w = max(caps_w) / min(caps_w)
    swing_m = max(caps_m) / min(caps_m)
    assert swing_w < 1.25, f"window cap moved {swing_w:.2f}x with n: {caps_w}"
    assert swing_m > 2.0, f"median cap should track n but moved only {swing_m:.2f}x"


def test_gen_config_separates_the_window_floor_from_the_subset_size():
    """
    §28a. At fixed n these are different quantities and conflating them drops the
    sparsest windows instead of drawing smaller subsets from them.
    """
    assert GenConfig(n_min=250, n_max=250).min_pool == 250      # default: back-compat
    assert GenConfig(n_min=250, n_max=250, pool_min=20).min_pool == 20
    assert GenConfig(n_min=250, n_max=250, pool_min=20).as_dict()["min_pool"] == 20


# ---------------------------------------------------------------------------
# equivalence with the sweep harnesses
# ---------------------------------------------------------------------------

requires_frame = pytest.mark.skipif(
    not (FRAME.exists() and Path(str(WINSTEM) + ".pool.npy").exists()),
    reason="pop>=50k water-aware frame / window-scale table not present")


@requires_frame
def test_port_is_identical_to_the_sweep_harness_cap():
    """
    `swm.graph`'s cap must agree with `scripts/sweep_nr.py`'s, edge for edge, on real
    geometry -- not merely in distribution. The harnesses are where §26h's numbers
    come from, so a port that differed anywhere would invalidate the operating point
    rather than reproduce it.
    """
    import pandas as pd
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM

    df = pd.read_parquet(FRAME)
    llr = _radians_latlon(df)
    latlon = df[["lat", "lon"]].to_numpy(np.float64)
    pool_arr = np.load(str(WINSTEM) + ".pool.npy", mmap_mode="r")
    off = np.load(str(WINSTEM) + ".offset.npy")

    rules = EdgeRules(k=6, alpha=19.0247, w_km=50.0, cap_mode="winlocal",
                      cap_c=4, cap_f="max")
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(60):
        c = int(rng.integers(len(off) - 1))
        pool = np.asarray(pool_arr[off[c]:off[c + 1]])
        if len(pool) < 60:
            continue
        rows = np.sort(rng.choice(pool, size=60, replace=False))

        # sweep_nr.py's s_window, verbatim
        tree = BallTree(llr[pool], metric="haversine")
        d, _ = tree.query(llr[rows], k=min(rules.cap_c + 1, len(pool)))
        s_ref = d[:, 1:].mean(axis=1) * EARTH_R_KM

        s_new = window_scale(llr[pool], llr[rows], rules.cap_c)
        assert np.allclose(s_new, s_ref, rtol=0, atol=1e-9)

        from swm.geo import pairwise_haversine_km
        gc = pairwise_haversine_km(latlon[rows])
        med = median_nn_distance(gc)
        cap_ref = rules.alpha * np.maximum(s_ref[:, None], s_ref[None, :])
        assert np.array_equal(cap_matrix(gc, rules, med, s_ref), cap_ref)

        local = knn_union_mask(gc, rules.k)
        np.fill_diagonal(local, False)
        cand_ref = local & (gc <= cap_ref)
        np.fill_diagonal(cand_ref, False)
        cand_ref &= cand_ref.T
        assert np.array_equal(candidate_mask(gc, rules, med, s_ref), cand_ref)
        checked += 1
    assert checked >= 20, f"only {checked} usable windows sampled"


@requires_frame
def test_window_scale_table_matches_a_fresh_recompute():
    from swm.cities import CityIndex
    index = CityIndex.load(FRAME)
    ws = WindowScales.load(WINSTEM, radius_km=3000.0, cap_c=4)
    rng = np.random.default_rng(3)
    ws.verify(index.latlon_rad, rng.integers(ws.n_centres, size=12))


@requires_frame
def test_window_scale_table_verify_catches_the_wrong_c():
    """`verify` is the only check that the table is the one the rules asked for."""
    from swm.cities import CityIndex
    index = CityIndex.load(FRAME)
    ws = WindowScales.load(WINSTEM, radius_km=3000.0, cap_c=6)   # table is c=4
    with pytest.raises(ValueError, match="disagrees"):
        ws.verify(index.latlon_rad, [17, 4242])


# ---------------------------------------------------------------------------
# the operating point, end to end through build_dataset.py
# ---------------------------------------------------------------------------

# §26h, measured in the sweep harness; §27c reproduced them in `gencost.py`.
TARGET_ACCEPTANCE = 0.778
TARGET_P95_HOP_KM = 494.0
TARGET_CAP_KM = 1600.0          # what alpha is calibrated to hold
ALPHA = 19.0247                 # §28b, recalibrated for this frame *and* code path

SELECTED_POINT = [
    "--cities-path", "cities_cities15000_wdedup_pop50000.parquet",
    "--k", "6", "--alpha", str(ALPHA), "--w-km", "50", "--water-rule", "max",
    "--cap-mode", "winlocal", "--cap-c", "4", "--cap-f", "max",
    "--window-scales", str(WINSTEM),
    "--n-min", "250", "--n-max", "250", "--pool-min", "20",
    "--radius-lo", "3000", "--radius-hi", "3000",
    "--detour-tau", "1.3", "--min-reach-frac", "0.5",
]


@pytest.mark.slow
@requires_frame
@pytest.mark.skipif(not WETDB.exists(), reason="water cache not present")
def test_build_dataset_reproduces_the_selected_operating_point(tmp_path):
    """
    Gate: `build_dataset.py` at the §26h operating point must land on the numbers the
    point was selected on.

    Tolerances are set from the published uncertainty, not from what happens to pass.
    §26h quotes acceptance 77.86% ± 0.39% over its own draw; this run makes ~5,200
    attempts, whose binomial standard error is ~0.6pp, so ±2pp is a little over three
    combined standard errors -- loose enough not to flake, tight enough that the
    failures it exists to catch (a cap mode silently falling back to `median`, the
    window floor conflated with n, the cache keyed on row indices) all move these
    numbers by far more than that.
    """
    tag = "t28_pytest"
    out_dir = ROOT / "data" / "examples" / tag
    cache_copy = tmp_path / "wet.sqlite"
    # Work on a copy: the shared cache lives on NFS and this test would otherwise be a
    # concurrent writer to it (§2.3).
    import shutil
    shutil.copy2(WETDB, cache_copy)

    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "build_dataset.py"),
           "--tag", tag, "--examples", "4000", "--shard-size", "4000",
           "--seed", "20260825", "--wet-cache", str(cache_copy), *SELECTED_POINT]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
        assert r.returncode == 0, f"build_dataset failed:\n{r.stdout}\n{r.stderr}"
        summary = json.loads((out_dir / "generation_summary.json").read_text())
    finally:
        import shutil as _sh
        _sh.rmtree(out_dir, ignore_errors=True)

    # the rules actually used, as recorded -- catches a silent fallback
    er = summary["edge_rules"]
    assert er["cap_mode"] == "winlocal" and er["cap_c"] == 4 and er["cap_f"] == "max"
    assert summary["gen_config"]["min_pool"] == 20
    assert summary["n_cities"] == 9521

    acc = summary["acceptance_rate"]
    p95 = summary["p95_hop_km"]
    cap = summary["realized_cap_km"]
    msg = (f"acceptance {acc:.4f} (target {TARGET_ACCEPTANCE}), "
           f"p95 hop {p95:.1f} km (target {TARGET_P95_HOP_KM}), "
           f"realized cap {cap:.0f} km (target {TARGET_CAP_KM})")

    assert abs(acc - TARGET_ACCEPTANCE) < 0.02, msg
    assert abs(p95 - TARGET_P95_HOP_KM) < 20.0, msg
    assert abs(cap - TARGET_CAP_KM) < 60.0, msg
    # §26h's budget line, which the corpus must also satisfy
    assert summary["max_hop_km"] <= 3192.0, msg
