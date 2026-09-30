#!/usr/bin/env python3
"""
Task 58 -- shared machinery.

ONE job: hand every block the SAME embedding table for a named subject, with the
provenance tuple attached, and the SAME registration instrument with the reader made a
parameter instead of a hard-coded "linear".

Task 48's `t48_score.score_table_at` fixes the reader to {"linear","mlp"} inside
`swm.probes._fit_predict`.  Block A's question is precisely what the instrument reads
when the reader is a different one, so the fold loop is re-expressed here over
`swm.readers.fit_reader` -- the family §53 Block B validated -- with the FOLD DESIGN,
the alignment step and the cell statistics taken from `task43_transfer` unchanged.
`reader="linear"` through this path must reproduce `t48_score`'s primary cell exactly;
`selfcheck` asserts it.
"""
from __future__ import annotations

import hashlib, json, os, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                              # noqa: E402
from swm.cities import CityIndex                                         # noqa: E402
from swm.readers import fit_reader, reusable, READERS                    # noqa: E402
from swm.probes import align_from_fit                                    # noqa: E402
from task43_transfer import _cell                                        # noqa: E402
from task45_stage0 import (CACHE, FRAME, REGION_FILE, RUNS, SPLIT_RNG,   # noqa: E402
                           R_SEED, SYN_SEED, summarise)

OUT = ROOT / "runs" / "sep10"
TAB51 = ROOT / "runs" / "sep04" / "t51_tables"
V_EXPECT = 9521
REGION_SHA = "da1ccf45741825eb"
D = 64
PRIMARY_LINEAR = "four_fit_one|linear|ecef_abs|align_from_fit"
MIN_CITIES = 40                       # task43_transfer.transfer_blocked default

# The readers Block A a1 names: kernel ridge (RBF and polynomial), the regularised MLP,
# and the linear reader so the comparison is within-instrument.
BLOCK_A_READERS = ("linear", "krr_rbf", "krr_poly", "mlp_reg")

# (name -> run directory).  None = synthetic or constructed.
CKPT = {
    "transformer_seed0": "t39_d64_transformer_seed0",
    "transformer_seed1": "t39_d64_transformer_seed1",
    "transformer_seed2": "t39_d64_transformer_seed2",
    "pairmlp_seed0":     "t39_d64_pairmlp_seed0",
    "pinned_seed0":      "t46sp_transformer_seed0",
    "nlpin_a_seed0":     "t56_NLPINa_transformer_seed0",
    "nlpin_a_seed1":     "t56_NLPINa_transformer_seed1",
    "nlpin_a_seed2":     "t56_NLPINa_transformer_seed2",
    "nlpin_b_seed0":     "t57_NLPINb_transformer_seed0",
    "nlpin_b_seed1":     "t57_NLPINb_transformer_seed1",
    "nlpin_b_seed2":     "t57_NLPINb_transformer_seed2",
}

# encoding_variant for the provenance tuple
VARIANT = {
    "T1_global": "synthetic_linear_global", "T3_charts": "synthetic_per_region_charts",
    "T6_random": "synthetic_isotropic_noise", "T7_redundant": "synthetic_redundant",
    "T8_nonlinear": "synthetic_nonlinear_fixed_subspace",
    "ck_untrained": "untrained", "pairmlp_seed0": "pairmlp_null",
    "pinned_seed0": "linear_pinned", "nlpin_a_seed0": "NLPIN-a",
    "nlpin_a_seed1": "NLPIN-a", "nlpin_a_seed2": "NLPIN-a",
    "nlpin_b_seed0": "NLPIN-b", "nlpin_b_seed1": "NLPIN-b", "nlpin_b_seed2": "NLPIN-b",
    "transformer_seed0": "trained", "transformer_seed1": "trained",
    "transformer_seed2": "trained",
    "nlpin_b_init_seed0": "NLPIN-b frozen frame, untrained",
    "nlpin_b_init_seed1": "NLPIN-b frozen frame, untrained",
    "nlpin_b_init_seed2": "NLPIN-b frozen frame, untrained",
}

# The ladder rungs Block A a2 orders by the geometry of what they encode.
LADDER_RUNGS = [("linear pinned (fixed subspace, straight)", ["pinned_seed0"]),
                ("NLPIN-a (fixed subspace, warped)",
                 ["nlpin_a_seed0", "nlpin_a_seed1", "nlpin_a_seed2"]),
                ("NLPIN-b (curved manifold)",
                 ["nlpin_b_seed0", "nlpin_b_seed1", "nlpin_b_seed2"]),
                ("trained model",
                 ["transformer_seed0", "transformer_seed1", "transformer_seed2"])]

# The SECOND ladder, and the one that separates the two causes.  These are the SAME frozen
# frames read BEFORE any training, so the table's content IS the frame and nothing else
# competes with it.  Comparing a rung here against its trained twin above separates
# "the instrument cannot read curvature" from "the instrument cannot read a curved frame
# once trained content shares the table".
FROZEN_RUNGS = [("T1 (linear, whole table)", ["T1_global"]),
                ("NLPIN-a frozen frame (fixed subspace, warped)",
                 ["nlpin_a_init_seed0"]),
                ("NLPIN-b frozen frame (curved manifold)",
                 ["nlpin_b_init_seed0", "nlpin_b_init_seed1", "nlpin_b_init_seed2"])]

SUBJECTS = (["T1_global", "T3_charts", "T6_random", "T7_redundant", "T8_nonlinear",
             "ck_untrained", "pairmlp_seed0", "pinned_seed0"]
            + [f"nlpin_a_seed{s}" for s in (0, 1, 2)]
            + [f"nlpin_b_seed{s}" for s in (0, 1, 2)]
            + [f"transformer_seed{s}" for s in (0, 1, 2)])

_W = {}


def world():
    if _W:
        return _W
    idx = CityIndex.load(CACHE / FRAME)
    if idx.n != V_EXPECT:
        raise SystemExit(f"corpus V={idx.n}, expected {V_EXPECT}")
    rs = F.sha256_file(REGION_FILE)[:16]
    if rs != REGION_SHA:
        raise SystemExit(f"region sha {rs} != frozen {REGION_SHA}")
    X, kpu = F.unit_rms(idx.xyz)
    _W.update(idx=idx, xyz=idx.xyz, X=X, km_per_unit=kpu, region_sha=rs,
              region=np.load(REGION_FILE)["region"].astype(int),
              R=F.random_R(D, 3, R_SEED))
    return _W


def _embed_from_ckpt(run: str):
    import torch
    p = RUNS / run / "ckpt_final.pt"
    sha = F.sha256_file(p)
    sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
    key = "embed.weight" if "embed.weight" in sd else \
        next(k for k in sd if k.endswith("embed.weight"))
    E = sd[key].float().numpy()
    return np.ascontiguousarray(E, dtype=np.float64), \
        f"{run}/ckpt_final.pt#sha256={sha[:16]}", sha


def get_table(name: str):
    """(E float64 (V,64), checkpoint label, sha256 or None).  Every block reads a
    subject through here so no two blocks can score different bytes."""
    w = world()
    X, R, region, idx = w["X"], w["R"], w["region"], w["idx"]
    if name == "T1_global":
        return np.asarray(F.table_global(X, R), float), "synthetic:T1_global", None
    if name == "T3_charts":
        E, _ = F.table_charts(X, R, region, SYN_SEED)
        return np.asarray(E, float), "synthetic:T3_charts", None
    if name == "T6_random":
        ref, lab, _ = _embed_from_ckpt("t39_d64_transformer_seed0")
        return (np.asarray(F.table_random(idx.n, D, np.linalg.norm(ref, axis=1),
                                          SYN_SEED), float),
                f"synthetic:T6_random(row norms matched to {lab})", None)
    if name in ("T7_redundant", "T8_nonlinear", "T8_hi"):
        p = TAB51 / f"{name}.npy"
        if not p.exists():
            raise SystemExit(f"{p} absent -- §47 c2's frozen table is required")
        sha = F.sha256_file(p)
        return np.asarray(np.load(p), float), f"{p.name}#sha256={sha[:16]}", sha
    if name == "ck_untrained":
        import torch
        from swm.model import ModelConfig, SetTransformer
        cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
        torch.manual_seed(R_SEED)
        E = SetTransformer(ModelConfig(**cfg["model"])).embed.weight.detach().numpy()
        return (np.ascontiguousarray(E, dtype=np.float64),
                f"untrained(SetTransformer, d_embed={D}, torch.manual_seed={R_SEED})",
                None)
    if name.startswith("nlpin_b_init_seed"):
        # The FROZEN curved table BEFORE any training -- §53's 53c-vc validity check
        # object.  This is the cleanest possible subject for Block A's question: a
        # complete curved frame with NO trained content on top of it, exactly as
        # T1_global is a complete linear frame with none.  §53 showed the coherence
        # sweep reads it as GLOBAL (above_range under linear, krr_rbf, krr_poly, poly2).
        s_ = name[-1]
        pin = RUNS / "sep09" / "t57_nlpinb" / f"nlpin_b_f0.90_s0.75_seed{s_}.npz"
        sha = F.sha256_file(pin)
        E = np.load(pin)["E_init"].astype(np.float64)
        return np.ascontiguousarray(E), f"{pin.name}:E_init#sha256={sha[:16]}", sha
    if name.startswith("nlpin_a_init_seed"):
        s_ = name[-1]
        pin = RUNS / "sep08" / "t56_nlpin" / f"nlpin_a_f0.90_seed{s_}.npz"
        if not pin.exists():
            cand = sorted((RUNS / "sep08" / "t56_nlpin").glob(f"*seed{s_}.npz"))
            if not cand:
                raise SystemExit(f"no NLPIN-a pin file for seed {s_}")
            pin = cand[0]
        sha = F.sha256_file(pin)
        d = np.load(pin)
        key = "E_init" if "E_init" in d else "P"
        return (np.ascontiguousarray(np.asarray(d[key], float)),
                f"{pin.name}:{key}#sha256={sha[:16]}", sha)
    if name in CKPT:
        return _embed_from_ckpt(CKPT[name])
    raise SystemExit(f"unknown subject {name!r}")


def subject_seed(name: str):
    if name.endswith(tuple(f"seed{s}" for s in range(4))):
        return int(name[-1])
    return None


# ---------------------------------------------------------------- the instrument
def registration_cells(E, xyz, region, reader: str, seed: int = SPLIT_RNG,
                       min_cities: int = MIN_CITIES, params: dict | None = None,
                       reuse_params: bool = True):
    """`four_fit_one` + `ecef_abs` + `align_from_fit`, with the READER a parameter.

    Identical fold construction, alignment and cell statistics to
    `task43_transfer.transfer_blocked`; the only change is that the estimator comes from
    `swm.readers.fit_reader` rather than `swm.probes._fit_predict`.  For reader="linear"
    that is RidgeCV over the SAME alpha grid, so the cell reproduces §44's number.

    Hyperparameter selection is paid ONCE (on the first fold's fit set) and reused across
    the remaining folds -- `swm.readers.fit_reader`'s documented `params` short-circuit.
    Selection sees fit data only, in every fold.
    """
    uniq = [u for u in np.unique(region) if int((region == u).sum()) >= min_cities]
    cells, meta = {}, {}
    for v in uniq:
        ev = np.nonzero(region == v)[0]
        fit = np.nonzero((region != v) & np.isin(region, uniq))[0]
        t0 = time.time()
        rd = fit_reader(reader, E[fit], xyz[fit], seed=seed, params=params)
        if reuse_params and params is None:
            params = reusable(rd.meta)
        pf, pe = rd.predict(E[fit]), rd.predict(E[ev])
        pa = align_from_fit(pf, xyz[fit], pe)
        c = _cell(xyz[ev], pa, len(fit))
        c["seconds"] = time.time() - t0
        c["reader_params"] = {k: (float(x) if isinstance(x, (int, float, np.floating))
                                  else x) for k, x in rd.meta.items()}
        c.update(rd.witness(pa))
        # the extrapolation witness on the INPUT side, as §53 Block B reports it
        lo, hi = E[fit].min(0), E[fit].max(0)
        c["eval_input_outside_fit_range_frac"] = float(
            ((E[ev] < lo) | (E[ev] > hi)).mean())
        cells[f"rest->{v}"] = c
        meta[f"rest->{v}"] = rd.meta
    return cells, meta, params


def prov(subject, reader, instrument, extra=None):
    d = {"subject": subject, "site": "embed_table", "seed": subject_seed(subject),
         "reader": reader, "protocol": "four_fit_one|ecef_abs|align_from_fit",
         "encoding_variant": VARIANT.get(subject, subject), "instrument": instrument}
    if extra:
        d.update(extra)
    return d


def host() -> dict:
    return {"host": socket.gethostname(), "pid": os.getpid(),
            "loadavg_1m": os.getloadavg()[0]}


def append_jsonl(path: Path, row: dict):
    """One line, one cell, flushed and fsynced under an exclusive lock.  A session that
    dies mid-block leaves every completed cell on disk and readable."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    row.setdefault("written", time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def mean_sd(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    if a.size == 0:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": float(a.mean()),
            "sd": (float(a.std(ddof=1)) if a.size > 1 else None), "n": int(a.size)}


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or b.size < 2:
        return {"t": None, "p": None, "df": None, "note": "needs n>=2 per arm"}
    from scipy import stats
    t, p = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    return {"t": float(t), "p": float(p), "df": float(df),
            "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "n_a": int(a.size), "n_b": int(b.size)}
