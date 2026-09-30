#!/usr/bin/env python3
"""
Task 53 -- shared machinery for CAUSAL INTERVENTION on the model's distance function.

Every measurement in Task 53 is a FORWARD PASS with a constructed embedding substituted
for one token. Nothing here reads a representation; the only observable is the number the
model emits. That is the whole point (§8 RQ3): every prior instrument in this project
probes the table, and §47i/§48 showed the table is not where the competence lives.

Four subjects, one interface:

  transformer  t39_d64_transformer_seed{0,1,2}   -- the model under study
  pairmlp      t39_d64_pairmlp_seed0             -- the null; chance on the task
  untrained    SetTransformer @ torch.manual_seed(12345), the §45 ck_untrained convention
  pinned       t46sp_transformer_seed0           -- METHOD VALIDATION ONLY (§42)

`Subject.predict_window(...)` takes an explicit [B, N, d_embed] token-embedding tensor, so
a constructed vector is fed at any position with no lookup involved. The model has no way
to know that row does not correspond to a city.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch                                                            # noqa: E402

from swm import frames as F                                             # noqa: E402
from swm.cities import CityIndex, EARTH_R_KM                            # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402
from swm.stream import corpus_from_packed, load_packed                  # noqa: E402

CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"
OUT = RUNS / "sep05"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REGION_FILE = CACHE / "t43_region.npz"
REGION_SHA = "da1ccf45741825eb"
SHARED = RUNS / "t46sp_shared"          # eval windows: n=250, r=3000, k=6, alpha 19.0247
Y_MEAN, Y_STD = 7.515599250793457, 0.8782610893249512
V_EXPECT = 9521
ROWNORM_RMS_REF = 0.15986               # §4 frozen reference; asserted at load

SUBJECTS = {
    "transformer_seed0": ("t39_d64_transformer_seed0", "transformer", 0),
    "transformer_seed1": ("t39_d64_transformer_seed1", "transformer", 1),
    "transformer_seed2": ("t39_d64_transformer_seed2", "transformer", 2),
    "pairmlp_seed0":     ("t39_d64_pairmlp_seed0", "pairmlp", 0),
    "untrained":         (None, "untrained", None),
    "pinned_seed0":      ("t46sp_transformer_seed0", "transformer", 0),
    # Task 54 Block E additions. ADDITIVE ONLY -- no existing entry is touched, so every
    # Task 53 artifact remains reproducible from this file. The large arm (384x8,
    # 14.22M body) at the SAME annealed 60k horizon as t39_d64, which is what makes
    # `L60_seed*` vs `transformer_seed*` a clean size contrast at matched schedule (§46c).
    # Task 56 A3 additions. ADDITIVE ONLY -- no existing entry is touched, so every
    # Task 53/54/55 artifact stays reproducible from this file. NLPIN is §42's
    # subspace_pinned arm with the frozen positional content NONLINEARLY encoded
    # (§47 c2's T8 warp written into the same 3-d subspace span(R)); it is the nonlinear
    # positive control §51 b2 / §49 d1 / §49 d2 never had.
    # Task 56 Block C: the 72k arms, so the §49/§50 behavioural set can be read on them.
    "L72_seed0":         ("t50_L72_transformer_seed0", "transformer", 0),
    "S72_seed0":         ("t50_S72_transformer_seed0", "transformer", 0),
    "nlpin_a_seed0":     ("t56_NLPINa_transformer_seed0", "transformer", 0),
    "nlpin_a_seed1":     ("t56_NLPINa_transformer_seed1", "transformer", 1),
    "nlpin_a_seed2":     ("t56_NLPINa_transformer_seed2", "transformer", 2),
    # Task 57 Block A additions. ADDITIVE ONLY. NLPIN-b is NLPIN-a with the ONE change
    # that matters for §49 d1/d2: the frozen positional content lies on a CURVED
    # 3-manifold with a per-city tangent space, not in the fixed linear subspace span(R).
    "nlpin_b_seed0":     ("t57_NLPINb_transformer_seed0", "transformer", 0),
    "nlpin_b_seed1":     ("t57_NLPINb_transformer_seed1", "transformer", 1),
    "nlpin_b_seed2":     ("t57_NLPINb_transformer_seed2", "transformer", 2),
    # Task 58 Block B additions. ADDITIVE ONLY -- no existing entry is touched, so every
    # Task 53/54/55/56/57 artifact stays reproducible from this file. The 240k arms: L240
    # is 384x8 (14.2M body) and S240 is the 128x6 step control at the SAME horizon, which
    # is what makes "bigger" and "longer" separable. Both are SINGLE SEED by design.
    "L240_seed0":        ("t50_L240_transformer_seed0", "transformer", 0),
    "S240_seed0":        ("t50_S240_transformer_seed0", "transformer", 0),
    "L60_seed0":         ("t50_L60_transformer_seed0", "transformer", 0),
    "L60_seed1":         ("t50_L60_transformer_seed1", "transformer", 1),
    "L60_seed2":         ("t50_L60_transformer_seed2", "transformer", 2),
    # Task 61 additions. ADDITIVE ONLY -- no existing entry is touched, so every Task
    # 53/54/55/56/57/58 artifact stays reproducible from this file. These are the three
    # calibration-ladder arms Task 59 and Task 60 built, which the gradient walk has
    # never been run against: T3-50 (fragmented frame, ~547 km charts), and the two T6
    # floors (T6-frozen = random table frozen 64/64, no position in the embedding at
    # all; T6-perm = shuffled T1 frame at the ladder's 3/64 pin budget).
    "t3k50_seed0":       ("t59_T3k50_transformer_seed0", "transformer", 0),
    "t6frozen_seed0":    ("t60_T6frozen_transformer_seed0", "transformer", 0),
    "t6perm_seed0":      ("t60_T6perm_transformer_seed0", "transformer", 0),
    # Task 62 Block A additions. ADDITIVE ONLY -- no existing entry is touched, so every
    # Task 53-61 artifact stays reproducible from this file.
    #   winf        A1: the H4 control. W = inf, everything else frozen. The BEHAVIOURAL
    #               set is the point of scoring it here -- the travel:great-circle beta
    #               ratio against the matched-horizon baseline's 5.38 +- 0.25 is what
    #               "the barrier-attributable share" means operationally (§58.3).
    #   transplant  A4: the pair-MLP null's TRAINED table, frozen 64/64, transformer body
    #               on top. Asks whether the null's better-PROBING table is USEFUL.
    # t62_dup is deliberately ABSENT: it has a different vocabulary (V=9,671) and its own
    # exam, so it is not commensurable with these subjects and is scored by
    # scripts/t62_dupscore.py on its own terms.
    "t62winf_seed0":     ("t62_winf_transformer_seed0", "transformer", 0),
    "t62transplant_seed0": ("t62_transplant_transformer_seed0", "transformer", 0),
}
PRIMARY = ["transformer_seed0", "transformer_seed1", "transformer_seed2"]
LADDER = ["transformer_seed0", "pairmlp_seed0", "untrained"]
ALL4 = ["transformer_seed0", "pairmlp_seed0", "untrained", "pinned_seed0"]


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------

def sha16(path) -> str:
    return F.sha256_file(path)[:16]


def host_stall() -> dict:
    import socket
    la = os.getloadavg()
    return {"host": socket.gethostname(), "loadavg_1m": la[0], "pid": os.getpid()}


def provenance(subject: str, direction_basis: str, sweep_range, n_windows: int) -> dict:
    """The tuple Task 53 requires on every number."""
    return {"subject": subject, "direction_basis": direction_basis,
            "sweep_range": sweep_range, "n_windows": int(n_windows)}


# --------------------------------------------------------------------------
# world
# --------------------------------------------------------------------------

_WORLD = {}


def world():
    if _WORLD:
        return _WORLD
    idx = CityIndex.load(CACHE / FRAME)
    if idx.n != V_EXPECT:
        raise SystemExit(f"corpus V={idx.n}, expected {V_EXPECT}")
    rs = sha16(REGION_FILE)
    if rs != REGION_SHA:
        raise SystemExit(f"region file sha {rs} != frozen {REGION_SHA}")
    _WORLD.update(idx=idx, region=np.load(REGION_FILE)["region"].astype(int),
                  latlon=idx.df[["lat", "lon"]].to_numpy(float), xyz=idx.xyz,
                  region_sha=rs)
    return _WORLD


def windows(which: str = "seenwin"):
    """The frozen eval windows: 3,000 real 250-city windows with a real source each,
    generated under the frozen edge rules. Same file every subject sees."""
    p = SHARED / f"eval_{which}.npz"
    packed = load_packed(p)
    c = corpus_from_packed(packed, {"n_cities": V_EXPECT})
    return c, {"path": str(p.relative_to(ROOT)), "sha256_16": sha16(p),
               "n_examples": int(c.n_examples), "n_max": int(c.n_max)}


# --------------------------------------------------------------------------
# subjects
# --------------------------------------------------------------------------

class Subject:
    """Uniform interface: `predict(E_tok, is_source, pad_mask) -> km at every position`."""

    def __init__(self, name: str, device: str = "cuda"):
        self.name = name
        run, kind, seed = SUBJECTS[name]
        self.kind, self.seed, self.run = kind, seed, run
        self.device = device if torch.cuda.is_available() else "cpu"
        self.prov = {"subject": name, "kind": kind, "seed": seed}
        if kind == "untrained":
            cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json")
                             .read_text())
            torch.manual_seed(12345)
            m = SetTransformer(ModelConfig(**cfg["model"]))
            self.prov["checkpoint"] = "untrained(SetTransformer, torch.manual_seed=12345)"
            self.net = m.to(self.device).eval()
            self.table = m.embed.weight.detach().cpu().numpy().astype(np.float64)
        elif kind == "transformer":
            p = RUNS / run / "ckpt_final.pt"
            ck = torch.load(p, map_location="cpu", weights_only=False)
            m = SetTransformer(ModelConfig(**ck["config"]))
            m.load_state_dict(ck["model"])
            self.prov["checkpoint"] = f"{run}/ckpt_final.pt#sha256={sha16(p)}"
            self.prov["step"] = int(ck.get("step", -1))
            self.net = m.to(self.device).eval()
            self.table = ck["model"]["embed.weight"].float().numpy().astype(np.float64)
        elif kind == "pairmlp":
            from swm.baselines import PairMLP
            cfg = json.loads((RUNS / run / "config.json").read_text())
            p = RUNS / run / "ckpt_final.pt"
            ck = torch.load(p, map_location="cpu", weights_only=False)
            mlp = PairMLP(n_cities=V_EXPECT, d_embed=int(cfg["d_embed"]), n_hidden=3,
                          hidden=int(cfg["hidden"]), seed=int(cfg["train"]["seed"]))
            net = mlp._build()
            net.load_state_dict(ck["model"])
            self.prov["checkpoint"] = f"{run}/ckpt_final.pt#sha256={sha16(p)}"
            self.prov["step"] = int(ck.get("step", -1))
            self.net = net.to(self.device).eval()
            self.table = ck["model"]["embed.weight"].float().numpy().astype(np.float64)
        else:
            raise ValueError(kind)
        if self.table.shape != (V_EXPECT, 64):
            raise SystemExit(f"{name}: table {self.table.shape}")
        self.d = 64
        self.rownorm_rms = float(np.sqrt((self.table ** 2).sum(1).mean()))
        self.prov["rownorm_rms"] = self.rownorm_rms
        for p_ in self.net.parameters():
            p_.requires_grad_(False)

    # -- the observable -------------------------------------------------
    @torch.no_grad()
    def _fwd_transformer(self, E_tok, is_source, pad_mask):
        m = self.net
        h = m.proj(E_tok)
        h = h + is_source.unsqueeze(-1).to(h.dtype) * m.source_vec
        h = h * pad_mask.unsqueeze(-1).to(h.dtype)
        h = m.encoder(h, src_key_padding_mask=~pad_mask)
        h = m.norm(h)
        return m.head(h).squeeze(-1)

    @torch.no_grad()
    def _fwd_pairmlp(self, E_tok, is_source, pad_mask):
        """Set-blind: the prediction at position t is f([e_source ; e_t]). The window is
        irrelevant to it by construction -- that is what set-blind means, and it is the
        reason the null is the right control for a set-level computation."""
        B, N, d = E_tok.shape
        src_idx = is_source.float().argmax(dim=1)
        e_src = E_tok[torch.arange(B, device=E_tok.device), src_idx]        # [B, d]
        pair = torch.cat([e_src.unsqueeze(1).expand(B, N, d), E_tok], dim=-1)
        return self.net.mlp(pair.reshape(B * N, 2 * d)).squeeze(-1).reshape(B, N)

    @torch.no_grad()
    def predict(self, E_tok, is_source, pad_mask) -> torch.Tensor:
        """Normalized-log output at every position, [B, N]."""
        if self.kind == "pairmlp":
            return self._fwd_pairmlp(E_tok, is_source, pad_mask)
        return self._fwd_transformer(E_tok, is_source, pad_mask)

    @torch.no_grad()
    def predict_km(self, E_tok, is_source, pad_mask, chunk: int = 256) -> np.ndarray:
        outs = []
        for s in range(0, E_tok.shape[0], chunk):
            o = self.predict(E_tok[s:s + chunk], is_source[s:s + chunk],
                             pad_mask[s:s + chunk])
            outs.append(o.float().cpu().numpy())
        out = np.concatenate(outs, 0).astype(np.float64) * Y_STD + Y_MEAN
        return np.exp(out)

    @torch.no_grad()
    def predict_logkm(self, E_tok, is_source, pad_mask, chunk: int = 256) -> np.ndarray:
        outs = []
        for s in range(0, E_tok.shape[0], chunk):
            o = self.predict(E_tok[s:s + chunk], is_source[s:s + chunk],
                             pad_mask[s:s + chunk])
            outs.append(o.float().cpu().numpy())
        return np.concatenate(outs, 0).astype(np.float64) * Y_STD + Y_MEAN

    # -- convenience ----------------------------------------------------
    def tok(self, ids: np.ndarray) -> torch.Tensor:
        """[*, N] city ids -> [*, N, d] embeddings, on device."""
        t = torch.from_numpy(np.asarray(ids, dtype=np.int64)).to(self.device)
        return self.net.embed(t).float()

    def E_dev(self) -> torch.Tensor:
        return self.net.embed.weight.detach().float()


def make_batch(subject: Subject, ids: np.ndarray, source_pos: int, B: int):
    """B identical copies of one window, ready for per-copy embedding surgery.
    Returns (E_tok [B,N,d] float32 on device, is_source [B,N] bool, pad [B,N] bool)."""
    ids = np.asarray(ids, dtype=np.int64)
    N = len(ids)
    E1 = subject.tok(ids)                                    # [N, d]
    E_tok = E1.unsqueeze(0).repeat(B, 1, 1).contiguous()
    pad = torch.ones((B, N), dtype=torch.bool, device=subject.device)
    src = torch.zeros((B, N), dtype=torch.bool, device=subject.device)
    src[:, source_pos] = True
    return E_tok, src, pad


# --------------------------------------------------------------------------
# direction bases
# --------------------------------------------------------------------------

def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def pca_dirs(E: np.ndarray, k: int = 20):
    Ec = E - E.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Ec, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum()
    return Vt[:k].copy(), var[:k].copy()


def random_dirs(d: int, n: int = 200, seed: int = 53):
    rng = np.random.default_rng(seed)
    return unit(rng.standard_normal((n, d)))


def diff_dirs(E: np.ndarray, xyz: np.ndarray, n: int = 100, seed: int = 53):
    """Difference vectors between real city pairs -- the directions the data contains.
    Stratified over geographic separation so 'near pair' and 'antipodal pair' directions
    are both represented."""
    rng = np.random.default_rng(seed)
    V = len(E)
    from swm.geo import haversine_km
    picks, seps = [], []
    bands = [(0, 100), (100, 300), (300, 600), (600, 1200), (1200, 3000), (3000, 20100)]
    per = max(1, n // len(bands))
    idx = CityIndex.load(CACHE / FRAME)
    ll = idx.df[["lat", "lon"]].to_numpy(float)
    for lo, hi in bands:
        got = 0
        for _ in range(20000):
            if got >= per:
                break
            i, j = rng.integers(0, V, 2)
            if i == j:
                continue
            s = float(haversine_km(ll[i, 0], ll[i, 1], ll[j, 0], ll[j, 1]))
            if lo <= s < hi:
                picks.append((int(i), int(j)))
                seps.append(s)
                got += 1
    D = unit(np.array([E[j] - E[i] for i, j in picks], dtype=np.float64))
    return D, np.array(picks), np.array(seps)


def pinned_dirs():
    """The 3 directions frozen by construction in §42's subspace_pinned arm."""
    d = np.load(RUNS / "aug30" / "t46_pin" / "pin_f0.90_seed0.npz")
    R = np.asarray(d["R"], dtype=np.float64)          # [64, 3]
    Q, _ = np.linalg.qr(R)
    return Q.T.copy()                                  # [3, 64] orthonormal


def build_bases(subject: Subject, xyz, n_rand: int = 200, n_diff: int = 100,
                include_pinned: bool = False):
    """(U [K,64], labels [K], meta). Every subject gets its OWN PCA and difference
    directions -- a direction basis read off one table has no meaning in another."""
    P, var = pca_dirs(subject.table, 20)
    R = random_dirs(64, n_rand)
    Dv, pairs, seps = diff_dirs(subject.table, xyz, n_diff)
    U = [P, R, Dv]
    lab = ([f"pca{i+1}" for i in range(len(P))]
           + [f"rand{i}" for i in range(len(R))]
           + [f"diff{i}" for i in range(len(Dv))])
    meta = {"pca_var_frac": var.tolist(), "diff_pairs": pairs.tolist(),
            "diff_sep_km": seps.tolist(), "n_rand": int(n_rand)}
    if include_pinned:
        Q = pinned_dirs()
        U.append(Q)
        lab += [f"pin{i+1}" for i in range(len(Q))]
        meta["pinned"] = True
    return np.concatenate(U, 0), np.array(lab), meta


# --------------------------------------------------------------------------
# OOD guard (b5)
# --------------------------------------------------------------------------

class OODGuard:
    """Nanda's caveat, §8C. A constructed vector may simply be somewhere the model never
    goes, and then the response says 'off distribution', not 'spatial computation'. Every
    v gets its norm and its distance to the nearest real row, against the real
    distributions of both."""

    def __init__(self, E: np.ndarray, device="cpu", sample: int = 9521):
        self.E = torch.from_numpy(E.astype(np.float32)).to(device)
        self.norms = np.linalg.norm(E, axis=1)
        # Nearest OTHER real row, for every real row. Taking the 2nd smallest rather than
        # blanking a diagonal, because a sampled subset's diagonal is not the self-pairs
        # and the blanking silently returns 0 -- which then declares every constructed v
        # out of distribution and the guard useless.
        nn = []
        for s0 in range(0, len(E), 512):
            dm = torch.cdist(self.E[s0:s0 + 512], self.E)
            nn.append(dm.kthvalue(2, dim=1).values.cpu().numpy())
        self.real_nn = np.concatenate(nn).astype(np.float64)
        self.nn_p99 = float(np.percentile(self.real_nn, 99))
        self.nn_median = float(np.median(self.real_nn))
        self.norm_lo = float(np.percentile(self.norms, 0.5))
        self.norm_hi = float(np.percentile(self.norms, 99.5))

    def check(self, V: np.ndarray) -> dict:
        Vt = torch.from_numpy(np.asarray(V, dtype=np.float32)).to(self.E.device)
        nn = torch.cdist(Vt, self.E).min(1).values.cpu().numpy().astype(np.float64)
        nrm = np.linalg.norm(V, axis=1)
        indist = (nn <= self.nn_p99) & (nrm >= self.norm_lo) & (nrm <= self.norm_hi)
        return {"nn_dist": nn, "norm": nrm, "in_dist": indist}

    def summary(self) -> dict:
        return {"real_nn_median": self.nn_median,
                "real_nn_p50_p90_p99": [float(np.percentile(self.real_nn, q))
                                        for q in (50, 90, 99)],
                "real_nn_p99": self.nn_p99,
                "row_norm_median": float(np.median(self.norms)),
                "row_norm_rms": float(np.sqrt((self.norms ** 2).mean())),
                "norm_band_p0.5_p99.5": [self.norm_lo, self.norm_hi]}


# --------------------------------------------------------------------------
# incremental, atomic output
# --------------------------------------------------------------------------

def atomic_npz(path: Path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # np.savez appends '.npz' unless the name already ends in it, so the temp name has
    # to keep the suffix or the rename target does not exist -- the exact class of
    # silent-partial-write the atomic wrapper is here to prevent.
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=_jd))
    os.replace(tmp, path)


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def jsonl(path: Path, rec: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=_jd) + "\n")
        f.flush()
        os.fsync(f.fileno())


BANDS = [(0, 100), (100, 300), (300, 600), (600, 1200), (1200, 3000), (3000, 1e9)]
BAND_NAMES = ["0-100", "100-300", "300-600", "600-1200", "1200-3000", "3000+"]


def band_of(km):
    km = np.asarray(km, dtype=float)
    out = np.full(km.shape, -1, dtype=int)
    for i, (lo, hi) in enumerate(BANDS):
        out[(km >= lo) & (km < hi)] = i
    return out
