#!/usr/bin/env python3
"""
Task 54 -- INVERSION. Shared machinery.

The inverse of a probe. A probe learns ONE shared g(embedding) -> coordinates with 192
parameters that must serve 9,521 cities. Here we learn ONE VECTOR PER TARGET by gradient
descent against the model's OWN OUTPUTS:

    v* = argmin_v  sum_j ( f(v, window)_j - d_true(p, city_j) )^2

No probe, no assumed axes, no shared function, no fitting region. The optimiser sees only
the model's emitted numbers. Everything is built on Task 53's `Subject` interface
(§49), which already feeds an explicit [B, N, d_embed] token tensor at any position --
here that tensor carries a LEAF TENSOR we differentiate through.

The objection this design exists to answer: an optimiser handed 249 free numbers and 64
parameters may fit the window and encode nothing. The defence is HELD-OUT WINDOW
TRANSFER -- v is frozen and dropped into windows of entirely different cities. Probing
has no analogue of this test.

Loss is in the model's own NORMALISED-LOG units, i.e. exactly the training objective
(`swm.train`), so "fit" here and "loss" there are the same quantity.
"""
from __future__ import annotations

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
import t53_common as C                                                  # noqa: E402
from swm.cities import EARTH_R_KM                                       # noqa: E402
from swm.geo import WaterMask, WetCache, haversine_km                   # noqa: E402
from swm.graph import (EdgeRules, build_subset_graph, shortest_paths,   # noqa: E402
                       window_scale)

OUT = C.RUNS / "sep06"
SCHEMA = "t54.inversion.v1"

# The model's own error against the true travel matrix (§47): the FLOOR for any fit, not
# zero. Quoted, not recomputed, and re-derived per subject in blockA as `self_floor`.
MODEL_MULT_MEAN, MODEL_MULT_MEDIAN = 1.068, 1.041


# --------------------------------------------------------------------------
# differentiable forward -- the ONLY thing Task 53 did not need
# --------------------------------------------------------------------------

def fwd(sub: C.Subject, E_tok, is_source, pad_mask):
    """`Subject.predict` with the gradient left attached.

    Deliberately a transcription of `t53_common.Subject._fwd_transformer` /
    `_fwd_pairmlp` rather than a call to them: those carry `@torch.no_grad()`, which
    silently returns a graph-less tensor and would make every gradient below zero. Model
    parameters keep `requires_grad_(False)` from `Subject.__init__`; only `E_tok` is a
    leaf we optimise.
    """
    m = sub.net
    if sub.kind == "pairmlp":
        B, N, d = E_tok.shape
        src_idx = is_source.float().argmax(dim=1)
        e_src = E_tok[torch.arange(B, device=E_tok.device), src_idx]
        pair = torch.cat([e_src.unsqueeze(1).expand(B, N, d), E_tok], dim=-1)
        return m.mlp(pair.reshape(B * N, 2 * d)).squeeze(-1).reshape(B, N)
    h = m.proj(E_tok)
    h = h + is_source.unsqueeze(-1).to(h.dtype) * m.source_vec
    h = h * pad_mask.unsqueeze(-1).to(h.dtype)
    h = m.encoder(h, src_key_padding_mask=~pad_mask)
    h = m.norm(h)
    return m.head(h).squeeze(-1)


def to_norm(km):
    """km -> the model's normalised-log units."""
    return (np.log(np.maximum(np.asarray(km, float), 1.0)) - C.Y_MEAN) / C.Y_STD


def to_km(y):
    return np.exp(np.asarray(y, float) * C.Y_STD + C.Y_MEAN)


# --------------------------------------------------------------------------
# a window, as the optimiser sees it
# --------------------------------------------------------------------------

class InvWindow:
    """One window plus the truth row for ONE target location.

    `mode='substitute'` -- the target IS a vocabulary city sitting at `pos`; v replaces
    its row and takes the source flag. The window the model sees has exactly the shape
    every training example had.
    `mode='append'`     -- the target is a location with no row; v is appended as an
    N+1'th token and takes the source flag, so no real city is displaced (§49 d2's
    construction; permutation invariance and the pad mask make N+1 legal by design).
    """

    def __init__(self, wid, ids, E_real, y_true_km, mode, pos, gc_km):
        self.wid = int(wid)
        self.ids = np.asarray(ids, np.int64)
        self.E_real = E_real                       # [N, d] torch, on device
        self.mode = mode
        self.pos = int(pos)
        self.n = len(self.ids)
        y = np.asarray(y_true_km, float)
        self.gc_km = np.asarray(gc_km, float)
        ok = np.isfinite(y) & (y > 0)
        if mode == "substitute":
            ok[self.pos] = False                   # the source predicts nothing about itself
        self.mask = ok
        self.y_km = y
        self.y = np.where(ok, to_norm(np.where(ok, y, 1.0)), 0.0)

    def tensors(self, device):
        N = self.n + (1 if self.mode == "append" else 0)
        src = torch.zeros(N, dtype=torch.bool, device=device)
        src[self.pos if self.mode == "substitute" else self.n] = True
        pad = torch.ones(N, dtype=torch.bool, device=device)
        y = torch.from_numpy(self.y).float().to(device)
        msk = torch.from_numpy(self.mask).float().to(device)
        if self.mode == "append":
            y = torch.cat([y, torch.zeros(1, device=device)])
            msk = torch.cat([msk, torch.zeros(1, device=device)])
        return src, pad, y, msk


def _assemble(win: InvWindow, V, device):
    """[R, N(+1), d] with restart r's vector v_r placed at the source slot."""
    R = V.shape[0]
    E = win.E_real.unsqueeze(0).expand(R, win.n, V.shape[1])
    if win.mode == "substitute":
        pre, post = E[:, :win.pos], E[:, win.pos + 1:]
        return torch.cat([pre, V.unsqueeze(1), post], dim=1)
    return torch.cat([E, V.unsqueeze(1)], dim=1)


# --------------------------------------------------------------------------
# the inversion itself
# --------------------------------------------------------------------------

def invert(sub: C.Subject, wins, n_restarts=5, steps=400, lr=0.05, seed=0,
           norm_penalty=0.0, init_scale=None, log_every=0, norm_clip=None,
           anneal=True, prox=None):
    """Fit ONE v per restart jointly across `wins`. Returns (V [R,d], info).

    Restarts share nothing: each starts from an independent draw matched to the real
    row-norm scale, so the spread across restarts measures how underdetermined the
    problem is rather than optimiser noise (a1).

    `norm_clip` is a6's CONSTRAINED ARM, and it is a hard projection rather than a soft
    penalty on purpose: a penalty trades fit against norm at a rate nobody can interpret,
    whereas a projection answers the exact question asked -- can a vector that lies inside
    the real row-norm band do the job at all? Reported alongside the free arm, never
    instead of it.
    """
    dev = sub.device
    d = sub.d
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    scale = init_scale if init_scale is not None else float(
        np.sqrt((sub.table ** 2).sum(1).mean()) / np.sqrt(d))
    V = (torch.randn(n_restarts, d, generator=g) * scale).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([V], lr=lr)
    packs = [(w,) + w.tensors(dev) for w in wins]
    hist = []
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        nrm_tot = 0.0
        for w, src, pad, y, msk in packs:
            E = _assemble(w, V, dev)
            p = fwd(sub, E, src.unsqueeze(0).expand(V.shape[0], -1),
                    pad.unsqueeze(0).expand(V.shape[0], -1))
            se = ((p - y.unsqueeze(0)) ** 2 * msk.unsqueeze(0)).sum(1)
            tot = tot + se / msk.sum().clamp(min=1)
            nrm_tot += float(msk.sum())
        loss_per_restart = tot / len(packs)
        loss = loss_per_restart.sum()
        if norm_penalty > 0:
            loss = loss + norm_penalty * (V ** 2).sum()
        loss.backward()
        if anneal:
            for gp in opt.param_groups:
                gp["lr"] = lr * 0.5 * (1 + np.cos(np.pi * it / max(1, steps - 1)))
        opt.step()
        if norm_clip is not None:
            with torch.no_grad():
                n = V.norm(dim=1, keepdim=True).clamp(min=1e-9)
                V.mul_(torch.clamp(norm_clip / n, max=1.0))
        if prox is not None:
            # a6's IN-DISTRIBUTION arm. The norm clip alone is not enough: a vector can sit
            # inside the real row-norm band and still be nowhere any real row is, which is
            # exactly what the clip arm does (nn_dist 0.48 against a p99 of 0.319). This
            # projects v into the ball of radius `nn_p99` around its NEAREST real row, so
            # every iterate satisfies the guard by construction. If the fit collapses here
            # while the free and clip arms fit, then the behaviour is not reproducible by
            # any vector the real table could contain -- which is a claim about the
            # representation, not about the optimiser.
            E_real, rad = prox
            with torch.no_grad():
                d = torch.cdist(V, E_real)
                j = d.argmin(1)
                R = E_real[j]
                off = V - R
                n = off.norm(dim=1, keepdim=True).clamp(min=1e-9)
                V.copy_(R + off * torch.clamp(rad / n, max=1.0))
        if log_every and (it % log_every == 0 or it == steps - 1):
            hist.append({"it": it,
                         "loss": [float(x) for x in loss_per_restart.detach().cpu()]})
    Vf = V.detach()
    return Vf, {"n_restarts": int(n_restarts), "steps": int(steps), "lr": lr,
                "init_scale": scale, "norm_penalty": norm_penalty,
                "norm_clip": norm_clip, "anneal": bool(anneal),
                "prox_radius": (float(prox[1]) if prox is not None else None),
                "n_labels_per_pass": int(nrm_tot), "hist": hist}


@torch.no_grad()
def score(sub: C.Subject, wins, V):
    """Fit of every v in V on every window in `wins`, in both currencies.

    log-space MSE is the training objective. The multiplicative error is what a reader
    can interpret: exp(|log pred - log true|), whose FLOOR is the model's own error
    against the same truth (x1.068 mean / x1.041 median, §47) -- not 1.0.
    """
    dev = sub.device
    out = {"mse": np.zeros((len(V), len(wins))),
           "mult_mean": np.zeros((len(V), len(wins))),
           "mult_median": np.zeros((len(V), len(wins))),
           "n": np.zeros(len(wins), int)}
    per_win_pred = []
    for wi, w in enumerate(wins):
        src, pad, y, msk = w.tensors(dev)
        E = _assemble(w, V, dev)
        p = fwd(sub, E, src.unsqueeze(0).expand(len(V), -1),
                pad.unsqueeze(0).expand(len(V), -1))
        m = msk.bool()
        pn = p[:, m].float().cpu().numpy()
        yn = y[m].float().cpu().numpy()
        out["mse"][:, wi] = ((pn - yn[None]) ** 2).mean(1)
        lr_ = np.abs((pn - yn[None]) * C.Y_STD)
        out["mult_mean"][:, wi] = np.exp(lr_.mean(1))
        out["mult_median"][:, wi] = np.exp(np.median(lr_, axis=1))
        out["n"][wi] = int(m.sum())
        per_win_pred.append(to_km(pn * 1.0))
    out["pred_km"] = per_win_pred
    return out


# --------------------------------------------------------------------------
# ground truth for an arbitrary location
# --------------------------------------------------------------------------

class Truth:
    """True travel distance from any point to the cities of a window, under the FROZEN
    edge rules and the same WaterMask the corpus was generated with. For a vocabulary
    city this is a row of the window's own travel matrix; for an invented location the
    graph is rebuilt with the point inserted (§49 d2's `true_dist_to_invented`)."""

    def __init__(self, which="seenwin"):
        self.w = C.world()
        self.corpus, self.wmeta = C.windows(which)
        self.which = which
        self.rules = EdgeRules.from_meta(json.loads(
            (C.SHARED / f"eval_{which}.meta.json").read_text())["edge_rules"])
        self.water = WaterMask.load_or_build(ROOT / "data" / "raw", C.CACHE, "50m")
        self.wet = WetCache.for_frame(C.CACHE / "wet_50m.sqlite", self.water,
                                      self.w["idx"], C.CACHE)
        self.cid = self.w["idx"].df["global_id"].to_numpy(np.int64)
        self.latlon = self.w["latlon"]
        self.llr = self.w["idx"].latlon_rad
        self._gcache = {}

    def ids_of(self, e):
        ids = self.corpus.city_ids[e]
        return ids[ids >= 0].astype(np.int64)

    def graph(self, e):
        if e in self._gcache:
            return self._gcache[e]
        ids = self.ids_of(e)
        sw = window_scale(self.llr[ids], self.llr[ids], self.rules.cap_c)
        g = build_subset_graph(ids, self.latlon[ids],
                               lambda i, j: self.wet.get(int(self.cid[i]),
                                                         int(self.cid[j]))[1:],
                               self.rules, s_win=sw)
        if len(self._gcache) > 64:
            self._gcache.clear()
        self._gcache[e] = (ids, g)
        return ids, g

    def row_city(self, e, pos):
        """Travel from the window city at `pos` to every city in the window."""
        ids, g = self.graph(e)
        d, _ = shortest_paths(g, int(pos))
        return ids, np.asarray(d, float)

    def row_point(self, e, lat, lon):
        """Travel from an arbitrary point to every city of window `e`, with the point
        inserted into the window's own graph as an extra node."""
        ids = self.ids_of(e)
        ll = np.concatenate([self.latlon[ids], [[lat, lon]]], 0)
        n = len(ll)
        memo = {}

        def wl(i, j):
            key = (i, j) if i <= j else (j, i)
            if key in memo:
                return memo[key]
            if i != -1 and j != -1:
                v = self.wet.get(int(self.cid[i]), int(self.cid[j]))[1:]
            else:
                a = n - 1 if i == -1 else int(np.nonzero(ids == i)[0][0])
                b = n - 1 if j == -1 else int(np.nonzero(ids == j)[0][0])
                pieces = self.water.wet_pieces_km(ll[a, 0], ll[a, 1], ll[b, 0], ll[b, 1])
                v = (float(sum(pieces)), float(max(pieces)) if pieces else 0.0)
            memo[key] = v
            return v

        gids = np.concatenate([ids, [-1]])
        llr = np.radians(ll)
        sw = window_scale(llr, llr, self.rules.cap_c)
        g = build_subset_graph(gids, ll, wl, self.rules, s_win=sw)
        d, _ = shortest_paths(g, n - 1)
        return ids, np.asarray(d, float)[:n - 1]

    def gc_row(self, ids, lat, lon):
        return haversine_km(lat, lon, self.latlon[ids, 0], self.latlon[ids, 1])

    def windows_containing(self, city, k):
        """Eval windows that hold `city`, most-central first -- a window where the target
        sits at the rim gives the optimiser almost no near labels."""
        hits = np.nonzero((self.corpus.city_ids == int(city)).any(1))[0]
        if len(hits) == 0:
            return np.array([], int)
        return hits[:k]

    def windows_near(self, lat, lon, k, max_km=900.0):
        """Windows with a city within `max_km` of the point -- §49 d2's reachability
        precondition, applied to window selection instead of point selection."""
        got = []
        for e in range(self.corpus.n_examples):
            ids = self.ids_of(e)
            gc = haversine_km(lat, lon, self.latlon[ids, 0], self.latlon[ids, 1])
            if gc.min() <= max_km:
                got.append(e)
            if len(got) >= k:
                break
        return np.array(got, int)


def cos(a, b):
    return float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def spread(V):
    """Pairwise spread across restart solutions: how underdetermined the problem is."""
    V = np.asarray(V, float)
    R = len(V)
    if R < 2:
        return {"n_pairs": 0}
    cs, l2 = [], []
    for i in range(R):
        for j in range(i + 1, R):
            cs.append(cos(V[i], V[j]))
            l2.append(float(np.linalg.norm(V[i] - V[j])))
    return {"n_pairs": len(cs), "cos_mean": float(np.mean(cs)),
            "cos_min": float(np.min(cs)), "cos_max": float(np.max(cs)),
            "l2_mean": float(np.mean(l2)), "l2_max": float(np.max(l2))}
