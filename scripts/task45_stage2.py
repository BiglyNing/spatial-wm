#!/usr/bin/env python3
"""
Task 45 Stage 2 -- residual-stream replication at the frozen operating point.

§11/§12's depth curves are the project's strongest positive result and are seed-0-only on
the superseded V=2,092 corpus. `runs/aug2[78]/depthcurve_t39_d64_seed{0,1,2}.json` already
replicate the plain depth curve at V=9,521 for three seeds. What has *never* been done,
and is what this script adds:

  * the **blocked-region split at every layer**, under both fold designs. If depth
    registers regions globally while the table does not, "no global frame" is a claim
    about STORAGE ONLY and §33 and the abstract need rescoping.
  * a **shuffled-label control at every layer** -- the residual-stream probes have only
    ever had an untrained-model control, and at 128 dims and 20,000 fitting tokens the
    MLP reader's capacity is exactly what needs bounding.
  * two targets the outline asks for and nobody has run: a **water-barrier indicator**
    and the **next hop**.

Layer-0 admissibility, per outline §7.2: `source_rel_xyz`, `water_barrier` and
`next_hop_xyz` are all functions of the *source*, which a pure-identity embedding cannot
know. Their layer-0 values are reported as a **pipeline check** (they must be ~0) and
never as nulls -- the outline rules them out by construction.

  python3 scripts/task45_stage2.py --seed 0 --collect
  python3 scripts/task45_stage2.py --seed 0 --probe
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                             # noqa: E402
from swm.locks import single_writer, write_json_guarded                 # noqa: E402
from swm.probes import (_fit_predict, _r2, balanced_accuracy,           # noqa: E402
                        city_folds)

EXAMPLES, CACHE, RUNS = ROOT/"data"/"examples", ROOT/"data"/"cache", ROOT/"runs"
TAG = "t28_seenwin"
REGION_FILE = CACHE / "t43_region.npz"
SCRATCH = RUNS / "aug29" / "t45_s2"


# --------------------------------------------------------------------------
def collect(seed: int, max_tokens: int, device: str) -> None:
    """Activations at every site for one seed, cached to disk so the probe grid can run
    on a CPU host while the GPUs are busy with Stage 1b."""
    import torch
    from swm.cities import load_for_corpus
    from swm.dataset import load_corpus
    from swm.model import ModelConfig, SetTransformer
    from probe_residual import collect_pair_mlp, collect_transformer

    corpus = load_corpus(EXAMPLES / TAG)
    idx = load_for_corpus(corpus.meta, CACHE)
    xyz = idx.xyz
    run_dir = RUNS / f"t39_d64_transformer_seed{seed}"
    ck = torch.load(run_dir/"ckpt_final.pt", map_location=device, weights_only=False)
    model = SetTransformer(ModelConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])

    rng = np.random.default_rng(0)
    ex = np.sort(rng.choice(corpus.n_examples, min(6000, corpus.n_examples),
                            replace=False))
    acts, cid, sid, lab, tok_ex = collect_transformer(model, corpus, ex, device,
                                                      max_tokens)
    print(f"transformer: {acts.shape}", flush=True)

    torch.manual_seed(12345)
    un = SetTransformer(ModelConfig(**ck["config"])).to(device)
    un_acts = collect_transformer(un, corpus, ex, device, max_tokens)[0]

    out = {"cid": cid, "sid": sid, "lab": lab, "tok_ex": tok_ex,
           "n_cities": np.int64(corpus.n_cities)}
    for li in range(len(acts)):
        out[f"transformer_{li}"] = acts[li].astype(np.float32)
        out[f"untrained_{li}"] = un_acts[li].astype(np.float32)
    pm_p = RUNS / f"t39_d64_pairmlp_seed0" / "net.pt"
    if pm_p.exists():
        pm = torch.load(pm_p, map_location=device, weights_only=False)
        for li, h in enumerate(collect_pair_mlp(pm, cid, sid, device)):
            out[f"pair_mlp_{li}"] = h.astype(np.float32)
        print(f"pair_mlp: {li+1} sites (seed 0 -- the only null checkpoint that exists)",
              flush=True)

    # set centroid, for the leakage control and the centroid-subtracted target
    sm = {}
    for e in np.unique(tok_ex):
        m = corpus.city_ids[e]; m = m[m >= 0]
        sm[e] = (xyz[m].sum(0), len(m))
    set_mean = np.zeros((len(cid), 3))
    other_mean = np.zeros((len(cid), 3))
    for i, e in enumerate(tok_ex):
        tot, k = sm[e]
        set_mean[i] = tot / k
        other_mean[i] = (tot - xyz[cid[i]]) / (k - 1)
    out["set_mean"] = set_mean
    out["set_centroid_0"] = other_mean.astype(np.float32)

    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / f"acts_seed{seed}.npz"
    np.savez(p, **out)
    print(f"wrote {p} ({p.stat().st_size/1e6:.0f} MB)")


# --------------------------------------------------------------------------
def collect_source(seed: int, max_tokens: int, device: str) -> None:
    """
    Activations at the **source** token, which no previous pass has probed.

    Every residual-stream result in this project reads the *destination* token. The source
    is a different site: it carries the tagged role vector, it is the token every other
    position attends to for the query, and the provenance convention has a `pos{spec}`
    slot precisely because the two are not interchangeable. `source_rel_xyz` is identically
    zero here and is excluded; `position_xyz` (the source's own city) and `pos_vs_setmean`
    are the meaningful targets.
    """
    import torch
    from swm.cities import load_for_corpus
    from swm.dataset import load_corpus
    from swm.model import ModelConfig, SetTransformer

    corpus = load_corpus(EXAMPLES / TAG)
    idx = load_for_corpus(corpus.meta, CACHE)
    xyz = idx.xyz
    ck = torch.load(RUNS / f"t39_d64_transformer_seed{seed}" / "ckpt_final.pt",
                    map_location=device, weights_only=False)
    model = SetTransformer(ModelConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    torch.manual_seed(12345)
    un = SetTransformer(ModelConfig(**ck["config"])).to(device)

    rng = np.random.default_rng(0)
    ex = np.sort(rng.choice(corpus.n_examples, min(6000, corpus.n_examples), replace=False))

    def run(m):
        m.eval()
        outs, cid, exs = None, [], []
        with torch.no_grad():
            for st in range(0, len(ex), 64):
                b = ex[st:st + 64]
                n = int(corpus.n[b].max())
                ids = torch.from_numpy(corpus.city_ids[b, :n].astype(np.int64)).to(device)
                pad = torch.from_numpy(corpus.city_ids[b, :n] >= 0).to(device)
                src = torch.zeros_like(pad)
                sp = torch.from_numpy(corpus.source_pos[b].astype(np.int64))
                src[torch.arange(len(b)), sp] = True
                states = m.hidden_states(ids, src, pad)
                r = torch.arange(len(b))
                if outs is None:
                    outs = [[] for _ in states]
                for li, h in enumerate(states):
                    outs[li].append(h[r, sp.to(device)].float().cpu().numpy())
                cid.append(corpus.city_ids[b, :n][np.arange(len(b)),
                                                  corpus.source_pos[b]])
                exs.append(np.asarray(b))
        return ([np.concatenate(o)[:max_tokens] for o in outs],
                np.concatenate(cid)[:max_tokens].astype(np.int64),
                np.concatenate(exs)[:max_tokens].astype(np.int64))

    acts, cid, tok_ex = run(model)
    un_acts, _, _ = run(un)
    print(f"source sites: {len(acts)} layers x {len(cid):,} tokens", flush=True)

    sm = {}
    for e in np.unique(tok_ex):
        m_ = corpus.city_ids[e]; m_ = m_[m_ >= 0]
        sm[e] = (xyz[m_].sum(0), len(m_))
    set_mean = np.zeros((len(cid), 3)); other = np.zeros((len(cid), 3))
    for i, e in enumerate(tok_ex):
        tot, k = sm[e]
        set_mean[i] = tot / k
        other[i] = (tot - xyz[cid[i]]) / (k - 1)

    out = {"cid": cid, "sid": cid, "lab": np.zeros(len(cid)), "tok_ex": tok_ex,
           "n_cities": np.int64(corpus.n_cities), "set_mean": set_mean,
           "set_centroid_0": other.astype(np.float32)}
    for li in range(len(acts)):
        out[f"transformer_{li}"] = acts[li].astype(np.float32)
        out[f"untrained_{li}"] = un_acts[li].astype(np.float32)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / f"acts_src_seed{seed}.npz"
    np.savez(p, **out)
    print(f"wrote {p} ({p.stat().st_size/1e6:.0f} MB)")


# --------------------------------------------------------------------------
def build_targets(z, xyz, landmass):
    """target -> (y, task, layer0_admissible)."""
    cid, sid, set_mean = z["cid"], z["sid"], z["set_mean"]
    t = {
        "position_xyz":      (xyz[cid], "regression", True),
        "pos_vs_setmean":    (xyz[cid] - set_mean, "regression", True),
        "source_rel_xyz":    (xyz[cid] - xyz[sid], "regression", False),
        "water_barrier":     ((landmass[cid] != landmass[sid]).astype(int),
                              "classification", False),
    }
    nh = next_hop(sid, cid)
    ok = nh >= 0
    t["next_hop_xyz"] = (xyz[np.where(ok, nh, 0)], "regression", False)
    t["_next_hop_mask"] = ok
    return t


def next_hop(sid: np.ndarray, cid: np.ndarray, max_len: int = 400) -> np.ndarray:
    """First city on the §30a global-proxy shortest path out of the source, per token.

    `t43_globalPred[i, j]` is j's predecessor on the i->j path, so the first hop is found
    by walking predecessors back from j until the one before i. -1 where no path exists
    (the Americas are a separate component at every operating point tested, §17/§32a), and
    those tokens are dropped from this target rather than given a fake label.
    """
    P = np.load(CACHE / "t43_globalPred.npy", mmap_mode="r")
    out = np.full(len(cid), -1, dtype=np.int64)
    cache: dict[tuple[int, int], int] = {}
    for k in range(len(cid)):
        i, j = int(sid[k]), int(cid[k])
        if i == j:
            continue
        key = (i, j)
        if key in cache:
            out[k] = cache[key]
            continue
        row = np.asarray(P[i])
        cur, prev, n = j, -1, 0
        while cur != i and cur >= 0 and n < max_len:
            prev, cur, n = cur, int(row[cur]), n + 1
        out[k] = prev if cur == i else -1
        cache[key] = out[k]
    return out


def folds_for(design: str, cid, region, n_cities, seed=0):
    """(name, fit_city_set, eval_city_set) triples, over CITIES."""
    if design == "city_random":
        return [(f"fold{i}", f_, e_) for i, (f_, e_)
                in enumerate(city_folds(n_cities, 3, seed=seed))]
    if design == "four_fit_one":
        return [(f"rest->{r}", np.nonzero(region != r)[0], np.nonzero(region == r)[0])
                for r in np.unique(region)]
    if design == "one_fit_one":
        rng = np.random.default_rng(seed)
        half = {}
        for r in np.unique(region):
            i = np.nonzero(region == r)[0]
            i = i[rng.permutation(len(i))]
            half[r] = (np.sort(i[:len(i)//2]), np.sort(i[len(i)//2:]))
        return [(f"{u}->{v}", half[u][0], half[v][1])
                for u in np.unique(region) for v in np.unique(region)]
    raise ValueError(design)


def score(x, y, task, cid, trips, rng, fit_n, ev_n, shuffled_map=None):
    """One (site, target, design) cell: mean over folds of both readers' scores."""
    acc = {}
    for _, fit_c, ev_c in trips:
        fm = np.isin(cid, fit_c); em = np.isin(cid, ev_c)
        fi, ei = np.nonzero(fm)[0], np.nonzero(em)[0]
        if len(fi) < 500 or len(ei) < 200:
            continue
        fi = rng.choice(fi, min(fit_n, len(fi)), replace=False)
        ei = rng.choice(ei, min(ev_n, len(ei)), replace=False)
        yy = y if shuffled_map is None else y[shuffled_map]
        for rd in ("linear", "mlp"):
            p = _fit_predict(x[fi], yy[fi], x[ei], task, rd, 0)
            if task == "regression":
                if p.ndim == 1:
                    p = p[:, None]
                acc.setdefault(rd, []).append(_r2(yy[ei], p))
            else:
                acc.setdefault(rd, []).append(balanced_accuracy(yy[ei], p))
    if not acc:
        return None
    return {rd: float(np.mean(v)) for rd, v in acc.items()}


# --------------------------------------------------------------------------
def probe(seed: int, designs, fit_n: int, ev_n: int, shuffle_models,
          only_targets=None, site: str = "dest") -> None:
    from swm.cities import load_for_corpus
    from swm.dataset import load_corpus
    from swm.geo import landmass_labels

    suff = "" if site == "dest" else "_src"
    z = np.load(SCRATCH / f"acts{suff}_seed{seed}.npz")
    corpus = load_corpus(EXAMPLES / TAG)
    idx = load_for_corpus(corpus.meta, CACHE)
    xyz, n_cities = idx.xyz, int(z["n_cities"])
    region = np.load(REGION_FILE)["region"].astype(int)
    lm_path = CACHE / f"landmass_50m_{corpus.meta['city_index_sha256'][:12]}.npz"
    if lm_path.exists():
        landmass = np.load(lm_path)["labels"]
    else:
        landmass, meta = landmass_labels(ROOT/"data"/"raw", CACHE,
                                         idx.df["lat"].to_numpy(),
                                         idx.df["lon"].to_numpy())
        np.savez_compressed(lm_path, labels=landmass, meta=json.dumps(meta))
    cid = z["cid"]
    tgts = build_targets(z, xyz, landmass)
    nh_mask = tgts.pop("_next_hop_mask")
    if only_targets:
        tgts = {k: v for k, v in tgts.items() if k in only_targets}
    wb = tgts.get("water_barrier")
    print(f"seed {seed} [{site}]: {len(cid):,} tokens, {len(np.unique(cid)):,} distinct "
          f"cities; targets {sorted(tgts)}; next_hop defined for {nh_mask.mean():.1%}"
          + (f"; water_barrier positive rate {wb[0].mean():.3f}" if wb else ""),
          flush=True)

    sites = []
    for m in ("transformer", "untrained", "pair_mlp"):
        li = 0
        while f"{m}_{li}" in z.files:
            sites.append((m, li)); li += 1
    sites.append(("set_centroid", 0))
    rep = {"seed": seed, "tag": TAG, "site": site, "n_tokens": int(len(cid)),
           "shuffle_models": sorted(shuffle_models),
           "region_file": str(REGION_FILE), "region_sha256": F.sha256_file(REGION_FILE),
           "fit_tokens": fit_n, "eval_tokens": ev_n, "results": []}
    rng = np.random.default_rng(0)
    for model, li in sites:
        x = z[f"{model}_{li}"]
        for tname, (y, task, adm) in tgts.items():
            keep = nh_mask if tname == "next_hop_xyz" else np.ones(len(cid), bool)
            xx, yy, cc = x[keep], y[keep], cid[keep]
            for design in designs:
                trips = folds_for(design, cc, region, n_cities)
                r = score(xx, yy, task, cc, trips, rng, fit_n, ev_n)
                if r is None:
                    continue
                rec = {"model": model, "layer": li, "target": tname, "design": design,
                       "task": task, "layer0_admissible": bool(adm),
                       "linear": r["linear"], "mlp": r["mlp"],
                       "gap": r["mlp"] - r["linear"], "n_scored": int(keep.sum())}
                if design == "city_random" and model in shuffle_models:
                    # the same control `run_probe` applies: permute the labels across
                    # samples and refit, so the difference (selectivity) says whether a
                    # score reflects the model or the reader's capacity. At 128 dims and
                    # 20,000 fitting tokens the MLP reader is exactly what needs bounding,
                    # and the residual-stream probes have never had this control.
                    shuf = np.random.default_rng(1234).permutation(len(cc))
                    s = score(xx, yy, task, cc, trips, np.random.default_rng(0),
                              fit_n, ev_n, shuffled_map=shuf)
                    if s:
                        rec["linear_shuffled"], rec["mlp_shuffled"] = s["linear"], s["mlp"]
                        rec["linear_selectivity"] = r["linear"] - s["linear"]
                        rec["mlp_selectivity"] = r["mlp"] - s["mlp"]
                rec["site"] = site
                rec["provenance"] = F.provenance(
                    f"resid_L{li}_pos_{site}" if model != "set_centroid" else "set_centroid",
                    design if design in F.FOLD_DESIGNS else "city_random",
                    "linear+mlp", tname, "none", 0, REGION_FILE.name,
                    rep["region_sha256"], f"t39_d64_transformer_seed{seed}", seed)
                rep["results"].append(rec)
                print(f"  {model:12s} L{li} {tname:16s} {design:13s} "
                      f"lin {r['linear']:+.3f}  mlp {r['mlp']:+.3f}  "
                      f"gap {r['mlp']-r['linear']:+.3f}", flush=True)
    # The output path names the designs actually run. Without this a later pass that
    # covers only one design silently overwrites an earlier pass that covered the others
    # -- the same clobbering failure the manifest rule exists to prevent, one directory
    # over.
    tag = "" if set(designs) >= {"city_random", "four_fit_one"} \
        else "_" + "+".join(sorted(designs))
    out = RUNS / "aug29" / f"t45_stage2{suff}{tag}_seed{seed}.json"
    with single_writer(out):
        write_json_guarded(out, rep)
    print(f"wrote {out}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--designs", nargs="+",
                   default=["city_random", "four_fit_one"])
    p.add_argument("--targets", nargs="+", default=None,
                   help="restrict to these targets (default: all five)")
    p.add_argument("--site", default="dest", choices=["dest", "source"],
                   help="which token position to probe. `dest` is the scored destination "
                        "token, which is what §11 and every previous pass used. `source` "
                        "is the tagged source token -- a distinct site, and the reason "
                        "the provenance convention carries a pos{spec} slot at all.")
    p.add_argument("--shuffle-models", nargs="+", default=["transformer", "pair_mlp"],
                   help="which sites get the shuffled-label control. `untrained` and "
                        "`set_centroid` are themselves controls, so a shuffled control "
                        "on them buys nothing and the MLP reader is the expensive part.")
    p.add_argument("--max-tokens", type=int, default=40_000)
    p.add_argument("--fit-tokens", type=int, default=20_000)
    p.add_argument("--eval-tokens", type=int, default=10_000)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if a.collect:
        import torch
        dev = a.device if torch.cuda.is_available() else "cpu"
        (collect_source if a.site == "source" else collect)(a.seed, a.max_tokens, dev)
    if a.probe:
        probe(a.seed, a.designs, a.fit_tokens, a.eval_tokens,
              set(a.shuffle_models), a.targets, a.site)
    if not (a.collect or a.probe):
        p.error("need --collect or --probe")
    return 0


if __name__ == "__main__":
    sys.exit(main())
