#!/usr/bin/env python3
"""
Task 60 -- collect residual-stream activations for ONE subject at ALL sites.

Split out from the probe fitting deliberately. Every subject is read at the SAME
(example, token) sites -- the site list is a property of the corpus, not of the model --
so the sites file is written once and every later subject ASSERTS against its sha.
That is what lets Block A and Block B be compared cell-for-cell.

    python3 scripts/t60_collect.py --subject model_seed0
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from t60_common import (ACTS, RUNS, SUBJECTS, EVAL_TAG, UNTRAINED_SEED,   # noqa: E402
                        load_eval_corpus, sha16, site_names, build_targets)
from swm.model import ModelConfig, SetTransformer                         # noqa: E402


def collect_transformer(model, corpus, ex_idx, device, max_tokens):
    """Residual stream at every site. Lifted verbatim from probe_residual.collect_transformer
    -- same batching, same keep-mask, same truncation -- so the sites are the §11 sites."""
    model.eval()
    outs, cid, sid, lab, exs = None, [], [], [], []
    got = 0
    with torch.no_grad():
        for start in range(0, len(ex_idx), 64):
            batch = ex_idx[start:start + 64]
            n = int(corpus.n[batch].max())
            ids = torch.from_numpy(corpus.city_ids[batch, :n].astype(np.int64)).to(device)
            pad = torch.from_numpy(corpus.city_ids[batch, :n] >= 0).to(device)
            src = torch.zeros_like(pad)
            sp = torch.from_numpy(corpus.source_pos[batch].astype(np.int64))
            src[torch.arange(len(batch)), sp] = True
            states = model.hidden_states(ids, src, pad)
            keep = (corpus.valid[batch, :n])
            b_i, t_i = np.nonzero(keep)
            if not len(b_i):
                continue
            if outs is None:
                outs = [[] for _ in states]
            for li, h in enumerate(states):
                outs[li].append(h[b_i, t_i].float().cpu().numpy())
            cid.append(corpus.city_ids[batch, :n][b_i, t_i])
            sid.append(corpus.city_ids[batch, corpus.source_pos[batch]][b_i])
            lab.append(corpus.log_dist[batch, :n][b_i, t_i])
            exs.append(np.asarray(batch)[b_i])
            got += len(b_i)
            if got >= max_tokens:
                break
    acts = [np.concatenate(o)[:max_tokens] for o in outs]
    return (acts, np.concatenate(cid)[:max_tokens].astype(np.int64),
            np.concatenate(sid)[:max_tokens].astype(np.int64),
            np.concatenate(lab)[:max_tokens].astype(np.float64),
            np.concatenate(exs)[:max_tokens].astype(np.int64))


def collect_pairmlp(ck, cid, sid, device):
    """Hidden activations of the pair MLP at the SAME (source, destination) sites.
    §28f/§13: `net.pt` was never a loadable artifact; the state dict lives under
    ckpt_final.pt['model']."""
    import torch.nn as nn
    d_embed, hidden, n_hidden = ck["d_embed"], ck["hidden"], ck["n_hidden"]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(ck["n_cities"], d_embed)
            layers, d_in = [], 2 * d_embed
            for _ in range(n_hidden):
                layers += [nn.Linear(d_in, hidden), nn.GELU()]
                d_in = hidden
            layers.append(nn.Linear(d_in, 1))
            self.mlp = nn.Sequential(*layers)

    net = Net()
    net.load_state_dict(ck["model"])
    net.to(device).eval()
    outs = None
    with torch.no_grad():
        for s in range(0, len(cid), 4096):
            i = torch.from_numpy(sid[s:s + 4096]).to(device)
            j = torch.from_numpy(cid[s:s + 4096]).to(device)
            h = torch.cat([net.embed(i), net.embed(j)], dim=-1)
            states = [h]
            for m in net.mlp:
                h = m(h)
                if isinstance(m, nn.GELU):
                    states.append(h)
            if outs is None:
                outs = [[] for _ in states]
            for li, hh in enumerate(states):
                outs[li].append(hh.float().cpu().numpy())
    return [np.concatenate(o) for o in outs]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True, choices=sorted(SUBJECTS))
    p.add_argument("--examples", type=int, default=3000)
    p.add_argument("--max-tokens", type=int, default=90_000)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    spec = SUBJECTS[a.subject]
    t0 = time.time()
    device = a.device if torch.cuda.is_available() else "cpu"
    ACTS.mkdir(parents=True, exist_ok=True)
    corpus, idx = load_eval_corpus()
    xyz = idx.xyz

    rng = np.random.default_rng(0)
    n_ex = min(a.examples, corpus.n_examples)
    ex_idx = np.sort(rng.choice(corpus.n_examples, n_ex, replace=False))

    run_dir = RUNS / spec["dir"]
    ck_p = run_dir / "ckpt_final.pt"
    if not ck_p.exists():
        raise SystemExit(f"no checkpoint at {ck_p}")
    ck = torch.load(ck_p, map_location=device, weights_only=False)

    # Every subject needs the transformer site list to exist (the pair MLP is probed at
    # the SAME token sites), so the transformer pass runs first in all cases.
    base_cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
    if spec["kind"] == "untrained":
        torch.manual_seed(UNTRAINED_SEED)
        model = SetTransformer(ModelConfig(**base_cfg["model"])).to(device)
        ck_label = f"untrained(torch.manual_seed={UNTRAINED_SEED})"
    elif spec["kind"] == "transformer":
        model = SetTransformer(ModelConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        ck_label = f"{spec['dir']}/ckpt_final.pt"
    else:                                     # pair MLP: use the baseline for the sites
        model = SetTransformer(ModelConfig(**base_cfg["model"])).to(device)
        sd = torch.load(RUNS / "t39_d64_transformer_seed0" / "ckpt_final.pt",
                        map_location=device, weights_only=False)["model"]
        model.load_state_dict(sd)
        ck_label = f"{spec['dir']}/ckpt_final.pt"

    acts, cid, sid, lab, tok_ex = collect_transformer(model, corpus, ex_idx, device,
                                                      a.max_tokens)
    if spec["kind"] == "pairmlp":
        acts = collect_pairmlp(ck, cid, sid, device)

    # ---- the site invariant -------------------------------------------------------
    site_sha = sha16(np.concatenate([cid, sid, tok_ex]))
    sites_p = ACTS / "sites.npz"
    if sites_p.exists():
        z = np.load(sites_p)
        if str(z["site_sha"]) != site_sha:
            raise SystemExit(f"SITE MISMATCH: {a.subject} gives {site_sha}, "
                             f"sites.npz holds {str(z['site_sha'])}. Every subject must "
                             f"be read at identical (example, token) sites.")
    else:
        targets, set_mean, other_mean = build_targets(xyz, cid, sid, tok_ex, corpus)
        np.savez_compressed(sites_p, cid=cid, sid=sid, lab=lab, tok_ex=tok_ex,
                            site_sha=site_sha, set_mean=set_mean, other_mean=other_mean,
                            **{f"y_{k}": v for k, v in targets.items()})
        print(f"wrote {sites_p}  site_sha={site_sha}")

    out = ACTS / f"{a.subject}.npz"
    np.savez(out, **{f"s{i}": A.astype(np.float32) for i, A in enumerate(acts)},
             n_sites=len(acts), site_sha=site_sha,
             meta=json.dumps({"subject": a.subject, "kind": spec["kind"],
                              "block": spec["block"], "role": spec["role"],
                              "checkpoint": ck_label, "eval_tag": EVAL_TAG,
                              "trained_on": "t28 fresh-per-batch stream @ operating point",
                              "evaluated_on": f"{EVAL_TAG} (held-out windows)",
                              "n_examples": int(len(np.unique(tok_ex))),
                              "n_tokens": int(len(cid)),
                              "sites": site_names(spec["kind"], len(acts)),
                              "widths": [int(A.shape[1]) for A in acts],
                              "secs": round(time.time() - t0, 1)}))
    print(f"{a.subject}: {len(acts)} sites x {len(cid):,} tokens, "
          f"widths {[A.shape[1] for A in acts]}  [{time.time()-t0:.0f}s] -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
