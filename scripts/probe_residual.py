#!/usr/bin/env python3
"""
§7.2 stage 2 -- probes on the RESIDUAL STREAM, at every layer.

  python3 scripts/probe_residual.py --tag main2k --run full --seed 0

Stage 1 (`run_probes.py`) probed `embed.weight` and found local structure with no global
frame. That result does not settle the question, for a reason visible in stage 1's own
numbers: the *set-blind pair MLP* -- which cannot route, cannot see the set, and is a
pairwise lookup by construction -- scored 0.323 on embedding positionality against the
transformer's 0.381, while losing to it by 29.7 points on the task. Almost all of the
transformer's advantage is therefore somewhere other than the embedding table, and
"no map in the embedding table" is not the same claim as "no map".

Four targets, chosen so the layer curve is interpretable:

  position_xyz     the token's own city. Exists at layer 0 by construction.
  source_rel_xyz   token position MINUS the tagged source's position.
  source_xyz       the tagged source's position, read at a NON-source token.
  log_dist         the label itself.

`source_rel_xyz` and `source_xyz` cannot exist at layer 0: the embedding is a pure
function of city identity and knows nothing of which token was tagged. Any accuracy on
them is necessarily assembled in context, which makes them the cleanest available test
of whether position is constructed rather than stored.

The pair MLP is probed through the identical grid at each of its hidden layers. Its
input is (source, destination), so its hidden activations are pair-conditioned exactly
as the transformer's destination-token activations are, and every target above is
defined for it. Anywhere the transformer is probed, it is probed too.

Fit and eval cities are disjoint, as in stage 1 -- a token is scored only if its city
was never in the fitting fold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from swm.locks import single_writer, write_json_guarded
from swm.cities import load_for_corpus  # noqa: E402
from swm.dataset import load_corpus  # noqa: E402
from swm.model import ModelConfig, SetTransformer  # noqa: E402
from swm.probes import _fit_predict, _r2, city_folds, km_error  # noqa: E402

EXAMPLES = ROOT / "data" / "examples"
CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"


def collect_transformer(model, corpus, ex_idx, device, max_tokens):
    """
    Residual stream at every layer for a sample of (example, token) sites.

    Returns acts [L+1, T, d_model], and the per-site bookkeeping needed by the targets:
    the token's city, the example's source city, and the label.
    """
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
            states = model.hidden_states(ids, src, pad)      # list of [B, n, d]

            # score only real, non-source, labelled destinations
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
    acts = np.stack([np.concatenate(o)[:max_tokens] for o in outs])
    return (acts, np.concatenate(cid)[:max_tokens].astype(np.int64),
            np.concatenate(sid)[:max_tokens].astype(np.int64),
            np.concatenate(lab)[:max_tokens].astype(np.float64),
            np.concatenate(exs)[:max_tokens].astype(np.int64))


def collect_pair_mlp(ck, cid, sid, device):
    """Hidden activations of the pair MLP for the SAME (source, destination) sites."""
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
    net.load_state_dict(ck["net"])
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
    # layer widths differ (L0 is 2*d_embed, hidden layers are `hidden`), so this
    # must stay a list -- np.stack would demand a rectangle it will never get.
    return [np.concatenate(o) for o in outs]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main2k")
    p.add_argument("--run", default="full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--examples", type=int, default=6000)
    p.add_argument("--max-tokens", type=int, default=60_000)
    p.add_argument("--fit-tokens", type=int, default=20_000)
    p.add_argument("--eval-tokens", type=int, default=10_000)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--run-dir", default=None,
                   help="explicit transformer run directory. The default composes it "
                        "as runs/{tag}_{run}_seed{seed}, which assumes the corpus tag "
                        "and the run share a stem. Under fresh-per-batch they do not: "
                        "the model trains on a stream and is *evaluated* on a frozen "
                        "eval set exported under its own tag (§28d), so the two names "
                        "are independent and the run directory has to be said.")
    p.add_argument("--pairmlp-dir", default=None,
                   help="explicit pair-MLP run directory (expects net.pt inside)")
    p.add_argument("--out", default=None, help="output json path")
    args = p.parse_args(argv)

    device = args.device if torch.cuda.is_available() else "cpu"
    corpus = load_corpus(EXAMPLES / args.tag)
    idx = load_for_corpus(corpus.meta, CACHE)
    xyz = idx.xyz
    n_cities = corpus.n_cities

    run_dir = (Path(args.run_dir) if args.run_dir
               else RUNS / f"{args.tag}_{args.run}_seed{args.seed}")
    ck_p = run_dir / "ckpt_final.pt"
    if not ck_p.exists():
        raise SystemExit(f"no checkpoint at {ck_p}")
    ck = torch.load(ck_p, map_location=device, weights_only=False)
    model = SetTransformer(ModelConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])

    rng = np.random.default_rng(0)
    n_ex = min(args.examples, corpus.n_examples)
    if n_ex < args.examples:
        print(f"note: corpus has {corpus.n_examples:,} examples; sampling all of them "
              f"rather than the requested {args.examples:,}", flush=True)
    ex_idx = np.sort(rng.choice(corpus.n_examples, n_ex, replace=False))
    print(f"collecting activations from {n_ex:,} examples "
          f"(cap {args.max_tokens:,} tokens)…", flush=True)
    acts, cid, sid, lab, tok_ex = collect_transformer(model, corpus, ex_idx, device,
                                                      args.max_tokens)
    ex_used = np.unique(tok_ex)
    print(f"transformer: {acts.shape[0]} sites x {acts.shape[1]:,} tokens "
          f"x {acts.shape[2]} dims", flush=True)

    tables = {"transformer": acts}
    pm_p = (Path(args.pairmlp_dir) / "net.pt" if args.pairmlp_dir
            else RUNS / f"{args.tag}_pairmlp_seed{args.seed}" / "net.pt")
    if pm_p.exists():
        pm = torch.load(pm_p, map_location=device, weights_only=False)
        tables["pair_mlp"] = collect_pair_mlp(pm, cid, sid, device)
        print(f"pair_mlp   : {len(tables['pair_mlp'])} sites", flush=True)
    else:
        print(f"note: {pm_p} missing -- pair MLP not probed (retrain to produce it)")

    # untrained transformer, same sites
    torch.manual_seed(12345)
    un = SetTransformer(ModelConfig(**ck["config"])).to(device)
    tables["untrained"] = collect_transformer(un, corpus, ex_idx, device,
                                              args.max_tokens)[0]

    # ---- set-composition controls -------------------------------------------------
    # The set is a GEOGRAPHIC WINDOW, so which cities are present already localizes a
    # token. A randomly-initialized transformer mixes that information through attention
    # and scores far above zero on position -- measured, not assumed. Two controls:
    #
    #   set_centroid  a non-model reference whose only feature is the true mean position
    #                 of the OTHER cities in the set. Whatever it scores is obtainable
    #                 from set membership with no learning of any kind.
    #   pos_vs_setmean  the token's position MINUS its set's true centroid. Set identity
    #                 is constant within a set, so it cannot help; only city-specific
    #                 in-context information can.
    set_mean = np.zeros((len(cid), 3))
    other_mean = np.zeros((len(cid), 3))
    sm = {}
    for ei in np.unique(tok_ex):
        m = corpus.city_ids[ei]
        m = m[m >= 0]
        sm[ei] = xyz[m].sum(0), len(m)
    for i, ei in enumerate(tok_ex):
        tot, k = sm[ei]
        set_mean[i] = tot / k
        other_mean[i] = (tot - xyz[cid[i]]) / (k - 1)

    targets = {
        "position_xyz": xyz[cid],
        "source_rel_xyz": xyz[cid] - xyz[sid],
        "source_xyz": xyz[sid],
        "pos_vs_setmean": xyz[cid] - set_mean,
        "log_dist": lab[:, None],
    }
    tables["set_centroid"] = [other_mean]

    folds = city_folds(n_cities, args.folds, seed=0)
    report = {"tag": args.tag, "run": args.run, "seed": args.seed,
              "n_tokens": int(len(cid)), "results": []}

    for model_name, A in tables.items():
        for li in range(len(A)):
            X = A[li]
            for tname, Y in targets.items():
                accum = {}
                for fit_c, ev_c in folds:
                    fmask = np.isin(cid, fit_c)
                    emask = ~fmask
                    fi = np.nonzero(fmask)[0]
                    ei = np.nonzero(emask)[0]
                    if len(fi) < 500 or len(ei) < 200:
                        continue
                    fi = rng.choice(fi, min(args.fit_tokens, len(fi)), replace=False)
                    ei = rng.choice(ei, min(args.eval_tokens, len(ei)), replace=False)
                    for reader in ("linear", "mlp"):
                        pr = _fit_predict(X[fi], Y[fi], X[ei], "regression", reader, 0)
                        if pr.ndim == 1:
                            pr = pr[:, None]
                        accum.setdefault(reader, []).append(_r2(Y[ei], pr))
                        if reader == "mlp" and tname == "position_xyz":
                            accum.setdefault("km", []).append(
                                float(np.median(km_error(pr, Y[ei]))))
                if not accum:
                    continue
                rec = {"model": model_name, "layer": li, "target": tname,
                       "linear": float(np.mean(accum["linear"])),
                       "mlp": float(np.mean(accum["mlp"])),
                       "linear_sd": float(np.std(accum["linear"])),
                       "mlp_sd": float(np.std(accum["mlp"]))}
                if "km" in accum:
                    rec["mlp_km_median"] = float(np.mean(accum["km"]))
                rec["gap"] = rec["mlp"] - rec["linear"]
                report["results"].append(rec)
                print(f"  {model_name:12s} L{li} {tname:15s} "
                      f"linear {rec['linear']:+.3f}  MLP {rec['mlp']:+.3f}  "
                      f"gap {rec['gap']:+.3f}"
                      + (f"  km {rec['mlp_km_median']:,.0f}" if "km" in accum else ""),
                      flush=True)

    out = Path(args.out) if args.out else (
        RUNS / f"probes_{args.tag}" / f"residual_seed{args.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(out):
        write_json_guarded(out, report)

    # -- depth curves --------------------------------------------------
    print("\n" + "=" * 78)
    print("DEPTH CURVE (MLP reader R^2). source_rel/source_xyz cannot exist at L0.")
    print("=" * 78)
    for tname in targets:
        print(f"\n  {tname}")
        for model_name in tables:
            rows = sorted([r for r in report["results"]
                           if r["model"] == model_name and r["target"] == tname],
                          key=lambda r: r["layer"])
            if rows:
                print(f"    {model_name:12s} " +
                      " ".join(f"L{r['layer']}:{r['mlp']:+.3f}" for r in rows))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
