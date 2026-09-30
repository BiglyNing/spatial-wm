#!/usr/bin/env python3
"""
Train at the §26h operating point on freshly generated batches (§28d).

  python scripts/train_fresh.py --run t28 --seed 0 --steps 30000 --workers 20
  python scripts/train_fresh.py --run t28 --seed 0 --arch pairmlp     # the null

Differs from `scripts/train_model.py` in where the examples come from and nowhere else.
There is no saved corpus: window centres are fixed and split into train/held-out once,
and every training batch is drawn fresh from the training centres, so no example is ever
seen twice. Two frozen eval sets are drawn once and reused by every seed and every
architecture, because a metric is only comparable across runs if the exam is identical:

  seenwin   fresh subsets from *training* centres -- windows the model has trained on,
            subsets and labels it has not. This is what Split A was trying to measure,
            without the 43 epochs of example reuse that made it ambiguous (§27d).
  heldwin   subsets from centres held out entirely -- regions never trained on. This is
            the split that only becomes available once centres are the fixed object,
            and it is a strictly harder question than Split A ever asked.

Split B (held-out *pairs*) is deliberately not implemented here: under fresh generation
a pair mask has to be applied at draw time rather than to a fixed corpus, which is a
different mechanism with different semantics, and pretending the old Split B carries
over would be the §26c error of quoting one number for two arms.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import ConstantInputWarning

warnings.filterwarnings("ignore", category=ConstantInputWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from swm.evaluate import build_triplets, evaluate, triplet_accuracy  # noqa: E402
from swm.locks import single_writer  # noqa: E402
from swm.generate import GenConfig  # noqa: E402
from swm.graph import EdgeRules  # noqa: E402
from swm.model import ModelConfig  # noqa: E402
from swm.splits import PairHoldout  # noqa: E402
from swm.stream import (StreamSpec, corpus_from_packed, draw_frozen_eval,  # noqa: E402
                        load_packed, save_packed, split_centres)
from swm.train import (TrainConfig, fit_label_stats, predict_corpus,  # noqa: E402
                       train_stream)

CACHE, RAW, RUNS = ROOT/"data"/"cache", ROOT/"data"/"raw", ROOT/"runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flat(v, key))
        else:
            out[key] = v
    return out


def config_diff(old: dict, new: dict) -> tuple[list[str], list[str]]:
    """
    Machine-generated diff of two run configs -> (real entries, schema no-ops).

    A "schema no-op" is a key the older config predates entirely whose value in the new
    config is `None` -- the feature switched off, which is what the older run did by not
    having it. `stream.pair_holdout` and `stream.aux` are both in that class for any run
    that predates Task 43. Every other difference, including any key that vanished, is a
    real entry and counts against the single-change requirement.
    """
    fo, fn = _flat(old), _flat(new)
    real, noop = [], []
    for k in sorted(set(fo) | set(fn)):
        a, b = fo.get(k, "<absent>"), fn.get(k, "<absent>")
        if a == b:
            continue
        line = f"{k}: {a!r} -> {b!r}"
        if a == "<absent>" and b is None:
            noop.append(line)
        else:
            real.append(line)
    return real, noop


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="t28")
    p.add_argument("--shared-run", default=None,
                   help="which run family owns the frozen eval sets, triplet exams and "
                        "label statistics. Defaults to --run. Point every arm of a "
                        "sweep at ONE shared family: a metric is only comparable across "
                        "architectures if the exam is identical, and redrawing the eval "
                        "set per arm would silently give each width its own.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=30_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--arch", default="transformer", choices=["transformer", "pairmlp"])
    # model
    p.add_argument("--d-embed", type=int, default=16)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=512)
    # operating point
    p.add_argument("--alpha", type=float, default=19.0247)
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--radius", type=float, default=3000.0)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--holdout-frac", type=float, default=0.10)
    p.add_argument("--centre-split-seed", type=int, default=0)
    p.add_argument("--eval-examples", type=int, default=3000)
    p.add_argument("--label-stat-examples", type=int, default=5000)
    p.add_argument("--pair-holdout-frac", type=float, default=0.05,
                   help="Split B: share of city PAIRS whose labels are withheld from "
                        "the training loss everywhere they appear (§30b). 0 disables.")
    p.add_argument("--pair-holdout-seed", type=int, default=0,
                   help="must be identical across every arm being compared, or the "
                        "arms are scored on different held-out pairs")
    p.add_argument("--wet-cache", default=str(CACHE/"wet_50m.sqlite"))
    # Task 43 Stage 2: cross-region auxiliary examples, training stream only.
    p.add_argument("--aux-kind", default=None,
                   choices=["skeleton_route", "direct"],
                   help="mix cross-region auxiliary examples into the TRAINING stream. "
                        "'skeleton_route' sites a thin skeleton on the admissible "
                        "route and labels everything by subset Dijkstra (no "
                        "memorisation cost, no mix cap); 'direct' labels cross-cluster "
                        "pairs with their true full-graph distance, which is "
                        "memorisable and capped at ~5% by §31e. Eval sets never "
                        "contain auxiliary examples.")
    p.add_argument("--aux-frac", type=float, default=0.0,
                   help="share of accepted training examples of the auxiliary type")
    p.add_argument("--aux-cache-dir", default=None,
                   help="directory holding t43_globalD.npy / t43_globalPred.npy / "
                        "t43_globaledges.npz / t43_region.npz. Defaults to the wet "
                        "cache's directory, because these are memory-mapped and read "
                        "randomly by every worker -- over NFS that is the same "
                        "pathology as the sqlite cache (§28d).")
    p.add_argument("--aux-sep-min-km", type=float, default=3000.0)
    p.add_argument("--aux-r-cluster-km", type=float, default=500.0)
    # Task 45 Stage 1 -- config inheritance and the single-entry initialiser override.
    p.add_argument("--from-config", default=None,
                   help="inherit every operating-point and model setting from an "
                        "existing run's config.json instead of from these defaults. "
                        "The point is that nothing is retyped: an arm that differs "
                        "from its baseline in a setting nobody meant to change is the "
                        "failure mode this exists to make impossible.")
    p.add_argument("--embed-init", default=None,
                   help=".npz holding E_init [V, d_embed], written over the random "
                        "embedding draw. THE ONLY config entry the prior-injected arm "
                        "changes.")
    p.add_argument("--embed-pin", default=None,
                   help=".npz holding P [V, d_embed] and R [d_embed, k]. The table's "
                        "component inside span(R) is held frozen at P after every "
                        "optimizer step; the orthogonal complement trains freely. "
                        "Task 46 Arm 1. The second of the two config entries that arm "
                        "changes.")
    p.add_argument("--city-frame", default=None,
                   help="override the frozen vocabulary parquet (filename under "
                        "data/cache). Task 62 A3 is the only arm that may use this: it "
                        "inserts duplicate-coordinate tokens, so V changes and the "
                        "window-scale table must change with it. Requires "
                        "--window-scales-tag, because a frame and a scale table that "
                        "disagree is exactly the silent failure this pair exists to "
                        "prevent.")
    p.add_argument("--window-scales-tag", default="pop50k",
                   help="stem tag for the precomputed window-scale table, i.e. "
                        "runs/aug21/win_<tag>_r<radius>_c4.*.npy")
    p.add_argument("--pairmlp-hidden", type=int, default=None,
                   help="force the pair-MLP null's hidden width instead of deriving it "
                        "from the transformer's parameter budget (742). Task 46 Arm 2 "
                        "uses 128 to match the transformer's RESIDUAL STREAM, which "
                        "breaks parameter matching on purpose: §11a's level comparison "
                        "was only ever run width-mismatched. Ignored unless "
                        "--arch pairmlp.")
    p.add_argument("--emb-snapshots", default=None,
                   help="comma-separated steps at which to save the embedding table to "
                        "run_dir/emb/. Instrumentation: deliberately not a config field")
    p.add_argument("--dry-run", action="store_true",
                   help="build the config and print the machine diff against "
                        "--from-config, then exit without training. Task 48 uses this "
                        "to prove every arm of a sweep differs from its baseline in "
                        "exactly the one intended entry BEFORE committing GPU-days to "
                        "it, rather than discovering a second entry afterwards.")
    p.add_argument("--config-diff-max", type=int, default=1,
                   help="refuse to train if the config diff against --from-config has "
                        "more than this many real entries")
    args = p.parse_args(argv)

    inherited = None
    if args.from_config:
        inherited = json.loads(Path(args.from_config).read_text())
        m, t, st = inherited["model"], inherited["train"], inherited["stream"]
        er, gc = st["edge_rules"], st["gen_config"]
        # An option typed on the command line beats the inherited value; everything else
        # is inherited. The first draft had inheritance win unconditionally, which
        # silently swallowed `--steps 2000` on the pilot -- the same class of mismatch
        # this whole mechanism exists to prevent, pointing the other way. Whatever is
        # overridden is named in the diff, so nothing can move unannounced.
        given = {tok.split("=")[0].lstrip("-").replace("-", "_")
                 for tok in (argv if argv is not None else sys.argv[1:])
                 if tok.startswith("--")}

        def take(name, value):
            if name in given:
                print(f"  explicit --{name.replace('_', '-')} "
                      f"{getattr(args, name)!r} overrides inherited {value!r}")
                return getattr(args, name)
            return value

        args.d_embed = take("d_embed", m["d_embed"])
        args.d_model = take("d_model", m["d_model"])
        args.layers = take("layers", m["n_layers"])
        args.heads = take("heads", m["n_heads"])
        args.d_ff = take("d_ff", m["d_ff"])
        args.steps = take("steps", t["steps"])
        args.batch_size = take("batch_size", t["batch_size"])
        args.lr = take("lr", t["lr"])
        args.eval_every = take("eval_every", t["eval_every"])
        args.k = take("k", er["k"])
        args.alpha = take("alpha", er["alpha"])
        args.w_km = take("w_km", er["w_km"])
        args.n = take("n", gc["n_min"])
        args.radius = take("radius", gc["radius_km_lo"])
        args.workers = take("workers", st["n_workers"])
        args.pair_holdout_frac = take(
            "pair_holdout_frac",
            (st.get("pair_holdout") or {}).get("frac", 0.0)
            if st.get("pair_holdout") else 0.0)
        # n_centres pins the centre split; assert rather than assume it reproduces
        args._want_n_centres = st["n_centres"]
        args._want_centres_sha = st["centres_sha"]
        print(f"inheriting config from {args.from_config}")

    rules = EdgeRules(k=args.k, alpha=args.alpha, w_km=args.w_km, water_rule="max",
                      cap_mode="winlocal", cap_c=4, cap_f="max")
    cfg = GenConfig(n_min=args.n, n_max=args.n, pool_min=20,
                    radius_km_lo=args.radius, radius_km_hi=args.radius,
                    detour_tau=1.3, min_reach_frac=0.5)

    import pandas as pd
    frame_name = args.city_frame or FRAME
    if (args.city_frame is not None) == (args.window_scales_tag == "pop50k"):
        raise SystemExit(
            "--city-frame and --window-scales-tag must be given together: a changed "
            "vocabulary needs its own precomputed window-scale table, and reusing "
            "pop50k's would misalign every cap in the corpus silently.")
    cities = CACHE / frame_name
    if not cities.exists():
        raise SystemExit(f"city frame {cities} does not exist")
    V = len(pd.read_parquet(cities, columns=["lat"]))
    train_c, held_c = split_centres(V, args.holdout_frac, seed=args.centre_split_seed)
    print(f"V={V:,}  train centres {len(train_c):,}  held-out {len(held_c):,}")
    if inherited is not None:
        from swm.stream import _sha_of
        got = _sha_of(train_c)
        if (len(train_c) != args._want_n_centres or got != args._want_centres_sha):
            # A CHANGED VOCABULARY changes the centre split by construction -- V is the
            # split's domain. That is the one legitimate way this assertion can fail, and
            # it is only legitimate when the frame change was asked for explicitly. The
            # arm is then NOT exam-comparable to the inherited baseline, so it must also
            # own its eval sets: --shared-run has to name a family of its own, or the
            # arm would be scored on an exam drawn over a different vocabulary.
            if args.city_frame is None:
                raise SystemExit(
                    f"inherited config expects {args._want_n_centres:,} training centres "
                    f"with sha {args._want_centres_sha}, this build produced "
                    f"{len(train_c):,} with sha {got}. The centre split is not "
                    f"reproducing; refusing to train an arm that is not comparable.")
            if (args.shared_run or args.run) == inherited.get(
                    "stream", {}).get("shared_run", "t28") or (
                    args.shared_run or args.run) == "t28":
                raise SystemExit(
                    "--city-frame changes V, so this arm cannot share t28's exam. "
                    "Give it its own --shared-run.")
            print(f"  centre split DIFFERS from the inherited run by construction "
                  f"({args._want_n_centres:,} sha {args._want_centres_sha} -> "
                  f"{len(train_c):,} sha {got}): --city-frame changed the vocabulary. "
                  f"This arm is scored on its OWN exam "
                  f"(--shared-run {args.shared_run or args.run}) and its accuracy is "
                  f"NOT directly comparable to the baseline's.")
        else:
            print(f"  centre split reproduces inherited run exactly (sha {got})")

    holdout = (PairHoldout(V, args.pair_holdout_frac, args.pair_holdout_seed)
               if args.pair_holdout_frac > 0 else None)
    if holdout is not None:
        print(f"Split B: {args.pair_holdout_frac:.1%} of pairs withheld "
              f"(seed {args.pair_holdout_seed}, rule-based, no state)")

    AUXDIR = Path(args.aux_cache_dir) if args.aux_cache_dir \
        else Path(args.wet_cache).parent
    aux = None
    if args.aux_kind and args.aux_frac > 0:
        for f in ("t43_globalD.npy", "t43_globalPred.npy", "t43_globaledges.npz",
                  "t43_region.npz"):
            if not (AUXDIR / f).exists():
                raise SystemExit(f"{AUXDIR/f} missing -- run .scratch/prep_host.sh "
                                 "on this host before launching an auxiliary arm")
        from swm.crossregion import AuxSpec
        aux = AuxSpec(kind=args.aux_kind, frac=args.aux_frac,
                      n_total=args.n, sep_min_km=args.aux_sep_min_km,
                      r_cluster_km=args.aux_r_cluster_km).as_dict()
        print(f"auxiliary type: {args.aux_kind} at {args.aux_frac:.1%} of the "
              f"training mix (eval sets unchanged)")

    spec = StreamSpec(
        cities_path=cities, cache_dir=CACHE, raw_dir=RAW,
        wet_cache_path=Path(args.wet_cache), rules=rules, cfg=cfg, centres=train_c,
        aux=aux,
        aux_edges_path=str(AUXDIR/"t43_globaledges.npz"),
        aux_dist_path=str(AUXDIR/"t43_globalD.npy"),
        aux_region_path=str(AUXDIR/"t43_region.npz"),
        window_scales_stem=str(RUNS/"aug21" /
                               f"win_{args.window_scales_tag}_r{args.radius:.0f}_c4"),
        pair_holdout=holdout.as_dict() if holdout else None,
        batch_size=args.batch_size, n_max=args.n, seed=args.seed,
        n_workers=args.workers)

    # -- frozen eval sets and label stats, shared by every seed and architecture --
    shared = RUNS / f"{args.shared_run or args.run}_shared"
    shared.mkdir(parents=True, exist_ok=True)
    eval_sets = {}
    for name, centres in (("seenwin", train_c), ("heldwin", held_c)):
        path = shared / f"eval_{name}.npz"
        if not path.exists():
            print(f"drawing frozen eval set '{name}' ({args.eval_examples:,}) ...",
                  flush=True)
            packed = draw_frozen_eval(spec, centres, args.eval_examples,
                                      seed=90000 + len(name))
            save_packed(path, packed, {"centres": name,
                                       "n_centres": int(len(centres)),
                                       "n_examples": args.eval_examples,
                                       "edge_rules": rules.as_dict(),
                                       "gen_config": cfg.as_dict()})
        eval_sets[name] = load_packed(path)
        print(f"  {name}: {len(eval_sets[name]['n']):,} examples")

    stats_path = shared / "label_stats.json"
    if stats_path.exists():
        st = json.loads(stats_path.read_text())
        y_mean, y_std = st["y_mean"], st["y_std"]
    else:
        print("fitting label normalization on a warm-up draw ...", flush=True)
        y_mean, y_std = fit_label_stats(spec, n_examples=args.label_stat_examples)
        stats_path.write_text(json.dumps(
            {"y_mean": y_mean, "y_std": y_std,
             "n_examples": args.label_stat_examples}, indent=2))
    print(f"label norm: mean {y_mean:.4f}  sd {y_std:.4f}")

    # -- frozen triplet exams, built once from the frozen eval sets --------------
    triplets = {}
    from swm.evaluate import TripletSet
    for name in eval_sets:
        corpus = corpus_from_packed(eval_sets[name], {"n_cities": V})
        # Split A analogue: candidates drawn from SUPERVISED positions only.
        # Split B:          candidates drawn from WITHHELD positions only -- pairs the
        #                   model was never supervised on anywhere. `position_mask` is
        #                   what makes these two different exams rather than the same
        #                   triples reported twice (§4.3).
        variants = {name: None}
        if holdout is not None:
            hb = np.zeros_like(corpus.valid)
            for e in range(corpus.n_examples):
                k = int(corpus.n[e])
                hb[e, :k] = holdout.mask_for_example(corpus.city_ids[e, :k],
                                                     int(corpus.source_pos[e]))
            variants = {name: ~hb, f"{name}_splitB": hb}
        for vname, pmask in variants.items():
            tp = shared / f"triplets_{vname}.npz"
            if not tp.exists():
                ts = build_triplets(corpus, np.arange(corpus.n_examples),
                                    min_margin=0.10, per_example=40, seed=7,
                                    position_mask=pmask)
                ts.save(tp)
            triplets[vname] = (corpus, TripletSet.load(tp))
            print(f"  triplets {vname}: {len(triplets[vname][1]):,} "
                  f"({int(triplets[vname][1].adversarial.sum()):,} adversarial)")

    # Export the frozen eval sets in corpus-shard layout. `load_corpus` is what every
    # downstream analysis speaks -- the residual probes, the behavioural
    # reconstruction, the baselines -- and writing the eval set in that layout is what
    # lets the depth curve run against a streamed model with no new flag anywhere.
    for name in eval_sets:
        ex_dir = ROOT/"data"/"examples"/f"{args.shared_run or args.run}_{name}"
        shard = ex_dir/"shard_00000.npz"
        if not shard.exists():
            ex_dir.mkdir(parents=True, exist_ok=True)
            # Real hashes, not blanks: `load_for_corpus` skips verification when the
            # hash is empty, so a blank silently disables the provenance check rather
            # than failing it -- §14's standing rule.
            from swm.cities import CityIndex as _CI
            from swm.geo import WaterMask as _WM
            _idx = _CI.load(cities)
            _w = _WM.load_or_build(RAW, CACHE, "50m")
            save_packed(shard, eval_sets[name], {
                "city_index": frame_name, "n_cities": V,
                "city_index_sha256": _idx.hash(), "water_sha256": _w.hash,
                "edge_rules": rules.as_dict(), "gen_config": cfg.as_dict(),
                "regime": "fresh_per_batch_frozen_eval", "centres": name})
            print(f"  exported {name} -> data/examples/"
                  f"{args.shared_run or args.run}_{name}")

    mcfg = ModelConfig(n_cities=V, d_embed=args.d_embed, d_model=args.d_model,
                       n_layers=args.layers, n_heads=args.heads, d_ff=args.d_ff,
                       embed_init=args.embed_init, embed_pin=args.embed_pin)
    tcfg = TrainConfig(steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                       seed=args.seed, device=args.device,
                       eval_every=args.eval_every)
    if inherited is not None:
        from swm.train import stream_config_dict
        newcfg = stream_config_dict(mcfg, tcfg, spec, eval_sets, y_mean, y_std)
        real, noop = config_diff(inherited, newcfg)
        print("\n--- machine-generated config diff vs " + args.from_config + " ---")
        for line in real:
            print("  CHANGED  " + line)
        for line in noop:
            print("  schema   " + line + "   (absent from the baseline's schema and "
                  "null here, i.e. the feature is off, which is what the baseline did)")
        print(f"--- {len(real)} real entr{'y' if len(real)==1 else 'ies'}, "
              f"{len(noop)} schema no-op(s) ---\n", flush=True)
        if len(real) > args.config_diff_max:
            raise SystemExit(
                f"config diff has {len(real)} real entries, expected at most "
                f"{args.config_diff_max}. Refusing to train: an arm that differs from "
                f"its baseline in more than the one intended setting is not the "
                f"ablation it claims to be.")

    if args.dry_run:
        if inherited is None:
            print("dry run: no --from-config given, so there is no diff to check")
        else:
            print(f"dry run: config diff checked ({len(real)} real "
                  f"entr{'y' if len(real) == 1 else 'ies'}, limit "
                  f"{args.config_diff_max}). Not training.")
        return 0

    run_dir = RUNS / f"{args.run}_{args.arch}_seed{args.seed}"
    device = args.device if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("warning: CUDA unavailable, training on CPU")

    # A second process writing the same run directory is not hypothetical -- a
    # duplicate probe job has already been started once by accident, and unattended is
    # exactly when that corrupts a checkpoint silently rather than visibly. The lock is
    # held for training *and* final scoring, i.e. for every write this run makes.
    lock_ctx = single_writer(run_dir / "summary.json", stale_after_s=30 * 3600)
    lock_ctx.__enter__()
    try:
        return _train_and_score(args, spec, mcfg, tcfg, run_dir, device, eval_sets,
                                y_mean, y_std, triplets, rules, cfg, frame_name, V, aux)
    finally:
        lock_ctx.__exit__(None, None, None)


def _train_and_score(args, spec, mcfg, tcfg, run_dir, device, eval_sets, y_mean,
                     y_std, triplets, rules, cfg, FRAME, V, aux):
    def on_eval(model, step):
        out = {}
        for name, (corpus, ts) in triplets.items():
            pred = predict_corpus(model, corpus, y_mean, y_std, device)
            out[f"{name}_adv_triplet"] = triplet_accuracy(pred, ts, ts.adversarial)
            out[f"{name}_triplet"] = triplet_accuracy(pred, ts)
        return out

    if args.arch == "pairmlp":
        from swm.baselines import train_pair_mlp_stream
        model = train_pair_mlp_stream(spec, mcfg, tcfg, run_dir, eval_sets,
                                      y_mean, y_std, triplets, device,
                                      hidden=args.pairmlp_hidden)
    else:
        snaps = ([int(x) for x in args.emb_snapshots.split(",")]
                 if args.emb_snapshots else None)
        model = train_stream(spec, mcfg, tcfg, run_dir, eval_sets, y_mean, y_std,
                             on_eval=on_eval, emb_snapshot_steps=snaps)

    # -- final scoring -----------------------------------------------------------
    summary = {"run": args.run, "arch": args.arch, "seed": args.seed,
               "steps": args.steps, "regime": "fresh_per_batch",
               "operating_point": {"frame": FRAME, "V": V, **rules.as_dict(),
                                   **cfg.as_dict()},
               "aux": aux, "y_mean": y_mean, "y_std": y_std}
    mix = run_dir / "mix.json"
    if mix.exists():
        summary["realized_mix"] = json.loads(mix.read_text())
    for name, (corpus, ts) in triplets.items():
        # PairMLP is a wrapper around its net, not an nn.Module, and carries its own
        # predict(). `predict_corpus` calls model.eval() and model(ids, src, pad),
        # neither of which it has -- so dispatch rather than assume.
        pred = (model.predict(corpus) if args.arch == "pairmlp"
                else predict_corpus(model, corpus, y_mean, y_std, device))
        summary[name] = evaluate(pred, corpus, ts, corpus.valid)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    for name in triplets:
        print(f"{name}: adversarial triplet "
              f"{summary[name]['adversarial_triplet_acc']:.4f}  "
              f"overall {summary[name]['overall_triplet_acc']:.4f}")
    print(f"-> {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
