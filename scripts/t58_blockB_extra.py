#!/usr/bin/env python3
"""
Task 58 Block B -- the units `t50_score.py` does not cover.

  acc    triplet accuracy on BOTH frozen exam splits by forward pass, at every 30k
         checkpoint.  `task46_b_ablate.score` on the frozen t28 exams, so 0.8243 +/-
         0.0033 is the directly comparable baseline.  Labelled (trained-on,
         evaluated-on) as the brief requires.
  reg2   registration under the NONLINEAR reader Block A selected (krr_rbf), at every
         30k checkpoint, alongside the linear reader -- so L240's registration is
         reported under both instruments, not only the one Block A just rescoped.

Both write one JSONL line per (run, step) the moment it is scored.

  SINGLE SEED.  L240 and S240 are one seed each BY DESIGN.  Every number here is
  labelled against the relevant seed sd (accuracy 0.0033, registration gap 0.503) and
  anything smaller than that is a NON-DIFFERENCE.  §52's C2 is the precedent: a
  single-seed draft claimed 5 of 5 behavioural measures moving and three seeds cut it
  to 3.

    python3 scripts/t58_blockB_extra.py acc
    python3 scripts/t58_blockB_extra.py reg2
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t58_common as C                                                # noqa: E402
from task45_stage0 import summarise, SPLIT_RNG                        # noqa: E402

ARMS = {"L240": "t50_L240_transformer_seed0", "S240": "t50_S240_transformer_seed0"}
STEPS = (30000, 60000, 90000, 120000, 150000, 180000, 210000, 240000)
SEED_SD = {"accuracy": 0.0033, "registration_gap": 0.503,
           "source": "§45e, t39_d64 3 seeds"}


def table_at(rd: Path, st: int):
    """(table, source name, sha256).  Hash every checkpoint at load (A7)."""
    from swm import frames as F
    p = rd / "emb" / f"emb_{st:06d}.npy"
    if p.exists():
        return np.load(p).astype(float), p.name, F.sha256_file(p)
    ck = rd / f"ckpt_{st:06d}.pt"
    if not ck.exists():
        return None, None, None
    import torch
    sha = F.sha256_file(ck)
    b = torch.load(ck, map_location="cpu", weights_only=False)
    if int(b.get("step", st)) != st:
        raise SystemExit(f"{ck} says step {b.get('step')}, expected {st}")
    return b["model"]["embed.weight"].float().numpy().astype(float), ck.name, sha


def done_keys(p: Path, fields):
    s = set()
    if p.exists():
        for l in p.open():
            try:
                d = json.loads(l)
                s.add(tuple(d[f] for f in fields))
            except Exception:
                pass
    return s


def cmd_acc(a) -> int:
    import torch
    from swm import frames as F
    from swm.model import ModelConfig, SetTransformer
    from task46_b_ablate import exams, score
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ev = exams("t28")
    print(f"exams: {sorted(ev)}  device {dev}", flush=True)
    out = C.OUT / "t58_blockB" / "accuracy.jsonl"
    have = done_keys(out, ("arm", "step"))
    for arm, run in ARMS.items():
        rd = C.RUNS / run
        cfg = json.loads((rd / "config.json").read_text())
        for st in STEPS:
            if (arm, st) in have:
                continue
            ck = rd / f"ckpt_{st:06d}.pt"
            if not ck.exists():
                print(f"  {arm} @ {st}: no checkpoint yet", flush=True)
                continue
            sha = F.sha256_file(ck)
            blob = torch.load(ck, map_location=dev, weights_only=False)
            if int(blob.get("step", st)) != st:
                raise SystemExit(f"{ck} step mismatch")
            m = SetTransformer(ModelConfig(**cfg["model"])).to(dev)
            m.load_state_dict(blob["model"]); m.eval()
            t0 = time.time()
            acc = score(m, ev, cfg["y_mean"], cfg["y_std"], dev)
            C.append_jsonl(out, {
                "task": 58, "block": "B", "unit": "acc", "schema": "t58.b.acc.v1",
                "arm": arm, "run": run, "step": st,
                "body": f"{cfg['model']['d_model']}x{cfg['model']['n_layers']}",
                "horizon_steps": cfg["train"]["steps"], "seed": cfg["train"]["seed"],
                "single_seed": True, "seed_sd_reference": SEED_SD,
                "checkpoint": f"{ck.name}#sha256={sha[:16]}",
                "accuracy": acc,
                "accuracy_labels": {
                    "trained_on": "seenwin centres (8,569), fresh-per-batch, "
                                  "no example twice",
                    "seenwin_evaluated_on": "frozen t28 seenwin exam, adversarial "
                                            "triplets",
                    "heldwin_evaluated_on": "frozen t28 heldwin exam, adversarial "
                                            "triplets (centres never trained on)"},
                "baseline": {"accuracy_seen": 0.8243, "sd": 0.0033,
                             "source": "§45e, t39_d64 3 seeds"},
                "seconds": time.time() - t0, "host": C.host(),
                "provenance": {"subject": arm, "site": "forward_pass", "seed": 0,
                               "reader": "none (behavioural)",
                               "protocol": "triplet_accuracy|t28 frozen exams",
                               "encoding_variant": "trained",
                               "instrument": "task46_b_ablate.score"}})
            print(f"  {arm} @ {st:6d}  " + "  ".join(f"{k} {v:.4f}" for k, v
                                                     in sorted(acc.items()))
                  + f"   ({time.time()-t0:.0f}s)", flush=True)
    return 0


def cmd_reg2(a) -> int:
    w = C.world(); xyz, region = w["xyz"], w["region"]
    rep = json.load(open(C.OUT / "t58_blockA_report.json"))
    floors = {r: rep["floors"][r]["floor"] for r in rep["floors"]}
    readers = [r for r in a.readers.split(",") if r]
    for r in readers:
        if r not in rep["readers_admissible"]:
            raise SystemExit(f"{r} is not admissible under §53's Block B gate; "
                             f"admissible: {rep['readers_admissible']}")
    out = C.OUT / "t58_blockB" / "registration_readers.jsonl"
    have = done_keys(out, ("arm", "step", "reader"))
    for arm, run in ARMS.items():
        rd = C.RUNS / run
        for st in STEPS:
            E, src, sha = table_at(rd, st)
            if E is None:
                print(f"  {arm} @ {st}: no table yet", flush=True)
                continue
            for reader in readers:
                if (arm, st, reader) in have:
                    continue
                t0 = time.time()
                cells, meta, params = C.registration_cells(E, xyz, region, reader,
                                                           seed=SPLIT_RNG)
                s = summarise(cells, "four_fit_one")["off_diagonal"]
                gap = s["median"] - floors[reader]
                C.append_jsonl(out, {
                    "task": 58, "block": "B", "unit": "reg2",
                    "schema": "t58.b.reg.v1", "arm": arm, "run": run, "step": st,
                    "reader": reader, "single_seed": True,
                    "seed_sd_reference": SEED_SD,
                    "source": src, "sha256": sha,
                    "registration_raw": s["median"], "floor": floors[reader],
                    "floor_from": rep["floors"][reader]["from"],
                    "registration_gap": gap, "off_diagonal": s,
                    "reader_params": {k: (float(v) if isinstance(
                        v, (int, float, np.floating)) else v)
                        for k, v in (params or {}).items()},
                    "baseline": {"gap": -2.181, "sd": 0.503,
                                 "source": "§45e, t39_d64 3 seeds, linear reader"},
                    "seconds": time.time() - t0, "host": C.host(),
                    "provenance": {"subject": arm, "site": "embed_table", "seed": 0,
                                   "reader": reader,
                                   "protocol": "four_fit_one|ecef_abs|align_from_fit",
                                   "encoding_variant": "trained",
                                   "instrument": "t58_blockA/registration_four_fit_one"}})
                print(f"  {arm} @ {st:6d} {reader:9s} raw {s['median']:+9.4f}  "
                      f"GAP {gap:+7.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("acc")
    p2 = sub.add_parser("reg2")
    p2.add_argument("--readers", default="krr_rbf,linear")
    a = ap.parse_args(argv)
    (C.OUT / "t58_blockB").mkdir(parents=True, exist_ok=True)
    return {"acc": cmd_acc, "reg2": cmd_reg2}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
