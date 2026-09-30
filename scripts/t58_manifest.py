#!/usr/bin/env python3
"""
Task 58 -- the atomic manifest.  Declared keys, every artifact hashed, written under a
lock.  Success is claimed FROM ARTIFACTS: a block is complete only if every file it names
exists, parses, and carries the keys declared for its schema.

    python3 scripts/t58_manifest.py
"""
from __future__ import annotations
import argparse, glob, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t58_common as C                                                # noqa: E402
from swm import frames as F                                           # noqa: E402

DECLARED = {
    "t58.a.report.v1": ["complete", "gate", "floors", "cells", "ladder", "frozen_ladder",
                        "training_cost", "separation", "known_values_check",
                        "readers_admissible", "readers_scored", "instrument",
                        "frozen_operating_point"],
    "t58.a.a5.v1": ["complete", "rungs", "extra", "verdict", "read_at_km",
                    "sweep_points_km", "readers", "protocol"],
    "t58.c.c2.v1": ["arms", "reference", "host", "written"],
    "t58.b.report.v1": ["arms", "seed_sd", "reference", "single_seed",
                        "behavioural_dirs"],
}


def check(path: Path, schema: str | None = None) -> dict:
    if not path.exists():
        return {"path": str(path), "present": False}

    try:
        rel = str(path.resolve().relative_to(Path(__file__).resolve().parents[1]))
    except ValueError:
        rel = str(path)
    d = {"path": rel, "present": True, "bytes": path.stat().st_size,
         "sha256_16": F.sha256_file(path)[:16],
         "mtime": time.strftime("%F %T", time.localtime(path.stat().st_mtime))}
    if path.suffix == ".json":
        try:
            obj = json.loads(path.read_text())
        except Exception as e:
            d["parse_error"] = str(e)[:200]; return d
        sch = schema or obj.get("schema")
        d["schema"] = sch
        need = DECLARED.get(sch, [])
        d["declared_keys"] = need
        d["missing_keys"] = [k for k in need if k not in obj]
        d["keys_ok"] = not d["missing_keys"]
    elif path.suffix == ".jsonl":
        n, schemas = 0, set()
        for l in path.open():
            try:
                o = json.loads(l); n += 1; schemas.add(o.get("schema"))
            except Exception:
                d.setdefault("bad_lines", 0)
                d["bad_lines"] += 1
        d["n_records"] = n; d["schemas"] = sorted(x for x in schemas if x)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "t58_manifest.json"))
    a = ap.parse_args(argv)
    O = C.OUT
    blocks = {
        "A": {"required": [O / "t58_blockA_report.json", O / "t58_blockA_a5.json"]
              + [O / "t58_blockA" / f"summary_{s}.jsonl" for s in
                 C.SUBJECTS + [f"nlpin_b_init_seed{i}" for i in (0, 1, 2)]
                 + ["nlpin_a_init_seed0"]],
              "note": "a1/a2/a3/a5; a4 is a documentation audit recorded at §54e"},
        "B": {"required": [O / "t58_blockB_report.json",
                           O / "t58_blockB" / "registration_readers.jsonl"],
              "optional": sorted(Path(".").glob("runs/t50_*240*/t58_score_*.json"))
              + sorted(Path(".").glob("runs/sep10/t58_coherence/*.json"))
              + [O / "t58_blockB" / "accuracy.jsonl"],
              "note": "L240 lands at 240k outside this window; watchers poll and append"},
        "C": {"required": [O / "t58_blockC_c2.json"],
              "note": "c1 scored; c2 written up as a methods worked example at §54f"},
        "D": {"required": [], "note": "documentation corrections, recorded at §54g and §13"},
    }
    man = {"task": 58, "schema": "t58.manifest.v1", "host": C.host(),
           "written": time.strftime("%F %T"),
           "frozen_operating_point": {
               "corpus": C.FRAME, "V": C.V_EXPECT, "n": 250, "radius_km": 3000, "k": 6,
               "W": 50, "cap_mode": "winlocal", "alpha": 19.0247,
               "regime": "fresh-per-batch", "shared_run": "t28", "d_embed": 64,
               "region_sha256_16": C.REGION_SHA, "row_norm_rms": 0.15986},
           "readers_admissible": ["linear", "krr_rbf", "mlp_reg"],
           "readers_inadmissible": {"krr_poly": "fails §53 Block B gate (+0.083 at L3)"},
           "blocks": {}}
    for name, spec in blocks.items():
        req = [check(Path(p)) for p in spec["required"]]
        opt = [check(Path(p)) for p in spec.get("optional", [])]
        ok = all(r["present"] and r.get("keys_ok", True) for r in req)
        man["blocks"][name] = {
            "note": spec["note"], "complete": ok,
            "required": req, "optional_present": sum(1 for o in opt if o["present"]),
            "optional_total": len(opt), "optional": opt}
        print(f"Block {name}: complete={ok}  required {sum(r['present'] for r in req)}"
              f"/{len(req)}  optional {man['blocks'][name]['optional_present']}"
              f"/{len(opt)}")
        for r in req:
            if not r["present"]:
                print(f"    MISSING {r['path']}")
            elif r.get("missing_keys"):
                print(f"    HOLLOW  {r['path']}  missing {r['missing_keys']}")
    # Block B is only FINISHED when L240 has reached 240k and every cell of both arms is
    # scored. "The required files exist" is a weaker statement and must not be mistaken
    # for it, so the pending list is explicit and a later session can act on it.
    ROOT = Path(__file__).resolve().parents[1]
    pending = []
    for arm in ("t50_L240_transformer_seed0", "t50_S240_transformer_seed0"):
        tag = arm.replace("_transformer_seed", "s").replace("t50_", "")
        for st in (30000, 60000, 90000, 120000, 150000, 180000, 210000, 240000):
            for path, unit in (
                    (ROOT / "runs" / arm / f"t58_score_{st:06d}.json", "t50_score"),
                    (ROOT / "runs" / "sep10" / "t58_coherence" / f"{tag}_{st:06d}.json",
                     "coherence")):
                if not path.exists():
                    pending.append({"unit": unit, "arm": arm, "step": st,
                                    "path": str(path.relative_to(ROOT))})
    acc = {(json.loads(l)["arm"], json.loads(l)["step"])
           for l in (O / "t58_blockB" / "accuracy.jsonl").open()} \
        if (O / "t58_blockB" / "accuracy.jsonl").exists() else set()
    for arm in ("L240", "S240"):
        for st in (30000, 60000, 90000, 120000, 150000, 180000, 210000, 240000):
            if (arm, st) not in acc:
                pending.append({"unit": "accuracy", "arm": arm, "step": st})
    for arm in ("L240", "S240"):
        if not (ROOT / "runs" / "sep05" / "t53_e" / f"{arm}_seed0" / "_meta.json").exists():
            pending.append({"unit": "behavioural", "arm": arm, "step": "final"})
    man["blocks"]["B"]["pending_cells"] = pending
    man["blocks"]["B"]["finished"] = not pending
    man["blocks"]["B"]["how_to_finish"] = (
        "watchers t58_blockB_watch.sh / t58_blockB_extra.sh / t58_blockB_coherence.sh / "
        "t58_blockB_behav.sh poll for their inputs and append; then re-run "
        "scripts/t58_blockB_report.py and scripts/t58_manifest.py")
    print(f"\nBlock B pending cells: {len(pending)}")
    for q in pending[:12]:
        print(f"    {q['unit']:12s} {q['arm']:28s} {q['step']}")
    man["complete"] = all(b["complete"] for b in man["blocks"].values())
    man["all_blocks_finished"] = man["complete"] and man["blocks"]["B"]["finished"]
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    from swm.locks import single_writer, write_json_guarded
    with single_writer(outp):
        write_json_guarded(outp, man)
    print(f"\ncomplete={man['complete']}  wrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
