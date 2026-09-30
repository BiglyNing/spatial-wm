#!/usr/bin/env python3
"""
Task 61 -- the standing preflight, written as an artifact rather than asserted in prose.

  * every subject's checkpoint mtime against this task's launch time (nothing this task
    reads may have been written DURING it -- §35·6: a seed scored on a superseded
    checkpoint reproduced to 8 decimals on one arm and not on the other, and nothing
    noticed)
  * the eval set identity: runs/t46sp_shared/eval_heldwin.npz against
    data/examples/t28_heldwin/shard_00000.npz on every VALID entry
  * host, worker count and memory

    python3 scripts/t61_preflight.py --launched "2026-09-14 00:03:01"
"""
from __future__ import annotations

import argparse, json, os, socket, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t61_common as T61                                                # noqa: E402

RUNS = ROOT / "runs"
DIRS = {"model_seed0": "t39_d64_transformer_seed0",
        "model_seed1": "t39_d64_transformer_seed1",
        "model_seed2": "t39_d64_transformer_seed2",
        "untrained": "t39_d64_transformer_seed0",
        "T1_trained": "t46sp_transformer_seed0",
        "T3k50_trained": "t59_T3k50_transformer_seed0",
        "NLPINb_trained": "t57_NLPINb_transformer_seed0",
        "T6frozen_trained": "t60_T6frozen_transformer_seed0",
        "T6perm_trained": "t60_T6perm_transformer_seed0",
        "pairmlp_null": "t39_d64_pairmlp_seed0"}


def procs():
    """Worker count, EXCLUDING this process and its shell.

    §13's standing hazard, in its smallest form: a `ps | grep <pattern>` run from a
    command line that contains <pattern> counts itself, and the count that goes into the
    artifact is then wrong by one or two in the direction that looks like an orphan.
    Own pid and parent pid are dropped explicitly.
    """
    try:
        out = subprocess.run(["ps", "-u", os.environ.get("USER", "rnx2bc"),
                              "-o", "pid=,ppid=,cmd="],
                             capture_output=True, text=True).stdout
    except Exception:
        return {}
    mine = {os.getpid(), os.getppid()}
    rows = []
    for ln in out.splitlines():
        parts = ln.split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        if pid in mine or ppid in mine:
            continue
        rows.append(cmd)
    return {"n_processes": len(rows),
            "n_python": sum(1 for x in rows if "python" in x),
            "n_t61": sum(1 for x in rows if "t61_" in x),
            "n_generator_workers": sum(1 for x in rows if "train_fresh" in x
                                       or "generate_parallel" in x),
            "self_excluded_pids": sorted(mine)}


def mem():
    d = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        k, v = ln.split(":", 1)
        d[k] = int(v.strip().split()[0]) // 1024          # MiB
    return {"total_MiB": d["MemTotal"], "available_MiB": d["MemAvailable"],
            "used_MiB": d["MemTotal"] - d["MemAvailable"],
            "loadavg": list(os.getloadavg())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--launched", required=True)
    ap.add_argument("--phase", default="start")
    a = ap.parse_args()
    lt = time.mktime(time.strptime(a.launched, "%Y-%m-%d %H:%M:%S"))

    ck = {}
    all_before = True
    for name, d in DIRS.items():
        p = RUNS / d / "ckpt_final.pt"
        if not p.exists():
            ck[name] = {"status": "MISSING", "path": str(p.relative_to(ROOT))}
            all_before = False
            continue
        mt = p.stat().st_mtime
        ck[name] = {"path": str(p.relative_to(ROOT)),
                    "mtime": time.strftime("%F %T", time.localtime(mt)),
                    "bytes": p.stat().st_size,
                    "written_before_launch": bool(mt < lt),
                    "hours_before_launch": round((lt - mt) / 3600.0, 2)}
        all_before &= ck[name]["written_before_launch"]

    ev = {}
    a1 = np.load(ROOT / "data" / "examples" / "t28_heldwin" / "shard_00000.npz")
    b1 = np.load(RUNS / "t46sp_shared" / "eval_heldwin.npz")
    va = a1["valid"]
    ev["city_ids_identical"] = bool(np.array_equal(a1["city_ids"], b1["city_ids"]))
    ev["source_pos_identical"] = bool(np.array_equal(a1["source_pos"], b1["source_pos"]))
    ev["valid_identical"] = bool(np.array_equal(a1["valid"], b1["valid"]))
    ev["log_dist_max_abs_diff_on_valid"] = float(
        np.abs(a1["log_dist"][va] - b1["log_dist"][va]).max())
    ev["gc_km_max_abs_diff_on_valid"] = float(
        np.abs(a1["gc_km"][va] - b1["gc_km"][va]).max())
    ev["note"] = ("the two files differ only where BOTH hold NaN (unlabelled positions), "
                  "so runs/t46sp_shared/eval_heldwin.npz IS t28_heldwin")
    ev["identical_on_valid"] = bool(
        ev["city_ids_identical"] and ev["source_pos_identical"]
        and ev["valid_identical"] and ev["log_dist_max_abs_diff_on_valid"] == 0.0
        and ev["gc_km_max_abs_diff_on_valid"] == 0.0)

    rec = {"task": "t61_preflight", "schema": "t61.pre.v1", "phase": a.phase,
           "written": time.strftime("%F %T"), "launched": a.launched,
           "host": socket.gethostname(), "processes": procs(), "memory": mem(),
           "checkpoints": ck, "all_checkpoints_written_before_launch": all_before,
           "eval_set_identity": ev}
    T61.OUT.mkdir(parents=True, exist_ok=True)
    dest = T61.OUT / f"t61_preflight_{a.phase}.json"
    dest.write_text(json.dumps(rec, indent=2, default=float))
    print(f"wrote {dest}")
    print(f"  all checkpoints written before launch: {all_before}")
    for k, v in ck.items():
        print(f"    {k:18s} {v.get('mtime','-'):19s} "
              f"{'OK' if v.get('written_before_launch') else 'AFTER LAUNCH'} "
              f"({v.get('hours_before_launch','-')} h before)")
    print(f"  eval set identical on valid entries: {ev['identical_on_valid']}")
    print(f"  host {rec['host']}  load {rec['memory']['loadavg']}  "
          f"mem used {rec['memory']['used_MiB']} / {rec['memory']['total_MiB']} MiB")
    print(f"  processes {rec['processes']}")
    return 0 if all_before and ev["identical_on_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
