#!/usr/bin/env python3
"""
Decide whether a run succeeded from its ARTIFACTS, not from its log's exit line.

The launchers write `EXIT=$?` on a line that also contains `$(date ...)`. Command
substitution is a subshell, and expanding it resets `$?` to date's exit code -- so the
line reports **EXIT=0 for a job that crashed with a traceback**. This already misled
once: all four t39 pair-MLP arms logged EXIT=0 after dying in final scoring (§29d), and
were caught only because `summary.json` was missing.

Unattended, an exit line is worth nothing. These three signals are worth something:
  * `summary.json` exists            -- the run reached the end and wrote its result
  * no traceback in the log          -- nothing raised on the way
  * the last step line reaches --steps -- it trained for as long as it claimed

Report anything failing these, regardless of what the log's last line says.
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')


def check(run_dir: Path, log: Path | None, want_steps: int | None,
          running_if_touched_s: float = 900) -> dict:
    """
    Three states, not two. An unattended checker that cannot tell "still training" from
    "died" is worse than none: it cries wolf on every in-flight arm and the real
    failures stop standing out.

      RUNNING  the log was written within `running_if_touched_s` and has not finished
      OK       summary.json + ckpt_final.pt exist and the run reached `want_steps`
      FAIL     anything else

    A traceback in the log does NOT by itself mean failure: all four §29d nulls crashed
    at save time after training fully and were recovered from their checkpoints. If the
    artifacts are present and complete, the run is OK and the traceback is noted as
    "recovered", not counted against it.
    """
    import time
    r = {"run": run_dir.name, "state": "FAIL", "why": []}
    has_sum = (run_dir/'summary.json').exists()
    has_ck = (run_dir/'ckpt_final.pt').exists()
    txt = log.read_text(errors='replace') if (log and log.exists()) else ""
    # Step count comes from history.json, not from the log. Logs are not a reliable
    # artifact: a killed launcher's verdict block can interleave with a relaunched run
    # writing the same path, and an NFS client can serve a stale view of a truncated
    # file. Both happened in the Task 43 Stage 2 pass, and reading the log reported FAIL
    # for seven runs that had all written 60,000 steps, a checkpoint and a summary.
    # `history.json` is written by the trainer itself and is the artifact this checker is
    # supposed to be believing (§29d, §32d).
    r["last_step"] = None
    hist = run_dir / 'history.json'
    if hist.exists():
        try:
            h = json.loads(hist.read_text())
            if h:
                r["last_step"] = int(h[-1].get("step"))
        except Exception:
            pass
    if r["last_step"] is None:
        steps = re.findall(r'^\s+step\s+(\d+)', txt, re.M)
        r["last_step"] = int(steps[-1]) if steps else None
    fresh = (log and log.exists()
             and (time.time() - log.stat().st_mtime) < running_if_touched_s)

    if has_sum and has_ck and (not want_steps or (r["last_step"] or 0) >= want_steps):
        r["state"] = "OK"
        if 'Traceback' in txt:
            r["why"].append("crashed then recovered from checkpoint")
    elif fresh and not has_sum:
        r["state"] = "RUNNING"
        if want_steps and r["last_step"]:
            r["why"].append(f"{r['last_step']:,}/{want_steps:,} "
                            f"({r['last_step']/want_steps:.0%})")
    else:
        if not has_sum:
            r["why"].append("no summary.json")
        if not has_ck:
            r["why"].append("no ckpt_final.pt")
        if 'Traceback' in txt:
            r["why"].append("traceback")
        if want_steps and (r["last_step"] or 0) < want_steps:
            r["why"].append(f"stopped at {r['last_step']} of {want_steps}")
        if re.search(r'EXIT=0', txt):
            r["why"].append("log claims EXIT=0 -- the launchers' exit line is unreliable")
    if 'RLIMIT_NPROC' in txt or 'BlockingIOError' in txt:
        r["why"].append("thread/process limit warnings")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--patterns', nargs='+', default=['t39_*', 't39b_*', 't28_*'])
    ap.add_argument('--steps', type=int, default=60000)
    a = ap.parse_args()
    rows = []
    for pat in a.patterns:
        for d in sorted((ROOT/'runs').glob(pat)):
            if not d.is_dir() or d.name.endswith('_shared'):
                continue
            log = ROOT/'logs'/f'{d.name}.log'
            if not log.exists():
                for cand in (ROOT/'logs').glob(f'*{d.name}*.log'):
                    log = cand; break
            rows.append(check(d, log if log.exists() else None, a.steps))
    order = {"FAIL": 0, "RUNNING": 1, "OK": 2}
    rows.sort(key=lambda r: (order[r["state"]], r["run"]))
    bad = [r for r in rows if r["state"] == "FAIL"]
    run = [r for r in rows if r["state"] == "RUNNING"]
    for r in rows:
        st = r["state"]
        print(f"  [{st:<7}] {r['run']:<36} step {str(r.get('last_step') or '-'):>6}"
              + (f"   {'; '.join(r['why'])}" if r['why'] else ""))
    ok = len(rows) - len(bad) - len(run)
    print(f"\n{ok} complete, {len(run)} running, {len(bad)} FAILED"
          + (f"\nFAILED: {', '.join(r['run'] for r in bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
