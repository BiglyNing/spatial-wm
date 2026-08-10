#!/usr/bin/env python3
"""
gpuscan -- survey GPU availability across the UVA CS gpusrv fleet and pick a host.

Design notes
------------
The scan is deliberately *polite*: it opens exactly one SSH connection at a
time, visits hosts in a random order, and sleeps a randomized interval between
connections.  Nothing here fans out in parallel, so the fleet never sees 17
simultaneous logins from one account.  Results are cached on disk so that
repeated invocations inside the TTL cost zero connections.

Usage
-----
  python3 tools/gpuscan.py                  # scan (respects cache), print table + pick
  python3 tools/gpuscan.py --refresh        # force a fresh scan
  python3 tools/gpuscan.py --sample 6       # probe only 6 randomly chosen hosts
  python3 tools/gpuscan.py --json           # machine-readable output
  python3 tools/gpuscan.py --pick-only      # print just the best hostname
  python3 tools/gpuscan.py --min-free-gb 20 --require-idle
  python3 tools/gpuscan.py --history        # summarize past scans, no SSH at all

SSH auth: needs key-based (BatchMode) login between hosts.  See
`--check-auth` for a one-connection diagnostic.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Fleet definition
# --------------------------------------------------------------------------

DOMAIN = "cs.virginia.edu"
FLEET = [f"gpusrv{i:02d}" for i in range(1, 18)]  # gpusrv01 .. gpusrv17

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = PROJECT_ROOT / "logs" / "gpuscan_cache.json"
HISTORY_PATH = PROJECT_ROOT / "logs" / "gpuscan_history.jsonl"

# Relative desirability of a GPU model, independent of how busy it is.
# Matched case-insensitively against the nvidia-smi product name, longest
# pattern first.  Unknown cards fall back to a memory-derived estimate.
GPU_TIERS: list[tuple[str, int]] = [
    ("h200", 100),
    ("h100", 96),
    ("gh200", 98),
    ("l40s", 78),
    ("a100", 90),
    ("a40", 66),
    ("l40", 74),
    ("rtx 6000 ada", 76),
    ("rtx a6000", 70),
    ("a6000", 70),
    ("rtx a5500", 58),
    ("rtx a5000", 56),
    ("rtx a4500", 46),
    ("rtx a4000", 40),
    ("rtx 4090", 62),
    ("rtx 3090", 52),
    ("v100", 48),
    ("rtx 2080 ti", 34),
    ("titan rtx", 38),
    ("quadro rtx 8000", 44),
    ("quadro rtx 6000", 42),
    ("quadro rtx 5000", 30),
    ("quadro rtx 4000", 24),
    ("p100", 22),
    ("titan x", 16),
    ("gtx 1080", 14),
]

# A GPU counts as "free" if it is below both of these.
DEFAULT_UTIL_IDLE = 10          # percent
DEFAULT_MEM_BUSY_FRAC = 0.10    # >10% VRAM in use means someone is on it


def gpu_tier(name: str, total_mib: int) -> int:
    low = name.lower()
    for pattern, score in sorted(GPU_TIERS, key=lambda kv: -len(kv[0])):
        if pattern in low:
            return score
    # Unknown model: infer from VRAM.  80GB-class ~ 90, 8GB-class ~ 24.
    return int(max(10, min(95, 10 + (total_mib / 1024.0) * 1.05)))


# --------------------------------------------------------------------------
# Remote probe
# --------------------------------------------------------------------------

# One shot, one connection.  Sentinels keep the sections parseable even when a
# sub-command is missing on a particular host.
REMOTE_SCRIPT = r"""
echo "###HOST"; hostname -s
echo "###UPTIME"; cat /proc/loadavg 2>/dev/null
echo "###NCPU"; nproc 2>/dev/null
echo "###MEM"; free -m 2>/dev/null | awk '/^Mem:/{print $2, $7}'
echo "###GPUS"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu \
             --format=csv,noheader,nounits 2>/dev/null
else
  echo "NO_NVIDIA_SMI"
fi
echo "###PROCS"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory \
             --format=csv,noheader,nounits 2>/dev/null
fi
echo "###USERS"; who 2>/dev/null | awk '{print $1}' | sort -u | tr '\n' ' '; echo
echo "###END"
"""
# NOTE the trailing `echo` after `tr`: without it the user list has no newline and the
# "###END" sentinel lands on the same line, so it parses as a logged-in user named
# "###END". Sentinels are only sentinels if they start a line.


@dataclass
class GPUInfo:
    index: int
    name: str
    mem_total_mib: int
    mem_used_mib: int
    util_pct: int
    temp_c: int | None = None

    @property
    def mem_free_gb(self) -> float:
        return (self.mem_total_mib - self.mem_used_mib) / 1024.0

    @property
    def mem_total_gb(self) -> float:
        return self.mem_total_mib / 1024.0

    @property
    def used_frac(self) -> float:
        return self.mem_used_mib / max(1, self.mem_total_mib)

    def is_free(self, util_idle: int, mem_busy_frac: float) -> bool:
        return self.util_pct <= util_idle and self.used_frac <= mem_busy_frac

    @property
    def tier(self) -> int:
        return gpu_tier(self.name, self.mem_total_mib)


@dataclass
class HostReport:
    host: str
    reachable: bool
    error: str | None = None
    probed_at: float = field(default_factory=time.time)
    latency_s: float = 0.0
    gpus: list[GPUInfo] = field(default_factory=list)
    load1: float | None = None
    ncpu: int | None = None
    mem_total_mb: int | None = None
    mem_avail_mb: int | None = None
    n_compute_procs: int = 0
    logged_in_users: list[str] = field(default_factory=list)
    local: bool = False

    # ---- derived -------------------------------------------------------
    def free_gpus(self, util_idle: int, mem_busy_frac: float,
                  min_free_gb: float) -> list[GPUInfo]:
        return [g for g in self.gpus
                if g.is_free(util_idle, mem_busy_frac) and g.mem_free_gb >= min_free_gb]

    def usable_gpus(self, min_free_gb: float) -> list[GPUInfo]:
        """GPUs with enough free VRAM, even if someone else is also on them."""
        return [g for g in self.gpus if g.mem_free_gb >= min_free_gb]

    def score(self, util_idle: int, mem_busy_frac: float, min_free_gb: float,
              require_idle: bool) -> float:
        """Higher is better.  0 means unusable under the current constraints."""
        if not self.reachable or not self.gpus:
            return 0.0
        pool = self.free_gpus(util_idle, mem_busy_frac, min_free_gb)
        if not pool:
            if require_idle:
                return 0.0
            pool = self.usable_gpus(min_free_gb)
            if not pool:
                return 0.0
            contention = 0.45          # sharing a card with someone
        else:
            contention = 1.0

        pool = sorted(pool, key=lambda g: (g.tier, g.mem_free_gb), reverse=True)
        best = pool[0]

        # Dominated by the best single card you could grab; extra free cards
        # add a decreasing bonus (multi-GPU is nice but not the main axis).
        base = best.tier * (0.60 + 0.40 * min(1.0, best.mem_free_gb / 24.0))
        extra = sum(g.tier * 0.15 * (0.85 ** i) for i, g in enumerate(pool[1:], start=1))

        raw = (base + extra) * contention

        # CPU contention penalty: data loading and Dijkstra generation are
        # CPU-bound, so a hammered host is a bad host even with a free GPU.
        if self.load1 is not None and self.ncpu:
            over = max(0.0, self.load1 / self.ncpu - 0.60)
            raw *= max(0.35, 1.0 - 0.8 * over)

        # Host RAM headroom.
        if self.mem_avail_mb is not None and self.mem_avail_mb < 16_000:
            raw *= 0.7

        return round(raw, 2)


def _parse_remote_output(host: str, text: str, latency: float,
                         local: bool = False) -> HostReport:
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("###"):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line.rstrip())

    rep = HostReport(host=host, reachable=True, latency_s=round(latency, 2), local=local)

    def first(sec: str) -> str:
        vals = [v for v in sections.get(sec, []) if v.strip()]
        return vals[0] if vals else ""

    if first("UPTIME"):
        parts = first("UPTIME").split()
        try:
            rep.load1 = float(parts[0])
        except (ValueError, IndexError):
            pass
    try:
        rep.ncpu = int(first("NCPU"))
    except ValueError:
        pass
    mem = first("MEM").split()
    if len(mem) == 2:
        try:
            rep.mem_total_mb, rep.mem_avail_mb = int(mem[0]), int(mem[1])
        except ValueError:
            pass

    for line in sections.get("GPUS", []):
        line = line.strip()
        if not line or line == "NO_NVIDIA_SMI":
            continue
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 5:
            continue
        try:
            rep.gpus.append(GPUInfo(
                index=int(fields[0]),
                name=fields[1],
                mem_total_mib=int(float(fields[2])),
                mem_used_mib=int(float(fields[3])),
                util_pct=int(float(fields[4])),
                temp_c=int(float(fields[5])) if len(fields) > 5 and fields[5].isdigit() else None,
            ))
        except ValueError:
            continue

    rep.n_compute_procs = len([l for l in sections.get("PROCS", []) if l.strip()])
    users = first("USERS").split()
    rep.logged_in_users = sorted(set(users))

    if not rep.gpus and "NO_NVIDIA_SMI" in "\n".join(sections.get("GPUS", [])):
        rep.error = "no nvidia-smi"
    return rep


def probe_host(host: str, *, connect_timeout: int, cmd_timeout: int,
               verbose: bool) -> HostReport:
    """Open exactly one SSH connection to `host` and parse the probe output."""
    short = host.split(".")[0]
    local_short = socket.gethostname().split(".")[0]
    t0 = time.time()

    if short == local_short:
        # No point SSHing to ourselves.
        try:
            out = subprocess.run(["bash", "-c", REMOTE_SCRIPT], capture_output=True,
                                 text=True, timeout=cmd_timeout)
            return _parse_remote_output(short, out.stdout, time.time() - t0, local=True)
        except subprocess.TimeoutExpired:
            return HostReport(host=short, reachable=False, error="local probe timeout")

    ssh_cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={connect_timeout}",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "LogLevel=ERROR",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        f"{host}.{DOMAIN}" if "." not in host else host,
        "bash -s",
    ]
    try:
        out = subprocess.run(ssh_cmd, input=REMOTE_SCRIPT, capture_output=True,
                             text=True, timeout=cmd_timeout)
    except subprocess.TimeoutExpired:
        return HostReport(host=short, reachable=False, error="ssh timeout",
                          latency_s=round(time.time() - t0, 2))

    latency = time.time() - t0
    if out.returncode != 0 or "###END" not in out.stdout:
        err = (out.stderr or "").strip().splitlines()
        msg = err[-1] if err else f"exit {out.returncode}"
        if verbose and out.stderr:
            print(f"    [{short}] {msg}", file=sys.stderr)
        return HostReport(host=short, reachable=False, error=msg[:120],
                          latency_s=round(latency, 2))

    return _parse_remote_output(short, out.stdout, latency)


# --------------------------------------------------------------------------
# Polite scheduling
# --------------------------------------------------------------------------

def polite_delay(lo: float, hi: float, rng: random.Random) -> float:
    """
    Inter-connection sleep.  Mostly a uniform draw in [lo, hi]; occasionally a
    longer pause, so the inter-arrival distribution is not suspiciously flat.
    """
    d = rng.uniform(lo, hi)
    if rng.random() < 0.15:            # ~1 in 7 connections gets a long pause
        d += rng.uniform(hi, hi * 2.5)
    return d


def scan_fleet(hosts: list[str], *, delay_lo: float, delay_hi: float,
               connect_timeout: int, cmd_timeout: int, seed: int | None,
               verbose: bool, quiet: bool) -> list[HostReport]:
    rng = random.Random(seed)
    order = list(hosts)
    rng.shuffle(order)                  # never the same traversal twice

    reports: list[HostReport] = []
    for i, host in enumerate(order):
        if i > 0:
            d = polite_delay(delay_lo, delay_hi, rng)
            if not quiet:
                print(f"  … waiting {d:4.1f}s before {host}", file=sys.stderr, flush=True)
            time.sleep(d)
        if not quiet:
            print(f"  → probing {host} ({i + 1}/{len(order)})", file=sys.stderr, flush=True)
        rep = probe_host(host, connect_timeout=connect_timeout,
                         cmd_timeout=cmd_timeout, verbose=verbose)
        reports.append(rep)
        if not quiet:
            if rep.reachable:
                ngpu = len(rep.gpus)
                nfree = len([g for g in rep.gpus
                             if g.is_free(DEFAULT_UTIL_IDLE, DEFAULT_MEM_BUSY_FRAC)])
                print(f"    ok  {ngpu} GPU(s), {nfree} idle, {rep.latency_s:.1f}s",
                      file=sys.stderr, flush=True)
            else:
                print(f"    !!  {rep.error}", file=sys.stderr, flush=True)

    reports.sort(key=lambda r: r.host)
    return reports


# --------------------------------------------------------------------------
# Cache / history
# --------------------------------------------------------------------------

def _report_to_dict(r: HostReport) -> dict[str, Any]:
    d = asdict(r)
    d["gpus"] = [asdict(g) for g in r.gpus]
    return d


def _report_from_dict(d: dict[str, Any]) -> HostReport:
    gpus = [GPUInfo(**g) for g in d.pop("gpus", [])]
    return HostReport(gpus=gpus, **d)


def save_cache(reports: list[HostReport]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scanned_at": time.time(), "reports": [_report_to_dict(r) for r in reports]}
    CACHE_PATH.write_text(json.dumps(payload, indent=1))
    with HISTORY_PATH.open("a") as fh:
        fh.write(json.dumps(payload) + "\n")


def load_cache(max_age_s: float) -> tuple[list[HostReport], float] | None:
    if not CACHE_PATH.exists():
        return None
    try:
        payload = json.loads(CACHE_PATH.read_text())
    except json.JSONDecodeError:
        return None
    age = time.time() - payload.get("scanned_at", 0)
    if age > max_age_s:
        return None
    return [_report_from_dict(d) for d in payload["reports"]], age


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

C_RESET, C_DIM, C_BOLD = "\033[0m", "\033[2m", "\033[1m"
C_GREEN, C_YELLOW, C_RED, C_CYAN = "\033[32m", "\033[33m", "\033[31m", "\033[36m"


def _color(s: str, c: str, enabled: bool) -> str:
    return f"{c}{s}{C_RESET}" if enabled else s


def render_table(reports: list[HostReport], args, color: bool) -> str:
    rows = []
    header = f"{'HOST':<10} {'SCORE':>6}  {'GPUS':<5} {'IDLE':<5} {'BEST FREE GPU':<28} {'LOAD':<10} {'RAM free':>9}  USERS"
    rows.append(_color(header, C_BOLD, color))
    rows.append(_color("-" * len(header), C_DIM, color))

    for r in reports:
        if not r.reachable:
            hint = ""
            if r.error and "host key" in r.error.lower():
                # Not auto-fixed on purpose: a changed host key is either a rebuilt
                # machine or something worth knowing about. The user decides.
                hint = _color("  [verify, then: ssh-keygen -R <host>]", C_YELLOW, color)
            rows.append(_color(f"{r.host:<10} {'—':>6}  unreachable: {r.error}",
                               C_RED, color) + hint)
            continue
        if not r.gpus:
            rows.append(_color(f"{r.host:<10} {'—':>6}  no GPUs visible", C_DIM, color))
            continue

        score = r.score(args.util_idle, args.mem_busy_frac, args.min_free_gb, args.require_idle)
        free = r.free_gpus(args.util_idle, args.mem_busy_frac, args.min_free_gb)
        pool = free or r.usable_gpus(args.min_free_gb)
        pool = sorted(pool, key=lambda g: (g.tier, g.mem_free_gb), reverse=True)
        n_idle = len([g for g in r.gpus if g.is_free(args.util_idle, args.mem_busy_frac)])

        if pool:
            b = pool[0]
            best = f"#{b.index} {b.name[:16]:<16} {b.mem_free_gb:5.1f}/{b.mem_total_gb:.0f}G"
        else:
            best = _color("all busy", C_RED, color)

        load = f"{r.load1:.1f}/{r.ncpu}" if r.load1 is not None and r.ncpu else "?"
        ram = f"{(r.mem_avail_mb or 0) / 1024:.0f}G" if r.mem_avail_mb else "?"
        users = ",".join(u for u in r.logged_in_users if u != os.environ.get("USER", ""))
        users = (users[:24] + "…") if len(users) > 25 else users

        sc = f"{score:6.1f}"
        if score == 0:
            sc = _color(sc, C_RED, color)
        elif score >= 45:
            sc = _color(sc, C_GREEN, color)
        elif score >= 20:
            sc = _color(sc, C_YELLOW, color)

        label = f"{r.host}*" if r.local else r.host   # * marks the host we are on
        rows.append(f"{label:<10} {sc}  {len(r.gpus):<5} {n_idle:<5} {best:<28} "
                    f"{load:<10} {ram:>9}  {_color(users, C_DIM, color)}")
    return "\n".join(rows)


def pick_best(reports: list[HostReport], args) -> tuple[HostReport, GPUInfo] | None:
    ranked = []
    for r in reports:
        s = r.score(args.util_idle, args.mem_busy_frac, args.min_free_gb, args.require_idle)
        if s > 0:
            ranked.append((s, r))
    if not ranked:
        return None
    ranked.sort(key=lambda sr: sr[0], reverse=True)
    best_host = ranked[0][1]
    pool = best_host.free_gpus(args.util_idle, args.mem_busy_frac, args.min_free_gb) \
        or best_host.usable_gpus(args.min_free_gb)
    best_gpu = sorted(pool, key=lambda g: (g.tier, g.mem_free_gb), reverse=True)[0]
    return best_host, best_gpu


def summarize_history(limit: int) -> str:
    if not HISTORY_PATH.exists():
        return "no history yet (run a scan first)"
    entries = []
    with HISTORY_PATH.open() as fh:
        for line in fh:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    entries = entries[-limit:]
    if not entries:
        return "no history yet"

    stats: dict[str, list[int]] = {}
    for e in entries:
        for d in e["reports"]:
            if not d.get("reachable"):
                continue
            n_idle = len([g for g in d.get("gpus", [])
                          if g["util_pct"] <= DEFAULT_UTIL_IDLE
                          and g["mem_used_mib"] / max(1, g["mem_total_mib"]) <= DEFAULT_MEM_BUSY_FRAC])
            stats.setdefault(d["host"], []).append(n_idle)

    lines = [f"idle-GPU count over the last {len(entries)} scan(s):",
             f"{'HOST':<10} {'scans':>6} {'mean idle':>10} {'min':>5} {'max':>5}"]
    for host in sorted(stats):
        v = stats[host]
        lines.append(f"{host:<10} {len(v):>6} {sum(v) / len(v):>10.2f} {min(v):>5} {max(v):>5}")
    return "\n".join(lines)


def check_auth(host: str) -> int:
    """Single-connection diagnostic for key-based SSH."""
    target = f"{host}.{DOMAIN}" if "." not in host else host
    print(f"Testing key-based SSH to {target} (one connection) …")
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
         "-o", "StrictHostKeyChecking=accept-new", target, "echo OK; hostname -s"],
        capture_output=True, text=True, timeout=30)
    if r.returncode == 0 and "OK" in r.stdout:
        print(f"  ✓ works — {r.stdout.strip().splitlines()[-1]}")
        return 0
    print(f"  ✗ failed: {(r.stderr or '').strip() or f'exit {r.returncode}'}")
    print("\nFix (home is shared NFS, so one key covers the whole fleet):")
    print("  ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519_gpusrv -C gpusrv-internal")
    print("  cat ~/.ssh/id_ed25519_gpusrv.pub >> ~/.ssh/authorized_keys")
    print("  printf 'Host gpusrv*\\n  IdentityFile ~/.ssh/id_ed25519_gpusrv\\n  IdentitiesOnly yes\\n' >> ~/.ssh/config")
    print("\nOr forward an agent from your laptop: ssh -A rnx2bc@gpusrv11.cs.virginia.edu")
    return 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Survey UVA CS gpusrv GPU availability, one polite SSH at a time.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage\n-----")[-1])

    p.add_argument("--hosts", default=None,
                   help="comma-separated host list (default: gpusrv01..gpusrv17)")
    p.add_argument("--exclude", default="", help="comma-separated hosts to skip")
    p.add_argument("--sample", type=int, default=0, metavar="N",
                   help="probe only N randomly chosen hosts (0 = all)")

    p.add_argument("--delay-lo", type=float, default=4.0,
                   help="min seconds between connections (default 4)")
    p.add_argument("--delay-hi", type=float, default=14.0,
                   help="max seconds between connections (default 14)")
    p.add_argument("--connect-timeout", type=int, default=8)
    p.add_argument("--cmd-timeout", type=int, default=30)
    p.add_argument("--seed", type=int, default=None,
                   help="seed the host shuffle / delays (debugging only)")

    p.add_argument("--cache-ttl", type=float, default=900.0,
                   help="reuse a cached scan younger than this many seconds (default 900)")
    p.add_argument("--refresh", action="store_true", help="ignore the cache")

    p.add_argument("--min-free-gb", type=float, default=6.0,
                   help="a GPU must have at least this much free VRAM (default 6)")
    p.add_argument("--util-idle", type=int, default=DEFAULT_UTIL_IDLE,
                   help="util%% at or below which a GPU counts as idle (default 10)")
    p.add_argument("--mem-busy-frac", type=float, default=DEFAULT_MEM_BUSY_FRAC,
                   help="VRAM fraction above which a GPU counts as taken (default 0.10)")
    p.add_argument("--require-idle", action="store_true",
                   help="refuse to recommend a host whose GPUs are all shared")

    p.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    p.add_argument("--pick-only", action="store_true", help="print only the winning hostname")
    p.add_argument("--history", type=int, nargs="?", const=20, default=None, metavar="N",
                   help="summarize the last N cached scans and exit (no SSH)")
    p.add_argument("--check-auth", nargs="?", const="gpusrv12", default=None, metavar="HOST",
                   help="one-connection SSH auth diagnostic and exit")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress chatter")
    p.add_argument("-v", "--verbose", action="store_true", help="show ssh stderr")
    p.add_argument("--no-color", action="store_true")

    args = p.parse_args(argv)
    color = (not args.no_color) and sys.stdout.isatty()

    if args.history is not None:
        print(summarize_history(args.history))
        return 0
    if args.check_auth is not None:
        return check_auth(args.check_auth)

    hosts = [h.strip() for h in (args.hosts.split(",") if args.hosts else FLEET) if h.strip()]
    skip = {h.strip() for h in args.exclude.split(",") if h.strip()}
    hosts = [h for h in hosts if h not in skip]
    if args.sample and 0 < args.sample < len(hosts):
        hosts = random.Random(args.seed).sample(hosts, args.sample)

    cached = None if args.refresh else load_cache(args.cache_ttl)
    if cached is not None:
        reports, age = cached
        if not args.quiet and not args.pick_only:
            print(f"{_color(f'using cached scan from {age / 60:.1f} min ago', C_DIM, color)} "
                  f"{_color('(--refresh to rescan)', C_DIM, color)}", file=sys.stderr)
    else:
        if shutil.which("ssh") is None:
            print("ssh not found on PATH", file=sys.stderr)
            return 2
        est = len(hosts) * ((args.delay_lo + args.delay_hi) / 2 + 2)
        if not args.quiet:
            print(f"Scanning {len(hosts)} host(s), one connection at a time "
                  f"(~{est / 60:.1f} min expected)…", file=sys.stderr)
        reports = scan_fleet(hosts, delay_lo=args.delay_lo, delay_hi=args.delay_hi,
                             connect_timeout=args.connect_timeout,
                             cmd_timeout=args.cmd_timeout, seed=args.seed,
                             verbose=args.verbose, quiet=args.quiet)
        save_cache(reports)

    pick = pick_best(reports, args)

    if args.pick_only:
        print(pick[0].host if pick else "")
        return 0 if pick else 1

    if args.json:
        out = {
            "scanned_at": datetime.now(timezone.utc).isoformat(),
            "constraints": {"min_free_gb": args.min_free_gb, "util_idle": args.util_idle,
                            "mem_busy_frac": args.mem_busy_frac,
                            "require_idle": args.require_idle},
            "hosts": [
                {**_report_to_dict(r),
                 "score": r.score(args.util_idle, args.mem_busy_frac,
                                  args.min_free_gb, args.require_idle)}
                for r in reports],
            "recommendation": None if not pick else {
                "host": pick[0].host, "fqdn": f"{pick[0].host}.{DOMAIN}",
                "gpu_index": pick[1].index, "gpu_name": pick[1].name,
                "free_gb": round(pick[1].mem_free_gb, 1),
            },
        }
        print(json.dumps(out, indent=2))
        return 0

    print()
    print(render_table(reports, args, color))
    print()

    if pick is None:
        print(_color("No host satisfies the constraints. "
                     "Try lowering --min-free-gb or dropping --require-idle.", C_RED, color))
        return 1

    host, gpu = pick
    shared = not gpu.is_free(args.util_idle, args.mem_busy_frac)
    print(_color(f"→ recommended: {host.host}.{DOMAIN}", C_BOLD + C_GREEN, color))
    print(f"    GPU {gpu.index}  {gpu.name}  "
          f"{gpu.mem_free_gb:.1f} GB free / {gpu.mem_total_gb:.0f} GB, {gpu.util_pct}% util"
          + (_color("  [shared — someone else is on this card]", C_YELLOW, color) if shared else ""))
    print()
    print(_color("    ssh " + f"{host.host}.{DOMAIN}", C_CYAN, color))
    print(_color(f"    CUDA_VISIBLE_DEVICES={gpu.index} python train.py", C_CYAN, color))
    print()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
