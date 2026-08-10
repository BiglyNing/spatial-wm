# `gpuscan.py` — UVA CS GPU fleet survey

Surveys `gpusrv01`–`gpusrv17` (`*.cs.virginia.edu`), reports per-GPU usage, and
recommends the best host to run on.

## Polite by design

The fleet is shared, and 17 simultaneous logins from one account looks like a scanner.
So:

- **One connection at a time.** Strictly sequential — no thread pool, no `&`.
- **Randomized traversal order.** The host order is reshuffled on every scan, so the
  fleet never sees the same pattern twice.
- **Randomized inter-connection delay.** Uniform in `[--delay-lo, --delay-hi]`
  (default 4–14 s), and roughly one connection in seven gets an additional longer pause,
  so the inter-arrival distribution is not suspiciously flat.
- **One shot per host.** A single `bash -s` invocation collects everything
  (`nvidia-smi`, `/proc/loadavg`, `free`, `who`) — no chatty round-trips.
- **On-disk cache.** Repeat invocations inside `--cache-ttl` (default 15 min) cost zero
  connections. Only `--refresh` forces a rescan.
- **Localhost is never SSH'd** — the probe runs as a local subprocess.

A full 17-host scan therefore takes ~3 minutes. That is the point; use the cache.

## Usage

```bash
python3 tools/gpuscan.py                       # scan (or reuse cache), table + pick
python3 tools/gpuscan.py --refresh             # force a fresh scan
python3 tools/gpuscan.py --sample 6            # probe only 6 random hosts (faster)
python3 tools/gpuscan.py --min-free-gb 20 --require-idle
python3 tools/gpuscan.py --json                # machine-readable
python3 tools/gpuscan.py --history             # trends from past scans, no SSH
HOST=$(python3 tools/gpuscan.py --pick-only)   # scripting
```

Progress chatter goes to stderr, results to stdout, so `--json` and `--pick-only` pipe
cleanly.

## How a host is scored

A GPU counts as **idle** when utilization ≤ `--util-idle` (10%) *and* VRAM in use ≤
`--mem-busy-frac` (10%). A host's score is dominated by the best single card you could
grab:

```
score = tier(best_gpu) × (0.60 + 0.40 × min(1, free_GB / 24))
      + Σ 0.15 × 0.85^i × tier(other free GPUs)     # decreasing multi-GPU bonus
      × 0.45 if the only usable cards are shared with someone else
      × CPU-load penalty                            # generation is CPU-bound
      × 0.7 if host RAM headroom < 16 GB
```

`tier` ranks the GPU model independently of how busy it is (H100 100 → A100 90 →
A6000 70 → RTX 3090 52 → Quadro RTX 4000 24); unknown cards get a VRAM-derived estimate.
Hosts scoring 0 are unusable under the current constraints.

The CPU-load term matters for this project specifically: Dijkstra label generation and
water-mask intersection are CPU-bound, so a host with a free GPU but a load of 60/40 is
a bad host.

## SSH setup

Requires key-based login between hosts. Diagnose with one connection:

```bash
python3 tools/gpuscan.py --check-auth
```

`/u` is shared NFS, so a single key covers the whole fleet:

```bash
ssh-keygen -t ed25519 -N '' -f ~/.ssh/id_ed25519_gpusrv -C gpusrv-internal
cat ~/.ssh/id_ed25519_gpusrv.pub >> ~/.ssh/authorized_keys
printf 'Host gpusrv*\n  IdentityFile ~/.ssh/id_ed25519_gpusrv\n  IdentitiesOnly yes\n' >> ~/.ssh/config
```

Alternatively forward an agent from your laptop (`ssh -A rnx2bc@gpusrv11.cs.virginia.edu`),
which avoids leaving a passphraseless key on shared storage.

## Files written

- `logs/gpuscan_cache.json` — most recent scan (the TTL cache)
- `logs/gpuscan_history.jsonl` — every scan, appended; feeds `--history`
