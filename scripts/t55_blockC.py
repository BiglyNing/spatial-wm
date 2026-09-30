#!/usr/bin/env python3
"""
Task 55 Block C -- ablate PC1 of the TRAINED embedding table and ask what it is FOR.

PC1 is 25.7% of the table's variance (§48) and has resisted six semantic candidates:
latitude +0.038, longitude -0.028, mean log label -0.033, window count +0.072, on-path
count +0.110, row norm +0.005 -- while NOT being ignored by the computation (gradient
alignment 0.245 against a 0.125 chance level, §49 b1). This stops asking what it encodes
and asks what removing it costs.

Instrument is §47's `task47_singleablate.py` with ONE substitution: the basis handed in is
the trained table's own principal directions, not §42's pinned frame q1/q2/q3. Same table,
same frozen exam, same scoring, one direction at a time.

TWO controls, because they answer different objections:
  * `random`   -- an arbitrary unit direction. The §42/§47 precedent control. It removes
                  ~1/d_embed = 1.6% of table energy, so it tests "does removing ANY
                  direction hurt", not "does removing THIS MUCH variance hurt".
  * `matched`  -- a direction carrying the SAME table energy as the PC being tested,
                  built as a two-component mix a*u_hi + b*u_lo (a^2+b^2=1) whose energy is
                  solved to the target exactly. This is the brief's control and the one
                  that separates "PC1 matters" from "a quarter of the variance matters".
Both are reported with their realised `table_energy` so the match is checkable, not
asserted.

c3 (§50k): the table is ANTI-correlated with competence -- the pair-MLP null, at chance on
the task, carries MORE local structure than the model. So the sign of the drop is a
result either way: a NEGATIVE drop (ablation IMPROVES the exam) would say PC1 is part of
what hurts. Reported unfiltered.

    python3 scripts/t55_blockC.py --device 0
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.model import ModelConfig, SetTransformer                    # noqa: E402
from task46_b_ablate import ARMS, exams, score                       # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "sep07"

# Declared output schema -- asserted by stage_check (§47 precedent: a manifest rebuild
# passed existence-and-mtime checks while five of six figure units were empty).
ARM_KEYS = ("run", "checkpoint_sha256", "baseline_accuracy", "table_var_frac",
            "pc", "control_random", "control_matched")
PC_KEYS = ("ablated", "drop", "table_energy")


def pcs(E0: torch.Tensor, n: int):
    """Principal directions of the CENTRED table, plus each one's share of table energy."""
    mu = E0.mean(0, keepdim=True)
    Xc = E0 - mu
    # full_matrices=False -> Vh is [d, d]; rows are the principal directions
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    var = (S ** 2)
    frac = (var / var.sum()).detach().cpu().numpy()
    return mu, Vh[:n].T.contiguous(), frac, Vh.T.contiguous(), var


def ablate_(model, E0, mu, q):
    """Zero the coordinate along q, centring first so the PC coordinate is exactly zeroed."""
    with torch.no_grad():
        Xc = E0 - mu
        model.embed.weight.copy_(mu + (Xc - (Xc @ q) @ q.T))


def energy(E0, mu, q):
    Xc = E0 - mu
    return float(((Xc @ q) ** 2).sum() / (Xc ** 2).sum())


def matched_direction(Vfull, var, target, rng, exclude=0):
    """Unit direction with table energy == target, as a mix of a high- and a low-var PC.

    energy(a*u_hi + b*u_lo) = a^2*e_hi + b^2*e_lo with a^2+b^2 = 1, so
    a^2 = (target - e_lo) / (e_hi - e_lo). Solvable whenever e_lo <= target <= e_hi.
    u_hi and u_lo are themselves random unit vectors inside disjoint PC blocks, so the
    control is a genuinely different direction rather than a rescaled PC.
    """
    d = Vfull.shape[1]
    frac = (var / var.sum()).detach().cpu().numpy()
    hi_idx = [i for i in range(1, max(2, d // 8)) if i != exclude]
    lo_idx = list(range(d // 2, d))
    for _ in range(200):
        ch = torch.as_tensor(rng.normal(size=len(hi_idx)), dtype=Vfull.dtype,
                             device=Vfull.device); ch /= ch.norm()
        cl = torch.as_tensor(rng.normal(size=len(lo_idx)), dtype=Vfull.dtype,
                             device=Vfull.device); cl /= cl.norm()
        u_hi = Vfull[:, hi_idx] @ ch
        u_lo = Vfull[:, lo_idx] @ cl
        e_hi = float((ch ** 2 * torch.as_tensor(frac[hi_idx], dtype=ch.dtype,
                                                device=ch.device)).sum())
        e_lo = float((cl ** 2 * torch.as_tensor(frac[lo_idx], dtype=cl.dtype,
                                                device=cl.device)).sum())
        if not (e_lo <= target <= e_hi):
            continue
        a2 = (target - e_lo) / (e_hi - e_lo)
        a, b = float(np.sqrt(a2)), float(np.sqrt(1 - a2))
        q = a * u_hi + b * u_lo
        q = q / q.norm()
        return q.reshape(-1, 1)
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+",
                   default=["baseline_seed0", "baseline_seed1", "baseline_seed2"])
    p.add_argument("--n-pc", type=int, default=3)
    p.add_argument("--n-control", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "t55_blockC_pc_ablation.json"))
    a = p.parse_args(argv)

    device = a.device if torch.cuda.is_available() else "cpu"
    results, t0 = {}, time.time()

    for arm in a.arms:
        if arm not in ARMS:
            print(f"  {arm}: not in ARMS registry, skipped", flush=True); continue
        run, shared_run = ARMS[arm]
        ck = RUNS / run / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {arm}: absent, skipped", flush=True); continue
        cfg = json.loads((RUNS / run / "config.json").read_text())
        mcfg = ModelConfig(**cfg["model"]); mcfg.embed_init = mcfg.embed_pin = None
        model = SetTransformer(mcfg).to(device)
        model.load_state_dict(torch.load(ck, map_location=device,
                                         weights_only=False)["model"])
        model.eval()
        ev = exams(shared_run)
        y_mean, y_std = cfg["y_mean"], cfg["y_std"]
        E0 = model.embed.weight.detach().clone()
        mu, Q, frac, Vfull, var = pcs(E0, a.n_pc)
        base = score(model, ev, y_mean, y_std, device)
        row = {"run": run, "checkpoint_sha256": F.sha256_file(ck)[:16],
               "baseline_accuracy": base, "table_var_frac": frac[:10].tolist(),
               "pc": {}, "control_random": {}, "control_matched": {}}

        for j in range(a.n_pc):
            q = Q[:, j:j + 1]
            ablate_(model, E0, mu, q)
            s = score(model, ev, y_mean, y_std, device)
            row["pc"][f"pc{j+1}"] = {
                "ablated": s, "drop": {n: base[n] - s[n] for n in base},
                "table_energy": energy(E0, mu, q)}

        # control 1: arbitrary unit direction (the precedent control)
        ctrl = []
        for jj in range(a.n_control):
            g = np.random.default_rng(9100 + jj).normal(size=(E0.shape[1], 1))
            C = torch.as_tensor(g, dtype=torch.float32, device=device)
            C = C / C.norm()
            ablate_(model, E0, mu, C)
            ctrl.append((score(model, ev, y_mean, y_std, device), energy(E0, mu, C)))
        row["control_random"] = {
            "drop_mean": {n: float(np.mean([base[n] - c[n] for c, _ in ctrl])) for n in base},
            "drop_sd": {n: float(np.std([base[n] - c[n] for c, _ in ctrl])) for n in base},
            "table_energy_mean": float(np.mean([e for _, e in ctrl]))}

        # control 2: matched table energy to PC1 (the brief's control)
        target = row["pc"]["pc1"]["table_energy"]
        mctrl = []
        for jj in range(a.n_control):
            rng = np.random.default_rng(9200 + jj)
            C = matched_direction(Vfull, var, target, rng, exclude=0)
            if C is None:
                continue
            ablate_(model, E0, mu, C)
            mctrl.append((score(model, ev, y_mean, y_std, device), energy(E0, mu, C)))
        row["control_matched"] = {
            "n": len(mctrl), "target_energy": target,
            "drop_mean": {n: float(np.mean([base[n] - c[n] for c, _ in mctrl])) for n in base}
                          if mctrl else None,
            "drop_sd": {n: float(np.std([base[n] - c[n] for c, _ in mctrl])) for n in base}
                        if mctrl else None,
            "table_energy_mean": float(np.mean([e for _, e in mctrl])) if mctrl else None}

        with torch.no_grad():
            model.embed.weight.copy_(E0)
        results[arm] = row
        pc1 = row["pc"]["pc1"]
        print(f"  {arm:18s} base {base['seenwin']:.4f} | "
              f"pc1 {pc1['drop']['seenwin']:+.4f} (E={pc1['table_energy']:.3f}) | "
              f"rand {row['control_random']['drop_mean']['seenwin']:+.4f} | "
              f"matched {row['control_matched']['drop_mean']['seenwin'] if mctrl else float('nan'):+.4f}",
              flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"task": "t55_blockC_pc_ablation",
               "note": "PC directions are of the CENTRED trained table. Ablation zeroes "
                       "the coordinate along the direction and restores the mean. "
                       "control_matched carries PC1's table energy by construction; its "
                       "realised energy is reported for checking.",
               "arm_keys": list(ARM_KEYS), "pc_keys": list(PC_KEYS),
               "arms": results, "total_seconds": round(time.time() - t0, 1),
               "complete": True}
    with single_writer(dest):
        dest.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
