#!/usr/bin/env python3
"""
Task 54 Block B -- THE COORDINATE ENCODER.  h(lat, lon) -> v, ONE function for the globe.

Runs only because Block A's a3 transfer succeeded; if per-location inversion had not
transferred, a shared encoder would be hopeless and the brief says to skip this.

b1  train h on real cities through the FROZEN model, on the same distance loss Block A
    used. Generalisation is asked on two axes that are NOT the same question:
      held-out CITIES  (locations h never saw, inside regions it did)
      held-out WINDOWS (city sets the optimiser never saw)
b2  HELD-OUT REGIONS. Train on four, test on the fifth. This is the exact test the probes
    failed (§33, §35, §38, §40), run in the opposite direction: probes go
    embedding -> coordinates, this goes coordinates -> embedding.

    b2 REINTRODUCES the shared-parameter failure mode Block A was built to avoid -- an h
    fitted on Europe can absorb European idiosyncrasies and carry them to Africa. That is
    the price of asking the stronger question and it is stated, not hidden. It is also
    exactly why b1's held-out-city number is reported beside it: b1 shares parameters
    across locations WITHIN a region, b2 across regions.

Training targets are free: the 64 Task 53 windows carry the full 250x250 TRUE TRAVEL
matrix, so every city in every window is a supervised target (~16,000 of them) with no
new graph work.

Controls at every evaluation, same ladder as Block A: the city's OWN trained row (the
model's own error, the floor), a random vector at the median row norm, and a real row
from >= 2,000 km away.

  python scripts/t54_blockB.py --subject transformer_seed0 --mode b1
  python scripts/t54_blockB.py --subject transformer_seed0 --mode b2
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch                                                            # noqa: E402
import torch.nn as nn                                                   # noqa: E402
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402
from swm.cities import lonlat_to_xyz                                    # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

WIN = C.OUT / "t53_windows"
REGION_NAMES = ["Europe/MENA", "S.America", "Africa", "N.America", "Asia/Oceania"]


class Encoder(nn.Module):
    """(lat, lon) -> v in R^64.

    The input is the ECEF unit vector plus Fourier features of it, NOT raw lat/lon: raw
    degrees put a seam at the dateline and a singularity at each pole, and a shared
    function that has to learn around those is being tested on the parameterisation
    rather than on the geometry. Nothing here sees the embedding table.
    """

    def __init__(self, d_out=64, hidden=256, n_freq=6, depth=3):
        super().__init__()
        self.n_freq = n_freq
        d_in = 3 + 3 * 2 * n_freq
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers += [nn.Linear(d, d_out)]
        self.net = nn.Sequential(*layers)

    def feats(self, xyz):
        f = [xyz]
        for k in range(self.n_freq):
            f += [torch.sin(2 ** k * np.pi * xyz), torch.cos(2 ** k * np.pi * xyz)]
        return torch.cat(f, -1)

    def forward(self, xyz):
        return self.net(self.feats(xyz))


def load_windows():
    out = []
    for p in sorted(WIN.glob("win_*.npz")):
        d = np.load(p)
        out.append({"e": int(p.stem.split("_")[1]), "ids": d["ids"],
                    "T": d["T"].astype(np.float64), "latlon": d["latlon"]})
    return out


def batch_loss(sub, enc, win, tgt_pos, E1, xyz_t):
    """One window, B target cities. Each copy of the window has that city's slot filled by
    h(its coordinates) and flagged as source; the loss is over every OTHER city's true
    travel distance from it."""
    dev = sub.device
    B = len(tgt_pos)
    n = len(win["ids"])
    V = enc(xyz_t)                                        # [B, 64]
    E = E1.unsqueeze(0).repeat(B, 1, 1)
    E = E.clone()
    E[torch.arange(B, device=dev), tgt_pos] = V
    src = torch.zeros((B, n), dtype=torch.bool, device=dev)
    src[torch.arange(B, device=dev), tgt_pos] = True
    pad = torch.ones((B, n), dtype=torch.bool, device=dev)
    p = T.fwd(sub, E, src, pad)
    Y = win["Ynorm"][tgt_pos.cpu().numpy()]
    M = win["Ymask"][tgt_pos.cpu().numpy()]
    Yt = torch.from_numpy(Y).float().to(dev)
    Mt = torch.from_numpy(M).float().to(dev)
    se = ((p - Yt) ** 2 * Mt).sum(1) / Mt.sum(1).clamp(min=1)
    return se.mean(), se.detach()


@torch.no_grad()
def eval_set(sub, enc, wins, sel, guard, rng, table_ctrl=True):
    """Mean fit over (window, city) pairs, with the control ladder on the same pairs."""
    dev = sub.device
    acc = {"enc": [], "self_row": [], "null_random": [], "null_far": []}
    nr = float(np.median(np.linalg.norm(sub.table, axis=1)))
    for wi, pos in sel:
        w = wins[wi]
        n = len(w["ids"])
        E1 = sub.tok(w["ids"])
        pos_t = torch.from_numpy(np.asarray(pos, np.int64)).to(dev)
        xyz = torch.from_numpy(w["xyz"][np.asarray(pos)]).float().to(dev)
        _, se = batch_loss(sub, enc, w, pos_t, E1, xyz)
        acc["enc"] += se.cpu().numpy().tolist()
        if not table_ctrl:
            continue
        B = len(pos)
        for lab in ("self_row", "null_random", "null_far"):
            if lab == "self_row":
                Vc = torch.from_numpy(sub.table[w["ids"][np.asarray(pos)]].astype(np.float32)).to(dev)
            elif lab == "null_random":
                R = rng.standard_normal((B, sub.d))
                R = R / np.linalg.norm(R, axis=1, keepdims=True) * nr
                Vc = torch.from_numpy(R.astype(np.float32)).to(dev)
            else:
                far = []
                for k in pos:
                    dd = haversine_km(w["latlon"][k, 0], w["latlon"][k, 1],
                                      w["latlon"][:, 0], w["latlon"][:, 1])
                    cand = np.nonzero(dd >= 2000)[0]
                    far.append(w["ids"][int(rng.choice(cand))] if len(cand)
                               else w["ids"][int(rng.integers(n))])
                Vc = torch.from_numpy(sub.table[np.array(far)].astype(np.float32)).to(dev)
            E = E1.unsqueeze(0).repeat(B, 1, 1).clone()
            E[torch.arange(B, device=dev), pos_t] = Vc
            src = torch.zeros((B, n), dtype=torch.bool, device=dev)
            src[torch.arange(B, device=dev), pos_t] = True
            pad = torch.ones((B, n), dtype=torch.bool, device=dev)
            p = T.fwd(sub, E, src, pad)
            Y = torch.from_numpy(w["Ynorm"][np.asarray(pos)]).float().to(dev)
            M = torch.from_numpy(w["Ymask"][np.asarray(pos)]).float().to(dev)
            se = ((p - Y) ** 2 * M).sum(1) / M.sum(1).clamp(min=1)
            acc[lab] += se.cpu().numpy().tolist()
    out = {}
    for k, v in acc.items():
        if v:
            out[k] = {"mse": float(np.mean(v)), "mult_mean": float(np.exp(np.sqrt(np.mean(v)) * C.Y_STD)),
                      "n": len(v)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--mode", default="b1", choices=["b1", "b2"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=250)
    a = ap.parse_args(argv)

    outd = T.OUT / "t54_b" / a.subject
    outd.mkdir(parents=True, exist_ok=True)
    sub = C.Subject(a.subject)
    guard = C.OODGuard(sub.table, device=sub.device)
    world = C.world()
    region = world["region"]
    rng = np.random.default_rng(54)
    dev = sub.device

    wins = load_windows()
    for w in wins:
        n = len(w["ids"])
        Y = w["T"].copy()
        M = np.isfinite(Y) & (Y > 0)
        np.fill_diagonal(M, False)
        w["Ymask"] = M.astype(np.float64)
        w["Ynorm"] = np.where(M, T.to_norm(np.where(M, Y, 1.0)), 0.0)
        w["xyz"] = lonlat_to_xyz(w["latlon"][:, 1], w["latlon"][:, 0]).astype(np.float64)
        w["region"] = region[w["ids"]]
    n_win = len(wins)
    win_held = set(range(n_win - 12, n_win))          # windows never trained on
    win_train = [i for i in range(n_win) if i not in win_held]

    folds = ([None] if a.mode == "b1" else sorted(set(int(r) for w in wins for r in w["region"])))
    results = []
    for fold in folds:
        enc = Encoder(d_out=sub.d, hidden=a.hidden).to(dev)
        opt = torch.optim.Adam(enc.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)

        def pool(widx, want_fold_in):
            out = []
            for wi in widx:
                w = wins[wi]
                n = len(w["ids"])
                ok = np.nonzero(w["Ymask"].sum(1) >= 30)[0]
                if a.mode == "b2":
                    inf = (w["region"][ok] == fold)
                    ok = ok[inf] if want_fold_in else ok[~inf]
                if a.mode == "b1":
                    # held-out CITIES: a deterministic 20% of the vocabulary, so the same
                    # city is never train in one window and test in another.
                    h = (w["ids"][ok] % 5) == 0
                    ok = ok[h] if want_fold_in else ok[~h]
                if len(ok):
                    out.append((wi, ok))
            return out

        tr_pool = pool(win_train, False)
        te_city = pool(win_train, True)
        te_win = pool(sorted(win_held), True if a.mode == "b2" else True)
        t0 = time.time()
        log = []
        for it in range(a.steps):
            wi, ok = tr_pool[rng.integers(len(tr_pool))]
            w = wins[wi]
            pos = rng.choice(ok, min(a.batch, len(ok)), replace=False)
            pos_t = torch.from_numpy(pos.astype(np.int64)).to(dev)
            xyz = torch.from_numpy(w["xyz"][pos]).float().to(dev)
            E1 = sub.tok(w["ids"])
            opt.zero_grad(set_to_none=True)
            loss, _ = batch_loss(sub, enc, w, pos_t, E1, xyz)
            loss.backward(); opt.step(); sched.step()
            if (it + 1) % a.eval_every == 0 or it == 0:
                sel_tr = [tr_pool[i] for i in rng.choice(len(tr_pool), min(6, len(tr_pool)), replace=False)]
                sel_tr = [(wi_, p_[:a.batch]) for wi_, p_ in sel_tr]
                ev = {"it": it + 1, "train_loss": float(loss.item()),
                      "fit_train": eval_set(sub, enc, wins, sel_tr, guard, rng, False)}
                log.append(ev)
                print(f"  [{a.mode}{'' if fold is None else f' fold{fold}'}] it {it+1} "
                      f"loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
        def take(p, k=10):
            if not p:
                return []
            idx = rng.choice(len(p), min(k, len(p)), replace=False)
            return [(p[i][0], p[i][1][:a.batch]) for i in idx]
        res = {"schema": T.SCHEMA, "subject": a.subject, "mode": a.mode,
               "fold": fold, "fold_name": (REGION_NAMES[fold] if fold is not None
                                           and fold < len(REGION_NAMES) else None),
               "steps": a.steps, "batch": a.batch, "lr": a.lr, "hidden": a.hidden,
               "n_params": int(sum(p.numel() for p in enc.parameters())),
               "n_train_windows": len(win_train), "n_held_windows": len(win_held),
               "eval": {"train_cities_train_windows": eval_set(sub, enc, wins, take(tr_pool), guard, rng),
                        "held_cities_train_windows": eval_set(sub, enc, wins, take(te_city), guard, rng),
                        "held_windows": eval_set(sub, enc, wins, take(te_win), guard, rng)},
               "log": log, "secs": round(time.time() - t0, 1), "prov": sub.prov,
               "host": C.host_stall()}
        with torch.no_grad():
            allx = np.concatenate([w["xyz"] for w in wins], 0)
            Vs = enc(torch.from_numpy(allx).float().to(dev)).cpu().numpy()
        ch = guard.check(Vs.astype(np.float64))
        res["ood"] = {"in_dist_frac": float(ch["in_dist"].mean()),
                      "norm_mean": float(ch["norm"].mean()),
                      "nn_dist_mean": float(ch["nn_dist"].mean()),
                      "real_norm_median": float(np.median(np.linalg.norm(sub.table, axis=1))),
                      "nn_p99": guard.nn_p99}
        C.jsonl(outd / f"_rows_{a.mode}.jsonl", res)
        results.append(res)
        e = res["eval"]
        print(f"[{a.mode} fold={fold}] enc/self_row  "
              f"train {e['train_cities_train_windows']['enc']['mse']:.4f}/"
              f"{e['train_cities_train_windows']['self_row']['mse']:.4f}  "
              f"heldcity {e['held_cities_train_windows']['enc']['mse']:.4f}/"
              f"{e['held_cities_train_windows']['self_row']['mse']:.4f}  "
              f"heldwin {e['held_windows']['enc']['mse']:.4f}/"
              f"{e['held_windows']['self_row']['mse']:.4f}  "
              f"indist {res['ood']['in_dist_frac']:.2f}", flush=True)

    C.atomic_json(outd / f"_done_{a.mode}.json",
                  {"schema": T.SCHEMA, "subject": a.subject, "mode": a.mode,
                   "n_folds": len(results), "complete": True})
    print(f"BLOCK B {a.mode} DONE {a.subject}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
