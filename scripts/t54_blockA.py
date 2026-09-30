#!/usr/bin/env python3
"""
Task 54 Block A -- DIRECT INVERSION, one subject per process.

a1  identifiability   does v* recover the trained row? spread across restarts
a1b self-target       the same inversion against the MODEL'S OWN outputs from the true
                      row. This separates "the map v -> outputs is not injective" from
                      "the model cannot fit real travel distances exactly". a1 alone
                      cannot tell those apart, and the brief's reading of a1 depends on
                      which one is true.
a2  fit quality       in-sample, in log-space MSE and multiplicative error, against the
                      model's OWN error as the floor -- not against zero (§47)
a3  TRANSFER          fit on windows never optimised against, swept over n_train {1,3,10}
a4  barriers          travel and great-circle ratios for targets across water (§49 d2)
a5  manifold          v* saved per target for the geometry pass
a6  OOD guard         norm and nearest-real-row distance for every v*, free arm AND
                      norm-clipped arm, every result reported twice

Controls, without which a transfer number means nothing:
  self_row      the target city's own trained row -- the model's own error (real targets)
  nearest_row   the nearest real city's row (point targets have no own row)
  null_random   random vectors at the median real row norm
  null_far      trained rows of real cities >= 2,000 km away
A v* that encodes location must beat null_random and null_far by a wide margin and
approach self_row. If it merely beats nothing, the fit was 249 numbers.

One JSONL row per (target, n_train, arm), flushed and fsynced as it lands: if this dies at
30%, 30% is on disk and readable.

  python scripts/t54_blockA.py --subject transformer_seed0
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch                                                            # noqa: E402
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

TGT = T.OUT / "t54_targets"
SWEEP_FAMILIES = {"real_seen"}          # the a3 n_train sweep runs here
N_HELD = 4


def load_target(p: Path):
    d = np.load(p, allow_pickle=True)
    meta = json.loads(str(d["meta"][0]))
    return d, meta


MIN_LABELS = 30


def make_wins(sub, d, idxs):
    """Windows with almost no reachable labels are DROPPED, not carried.

    A target can sit in a window it reaches on only a handful of edges; the fit is then
    computed over <30 numbers and, at zero reachable cities, over an empty slice -- which
    returns nan and, averaged, silently voids the target. Caught in the first launch:
    `grid_00015` produced nan across four subjects. Dropping is right rather than
    imputing, because reachability is a property of the frozen graph, not missing data."""
    out = []
    for i in idxs:
        ids = d["ids"][i]; ids = ids[ids >= 0]
        n = len(ids)
        w = T.InvWindow(int(d["window_id"][i]), ids, sub.tok(ids),
                        d["truth_km"][i][:n],
                        "substitute" if d["pos"][i] >= 0 else "append",
                        int(d["pos"][i]) if d["pos"][i] >= 0 else 0,
                        d["gc_km"][i][:n])
        if int(w.mask.sum()) >= MIN_LABELS:
            out.append(w)
    return out


def agg(s):
    return {"mse": float(s["mse"].mean()), "mse_per_restart": s["mse"].mean(1).tolist(),
            "mult_mean": float(s["mult_mean"].mean()),
            "mult_median": float(s["mult_median"].mean()),
            "n_labels": int(s["n"].sum())}


def ratios(sub, wins, V):
    """a4. pred/true-travel and pred/great-circle, on HELD-OUT windows. §49 d2's pinned
    model sat at x1.11 travel and x1.43 great-circle; a model that routes around water
    shows travel ~1 and gc >> 1, and both controls there did the opposite."""
    s = T.score(sub, wins, V)
    rt, rg = [], []
    for wi, w in enumerate(wins):
        m = w.mask
        pk = s["pred_km"][wi]
        rt.append(np.median(pk / w.y_km[m][None], axis=1))
        g = w.gc_km[m]
        ok = g > 1
        rg.append(np.median(pk[:, ok] / g[ok][None], axis=1))
    return (float(np.mean(rt)), float(np.mean(rg)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--sweep", default="1,3,10")
    ap.add_argument("--n-train", type=int, default=3)
    ap.add_argument("--n-sweep-targets", type=int, default=12)
    ap.add_argument("--families", default="")
    ap.add_argument("--arms", default="free,clip,prox")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    outd = T.OUT / "t54_a" / a.subject
    outd.mkdir(parents=True, exist_ok=True)
    rows_path = outd / "_rows.jsonl"
    sub = C.Subject(a.subject)
    guard = C.OODGuard(sub.table, device=sub.device)
    world = C.world()
    latlon = world["latlon"]
    rng = np.random.default_rng(54)

    done = set()
    if rows_path.exists():
        for ln in rows_path.read_text().splitlines():
            try:
                r = json.loads(ln); done.add((r["target"], r["n_train"], r["arm"]))
            except Exception:
                pass

    C.atomic_json(outd / "_meta.json",
                  {"schema": T.SCHEMA, "subject": a.subject, "prov": sub.prov,
                   "guard": guard.summary(), "steps": a.steps, "restarts": a.restarts,
                   "lr": a.lr, "sweep": a.sweep, "n_train_default": a.n_train,
                   "host": C.host_stall(), "model_floor_mult": [T.MODEL_MULT_MEAN,
                                                                T.MODEL_MULT_MEDIAN]})

    FAM_ORDER = {"real_seen": 0, "real_held": 1, "inv_water": 2, "inv_land": 3,
                 "traverse": 4, "grid": 5}
    files = sorted(TGT.glob("*.npz"),
                   key=lambda f: (FAM_ORDER.get(f.name.rsplit("_", 1)[0], 9), f.name))
    if a.families:
        fams = set(a.families.split(","))
        files = [f for f in files if f.name.rsplit("_", 1)[0] in fams]
    if a.limit:
        files = files[:a.limit]
    sweep_vals = [int(x) for x in a.sweep.split(",")]
    n_sweep_used = 0
    t0 = time.time()

    for fi, fp in enumerate(files):
        d, meta = load_target(fp)
        name = fp.stem
        fam = meta["kind"]
        W = len(d["window_id"])
        if W < 5:
            continue
        held_idx = list(range(W - N_HELD, W))
        pool = list(range(0, W - N_HELD))
        if fam in SWEEP_FAMILIES and n_sweep_used < a.n_sweep_targets:
            ns = [n for n in sweep_vals if n <= len(pool)]
            n_sweep_used += 1
        else:
            ns = [min(a.n_train, len(pool))]
        has_city = "city" in meta          # a real vocabulary city sits at `pos`
        held = make_wins(sub, d, held_idx)
        if len(held) < 2:
            print(f"SKIP {fp.stem}: only {len(held)} held windows clear "
                  f"{MIN_LABELS} labels", flush=True)
            continue
        lat, lon = meta["lat"], meta["lon"]

        # -- controls, computed once per target, on the held-out windows --
        ctrl = {}
        dall = haversine_km(lat, lon, latlon[:, 0], latlon[:, 1])
        near_city = int(np.argmin(dall))
        far_pool = np.nonzero(dall >= 2000)[0]
        Vc, labels = [], []
        if has_city:
            Vc.append(sub.table[int(meta["city"])]); labels.append("self_row")
        Vc.append(sub.table[near_city]); labels.append("nearest_row")
        nr = np.median(np.linalg.norm(sub.table, axis=1))
        R8 = rng.standard_normal((8, sub.d)); R8 = R8 / np.linalg.norm(R8, axis=1, keepdims=True) * nr
        for k in range(8):
            Vc.append(R8[k]); labels.append("null_random")
        for k in rng.choice(far_pool, min(8, len(far_pool)), replace=False):
            Vc.append(sub.table[int(k)]); labels.append("null_far")
        Vc = torch.from_numpy(np.array(Vc, np.float32)).to(sub.device)
        sc = T.score(sub, held, Vc)
        for lab in ("self_row", "nearest_row", "null_random", "null_far"):
            sel = [i for i, l in enumerate(labels) if l == lab]
            if sel:
                ctrl[lab] = {"mse": float(sc["mse"][sel].mean()),
                             "mult_mean": float(sc["mult_mean"][sel].mean())}
        if fam.startswith("inv") or fam in ("grid", "traverse"):
            rt, rg = ratios(sub, held, Vc[[labels.index("nearest_row")]])
            ctrl["nearest_row_ratio_travel"] = rt
            ctrl["nearest_row_ratio_gc"] = rg

        for n_train in ns:
            train = make_wins(sub, d, pool[:n_train])
            if not train:
                continue
            for arm, kw in (("free", {}),
                            ("clip", {"norm_clip": guard.norm_hi}),
                            ("prox", {"norm_clip": guard.norm_hi,
                                      "prox": (guard.E, guard.nn_p99)})):
                key = (name, int(n_train), arm)
                if key in done or arm not in a.arms.split(","):
                    continue
                ts = time.time()
                V, info = T.invert(sub, train, n_restarts=a.restarts, steps=a.steps,
                                   lr=a.lr, seed=54 + fi, **kw)
                Vn = V.cpu().numpy().astype(float)
                s_in = T.score(sub, train, V)
                s_hd = T.score(sub, held, V)
                ch = guard.check(Vn)
                rec = {"schema": T.SCHEMA, "subject": a.subject, "target": name,
                       "family": fam, "lat": lat, "lon": lon,
                       "n_train": int(n_train), "n_held": len(held), "arm": arm,
                       "n_restarts": a.restarts, "steps": a.steps,
                       "in_sample": agg(s_in), "held_out": agg(s_hd),
                       "transfer_mse_ratio": float(s_hd["mse"].mean() / max(1e-12, s_in["mse"].mean())),
                       "controls": ctrl,
                       "ood": {"norm": ch["norm"].tolist(),
                               "nn_dist": ch["nn_dist"].tolist(),
                               "in_dist": ch["in_dist"].tolist(),
                               "in_dist_frac": float(ch["in_dist"].mean())},
                       "spread": T.spread(Vn),
                       "window_ids_train": [w.wid for w in train],
                       "window_ids_held": [w.wid for w in held],
                       "secs": round(time.time() - ts, 1)}
                if has_city:
                    tro = sub.table[int(meta["city"])]
                    rec["a1"] = {"cos_to_true_row": [T.cos(v, tro) for v in Vn],
                                 "l2_to_true_row": [float(np.linalg.norm(v - tro)) for v in Vn],
                                 "true_row_norm": float(np.linalg.norm(tro))}
                if fam.startswith("inv") or fam in ("grid", "traverse"):
                    rt, rg = ratios(sub, held, V)
                    rec["a4"] = {"ratio_travel": rt, "ratio_gc": rg,
                                 "median_detour": meta.get("median_detour")}
                C.jsonl(rows_path, rec)
                C.atomic_npz(outd / f"V_{name}_{n_train}_{arm}.npz", V=Vn,
                             lat=np.array([lat]), lon=np.array([lon]),
                             norm=ch["norm"], nn_dist=ch["nn_dist"],
                             in_dist=ch["in_dist"])
                print(f"[{fi+1}/{len(files)}] {name} n_train={n_train} {arm}: "
                      f"in {rec['in_sample']['mult_mean']:.4f} held "
                      f"{rec['held_out']['mult_mean']:.4f} ratio "
                      f"{rec['transfer_mse_ratio']:.2f} indist "
                      f"{rec['ood']['in_dist_frac']:.2f} {rec['secs']:.0f}s "
                      f"(tot {time.time()-t0:.0f}s)", flush=True)

        # a1b -- SELF-TARGET inversion, real targets only, cheapest useful setting
        if has_city and (name, -1, "selftarget") not in done:
            tro = torch.from_numpy(sub.table[int(meta["city"])].astype(np.float32)
                                   ).to(sub.device).unsqueeze(0)
            tw = make_wins(sub, d, pool[:min(3, len(pool))])
            with torch.no_grad():
                for w in tw:
                    src, pad, y, msk = w.tensors(sub.device)
                    E = T._assemble(w, tro, sub.device)
                    p = T.fwd(sub, E, src.unsqueeze(0), pad.unsqueeze(0))[0]
                    w.y = p.float().cpu().numpy().astype(float) * (w.mask if w.mode == "substitute" else 1.0)
                    w.y = p.float().cpu().numpy().astype(float)
            V2, _ = T.invert(sub, tw, n_restarts=a.restarts, steps=a.steps, lr=a.lr,
                             seed=1000 + fi)
            V2n = V2.cpu().numpy().astype(float)
            tr_np = sub.table[int(meta["city"])]
            s2 = T.score(sub, tw, V2)
            C.jsonl(rows_path, {"schema": T.SCHEMA, "subject": a.subject,
                                "target": name, "family": fam, "lat": lat, "lon": lon,
                                "n_train": -1, "arm": "selftarget",
                                "a1b": {"cos_to_true_row": [T.cos(v, tr_np) for v in V2n],
                                        "l2_to_true_row": [float(np.linalg.norm(v - tr_np)) for v in V2n],
                                        "norm": np.linalg.norm(V2n, axis=1).tolist(),
                                        "true_row_norm": float(np.linalg.norm(tr_np)),
                                        "residual_mse": float(s2["mse"].mean()),
                                        "spread": T.spread(V2n)}})
            print(f"    a1b {name}: cos_to_true "
                  f"{np.round([T.cos(v, tr_np) for v in V2n], 3).tolist()} "
                  f"resid {s2['mse'].mean():.2e}", flush=True)

    C.atomic_json(outd / "_done.json", {"schema": T.SCHEMA, "subject": a.subject,
                                        "n_targets": len(files),
                                        "secs": round(time.time() - t0, 1),
                                        "complete": True})
    print(f"BLOCK A DONE {a.subject} {len(files)} targets {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
