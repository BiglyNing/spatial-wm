#!/usr/bin/env python3
"""
Task 53, Block B -- SENSITIVITY MAP. The core.

Replace ONE non-source token's embedding with a constructed vector v and read the number
the model emits. The model has no way to know that city does not exist; it is 64 numbers
like any other row. Nothing is assumed about which directions matter -- the directions are
swept and ranked, and the answer is whatever it is.

  b1  directional sensitivity, ranked, over PCA 1-20 / 200 random / 100 real-difference
      directions (+ the 3 pinned directions on the pinned model only)
  b2  consistency of the sensitivity profile across cities, by geographic separation
  b3  coherence of displacement -- displace the SOURCE and ask whether MANY predicted
      distances move together as one relocation, or one number moves alone
  b4  level sets on a 2-D slice of the top-sensitivity subspace, 8 sources
  b5  OOD guard on every v (§8C): norm and nearest-real-row distance, and every result
      reported twice, unfiltered and restricted to in-distribution v

SWEEP RANGE. The brief cites a baseline row-norm RMS of 0.15986. That figure is the
random INIT's (§42: `a = 0.15986`, and §42a records the mean row norm growing 0.177 ->
0.399 by step 60,000). The TRAINED t39_d64 table measures 0.40628, so ±3 RMS is ±1.219,
not ±0.480. Each subject is swept over ±3 of ITS OWN table's RMS, and the figure is
recorded per subject; sweeping the trained model over the init's scale would be a ±1.2 RMS
sweep mislabelled as ±3.

  gpurun python scripts/t53_blockB.py --unit b1 --subject transformer_seed0
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch                                                            # noqa: E402
import t53_common as C                                                  # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

OUTD = C.OUT / "t53_b"
WIN = C.OUT / "t53_windows"
# The nearest OTHER real row sits 0.187 away in the trained table -- 0.46 RMS (p99 0.79
# RMS). So |frac| <~ 0.4 is inside the neighbourhood real rows occupy and |frac| = 3 is
# far outside anything the model has seen. The grid is dense where the measurement is
# interpretable and still reaches +-3 RMS because the brief asks for that span; b5 marks
# which is which rather than the range being quietly truncated.
FRACS = np.array([-3.0, -2.0, -1.5, -1.0, -0.75, -0.5, -0.375, -0.25, -0.125, -0.0625,
                  0.0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
ZERO = 10
H_IDX = (8, 12)         # +-0.125 RMS: the primary central-difference pair, well inside
                        # the nearest-real-row ball
INDIST_MAX_FRAC = 0.375 # the sub-range the in-distribution linear slope is fit over


def load_windows(n=None):
    ws = sorted(WIN.glob("win_*.npz"))
    if n:
        ws = ws[:n]
    return [(int(p.stem.split("_")[1]), np.load(p)) for p in ws]


# --------------------------------------------------------------------------
@torch.no_grad()
def sweep_at(sub: C.Subject, ids, sp: int, pos: int, base: np.ndarray,
             U: np.ndarray, ts: np.ndarray, chunk: int = 192,
             full_profile: bool = False):
    """v = base + t*u at token `pos`; returns predicted log-km at `pos`, [K, T].
    With `full_profile`, also [K, T, N] over every position -- what b3 needs."""
    K, T, N = len(U), len(ts), len(ids)
    E1 = sub.tok(ids)                                     # [N, d]
    dev = sub.device
    Ub = torch.from_numpy(U.astype(np.float32)).to(dev)
    tb = torch.from_numpy(ts.astype(np.float32)).to(dev)
    bb = torch.from_numpy(base.astype(np.float32)).to(dev)
    V = bb.unsqueeze(0).unsqueeze(0) + tb.view(1, T, 1) * Ub.unsqueeze(1)   # [K,T,d]
    V = V.reshape(K * T, -1)
    out = np.empty((K * T, N) if full_profile else (K * T,), dtype=np.float64)
    for s in range(0, K * T, chunk):
        b = V[s:s + chunk]
        B = b.shape[0]
        E = E1.unsqueeze(0).repeat(B, 1, 1)
        E[:, pos, :] = b
        src = torch.zeros((B, N), dtype=torch.bool, device=dev); src[:, sp] = True
        pad = torch.ones((B, N), dtype=torch.bool, device=dev)
        o = sub.predict(E, src, pad).float().cpu().numpy() * C.Y_STD + C.Y_MEAN
        out[s:s + B] = o if full_profile else o[:, pos]
    return (out.reshape(K, T, N) if full_profile else out.reshape(K, T)), \
        V.cpu().numpy().astype(np.float64)


def _ols(y, ts):
    tc = ts - ts.mean()
    b = (y - y.mean(1, keepdims=True)) @ tc / (tc @ tc)
    yhat = y.mean(1, keepdims=True) + np.outer(b, tc)
    ss = ((y - y.mean(1, keepdims=True)) ** 2).sum(1)
    r2 = np.where(ss > 0, 1 - ((y - yhat) ** 2).sum(1) / np.maximum(ss, 1e-30), np.nan)
    return b, r2


def slopes(y: np.ndarray, ts: np.ndarray) -> dict:
    """y [K, T] predicted LOG km. Sensitivity is d(log km)/dt: a scale-free response, so
    a direction that doubles a 100 km prediction ranks with one that doubles 5,000 km.

    Three scales are recorded, not one. A slope read at +-3 RMS is a reading of the
    saturation plateau the model shows off distribution; a slope read at +-0.125 RMS is
    the local derivative of the distance function. `central` is the latter and is what the
    ranking uses."""
    out = {}
    for nm, (lo, hi) in {"central": H_IDX, "central_fine": (9, 11),
                         "central_wide": (7, 13)}.items():
        out[nm] = (y[:, hi] - y[:, lo]) / (ts[hi] - ts[lo])
    m = np.abs(ts) <= INDIST_MAX_FRAC * (ts[-1] / 3.0) + 1e-12
    b_in, r2_in = _ols(y[:, m], ts[m])
    b_all, r2_all = _ols(y, ts)
    out.update({"lin_indist": b_in, "r2_indist": r2_in, "lin": b_all, "r2_lin": r2_all,
                "range": y.max(1) - y.min(1),
                "range_indist": y[:, m].max(1) - y[:, m].min(1),
                "y0": y[:, ZERO]})
    return out


# --------------------------------------------------------------------------
def contexts(wins, world, n_ctx: int, seed: int = 53):
    """(window, source, probed token) triples, stratified over the §47 distance bands so
    no band's sensitivity is read off a single geometry."""
    rng = np.random.default_rng(seed)
    out = []
    per_band = max(1, n_ctx // len(C.BANDS))
    counts = {b: 0 for b in range(len(C.BANDS))}
    order = rng.permutation(len(wins))
    for wi in order:
        e, d = wins[wi]
        ids, sp = d["ids"], int(d["source_pos"][0])
        T = d["T"][sp]
        for b in range(len(C.BANDS)):
            if counts[b] >= per_band:
                continue
            lo, hi = C.BANDS[b]
            cand = np.nonzero(np.isfinite(T) & (T >= lo) & (T < hi))[0]
            cand = cand[cand != sp]
            if len(cand) == 0:
                continue
            p = int(rng.choice(cand))
            out.append({"window": e, "source_pos": sp, "pos": p,
                        "source_city": int(ids[sp]), "probe_city": int(ids[p]),
                        "true_km": float(T[p]), "band": b, "band_name": C.BAND_NAMES[b]})
            counts[b] += 1
        if len(out) >= n_ctx:
            break
    return out[:n_ctx]


def run_b1(sub, wins, world, guard, args):
    U, lab, bmeta = C.build_bases(sub, world["xyz"], args.n_rand, args.n_diff,
                                  include_pinned=(sub.name.startswith("pinned")))
    ts = FRACS * sub.rownorm_rms
    ctxs = contexts(wins, world, args.n_ctx)
    od = OUTD / "b1" / sub.name
    od.mkdir(parents=True, exist_ok=True)
    C.atomic_json(od / "_meta.json",
                  {"schema": "t53.b1.v1", "labels": lab.tolist(), "fracs": FRACS.tolist(),
                   "ts": ts.tolist(), "rownorm_rms": sub.rownorm_rms,
                   "sweep_range": [float(ts[0]), float(ts[-1])],
                   "basis": bmeta, "contexts": ctxs, "prov": sub.prov,
                   "ood_reference": guard.summary(), "host": C.host_stall(),
                   "n_windows": len(set(c["window"] for c in ctxs))})
    t0 = time.time()
    for i, cx in enumerate(ctxs):
        f = od / f"ctx{i:03d}.npz"
        if f.exists():
            continue
        d = dict(wins)[cx["window"]]
        ids = d["ids"]
        base = sub.table[int(ids[cx["pos"]])]
        y, V = sweep_at(sub, ids, cx["source_pos"], cx["pos"], base, U, ts,
                        chunk=args.chunk)
        g = guard.check(V)
        s = slopes(y, ts)
        C.atomic_npz(f, y=y, central=s["central"], central_fine=s["central_fine"],
                     central_wide=s["central_wide"], lin=s["lin"], r2=s["r2_lin"],
                     lin_indist=s["lin_indist"], r2_indist=s["r2_indist"],
                     rng_=s["range"], rng_indist=s["range_indist"], y0=s["y0"],
                     ood_nn=g["nn_dist"].reshape(len(U), len(ts)),
                     ood_norm=g["norm"].reshape(len(U), len(ts)),
                     in_dist=g["in_dist"].reshape(len(U), len(ts)))
        C.jsonl(od / "_progress.jsonl",
                {"i": i, "ctx": cx, "t": time.time() - t0,
                 "top": lab[np.argsort(-np.abs(s["central"]))[:5]].tolist(),
                 "pc1_rank": int(np.argsort(-np.abs(s["central"])).tolist().index(0))})
        print(f"  b1 [{i+1}/{len(ctxs)}] win {cx['window']} band {cx['band_name']} "
              f"top={lab[np.argmax(np.abs(s['central']))]} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"b1 done {sub.name} in {time.time()-t0:.0f}s", flush=True)


def run_b2(sub, wins, world, guard, args):
    """One profile per PROBED CITY over a basis shared across cities (PCA + random; the
    difference directions are excluded because they are not city-specific in meaning).
    Then profile-vs-profile similarity against geographic separation. If profiles agree
    between a European and an Asian city, there is a SHARED RESPONSE BASIS that no probe
    can read out -- §5's first contradiction, and it gets reported loudly."""
    P, var = C.pca_dirs(sub.table, 20)
    R = C.random_dirs(64, args.n_rand)
    U = np.concatenate([P, R], 0)
    lab = np.array([f"pca{i+1}" for i in range(20)] + [f"rand{i}" for i in range(len(R))])
    ts = FRACS * sub.rownorm_rms
    rng = np.random.default_rng(53)
    picks = []
    for e, d in wins:
        ids, sp = d["ids"], int(d["source_pos"][0])
        T = d["T"][sp]
        cand = np.nonzero(np.isfinite(T) & (T > 100))[0]
        cand = cand[cand != sp]
        if len(cand) == 0:
            continue
        for p in rng.choice(cand, size=min(args.per_window, len(cand)), replace=False):
            picks.append((e, sp, int(p)))
        if len(picks) >= args.n_cities:
            break
    picks = picks[:args.n_cities]
    od = OUTD / "b2" / sub.name
    od.mkdir(parents=True, exist_ok=True)
    W = dict(wins)
    meta = {"schema": "t53.b2.v1", "labels": lab.tolist(), "ts": ts.tolist(),
            "picks": [[int(a), int(b), int(c)] for a, b, c in picks],
            "cities": [int(W[e]["ids"][p]) for e, s, p in picks],
            "sources": [int(W[e]["ids"][s]) for e, s, p in picks],
            "prov": sub.prov, "pca_var_frac": var.tolist(),
            "rownorm_rms": sub.rownorm_rms, "host": C.host_stall(),
            "n_windows": len(set(e for e, _, _ in picks))}
    C.atomic_json(od / "_meta.json", meta)
    t0 = time.time()
    for i, (e, sp, p) in enumerate(picks):
        f = od / f"city{i:03d}.npz"
        if f.exists():
            continue
        d = W[e]; ids = d["ids"]
        base = sub.table[int(ids[p])]
        y, V = sweep_at(sub, ids, sp, p, base, U, ts, chunk=args.chunk)
        s = slopes(y, ts)
        g = guard.check(V)
        C.atomic_npz(f, y=y, central=s["central"], lin=s["lin"],
                     lin_indist=s["lin_indist"], y0=s["y0"],
                     in_dist=g["in_dist"].reshape(len(U), len(ts)))
        if (i + 1) % 10 == 0:
            print(f"  b2 [{i+1}/{len(picks)}] {time.time()-t0:.0f}s", flush=True)
    print(f"b2 done {sub.name} in {time.time()-t0:.0f}s", flush=True)


def run_b3(sub, wins, world, guard, args):
    """§8B's actual test. Displace the SOURCE token -- that makes every one of the 249
    destination predictions a reading of the displaced object at once, so 'do many
    distances move together' is answerable from a single forward pass.

    A displacement is COHERENT if one relocation explains all 249 changes. The test:
    find the real city w whose true travel profile over this window best explains the
    predicted profile after displacement, and record how well. One number matching is
    chance; 249 moving together as one relocation is not."""
    P, _ = C.pca_dirs(sub.table, 20)
    ts = FRACS * sub.rownorm_rms
    od = OUTD / "b3" / sub.name
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sel = wins[:args.n_b3]
    C.atomic_json(od / "_meta.json",
                  {"schema": "t53.b3.v1", "ts": ts.tolist(), "prov": sub.prov,
                   "windows": [int(e) for e, _ in sel], "host": C.host_stall(),
                   "n_windows": len(sel),
                   "note": "directions: top-|central| from b1 if present, else PC1..PC5"})
    # the directions b1 ranked highest for this subject, if b1 has already run
    top = top_dirs_from_b1(sub, P)
    for e, d in sel:
        f = od / f"win{int(e):05d}.npz"
        if f.exists():
            continue
        ids, sp = d["ids"], int(d["source_pos"][0])
        T = d["T"]
        base = sub.table[int(ids[sp])]
        y, V = sweep_at(sub, ids, sp, sp, base, top["U"], ts, chunk=args.chunk,
                        full_profile=True)             # [K, T, N]
        g = guard.check(V)
        C.atomic_npz(f, y=y, ids=ids, source_pos=np.array([sp]), T=T.astype(np.float32),
                     dir_labels=np.array(top["labels"]),
                     in_dist=g["in_dist"].reshape(len(top["U"]), len(ts)),
                     ood_nn=g["nn_dist"].reshape(len(top["U"]), len(ts)))
        print(f"  b3 win {e} ({time.time()-t0:.0f}s)", flush=True)
    print(f"b3 done {sub.name} in {time.time()-t0:.0f}s", flush=True)


def top_dirs_from_b1(sub, P, k: int = 4):
    """Top-k directions by |central slope| pooled over b1's contexts, plus PC1 always
    (its rank is the recorded prediction) and 2 random directions as an in-figure floor."""
    od = OUTD / "b1" / sub.name
    labs, U = None, None
    mp = od / "_meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text())
        fs = sorted(od.glob("ctx*.npz"))
        if fs:
            cs = np.abs(np.stack([np.load(f)["central"] for f in fs]))
            m = np.nanmean(cs, 0)
            lab = np.array(meta["labels"])
            U_all, _, _ = C.build_bases(sub, C.world()["xyz"],
                                        meta["basis"]["n_rand"],
                                        len(meta["basis"]["diff_sep_km"]),
                                        include_pinned=("pin1" in lab.tolist()))
            o = np.argsort(-m)[:k]
            labs = lab[o].tolist(); U = U_all[o]
    if U is None:
        labs = [f"pca{i+1}" for i in range(k)]; U = P[:k]
    R = C.random_dirs(64, 2, seed=99)
    return {"U": np.concatenate([U, P[:1], R], 0),
            "labels": labs + ["pca1", "randA", "randB"]}


def run_b4(sub, wins, world, guard, args):
    """Level sets on a 2-D slice of the top-sensitivity subspace. Nested shells = the
    computation is metric-like around that source; degenerate or non-nested contours =
    it is computing something else. 8 sources, dense/sparse and coastal/interior."""
    P, _ = C.pca_dirs(sub.table, 20)
    top = top_dirs_from_b1(sub, P, k=2)
    u1, u2 = top["U"][0], top["U"][1]
    u2 = u2 - (u2 @ u1) * u1
    u2 = u2 / np.linalg.norm(u2)
    U2 = np.stack([u1, u2])
    lim = args.b4_lim * sub.rownorm_rms
    ax = np.linspace(-lim, lim, args.grid)
    A, B = np.meshgrid(ax, ax, indexing="ij")
    Vgrid = A.reshape(-1, 1) * u1 + B.reshape(-1, 1) * u2       # [G^2, d]
    od = OUTD / (f"b4s" if args.b4_lim < 2 else "b4") / sub.name
    od.mkdir(parents=True, exist_ok=True)
    sel = wins[:args.n_b4]
    C.atomic_json(od / "_meta.json",
                  {"schema": "t53.b4.v1", "axis": ax.tolist(), "grid": args.grid,
                   "dir_labels": top["labels"][:2], "prov": sub.prov,
                   "windows": [int(e) for e, _ in sel], "host": C.host_stall(),
                   "n_windows": len(sel), "lim_rms": args.b4_lim,
                   "rownorm_rms": sub.rownorm_rms})
    np.save(od / "_slice_dirs.npy", U2)
    t0 = time.time()
    for e, d in sel:
        f = od / f"win{int(e):05d}.npz"
        if f.exists():
            continue
        ids, sp = d["ids"], int(d["source_pos"][0])
        T = d["T"][sp]
        # the probed token: a real mid-range destination, its own row the slice centre
        cand = np.nonzero(np.isfinite(T) & (T > 200) & (T < 1500))[0]
        cand = cand[cand != sp]
        if len(cand) == 0:
            cand = np.array([(sp + 1) % len(ids)])
        pos = int(cand[len(cand) // 2])
        base = sub.table[int(ids[pos])]
        Vs = base[None, :] + Vgrid
        y = np.empty(len(Vs))
        E1 = sub.tok(ids); N = len(ids); dev = sub.device
        Vt = torch.from_numpy(Vs.astype(np.float32)).to(dev)
        for s in range(0, len(Vs), args.chunk):
            b = Vt[s:s + args.chunk]; Bn = b.shape[0]
            E = E1.unsqueeze(0).repeat(Bn, 1, 1); E[:, pos, :] = b
            src = torch.zeros((Bn, N), dtype=torch.bool, device=dev); src[:, sp] = True
            pad = torch.ones((Bn, N), dtype=torch.bool, device=dev)
            y[s:s + Bn] = (sub.predict(E, src, pad).float().cpu().numpy()[:, pos]
                           * C.Y_STD + C.Y_MEAN)
        g = guard.check(Vs)
        C.atomic_npz(f, y=y.reshape(args.grid, args.grid), axis=ax,
                     in_dist=g["in_dist"].reshape(args.grid, args.grid),
                     ood_nn=g["nn_dist"].reshape(args.grid, args.grid),
                     pos=np.array([pos]), source_pos=np.array([sp]), ids=ids,
                     true_km=np.array([T[pos]]), latlon=d["latlon"],
                     density=d["density"], region=d["region"])
        print(f"  b4 win {e} ({time.time()-t0:.0f}s)", flush=True)
    print(f"b4 done {sub.name} in {time.time()-t0:.0f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", default="b1", choices=["b1", "b2", "b3", "b4", "all"])
    ap.add_argument("--subject", default="transformer_seed0")
    ap.add_argument("--n-ctx", type=int, default=48)
    ap.add_argument("--n-cities", type=int, default=120)
    ap.add_argument("--per-window", type=int, default=3)
    ap.add_argument("--n-rand", type=int, default=200)
    ap.add_argument("--n-diff", type=int, default=100)
    ap.add_argument("--n-b3", type=int, default=12)
    ap.add_argument("--n-b4", type=int, default=8)
    ap.add_argument("--grid", type=int, default=61)
    ap.add_argument("--b4-lim", type=float, default=3.0,
                    help="half-width of the b4 slice in units of the table's row-norm "
                         "RMS. 3.0 is the brief's span; 0.79 is the p99 nearest-real-row "
                         "distance, i.e. the largest slice that stays in distribution.")
    ap.add_argument("--chunk", type=int, default=192)
    ap.add_argument("--n-windows", type=int, default=None)
    a = ap.parse_args(argv)
    world = C.world()
    sub = C.Subject(a.subject)
    wins = load_windows(a.n_windows)
    if not wins:
        raise SystemExit(f"no prepped windows in {WIN} -- run t53_prep.py first")
    guard = C.OODGuard(sub.table, device=sub.device)
    print(f"{a.subject}: {sub.prov['checkpoint']}  rms {sub.rownorm_rms:.5f}  "
          f"{len(wins)} windows", flush=True)
    units = ["b1", "b2", "b3", "b4"] if a.unit == "all" else [a.unit]
    for u in units:
        {"b1": run_b1, "b2": run_b2, "b3": run_b3, "b4": run_b4}[u](
            sub, wins, world, guard, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
