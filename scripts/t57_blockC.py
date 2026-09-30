#!/usr/bin/env python3
"""
Task 57 Block C -- RE-RUN THE CAUSAL TESTS ON NLPIN-b, THE CURVED-MANIFOLD CONTROL.

§49 d1 and d2 are validated for LINEAR-SUBSPACE encodings only. NLPIN-a kept a fixed 3-D
subspace BY CONSTRUCTION, so d1's gradient-fraction statistic -- which projects onto
exactly such a subspace -- was always going to fire there (0.868 against 0.0469 chance).
The curved-manifold case was never built. NLPIN-b is it.

  c1  §49 d1 gradient fraction, against the LOCAL TANGENT SPACE.
      If it FIRES on NLPIN-b, d1 handles curved encodings and the trained model's
      at-null reading (0.028-0.050, 0.6-1.1x chance) is INFORMATIVE.
      If it does NOT, d1 is a LINEAR-SUBSPACE INSTRUMENT ONLY, the model's reading says
      nothing about curved frames, and §13 and the abstract must be rescoped.

  c2  §49 d2 invented city, on the curved frame. Constructed from `t57_nlpinb.row_for`,
      which reproduces the real cities' P to max abs diff 0.0 -- so an invented row IS
      the frame's value at that location, not an extrapolation of a fit. The 61-direction
      complement control becomes a PER-ROW complement, because on a curved manifold there
      is no fixed complement.

  c3  §51 b2 bearing on NLPIN-b -- run by `t57_blockB.py --subjects nlpin_b_seed*`, with
      every reader that passed Block B's gates, under all three protocols.

  c4  Coherence sweep -- run by `t57_blockD.py --tables NLPINb_seed0`. Accuracy,
      registration and the §49 behavioural set come from the existing scorers.

THE NULL. NLPIN-b's frozen per-row subspace is 4-DIMENSIONAL, not 3: it is
orth([S_i, J_g(u_i)]), containing the position AND its tangent space. Tangent-only
pinning would leave the component of the position outside the tangent space unfrozen and
free for training to destroy, and the frame-intact assertion would then be checking
nothing. So c1's correct null is 4/64 = 0.0625. The tangent-only 3-D restriction is
reported alongside it, with null 3/64 = 0.0469, for direct comparability against
NLPIN-a's 0.868 and the linear pinned arm's 0.828.

    python3 scripts/t57_blockC.py c1 --subjects nlpin_b_seed0
    python3 scripts/t57_blockC.py c2 --n-windows 10
"""
from __future__ import annotations

import argparse, json, os, re, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.cities import CityIndex                                     # noqa: E402
from swm.locks import single_writer, write_json_guarded              # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
OUT = RUNS / "sep09" / "t57_blockC"
NLPINB = RUNS / "sep09" / "t57_nlpinb" / "nlpin_b_f0.90_s0.75_seed{}.npz"
GRADS = RUNS / "sep09" / "t57_blockB" / (os.environ.get("T57_GRAD_DIR") or "grads")
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
# §49 d1 / §52 f2 references, quoted not remembered.
REFERENCE = {"linear_pinned_grad_fraction": 0.828, "linear_pinned_ratio": 17.7,
             "nlpin_a_grad_fraction": 0.868, "null_3_of_64": 3 / 64,
             "model_grad_fraction_range": [0.028, 0.050],
             "model_ratio_range": [0.6, 1.1]}


# --------------------------------------------------------------------------------- c1
def cmd_c1(a) -> int:
    """Gradient fraction inside each SOURCE CITY'S OWN local frame.

    The gradient is taken w.r.t. the source slot's 64-d embedding, so the subspace it
    must be compared against is the local frame AT THAT CITY -- not a global basis, which
    does not exist here. Block B's gradient cache stores the source id of every row, which
    is what makes this a lookup rather than a re-collection.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.subjects:
        gz, gj = GRADS / f"{name}.npz", GRADS / f"{name}.json"
        if not gj.exists():
            print(f"  SKIP {name}: no gradient cache "
                  f"(run t57_blockB.py --subjects {name} --stage grads)", flush=True)
            continue
        man = json.loads(gj.read_text())
        z = np.load(gz)
        # A subject name may carry no seed at all ("untrained"); taking name[-1] gave the
        # letter 'd' and looked for a pin file named ...seedd.npz. Negative controls are
        # scored against seed 0's frames, which is the only sensible choice: they never
        # saw ANY of them.
        m_ = re.search(r"(\d+)$", name)
        seed = m_.group(1) if m_ else "0"
        pin = Path(str(NLPINB).format(seed))
        if not pin.exists():
            print(f"  SKIP {name}: {pin} absent", flush=True)
            continue
        d = np.load(pin)
        U = np.asarray(d["R"], float)              # (V,64,4) frozen per-row frame
        T = np.asarray(d["T_tangent"], float)      # (V,64,3) tangent only
        Rlin = F.random_R(64, 3, 12345)            # NLPIN-a's fixed subspace, for contrast
        for site in [k[:-3] for k in z.files if k.endswith("__G")]:
            gm = man["sites"][site]["grad_norm_mean"]
            if gm == 0.0:                          # the project-wide assertion
                print(f"  {name} {site}: structurally zero, no null reported", flush=True)
                continue
            G = z[f"{site}__G"].astype(np.float64)
            if G.shape[1] != 64:
                continue                            # only meaningful in embedding space
            src = z[f"{site}__src"]
            den = np.maximum((G ** 2).sum(1), 1e-30)
            fr_U = float(np.mean((np.einsum('nd,ndk->nk', G, U[src]) ** 2).sum(1) / den))
            fr_T = float(np.mean((np.einsum('nd,ndk->nk', G, T[src]) ** 2).sum(1) / den))
            fr_R = float(np.mean(((G @ Rlin) ** 2).sum(1) / den))
            rows.append({
                "task": 57, "block": "C", "unit": "c1", "schema": "t57.c.c1.v1",
                "subject": name, "site": site, "d": int(G.shape[1]),
                # A subject that is not an NLPIN-b arm is a NEGATIVE CONTROL: its
                # gradients are projected onto frames it has never seen, so it must read
                # at chance. If it does not, the statistic is picking up something other
                # than use of the frame.
                "role": ("subject" if name.startswith("nlpin_b")
                         else "negative control (never saw this frame)"),
                "n_grads": int(G.shape[0]), "grad_norm_mean": gm,
                "structurally_zero": False,
                "grad_fraction_local_U4": fr_U, "null_U4": 4 / 64,
                "ratio_U4": fr_U / (4 / 64),
                "grad_fraction_local_tangent3": fr_T, "null_tangent3": 3 / 64,
                "ratio_tangent3": fr_T / (3 / 64),
                "grad_fraction_in_span_R_linear_ref": fr_R,
                "pin_file": f"{pin.name}#sha256={F.sha256_file(pin)[:16]}",
                "prov": man["prov"],
                "provenance": {"subject": name, "site": site, "seed": seed,
                               "reader": "none(projection statistic)",
                               "protocol": "n/a", "encoding_variant": "NLPIN-b",
                               "instrument": "t57_blockC/c1_grad_fraction_local"},
                "written": time.strftime("%F %T")})
            print(f"  {name:16s} {site:6s} U4 {fr_U:.4f} ({fr_U/(4/64):5.1f}x)  "
                  f"T3 {fr_T:.4f} ({fr_T/(3/64):5.1f}x)  spanR {fr_R:.4f}", flush=True)
    # A manifest with no rows is NOT complete. The first draft wrote `complete: True`
    # unconditionally and stage_check.py read the empty artifact as OK -- §45b's exact
    # failure, reintroduced by the unit that is supposed to be guarded against it.
    want = {f"{s_}" for s_ in a.subjects}
    got = {r["subject"] for r in rows}
    man = {"task": 57, "block": "C", "unit": "c1", "schema": "t57.c.c1.v1",
           "reference": REFERENCE, "rows": rows, "host": os.uname().nodename,
           "subjects_requested": sorted(want), "subjects_scored": sorted(got),
           "subjects_missing": sorted(want - got),
           "written": time.strftime("%F %T"),
           "complete": bool(rows) and not (want - got)}
    if not man["complete"]:
        print(f"  INCOMPLETE: {sorted(want - got) or 'no rows'} -- writing anyway, "
              f"flagged complete=false", flush=True)
    dest = OUT / "t57_c1_grad_fraction.json"
    with single_writer(dest):
        write_json_guarded(dest, man)
    print(f"wrote {dest}")
    return 0


# --------------------------------------------------------------------------------- c2
def cmd_c2(a) -> int:
    """§49 d2 invented city on the curved frame.

    The §53 machinery is imported, not re-specified: `pick_invented` (graph-accepted
    locations, land and water_crossed), `true_dist_to_invented` (one Dijkstra over
    window + invented point) and `predict_with_extra` (append a 251st token). The ONE
    change is how the invented row is built: `t57_nlpinb.row_for` instead of the linear
    `invent_vec`, and a PER-ROW complement instead of a fixed 61-dim basis.
    """
    import torch                                                       # noqa: F401
    import t53_common as C
    from t53_blockD import (pick_invented, true_dist_to_invented,      # noqa: E402
                            predict_with_extra)
    from t57_nlpinb import build, row_for
    from swm.cities import EARTH_R_KM, lonlat_to_xyz
    from swm.geo import WaterMask, haversine_km
    from swm.graph import EdgeRules

    seed = a.seed
    pin = Path(str(NLPINB).format(seed))
    if not pin.exists():
        raise SystemExit(f"{pin} absent")
    _, P_tab, U_tab, _, _, gmap = build(0.9, seed, 0.75)
    d = np.load(pin)
    assert np.abs(P_tab.astype(np.float32) - d["P"]).max() == 0.0, \
        "rebuilt P differs from the table the arm was trained on"

    world = C.world()
    R_lin = F.random_R(64, 3, 12345)          # §42/§49's pinned basis
    X, kpu = F.unit_rms(world["xyz"])
    Xmean, Xscale = world["xyz"].mean(0), kpu / EARTH_R_KM
    rules = EdgeRules.from_meta(json.loads(
        (C.SHARED / "eval_seenwin.meta.json").read_text())["edge_rules"])
    water = WaterMask.load_or_build(ROOT / "data" / "raw", C.CACHE, "50m")
    WIN = C.OUT / "t53_windows"
    wins = [(int(p.stem.split("_")[1]), np.load(p))
            for p in sorted(WIN.glob("win_*.npz"))][:a.n_windows]
    subs = {n: C.Subject(n, device=a.device) for n in a.subjects}
    OUT.mkdir(parents=True, exist_ok=True)
    dest = Path(a.out) if getattr(a, "out", None) else OUT / f"t57_c2_invented_seed{seed}.jsonl"
    rng = np.random.default_rng(57)
    t0 = time.time()

    for e, w in wins:
        ids = w["ids"].astype(np.int64); sp = int(w["source_pos"][0])
        for kind in ("land", "water_crossed"):
            loc, wetkm, Dtrue, det0 = pick_invented(world, water, rules, ids, sp, rng,
                                                    kind)
            if loc is None:
                print(f"  c2 win {e} {kind}: SKIPPED (no admissible location)", flush=True)
                continue
            true_to_new = Dtrue[1][:len(ids)]
            gc_to_new = haversine_km(loc[0], loc[1], world["latlon"][ids, 0],
                                     world["latlon"][ids, 1])
            xyz_new = lonlat_to_xyz(np.array([loc[1]]), np.array([loc[0]]))
            Xn = (xyz_new - Xmean) / Xscale
            # THE ROW MUST BE BUILT FROM EACH SUBJECT'S OWN FRAME. The first draft built
            # it ONCE from NLPIN-b's curved frame and handed the same row to every
            # subject, which made the LINEAR PINNED ARM a second negative control rather
            # than the positive calibration it was added to be -- it read x3.50 on land
            # against §49's x1.11, indistinguishable from its own all-zero-row control.
            # That is exactly the failure this task exists to catch: an instrument that
            # fails on a known positive is measuring itself.
            near_i = int(ids[np.argmin(gc_to_new)])
            rand_i = int(rng.integers(0, world["idx"].n))
            rows = {}
            for name, sub in subs.items():
                if name.startswith("nlpin_b"):
                    Pn, Un, _T = row_for(Xn, gmap)
                    frame_kind = "NLPIN-b curved manifold (subject's own frame)"
                elif name.startswith("pinned"):
                    # §49 d2's construction verbatim: span(R) part exact, R orthonormal,
                    # P = sqrt(f) a (X R^T) to 1.8e-06 over all 9,521 real rows.
                    Pn = (np.sqrt(0.9) * 0.15986 * (Xn @ R_lin.T))
                    Un = np.repeat(R_lin[None], 1, axis=0)
                    frame_kind = "§42 linear pinned span(R) (subject's own frame)"
                else:
                    Pn, Un, _T = row_for(Xn, gmap)
                    frame_kind = ("NEGATIVE CONTROL -- built from NLPIN-b's frame, which "
                                  "this subject has never seen")
                # PER-ROW complement: the donor's own row with ITS local frame projected
                # out, then re-expressed against the invented point's frame. On a curved
                # manifold there is no fixed complement to reuse.
                Ub = (np.repeat(R_lin[None], len(sub.table), axis=0)
                      if name.startswith("pinned") else U_tab)

                def comp(i, Ub=Ub):
                    v = sub.table[i]
                    return v - np.einsum('k,dk->d', np.einsum('d,dk->k', v, Ub[i]), Ub[i])
                donors = {"nearest": comp(near_i), "random": comp(rand_i),
                          "zero": np.zeros(64)}
                V = np.stack([Pn[0] + dv for dv in donors.values()])
                # §49 d2's SECOND negative control, verbatim: an all-zero row rather than
                # a constructed one. `zero` above means zero COMPLEMENT (the frame row on
                # its own, which is the positive construction); this is the whole row
                # zeroed, which is the control. They are different objects and the first
                # draft had only the former.
                V = np.vstack([V, np.zeros((1, 64))])
                donor_names = list(donors) + ["null_row"]
                pred_new = np.exp(predict_with_extra(sub, ids, sp, V)[:, -1])
                # the complement control: move along directions ORTHOGONAL to the
                # invented point's own frame and confirm the prediction barely moves,
                # then along the frame itself and confirm it does.
                Qn = Un[0]                                    # (64,4)
                comp_basis = np.linalg.svd(np.eye(64) - Qn @ Qn.T)[0][:, :60]
                ts = np.array([-3.0, -1.0, -0.5, 0.5, 1.0, 3.0]) * sub.rownorm_rms
                base = V[0]
                oc = np.exp(predict_with_extra(
                    sub, ids, sp, np.concatenate([base[None] + t * comp_basis.T
                                                  for t in ts], 0))[:, -1])
                of = np.exp(predict_with_extra(
                    sub, ids, sp, np.concatenate([base[None] + t * Qn.T
                                                  for t in ts], 0))[:, -1])
                tt, gg = float(true_to_new[sp]), float(gc_to_new[sp])
                rows[name] = {
                    "pred_km_by_donor": {k: float(v) for k, v
                                         in zip(donor_names, pred_new)},
                    "true_travel_km": tt, "gc_km": gg,
                    "detour_ratio": tt / max(gg, 1.0),
                    "mult_err_travel": float(pred_new[0] / max(tt, 1.0)),
                    "mult_err_gc": float(pred_new[0] / max(gg, 1.0)),
                    "mult_err_travel_null_row": float(pred_new[-1] / max(tt, 1.0)),
                    "mult_err_travel_zero_complement": float(pred_new[2] / max(tt, 1.0)),
                    "frame_kind": frame_kind,
                    "complement_sweep_log_sd": float(np.std(np.log(oc))),
                    "frame_sweep_log_sd": float(np.std(np.log(of))),
                    "complement_sweep_range_log": float(np.log(oc.max()/oc.min())),
                    "frame_sweep_range_log": float(np.log(of.max()/of.min()))}
            rec = {"task": 57, "block": "C", "unit": "c2", "schema": "t57.c.c2.v1",
                   "window": int(e), "kind": kind, "loc": loc.tolist(),
                   "wet_km": wetkm, "nearest_real_km": float(gc_to_new.min()),
                   "encoding_variant": "NLPIN-b", "seed": seed,
                   "pin_file": f"{pin.name}#sha256={F.sha256_file(pin)[:16]}",
                   "subjects": rows, "host": os.uname().nodename,
                   "written": time.strftime("%F %T"), "t": round(time.time() - t0, 1)}
            with single_writer(dest):
                with dest.open("a") as fh:
                    fh.write(json.dumps(rec, default=float) + "\n")
                    fh.flush(); os.fsync(fh.fileno())
            pr = rows[a.subjects[0]]
            print(f"  c2 win {e} {kind}: true {pr['true_travel_km']:7.0f}  gc "
                  f"{pr['gc_km']:7.0f}  detour {pr['detour_ratio']:.2f}  pred "
                  f"{pr['pred_km_by_donor']['nearest']:7.0f}  x{pr['mult_err_travel']:.2f} "
                  f"| null_row x{pr['mult_err_travel_null_row']:.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    print(f"c2 done in {time.time()-t0:.0f}s -> {dest}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("c1"); a1.set_defaults(fn=cmd_c1)
    a1.add_argument("--subjects", nargs="+",
                    default=["nlpin_b_seed0", "nlpin_b_seed1", "nlpin_b_seed2",
                             "transformer_seed0", "untrained", "pinned_seed0"])
    a2 = sub.add_parser("c2"); a2.set_defaults(fn=cmd_c2)
    a2.add_argument("--n-windows", type=int, default=10)
    a2.add_argument("--seed", type=int, default=0)
    a2.add_argument("--device", default="cpu")
    a2.add_argument("--out", default=None)
    a2.add_argument("--subjects", nargs="+",
                    default=["nlpin_b_seed0", "transformer_seed0"])
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
