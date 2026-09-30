#!/usr/bin/env python3
"""
Task 17 reporting -- within-pair label variance, the set-blind oracle, and the ceiling.

  python3 scripts/report_label_memorisation.py --tags t17_ref t17_n50_none ...

Definitions, kept apart deliberately because "oracle" already means two things in this
project (see §11's terminology note):

  within-pair log sd    sd of log travel distance for one (source, target) pair across
                        the subsets that label it. The quantity the anti-memorisation
                        argument in §3.2 depends on.

  label-stability       adversarial-triplet accuracy of a predictor that knows each
  ceiling               pair's mean log label exactly. Reported twice: in-sample, and
                        leave-one-out (the observation being predicted removed from its
                        own mean). LOO is the honest one; in-sample is what the phrase
                        "perfect predictor of the pair mean" literally denotes.

  set-blind oracle      the realisable version: pair means fitted on 80% of subsets,
                        scored on adversarial triples drawn from the held-out 20%.

  provable bound        majority ordering per *triple*, leave-one-out. This is the §5
                        44.6% number's construction. LOO because a triple seen twice has
                        an empirical majority that is right by construction, which would
                        reward arms with *fewer* repeats -- backwards for this question.

Everything is restricted to pairs observed in >= --min-obs subsets, which is also what
makes the arms comparable: it holds repeat count roughly fixed while n varies.

Block SD is computed by partitioning workers into 3 independent blocks and running the
identical pipeline within each. A block estimate is built from a third of the data, so
the spread across blocks *overstates* the full-sample uncertainty by roughly sqrt(3);
treat it as a conservative bar.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug21"
V = 2117          # set by --vocab; pair keys are lo*V+hi
VV = V * V
CITY = None       # set by --cities: (lat, lon, density) for the pair-population profile

# Every bound in this project must be quoted with the population it was computed on.
# §28 made this a rule after two unlabelled figures for the same arm appeared in one
# report. TRIPLE_POPULATION names the filter chain; the recurrence threshold T is the
# `min_obs` argument and is recorded alongside it in every result dict.
TRIPLE_POPULATION = ("adversarial triples whose two pairs are each observed in >= T "
                     "subsets, and which themselves occur in >= 2 subsets")


def load(tag, workers):
    ob_p, ob_l, ob_e, blk_o = [], [], [], []
    ts, tb, tc, tl, tm, te, ta, blk_t = [], [], [], [], [], [], [], []
    counts = np.zeros(5, np.int64); edges = np.zeros(3, np.int64)
    hp, hm = [], []
    for w in workers:
        f = OUT/"mem"/f"{tag}_w{w}.npz"
        d = np.load(f)
        e = d["obs_ex"].astype(np.int64) * 64 + w
        ob_p.append(d["obs_pair"].astype(np.int64)); ob_l.append(d["obs_log"])
        ob_e.append(e); blk_o.append(np.full(len(e), w % 3, np.int8))
        et = d["tri_ex"].astype(np.int64) * 64 + w
        ts.append(d["tri_src"].astype(np.int64)); tb.append(d["tri_b"].astype(np.int64))
        tc.append(d["tri_c"].astype(np.int64)); tl.append(d["tri_lab"])
        tm.append(d["tri_margin"]); te.append(et); ta.append(d["tri_adv"])
        blk_t.append(np.full(len(et), w % 3, np.int8))
        counts += d["counts"]; edges += d["edges"]
        hp.append(d["hop_p95"]); hm.append(d["hop_max"])
    cat = np.concatenate
    return dict(op=cat(ob_p), ol=cat(ob_l), oe=cat(ob_e), ob=cat(blk_o),
                ts=cat(ts), tb=cat(tb), tc=cat(tc), tl=cat(tl), tm=cat(tm),
                te=cat(te), ta=cat(ta), tblk=cat(blk_t),
                counts=counts, edges=edges, hp=cat(hp), hm=cat(hm))


def pairkey(a, b):
    return np.minimum(a, b) * V + np.maximum(a, b)



def bound_analysis(D, sel, up, starts, ends, op_s, oe_s, ol_s,
                   min_obs, n_query, seed):
    """
    The §5 construction of the provable set-blind bound, done properly.

    A triple's ordering must be tallied over **every** subset that contains it, not only
    the subsets where it came out adversarial: "adversarial" is defined against the
    straight-line ordering, which is fixed for the triple, so conditioning on it fixes
    the label and the tally becomes vacuous (it returns 1.000 for any corpus).

    Occurrences are reconstructed from the pair observations rather than stored: the
    ordering of (a; b, c) in subset e is the sign of log d(a,b) - log d(a,c), and both
    are already recorded keyed by (subset, pair).

    Returns the leave-one-out majority accuracy over adversarial occurrences -- the
    quantity that reads 44.6% on the current corpus -- plus the raw flip rate, which is
    the anti-memorisation claim stated without any classifier wrapped around it.
    """
    rng = np.random.default_rng(seed)
    src, b, c, lab = D["ts"][sel], D["tb"][sel], D["tc"][sel], D["tl"][sel]
    key = (src * V + np.minimum(b, c)) * V + np.maximum(b, c)
    uq, first = np.unique(key, return_index=True)
    if len(uq) > n_query:
        pick = rng.choice(len(uq), size=n_query, replace=False)
        first = first[pick]
    pb = pairkey(src[first], b[first]); pc = pairkey(src[first], c[first])
    gb_closer = lab[first] == 1          # adversarial => gc ordering is the flip
    ib = np.searchsorted(up, pb); ic = np.searchsorted(up, pc)

    tot_adv = 0.0; corr = 0.0; occ_tot = 0; flip_num = 0.0; flip_den = 0
    n_used = 0
    # Why the ordering can be stable while neither label is: within one subset the two
    # routes share stepping stones, so a change of draw moves both labels the same way
    # and cancels out of their difference. ss_b/ss_c are the two pairs' own scatter about
    # their means over the subsets they share; ss_d is the scatter of the *difference*,
    # which is what the ordering actually depends on. Independent labels give
    # ss_d = ss_b + ss_c and a ratio of 1; co-moving labels give a ratio below 1.
    ss_b = ss_c = ss_d = ss_x = 0.0; ss_df = 0
    for t in range(len(first)):
        s0, e0 = starts[ib[t]], ends[ib[t]]
        s1, e1 = starts[ic[t]], ends[ic[t]]
        ea, eb_ = oe_s[s0:e0], oe_s[s1:e1]
        com, ia, ic2 = np.intersect1d(ea, eb_, assume_unique=True,
                                      return_indices=True)
        if len(com) < 2:
            continue
        n_used += 1
        lb_ = ol_s[s0:e0][ia]; lc_ = ol_s[s1:e1][ic2]
        db = lb_ - lb_.mean(); dc = lc_ - lc_.mean()
        ss_b += float((db * db).sum()); ss_c += float((dc * dc).sum())
        ss_d += float(((db - dc) ** 2).sum()); ss_x += float((db * dc).sum())
        ss_df += len(com) - 1
        bcloser = lb_ < lc_
        n_b = int(bcloser.sum()); n_c = len(com) - n_b
        occ_tot += len(com)
        flip_num += len(com) - max(n_b, n_c); flip_den += len(com)
        advocc = bcloser != gb_closer[t]
        if not advocc.any():
            continue
        for is_b in (True, False):
            m_ = advocc & (bcloser == is_b)
            k = int(m_.sum())
            if not k:
                continue
            o_b = n_b - (1 if is_b else 0); o_c = n_c - (0 if is_b else 1)
            hit = 0.5 if o_b == o_c else float((o_b > o_c) == is_b)
            corr += hit * k; tot_adv += k
    den = ss_b + ss_c
    # The *conditional* within-pair sd: scatter of a pair's label across only the subsets
    # it shares with the other pair of its triple. §22a argued the marginal sd is
    # inflated by pooling over route conditions no single triple ever sees; this is the
    # same quantity computed with the window held fixed, and it is the one the ordering
    # actually depends on.
    return {"paired_sd_conditional": (den / (2 * ss_df)) ** 0.5 if ss_df else float("nan"),
            "paired_deviation_ratio": (ss_d / den) ** 0.5 if den > 0 else float("nan"),
            "paired_label_corr": (ss_x / (ss_b * ss_c) ** 0.5
                                  if ss_b > 0 and ss_c > 0 else float("nan")),
            "bound_majority_loo": corr / tot_adv if tot_adv else float("nan"),
            "bound_adv_occurrences": int(tot_adv),
            "bound_query_triples": int(n_used),
            "triple_occ_mean": occ_tot / max(n_used, 1),
            "ordering_flip_rate": flip_num / max(flip_den, 1)}


def analyse(D, min_obs, eval_mod=5, n_query=20000, seed=17):
    """All statistics for one (sub)sample. Returns a flat dict."""
    op, ol, oe = D["op"], D["ol"].astype(np.float64), D["oe"]
    R = {}

    # ---- pair groups over every observation
    up, inv = np.unique(op, return_inverse=True)
    cnt = np.bincount(inv)
    ssum = np.bincount(inv, weights=ol)
    ssq = np.bincount(inv, weights=ol * ol)
    mean = ssum / cnt
    with np.errstate(invalid="ignore"):
        var = np.maximum(ssq / cnt - mean ** 2, 0.0) * cnt / np.maximum(cnt - 1, 1)
    sd = np.sqrt(var)

    # ---- route identity, measured directly
    # If two subsets route a pair the same way, the travel label is not merely close,
    # it is *identical* to floating point. `label_repeat_rate` is, averaged over
    # recurring pairs, the share of a pair's observations carrying its single most
    # common label value -- i.e. the share of draws that reproduce the modal route.
    # This is the mechanism the flip rate detects, stated without any triple or
    # ordering in it, and it separates "the label is stable because the route is the
    # same" from "the label is stable because the geometry is similar".
    lq = np.round(ol, 5)
    ordr = np.lexsort((lq, op))
    p_s, l_s = op[ordr], lq[ordr]
    newgrp = np.r_[True, (p_s[1:] != p_s[:-1]) | (l_s[1:] != l_s[:-1])]
    gstart = np.nonzero(newgrp)[0]
    gcount = np.diff(np.r_[gstart, len(p_s)])
    gpair = p_s[gstart]
    pstart = np.nonzero(np.r_[True, gpair[1:] != gpair[:-1]])[0]
    modal = np.maximum.reduceat(gcount, pstart)          # per pair, in sorted order
    pair_of = gpair[pstart]
    tot = np.bincount(np.searchsorted(up, pair_of), weights=modal.astype(np.float64),
                      minlength=len(up))
    modal_frac = tot / cnt

    rec = cnt >= min_obs
    R["recurrence_threshold_T"] = int(min_obs)
    R["triple_population"] = TRIPLE_POPULATION
    R["frac_pairs_surviving_T"] = float(rec.mean())
    if CITY is not None:
        # Task 27: does raising T select a different *kind* of pair? Separation is the
        # great-circle distance between the pair's endpoints; density is the number of
        # vocabulary cities within 500 km, averaged over the two endpoints.
        lat_c, lon_c, dens_c = CITY
        ia = (up // V).astype(np.int64); ib = (up % V).astype(np.int64)
        la, lo_, lb, lob = (np.radians(lat_c[ia]), np.radians(lon_c[ia]),
                            np.radians(lat_c[ib]), np.radians(lon_c[ib]))
        h = (np.sin((lb - la) / 2) ** 2
             + np.cos(la) * np.cos(lb) * np.sin((lob - lo_) / 2) ** 2)
        sep = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        dns = 0.5 * (dens_c[ia] + dens_c[ib])
        R["pair_sep_med_all"] = float(np.median(sep))
        R["pair_dens_med_all"] = float(np.median(dns))
        if rec.any():
            R["pair_sep_med_recurring"] = float(np.median(sep[rec]))
            R["pair_dens_med_recurring"] = float(np.median(dns[rec]))
    R["label_repeat_rate"] = float(modal_frac[rec].mean()) if rec.any() else float("nan")
    R["label_all_identical_frac"] = (float((modal_frac[rec] > 0.999).mean())
                                     if rec.any() else float("nan"))
    R["n_obs"] = int(len(op)); R["n_pairs"] = int(len(up))
    R["n_pairs_recurring"] = int(rec.sum())
    R["obs_per_pair_mean"] = float(cnt.mean())
    R["obs_per_pair_recurring"] = float(cnt[rec].mean()) if rec.any() else float("nan")
    R["sd_within_recurring"] = float(sd[rec].mean()) if rec.any() else float("nan")
    R["sd_within_recurring_med"] = float(np.median(sd[rec])) if rec.any() else float("nan")
    r2 = cnt >= 2
    R["sd_within_ge2"] = float(sd[r2].mean()) if r2.any() else float("nan")
    R["frac_pairs_sd_lt_0p02"] = float((sd[rec] < 0.02).mean()) if rec.any() else float("nan")

    # ---- join each triple's two observations back to their raw labels
    pb = pairkey(D["ts"], D["tb"]); pc = pairkey(D["ts"], D["tc"])
    ko = oe * VV + op
    order = np.argsort(ko, kind="stable")
    ko_s = ko[order]; ol_s = ol[order]
    def fetch(pk):
        k = D["te"] * VV + pk
        i = np.searchsorted(ko_s, k)
        ok = (i < len(ko_s))
        i = np.clip(i, 0, len(ko_s) - 1)
        ok &= ko_s[i] == k
        return ol_s[i], ok
    lb, okb = fetch(pb); lc, okc = fetch(pc)
    ord2 = np.lexsort((oe, op))
    op_s2, oe_s2, ol_s2 = op[ord2], oe[ord2], ol[ord2]
    starts = np.searchsorted(op_s2, up); ends = np.r_[starts[1:], len(op_s2)]
    joined = okb & okc
    R["triple_join_rate"] = float(joined.mean())

    gb = np.searchsorted(up, pb); gc = np.searchsorted(up, pc)
    gb = np.clip(gb, 0, len(up) - 1); gc = np.clip(gc, 0, len(up) - 1)
    valid = (up[gb] == pb) & (up[gc] == pc) & joined
    sel = D["ta"] & valid & (cnt[gb] >= min_obs) & (cnt[gc] >= min_obs)
    R["n_adv_triples"] = int(D["ta"].sum())
    R["n_adv_triples_recurring"] = int(sel.sum())
    R["adv_frac"] = float(D["ta"].mean())

    def score(pred_b, pred_c, lab):
        # label 0 -> b truly closer.  tie counts 0.5
        d = pred_b - pred_c
        acc = np.where(d < 0, lab == 0, np.where(d > 0, lab == 1, 0.5)).astype(float)
        return float(acc.mean())

    if sel.any():
        gbs, gcs, labs = gb[sel], gc[sel], D["tl"][sel]
        R["ceiling_mean_insample"] = score(mean[gbs], mean[gcs], labs)
        lo_b = (ssum[gbs] - lb[sel]) / (cnt[gbs] - 1)
        lo_c = (ssum[gcs] - lc[sel]) / (cnt[gcs] - 1)
        R["ceiling_mean_loo"] = score(lo_b, lo_c, labs)
        R["margin_med"] = float(np.median(D["tm"][sel]))
        R["sd_over_margin"] = (R["sd_within_recurring"] / R["margin_med"]
                               if R["margin_med"] else float("nan"))

        R.update(bound_analysis(D, sel, up, starts, ends, op_s2, oe_s2, ol_s2,
                                min_obs, n_query, seed))
    else:
        for k in ("ceiling_mean_insample", "ceiling_mean_loo", "margin_med",
                  "sd_over_margin", "bound_majority_loo", "bound_majority_loo_m5",
                  "paired_deviation_ratio", "paired_label_corr",
                  "paired_sd_conditional"):
            R[k] = float("nan")

    # ---- realisable set-blind oracle: fit on 80% of subsets, score the other 20%
    tr = (oe % eval_mod) != 0
    up_t, inv_t = np.unique(op[tr], return_inverse=True)
    cnt_t = np.bincount(inv_t)
    mean_t = np.bincount(inv_t, weights=ol[tr]) / cnt_t
    ev = D["ta"] & valid & ((D["te"] % eval_mod) == 0)
    if ev.any():
        jb = np.searchsorted(up_t, pb[ev]); jc = np.searchsorted(up_t, pc[ev])
        jb = np.clip(jb, 0, len(up_t) - 1); jc = np.clip(jc, 0, len(up_t) - 1)
        okb2 = up_t[jb] == pb[ev]; okc2 = up_t[jc] == pc[ev]
        cov = okb2 & okc2
        R["oracle_coverage"] = float(cov.mean())
        R["n_eval_adv"] = int(ev.sum())
        if cov.any():
            R["oracle_acc_covered"] = score(mean_t[jb[cov]], mean_t[jc[cov]],
                                            D["tl"][ev][cov])
            deep = cov & (cnt_t[np.clip(jb, 0, len(up_t)-1)] >= min_obs) \
                       & (cnt_t[np.clip(jc, 0, len(up_t)-1)] >= min_obs)
            R["n_eval_adv_recurring"] = int(deep.sum())
            R["oracle_acc_recurring"] = (score(mean_t[jb[deep]], mean_t[jc[deep]],
                                               D["tl"][ev][deep])
                                         if deep.any() else float("nan"))
            R["oracle_acc_all_eval"] = float(
                (R["oracle_acc_covered"] * cov.sum() + 0.5 * (~cov).sum())
                / ev.sum())
        else:
            R["oracle_acc_covered"] = R["oracle_acc_recurring"] = float("nan")
    return R


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--min-obs", type=int, default=10)
    p.add_argument("--sub-obs", type=float, default=1.0,
                   help="keep this fraction of labelled observations, simulating "
                        "supervising only a subset of destinations while keeping n "
                        "high for graph quality. Triples whose two observations are "
                        "not both retained are dropped, as they would be.")
    p.add_argument("--n-query", type=int, default=20000,
                   help="triples sampled for the bound/flip tally. Raise it when "
                        "--min-obs is low: most sampled triples then occur in fewer "
                        "than two subsets and are skipped, so the effective sample "
                        "is much smaller than the nominal one (n_used reports it).")
    p.add_argument("--cities", default="",
                   help="vocabulary parquet; enables the Task 27 pair-population "
                        "profile (median separation and local density of the pairs "
                        "surviving each recurrence threshold)")
    p.add_argument("--vocab", type=int, default=2117,
                   help="vocabulary size the arm was generated on (pair-key radix)")
    p.add_argument("--out", default=str(OUT/"task17.json"))
    args = p.parse_args(argv)
    global V, VV, CITY
    V = args.vocab; VV = V * V
    if args.cities:
        import pandas as pd
        from sklearn.neighbors import BallTree
        df = pd.read_parquet(args.cities)
        assert len(df) == V, f"--cities has {len(df)} rows, --vocab says {V}"
        lat = df.lat.to_numpy(np.float64); lon = df.lon.to_numpy(np.float64)
        ll = np.radians(np.c_[lat, lon])
        dens = BallTree(ll, metric="haversine").query_radius(
            ll, r=500.0 / 6371.0088, count_only=True).astype(np.float64)
        CITY = (lat, lon, dens)
        print(f"  pair-population profile on: cities within 500 km, "
              f"median {np.median(dens):.0f}", flush=True)

    rep = {}
    for tag in args.tags:
        D = load(tag, range(args.workers))
        if args.sub_obs < 1.0:
            rng = np.random.default_rng(4242)
            keep = rng.random(len(D["op"])) < args.sub_obs
            kept = set(zip(D["oe"][keep].tolist(), D["op"][keep].tolist()))
            for k in ("op", "ol", "oe", "ob"):
                D[k] = D[k][keep]
            pb_ = pairkey(D["ts"], D["tb"]); pc_ = pairkey(D["ts"], D["tc"])
            tk = [(e, a) in kept and (e, b) in kept
                  for e, a, b in zip(D["te"].tolist(), pb_.tolist(), pc_.tolist())]
            tk = np.asarray(tk)
            for k in ("ts", "tb", "tc", "tl", "tm", "te", "ta", "tblk"):
                D[k] = D[k][tk]
            print(f"  [{tag}] sub-obs {args.sub_obs}: {keep.sum():,} observations, "
                  f"{tk.sum():,} triples", flush=True)
        full = analyse(D, args.min_obs, n_query=args.n_query)
        c, e = D["counts"], D["edges"]
        full["attempts"] = int(c[4]); full["accepted"] = int(c[0])
        full["acceptance"] = float(c[0] / max(c[4], 1))
        full["cap_reject_frac"] = float(1 - e[1] / max(e[0], 1))
        full["water_reject_frac"] = float(1 - e[2] / max(e[1], 1))
        full["hop_p95_mean"] = float(D["hp"].mean())
        full["hop_max_mean"] = float(D["hm"].mean())
        full["hop_max_max"] = float(D["hm"].max())
        blocks = []
        for b in range(3):
            mo = D["ob"] == b; mt = D["tblk"] == b
            sub = dict(op=D["op"][mo], ol=D["ol"][mo], oe=D["oe"][mo],
                       ts=D["ts"][mt], tb=D["tb"][mt], tc=D["tc"][mt],
                       tl=D["tl"][mt], tm=D["tm"][mt], te=D["te"][mt],
                       ta=D["ta"][mt])
            blocks.append(analyse(sub, args.min_obs, n_query=args.n_query))
        for k in list(full):
            vals = [b.get(k, np.nan) for b in blocks]
            vals = [v for v in vals if isinstance(v, (int, float))
                    and np.isfinite(v)]
            if len(vals) == 3:
                full[k + "_blocksd"] = float(np.std(vals, ddof=1))
        rep[tag] = full
        print(f"[{tag}] pairs>={args.min_obs}: {full['n_pairs_recurring']:,}  "
              f"sd {full['sd_within_recurring']:.4f}  "
              f"ceiling(loo) {full.get('ceiling_mean_loo', float('nan')):.4f}  "
              f"oracle {full.get('oracle_acc_recurring', float('nan')):.4f}  "
              f"bound {full.get('bound_majority_loo', float('nan')):.4f}", flush=True)
        del D
    Path(args.out).write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
