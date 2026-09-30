#!/usr/bin/env python3
"""Assemble the Task 17 arms into the reporting table."""
import json, glob, sys
from pathlib import Path
import numpy as np
OUT = Path('/bigtemp/rnx2bc/spatial-wm/runs/aug21')
ORDER = [("t17_ref", "current corpus  n[20,50] r[1.5k,6k] med a3"),
         ("t17_ctrl_r3000_med", "ctrl  n[20,50] r3000 med a3"),
         ("t17_ctrl_r3000_none", "ctrl  n[20,50] r3000 uncapped"),
         ("t17_n50_none", "n=50   r3000 uncapped"),
         ("t17_n100_none", "n=100  r3000 uncapped"),
         ("t17_n150_none", "n=150  r3000 uncapped"),
         ("t17_n250_none", "n=250  r3000 uncapped"),
         ("t17_n50_winlocal", "n=50   r3000 winlocal a3.801"),
         ("t17_n100_winlocal", "n=100  r3000 winlocal a3.801"),
         ("t17_n150_winlocal", "n=150  r3000 winlocal a3.801"),
         ("t17_n250_winlocal", "n=250  r3000 winlocal a3.801"),
         ("t17_n250_pop100k", "n=250  r3000 uncapped, pop100k frame")]
rep = {}
for f in glob.glob(str(OUT/"task17_t17_*.json")):
    rep.update(json.load(open(f)))
def g(d, k, dflt=float('nan')):
    return d.get(k, dflt)
hdr = (f"{'arm':44s}{'pairs>=10':>11s}{'sd(log)':>9s}{'+-':>7s}"
       f"{'flip%':>8s}{'ceiling':>9s}{'+-':>7s}{'oracle':>8s}{'+-':>7s}"
       f"{'bound':>8s}{'+-':>7s}{'obs/pair':>9s}{'accept':>8s}")
print(hdr); print("-"*len(hdr))
rows=[]
for tag, label in ORDER:
    if tag not in rep: continue
    d = rep[tag]
    print(f"{label:44s}{d['n_pairs_recurring']:>11,}"
          f"{d['sd_within_recurring']:>9.4f}{g(d,'sd_within_recurring_blocksd'):>7.4f}"
          f"{100*g(d,'ordering_flip_rate'):>8.2f}"
          f"{100*g(d,'ceiling_mean_loo'):>9.2f}{100*g(d,'ceiling_mean_loo_blocksd'):>7.2f}"
          f"{100*g(d,'oracle_acc_recurring'):>8.2f}{100*g(d,'oracle_acc_recurring_blocksd'):>7.2f}"
          f"{100*g(d,'bound_majority_loo'):>8.2f}{100*g(d,'bound_majority_loo_blocksd'):>7.2f}"
          f"{d['obs_per_pair_recurring']:>9.1f}{100*d['acceptance']:>7.1f}%")
    rows.append((tag,d))
print()
h2=(f"{'arm':44s}{'n_obs':>13s}{'adv triples':>13s}{'triple occ':>11s}"
    f"{'ceil in-samp':>13s}{'orac cover':>11s}{'sd/margin':>10s}{'caprej%':>9s}")
print(h2); print("-"*len(h2))
for tag,d in rows:
    label=dict(ORDER)[tag]
    print(f"{label:44s}{d['n_obs']:>13,}{d['n_adv_triples_recurring']:>13,}"
          f"{g(d,'triple_occ_mean'):>11.1f}{100*g(d,'ceiling_mean_insample'):>13.2f}"
          f"{100*g(d,'oracle_coverage'):>11.2f}{g(d,'sd_over_margin'):>10.3f}"
          f"{100*d['cap_reject_frac']:>9.2f}")
