#!/usr/bin/env python3
"""
Task 50 figures. Reads runs/sep03/t50_report.json and nothing else.

Fig 1  the decoupling: accuracy and registration on the SAME axes against body size.
Fig 2  the step axis: accuracy and registration against step, one line per arm.
Fig 3  the set-blind gap: model against the realisable lookup, by sample size.

Every caption carries the provenance tuple.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
OUT = ROOT/'runs'/'sep03'/'plots'
PROV = ('(site=embed_table; fold_design=four_fit_one; reader=linear; target=ecef_abs; '
        'alignment=align_from_fit; split_rng=0; region_file=t43_region.npz@da1ccf45741825eb;\n'
        'checkpoint per cell, hashed in t50_score_*.json; seed as labelled; d_embed=64; '
        'body as labelled; steps as labelled)')
COL = {'S': '#4C72B0', 'M': '#DD8452', 'D': '#55A868', 'L': '#C44E52',
       'L60': '#8172B3', 'XL': '#937860', 'S180': '#64B5CD', 'BASE60': '#333333'}
BASE_GAP, BASE_GAP_SD, BASE_ACC = -2.181, 0.503, 0.8243


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads((ROOT/'runs'/'sep03'/'t50_report.json').read_text())
    cells = rep['cells']

    # ---------------- Fig 1: the decoupling, against body size --------------------
    # Panel titles state what the DATA shows, not what was predicted. The first draft of
    # this figure was titled "Registration does not move with body size" -- that was Q2's
    # prediction, and the panel underneath it shows the gap travelling from -2.80 to
    # -0.63. A caption that contradicts its own axes is worse than no caption.
    steps = sorted({c['step'] for c in cells.values() if c['step'] >= 30000})
    T1_ON_AXIS = 1.0 - (-7.8016)          # where a perfect global frame sits: +8.80
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    for st in steps:
        sel = sorted([c for c in cells.values()
                      if c['step'] == st and c['arm'] in ('S', 'D', 'M', 'L', 'XL')],
                     key=lambda c: c['body_params'])
        if len(sel) < 3:
            continue
        x = [c['body_params']/1e6 for c in sel]
        for k, axis in (('gap', ax[0]), ('seenwin_adv', ax[1])):
            y = [c[k] for c in sel]
            e = [c.get(k+'_sd') or 0 for c in sel]
            m = [i for i, v in enumerate(y) if v is not None]
            if len(m) < 3:
                continue
            axis.errorbar([x[i] for i in m], [y[i] for i in m],
                          yerr=[e[i] for i in m], marker='o', capsize=3,
                          label=f'{st//1000}k steps')
    ax[0].axhline(BASE_GAP, ls='--', c='k', lw=1)
    ax[0].axhspan(BASE_GAP-BASE_GAP_SD, BASE_GAP+BASE_GAP_SD, color='k', alpha=0.08)
    ax[0].text(1.25, BASE_GAP-0.22, 'baseline t39_d64, 60k annealed  $-2.181\\pm0.503$',
               fontsize=8)
    ax[0].axhline(0, ls='-', c='crimson', lw=1.4)
    ax[0].text(1.25, 0.08, 'FLOOR — a random table of the same width. '
                           'No cell reaches it (0 of 35).',
               fontsize=8, color='crimson')
    ax[0].set_ylim(-3.4, 0.7)
    ax[0].annotate(f'T1, a perfect global frame, sits at $+{T1_ON_AXIS:.2f}$ '
                   f'on this axis — far off the top',
                   xy=(0.5, 0.055), xycoords='axes fraction', fontsize=8, color='gray')
    ax[0].set_xscale('log'); ax[0].set_xlabel('body parameters (millions, log scale)')
    ax[0].set_ylabel('registration GAP above the d=64 floor')
    ax[0].set_title('Registration DOES move with body size —\ntoward the floor, never across it')
    ax[1].axhline(BASE_ACC, ls='--', c='k', lw=1)
    ax[1].text(1.25, BASE_ACC+0.002, 'baseline 0.8243', fontsize=8)
    ax[1].set_xscale('log'); ax[1].set_xlabel('body parameters (millions, log scale)')
    ax[1].set_ylabel('adversarial triplet accuracy, seenwin')
    ax[1].set_title('Accuracy is set by STEPS, not by size —\nthe series separate, each series is flat')
    for a in ax:
        a.legend(fontsize=8); a.grid(alpha=0.25)
    fig.suptitle('Task 50 — accuracy and registration against body size, '
                 'd_embed held at 64. Arms S/D/M/L/XL, all 120k-horizon.', fontsize=12)
    fig.text(0.5, -0.02, PROV, ha='center', fontsize=6.5, family='monospace')
    fig.tight_layout()
    fig.savefig(OUT/'t50_scale_decoupling.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # ---------------- Fig 2: the step axis ----------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    arms = sorted({c['arm'] for c in cells.values()})
    for arm in arms:
        sel = sorted([c for c in cells.values()
                      if c['arm'] == arm and c['step'] >= 30000],
                     key=lambda c: c['step'])
        if not sel:
            continue
        x = [c['step']/1000 for c in sel]
        lab = f"{arm} {sel[0]['body']} ({sel[0]['body_params']/1e6:.1f}M)"
        for k, axis in (('gap', ax[0]), ('seenwin_adv', ax[1])):
            y = [c[k] for c in sel]; e = [c.get(k+'_sd') or 0 for c in sel]
            m = [i for i, v in enumerate(y) if v is not None]
            if not m:
                continue
            axis.errorbar([x[i] for i in m], [y[i] for i in m],
                          yerr=[e[i] for i in m], marker='o', capsize=3,
                          color=COL.get(arm), label=lab)
    ax[0].axhline(BASE_GAP, ls='--', c='k', lw=1)
    ax[0].axhspan(BASE_GAP-BASE_GAP_SD, BASE_GAP+BASE_GAP_SD, color='k', alpha=0.08)
    ax[0].set_xlabel('training step (thousands)')
    ax[0].set_ylabel('registration GAP above d=64 floor')
    ax[0].axhline(0, ls='-', c='crimson', lw=1.2)
    ax[0].text(32, 0.08, 'FLOOR', fontsize=8, color='crimson')
    ax[0].set_title('Registration against training duration')
    ax[1].axhline(BASE_ACC, ls='--', c='k', lw=1)
    ax[1].set_xlabel('training step (thousands)')
    ax[1].set_ylabel('adversarial triplet accuracy, seenwin')
    ax[1].set_title('Accuracy against training duration')
    for a in ax:
        a.legend(fontsize=7); a.grid(alpha=0.25)
    fig.suptitle('Task 50 — the step axis. Dashed: t39_d64 at 60k, fully annealed.',
                 fontsize=12)
    fig.text(0.5, -0.02, PROV, ha='center', fontsize=6.5, family='monospace')
    fig.tight_layout()
    fig.savefig(OUT/'t50_step_axis.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    # ---------------- Fig 3: the set-blind gap ------------------------------------
    s1 = rep.get('stage1')
    if s1:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        lv = sorted(s1['levels'].items(), key=lambda kv: kv[1]['total_examples'])
        N = [v['total_examples'] for _, v in lv]
        ax.plot(N, [v['pair_mean']['seenwin']['acc_adversarial_all'] for _, v in lv],
                'o-', label='realisable pair-mean lookup (seenwin)')
        ax.plot(N, [v['bound']['seenwin']['T20']['bound_acc_on_covered'] for _, v in lv],
                's--', label='majority ordering, T$\\geq$20 (seenwin)')
        ax.axhline(BASE_ACC, c='k', lw=1.6, label='model t39_d64 (3 seeds)')
        ax.axhline(0.5, ls=':', c='gray', lw=1, label='chance')
        ax.set_xscale('log')
        ax.set_xlabel('training examples the set-blind estimator was fitted on')
        ax.set_ylabel('adversarial triplet accuracy, frozen seenwin exam')
        ax.set_title('Task 50 §46a — the set-blind gap at the current operating point\n'
                     'V=9,521, n=250, r=3,000 km, $\\alpha$=19.0247')
        ax.legend(fontsize=8); ax.grid(alpha=0.25); ax.set_ylim(0.25, 0.95)
        ax.annotate('', xy=(N[-1], BASE_ACC), xytext=(N[-1], 0.5107),
                    arrowprops=dict(arrowstyle='<->', color='crimson', lw=1.6))
        ax.text(N[-1]*0.55, 0.66, 'THE GAP\n+31.4 pts', color='crimson',
                fontsize=10, ha='right', weight='bold')
        fig.text(0.5, -0.04,
                 '(exam=runs/t28_shared frozen, 6,239 adversarial; training sample = 8 '
                 'shards x 4,000,256 fresh draws\nfrom the 8,569 training centres, seeds '
                 '5001-5008; model=t39_d64 seeds 0/1/2 at 60k, ckpt sha16 827d4b60/'
                 '4a9a508c/02d330c8)', ha='center', fontsize=6.5, family='monospace')
        fig.tight_layout()
        fig.savefig(OUT/'t50_setblind_gap.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
    print(f'-> {OUT}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
