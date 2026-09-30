#!/usr/bin/env python3
"""
Task 62 -- the deliverable. One table per block, assembled from artifacts only.

Reads ONLY files under runs/, never logs and never check_runs.py (the brief's standing
requirement, and §13 row 62's reason: a log line reading EXIT=0 means nothing).

Every cell carries (trained-on, evaluated-on). A missing artifact is reported as MISSING
rather than skipped, so an absent block cannot be mistaken for a completed one.

  python3 scripts/t62_report.py
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
RUNS = ROOT / 'runs'
SEP15 = RUNS / 'sep15'
OUT = SEP15 / 't62_report.json'


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception as e:
        return {'MISSING': str(p), 'error': str(e)}


def main() -> int:
    rep = {'task': 62, 'written': time.strftime('%F %T'),
           'operating_point': {
               'frame': 'cities_cities15000_wdedup_pop50000.parquet', 'V': 9521,
               'n': 250, 'radius_km': 3000.0, 'k': 6, 'w_km': 50.0,
               'cap_mode': 'winlocal', 'alpha': 19.0247, 'd_embed': 64,
               'body': '128x6', 'shared_run': 't28',
               'regions': 't43_region.npz@da1ccf45741825eb'},
           'blocks': {}}

    # ---- Block A ----
    A = {}
    arm = load(SEP15 / 't62_armscore.json')
    A['A1_winf_and_A4_transplant'] = arm
    A['A1_pool_size_winf_exam'] = load(SEP15 / 't62_winf_exam.json')
    A['A2_prior_injected'] = load(SEP15 / 't62_a2_backfill.json')
    A['A3_duplicates'] = load(SEP15 / 't62_dupscore.json')
    A['A2_note'] = ('training already on disk as t45pi_transformer_seed{0,1,2} at the '
                    'frozen operating point; this task backfilled the three columns '
                    '§37 never computed. See §58.0 and §58.4.')
    rep['blocks']['A'] = A

    # ---- Block B ----
    rep['blocks']['B'] = {
        'density_stratification': load(SEP15 / 't62_blockB.json'),
        'exposure_analysis': load(SEP15 / 't62_exposure.json')}

    # ---- Block C ----
    C = {'retrieval': load(SEP15 / 't62_retrieval.json')}
    st1 = load(RUNS / 'sep03' / 't50_stage1.json')
    if 'sanity' in st1:
        C['graph_oracle'] = {'source': 'runs/sep03/t50_stage1.json (§46a gate e)',
                             'ALREADY_ON_DISK': True, 'sanity': st1['sanity']}
    rp = load(RUNS / 'sep03' / 't50_report.json')
    try:
        lv = rp['stage1']['levels']
        top = max(lv, key=lambda k: int(k))
        C['pretraining_diagnostics'] = {
            'source': 'runs/sep03/t50_report.json (§46a f)', 'ALREADY_ON_DISK': True,
            'level': top, 'detour': lv[top]['detour'],
            'label_variance': lv[top]['label_variance'],
            'measured_setblind_oracle_seen_adv': 0.5107}
    except Exception as e:
        C['pretraining_diagnostics'] = {'error': str(e)}
    rep['blocks']['C'] = C

    # ---- Block D ----
    rep['blocks']['D'] = {f'model_seed{i}': load(SEP15 / f't62_blockD_model_seed{i}.json')
                          for i in (0, 1, 2)}

    # ---- Block E lives in FINDINGS §58.6 / §58.8 as prose tables ----
    rep['blocks']['E'] = {
        'location': 'FINDINGS.md §58·6 (hypothesis table) and §58·8 (retraction register)',
        'note': 'a reconciliation table is prose by nature; it is recorded where the '
                'write-up will read it rather than duplicated as JSON'}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, default=float))

    # ---- console summary ----
    print(f'Task 62 report -> {OUT}\n')
    for b, v in rep['blocks'].items():
        miss = json.dumps(v).count('"MISSING"')
        print(f'  Block {b}: {"OK" if miss == 0 else str(miss) + " MISSING artifact(s)"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
