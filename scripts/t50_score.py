#!/usr/bin/env python3
"""
Task 50 Stage 4 -- score one scaling arm at every 30k checkpoint.

Deliberately a THIN wrapper over `t48_score.score_table_at`, so every registration,
diagonal, Procrustes and PCA number is produced by the identical function that scored
Tasks 45-48. Nothing here re-implements a scorer; if it did, the cells would not be
comparable and the whole comparison to -2.181 would be void.

Two things differ from `t48_score.py`, both required by Stage 3's design:

  * The run is scored WHILE IT IS STILL TRAINING. `t48_score` refuses without a
    manifest saying complete=true -- correct for a finished sweep, wrong here, where the
    point is to read 30k/60k/90k/120k as they land. So `run_complete` is RECORDED (from
    the manifest if there is one) rather than required, and every scored block carries
    `run_complete` so a provisional cell can never be mistaken for a final one.
  * d_embed is fixed at 64 for every arm, so every arm is read against d=64's ladder
    (`runs/aug29/t45_s0`) -- the same ladder t39_d64's -2.181 baseline was read against.
    The script refuses a ladder whose d is not 64.

Hash discipline (A7): every snapshot is hashed at load, checked against the manifest
when one exists, and the hash recorded in the output.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'scripts'))
from swm import frames as F                                            # noqa: E402
from swm.cities import CityIndex                                       # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from t48_score import score_table_at, PRIMARY                          # noqa: E402
from task45_stage0 import CACHE, FRAME, REGION_FILE, RUNS, SPLIT_RNG   # noqa: E402

LADDER = RUNS/'aug29'/'t45_s0'
SCORE_STEPS = (30000, 60000, 90000, 120000, 150000)


def ladder_value(table: str):
    p = LADDER/f'{table}.json'
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    if int(r['d']) != 64:
        raise SystemExit(f'{p} is d={r["d"]}; every Task 50 arm holds d_embed=64 and '
                         f'must be read against d=64\'s ladder (§6).')
    return r['results'][PRIMARY]['summary']['off_diagonal']['median']


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--steps', type=int, nargs='*', default=list(SCORE_STEPS))
    ap.add_argument('--also-trajectory', action='store_true',
                    help='additionally score the early trajectory snapshots')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)

    rd = Path(a.run_dir)
    if not rd.exists():
        raise SystemExit(f'{rd} does not exist')
    man_p = rd/'manifest.json'
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    complete = bool(man.get('complete', False))
    cfg = json.loads((rd/'config.json').read_text())
    d = int(cfg['model']['d_embed']); seed = int(cfg['train']['seed'])
    if d != 64:
        raise SystemExit(f'run is d_embed={d}; Task 50 holds it at 64')

    t6, un, t1, t3 = (ladder_value('T6_random'), ladder_value('ck_untrained'),
                      ladder_value('T1_global'), ladder_value('T3_charts'))
    floor = max(v for v in (t6, un) if v is not None)
    floor_from = 'T6' if (t6 is not None and (un is None or t6 >= un)) else 'untrained'

    idx = CityIndex.load(CACHE/FRAME)
    region = np.load(REGION_FILE)['region'].astype(int)
    xyz = idx.xyz
    region_sha = F.sha256_file(REGION_FILE)

    hist_p = rd/'history.json'
    hist = json.loads(hist_p.read_text()) if hist_p.exists() else []

    out = {'task': 50, 'schema': 't50.score.v1', 'run_dir': str(rd),
           'body': f"{cfg['model']['d_model']}x{cfg['model']['n_layers']}",
           'model_config': cfg['model'], 'horizon_steps': cfg['train']['steps'],
           'd_embed': d, 'seed': seed, 'host': man.get('host'),
           'run_complete': complete,
           'manifest_present': man_p.exists(),
           'ladder_dir': str(LADDER),
           'ladder': {'T1': t1, 'T3': t3, 'T6': t6, 'untrained': un,
                      'floor': floor, 'floor_from': floor_from},
           'baseline_reference': {'gap': -2.181, 'gap_sd': 0.503, 'raw': -9.982,
                                  'accuracy_seen': 0.8243, 'accuracy_seen_sd': 0.0033,
                                  'source': 't39_d64 3 seeds, §45e'},
           'provenance': F.provenance('embed_table', 'four_fit_one', 'linear',
                                      'ecef_abs', 'align_from_fit', SPLIT_RNG,
                                      REGION_FILE.name, region_sha,
                                      str(man_p), seed),
           'stall': man.get('stall'), 'steps': {}}

    snap_dir = rd/'emb'
    want = list(a.steps)
    if a.also_trajectory:
        want = sorted(set(want) | {0, 250, 500, 1000, 2000, 5000, 10000, 20000, 40000})
    for st in sorted(want):
        # Prefer the embedding snapshot; fall back to the full checkpoint, which exists
        # every `ckpt_every`=5,000 steps for every arm. L cannot reach 120k in the budget
        # and lands near 59k, i.e. past the 40k snapshot and short of the 60k one -- so
        # without this fallback the largest arm would have no reading at the step the
        # other arms are compared at. The table is read out of `embed.weight`, which is
        # bit-identical to what `_save_emb` would have written at that step.
        p = snap_dir/f'emb_{st:06d}.npy'
        src, table = None, None
        if p.exists():
            sha = F.sha256_file(p)
            rec = man.get('emb_snapshots', {}).get(p.name)
            if rec and rec['sha256'] != sha:
                raise SystemExit(f'{p} hash {sha[:16]} != manifest {rec["sha256"][:16]} '
                                 f'(§41e / A7). Refusing to score a moved checkpoint.')
            table = np.load(p).astype(float); src = p.name
        else:
            ck = rd/f'ckpt_{st:06d}.pt'
            if not ck.exists():
                continue
            import torch
            sha = F.sha256_file(ck)
            rec = man.get('checkpoints', {}).get(ck.name)
            if rec and rec['sha256'] != sha:
                raise SystemExit(f'{ck} hash != manifest (§41e / A7). Refusing.')
            blob = torch.load(ck, map_location='cpu', weights_only=False)
            if int(blob.get('step', st)) != st:
                raise SystemExit(f'{ck} says step {blob.get("step")}, expected {st}')
            table = blob['model']['embed.weight'].float().numpy().astype(float)
            src = ck.name
        t0 = time.time()
        blk = score_table_at(table, xyz, region, d)
        raw = blk['results'][PRIMARY]['summary']['off_diagonal']['median']
        blk.update({'emb_sha256': sha, 'source': src, 'seconds': time.time()-t0,
                    'raw': raw, 'gap': raw - floor,
                    'normalised': (raw - floor)/(t1 - floor) if t1 is not None else None,
                    'run_complete_at_score_time': complete})
        out['steps'][str(st)] = blk
        print(f"  {out['body']} seed={seed} step {st:6d}  raw {raw:+8.4f}  "
              f"GAP {raw-floor:+7.3f}  PR {blk['pca']['participation_ratio']:.2f}  "
              f"({blk['seconds']/60:.1f} min)", flush=True)

    # ---- performance, read from the run's own history -------------------------------
    losses = [(h['step'], h['train_loss']) for h in hist if 'train_loss' in h]
    evs = [h for h in hist if 'seenwin_adv_triplet' in h]
    out['performance'] = {
        'last_step_in_history': losses[-1][0] if losses else None,
        'final_train_loss': losses[-1][1] if losses else None,
        'steps_to_loss_0.10': next((s for s, l in losses if l < 0.10), None),
        'accuracy_curve': [{'step': h['step'],
                            'seenwin_adv': h.get('seenwin_adv_triplet'),
                            'heldwin_adv': h.get('heldwin_adv_triplet'),
                            'seenwin_overall': h.get('seenwin_triplet'),
                            'heldwin_overall': h.get('heldwin_triplet')} for h in evs],
        'accuracy_labels': {
            'trained_on': 'seenwin centres (8,569), fresh-per-batch, no example twice',
            'seenwin_evaluated_on': 'frozen seenwin exam, 6,239 adversarial',
            'heldwin_evaluated_on': 'frozen heldwin exam, 5,882 adversarial '
                                    '(centres never trained on)'},
        'loss_curve': [{'step': s, 'loss': l} for s, l in losses],
        'stall_curve': [{'step': h['step'], 'stall': h.get('gen_stall_fraction')}
                        for h in hist if 'gen_stall_fraction' in h],
    }
    # flattening test: is the loss still falling over the last 20% of the run?
    if len(losses) > 20:
        L = np.array([l for _, l in losses]); S = np.array([s for s, _ in losses], float)
        k = int(len(L)*0.8)
        sl = np.polyfit(S[k:], L[k:], 1)[0] if len(L) - k > 2 else float('nan')
        out['performance']['tail_loss_slope_per_1k'] = float(sl*1000)
        out['performance']['tail_window'] = [int(S[k]), int(S[-1])]
        out['performance']['flattened'] = bool(abs(sl*1000) < 1e-4)
    outp = Path(a.out) if a.out else rd/'t50_score.json'
    with single_writer(outp):
        write_json_guarded(outp, out)
    print(f'wrote {outp}  (run_complete={complete})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
