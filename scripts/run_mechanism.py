"""Freeze and run a stage-specific mechanism study; never edits frozen sources."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.planning import read_json, write_json, fingerprint, make_plan
from vggt_budget.inference import experiment_lock, read_completed
from vggt_budget.data import letterbox, depth_on_common_grid
from vggt_budget.metrics import depth_errors
from vggt_budget.upstream_patch import configure_head_cache
from extend_budget import verify_original, source_folder
from evaluate_chamfer import verify_frozen, source_digest, digest, score

CONFIG = ROOT/'configs/mechanism_v1.json'
OUT = ROOT/'outputs/mechanism_v1'
DEST = ROOT/'results/mechanism_v1'
FROZEN = ['configs/mechanism_v1.json', 'scripts/run_mechanism.py', 'scripts/mechanism_hooks.py',
          'docs/MECHANISM_PROTOCOL.md']


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    if (DEST/'freeze.json').exists():
        check()
        return
    original = verify_original()
    verify_frozen()
    config = read_json(CONFIG)
    plans = {}
    for scene in config['development_scenes']+config['evaluation_scenes']:
        manifest = read_json(source_folder(scene)/'plan.json')['manifest']
        old = read_completed(source_folder(scene)/'results.jsonl')
        base_config = {**read_json(ROOT/'configs/formal_v1.json'), 'view_counts':[4,9],
                       'long_edges':[336], 'seeds':config['seeds']}
        base_config.pop('detail_controls')
        settings = []
        for seed in config['seeds']:
            context = sorted(v['id'] for v in manifest['views'] if v['id'] not in manifest['query_ids'])
            random.Random(seed).shuffle(context)
            anchor_views = manifest['query_ids']+context[:1]
            for condition in config['conditions']:
                s = {'seed':seed, 'view_ids':manifest['query_ids']+context[:condition['views']-3],
                     'query_ids':manifest['query_ids'], 'requested_views':condition['views']}
                row = {**s, **condition, 'long_edge':condition['decoder']}
                row['id'] = fingerprint(row)[:12]
                row['anchor_id'] = next(r['id'] for r in old if r['view_ids']==anchor_views and r['views']==4
                                       and r['long_edge']==336 and 'detail_long_edge' not in r)
                settings.append(row)
        random.Random(f"{config['execution_order_seed']}:{scene}").shuffle(settings)
        # Every scene starts with its reference checks before any interpretation.
        settings.sort(key=lambda x: x['condition']!='LL')
        plan = {'scene':scene, 'manifest':manifest, 'configurations':settings}
        write_json(OUT/'plans'/f'{scene}.json', plan)
        plans[scene] = fingerprint(plan)
    freeze = {'created_at_utc':now(), 'status_at_freeze':'new inference NOT STARTED',
              'config':config, 'source_sha256':{p:source_digest(ROOT/p) for p in FROZEN},
              'plans_sha256':plans, 'gpu':original['gpu'], 'expected_runs':len(plans)*len(config['seeds'])*len(config['conditions']),
              'scope':'post-hoc inference interventions on previously examined scenes',
              'checkpoint_revision':'860abec7937da0a4c03c41d3c269c366e82abdf9',
              'chamfer_freeze_sha256':digest(ROOT/'results/chamfer_v1/freeze.json')}
    write_json(DEST/'freeze.json', freeze)
    print(json.dumps({'frozen':True, 'runs':freeze['expected_runs'], 'scenes':list(plans)}), flush=True)


def check():
    verify_original()
    verify_frozen()
    frozen = read_json(DEST/'freeze.json')
    for name, expected in frozen['source_sha256'].items():
        assert source_digest(ROOT/name)==expected, f'Frozen mechanism source changed: {name}'
    for scene, expected in frozen['plans_sha256'].items():
        assert fingerprint(read_json(OUT/'plans'/f'{scene}.json'))==expected
    assert digest(ROOT/'results/chamfer_v1/freeze.json')==frozen['chamfer_freeze_sha256']
    return frozen


def run(split):
    import torch
    from safetensors.torch import load_model
    from scipy.spatial import cKDTree
    from mechanism_hooks import GridHook, resize_taps, correspondence_pairs, probe
    with experiment_lock(OUT):
        frozen = check()
        config = frozen['config']
        scenes = config['development_scenes'] if split=='development' else config['evaluation_scenes']
        if split=='evaluation':
            for scene in config['development_scenes']:
                rows = read_completed(OUT/scene/'results.jsonl')
                assert len(rows)==24 and all(r['status']=='ok' for r in rows), 'Development feasibility must pass first'
        if all(len(read_completed(OUT/s/'results.jsonl'))==24 for s in scenes):
            print('Requested split already complete.')
            return
        sys.path.insert(0, str(ROOT/'external/RobustVGGT'))
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        torch.manual_seed(0)
        torch.set_num_threads(4)
        free, total = torch.cuda.mem_get_info()
        cap = int(config['allocator_cap_gib']*2**30)
        assert free >= cap+int(.35*2**30), 'Insufficient free GPU memory for frozen cap'
        assert torch.cuda.get_device_name()==frozen['gpu']
        torch.cuda.set_per_process_memory_fraction(cap/total)
        start = time.monotonic()
        model = VGGT().eval().requires_grad_(False)
        load_model(model, str(ROOT/'checkpoints/VGGT-1B/model.safetensors'), strict=True, device='cpu')
        model.point_head = model.track_head = None
        configure_head_cache(model, True)
        gc.collect()
        model = model.cuda()
        hook = GridHook(model.aggregator)
        metadata = {'started_at_utc':now(), 'split':split, 'gpu':frozen['gpu'], 'torch':torch.__version__,
                    'model_load_seconds':time.monotonic()-start,
                    'timing_scope':'GPU-resident encoder RGB and shape canvases through DINO, grid intervention, aggregator, camera and depth/confidence heads. Excludes transfers, probes, scoring, loading and preprocessing.'}
        write_json(OUT/f'{split}_session.json', metadata)
        inputs = read_json(ROOT/'results/chamfer_v1/inputs.json')
        chamfer_config = read_json(ROOT/'configs/chamfer_v1.json')

        @torch.inference_mode()
        def forward(rgb, fusion_rgb, decoder_rgb, setting, capture=False):
            hook.setting, hook.capture = setting, capture
            encoder = torch.from_numpy(rgb).unsqueeze(0).cuda()
            x = encoder if setting['encoder']==setting['fusion'] else torch.from_numpy(fusion_rgb).unsqueeze(0).cuda()
            d = x if setting['fusion']==setting['decoder'] else torch.from_numpy(decoder_rgb).unsqueeze(0).cuda()
            hook.encoder_rgb = encoder
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                tokens, patch_start = model.aggregator(x)
            needed = set(model.depth_head.intermediate_layer_idx) | {len(tokens)-1}
            for i in range(len(tokens)):
                tokens[i] = tokens[i].float() if i in needed else None
            with torch.autocast('cuda', enabled=False):
                pose = model.camera_head(tokens)[-1]
                depth_tokens = tokens if setting['fusion']==setting['decoder'] else resize_taps(tokens, setting['decoder'], patch_start)
                depth, confidence = model.depth_head(depth_tokens, images=d, patch_start_idx=patch_start, frames_chunk_size=1)
                poses, ks = pose_encoding_to_extri_intri(pose, d.shape[-2:])
            torch.cuda.synchronize()
            stats = {'seconds':time.perf_counter()-t, 'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
            arrays = {'depth':depth[0,...,0].float().cpu().numpy(), 'extrinsics_w2c':poses[0].float().cpu().numpy(),
                      'intrinsics':ks[0].float().cpu().numpy()}
            assert all(np.isfinite(x).all() for x in arrays.values()) and torch.isfinite(confidence).all()
            features = None
            if capture:
                features = {'encoder':hook.encoder_features,
                            'global_final':tokens[-1][0,:3,patch_start:,tokens[-1].shape[-1]//2:].detach().cpu()}
            hook.encoder_rgb = hook.encoder_features = None
            return stats, arrays, features

        for scene in scenes:
            plan = read_json(OUT/'plans'/f'{scene}.json')
            folder = OUT/scene
            folder.mkdir(parents=True, exist_ok=True)
            done = {r['id'] for r in read_completed(folder/'results.jsonl', repair_tail=True)}
            lookup = {v['id']:v for v in plan['manifest']['views']}
            info = inputs['scenes'][scene]
            with np.load(ROOT/info['cache_file'], allow_pickle=False) as data:
                cache = {k:data[k] for k in data.files}
            truth = np.concatenate([cache[f'q{i}_points'] for i in range(3)])
            tree = cKDTree(truth)
            pairs = correspondence_pairs(plan['manifest'], cache, config)
            write_json(folder/'probe_pairs.json', [{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in p.items()} for p in pairs])
            for setting in plan['configurations']:
                if setting['id'] in done:
                    continue
                t = time.monotonic()
                gc.collect()
                torch.cuda.empty_cache()
                row = {**setting, 'scene':scene, 'status':'ok',
                       'image_patch_tokens':setting['views']*(setting['fusion']//14)**2,
                       'total_aggregation_tokens':setting['views']*((setting['fusion']//14)**2+5)}
                loaded = [letterbox(lookup[v]['image'], setting['encoder'],
                          setting['detail'] if setting['detail']<setting['encoder'] else None) for v in setting['view_ids']]
                rgb = np.stack([x[0] for x in loaded])
                et = [x[1] for x in loaded]
                # Shape canvases carry no new information into DINO when E differs.
                fusion_loaded = loaded if setting['encoder']==setting['fusion'] else [letterbox(lookup[v]['image'], setting['fusion']) for v in setting['view_ids']]
                decoder_loaded = fusion_loaded if setting['fusion']==setting['decoder'] else [letterbox(lookup[v]['image'], setting['decoder']) for v in setting['view_ids']]
                fusion_rgb, decoder_rgb = np.stack([x[0] for x in fusion_loaded]), np.stack([x[0] for x in decoder_loaded])
                ft, dt = [x[1] for x in fusion_loaded], [x[1] for x in decoder_loaded]
                try:
                    _, _, features = forward(rgb, fusion_rgb, decoder_rgb, setting, capture=True)
                    row['probe'] = {'encoder':probe(features['encoder'], et, pairs, config),
                                    'global_final':probe(features['global_final'], ft, pairs, config)}
                    del features
                    runs = []
                    for _ in range(config['repeats']):
                        stats, arrays, _ = forward(rgb, fusion_rgb, decoder_rgb, setting)
                        runs.append(stats)
                    row.update(runs=runs, inference_seconds=statistics.median(r['seconds'] for r in runs),
                               peak_allocated_gib=max(r['peak_allocated_gib'] for r in runs))
                    if setting['condition']=='LL':
                        with np.load(source_folder(scene)/(setting['anchor_id']+'.npz'), allow_pickle=False) as old:
                            row['anchor_bitwise_equal'] = {k:bool(np.array_equal(v,old[k])) for k,v in arrays.items()}
                        assert all(row['anchor_bitwise_equal'].values()), 'No-op anchor differs from frozen original'
                    paired = [depth_on_common_grid(arrays['depth'][i], np.load(lookup[q]['depth_npy'], mmap_mode='r'), dt[i], 518)
                              for i,q in enumerate(setting['query_ids'])]
                    row['depth'] = depth_errors([p for p,g in paired], [g for p,g in paired])
                    np.savez_compressed(folder/(setting['id']+'.npz'), **arrays)
                    write_json(folder/(setting['id']+'.transforms.json'), dt)
                    row['chamfer'] = score({'record':row, 'source_folder':folder.relative_to(ROOT).as_posix(), 'role':'mechanism'},
                                           cache, info, truth, tree, chamfer_config)
                    del arrays
                except torch.cuda.OutOfMemoryError:
                    hook.encoder_rgb = hook.encoder_features = None
                    row['status'] = 'oom_under_declared_cap'
                row['wall_seconds'] = time.monotonic()-t
                with (folder/'results.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                done.add(setting['id'])
                print(json.dumps({'scene':scene, 'progress':f'{len(done)}/24', 'condition':row['condition'], 'seed':row['seed'],
                                  'status':row['status'], 'chamfer':row.get('chamfer',{}).get('overall')}), flush=True)
        hook.close()
        metadata.update(finished_at_utc=now(), wall_seconds=time.monotonic()-start, status='completed')
        write_json(OUT/f'{split}_session.json', metadata)


def status():
    config = read_json(CONFIG)
    for scene in config['development_scenes']+config['evaluation_scenes']:
        rows = read_completed(OUT/scene/'results.jsonl')
        print(scene, len(rows), dict(Counter(r['status'] for r in rows)))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare','check','run','status'])
    p.add_argument('--split', choices=['development','evaluation'], default='development')
    args = p.parse_args()
    if args.action=='run': run(args.split)
    else: globals()[args.action]()
