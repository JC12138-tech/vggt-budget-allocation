"""Fresh common-baseline rerun using the unchanged frozen inference/evaluator."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.planning import read_json, write_json, fingerprint, validate_manifest
from vggt_budget.inference import read_completed, run_plan, experiment_lock
from extend_budget import verify_original, source_folder
from evaluate_chamfer import verify_frozen, source_digest, digest, score

OUT = ROOT/'outputs/common_start_v1'
DEST = ROOT/'results/common_start_v1'
CONFIG = ROOT/'configs/common_start_v1.json'
FROZEN = ['configs/common_start_v1.json', 'docs/COMMON_START_PROTOCOL.md', 'scripts/run_common_start.py']

def now():
    return datetime.now(timezone.utc).isoformat()

def validate_pairing(plan):
    settings = plan['configurations']
    for seed in plan['config']['seeds']:
        for base in (4, 8):
            byarm = {s['arm']:s for s in settings if s['seed']==seed and s['baseline']==base}
            b, n, r = (byarm[a] for a in ('baseline','images','resolution'))
            assert b['view_ids']==r['view_ids']==n['view_ids'][:base]
            assert b['long_edge']==n['long_edge']==336 and r['long_edge']==504
            assert n['image_patch_tokens']==r['image_patch_tokens']==b['image_patch_tokens']*9//4
            assert all(len(s['view_ids'])==s['views'] and s['view_ids'][:3]==s['query_ids'] for s in byarm.values())

def prepare():
    if (DEST/'freeze.json').exists():
        check()
        return
    original = verify_original()
    verify_frozen()
    config = read_json(CONFIG)
    plans = {}
    for scene in config['development_scenes']+config['evaluation_scenes']:
        manifest = validate_manifest(read_json(source_folder(scene)/'plan.json')['manifest'])
        seeds = config['development_seeds'] if scene in config['development_scenes'] else config['seeds']
        runconfig = {**read_json(ROOT/'configs/formal_v1.json'), 'name':'common_start_v1',
                     'long_edges':[336,504], 'view_counts':[4,8,9,18], 'seeds':seeds,
                     'time_budgets_seconds':[], 'warmups':config['warmups'], 'repeats':config['repeats'],
                     'execution_order_seed':config['execution_order_seed']}
        runconfig.pop('detail_controls')
        settings=[]
        for seed in seeds:
            context=sorted(v['id'] for v in manifest['views'] if v['id'] not in manifest['query_ids'])
            random.Random(seed).shuffle(context)
            for condition in config['conditions']:
                n, edge=condition['views'],condition['long_edge']
                assert n<=len(manifest['views'])
                s={**condition,'seed':seed,'view_ids':manifest['query_ids']+context[:n-3],
                   'query_ids':manifest['query_ids'],'requested_views':n,
                   'image_patch_tokens':n*(edge//14)**2,'total_aggregation_tokens':n*((edge//14)**2+5)}
                s['id']=fingerprint(s)[:12]
                settings.append(s)
        random.Random(f"{config['execution_order_seed']}:{scene}").shuffle(settings)
        plan={'schema_version':1,'scene':scene,'manifest':manifest,'manifest_sha256':fingerprint(manifest),
              'config':runconfig,'config_sha256':fingerprint(runconfig),'configurations':settings,'skipped':[]}
        validate_pairing(plan)
        write_json(OUT/'plans'/f'{scene}.json',plan)
        write_json(DEST/'plans'/f'{scene}.json',plan)
        plans[scene]=fingerprint(plan)
    write_json(DEST/'freeze.json',{'created_at_utc':now(),'status_at_freeze':'new inference NOT STARTED',
        'config':config,'source_sha256':{s:source_digest(ROOT/s) for s in FROZEN},'plans_sha256':plans,
        'expected_runs':114,'expected_evaluation_runs':108,'gpu':original['gpu'],
        'original_freeze_sha256':digest(ROOT/'results/preflight_20261129/freeze.json'),
        'chamfer_freeze_sha256':digest(ROOT/'results/chamfer_v1/freeze.json'),
        'scope':'post-hoc paired inference experiment on previously examined scenes'})
    print('Frozen: 6 development + 108 fresh evaluation settings.',flush=True)

def check():
    verify_original()
    verify_frozen()
    f=read_json(DEST/'freeze.json')
    for s,h in f['source_sha256'].items():
        assert source_digest(ROOT/s)==h, f'Frozen source changed: {s}'
    for scene,h in f['plans_sha256'].items():
        plan=read_json(OUT/'plans'/f'{scene}.json')
        assert fingerprint(plan)==h==fingerprint(read_json(DEST/'plans'/f'{scene}.json'))
        validate_pairing(plan)
    assert digest(ROOT/'results/chamfer_v1/freeze.json')==f['chamfer_freeze_sha256']
    assert digest(ROOT/'results/preflight_20261129/freeze.json')==f['original_freeze_sha256']
    return f

def run_scene(scene):
    f=check()
    assert scene in f['plans_sha256']
    if scene in f['config']['evaluation_scenes']:
        for dev in f['config']['development_scenes']:
            audit=read_json(OUT/dev/'scoring_validation.json')
            assert audit['completed']==6 and audit['all_ok']
    plan=read_json(OUT/'plans'/f'{scene}.json')
    folder=OUT/scene
    run_plan(plan, folder, resume=True)
    rows=read_completed(folder/'results.jsonl')
    assert len(rows)==len(plan['configurations']) and all(r['status']=='ok' for r in rows)
    old=read_completed(source_folder(scene)/'results.jsonl')
    anchors=[]
    for r in rows:
        if r['arm']!='baseline': continue
        anchor=next(x for x in old if x['view_ids']==r['view_ids'] and x['long_edge']==336 and 'detail_long_edge' not in x)
        with np.load(folder/(r['id']+'.npz')) as a, np.load(source_folder(scene)/(anchor['id']+'.npz')) as b:
            same={key:bool(np.array_equal(a[key],b[key])) for key in a.files}
        assert all(same.values()),'Baseline rerun differs from original arrays'
        anchors.append({'id':r['id'],'prior_id':anchor['id'],'arrays_bitwise_equal':same})
    from scipy.spatial import cKDTree
    info=read_json(ROOT/'results/chamfer_v1/inputs.json')['scenes'][scene]
    with np.load(ROOT/info['cache_file']) as a:
        cache={k:a[k] for k in a.files}
    truth=np.concatenate([cache[f'q{i}_points'] for i in range(3)])
    tree=cKDTree(truth)
    scored=read_completed(folder/'scored.jsonl',repair_tail=True)
    done={r['id'] for r in scored}
    old_scores={r['id']:r for r in read_json(ROOT/'results/chamfer_v1/measurements.json')['rows'] if r['scene']==scene}
    for r in rows:
        if r['id'] in done: continue
        s=score({'record':r,'source_folder':folder.relative_to(ROOT).as_posix(),'role':'common_start'},
                cache,info,truth,tree,read_json(ROOT/'configs/chamfer_v1.json'))
        if r['arm']=='baseline':
            anchor=next(a for a in anchors if a['id']==r['id'])
            assert abs(s['overall']-old_scores[anchor['prior_id']]['overall'])<1e-12
        full={**r,'chamfer':s}
        with (folder/'scored.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(full,allow_nan=False)+'\n')
        scored.append(full)
        print(json.dumps({'scene':scene,'scored':len(scored),'condition':r['condition'],'seed':r['seed'],
                          'chamfer':s['overall'],'seconds':r['inference_seconds']}),flush=True)
    assert len(scored)==len(rows)
    write_json(folder/'scoring_validation.json',{'completed':len(scored),'all_ok':True,'anchors':anchors,
        'raw_sha256':digest(folder/'results.jsonl'),'scored_sha256':digest(folder/'scored.jsonl')})

def run_all():
    with experiment_lock(OUT):
        prepare()
        f=check()
        for scene in f['config']['development_scenes']+f['config']['evaluation_scenes']:
            subprocess.run([sys.executable,__file__,'scene','--scene',scene],check=True)
        write_json(DEST/'execution.json',{'completed_at_utc':now(),'status':'completed','fresh_settings':114,
            'scene_validation':{s:read_json(OUT/s/'scoring_validation.json') for s in f['plans_sha256']}})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','check','scene','all'])
    p.add_argument('--scene')
    a=p.parse_args()
    if a.action=='scene': run_scene(a.scene)
    elif a.action=='all': run_all()
    else: globals()[a.action]()
