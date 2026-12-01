"""Portable independent audit of shared inputs, patch budgets and reported gains."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results/common_start_v1'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12),(a,b)

def main():
    frozen=read(DEST/'freeze.json');summary=read(DEST/'summary.json');audit=read(DEST/'validation.json')
    assert frozen['config']==read(ROOT/'configs/common_start_v1.json')
    for p,h in frozen['source_sha256'].items():
        assert hashlib.sha256((ROOT/p).read_text(encoding='utf-8').encode()).hexdigest()==h,p
    assert sha(DEST/'summary.json')==audit['summary_sha256']
    assert sha(DEST/'all_records.jsonl')==audit['published_records_sha256']
    rows=[json.loads(x) for x in (DEST/'all_records.jsonl').read_text().splitlines()]
    assert len(rows)==len({(r['scene'],r['id']) for r in rows})==114
    config=frozen['config'];scenes=config['evaluation_scenes']
    lookup={(r['scene'],r['condition'],r['seed']):r for r in rows}
    for scene in frozen['plans_sha256']:
        plan=read(DEST/'plans'/f'{scene}.json')
        assert hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()==frozen['plans_sha256'][scene]
        for c in plan['configurations']:
            r=lookup[scene,c['condition'],c['seed']]
            assert all(c[k]==r[k] for k in c)
            assert r['status']=='ok' and len(r['runs'])==5
            close(r['inference_seconds'],median(x['seconds'] for x in r['runs']))
            close(r['chamfer']['overall'],(r['chamfer']['accuracy']+r['chamfer']['completeness'])/2)
            close(r['chamfer']['normalized_overall'],r['chamfer']['overall']/r['chamfer']['gt_rms_radius'])
            assert r['image_patch_tokens']==r['views']*(r['long_edge']//14)**2
            assert r['total_aggregation_tokens']==r['image_patch_tokens']+5*r['views']
        for seed in plan['config']['seeds']:
            for n in (4,8):
                b,i,r=(lookup[scene,a+str(n),seed] for a in ('base','images','resolution'))
                assert b['view_ids']==r['view_ids']==i['view_ids'][:n]
                assert b['view_ids'][:3]==i['query_ids']==r['query_ids']
                assert i['long_edge']==b['long_edge']==336 and r['long_edge']==504
                assert i['image_patch_tokens']-b['image_patch_tokens']==r['image_patch_tokens']-b['image_patch_tokens']==n*720
    for s in summary['starts']:
        n=s['baseline'];measure={}
        for prefix,arm in [('base','baseline'),('images','images'),('resolution','resolution')]:
            scene_errors=[];scene_times=[];scene_normalized=[]
            for scene in scenes:
                subset=[lookup[scene,prefix+str(n),seed] for seed in (0,1,2)]
                scene_errors.append(mean(r['chamfer']['overall'] for r in subset))
                scene_times.append(mean(r['inference_seconds'] for r in subset))
                scene_normalized.append(mean(r['chamfer']['normalized_overall'] for r in subset))
            measure[arm]=(scene_errors,scene_times,scene_normalized)
            close(s['conditions'][arm]['chamfer'],mean(scene_errors))
            close(s['conditions'][arm]['seconds'],mean(scene_times))
        for arm in ('images','resolution'):
            close(s[arm+'_reduction_percent'],100*(1-mean(measure[arm][0])/mean(measure['baseline'][0])))
            close(s[arm+'_normalized_reduction_percent'],100*(1-mean(measure[arm][2])/mean(measure['baseline'][2])))
        assert s['resolution_lower_error_scenes']==sum(a<b for a,b in zip(measure['resolution'][0],measure['images'][0]))
        close(s['runtime_ratio_resolution_over_images'],mean(measure['resolution'][1])/mean(measure['images'][1]))
    assert audit['baseline_anchors_bitwise_equal']==38
    assert all(all(a['arrays_bitwise_equal'].values()) for a in audit['all_anchors'])
    print('PASS: 114 fresh settings; nested paired inputs; equal added patch tokens; 38 exact anchors; errors, gains and timing recomputed.')

if __name__=='__main__': main()
