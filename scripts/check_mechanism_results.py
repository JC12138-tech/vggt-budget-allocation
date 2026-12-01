"""Portable audit of the published mechanism study; no weights/GPU/data needed."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results/mechanism_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)


def run():
    freeze=read(DEST/'freeze.json')
    config=freeze['config']
    assert config==read(ROOT/'configs/mechanism_v1.json')
    for name, expected in freeze['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_text(encoding='utf-8').encode()).hexdigest()==expected,name
    raw=(DEST/'all_records.jsonl').read_bytes()
    provenance=read(DEST/'provenance.json')
    assert hashlib.sha256(raw).hexdigest()==provenance['published_records_sha256']
    rows=[json.loads(line) for line in raw.decode().splitlines()]
    assert len(rows)==freeze['expected_runs']==192
    assert len({(r['scene'],r['id']) for r in rows})==192
    bykey={(r['scene'],r['condition'],r['seed']):r for r in rows}
    for scene, expected in freeze['plans_sha256'].items():
        plan=read(DEST/'plans'/f'{scene}.json')
        assert fingerprint(plan)==expected
        for s in plan['configurations']:
            r=bykey[scene,s['condition'],s['seed']]
            assert all(r[k]==v for k,v in s.items())
            assert r['status']=='ok'
            assert r['image_patch_tokens']==r['views']*(r['fusion']//14)**2
            assert r['total_aggregation_tokens']==r['views']*((r['fusion']//14)**2+5)
            assert r['chamfer']['points']>0
            close(r['chamfer']['overall'],(r['chamfer']['accuracy']+r['chamfer']['completeness'])/2)
            close(r['inference_seconds'],statistics.median(x['seconds'] for x in r['runs']))
            assert len(r['runs'])==3 and r['peak_allocated_gib']<=6.25
            if r['condition']=='LL': assert all(r['anchor_bitwise_equal'].values())
        for seed in config['seeds']:
            small,large=bykey[scene,'more_views',seed],bykey[scene,'native_HH',seed]
            assert small['view_ids'][:4]==large['view_ids']
            assert small['image_patch_tokens']==large['image_patch_tokens']==5184
            q=bykey[scene,'LL',seed]['query_ids']
            assert all(bykey[scene,c['condition'],seed]['query_ids']==q for c in config['conditions'])
    def csv_rows(name):
        with (DEST/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
    means=csv_rows('scene_means.csv')
    for r in means:
        group=[bykey[r['scene'],r['condition'],s] for s in config['seeds']]
        close(r['chamfer'],statistics.mean(x['chamfer']['overall'] for x in group))
        close(r['normalized_chamfer'],statistics.mean(x['chamfer']['normalized_overall'] for x in group))
    lookup={(r['scene'],r['condition']):r for r in means}
    for r in csv_rows('condition_summary.csv'):
        group=[x for x in means if x['split']==r['split'] and x['condition']==r['condition']]
        close(r['chamfer'],statistics.mean(float(x['chamfer']) for x in group))
    pairs=csv_rows('paired_scene_contrasts.csv')
    for r in pairs:
        a,b=lookup[r['scene'],r['treatment']],lookup[r['scene'],r['reference']]
        close(r['chamfer_difference'],float(a['chamfer'])-float(b['chamfer']))
    for r in csv_rows('contrast_summary.csv'):
        d=[float(x['chamfer_difference']) for x in pairs if x['split']=='evaluation' and x['contrast']==r['contrast']]
        close(r['mean_difference'],statistics.mean(d))
        assert int(r['improved_scenes'])==sum(x<0 for x in d)
    controls=read(DEST/'control_checks.json')
    assert len(controls['anchors'])==len(controls['decoder_only_camera_checks'])==24
    old={(r['scene'],r['id']):r for r in read(ROOT/'results/chamfer_v1/measurements.json')['rows']}
    for r in controls['anchors']:
        assert all(r['arrays_bitwise_equal'].values())
        current=bykey[r['scene'],'LL',r['seed']]
        close(current['chamfer']['overall'],old[r['scene'],r['prior_id']]['overall'])
        close(r['chamfer_difference'],0)
    assert all(r['extrinsics_bitwise_equal'] and r['intrinsics_scaling_max_abs_error']<1e-3
               for r in controls['decoder_only_camera_checks'])
    for r in read(DEST/'probe_mask_summary.json'):
        path=DEST/'probe_masks'/f'{r["scene"]}.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['pairs_sha256']
        assert 0<r['uniform_candidate_chance']<=1 and r['pairs']>0
    print('Mechanism publication audit passed: 192 successful runs, 24 exact anchors, 9 paired contrasts.')


if __name__=='__main__':run()
