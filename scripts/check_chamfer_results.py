"""Independent publication audit using only shared JSON and the standard library."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'results/chamfer_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def close(a,b):
    assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)


def main():
    freeze, inputs = read(DEST/'freeze.json'),read(DEST/'inputs.json')
    assert hashlib.sha256((DEST/'inputs.json').read_bytes()).hexdigest()==freeze['inputs_sha256']
    for name, expected in freeze['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_text(encoding='utf-8').encode()).hexdigest()==expected,name
    records = read(DEST/'measurements.json')['rows']
    scores = {(r['scene'],r['id']):r for r in records}
    sources = {(x['record']['scene'],x['record']['id']):x['record'] for x in inputs['rows']}
    assert len(records)==len(scores)==len(sources)==431
    assert Counter(r['status'] for r in records)=={'ok':394,'oom_under_declared_cap':37}
    provenance = read(DEST/'execution_provenance.json')
    raw=''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records)
    assert hashlib.sha256(raw.encode()).hexdigest()==provenance['raw_results_sha256']
    # Source values must match the already-published old and supplemental records.
    previous = read(ROOT/'results/formal_v1/measurements.json')['rows']
    previous += read(ROOT/'results/preflight_20261129/development_measurements.json')['rows']
    extension=read(ROOT/'results/extension_v1/measurements.json')
    previous += [r for r in extension['rows'] if r['id'] in extension['row_roles'][r['scene']]['extension_ids']]
    assert len(previous)==431
    assert all(sources[r['scene'],r['id']]==r for r in previous)
    for key,r in scores.items():
        assert r['status']==sources[key]['status']
        if r['status']!='ok':
            assert 'overall' not in r
            continue
        counts=[q['valid_points'] for q in inputs['scenes'][r['scene']]['queries']]
        assert [q['points'] for q in r['queries']]==counts and r['points']==sum(counts)
        close(r['overall'],(r['accuracy']+r['completeness'])/2)
        close(r['normalized_overall'],r['overall']/r['gt_rms_radius'])
        close(r['depth_abs_rel_reconstructed'],sources[key]['depth']['abs_rel'])
        close(r['alignment']['det_rotation'],1)
        assert r['alignment']['scale']>0
        for metric in ('accuracy','completeness','correspondence_error'):
            assert math.isfinite(r[metric]) and r[metric]>=0
            close(r[metric],sum(q[metric]*q['points'] for q in r['queries'])/r['points'])
        for name in ('prediction_sha256','transforms_sha256'):
            assert len(r[name])==64
    candidates=read(DEST/'candidate_ids.json')
    candidate_lookup={(r['grid'],r['scene'],r['seed']):r['ids'] for r in candidates}
    assert len(candidates)==len(candidate_lookup)==48
    for r in candidates:
        assert len(set(r['ids']))==len(r['ids'])
        for rid in r['ids']:
            source=sources[r['scene'],rid]
            assert 'detail_long_edge' not in source
            if r['grid']=='original':
                assert source['requested_views'] not in (16,24,32)
    fixed=read(DEST/'fixed_development_choices.json')
    # Independently choose the fixed setting using development scene/seed means.
    for grid in ('original','expanded'):
        for b in freeze['config']['time_budgets_seconds']:
            groups=defaultdict(list)
            for s in freeze['development_scenes']:
                for seed in (0,1,2):
                    for rid in candidate_lookup[grid,s,seed]:
                        r=sources[s,rid]
                        groups[str(r['requested_views']),r['long_edge']].append((s,rid))
            eligible=[]
            for (n,edge),keys in groups.items():
                if {s for s,rid in keys}!=set(freeze['development_scenes']):
                    continue
                if any(sources[k]['status']!='ok' or sources[k]['inference_seconds']>b for k in keys):
                    continue
                cost=max(sources[k]['inference_seconds'] for k in keys)
                value=mean(mean(scores[s,rid]['overall'] for ss,rid in keys if ss==s) for s in freeze['development_scenes'])
                eligible.append((value,cost,edge,n))
            f=fixed[grid][str(b)]
            if not eligible:
                assert f is None
            else:
                value,cost,edge,n=min(eligible)
                assert str(f['requested_views'])==n and f['long_edge']==edge
                close(f['development_overall'],value)
    choices=read(DEST/'policy_choices.json')
    lookup={(r['grid'],r['scene'],r['budget_seconds'],r['seed'],r['policy']):r for r in choices}
    assert len(choices)==len(lookup)==1512
    for old in read(ROOT/'results/extension_v1/policy_choices.json'):
        policy={'fixed':'fixed_depth','oracle':'oracle_depth'}.get(old['policy'],old['policy'])
        r=lookup[old['grid'],old['scene'],old['budget_seconds'],old['seed'],policy]
        assert r['status']==old['status'] and r.get('selected_id')==old.get('selected_id')
    for r in choices:
        if r['status']!='ok':
            continue
        key=r['scene'],r['selected_id']
        assert r['selected_id'] in candidate_lookup[r['grid'],r['scene'],r['seed']]
        assert sources[key]['status']=='ok' and sources[key]['inference_seconds']<=r['budget_seconds']
        for k in ('overall','accuracy','completeness','correspondence_error','normalized_overall'):
            close(r[k],scores[key][k])
        close(r['abs_rel'],sources[key]['depth']['abs_rel'])
        if r['policy']=='oracle_chamfer':
            eligible=[(r['scene'],rid) for rid in candidate_lookup[r['grid'],r['scene'],r['seed']]]
            eligible=[k for k in eligible if sources[k]['status']=='ok' and sources[k]['inference_seconds']<=r['budget_seconds']]
            expected=min(eligible,key=lambda k:(scores[k]['overall'],sources[k]['inference_seconds'],k[1]))
            assert key==expected
        if r['policy']=='fixed_chamfer':
            f=fixed[r['grid']][str(r['budget_seconds'])]
            assert sources[key]['requested_views']==f['requested_views'] and sources[key]['long_edge']==f['long_edge']
    for summary in read(DEST/'policy_summary.json'):
        rows=[r for r in choices if (r['grid'],r['budget_seconds'],r['policy'])==(summary['grid'],summary['budget_seconds'],summary['policy'])]
        assert len(rows)==18
        covered=[s for s in freeze['evaluation_scenes'] if all(r['status']=='ok' for r in rows if r['scene']==s)]
        assert summary['covered_scenes']==len(covered)
        if covered:
            for metric in ('overall','accuracy','completeness','correspondence_error','normalized_overall','abs_rel','auc_30','inference_seconds'):
                close(summary[metric],mean(mean(r[metric] for r in rows if r['scene']==s) for s in covered))
    controls=read(DEST/'detail_controls.json')
    assert len(controls)==36
    for r in controls:
        a,c,s=[sources[r['scene'],r[k]] for k in ('native_id','control_id','small_id')]
        assert a['view_ids']==c['view_ids']==s['view_ids'] and c['views']==4
        close(r['detail_effect'],scores[r['scene'],c['id']]['overall']-scores[r['scene'],a['id']]['overall'])
        close(r['size_effect'],scores[r['scene'],c['id']]['overall']-scores[r['scene'],s['id']]['overall'])
    for r in read(DEST/'detail_summary.json'):
        values=[mean(c[r['contrast']] for c in controls if c['scene']==s and c['detail_long_edge']==r['detail_long_edge'])
                for s in freeze['evaluation_scenes']]
        close(r['mean_difference'],mean(values))
        assert r['better_scenes']==sum(v < -1e-10 for v in values)
        assert r['worse_scenes']==sum(v > 1e-10 for v in values)
    conditions={'native224':(224,'native_small_canvas'),'native336':(336,'native_small_canvas'),
                'native518':(336,'native_518'),'detail224_input518':(224,'low_detail_at_518'),
                'detail336_input518':(336,'low_detail_at_518')}
    for r in read(DEST/'detail_condition_means.json'):
        edge,key=conditions[r['condition']]
        for metric in ('overall','abs_rel','auc_30'):
            close(r[metric],mean(mean(c[key][metric] for c in controls if c['scene']==s and c['detail_long_edge']==edge)
                                for s in freeze['evaluation_scenes']))
    print('Chamfer publication PASS: 431 records (394 scored / 37 OOM), fixed masks, raw hash, 1080 unchanged choices, 432 new metric choices, dev selection and 36 controls.')


if __name__=='__main__':
    main()
