"""Post-hoc common-query Chamfer statistics, preserving all prior selections."""
from collections import defaultdict
from datetime import datetime
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.planning import make_plan, read_json, write_json
from vggt_budget.protocol import choose_fixed, expand_seed_aliases, native, select_policy
from evaluate_chamfer import DEST, LOCAL, digest, jsonl, verify_frozen

METRICS = ('overall', 'accuracy', 'completeness', 'correspondence_error', 'normalized_overall',
           'abs_rel', 'auc_30', 'inference_seconds')


def metric_proxy(rows):
    """Reuse frozen feasibility/tie rules; quality channel is explicitly Chamfer."""
    return [{**r, 'depth': {**r.get('depth', {}), 'abs_rel': r['overall']}} if r['status']=='ok' else r for r in rows]


def fields(row):
    return {k: row[k] for k in METRICS}


def summary(choices, scenes):
    groups, output = defaultdict(list), []
    for r in choices:
        groups[r['grid'], r['budget_seconds'], r['policy']].append(r)
    for (grid, budget, policy), rows in sorted(groups.items()):
        covered = [s for s in scenes if all(r['status']=='ok' for r in rows if r['scene']==s)]
        item = dict(grid=grid, budget_seconds=budget, policy=policy, covered_scenes=len(covered), total_scenes=len(scenes))
        for metric in METRICS:
            item[metric] = mean(mean(r[metric] for r in rows if r['scene']==s) for s in covered) if covered else None
        output.append(item)
    return output


def paired(choices, scenes, budgets):
    output = []
    for grid in ('original', 'expanded'):
        for b in budgets:
            for s in scenes:
                a = [r for r in choices if (r['grid'],r['budget_seconds'],r['scene'],r['policy'])==(grid,b,s,'more_views')]
                c = [r for r in choices if (r['grid'],r['budget_seconds'],r['scene'],r['policy'])==(grid,b,s,'more_pixels')]
                if len(a)==len(c)==3 and all(r['status']=='ok' for r in a+c):
                    output.append(dict(grid=grid, budget_seconds=b, scene=s,
                        more_views=mean(r['overall'] for r in a), more_pixels=mean(r['overall'] for r in c),
                        difference_pixels_minus_views=mean(r['overall'] for r in c)-mean(r['overall'] for r in a),
                        depth_difference_pixels_minus_views=mean(r['abs_rel'] for r in c)-mean(r['abs_rel'] for r in a)))
    return output


def curves(data, scenes):
    output = []
    for scene in scenes:
        groups = defaultdict(list)
        for r in data[scene]:
            groups[str(r['requested_views']),r['long_edge']].append(r)
        for (n, edge), rows in sorted(groups.items()):
            valid = all(r['status']=='ok' for r in rows)
            item = dict(scene=scene, requested_views=n, views=rows[0]['views'], long_edge=edge,
                        seed_slots=len(rows), unique_measurements=len({r['id'] for r in rows}),
                        all_slots_ok=valid, oom_slots=sum(r['status']=='oom_under_declared_cap' for r in rows))
            item.update({k: mean(r[k] for r in rows) if valid else None for k in METRICS})
            output.append(item)
    return output


def control_pairs(logical, scenes):
    output = []
    for scene in scenes:
        rows = logical[scene]
        for r in rows:
            if 'detail_long_edge' not in r or r['status']!='ok':
                continue
            n = next(x for x in rows if x['view_ids']==r['view_ids'] and x['long_edge']==518 and 'detail_long_edge' not in x)
            small = next(x for x in rows if x['view_ids']==r['view_ids'] and x['long_edge']==r['detail_long_edge'] and 'detail_long_edge' not in x)
            assert n['status']==small['status']=='ok'
            output.append(dict(scene=scene, seed=r['seed'], detail_long_edge=r['detail_long_edge'],
                native_id=n['id'], control_id=r['id'], small_id=small['id'],
                native_518=fields(n), low_detail_at_518=fields(r), native_small_canvas=fields(small),
                detail_effect=r['overall']-n['overall'], size_effect=r['overall']-small['overall'],
                depth_detail_effect=r['abs_rel']-n['abs_rel'], depth_size_effect=r['abs_rel']-small['abs_rel']))
    return output


def sensitivity(data, inputs, budgets, scenes):
    old_ids = {(x['record']['scene'], x['record']['id']) for x in inputs['rows'] if x['role']=='original'}
    ratios = [r['ratio'] for r in read_json(ROOT/'results/extension_v1/timing_anchors.json')]
    variants = [('repeat_min', 1., 'inference_seconds_min'), ('repeat_max',1.,'inference_seconds_max'),
                ('old_costs_times_min_anchor_ratio',min(ratios),'inference_seconds'),
                ('old_costs_times_max_anchor_ratio',max(ratios),'inference_seconds')]
    result = []
    for variant, factor, key in variants:
        altered = {s: [{**r, 'inference_seconds': r.get(key,r.get('inference_seconds',0))*(factor if (s,r['id']) in old_ids else 1.)}
                       for r in data[s]] for s in scenes}
        for b in budgets:
            delta = []
            for s in scenes:
                values = []
                for seed in (0,1,2):
                    a, sa = select_policy(altered[s], seed,b,'more_views',None)
                    c, sc = select_policy(altered[s], seed,b,'more_pixels',None)
                    if sa==sc=='ok':
                        values.append(c['overall']-a['overall'])
                if len(values)==3:
                    delta.append(mean(values))
            result.append(dict(variant=variant, budget_seconds=b, old_cost_factor=factor, common_scenes=len(delta),
                mean_difference=mean(delta) if delta else None, better_scenes=sum(d < -1e-10 for d in delta),
                tied_scenes=sum(abs(d)<=1e-10 for d in delta), worse_scenes=sum(d>1e-10 for d in delta)))
    return result


def save_csv(name, rows):
    with (DEST/(name+'.csv')).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(stats, count_curves, controls, scenes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'more_views':'#db6b1f','more_pixels':'#087e9c','fixed_chamfer':'#7161a8','oracle_chamfer':'#707b8d'}
    fig, axes = plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax, grid in zip(axes,('original','expanded')):
        for policy, color in colors.items():
            rows = sorted([r for r in stats if r['grid']==grid and r['policy']==policy], key=lambda r:r['budget_seconds'])
            ax.plot([r['budget_seconds'] for r in rows], [r['overall'] for r in rows], 'o-', color=color, label=policy.replace('_',' '))
        ax.set_title('Original: 4 / 8 / 12 / all' if grid=='original' else 'Expanded: + 16 / 24 / 32')
        ax.set_xlabel('Measured full-forward budget (s)')
        ax.set_ylabel('Common-query Chamfer (GT units), lower is better')
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    fig.suptitle('3D geometry after one joint similarity alignment | same six scenes')
    fig.tight_layout()
    fig.savefig(DEST/'budget_chamfer.png',dpi=180)
    fig.savefig(DEST/'budget_chamfer.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(2,3,figsize=(13,7.5))
    for ax, scene in zip(axes.flat,scenes):
        for edge, color in [(224,'#db6b1f'),(336,'#087e9c'),(518,'#7161a8')]:
            rows = sorted([r for r in count_curves if r['scene']==scene and r['long_edge']==edge and r['all_slots_ok']],key=lambda r:r['views'])
            ax.plot([r['views'] for r in rows],[r['overall'] for r in rows],'o-',color=color,label=f'R={edge}')
        ax.set_title(scene)
        ax.set_xlabel('Input images')
        ax.set_ylabel('Chamfer (GT units)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Fixed-size view-count curves | mean seed slots | OOM omitted')
    fig.tight_layout()
    fig.savefig(DEST/'view_count_chamfer.png',dpi=180)
    fig.savefig(DEST/'view_count_chamfer.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,4.8))
    for ax, key, title in zip(axes,('size_effect','detail_effect'),
                             ('Same detail: enlarge input to 518','Same 518 input: remove source detail')):
        for edge, offset, color in [(224,-.08,'#db6b1f'),(336,.08,'#087e9c')]:
            values = [mean(r[key] for r in controls if r['scene']==s and r['detail_long_edge']==edge) for s in scenes]
            ax.scatter([i+offset for i in range(len(scenes))],values,s=45,color=color,label=f'detail {edge}')
        ax.axhline(0,color='gray',linewidth=1)
        ax.set_xticks(range(len(scenes)),[s.replace('_','\n') for s in scenes],rotation=20,fontsize=9)
        ax.set_title(title)
        ax.set_ylabel('Change in Chamfer (GT units); negative is better')
        ax.grid(axis='y',alpha=.2)
        ax.legend()
    fig.suptitle('Matched four-view controls | joint 3D alignment | scene-level differences')
    fig.tight_layout()
    fig.savefig(DEST/'detail_chamfer.png',dpi=180)
    fig.savefig(DEST/'detail_chamfer.pdf')
    plt.close(fig)


def analyze():
    freeze, inputs = verify_frozen()
    metadata = read_json(LOCAL/'metadata.json')
    assert metadata['status']=='completed'
    measured = jsonl(LOCAL/'results.jsonl')
    assert len(measured)==len(inputs['rows'])==431
    lookup = {(r['scene'],r['id']):r for r in measured}
    assert len(lookup)==len(measured)
    augmented = {}
    for item in inputs['rows']:
        raw = item['record']
        r = {**raw, **lookup[raw['scene'],raw['id']]}
        if r['status']=='ok':
            r.update(abs_rel=raw['depth']['abs_rel'],auc_30=raw['pose_vggt']['auc_30'])
        augmented[raw['scene'],raw['id']] = r
    original, expanded, logical = {}, {}, {}
    ext_config = read_json(ROOT/'configs/extension_v1.json')
    for s, info in inputs['scenes'].items():
        old = [augmented[s,x['record']['id']] for x in inputs['rows'] if x['record']['scene']==s and x['role']=='original']
        new = [augmented[s,x['record']['id']] for x in inputs['rows'] if x['record']['scene']==s and x['role']=='extension']
        plan = read_json(ROOT/info['original_plan'])
        logical[s] = expand_seed_aliases(old,plan)
        original[s] = native(logical[s])
        combined = make_plan(plan['manifest'],{**ext_config,'view_counts':[4,8,12,16,24,32,'all']},check_files=False)
        expanded[s] = expand_seed_aliases(native(old)+new,combined)
    scenes, dev, budgets = freeze['evaluation_scenes'],freeze['development_scenes'],freeze['config']['time_budgets_seconds']
    fixed, choices = {}, []
    # Existing selections remain exactly the same, including the old depth oracle.
    for old in read_json(ROOT/'results/extension_v1/policy_choices.json'):
        r = {**old, 'policy': {'fixed':'fixed_depth','oracle':'oracle_depth'}.get(old['policy'],old['policy'])}
        if old['status']=='ok':
            r.update(fields(augmented[old['scene'],old['selected_id']]))
        choices.append(r)
    for grid, data in [('original',original),('expanded',expanded)]:
        fixed[grid] = choose_fixed(metric_proxy([r for s in dev for r in data[s]]),budgets)
        for b, f in fixed[grid].items():
            if f:
                f['development_overall'] = f.pop('development_abs_rel')
        for scene in scenes:
            proxy = metric_proxy(data[scene])
            for b in budgets:
                for seed in (0,1,2):
                    for policy in ('fixed','oracle'):
                        selected, status = select_policy(proxy,seed,b,policy,fixed[grid][str(b)])
                        item = dict(grid=grid,scene=scene,budget_seconds=b,seed=seed,policy=policy+'_chamfer',status=status)
                        if selected:
                            source = augmented[scene,selected['id']]
                            item.update(selected_id=source['id'],views=source['views'],requested_views=source['requested_views'],
                                        long_edge=source['long_edge'],**fields(source))
                        choices.append(item)
    candidates = [dict(grid=grid,scene=s,seed=seed,ids=[r['id'] for r in data[s]
                    if r['seed']==seed or r['requested_views']=='all'])
                  for grid,data in [('original',original),('expanded',expanded)]
                  for s in inputs['scenes'] for seed in (0,1,2)]
    write_json(DEST/'candidate_ids.json',candidates)
    stats, pairs = summary(choices,scenes),paired(choices,scenes,budgets)
    count_curves, controls = curves(expanded,scenes),control_pairs(logical,scenes)
    condition_means=[]
    for name,edge,key in [('native224',224,'native_small_canvas'),('native336',336,'native_small_canvas'),
                          ('native518',336,'native_518'),('detail224_input518',224,'low_detail_at_518'),
                          ('detail336_input518',336,'low_detail_at_518')]:
        condition_means.append({'condition':name,**{m:mean(mean(r[key][m] for r in controls
            if r['scene']==s and r['detail_long_edge']==edge) for s in scenes) for m in METRICS}})
    write_json(DEST/'detail_condition_means.json',condition_means)
    best_counts=[]
    for s in scenes:
        for edge in (224,336,518):
            valid=[r for r in count_curves if r['scene']==s and r['long_edge']==edge and r['all_slots_ok']]
            a=min((r for r in valid if r['requested_views'] not in ('16','24','32')),key=lambda r:r['overall'])
            b=min(valid,key=lambda r:r['overall'])
            best_counts.append(dict(scene=s,long_edge=edge,original_count=a['requested_views'],expanded_count=b['requested_views'],
                original_overall=a['overall'],expanded_overall=b['overall'],difference=b['overall']-a['overall']))
    write_json(DEST/'best_count_comparison.json',{'note':'Test-GT best count after averaging seed slots; descriptive only, not an online method or statistical significance test.','rows':best_counts})
    control_summary = []
    for edge in (224,336):
        for effect in ('size_effect','detail_effect'):
            vals = [mean(r[effect] for r in controls if r['scene']==s and r['detail_long_edge']==edge) for s in scenes]
            control_summary.append(dict(detail_long_edge=edge,contrast=effect,mean_difference=mean(vals),
                better_scenes=sum(v < -1e-10 for v in vals),tied_scenes=sum(abs(v)<=1e-10 for v in vals),worse_scenes=sum(v>1e-10 for v in vals)))
    write_json(DEST/'measurements.json',{'rows':measured,'note':'431 unique source records; 16 repeat anchors excluded; 37 original OOM statuses retained.'})
    for name,value in [('policy_choices',choices),('policy_summary',stats),('paired_scene_differences',pairs),
                       ('fixed_development_choices',fixed),('view_count_curves',count_curves),('detail_controls',controls),
                       ('detail_summary',control_summary),('timing_sensitivity',sensitivity(expanded,inputs,budgets,scenes))]:
        write_json(DEST/(name+'.json'),value)
    for name,value in [('policy_summary',stats),('view_count_curves',count_curves),('detail_summary',control_summary)]:
        save_csv(name,value)
    seconds = sum((datetime.fromisoformat(s['finished_at_utc'])-datetime.fromisoformat(s['started_at_utc'])).total_seconds() for s in metadata['sessions'])
    write_json(DEST/'execution_provenance.json',{'status':'completed','metadata':metadata,'raw_results_sha256':digest(LOCAL/'results.jsonl'),
        'cpu_session_seconds':seconds,'scored_predictions':sum(r['status']=='ok' for r in measured),
        'unchanged_old_policy_slots':1080,'new_metric_policy_slots':432,'no_gpu_inference':True,
        'units':'native ETH3D GT coordinate units; no scene-size normalization in primary Overall',
        'scope':freeze['scope']})
    plots(stats,count_curves,controls,scenes)
    report=['# Common-query 3D Chamfer evaluation','',
        'Post-hoc scoring of saved predictions; one joint Sim(3), fixed three-query GT masks. Native GT coordinate units, unsquared distances. Not full-scene surface evaluation.','',
        '| Grid | Budget (s) | Policy | Coverage | Overall ↓ | Accuracy ↓ | Completeness ↓ |',
        '| --- | ---: | --- | --- | ---: | ---: | ---: |']
    for r in stats:
        vals=['—' if r[k] is None else f'{r[k]:.6f}' for k in ('overall','accuracy','completeness')]
        report.append(f'| {r["grid"]} | {r["budget_seconds"]:g} | {r["policy"]} | {r["covered_scenes"]}/6 | '+ ' | '.join(vals)+' |')
    report += ['', '## Size-priority minus view-priority, paired by scene', '']
    for grid in ('original','expanded'):
        for b in budgets:
            ds=[r['difference_pixels_minus_views'] for r in pairs if r['grid']==grid and r['budget_seconds']==b]
            report.append(f'- {grid}, {b:g}s: mean Δ={mean(ds):+.6f}; better/tied/worse={sum(d < -1e-10 for d in ds)}/{sum(abs(d)<=1e-10 for d in ds)}/{sum(d>1e-10 for d in ds)}.')
    report += ['', '## Matched four-view controls', '']
    report += ['| Condition | Overall ↓ | Depth AbsRel ↓ | Camera AUC@30 ↑ |','| --- | ---: | ---: | ---: |']
    for r in condition_means:
        report.append(f'| {r["condition"]} | {r["overall"]:.6f} | {r["abs_rel"]:.6f} | {r["auc_30"]:.6f} |')
    report.append('')
    for r in control_summary:
        report.append(f'- Detail {r["detail_long_edge"]}, {r["contrast"]}: mean Δ={r["mean_difference"]:+.6f}; better/tied/worse={r["better_scenes"]}/{r["tied_scenes"]}/{r["worse_scenes"]}.')
    report += ['', 'Fixed_chamfer is development-selected; oracle_chamfer is a test-GT analysis bound. Fixed_depth/oracle_depth retain original selections. All comparisons use offline measured forward costs.','']
    (DEST/'report.md').write_text('\n'.join(report),encoding='utf-8')
    print(f'Analyzed {len(measured)} records; {len(choices)} policy slots; {len(controls)} logical detail pairs.',flush=True)


if __name__=='__main__':
    analyze()
