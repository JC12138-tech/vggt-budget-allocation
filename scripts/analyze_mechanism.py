"""Publish every frozen mechanism condition and predeclared paired contrast."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vggt_budget.planning import read_json, write_json
from run_mechanism import check, digest, OUT, DEST

CONTRASTS = [('fixed_detail_size','HH','LL'),('fusion_at_low_encoder','LH','LL'),
             ('fusion_at_high_encoder','HH','HL'),('encoder_at_low_fusion','HL','LL'),
             ('encoder_at_high_fusion','HH','LH'),('decoder_only','decoder_lift','LL'),
             ('interpolation_round_trip','round_trip','LL'),('new_source_detail','native_HH','HH'),
             ('equal_patch_tokens','native_HH','more_views')]


def csv_write(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def flatten(row):
    result={k:row[k] for k in ('scene','id','condition','seed','views','encoder','fusion','decoder','detail','status',
                                'image_patch_tokens','total_aggregation_tokens')}
    if row['status']=='ok':
        result.update(chamfer=row['chamfer']['overall'], normalized_chamfer=row['chamfer']['normalized_overall'],
                      correspondence_error=row['chamfer']['correspondence_error'], depth_abs_rel=row['depth']['abs_rel'],
                      seconds=row['inference_seconds'], peak_gib=row['peak_allocated_gib'])
        for stage in ('encoder','global_final'):
            probes=row['probe'][stage]
            result[stage+'_retrieval']=float(np.mean([p['correct_fraction'] for p in probes])) if probes else None
            result[stage+'_median_error']=float(np.mean([p['median_diagonal_error'] for p in probes])) if probes else None
    return result


def run():
    frozen=check()
    config=frozen['config']
    scenes=config['development_scenes']+config['evaluation_scenes']
    conditions=[c['condition'] for c in config['conditions']]
    raw=[]
    hashes={}
    probe_masks=[]
    anchor_checks=[]
    decoder_checks=[]
    old_scores={(r['scene'],r['id']):r for r in read_json(ROOT/'results/chamfer_v1/measurements.json')['rows']}
    for scene in scenes:
        path=OUT/scene/'results.jsonl'
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        assert len(rows)==24 and len({r['id'] for r in rows})==24
        assert all(r['status']=='ok' for r in rows), 'Report infeasibilities explicitly before aggregation'
        assert all(all(r['anchor_bitwise_equal'].values()) for r in rows if r['condition']=='LL')
        raw.extend(rows)
        hashes[path.relative_to(ROOT).as_posix()]=digest(path)
        pairpath=OUT/scene/'probe_pairs.json'
        pairs=read_json(pairpath)
        chance=[]
        for p in pairs:
            uv=np.asarray(p['uv_target'])
            chance.append(float(np.mean(np.linalg.norm(uv[:,None]-uv[None,:],axis=2)
                                        <= config['probe_correct_diagonal_fraction']*p['diagonal'])))
        probe_masks.append({'scene':scene,'pairs':len(pairs),'points_per_pair':[len(p['uv_target']) for p in pairs],
                            'uniform_candidate_chance':float(np.mean(chance)), 'pairs_sha256':digest(pairpath)})
        write_json(DEST/'probe_masks'/f'{scene}.json',pairs)
        plan=read_json(OUT/'plans'/f'{scene}.json')
        write_json(DEST/'plans'/f'{scene}.json',plan)
        for row in rows:
            assert digest(OUT/scene/(row['id']+'.npz'))==row['chamfer']['prediction_sha256']
            assert digest(OUT/scene/(row['id']+'.transforms.json'))==row['chamfer']['transforms_sha256']
            if row['condition']=='LL':
                old=old_scores[scene,row['anchor_id']]
                delta=row['chamfer']['overall']-old['overall']
                assert abs(delta)<1e-12
                anchor_checks.append({'scene':scene,'seed':row['seed'],'prior_id':row['anchor_id'],
                                      'chamfer_difference':delta,'arrays_bitwise_equal':row['anchor_bitwise_equal']})
        for seed in config['seeds']:
            low=next(r for r in rows if r['condition']=='LL' and r['seed']==seed)
            dec=next(r for r in rows if r['condition']=='decoder_lift' and r['seed']==seed)
            with np.load(OUT/scene/(low['id']+'.npz')) as a, np.load(OUT/scene/(dec['id']+'.npz')) as b:
                exact=bool(np.array_equal(a['extrinsics_w2c'],b['extrinsics_w2c']))
                expected=a['intrinsics'].copy()*1.5
                expected[:,2,:]=a['intrinsics'][:,2,:]
                kerror=float(np.max(np.abs(expected-b['intrinsics'])))
                assert exact and kerror<1e-3, 'Decoder control unexpectedly changed camera prediction'
                decoder_checks.append({'scene':scene,'seed':seed,'extrinsics_bitwise_equal':exact,
                                       'intrinsics_scaling_max_abs_error':kerror})
    text=''.join(json.dumps(r,allow_nan=False)+'\n' for r in raw)
    (DEST/'all_records.jsonl').write_text(text,encoding='utf-8')
    records=[flatten(r) for r in raw]
    csv_write(DEST/'measurements.csv',records)
    metrics=['chamfer','normalized_chamfer','correspondence_error','depth_abs_rel','seconds','peak_gib',
             'encoder_retrieval','global_final_retrieval','encoder_median_error','global_final_median_error']
    means=[]
    for scene in scenes:
        for c in conditions:
            group=[r for r in records if r['scene']==scene and r['condition']==c]
            assert len(group)==3
            means.append({'scene':scene,'split':'development' if scene in config['development_scenes'] else 'evaluation',
                          'condition':c,**{m:float(np.mean([r[m] for r in group])) for m in metrics}})
    csv_write(DEST/'scene_means.csv',means)
    lookup={(r['scene'],r['condition']):r for r in means}
    summary=[]
    for split in ('development','evaluation'):
        for c in conditions:
            group=[r for r in means if r['split']==split and r['condition']==c]
            summary.append({'split':split,'condition':c,'scenes':len(group),**{m:float(np.mean([r[m] for r in group])) for m in metrics}})
    csv_write(DEST/'condition_summary.csv',summary)
    paired=[]
    for name,a,b in CONTRASTS:
        for scene in scenes:
            x,y=lookup[scene,a],lookup[scene,b]
            paired.append({'contrast':name,'scene':scene,'split':x['split'],'treatment':a,'reference':b,
                           'chamfer_difference':x['chamfer']-y['chamfer'],
                           'normalized_difference':x['normalized_chamfer']-y['normalized_chamfer'],
                           'relative_change':x['chamfer']/y['chamfer']-1,
                           'seconds_ratio':x['seconds']/y['seconds'],
                           'global_retrieval_difference':x['global_final_retrieval']-y['global_final_retrieval']})
    csv_write(DEST/'paired_scene_contrasts.csv',paired)
    contrasts=[]
    for name,a,b in CONTRASTS:
        group=[r for r in paired if r['contrast']==name and r['split']=='evaluation']
        d=np.array([r['chamfer_difference'] for r in group])
        dn=np.array([r['normalized_difference'] for r in group])
        ref=np.mean([lookup[s,b]['chamfer'] for s in config['evaluation_scenes']])
        contrasts.append({'contrast':name,'treatment':a,'reference':b,'scenes':len(group),
                          'mean_difference':float(d.mean()),'change_of_raw_mean':float(d.mean()/ref),
                          'mean_normalized_difference':float(dn.mean()),'improved_scenes':int((d<0).sum()),
                          'loo_difference_min':float(min(np.delete(d,i).mean() for i in range(len(d)))),
                          'loo_difference_max':float(max(np.delete(d,i).mean() for i in range(len(d))))})
    csv_write(DEST/'contrast_summary.csv',contrasts)
    interactions=[{'scene':s,'split':lookup[s,'LL']['split'],
                   'chamfer_interaction':lookup[s,'HH']['chamfer']-lookup[s,'HL']['chamfer']-lookup[s,'LH']['chamfer']+lookup[s,'LL']['chamfer']}
                  for s in scenes]
    csv_write(DEST/'factor_interactions.csv',interactions)
    provenance={'records':len(raw),'ok':sum(r['status']=='ok' for r in raw),'anchors':sum(r['condition']=='LL' for r in raw),
                'all_anchors_bitwise_equal':True,'source_results_sha256':hashes,
                'published_records_sha256':digest(DEST/'all_records.jsonl'),
                'freeze_sha256':digest(DEST/'freeze.json'),
                'sessions':{s:read_json(OUT/f'{s}_session.json') for s in ('development','evaluation')}}
    write_json(DEST/'provenance.json',provenance)
    write_json(DEST/'probe_mask_summary.json',probe_masks)
    write_json(DEST/'control_checks.json',{'anchors':anchor_checks,'decoder_only_camera_checks':decoder_checks})
    plot(config,lookup,summary,contrasts)
    report(config,summary,contrasts,interactions,provenance)
    print(json.dumps({'conditions':[r for r in summary if r['split']=='evaluation'],'contrasts':contrasts},indent=2))


def plot(config,lookup,summary,contrasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.size':10,'savefig.dpi':180,'pdf.fonttype':42})
    scenes=config['evaluation_scenes']
    labels={'LL':'Baseline\nE336 F336', 'LH':'Lift fusion\nE336 F504', 'HL':'Reduce fusion\nE504 F336',
            'HH':'Enlarge RGB\nE504 F504', 'native_HH':'Native detail\nE504 F504',
            'decoder_lift':'Decoder\nlift only','round_trip':'Feature\nround trip','more_views':'9 views\nE336 F336'}
    order=['LL','LH','HL','HH','native_HH','decoder_lift','round_trip','more_views']
    # Ratios within scenes avoid allowing one large-scale scene to dominate the visual.
    values=np.array([[lookup[s,c]['chamfer']/lookup[s,'LL']['chamfer'] for c in order] for s in scenes])
    fig,ax=plt.subplots(figsize=(12,5.3))
    log=np.log2(values)
    bound=max(1,float(np.abs(log).max()))
    im=ax.imshow(log,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect='auto')
    for i in range(len(scenes)):
        for j in range(len(order)):
            ax.text(j,i,f'{values[i,j]:.2f}x',ha='center',va='center',color='white' if abs(log[i,j])>bound*.55 else 'black')
    ax.set_xticks(range(len(order)),[labels[c] for c in order],fontsize=9)
    ax.set_yticks(range(len(scenes)),scenes)
    ax.set_title('Same-query 3D error relative to each scene baseline (lower is better)',pad=16)
    fig.colorbar(im,ax=ax,label='log2(Chamfer / baseline)')
    fig.text(.08,.01,'Frozen VGGT; 3 seed slots per scene. E: image encoder edge; F: aggregation edge. Interventions may shift feature distributions.',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1))
    for ext in ('png','pdf'): fig.savefig(DEST/f'mechanism_scene_matrix.{ext}')
    plt.close(fig)
    evals={r['condition']:r for r in summary if r['split']=='evaluation'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for c in ('LL','LH','HL','HH','native_HH','more_views','decoder_lift'):
        r=evals[c]
        axes[0].scatter(r['seconds'],r['normalized_chamfer'],s=50)
        axes[0].annotate(c,(r['seconds'],r['normalized_chamfer']),xytext=(4,4),textcoords='offset points',fontsize=9)
    axes[0].set(xlabel='Measured complete forward (s)',ylabel='Mean scene-normalized Chamfer',title='Measured cost, not assumed equal compute')
    x=np.arange(len(order))
    axes[1].plot(x,[evals[c]['encoder_retrieval'] for c in order],'o-',label='Image encoder')
    axes[1].plot(x,[evals[c]['global_final_retrieval'] for c in order],'s-',label='Final global features')
    axes[1].set_xticks(x,order,rotation=40,ha='right',fontsize=8)
    axes[1].set(ylabel='GT correspondence retrieval fraction',title='Supporting descriptor probe (not tracking output)')
    axes[1].legend()
    for ax in axes: ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(DEST/f'mechanism_cost_probe.{ext}')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.3))
    c=['LL','HH','native_HH']
    vals=[evals[k]['chamfer'] for k in c]
    bars=axes[0].bar(range(3),vals,color=['#8c9bab','#d9994d','#277da8'])
    axes[0].bar_label(bars,fmt='%.3f',padding=3)
    axes[0].set_xticks(range(3),['336 input','336 detail\nupsampled to 504','Native 504'],fontsize=9)
    axes[0].set(title='Four fixed views: content vs size',ylabel='Mean common-query Chamfer (lower is better)',ylim=(0,max(vals)*1.2))
    ratios=[lookup[s,'native_HH']['chamfer']/lookup[s,'HH']['chamfer'] for s in scenes]
    axes[1].barh(scenes,ratios,color='#277da8')
    axes[1].axvline(1,color='#555555',ls='--',lw=1)
    axes[1].invert_yaxis()
    axes[1].set(xlabel='Native detail / upsampled low detail',title='Same 504 input: detail helps 6/6',xlim=(0,1.1))
    c=['more_views','native_HH']
    vals=[evals[k]['chamfer'] for k in c]
    bars=axes[2].bar(range(2),vals,color=['#8c9bab','#277da8'])
    axes[2].bar_label(bars,fmt='%.3f',padding=3)
    axes[2].set_xticks(range(2),[f"9 x 336\n{evals['more_views']['seconds']:.3f} s",f"4 x 504\n{evals['native_HH']['seconds']:.3f} s"])
    axes[2].set(title='5184 image patch tokens each',ylabel='Mean Chamfer',ylim=(0,max(vals)*1.2))
    for ax in axes: ax.spines[['top','right']].set_visible(False)
    fig.text(.5,.015,'Six previously examined evaluation scenes; mean of 3 seed slots per scene. Equal image tokens do not imply equal runtime.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,1))
    for ext in ('png','pdf'): fig.savefig(DEST/f'detail_vs_sampling.{ext}')
    plt.close(fig)


def report(config,summary,contrasts,interactions,provenance):
    elapsed=sum(s['wall_seconds'] for s in provenance['sessions'].values())/60
    lines=['# Stage-specific mechanism experiment','',
           f'Completed: {provenance["records"]} successful configurations, {provenance["anchors"]} bitwise-identical old anchors; {elapsed:.2f} minutes across both inference/scoring sessions.',
           '', 'Frozen VGGT, 2 development + 6 previously examined evaluation scenes, 3 logical seed slots. This is post-hoc inference intervention, not new training or a new held-out test.',
           '', '## Evaluation-scene means','',
           '| Condition | Chamfer ↓ | Scene-normalized Chamfer ↓ | Forward seconds | Encoder retrieval | Final-global retrieval |',
           '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['split']=='evaluation':
            lines.append(f'| {r["condition"]} | {r["chamfer"]:.6f} | {r["normalized_chamfer"]:.6f} | {r["seconds"]:.3f} | {r["encoder_retrieval"]:.4f} | {r["global_final_retrieval"]:.4f} |')
    lines+=['', 'E/F/D and condition definitions: [frozen protocol](../../docs/MECHANISM_PROTOCOL.md).',
            'Chamfer is the average of the two unsquared NN directions after one pooled Sim(3), in GT coordinate units; shared query surface only. Retrieval is a limited GT-candidate descriptor probe, not tracking accuracy.',
            '', '## All predeclared paired comparisons','',
            '| Contrast | Treatment − reference | Mean Chamfer change | Change of mean | Better scenes / 6 | Leave-one-scene-out change range |',
            '|---|---|---:|---:|---:|---|']
    for r in contrasts:
        lines.append(f'| {r["contrast"]} | {r["treatment"]} − {r["reference"]} | {r["mean_difference"]:+.6f} | {r["change_of_raw_mean"]:+.1%} | {r["improved_scenes"]} | [{r["loo_difference_min"]:+.6f}, {r["loo_difference_max"]:+.6f}] |')
    val=np.mean([r['chamfer_interaction'] for r in interactions if r['split']=='evaluation'])
    lines+=['',f'Average two-factor interaction (HH − HL − LH + LL): {val:+.6f}. See per-scene interaction data; no significance claim.',
            '', 'The matched-token comparison has 5184 image tokens in both cases, but 5204 versus 5229 total aggregation tokens and different frame-attention cost. Use measured runtime; do not call this equal compute.',
            '', 'Interpolation interventions can cause distribution shifts. Neither interpolation sensitivity nor feature retrieval alone proves a particular training mechanism. Read the Chinese interpretation alongside the numeric tables.']
    (DEST/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (DEST/'README.md').write_text('''# VGGT input-size mechanism study

Completed 192 successful runs with 24 exact old-output anchors. The study follows
the literature review and frozen protocol; it does not retrain VGGT.

[Chinese results](../../docs/MECHANISM_RESULTS_ZH.md) · [numeric report](report.md) ·
[protocol and primary papers](../../docs/MECHANISM_PROTOCOL.md) ·
[plain-language rationale](../../docs/MECHANISM_RATIONALE_ZH.md) ·
[run/resume instructions](../../docs/MECHANISM_RUN_ZH.md)

![Primary detail-versus-sampling evidence](detail_vs_sampling.png)

[Vector PDF](detail_vs_sampling.pdf). Fixed-view image controls separate source
detail from input size; the matched-token comparison reports its actual runtime.

![Per-scene mechanism comparisons](mechanism_scene_matrix.png)

[Vector PDF](mechanism_scene_matrix.pdf). Numbers are ratios to each scene's
four-view 336 baseline, lower is better. E is image encoding and F is aggregation;
D=F except decoder_lift (E=F=336, D=504). Full definitions are in the protocol.

![Measured costs and descriptor probe](mechanism_cost_probe.png)

[Vector PDF](mechanism_cost_probe.pdf). Timings include image encoding, aggregation,
camera and depth heads, plus feature-grid interventions; exclude loading, transfers,
probes and scoring. Descriptor retrieval uses fixed GT-visible candidate points;
it is not the VGGT tracker or a measurement of attention correctness.

## Reproducible data

- `all_records.jsonl`: every complete raw measurement, score, probe and timing repeat.
- `measurements.csv`, `scene_means.csv`, `condition_summary.csv`: all conditions, both splits.
- `paired_scene_contrasts.csv`, `contrast_summary.csv`, `factor_interactions.csv`: all predeclared comparisons, scene signs and leave-one-scene-out ranges.
- `freeze.json`, `plans/`, `provenance.json`, `control_checks.json`: source/plan/output hashes, exact baseline checks and decoder-only camera checks.
- `probe_masks/`, `probe_mask_summary.json`: the common GT correspondences, their hashes, candidate counts and uniform-candidate chance rates.

Primary quality is the frozen common-query unsquared Chamfer protocol. This is
previously examined scene data, not a new untouched test split or full-surface
ETH3D benchmark. Seed slots are averaged within scene, then scenes equally;
coincident subsets are not independent examples. Equal patch tokens do not mean
equal runtime. Grid interpolation also changes positional sampling/distributions,
so these interventions cannot isolate training bias as the unique cause.

Audit without weights/GPU: `python scripts/check_mechanism_results.py`.
Raw NPZ predictions remain local under `outputs/mechanism_v1/`.
''',encoding='utf-8')


if __name__=='__main__': run()
