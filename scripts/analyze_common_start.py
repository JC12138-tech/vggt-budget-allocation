"""Publish paired common-start results and a figure computed only from fresh runs."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from statistics import mean, median
import numpy as np
from run_common_start import ROOT, OUT, DEST, check
from vggt_budget.planning import read_json, write_json
from vggt_budget.inference import read_completed
from evaluate_chamfer import digest

def csv_write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def main():
    frozen=check()
    assert read_json(DEST/'execution.json')['status']=='completed'
    config=frozen['config']; raw=[]; sources={}; anchors=[]
    old={ (r['scene'],r['id']):r for r in read_json(ROOT/'results/chamfer_v1/measurements.json')['rows'] }
    for scene in frozen['plans_sha256']:
        path=OUT/scene/'scored.jsonl'
        rows=read_completed(path)
        plan=read_json(OUT/'plans'/f'{scene}.json')
        assert len(rows)==len(plan['configurations'])
        byid={r['id']:r for r in rows}
        for s in plan['configurations']:
            r=byid[s['id']]
            assert all(r[k]==v for k,v in s.items()) and r['status']=='ok'
            assert len(r['runs'])==5 and r['inference_seconds']==median(x['seconds'] for x in r['runs'])
            assert r['peak_allocated_gib']<=6.25
            assert digest(OUT/scene/(r['id']+'.npz'))==r['chamfer']['prediction_sha256']
            assert digest(OUT/scene/(r['id']+'.transforms.json'))==r['chamfer']['transforms_sha256']
        audit=read_json(OUT/scene/'scoring_validation.json')
        assert digest(path)==audit['scored_sha256']
        for a in audit['anchors']:
            assert all(a['arrays_bitwise_equal'].values())
            assert abs(byid[a['id']]['chamfer']['overall']-old[scene,a['prior_id']]['overall'])<1e-12
            anchors.append({'scene':scene,**a})
        raw.extend(rows); sources[path.relative_to(ROOT).as_posix()]=digest(path)
    assert len(raw)==114
    (DEST/'all_records.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in raw),encoding='utf-8')
    evaluation=[r for r in raw if r['scene'] in config['evaluation_scenes']]
    assert len(evaluation)==108
    scene_means=[]
    for scene in config['evaluation_scenes']:
        for c in config['conditions']:
            rows=[r for r in evaluation if r['scene']==scene and r['condition']==c['condition']]
            assert sorted(r['seed'] for r in rows)==[0,1,2]
            scene_means.append({'scene':scene,**c,'chamfer':mean(r['chamfer']['overall'] for r in rows),
                'normalized_chamfer':mean(r['chamfer']['normalized_overall'] for r in rows),
                'seconds':mean(r['inference_seconds'] for r in rows),
                'peak_gib':max(r['peak_allocated_gib'] for r in rows),
                'unique_image_subsets':len({tuple(r['view_ids']) for r in rows})})
    condition_means=[]
    for c in config['conditions']:
        rows=[r for r in scene_means if r['condition']==c['condition']]
        condition_means.append({**c,'chamfer':mean(r['chamfer'] for r in rows),
            'normalized_chamfer':mean(r['normalized_chamfer'] for r in rows),
            'seconds':mean(r['seconds'] for r in rows),'peak_gib':max(r['peak_gib'] for r in rows),
            'image_patch_tokens':c['views']*(c['long_edge']//14)**2,
            'total_aggregation_tokens':c['views']*((c['long_edge']//14)**2+5)})
    pairs=[]; summaries=[]
    for n in (4,8):
        byarm={r['arm']:r for r in condition_means if r['baseline']==n}
        b,i,r=(byarm[a] for a in ('baseline','images','resolution'))
        for scene in config['evaluation_scenes']:
            arms={x['arm']:x for x in scene_means if x['scene']==scene and x['baseline']==n}
            sb,si,sr=(arms[a] for a in ('baseline','images','resolution'))
            pairs.append({'baseline':n,'scene':scene,'base_chamfer':sb['chamfer'],
                'images_chamfer':si['chamfer'],'resolution_chamfer':sr['chamfer'],
                'images_reduction_percent':100*(1-si['chamfer']/sb['chamfer']),
                'resolution_reduction_percent':100*(1-sr['chamfer']/sb['chamfer']),
                'difference_resolution_minus_images':sr['chamfer']-si['chamfer'],
                'runtime_ratio_resolution_over_images':sr['seconds']/si['seconds']})
        selected=[p for p in pairs if p['baseline']==n]
        loo=[]
        for omit in config['evaluation_scenes']:
            kept=[p for p in selected if p['scene']!=omit]
            loo.append({'omitted':omit,'resolution_vs_images_error_reduction_percent':
                100*(1-mean(p['resolution_chamfer'] for p in kept)/mean(p['images_chamfer'] for p in kept))})
        summaries.append({'baseline':n,'conditions':byarm,
            'images_reduction_percent':100*(1-i['chamfer']/b['chamfer']),
            'resolution_reduction_percent':100*(1-r['chamfer']/b['chamfer']),
            'images_normalized_reduction_percent':100*(1-i['normalized_chamfer']/b['normalized_chamfer']),
            'resolution_normalized_reduction_percent':100*(1-r['normalized_chamfer']/b['normalized_chamfer']),
            'mean_scene_images_reduction_percent':mean(p['images_reduction_percent'] for p in selected),
            'mean_scene_resolution_reduction_percent':mean(p['resolution_reduction_percent'] for p in selected),
            'resolution_lower_error_scenes':sum(p['difference_resolution_minus_images']<0 for p in selected),
            'exceptions':[p['scene'] for p in selected if p['difference_resolution_minus_images']>=0],
            'resolution_vs_images_error_reduction_percent':100*(1-r['chamfer']/i['chamfer']),
            'runtime_ratio_resolution_over_images':r['seconds']/i['seconds'],
            'runtime_ratio_per_scene_range':[min(p['runtime_ratio_resolution_over_images'] for p in selected),max(p['runtime_ratio_resolution_over_images'] for p in selected)],
            'leave_one_scene_out':loo})
    csv_write(DEST/'scene_means.csv',scene_means)
    csv_write(DEST/'condition_means.csv',condition_means)
    csv_write(DEST/'paired_scene_results.csv',pairs)
    summary={'fresh_evaluation_settings':108,'development_settings':6,'scene_count':6,
        'seed_slots_per_scene':3,'starts':summaries,'primary_aggregation':'relative reduction of equally weighted six-scene mean raw Chamfer',
        'scope':'Shared visible geometry in 3 fixed queries; frozen VGGT; previously examined ETH3D scenes',
        'timing':'Mean of per-setting median of 5 synchronized forwards; loading/preprocessing/transfers/evaluation excluded'}
    write_json(DEST/'summary.json',summary)
    write_json(DEST/'validation.json',{'status':'passed','fresh_settings':114,'evaluation_settings':108,
        'baseline_anchors_bitwise_equal':len(anchors),'all_anchors':anchors,
        'unique_evaluation_input_configurations':len({(r['scene'],tuple(r['view_ids']),r['long_edge']) for r in evaluation}),
        'source_sha256':sources,'published_records_sha256':digest(DEST/'all_records.jsonl'),
        'summary_sha256':digest(DEST/'summary.json')})
    lines=['# Common-start results','',summary['scope'],'',
        '| Start | Baseline CD | Add images: CD / reduction | Raise resolution: CD / reduction | Resolution wins |',
        '|---|---:|---:|---:|---:|']
    for s in summaries:
        a=s['conditions']
        lines.append(f"| {s['baseline']} x 336 | {a['baseline']['chamfer']:.6f} | {a['images']['chamfer']:.6f} / {s['images_reduction_percent']:.2f}% | {a['resolution']['chamfer']:.6f} / {s['resolution_reduction_percent']:.2f}% | {s['resolution_lower_error_scenes']}/6 |")
    lines += ['','Both arms add the same patch tokens within each row. Percentages use the same baseline mean, not the mean of scene percentages.',
        '','## Supplementary runtime','', '| Start | Add images (s) | Raise resolution (s) | Resolution / images |','|---|---:|---:|---:|']
    for s in summaries:
        a=s['conditions']; lines.append(f"| {s['baseline']} x 336 | {a['images']['seconds']:.4f} | {a['resolution']['seconds']:.4f} | {s['runtime_ratio_resolution_over_images']:.4f} |")
    lines += ['','Runtime is measured, not equalized; no runtime-equivalence claim. This is inference, not training.',
        '', 'All scene-level exceptions and alternate aggregations are in paired_scene_results.csv and summary.json.',
        'The result is an allocation effect, not evidence establishing a causal mechanism.']
    (DEST/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    zh=['# 共同起点、等新增图像 token：重跑结果','',
        '本次重新运行 108 组评价配置和 6 组开发检查，均使用冻结 VGGT，未训练模型。两组起点分别为 4 张 × 336 和 8 张 × 336；每组只改变图片数或输入尺寸。',
        '', '| 起点 | 原始 Chamfer | 增加图片：误差 / 降幅 | 提高分辨率：误差 / 降幅 |', '|---|---:|---:|---:|']
    for s in summaries:
        a=s['conditions']
        zh.append(f"| {s['baseline']} 张 × 336 | {a['baseline']['chamfer']:.5f} | {a['images']['views']} 张 × 336：{a['images']['chamfer']:.5f} / {s['images_reduction_percent']:.1f}% | {s['baseline']} 张 × 504：{a['resolution']['chamfer']:.5f} / {s['resolution_reduction_percent']:.1f}% |")
    zh += ['', '降幅 = 100 × (1 − 终点平均误差 / 共同起点平均误差)。先在每场景内平均三个种子槽，再平均六个场景；这里不是逐场景降幅的平均。后者和场景归一化结果也完整保存在 summary.json。',
        '', '## 时间只作补充', '', '| 起点 | 增加图片 | 提高分辨率 | 高分辨率 / 更多图片 |', '|---|---:|---:|---:|']
    for s in summaries:
        a=s['conditions']
        zh.append(f"| {s['baseline']} 张 × 336 | {a['images']['seconds']:.3f} 秒 | {a['resolution']['seconds']:.3f} 秒 | {s['runtime_ratio_resolution_over_images']:.3f} |")
    zh += ['', '时间为每配置五次同步前向的中位数，再按场景平均；不含加载、预处理、传输和评价。相同图像 patch token 不等于相同计算量或相同时间。时间结果是描述性测量，不能据此宣称严格等效或普遍更快。',
        '', '## 结论范围与反例']
    for s in summaries:
        zh.append(f"- {s['baseline']} 张起点：高分辨率终点在 {s['resolution_lower_error_scenes']}/6 个场景平均误差更低；反例：{'、'.join(s['exceptions']) or '无'}。")
    zh += ['- 4 张起点重复了此前探索过的配对；8 张起点是对起始图片数的补充检查。两者都使用已看过的场景，不是新测试集。',
        '- 评价固定三张 query 中共同可见的几何，不代表全场景表面完整度，也不代表任意图片数量都成立。',
        '- 可确认的是两种 token 分配的误差收益差异；VGGT 特性、几何定位精度、观察相关性三种机制仍未确认。',
        '- 原时间预算扫描归档保留；海报主图不再使用其策略终点柱状图。',
        '', '协议：[COMMON_START_PROTOCOL.md](COMMON_START_PROTOCOL.md)。完整记录：[common_start_v1](../results/common_start_v1/README.md)。']
    (ROOT/'docs/COMMON_START_RESULTS_ZH.md').write_text('\n'.join(zh)+'\n',encoding='utf-8')
    plot(summary)
    print(json.dumps(summary,indent=2))

def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'images':'#657F9F','resolution':'#087F83'}
    fig,ax=plt.subplots(figsize=(11,7.5))
    maximum=max(s[a+'_reduction_percent'] for s in summary['starts'] for a in colors)
    minimum=min(0,min(s[a+'_reduction_percent'] for s in summary['starts'] for a in colors))
    for j,s in enumerate(summary['starts']):
        for offset,arm in [(-.2,'images'),(.2,'resolution')]:
            val=s[arm+'_reduction_percent']; c=s['conditions'][arm]
            ax.bar(j+offset,val,.34,color=colors[arm],label={'images':'Add images','resolution':'Raise resolution'}[arm] if j==0 else None)
            ax.text(j+offset,val+(1 if val>=0 else -1),f'{val:.1f}%',ha='center',va='bottom' if val>=0 else 'top',fontsize=19,weight='bold',color=colors[arm])
            ax.text(j+offset,minimum-6,f"{c['views']} × {c['long_edge']}",ha='center',fontsize=14,color=colors[arm])
        ax.text(j,minimum-13,f"Start: {s['baseline']} images × 336 px",ha='center',fontsize=15,weight='bold')
        ax.text(j,minimum-19,f"Baseline Chamfer = {s['conditions']['baseline']['chamfer']:.3f}",ha='center',fontsize=12,color='#526771')
    ax.axhline(0,color='#526771',lw=1)
    ax.set_ylim(minimum,max(50,maximum+13));ax.set_xlim(-.65,1.65);ax.set_xticks([])
    ax.set_ylabel('Chamfer error reduction from the shared baseline (%)',fontsize=13)
    ax.spines[['top','right']].set_visible(False)
    ax.yaxis.grid(True,alpha=.2);ax.set_axisbelow(True)
    ax.legend(loc='upper left',frameon=False,fontsize=14)
    fig.suptitle('Same starting point. Same added image tokens.',fontsize=21,weight='bold',y=.98)
    fig.subplots_adjust(left=.12,right=.98,top=.88,bottom=.28)
    fig.text(.5,.025,'Six-scene mean; three paired seed slots per scene. More reduction = better.\nEndpoint tokens match within each pair; actual runtime is supplementary.',ha='center',fontsize=11,color='#526771')
    for ext in ('png','pdf','svg'):fig.savefig(DEST/f'common_start_comparison.{ext}',dpi=180)
    plt.close(fig)

if __name__=='__main__': main()
