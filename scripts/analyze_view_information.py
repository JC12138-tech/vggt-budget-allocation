"""Aggregate the new diagnostic without selecting favorable scenes or subsets."""
from __future__ import annotations
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vggt_budget.planning import read_json,write_json
from view_information import CFG,OUT,DEST,sha,check

COLORS={'real':'#71859C','real_robust':'#CB8A39','matched_forward_control':'#087F83'}
LABELS={'real':'Real photographs: least squares','real_robust':'Real photographs: robust fusion',
        'matched_forward_control':'Synthetic matched-forward control'}

def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def aggregate(rows,keys,metrics):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,key),**{m:float(np.mean([r[m] for r in group])) for m in metrics},
                 averaged_rows=len(group)) for key,group in sorted(groups.items())]

def main():
    config=read_json(CFG);check();rows=[];completion=[]
    scenes=config['development_scenes']+config['evaluation_scenes']
    for s in scenes:
        path=OUT/s/'measurements.jsonl'
        data=[json.loads(x) for x in path.read_text().splitlines()]
        patches=read_json(OUT/s/'patches.json')
        manifest=read_json(ROOT/'results/mechanism_v1/plans'/f'{s}.json')['manifest']
        counts=sorted(set([1]+[n for n in config['view_counts'] if n<=len(manifest['views'])]+[len(manifest['views'])]))
        expected=len(patches)*len(config['seeds'])*len(counts)*3
        assert len(data)==expected,(s,len(data),expected)
        assert len({(r['patch_id'],r['seed'],r['views'],r['kind']) for r in data})==expected
        for r in data:
            assert r['cg_info']==0 and r.get('all_inner_converged',True),r
            assert np.isfinite([r['mse'],r['gradient_mse'],r['psnr']]).all()
            r['baseline_mse']=r['baseline']['mse'];r['baseline_psnr']=r['baseline']['psnr']
            r['baseline_gradient_mse']=r['baseline']['gradient_mse']
            r['split']='evaluation' if s in config['evaluation_scenes'] else 'development'
        rows.extend(data)
        completion.append({'scene':s,'rows':expected,'patches':len(patches),'counts':counts,
                           'raw_sha256':sha(path),'solver_seconds':sum(r['seconds'] for r in data)})
    write_json(DEST/'measurements.json',{'rows':rows})
    metrics=['mse','psnr','gradient_mse','baseline_mse','baseline_psnr','baseline_gradient_mse','observations','contributing_views']
    query=aggregate(rows,['split','scene','qid','kind','views'],metrics)
    scene=aggregate(query,['split','scene','kind','views'],metrics)
    csvwrite(DEST/'scene_means.csv',scene)
    ev=[r for r in scene if r['split']=='evaluation']
    common=sorted(set.intersection(*[set(r['views'] for r in ev if r['scene']==s) for s in config['evaluation_scenes']]))
    summary=aggregate([r for r in ev if r['views'] in common],['kind','views'],metrics)
    csvwrite(DEST/'summary.csv',summary)
    # Match the exact saved image order: includes coincident-seed reuse explicitly.
    old=read_json(ROOT/'results/chamfer_v1/measurements.json')['rows'];vggt=[]
    representative={}
    for r in rows:
        if r['views']!=1:representative[r['scene'],r['seed'],r['views']]=r
    for (s,seed,n),r in sorted(representative.items()):
        found=[o for o in old if o['scene']==s and o['long_edge']==config['input_edge']
               and 'detail_long_edge' not in o and o['view_ids']==r['view_ids']]
        assert len(found)==1,(s,seed,n,len(found))
        o=found[0]
        vggt.append({'scene':s,'seed':seed,'views':n,'id':o['id'],'status':o['status'],
                     'overall':o.get('overall'),'normalized_overall':o.get('normalized_overall'),
                     'split':'evaluation' if s in config['evaluation_scenes'] else 'development'})
    csvwrite(DEST/'paired_vggt.csv',vggt)
    vgscene=aggregate([r for r in vggt if r['status']=='ok'],['split','scene','views'],['overall','normalized_overall'])
    csvwrite(DEST/'vggt_scene_means.csv',vgscene)
    contrasts=[]
    for a,b in [(1,4),(4,8),(8,16),(4,16),(16,32)]:
        for kind in LABELS:
            pairs=[]
            for s in config['evaluation_scenes']:
                aa=[r for r in ev if r['scene']==s and r['kind']==kind and r['views']==a]
                bb=[r for r in ev if r['scene']==s and r['kind']==kind and r['views']==b]
                if aa and bb:pairs.append((s,aa[0],bb[0]))
            if not pairs:continue
            ma=np.mean([x['mse'] for _,x,y in pairs]);mb=np.mean([y['mse'] for _,x,y in pairs])
            loa=[float(np.mean([y['mse']-x['mse'] for s,x,y in pairs if s!=omit])) for omit,_,_ in pairs] if len(pairs)>1 else []
            contrasts.append({'kind':kind,'from_views':a,'to_views':b,'scenes':len(pairs),
                              'from_mse':float(ma),'to_mse':float(mb),'mse_change_percent':float(100*(mb/ma-1)),
                              'improved_scenes':sum(y['mse']<x['mse'] for _,x,y in pairs),
                              'psnr_delta':float(np.mean([y['psnr']-x['psnr'] for _,x,y in pairs])),
                              'leave_one_scene_out_all_same_direction':bool(all(v*(mb-ma)>0 for v in loa))})
    csvwrite(DEST/'contrasts.csv',contrasts)
    write_json(DEST/'execution_provenance.json',{'completion':completion,'rows':len(rows),
        'common_counts':common,'all_solvers_converged':True,'new_gpu_inference_runs':0,
        'old_vggt_pairs':len(vggt),'unique_old_vggt_measurements':len({r['id'] for r in vggt}),
        'evaluation_patch_count':sum(c['patches'] for c in completion if c['scene'] in config['evaluation_scenes']),
        'limitations':config['scope'],'analysis_sha256':sha(__file__)})
    plots(summary,ev,vgscene,config)
    print(json.dumps({'rows':len(rows),'common_counts':common,'contrasts':contrasts},indent=2),flush=True)

def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(DEST/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

def plots(summary,ev,vgscene,config):
    plt.rcParams.update({'font.size':13,'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    # Absolute reference-error curves expose a weak recovery baseline.
    fig,axes=plt.subplots(1,3,figsize=(17,5.5))
    for kind in LABELS:
        seq=sorted([r for r in summary if r['kind']==kind and r['views']>=4],key=lambda r:r['views'])
        x=[r['views'] for r in seq];y=[r['mse'] for r in seq]
        axes[0].plot(x,y,'o-',label=LABELS[kind],color=COLORS[kind],lw=2.4)
        axes[1].plot(x,np.array(y)/y[0],'o-',color=COLORS[kind],lw=2.4)
    baseline=summary[0]['baseline_mse'];axes[0].axhline(baseline,color='#777',ls=':',label='Single-image bicubic baseline')
    axes[0].set(ylabel='Luminance MSE (lower is better)',title='Recoverable image detail',yscale='log')
    axes[1].axhline(1,color='#aaa',lw=1);axes[1].set(ylabel='MSE / MSE at 4 images',title='Change after adding photographs')
    vgs=aggregate([r for r in vgscene if r['split']=='evaluation' and r['views'] in [4,8,12,16]],['views'],['overall'])
    axes[2].plot([r['views'] for r in vgs],[r['overall'] for r in vgs],'o-',color='#364D65',lw=2.4)
    axes[2].set(ylabel='Common-query Chamfer (lower is better)',title='Frozen VGGT at 336 pixels')
    for a in axes:a.set_xticks([4,8,12,16]);a.set_xlabel('Number of input images');a.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=10,bbox_to_anchor=(.5,-.09))
    fig.suptitle('More observations do not automatically become more usable detail',fontsize=19)
    fig.text(.5,-.15,'6 scenes; fixed target patches; input size 336. Synthetic control uses reference-generated measurements.\nImage recovery and 3D geometry are different tasks; curve differences do not prove a VGGT mechanism.',ha='center',fontsize=10)
    fig.tight_layout();save(fig,'information_vs_geometry')
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    for ax,s in zip(axes.flat,config['evaluation_scenes']):
        for kind in LABELS:
            seq=sorted([r for r in ev if r['scene']==s and r['kind']==kind],key=lambda r:r['views'])
            ax.plot([r['views'] for r in seq],[r['mse'] for r in seq],'o-',label=LABELS[kind],color=COLORS[kind])
        ax.axhline(seq[0]['baseline_mse'],color='#888',ls=':');ax.set(title=s,yscale='log',xlabel='Images',ylabel='Luminance MSE');ax.grid(alpha=.18)
    fig.suptitle('All evaluation scenes — real recovery and synthetic control',fontsize=19)
    fig.tight_layout();save(fig,'all_scene_recovery')
    # Fixed example chosen by scene/query order, not the most favorable score.
    s='office';patch=read_json(OUT/s/'patches.json')[0];p=patch['patch_id']
    with np.load(OUT/s/(p+'_patch.npz')) as a:base=a['baseline'];ref=a['reference'];mask=a['mask']
    panels=[('Reference (672)',ref),('Single-image upscale',base)]
    for n in [4,8,16]:panels.append((f'{n} images: robust fusion',np.load(OUT/s/f'{p}_real_robust_{n}.npy')))
    panels.append(('16 images: SYNTHETIC',np.load(OUT/s/f'{p}_matched_forward_control_16.npy')))
    fig,axes=plt.subplots(2,3,figsize=(12,8))
    for ax,(title,value) in zip(axes.flat,panels):
        ax.imshow(np.clip(value,0,1),cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.set_title(title);ax.axis('off')
    fig.suptitle('Fixed office patch; identical crop and display range',fontsize=17)
    fig.text(.5,.01,'Real photographs are never replaced with synthetic images. Quantitative scores use the same valid-GT mask.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.03,1,.96]);save(fig,'recovery_example')

if __name__=='__main__':main()
