"""CPU-only poster figure drafts from saved predictions and frozen measurements.

No model inference or experimental files are modified. Geometry is shown after
the same global Sim(3) alignment used by the recorded common-query metric.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from chamfer_geometry import predicted_samples, align_similarity, distances
from export_poster_visuals import render, projected

DEST=ROOT/'results/figure_drafts_v3'
ASSETS=DEST/'assets'
TEAL='#007F80'; BLUE='#657C9E'; ORANGE='#D69242'; INK='#183541'; GRAY='#657580'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvrows(p):
    with Path(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def geometry_assets():
    plan=read(ROOT/'results/mechanism_v1/plans/office.json')
    lookup={v['id']:v for v in plan['manifest']['views']}
    query_ids=plan['manifest']['query_ids']
    with np.load(ROOT/'outputs/chamfer_v1/ground_truth/office.npz') as a:
        cache={k:a[k] for k in a.files}
    truth=np.concatenate([cache[f'q{i}_points'] for i in range(3)])
    pose=np.array(lookup[query_ids[0]]['w2c'])
    scale=float(np.median(cache['q0_depth']))
    display=lambda pts:(pts@pose[:,:3].T+pose[:,3])/scale
    gt=display(truth)
    rgb=[]
    for i,vid in enumerate(query_ids):
        with Image.open(lookup[vid]['image']) as im:
            im=np.asarray(im.convert('RGB'))
        uv=cache[f'q{i}_uv_native']
        u=np.clip(np.rint(uv[:,0]-.5).astype(int),0,im.shape[1]-1)
        v=np.clip(np.rint(uv[:,1]-.5).astype(int),0,im.shape[0]-1)
        rgb.append(im[v,u])
    rgb=np.concatenate(rgb)
    mech=[json.loads(s) for s in (ROOT/'outputs/mechanism_v1/office/results.jsonl').read_text().splitlines()]
    requested={c:next(r for r in mech if r['condition']==c and r['seed']==0)['chamfer'] for c in ['LL','HH','native_HH']}
    measurements=read(ROOT/'results/chamfer_v1/measurements.json')['rows']
    choices=read(ROOT/'results/chamfer_v1/policy_choices.json')
    for pol in ['more_views','more_pixels']:
        choice=next(r for r in choices if r['grid']=='expanded' and r['scene']=='office' and r['seed']==0 and r['budget_seconds']==4 and r['policy']==pol)
        requested[pol]=next(r for r in measurements if r['scene']=='office' and r['id']==choice['selected_id'])
    out={}; dense_out={}; meta={}; dense_rgb=[]; dense_uv=[]
    for vid in query_ids:
        q=lookup[vid];ew=518;eh=round(q['height']*ew/q['width'])
        uu,vv=np.meshgrid((np.arange(ew)+.5)*q['width']/ew,(np.arange(eh)+.5)*q['height']/eh)
        uv=np.column_stack([uu.ravel(),vv.ravel()]);dense_uv.append(uv)
        with Image.open(q['image']) as im:im=np.asarray(im.convert('RGB'))
        u=np.clip(np.rint(uv[:,0]-.5).astype(int),0,im.shape[1]-1)
        v=np.clip(np.rint(uv[:,1]-.5).astype(int),0,im.shape[0]-1)
        dense_rgb.append(im[v,u])
    dense_rgb=np.concatenate(dense_rgb)
    for name,row in requested.items():
        folder=ROOT/row['source_folder']
        source=folder/(row['id']+'.npz')
        trpath=folder/(row['id']+'.transforms.json')
        assert sha(source)==row['prediction_sha256']
        assert sha(trpath)==row['transforms_sha256']
        transforms=read(trpath)
        pts=[];dense=[]
        with np.load(source) as a:
            for i,vid in enumerate(query_ids):
                j=row['view_ids'].index(vid)
                points,_=predicted_samples(a['depth'][j],transforms[j],cache[f'q{i}_uv_native'],a['intrinsics'][j],a['extrinsics_w2c'][j])
                pts.append(points)
                dp,_=predicted_samples(a['depth'][j],transforms[j],dense_uv[i],a['intrinsics'][j],a['extrinsics_w2c'][j])
                dense.append(dp)
        aligned,alignment=align_similarity(np.concatenate(pts),truth)
        acc,comp=distances(aligned,truth)
        overall=(acc.mean()+comp.mean())/2
        assert np.isclose(overall,row['overall'],rtol=1e-9,atol=1e-10),(name,overall,row['overall'])
        out[name]=display(aligned)
        dense_aligned=alignment['scale']*(np.concatenate(dense)@np.array(alignment['rotation']).T)+alignment['translation']
        dense_out[name]=display(dense_aligned)
        meta[name]={'scene':'office','seed':0,'prediction_sha256':sha(source),'id':row['id'],
                    'views':row['views'],'long_edge':row['long_edge'],'overall':float(overall),
                    'alignment':alignment,'points':len(truth),'color_source':'same native RGB for all conditions'}
        # Fixed-query image-space visualization of a 3D distance, not a depth error.
        q=lookup[query_ids[0]]
        h,w=round(q['height']*518/max(q['width'],q['height'])),round(q['width']*518/max(q['width'],q['height']))
        err=np.full(h*w,np.nan)
        err[cache['q0_valid_flat']]=acc[:len(cache['q0_points'])]
        rgba=plt.get_cmap('magma')(colors.Normalize(0,.5,clip=True)(err.reshape(h,w)))
        rgba[~np.isfinite(err.reshape(h,w))]=[.96,.97,.98,1]
        Image.fromarray(np.rint(rgba*255).astype(np.uint8)).save(ASSETS/f'{name}_error.png')
    # All panels share the same camera, scaling, bounds, point masks and RGB colors.
    # Include every projected point in the common display bounds; no quality-based crop.
    xy=np.concatenate([projected(v)[0] for v in [gt,*out.values()]])
    lo,hi=xy.min(0),xy.max(0);bounds=np.r_[(lo+hi)/2,(hi-lo)*1.07].tolist()
    for name,pts in {'ground_truth':gt,**out}.items():
        render(pts,rgb,(1100,800),bounds=bounds).save(ASSETS/f'{name}_cloud.png')
    # Fixed framing from the union of the predictions, all panels use identical bounds.
    # Dense displays sample the same three query grids, including pixels without GT;
    # metric checks above still use only the frozen valid mask.
    first_count=len(dense_uv[0])
    dxy=np.concatenate([projected(v[:first_count])[0] for v in dense_out.values()])
    lo,hi=np.percentile(dxy,[1,99],axis=0)
    dbounds=np.r_[(lo+hi)/2,(hi-lo)*1.05].tolist()
    for name,pts in dense_out.items():
        render(pts[:first_count],dense_rgb[:first_count],(1400,1000),bounds=dbounds).save(ASSETS/f'{name}_dense.png')
    # Use the full native RGB view as a context image; no generative retouching.
    with Image.open(lookup[query_ids[0]]['image']) as im:
        im=im.convert('RGB');im.thumbnail((1100,800));im.save(ASSETS/'input.jpg',quality=95)
    meta['display']={'bounds':bounds,'yaw':12,'pitch':-5,'camera':'first GT camera','depth_scale':scale,
                     'mask':'three fixed common queries, all valid GT pixels','colors':'same native RGB',
                     'error_map':'first query predicted-to-GT nearest-neighbor distance, fixed [0, 0.5] GT-unit scale; not the full bidirectional metric',
                     'example_selection':'office seed 0, continuing the previously used illustration; not a representative average'}
    meta['display']['dense']={'bounds':dbounds,'points':first_count,'grid':'same first complete 518-long-edge query; metrics still use all three queries',
                             'framing':'common 1st-99th percentile projected bounds over all five conditions; display-only clipping, no metric filtering',
                             'scope':'dense qualitative predictions include points without GT; exact evaluation uses frozen GT-valid masks'}
    return meta

def contact():
    fig,ax=plt.subplots(2,3,figsize=(18,9))
    for a,name in zip(ax.flat,['ground_truth','more_views','more_pixels','LL','HH','native_HH']):
        a.imshow(Image.open(ASSETS/f'{name}_cloud.png'));a.set_title(name);a.axis('off')
    fig.tight_layout();fig.savefig(ASSETS/'contact.png',dpi=120);plt.close(fig)

def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.labelcolor':INK,
                         'text.color':INK,'xtick.color':GRAY,'ytick.color':GRAY,
                         'svg.fonttype':'none','pdf.fonttype':42,'figure.facecolor':'white',
                         'savefig.facecolor':'white','axes.edgecolor':'#C9D6DC'})

def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(DEST/f'{name}.{ext}',dpi=180 if ext=='png' else 220)
    plt.close(fig)

def image_axis(fig,rect,name):
    ax=fig.add_axes(rect);ax.imshow(Image.open(ASSETS/f'{name}_dense.png'));ax.axis('off');return ax

def budget_figure(meta):
    rows=csvrows(ROOT/'results/chamfer_v1/policy_summary.csv')
    budget={p:{float(r['budget_seconds']):float(r['overall']) for r in rows if r['grid']=='expanded' and r['policy']==p} for p in ['more_views','more_pixels']}
    bs=sorted(budget['more_views'])
    gain=np.array([100*(1-budget['more_pixels'][b]/budget['more_views'][b]) for b in bs])
    fig=plt.figure(figsize=(18,9.4))
    fig.text(.045,.94,'Resolution priority lowers average 3D error',size=27,weight='bold')
    fig.text(.045,.888,'Lower mean 3D error at every tested budget',size=19,color=TEAL,weight='bold')
    ax=fig.add_axes([.09,.22,.38,.57])
    y=np.arange(len(bs))
    ax.barh(y,gain,color=TEAL,height=.58)
    for yi,g in zip(y,gain):ax.text(g+1.4,yi,f'{g:.1f}%',va='center',size=20,weight='bold',color=TEAL)
    ax.set_yticks(y,[f'{b:g} s' for b in bs],fontsize=17)
    ax.invert_yaxis();ax.set_xlim(0,82);ax.set_xticks([0,20,40,60,80],['0','20','40','60','80%'])
    ax.set_xlabel('3D error reduction vs image-count priority',labelpad=15,fontsize=15)
    ax.set_ylabel('Time budget',labelpad=18,fontsize=15)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.xaxis.grid(True,color='#E1E9EA',zorder=0);ax.set_axisbelow(True)
    fig.text(.565,.88,'What this looks like at 4 seconds',size=20,weight='bold')
    fig.text(.565,.836,'Office example  |  same camera and display scale',size=14,color=GRAY)
    image_axis(fig,[.525,.365,.22,.41],'more_views')
    image_axis(fig,[.76,.365,.22,.41],'more_pixels')
    fig.text(.635,.786,'26 images x 336',ha='center',size=18,weight='bold',color=BLUE)
    fig.text(.87,.786,'8 images x 518',ha='center',size=18,weight='bold',color=TEAL)
    fig.text(.635,.337,'3D error  0.160',ha='center',size=22,weight='bold',color=BLUE)
    fig.text(.87,.337,'3D error  0.058',ha='center',size=22,weight='bold',color=TEAL)
    fig.text(.635,.29,'3.54 s inference',ha='center',size=15,color=GRAY)
    fig.text(.87,.29,'2.60 s inference',ha='center',size=15,color=GRAY)
    fig.text(.565,.205,'Fewer, larger inputs can preserve better geometry.',size=16,weight='bold')
    fig.text(.045,.092,'Six-scene mean common-query Chamfer. Same budget cap, different actual times. The 0.5 s ranking is timing-sensitive.',size=12,color=GRAY)
    fig.text(.045,.046,'Office: one example, seed 0; matched camera and scale. Scores evaluate three query images. ETH3D: CC BY-NC-SA 4.0.',size=12,color=GRAY)
    save(fig,'01_budget_gain')
    return {'budgets_seconds':bs,'error_reduction_percent':gain.tolist(),'aggregate':'relative reduction of the six-scene mean; not mean of per-scene percentages'}

def detail_figure(meta):
    rows=csvrows(ROOT/'results/mechanism_v1/condition_summary.csv')
    d={r['condition']:float(r['chamfer']) for r in rows if r['split']=='evaluation'}
    vals=[d[c] for c in ['LL','HH','native_HH']]
    resize=100*(vals[1]/vals[0]-1);detail=100*(1-vals[2]/vals[1])
    fig=plt.figure(figsize=(18,10))
    fig.text(.045,.945,'At 504 pixels, real detail beats upsampling',size=29,weight='bold')
    fig.text(.045,.899,'Same four images and frozen VGGT weights',size=19,color=GRAY)
    ax=fig.add_axes([.075,.31,.43,.43])
    ax.bar(range(3),vals,width=.61,color=[BLUE,ORANGE,TEAL])
    for x,v in enumerate(vals):ax.text(x,v+.025,f'{v:.3f}',ha='center',fontsize=23,weight='bold',color=[BLUE,ORANGE,TEAL][x])
    ax.set_ylim(0,1.12);ax.set_yticks([0,.25,.5,.75,1])
    ax.set_xticks(range(3),['A\n336 input','B\n336 detail\nupsampled to 504','C\nNative 504'],fontsize=15)
    ax.set_ylabel('Mean 3D error (lower is better)',labelpad=12,fontsize=15)
    ax.spines[['top','right']].set_visible(False);ax.yaxis.grid(True,color='#E1E9EA');ax.set_axisbelow(True)
    fig.text(.09,.818,f'Resize only: +{resize:.1f}% error',size=19,weight='bold',color=GRAY)
    fig.text(.09,.775,f'Add real detail: -{detail:.1f}% error',size=21,weight='bold',color=TEAL)
    fig.text(.09,.155,'B to C: same 504 input size; all 6 scene means improve.',size=16,weight='bold',color=TEAL)
    fig.text(.57,.84,'Same 504 input. Different source detail.',size=20,weight='bold')
    fig.text(.57,.794,'Office reconstruction  |  matched camera and scale',size=14,color=GRAY)
    image_axis(fig,[.54,.33,.21,.41],'HH')
    image_axis(fig,[.77,.33,.21,.41],'native_HH')
    fig.text(.645,.744,'B: upsampled',ha='center',size=19,weight='bold',color=ORANGE)
    fig.text(.875,.744,'C: native detail',ha='center',size=19,weight='bold',color=TEAL)
    fig.text(.645,.30,'3D error  0.568',ha='center',size=20,weight='bold',color=ORANGE)
    fig.text(.875,.30,'3D error  0.080',ha='center',size=20,weight='bold',color=TEAL)
    fig.text(.57,.218,'Native detail yields a less distorted reconstruction.',size=15,weight='bold')
    fig.text(.045,.086,'Chart: six-scene mean Chamfer. Office clouds are one example; their scores evaluate three queries. Same camera, scale and RGB colors.',size=12,color=GRAY)
    fig.text(.045,.042,'Real saved predictions; no geometry cleanup. ETH3D: CC BY-NC-SA 4.0. The conclusion is scoped to these input controls.',size=12,color=GRAY)
    save(fig,'02_detail_control')
    return {'conditions':['LL','HH','native_HH'],'mean_chamfer':vals,'resize_error_change_percent':resize,'detail_error_reduction_percent':detail}

def main():
    ASSETS.mkdir(parents=True,exist_ok=True)
    style()
    if '--figures-only' in sys.argv:
        meta=read(DEST/'geometry_provenance.json')
    else:
        meta=geometry_assets();contact()
        (DEST/'geometry_provenance.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8',newline='\n')
    metrics={'budget':budget_figure(meta),'detail':detail_figure(meta)}
    metrics['source_hashes']={s:hashlib.sha256((ROOT/s).read_text(encoding='utf-8').encode()).hexdigest() for s in ['results/chamfer_v1/policy_summary.csv','results/mechanism_v1/condition_summary.csv']}
    (DEST/'figure_data.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':main()
