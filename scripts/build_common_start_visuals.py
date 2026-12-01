"""Preselected office / seed 0 / 8-image-start geometry from fresh runs."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from chamfer_geometry import predicted_samples, align_similarity, distances
from export_poster_visuals import render, projected
from evaluate_chamfer import digest

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results/poster_v5/assets'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'outputs/common_start_v1/office'
    rows=[json.loads(x) for x in (folder/'scored.jsonl').read_text().splitlines()]
    plan_path=ROOT/'results/common_start_v1/plans/office.json'
    plan=read(plan_path);queries=plan['manifest']['query_ids']
    lookup={v['id']:v for v in plan['manifest']['views']}
    cache_path=ROOT/'outputs/chamfer_v1/ground_truth/office.npz'
    with np.load(cache_path) as a:cache={k:a[k] for k in a.files}
    gt=np.concatenate([cache[f'q{i}_points'] for i in range(3)])
    q0_count=len(cache['q0_points']);pose=np.array(lookup[queries[0]]['w2c'])
    scale=float(np.median(cache['q0_depth']))
    display=lambda pts:(pts@pose[:,:3].T+pose[:,3])/scale
    xy,_,_=projected(display(cache['q0_points']))
    low,high=np.percentile(xy,[1,99],axis=0)
    bounds=np.r_[(low+high)/2,(high-low)*1.12].tolist()
    query=lookup[queries[0]]
    h,w=round(query['height']*518/max(query['width'],query['height'])),round(query['width']*518/max(query['width'],query['height']))
    uu,vv=np.meshgrid((np.arange(w)+.5)*query['width']/w,(np.arange(h)+.5)*query['height']/h)
    dense_uv=np.column_stack([uu.ravel(),vv.ravel()])
    rgb_path=Path(query['image'])
    with Image.open(rgb_path) as im:native=np.asarray(im.convert('RGB'))
    u=np.clip(np.rint(dense_uv[:,0]-.5).astype(int),0,query['width']-1)
    v=np.clip(np.rint(dense_uv[:,1]-.5).astype(int),0,query['height']-1)
    rgb=native[v,u]
    cmap=LinearSegmentedColormap.from_list('error',['#2457A7','#36A9C6','#F2E68A','#EA8735','#B52528'])
    norm=Normalize(0,.5,clip=True)
    meta={'scene':'office','seed':0,'baseline':8,'selection':'predeclared before new inference',
        'query_id':queries[0],'display':{'bounds':bounds,'yaw':12,'pitch':-5,'distance':1.25},
        'colour_quantity':'predicted-to-GT unsquared nearest-neighbour distance, first query only',
        'colour_limits_gt_units':[0,.5],'colour_saturation':'Values >= 0.5 saturate; no score filtering',
        'rgb_display':'Native photograph colours on the full first-query prediction grid; not a mesh',
        'sources':{p.relative_to(ROOT).as_posix():digest(p) for p in (plan_path,cache_path,rgb_path,folder/'scored.jsonl')},
        'conditions':{}}
    for condition in ('base8','images8','resolution8'):
        row=next(r for r in rows if r['condition']==condition and r['seed']==0)
        pred=folder/(row['id']+'.npz');tr_path=folder/(row['id']+'.transforms.json')
        assert digest(pred)==row['chamfer']['prediction_sha256']
        assert digest(tr_path)==row['chamfer']['transforms_sha256']
        transforms=read(tr_path);parts=[]
        with np.load(pred) as a:
            for i,q in enumerate(queries):
                j=row['view_ids'].index(q)
                pts,_=predicted_samples(a['depth'][j],transforms[j],cache[f'q{i}_uv_native'],a['intrinsics'][j],a['extrinsics_w2c'][j])
                parts.append(pts)
            j=row['view_ids'].index(queries[0])
            dense,_=predicted_samples(a['depth'][j],transforms[j],dense_uv,a['intrinsics'][j],a['extrinsics_w2c'][j])
        aligned,transform=align_similarity(np.concatenate(parts),gt)
        acc,comp=distances(aligned,gt)
        assert np.isclose((acc.mean()+comp.mean())/2,row['chamfer']['overall'],rtol=1e-10)
        colors=np.rint(cmap(norm(acc[:q0_count]))[:,:3]*255).astype(np.uint8)
        render(display(aligned[:q0_count]),colors,(1500,1000),bounds=bounds).save(DEST/f'{condition}_error.png')
        dense_aligned=transform['scale']*(dense@np.array(transform['rotation']).T)+transform['translation']
        assert np.allclose(dense_aligned[cache['q0_valid_flat']],aligned[:q0_count],rtol=1e-10,atol=1e-10)
        render(display(dense_aligned),rgb,(1500,1000),bounds=bounds).save(DEST/f'{condition}_rgb.png')
        pixelcolors=np.full((h*w,3),240,dtype=np.uint8);pixelcolors[cache['q0_valid_flat']]=colors
        Image.fromarray(pixelcolors.reshape(h,w,3)).save(DEST/f'{condition}_error_map.png')
        np.savez_compressed(folder/(condition+'_display_audit.npz'),distance=acc[:q0_count],rgb=colors)
        meta['conditions'][condition]={k:row[k] for k in ('id','views','long_edge','inference_seconds')}
        meta['conditions'][condition].update(chamfer=row['chamfer']['overall'],query_mean_accuracy=float(acc[:q0_count].mean()),
            query_fraction_at_colour_max=float(np.mean(acc[:q0_count]>=.5)),displayed_points=q0_count,rgb_points=len(dense),
            shared_rgb_error_geometry_verified=True,prediction_sha256=digest(pred),transforms_sha256=digest(tr_path),alignment=transform)
    gradient=np.rint(cmap(np.linspace(0,1,1000))[:,:3]*255).astype(np.uint8)
    Image.fromarray(np.repeat(gradient[None,:,:],40,axis=0)).save(DEST/'error_colourbar.png')
    fig,axes=plt.subplots(3,2,figsize=(11,12))
    for i,c in enumerate(('base8','images8','resolution8')):
        r=meta['conditions'][c]
        for j,suffix in enumerate(('error','rgb')):
            axes[i,j].imshow(Image.open(DEST/f'{c}_{suffix}.png'));axes[i,j].axis('off')
            axes[i,j].set_title(f"{r['views']} images × {r['long_edge']} px",fontsize=13)
    fig.subplots_adjust(left=.01,right=.99,top=.92,bottom=.13,hspace=.17,wspace=.02)
    fig.text(.25,.97,'3D error',ha='center',fontsize=20,weight='bold')
    fig.text(.75,.97,'RGB point cloud',ha='center',fontsize=20,weight='bold')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.2,.07,.6,.02]),orientation='horizontal')
    cb.set_ticks([0,.1,.25,.5]);cb.set_ticklabels(['0','0.1','0.25','≥0.5'])
    cb.set_label('Predicted-to-GT distance (GT units); blue = lower error')
    fig.text(.5,.015,'Preselected office example, seed 0. Same query, camera, bounds and colour scale.\nError: GT-supported pixels. RGB: full query grid. No geometry cleanup.',ha='center',fontsize=10)
    fig.savefig(DEST/'common_start_geometry.png',dpi=180)
    plt.close(fig)
    meta['assets']={p.name:digest(p) for p in DEST.glob('*.png')}
    (DEST/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(meta['conditions'],indent=2))

if __name__=='__main__':main()
