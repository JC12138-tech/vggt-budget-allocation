"""GT-assisted multi-image patch recovery; additive, CPU-only diagnostic."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg, LinearOperator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.eth3d import read_calibration, nearest_depth
from vggt_budget.data import letterbox
from vggt_budget.planning import read_json, write_json

CFG = ROOT/'configs/view_information_v1.json'
OUT = ROOT/'outputs/view_information_v1'
DEST = ROOT/'results/view_information_v1'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def lum(rgb):
    return np.asarray(rgb, dtype=np.float64) @ np.array([.2126,.7152,.0722])

def resize(view, edge):
    rgb,tr = letterbox(view['image'], edge)
    return lum(rgb[:,tr['top']:tr['top']+tr['resized_height'],
                   tr['left']:tr['left']+tr['resized_width']].transpose(1,2,0)), tr

def resize_float(array, shape):
    return np.asarray(Image.fromarray(array.astype(np.float32), mode='F').resize(
        (shape[1],shape[0]),Image.Resampling.BICUBIC),dtype=np.float64)

def scaled_k(view, shape):
    return np.diag([shape[1]/view['width'],shape[0]/view['height'],1]) @ np.asarray(view['K'])

def plane_homography(q, s, n, qshape, sshape):
    qr, sr = np.asarray(q['w2c']), np.asarray(s['w2c'])
    rot = sr[:,:3] @ qr[:,:3].T
    trans = sr[:,3]-rot @ qr[:,3]
    return scaled_k(s,sshape) @ (rot+np.outer(trans,n)) @ np.linalg.inv(scaled_k(q,qshape))

def project(h, uv):
    out=np.column_stack([uv,np.ones(len(uv))]) @ h.T
    return out[:,:2]/out[:,2:]

def operator(h, box, sshape, size, quadrature=3, center_map=None):
    """Area-sample source pixels; coordinates are COLMAP pixel centers."""
    x,y=box
    corners=np.array([[x+.5,y+.5],[x+size-.5,y+.5],[x+.5,y+size-.5],[x+size-.5,y+size-.5]])
    bound=project(h,corners)
    lo=np.maximum(np.floor(bound.min(0)-2).astype(int),0)
    hi=np.minimum(np.ceil(bound.max(0)+2).astype(int),[sshape[1],sshape[0]])
    if (hi<=lo).any():return sparse.csr_matrix((0,size*size)),np.empty((0,2))
    xx,yy=np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]))
    centers=np.column_stack([xx.ravel()+.5,yy.ravel()+.5])
    offsets=(np.arange(quadrature)+.5)/quadrature-.5
    uv=[]
    inv=np.linalg.inv(h)
    for dy in offsets:
        for dx in offsets:
            uv.append(project(inv,centers+[dx,dy])-[x+.5,y+.5])
    uv=np.stack(uv,axis=1)
    valid_center=np.ones(len(centers),bool)
    if center_map is not None:
        exact,valid_center=center_map(centers)
        shift=exact-project(inv,centers)
        uv+=shift[:,None,:]
    keep=(valid_center & np.isfinite(uv).all((1,2)) & (uv>=0).all((1,2)) & (uv<size-1).all((1,2)))
    uv,centers=uv[keep],centers[keep]
    if not len(centers):return sparse.csr_matrix((0,size*size)),centers
    ix=np.floor(uv).astype(int); f=uv-ix
    rows=np.broadcast_to(np.arange(len(centers))[:,None],uv.shape[:2]).ravel()
    rr=[];cc=[];vv=[]
    for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
        rr.append(rows);cc.append(((ix[:,:,1]+dy)*size+ix[:,:,0]+dx).ravel())
        vv.append(((f[:,:,0] if dx else 1-f[:,:,0])*(f[:,:,1] if dy else 1-f[:,:,1])).ravel()/quadrature**2)
    a=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),
                       shape=(len(centers),size*size)).tocsr()
    assert np.max(np.abs(np.asarray(a.sum(1)).ravel()-1))<1e-10
    return a,centers

def select_patches(manifest, config):
    patches=[]; size=config['patch_size']; edge=config['reference_edge']
    for qid in manifest['query_ids']:
        view=next(v for v in manifest['views'] if v['id']==qid)
        high,_=resize(view,edge); low,_=resize(view,config['input_edge'])
        base=resize_float(low,high.shape)
        native=np.load(view['depth_npy'],mmap_mode='r')
        xx,yy=np.meshgrid((np.arange(high.shape[1])+.5)*view['width']/high.shape[1]-.5,
                          (np.arange(high.shape[0])+.5)*view['height']/high.shape[0]-.5)
        depth=native[np.rint(yy).astype(int),np.rint(xx).astype(int)].astype(np.float64)
        yy,xx=np.mgrid[:high.shape[0],:high.shape[1]]
        rays=np.stack([xx+.5,yy+.5,np.ones_like(xx)],axis=-1) @ np.linalg.inv(scaled_k(view,high.shape)).T
        candidates=[]
        for y in range(8,high.shape[0]-size-7,size//2):
            for x in range(8,high.shape[1]-size-7,size//2):
                d=depth[y:y+size,x:x+size]; r=rays[y:y+size,x:x+size]
                valid=np.isfinite(d)&(d>0)
                if valid.mean()<config['min_valid_fraction']:continue
                n=np.linalg.lstsq(r[valid],1/d[valid],rcond=None)[0]
                pred=1/(r@n)
                rel=np.full_like(d,np.inf)
                rel[valid]=np.abs(pred[valid]-d[valid])/d[valid]
                rmse=float(np.sqrt(np.mean(rel[valid]**2)))
                if rmse>config['max_plane_relative_rmse']:continue
                mask=valid & (rel<config['max_plane_relative_rmse'])
                mask[:5]=False;mask[-5:]=False;mask[:,:5]=False;mask[:,-5:]=False
                if mask.sum()<size*size*.05:continue
                gx,gy=np.gradient(base[y:y+size,x:x+size])
                texture=float(np.mean((gx*gx+gy*gy)[mask]))
                candidates.append((texture,x,y,n,rmse,mask))
        chosen=[]
        for tex,x,y,n,rmse,mask in sorted(candidates,key=lambda z:(-z[0],z[2],z[1])):
            if any(abs(x-p['x'])<size and abs(y-p['y'])<size for p in chosen):continue
            item={'qid':qid,'x':x,'y':y,'n':n.tolist(),'plane_relative_rmse':rmse,
                  'texture_low_resolution':tex,'shape':list(high.shape),'mask':mask,
                  'reference':high[y:y+size,x:x+size],'baseline':base[y:y+size,x:x+size]}
            chosen.append(item)
            if len(chosen)==config['patches_per_query']:break
        for i,p in enumerate(chosen):p['patch_id']=f'{qid}_{i}';patches.append(p)
    return patches

def exact_surface_center(q, s, patch, centers, sshape, dc, di, root, tolerance):
    # Predicted source z on the GT-fitted query plane.
    uv=centers*np.array([s['width']/sshape[1],s['height']/sshape[0]])
    rays=np.column_stack([uv,np.ones(len(uv))]) @ np.linalg.inv(np.asarray(s['K'])).T
    qr,sr=np.asarray(q['w2c']),np.asarray(s['w2c'])
    rot=sr[:,:3]@qr[:,:3].T; trans=sr[:,3]-rot@qr[:,3]
    ns=rot@np.asarray(patch['n']); rhs=1+ns@trans
    z=rhs/(rays@ns)
    name=Path(s['name']).name; info=di[name]; camera=dc[info['camera_id']]
    raw=root/'dslr_depth'/root.name/'ground_truth_depth'/info['name']
    assert raw.stat().st_size==camera.height*camera.width*4
    gt=np.memmap(raw,mode='r',dtype='<f4',shape=(camera.height,camera.width))
    coords=camera.img_from_cam(rays)-.5
    observed=nearest_depth(gt,coords)
    good=np.isfinite(observed)&(z>0)&(np.abs(observed-z)<=tolerance*z)
    safe_z=np.where(good,observed,z)
    source_xyz=rays*safe_z[:,None]
    query_xyz=(source_xyz-trans)@rot
    projected=query_xyz@scaled_k(q,patch['shape']).T
    exact=projected[:,:2]/projected[:,2:]
    native_uv=exact*np.array([q['width']/patch['shape'][1],q['height']/patch['shape'][0]])-.5
    query_depth=np.load(q['depth_npy'],mmap_mode='r')
    target_gt=nearest_depth(query_depth,native_uv)
    good &= np.isfinite(target_gt)&(query_xyz[:,2]>0)&(np.abs(target_gt-query_xyz[:,2])<=tolerance*query_xyz[:,2])
    return exact,good

def affine_normalize(b, prediction):
    if len(b)<32 or np.std(b)<1e-5:return b,1.,0.
    # Robust bounded global brightness correction, using low-detail query only.
    design=np.column_stack([b,np.ones(len(b))])
    weights=np.ones(len(b))
    coef=np.array([1.,0.])
    for _ in range(3):
        coef=np.linalg.lstsq(design*weights[:,None],prediction*weights,rcond=None)[0]
        coef=np.clip(coef,[.5,-.25],[2.,.25])
        residual=design@coef-prediction
        scale=max(.005,float(np.median(np.abs(residual))*1.4826))
        weights=np.sqrt(np.minimum(1,2*scale/np.maximum(np.abs(residual),1e-12)))
    return design@coef,float(coef[0]),float(coef[1])

def solve(a,b,baseline,count,config):
    x0=baseline.ravel(); lam=config['ridge']; calls=[0]
    def mv(x):return (a.T@(a@x))/count+lam*x
    linear=LinearOperator((len(x0),len(x0)),matvec=mv,dtype=np.float64)
    rhs=(a.T@b)/count+lam*x0
    diag=np.asarray(a.power(2).sum(axis=0)).ravel()/count+lam
    pre=LinearOperator(linear.shape,matvec=lambda x:x/diag,dtype=np.float64)
    def callback(x):calls[0]+=1
    x,info=cg(linear,rhs,x0=x0,rtol=config['cg_rtol'],atol=0,
              maxiter=config['cg_maxiter'],M=pre,callback=callback)
    assert np.isfinite(x).all()
    residual=float(np.linalg.norm(mv(x)-rhs)/max(np.linalg.norm(rhs),1e-12))
    return x.reshape(baseline.shape),{'cg_info':int(info),'iterations':calls[0],'relative_residual':residual}

def metrics(x,ref,mask):
    error=float(np.mean((x[mask]-ref[mask])**2))
    gx,gy=np.gradient(x); rx,ry=np.gradient(ref)
    grad=float(np.mean(((gx-rx)**2+(gy-ry)**2)[mask]))
    return {'mse':error,'psnr':float(-10*np.log10(max(error,1e-16))),'gradient_mse':grad}

def solve_robust(a,b,baseline,count,config):
    x=baseline.copy();statuses=[]
    for _ in range(config['robust_iterations']):
        residual=a@x.ravel()-b
        # IRLS for a smooth robust absolute-error penalty. No sharp reference.
        weight=np.sqrt(config['robust_delta']/np.sqrt(residual**2+config['robust_delta']**2))
        x,status=solve(a.multiply(weight[:,None]).tocsr(),b*weight,baseline,count,config)
        statuses.append(status)
    return x,{**statuses[-1],'outer_iterations':len(statuses),
              'all_inner_converged':all(s['cg_info']==0 for s in statuses)}

def validate(config):
    n=config['patch_size']; yy,xx=np.mgrid[:n,:n]
    ref=.5+.22*np.sin(.79*xx+.32*yy)+.16*np.cos(.41*xx-.91*yy)
    base=resize_float(resize_float(ref,(n//2,n//2)),ref.shape)
    mask=np.zeros((n,n),bool);mask[5:-5,5:-5]=True
    ops=[]
    for dx,dy in [(0,0),(.25,0),(0,.25),(.25,.25)]:
        h=np.array([[.5,0,dx],[0,.5,dy],[0,0,1.]])
        a,_=operator(h,(0,0),(n//2,n//2),n,config['footprint_quadrature'])
        ops.append(a)
    a=ops[0]; b=a@ref.ravel()
    one,si=solve(a,b,base,1,config)
    repeat,sr=solve(sparse.vstack([a]*4,format='csr'),np.tile(b,4),base,4,config)
    all_a=sparse.vstack(ops,format='csr'); shifted,ss=solve(all_a,all_a@ref.ravel(),base,4,config)
    assert np.max(np.abs(one-repeat))<1e-8
    assert metrics(shifted,ref,mask)['mse']<metrics(one,ref,mask)['mse']*.9
    test=np.array([[1.,3.],[20.,18.]])
    assert np.allclose(project(np.eye(3),test),test)
    q={'K':[[50,0,50],[0,50,50],[0,0,1]],'width':100,'height':100,
       'w2c':np.column_stack([np.eye(3),np.zeros(3)]).tolist()}
    angle=.2;rot=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    trans=np.array([.25,.1,.05]);s={**q,'w2c':np.column_stack([rot,trans]).tolist()}
    normal=np.array([.03,-.02,.5]);rays=np.column_stack([test,np.ones(len(test))])@np.linalg.inv(q['K']).T
    xyz=rays/(rays@normal)[:,None];other=xyz@rot.T+trans
    direct=other@np.array(s['K']).T;direct=direct[:,:2]/direct[:,2:]
    homography=project(plane_homography(q,s,normal,(100,100),(100,100)),test)
    assert np.max(np.abs(homography-direct))<1e-10
    normalized,gain,bias=affine_normalize(ref.ravel(),ref.ravel())
    assert np.max(np.abs(normalized-ref.ravel()))<1e-10
    result={'duplicate_max_abs_difference':float(np.max(np.abs(one-repeat))),
            'single_phase':metrics(one,ref,mask),'four_phases':metrics(shifted,ref,mask),
            'solvers':[si,sr,ss],'row_sum_identity':True,'homography_identity':True,
            'brightness_identity':True,'homography_vs_3d_projection_max_error':float(np.max(np.abs(homography-direct)))}
    write_json(DEST/'validation.json',result)
    print(json.dumps({'validation':result}),flush=True)
    return result

def prepare_scene(scene,config):
    path=ROOT/'results/mechanism_v1/plans'/f'{scene}.json'
    manifest=read_json(path)['manifest']
    patches=select_patches(manifest,config)
    folder=OUT/scene;folder.mkdir(parents=True,exist_ok=True)
    metadata=[]
    for p in patches:
        np.savez_compressed(folder/(p['patch_id']+'_patch.npz'),
                            **{k:p[k] for k in ['mask','reference','baseline']})
        metadata.append({k:v for k,v in p.items() if k not in ['mask','reference','baseline']})
    write_json(folder/'patches.json',metadata)
    print(json.dumps({'prepared':scene,'patches':len(patches),'queries':manifest['query_ids']}),flush=True)
    return manifest,patches

def build_scene(scene,config):
    folder=OUT/scene
    manifest=read_json(ROOT/'results/mechanism_v1/plans'/f'{scene}.json')['manifest']
    views={v['id']:v for v in manifest['views']}
    patches=read_json(folder/'patches.json')
    for p in patches:
        with np.load(folder/(p['patch_id']+'_patch.npz')) as a:
            p.update({k:a[k] for k in a.files})
    root=ROOT/'data/eth3d'/scene
    dc,di=read_calibration(root/'dslr_jpg'/scene/'dslr_calibration_jpg')
    start=time.monotonic(); total=0
    for vid,s in views.items():
        image,_=resize(s,config['input_edge'])
        for p in patches:
            dest=folder/'operators'/p['patch_id'];dest.mkdir(parents=True,exist_ok=True)
            if (dest/(vid+'.json')).exists():continue
            h=plane_homography(views[p['qid']],s,p['n'],p['shape'],image.shape)
            mapper=lambda centers:exact_surface_center(views[p['qid']],s,p,centers,image.shape,dc,di,root,
                                                       config['visibility_relative_tolerance'])
            a,uv=operator(h,(p['x'],p['y']),image.shape,config['patch_size'],config['footprint_quadrature'],mapper)
            if len(uv):
                xy=np.floor(uv).astype(int); b=image[xy[:,1],xy[:,0]]
                if vid!=p['qid']:b,gain,bias=affine_normalize(b,a@p['baseline'].ravel())
                else:gain,bias=1.,0.
            else:b=np.empty(0);gain,bias=1.,0.
            sparse.save_npz(dest/(vid+'.npz'),a)
            np.save(dest/(vid+'_b.npy'),b)
            write_json(dest/(vid+'.json'),{'rows':a.shape[0],'nonzeros':a.nnz,'gain':gain,'bias':bias})
            total+=a.shape[0]
        print(json.dumps({'operators':scene,'source':vid,'of':len(views),'seconds':round(time.monotonic()-start,1)}),flush=True)
    return manifest,patches

def run_scene(scene,config):
    folder=OUT/scene
    manifest,patches=build_scene(scene,config)
    dest=folder/'measurements.jsonl'
    done=set()
    if dest.exists():
        done={(r['patch_id'],r['seed'],r['views'],r['kind']) for r in
              (json.loads(s) for s in dest.read_text().splitlines())}
    counts=sorted(set([1]+[n for n in config['view_counts'] if n<=len(manifest['views'])]+[len(manifest['views'])]))
    for p in patches:
        ops={};obs={};path=folder/'operators'/p['patch_id']
        for v in manifest['views']:
            ops[v['id']]=sparse.load_npz(path/(v['id']+'.npz'))
            obs[v['id']]=np.load(path/(v['id']+'_b.npy'))
        baseline_score=metrics(p['baseline'],p['reference'],p['mask'])
        for seed in config['seeds']:
            context=sorted(v['id'] for v in manifest['views'] if v['id'] not in manifest['query_ids'])
            random.Random(seed).shuffle(context)
            order=manifest['query_ids']+context
            for n in counts:
                ids=([p['qid']] if n==1 else (manifest['query_ids']+sorted(context))
                     if n==len(manifest['views']) else order[:n])
                a=sparse.vstack([ops[i] for i in ids],format='csr')
                real_b=np.concatenate([obs[i] for i in ids])
                active=sum(ops[i].shape[0]>0 for i in ids)
                assert active>0
                for kind in ['real','real_robust','matched_forward_control']:
                    key=(p['patch_id'],seed,n,kind)
                    if key in done:continue
                    start=time.monotonic()
                    b=a@p['reference'].ravel() if kind=='matched_forward_control' else real_b
                    if kind=='real_robust':out,status=solve_robust(a,b,p['baseline'],active,config)
                    else:out,status=solve(a,b,p['baseline'],active,config)
                    row={'scene':scene,'qid':p['qid'],'patch_id':p['patch_id'],'seed':seed,
                         'views':n,'view_ids':ids,'kind':kind,'observations':a.shape[0],
                         'contributing_views':active,
                         'forward_model_mse':float(np.mean((a@p['reference'].ravel()-b)**2)),
                         'pixels':int(p['mask'].sum()),'baseline':baseline_score,
                         **metrics(out,p['reference'],p['mask']),**status,
                         'seconds':time.monotonic()-start}
                    with dest.open('a') as f:f.write(json.dumps(row)+'\n')
                    if seed==0 and n in [4,8,16,counts[-1]]:
                        np.save(folder/f'{p["patch_id"]}_{kind}_{n}.npy',out)
        print(json.dumps({'scored':scene,'patch':p['patch_id']}),flush=True)

def freeze(config):
    if (DEST/'freeze.json').exists():check();print('Existing freeze verified, not overwritten.');return
    for scene in config['development_scenes']:
        rows=[json.loads(s) for s in (OUT/scene/'measurements.jsonl').read_text().splitlines()]
        count=len(read_json(ROOT/'results/mechanism_v1/plans'/f'{scene}.json')['manifest']['views'])
        settings=len(set([1]+[n for n in config['view_counts'] if n<=count]+[count]))
        expected=len(read_json(OUT/scene/'patches.json'))*len(config['seeds'])*settings*3
        assert len(rows)==expected and all(r['cg_info']==0 and r.get('all_inner_converged',True) for r in rows)
    paths=['configs/view_information_v1.json','scripts/view_information.py','docs/VIEW_INFORMATION_PROTOCOL.md']
    paths+=['vggt_budget/eth3d.py','vggt_budget/data.py']
    paths += [f'results/mechanism_v1/plans/{s}.json' for s in config['development_scenes']+config['evaluation_scenes']]
    record={'source_sha256':{p:sha(ROOT/p) for p in paths},'config':config,
            'chamfer_measurements_sha256':sha(ROOT/'results/chamfer_v1/measurements.json'),
            'patches_sha256':{},'scope':config['scope'],'evaluation_started':False}
    for s in config['development_scenes']+config['evaluation_scenes']:
        for p in (OUT/s).glob('*_patch.npz'):
            record['patches_sha256'][str(p.relative_to(ROOT))]=sha(p)
        p=OUT/s/'patches.json';record['patches_sha256'][str(p.relative_to(ROOT))]=sha(p)
    write_json(DEST/'freeze.json',record)

def check():
    f=read_json(DEST/'freeze.json')
    for p,d in {**f['source_sha256'],**f['patches_sha256']}.items():assert sha(ROOT/p)==d,p
    assert sha(ROOT/'results/chamfer_v1/measurements.json')==f['chamfer_measurements_sha256']
    return f

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['validate','prepare','development','freeze','evaluation','check'])
    args=parser.parse_args();config=read_json(CFG)
    DEST.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='validate':validate(config)
    elif args.action=='prepare':
        assert not (DEST/'freeze.json').exists(),'Preparation is frozen; use existing patches.'
        for s in config['development_scenes']+config['evaluation_scenes']:prepare_scene(s,config)
    elif args.action=='freeze':freeze(config)
    elif args.action=='check':check();print('Frozen sources and patches verified.')
    else:
        if args.action=='evaluation':check()
        for s in config[args.action+'_scenes']:run_scene(s,config)

if __name__=='__main__':main()
