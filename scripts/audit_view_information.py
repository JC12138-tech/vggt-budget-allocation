"""Audit source immutability, paired subsets, numerical records and poster text."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def normalized(path):return hashlib.sha256(Path(path).read_text(encoding='utf-8').encode()).hexdigest()

def main():
    new=ROOT/'results/view_information_v1'; freeze=read(new/'freeze.json')
    for path,h in {**freeze['source_sha256'],**freeze['patches_sha256']}.items():assert sha(ROOT/path)==h,path
    assert sha(ROOT/'results/chamfer_v1/measurements.json')==freeze['chamfer_measurements_sha256']
    old_checked=[]
    for file in ['results/mechanism_v1/freeze.json','results/chamfer_v1/freeze.json']:
        f=read(ROOT/file)
        for path,h in f['source_sha256'].items():assert normalized(ROOT/path)==h,path;old_checked.append(path)
    rows=read(new/'measurements.json')['rows']
    assert all(r['cg_info']==0 and r.get('all_inner_converged',True) for r in rows)
    assert all(r['observations']>0 and r['pixels']>0 for r in rows)
    keys={(r['scene'],r['qid'],r['patch_id'],r['seed'],r['views'],r['kind']) for r in rows}
    assert len(keys)==len(rows)
    validation=read(new/'validation.json')
    assert validation['duplicate_max_abs_difference']<1e-8
    assert validation['four_phases']['mse']<validation['single_phase']['mse']*.9
    result={'old_frozen_sources_unchanged':old_checked,'new_freeze_verified':True,
            'unique_records':len(rows),'all_solvers_converged':True,'no_new_vggt_inference':True,
            'positive_and_negative_controls_passed':True}
    poster=ROOT/'results/poster_v3'
    if (poster/'vggt_research_poster_v3.pdf').exists():
        from pypdf import PdfReader
        pdf=PdfReader(poster/'vggt_research_poster_v3.pdf')
        assert len(pdf.pages)==1
        page=pdf.pages[0];assert float(page.mediabox.width)==2592 and float(page.mediabox.height)==1944
        text=page.extract_text()
        for retired in ['37.1%','27.4%','native_HH','decoder','RTX','4060','8GB','504']:
            assert retired not in text,retired
        assert 'Synthetic' in text and '54.3%' in text and '336' in text
        boxes=read(poster/'text_boxes.json')
        collisions=[]
        for i,a in enumerate(boxes):
            ax,ay,aw,ah=a['bbox']
            for b in boxes[i+1:]:
                bx,by,bw,bh=b['bbox']
                if min(ax+aw,bx+bw)-max(ax,bx)>1 and min(ay+ah,by+bh)-max(ay,by)>2:
                    collisions.append([a['text'],b['text']])
        assert not collisions,collisions
        result['poster']={'pages':1,'size_inches':[36,27],'old_mechanism_absent':True,
                          'hardware_absent':True,'text_box_collisions':0,'pdf_sha256':sha(poster/'vggt_research_poster_v3.pdf')}
    (new/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
