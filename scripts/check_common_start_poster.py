"""Check final PDF geometry, text collisions, figure sources and result labels."""
import hashlib
import json
from pathlib import Path
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results/poster_v5'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=read(DEST/'provenance.json')
    for path,h in p['sources'].items():assert sha(ROOT/path)==h,path
    pdf=DEST/'vggt_research_poster_v5.pdf'
    assert sha(pdf)==p['pdf_sha256']==sha(ROOT/'output/pdf'/pdf.name)
    reader=PdfReader(pdf)
    assert len(reader.pages)==1
    page=reader.pages[0]
    assert float(page.mediabox.width)==2592 and float(page.mediabox.height)==1944
    text=page.extract_text()
    for s in read(ROOT/'results/common_start_v1/summary.json')['starts']:
        for arm in ('images','resolution'):
            assert f"{s[arm+'_reduction_percent']:.1f}%" in text
    for old in ('Inference time budget','More images first','Higher resolution first','RTX'):
        assert old not in text,old
    boxes=read(DEST/'text_boxes.json');overlaps=[]
    for i,a in enumerate(boxes):
        x,y,w,h=a['bbox']
        for b in boxes[i+1:]:
            xx,yy,ww,hh=b['bbox']
            if min(x+w,xx+ww)-max(x,xx)>1 and min(y+h,yy+hh)-max(y,yy)>1:
                overlaps.append([a['text'],b['text']])
    assert not overlaps,overlaps
    geo=read(DEST/'assets/provenance.json')
    assert geo['baseline']==8 and geo['scene']=='office' and geo['seed']==0
    for c in geo['conditions'].values():
        assert f"Chamfer = {c['chamfer']:.4f}" in text
    assert 'Chamfer: 3 queries.' in text
    assert all(c['shared_rgb_error_geometry_verified'] for c in geo['conditions'].values())
    for name,h in geo['assets'].items():assert sha(DEST/'assets'/name)==h,name
    validation={'status':'passed','pages':1,'size_inches':[36,27],'text_overlap_count':0,
        'sources_verified':len(p['sources']),'data_labels_verified':True,'old_budget_chart_excluded':True,
        'same_camera_scale_bounds_verified':True,'qualitative_chamfer_labels_verified':3,'pdf_sha256':sha(pdf),
        'visual_inspection':'See final rendered PNG; manual inspection required separately.'}
    (DEST/'validation.json').write_text(json.dumps(validation,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(validation))

if __name__=='__main__':main()
