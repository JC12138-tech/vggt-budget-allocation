"""Concise common-start poster; runtime is a small measured supplement."""
from pathlib import Path
import json
import shutil
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from build_research_poster_v4 import Poster, ROOT, INK, TEAL, BLUE, MUTED, GRID, PALE
from build_research_poster import sha

DEST=ROOT/'results/poster_v5'
OUT=ROOT/'output/pdf'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))

def main():
    DEST.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    fonts=Path('C:/Windows/Fonts')
    if fonts.exists():regular,bold=fonts/'arial.ttf',fonts/'arialbd.ttf'
    else:regular,bold=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
    pdfmetrics.registerFont(TTFont('Poster',str(regular)))
    pdfmetrics.registerFont(TTFont('PosterBold',str(bold)))
    summary=read(ROOT/'results/common_start_v1/summary.json')
    validation=read(ROOT/'results/common_start_v1/validation.json')
    assert validation['status']=='passed' and validation['summary_sha256']==sha(ROOT/'results/common_start_v1/summary.json')
    starts=summary['starts'];assets=DEST/'assets';geo=read(assets/'provenance.json')
    both=all(s['resolution_reduction_percent']>s['images_reduction_percent'] for s in starts)
    headline='Higher resolution gives larger mean 3D gains' if both else 'The better allocation depends on the starting point'
    pdf=OUT/'vggt_research_poster_v5.pdf';svg=OUT/'vggt_research_poster_v5.svg'
    p=Poster(pdf)
    p.rect(0,0,2592,1944,'#FFFFFF')
    p.text(60,46,'More Images or Higher Resolution?',82,True,INK)
    p.text(60,157,'Image Count vs. Resolution in VGGT 3D Reconstruction',43,False,TEAL)
    p.text(60,229,'Junchi Fan · Chenzhe Zhang     |     Carnegie Mellon University · 16-825',29,False,MUTED)
    p.rect(60,298,2472,144,PALE)
    p.text(90,322,headline,54,True,TEAL,max_width=2412)
    p.text(90,391,'Measured on six ETH3D scenes, from 4-image and 8-image starting configurations.',29,False,INK)

    p.heading(60,492,'01','Question & experiment')
    p.point(60,585,'Where should the same extra image tokens go?',size=33)
    p.point(60,681,'Start from identical images; change one factor.',size=28)
    for xx,label in [(60,'Common start'),(347,'Add images'),(610,'Raise resolution')]:
        p.text(xx,796,label,26,True,INK)
    for yy,s in [(862,starts[0]),(1021,starts[1])]:
        n=s['baseline'];a=s['conditions']
        p.rect(60,yy-12,792,80,PALE)
        for xx,text,col in [(78,f'{n} × 336',INK),(365,f"{a['images']['views']} × 336",BLUE),(628,f'{n} × 504',TEAL)]:
            p.text(xx,yy+5,text,35,True,col)
        p.text(60,yy+88,f"Both paths add {a['images']['image_patch_tokens']-a['baseline']['image_patch_tokens']:,} patch tokens.",27,False,MUTED)
    p.text(60,1184,'Labels: number of images × input edge (px).',25,False,MUTED)
    p.text(60,1240,'Patch tokens = N × (R / 14)²',31,True,INK)
    p.point(60,1320,'Frozen VGGT; same 3 query regions for evaluation.',size=27)
    p.text(60,1430,'6 scenes · 3 paired trials per scene',27,True,INK)
    p.text(60,1474,'Equal patch tokens; measured runtime may differ.',24,False,MUTED)

    p.heading(900,492,'02','Results: gains from the same baseline',width=1632)
    p.text(900,585,'Chamfer error reduction (%) ↑',32,True,INK)
    p.text(900,632,'More reduction = better reconstruction',25,False,MUTED)
    for xx,col,label in [(900,BLUE,'Add images'),(1280,TEAL,'Raise resolution')]:
        p.rect(xx,688,21,21,col);p.text(xx+32,683,label,27,True,col)
    left,right,top,bottom=988,1670,784,1198
    maximum=max(s[a+'_reduction_percent'] for s in starts for a in ('images','resolution'))
    minimum=min(0,min(s[a+'_reduction_percent'] for s in starts for a in ('images','resolution')))
    assert minimum>=0,'Revise chart explicitly if either arm increases aggregate error'
    axismax=max(50,10*(int(maximum/10)+2))
    for tick in range(0,axismax+1,10):
        yy=bottom-tick/axismax*(bottom-top)
        p.line(left,yy,right,yy,GRID,1)
        p.text(left-20,yy-12,str(tick),24,False,MUTED,anchor='end')
    p.line(left,bottom,right,bottom,MUTED,2)
    for j,s in enumerate(starts):
        center=left+(j+.5)*(right-left)/2
        for offset,arm,col in [(-70,'images',BLUE),(70,'resolution',TEAL)]:
            c=s['conditions'][arm];val=s[arm+'_reduction_percent'];height=val/axismax*(bottom-top)
            p.rect(center+offset-42,bottom-height,84,height,col)
            p.text(center+offset,bottom-height-42,f'{val:.1f}%',31,True,col,anchor='middle')
            p.text(center+offset,1225,f"{c['views']} × {c['long_edge']}",24,True,col,anchor='middle')
        p.text(center,1270,f"Start: {s['baseline']} × 336",28,True,INK,anchor='middle')
        p.text(center,1315,f"Baseline CD: {s['conditions']['baseline']['chamfer']:.3f}",23,False,MUTED,anchor='middle')
    p.text(900,1364,'Six-scene mean error; same baseline within each pair.',23,False,MUTED)
    p.text(900,1398,f"Resolution lower in {starts[0]['resolution_lower_error_scenes']}/6 scenes (4-start), {starts[1]['resolution_lower_error_scenes']}/6 (8-start).",23,False,INK,max_width=792)
    p.text(900,1435,'Measured forward time (images / resolution):',23,True,INK)
    for y,s in zip([1468,1501],starts):
        c=s['conditions']
        p.text(900,y,f"{s['baseline']}-image start: {c['images']['seconds']:.2f} s / {c['resolution']['seconds']:.2f} s",24,False,MUTED)

    x=1740
    p.text(x,585,'Real reconstructed geometry',31,True,INK)
    p.text(x,632,'Office, seed 0; same camera & colour scale',24,False,MUTED)
    p.text(x+192,680,'3D error',25,True,INK,anchor='middle')
    p.text(x+600,680,'RGB point cloud',25,True,INK,anchor='middle')
    for y,condition,label,col in [(724,'base8','Start',INK),(960,'images8','Add images',BLUE),(1196,'resolution8','Raise resolution',TEAL)]:
        c=geo['conditions'][condition]
        p.text(x,y,f"{label}: {c['views']} × {c['long_edge']}",27,True,col)
        p.text(x+792,y+4,f"Chamfer = {c['chamfer']:.4f}",21,False,MUTED,anchor='end')
        p.image(assets/f'{condition}_error.png',x,y+37,384,185)
        p.image(assets/f'{condition}_rgb.png',x+408,y+37,384,185)
    p.image(assets/'error_colourbar.png',x+100,1440,592,22)
    for val,label in [(0,'0'),(.1,'0.1'),(.25,'0.25'),(.5,'≥0.5')]:
        p.text(x+100+val/.5*592,1471,label,20,False,MUTED,anchor='middle')
    p.text(x,1502,'Chamfer: 3 queries. Colours: query 1 pred-to-GT (GT units).',21,False,MUTED)
    p.text(x,1528,'Error: GT-supported pixels. RGB: full query grid.',19,False,MUTED)

    p.heading(60,1555,'03','Why? Three hypotheses remain open',width=2472)
    p.text(60,1640,'Mechanism experiments have not yet established the cause.',31,True,INK)
    for x,title in [(60,'VGGT encoding / fusion'),(900,'Geometric precision limits [3]'),(1740,'Correlated added observations')]:
        p.rect(x,1701,792,86,PALE)
        p.text(x+22,1726,title,30,True,TEAL,max_width=748)
    p.line(60,1880,2532,1880,GRID,1.5)
    p.text(60,1895,'[1] VGGT, CVPR 2025.  [2] ETH3D, CVPR 2017.  [3] Gallup et al., Variable Baseline/Resolution Stereo, CVPR 2008.',18,False,MUTED)
    p.text(60,1920,'Scope: shared visible geometry, pooled Sim(3), unsquared Chamfer. Tokens include canvas padding; exclude special tokens. Images: ETH3D, CC BY-NC-SA 4.0.',16,False,MUTED)
    p.save(svg)
    for path in (pdf,svg):shutil.copy2(path,DEST/path.name)
    sources=[ROOT/'results/common_start_v1/summary.json',ROOT/'results/common_start_v1/validation.json',assets/'provenance.json']
    sources += [ROOT/'scripts'/s for s in ('analyze_common_start.py','build_common_start_visuals.py','build_research_poster_v5.py')]
    sources += list(assets.glob('*.png'))
    (DEST/'text_boxes.json').write_text(json.dumps(p.texts,indent=2)+'\n',encoding='utf-8')
    provenance={'size_inches':[36,27],'headline':headline,'fresh_evaluation_runs':108,'sources':{s.relative_to(ROOT).as_posix():sha(s) for s in sources},
        'pdf_sha256':sha(pdf),'svg_sha256':sha(svg),'primary_figure':'Percentage reduction from each shared baseline; matched added patch tokens',
        'old_budget_curves_excluded':True,'timing_supplement_only':True,'hardware_excluded':True,
        'qualitative_selection':'Predeclared office / seed 0 / baseline 8','all_three_conditions_same_display':True,
        'qualitative_chamfer_labels':{k:{'value':c['chamfer'],'formatted':f"{c['chamfer']:.4f}"} for k,c in geo['conditions'].items()},
        'qualitative_chamfer_scope':'Office seed 0, pooled three-query unsquared bidirectional Chamfer after Sim(3), GT units; images show the first query'}
    (DEST/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(provenance,indent=2))

if __name__=='__main__':main()
