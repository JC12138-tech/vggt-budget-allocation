"""Replace retired mechanism panels with the additional-image diagnostic."""
from __future__ import annotations
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import build_research_poster as base

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results/poster_v3';OUT=ROOT/'output/pdf'
W,H=2592,1944;base.W,base.H=W,H
INK='#173340';TEAL='#087F83';BLUE='#657F9F';ORANGE='#C48939';MUTED='#526771';GRID='#D9E3E6';PALE='#EDF5F3'
TITLE='More Images or Higher Resolution?'

def rows(path):
    with (ROOT/path).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

class Poster(base.Poster):
    def __init__(self,path):
        self.c=canvas.Canvas(str(path),pagesize=(W,H),pageCompression=1,invariant=1)
        self.c.setTitle(TITLE);self.c.setAuthor('Junchi Fan and Chenzhe Zhang')
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="36in" height="27in" viewBox="0 0 {W} {H}">',f'<title>{html.escape(TITLE)}</title>']
        self.texts=[]
    def heading(self,x,y,num,title):
        self.text(x,y,num,28,True,TEAL)
        self.text(x+60,y-2,title,36,True,INK,max_width=732)
        self.line(x,y+55,x+792,y+55,GRID,2)
    def point(self,x,y,text):
        self.text(x,y,'•',28,True,TEAL)
        return self.paragraph(x+28,y,text,764,27,38,INK)

def main():
    DEST.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    fonts=Path('C:/Windows/Fonts')
    if fonts.exists():regular,bold=fonts/'arial.ttf',fonts/'arialbd.ttf'
    else:regular,bold=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
    pdfmetrics.registerFont(TTFont('Poster',str(regular)));pdfmetrics.registerFont(TTFont('PosterBold',str(bold)))
    policies=rows('results/chamfer_v1/policy_summary.csv')
    budget=[]
    for b in [.5,1,2,4,8,10]:
        score=lambda pol:float(next(r for r in policies if r['grid']=='expanded' and r['policy']==pol and float(r['budget_seconds'])==b)['overall'])
        budget.append((b,100*(1-score('more_pixels')/score('more_views'))))
    summary=rows('results/view_information_v1/summary.csv')
    info={}
    for kind in ['real_robust','matched_forward_control']:
        seq=sorted([(int(r['views']),float(r['mse'])) for r in summary if r['kind']==kind and int(r['views'])>=4])
        info[kind]=[(n,e/seq[0][1]) for n,e in seq]
    contrasts=rows('results/view_information_v1/contrasts.csv')
    c={kind:next(r for r in contrasts if r['kind']==kind and r['from_views']=='4' and r['to_views']=='16') for kind in info}
    pdf=OUT/'vggt_research_poster_v3.pdf';svg=OUT/'vggt_research_poster_v3.svg';p=Poster(pdf)
    p.rect(0,0,W,H,'#FFFFFF');p.rect(0,0,W,15,TEAL)
    p.text(60,48,TITLE,82,True,INK,max_width=2472)
    p.text(63,151,'Compute allocation and complementary information in frozen VGGT',34,False,MUTED)
    p.text(63,211,'Junchi Fan  |  Chenzhe Zhang  ·  Carnegie Mellon University',27,False,INK)
    p.text(2532,211,'16-825 Learning for 3D Vision',25,False,MUTED,anchor='end')
    for x in [876,1716]:p.line(x,300,x,1810,GRID,1.5)

    x=60;p.heading(x,302,'01','Question & experiment')
    p.point(x,395,'Under the same time limit, should VGGT process more images or larger inputs?')
    p.image(ROOT/'results/figure_drafts_v3/assets/input.jpg',x,505,792,350)
    p.text(x+396,870,'Real ETH3D input photograph',25,False,MUTED,anchor='middle')
    p.rect(x,947,792,125,PALE)
    p.text(x+35,970,'Images',30,True,INK);p.arrow(x+155,1000,x+243,TEAL)
    p.text(x+270,970,'Frozen VGGT',30,True,INK);p.arrow(x+500,1000,x+575,TEAL)
    p.text(x+595,970,'3D points',30,True,INK)
    p.text(x+396,1031,'Depth + camera predictions → common-query geometry',24,False,MUTED,anchor='middle')
    p.point(x,1130,'Vary image count and input size: 4–all images; 224 / 336 / 518 pixels.')
    p.point(x,1237,'Keep the same 3 query images. Measure aligned Chamfer on 6 evaluation scenes.')
    p.text(x,1400,'One scene, the same 4-second limit',29,True,INK)
    assets=ROOT/'results/figure_drafts_v3/assets'
    for xx,name,label,score in [(x,'more_views_dense.png','26 images · 336 px','Chamfer 0.160'),(x+406,'more_pixels_dense.png','8 images · 518 px','Chamfer 0.058')]:
        p.image(assets/name,xx,1472,386,245)
        p.text(xx+193,1732,label,25,True,INK,anchor='middle')
        p.text(xx+193,1771,score,24,False,MUTED,anchor='middle')

    x=900;p.heading(x,302,'02','Budget result')
    p.point(x,395,'Resolution priority gives lower mean 3D error across the tested time limits.')
    p.text(x,519,'Reduction in mean Chamfer (%)',28,True,INK)
    lx,rx,top=x+85,x+742,622
    for tick in [0,20,40,60,80]:
        xx=lx+(rx-lx)*tick/80;p.line(xx,top-22,xx,top+571,GRID,1)
        p.text(xx,top+600,str(tick),24,False,MUTED,anchor='middle')
    for i,(b,gain) in enumerate(budget):
        y=top+i*99
        p.text(lx-20,y+12,f'{b:g}s',25,True,MUTED,anchor='end')
        width=(rx-lx)*gain/80;p.rect(lx,y,width,55,TEAL)
        p.text(lx+width+12,y+12,f'{gain:.1f}',26,True,TEAL)
    p.rect(x,1321,792,178,PALE)
    p.text(x+30,1346,'54.3%',70,True,TEAL)
    p.text(x+290,1361,'lower mean 3D error',31,True,INK)
    p.text(x+290,1412,'at a 4-second budget',29,False,INK)
    p.point(x,1565,'Compare image-count priority with resolution priority under each time cap.')
    p.point(x,1675,'Each policy maximizes its priority first, then the other input variable.')
    p.text(x,1792,'Median forward-time rule; 0.5 s is timing-sensitive.',22,False,MUTED)

    x=1740;p.heading(x,302,'03','Probe the explanation')
    p.point(x,395,'Do additional low-resolution images still carry recoverable detail?')
    p.point(x,497,'Fix 336-pixel inputs. Recover the same 36 surface patches using GT geometry.')
    p.text(x,625,'Real photos versus ideal image formation',28,True,INK)
    lx,rx,ty,by=x+105,x+744,755,1143
    vals=[v for seq in info.values() for _,v in seq];lo=max(0,min(vals)*.85);hi=max(vals)*1.12
    xx=lambda n:lx+(n-4)/12*(rx-lx);yy=lambda e:by-(e-lo)/(hi-lo)*(by-ty)
    for i in range(5):
        val=lo+(hi-lo)*i/4;y=yy(val);p.line(lx,y,rx,y,GRID,1)
        p.text(lx-14,y-10,f'{val:.2f}',22,False,MUTED,anchor='end')
    p.text(x,697,'Patch error relative to 4 images ↓',24,False,MUTED)
    for n in [4,8,12,16]:p.text(xx(n),by+23,str(n),24,False,MUTED,anchor='middle')
    p.text((lx+rx)/2,by+67,'Number of input images',25,False,MUTED,anchor='middle')
    for kind,color in [('real_robust',ORANGE),('matched_forward_control',TEAL)]:
        seq=info[kind]
        for (n0,e0),(n1,e1) in zip(seq,seq[1:]):p.line(xx(n0),yy(e0),xx(n1),yy(e1),color,4)
        for n,e in seq:p.rect(xx(n)-6,yy(e)-6,12,12,color)
    p.line(x+30,1264,x+85,1264,ORANGE,4);p.text(x+104,1250,'Real photographs: robust recovery',25,True,ORANGE)
    p.line(x+30,1310,x+85,1310,TEAL,4);p.text(x+104,1296,'Synthetic matched-forward control',25,True,TEAL)
    p.text(x,1392,'4 → 16 images',30,True,INK)
    for y,kind,label in [(1450,'real_robust','Real-photo patch error'),(1497,'matched_forward_control','Synthetic-control error')]:
        change=float(c[kind]['mse_change_percent']);p.text(x,y,f'{label}: {change:+.1f}%',27,False,INK)
    p.point(x,1582,'This diagnostic tests usable detail; it does not establish an information ceiling or a VGGT fusion bottleneck.')
    p.text(x,1734,'GT-assisted patch recovery is not a budget competitor.',22,False,MUTED)
    p.text(x,1770,'Synthetic measurements are generated from the reference.',22,False,MUTED)

    p.line(60,1840,2532,1840,GRID,1.5)
    p.text(60,1864,'[1] VGGT, CVPR 2025.  [2] ETH3D, CVPR 2017.  [3] EpiMISR, IEEE Access 2024.  [4] Farsiu et al., TIP 2004.',18,False,MUTED)
    p.text(60,1899,'Visible-query geometry; post-hoc diagnostic on previously examined scenes. Images: ETH3D, CC BY-NC-SA 4.0.',18,False,MUTED)
    p.save(svg)
    for path in [pdf,svg]:shutil.copy2(path,DEST/path.name)
    write=lambda file,obj:(DEST/file).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write('text_boxes.json',p.texts)
    write('provenance.json',{'size_inches':[36,27],'retired_mechanism_excluded':True,'hardware_excluded':True,
         'sources':{s:base.sha(ROOT/s) for s in ['results/chamfer_v1/policy_summary.csv','results/view_information_v1/summary.csv','results/view_information_v1/contrasts.csv']},
         'pdf_sha256':base.sha(pdf),'svg_sha256':base.sha(svg),'budget_gains':budget,'new_diagnostic_contrasts':c})
    print(json.dumps({'pdf':str(pdf),'svg':str(svg),'text_boxes':len(p.texts)},ensure_ascii=False))

if __name__=='__main__':main()
