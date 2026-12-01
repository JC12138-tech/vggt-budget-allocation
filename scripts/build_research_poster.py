"""Create a print-ready scientific poster from audited measurements, CPU only.

PDF and SVG contain native text, shapes and data marks. Only real RGB/point-cloud
illustrations are raster. No inference or frozen experiment files are modified.
"""
from __future__ import annotations
import base64
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from vggt_budget.data import letterbox
from export_poster_visuals import unproject, render, display_bounds

DEST=ROOT/'results/poster_v1'
DELIVERY=ROOT/'output/pdf'
W,H=3456,2592  # 48 x 36 inches, 72 points per inch
INK='#18323C'; TEAL='#167B80'; NAVY='#12323D'; MUTED='#587079'
PALE='#EAF3F1'; GRID='#D6E0E3'; ORANGE='#CF8D49'; SLATE='#8B9DA7'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def native_path(path):
    if sys.platform=='win32' and path.startswith('/mnt/'):
        return Path(path[5].upper()+':/'+path[7:])
    return Path(path)


def assets():
    folder=ROOT/'outputs/mechanism_v1/office'
    rows=[json.loads(x) for x in (folder/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    row=next(r for r in rows if r['condition']=='native_HH' and r['seed']==0)
    plan=read(ROOT/'results/mechanism_v1/plans/office.json')
    lookup={v['id']:v for v in plan['manifest']['views']}
    transforms=read(folder/(row['id']+'.transforms.json'))
    path=folder/(row['id']+'.npz')
    assert sha(path)==row['chamfer']['prediction_sha256']
    xyz,colors=[],[]
    with np.load(path) as a:
        for i,vid in enumerate(row['view_ids']):
            rgb,tr=letterbox(native_path(lookup[vid]['image']),504)
            assert tr==transforms[i]
            vv,uu=np.mgrid[tr['top']:tr['top']+tr['resized_height']:2,
                           tr['left']:tr['left']+tr['resized_width']:2]
            u,v=uu.ravel(),vv.ravel()
            good=np.isfinite(a['depth'][i,v,u]) & (a['depth'][i,v,u]>0)
            u,v=u[good],v[good]
            points=unproject(a['depth'][i],a['intrinsics'][i],a['extrinsics_w2c'][i],u,v)
            xyz.append(points)
            colors.append(np.rint(rgb[:,v,u].T*255).astype(np.uint8))
        first_count=len(xyz[0])
        tr=transforms[0]
        d=a['depth'][0,tr['top']:tr['top']+tr['resized_height'],tr['left']:tr['left']+tr['resized_width']]
        scale=float(np.median(d[np.isfinite(d)&(d>0)]))
        pose=a['extrinsics_w2c'][0]
        cloud=(np.concatenate(xyz)@pose[:,:3].T+pose[:,3])/scale
    bounds=display_bounds(cloud[:first_count])
    img=render(cloud,np.concatenate(colors),(1500,1000),bounds=bounds)
    img.save(DEST/'office_native504_cloud.png')
    with Image.open(native_path(lookup[row['query_ids'][0]]['image'])) as source:
        rgb=source.convert('RGB')
        rgb.thumbnail((1500,1000))
        rgb.save(DEST/'office_input.jpg',quality=94)
    return {'scene':'office','condition':'native_HH','seed':0,'setting_id':row['id'],
            'prediction_sha256':sha(path),'points':len(cloud),'display_bounds':bounds,
            'display':'first-camera median-depth normalization; yaw 12, pitch -5; all four views; no GT alignment or cleanup; point splats, no mesh'}


class Poster:
    def __init__(self,path):
        self.c=canvas.Canvas(str(path),pagesize=(W,H),pageCompression=1)
        self.c.setTitle('More Views or More Pixels? - Visual Detail and Token-Grid Sensitivity in VGGT')
        self.c.setAuthor('Junchi Fan and Chenzhe Zhang')
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="48in" height="36in" viewBox="0 0 {W} {H}">']
        self.texts=[]
    def rect(self,x,y,w,h,fill,stroke=None,sw=1):
        self.c.setFillColor(HexColor(fill))
        if stroke:self.c.setStrokeColor(HexColor(stroke));self.c.setLineWidth(sw)
        self.c.rect(x,H-y-h,w,h,stroke=bool(stroke),fill=1)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke or "none"}" stroke-width="{sw}"/>')
    def line(self,x1,y1,x2,y2,color=GRID,width=2):
        self.c.setStrokeColor(HexColor(color));self.c.setLineWidth(width)
        self.c.line(x1,H-y1,x2,H-y2)
        self.svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    def text(self,x,y,t,size=32,bold=False,color=INK,max_width=None,anchor='start'):
        font='PosterBold' if bold else 'Poster'
        width=pdfmetrics.stringWidth(t,font,size)
        assert max_width is None or width<=max_width+.1,(t,width,max_width)
        left=x-width if anchor=='end' else x-width/2 if anchor=='middle' else x
        assert 0<=left and left+width<=W and y>=0 and y+size<=H,(t,left,y,width)
        self.c.setFillColor(HexColor(color));self.c.setFont(font,size)
        self.c.drawString(left,H-y-size*.82,t)
        self.svg.append(f'<text x="{x}" y="{y+size*.82}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{html.escape(t)}</text>')
        self.texts.append({'text':t,'bbox':[left,y,width,size],'size':size})
    def paragraph(self,x,y,t,w,size=32,leading=42,color=INK,bold=False):
        font='PosterBold' if bold else 'Poster'
        for para in t.split('\n'):
            line=''
            for word in para.split():
                trial=(line+' '+word).strip()
                if pdfmetrics.stringWidth(trial,font,size)>w and line:
                    self.text(x,y,line,size,bold,color,max_width=w);y+=leading;line=word
                else:line=trial
            if line:self.text(x,y,line,size,bold,color,max_width=w);y+=leading
        return y
    def image(self,path,x,y,w,h):
        with Image.open(path) as im:
            iw,ih=im.size
            scale=min(w/iw,h/ih);dw,dh=iw*scale,ih*scale
        xx,yy=x+(w-dw)/2,y+(h-dh)/2
        self.c.drawImage(ImageReader(str(path)),xx,H-yy-dh,dw,dh,mask='auto')
        mime='image/jpeg' if str(path).endswith('.jpg') else 'image/png'
        data=base64.b64encode(Path(path).read_bytes()).decode()
        self.svg.append(f'<image x="{xx}" y="{yy}" width="{dw}" height="{dh}" xlink:href="data:{mime};base64,{data}"/>')
    def arrow(self,x1,y,x2,color=TEAL):
        self.line(x1,y,x2,y,color,4)
        self.line(x2-14,y-9,x2,y,color,4);self.line(x2-14,y+9,x2,y,color,4)
    def section(self,x,y,number,title):
        self.text(x,y,f'{number} /',29,True,TEAL)
        self.text(x+84,y-2,title,39,True,max_width=968)
        self.line(x,y+58,x+1052,y+58,TEAL,4)
    def save(self,path):
        self.c.showPage();self.c.save()
        self.svg.append('</svg>')
        Path(path).write_text('\n'.join(self.svg),encoding='utf-8',newline='\n')


def csv_rows(name):
    with (ROOT/'results/mechanism_v1'/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def main():
    DEST.mkdir(parents=True,exist_ok=True);DELIVERY.mkdir(parents=True,exist_ok=True)
    fonts=Path('C:/Windows/Fonts')
    if fonts.exists():regular,bold=fonts/'arial.ttf',fonts/'arialbd.ttf'
    else:
        fonts=Path('/usr/share/fonts/truetype/dejavu');regular,bold=fonts/'DejaVuSans.ttf',fonts/'DejaVuSans-Bold.ttf'
    pdfmetrics.registerFont(TTFont('Poster',str(regular)));pdfmetrics.registerFont(TTFont('PosterBold',str(bold)))
    d={r['condition']:r for r in csv_rows('condition_summary.csv') if r['split']=='evaluation'}
    means={(r['scene'],r['condition']):r for r in csv_rows('scene_means.csv')}
    f=lambda c,k='chamfer':float(d[c][k])
    detail_gain=100*(1-f('native_HH')/f('HH'));token_gain=100*(1-f('native_HH')/f('more_views'))
    assert round(detail_gain,1)==37.1 and round(token_gain,1)==27.4
    provenance=assets()
    pdf=DELIVERY/'vggt_detail_poster_v1.pdf'
    p=Poster(pdf)
    p.rect(0,0,W,H,'#FFFFFF');p.rect(0,0,W,360,NAVY)
    p.text(3366,35,'CMU 16-825  |  FALL 2026',27,True,'#BBD7D9',anchor='end')
    p.text(90,83,'More Views or More Pixels?',112,True,'#FFFFFF')
    p.text(94,220,'Disentangling Visual Detail and Token-Grid Sensitivity in VGGT',46,False,'#D9ECEA')
    p.text(96,300,'Junchi Fan  &  Chenzhe Zhang     |     Carnegie Mellon University',33,False,'#FFFFFF')
    p.rect(90,400,3276,195,PALE)
    p.text(126,431,'Native image detail consistently improves 3D geometry',62,True,TEAL,max_width=3180)
    p.text(126,520,f'At fixed 504 input: {detail_gain:.1f}% lower mean Chamfer; all 6 scene means improve',37,False,max_width=3180)
    x1,x2,x3=90,1202,2314
    # Left column: question, method, evaluation and real reconstruction.
    p.section(x1,655,'01','Where should compute go?')
    y=p.paragraph(x1,752,'More views add observations. Larger inputs can add detail and change the token grid. Which effect explains the reconstruction gain?',1052,34,45)
    p.paragraph(x1,935,'Prior work [1-4] motivates separating source information from model resolution.',1052,29,39,color=MUTED)
    p.section(x1,1062,'02','Controlled inference in VGGT')
    p.text(x1,1154,'Source detail: 336 or 504 pixels',33,True)
    for x,label,sub in [(x1,'Image encoder','E = 336 / 504'),(x1+376,'Geometry fusion','F = 336 / 504'),(x1+752,'Output heads','D = 336 / 504')]:
        p.rect(x,1220,300,112,PALE)
        p.text(x+150,1240,label,29,True,anchor='middle')
        p.text(x+150,1288,sub,25,False,MUTED,anchor='middle')
    p.arrow(x1+309,1274,x1+364);p.arrow(x1+685,1274,x1+740)
    p.paragraph(x1,1363,'Intervene before geometry fusion or only before depth decoding; camera tokens remain intact.',1052,29,39)
    p.paragraph(x1,1470,'Frozen VGGT; RTX 4060 Laptop (8 GB)\n2 development + 6 evaluation scenes\n3 seed slots; same 3 query views\n8 conditions; 192 successful runs',1052,32,44)
    p.rect(x1,1670,1052,78,'#F0F4F5')
    p.text(x1+22,1692,'24 old-output anchors matched bitwise',32,True,max_width=1008)
    p.text(x1,1802,'3D accuracy on a fixed target',36,True)
    p.paragraph(x1,1862,'Predicted depth + cameras form point clouds. One pooled Sim(3); fixed GT-valid pixels. Chamfer averages unsquared bidirectional distances (GT units).',1052,29,38)
    p.text(x1,2030,'Actual reconstruction  |  office',31,True)
    p.image(DEST/'office_input.jpg',x1,2090,500,260)
    p.image(DEST/'office_native504_cloud.png',x1+552,2090,500,260)
    p.text(x1+250,2355,'Input query image',25,False,MUTED,anchor='middle')
    p.text(x1+802,2355,'Predicted colored point cloud',25,False,MUTED,anchor='middle')
    p.paragraph(x1,2393,'4 views, native 504, seed 0. Unmeshed; illustrative only.',1052,23,29,color=MUTED)
    # Center: the fixed-view information intervention.
    p.section(x2,655,'03','Separate detail from size')
    for yy,letter,title,subtitle,color in [(752,'A','336 input','Original image -> 336',SLATE),
                                         (866,'B','504 input, low detail','Original -> 336 -> 504',ORANGE),
                                         (980,'C','504 input, native detail','Original image -> 504',TEAL)]:
        p.rect(x2,yy,76,76,color)
        p.text(x2+38,yy+15,letter,51,True,'#FFFFFF',anchor='middle')
        p.text(x2+106,yy+1,title,34,True)
        p.text(x2+106,yy+50,subtitle,28,False,MUTED)
    p.text(x2,1120,'Same 4 views; mean common-query Chamfer',30,True)
    base,top=1600,1190
    left=x2+100
    for tick in [0,.25,.5,.75,1.]:
        yy=base-tick*(base-top)
        p.line(left,yy,x2+1025,yy,GRID,1.5)
        p.text(left-24,yy-13,f'{tick:.2f}',25,False,MUTED,anchor='end')
    p.line(left,top,left,base,MUTED,2)
    for xx,c,label,color in [(x2+220,'LL','A',SLATE),(x2+535,'HH','B',ORANGE),(x2+850,'native_HH','C',TEAL)]:
        h=f(c)*(base-top)
        p.rect(xx-90,base-h,180,h,color)
        p.text(xx,base-h-57,f'{f(c):.3f}',43,True,color,anchor='middle')
        p.text(xx,base+25,label,36,True,anchor='middle')
    p.rect(x2,1710,1052,160,PALE)
    p.text(x2+28,1740,'A to B: +0.3% mean error',36,True)
    p.text(x2+28,1803,'B to C: -37.1%; all 6 scenes improve',36,True,TEAL,max_width=996)
    p.text(x2,1940,'The detail benefit holds in every scene',35,True,max_width=1052)
    scenes=['office','terrace','relief','playground','delivery_area','electro']
    bx=x2+278;bw=672
    p.text(bx,1980,'0',23,False,MUTED)
    p.text(bx+bw,1980,'1.00 = equal error',23,False,MUTED,anchor='end')
    p.line(bx+bw,2010,bx+bw,2328,MUTED,2)
    for i,s in enumerate(scenes):
        yy=2013+52*i
        ratio=float(means[s,'native_HH']['chamfer'])/float(means[s,'HH']['chamfer'])
        assert ratio<1
        p.text(x2,yy+4,s.replace('_',' '),28)
        p.rect(bx,yy,bw*ratio,34,TEAL)
        p.text(bx+bw*ratio+13,yy+3,f'{ratio:.2f}',26,True,MUTED)
    p.paragraph(x2,2360,'Native-detail / low-detail error at fixed 504 input.\nRatio below 1 favors native detail; lower is better.',1052,27,35,color=MUTED)
    # Right: token-matched link to budget allocation, then internal negative controls.
    p.section(x3,655,'04','Match tokens, measure time')
    p.text(x3,751,'4 x 36² = 9 x 24² = 5,184 image tokens',36,True,max_width=1052)
    p.text(x3,808,'Patch size 14; 4 x 504 versus 9 x 336',29,False,MUTED)
    p.text(x3,854,'Mean common-query Chamfer (lower is better)',27,True)
    base,top=1188,900
    p.line(x3+80,base,x3+1000,base,MUTED,2)
    for xx,c,color,label in [(x3+296,'more_views',SLATE,'9 x 336'),(x3+754,'native_HH',TEAL,'4 x 504')]:
        h=f(c)/.9*(base-top)
        p.rect(xx-116,base-h,232,h,color)
        p.text(xx,base-h-53,f'{f(c):.3f}',42,True,color,anchor='middle')
        p.text(xx,base+25,label,34,True,anchor='middle')
        p.text(xx,base+75,f'{f(c,"seconds"):.3f} s',29,False,MUTED,anchor='middle')
    p.text(x3,1320,f'{token_gain:.1f}% lower error in 5/6 scenes',38,True,TEAL,max_width=1052)
    p.text(x3,1380,'Measured time: +3.3%; not equal compute',30,False,MUTED)
    p.rect(x3,1452,1052,137,'#FAF1E6')
    p.text(x3+22,1472,'Counterexample: relief favors more views',32,True)
    p.text(x3+22,1528,'9 x 336: 0.496     |     4 x 504: 0.983',31,False)
    p.section(x3,1660,'05','Do extra tokens explain the gain?')
    p.text(x3,1751,'Intervention vs 4 x 336',29,True,MUTED)
    p.text(x3+1040,1751,'Mean CD change',27,True,MUTED,anchor='end')
    entries=[('Lift fusion grid only','-1.3%',TEAL),('Encode 504, fuse 336','+4.3%',INK),
             ('Lift decoder grid only','+0.7%',INK),('Feature round trip','+23.6%',INK)]
    for i,(label,val,col) in enumerate(entries):
        yy=1810+81*i
        p.text(x3,yy,label,32)
        p.text(x3+1040,yy,val,35,True,col,anchor='end')
        p.line(x3,yy+55,x3+1052,yy+55,GRID,1.5)
    p.paragraph(x3,2155,'Grid-only gains are small and scene-dependent. Interpolation itself changes the result.',1052,30,40)
    p.text(x3,2278,'Scope',29,True,TEAL)
    p.paragraph(x3,2328,'Previously examined scenes; shared visible geometry. No full-surface benchmark or unique training-cause claim. Seed slots are not independent samples.',1052,25,33,color=MUTED)
    # Bibliography and traceability. No next-work section in the poster.
    p.rect(0,2450,W,142,'#EDF2F3')
    refs=['[1] Wang et al. VGGT. CVPR 2025. arXiv:2503.11651',
          '[2] Arab et al. ReDT. 2026 preprint. arXiv:2610.25517',
          '[3] Chen et al. HD-VGGT. 2026 preprint. arXiv:2603.27222',
          '[4] Beyer et al. FlexiViT. CVPR 2023. arXiv:2212.08013']
    for i,t in enumerate(refs):p.text(90,2470+27*i,t,21,False,MUTED)
    p.text(1450,2470,'Data: Schops et al., ETH3D, CVPR 2017 [eth3d.net]  |  Imagery: CC BY-NC-SA 4.0',22,False,MUTED)
    p.text(1450,2505,'Six-scene means: average seed slots within scene, then average scenes equally',22,False,MUTED)
    p.text(1450,2540,'Code and complete results: github.com/JC12138-tech/vggt-budget-allocation',23,True,TEAL)
    svg=DELIVERY/'vggt_detail_poster_v1.svg'
    p.save(svg)
    for path in [pdf,svg]:shutil.copy2(path,DEST/path.name)
    provenance.update({'poster_size_inches':[48,36],'language':'English','text_boxes':len(p.texts),
                       'minimum_body_font_points':25,'bibliography_font_points':21,
                       'inputs_sha256_normalized_utf8':{name:hashlib.sha256((ROOT/name).read_text(encoding='utf-8').encode()).hexdigest() for name in ['results/mechanism_v1/condition_summary.csv','results/mechanism_v1/scene_means.csv','results/mechanism_v1/contrast_summary.csv']},
                       'outputs_sha256':{path.name:sha(path) for path in [pdf,svg]},
                       'future_work_in_poster':False})
    (DEST/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8',newline='\n')
    (ROOT/'tmp/pdfs').mkdir(parents=True,exist_ok=True)
    (ROOT/'tmp/pdfs/poster_text_boxes.json').write_text(json.dumps(p.texts,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'pdf':str(pdf),'svg':str(svg),'text_boxes':len(p.texts),'points':provenance['points']},ensure_ascii=False))


if __name__=='__main__':main()
