"""Narrative research poster, 36 x 27 inches; reuse audited CSVs and real assets.

No inference, no training, no modification of experiment outputs. Text and plots
remain vector objects in the PDF and editable text/geometry in the SVG.
"""
from __future__ import annotations
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import shutil

from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

import build_research_poster as base

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'results/poster_v2'
OUT = ROOT / 'output/pdf'
TMP = ROOT / 'tmp/pdfs'
W, H = 2592, 1944
base.W, base.H = W, H
INK = '#173340'
TEAL = '#087F83'
BLUE = '#657F9F'
ORANGE = '#D28C42'
MUTED = '#526771'
GRID = '#D9E3E6'
PALE = '#EAF5F3'
WHITE = '#FFFFFF'
TITLE = 'More Images or Higher Resolution?'


class Poster(base.Poster):
    def __init__(self, path):
        self.c = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1, invariant=1)
        self.c.setTitle(TITLE + ' - Compute Allocation and Image Detail in VGGT')
        self.c.setAuthor('Junchi Fan and Chenzhe Zhang')
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="36in" height="27in" viewBox="0 0 {W} {H}">',
                    f'<title>{html.escape(TITLE)}</title>',
                    '<desc>Research poster: question, controlled experiment, budget results, and source-detail interventions. All quantitative marks come from saved CSV results.</desc>']
        self.texts = []

    def section(self, x, y, number, title, width):
        self.text(x, y, number, 30, True, TEAL)
        self.text(x + 62, y - 3, title, 37, True, INK, max_width=width-62)
        self.line(x, y+54, x+width, y+54, GRID, 2)

    def dot(self, x, y, color, r=7, square=False):
        if square:
            self.rect(x-r, y-r, 2*r, 2*r, color)
        else:
            self.c.setFillColor(HexColor(color))
            self.c.circle(x, H-y, r, fill=1, stroke=0)
            self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def grid(self, x, y, n, color):
        """Schematic grid icon, not an experimental image or an exact patch map."""
        side=70
        self.rect(x,y,side,side,WHITE,color,1.3)
        for k in range(1,n):
            self.line(x+k*side/n,y,x+k*side/n,y+side,color,.7)
            self.line(x,y+k*side/n,x+side,y+k*side/n,color,.7)


def csv_rows(path):
    with (ROOT/path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    for path in [DEST, OUT, TMP]: path.mkdir(parents=True, exist_ok=True)
    fonts=Path('C:/Windows/Fonts')
    if fonts.exists(): regular,bold=fonts/'arial.ttf',fonts/'arialbd.ttf'
    else:
        fonts=Path('/usr/share/fonts/truetype/dejavu')
        regular,bold=fonts/'DejaVuSans.ttf',fonts/'DejaVuSans-Bold.ttf'
    pdfmetrics.registerFont(TTFont('Poster',str(regular)))
    pdfmetrics.registerFont(TTFont('PosterBold',str(bold)))
    rows=csv_rows('results/mechanism_v1/condition_summary.csv')
    data={r['condition']:r for r in rows if r['split']=='evaluation'}
    val=lambda c,k='chamfer':float(data[c][k])
    scenes=csv_rows('results/mechanism_v1/scene_means.csv')
    scene={(r['scene'],r['condition']):r for r in scenes if r['split']=='evaluation'}
    detail_gain=100*(1-val('native_HH')/val('HH'))
    token_gain=100*(1-val('native_HH')/val('more_views'))
    timing_change=100*(val('native_HH','seconds')/val('more_views','seconds')-1)
    names=sorted({s for s,c in scene})
    wins=lambda a,b:sum(float(scene[s,a]['chamfer'])<float(scene[s,b]['chamfer']) for s in names)
    assert round(detail_gain,1)==37.1 and wins('native_HH','HH')==6
    assert round(token_gain,1)==27.4 and wins('native_HH','more_views')==5
    policies=csv_rows('results/chamfer_v1/policy_summary.csv')
    budget={pol:sorted([(float(r['budget_seconds']),float(r['overall'])) for r in policies
                       if r['grid']=='expanded' and r['policy']==pol],key=lambda a:a[0])
            for pol in ['more_views','more_pixels']}
    assert all(p<v for (_,p),(_,v) in zip(budget['more_pixels'],budget['more_views']))
    pdf=OUT/'vggt_research_poster_v2.pdf'
    svg=OUT/'vggt_research_poster_v2.svg'
    p=Poster(pdf)
    p.rect(0,0,W,H,WHITE)
    p.rect(0,0,W,16,TEAL)
    p.text(60,49,TITLE,82,True,INK,max_width=2472)
    p.text(63,152,'Compute allocation and the role of image detail in frozen VGGT',35,False,MUTED)
    p.text(63,213,'Junchi Fan  |  Chenzhe Zhang     -     Carnegie Mellon University',27,False,INK)
    p.text(2532,216,'16-825 Learning for 3D Vision',25,False,MUTED,anchor='end')
    p.rect(60,273,2472,101,PALE)
    p.text(84,292,'Key finding',25,True,TEAL)
    p.text(280,291,'At fixed input size, native detail lowers mean 3D error by 37.1%.',39,True,INK,max_width=2210)
    p.text(280,342,'All six scene means improve; enlarging low-detail images alone gives no mean benefit at 504.',25,False,MUTED)

    # 01 + 02: research question and visually anchored experimental design.
    p.section(60,422,'01','What should the budget buy?',900)
    p.paragraph(60,500,'More images add observations; higher resolution preserves spatial detail. When resolution helps reconstruction, is the gain from new detail or the model\'s response to input size?',900,28,38)
    p.section(60,652,'02','Change inputs; fix the model',900)
    p.image(ROOT/'results/poster_v1/office_input.jpg',60,744,255,170)
    p.arrow(322,821,363,TEAL)
    p.rect(380,775,224,92,PALE)
    p.text(492,790,'Frozen VGGT [1]',26,True,INK,anchor='middle')
    p.text(492,833,'depth + cameras',22,False,MUTED,anchor='middle')
    p.arrow(617,821,658,TEAL)
    p.image(ROOT/'results/poster_v1/office_native504_cloud.png',670,744,285,170)
    p.text(187,931,'Input images',23,False,MUTED,anchor='middle')
    p.text(812,931,'Predicted 3D points',23,False,MUTED,anchor='middle')
    p.text(60,983,'Vary N:',26,True,INK)
    p.text(170,983,'4, 8, 12, 16, 24, 32, all available images',26,False,INK)
    p.text(60,1025,'Vary R:',26,True,INK)
    p.text(170,1025,'224, 336, 518 pixels; same 3 query images',26,False,INK)
    p.text(60,1067,'ETH3D: 2 development + 6 evaluation scenes [2].',25,False,MUTED)
    p.text(60,1104,'Office illustration: 4 images at 504; unmeshed point cloud.',21,False,MUTED)

    # 03: mainline budget experiment, then a more tightly controlled contrast.
    p.section(1040,422,'03','Higher resolution often wins the allocation trade-off',1492)
    p.text(1040,500,'A. Same time limit; two allocation priorities',29,True,INK)
    lx,rx,ty,by=1113,1848,620,932
    p.text(lx,554,'Mean common-query Chamfer',24,False,MUTED)
    xx=lambda t:lx+math.log2(t/.5)/math.log2(20)*(rx-lx)
    yy=lambda e:by-e/1.25*(by-ty)
    for tick in [0,.25,.5,.75,1.,1.25]:
        p.line(lx,yy(tick),rx,yy(tick),GRID,1)
        p.text(lx-19,yy(tick)-11,f'{tick:.2f}',22,False,MUTED,anchor='end')
    for b,_ in budget['more_views']:
        x=xx(b);p.line(x,by,x,by+9,MUTED,1)
        p.text(x,by+22,f'{b:g}',22,False,MUTED,anchor='middle')
    p.text((lx+rx)/2,by+62,'Inference time budget (s)',24,False,MUTED,anchor='middle')
    for pol,color,square in [('more_views',BLUE,True),('more_pixels',TEAL,False)]:
        seq=budget[pol]
        for (b0,e0),(b1,e1) in zip(seq,seq[1:]):p.line(xx(b0),yy(e0),xx(b1),yy(e1),color,4)
        for b,e in seq:p.dot(xx(b),yy(e),color,7,square)
    p.dot(1070,1059,BLUE,7,True);p.text(1090,1046,'Image-count priority',25,True,BLUE)
    p.dot(1460,1059,TEAL,7);p.text(1480,1046,'Resolution priority',25,True,TEAL)
    p.text(1040,1104,'Each maximizes its priority, then the other, within the limit.',22,False,MUTED)
    p.text(1040,1140,'The 0.5 s result is sensitive to timing variation.',21,False,MUTED)
    p.line(1910,501,1910,1125,GRID,2)
    p.text(1960,500,'B. Match image tokens',29,True,INK)
    p.text(1960,551,'9 x 336 versus 4 x 504',26,True,INK)
    p.text(1960,592,'5,184 patch tokens each',23,False,MUTED)
    bottom,top=932,677
    for x,c,color,label in [(2090,'more_views',BLUE,'9 images'),(2410,'native_HH',TEAL,'4 images')]:
        ht=val(c)/.9*(bottom-top)
        p.rect(x-79,bottom-ht,158,ht,color)
        p.text(x,bottom-ht-50,f'{val(c):.3f}',37,True,color,anchor='middle')
        p.text(x,bottom+22,label,25,True,INK,anchor='middle')
        p.text(x,bottom+60,'336 pixels' if c=='more_views' else '504 pixels',24,False,MUTED,anchor='middle')
    p.line(1986,bottom,2510,bottom,MUTED,1.5)
    p.text(1960,1039,f'{token_gain:.1f}% lower mean error',31,True,TEAL)
    p.text(1960,1080,f'5/6 scenes improve; time +{timing_change:.1f}%.',24,False,INK)
    p.text(1960,1118,'relief favors more images (0.496 vs 0.983).',22,False,MUTED)

    # 04: keep the source intervention beside its result and stage controls.
    p.line(60,1176,2532,1176,TEAL,3)
    p.text(60,1210,'04',30,True,TEAL)
    p.text(122,1207,'Why does a larger input help? Separate real detail from resizing.',38,True,INK)
    p.text(60,1279,'Control the source information',29,True,INK)
    p.text(60,1323,'Same 4 images, order and weights in A / B / C.',24,False,MUTED)
    p.text(148,1377,'Source detail',23,True,MUTED)
    p.text(443,1377,'VGGT input',23,True,MUTED)
    p.text(699,1377,'Grid*',21,True,MUTED,anchor='middle')
    for y,letter,detail,res,color in [(1426,'A',336,336,BLUE),(1530,'B',336,504,ORANGE),(1634,'C',504,504,TEAL)]:
        p.rect(60,y,57,66,color)
        p.text(88.5,y+12,letter,43,True,WHITE,anchor='middle')
        p.rect(148,y,190,66,'#F1F5F6')
        p.text(243,y+17,f'{detail} pixels',29,True,INK,anchor='middle')
        p.arrow(356,y+33,412,color)
        p.rect(443,y,190,66,'#F1F5F6')
        p.text(538,y+17,f'{res} pixels',29,True,INK,anchor='middle')
        p.grid(664,y-2,6 if res==336 else 9,color)
    p.text(60,1743,'A to B: resize without adding source detail.',24,False,INK)
    p.text(60,1781,'B to C: add detail at the same 504 input size.',24,True,TEAL)
    p.text(60,1818,'*Schematic: 24 x 24 patches in A; 36 x 36 in B and C.',20,False,MUTED)

    p.text(827,1279,'Native detail explains a substantial gain',29,True,INK)
    p.text(827,1323,'Mean common-query Chamfer; lower is better',24,False,MUTED)
    left,right,top,bottom=892,1642,1392,1655
    for tick in [0,.25,.5,.75,1.]:
        y=bottom-tick*(bottom-top)
        p.line(left,y,right,y,GRID,1)
        p.text(left-18,y-10,f'{tick:.2f}',22,False,MUTED,anchor='end')
    for x,c,letter,color in [(1013,'LL','A',BLUE),(1267,'HH','B',ORANGE),(1521,'native_HH','C',TEAL)]:
        ht=val(c)*(bottom-top)
        p.rect(x-73,bottom-ht,146,ht,color)
        p.text(x,bottom-ht-44,f'{val(c):.3f}',35,True,color,anchor='middle')
        p.text(x,bottom+18,letter,29,True,INK,anchor='middle')
    p.text(827,1743,'A to B: +0.3% mean error',27,True,INK)
    p.text(827,1781,'B to C: -37.1%; all 6 scene means improve',27,True,TEAL)

    p.text(1735,1279,'Can extra grid tokens reproduce it?',29,True,INK)
    p.text(1735,1323,'Mean error change vs A; same source detail',24,False,MUTED)
    for x,label in [(1735,'Encoder'),(2011,'Fusion'),(2287,'Decoder')]:
        p.rect(x,1374,235,59,PALE)
        p.text(x+117.5,1389,label,26,True,INK,anchor='middle')
    p.arrow(1977,1403,2000,TEAL);p.arrow(2253,1403,2276,TEAL)
    interventions=[('Fusion grid: 24² to 36²','LH'),('Encoder 504; fusion grid 24²','HL'),('Decoder grid: 24² to 36²','decoder_lift'),('Grid round trip: 24² to 36² to 24²','round_trip')]
    for i,(label,c) in enumerate(interventions):
        y=1471+58*i
        delta=100*(val(c)/val('LL')-1)
        p.text(1735,y,label,25,False,INK)
        p.text(2517,y,f'{delta:+.1f}%',28,True,TEAL if delta<0 else INK,anchor='end')
        p.line(1735,y+40,2522,y+40,GRID,1)
    p.paragraph(1735,1730,'Grid changes alone do not reliably reproduce the native-detail benefit.',797,27,35,bold=True)
    p.text(1735,1808,'The unique internal cause remains unresolved.',23,False,MUTED)

    # Essential evaluation scope and primary references; no hardware or future work.
    p.rect(0,1856,W,88,'#F1F5F6')
    p.text(60,1870,'Metric: mean unsquared bidirectional point distance after one shared Sim(3) alignment; fixed common-query geometry, not full-scene coverage.',21,False,MUTED)
    p.text(60,1902,'Scene means average subset seeds. Post-hoc analysis on examined scenes. Equal patch tokens are not equal compute. Budget curves use measured median inference cost.',20,False,MUTED)
    # Compact references are placed in the available method/result gutter.
    p.text(60,1140,'[1] Wang et al., VGGT, CVPR 2025.   [2] Schöps et al., ETH3D, CVPR 2017. Images: ETH3D, CC BY-NC-SA 4.0.',18,False,MUTED)
    p.save(svg)
    for path in [pdf,svg]:shutil.copy2(path,DEST/path.name)
    text_path=TMP/'poster_v2_text_boxes.json'
    text_path.write_text(json.dumps(p.texts,indent=2)+'\n',encoding='utf-8',newline='\n')
    inputs=['results/chamfer_v1/policy_summary.csv','results/mechanism_v1/condition_summary.csv','results/mechanism_v1/scene_means.csv']
    provenance={
        'poster_size_inches':[36,27], 'language':'English', 'title':TITLE,
        'inputs_sha256_normalized_utf8':{s:hashlib.sha256((ROOT/s).read_text(encoding='utf-8').encode()).hexdigest() for s in inputs},
        'raster_assets_sha256':{s:base.sha(ROOT/s) for s in ['results/poster_v1/office_input.jpg','results/poster_v1/office_native504_cloud.png']},
        'outputs_sha256':{f.name:base.sha(f) for f in [pdf,svg]},
        'claims':{'detail_gain_percent':detail_gain,'detail_scene_wins':wins('native_HH','HH'),
                  'token_match_gain_percent':token_gain,'token_match_scene_wins':wins('native_HH','more_views'),
                  'token_match_time_change_percent':timing_change,'scene_count':len(names)},
        'no_new_inference':True,'no_hardware_in_poster':True,'future_work_in_poster':False,
        'layout_sources':'docs/POSTER_V2_REVIEW_ZH.md',
        'image_provenance':'results/poster_v1/provenance.json',
        'minimum_body_font_points':24,'minimum_reference_font_points':18,
        'budget_plot':budget,
    }
    (DEST/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({'pdf':str(pdf),'svg':str(svg),'text_boxes':len(p.texts)},ensure_ascii=False))


if __name__=='__main__':
    main()
