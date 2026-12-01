"""Results-first poster: saved measurements, real geometry, unresolved hypotheses.

CPU-only document generation. No experimental sources or measurements are changed.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import shutil

from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import build_research_poster as base

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'results/poster_v4'
OUT = ROOT / 'output/pdf'
W, H = 2592, 1944
base.W, base.H = W, H
INK = '#173340'
TEAL = '#087F83'
BLUE = '#657F9F'
MUTED = '#526771'
GRID = '#D9E3E6'
PALE = '#EDF5F3'
TITLE = 'More Images or Higher Resolution?'


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


class Poster(base.Poster):
    def __init__(self, path):
        self.c = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1, invariant=1)
        self.c.setTitle(TITLE)
        self.c.setAuthor('Junchi Fan and Chenzhe Zhang')
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="36in" height="27in" viewBox="0 0 {W} {H}">',
                    f'<title>{html.escape(TITLE)}</title>']
        self.texts = []

    def heading(self, x, y, number, title, width=792):
        self.text(x, y, number, 28, True, TEAL)
        self.text(x + 60, y - 2, title, 36, True, INK, max_width=width - 60)
        self.line(x, y + 55, x + width, y + 55, GRID, 2)

    def point(self, x, y, text, width=792, size=28):
        self.text(x, y, '•', size, True, TEAL)
        return self.paragraph(x + 28, y, text, width - 28, size, 39, INK)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fonts = Path('C:/Windows/Fonts')
    if fonts.exists():
        regular, bold = fonts / 'arial.ttf', fonts / 'arialbd.ttf'
    else:
        fonts = Path('/usr/share/fonts/truetype/dejavu')
        regular, bold = fonts / 'DejaVuSans.ttf', fonts / 'DejaVuSans-Bold.ttf'
    pdfmetrics.registerFont(TTFont('Poster', str(regular)))
    pdfmetrics.registerFont(TTFont('PosterBold', str(bold)))
    with (ROOT / 'results/chamfer_v1/policy_summary.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    get = lambda b, pol: next(r for r in rows if r['grid'] == 'expanded' and r['policy'] == pol and float(r['budget_seconds']) == b)
    budgets = []
    for b in [.5, 1, 2, 4, 8, 10]:
        a, c = get(b, 'more_views'), get(b, 'more_pixels')
        assert int(a['covered_scenes']) == int(c['covered_scenes']) == 6
        budgets.append({'seconds': b, 'count_error': float(a['overall']), 'resolution_error': float(c['overall']),
                        'reduction_percent': 100 * (1 - float(c['overall']) / float(a['overall']))})
    gain4 = next(r['reduction_percent'] for r in budgets if r['seconds'] == 4)
    scene_pairs = [r for r in read_json('results/chamfer_v1/paired_scene_differences.json') if r['grid'] == 'expanded' and r['budget_seconds'] == 4]
    wins = sum(r['difference_pixels_minus_views'] < 0 for r in scene_pairs)
    assert len(scene_pairs) == wins == 6
    meta = read_json('results/figure_drafts_v3/geometry_provenance.json')
    error_meta = read_json('results/poster_v4/assets/error_provenance.json')
    choices = read_json('results/chamfer_v1/policy_choices.json')
    example = {}
    for pol in ['more_views', 'more_pixels']:
        row = next(r for r in choices if r['grid'] == 'expanded' and r['scene'] == 'office' and r['seed'] == 0 and r['budget_seconds'] == 4 and r['policy'] == pol)
        assert row['selected_id'] == meta[pol]['id']
        assert abs(row['overall'] - meta[pol]['overall']) < 1e-9
        assert row['selected_id'] == error_meta['policies'][pol]['id']
        assert abs(row['overall'] - error_meta['policies'][pol]['overall']) < 1e-9
        example[pol] = row

    pdf = OUT / 'vggt_research_poster_v4.pdf'
    svg = OUT / 'vggt_research_poster_v4.svg'
    p = Poster(pdf)
    p.rect(0, 0, W, H, '#FFFFFF')
    p.rect(0, 0, W, 15, TEAL)
    p.text(60, 48, TITLE, 82, True, INK, max_width=2472)
    p.text(63, 151, 'Allocating a fixed inference budget for 3D reconstruction with VGGT', 34, False, MUTED)
    p.text(63, 211, 'Junchi Fan  |  Chenzhe Zhang  ·  Carnegie Mellon University', 27, False, INK)
    p.text(2532, 211, '16-825 Learning for 3D Vision', 25, False, MUTED, anchor='end')

    p.rect(60, 280, 2472, 158, PALE)
    p.text(93, 310, 'Higher resolution yields lower 3D error under the same budget', 55, True, TEAL, max_width=2400)
    p.text(96, 385, 'Resolution-first vs image-count-first allocation in our experiments: 1, 2, 4 and 8 s caps.', 31, False, MUTED)

    p.line(876, 490, 876, 1478, GRID, 1.5)

    # Question, controlled variables and two budget policies.
    x = 60
    p.heading(x, 493, '01', 'Question & experiment')
    p.point(x, 585, 'Under the same time cap, should we process more images or higher-resolution images?')
    assets = ROOT / 'results/figure_drafts_v3/assets'
    p.image(assets / 'input.jpg', x + 126, 702, 540, 315)
    p.text(x + 396, 1030, 'One ETH3D input image', 24, False, MUTED, anchor='middle')
    p.rect(x, 1090, 792, 86, PALE)
    p.text(x + 25, 1116, 'Images', 29, True, INK)
    p.arrow(x + 146, 1136, x + 228, TEAL)
    p.text(x + 251, 1116, 'Frozen VGGT', 29, True, INK)
    p.arrow(x + 478, 1136, x + 562, TEAL)
    p.text(x + 589, 1116, '3D points', 29, True, INK)
    p.text(x, 1216, 'Image count: 4 / 8 / 12 / 16 / 24 / 32 / all', 27, True, INK)
    p.text(x, 1261, 'Input resolution: 224 / 336 / 518 px (long edge)', 27, False, INK)
    p.point(x, 1330, 'Same 3 query images; aligned Chamfer on their common visible geometry.', size=27)
    p.text(x, 1433, '6 evaluation scenes; 23-45 available images per scene.', 23, False, MUTED)

    # One grouped chart: direct two-policy comparisons at four measured caps.
    # The unplotted budgets remain in provenance and the full results.
    x = 900
    p.heading(x, 493, '02', 'Results: higher resolution, lower 3D error', width=1632)
    p.text(x, 585, 'Mean Chamfer ↓  |  lower is better', 29, True, INK)
    for xx, color, label in [(x, BLUE, 'More images first'), (x + 408, TEAL, 'Higher resolution first')]:
        p.rect(xx, 640, 22, 22, color)
        p.text(xx + 34, 637, label, 25, True, color)
    p.text(x, 690, 'Six-scene mean; same time cap within each pair.', 24, False, MUTED)
    lx, rx, top, bottom = x + 90, x + 767, 760, 1220
    chart_budgets = [1, 2, 4, 8]
    axis_max = 1.2
    for tick in [0, .2, .4, .6, .8, 1.0, 1.2]:
        yy = bottom - tick / axis_max * (bottom - top)
        p.line(lx, yy, rx, yy, GRID, 1)
        p.text(lx - 20, yy - 12, f'{tick:.1f}', 24, False, MUTED, anchor='end')
    p.line(lx, bottom, rx, bottom, MUTED, 2)
    for i, budget in enumerate(chart_budgets):
        center = lx + (i + .5) * (rx - lx) / len(chart_budgets)
        for offset, pol, color in [(-36, 'more_views', BLUE), (36, 'more_pixels', TEAL)]:
            xx = center + offset
            score = float(get(budget, pol)['overall'])
            bar_height = score / axis_max * (bottom - top)
            p.rect(xx - 29, bottom - bar_height, 58, bar_height, color)
            p.text(xx, bottom - bar_height - 39, f'{score:.3f}', 25, True, color, anchor='middle')
        p.text(center, bottom + 25, f'{budget} s', 29, True, INK, anchor='middle')
    p.text((lx + rx) / 2, 1294, 'Inference time budget', 25, False, MUTED, anchor='middle')
    p.text(x, 1345, 'Lower mean error with resolution priority at each cap.', 26, True, TEAL)
    p.text(x, 1393, 'Count priority: maximize count, then resolution.', 24, False, BLUE)
    p.text(x, 1427, 'Resolution priority: maximize resolution, then count.', 24, False, TEAL)
    p.text(x, 1460, 'Unsquared Chamfer, GT units; six scene means weighted equally.', 22, False, MUTED)

    # Exact 3D nearest-neighbour errors on saved geometry, with a shared colour scale.
    x = 1740
    p.text(x, 585, 'Geometry error and 3D reconstruction', 29, True, INK)
    p.text(x, 634, 'Office, 4 s; same camera, scale and display bounds', 25, False, MUTED)
    error_assets = ROOT / 'results/poster_v4/assets'
    p.text(x + 192, 680, '3D error', 26, True, INK, anchor='middle')
    p.text(x + 600, 680, 'RGB point cloud', 26, True, INK, anchor='middle')
    for label_y, pol, color in [(730, 'more_views', BLUE), (1063, 'more_pixels', TEAL)]:
        r = example[pol]
        image_y = label_y + 40
        p.text(x + 396, label_y,
               f"{r['views']} images × {r['long_edge']} px  |  {r['inference_seconds']:.2f} s",
               27, True, color, anchor='middle')
        p.image(error_assets / f'{pol}_error_cloud.png', x, image_y, 384, 256)
        p.image(error_assets / f'{pol}_rgb_dense.png', x + 408, image_y, 384, 256)
    p.text(x + 396, 1380, 'Error colours: predicted-to-GT distance (GT units)', 22, False, INK, anchor='middle')
    p.image(error_assets / 'error_colourbar.png', x + 81, 1414, 630, 25.2)
    for value, label in [(0, '0'), (.1, '0.1'), (.25, '0.25'), (.5, '≥0.5')]:
        p.text(x + 81 + value / .5 * 630, 1446, label, 21, False, MUTED, anchor='middle')
    p.text(x, 1480, 'Error: GT-supported samples. RGB: full query grid.', 21, False, MUTED)

    # Only three brief hypotheses; no retired experiment curves or causal claims.
    p.heading(60, 1520, '03', 'Why? Three hypotheses remain open', width=2472)
    p.text(60, 1605, 'We have conducted mechanism experiments, but have not yet established the cause.', 31, True, INK)
    hypotheses = [
        ('VGGT-specific behavior', 'Feature extraction or cross-image fusion may favor finer inputs.'),
        ('Geometric precision limits', 'Finer sampling may improve correspondence localization [3].'),
        ('Correlated observations', 'Added images may share errors and provide fewer independent constraints.'),
    ]
    for x, (title, desc) in zip([60, 900, 1740], hypotheses):
        p.rect(x, 1671, 792, 135, PALE)
        p.text(x + 24, 1690, title, 30, True, TEAL)
        p.paragraph(x + 24, 1739, desc, 744, 25, 33, INK)
    p.text(60, 1831, 'Next: develop the mechanism analysis in the final report.', 25, False, MUTED)

    p.line(60, 1879, 2532, 1879, GRID, 1.5)
    p.text(60, 1895, '[1] VGGT, CVPR 2025.  [2] ETH3D, CVPR 2017.  [3] Gallup et al., Variable Baseline/Resolution Stereo, CVPR 2008.', 18, False, MUTED)
    p.text(60, 1920, 'Scope: six-scene mean common-query Chamfer; same budget caps, different actual times. Images: ETH3D, CC BY-NC-SA 4.0.', 17, False, MUTED)
    p.save(svg)
    for path in [pdf, svg]:
        shutil.copy2(path, DEST / path.name)
    write = lambda name, data: (DEST / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    sources = [
        'results/chamfer_v1/policy_summary.csv',
        'results/chamfer_v1/paired_scene_differences.json',
        'results/chamfer_v1/policy_choices.json',
        'results/figure_drafts_v3/geometry_provenance.json',
        'results/figure_drafts_v3/assets/input.jpg',
        'results/poster_v4/assets/error_provenance.json',
        *[f'results/poster_v4/assets/{name}' for name in ['more_views_error_cloud.png', 'more_pixels_error_cloud.png', 'more_views_rgb_dense.png', 'more_pixels_rgb_dense.png', 'error_colourbar.png']],
    ]
    write('text_boxes.json', p.texts)
    write('provenance.json', {
        'size_inches': [36, 27], 'status': 'results-first draft for review',
        'new_inference_runs': 0, 'hardware_excluded': True,
        'retired_mechanism_figures_excluded': True, 'hypotheses_unconfirmed': True,
        'sources': {s: base.sha(ROOT / s) for s in sources},
        'pdf_sha256': base.sha(pdf), 'svg_sha256': base.sha(svg),
        'budget_results': budgets, 'scene_wins_at_4s': wins,
        'main_chart': {'type': 'grouped_two_policy_mean_chamfer', 'budgets_seconds': chart_budgets,
                       'axis_min': 0, 'axis_max': axis_max, 'lower_is_better': True,
                       'bars_per_budget': 2,
                       'pairs': [r for r in budgets if r['seconds'] in chart_budgets]},
        'sections': ['Question & experiment', 'Results', 'Open hypotheses'],
        'qualitative_example_merged_into_results': True,
        'duplicate_example_error_chart_removed': True,
        'percentage_banner_removed': True,
        'headline': 'Higher resolution yields lower 3D error under the same budget',
        'example': example, 'display': error_meta['display'],
        'colour_quantity': error_meta['colour_quantity'],
        'colour_limits_gt_units': error_meta['colour_limits_gt_units'],
        'rgb_reconstruction_beside_error': True,
        'rgb_display': error_meta['rgb_display'],
    })
    print(json.dumps({'pdf': str(pdf), 'svg': str(svg), 'mean_reduction_4s': gain4, 'text_boxes': len(p.texts)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
