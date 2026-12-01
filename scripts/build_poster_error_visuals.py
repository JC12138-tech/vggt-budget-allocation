"""Error-coloured saved point clouds; CPU rendering, no inference or new protocol.

Recompute the recorded common-query metric as a provenance check, then display
the first query's predicted-to-GT nearest-neighbour distances using one colour
scale and shared display bounds. Do not smooth, inpaint or alter the geometry.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from chamfer_geometry import predicted_samples, align_similarity, distances
from export_poster_visuals import render, projected

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'results/poster_v4/assets'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    cache_path = ROOT / 'outputs/chamfer_v1/ground_truth/office.npz'
    plan_path = ROOT / 'outputs/formal_v1/office/plan.json'
    plan = read(plan_path)
    lookup = {v['id']: v for v in plan['manifest']['views']}
    queries = plan['manifest']['query_ids']
    with np.load(cache_path) as a:
        cache = {k: a[k] for k in a.files}
    gt = np.concatenate([cache[f'q{i}_points'] for i in range(3)])
    q0_count = len(cache['q0_points'])
    pose = np.array(lookup[queries[0]]['w2c'])
    scale = float(np.median(cache['q0_depth']))
    display = lambda pts: (pts @ pose[:, :3].T + pose[:, 3]) / scale
    q0_gt = display(cache['q0_points'])
    query = lookup[queries[0]]
    h, w = round(query['height'] * 518 / max(query['width'], query['height'])), round(query['width'] * 518 / max(query['width'], query['height']))
    uu, vv = np.meshgrid((np.arange(w) + .5) * query['width'] / w,
                         (np.arange(h) + .5) * query['height'] / h)
    dense_uv = np.column_stack([uu.ravel(), vv.ravel()])
    rgb_source = Path(query['image'])
    with Image.open(rgb_source) as im:
        native_rgb = np.asarray(im.convert('RGB'))
    u = np.clip(np.rint(dense_uv[:, 0] - .5).astype(int), 0, query['width'] - 1)
    v = np.clip(np.rint(dense_uv[:, 1] - .5).astype(int), 0, query['height'] - 1)
    dense_rgb = native_rgb[v, u]
    # Fix framing from the reference geometry, independently of error or policy.
    xy, _, _ = projected(q0_gt)
    low, high = np.percentile(xy, [1, 99], axis=0)
    bounds = np.r_[(low + high) / 2, (high - low) * 1.12].tolist()
    cmap = LinearSegmentedColormap.from_list('geometry_error',
            ['#2457A7', '#36A9C6', '#F2E68A', '#EA8735', '#B52528'])
    norm = Normalize(0, .5, clip=True)
    choices = read(ROOT / 'results/chamfer_v1/policy_choices.json')
    measurements = read(ROOT / 'results/chamfer_v1/measurements.json')['rows']
    meta = {'scene': 'office', 'seed': 0, 'budget_seconds': 4, 'query_id': queries[0],
            'new_inference_runs': 0, 'new_training_runs': 0,
            'colour_quantity': 'unsquared predicted-to-GT nearest-neighbour distance',
            'colour_limits_gt_units': [0, .5], 'colour_saturation': 'values >= 0.5 use the maximum colour; no metric clipping',
            'cmap_stops': ['#2457A7', '#36A9C6', '#F2E68A', '#EA8735', '#B52528'],
            'scope': 'first query, same frozen GT-valid input pixels; distance to the full pooled three-query GT',
            'not_full_chamfer': 'Colours visualize the predicted-to-GT term, not the bidirectional aggregate.',
            'display': {'bounds': bounds, 'bounds_source': 'GT-only projected 1st-99th percentiles plus 12% margin',
                        'yaw': 12, 'pitch': -5, 'distance': 1.25, 'geometry': 'predicted points after the recorded pooled Sim(3)',
                        'clipping': 'same display window for both; no score filtering; no smoothing or inpainting'},
            'sources': {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in [cache_path, plan_path, rgb_source]},
            'rgb_display': {'source': 'native query photograph colours on saved predicted points',
                'sampling': 'full first-query 518-long-edge grid, including pixels without GT',
                'same_camera_scale_bounds_alignment_as_error': True,
                'note': 'error display uses GT-supported points; RGB uses the full grid only for reconstruction illustration'},
            'policies': {}}
    for pol in ['more_views', 'more_pixels']:
        choice = next(r for r in choices if r['grid'] == 'expanded' and r['scene'] == 'office'
                      and r['seed'] == 0 and r['budget_seconds'] == 4 and r['policy'] == pol)
        row = next(r for r in measurements if r['scene'] == 'office' and r['id'] == choice['selected_id'])
        folder = ROOT / row['source_folder']
        pred_path = folder / (row['id'] + '.npz')
        tr_path = folder / (row['id'] + '.transforms.json')
        assert sha(pred_path) == row['prediction_sha256']
        assert sha(tr_path) == row['transforms_sha256']
        transforms = read(tr_path)
        pts = []
        with np.load(pred_path) as a:
            for i, vid in enumerate(queries):
                j = row['view_ids'].index(vid)
                points, _ = predicted_samples(a['depth'][j], transforms[j], cache[f'q{i}_uv_native'],
                                               a['intrinsics'][j], a['extrinsics_w2c'][j])
                pts.append(points)
            j = row['view_ids'].index(queries[0])
            dense_points, _ = predicted_samples(a['depth'][j], transforms[j], dense_uv,
                                                a['intrinsics'][j], a['extrinsics_w2c'][j])
        aligned, transform = align_similarity(np.concatenate(pts), gt)
        acc, comp = distances(aligned, gt)
        score = float((acc.mean() + comp.mean()) / 2)
        assert np.isclose(score, row['overall'], rtol=1e-9, atol=1e-10), (pol, score, row['overall'])
        colours = np.rint(cmap(norm(acc[:q0_count]))[:, :3] * 255).astype(np.uint8)
        cloud = display(aligned[:q0_count])
        render(cloud, colours, (1500, 1000), bounds=bounds).save(DEST / f'{pol}_error_cloud.png')
        dense_aligned = transform['scale'] * (dense_points @ np.array(transform['rotation']).T) + transform['translation']
        assert np.allclose(dense_aligned[cache['q0_valid_flat']], aligned[:q0_count], rtol=1e-10, atol=1e-10)
        render(display(dense_aligned), dense_rgb, (1500, 1000), bounds=bounds).save(DEST / f'{pol}_rgb_dense.png')
        # Also preserve exact image-grid errors for alternative inspection.
        pixels = np.full((h*w, 3), 240, dtype=np.uint8)
        pixels[cache['q0_valid_flat']] = colours
        Image.fromarray(pixels.reshape(h, w, 3)).save(DEST / f'{pol}_error_map.png')
        meta['policies'][pol] = {'id': row['id'], 'views': row['views'], 'long_edge': row['long_edge'],
                'inference_seconds': choice['inference_seconds'], 'overall': score,
                'accuracy': float(acc.mean()), 'completeness': float(comp.mean()),
                'displayed_points': q0_count, 'query_mean_accuracy': float(acc[:q0_count].mean()),
                'query_fraction_at_colour_max': float((acc[:q0_count] >= .5).mean()),
                'rgb_points': len(dense_points), 'rgb_GT_subset_matches_error_geometry': True,
                'prediction_sha256': sha(pred_path), 'transforms_sha256': sha(tr_path), 'alignment': transform}
    # A legend image uses precisely the same colour lookup as the point images.
    gradient = np.rint(cmap(np.linspace(0, 1, 1000))[:, :3] * 255).astype(np.uint8)
    Image.fromarray(np.repeat(gradient[None, :, :], 40, axis=0)).save(DEST / 'error_colourbar.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    for ax, pol, label in zip(axes, ['more_views', 'more_pixels'], ['More images first', 'Higher resolution first']):
        r = meta['policies'][pol]
        ax.imshow(Image.open(DEST / f'{pol}_error_cloud.png'))
        ax.set_title(f"{label}\n{r['views']} images × {r['long_edge']} px", fontsize=15)
        ax.axis('off')
    fig.subplots_adjust(left=.015, right=.985, top=.86, bottom=.25, wspace=.025)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.23, .18, .54, .035]), orientation='horizontal')
    cb.set_ticks([0, .1, .25, .5])
    cb.set_ticklabels(['0', '0.1', '0.25', '≥0.5'])
    cb.set_label('Predicted-to-GT distance (GT units); blue = lower error', fontsize=11)
    fig.suptitle('Geometry error under the same 4-second budget cap', fontsize=18, weight='bold')
    fig.text(.5, .027, 'Office, seed 0, first query. Shared camera, scale and colour range; no geometry cleanup.', ha='center', fontsize=10)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(DEST / f'error_comparison.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.6))
    for i, pol in enumerate(['more_views', 'more_pixels']):
        r = meta['policies'][pol]
        for j, suffix in enumerate(['error_cloud', 'rgb_dense']):
            axes[i, j].imshow(Image.open(DEST / f'{pol}_{suffix}.png'))
            axes[i, j].axis('off')
        fig.text(.5, .91 - .397*i,
                 f"{r['views']} images × {r['long_edge']} px  |  {r['inference_seconds']:.2f} s",
                 ha='center', fontsize=15, weight='bold')
    fig.subplots_adjust(left=.02, right=.98, top=.885, bottom=.13, wspace=.04, hspace=.16)
    fig.text(.26, .957, 'Geometry error', ha='center', fontsize=19, weight='bold')
    fig.text(.75, .957, 'RGB reconstruction', ha='center', fontsize=19, weight='bold')
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.1, .084, .8, .022]), orientation='horizontal')
    cb.set_ticks([0, .1, .25, .5]); cb.set_ticklabels(['0', '0.1', '0.25', '≥0.5'])
    cb.set_label('Error colours: predicted-to-GT distance (GT units)', fontsize=11)
    fig.text(.5, .014, 'Same saved predictions, camera, scale and display bounds. RGB: full query grid; errors: GT-supported samples.', ha='center', fontsize=9)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(DEST / f'error_rgb_comparison.{ext}', dpi=180)
    plt.close(fig)
    meta['assets'] = {p.name: sha(p) for p in DEST.glob('*.png')}
    (DEST / 'error_provenance.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: {s: v[s] for s in ['overall','query_mean_accuracy','query_fraction_at_colour_max']} for k, v in meta['policies'].items()}))


if __name__ == '__main__':
    main()
