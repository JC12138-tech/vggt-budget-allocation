"""Read-only source audit and error-distribution check for the poster colour maps."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap, Normalize
from chamfer_geometry import predicted_samples, align_similarity, distances

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'results/poster_v4/assets'
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
m = read(DEST / 'error_provenance.json')
for path, digest in m['sources'].items():
    assert sha(ROOT / path) == digest, path
for name, digest in m['assets'].items():
    assert sha(DEST / name) == digest, name
plan = read(ROOT / 'outputs/formal_v1/office/plan.json')
queries = plan['manifest']['query_ids']
with np.load(ROOT / 'outputs/chamfer_v1/ground_truth/office.npz') as a:
    gt = {k: a[k] for k in a.files}
truth = np.concatenate([gt[f'q{i}_points'] for i in range(3)])
n = len(gt['q0_points'])
rows = read(ROOT / 'results/chamfer_v1/measurements.json')['rows']
cmap = LinearSegmentedColormap.from_list('geometry_error', m['cmap_stops'])
norm = Normalize(*m['colour_limits_gt_units'], clip=True)
out = {'source_hashes_verified': True, 'unchanged_poster': True, 'policies': {}}
for policy, info in m['policies'].items():
    row = next(r for r in rows if r['scene'] == 'office' and r['id'] == info['id'])
    folder = ROOT / row['source_folder']
    pred = folder / (row['id'] + '.npz')
    trfile = folder / (row['id'] + '.transforms.json')
    assert sha(pred) == info['prediction_sha256'] == row['prediction_sha256']
    assert sha(trfile) == info['transforms_sha256'] == row['transforms_sha256']
    transforms = read(trfile)
    points = []
    with np.load(pred) as a:
        for i, vid in enumerate(queries):
            j = row['view_ids'].index(vid)
            p, _ = predicted_samples(a['depth'][j], transforms[j], gt[f'q{i}_uv_native'], a['intrinsics'][j], a['extrinsics_w2c'][j])
            points.append(p)
    aligned, _ = align_similarity(np.concatenate(points), truth)
    acc, comp = distances(aligned, truth)
    q = acc[:n]
    assert np.isclose((acc.mean() + comp.mean())/2, row['overall'], rtol=1e-9, atol=1e-10)
    assert np.isclose(q.mean(), info['query_mean_accuracy'], rtol=1e-12)
    rgb = np.rint(cmap(norm(q))[:, :3] * 255).astype(np.uint8)
    image = np.asarray(Image.open(DEST / f'{policy}_error_map.png')).reshape(-1, 3)
    assert np.array_equal(image[gt['q0_valid_flat']], rgb)
    # Independently verify a deterministic sample of NN distances by exhaustive search.
    sample = np.linspace(0, n - 1, 25).astype(int)
    brute = np.array([np.sqrt(((truth - aligned[i])**2).sum(1)).min() for i in sample])
    assert np.allclose(brute, q[sample], rtol=1e-12, atol=1e-12)
    out['policies'][policy] = {'points': n, 'mean': float(q.mean()), 'median': float(np.median(q)),
        'p90': float(np.quantile(q, .9)), 'p95': float(np.quantile(q, .95)),
        'fractions_below': {str(t): float((q < t).mean()) for t in [.025, .05, .1, .125, .25, .5]},
        'colour_values_match_raw_distances': True, 'brute_force_NN_samples_verified': len(sample),
        'pooled_bidirectional_chamfer': float((acc.mean() + comp.mean()) / 2)}
(DEST / 'error_audit.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
print(json.dumps(out))
