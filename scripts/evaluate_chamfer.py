"""Prepare/freeze and evaluate saved predictions on CPU; never runs VGGT."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vggt_budget.planning import read_json, write_json
from chamfer_geometry import align_similarity, distances, predicted_samples, truth_samples

DEST = ROOT / 'results/chamfer_v1'
LOCAL = ROOT / 'outputs/chamfer_v1'
CONFIG = ROOT / 'configs/chamfer_v1.json'
FROZEN = ['configs/chamfer_v1.json', 'scripts/chamfer_geometry.py', 'scripts/evaluate_chamfer.py']


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def source_digest(path):
    return hashlib.sha256(Path(path).read_text(encoding='utf-8').encode()).hexdigest()


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def prepare():
    if (DEST/'freeze.json').exists():
        verify_frozen()
        print('Existing metric freeze verified; preparation not overwritten.', flush=True)
        return
    config = read_json(CONFIG)
    original = read_json(ROOT/'results/extension_v1/freeze.json')
    inventory, sources, scene_info = [], {}, {}
    DEST.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL/'ground_truth').mkdir(exist_ok=True)
    scenes = original['development_scenes']+original['evaluation_scenes']
    for scene in scenes:
        old = ROOT / original['original_sources'][scene]['folder']
        extension = ROOT / 'outputs/extension_v1' / scene
        plan = read_json(old/'plan.json')
        extplan = read_json(ROOT/'outputs/extension_v1/plans'/f'{scene}.json')
        rows = jsonl(old/'results.jsonl')
        assert digest(old/'results.jsonl') == original['original_sources'][scene]['results_sha256']
        new = [r for r in jsonl(extension/'results.jsonl') if r['id'] in extplan['extension_ids']]
        for folder, records, role in [(old, rows, 'original'), (extension, new, 'extension')]:
            assert read_json(folder/'metadata.json')['status'] == 'completed'
            for r in records:
                assert r['status'] in ('ok', 'oom_under_declared_cap')
                if r['status'] == 'ok':
                    assert (folder/(r['id']+'.npz')).is_file()
                    assert (folder/(r['id']+'.transforms.json')).is_file()
                inventory.append({'source_folder': str(folder.relative_to(ROOT)), 'role': role, 'record': r})
            for name in ['results.jsonl', 'plan.json']:
                sources[str((folder/name).relative_to(ROOT))] = digest(folder/name)
        manifest = plan['manifest']
        views = {v['id']: v for v in manifest['views']}
        query_meta, cache = [], {}
        expected = next(r for r in rows if r['status']=='ok')['depth']['queries']
        for i, qid in enumerate(manifest['query_ids']):
            view = views[qid]
            assert view['depth_alignment_verified']
            gt = truth_samples(np.load(view['depth_npy'], mmap_mode='r', allow_pickle=False), view, config['eval_long_edge'])
            assert len(gt['points']) == expected[i]['valid_pixels']
            for k in ['uv_native', 'depth', 'valid_flat', 'points']:
                cache[f'q{i}_{k}'] = gt[k]
            query_meta.append({'id': qid, 'grid_shape': list(gt['grid_shape']), 'valid_points': len(gt['points']),
                               'native_width': view['width'], 'native_height': view['height'],
                               'gt_depth_source': view['depth_npy'],
                               'valid_flat_sha256': array_digest(gt['valid_flat']), 'points_sha256': array_digest(gt['points'])})
        cachepath = LOCAL/'ground_truth'/f'{scene}.npz'
        np.savez_compressed(cachepath, **cache)
        scene_info[scene] = {'query_ids': manifest['query_ids'], 'queries': query_meta,
                             'cache_file': str(cachepath.relative_to(ROOT)), 'cache_sha256': digest(cachepath),
                             'original_plan': str((old/'plan.json').relative_to(ROOT)),
                             'split': 'development' if scene in original['development_scenes'] else 'evaluation'}
        print(f'Prepared fixed GT: {scene}, {sum(q["valid_points"] for q in query_meta)} points', flush=True)
    assert len(inventory) == 431
    assert len({(x['record']['scene'], x['record']['id']) for x in inventory}) == len(inventory)
    write_json(DEST/'inputs.json', {'rows': inventory, 'sources_sha256': sources, 'scenes': scene_info})
    write_json(DEST/'freeze.json', {'created_at_utc': now(), 'status_at_freeze': 'not_scored',
        'scope': config['scope'], 'config': config, 'source_sha256': {s: source_digest(ROOT/s) for s in FROZEN},
        'inputs_sha256': digest(DEST/'inputs.json'), 'development_scenes': original['development_scenes'],
        'evaluation_scenes': original['evaluation_scenes'], 'records': len(inventory),
        'status_counts': dict(Counter(x['record']['status'] for x in inventory)),
        'runtime': {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__}})
    print('Metric protocol and all sources frozen before prediction scoring.', flush=True)


def verify_frozen():
    freeze = read_json(DEST/'freeze.json')
    assert digest(DEST/'inputs.json') == freeze['inputs_sha256']
    for name, expected in freeze['source_sha256'].items():
        assert source_digest(ROOT/name) == expected, f'Frozen metric code changed: {name}'
    inputs = read_json(DEST/'inputs.json')
    for path, expected in inputs['sources_sha256'].items():
        assert digest(ROOT/path) == expected, f'Original source changed: {path}'
    for scene in inputs['scenes'].values():
        assert digest(ROOT/scene['cache_file']) == scene['cache_sha256']
    return freeze, inputs


def score(item, cache, info, truth, tree, config):
    row, folder = item['record'], ROOT/item['source_folder']
    start = time.monotonic()
    result = {k: row[k] for k in ['scene', 'id', 'status', 'views', 'requested_views', 'long_edge', 'seed', 'view_ids', 'query_ids']}
    result.update(role=item['role'], source_folder=item['source_folder'])
    if 'detail_long_edge' in row:
        result['detail_long_edge'] = row['detail_long_edge']
    if row['status'] != 'ok':
        return result
    path = folder/(row['id']+'.npz')
    transforms_path = folder/(row['id']+'.transforms.json')
    result.update(prediction_sha256=digest(path), transforms_sha256=digest(transforms_path))
    transforms = read_json(transforms_path)
    parts, depths, gtdepths = [], [], []
    with np.load(path, allow_pickle=False) as arrays:
        depth, ks, poses = arrays['depth'], arrays['intrinsics'], arrays['extrinsics_w2c']
        assert row['query_ids'] == info['query_ids']
        for i, qid in enumerate(row['query_ids']):
            j = row['view_ids'].index(qid)
            assert (transforms[j]['original_width'], transforms[j]['original_height']) == (
                info['queries'][i]['native_width'], info['queries'][i]['native_height'])
            points, z = predicted_samples(depth[j], transforms[j], cache[f'q{i}_uv_native'], ks[j], poses[j])
            parts.append(points)
            depths.append(z)
            gtdepths.append(cache[f'q{i}_depth'])
    # Independent cross-check against the frozen stored depth metric.
    scale = float(np.median(np.concatenate([g/p for p, g in zip(depths, gtdepths)])))
    reconstructed_absrel = float(np.mean([np.mean(np.abs(scale*p-g)/g) for p, g in zip(depths, gtdepths)]))
    assert abs(reconstructed_absrel-row['depth']['abs_rel']) < 1e-10, 'Depth sampling changed'
    predicted = np.concatenate(parts)
    aligned, transform = align_similarity(predicted, truth)
    a, c = distances(aligned, truth, workers=config['nearest_neighbor_workers'], truth_tree=tree)
    epe = np.linalg.norm(aligned-truth, axis=1)
    radius = float(np.sqrt(np.mean(np.sum((truth-truth.mean(0))**2, axis=1))))
    accuracy, completeness = float(a.mean()), float(c.mean())
    query_scores, offset = [], 0
    for q in info['queries']:
        end = offset+q['valid_points']
        query_scores.append({'id': q['id'], 'points': end-offset, 'accuracy': float(a[offset:end].mean()),
                             'completeness': float(c[offset:end].mean()), 'correspondence_error': float(epe[offset:end].mean())})
        offset = end
    result.update(accuracy=accuracy, completeness=completeness, overall=(accuracy+completeness)/2,
                  correspondence_error=float(epe.mean()), normalized_overall=(accuracy+completeness)/(2*radius),
                  gt_rms_radius=radius, points=len(truth), alignment=transform, queries=query_scores,
                  depth_abs_rel_reconstructed=reconstructed_absrel, evaluation_seconds=time.monotonic()-start)
    return result


def run(limit=None):
    import fcntl
    lock = (LOCAL/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    freeze, inputs = verify_frozen()
    out = LOCAL/'results.jsonl'
    rows = jsonl(out) if out.exists() else []
    completed = {(r['scene'], r['id']) for r in rows}
    assert len(completed) == len(rows)
    metadata_path = LOCAL/'metadata.json'
    metadata = read_json(metadata_path) if metadata_path.exists() else {'sessions': []}
    session = {'started_at_utc': now(), 'initial_records': len(rows)}
    metadata['sessions'].append(session)
    metadata.update(status='running', freeze_sha256=digest(DEST/'freeze.json'))
    write_json(metadata_path, metadata)
    written, scene = 0, None
    try:
        with out.open('a', encoding='utf-8') as stream:
            for item in inputs['rows']:
                row = item['record']
                if (row['scene'], row['id']) in completed:
                    continue
                if scene != row['scene']:
                    scene = row['scene']
                    info = inputs['scenes'][scene]
                    with np.load(ROOT/info['cache_file'], allow_pickle=False) as loaded:
                        cache = {key: loaded[key] for key in loaded.files}
                    truth = np.concatenate([cache[f'q{i}_points'] for i in range(3)])
                    tree = cKDTree(truth)
                scored = score(item, cache, info, truth, tree, freeze['config'])
                stream.write(json.dumps(scored, ensure_ascii=False, allow_nan=False)+'\n')
                stream.flush()
                rows.append(scored)
                written += 1
                print(f'{len(rows)}/{len(inputs["rows"])} {scene} {row["id"]} {scored["status"]}'+
                      (f' Overall={scored["overall"]:.6f} ({scored["evaluation_seconds"]:.2f}s CPU)' if scored['status']=='ok' else ''), flush=True)
                if limit is not None and written >= limit:
                    break
        metadata['status'] = 'completed' if len(rows) == len(inputs['rows']) else 'partial'
    except BaseException:
        metadata['status'] = 'interrupted_or_failed'
        raise
    finally:
        session.update(finished_at_utc=now(), final_records=len(rows))
        metadata.update(records=len(rows), status_counts=dict(Counter(r['status'] for r in rows)))
        write_json(metadata_path, metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run', 'verify'])
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'run':
        run(args.limit)
    else:
        verify_frozen()
        print('Frozen metric and input sources verified.')
