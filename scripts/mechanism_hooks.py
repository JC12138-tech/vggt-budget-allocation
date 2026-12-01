"""Isolated, removable feature-grid interventions and GT descriptor probes."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def resize_patches(tokens, edge):
    """Batched square patch grids, identity without a copy at matching size."""
    n, p, c = tokens.shape
    side = int(round(p ** .5))
    if side * side != p or edge % 14:
        raise ValueError('Expected square patch grid and edge divisible by 14')
    target = edge // 14
    if target == side:
        return tokens
    grid = tokens.transpose(1, 2).reshape(n, c, side, side)
    return F.interpolate(grid.float(), (target, target), mode='bilinear', align_corners=False).to(
        tokens.dtype).flatten(2).transpose(1, 2)


def resize_taps(taps, edge, start):
    result = []
    for x in taps:
        if x is None:
            result.append(None)
            continue
        b, n, _, c = x.shape
        patches = resize_patches(x[:, :, start:].reshape(b*n, -1, c), edge)
        result.append(torch.cat((x[:, :, :start], patches.reshape(b, n, -1, c)), dim=2))
    return result


class GridHook:
    def __init__(self, aggregator):
        self.aggregator = aggregator
        self.setting = None
        self.encoder_rgb = None
        self.capture = False
        self.encoder_features = None
        self.handles = [aggregator.patch_embed.register_forward_pre_hook(self.before),
                        aggregator.patch_embed.register_forward_hook(self.after)]

    def before(self, module, args):
        if self.setting['encoder'] == self.setting['fusion']:
            return None
        x = (self.encoder_rgb - self.aggregator._resnet_mean) / self.aggregator._resnet_std
        return (x.reshape(-1, 3, self.setting['encoder'], self.setting['encoder']),)

    def after(self, module, args, output):
        x = output['x_norm_patchtokens']
        if self.capture:
            self.encoder_features = x[:3].detach().float().cpu()
        if 'round_trip' in self.setting:
            x = resize_patches(x, self.setting['round_trip'])
        x = resize_patches(x, self.setting['fusion'])
        return {**output, 'x_norm_patchtokens': x}

    def close(self):
        for handle in self.handles:
            handle.remove()


def correspondence_pairs(manifest, cache, config):
    lookup = {v['id']: v for v in manifest['views']}
    queries = [lookup[q] for q in manifest['query_ids']]
    pairs = []
    for j, target in enumerate(queries):
        zmap = np.load(target['depth_npy'], mmap_mode='r', allow_pickle=False)
        k, pose = np.asarray(target['K']), np.asarray(target['w2c'])
        for i in range(3):
            if i == j:
                continue
            points = cache[f'q{i}_points']
            cam = points @ pose[:, :3].T + pose[:, 3]
            projected = cam @ k.T
            uv = projected[:, :2] / projected[:, 2:]
            valid = (cam[:, 2] > 0) & np.isfinite(uv).all(1)
            valid &= (uv[:, 0] >= .5) & (uv[:, 0] <= target['width']-.5)
            valid &= (uv[:, 1] >= .5) & (uv[:, 1] <= target['height']-.5)
            ix = np.flatnonzero(valid)
            x, y = np.rint(uv[ix]-.5).astype(int).T
            truth_z = np.asarray(zmap[y, x])
            mask = np.isfinite(truth_z) & (truth_z > 0)
            mask &= np.abs(truth_z-cam[ix, 2]) <= config['probe_z_relative_tolerance'] * truth_z
            ix = ix[mask]
            if len(ix) > config['probe_max_points']:
                ix = ix[np.linspace(0, len(ix)-1, config['probe_max_points']).round().astype(int)]
            if len(ix) < 8:
                continue
            pairs.append({'source':i, 'target':j, 'uv_source':cache[f'q{i}_uv_native'][ix],
                          'uv_target':uv[ix], 'diagonal':float(np.hypot(target['width'], target['height']))})
    return pairs


def sample_features(features, uv, transform):
    side = int(round(features.shape[0] ** .5))
    canvas = np.asarray(uv) * [transform['resized_width']/transform['original_width'],
                               transform['resized_height']/transform['original_height']]
    canvas += [transform['left'], transform['top']]
    coords = torch.from_numpy(2*canvas/transform['long_edge']-1).float().reshape(1, -1, 1, 2)
    grid = features.T.reshape(1, -1, side, side).float()
    values = F.grid_sample(grid, coords, mode='bilinear', padding_mode='border', align_corners=False)
    return F.normalize(values[0, :, :, 0].T, dim=1)


def probe(features, transforms, pairs, config):
    rows = []
    for p in pairs:
        a = sample_features(features[p['source']], p['uv_source'], transforms[p['source']])
        b = sample_features(features[p['target']], p['uv_target'], transforms[p['target']])
        nearest = (a @ b.T).argmax(1).numpy()
        error = np.linalg.norm(p['uv_target'][nearest]-p['uv_target'], axis=1)/p['diagonal']
        rows.append({'source':p['source'], 'target':p['target'], 'points':len(error),
                     'correct_fraction':float(np.mean(error <= config['probe_correct_diagonal_fraction'])),
                     'median_diagonal_error':float(np.median(error))})
    return rows
