"""Freeze reference-verified cross-view correspondences and score E07/E11."""

import argparse
from collections import OrderedDict, defaultdict
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aerostr_data.common import resolve_path
from aerostr_data.dataset import load_reference
from run_unidepth import (METRICS, atomic_bytes, atomic_json, canonical_hash,
                          file_signature, frame_paths, read_jsonl, score_depth,
                          stable_file_sha256)
from select_sources import camera, committed_prediction, validate_run


# Fixed before reading any evaluation errors. No score-dependent tuning flags.
CONFIG = {
    'version': 'aerostr-cross-view-20261110-v1',
    'protocol': '2026-11-09.1',
    'pixel_center_offset': 0.5,
    'reference_z_min_exclusive_m': 0.1,
    'reference_z_max_exclusive_m': 200.,
    'dense_target_grid_stride_pixels': 8,
    'sparse_target_sampling': 'every valid target-reference pixel',
    'grid_origin_raster_xy': [0, 0],
    'bilinear_reference_support': 'all four neighbors valid in both views, including zero-weight neighbors',
    'visibility_absolute_tolerance_m': 0.1,
    'visibility_relative_tolerance': 0.01,
    'reverse_reprojection_tolerance_pixels': 1.,
    'candidate_rule': 'project target GT with given K and T_wc, then verify source GT and reverse GT projection',
    'pair_rule': 'every ordered formal target and selected causal source, including zero-support pairs',
    'coverage_denominator': 'sampled target pixels with valid GT, before neighborhood/FOV/visibility checks',
    'normalized_depth_difference': '0.5*(abs(z_s(Xhat_t)-Dhat_s(v))/G_s(v)+abs(z_t(Xhat_s)-Dhat_t(u))/G_t(u))',
    'invalid_prediction_policy': 'retain all fixed records, invalidate pair metrics if any prediction sample is invalid',
    'aggregation': 'equal pairs within sequence, equal sequences within site, equal sites within dataset',
    'baseline_bin_edges_m': [1., 5., 20.],
    'parallax_bin_edges_deg': [1., 3., 10.],
    'group_geometry': 'median over all selected source-selector baseline/parallax values, identical for every N',
    'source_counts': [0, 1, 2, 3],
    'source_dropout_rates': [0.25, 0.5],
    'source_dropout_seeds': [101, 211, 307],
    'dropout_rule': 'independent source keep when SHA256(seed,target_id,source_id)/2**256 >= rate',
    'single_frame_policy': 'same committed target prediction and metrics reused for every source-count/dropout condition',
    'threshold_provenance': 'visibility tolerance prescribed by manuscript, sampling/bins/reverse-pixel tolerance fixed by implementation before scoring',
}
CROSS_METRICS = ['cross_view_3d_median_m', 'cross_view_3d_p90_m',
                 'normalized_reprojection_depth_difference']


def bilinear(array, pixels, valid=None):
    """Sample half-integer coordinates with a strict four-neighbor domain."""
    array = np.asarray(array)
    pixels = np.asarray(pixels, np.float64).reshape(-1, 2)
    raster = pixels - .5
    finite = np.isfinite(raster).all(axis=1)
    inside = (finite & (raster[:, 0] >= 0) & (raster[:, 1] >= 0)
              & (raster[:, 0] < array.shape[1] - 1) & (raster[:, 1] < array.shape[0] - 1))
    raster = np.where(inside[:, None], raster, -2.)
    x0, y0 = np.floor(raster).astype(np.int64).T
    values = np.full(len(pixels), np.nan, np.float64)
    indices = np.flatnonzero(inside)
    if not len(indices):
        return values, inside
    x, y = x0[indices], y0[indices]
    corners = np.stack([array[y, x], array[y, x + 1], array[y + 1, x], array[y + 1, x + 1]], axis=1)
    supported = np.isfinite(corners).all(axis=1) & (corners > 0).all(axis=1)
    if valid is not None:
        supported &= valid[y, x] & valid[y, x + 1] & valid[y + 1, x] & valid[y + 1, x + 1]
    dx, dy = (raster[indices] - np.stack([x, y], axis=1)).T
    weights = np.stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy], axis=1)
    values[indices[supported]] = np.sum(corners[supported] * weights[supported], axis=1)
    inside[indices[~supported]] = False
    return values, inside


def backproject(record, pixels, z):
    intrinsics, transform = camera(record)
    homogeneous = np.column_stack([pixels, np.ones(len(pixels))])
    rays = np.linalg.solve(intrinsics, homogeneous.T).T
    local = rays * (np.asarray(z) / rays[:, 2])[:, None]
    return local @ transform[:3, :3].T + transform[:3, 3]


def project(record, world):
    intrinsics, transform = camera(record)
    local = (world - transform[:3, 3]) @ transform[:3, :3]
    homogeneous = local @ intrinsics.T
    pixels = np.full((len(world), 2), np.nan)
    np.divide(homogeneous[:, :2], homogeneous[:, 2, None], out=pixels,
              where=np.abs(homogeneous[:, 2, None]) > np.finfo(float).tiny)
    return pixels, local[:, 2]


def reference_mask(depth, valid):
    return (np.asarray(valid, bool) & np.isfinite(depth)
            & (depth > CONFIG['reference_z_min_exclusive_m'])
            & (depth < CONFIG['reference_z_max_exclusive_m']))


def build_correspondences(target, source, target_z, target_mask, source_z, source_mask):
    """Build GT-only support without reading any method prediction values."""
    target_mask = reference_mask(target_z, target_mask)
    source_mask = reference_mask(source_z, source_mask)
    if target['reference'].get('sparse', False):
        rows, columns = np.nonzero(target_mask)
    else:
        stride = CONFIG['dense_target_grid_stride_pixels']
        rows, columns = np.mgrid[0:target['height']:stride, 0:target['width']:stride]
        rows, columns = rows.ravel(), columns.ravel()
    candidate_count = len(rows)
    valid = target_mask[rows, columns]
    rows, columns = rows[valid], columns[valid]
    uv_target = np.column_stack([columns + .5, rows + .5])
    z_target, target_neighborhood = bilinear(target_z, uv_target, target_mask)
    world_target = backproject(target, uv_target, z_target)
    uv_source, target_in_source_z = project(source, world_target)
    front = target_neighborhood & np.isfinite(target_in_source_z) & (target_in_source_z > 0)
    inside = (front & np.isfinite(uv_source).all(axis=1)
              & (uv_source[:, 0] >= .5) & (uv_source[:, 0] < source['width'] - .5)
              & (uv_source[:, 1] >= .5) & (uv_source[:, 1] < source['height'] - .5))
    z_source, source_neighborhood = bilinear(source_z, uv_source, source_mask)
    available = inside & source_neighborhood
    tolerance = np.maximum(CONFIG['visibility_absolute_tolerance_m'],
                           CONFIG['visibility_relative_tolerance'] * z_source)
    consistent = available & (np.abs(target_in_source_z - z_source) <= tolerance)
    world_source = backproject(source, uv_source, z_source)
    uv_reverse, source_in_target_z = project(target, world_source)
    reverse_tolerance = np.maximum(CONFIG['visibility_absolute_tolerance_m'],
                                   CONFIG['visibility_relative_tolerance'] * z_target)
    verified = (consistent & (source_in_target_z > 0)
                & (np.abs(source_in_target_z - z_target) <= reverse_tolerance)
                & (np.linalg.norm(uv_reverse - uv_target, axis=1)
                   <= CONFIG['reverse_reprojection_tolerance_pixels']))
    denominator = len(rows)
    support = {
        'target_pixels': int(target_z.size),
        'target_reference_valid_pixels': int(target_mask.sum()),
        'source_reference_valid_pixels': int(source_mask.sum()),
        'sampled_target_pixels': candidate_count,
        'candidate_reference_valid_pixels': denominator,
        'target_bilinear_reference_valid': int(target_neighborhood.sum()),
        'in_front_in_source': int(front.sum()),
        'in_source_bilinear_domain': int(inside.sum()),
        'source_reference_neighborhood_valid': int(available.sum()),
        'forward_depth_consistent': int(consistent.sum()),
        'verified_count': int(verified.sum()),
        'common_reference_correspondence_coverage': float(verified.sum() / denominator) if denominator else None,
    }
    fixed = {
        'correspondence_id': (rows * target['width'] + columns)[verified].astype(np.int64),
        'uv_target': uv_target[verified], 'uv_source': uv_source[verified],
        'gt_target_z_m': z_target[verified], 'gt_source_z_m': z_source[verified],
        'gt_target_in_source_z_m': target_in_source_z[verified],
        'gt_source_in_target_z_m': source_in_target_z[verified],
    }
    return fixed, support


def score_correspondences(target, source, fixed, target_z, source_z,
                          target_reference_mask=None, source_reference_mask=None):
    """Evaluate manuscript equations at the immutable reference coordinates."""
    target_values, target_valid = bilinear(target_z, fixed['uv_target'])
    source_values, source_valid = bilinear(source_z, fixed['uv_source'])
    valid = target_valid & source_valid
    world_target = backproject(target, fixed['uv_target'], target_values)
    world_source = backproject(source, fixed['uv_source'], source_values)
    projected_source, z_target_in_source = project(source, world_target)
    projected_target, z_source_in_target = project(target, world_source)
    d3d = np.linalg.norm(world_target - world_source, axis=1)
    dz = .5 * (np.abs(z_target_in_source - source_values) / fixed['gt_source_z_m']
               + np.abs(z_source_in_target - target_values) / fixed['gt_target_z_m'])
    d3d[~valid], dz[~valid] = np.nan, np.nan
    records = dict(fixed)
    records.update(prediction_valid=valid, target_prediction_z_m=target_values,
                   source_prediction_z_m=source_values, d3D_m=d3d,
                   normalized_reprojection_depth_difference=dz,
                   target_prediction_projected_in_source=projected_source,
                   source_prediction_projected_in_target=projected_target,
                   target_prediction_z_in_source_m=z_target_in_source,
                   source_prediction_z_in_target_m=z_source_in_target)
    for name, record, pixels, z in [('target_in_source', source, projected_source, z_target_in_source),
                                    ('source_in_target', target, projected_target, z_source_in_target)]:
        records[name + '_positive_z'] = np.isfinite(z) & (z > 0)
        records[name + '_in_fov'] = (np.isfinite(pixels).all(axis=1) & (z > 0)
                                    & (pixels[:, 0] >= 0) & (pixels[:, 0] < record['width'])
                                    & (pixels[:, 1] >= 0) & (pixels[:, 1] < record['height']))
    for name, mask, pixels in [('target_in_source', source_reference_mask, projected_source),
                               ('source_in_target', target_reference_mask, projected_target)]:
        if mask is not None:
            _, supported = bilinear(np.asarray(mask, bool), pixels)
            records[name + '_in_reference_support'] = supported & records[name + '_positive_z']
    count = len(valid)
    metrics = {key: None for key in CROSS_METRICS}
    metrics.update(correspondence_count=count,
                   invalid_prediction_correspondences=int((~valid).sum()),
                   target_prediction_out_of_source_fov=int((~records['target_in_source_in_fov']).sum()),
                   source_prediction_out_of_target_fov=int((~records['source_in_target_in_fov']).sum()))
    for name, field in [('target_in_source', 'target_prediction_out_of_source_reference_support'),
                        ('source_in_target', 'source_prediction_out_of_target_reference_support')]:
        if name + '_in_reference_support' in records:
            metrics[field] = int((~records[name + '_in_reference_support']).sum())
    if count and valid.all():
        metrics.update(cross_view_3d_median_m=float(np.median(d3d)),
                       cross_view_3d_p90_m=float(np.percentile(d3d, 90)),
                       normalized_reprojection_depth_difference=float(np.mean(dz)))
    return records, metrics


def target_group(target, selection):
    source_ids = selection['source_ids']
    ranking = {row['source_id']: row for row in selection['ranking']}
    baselines = [float(ranking[key]['baseline_m']) for key in source_ids]
    parallaxes = [float(ranking[key]['median_ray_parallax_deg']) for key in source_ids]
    if not np.isfinite(baselines + parallaxes).all() or any(value < 0 for value in baselines + parallaxes):
        raise ValueError('Nonfinite or negative frozen source geometry')
    baseline = float(np.median(baselines)) if baselines else None
    parallax = float(np.median(parallaxes)) if parallaxes else None
    return {'target_id': target['target_id'], 'dataset': target['dataset'],
            'sequence': target['sequence'], 'site': target.get('site', target['sequence']),
            'source_ids': source_ids, 'available_source_count': len(source_ids),
            'median_selected_baseline_m': baseline, 'median_selected_parallax_deg': parallax,
            'baseline_group': geometry_bin(baseline, CONFIG['baseline_bin_edges_m']),
            'parallax_group': geometry_bin(parallax, CONFIG['parallax_bin_edges_deg']),
            'selected_source_baselines_m': baselines, 'selected_source_parallaxes_deg': parallaxes}


def geometry_bin(value, edges):
    if value is None:
        return 'no_source'
    boundaries = [0., *edges, float('inf')]
    index = int(np.searchsorted(edges, value, side='right'))
    return f'[{boundaries[index]:g},{boundaries[index + 1]:g})'


def source_conditions(group):
    conditions = []
    source_ids = group['source_ids']
    for count in CONFIG['source_counts']:
        conditions.append({'condition': 'source_count', 'requested_source_count': count,
                           'requested_source_count_available': len(source_ids) >= count,
                           'used_source_count': min(count, len(source_ids)), 'source_ids': source_ids[:count],
                           'dropout_rate': 0., 'dropout_seed': None})
    for rate in CONFIG['source_dropout_rates']:
        for seed in CONFIG['source_dropout_seeds']:
            kept = []
            for source_id in source_ids:
                payload = json.dumps([seed, group['target_id'], source_id], ensure_ascii=False).encode()
                value = int.from_bytes(hashlib.sha256(payload).digest(), 'big') / 2**256
                if value >= rate:
                    kept.append(source_id)
            conditions.append({'condition': 'source_dropout', 'requested_source_count': None,
                               'requested_source_count_available': True,
                               'used_source_count': len(kept), 'source_ids': kept,
                               'dropout_rate': rate, 'dropout_seed': seed})
    return conditions


def write_jsonl(path, rows):
    atomic_bytes(path, b''.join((json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode()
                               for row in rows))


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()})
    atomic_bytes(path, stream.getvalue().encode('utf-8'))


def write_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class ReferenceCache:
    """Bound memory while tracking native and decoded reference identities."""

    def __init__(self, project, capacity=8):
        self.project = Path(project)
        self.capacity = capacity
        self.arrays = OrderedDict()
        self.provenance = {}
        self.signatures = {}
        self.expected = {}

    def get(self, record):
        key = record['target_id']
        if key in self.arrays:
            self.arrays.move_to_end(key)
            return self.arrays[key]
        path = resolve_path(self.project, record['reference']['path'])
        signature = file_signature(path)
        if key in self.signatures and signature != self.signatures[key]:
            raise RuntimeError(f'Reference changed during evaluation for {key}')
        digest = self.provenance[key]['native_reference_sha256'] if key in self.provenance else stable_file_sha256(path)
        depth, valid = load_reference(self.project, record)
        valid = reference_mask(depth, valid)
        if file_signature(path) != signature:
            raise RuntimeError(f'Reference changed while decoding for {key}')
        decoded_digest = hashlib.sha256(depth.tobytes(order='C') + valid.tobytes(order='C')).hexdigest()
        provenance = {'target_id': key, 'native_reference_path': str(path.resolve()),
                      'native_reference_sha256': digest, 'decoded_reference_sha256': decoded_digest,
                      'frame_metadata_sha256': canonical_hash(record),
                      'valid_reference_pixels': int(valid.sum()), 'shape': list(depth.shape)}
        if key in self.expected and provenance != self.expected[key]:
            raise RuntimeError(f'Reference differs from frozen support for {key}')
        if key in self.provenance and provenance != self.provenance[key]:
            raise RuntimeError(f'Decoded reference changed during evaluation for {key}')
        self.signatures[key] = signature
        self.provenance[key] = provenance
        self.arrays[key] = (depth, valid)
        if len(self.arrays) > self.capacity:
            self.arrays.popitem(last=False)
        return depth, valid

    def verify_unchanged(self):
        for key, item in self.provenance.items():
            if file_signature(item['native_reference_path']) != self.signatures[key]:
                raise RuntimeError(f'Reference changed during evaluation for {key}')


def evaluation_inputs(project, run_root, datasets=None):
    project, run_root = Path(project), Path(run_root)
    identity_hash, targets = validate_run(project, run_root)
    supported = {'UAVScenes', 'UseGeo', 'MidAir'}
    requested = set(datasets) if datasets else supported
    targets = {key: row for key, row in targets.items() if row['dataset'] in supported & requested}
    if not targets:
        raise ValueError('E07/E11 need UAVScenes, UseGeo or MidAir targets in the selected run')
    base = project / 'experiments/manifests'
    selections, manifest_hashes = {}, {}
    for dataset in sorted({row['dataset'] for row in targets.values()}):
        path = base / f'formal_sources_{dataset}.jsonl'
        manifest_hashes[path.name] = stable_file_sha256(path)
        rows = list(read_jsonl(path))
        if len({row['target_id'] for row in rows}) != len(rows):
            raise ValueError(f'Duplicate target in {path}')
        if any(row.get('formal_ready') is not True or row.get('status') != 'selected'
               or row.get('selection_stage') != 'formal_frozen_after_UniDepthV2' for row in rows):
            raise ValueError(f'Formal source manifest is incomplete for {dataset}')
        summary_path = base / f'source_selection_{dataset}.json'
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            if summary['status'] != 'complete' or summary['formal_sources_sha256'] != manifest_hashes[path.name]:
                raise ValueError(f'Formal source summary is incomplete or changed for {dataset}')
        for row in rows:
            if row['target_id'] not in targets:
                continue
            if row.get('run_identity_sha256') != identity_hash:
                raise ValueError('Formal sources were selected from a different target run')
            ids = row['source_ids']
            if len(ids) > 3 or len(ids) != len(set(ids)) or row.get('source_count') != len(ids):
                raise ValueError('Invalid frozen source count/order')
            selections[row['target_id']] = row
    if set(selections) != set(targets):
        raise ValueError('Formal source manifests do not cover all selected targets')
    needed = set(targets) | {key for row in selections.values() for key in row['source_ids']}
    frames_path = base / 'frames.jsonl'
    frames_digest = stable_file_sha256(frames_path)
    frames = {}
    for row in read_jsonl(frames_path):
        if row['target_id'] in needed:
            if row['target_id'] in frames:
                raise ValueError('Duplicate needed frame ID')
            frames[row['target_id']] = row
    if set(frames) != needed:
        raise ValueError('Formal sources reference unknown frame IDs')
    for key, target in targets.items():
        if canonical_hash(target) != canonical_hash(frames[key]):
            raise ValueError(f'Frame metadata differs from the committed target manifest for {key}')
        camera(target)
        for source_id in selections[key]['source_ids']:
            source = frames[source_id]
            camera(source)
            if (source['dataset'], source['sequence']) != (target['dataset'], target['sequence']) or source['order'] >= target['order']:
                raise ValueError('Formal pair violates sequence or strictly-past ordering')
    profile_path = project / 'experiments/configs/data_profile.json'
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    if profile['reference_valid_min_m'] != .1 or profile['reference_valid_max_m'] != 200:
        raise ValueError('Data profile differs from fixed optical-z support (0.1,200)m')
    inputs = {'target_run_identity_sha256': identity_hash, 'config_sha256': canonical_hash(CONFIG),
              'target_ids_sha256': canonical_hash(sorted(targets)),
              'frames_manifest_sha256': frames_digest,
              'formal_source_manifests_sha256': manifest_hashes,
              'data_profile_sha256': stable_file_sha256(profile_path)}
    return targets, frames, selections, inputs


def freeze_correspondences(project, output, targets, frames, selections, inputs, references):
    """Commit the complete common support before the first prediction read."""
    output = Path(output)
    fixed_root = output / 'fixed'
    marker_path = fixed_root / 'freeze.json'
    pair_path = fixed_root / 'evaluation_pairs.jsonl'
    group_path = fixed_root / 'target_groups.jsonl'
    reference_path = fixed_root / 'references.jsonl'
    if marker_path.is_file():
        marker = json.loads(marker_path.read_text(encoding='utf-8'))
        payload = dict(marker)
        payload_hash = payload.pop('payload_sha256')
        if canonical_hash(payload) != payload_hash or marker['inputs'] != inputs:
            raise ValueError('Frozen evaluation identity differs from current inputs')
        for path, key in [(pair_path, 'pairs_sha256'), (group_path, 'groups_sha256'),
                          (reference_path, 'references_sha256')]:
            if stable_file_sha256(path) != marker[key]:
                raise ValueError(f'Frozen evaluation manifest changed at {path}')
        for row in read_jsonl(reference_path):
            if stable_file_sha256(row['native_reference_path']) != row['native_reference_sha256']:
                raise ValueError(f"Frozen reference changed for {row['target_id']}")
            references.expected[row['target_id']] = row
        return list(read_jsonl(pair_path)), list(read_jsonl(group_path)), marker
    pairs, groups = [], []
    for number, key in enumerate(sorted(targets), 1):
        target = targets[key]
        group = target_group(target, selections[key])
        group['conditions'] = source_conditions(group)
        groups.append(group)
        target_z, target_mask = references.get(target)
        for rank, source_id in enumerate(selections[key]['source_ids'], 1):
            source = frames[source_id]
            source_z, source_mask = references.get(source)
            fixed, support = build_correspondences(target, source, target_z, target_mask, source_z, source_mask)
            pair_id = canonical_hash([key, source_id])
            relative = Path('fixed/correspondences') / f'{pair_id}.npz'
            write_npz(output / relative, fixed)
            reference_kind = ('dense_reference_occlusion_verified' if target['dataset'] == 'MidAir'
                              else 'available_reference_verified_subset')
            pairs.append({'pair_id': pair_id, 'target_id': key, 'source_id': source_id,
                          'dataset': target['dataset'], 'sequence': target['sequence'],
                          'site': target.get('site', target['sequence']), 'selected_source_rank': rank,
                          'reference_visibility_identity': reference_kind,
                          'correspondences_path': relative.as_posix(),
                          'correspondences_sha256': stable_file_sha256(output / relative),
                          'target_reference_sha256': references.provenance[key]['native_reference_sha256'],
                          'source_reference_sha256': references.provenance[source_id]['native_reference_sha256'],
                          **support})
        if number % 25 == 0:
            print(json.dumps({'stage': 'freeze_GT_support', 'targets_done': number, 'targets_total': len(targets),
                              'pairs': len(pairs)}), flush=True)
    references.verify_unchanged()
    write_jsonl(pair_path, pairs)
    write_jsonl(group_path, groups)
    write_jsonl(reference_path, [references.provenance[key] for key in sorted(references.provenance)])
    marker = {'status': 'frozen_before_scoring', 'config': CONFIG, 'inputs': inputs,
              'pairs_sha256': stable_file_sha256(pair_path), 'groups_sha256': stable_file_sha256(group_path),
              'references_sha256': stable_file_sha256(reference_path),
              'pair_count': len(pairs), 'target_count': len(groups),
              'verified_correspondence_count': sum(row['verified_count'] for row in pairs),
              'zero_support_pair_count': sum(row['verified_count'] == 0 for row in pairs)}
    marker['payload_sha256'] = canonical_hash(marker)
    atomic_json(marker_path, marker)
    return pairs, groups, marker


class PredictionCache:
    """Read committed noK target/source runs without changing their contents."""

    def __init__(self, project, run_root, source_run_roots=(), cache_index=None):
        self.project = Path(project)
        self.runs = {}
        self.index = {}
        self.arrays = OrderedDict()
        self.details = {}
        self.signatures = {}
        self.baseline_identity = None
        self.add_run(run_root)
        for root in source_run_roots:
            self.add_run(root)
        self.index_sha256 = None
        self.index_path = Path(cache_index) if cache_index else None
        if cache_index:
            self.index_sha256 = stable_file_sha256(cache_index)
            for row in read_jsonl(cache_index):
                key = row['target_id']
                if key in self.index:
                    raise ValueError(f'Duplicate cache-index target {key}')
                if row.get('camera_mode') != 'noK' or row.get('model_weight_sha256') != self.baseline_identity['weights']['model.safetensors']:
                    raise ValueError(f'Cache index has an incompatible camera mode or model for {key}')
                root = self.add_run(row['run_root'])
                if row['run_identity_sha256'] != self.runs[root]['identity_hash']:
                    raise ValueError('Cache-index run identity differs from committed metadata')
                path = Path(row['depth_path'])
                if not path.is_absolute() or len(row['depth_sha256']) != 64:
                    raise ValueError('Cache index needs an absolute depth_path and depth_sha256')
                self.index[key] = dict(row, run_root=str(root))

    def add_run(self, run_root):
        root = Path(run_root).resolve()
        if root in self.runs:
            return root
        identity_hash, records = validate_run(self.project, root)
        metadata_path = root / 'meta/run.json'
        identity = json.loads(metadata_path.read_text(encoding='utf-8'))['identity']
        if self.baseline_identity is None:
            self.baseline_identity = identity
        for field in ['weights', 'source', 'backbone', 'camera_mode', 'data_profile_sha256']:
            if identity[field] != self.baseline_identity[field]:
                raise ValueError(f'Target/source runs differ in {field}')
        self.runs[root] = {'identity_hash': identity_hash, 'records': records,
                           'metadata_sha256': stable_file_sha256(metadata_path)}
        return root

    def get(self, record):
        key = record['target_id']
        if key in self.arrays:
            self.arrays.move_to_end(key)
            return self.arrays[key]
        if key in self.details and self.details[key]['status'] != 'ok':
            return None
        indexed = self.index.get(key)
        roots = [Path(indexed['run_root'])] if indexed else self.runs
        candidates, errors = [], []
        for root in roots:
            run = self.runs[root]
            if key not in run['records']:
                continue
            if canonical_hash(record) != canonical_hash(run['records'][key]):
                raise ValueError(f'Cache frame metadata differs for {key}')
            expected_path = (root / frame_paths(record)['depth']).resolve()
            if indexed and expected_path != Path(indexed['depth_path']).resolve():
                raise ValueError('Indexed depth path differs from its committed frame path')
            array, state, error = committed_prediction(root, record, run['identity_hash'])
            if state != 'ok':
                errors.append({'run_root': str(root), 'status': state, 'error': error})
                continue
            digest = stable_file_sha256(expected_path)
            if indexed and digest != indexed['depth_sha256']:
                raise ValueError(f'Indexed depth digest differs for {key}')
            candidates.append((array, expected_path, digest, root, run['identity_hash']))
        if not candidates:
            self.details[key] = {'target_id': key, 'status': 'missing_or_failed', 'errors': errors,
                                 'error': 'No verified committed noK prediction is available'}
            return None
        if len({row[2] for row in candidates}) != 1:
            raise ValueError(f'Conflicting committed predictions for {key}')
        array, path, digest, root, identity_hash = candidates[0]
        signature = file_signature(path)
        if key in self.signatures and self.signatures[key] != signature:
            raise RuntimeError(f'Prediction changed during scoring for {key}')
        self.signatures[key] = signature
        self.details[key] = {'target_id': key, 'status': 'ok', 'depth_path': str(path),
                             'depth_sha256': digest, 'run_root': str(root),
                             'run_identity_sha256': identity_hash, 'camera_mode': 'noK',
                             'model_weight_sha256': self.baseline_identity['weights']['model.safetensors']}
        self.arrays[key] = array
        if len(self.arrays) > 8:
            self.arrays.popitem(last=False)
        return array

    def verify_unchanged(self):
        if self.index_path and stable_file_sha256(self.index_path) != self.index_sha256:
            raise RuntimeError('Frozen prediction cache index changed during scoring')
        for key, signature in self.signatures.items():
            if file_signature(self.details[key]['depth_path']) != signature:
                raise RuntimeError(f'Prediction changed during scoring for {key}')
        for root, run in self.runs.items():
            if stable_file_sha256(root / 'meta/run.json') != run['metadata_sha256']:
                raise RuntimeError(f'Run identity changed during scoring at {root}')


def aggregate_levels(rows, metric_names, condition_keys=()):
    """Preserve equal sequence/site weighting and explicit child supports."""
    result = {}
    children = list(rows)
    for level, keys in [('sequence', ['dataset', 'site', 'sequence']),
                        ('site', ['dataset', 'site']), ('dataset', ['dataset'])]:
        grouped = defaultdict(list)
        for row in children:
            grouped[tuple(row.get(key) for key in [*condition_keys, *keys])].append(row)
        summaries = []
        for values, items in grouped.items():
            summary = dict(zip([*condition_keys, *keys], values))
            summary.update(level=level, children=len(items))
            for metric in metric_names:
                valid = [row[metric] for row in items if row.get(metric) is not None]
                summary[metric] = float(np.mean(valid)) if valid else None
                summary[metric + '_children_scored'] = len(valid)
            summary['units_total'] = sum(row.get('units_total', 1) for row in items)
            summary['units_scored'] = sum(row.get('units_scored', int(row.get(metric_names[0]) is not None)) for row in items)
            for count in ['candidate_reference_valid_pixels', 'verified_count',
                          'invalid_prediction_correspondences', 'zero_support_pairs', 'prediction_missing_units']:
                summary[count] = sum(row.get(count, 0) for row in items)
            denominator = summary['candidate_reference_valid_pixels']
            summary['pooled_reference_coverage'] = summary['verified_count'] / denominator if denominator else None
            summaries.append(summary)
        result[level] = summaries
        children = summaries
    return result


def evaluate(project, run_root, output, source_run_roots=(), cache_index=None, datasets=None, freeze_only=False):
    project, run_root, output = Path(project), Path(run_root).resolve(), Path(output).resolve()
    protected_roots = [run_root, *(Path(root).resolve() for root in source_run_roots)]
    if cache_index:
        protected_roots.extend(Path(row['run_root']).resolve() for row in read_jsonl(cache_index))
    for root in protected_roots:
        if output == root or output.is_relative_to(root):
            raise ValueError('Evaluation output must be outside every frozen prediction run')
    targets, frames, selections, inputs = evaluation_inputs(project, run_root, datasets)
    references = ReferenceCache(project)
    pairs, groups, frozen = freeze_correspondences(project, output, targets, frames, selections, inputs, references)
    if freeze_only:
        _, _, _, final_inputs = evaluation_inputs(project, run_root, datasets)
        if inputs != final_inputs:
            raise RuntimeError('Evaluation input manifests changed while freezing support')
        return {'status': 'frozen', 'output': str(output), 'pairs': len(pairs),
                'verified_correspondences': frozen['verified_correspondence_count']}
    atomic_json(output / 'summary.json', {'status': 'running', 'frozen_support_sha256': frozen['payload_sha256']})
    predictions = PredictionCache(project, run_root, source_run_roots, cache_index)
    frame_metrics = {}

    def frame_result(record):
        key = record['target_id']
        if key not in frame_metrics:
            depth = predictions.get(record)
            truth, valid = references.get(record)
            metrics = score_depth(depth if depth is not None else np.full_like(truth, np.nan), truth, valid)
            status = 'prediction_missing' if depth is None else ('ok' if metrics['AbsRel'] is not None else 'no_reference')
            frame_metrics[key] = {'target_id': key, 'dataset': record['dataset'], 'sequence': record['sequence'],
                                  'site': record.get('site', record['sequence']), 'status': status, **metrics}
        return frame_metrics[key]

    pair_rows = []
    for number, pair in enumerate(pairs, 1):
        target, source = frames[pair['target_id']], frames[pair['source_id']]
        fixed_path = output / pair['correspondences_path']
        if stable_file_sha256(fixed_path) != pair['correspondences_sha256']:
            raise ValueError(f"Frozen correspondences changed for {pair['pair_id']}")
        with np.load(fixed_path, allow_pickle=False) as archive:
            fixed = {key: archive[key] for key in archive.files}
        target_prediction, source_prediction = predictions.get(target), predictions.get(source)
        missing = target_prediction is None or source_prediction is None
        if target_prediction is None:
            target_prediction = np.full((target['height'], target['width']), np.nan, np.float32)
        if source_prediction is None:
            source_prediction = np.full((source['height'], source['width']), np.nan, np.float32)
        _, target_reference_mask = references.get(target)
        _, source_reference_mask = references.get(source)
        records, metrics = score_correspondences(target, source, fixed, target_prediction, source_prediction,
                                                  target_reference_mask, source_reference_mask)
        record_path = Path('geometry/cross_view_records') / f"{pair['pair_id']}.npz"
        write_npz(output / record_path, records)
        state = 'prediction_missing' if missing else ('ok' if pair['verified_count'] else 'no_verified_support')
        row = dict(pair, **metrics, status=state, zero_support_pairs=int(pair['verified_count'] == 0),
                   prediction_missing_units=int(missing), records_path=record_path.as_posix(),
                   records_sha256=stable_file_sha256(output / record_path))
        for prefix, record in [('target', target), ('source', source)]:
            result = frame_result(record)
            row.update({prefix + '_' + metric: result[metric] for metric in METRICS})
        pair_rows.append(row)
        if number % 25 == 0:
            print(json.dumps({'stage': 'score_fixed_pairs', 'pairs_done': number, 'pairs_total': len(pairs)}), flush=True)
    write_csv(output / 'geometry/cross_view_pairs.csv', pair_rows)
    for level, summaries in aggregate_levels(pair_rows, [*CROSS_METRICS, 'common_reference_correspondence_coverage']).items():
        write_csv(output / f'geometry/cross_view_summary_{level}.csv', summaries)

    history_rows = []
    for group in groups:
        record = targets[group['target_id']]
        result = frame_result(record)
        if group['dataset'] not in {'UAVScenes', 'MidAir'}:
            continue
        details = predictions.details[group['target_id']]
        for condition in group['conditions']:
            history_rows.append({**{key: value for key, value in group.items() if key not in ['conditions', 'source_ids']},
                                 **condition, **result, 'method': 'UniDepthV2', 'camera_mode': 'noK',
                                 'depth_path': details.get('depth_path'), 'depth_sha256': details.get('depth_sha256'),
                                 'fallback': False, 'fallback_rate': 0., 'anchor_count': None,
                                 'source_dependent_prediction_change': False,
                                 'prediction_missing_units': int(result['status'] == 'prediction_missing')})
    write_csv(output / 'metrics/history_per_target.csv', history_rows)
    condition_keys = ['condition', 'requested_source_count', 'dropout_rate', 'dropout_seed',
                      'population', 'group_axis', 'group_value']
    history_summaries = defaultdict(list)
    for population in ['all_targets', 'requested_N_available', 'three_sources_available']:
        selected = [row for row in history_rows
                    if (population != 'requested_N_available' or row['requested_source_count_available'])
                    and (population != 'three_sources_available' or row['available_source_count'] == 3)]
        for axis in ['all', 'baseline_group', 'parallax_group', 'available_source_count']:
            rows = [dict(row, population=population, group_axis=axis,
                         group_value='all' if axis == 'all' else str(row[axis])) for row in selected]
            for level, summaries in aggregate_levels(rows, [*METRICS, 'fallback_rate'], condition_keys).items():
                history_summaries[level].extend(summaries)
    for level, summaries in history_summaries.items():
        write_csv(output / f'metrics/history_summary_{level}.csv', summaries)
    write_csv(output / 'geometry/cross_view_frame_depth.csv', frame_metrics.values())
    references.verify_unchanged()
    predictions.verify_unchanged()
    # Revalidate manifest identities after scoring, before committing completion.
    _, _, _, final_inputs = evaluation_inputs(project, run_root, datasets)
    if inputs != final_inputs:
        raise RuntimeError('Evaluation input manifests changed during evaluation')
    write_jsonl(output / 'prediction_inputs.jsonl', [predictions.details[key] for key in sorted(predictions.details)])
    failures = [row for row in predictions.details.values() if row['status'] != 'ok']
    summary = {'status': 'incomplete' if failures else 'complete', 'method': 'UniDepthV2',
               'experiments': ['E07', 'E11'], 'output': str(output), 'config': CONFIG,
               'frozen_support_sha256': frozen['payload_sha256'],
               'cache_index_sha256': predictions.index_sha256,
               'pairs': len(pair_rows), 'zero_support_pairs': frozen['zero_support_pair_count'],
               'zero_source_targets': sum(group['available_source_count'] == 0 for group in groups),
               'verified_correspondences': frozen['verified_correspondence_count'],
               'history_targets': len({row['target_id'] for row in history_rows}),
               'prediction_inputs': len(predictions.details), 'missing_predictions': failures,
               'source_count_policy': CONFIG['single_frame_policy'],
               'history_group_geometry': 'frozen source-selection geometry, unrelated to test errors',
               'reference_coverage': 'sparse holes are unverified, no interpolation or filling of reference holes',
               'metrics_identity': 'fixed-correspondence d3D and normalized symmetric dz from manuscript equations, optical-z meters',
               'aggregation': CONFIG['aggregation'],
               'unavailable_measurements': {'anchor_count': 'not applicable to the single-frame model',
                                            'fallback': 'false because the same single-frame model runs without history'},
               'evaluator_sha256': stable_file_sha256(Path(__file__))}
    atomic_json(output / 'summary.json', summary)
    return summary


def self_test():
    """Analytical fixtures catch optical-z, pixel-centre and fixed-support errors."""
    target = {'target_id': 'MidAir/test/t', 'dataset': 'MidAir', 'sequence': 'test',
              'site': 'test', 'width': 4, 'height': 4, 'K': [[10., 0., .5],
              [0., 10., .5], [0., 0., 1.]], 'T_wc': np.eye(4).tolist(),
              'reference': {'sparse': False}}
    source = copy.deepcopy(target)
    source['target_id'] = 'MidAir/test/s'
    source['T_wc'][0][3] = -1.
    depth = np.full((4, 4), 10., np.float32)
    mask = np.ones((4, 4), bool)
    fixed, support = build_correspondences(target, source, depth, mask, depth, mask)
    assert support.get('verified_count') == 1, 'A translated plane must retain the fixed grid point'
    np.testing.assert_allclose(fixed['uv_target'], [[.5, .5]], atol=1e-12)
    np.testing.assert_allclose(fixed['uv_source'], [[1.5, .5]], atol=1e-12)
    records, metrics = score_correspondences(target, source, fixed, depth, depth)
    np.testing.assert_allclose(records['d3D_m'], [0.], atol=1e-12)
    assert metrics['cross_view_3d_median_m'] == 0.
    prediction = np.full_like(depth, 20.)
    records, metrics = score_correspondences(target, source, fixed, prediction, depth)
    np.testing.assert_allclose(records['d3D_m'], [10.], atol=1e-12)
    np.testing.assert_allclose(records['normalized_reprojection_depth_difference'], [1.], atol=1e-12)
    assert metrics['correspondence_count'] == 1
    outside_records, outside_metrics = score_correspondences(target, source, fixed, np.full_like(depth, .2), depth)
    assert outside_metrics['target_prediction_out_of_source_fov'] == 1
    assert outside_metrics['correspondence_count'] == 1
    np.testing.assert_allclose(outside_records['d3D_m'], [9.8], atol=1e-7)
    rotated_target = copy.deepcopy(target)
    rotated_target['K'] = [[10., 0., 1.5], [0., 10., 1.5], [0., 0., 1.]]
    rotated_source = copy.deepcopy(rotated_target)
    rotated_source['T_wc'] = [[0., -1., 0., 0.], [1., 0., 0., 0.],
                              [0., 0., 1., 0.], [0., 0., 0., 1.]]
    rotated_fixed, rotated_support = build_correspondences(rotated_target, rotated_source, depth, mask, depth, mask)
    assert rotated_support['verified_count'] == 1
    np.testing.assert_allclose(rotated_fixed['uv_source'], [[.5, 2.5]], atol=1e-12)
    rotated_records, _ = score_correspondences(rotated_target, rotated_source, rotated_fixed, depth, depth)
    np.testing.assert_allclose(rotated_records['d3D_m'], [0.], atol=1e-12)
    sparse_mask = mask.copy()
    sparse_mask[1, 2] = False
    fixed_sparse, sparse_support = build_correspondences(target, source, depth, mask, depth, sparse_mask)
    assert sparse_support['verified_count'] == 0, 'Missing source GT neighbors must remain unverified'
    assert len(fixed_sparse['correspondence_id']) == 0
    empty_fixed, empty_support = build_correspondences(target, source, depth, np.zeros_like(mask), depth, mask)
    assert empty_support['candidate_reference_valid_pixels'] == 0
    _, empty_metrics = score_correspondences(target, source, empty_fixed, depth, depth)
    assert empty_metrics['cross_view_3d_median_m'] is None and empty_metrics['correspondence_count'] == 0
    occluder = depth.copy()
    occluder[:2, 1:3] = 5.
    _, occlusion_support = build_correspondences(target, source, depth, mask, occluder, mask)
    assert occlusion_support['verified_count'] == 0, 'GT occlusion must reject a correspondence'
    invalid = prediction.copy()
    invalid[0, 0] = np.nan
    records, metrics = score_correspondences(target, source, fixed, invalid, depth)
    assert metrics['invalid_prediction_correspondences'] == 1
    assert metrics['cross_view_3d_median_m'] is None, 'Invalid outputs must never shrink common support'
    selection = {'source_ids': ['s1', 's2'], 'ranking': [
        {'source_id': 's1', 'baseline_m': .5, 'median_ray_parallax_deg': .5},
        {'source_id': 's2', 'baseline_m': 1.5, 'median_ray_parallax_deg': 1.5}]}
    group = target_group(target, selection)
    assert group.get('parallax_group') == '[1,3)', 'Group geometry must use frozen selector values'
    conditions = source_conditions(group)
    prefixes = [row for row in conditions if row['condition'] == 'source_count']
    assert [row['used_source_count'] for row in prefixes] == [0, 1, 2, 2]
    assert [row['requested_source_count_available'] for row in prefixes] == [True, True, True, False]
    assert prefixes[2]['source_ids'] == ['s1', 's2']
    assert source_conditions(group) == conditions, 'Dropout must be deterministic and reusable across methods'
    axial_source = copy.deepcopy(target)
    axial_source['T_wc'][2][3] = 2.
    axial_depth = np.full_like(depth, 8.)
    axial_fixed, _ = build_correspondences(target, axial_source, depth, mask, axial_depth, mask)
    axial_records, _ = score_correspondences(target, axial_source, axial_fixed, prediction, axial_depth)
    np.testing.assert_allclose(axial_records['normalized_reprojection_depth_difference'], [1.125], atol=1e-12)
    summaries = aggregate_levels([
        {'dataset': 'UAVScenes', 'site': 'a', 'sequence': 'a1', 'metric': 0.},
        {'dataset': 'UAVScenes', 'site': 'a', 'sequence': 'a1', 'metric': 0.},
        {'dataset': 'UAVScenes', 'site': 'a', 'sequence': 'a2', 'metric': 12.},
        {'dataset': 'UAVScenes', 'site': 'b', 'sequence': 'b1', 'metric': 0.}], ['metric'])
    assert summaries['dataset'][0]['metric'] == 3., 'Aggregate equal sequences and then equal sites'
    integration_self_test()
    return {'status': 'passed', 'fixtures': 19}


def integration_self_test():
    """Exercise real manifests, commits, sparse decoding and cache-index scoring."""
    import tempfile
    from run_unidepth import PINNED_COMMIT

    with tempfile.TemporaryDirectory(prefix='aerostr-cross-view-') as temporary:
        project = Path(temporary)
        profile = {'reference_valid_min_m': .1, 'reference_valid_max_m': 200.}
        profile_path = project / 'experiments/configs/data_profile.json'
        atomic_json(profile_path, profile)
        base = project / 'experiments/manifests'
        records = []
        for order, name, displacement in [(1, 's', -1.), (2, 't', 0.)]:
            transform = np.eye(4)
            transform[0, 3] = displacement
            record = {'target_id': f'UAVScenes/site01/{name}', 'frame_key': name,
                      'dataset': 'UAVScenes', 'sequence': 'site01', 'site': 'site',
                      'width': 4, 'height': 4, 'order': order, 'timestamp_s': float(order),
                      'K': [[10., 0., .5], [0., 10., .5], [0., 0., 1.]],
                      'T_wc': transform.tolist(), 'reference': {'path': f'reference/{name}.npz', 'sparse': True}}
            rows, columns = np.mgrid[:4, :4]
            write_npz(project / record['reference']['path'],
                      {'shape': np.array([4, 4]), 'u': columns.ravel(), 'v': rows.ravel(),
                       'z_m': np.full(16, 10., np.float32)})
            records.append(record)
        source, target = records
        write_jsonl(base / 'frames.jsonl', records)
        roots = []
        for label, record in [('target', target), ('source', source)]:
            manifest = base / f'{label}.jsonl'
            write_jsonl(manifest, [record])
            identity = {'method': 'UniDepthV2', 'backbone': 'vitb14', 'camera_mode': 'noK',
                        'source': {'commit': PINNED_COMMIT}, 'weights': {'config.json': '1' * 64,
                        'model.safetensors': '2' * 64}, 'data_profile_sha256': stable_file_sha256(profile_path),
                        'data_profile': profile, 'manifest_sha256': stable_file_sha256(manifest),
                        'selected_records_sha256': canonical_hash([record]),
                        'dataset_filter': ['UAVScenes'], 'sequence_filter': [], 'limit': None}
            identity_hash = canonical_hash(identity)
            root = project / f'{label}_run'
            atomic_json(root / 'meta/run.json', {'identity': identity, 'identity_sha256': identity_hash,
                                                'manifest_path': str(manifest)})
            paths = frame_paths(record)
            path = root / paths['depth']
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.full((4, 4), 10., np.float32), allow_pickle=False)
            commit = {'identity_sha256': identity_hash, 'target_id': record['target_id'], 'status': 'ok',
                      'fallback': False, 'outputs': {'depth': {'path': paths['depth'].as_posix(),
                      'sha256': stable_file_sha256(path)}}}
            commit['payload_sha256'] = canonical_hash(commit)
            atomic_json(root / paths['frame'], commit)
            roots.append(root)
        target_root, source_root = roots
        target_identity = json.loads((target_root / 'meta/run.json').read_text())['identity_sha256']
        selection = {'target_id': target['target_id'], 'dataset': 'UAVScenes', 'sequence': 'site01',
                     'formal_ready': True, 'status': 'selected', 'selection_stage': 'formal_frozen_after_UniDepthV2',
                     'run_identity_sha256': target_identity, 'source_ids': [source['target_id']], 'source_count': 1,
                     'ranking': [{'source_id': source['target_id'], 'baseline_m': 1., 'median_ray_parallax_deg': 2.}]}
        write_jsonl(base / 'formal_sources_UAVScenes.jsonl', [selection])
        output = project / 'evaluation'
        frozen = evaluate(project, target_root, output, freeze_only=True)
        assert frozen['status'] == 'frozen' and frozen['verified_correspondences'] == 6
        frozen_digest = stable_file_sha256(output / 'fixed/freeze.json')
        absent = evaluate(project, target_root, output)
        assert absent['status'] == 'incomplete' and len(absent['missing_predictions']) == 1
        assert absent['verified_correspondences'] == 6, 'Missing predictions must preserve frozen support'
        index_rows = []
        for record, root in [(target, target_root), (source, source_root)]:
            depth_path = root / frame_paths(record)['depth']
            index_rows.append({'target_id': record['target_id'], 'depth_path': str(depth_path),
                               'depth_sha256': stable_file_sha256(depth_path), 'run_root': str(root),
                               'run_identity_sha256': json.loads((root / 'meta/run.json').read_text())['identity_sha256'],
                               'camera_mode': 'noK', 'model_weight_sha256': '2' * 64})
        index_path = project / 'cache_index.jsonl'
        write_jsonl(index_path, index_rows)
        result = evaluate(project, target_root, output, cache_index=index_path)
        assert result['status'] == 'complete' and result['pairs'] == 1
        assert stable_file_sha256(output / 'fixed/freeze.json') == frozen_digest
        with (output / 'metrics/history_per_target.csv').open(newline='', encoding='utf-8') as stream:
            history = list(csv.DictReader(stream))
        assert len(history) == 10 and len({row['depth_sha256'] for row in history}) == 1
        assert len({row['AbsRel'] for row in history}) == 1 and history[0]['AbsRel'] == '0.0'
        separate = evaluate(project, target_root, project / 'separate_sources', source_run_roots=[source_root])
        assert separate['status'] == 'complete'
        try:
            evaluate(project, target_root, target_root / 'forbidden')
        except ValueError as error:
            assert 'outside every frozen prediction run' in str(error)
        else:
            raise AssertionError('Evaluation must never write inside a frozen prediction run')
        pairs = list(read_jsonl(output / 'fixed/evaluation_pairs.jsonl'))
        with np.load(output / pairs[0]['correspondences_path'], allow_pickle=False) as archived:
            assert len(archived['correspondence_id']) == 6
        # A changed native reference cannot silently overwrite an already-frozen Q.
        with (project / target['reference']['path']).open('ab') as stream:
            stream.write(b'changed')
        try:
            evaluate(project, target_root, output, freeze_only=True)
        except ValueError as error:
            assert 'Frozen reference changed' in str(error)
        else:
            raise AssertionError('Changed GT must invalidate the frozen manifest')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--project', type=Path, default=Path(os.environ.get('AEROSTR_ROOT', '/root/AeroSTR')))
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--source-run-root', type=Path, action='append', default=[])
    parser.add_argument('--cache-index', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dataset', choices=['UAVScenes', 'UseGeo', 'MidAir'], action='append')
    parser.add_argument('--freeze-only', action='store_true')
    arguments = parser.parse_args(argv)
    if arguments.self_test:
        print(json.dumps(self_test()))
        return 0
    if arguments.run_root is None or arguments.output is None:
        parser.error('--run-root and --output are required unless --self-test is used')
    summary = evaluate(arguments.project, arguments.run_root, arguments.output, arguments.source_run_root,
                       arguments.cache_index, arguments.dataset, arguments.freeze_only)
    print(json.dumps({key: summary[key] for key in ['status', 'output', 'pairs', 'verified_correspondences']}, indent=2))
    return 0 if summary['status'] in {'complete', 'frozen'} else 2


if __name__ == '__main__':
    raise SystemExit(main())
