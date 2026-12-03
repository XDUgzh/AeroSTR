"""Frozen E03/E10 local geometry evaluation on existing UniDepthV2 outputs."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerostr_data.common import resolve_path
from aerostr_data.dataset import load_reference, load_rgb, read_records
from run_unidepth import RunLock, atomic_json, canonical_hash, frame_paths, score_depth, sha256, write_csv


SEMANTIC_CLASSES = {
    1: 'animals', 2: 'trees', 3: 'dirt_ground', 4: 'ground_vegetation',
    5: 'rocky_ground', 6: 'boulders', 7: 'empty', 8: 'water',
    9: 'man_made_construction', 10: 'road', 11: 'train_track',
    12: 'road_sign', 13: 'other_man_made_objects',
}
SEMANTIC_GROUPS = {
    'animals': [1], 'vegetation': [2, 4], 'terrain_rock': [3, 5, 6],
    'water': [8], 'construction_objects': [9, 12, 13], 'road_track': [10, 11],
}
CONFIG = {
    'schema_version': 1, 'protocol': '2026-11-09.1', 'experiment': ['E03', 'E10'],
    'max_edge': 1024, 'work_pixel_center_offset': 0.5, 'depth_type': 'optical_z_m',
    'reference_support': 'finite GT and 0.1 < z < 200, no prediction-dependent exclusion',
    'edge_thresholds': [.05, .03, .10], 'main_edge_threshold': .05,
    'edges': 'four-neighbor right/down pairs, both GT endpoints valid, abs(log z1-log z2)>threshold, mark both endpoints',
    'prediction_edges': 'same GT-valid pairs as reference, no filling sparse holes',
    'radius': 'max(1, floor(0.003 * hypot(H,W) + 0.5)) pixels for tolerance and edge band',
    'edge_band': 'Euclidean distance <= radius from GT edge, intersect original GT support',
    'boundary_matching': 'symmetric many-to-one Euclidean nearest edge within radius',
    'empty_boundary': 'both empty => null F1/P/R; exactly one empty => F1=P=R=0',
    'distance_bins': [[0, 30], [30, 60], [60, 120], [120, 200]],
    'distance_interval': 'lower exclusive, upper inclusive, intersect strict GT support',
    'shape_alignment': 'one per-frame median(log(pred/GT)) on entire reference support, reused for all subgroups',
    'invalid_prediction': 'any nonfinite/nonpositive prediction in subgroup makes its depth metrics null; report counts',
    'normal_estimator': 'central two-pixel XYZ differences, cross(down,right), orient toward camera using n dot XYZ <= 0',
    'normal_support': 'GT center and four cardinal neighbors valid; finite nondegenerate official vector; complete predicted finite-positive stencil; no prediction hole exclusion from denominator',
    'normal_degenerate_epsilon': 1e-12,
    'official_normal_unit_norm_tolerance': .02,
    'normal_decoding': 'PNG RGB/255*2-1 gives (body_y,-body_z,body_x); optical=(R,-G,B), normalize without adaptive sign flip',
    'normal_resize': 'nearest-exact on full field of view, preserve native label resolution in input record',
    'normal_orientation_verification': {'samples': 'first 3 selected MidAir targets sorted by target_id, before loading predictions',
                                        'smooth_log_difference_max': .03, 'minimum_pixels': 100,
                                        'maximum_median_deg': 45., 'minimum_same_hemisphere_fraction': .65},
    'semantic_classes': SEMANTIC_CLASSES, 'semantic_groups': SEMANTIC_GROUPS,
    'semantic_unknown': '0, 7 and IDs outside official nonempty 1..13 retained as unknown_or_empty',
    'semantic_minimum_support': 1,
    'label_source': 'https://midair.ulg.ac.be/tech_specs.html',
    'uavscenes_labels': 'normal and semantic labels unavailable in prepared manifest, explicit null rows',
    'summary': 'frame arithmetic mean -> sequence arithmetic mean -> site mean for UAVScenes -> dataset mean; per-metric contributing counts reported',
    'panel_ranges': {'depth_m': [0.1, 200.], 'absolute_error_m': [0., 50.], 'normal_angle_deg': [0., 90.]},
    'panel_crop': 'full work frame (0,0,W,H), reused from committed fixed visualization IDs',
    'sampling': 'every target in committed run selected_targets manifest, no pixel sampling',
}


def depth_metrics(prediction, truth, support, frame_log_bias=None):
    result = score_depth(prediction, truth, support)
    if frame_log_bias is not None and result['logMAE'] is not None:
        residual = np.log(prediction[support].astype(np.float64)) - np.log(truth[support].astype(np.float64))
        result['shape_error'] = float(np.mean(np.abs(residual - frame_log_bias)))
    result['ScaleBias'] = result['scale_bias']
    result['ShapeMAE'] = result['shape_error']
    result['support_count'] = result['valid_reference_count']
    return result


def depth_edges(depth, support, threshold):
    safe = np.where(np.isfinite(depth) & (depth > 0), depth, 1.).astype(np.float64)
    logs = np.log(safe)
    edges = np.zeros(depth.shape, bool)
    eligible = np.zeros(depth.shape, bool)
    pair_count = 0
    for first, second in [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])]:
        pair = support[first] & support[second]
        changed = pair & (np.abs(logs[first] - logs[second]) > threshold)
        edges[first] |= changed
        edges[second] |= changed
        eligible[first] |= pair
        eligible[second] |= pair
        pair_count += int(pair.sum())
    return edges, eligible, pair_count


def edge_distance(edges):
    if not edges.any():
        return np.full(edges.shape, np.inf)
    return distance_transform_edt(~edges)


def boundary_metrics(reference, prediction, radius):
    ntruth, npred = int(reference.sum()), int(prediction.sum())
    result = {'reference_edge_count': ntruth, 'prediction_edge_count': npred,
              'boundary_precision': None, 'boundary_recall': None, 'boundary_F1': None}
    if not ntruth and not npred:
        return result
    precision = float((edge_distance(reference)[prediction] <= radius).mean()) if npred and ntruth else 0.
    recall = float((edge_distance(prediction)[reference] <= radius).mean()) if ntruth and npred else 0.
    result.update(boundary_precision=precision, boundary_recall=recall,
                  boundary_F1=2 * precision * recall / (precision + recall) if precision + recall else 0.)
    return result


def stencil_support(support):
    result = np.zeros(support.shape, bool)
    result[1:-1, 1:-1] = (support[1:-1, 1:-1] & support[:-2, 1:-1] & support[2:, 1:-1]
                          & support[1:-1, :-2] & support[1:-1, 2:])
    return result


def estimate_normals(depth, support, K):
    height, width = depth.shape
    ys, xs = np.indices(depth.shape, dtype=np.float64)
    rays = np.stack([xs + .5, ys + .5, np.ones(depth.shape)], axis=-1) @ np.linalg.inv(K).T
    points = np.where(np.isfinite(depth), depth, 0.)[..., None] * rays
    vectors = np.zeros((height, width, 3), np.float64)
    vectors[1:-1, 1:-1] = np.cross(points[2:, 1:-1] - points[:-2, 1:-1],
                                  points[1:-1, 2:] - points[1:-1, :-2])
    lengths = np.linalg.norm(vectors, axis=-1)
    valid = stencil_support(support & np.isfinite(depth) & (depth > 0)) & (lengths > 1e-12)
    vectors /= np.maximum(lengths[..., None], 1e-12)
    vectors *= np.where(np.sum(vectors * points, axis=-1) > 0, -1., 1.)[..., None]
    vectors[~valid] = 0.
    return vectors.astype(np.float32), valid


def decode_midair_normals(rgb, shape):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError('Official MidAir normals must be RGB uint8')
    vectors = rgb.astype(np.float32) / 255. * 2. - 1.
    vectors[..., 1] *= -1.
    lengths = np.linalg.norm(vectors, axis=-1)
    # Quantization of a valid unit vector changes its norm by at most sqrt(3)/255.
    valid = np.isfinite(lengths) & (np.abs(lengths - 1.) <= CONFIG['official_normal_unit_norm_tolerance'])
    vectors /= np.maximum(lengths[..., None], 1e-12)
    if vectors.shape[:2] != tuple(shape):
        vectors = cv2.resize(vectors, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST_EXACT)
        valid = cv2.resize(valid.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    return vectors, valid


def distance_masks(truth, support):
    return {f'{low}_{high}m': support & (truth > low) & (truth <= high)
            for low, high in CONFIG['distance_bins']}


def semantic_masks(labels):
    result = {group: np.isin(labels, indexes) for group, indexes in SEMANTIC_GROUPS.items()}
    result['unknown_or_empty'] = ~np.isin(labels, [index for indexes in SEMANTIC_GROUPS.values() for index in indexes])
    return result


def read_label(project, path_value, shape, normals=False):
    if not path_value:
        return None, None, {'status': 'unavailable', 'reason': 'label_path_absent_from_prepared_manifest'}
    path = resolve_path(project, path_value)
    if not path.is_file():
        return None, None, {'status': 'unavailable', 'reason': 'label_file_missing', 'path': str(path)}
    raw = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f'Could not decode label {path}')
    identity = {'status': 'available', 'path': str(path), 'bytes': len(raw),
                'sha256': hashlib.sha256(raw).hexdigest(), 'native_shape': list(image.shape)}
    if normals:
        value, valid = decode_midair_normals(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), shape)
    else:
        if image.dtype != np.uint8 or image.ndim != 2:
            raise ValueError(f'Official MidAir semantics must be single-channel uint8: {path}')
        identity['observed_ids'] = np.unique(image).tolist()
        value = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST_EXACT) if image.shape != tuple(shape) else image
        valid = np.ones(shape, bool)
    return value, valid, identity


def verify_orientation(project, records):
    """Verify a fixed official transform using references before reading predictions."""
    settings = CONFIG['normal_orientation_verification']
    samples = sorted((r for r in records if r['dataset'] == 'MidAir'), key=lambda r: r['target_id'])[:3]
    results = []
    for record in samples:
        depth, support = load_reference(project, record)
        official, official_valid, identity = read_label(project, record['reference'].get('normals_path'), depth.shape, normals=True)
        result = {'target_id': record['target_id'], 'normal_input': identity}
        if official is None:
            result['status'] = 'unavailable'
            results.append(result)
            continue
        computed, valid = estimate_normals(depth, support, np.asarray(record['K'], np.float64))
        smooth = valid & official_valid
        center = np.log(np.maximum(depth[1:-1, 1:-1], .01))
        for other in [depth[:-2, 1:-1], depth[2:, 1:-1], depth[1:-1, :-2], depth[1:-1, 2:]]:
            smooth[1:-1, 1:-1] &= np.abs(np.log(np.maximum(other, .01)) - center) < settings['smooth_log_difference_max']
        angles = np.degrees(np.arccos(np.clip(np.sum(computed[smooth] * official[smooth], axis=-1), -1, 1)))
        result['support_count'] = int(len(angles))
        result['median_deg'] = float(np.median(angles)) if len(angles) else None
        result['p90_deg'] = float(np.percentile(angles, 90)) if len(angles) else None
        result['same_hemisphere_fraction'] = float((angles < 90).mean()) if len(angles) else None
        result['reference_sha256'] = sha256(resolve_path(project, record['reference']['path']))
        result['status'] = 'verified' if (len(angles) >= settings['minimum_pixels']
            and result['median_deg'] <= settings['maximum_median_deg']
            and result['same_hemisphere_fraction'] >= settings['minimum_same_hemisphere_fraction']) else 'verification_failed'
        results.append(result)
    available = [r for r in results if r['status'] != 'unavailable']
    return {'status': 'verified' if available and all(r['status'] == 'verified' for r in available) else 'unverified',
            'fixed_transform': 'optical=(R,-G,B), no fitted transform or sign', 'samples': results}


def angular_metrics(angles, expected_support, predicted_valid, group):
    support = expected_support & group
    count = int(support.sum())
    invalid = int((support & ~predicted_valid).sum())
    result = {'normal_support_count': count, 'invalid_predicted_normal_count': invalid,
              'normal_mean_deg': None, 'normal_median_deg': None, 'normal_p90_deg': None,
              'normal_below_11_25': None, 'normal_below_22_5': None, 'normal_below_30': None}
    if count and not invalid:
        values = angles[support]
        result.update(normal_mean_deg=float(np.mean(values)), normal_median_deg=float(np.median(values)),
                      normal_p90_deg=float(np.percentile(values, 90)),
                      normal_below_11_25=float((values < 11.25).mean()),
                      normal_below_22_5=float((values < 22.5).mean()), normal_below_30=float((values < 30).mean()))
    return result


def paint_scalar(values, support, limits, logarithmic=False):
    low, high = limits
    safe = np.where(np.isfinite(values), values, low)
    if logarithmic:
        scaled = (np.log(np.maximum(safe, low)) - np.log(low)) / (np.log(high) - np.log(low))
    else:
        scaled = (safe - low) / (high - low)
    colors = cv2.applyColorMap(np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    colors[~support] = 0
    return colors


def save_panel(output, project, record, truth, support, prediction, edge, predicted_edge, band,
               official, predicted_normal, normal_support, angles):
    rgb = cv2.cvtColor(load_rgb(project, record), cv2.COLOR_RGB2BGR)
    ranges = CONFIG['panel_ranges']
    finite_prediction = np.isfinite(prediction) & (prediction > 0)
    overlay = rgb.copy()
    overlay[edge] = [0, 255, 0]
    overlay[predicted_edge & ~edge] = [255, 0, 255]
    support_picture = np.zeros_like(rgb)
    support_picture[support] = [100, 100, 100]
    support_picture[band] = [0, 170, 255]
    pictures = [rgb, paint_scalar(truth, support, ranges['depth_m'], True),
                paint_scalar(prediction, finite_prediction, ranges['depth_m'], True),
                paint_scalar(np.abs(prediction - truth), support & finite_prediction, ranges['absolute_error_m']),
                overlay, support_picture]
    names = ['RGB', 'GT z logcolor 0.1-200m', 'Prediction z logcolor 0.1-200m',
             'Absolute error 0-50m', 'Edges GT green / pred magenta', 'GT support gray / edge band orange']
    if official is not None:
        for value, mask, name in [(official, normal_support, 'Official normals optical RGB'),
                                  (predicted_normal, normal_support, 'Predicted camera-facing normals')]:
            colors = np.rint(np.clip((value + 1.) / 2., 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
            colors[~mask] = 0
            pictures.append(colors)
            names.append(name)
        pictures.append(paint_scalar(angles, normal_support & np.isfinite(angles), ranges['normal_angle_deg']))
        names.append('Normal angular error 0-90deg')
    tiles = []
    for picture, name in zip(pictures, names):
        ratio = min(1., 512 / max(picture.shape[:2]))
        picture = cv2.resize(picture, (round(picture.shape[1] * ratio), round(picture.shape[0] * ratio)), interpolation=cv2.INTER_AREA)
        tile = np.zeros((552, 512, 3), np.uint8)
        tile[32:32 + picture.shape[0], :picture.shape[1]] = picture
        cv2.putText(tile, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    panel = np.concatenate([np.concatenate(tiles[i:i + 3], axis=1) for i in range(0, len(tiles), 3)], axis=0)
    path = output / 'panels' / frame_paths(record)['panel'].relative_to('visualizations')
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.png', panel)
    if not ok:
        raise OSError(f'Could not encode {path}')
    path.write_bytes(encoded.tobytes())


def evaluate_frame(project, run_root, output, record, config_hash, normal_verified, fixed_panel, committed_hash=None):
    paths = frame_paths(record)
    if committed_hash is not None and sha256(run_root / paths['frame']) != committed_hash:
        raise ValueError('Frame commit SHA256 differs from run completion manifest')
    committed = json.loads((run_root / paths['frame']).read_text(encoding='utf-8'))
    expected_identity = json.loads((run_root / 'meta/run.json').read_text(encoding='utf-8'))['identity_sha256']
    if committed.get('target_id') != record['target_id'] or committed.get('identity_sha256') != expected_identity:
        raise ValueError('Frame commit identity differs from run or target')
    prediction_path = run_root / paths['depth']
    pred_hash = sha256(prediction_path)
    if pred_hash != committed['outputs']['depth']['sha256']:
        raise ValueError('Prediction SHA256 differs from frame commit')
    ref_path = resolve_path(project, record['reference']['path'])
    reference_hash = sha256(ref_path)
    if reference_hash != committed['reference_sha256']:
        raise ValueError('Reference SHA256 differs from inference reference')
    prediction = np.load(prediction_path, allow_pickle=False)
    truth, support = load_reference(project, record)
    if prediction.dtype != np.float32 or prediction.shape != truth.shape:
        raise ValueError('Prediction must be work-grid float32')
    sparse = bool(record['reference'].get('sparse', False))
    identity = {'target_id': record['target_id'], 'prediction_sha256': pred_hash, 'reference_sha256': reference_hash,
                'prediction_path': str(prediction_path), 'reference_path': str(ref_path)}
    official = labels = None
    official_valid = np.zeros(support.shape, bool)
    identity['normals'] = identity['segmentation'] = {'status': 'unavailable', 'reason': 'no_prepared_official_labels'}
    if record['dataset'] == 'MidAir':
        official, official_valid, identity['normals'] = read_label(project, record['reference'].get('normals_path'), truth.shape, normals=True)
        labels, _, identity['segmentation'] = read_label(project, record['reference'].get('segmentation_path'), truth.shape)
    angles = np.full(truth.shape, np.nan, np.float32)
    expected_normal = np.zeros(support.shape, bool)
    predicted_normal, predicted_normal_valid = estimate_normals(prediction, support, np.asarray(record['K'], np.float64)) if official is not None else (None, np.zeros(support.shape, bool))
    if official is not None and normal_verified:
        expected_normal = stencil_support(support) & official_valid
        usable = expected_normal & predicted_normal_valid
        angles[usable] = np.degrees(np.arccos(np.clip(np.sum(predicted_normal[usable] * official[usable], axis=-1), -1, 1)))
    base = {'method': 'UniDepthV2', 'target_id': record['target_id'], 'dataset': record['dataset'],
            'sequence': record['sequence'], 'site': record.get('site', record['dataset']),
            'config_sha256': config_hash, 'reference_type': 'sparse_lidar' if sparse else 'dense',
            'normal_status': 'verified_official' if official is not None and normal_verified else 'unavailable_or_unverified',
            'semantic_status': 'official' if labels is not None else 'unavailable'}
    global_metrics = depth_metrics(prediction, truth, support)
    bias = global_metrics['signed_log_bias']
    rows = []
    groups = [('all', 'all', support, None)]
    groups.extend(('distance', name, mask, None) for name, mask in distance_masks(truth, support).items())
    if labels is not None:
        groups.extend(('semantic', name, mask & support, None) for name, mask in semantic_masks(labels).items())
    else:
        rows.append({**base, 'scope': 'semantic', 'group': 'unavailable', 'status': 'unavailable', 'support_count': 0})
    if official is None or not normal_verified:
        rows.append({**base, 'scope': 'normal', 'group': 'unavailable', 'status': 'unavailable', 'support_count': 0})
    radius = max(1, int(math.floor(.003 * math.hypot(*truth.shape) + .5)))
    main_edges = main_pred_edges = main_band = None
    invalid_prediction = ~np.isfinite(prediction) | (prediction <= 0)
    for threshold in CONFIG['edge_thresholds']:
        edges, eligible, pairs = depth_edges(truth, support, threshold)
        predicted_edges, _, _ = depth_edges(prediction, support, threshold)
        boundary = boundary_metrics(edges, predicted_edges, radius)
        if (invalid_prediction & eligible).any():
            boundary.update(boundary_precision=None, boundary_recall=None, boundary_F1=None)
        band = support & (edge_distance(edges) <= radius)
        groups.extend([('edge_band', 'edge', band, threshold), ('edge_band', 'nonedge', support & ~band, threshold)])
        rows.append({**base, **boundary, 'scope': 'boundary', 'group': 'adjacent_valid_pairs',
                     'threshold': threshold, 'tolerance_px': radius, 'support_count': int(eligible.sum()),
                     'adjacent_pair_count': pairs, 'invalid_prediction_on_reference': int((invalid_prediction & eligible).sum()),
                     'status': 'invalid_prediction' if (invalid_prediction & eligible).any() else ('ok' if pairs else 'empty_support')})
        if threshold == CONFIG['main_edge_threshold']:
            main_edges, main_pred_edges, main_band = edges, predicted_edges, band
    for scope, name, mask, threshold in groups:
        metrics = depth_metrics(prediction, truth, mask, bias)
        if bias is None:
            metrics['ShapeMAE'] = metrics['shape_error'] = None
        normals = angular_metrics(angles, expected_normal, predicted_normal_valid, mask)
        status = 'empty_support' if not mask.any() else ('invalid_prediction' if metrics['AbsRel'] is None else 'ok')
        rows.append({**base, **metrics, **normals, 'scope': scope, 'group': name, 'threshold': threshold,
                     'status': status, 'frame_signed_log_bias': bias})
    if fixed_panel:
        save_panel(output, project, record, truth, support, prediction, main_edges, main_pred_edges, main_band,
                   official if normal_verified else None, predicted_normal, expected_normal, angles)
        support_path = output / 'supports' / paths['depth'].relative_to('predictions/depth_z')
        support_path = support_path.with_suffix('.npz')
        support_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(support_path, reference_valid=support, edge_main=main_edges,
                            edge_band_main=main_band, normal_reference_support=expected_normal,
                            normal_prediction_valid=predicted_normal_valid)
    identity['reference_support_count'] = int(support.sum())
    identity['normal_reference_support_count'] = int(expected_normal.sum())
    return rows, identity


MEASURE_COLUMNS = ['AbsRel', 'RMSE_m', 'logMAE', 'delta1', 'ScaleBias', 'ShapeMAE',
                   'signed_log_bias', 'frame_signed_log_bias', 'boundary_precision', 'boundary_recall', 'boundary_F1',
                   'normal_mean_deg', 'normal_median_deg', 'normal_p90_deg', 'normal_below_11_25',
                   'normal_below_22_5', 'normal_below_30']
COUNT_COLUMNS = ['support_count', 'normal_support_count', 'invalid_predicted_normal_count',
                 'invalid_prediction_on_reference', 'adjacent_pair_count', 'reference_edge_count', 'prediction_edge_count']
ROW_COLUMNS = ['method', 'dataset', 'site', 'sequence', 'target_id', 'config_sha256', 'reference_type',
               'scope', 'group', 'threshold', 'status', 'normal_status', 'semantic_status', 'tolerance_px',
               *COUNT_COLUMNS, *MEASURE_COLUMNS]


def aggregate(rows, level):
    fields = ['method', 'dataset', 'scope', 'group', 'threshold', 'reference_type', 'config_sha256']
    if level in ('sequence', 'site'):
        fields.append('site')
    if level == 'sequence':
        fields.append('sequence')
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(k) for k in fields)].append(row)
    result = []
    for key, values in grouped.items():
        summary = dict(zip(fields, key))
        summary['contributing_units'] = len(values)
        summary['target_count'] = sum(r.get('target_count', 1) for r in values)
        summary['targets_with_support'] = sum(r.get('targets_with_support', int(r.get('support_count', 0) > 0)) for r in values)
        summary['targets_with_normal_support'] = sum(r.get('targets_with_normal_support', int(r.get('normal_support_count', 0) > 0)) for r in values)
        summary['failed_target_count'] = sum(r.get('failed_target_count', int(r.get('status') == 'failed')) for r in values)
        for name in COUNT_COLUMNS:
            summary[name] = sum(r.get(name, 0) or 0 for r in values)
        for name in MEASURE_COLUMNS:
            finite = [r[name] for r in values if r.get(name) is not None and np.isfinite(r[name])]
            summary[name] = float(np.mean(finite)) if finite else None
            summary[name + '_contributing_units'] = len(finite)
        result.append(summary)
    return result


def export_results(output, rows):
    write_csv(output / 'metrics/per_frame.csv', rows, ROW_COLUMNS)
    sequences = aggregate(rows, 'sequence')
    sites = aggregate(sequences, 'site')
    dataset_units = [r for r in sites if r['dataset'] == 'UAVScenes'] + [r for r in sequences if r['dataset'] != 'UAVScenes']
    datasets = aggregate(dataset_units, 'dataset')
    summary_fields = ['method', 'dataset', 'site', 'sequence', 'config_sha256', 'reference_type',
                      'scope', 'group', 'threshold', 'contributing_units', 'target_count', 'targets_with_support',
                      'targets_with_normal_support', 'failed_target_count', *COUNT_COLUMNS, *MEASURE_COLUMNS,
                      *(name + '_contributing_units' for name in MEASURE_COLUMNS)]
    for name, values in [('sequence', sequences), ('site', sites), ('dataset', datasets)]:
        write_csv(output / f'metrics/summary_{name}.csv', values, summary_fields)


def run_evaluation(project, run_root, output, datasets=None):
    """Serialize evaluation writers while retaining inference outputs as inputs."""
    output, run_root = Path(output).resolve(), Path(run_root).resolve()
    if output == run_root or output in run_root.parents:
        raise ValueError('Evaluation output must be distinct from and must not contain the inference run')
    output.mkdir(parents=True, exist_ok=True)
    with RunLock(output / '.lock'):
        return _run_evaluation(project, run_root, output, datasets)


def _run_evaluation(project, run_root, output, datasets=None):
    project, run_root, output = Path(project).resolve(), Path(run_root).resolve(), Path(output).resolve()
    if output == run_root or output in run_root.parents:
        raise ValueError('Evaluation output must be distinct from and must not contain the inference run')
    manifest = run_root / 'manifests/selected_targets.jsonl'
    run_meta = run_root / 'meta/run.json'
    completion_path = run_root / 'completion.json'
    if not manifest.is_file() or not run_meta.is_file() or not completion_path.is_file():
        raise FileNotFoundError('Committed run manifest, meta/run.json or completion.json missing')
    completion = json.loads(completion_path.read_text(encoding='utf-8'))
    metadata = json.loads(run_meta.read_text(encoding='utf-8'))
    if completion.get('status') not in ['complete', 'completed_with_failures'] or completion.get('identity_sha256') != metadata['identity_sha256']:
        raise ValueError('Run completion identity or final status is invalid')
    for relative in ['manifests/selected_targets.jsonl', 'meta/run.json', 'manifests/fixed_visualizations.json']:
        if sha256(run_root / relative) != completion['files'].get(relative):
            raise ValueError(f'Frozen input differs from run completion manifest: {relative}')
    records = [r for r in read_records(manifest) if r['dataset'] in (datasets or ['MidAir', 'UAVScenes'])]
    if not records:
        raise ValueError('No MidAir or UAVScenes frames selected')
    if len({r['target_id'] for r in records}) != len(records):
        raise ValueError('Duplicate target IDs in run')
    for record in records:
        K = np.asarray(record['K'], np.float64)
        if (min(record['height'], record['width']) <= 0 or max(record['height'], record['width']) > 1024
            or record.get('work_pixel_center_offset') != .5 or K.shape != (3, 3) or not np.isfinite(K).all()):
            raise ValueError(f'Frozen work-grid violation: {record["target_id"]}')
    profile_path = project / 'experiments/configs/data_profile.json'
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    if float(profile['reference_valid_min_m']) != .1 or float(profile['reference_valid_max_m']) != 200.:
        raise ValueError('Reference profile differs from frozen 0.1 < z < 200 protocol')
    fixed_path = run_root / 'manifests/fixed_visualizations.json'
    fixed = json.loads(fixed_path.read_text(encoding='utf-8')) if fixed_path.is_file() else {'target_ids': []}
    fixed_ids = set(fixed['target_ids'])
    config = {**CONFIG, 'source_sha256': sha256(Path(__file__)), 'manifest_sha256': sha256(manifest),
              'run_metadata_sha256': sha256(run_meta), 'data_profile_sha256': sha256(profile_path),
              'run_completion_sha256': sha256(completion_path),
              'inference_identity_sha256': metadata['identity_sha256'],
              'camera_mode': metadata.get('identity', {}).get('camera_mode', 'unspecified'),
              'fixed_visualizations_sha256': sha256(fixed_path) if fixed_path.is_file() else None,
              'selected_target_ids': [r['target_id'] for r in records],
              'fixed_panel_ids': [r['target_id'] for r in records if r['target_id'] in fixed_ids],
              'orientation_sample_ids': sorted(r['target_id'] for r in records if r['dataset'] == 'MidAir')[:3],
              'run_root': str(run_root)}
    config_hash = canonical_hash(config)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / 'config.json'
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding='utf-8'))
        if previous.get('config_sha256') != config_hash:
            raise ValueError('Output directory already contains another configuration')
    elif any(path.name != '.lock' for path in output.iterdir()):
        raise ValueError('Output directory is nonempty without a matching evaluation configuration')
    # This commit precedes reference/prediction evaluation and captures every choice.
    atomic_json(config_path, {'config_sha256': config_hash, 'config': config})
    for name in ['report.json', 'artifacts.jsonl']:
        (output / name).unlink(missing_ok=True)
    started = time.time()
    orientation = verify_orientation(project, records)
    atomic_json(output / 'normal_orientation_verification.json', orientation)
    rows, failures, input_records = [], [], []
    cv2.setNumThreads(2)
    for index, record in enumerate(records, 1):
        try:
            committed_hash = completion['files'].get(frame_paths(record)['frame'].as_posix())
            if not committed_hash:
                raise ValueError('Target frame is absent from run completion manifest')
            frame_rows, identity = evaluate_frame(project, run_root, output, record, config_hash,
                                                  orientation['status'] == 'verified', record['target_id'] in fixed_ids, committed_hash)
            rows.extend(frame_rows)
            input_records.append(identity)
        except Exception as error:
            failure = {'target_id': record['target_id'], 'error': f'{type(error).__name__}: {error}'}
            failures.append(failure)
            rows.append({'method': 'UniDepthV2', 'dataset': record['dataset'], 'site': record.get('site'),
                         'sequence': record['sequence'], 'target_id': record['target_id'], 'config_sha256': config_hash,
                         'scope': 'all', 'group': 'all', 'status': 'failed', 'support_count': 0})
        if index == 1 or index % 25 == 0 or index == len(records):
            print(f'Local geometry {index}/{len(records)} failures={len(failures)} elapsed_s={time.time() - started:.1f}', flush=True)
    export_results(output, rows)
    with (output / 'inputs.jsonl').open('w', encoding='utf-8') as stream:
        for identity in input_records:
            stream.write(json.dumps(identity, ensure_ascii=False) + '\n')
    atomic_json(output / 'failures.json', failures)
    completed_ids = {r['target_id'] for r in input_records}
    expected_panels = {r['target_id'] for r in records if r['target_id'] in fixed_ids}
    invalid_targets = {r['target_id'] for r in rows if r.get('scope') == 'all' and r.get('status') == 'invalid_prediction'}
    midair_ids = {r['target_id'] for r in records if r['dataset'] == 'MidAir'}
    label_gap_ids = {r['target_id'] for r in input_records if r['target_id'] in midair_ids
                     and (r['normals']['status'] != 'available' or r['segmentation']['status'] != 'available')}
    normal_unverified = bool(midair_ids) and orientation['status'] != 'verified'
    report = {'status': 'incomplete' if failures or invalid_targets or label_gap_ids or normal_unverified else 'complete',
              'config_sha256': config_hash,
              'selected_target_count': len(records), 'evaluated_target_count': len(input_records),
              'failure_count': len(failures), 'normal_orientation_status': orientation['status'],
              'invalid_prediction_target_count': len(invalid_targets),
              'missing_required_midair_label_target_count': len(label_gap_ids),
              'normal_labels_available_targets': sum(r['normals']['status'] == 'available' for r in input_records),
              'semantic_labels_available_targets': sum(r['segmentation']['status'] == 'available' for r in input_records),
              'fixed_panel_expected_count': len(expected_panels),
              'fixed_panel_completed_count': len(expected_panels & completed_ids),
              'elapsed_s': time.time() - started,
              'environment': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'opencv': cv2.__version__},
              'label_limitations': 'UAVScenes normal/semantic labels absent in prepared manifests. Sparse edges use only valid neighboring LiDAR measurements.',
              'support_artifacts': 'All frames have scalar support counts in CSV and inputs.jsonl; exact support NPZs are saved for fixed diagnostic panels.'}
    atomic_json(output / 'report.json', report)
    with (output / 'artifacts.jsonl').open('w', encoding='utf-8') as stream:
        for path in sorted(output.rglob('*')):
            if path.is_file() and path.name not in ['artifacts.jsonl', '.lock']:
                stream.write(json.dumps({'path': path.relative_to(output).as_posix(), 'bytes': path.stat().st_size,
                                         'sha256': sha256(path)}) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


def self_test():
    """Small independent numerical cases for protocol-sensitive operations."""
    class GeometryTests(unittest.TestCase):
        def test_scale_shape_decomposition_and_reference_only_support(self):
            result = depth_metrics(np.array([[2., 4., np.nan]]),
                                   np.array([[1., 2., 0.]]), np.array([[1, 1, 0]], bool))
            self.assertAlmostEqual(result['AbsRel'], 1.)
            self.assertAlmostEqual(result['ScaleBias'], np.log(2.))
            self.assertAlmostEqual(result['ShapeMAE'], 0.)
            result = depth_metrics(np.array([[np.nan]]), np.array([[1.]]), np.ones((1, 1), bool))
            self.assertIsNone(result['AbsRel'])
            self.assertEqual(result['invalid_prediction_on_reference'], 1)
            group = depth_metrics(np.array([[2.]]), np.array([[1.]]), np.ones((1, 1), bool), frame_log_bias=0.)
            self.assertAlmostEqual(group['ShapeMAE'], np.log(2.))

        def test_edges_do_not_cross_sparse_holes(self):
            truth = np.array([[1., 100., 2.], [1., 1., 2.]])
            valid = np.array([[1, 0, 1], [1, 1, 1]], bool)
            edges, eligible, pairs = depth_edges(truth, valid, .05)
            self.assertEqual(pairs, 4)
            self.assertFalse(edges[0].any())
            self.assertTrue(edges[1, 1])
            self.assertTrue(edges[1, 2])
            self.assertFalse(eligible[0, 1])

        def test_boundary_matching_and_empty_conventions(self):
            a = np.zeros((7, 7), bool)
            b = a.copy()
            a[3, 2] = True
            b[3, 3] = True
            self.assertEqual(boundary_metrics(a, b, 1)['boundary_F1'], 1.)
            self.assertEqual(boundary_metrics(a, b, 0)['boundary_F1'], 0.)
            self.assertIsNone(boundary_metrics(a & False, b & False, 1)['boundary_F1'])
            self.assertEqual(boundary_metrics(a, b & False, 1)['boundary_F1'], 0.)

        def test_half_integer_plane_normals_face_camera(self):
            truth = np.full((5, 5), 3., np.float32)
            K = np.array([[2., 0., 2.5], [0., 2., 2.5], [0., 0., 1.]])
            normal, valid = estimate_normals(truth, np.ones((5, 5), bool), K)
            self.assertEqual(int(valid.sum()), 9)
            np.testing.assert_allclose(normal[2, 2], [0., 0., -1.], atol=1e-7)
            truth[2, 1] = np.nan
            _, valid = estimate_normals(truth, np.ones((5, 5), bool), K)
            self.assertFalse(valid[2, 2])

        def test_official_rgb_body_to_optical_decoding(self):
            # Official horizontal ground example RGB=(.5,1,.5) -> optical up.
            rgb = np.array([[[128, 255, 128], [128, 128, 0]]], np.uint8)
            normal, valid = decode_midair_normals(rgb, (1, 2))
            np.testing.assert_allclose(normal[0, 0], [0., -1., 0.], atol=.006)
            np.testing.assert_allclose(normal[0, 1], [0., 0., -1.], atol=.006)
            self.assertTrue(valid.all())
            _, invalid = decode_midair_normals(np.zeros((1, 1, 3), np.uint8), (2, 2))
            self.assertFalse(invalid.any())

        def test_normal_invalid_predictions_preserve_reference_denominator(self):
            mask = np.ones((2, 2), bool)
            predicted_valid = mask.copy()
            predicted_valid[0, 0] = False
            result = angular_metrics(np.zeros((2, 2)), mask, predicted_valid, mask)
            self.assertEqual(result['normal_support_count'], 4)
            self.assertEqual(result['invalid_predicted_normal_count'], 1)
            self.assertIsNone(result['normal_mean_deg'])

        def test_hierarchical_trajectory_macro_weighting(self):
            rows = [{'method': 'UniDepthV2', 'dataset': 'MidAir', 'site': 'sunny', 'sequence': sequence,
                     'scope': 'all', 'group': 'all', 'threshold': None, 'reference_type': 'dense',
                     'config_sha256': 'test', 'support_count': 1, 'AbsRel': value}
                    for sequence, value in [('a', 1.), ('a', 3.), ('b', 8.)]]
            sequence_rows = aggregate(rows, 'sequence')
            result = aggregate(sequence_rows, 'dataset')[0]
            self.assertEqual(result['AbsRel'], 5.)
            self.assertEqual(result['target_count'], 3)
            self.assertEqual(result['support_count'], 3)

        def test_distance_bin_endpoints_and_official_semantics(self):
            truth = np.array([[.1, 30., 60., 120., 199., 200.]])
            valid = (truth > .1) & (truth < 200.)
            masks = distance_masks(truth, valid)
            self.assertEqual([int(m.sum()) for m in masks.values()], [1, 1, 1, 1])
            semantic = semantic_masks(np.array([[2, 4, 9, 10, 0, 7, 255]], np.uint8))
            self.assertEqual(int(semantic['vegetation'].sum()), 2)
            self.assertEqual(int(semantic['construction_objects'].sum()), 1)
            self.assertEqual(int(semantic['road_track'].sum()), 1)
            self.assertEqual(int(semantic['unknown_or_empty'].sum()), 3)

        def test_full_sparse_cli_outputs_and_commit_hash_failure(self):
            # Catches missing work-grid validation, lost holes, absent artifacts,
            # false normal availability, or accepting modified committed arrays.
            with tempfile.TemporaryDirectory() as temporary:
                project = Path(temporary)
                run = project / 'run'
                record = {'dataset': 'UAVScenes', 'sequence': 'AMtown01', 'site': 'AMtown',
                          'target_id': 'UAVScenes/AMtown01/frame', 'frame_key': 'frame',
                          'height': 5, 'width': 5, 'work_pixel_center_offset': .5,
                          'K': [[2., 0., 2.5], [0., 2., 2.5], [0., 0., 1.]],
                          'rgb_path': 'rgb.jpg',
                          'reference': {'format': 'uav_sparse_z_npz', 'path': 'reference.npz', 'sparse': True}}
                np.savez(project / 'reference.npz', shape=[5, 5], u=np.array([1, 2, 3]),
                         v=np.array([2, 2, 2]), z_m=np.array([2., 2., 4.], np.float32))
                cv2.imwrite(str(project / 'rgb.jpg'), np.zeros((5, 5, 3), np.uint8))
                atomic_json(project / 'experiments/configs/data_profile.json',
                            {'reference_valid_min_m': .1, 'reference_valid_max_m': 200.})
                paths = frame_paths(record)
                prediction_path = run / paths['depth']
                prediction_path.parent.mkdir(parents=True)
                prediction = np.full((5, 5), 2., np.float32)
                prediction[2, 3] = 4.
                np.save(prediction_path, prediction)
                atomic_json(run / 'meta/run.json', {'identity_sha256': 'fixture'})
                atomic_json(run / paths['frame'], {'target_id': record['target_id'], 'identity_sha256': 'fixture',
                            'reference_sha256': sha256(project / 'reference.npz'),
                            'outputs': {'depth': {'sha256': sha256(prediction_path)}}})
                (run / 'manifests').mkdir()
                (run / 'manifests/selected_targets.jsonl').write_text(json.dumps(record) + '\n', encoding='utf-8')
                atomic_json(run / 'manifests/fixed_visualizations.json', {'target_ids': [record['target_id']]})
                atomic_json(run / 'completion.json', {'status': 'complete', 'identity_sha256': 'fixture',
                            'files': {relative: sha256(run / relative) for relative in
                                      ['manifests/selected_targets.jsonl', 'meta/run.json',
                                       'manifests/fixed_visualizations.json', paths['frame'].as_posix()]}})
                report = run_evaluation(project, run, project / 'evaluation')
                self.assertEqual(report['status'], 'complete')
                self.assertEqual(report['normal_labels_available_targets'], 0)
                with (project / 'evaluation/metrics/per_frame.csv').open(newline='', encoding='utf-8') as stream:
                    rows = list(csv.DictReader(stream))
                all_row = next(r for r in rows if r['scope'] == 'all')
                self.assertEqual(all_row['support_count'], '3')
                self.assertEqual(float(all_row['AbsRel']), 0.)
                boundary_row = next(r for r in rows if r['scope'] == 'boundary' and r['threshold'] == '0.05')
                self.assertEqual(boundary_row['adjacent_pair_count'], '2')
                self.assertEqual(float(boundary_row['boundary_F1']), 1.)
                self.assertEqual(len(list((project / 'evaluation/panels').rglob('*.png'))), 1)
                self.assertEqual(len(list((project / 'evaluation/supports').rglob('*.npz'))), 1)
                prediction[2, 3] = 40.
                np.save(prediction_path, prediction)
                failed = run_evaluation(project, run, project / 'failed')
                self.assertEqual(failed['failure_count'], 1)
                self.assertEqual(failed['status'], 'incomplete')

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GeometryTests))
    return result.wasSuccessful()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('/root/AeroSTR'))
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dataset', choices=['MidAir', 'UAVScenes'], action='append')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(0 if self_test() else 1)
    if args.run_root is None or args.output is None:
        parser.error('--run-root and --output are required unless --self-test is used')
    report = run_evaluation(args.project, args.run_root, args.output, args.dataset)
    raise SystemExit(0 if report['status'] == 'complete' else 2)
