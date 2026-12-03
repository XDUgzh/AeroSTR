#!/usr/bin/env python3
"""Freeze causal geometric sources from committed target UniDepth predictions."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from run_unidepth import (
    PINNED_COMMIT, atomic_bytes, atomic_json, canonical_hash, frame_paths,
    read_jsonl, stable_file_sha256,
)


# Frozen before geometry fixtures or project baseline inference. No tuning flags.
CONFIG = {
    'version': 'aerostr-source-selection-20261110-v1',
    'max_sources': 3,
    'past_seconds': 9.0,
    'past_photos': 9,
    'grid_stride_pixels': 32,
    'pixel_center_offset': 0.5,
    'minimum_baseline_m': 0.3,
    'minimum_in_fov_coverage': 0.1,
    'parallax_saturation_deg': 10.0,
    'coverage_base_weight': 0.5,
    'coverage_parallax_weight': 0.5,
    'motion_complement_weight': 0.2,
    'parallax_complement_weight': 0.1,
    'motion_novelty': 'minimum (1-dot(direction, selected_direction))/2',
    'parallax_novelty': 'minimum min(abs(angle-selected_angle)/10deg, 1)',
    'score': 'coverage*(0.5+0.5*min(parallax/10deg,1))+0.2*motion_novelty+0.1*parallax_novelty',
    'first_selection_novelty': 0.0,
    'tie_break': ['score descending', 'coverage descending', 'parallax descending',
                  'baseline descending', 'source_id ascending'],
    'coverage_semantics': 'fraction of finite-positive sampled target prediction points inside source FOV, not visibility',
    'depth_support': 'finite positive predicted z only, no GT depth limits',
}


def camera(record):
    intrinsics = np.asarray(record['K'], dtype=np.float64)
    transform = np.asarray(record['T_wc'], dtype=np.float64)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError('invalid work-image K')
    if min(intrinsics[0, 0], intrinsics[1, 1]) <= 0 or not np.allclose(intrinsics[2], [0, 0, 1]):
        raise ValueError('invalid focal length or homogeneous K row')
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('invalid T_wc')
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
        raise ValueError('T_wc must contain a proper rigid camera rotation')
    if min(record['width'], record['height']) <= 0 or record.get('work_pixel_center_offset', 0.5) != 0.5:
        raise ValueError('invalid work-image dimensions or pixel-centre convention')
    return intrinsics, transform


def chronological_reason(target, source):
    if (source['dataset'], source['sequence']) != (target['dataset'], target['sequence']):
        return 'different_dataset_or_sequence'
    order_delta = target['order'] - source['order']
    if order_delta <= 0:
        return 'not_strictly_earlier'
    if target['dataset'] == 'UseGeo':
        return None if order_delta <= CONFIG['past_photos'] else 'outside_past_photo_window'
    target_time, source_time = target['timestamp_s'], source['timestamp_s']
    if target_time is None or source_time is None:
        return 'missing_timestamp'
    delta = float(target_time) - float(source_time)
    if not np.isfinite(delta) or delta <= 0:
        return 'not_strictly_earlier_timestamp'
    return None if delta <= CONFIG['past_seconds'] else 'outside_past_time_window'


def target_points(record, depth):
    intrinsics, transform = camera(record)
    stride = CONFIG['grid_stride_pixels']
    rows, columns = np.meshgrid(np.arange(0, record['height'], stride),
                               np.arange(0, record['width'], stride), indexing='ij')
    values = np.asarray(depth[rows, columns], dtype=np.float64).ravel()
    pixels = np.stack((columns.ravel() + 0.5, rows.ravel() + 0.5, np.ones(values.size)))
    valid = np.isfinite(values) & (values > 0)
    rays = np.linalg.solve(intrinsics, pixels[:, valid]).T
    points = rays * (values[valid] / rays[:, 2])[:, None]
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('no finite positive regular-grid target prediction support')
    return points, transform, values.size


def geometry_features(target, source, points, target_transform):
    intrinsics, source_transform = camera(source)
    relative = np.linalg.inv(source_transform) @ target_transform
    source_points = points @ relative[:3, :3].T + relative[:3, 3]
    homogeneous = source_points @ intrinsics.T
    positive = source_points[:, 2] > 0
    projected = np.full((len(points), 2), np.nan)
    np.divide(homogeneous[:, :2], homogeneous[:, 2, None],
              out=projected, where=positive[:, None])
    inside = (positive & np.isfinite(projected).all(axis=1)
              & (projected[:, 0] >= 0) & (projected[:, 0] < source['width'])
              & (projected[:, 1] >= 0) & (projected[:, 1] < source['height']))
    displacement = source_transform[:3, 3] - target_transform[:3, 3]
    baseline = float(np.linalg.norm(displacement))
    direction = displacement / baseline if baseline > 0 else np.zeros(3)
    angle = 0.0
    if inside.any():
        source_centre_target = target_transform[:3, :3].T @ displacement
        target_rays = points[inside]
        source_rays = target_rays - source_centre_target
        cosine = np.sum(target_rays * source_rays, axis=1)
        cosine /= np.linalg.norm(target_rays, axis=1) * np.linalg.norm(source_rays, axis=1)
        angle = float(np.median(np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))))
    coverage = float(inside.mean())
    base_score = coverage * (CONFIG['coverage_base_weight'] + CONFIG['coverage_parallax_weight']
                            * min(angle / CONFIG['parallax_saturation_deg'], 1.0))
    reasons = []
    if baseline < CONFIG['minimum_baseline_m']:
        reasons.append('baseline_below_minimum')
    if coverage < CONFIG['minimum_in_fov_coverage']:
        reasons.append('in_fov_coverage_below_minimum')
    return {
        'source_id': source['target_id'],
        'source_order': source['order'],
        'source_dt_s': None if target['timestamp_s'] is None else source['timestamp_s'] - target['timestamp_s'],
        'baseline_m': baseline,
        'in_fov_geometric_coverage': coverage,
        'median_ray_parallax_deg': angle,
        'sample_count': len(points),
        'in_fov_sample_count': int(inside.sum()),
        'motion_direction_world': direction.tolist(),
        'T_src_target': relative.tolist(),
        'base_score': float(base_score),
        'eligible': not reasons,
        'reasons': reasons,
        'selected_rank': None,
    }


def rank_candidates(target, candidate_ids, frames, points, transform):
    ranking = []
    for source_id in candidate_ids:
        source = frames.get(source_id)
        reason = 'unknown_candidate_id' if source is None else chronological_reason(target, source)
        if reason:
            ranking.append({'source_id': source_id, 'eligible': False, 'reasons': [reason], 'selected_rank': None})
            continue
        try:
            ranking.append(geometry_features(target, source, points, transform))
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
            ranking.append({'source_id': source_id, 'eligible': False,
                            'reasons': ['invalid_camera_geometry'], 'error': str(error), 'selected_rank': None})
    selected, trace = [], []
    remaining = [item for item in ranking if item['eligible']]
    for round_number in range(1, CONFIG['max_sources'] + 1):
        if not remaining:
            break
        scores = []
        for item in remaining:
            motion_novelty, parallax_novelty = 0.0, 0.0
            if selected:
                direction = np.asarray(item['motion_direction_world'])
                motion_novelty = min(float((1 - np.clip(direction @ np.asarray(old['motion_direction_world']), -1, 1)) / 2)
                                     for old in selected)
                parallax_novelty = min(min(abs(item['median_ray_parallax_deg'] - old['median_ray_parallax_deg'])
                                           / CONFIG['parallax_saturation_deg'], 1.0) for old in selected)
            score = (item['base_score'] + CONFIG['motion_complement_weight'] * motion_novelty
                     + CONFIG['parallax_complement_weight'] * parallax_novelty)
            scores.append({'source_id': item['source_id'], 'score': float(score),
                           'motion_novelty': motion_novelty, 'parallax_novelty': parallax_novelty})
        score_by_id = {item['source_id']: item for item in scores}
        remaining.sort(key=lambda item: (-score_by_id[item['source_id']]['score'],
                                        -item['in_fov_geometric_coverage'], -item['median_ray_parallax_deg'],
                                        -item['baseline_m'], item['source_id']))
        chosen = remaining.pop(0)
        chosen['selected_rank'] = round_number
        chosen['selection_score'] = score_by_id[chosen['source_id']]['score']
        chosen['reasons'] = ['selected_by_frozen_greedy_geometry']
        selected.append(chosen)
        trace.append({'round': round_number, 'selected_id': chosen['source_id'],
                      'candidate_scores': sorted(scores, key=lambda item: (-item['score'], item['source_id']))})
    for item in remaining:
        item['reasons'] = ['eligible_but_below_top_three']
    return selected, ranking, trace


def validate_run(project, run_root):
    metadata = json.loads((run_root / 'meta/run.json').read_text(encoding='utf-8'))
    identity = metadata['identity']
    identity_hash = canonical_hash(identity)
    if metadata['identity_sha256'] != identity_hash:
        raise ValueError('Baseline run identity hash does not match its metadata')
    if identity['method'] != 'UniDepthV2' or identity['backbone'] != 'vitb14':
        raise ValueError('Source selection requires the frozen UniDepthV2 vitb14 backbone')
    if identity['source']['commit'] != PINNED_COMMIT or identity['camera_mode'] != 'noK':
        raise ValueError('Formal shared source selection requires the pinned noK baseline run')
    for filename in ('config.json', 'model.safetensors'):
        value = identity['weights'][filename]
        if len(value) != 64 or any(char not in '0123456789abcdef' for char in value):
            raise ValueError('Missing checkpoint SHA256 identity')
    profile_path = project / 'experiments/configs/data_profile.json'
    if (stable_file_sha256(profile_path) != identity['data_profile_sha256']
            or json.loads(profile_path.read_text(encoding='utf-8')) != identity['data_profile']):
        raise ValueError('Current data profile differs from the baseline run')
    manifest = Path(metadata['manifest_path'])
    if not manifest.is_file():
        manifest = project / 'experiments/manifests/targets.jsonl'
    if stable_file_sha256(manifest) != identity['manifest_sha256']:
        raise ValueError('Current baseline input manifest differs from the run identity')
    records = []
    for record in read_jsonl(manifest):
        if identity['dataset_filter'] and record['dataset'] not in identity['dataset_filter']:
            continue
        if identity['sequence_filter'] and record['sequence'] not in identity['sequence_filter']:
            continue
        records.append(record)
        if identity['limit'] and len(records) >= identity['limit']:
            break
    if canonical_hash(records) != identity['selected_records_sha256']:
        raise ValueError('Baseline selected-record identity differs from current records')
    return identity_hash, {record['target_id']: record for record in records}


def committed_prediction(run_root, record, identity_hash):
    paths = frame_paths(record)
    marker_path = run_root / paths['frame']
    if not marker_path.is_file():
        return None, 'missing', 'frame_commit_marker_missing'
    try:
        marker = json.loads(marker_path.read_text(encoding='utf-8'))
        if marker['identity_sha256'] != identity_hash or marker['target_id'] != record['target_id']:
            raise ValueError('frame identity mismatch')
        if marker['status'] not in ('ok', 'no_reference') or marker.get('fallback', False):
            raise ValueError(f"baseline status {marker['status']}: {marker.get('error', '')}")
        payload_hash = marker.pop('payload_sha256')
        if canonical_hash(marker) != payload_hash:
            raise ValueError('frame payload checksum mismatch')
        info = marker['outputs']['depth']
        if info['path'] != paths['depth'].as_posix():
            raise ValueError('depth output path mismatch')
        path = run_root / paths['depth']
        if stable_file_sha256(path) != info['sha256']:
            raise ValueError('depth output checksum mismatch')
        depth = np.load(path, mmap_mode='r', allow_pickle=False)
        if depth.shape != (record['height'], record['width']) or depth.dtype != np.float32:
            raise ValueError('depth output shape or dtype mismatch')
        if not np.isfinite(depth).all() or (depth <= 0).any():
            raise ValueError('committed successful prediction contains invalid depth')
        return depth, 'ok', None
    except (OSError, ValueError, KeyError, TypeError, EOFError) as error:
        return None, 'failed', str(error)


def select(project, run_root, dataset, output=None):
    project, run_root = Path(project), Path(run_root)
    output = Path(output) if output is not None else project / 'experiments/manifests'
    output.mkdir(parents=True, exist_ok=True)
    identity_hash, baseline_records = validate_run(project, run_root)
    manifest_directory = project / 'experiments/manifests'
    frames_path = manifest_directory / 'frames.jsonl'
    candidates_path = manifest_directory / 'source_candidates.jsonl'
    frames_hash = stable_file_sha256(frames_path)
    candidates_hash = stable_file_sha256(candidates_path)
    frames = {}
    for record in read_jsonl(frames_path):
        if record['dataset'] != dataset:
            continue
        if record['target_id'] in frames:
            raise ValueError('Duplicate frame ID in full frame manifest')
        frames[record['target_id']] = record
    for target_id, record in baseline_records.items():
        if record['dataset'] == dataset and canonical_hash(frames.get(target_id)) != canonical_hash(record):
            raise ValueError(f'Current frame metadata differs from baseline input for {target_id}')
    config_hash = canonical_hash(CONFIG)
    formal_path = output / f'formal_sources_{dataset}.jsonl'
    temporary = formal_path.with_name(formal_path.name + '.tmp')
    needed_path = output / f'source_predictions_needed_{dataset}.jsonl'
    summary_path = output / f'source_selection_{dataset}.json'
    missing, failed, needed, selected_ids, successful = [], [], set(), set(), set()
    seen, targets, empty_count = set(), 0, 0
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        for window in read_jsonl(candidates_path):
            if window['dataset'] != dataset:
                continue
            target_id = window['target_id']
            if target_id in seen or target_id not in frames:
                raise ValueError(f'Duplicate or unknown candidate target {target_id}')
            seen.add(target_id)
            targets += 1
            target = frames[target_id]
            if target['sequence'] != window['sequence']:
                raise ValueError(f'Candidate target sequence mismatch for {target_id}')
            units = 'previous_photographs' if dataset == 'UseGeo' else 'seconds'
            if window.get('window_size') != 9 or window.get('window_units') != units or window.get('strictly_past') is not True:
                raise ValueError(f'Candidate window differs from the frozen causal protocol for {target_id}')
            candidate_ids = window['candidate_ids']
            if not isinstance(candidate_ids, list) or len(set(candidate_ids)) != len(candidate_ids):
                raise ValueError(f'Duplicate or invalid candidate ID list for {target_id}')
            result = {
                'target_id': target_id, 'dataset': dataset, 'sequence': target['sequence'],
                'selection_stage': 'formal_frozen_after_UniDepthV2',
                'config_sha256': config_hash, 'run_identity_sha256': identity_hash,
                'candidate_window': {key: value for key, value in window.items() if key != 'candidate_ids'},
                'source_ids': [], 'source_count': 0, 'ranking': [], 'greedy_trace': [],
                'source_order': [], 'source_dt_s': [], 'source_baseline_m': [],
            }
            if target_id not in baseline_records:
                depth, state, reason = None, 'missing', 'target_not_selected_in_baseline_run'
            else:
                depth, state, reason = committed_prediction(run_root, target, identity_hash)
            if state == 'ok':
                successful.add(target_id)
                try:
                    points, transform, grid_count = target_points(target, depth)
                    chosen, ranking, trace = rank_candidates(target, candidate_ids, frames, points, transform)
                    result.update(source_ids=[item['source_id'] for item in chosen], source_count=len(chosen),
                                  source_order=[item['source_order'] for item in chosen],
                                  source_dt_s=[item['source_dt_s'] for item in chosen],
                                  source_baseline_m=[item['baseline_m'] for item in chosen],
                                  ranking=ranking, greedy_trace=trace, sample_count=len(points), grid_count=grid_count)
                    selected_ids.update(result['source_ids'])
                except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
                    state, reason = 'failed', f'target_geometry_error: {error}'
            result['status'] = 'selected' if state == 'ok' else f'baseline_{state}'
            result['formal_ready'] = state == 'ok'
            result['baseline_error'] = reason
            if state != 'ok':
                result['ranking'] = [{'source_id': source_id, 'eligible': False,
                                      'reasons': ['target_baseline_unavailable'], 'selected_rank': None}
                                     for source_id in candidate_ids]
                (missing if state == 'missing' else failed).append({'target_id': target_id, 'reason': reason})
            empty_count += not result['source_ids']
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
            del depth
        stream.flush()
        os.fsync(stream.fileno())
    if not targets:
        raise ValueError(f'No candidate windows found for {dataset}')
    declared_targets = {row['target_id'] for row in frames.values() if row.get('is_target')}
    if declared_targets and seen != declared_targets:
        raise ValueError('Candidate windows do not cover exactly the declared formal targets')
    if stable_file_sha256(frames_path) != frames_hash or stable_file_sha256(candidates_path) != candidates_hash:
        raise ValueError('Input frame/candidate manifests changed during source selection')
    for source_id in sorted(selected_ids - successful):
        source = frames[source_id]
        if source_id in baseline_records:
            depth, state, _ = committed_prediction(run_root, source, identity_hash)
            del depth
        else:
            state = 'missing'
        if state != 'ok':
            needed.add(source_id)
    ordered_needed = sorted((frames[source_id] for source_id in needed),
                            key=lambda row: (row['sequence'], row['order'], row['target_id']))
    atomic_bytes(needed_path, b''.join((json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode()
                                     for row in ordered_needed))
    os.replace(temporary, formal_path)
    cache_manifest = run_root / 'manifests/backbone_cache.jsonl'
    summary = {
        'status': 'incomplete' if missing or failed else 'complete',
        'dataset': dataset, 'target_count': targets, 'empty_source_targets': empty_count,
        'selected_unique_sources': len(selected_ids), 'source_predictions_needed': len(needed),
        'missing_baseline_targets': missing, 'failed_baseline_targets': failed,
        'config': CONFIG, 'config_sha256': config_hash, 'run_identity_sha256': identity_hash,
        'selector_sha256': stable_file_sha256(Path(__file__)),
        'frames_manifest_sha256': frames_hash,
        'candidates_manifest_sha256': candidates_hash,
        'run_root': str(run_root), 'backbone_cache_manifest': str(cache_manifest) if cache_manifest.is_file() else None,
        'formal_sources': str(formal_path), 'needed_predictions': str(needed_path),
        'formal_sources_sha256': stable_file_sha256(formal_path),
        'needed_predictions_sha256': stable_file_sha256(needed_path),
        'coverage_semantics': CONFIG['coverage_semantics'],
        'read_policy': 'camera/frame metadata and committed model outputs only, no RGB pixels or GT arrays',
    }
    atomic_json(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(os.environ.get('AEROSTR_ROOT', '/root/AeroSTR')))
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--dataset', choices=['UAVScenes', 'UseGeo', 'MidAir', 'TartanAir'], required=True)
    parser.add_argument('--output', type=Path, help='Output directory, default project/experiments/manifests')
    args = parser.parse_args()
    summary = select(args.project, args.run_root, args.dataset, args.output)
    print(json.dumps({key: summary[key] for key in ('status', 'dataset', 'target_count',
                                                 'selected_unique_sources', 'source_predictions_needed',
                                                 'formal_sources', 'config_sha256')}, indent=2))
    return 0 if summary['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
