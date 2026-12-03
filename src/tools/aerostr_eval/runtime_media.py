"""Frozen-input UniDepthV2 runtime measurements and reproducible preview media."""

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aerostr_data.common import resolve_path
from aerostr_data.dataset import load_reference, load_rgb
from run_unidepth import (RunLock, atomic_bytes, atomic_json, atomic_npy, canonical_hash,
                          checkpoint_metadata, component, file_signature, frame_paths,
                          hardware, load_model, preprocess_metadata, read_jsonl,
                          source_metadata, stable_file_sha256, synchronize)
from select_sources import committed_prediction, validate_run


CONFIG = {
    'version': 'aerostr-runtime-media-20261110-v1',
    'protocol': '2026-11-09.1',
    'method': 'UniDepthV2', 'camera_mode': 'noK', 'batch_size': 1,
    'warmup_iterations': 20, 'benchmark_samples': 30,
    'sample_rule': 'lexicographically first sequence, first targets in chronological order',
    'benchmark_dataset': 'UAVScenes',
    'clip_frames': 30, 'clip_fps': 10., 'clip_codec': 'mp4v',
    'clip_tile_wh': [640, 640],
    'display_depth_max_m': 100., 'display_absolute_error_max_m': 20.,
    'display_relative_error_max': 1., 'colormap': 'OpenCV TURBO',
    'reference_valid_z_m': [0.1, 200.], 'reference_limits_exclusive': True,
    'render_policy': 'full frame, aspect-preserving letterbox, no cropping',
    'unsupported_reference_color_rgb': [0, 0, 0],
    'invalid_prediction_color_rgb': [255, 0, 255],
    'playback': 'fixed 10fps target-order preview, original timestamps retained separately',
    'runtime_precision': 'official UniDepth CUDA FP16 autocast through model.infer',
    'runtime_infer_scope': 'official infer including its transfer, normalization, resize and restoration',
    'runtime_save_scope': 'float32 depth/confidence/intrinsics NPY serialization, fsync and SHA256 into temporary files',
    'steady_state_scope': 'single-frame target inference after 20 warmups, source inference/matching/geometry not used by this model',
    'cold_start_scope': 'torch import + CUDA initialization + model load + first end-to-end target, input/model identity hashing separate',
}


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()})
    atomic_bytes(path, stream.getvalue().encode('utf-8'))


def save_png(path, rgb):
    stream = io.BytesIO()
    Image.fromarray(np.asarray(rgb, np.uint8)).save(stream, format='PNG')
    atomic_bytes(path, stream.getvalue())


def select_clip_records(records, limit=30):
    selected = []
    for dataset in sorted({row['dataset'] for row in records}):
        dataset_records = [row for row in records if row['dataset'] == dataset]
        sequence = min(row['sequence'] for row in dataset_records)
        ordered = sorted((row for row in dataset_records if row['sequence'] == sequence),
                         key=lambda row: (row['order'], row['target_id']))
        selected.extend(ordered[:limit])
    return selected


def scalar_image(values, maximum, support, invalid_prediction=None):
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError('Display range maximum must be finite and positive')
    values = np.asarray(values)
    normalized = np.clip(np.nan_to_num(values / maximum, nan=0., posinf=1., neginf=0.), 0., 1.)
    bgr = cv2.applyColorMap(np.uint8(normalized * 255), cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~np.asarray(support, bool)] = CONFIG['unsupported_reference_color_rgb']
    if invalid_prediction is not None:
        rgb[np.asarray(invalid_prediction, bool)] = CONFIG['invalid_prediction_color_rgb']
    return rgb


def reference_support(depth, valid):
    return np.asarray(valid, bool) & np.isfinite(depth) & (depth > .1) & (depth < 200.)


def rendered_channels(rgb, truth, valid, prediction):
    valid = reference_support(truth, valid)
    pred_valid = np.isfinite(prediction) & (prediction > 0)
    error_support = valid & pred_valid
    absolute = np.zeros_like(truth, dtype=np.float64)
    relative = np.zeros_like(truth, dtype=np.float64)
    np.subtract(prediction, truth, out=absolute, where=error_support)
    np.abs(absolute, out=absolute)
    np.divide(absolute, truth, out=relative, where=error_support)
    bad = valid & ~pred_valid
    return {
        'rgb': np.asarray(rgb, np.uint8),
        'reference': scalar_image(truth, CONFIG['display_depth_max_m'], valid),
        'prediction': scalar_image(prediction, CONFIG['display_depth_max_m'], pred_valid, ~pred_valid),
        'absolute_error': scalar_image(absolute, CONFIG['display_absolute_error_max_m'], error_support, bad),
        'relative_error': scalar_image(relative, CONFIG['display_relative_error_max'], error_support, bad),
    }


def add_legend(image, title, maximum=None, units=''):
    height, width = image.shape[:2]
    canvas = Image.new('RGB', (width, height + 76), (255, 255, 255))
    canvas.paste(Image.fromarray(image), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, height + 4), title, fill='black')
    if maximum is not None:
        left, right = 8, max(9, width - 8)
        bar = scalar_image(np.linspace(0, maximum, right - left, dtype=np.float32)[None], maximum,
                           np.ones((1, right - left), bool))
        canvas.paste(Image.fromarray(np.repeat(bar, 12, axis=0)), (left, height + 22))
        draw.text((left, height + 37), '0 ' + units, fill='black')
        label = f'{maximum:g} {units}'
        draw.text((max(left, right - int(draw.textlength(label))), height + 37), label, fill='black')
    draw.text((8, height + 57), 'Black reference holes | Magenta invalid prediction', fill='black')
    return np.asarray(canvas)


def letterbox(image, tile_wh):
    width, height = map(int, tile_wh)
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = min(width, max(1, round(source_width * scale)))
    resized_height = min(height, max(1, round(source_height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    left, top = (width - resized_width) // 2, (height - resized_height) // 2
    canvas = np.full((height, width, 3), 32, np.uint8)
    canvas[top:top + resized_height, left:left + resized_width] = resized
    mapping = {'source_crop_xywh': [0, 0, source_width, source_height],
               'display_scale_xy': [resized_width / source_width, resized_height / source_height],
               'display_padding_ltrb': [left, top, width - resized_width - left, height - resized_height - top]}
    return canvas, mapping


def video_frame(rgb, prediction_rgb, record):
    first, mapping = letterbox(rgb, CONFIG['clip_tile_wh'])
    second, _ = letterbox(prediction_rgb, CONFIG['clip_tile_wh'])
    tile_width, tile_height = CONFIG['clip_tile_wh']
    canvas = Image.new('RGB', (2 * tile_width, tile_height + 84), 'white')
    canvas.paste(Image.fromarray(first), (0, 32))
    canvas.paste(Image.fromarray(second), (tile_width, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), 'RGB | ' + record['target_id'], fill='black')
    draw.text((tile_width + 8, 8), 'UniDepthV2 noK | optical z (m)', fill='black')
    maximum = CONFIG['display_depth_max_m']
    bar_width = tile_width - 32
    bar = scalar_image(np.linspace(0, maximum, bar_width, dtype=np.float32)[None], maximum,
                       np.ones((1, bar_width), bool))
    canvas.paste(Image.fromarray(np.repeat(bar, 12, axis=0)), (tile_width + 16, tile_height + 38))
    draw.text((tile_width + 16, tile_height + 54), '0 m', fill='black')
    draw.text((2 * tile_width - 70, tile_height + 54), f'{maximum:g} m', fill='black')
    draw.text((8, tile_height + 45), f"timestamp_s={record.get('timestamp_s')} | playback 10 fps", fill='black')
    return np.asarray(canvas), mapping


def collect_runs(project, run_roots):
    records, bindings, runs = {}, {}, {}
    for value in run_roots:
        root = Path(value).resolve()
        if root in runs:
            continue
        identity_hash, selected = validate_run(project, root)
        metadata_path = root / 'meta/run.json'
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        runs[root] = {'identity_sha256': identity_hash, 'metadata': metadata,
                      'metadata_sha256': stable_file_sha256(metadata_path)}
        for key, record in selected.items():
            if key in records:
                raise ValueError(f'Overlapping target runs for {key}')
            records[key] = record
            bindings[key] = root
    if not records:
        raise ValueError('At least one committed noK target run is required')
    return records, bindings, runs


def frozen_frame(project, record, root, run):
    paths = frame_paths(record)
    marker_path = root / paths['frame']
    marker = json.loads(marker_path.read_text(encoding='utf-8'))
    payload = dict(marker)
    payload_hash = payload.pop('payload_sha256')
    if canonical_hash(payload) != payload_hash or marker['identity_sha256'] != run['identity_sha256']:
        raise ValueError(f"Invalid committed frame for {record['target_id']}")
    if marker['target_id'] != record['target_id'] or marker['status'] not in {'ok', 'no_reference'} or marker.get('fallback', False):
        raise ValueError('Media/runtime needs successful independent single-frame outputs')
    if marker['outputs']['depth']['path'] != paths['depth'].as_posix():
        raise ValueError('Committed depth path differs from frame identity')
    inputs = {}
    for label, path in [('rgb', resolve_path(project, record['rgb_path'])),
                        ('reference', resolve_path(project, record['reference']['path'])),
                        ('depth', root / paths['depth'])]:
        digest = stable_file_sha256(path)
        expected = marker['outputs']['depth']['sha256'] if label == 'depth' else marker.get(label + '_sha256')
        if expected != digest:
            raise ValueError(f"Committed {label} input changed for {record['target_id']}")
        inputs[label + '_path'] = str(path.resolve())
        inputs[label + '_sha256'] = digest
    return {'target_id': record['target_id'], 'dataset': record['dataset'], 'sequence': record['sequence'],
            'order': record['order'], 'timestamp_s': record.get('timestamp_s'),
            'work_hw': [record['height'], record['width']],
            'frame_metadata_sha256': canonical_hash(record), 'run_root': str(root),
            'run_identity_sha256': run['identity_sha256'],
            'frame_commit_sha256': stable_file_sha256(marker_path), **inputs}


def freeze_inputs(project, output, records, bindings, runs, task):
    clip_records, preview_ids = [], []
    if task == 'media':
        clip_records = select_clip_records(list(records.values()), CONFIG['clip_frames'])
        for run in runs.values():
            ids = run['metadata']['identity'].get('panel_target_ids', [])
            preview_ids.extend(key for key in ids if key in records)
        if not preview_ids:
            seen = set()
            for record in clip_records:
                if record['dataset'] not in seen:
                    seen.add(record['dataset'])
                    preview_ids.append(record['target_id'])
        ids = sorted({row['target_id'] for row in clip_records} | set(preview_ids))
    else:
        candidates = [record for record in records.values() if record['dataset'] == CONFIG['benchmark_dataset']]
        if not candidates:
            raise ValueError('The E16 benchmark requires a UAVScenes noK target run')
        clip_records = select_clip_records(candidates, CONFIG['benchmark_samples'])
        ids = [row['target_id'] for row in clip_records]
        shapes = {(records[key]['height'], records[key]['width']) for key in ids}
        if len(shapes) != 1:
            raise ValueError('The fixed benchmark sequence must have one input resolution')
    descriptors = [frozen_frame(project, records[key], bindings[key], runs[bindings[key]]) for key in ids]
    payload = {'task': task, 'config': CONFIG, 'frames': descriptors,
               'ordered_clip_or_benchmark_ids': [row['target_id'] for row in clip_records],
               'preview_target_ids': sorted(set(preview_ids)),
               'run_identities': {str(root): value['identity_sha256'] for root, value in runs.items()}}
    identity_hash = canonical_hash(payload)
    path = Path(output) / task / 'fixed_inputs.json'
    frozen = {'identity_sha256': identity_hash, **payload}
    if path.is_file():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous != frozen:
            raise ValueError(f'Fixed {task} inputs differ, choose a separate output directory')
    else:
        atomic_json(path, frozen)
    return frozen


def verify_inputs(frozen, runs):
    for row in frozen['frames']:
        for label in ['rgb', 'reference', 'depth']:
            if stable_file_sha256(row[label + '_path']) != row[label + '_sha256']:
                raise RuntimeError(f"Frozen {label} changed for {row['target_id']}")
    for root, run in runs.items():
        if stable_file_sha256(root / 'meta/run.json') != run['metadata_sha256']:
            raise RuntimeError(f'Run identity changed at {root}')


def verify_video(path, expected_frames, expected_wh):
    capture = cv2.VideoCapture(str(path))
    count = 0
    try:
        if not capture.isOpened():
            raise RuntimeError(f'Cannot reopen encoded video {path}')
        while True:
            success, frame = capture.read()
            if not success:
                break
            if (frame.shape[1], frame.shape[0]) != tuple(expected_wh):
                raise RuntimeError('Encoded video dimensions differ from frozen configuration')
            count += 1
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if count != expected_frames or not np.isclose(fps, CONFIG['clip_fps'], atol=.01):
        raise RuntimeError('Encoded video frame count or frame rate differs from frozen inputs')
    return {'decoded_frames': count, 'decoded_fps': fps, 'width_height': list(expected_wh)}


def create_media(project, output, records, bindings, runs):
    frozen = freeze_inputs(project, output, records, bindings, runs, 'media')
    base = Path(output) / 'media'
    atomic_json(base / 'summary.json', {'status': 'running', 'identity_sha256': frozen['identity_sha256']})
    preview_ids = set(frozen['preview_target_ids'])
    previews, clips, rendered_previews = [], [], set()

    def decode(key):
        record = records[key]
        rgb = load_rgb(project, record)
        truth, valid = load_reference(project, record)
        valid = reference_support(truth, valid)
        root = bindings[key]
        prediction, state, error = committed_prediction(root, record, runs[root]['identity_sha256'])
        if state != 'ok':
            raise RuntimeError(f'Prediction unavailable for fixed media frame {key}. {error}')
        return record, rgb, truth, valid, prediction

    def preview(record, rgb, truth, valid, prediction):
        channels = rendered_channels(rgb, truth, valid, prediction)
        titles = {'reference': ('Reference optical z', CONFIG['display_depth_max_m'], 'm'),
                  'prediction': ('UniDepthV2 noK optical z', CONFIG['display_depth_max_m'], 'm'),
                  'absolute_error': ('Absolute depth error', CONFIG['display_absolute_error_max_m'], 'm'),
                  'relative_error': ('Absolute relative depth error', CONFIG['display_relative_error_max'], '')}
        stem = frame_paths(record)['depth'].relative_to('predictions/depth_z').with_suffix('')
        paths = {}
        for name, image in channels.items():
            if name in titles:
                title, maximum, units = titles[name]
                image = add_legend(image, title, maximum, units)
            path = base / 'previews' / stem.parent / f'{stem.name}_{name}.png'
            save_png(path, image)
            paths[name] = {'path': path.relative_to(output).as_posix(), 'sha256': stable_file_sha256(path)}
        previews.append({'target_id': record['target_id'], 'timestamp_s': record.get('timestamp_s'),
                         'source_crop_xywh': [0, 0, record['width'], record['height']],
                         'reference_valid_pixels': int(valid.sum()), 'paths': paths})
        rendered_previews.add(record['target_id'])

    grouped = {}
    for key in frozen['ordered_clip_or_benchmark_ids']:
        grouped.setdefault(records[key]['dataset'], []).append(key)
    for dataset, keys in grouped.items():
        destination = base / 'clips' / f'{component(dataset)}_rgb_depth.mp4'
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.stem + '.tmp.mp4')
        width, height = CONFIG['clip_tile_wh']
        encoded_wh = (2 * width, height + 84)
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*CONFIG['clip_codec']),
                                 CONFIG['clip_fps'], encoded_wh)
        frame_rows = []
        try:
            if not writer.isOpened():
                raise RuntimeError('OpenCV MP4 encoder could not open the fixed video output')
            for frame_index, key in enumerate(keys):
                record, rgb, truth, valid, prediction = decode(key)
                colored = scalar_image(prediction, CONFIG['display_depth_max_m'],
                                       np.isfinite(prediction) & (prediction > 0))
                canvas, mapping = video_frame(rgb, colored, record)
                writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
                frame_rows.append({'frame_index': frame_index, 'target_id': key, 'sequence': record['sequence'],
                                   'timestamp_s': record.get('timestamp_s'),
                                   'playback_timestamp_s': frame_index / CONFIG['clip_fps'], **mapping})
                if key in preview_ids:
                    preview(record, rgb, truth, valid, prediction)
        finally:
            writer.release()
        verification = verify_video(temporary, len(keys), encoded_wh)
        os.replace(temporary, destination)
        write_csv(destination.with_suffix('.frames.csv'), frame_rows)
        clip = {'dataset': dataset, 'path': destination.relative_to(output).as_posix(),
                'sha256': stable_file_sha256(destination), 'frame_count': len(keys),
                'fps': CONFIG['clip_fps'], 'codec': CONFIG['clip_codec'],
                'prediction_depth_range_m': [0., CONFIG['display_depth_max_m']],
                'sequence': records[keys[0]]['sequence'], 'target_ids': keys, 'verification': verification}
        atomic_json(destination.with_suffix('.json'), clip)
        clips.append(clip)
        print(json.dumps({'stage': 'media_clip', 'dataset': dataset, 'frames': len(keys)}), flush=True)
    for key in sorted(preview_ids - rendered_previews):
        preview(*decode(key))
    verify_inputs(frozen, runs)
    summary = {'status': 'complete', 'identity_sha256': frozen['identity_sha256'],
               'config': CONFIG, 'clips': clips, 'previews': previews,
               'preview_count': len(previews), 'evaluator_sha256': stable_file_sha256(Path(__file__))}
    atomic_json(base / 'summary.json', summary)
    return summary


def latency_summary(rows):
    successful = [row for row in rows if row['status'] == 'ok']
    summary = {'attempted_samples': len(rows), 'successful_samples': len(successful),
               'failed_samples': len(rows) - len(successful),
               'failure_rate': (len(rows) - len(successful)) / len(rows) if rows else None}
    for column in ['rgb_read_preprocess_s', 'inference_s', 'copy_validate_s', 'save_hash_s',
                   'total_s', 'validated_cache_read_s']:
        values = [row[column] * 1000 for row in successful if row.get(column) is not None]
        summary[column + '_median_ms'] = float(np.median(values)) if values else None
        summary[column + '_p95_ms'] = float(np.percentile(values, 95)) if values else None
    summary['median_latency_ms'] = summary['total_s_median_ms']
    summary['p95_latency_ms'] = summary['total_s_p95_ms']
    summary['steady_state_ms'] = summary['total_s_median_ms']
    for field in ['peak_allocated_bytes', 'peak_reserved_bytes']:
        values = [row[field] for row in successful]
        summary[field] = max(values) if values else None
        summary[field.replace('_bytes', '_MiB')] = max(values) / 2**20 if values else None
    return summary


def prepare_tensor(project, record, torch):
    path = resolve_path(project, record['rgb_path'])
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
    if rgb.shape != (record['height'], record['width'], 3):
        raise ValueError('Benchmark RGB dimensions differ from the frozen work grid')
    return torch.from_numpy(np.array(rgb.transpose(2, 0, 1), copy=True))


def timed_inference(model, tensor, torch):
    synchronize('cuda')
    started = time.perf_counter()
    with torch.inference_mode():
        result = model.infer(tensor)
    synchronize('cuda')
    return result, time.perf_counter() - started


def benchmark_frame(project, record, model, torch, probe_directory):
    synchronize('cuda')
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    tensor = prepare_tensor(project, record, torch)
    preprocess_s = time.perf_counter() - started
    result, inference_s = timed_inference(model, tensor, torch)
    copied = time.perf_counter()
    arrays = {'depth': result['depth'][0, 0].detach().float().cpu().numpy(),
              'confidence': result['confidence'][0, 0].detach().float().cpu().numpy(),
              'intrinsics': result['intrinsics'][0].detach().float().cpu().numpy()}
    synchronize('cuda')
    del result
    for name, array in arrays.items():
        expected = (3, 3) if name == 'intrinsics' else (record['height'], record['width'])
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f'Invalid benchmark {name} output')
        if name in {'depth', 'confidence'} and (array <= 0).any():
            raise ValueError(f'Nonpositive benchmark {name} output')
    if min(arrays['intrinsics'][0, 0], arrays['intrinsics'][1, 1]) <= 0:
        raise ValueError('Invalid benchmark predicted focal length')
    copy_s = time.perf_counter() - copied
    saving = time.perf_counter()
    probe_paths, probe_bytes = [], 0
    for name, array in arrays.items():
        path = Path(probe_directory) / f'{name}.npy'
        atomic_npy(path, array)
        stable_file_sha256(path)
        probe_bytes += path.stat().st_size
        probe_paths.append(path)
    save_s = time.perf_counter() - saving
    total_s = time.perf_counter() - started
    row = {'target_id': record['target_id'], 'dataset': record['dataset'],
           'sequence': record['sequence'], 'timestamp_s': record.get('timestamp_s'), 'status': 'ok',
           'height': record['height'], 'width': record['width'],
           'rgb_read_preprocess_s': preprocess_s, 'inference_s': inference_s,
           'copy_validate_s': copy_s, 'save_hash_s': save_s, 'total_s': total_s,
           'probe_output_bytes': probe_bytes,
           'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
           'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
           'source_depth_prediction_s': 0., 'matching_flow_s': 0., 'triangulation_graph_s': 0.,
           'structure_network_s': 0., 'separate_dense_decoder_s': 0.}
    cleanup_started = time.perf_counter()
    for path in probe_paths:
        path.unlink()
    row['temporary_output_cleanup_s'] = time.perf_counter() - cleanup_started
    row['preprocessing'] = preprocess_metadata(model, record)
    return row


def cache_sizes(records, bindings):
    totals = {'depth_bytes': 0, 'confidence_bytes': 0, 'intrinsics_bytes': 0,
              'unique_frames': 0, 'missing_array_files': []}
    for record in records.values():
        if record['dataset'] != CONFIG['benchmark_dataset']:
            continue
        totals['unique_frames'] += 1
        root = bindings[record['target_id']]
        for kind in ['depth', 'confidence', 'intrinsics']:
            path = root / frame_paths(record)[kind]
            if path.is_file():
                totals[kind + '_bytes'] += path.stat().st_size
            else:
                totals['missing_array_files'].append(str(path))
    totals['cache_bytes'] = totals['depth_bytes'] + totals['confidence_bytes'] + totals['intrinsics_bytes']
    totals['scope'] = 'existing UAVScenes noK target depth/confidence/predicted-intrinsics arrays, unique target once'
    return totals


def benchmark(project, output, records, bindings, runs, source=None, weights=None):
    frozen = freeze_inputs(project, output, records, bindings, runs, 'benchmark')
    base = Path(output) / 'benchmark'
    atomic_json(base / 'summary.json', {'status': 'running', 'identity_sha256': frozen['identity_sha256']})
    source = resolve_path(project, source or 'baselines/UniDepth')
    weights = resolve_path(project, weights or 'checkpoints/UniDepthV2/vitb14')
    first = records[frozen['ordered_clip_or_benchmark_ids'][0]]
    baseline = runs[bindings[first['target_id']]]['metadata']['identity']
    imported = time.perf_counter()
    import torch
    torch_import_s = time.perf_counter() - imported
    if not torch.cuda.is_available():
        raise RuntimeError('E16 requires an available CUDA GPU')
    initializing = time.perf_counter()
    torch.cuda.init()
    synchronize('cuda')
    cuda_initialization_s = time.perf_counter() - initializing
    checking = time.perf_counter()
    source_identity = source_metadata(source)
    config, weights_identity = checkpoint_metadata(weights)
    if source_identity != baseline['source'] or weights_identity != baseline['weights']:
        raise ValueError('Benchmark source/weights differ from the fixed target prediction run')
    identity_verification_s = time.perf_counter() - checking
    runtime = hardware('cuda')
    runtime.update(cpu_count=os.cpu_count(), torch_cpu_threads=torch.get_num_threads(),
                   cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                   cudnn_deterministic=bool(torch.backends.cudnn.deterministic))
    if Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text(encoding='utf-8').splitlines():
            if line.startswith('model name'):
                runtime['cpu_model'] = line.split(':', 1)[1].strip()
                break
    loading = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(config, weights, source, 'cuda', baseline.get('resolution_level'))
    gradient_enabled_after_load = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    # The official backbone eval override changes gradient flags after the loader freezes it.
    model.requires_grad_(False)
    assert not model.training and all(not parameter.requires_grad for parameter in model.parameters())
    synchronize('cuda')
    model_load_s = time.perf_counter() - loading
    model_load_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
    model_load_peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
    parameters = {'trainable_parameters': sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
                  'frozen_parameters': sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)}
    parameters['total_parameters'] = parameters['trainable_parameters'] + parameters['frozen_parameters']
    parameters['gradient_enabled_parameters_before_final_freeze'] = gradient_enabled_after_load
    parameters['optimized_parameters'] = 0
    parameters['optimizer_steps'] = 0
    identity = {'fixed_inputs_sha256': frozen['identity_sha256'], 'config': CONFIG,
                'baseline_identity_sha256': runs[bindings[first['target_id']]]['identity_sha256'],
                'source': source_identity, 'weights': weights_identity, 'hardware': runtime,
                'resolution_level': baseline.get('resolution_level'), 'parameters': parameters,
                'evaluator_sha256': stable_file_sha256(Path(__file__))}
    identity['identity_sha256'] = canonical_hash(identity)
    atomic_json(base / 'identity.json', identity)
    rows, warmups, cache_rows = [], [], []
    with tempfile.TemporaryDirectory(prefix='serialization-probe-', dir=base) as probe:
        cold_row = benchmark_frame(project, first, model, torch, probe)
        cold_start_s = torch_import_s + cuda_initialization_s + model_load_s + cold_row['total_s']
        write_csv(base / 'cold_first_target.csv', [cold_row])
        first_tensor = prepare_tensor(project, first, torch)
        for index in range(CONFIG['warmup_iterations']):
            torch.cuda.reset_peak_memory_stats()
            result, elapsed = timed_inference(model, first_tensor, torch)
            warmups.append({'iteration': index + 1, 'target_id': first['target_id'], 'inference_s': elapsed,
                            'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                            'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())})
            del result
        write_csv(base / 'warmups.csv', warmups)
        for index, key in enumerate(frozen['ordered_clip_or_benchmark_ids']):
            record = records[key]
            try:
                row = benchmark_frame(project, record, model, torch, probe)
                reading = time.perf_counter()
                root = bindings[key]
                cached, state, reason = committed_prediction(root, record, runs[root]['identity_sha256'])
                cache_read_s = time.perf_counter() - reading
                cache_rows.append({'target_id': key, 'sequence': record['sequence'], 'status': state,
                                   'cache_hit': state == 'ok', 'validated_cache_read_s': cache_read_s,
                                   'depth_bytes': int(cached.nbytes) if cached is not None else 0, 'error': reason})
                del cached
                if state != 'ok':
                    raise RuntimeError(f'Fixed committed cache read failed. {reason}')
                row['validated_cache_read_s'] = cache_read_s
            except (RuntimeError, ValueError, OSError) as error:
                row = {'target_id': key, 'dataset': record['dataset'], 'sequence': record['sequence'],
                       'status': 'failed', 'error': str(error)}
                torch.cuda.empty_cache()
            row['sample_index'] = index
            rows.append(row)
            write_csv(base / 'per_target.csv', rows)
            print(json.dumps({'stage': 'benchmark_target', 'sample': index + 1,
                              'total': len(frozen['ordered_clip_or_benchmark_ids']), 'status': row['status']}), flush=True)
    verify_inputs(frozen, runs)
    write_csv(base / 'sequence_cache_reads.csv', cache_rows)
    costs = latency_summary(rows)
    summary = {'status': 'complete' if costs['failed_samples'] == 0 else 'incomplete',
               'identity_sha256': identity['identity_sha256'], 'config': CONFIG, 'hardware': runtime,
               **costs, **parameters, 'cold_start_ms': cold_start_s * 1000.,
               'torch_import_s': torch_import_s, 'cuda_initialization_s': cuda_initialization_s,
               'model_load_s': model_load_s, 'cold_first_target_total_s': cold_row['total_s'],
               'model_load_peak_allocated_bytes': model_load_peak_allocated_bytes,
               'model_load_peak_reserved_bytes': model_load_peak_reserved_bytes,
               'source_checkpoint_identity_verification_s': identity_verification_s,
               'warmup_iterations_completed': len(warmups),
               'cache': cache_sizes(records, bindings),
               'source_frame_extra_prediction_count': 0,
               'steady_state_cache_policy': 'single-frame model has one current-RGB inference per unseen target, no history dependencies',
               'cached_read_scope': 'separate read/checksum/commit validation of already-saved target predictions',
               'measurement_scope': 'model load and first infer in a fresh benchmark invocation, process launch/OS disk-cache flush excluded'}
    atomic_json(base / 'summary.json', summary)
    return summary


def self_test():
    records = [
        {'target_id': 'D/b/1', 'dataset': 'D', 'sequence': 'b', 'order': 1},
        {'target_id': 'D/a/3', 'dataset': 'D', 'sequence': 'a', 'order': 3},
        {'target_id': 'D/a/1', 'dataset': 'D', 'sequence': 'a', 'order': 1},
        {'target_id': 'D/a/2', 'dataset': 'D', 'sequence': 'a', 'order': 2}]
    selected = select_clip_records(records, 2)
    assert [row['target_id'] for row in selected] == ['D/a/1', 'D/a/2'], 'Clip IDs must depend only on sequence and order'
    assert select_clip_records(list(reversed(records)), 2) == selected
    values = np.array([[0., 10.], [20., np.nan]], np.float32)
    mask = np.array([[False, True], [True, False]])
    image = scalar_image(values, 20., mask)
    assert np.any(image[0, 1] != 0), 'Supported scalar values must receive the frozen color map'
    assert np.all(image[0, 0] == 0) and np.all(image[1, 1] == 0)
    rgb = np.full((2, 2, 3), 128, np.uint8)
    prediction = np.array([[100., 10.], [np.nan, 2.]], np.float32)
    channels = rendered_channels(rgb, values, mask, prediction)
    assert np.all(channels['absolute_error'][0, 0] == 0), 'Reference holes must not acquire error values'
    np.testing.assert_array_equal(channels['absolute_error'][1, 0], [255, 0, 255])
    np.testing.assert_array_equal(channels['rgb'], rgb)
    boxed, mapping = letterbox(np.ones((10, 20, 3), np.uint8), [40, 40])
    assert boxed.shape == (40, 40, 3) and mapping['display_padding_ltrb'] == [0, 10, 0, 10]
    assert mapping['source_crop_xywh'] == [0, 0, 20, 10]
    stats = latency_summary([
        {'status': 'ok', 'total_s': .01, 'peak_allocated_bytes': 1024, 'peak_reserved_bytes': 2048},
        {'status': 'ok', 'total_s': .03, 'peak_allocated_bytes': 2048, 'peak_reserved_bytes': 4096},
        {'status': 'failed'}])
    assert stats['median_latency_ms'] == 20. and stats['p95_latency_ms'] == 29.
    assert np.isclose(stats['failure_rate'], 1 / 3)
    integration_self_test()
    return {'status': 'passed', 'fixtures': 12, 'gpu_used': False}


def integration_self_test():
    """Read actual sparse references/commits and encode/reopen a short MP4."""
    from run_unidepth import PINNED_COMMIT

    with tempfile.TemporaryDirectory(prefix='aerostr-runtime-media-') as temporary:
        project = Path(temporary)
        profile = {'reference_valid_min_m': .1, 'reference_valid_max_m': 200.}
        profile_path = project / 'experiments/configs/data_profile.json'
        atomic_json(profile_path, profile)
        manifest = project / 'experiments/manifests/targets.jsonl'
        fixture_records = []
        for sequence in ['a', 'b']:
            for order in range(3):
                name = f'{sequence}{order}'
                record = {'target_id': f'UAVScenes/{sequence}/{name}', 'frame_key': name,
                          'dataset': 'UAVScenes', 'sequence': sequence, 'site': 'site',
                          'width': 32, 'height': 24, 'width_native': 32, 'height_native': 24,
                          'order': order, 'timestamp_s': float(order),
                          'K': [[10., 0., .5], [0., 10., .5], [0., 0., 1.]],
                          'T_wc': np.eye(4).tolist(), 'rgb_path': f'rgb/{name}.png',
                          'reference': {'path': f'reference/{name}.npz', 'sparse': True}}
                save_png(project / record['rgb_path'], np.full((24, 32, 3), [180, 40, 20], np.uint8))
                reference_path = project / record['reference']['path']
                reference_path.parent.mkdir(parents=True, exist_ok=True)
                rows, columns = np.mgrid[:24, :32]
                np.savez(reference_path, shape=np.array([24, 32]), u=columns.ravel()[1:],
                         v=rows.ravel()[1:], z_m=np.full(767, 10., np.float32))
                fixture_records.append(record)
        atomic_bytes(manifest, b''.join((json.dumps(row) + '\n').encode() for row in fixture_records))
        identity = {'method': 'UniDepthV2', 'backbone': 'vitb14', 'camera_mode': 'noK',
                    'source': {'commit': PINNED_COMMIT}, 'weights': {'config.json': '1' * 64,
                    'model.safetensors': '2' * 64}, 'data_profile_sha256': stable_file_sha256(profile_path),
                    'data_profile': profile, 'manifest_sha256': stable_file_sha256(manifest),
                    'selected_records_sha256': canonical_hash(fixture_records),
                    'dataset_filter': ['UAVScenes'], 'sequence_filter': [], 'limit': None,
                    'panel_target_ids': ['UAVScenes/a/a0', 'UAVScenes/b/b1']}
        identity_hash = canonical_hash(identity)
        root = project / 'target_run'
        atomic_json(root / 'meta/run.json', {'identity': identity, 'identity_sha256': identity_hash,
                                            'manifest_path': str(manifest)})
        for record in fixture_records:
            paths = frame_paths(record)
            atomic_npy(root / paths['depth'], np.full((24, 32), 12., np.float32))
            atomic_npy(root / paths['confidence'], np.ones((24, 32), np.float32))
            atomic_npy(root / paths['intrinsics'], np.eye(3, dtype=np.float32))
            marker = {'identity_sha256': identity_hash, 'target_id': record['target_id'], 'status': 'ok',
                      'fallback': False, 'rgb_sha256': stable_file_sha256(project / record['rgb_path']),
                      'reference_sha256': stable_file_sha256(project / record['reference']['path']),
                      'outputs': {'depth': {'path': paths['depth'].as_posix(),
                                           'sha256': stable_file_sha256(root / paths['depth'])}}}
            marker['payload_sha256'] = canonical_hash(marker)
            atomic_json(root / paths['frame'], marker)
        records, bindings, runs = collect_runs(project, [root])
        output = project / 'evaluation'
        frozen = freeze_inputs(project, output, records, bindings, runs, 'media')
        assert frozen['ordered_clip_or_benchmark_ids'] == ['UAVScenes/a/a0', 'UAVScenes/a/a1', 'UAVScenes/a/a2']
        digest = stable_file_sha256(output / 'media/fixed_inputs.json')
        result = create_media(project, output, records, bindings, runs)
        assert result['status'] == 'complete' and result['preview_count'] == 2
        assert result['clips'][0]['verification']['decoded_frames'] == 3
        assert stable_file_sha256(output / 'media/fixed_inputs.json') == digest
        for preview in result['previews']:
            assert set(preview['paths']) == {'rgb', 'reference', 'prediction', 'absolute_error', 'relative_error'}
            assert preview['reference_valid_pixels'] == 767
            absolute_path = output / preview['paths']['absolute_error']['path']
            with Image.open(absolute_path) as image:
                np.testing.assert_array_equal(np.asarray(image)[0, 0], [0, 0, 0])
        benchmark_inputs = freeze_inputs(project, output, records, bindings, runs, 'benchmark')
        assert len(benchmark_inputs['ordered_clip_or_benchmark_ids']) == 3
        sizes = cache_sizes(records, bindings)
        assert sizes['unique_frames'] == 6 and not sizes['missing_array_files']
        assert sizes['cache_bytes'] > 0
        # Current committed input bytes are checked before any image decoding.
        with (project / fixture_records[0]['rgb_path']).open('ab') as stream:
            stream.write(b'changed')
        try:
            freeze_inputs(project, output, records, bindings, runs, 'media')
        except ValueError as error:
            assert 'Committed rgb input changed' in str(error)
        else:
            raise AssertionError('Changed RGB must invalidate the frozen plan')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--project', type=Path, default=Path(os.environ.get('AEROSTR_ROOT', '/root/AeroSTR')))
    parser.add_argument('--run-root', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--task', choices=['media', 'benchmark', 'all'], default='media')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--weights', type=Path)
    arguments = parser.parse_args(argv)
    if arguments.self_test:
        print(json.dumps(self_test()))
        return 0
    if not arguments.run_root or arguments.output is None:
        parser.error('--run-root and --output are required unless --self-test is used')
    project, output = arguments.project.resolve(), arguments.output.resolve()
    for root in arguments.run_root:
        if output == root.resolve() or output.is_relative_to(root.resolve()):
            raise ValueError('Runtime/media output must be outside every frozen prediction run')
    records, bindings, runs = collect_runs(project, arguments.run_root)
    summaries = {}
    output.mkdir(parents=True, exist_ok=True)
    with RunLock(output / '.runtime_media.lock'):
        for task in ['media', 'benchmark'] if arguments.task == 'all' else [arguments.task]:
            try:
                summaries[task] = (create_media(project, output, records, bindings, runs) if task == 'media'
                                   else benchmark(project, output, records, bindings, runs, arguments.source, arguments.weights))
            except Exception as error:
                path = output / task / 'summary.json'
                current = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
                if not current or current.get('status') == 'running':
                    atomic_json(path, {**current, 'status': 'failed', 'error': str(error)})
                raise
    print(json.dumps({task: value['status'] for task, value in summaries.items()}, indent=2))
    return 0 if all(value['status'] == 'complete' for value in summaries.values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
