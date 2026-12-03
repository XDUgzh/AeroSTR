"""Render fixed E07 correspondence and world-geometry diagnostic figures."""

import argparse
from collections import OrderedDict
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import tempfile
import unittest

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aerostr_data.common import resolve_path
from aerostr_data.dataset import load_rgb
from aerostr_eval.cross_view import backproject, write_npz
from run_unidepth import (RunLock, atomic_bytes, atomic_json, canonical_hash,
                          component, read_jsonl, stable_file_sha256, write_csv)


CONFIG = {
    'version': 'aerostr-crossview-figures-20261110-v1',
    'purpose': 'Show fixed GT-verified image correspondences and their predicted world-coordinate discrepancy.',
    'archetype': 'image plate + world geometry',
    'pair_selection': 'first nonzero verified_count pair per dataset/sequence in frozen manifest order; first pair if all counts are zero',
    'correspondence_selection': 'floor(linspace(0,N-1,min(N,100))), preserve frozen correspondence order',
    'maximum_correspondences': 100,
    'selection_timing': 'pair IDs and correspondence indices committed before reading scored errors',
    'pixel_coordinates': 'half-integer work-image centers, imshow extent=(0,W,H,0)',
    'image_display': 'entire RGB images, same pixel display scale, top aligned with 24-pixel gap, no crop or contrast changes',
    'error_color_range_m': [0., 20.], 'error_colormap': 'viridis',
    'error_color_overflow': 'saturated at 20 m, exact unbounded errors retained in source data',
    'invalid_prediction': 'retain selected ID and RGB link in gray; world prediction omitted only when invalid, counts explicit',
    'world_coordinate_display': 'given T_wc world coordinates minus target camera translation, exact origin saved',
    'world_limits': 'union of selected finite GT and valid predicted points; 10% padding; common XYZ span; minimum span 2 m',
    'world_view': {'projection': 'orthographic', 'elevation_deg': 25., 'azimuth_deg': -60.},
    'exports': ['png', 'pdf', 'svg'], 'figure_inches': [12., 9.2], 'png_dpi': 200,
    'empty_support': 'explicit RGB/status panel and empty correspondence CSV/NPZ, no fabricated points',
}


def select_pairs(pairs):
    selected = OrderedDict()
    for index, pair in enumerate(pairs):
        key = (pair['dataset'], pair['sequence'])
        if key not in selected or (int(selected[key]['verified_count']) == 0 and int(pair['verified_count']) > 0):
            selected[key] = dict(pair, manifest_index=index)
    return list(selected.values())


def regular_subset(count):
    if count < 0:
        raise ValueError('Correspondence count cannot be negative')
    return np.linspace(0, count - 1, min(count, CONFIG['maximum_correspondences']), dtype=np.int64)


def equal_limits(points):
    finite = points[np.isfinite(points).all(axis=1)]
    if not len(finite):
        return np.array([[-1., 1.]] * 3)
    low, high = finite.min(axis=0), finite.max(axis=0)
    center = (low + high) / 2.
    half_span = max(1., float(np.max(high - low)) * .55)
    return np.column_stack([center - half_span, center + half_span])


def relative_input(root, value):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f'Input path escapes the completed evaluation: {value}')
    return path


def read_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def panel_stem(pair):
    sequence = Path(*(component(part) for part in pair['sequence'].replace('\\', '/').split('/')))
    return Path(component(pair['dataset'])) / sequence / component(pair['pair_id'])


def make_plot_data(target, source, fixed, scored, indices):
    count = len(fixed['correspondence_id'])
    for name, value in fixed.items():
        if name not in scored or not np.array_equal(value, scored[name], equal_nan=True):
            raise ValueError(f'Scored correspondences differ from frozen GT records in {name}')
    data = {key: value[indices] for key, value in scored.items() if value.ndim and value.shape[0] == count}
    data['frozen_row_index'] = indices
    data['world_target_gt'] = backproject(target, data['uv_target'], data['gt_target_z_m'])
    data['world_source_gt'] = backproject(source, data['uv_source'], data['gt_source_z_m'])
    data['world_target_prediction'] = backproject(target, data['uv_target'], data['target_prediction_z_m'])
    data['world_source_prediction'] = backproject(source, data['uv_source'], data['source_prediction_z_m'])
    valid = (data['prediction_valid'].astype(bool) & np.isfinite(data['d3D_m'])
             & np.isfinite(data['world_target_prediction']).all(axis=1)
             & np.isfinite(data['world_source_prediction']).all(axis=1))
    reconstructed = np.linalg.norm(data['world_target_prediction'][valid] - data['world_source_prediction'][valid], axis=1)
    if not np.allclose(reconstructed, data['d3D_m'][valid], rtol=1e-7, atol=1e-8):
        raise ValueError('Saved d3D does not match the archived camera/world coordinates')
    data['world_prediction_plotted'] = valid
    origin = np.asarray(target['T_wc'], np.float64)[:3, 3]
    world = np.concatenate([data['world_target_gt'], data['world_source_gt'],
                            data['world_target_prediction'][valid], data['world_source_prediction'][valid]], axis=0)
    data['origin_world'] = origin
    data['world_axis_limits_local'] = equal_limits(world - origin)
    data['rgb_canvas_uv_target'] = data['uv_target'].copy()
    data['rgb_canvas_uv_source'] = data['uv_source'] + [target['width'] + 24, 0]
    data['error_color_range_m'] = np.asarray(CONFIG['error_color_range_m'])
    return data


def draw_panel(output, pair, target, source, target_rgb, source_rgb, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 8, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=CONFIG['figure_inches'])
    image_ax = fig.add_axes([.045, .52, .80, .35])
    world_ax = fig.add_axes([.18, .085, .58, .36], projection='3d')
    color_ax = fig.add_axes([.89, .18, .017, .61])
    height = max(target['height'], source['height'])
    offset = target['width'] + 24
    canvas = np.full((height, offset + source['width'], 3), 245, np.uint8)
    canvas[:target['height'], :target['width']] = target_rgb
    canvas[:source['height'], offset:] = source_rgb
    image_ax.imshow(canvas, extent=(0, canvas.shape[1], height, 0), interpolation='nearest')
    image_ax.set_xlim(0, canvas.shape[1])
    image_ax.set_ylim(height, 0)
    image_ax.set_aspect('equal')
    image_ax.set_axis_off()
    image_ax.set_title('a  Frozen image correspondences', loc='left', fontweight='bold', fontsize=10)
    for position, label in [(0, 'Target  ' + target['target_id'].rsplit('/', 1)[-1]),
                            (offset, 'Source  ' + source['target_id'].rsplit('/', 1)[-1])]:
        image_ax.text(position + 5, 5, label, va='top', color='white', fontsize=8,
                      bbox={'facecolor': 'black', 'alpha': .6, 'edgecolor': 'none', 'pad': 2})
    norm = Normalize(*CONFIG['error_color_range_m'], clip=True)
    cmap = plt.get_cmap(CONFIG['error_colormap'])
    valid = data['world_prediction_plotted']
    colors = cmap(norm(np.where(valid, data['d3D_m'], 0.)))
    colors[~valid] = [.55, .55, .55, 1.]
    segments = np.stack([data['rgb_canvas_uv_target'], data['rgb_canvas_uv_source']], axis=1)
    image_ax.add_collection(LineCollection(segments, colors=colors, linewidths=.65, alpha=.7))
    for uv, marker in [(data['rgb_canvas_uv_target'], 'o'), (data['rgb_canvas_uv_source'], '^')]:
        image_ax.scatter(uv[:, 0], uv[:, 1], s=13, c=colors, marker=marker, linewidths=.3, edgecolors='white')
    world_ax.set_title('b  Predicted world-coordinate disagreement', loc='left', fontweight='bold', fontsize=10)
    origin = data['origin_world']
    for name in ['world_target_gt', 'world_source_gt']:
        points = data[name] - origin
        world_ax.scatter(*points.T, c='#a8a8a8', s=8, alpha=.7, depthshade=False)
    for name, marker in [('world_target_prediction', 'o'), ('world_source_prediction', '^')]:
        points = data[name][valid] - origin
        world_ax.scatter(*points.T, c=colors[valid], s=22, marker=marker, depthshade=False)
    world_lines = np.stack([data['world_target_prediction'][valid] - origin,
                            data['world_source_prediction'][valid] - origin], axis=1)
    world_ax.add_collection3d(Line3DCollection(world_lines, colors=colors[valid], linewidths=1.))
    limits = data['world_axis_limits_local']
    world_ax.set_xlim(*limits[0])
    world_ax.set_ylim(*limits[1])
    world_ax.set_zlim(*limits[2])
    world_ax.set_box_aspect((1, 1, 1))
    world_ax.set_proj_type('ortho')
    world_ax.view_init(elev=25., azim=-60.)
    world_ax.set_xlabel('World X offset (m)')
    world_ax.set_ylabel('World Y offset (m)')
    world_ax.set_zlabel('World Z offset (m)')
    world_ax.tick_params(labelsize=7, pad=1)
    handles = [Line2D([], [], color='#a8a8a8', marker='.', linestyle='', label='GT'),
               Line2D([], [], color='#333333', marker='o', linestyle='', label='Target prediction'),
               Line2D([], [], color='#333333', marker='^', linestyle='', label='Source prediction')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.035, .27), frameon=False)
    count = len(data['correspondence_id'])
    if not count:
        image_ax.text(.5, .5, 'No GT-verified correspondences', transform=image_ax.transAxes,
                      ha='center', color='white', bbox={'facecolor': 'black', 'alpha': .75, 'pad': 6})
        world_ax.text2D(.5, .5, 'No verified GT support\nNo world points plotted', transform=world_ax.transAxes, ha='center')
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax, extend='max')
    bar.set_label('Prediction discrepancy d3D (m)')
    origin_text = ', '.join(f'{value:.2f}' for value in origin)
    fig.suptitle(f"{pair['dataset']} / {pair['sequence']}\n"
                 f"GT support {pair['verified_count']}   Shown {count}   Invalid prediction {int((~valid).sum())}\n"
                 f'Equal XYZ scale, world origin ({origin_text}) m', fontsize=10)
    stem = output / 'panels' / panel_stem(pair)
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        for extension in CONFIG['exports']:
            path = stem.with_suffix('.' + extension)
            temporary = path.with_name(path.stem + '.tmp' + path.suffix)
            fig.savefig(temporary, dpi=CONFIG['png_dpi'], facecolor='white')
            temporary.replace(path)
    finally:
        plt.close(fig)


def save_source_data(output, pair, data):
    stem = output / 'source_data' / panel_stem(pair)
    write_npz(stem.with_suffix('.npz'), data)
    fields = ['pair_id', 'target_id', 'source_id', 'frozen_row_index', 'correspondence_id', 'prediction_valid',
              'world_prediction_plotted', 'd3D_m', 'normalized_reprojection_depth_difference']
    vectors = ['uv_target', 'uv_source', 'rgb_canvas_uv_target', 'rgb_canvas_uv_source',
               'world_target_gt', 'world_source_gt', 'world_target_prediction', 'world_source_prediction']
    for name in vectors:
        fields.extend(name + '_' + axis for axis in ('xy' if name.startswith(('uv_', 'rgb_')) else 'xyz'))
    rows = []
    for index in range(len(data['correspondence_id'])):
        row = {key: pair[key] for key in ['pair_id', 'target_id', 'source_id']}
        row.update({name: data[name][index].item() for name in fields[3:9]})
        for name in vectors:
            axes = 'xy' if name.startswith(('uv_', 'rgb_')) else 'xyz'
            row.update({name + '_' + axis: float(value) for axis, value in zip(axes, data[name][index])})
        rows.append(row)
    write_csv(stem.with_suffix('.csv'), rows, fields)
    atomic_json(stem.with_suffix('.json'), {'pair_id': pair['pair_id'], 'origin_world': data['origin_world'].tolist(),
                'world_axis_limits_local': data['world_axis_limits_local'].tolist(),
                'color_range_m': CONFIG['error_color_range_m'], 'selected_count': len(rows),
                'invalid_selected_count': int((~data['world_prediction_plotted']).sum()),
                'status': 'shown' if rows else 'no_gt_verified_support'})


def render(project, evaluation_root, output):
    project, evaluation, output = Path(project).resolve(), Path(evaluation_root).resolve(), Path(output).resolve()
    if output == evaluation or output.is_relative_to(evaluation) or evaluation.is_relative_to(output):
        raise ValueError('Figure output must be outside and must not contain the frozen evaluation')
    output.mkdir(parents=True, exist_ok=True)
    with RunLock(output / '.lock'):
        return _render(project, evaluation, output)


def _render(project, evaluation, output):
    summary_path, freeze_path = evaluation / 'summary.json', evaluation / 'fixed/freeze.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    frozen = json.loads(freeze_path.read_text(encoding='utf-8'))
    payload = dict(frozen)
    expected_payload = payload.pop('payload_sha256')
    if (summary.get('status') != 'complete' or frozen.get('status') != 'frozen_before_scoring'
            or canonical_hash(payload) != expected_payload
            or summary.get('frozen_support_sha256') != expected_payload):
        raise ValueError('Cross-view evaluation is incomplete or its frozen identity changed')
    pair_path = evaluation / 'fixed/evaluation_pairs.jsonl'
    frame_path = project / 'experiments/manifests/frames.jsonl'
    if stable_file_sha256(pair_path) != frozen['pairs_sha256']:
        raise ValueError('Frozen pair manifest changed')
    if stable_file_sha256(frame_path) != frozen['inputs']['frames_manifest_sha256']:
        raise ValueError('Project frames manifest differs from the evaluated cameras')
    pairs = select_pairs(read_jsonl(pair_path))
    needed = {pair[name] for pair in pairs for name in ['target_id', 'source_id']}
    frames = {r['target_id']: r for r in read_jsonl(frame_path) if r['target_id'] in needed}
    if set(frames) != needed:
        raise ValueError('Selected frame metadata missing')
    score_csv = evaluation / 'geometry/cross_view_pairs.csv'
    input_hashes = {str(path): stable_file_sha256(path) for path in [summary_path, freeze_path, pair_path, frame_path, score_csv]}
    selections, fixed_arrays = [], {}
    for pair in pairs:
        path = relative_input(evaluation, pair['correspondences_path'])
        digest = stable_file_sha256(path)
        if digest != pair['correspondences_sha256']:
            raise ValueError('Frozen correspondence file changed')
        fixed = read_archive(path)
        count = len(fixed['correspondence_id'])
        if count != int(pair['verified_count']):
            raise ValueError('Frozen support count differs from manifest')
        indices = regular_subset(count)
        fixed_arrays[pair['pair_id']] = fixed
        selection = {'pair_id': pair['pair_id'], 'dataset': pair['dataset'], 'sequence': pair['sequence'],
                     'manifest_index': pair['manifest_index'], 'verified_count': count,
                     'frozen_row_indices': indices.tolist(), 'correspondence_ids': fixed['correspondence_id'][indices].tolist()}
        for name in ['target_id', 'source_id']:
            record = frames[pair[name]]
            rgb_path = resolve_path(project, record['rgb_path'])
            input_hashes[str(rgb_path)] = stable_file_sha256(rgb_path)
            selection[name] = pair[name]
        input_hashes[str(path)] = digest
        selections.append(selection)
    config = {**CONFIG, 'source_sha256': stable_file_sha256(Path(__file__)), 'input_hashes': dict(input_hashes),
              'rendering_versions': {'numpy': np.__version__, 'matplotlib': version('matplotlib'), 'pillow': version('pillow')},
              'selections': selections, 'frames': [frames[key] for key in sorted(frames)]}
    config_hash = canonical_hash(config)
    config_path = output / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')).get('config_sha256') != config_hash:
            raise ValueError('Output already contains figures for a different frozen configuration')
    elif any(path.name != '.lock' for path in output.iterdir()):
        raise ValueError('Output is nonempty without a matching figure configuration')
    # Pair and point selection is committed before the score table is decoded.
    atomic_json(config_path, {'config_sha256': config_hash, 'config': config})
    atomic_json(output / 'summary.json', {'status': 'running', 'config_sha256': config_hash})
    wanted = {pair['pair_id'] for pair in pairs}
    with score_csv.open(encoding='utf-8', newline='') as stream:
        scored_rows = {row['pair_id']: row for row in csv.DictReader(stream) if row['pair_id'] in wanted}
    failures, panels = [], []
    for pair, selection in zip(pairs, selections):
        try:
            scored_row = scored_rows[pair['pair_id']]
            score_path = relative_input(evaluation, scored_row['records_path'])
            score_hash = stable_file_sha256(score_path)
            if score_hash != scored_row['records_sha256']:
                raise ValueError('Scored correspondence archive changed')
            target, source = frames[pair['target_id']], frames[pair['source_id']]
            data = make_plot_data(target, source, fixed_arrays[pair['pair_id']], read_archive(score_path),
                                  np.asarray(selection['frozen_row_indices'], np.int64))
            target_rgb, source_rgb = load_rgb(project, target), load_rgb(project, source)
            save_source_data(output, pair, data)
            draw_panel(output, pair, target, source, target_rgb, source_rgb, data)
            input_hashes[str(score_path)] = score_hash
            panels.append({**selection, 'invalid_selected_count': int((~data['world_prediction_plotted']).sum()),
                           'status': 'shown' if len(data['correspondence_id']) else 'no_gt_verified_support'})
        except Exception as error:
            failures.append({'pair_id': pair['pair_id'], 'error': f'{type(error).__name__}: {error}'})
    for path, digest in input_hashes.items():
        if stable_file_sha256(path) != digest:
            failures.append({'input_path': path, 'error': 'Input changed during figure generation'})
    report = {'status': 'incomplete' if failures else 'complete', 'config_sha256': config_hash,
              'sequence_count': len(pairs), 'rendered_panel_count': len(panels),
              'zero_support_sequence_count': sum(pair['verified_count'] == 0 for pair in pairs),
              'panels': panels, 'failures': failures, 'input_hashes': input_hashes,
              'color_range_m': CONFIG['error_color_range_m'], 'equal_world_xyz_scale': True,
              'source_data': 'source_data contains every selected correspondence, including invalid predictions and empty tables',
              'environment': {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform()}}
    atomic_json(output / 'summary.json', report)
    artifacts = [{'path': path.relative_to(output).as_posix(), 'bytes': path.stat().st_size,
                  'sha256': stable_file_sha256(path)} for path in sorted(output.rglob('*'))
                 if path.is_file() and path.name not in ['.lock', 'artifacts.jsonl']]
    atomic_bytes(output / 'artifacts.jsonl', ''.join(json.dumps(row) + '\n' for row in artifacts).encode())
    print(json.dumps({key: report[key] for key in ['status', 'sequence_count', 'rendered_panel_count', 'zero_support_sequence_count']}), flush=True)
    return report


def make_test_evaluation(project):
    """Create a self-test fixture containing one supported and one empty pair."""
    from PIL import Image
    from aerostr_eval.cross_view import score_correspondences

    evaluation = project / 'evaluation'
    frames, pairs, scored_rows = [], [], []
    for sequence, count in [('full', 2), ('empty', 0)]:
        pair_frames = []
        for name, x in [('target', 0.), ('source', -1.)]:
            transform = np.eye(4)
            transform[0, 3] = x
            record = {'target_id': f'MidAir/{sequence}/{name}', 'dataset': 'MidAir', 'sequence': sequence,
                      'height': 6, 'width': 6, 'K': [[10., 0., .5], [0., 10., .5], [0., 0., 1.]],
                      'T_wc': transform.tolist(), 'rgb_path': f'{sequence}_{name}.png'}
            Image.fromarray(np.full((6, 6, 3), [120, 170, 220], np.uint8)).save(project / record['rgb_path'])
            pair_frames.append(record)
            frames.append(record)
        target, source = pair_frames
        fixed = {'correspondence_id': np.array([7, 14], np.int64)[:count],
                 'uv_target': np.array([[1.5, 1.5], [2.5, 2.5]])[:count],
                 'uv_source': np.array([[2.5, 1.5], [3.5, 2.5]])[:count]}
        for name in ['gt_target_z_m', 'gt_source_z_m', 'gt_target_in_source_z_m', 'gt_source_in_target_z_m']:
            fixed[name] = np.full(count, 10.)
        pair_id = canonical_hash([target['target_id'], source['target_id']])
        relative = f'fixed/correspondences/{pair_id}.npz'
        write_npz(evaluation / relative, fixed)
        pair = {'pair_id': pair_id, 'dataset': 'MidAir', 'sequence': sequence,
                'target_id': target['target_id'], 'source_id': source['target_id'], 'verified_count': count,
                'correspondences_path': relative, 'correspondences_sha256': stable_file_sha256(evaluation / relative)}
        pairs.append(pair)
        scored, _ = score_correspondences(target, source, fixed, np.full((6, 6), 11.), np.full((6, 6), 10.))
        score_relative = f'geometry/cross_view_records/{pair_id}.npz'
        write_npz(evaluation / score_relative, scored)
        scored_rows.append({**pair, 'records_path': score_relative, 'records_sha256': stable_file_sha256(evaluation / score_relative)})
    frame_path = project / 'experiments/manifests/frames.jsonl'
    atomic_bytes(frame_path, ''.join(json.dumps(row) + '\n' for row in frames).encode())
    pair_path = evaluation / 'fixed/evaluation_pairs.jsonl'
    atomic_bytes(pair_path, ''.join(json.dumps(row) + '\n' for row in pairs).encode())
    frozen = {'status': 'frozen_before_scoring', 'pairs_sha256': stable_file_sha256(pair_path),
              'inputs': {'frames_manifest_sha256': stable_file_sha256(frame_path)}}
    frozen['payload_sha256'] = canonical_hash(frozen)
    atomic_json(evaluation / 'fixed/freeze.json', frozen)
    atomic_json(evaluation / 'summary.json', {'status': 'complete', 'frozen_support_sha256': frozen['payload_sha256']})
    write_csv(evaluation / 'geometry/cross_view_pairs.csv', scored_rows, list(scored_rows[0]))
    return evaluation


def self_test():
    class FigureTests(unittest.TestCase):
        def test_first_supported_pair_and_first_empty_pair_are_fixed(self):
            pairs = [{'dataset': 'MidAir', 'sequence': seq, 'pair_id': key, 'verified_count': count}
                     for seq, key, count in [('a', 'a0', 0), ('a', 'a1', 3), ('a', 'a2', 7),
                                             ('b', 'b0', 0), ('b', 'b1', 0)]]
            selected = select_pairs(pairs)
            self.assertEqual([p['pair_id'] for p in selected], ['a1', 'b0'])
            self.assertEqual([p['manifest_index'] for p in selected], [1, 3])

        def test_regular_subsampling_and_equal_world_axes(self):
            np.testing.assert_array_equal(regular_subset(3), [0, 1, 2])
            self.assertEqual(len(regular_subset(234)), 100)
            self.assertEqual(regular_subset(234)[0], 0)
            self.assertEqual(regular_subset(234)[-1], 233)
            self.assertEqual(len(regular_subset(0)), 0)
            limits = equal_limits(np.array([[0., 1., 2.], [10., 3., 4.]]))
            np.testing.assert_allclose(np.diff(limits, axis=1).ravel(), [11., 11., 11.])

        def test_full_and_empty_correspondence_exports(self):
            with tempfile.TemporaryDirectory() as temporary:
                project = Path(temporary)
                evaluation = make_test_evaluation(project)
                before = {p.relative_to(evaluation).as_posix(): stable_file_sha256(p)
                          for p in evaluation.rglob('*') if p.is_file()}
                report = render(project, evaluation, project / 'figures')
                self.assertEqual(report['status'], 'complete')
                self.assertEqual(report['sequence_count'], 2)
                self.assertEqual(report['zero_support_sequence_count'], 1)
                self.assertEqual(len(list((project / 'figures/panels').rglob('*.png'))), 2)
                self.assertEqual(len(list((project / 'figures/panels').rglob('*.pdf'))), 2)
                sources = sorted((project / 'figures/source_data').rglob('*.npz'))
                self.assertEqual(len(sources), 2)
                lengths = []
                for path in sources:
                    with np.load(path, allow_pickle=False) as data:
                        lengths.append(len(data['correspondence_id']))
                        if len(data['correspondence_id']):
                            np.testing.assert_array_equal(data['correspondence_id'], [7, 14])
                            np.testing.assert_allclose(data['d3D_m'], np.linalg.norm(
                                data['world_target_prediction'] - data['world_source_prediction'], axis=1))
                self.assertEqual(sorted(lengths), [0, 2])
                after = {p.relative_to(evaluation).as_posix(): stable_file_sha256(p)
                         for p in evaluation.rglob('*') if p.is_file()}
                self.assertEqual(before, after)

        def test_invalid_prediction_is_kept_and_incomplete_inputs_rejected(self):
            with tempfile.TemporaryDirectory() as temporary:
                project = Path(temporary)
                evaluation = make_test_evaluation(project)
                pair = next(read_jsonl(evaluation / 'fixed/evaluation_pairs.jsonl'))
                frames = {r['target_id']: r for r in read_jsonl(project / 'experiments/manifests/frames.jsonl')}
                fixed = read_archive(evaluation / pair['correspondences_path'])
                scored = read_archive(evaluation / 'geometry/cross_view_records' / (pair['pair_id'] + '.npz'))
                scored['prediction_valid'][0] = False
                scored['target_prediction_z_m'][0] = np.nan
                scored['d3D_m'][0] = np.nan
                data = make_plot_data(frames[pair['target_id']], frames[pair['source_id']], fixed, scored, regular_subset(2))
                np.testing.assert_array_equal(data['correspondence_id'], [7, 14])
                np.testing.assert_array_equal(data['world_prediction_plotted'], [False, True])
                with self.assertRaises(ValueError):
                    render(project, evaluation, evaluation / 'forbidden')
                atomic_json(evaluation / 'summary.json', {'status': 'running'})
                with self.assertRaises(ValueError):
                    render(project, evaluation, project / 'rejected')

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FigureTests))
    return result.wasSuccessful()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('/root/AeroSTR'))
    parser.add_argument('--evaluation-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args(argv)
    if args.self_test:
        return 0 if self_test() else 1
    if args.evaluation_root is None or args.output is None:
        parser.error('--evaluation-root and --output are required unless --self-test is used')
    report = render(args.project, args.evaluation_root, args.output)
    return 0 if report['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
