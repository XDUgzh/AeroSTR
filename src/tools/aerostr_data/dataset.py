"""Streaming native-reference decoding and PyTorch training batches."""

import json
from pathlib import Path

import cv2
import numpy as np

from . import midair, tartanair, uavscenes, usegeo
from .common import resolve_path, resize_depth, scale_intrinsics


ADAPTERS = {
    'UAVScenes': uavscenes, 'UseGeo': usegeo,
    'MidAir': midair, 'TartanAir': tartanair,
}


def read_records(path):
    return list(iter_records(path))


def iter_records(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_reference(project, record):
    """Return the frozen common work-grid z-depth and its GT-only mask."""
    depth, valid = ADAPTERS[record['dataset']].load_depth(Path(project), record)
    profile_path = Path(project) / 'experiments/configs/data_profile.json'
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    minimum = float(profile['reference_valid_min_m'])
    maximum = float(profile['reference_valid_max_m'])
    valid = valid & np.isfinite(depth) & (depth > minimum) & (depth < maximum)
    depth, valid = resize_depth(depth, valid, (record['height'], record['width']),
                                sparse=record['reference'].get('sparse', False))
    return depth.astype(np.float32), valid


def load_rgb(project, record):
    path = resolve_path(project, record['rgb_path'])
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    if image.shape[:2] != (record['height'], record['width']):
        raise ValueError(f'Work-image shape differs from manifest: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class AeroDepthDataset:
    """Read any frozen train/val/test JSONL with no further preprocessing.

    RGB is float32 in [0,1]. Depth is meters and invalid values are zero.
    K uses half-integer pixel centers. T_wc maps optical RDF to world.
    Sources expose RGB/K/pose, leaving evaluation references separate.
    """

    def __init__(self, manifest, project='/root/AeroSTR', include_sources=False, source_manifest=None):
        self.project = Path(project)
        self.records = read_records(manifest)
        self.include_sources = include_sources
        self.frames = {}
        self.sources = {}
        if include_sources:
            base = self.project / 'experiments/manifests'
            source_path = resolve_path(self.project,source_manifest) if source_manifest else base/'sources.jsonl'
            target_ids = {row['target_id'] for row in self.records}
            self.sources = {row['target_id']: row for row in iter_records(source_path) if row['target_id'] in target_ids}
            if set(self.sources) != target_ids:
                raise ValueError('Source manifest does not cover the requested dataset targets')
            if any(row.get('selection_stage')=='formal_frozen_after_UniDepthV2' and row.get('formal_ready') is not True for row in self.sources.values()):
                raise ValueError('Formal source selection contains incomplete baseline targets')
            needed = {key for row in self.sources.values() for key in row['source_ids']}
            self.frames = {row['target_id']: row for row in iter_records(base/'frames.jsonl') if row['target_id'] in needed}
            if set(self.frames) != needed:
                raise ValueError('Source manifest references missing frame IDs')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        record = self.records[index]
        image = load_rgb(self.project, record)
        depth, valid = load_reference(self.project, record)
        sample = {
            'image': torch.from_numpy(image.transpose(2, 0, 1).copy()).float().div_(255.),
            'depth': torch.from_numpy(depth[None]),
            'valid_mask': torch.from_numpy(valid[None]),
            'K': torch.tensor(record['K'], dtype=torch.float32),
            'T_wc': torch.tensor(record['T_wc'], dtype=torch.float64),
            'target_id': record['target_id'], 'dataset': record['dataset'],
            'sequence': record['sequence'], 'size': (record['height'], record['width']),
        }
        if self.include_sources:
            views = []
            source_record = self.sources.get(record['target_id'], {})
            for source_id in source_record.get('source_ids', []):
                source = self.frames[source_id]
                rgb = load_rgb(self.project, source)
                views.append({
                    'image': torch.from_numpy(rgb.transpose(2,0,1).copy()).float().div_(255.),
                    'K': torch.tensor(source['K'], dtype=torch.float32),
                    'T_wc': torch.tensor(source['T_wc'], dtype=torch.float64),
                    'target_id': source_id,
                })
            sample['sources'] = views
            sample['source_selection_stage'] = source_record.get('selection_stage', 'unspecified')
            sample['source_selection_status'] = source_record.get('status','provisional')
            sample['source_selection_formal_ready'] = source_record.get('formal_ready',False)
        return sample


def collate_samples(samples):
    """Pad right/bottom so mixed aspect ratios can share a training batch."""
    import torch
    import torch.nn.functional as functional

    if not samples:
        raise ValueError('Cannot collate an empty batch')
    height = max(row['image'].shape[-2] for row in samples)
    width = max(row['image'].shape[-1] for row in samples)
    height = ((height+13)//14)*14
    width = ((width+13)//14)*14
    result = {}
    for field in ['image', 'depth', 'valid_mask']:
        result[field] = torch.stack([
            functional.pad(row[field], (0, width-row[field].shape[-1], 0, height-row[field].shape[-2]))
            for row in samples
        ])
    for field in ['K','T_wc']:
        result[field] = torch.stack([row[field] for row in samples])
    for field in ['target_id','dataset','sequence','size']:
        result[field] = [row[field] for row in samples]
    if 'sources' in samples[0]:
        result['sources'] = [row['sources'] for row in samples]
        for field in ['source_selection_stage','source_selection_status','source_selection_formal_ready']:
            result[field] = [row[field] for row in samples]
    return result
