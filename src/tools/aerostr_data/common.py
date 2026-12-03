"""Coordinate transforms, image preparation and atomic metadata writing."""

import json
import os
from pathlib import Path

import cv2
import numpy as np


def path_text(project, path):
    path = Path(path)
    try:
        return path.relative_to(project).as_posix()
    except ValueError:
        return str(path)


def resolve_path(project, value):
    path = Path(value)
    return path if path.is_absolute() else Path(project) / path


def scale_intrinsics(intrinsics, source_wh, destination_wh):
    matrix = np.asarray(intrinsics, dtype=np.float64).copy()
    sx = destination_wh[0] / source_wh[0]
    sy = destination_wh[1] / source_wh[1]
    matrix[0, :] *= sx
    matrix[1, :] *= sy
    return matrix


def prepare_rgb(project, source, destination, max_edge=1024):
    from PIL import Image

    source, destination = Path(source), Path(destination)
    with Image.open(source) as image:
        width_native, height_native = image.size
        factor = min(1.0, max_edge / max(image.size))
        width = max(1, round(width_native * factor))
        height = max(1, round(height_native * factor))
        if (width, height) == image.size:
            output = source
        else:
            output = destination
            ready = False
            if output.is_file():
                try:
                    with Image.open(output) as existing:
                        ready = existing.size == (width, height)
                except OSError:
                    ready = False
            if not ready:
                output.parent.mkdir(parents=True, exist_ok=True)
                image = image.convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
                temporary = output.with_suffix(output.suffix + '.tmp')
                image.save(temporary, format='JPEG', quality=95, subsampling=0)
                os.replace(temporary, output)
    return {
        'rgb_path': path_text(project, output),
        'rgb_native_path': path_text(project, source),
        'width': width, 'height': height,
        'width_native': width_native, 'height_native': height_native,
    }


def resize_depth(depth, valid, shape, sparse=False):
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(depth) & (depth > 0)
    height, width = map(int, shape)
    if depth.shape == (height, width):
        return np.where(valid, depth, 0).astype(np.float32), valid
    if sparse:
        ys, xs = np.nonzero(valid)
        xs = np.minimum(width - 1, np.floor((xs + 0.5) * width / depth.shape[1]).astype(int))
        ys = np.minimum(height - 1, np.floor((ys + 0.5) * height / depth.shape[0]).astype(int))
        values = depth[valid]
        buffer = np.full(height * width, np.inf, dtype=np.float32)
        np.minimum.at(buffer, ys * width + xs, values)
        buffer = buffer.reshape(height, width)
        mask = np.isfinite(buffer)
        return np.where(mask, buffer, 0).astype(np.float32), mask
    output = cv2.resize(np.where(valid, depth, 0), (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    mask = cv2.resize(valid.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    mask &= np.isfinite(output) & (output > 0)
    return np.where(mask, output, 0).astype(np.float32), mask


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    os.replace(temporary, path)
