"""UAVScenes pinhole work images and sparse LiDAR z references."""

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image

from .common import path_text, resolve_path


SEQUENCES = (
    'AMtown01', 'AMtown02', 'AMtown03', 'AMvalley01', 'AMvalley02',
    'AMvalley03', 'HKairport01', 'HKairport02', 'HKisland01', 'HKisland02',
    'HKisland03',
)


def _calibrations(project):
    source = Path(project) / 'legacy/local_sources/calibration/calibration_results.py'
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Dict):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
    required = ['AMtown_calibration', 'AMvalley_calibration', 'HK_GNSS_calibration', 'HKisland_calibration']
    if not all(name in values for name in required):
        raise ValueError('Incomplete UAVScenes official calibration file')
    return {
        'AMtown': values['AMtown_calibration'],
        'AMvalley': values['AMvalley_calibration'],
        'HKairport': values['HK_GNSS_calibration'],
        'HKisland': values['HKisland_calibration'],
    }, source


def _atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _sparse_projection(points, calibration, intrinsics, shape, image_support):
    rotation = np.asarray(calibration['camera_ext_R'], dtype=np.float64).reshape(3, 3)
    translation = np.asarray(calibration['camera_ext_t'], dtype=np.float64)
    camera_points = np.asarray(points[:, :3], dtype=np.float64) @ rotation.T + translation
    valid = np.isfinite(camera_points).all(axis=1) & (camera_points[:, 2] > 0)
    camera_points = camera_points[valid]
    projected = camera_points @ intrinsics.T
    pixels = projected[:, :2] / projected[:, 2:3]
    height, width = shape
    inside = np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    pixels = np.floor(pixels[inside]).astype(np.int32)
    z = camera_points[inside, 2].astype(np.float32)
    indexes = pixels[:, 1] * width + pixels[:, 0]
    flat = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(flat, indexes, z)
    mask = np.isfinite(flat).reshape(height, width) & image_support
    v, u = np.nonzero(mask)
    return u.astype(np.uint16), v.astype(np.uint16), flat.reshape(height, width)[v, u]


def prepare(project: Path, raw_root: Path, max_edge: int = 1024) -> list[dict]:
    project, raw_root = Path(project), Path(raw_root)
    calibrations, calibration_path = _calibrations(project)
    records = []
    cv2.setNumThreads(2)
    start, last = time.time(), time.time()
    for sequence in SEQUENCES:
        site = sequence[:-2]
        calibration = calibrations[site]
        root = raw_root / 'interval5_CAM_LIDAR' / ('interval5_' + sequence)
        metadata_path = root / 'sampleinfos_interpolated.json'
        metadata = {row['OriginalImageName']: row for row in json.loads(metadata_path.read_text())}
        images = sorted((root / 'interval5_CAM').glob('*.jpg'), key=lambda p: float(p.stem))
        lidar_files = {}
        for path in (root / 'interval5_LIDAR').glob('*.txt'):
            match = re.fullmatch(r'image(.+)_lidar(.+)\.txt', path.name)
            if match:
                if match.group(1) in lidar_files:
                    raise ValueError(f'Duplicate LiDAR reference for {sequence}/{match.group(1)}')
                lidar_files[match.group(1)] = (path, float(match.group(2)))
        if not images:
            raise FileNotFoundError(f'No RGB in {root}')
        with Image.open(images[0]) as image:
            native_width, native_height = image.size
        factor = min(1.0, max_edge / max(native_width, native_height))
        width, height = round(native_width * factor), round(native_height * factor)
        raw_K_cv = np.asarray(calibration['camera_intrinsic'], dtype=np.float64).reshape(3, 3)
        native_K_corner = raw_K_cv.copy()
        native_K_corner[:2, 2] += 0.5
        work_K = native_K_corner.copy()
        work_K[0, :] *= width / native_width
        work_K[1, :] *= height / native_height
        work_K_cv = work_K.copy()
        work_K_cv[:2, 2] -= 0.5
        # libjpeg's half-resolution decode reduces CPU and RAM while keeping
        # the calibrated pixel-center transform explicit.
        reduction = 2 if factor <= 0.5 else 1
        decode_K_cv = native_K_corner.copy()
        decode_K_cv[:2, :] /= reduction
        decode_K_cv[:2, 2] -= 0.5
        distortion = np.asarray(calibration['camera_dist_coeffs'], dtype=np.float64)
        maps = cv2.initUndistortRectifyMap(decode_K_cv, distortion, np.eye(3), work_K_cv, (width, height), cv2.CV_32FC1)
        decoded_width, decoded_height = native_width // reduction, native_height // reduction
        support = (maps[0] >= 0) & (maps[0] <= decoded_width-1) & (maps[1] >= 0) & (maps[1] <= decoded_height-1)
        profile = {
            'version': 'uav-pinhole-1024-v1', 'max_edge': max_edge,
            'width': width, 'height': height, 'calibration': calibration,
            'pixel_centers': 'half_integer_work', 'jpeg_decode_reduction': reduction,
        }
        profile_sha = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
        for index, rgb in enumerate(images):
            if rgb.name not in metadata or rgb.stem not in lidar_files:
                raise ValueError(f'Missing camera or LiDAR for {sequence}/{rgb.name}')
            info = metadata[rgb.name]
            if (info['Width'], info['Height']) != (native_width, native_height):
                raise ValueError(f'UAVScenes dimensions change within {sequence}')
            lidar, lidar_time = lidar_files[rgb.stem]
            frame_key = rgb.stem
            work_image = project / 'datasets/work/UAVScenes' / sequence / (frame_key + '.jpg')
            reference = project / 'datasets/processed/UAVScenes' / sequence / 'sparse_z' / (frame_key + '.npz')
            reusable = False
            if work_image.is_file() and reference.is_file():
                try:
                    with np.load(reference, allow_pickle=False) as cached:
                        reusable = str(cached['profile_sha256']) == profile_sha and int(cached['source_lidar_bytes']) == lidar.stat().st_size and int(cached['source_rgb_bytes']) == rgb.stat().st_size
                except (OSError, ValueError, KeyError):
                    reusable = False
            if not reusable:
                flag = cv2.IMREAD_REDUCED_COLOR_2 if reduction == 2 else cv2.IMREAD_COLOR
                image = cv2.imread(str(rgb), flag)
                if image is None or image.shape[:2] != (decoded_height, decoded_width):
                    raise ValueError(f'Invalid UAVScenes JPEG {rgb}')
                work = cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                work_image.parent.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode('.jpg', work, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise OSError(f'Could not encode {work_image}')
                temporary = work_image.with_suffix('.jpg.tmp')
                temporary.write_bytes(encoded.tobytes())
                os.replace(temporary, work_image)
                points = np.loadtxt(lidar, dtype=np.float32, ndmin=2)
                if points.shape[1] < 3:
                    raise ValueError(f'LiDAR XYZ missing in {lidar}')
                u, v, z = _sparse_projection(points, calibration, work_K, (height, width), support)
                _atomic_npz(reference, u=u, v=v, z_m=z, shape=np.array([height, width], np.int32),
                            profile_sha256=np.array(profile_sha), source_rgb_bytes=np.array(rgb.stat().st_size),
                            source_lidar_bytes=np.array(lidar.stat().st_size))
            pose = np.asarray(info['T4x4'], dtype=np.float64)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError(f'Invalid UAVScenes pose {sequence}/{frame_key}')
            records.append({
                'target_id': f'UAVScenes/{sequence}/{frame_key}', 'frame_key': frame_key,
                'dataset': 'UAVScenes', 'sequence': sequence, 'site': site,
                'order': index, 'timestamp_s': float(frame_key),
                'rgb_path': path_text(project, work_image), 'rgb_native_path': path_text(project, rgb),
                'width': width, 'height': height, 'width_native': native_width, 'height_native': native_height,
                'K': work_K.tolist(), 'K_native': raw_K_cv.tolist(), 'T_wc': pose.tolist(),
                'native_pixel_center_offset': 0.0, 'work_pixel_center_offset': 0.5,
                'image_transform': {'operation': 'raw_lens_undistortion_and_resize',
                                    'raw_distortion': distortion.tolist(), 'work_distortion': [0,0,0,0,0],
                                    'jpeg_decode_reduction': reduction, 'profile_sha256': profile_sha,
                                    'resampling': 'OpenCV remap linear, JPEG quality95'},
                'pose_source': {'path': path_text(project, metadata_path), 'image_key': rgb.name,
                                'matrix': 'T4x4', 'direction': 'optical_camera_to_world', 'unit': 'm',
                                'map_intrinsics_original': info['P3x3'],
                                'verification': 'Exact equality to legacy camera-to-world records; raw RGB feature epipolar/cheirality check in four sites.'},
                'reference': {'format': 'uav_sparse_z_npz', 'path': path_text(project, reference),
                              'width': width, 'height': height, 'K': work_K.tolist(),
                              'native_type': 'optical_z_from_sensor_lidar', 'unit': 'm',
                              'sparse': True, 'lidar_path': path_text(project, lidar),
                              'lidar_timestamp_s': lidar_time, 'rgb_lidar_dt_s': float(frame_key)-lidar_time,
                              'calibration_path': path_text(project, calibration_path),
                              'calibration_key': 'HK_GNSS_calibration' if site == 'HKairport' else site+'_calibration',
                              'z_buffer': 'closest positive camera z per work pixel, no interpolation',
                              'pixel_center_offset': 0.5,
                              'provenance': 'https://github.com/sijieaaa/UAVScenes/blob/main/calibration_results.py'},
            })
            if time.time()-last > 20:
                print(f'UAVScenes {sequence} {index+1}/{len(images)} total={len(records)} elapsed_s={time.time()-start:.1f}', flush=True)
                last = time.time()
    return records


def load_depth(project: Path, record: dict):
    path = resolve_path(project, record['reference']['path'])
    with np.load(path, allow_pickle=False) as item:
        height, width = map(int, item['shape'])
        u, v, z = item['u'], item['v'], item['z_m']
    depth = np.zeros((height, width), np.float32)
    valid = np.isfinite(z) & (z > 0) & (u < width) & (v < height)
    depth[v[valid], u[valid]] = z[valid]
    return depth, depth > 0
