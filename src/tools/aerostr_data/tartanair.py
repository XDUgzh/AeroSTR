"""TartanAir V2 lcam_front records, optical poses and lossless depth PNGs."""

from pathlib import Path

import cv2
import numpy as np

from .common import path_text, prepare_rgb, resolve_path, scale_intrinsics


OPTICAL_TO_NED = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
INTRINSICS = np.array([[320., 0., 320.], [0., 320., 320.], [0., 0., 1.]])
ENVIRONMENTS = ('AbandonedFactory', 'CastleFortress', 'Gascola', 'ModernCityDowntown', 'ModularNeighborhood')
TRAJECTORIES = ('P002', 'P003', 'P006')
PROVENANCE = {
    'modalities': 'https://tartanair.org/modalities.html',
    'depth_and_pose_geometry': 'https://github.com/castacks/tartanairpy/blob/main/examples/accumulate_pointcloud.py',
}


def _rotation_xyzw(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or abs(norm - 1.) > 1e-3:
        raise ValueError(f'Invalid TartanAir unit quaternion: {quaternion}')
    x, y, z, w = quaternion / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def prepare(project: Path, raw_root: Path, max_edge: int = 1024) -> list[dict]:
    project, raw_root = Path(project), Path(raw_root)
    records = []
    for environment in ENVIRONMENTS:
        for trajectory in TRAJECTORIES:
            sequence = f'{environment}/Data_easy/{trajectory}'
            root = raw_root / sequence
            pose_path = root / 'pose_lcam_front.txt'
            poses = np.loadtxt(pose_path, dtype=np.float64, ndmin=2)
            rgb_paths = sorted((root / 'image_lcam_front').glob('*_lcam_front.png'))
            depth_paths = sorted((root / 'depth_lcam_front').glob('*_lcam_front_depth.png'))
            if poses.shape != (len(rgb_paths), 7) or len(depth_paths) != len(rgb_paths) or not rgb_paths:
                raise ValueError(f'TartanAir {sequence}: RGB/depth/pose counts disagree')
            if not np.isfinite(poses).all():
                raise ValueError(f'TartanAir {sequence}: nonfinite pose')
            for index, (rgb, depth, pose) in enumerate(zip(rgb_paths, depth_paths, poses)):
                frame_key = rgb.name.removesuffix('_lcam_front.png')
                if frame_key != f'{index:06d}' or depth.name != f'{frame_key}_lcam_front_depth.png':
                    raise ValueError(f'TartanAir {sequence}: missing or misaligned frame at {index}')
                image = prepare_rgb(project, rgb, project / 'datasets' / 'work' / 'TartanAir' / sequence / f'{frame_key}.jpg', max_edge)
                if (image['width_native'], image['height_native']) != (640, 640):
                    raise ValueError(f'TartanAir {sequence}: expected native 640x640 camera')
                transform = np.eye(4)
                transform[:3, :3] = _rotation_xyzw(pose[3:]) @ OPTICAL_TO_NED
                # This file contains each camera's own position. Its stereo
                # baseline is already included in that pose.
                transform[:3, 3] = pose[:3]
                records.append({
                    'target_id': f'TartanAir/{sequence}/{frame_key}',
                    'frame_key': frame_key, 'dataset': 'TartanAir',
                    'sequence': sequence, 'site': environment,
                    'order': index, 'timestamp_s': index / 10., **image,
                    'native_pixel_center_offset': 0.5, 'work_pixel_center_offset': 0.5,
                    'K_native': INTRINSICS.tolist(),
                    'K': scale_intrinsics(INTRINSICS, (640, 640), (image['width'], image['height'])).tolist(),
                    'T_wc': transform.tolist(),
                    'pose_source': {
                        'path': path_text(project, pose_path), 'row_index': index,
                        'quaternion_order': 'xyzw', 'world_axes': 'NED',
                        'native_camera_axes': 'forward-right-down',
                        'camera_axes': 'right-down-forward',
                        'optical_to_native_camera': OPTICAL_TO_NED.tolist(),
                        'axis_verification': 'Official accumulate_pointcloud.py maps optical points into NED as [z,x,y] and applies xyzw camera-to-world pose. See SYNTHETIC_REPORT.md.',
                    },
                    'reference': {
                        'format': 'tartanair_float32_depth_png', 'path': path_text(project, depth),
                        'width': 640, 'height': 640, 'K': INTRINSICS.tolist(),
                        'native_type': 'optical_z', 'unit': 'm',
                        'provenance': PROVENANCE,
                        'invalid_policy': 'nonfinite or nonpositive; native large sky values retained',
                        'pixel_center_offset': 0.5,
                    },
                })
    return records


def load_depth(project: Path, record: dict):
    reference = record['reference']
    path = resolve_path(project, reference['path'])
    encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if encoded is None:
        raise FileNotFoundError(path)
    expected_shape = (reference['height'], reference['width'], 4)
    if encoded.dtype != np.uint8 or encoded.shape != expected_shape:
        raise ValueError(f'Invalid TartanAir depth PNG {path}: {encoded.dtype}, {encoded.shape}')
    # Byte order is OpenCV's unchanged BGRA memory order, as in the official
    # decoder. Converting this array to RGBA before viewing corrupts the floats.
    z_m = np.ascontiguousarray(encoded).view('<f4').squeeze(axis=-1)
    valid = np.isfinite(z_m) & (z_m > 0)
    return np.where(valid, z_m, 0).astype(np.float32), valid
