"""Mid-Air left-camera records and native float16 range decoding."""

from pathlib import Path

import cv2
import h5py
import numpy as np

from .common import path_text, prepare_rgb, resolve_path, scale_intrinsics


# Optical right/down/forward -> body forward/right/down. The FAQ's axis
# permutation contains a typo. This proper rotation follows the documented NED
# convention and is verified by depth/pose reprojection (see SYNTHETIC_REPORT).
OPTICAL_TO_BODY = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
PROVENANCE = {
    'specifications': 'https://midair.ulg.ac.be/tech_specs.html',
    'synchronization': 'https://midair.ulg.ac.be/data_organization.html',
    'range_definition': 'https://midair.ulg.ac.be/faq.html',
    'decoder': 'https://github.com/montefiore-institute/midair-dataset/blob/master/hdf5-depth_viewer.py',
}


def _rotation_wxyz(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or abs(norm - 1.) > 1e-3:
        raise ValueError(f'Invalid MidAir unit quaternion: {quaternion}')
    w, x, y, z = quaternion / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def _native_path(root, value):
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    path = root / str(value).replace('\\', '/')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def prepare(project: Path, raw_root: Path, max_edge: int = 1024) -> list[dict]:
    project, raw_root = Path(project), Path(raw_root)
    root = raw_root if (raw_root / 'sensor_records.hdf5').is_file() else raw_root / 'Kite_training' / 'sunny'
    records = []
    sensor_path = root / 'sensor_records.hdf5'
    with h5py.File(sensor_path, 'r') as database:
        for number in range(8):
            trajectory = f'trajectory_{number:04d}'
            sequence = f'Kite_training/sunny/{trajectory}'
            group = database[trajectory]
            cameras, truth = group['camera_data'], group['groundtruth']
            rgb_paths = cameras['color_left']
            count = len(rgb_paths)
            for modality in ('depth', 'normals', 'segmentation'):
                if len(cameras[modality]) != count:
                    raise ValueError(f'MidAir {sequence}: {modality} length differs from RGB')
            position_rate = float(truth['position'].attrs['sampling_frequency'])
            attitude_rate = float(truth['attitude'].attrs['sampling_frequency'])
            if position_rate != 100. or attitude_rate != position_rate:
                raise ValueError(f'MidAir {sequence}: unsupported ground-truth sampling rate')
            ordering = truth['attitude'].attrs['axis_ordering']
            if isinstance(ordering, bytes):
                ordering = ordering.decode('utf-8')
            if ordering != 'wxyz':
                raise ValueError(f'MidAir {sequence}: unsupported quaternion ordering {ordering}')
            positions = np.asarray(truth['position'])
            attitudes = np.asarray(truth['attitude'])
            if not np.isfinite(positions).all() or 4 * (count - 1) >= min(len(positions), len(attitudes)):
                raise ValueError(f'MidAir {sequence}: incomplete or nonfinite ground truth')
            # Camera offsets are official HDF5 metadata in the drone body frame.
            offset = np.asarray(rgb_paths.attrs['local_position'], dtype=np.float64)
            depth_offset = np.asarray(cameras['depth'].attrs['local_position'], dtype=np.float64)
            if offset.shape != (3,) or not np.isfinite(offset).all() or not np.array_equal(offset, depth_offset):
                raise ValueError(f'MidAir {sequence}: unsupported unaligned RGB/depth offsets')
            for index, value in enumerate(rgb_paths):
                rgb = _native_path(root, value)
                depth = _native_path(root, cameras['depth'][index])
                normals = _native_path(root, cameras['normals'][index])
                segmentation = _native_path(root, cameras['segmentation'][index])
                frame_key = rgb.stem
                image = prepare_rgb(project, rgb, project / 'datasets' / 'work' / 'MidAir' / sequence / f'{frame_key}.jpg', max_edge)
                width, height = image['width_native'], image['height_native']
                intrinsics = np.array([[width/2, 0., width/2], [0., height/2, height/2], [0., 0., 1.]])
                work_intrinsics = intrinsics.copy()
                work_intrinsics[:2, 2] += 0.5
                truth_index = 4 * index
                body_rotation = _rotation_wxyz(attitudes[truth_index])
                transform = np.eye(4)
                transform[:3, :3] = body_rotation @ OPTICAL_TO_BODY
                transform[:3, 3] = positions[truth_index] + body_rotation @ offset
                record = {
                    'target_id': f'MidAir/{sequence}/{frame_key}',
                    'frame_key': frame_key, 'dataset': 'MidAir',
                    'sequence': sequence, 'site': 'Kite_training/sunny',
                    'order': index, 'timestamp_s': index / 25., **image,
                    'native_pixel_center_offset': 0.0, 'work_pixel_center_offset': 0.5,
                    'K_native': intrinsics.tolist(),
                    'K': scale_intrinsics(work_intrinsics, (width, height), (image['width'], image['height'])).tolist(),
                    'T_wc': transform.tolist(),
                    'pose_source': {
                        'path': path_text(project, sensor_path),
                        'position_dataset': f'{trajectory}/groundtruth/position',
                        'attitude_dataset': f'{trajectory}/groundtruth/attitude',
                        'sample_index': truth_index, 'quaternion_order': 'wxyz',
                        'world_axes': 'NED, trajectory-local origin and initial yaw',
                        'camera_axes': 'right-down-forward',
                        'optical_to_body': OPTICAL_TO_BODY.tolist(),
                        'camera_body_offset_m': offset.tolist(),
                        'axis_verification': 'Documented NED axes and native depth reprojection; FAQ camera/body permutation corrected to a proper rotation. See SYNTHETIC_REPORT.md.',
                    },
                    'reference': {
                        'format': 'midair_float16_range_png', 'path': path_text(project, depth),
                        'width': width, 'height': height, 'K': intrinsics.tolist(),
                        'native_type': 'euclidean_range', 'unit': 'm',
                        'pixel_center_offset': 0.0,
                        'provenance': PROVENANCE,
                        'invalid_policy': 'nonfinite, nonpositive, or float16 saturation at 65504 m',
                        'normals_path': path_text(project, normals),
                        'normals_encoding': 'RGB=(body_y,-body_z,body_x)/2+0.5',
                        'segmentation_path': path_text(project, segmentation),
                    },
                }
                records.append(record)
    return records


def load_depth(project: Path, record: dict):
    reference = record['reference']
    path = resolve_path(project, reference['path'])
    encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if encoded is None:
        raise FileNotFoundError(path)
    expected_shape = (reference['height'], reference['width'])
    if encoded.dtype != np.uint16 or encoded.shape != expected_shape:
        raise ValueError(f'Invalid MidAir range PNG {path}: {encoded.dtype}, {encoded.shape}')
    distance = np.ascontiguousarray(encoded).view(np.float16).astype(np.float32)
    valid = np.isfinite(distance) & (distance > 0) & (distance < np.finfo(np.float16).max)
    intrinsics = np.asarray(reference['K'], dtype=np.float64)
    ys, xs = np.indices(distance.shape, dtype=np.float32)
    ray_norm = np.sqrt(((xs - intrinsics[0, 2]) / intrinsics[0, 0]) ** 2
                       + ((ys - intrinsics[1, 2]) / intrinsics[1, 1]) ** 2 + 1)
    z_m = distance / ray_norm
    return np.where(valid, z_m, 0).astype(np.float32), valid
