"""UseGeo's published undistorted image/range pairs and metric OPK cameras.

The published range maps and their matching RGB are quarter-resolution rasters.
Their dimensions are rounded independently of the full-resolution raster extent.
The calibration therefore uses the documented 1/4 scale, not a ratio of rounded
image dimensions. Final image orientations already describe undistorted cameras.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .common import path_text, prepare_rgb, resolve_path, scale_intrinsics


_EXPECTED_COUNTS = {'Dataset-1': 224, 'Dataset-2': 327, 'Dataset-3': 277}
_EVALUATION_SOURCE = (
    'https://github.com/UseGeoEvaluation/DepthEstimationAnd3DReconstruction/'
    'blob/main/convert_range_maps_to_depth_maps.py'
)


def _read_orientations(path):
    """Read final OPALS image orientations, including undistorted calibration."""
    orientations = {}
    for line_number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.split()
        if len(fields) != 15:
            raise ValueError(f'{path}:{line_number}: expected image label and 14 parameters')
        label = fields[0]
        values = np.asarray(fields[1:], dtype=np.float64)
        if label in orientations or not np.isfinite(values).all():
            raise ValueError(f'{path}:{line_number}: duplicate label or nonfinite camera')
        focal, principal_x, principal_y_up = values[6:9]
        if focal <= 0 or principal_x <= 0 or principal_y_up >= 0:
            raise ValueError(f'{path}:{line_number}: invalid optical calibration')
        if np.any(values[9:] != 0):
            raise ValueError(f'{path}:{line_number}: distorted camera requires explicit undistortion')
        orientations[label] = values
    return orientations


def _camera_to_world(values):
    """OPALS Rx(omega) Ry(phi) Rz(kappa), then optical right/down/forward."""
    omega, phi, kappa = np.deg2rad(values[3:6])
    so, co = np.sin(omega), np.cos(omega)
    sp, cp = np.sin(phi), np.cos(phi)
    sk, ck = np.sin(kappa), np.cos(kappa)
    photogrammetric_rotation = np.array([
        [cp * ck, -cp * sk, sp],
        [co * sk + so * sp * ck, co * ck - so * sp * sk, -so * cp],
        [so * sk - co * sp * ck, so * ck + co * sp * sk, co * cp],
    ])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = photogrammetric_rotation @ np.diag([1.0, -1.0, -1.0])
    transform[:3, 3] = values[:3]
    return transform


def prepare(project: Path, raw_root: Path, max_edge: int = 1024) -> list[dict]:
    """Prepare all 828 released reference pairs, preserving their source identity."""
    project, raw_root = Path(project), Path(raw_root)
    if max_edge <= 0:
        raise ValueError('max_edge must be positive')
    records = []
    for sequence, expected_count in _EXPECTED_COUNTS.items():
        directory = raw_root / sequence
        orientation_path = directory / f'Image_orientations_dataset{sequence[-1]}.xyz'
        orientations = _read_orientations(orientation_path)
        rgb_directory = directory / 'Depth_resized' / 'undistorted_images'
        depth_directory = directory / 'Depth_resized' / 'depth_maps'
        rgb_labels = {p.name.removesuffix('_res.jpg') + '.jpg' for p in rgb_directory.glob('*_res.jpg')}
        depth_labels = {
            p.name.removesuffix('_depth_res.tiff') + '.jpg'
            for p in depth_directory.glob('*_depth_res.tiff')
        }
        if len(orientations) != expected_count or set(orientations) != rgb_labels or rgb_labels != depth_labels:
            raise ValueError(
                f'{sequence}: incomplete or mismatched release, expected {expected_count} pairs, '
                f'found cameras={len(orientations)}, rgb={len(rgb_labels)}, depth={len(depth_labels)}'
            )
        for order, (label, values) in enumerate(sorted(orientations.items())):
            frame_key = Path(label).stem
            rgb_path = rgb_directory / f'{frame_key}_res.jpg'
            depth_path = depth_directory / f'{frame_key}_depth_res.tiff'
            full_rgb_path = directory / 'Undistorted_images_full_res' / label
            with Image.open(full_rgb_path) as image:
                full_width, full_height = image.size
            with Image.open(rgb_path) as image:
                reference_size = image.size
            with Image.open(depth_path) as image:
                if image.size != reference_size or image.mode != 'F':
                    raise ValueError(f'{depth_path}: expected float32 range matching paired RGB')
            if reference_size != (1989, 1320):
                raise ValueError(f'{rgb_path}: unrecognized native reference resolution {reference_size}')
            focal, principal_x, principal_y_up = values[6:9]
            full_intrinsics = np.array([
                [focal, 0.0, principal_x],
                [0.0, focal, -principal_y_up],
                [0.0, 0.0, 1.0],
            ])
            native_intrinsics = full_intrinsics.copy()
            native_intrinsics[:2, :] *= 0.25
            rgb = prepare_rgb(
                project, rgb_path,
                project / 'datasets' / 'prepared' / 'UseGeo' / sequence / f'{frame_key}.jpg',
                max_edge,
            )
            work_intrinsics = native_intrinsics.copy()
            work_intrinsics[0, 2] += 0.5
            work_intrinsics[1, 2] += 0.5
            intrinsics = scale_intrinsics(
                work_intrinsics, reference_size, (rgb['width'], rgb['height'])
            )
            correction_path = directory / 'Depth_resized' / f'correction_area_{sequence[-1]}.tiff'
            record = {
                'target_id': f'UseGeo/{sequence}/{frame_key}',
                'frame_key': frame_key,
                'dataset': 'UseGeo',
                'sequence': sequence,
                'site': sequence,
                'order': order,
                'timestamp_s': None,
                **rgb,
                'K': intrinsics.tolist(),
                'K_native': native_intrinsics.tolist(),
                'native_pixel_center_offset': 0.0,
                'work_pixel_center_offset': 0.5,
                'T_wc': _camera_to_world(values).tolist(),
                'pose_source': path_text(project, orientation_path),
                'pose_convention': 'T_wc maps optical right-down-forward to published metric Easting-Northing-Elevation',
                'world_crs': 'published projected metric coordinates, EPSG and vertical datum unspecified',
                'pose_provenance': {
                    'label': label,
                    'omega_phi_kappa_deg': values[3:6].tolist(),
                    'rotation': 'Rx(omega) @ Ry(phi) @ Rz(kappa) @ diag(1,-1,-1)',
                    'convention_source': 'Dataset-3/Camera_Inputs/metaShape2stripAdjust.py, omfika and exportEORs',
                    'confidence': 'published final camera values, OPK convention verified from supplied exporter',
                },
                'rgb_full_resolution_path': path_text(project, full_rgb_path),
                'width_full_resolution': full_width,
                'height_full_resolution': full_height,
                'K_full_resolution': full_intrinsics.tolist(),
                'reference': {
                    'format': 'tiff_float32_range',
                    'path': path_text(project, depth_path),
                    'width': reference_size[0],
                    'height': reference_size[1],
                    'K': native_intrinsics.tolist(),
                    'native_type': 'euclidean_range',
                    'storage_dtype': 'float32',
                    'unit': 'm',
                    'provenance': _EVALUATION_SOURCE,
                    'calibration_source': path_text(project, orientation_path),
                    'calibration_parameters_full': {
                        'c': float(focal), 'x0': float(principal_x), 'y0': float(principal_y_up),
                    },
                    'full_to_reference_scale': [0.25, 0.25],
                    'calibration_confidence': 'per-block published undistorted calibration and documented quarter scale',
                    'pixel_convention': 'integer raster coordinates as in official range conversion, published principal point divided by four',
                    'native_pixel_center_offset': 0.0,
                    'calibration_caveat': 'source does not specify subpixel raster origin, rounded image extents do not define scale',
                    'validity': 'finite positive range, correction_area is preserved as ancillary metadata',
                    'correction_area_path': path_text(project, correction_path) if correction_path.is_file() else None,
                },
            }
            records.append(record)
    return records


def load_depth(project: Path, record: dict):
    """Decode original float32 Euclidean range and return native optical z metres."""
    reference = record['reference']
    path = resolve_path(project, reference['path'])
    ranges = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if ranges is None:
        raise OSError(f'Could not decode UseGeo range map {path}')
    expected_shape = (reference['height'], reference['width'])
    if ranges.dtype != np.float32 or ranges.shape != expected_shape:
        raise ValueError(f'{path}: expected float32 {expected_shape}, got {ranges.dtype} {ranges.shape}')
    intrinsics = np.asarray(reference['K'], dtype=np.float64)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or np.any(np.diag(intrinsics) <= 0):
        raise ValueError(f'{path}: invalid native reference calibration')
    if not np.array_equal(intrinsics[2], [0, 0, 1]) or intrinsics[0, 1] != 0 or intrinsics[1, 0] != 0:
        raise ValueError(f'{path}: expected published zero-skew pinhole calibration')
    height, width = ranges.shape
    ray_x = (np.arange(width, dtype=np.float64) - intrinsics[0, 2]) / intrinsics[0, 0]
    ray_y = (np.arange(height, dtype=np.float64) - intrinsics[1, 2]) / intrinsics[1, 1]
    ray_norm = np.sqrt(1.0 + ray_x[None, :] ** 2 + ray_y[:, None] ** 2)
    valid = np.isfinite(ranges) & (ranges > 0)
    depth = np.zeros(ranges.shape, dtype=np.float32)
    np.divide(ranges, ray_norm, out=depth, where=valid)
    valid &= np.isfinite(depth) & (depth > 0)
    depth[~valid] = 0
    return depth, valid
