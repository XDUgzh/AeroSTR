"""Reconstruct E05 independent target/source geometry on an exact frozen track roster."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from data import document


REPROJECTION_PX = 2.0
MIN_RAY_ANGLE_DEG = 1.0
MIN_BASELINE_M = 1e-9
CAMERA_FIELDS = ("K", "T_wc", "width", "height", "work_pixel_center_offset")


def bind_cameras(target, history, metadata, payload_sha256):
    cameras = [target, *history]
    ids = tuple(record["target_id"] for record in cameras)
    if (len(history) > 3 or len(set(ids)) != len(ids)
            or any(record["dataset"] != target["dataset"] or record["sequence"] != target["sequence"]
                   or record["order"] >= target["order"] for record in history)):
        raise ValueError("Expected distinct earlier cameras in the frozen target sequence")
    identity = metadata["input_identity"]
    if (metadata["payload_sha256"] != payload_sha256 or metadata["test_reference_used"] is not False
            or metadata["target_id"] != ids[0] or identity["target_id"] != ids[0]
            or identity["source_ids"] != list(ids[1:]) or metadata["geometry"]["view_ids"] != list(ids)
            or [item["frame_id"] for item in identity["cameras"]] != list(ids)):
        raise ValueError("Anchor payload or ordered camera window differs from the frozen sidecar")
    intrinsics, poses = [], []
    for record, stored in zip(cameras, identity["cameras"], strict=True):
        if any(not np.array_equal(record[key], stored[key]) for key in CAMERA_FIELDS):
            raise ValueError(f"Frozen camera differs for {record['target_id']}")
        k = np.asarray(record["K"], dtype=np.float64)
        t = np.asarray(record["T_wc"], dtype=np.float64)
        if (k.shape != (3, 3) or t.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(t).all()
                or min(record["width"], record["height"]) <= 0 or record["work_pixel_center_offset"] != .5
                or min(k[0, 0], k[1, 1]) <= 0 or not np.array_equal(k[2], [0, 0, 1])
                or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5, rtol=0)
                or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5, rtol=0)):
            raise ValueError(f"Invalid frozen pinhole camera {record['target_id']}")
        intrinsics.append(k)
        poses.append(t)
    return ids, intrinsics, poses


def select_observations(raw, selected_track_ids, cameras, expected_count):
    with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
        ids = payload["anchor_id"]
        target_uv = payload["uv_px"]
        uv = payload["track_observation_uv"]
        inliers = payload["track_inlier_mask"]
    selection = np.asarray(selected_track_ids)
    if ids.shape != (expected_count,) or ids.dtype.kind not in "US":
        raise ValueError("Invalid cached track ID vector")
    if selection.ndim != 1 or (selection.size and selection.dtype.kind not in "US"):
        raise ValueError("Expected an ordered vector of selected track IDs")
    ids, selection = ids.astype(str), selection.astype(str)
    lookup = {key: index for index, key in enumerate(ids)}
    if ("" in lookup or len(lookup) != len(ids) or len(set(selection)) != len(selection)
            or any(key not in lookup for key in selection)):
        raise ValueError("Unknown, empty or repeated track ID in the shared selection or payload")
    views = len(cameras)
    if (uv.ndim != 3 or uv.shape[0] != len(ids) or uv.shape[2] != 2 or not views <= uv.shape[1] <= 4
            or uv.dtype.kind != "f" or inliers.shape != uv.shape[:2] or inliers.dtype != np.bool_
            or not np.array_equal(uv[:, 0], target_uv) or not inliers[:, 0].all()
            or inliers[:, views:].any() or not np.isnan(uv[:, views:]).all()):
        raise ValueError("Cached observations or inlier columns differ from the frozen camera layout")
    rows = np.array([lookup[key] for key in selection], dtype=np.intp)
    uv, inliers = uv[rows, :views], inliers[rows, :views]
    present = np.isfinite(uv).all(axis=-1)
    if np.any(~present & ~np.isnan(uv).all(axis=-1)) or np.any(inliers & ~present):
        raise ValueError("Frozen inliers require complete finite observations; missing observations use two NaNs")
    for column, record in enumerate(cameras):
        points = uv[inliers[:, column], column]
        if np.any(points < 0) or np.any(points >= [record["width"], record["height"]]):
            raise ValueError(f"Frozen inlier observation lies outside the work grid: {record['target_id']}")
    return selection, uv, inliers, present


def unit_world_rays(k, pose, observations):
    rays = np.linalg.solve(k, np.column_stack((observations, np.ones(len(observations)))).T).T
    rays = rays @ pose[:3, :3].T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def independent_source_geometry(target, history, selected_track_ids, npz_path, *, expected_sha256, sidecar_path=None):
    """Return track-major arrays on exactly the supplied shared selection and ordered history.

    Initialize the project tools path with data.use_project_tools(root) before
    calling. The canonical triangulator receives unit-confidence target/source
    pairs drawn only from the cached inlier mask. For N tracks and S sources,
    observation_uv and frozen_inliers include the target as column zero.
    observation_support is the immutable (N, S) eligibility mask; valid marks
    the pairs admitting a reconstruction. XYZ arrays are (N, S, 3) in metres
    in the respective camera frames. Errors are (N, S, 2) in target/source
    pixel order. Geometry and errors are NaN for invalid cells.
    common_valid describes the intersection over history columns, with an empty
    intersection for a zero-source window. The track hash covers the selection,
    payload and window, independently of which pairs triangulate successfully.
    """
    history = tuple(history)
    path = Path(npz_path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"Frozen anchor payload SHA-256 differs: {path}")
    if sidecar_path is None:
        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.is_file():
            sidecar_path = path.resolve(strict=True).with_suffix(".json")
    metadata = document(Path(sidecar_path))
    view_ids, intrinsics, poses = bind_cameras(target, history, metadata, expected_sha256)
    ids, uv, inliers, present = select_observations(raw, selected_track_ids, [target, *history],
                                                    metadata["geometry"]["accepted_track_count"])
    support = inliers[:, :1] & inliers[:, 1:]
    pair_shape = support.shape
    valid = np.zeros(pair_shape, dtype=bool)
    xyz_target = np.full((*pair_shape, 3), np.nan)
    xyz_source = np.full_like(xyz_target, np.nan)
    errors = np.full((*pair_shape, 2), np.nan)
    angles = np.full(pair_shape, np.nan)
    status = np.full(pair_shape, "missing_observation", dtype="U24")
    status[present[:, 1:]] = "frozen_outlier"
    status[support] = "triangulation_rejected"

    if support.any():
        from external_models.anchors import triangulate_track

        confidence = np.ones(2, dtype=np.float64)
        for j, source in enumerate(history):
            rows = np.flatnonzero(support[:, j])
            if not len(rows):
                continue
            column = j + 1
            if np.linalg.norm(poses[0][:3, 3] - poses[column][:3, 3]) <= MIN_BASELINE_M:
                status[rows, j] = "degenerate_camera_pair"
                continue
            a = unit_world_rays(intrinsics[0], poses[0], uv[rows, 0])
            b = unit_world_rays(intrinsics[column], poses[column], uv[rows, column])
            nonparallel = np.linalg.norm(np.cross(a, b), axis=1) > 1e-9
            status[rows[~nonparallel], j] = "degenerate_ray_pair"
            relative = np.linalg.solve(poses[column], poses[0])
            for i in rows[nonparallel]:
                pair = triangulate_track([target, source], uv[i, [0, column]], confidence,
                                         reprojection_px=REPROJECTION_PX, min_ray_angle_deg=MIN_RAY_ANGLE_DEG)
                if pair is None:
                    continue
                point = pair["xyz_target"]
                source_point = relative[:3, :3] @ point + relative[:3, 3]
                angle = pair["ray_angle_deg"][1]
                error = pair["reprojection_error_px"]
                if (not pair["inlier_mask"].all() or not np.isfinite(point).all()
                        or not np.isfinite(source_point).all() or min(point[2], source_point[2]) <= 0
                        or not np.isfinite(error).all() or (error > REPROJECTION_PX).any()
                        or not np.isfinite(angle)):
                    continue
                if min(angle, 180 - angle) < MIN_RAY_ANGLE_DEG:
                    status[i, j] = "degenerate_ray_pair"
                    continue
                xyz_target[i, j], xyz_source[i, j] = point, source_point
                errors[i, j], angles[i, j] = error, angle
                valid[i, j] = True
                status[i, j] = "valid"

    identity = dict(view_ids=view_ids, track_ids=ids.tolist(), payload_sha256=expected_sha256,
                    cameras=metadata["input_identity"]["cameras"])
    identity_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(target_id=view_ids[0], source_ids=view_ids[1:], track_ids=ids,
                track_identity_sha256=identity_sha256, observation_uv=uv, frozen_inliers=inliers,
                observation_support=support, valid=valid, status=status, xyz_target=xyz_target, xyz_source=xyz_source,
                reprojection_error_px=errors, ray_angle_deg=angles,
                common_valid=valid.all(axis=1) if history else np.zeros(len(ids), dtype=bool))
