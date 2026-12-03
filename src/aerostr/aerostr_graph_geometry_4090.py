"""Build graph neighbours and fixed historical reprojection supervision for AeroSTR."""

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F


def adjacency(xyz, uv, neighbours, dimensions):
    xyz, uv = np.asarray(xyz), np.asarray(uv)
    n = len(xyz)
    if (xyz.shape != (n, 3) or uv.shape != (n, 2) or not np.isfinite(xyz).all()
            or not np.isfinite(uv).all() or dimensions not in (2, 3) or neighbours < 1):
        raise ValueError("Expected matching finite 2D and 3D anchor coordinates")
    k = min(neighbours, max(0, n - 1))
    if not k:
        return np.empty((n, 0), dtype=np.int64)
    positions = xyz if dimensions == 3 else uv
    distance, index = cKDTree(positions).query(positions, k=k + 1, workers=1)
    # Keep the same anchor IDs for both graph topologies and exclude self even on ties.
    order = np.lexsort((index, distance), axis=1)
    index = np.take_along_axis(index, order, axis=1)
    pairs = [row[row != i][:k] for i, row in enumerate(index)]
    return np.stack(pairs)


def source_geometry(frame, history, xyz, observations, inliers):
    n, views = len(xyz), 1 + len(history)
    xyz = np.asarray(xyz, dtype=np.float64)
    observations = np.asarray(observations, dtype=np.float64)
    inliers = np.asarray(inliers, dtype=bool)
    if (views > 4 or xyz.shape != (n, 3) or not np.isfinite(xyz).all() or (xyz[:, 2] <= 0).any()
            or observations.ndim != 3 or observations.shape[0] != n or observations.shape[2] != 2
            or inliers.shape != observations.shape[:2] or not views <= inliers.shape[1] <= 4
            or inliers[:, views:].any() or not inliers[:, 0].all()
            or not np.isfinite(observations[inliers]).all()):
        raise ValueError("Frozen tracks do not match the target and its history")
    if any(source["dataset"] != frame["dataset"] or source["sequence"] != frame["sequence"]
           or source["order"] >= frame["order"] for source in history):
        raise ValueError("Graph observations require earlier cameras from the same sequence")

    target_pose = np.asarray(frame["T_wc"], dtype=np.float64).reshape(4, 4)
    target_k = np.asarray(frame["K"], dtype=np.float64).reshape(3, 3)
    relative = np.array([np.linalg.solve(np.asarray(s["T_wc"], dtype=np.float64).reshape(4, 4), target_pose)
                         for s in history], dtype=np.float64).reshape(-1, 4, 4)
    intrinsics = np.array([s["K"] for s in history], dtype=np.float64).reshape(-1, 3, 3)
    if not all(np.isfinite(a).all() for a in (target_pose, target_k, relative, intrinsics)):
        raise ValueError("Graph cameras must be finite")
    observed_target = np.column_stack((observations[:, 0], np.ones(n)))
    rays = np.linalg.solve(target_k, observed_target.T).T
    if not np.isfinite(rays).all() or (np.abs(rays[:, 2]) < 1e-12).any():
        raise ValueError("Invalid target ray for optical-axis depth")
    known = inliers[:, 1:views]
    xy = np.where(known[..., None], observations[:, 1:views], 0.0)
    return dict(target_rays=rays / rays[:, 2:3], relative_pose=relative[:, :3], source_k=intrinsics,
                observed_uv=xy, inliers=known)


def source_reprojection_loss(optical_depth, geometry):
    """Supervise positive historical observations without a learned mask."""
    valid = torch.as_tensor(geometry["inliers"], dtype=torch.bool, device=optical_depth.device)
    if valid.ndim != 2 or optical_depth.shape != valid.shape[:1]:
        raise ValueError("Cross-view loss expects one target optical depth per track")
    if not valid.any():
        return optical_depth.sum() * 0
    tensors = {key: torch.as_tensor(geometry[key], device=optical_depth.device, dtype=optical_depth.dtype)
               for key in ("target_rays", "relative_pose", "source_k", "observed_uv")}
    target = tensors["target_rays"] * optical_depth[:, None]
    poses = tensors["relative_pose"]
    source = torch.einsum("vij,nj->nvi", poses[:, :, :3], target) + poses[None, :, :, 3]
    homogeneous = torch.einsum("vij,nvj->nvi", tensors["source_k"], source)[valid]
    xy = homogeneous[:, :2] / homogeneous[:, 2:].clamp_min(0.05)
    error = F.smooth_l1_loss(xy, tensors["observed_uv"][valid], beta=0.5)
    behind = F.relu(0.05 - source[:, :, 2][valid]).mean()
    return error + behind
