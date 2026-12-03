"""Resolve frozen cameras and prepare matched PSC/anchor inputs for the graph learners."""

from pathlib import Path

import numpy as np

from aerostr_graph_geometry_4090 import adjacency, source_geometry
from data import ARCHIVE, CONFIG, document, input_path, load_inputs, records, verify
from independent_source_geometry_4090 import bind_cameras, independent_source_geometry
from model import prepare
from teacher import valid_depth


def camera_index(frame_path, rows):
    needed = {tid for row in rows for tid in row["sources"]}
    cameras = {}
    for frame in records(frame_path):
        key = frame["target_id"]
        if key in needed:
            if key in cameras:
                raise ValueError(f"Repeated frozen camera: {key}")
            cameras[key] = {k: frame[k] for k in ("target_id", "dataset", "sequence", "order", "K", "T_wc",
                                                "width", "height", "work_pixel_center_offset")}
    if cameras.keys() != needed:
        raise ValueError("Frozen history cameras are incomplete")
    return cameras


def psc_for_window(metadata, source_ids):
    psc = metadata["psc"]
    by_id = {source["source_id"]: source for source in psc["sources"]}
    if len(by_id) != len(psc["sources"]) or not set(source_ids) <= by_id.keys():
        raise ValueError("PSC source-wise costs do not bind the selected history")
    scores = np.array([by_id[key]["log_scale"] for key in source_ids if by_id[key]["status"] == "qualified"])
    if not len(scores):
        return 1.0
    median = np.median(scores)
    if np.median(np.abs(scores - median)) > psc["settings"]["mad_max"]:
        return 1.0
    return float(np.exp(median))


def selection(prepared, tracks):
    ids = tracks["anchor_id"].astype(str)
    order = {key: i for i, key in enumerate(ids)}
    if len(order) != len(ids):
        raise ValueError("Repeated track identity in graph input")
    return np.asarray([order[str(key)] for key in prepared["track_id"]], dtype=np.intp)


def pack(rgb, base, tracks, observations, frame, history, dimensions, prepared=None):
    sample = prepare(rgb, base, tracks) if prepared is None else prepared
    if not sample["has_anchors"]:
        return sample, None
    selected = selection(sample, tracks)
    xyz = tracks["xyz_target"][selected]
    geometry = source_geometry(frame, history, xyz, observations[selected], tracks["track_inlier_mask"][selected])
    bundle = dict(
        xyz=xyz.astype(np.float32), anchor_z=xyz[:, 2].astype(np.float32),
        adjacency=adjacency(xyz, sample["uv"], CONFIG["neighbours"], dimensions=dimensions),
        quality=tracks["weights"][selected].astype(np.float32),
        source_geometry=geometry,
        **{key: sample[key] for key in ("uv", "track", "index", "prior", "geometry", "track_id")},
    )
    return sample, bundle


def write_tracks(uv, ids, xyz, weights, inliers, errors, angles):
    return dict(uv_px=uv, anchor_id=ids, xyz_target=xyz, z_m=xyz[:, 2], weights=weights,
                track_inlier_mask=inliers, reprojection_error_px=errors, ray_angle_deg=angles,
                budget_indices_512=np.arange(len(ids), dtype=np.intp))


def subset_reconstructions(frame, retained, columns, tracks, observation_uv):
    """Recreate observations after dropping sources instead of masking a full-window triangulation."""
    from external_models.anchors import triangulate_track

    kept = [frame, *retained]
    uv = observation_uv[:, columns]
    initial = tracks["track_inlier_mask"][:, columns]
    records = []
    for i in tracks["budget_indices_512"][:CONFIG["track_budget"]]:
        allowed = np.flatnonzero(initial[i])
        if len(allowed) < 2:
            continue
        result = triangulate_track([kept[j] for j in allowed], uv[i, allowed], np.ones(len(allowed)))
        if result is None:
            continue
        good = np.zeros(len(columns), dtype=bool)
        errors = np.zeros(len(columns), dtype=np.float64)
        angles = errors.copy()
        good[allowed] = result["inlier_mask"]
        errors[allowed] = result["reprojection_error_px"]
        angles[allowed] = result["ray_angle_deg"]
        records.append((i, result["xyz_target"], result["weight"], good, errors, angles))
    if not records:
        return None, None
    indexes, xyz, weights, inliers, errors, angles = (np.asarray(values) for values in zip(*records, strict=True))
    return (write_tracks(tracks["uv_px"][indexes], tracks["anchor_id"][indexes], xyz, weights, inliers, errors, angles),
            uv[indexes])


def independent_bundles(rgb, base, frame, history, retained_ids, common, anchor_path, anchor_sha):
    paired = independent_source_geometry(frame, history, common["track_id"], anchor_path,
                                         expected_sha256=anchor_sha)
    bundles = []
    for j, camera in enumerate(history):
        if camera["target_id"] not in retained_ids:
            continue
        valid = paired["valid"][:, j]
        if not valid.any():
            continue
        xyz = paired["xyz_target"][valid, j]
        xy = paired["observation_uv"][valid][:, [0, j + 1]]
        error = paired["reprojection_error_px"][valid, j]
        angle = paired["ray_angle_deg"][valid, j]
        angles = np.column_stack((np.zeros(len(angle)), angle))
        quality = np.square(np.sin(np.deg2rad(angle))) / (1 + np.square(error).mean(axis=1))
        attrs = write_tracks(xy[:, 0], paired["track_ids"][valid], xyz, quality,
                             np.ones(xy.shape[:2], dtype=bool), error, angles)
        _, bundle = pack(rgb, base, attrs, xy, frame, [camera], 3)
        if bundle is not None:
            bundles.append(bundle)
    return bundles


def frozen_anchor_path(row, root, derived, archive):
    value = row["anchor"]["path"]
    try:
        return input_path(root, derived, value)
    except FileNotFoundError:
        recorded = Path(value)
        if archive is None or not recorded.is_relative_to(ARCHIVE):
            raise
        return archive / recorded.relative_to(ARCHIVE)


def graph_sample(row, root, derived, cameras, variant, source_ids=None, *, archive=None):
    frame = row["frame"]
    ids = row["sources"]
    retained = ids if source_ids is None else list(source_ids)
    if retained != [key for key in ids if key in retained]:
        raise ValueError("Graph source windows must preserve the frozen ordering")
    if retained:
        path = frozen_anchor_path(row, root, derived, archive)
        expected = row["anchor"]["sha256"]
        verify(path, expected)
        inputs = dict(row, anchor=dict(row["anchor"], path=str(path.absolute())))
    else:
        inputs = dict(row, anchor=None)
    rgb, raw, tracks = load_inputs(inputs, root, derived)
    valid = valid_depth(raw)
    empty = dict(base=raw, psc_scale=1.0, raw_valid=valid, uv=np.empty((0, 2), np.float32), bundles=[])
    if not retained:
        return empty

    sidecar = path.with_suffix(".json")
    metadata = document(sidecar if sidecar.is_file() else path.resolve(strict=True).with_suffix(".json"))
    history = [cameras[key] for key in ids]
    bind_cameras(frame, history, metadata, expected)
    with np.load(path, allow_pickle=False) as payload:
        scale = float(payload["psc_scale"]) if retained == ids else psc_for_window(metadata, retained)
        observed = payload["track_observation_uv"]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("PSC initial scale must be finite and positive")
    base = raw * np.float32(scale)
    if not np.array_equal(valid_depth(base), valid) or not valid.any():
        raise ValueError("PSC changed the positive working grid")
    result = dict(empty, base=base, psc_scale=scale)
    if tracks is None:
        return result

    common = prepare(rgb, base, tracks)
    if not common["has_anchors"]:
        return result
    if variant == "graph-independent":
        bundles = independent_bundles(rgb, base, frame, history, retained, common, path, expected)
    else:
        chosen = [cameras[key] for key in retained]
        if retained != ids:
            columns = [0, *(ids.index(key) + 1 for key in retained)]
            tracks, observed = subset_reconstructions(frame, chosen, columns, tracks, observed)
            if tracks is None:
                return result
        _, graph = pack(rgb, base, tracks, observed, frame, chosen, 2 if variant == "graph-2d" else 3,
                        prepared=common if retained == ids else None)
        bundles = [] if graph is None else [graph]
    # Evaluation uses the frozen common anchors, including for the independent-source ablation.
    return dict(result, image=common["image"], grid=common["grid"], uv=common["uv"], bundles=bundles)
