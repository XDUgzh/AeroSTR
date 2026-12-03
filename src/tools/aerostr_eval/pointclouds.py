"""E02 independent UseGeo LiDAR projection and E18 calibrated world clouds.

The frozen defaults use original calibration, metric scale, half-integer work
pixels, 0.1 m world voxels and GT-only support. LAS coordinates include their
header scales and offsets. Neither camera nor cloud alignment is fitted.
"""

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from urllib.parse import quote

import cv2
import numpy as np
import scipy
from scipy.spatial import cKDTree

from aerostr_data.common import resolve_path, write_json
from aerostr_data.dataset import load_reference
from run_unidepth import frame_paths, score_depth, sha256


PROTOCOL = {
    "version": "aerostr-e02-e18-20261110-v1",
    "voxel_size_m": 0.1,
    "thresholds_m": [0.2, 0.5, 1.0],
    "world_voxel_origin_m": [0.0, 0.0, 0.0],
    "reference_z_min_exclusive_m": 0.1,
    "reference_z_max_exclusive_m": 200.0,
    "pixel_stride": 4,
    "pixel_stride_origin_uv": [0, 0],
    "las_reference_sampling": "first original LAS point in each 0.1m world voxel, in source record order",
    "las_xy_tile_m": 64.0,
    "stream_chunk_points": 500000,
    "disk_hash_buckets": 256,
    "maximum_bucket_points": 4000000,
    "normal_neighbors": 20,
    "normal_min_neighbors": 8,
    "normal_radius_m": 1.0,
    "normal_max_surface_variation": 0.02,
    "normal_min_second_eigenvalue_m2": 1e-5,
    "render_size_wh": [900, 900],
    "render_error_max_m": 1.0,
    "render_max_points": 400000,
    "support": "union of fixed stride-4 camera pixels with verifiable GT optical z, no hole fill or support dilation",
    "alignment": "given optical right-down-forward K/T_wc only, no scale or rigid registration",
    "invalid_prediction_policy": "any invalid prediction on sampled reference support invalidates scene metrics",
    "percentile_definition": "pooled bidirectional nearest-neighbor distances, linear percentile",
    "configuration_selection": "protocol defaults frozen before scoring, no evaluation-error tuning",
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def records(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_npy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def safe_path(*parts):
    return Path(*(quote(str(part), safe="-_.") for part in parts))


def camera(record):
    K = np.asarray(record["K"], dtype=np.float64)
    T = np.asarray(record["T_wc"], dtype=np.float64)
    if K.shape != (3, 3) or T.shape != (4, 4) or not np.isfinite(K).all() or not np.isfinite(T).all():
        raise ValueError(f"Invalid camera for {record['target_id']}")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("Expected positive pinhole intrinsics")
    rotation = T[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError("T_wc must contain a proper optical-camera-to-world rotation")
    if not np.allclose(T[3], [0, 0, 0, 1]) or record.get("work_pixel_center_offset", 0.5) != 0.5:
        raise ValueError("Expected a homogeneous T_wc and half-integer work pixel centers")
    return K, T


def unproject(depth, valid, record):
    K, T = camera(record)
    ys, xs = np.nonzero(valid)
    rays = np.column_stack([xs + 0.5, ys + 0.5, np.ones(len(xs))]) @ np.linalg.inv(K).T
    points = rays * np.asarray(depth[ys, xs], dtype=np.float64)[:, None]
    return points @ T[:3, :3].T + T[:3, 3]


def las_header(path):
    """Read uncompressed LAS 1.0-1.4 headers, including extended counts."""
    path = Path(path)
    with path.open("rb") as stream:
        data = stream.read(375)
    if len(data) < 227 or data[:4] != b"LASF":
        raise ValueError(f"Invalid LAS header in {path}")
    major, minor = data[24], data[25]
    point_format = data[104]
    if point_format & 0xC0:
        raise ValueError("Compressed LAZ needs decompression to LAS before this native streaming reader")
    if major != 1 or minor > 4 or point_format > 10:
        raise ValueError(f"Unsupported LAS version/point format in {path}")
    offset = struct.unpack_from("<I", data, 96)[0]
    length = struct.unpack_from("<H", data, 105)[0]
    count = struct.unpack_from("<I", data, 107)[0]
    if minor == 4 and len(data) >= 255:
        count = struct.unpack_from("<Q", data, 247)[0] or count
    scales = np.array(struct.unpack_from("<3d", data, 131))
    offsets = np.array(struct.unpack_from("<3d", data, 155))
    if length < 12 or count <= 0 or offset + length * count > path.stat().st_size:
        raise ValueError(f"Truncated/invalid LAS point records in {path}")
    if not np.isfinite(scales).all() or not np.isfinite(offsets).all() or (scales <= 0).any():
        raise ValueError("LAS scales and offsets must be finite, scales positive")
    bounds = struct.unpack_from("<6d", data, 179)
    return {"version": f"{major}.{minor}", "point_format": point_format,
            "point_data_offset": offset, "point_record_bytes": length, "point_count": count,
            "scales": scales.tolist(), "offsets": offsets.tolist(),
            "bounds_max_min_xyz": list(bounds), "bytes": path.stat().st_size}


def iter_las_xyz(path, header=None):
    header = header or las_header(path)
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": ["<i4"] * 3,
                      "offsets": [0, 4, 8], "itemsize": header["point_record_bytes"]})
    scales, offsets = np.asarray(header["scales"]), np.asarray(header["offsets"])
    remaining = header["point_count"]
    with Path(path).open("rb") as stream:
        stream.seek(header["point_data_offset"])
        while remaining:
            count = min(PROTOCOL["stream_chunk_points"], remaining)
            block = np.fromfile(stream, dtype=dtype, count=count)
            if len(block) != count:
                raise OSError("LAS changed or became truncated during reading")
            xyz = np.column_stack([block["x"], block["y"], block["z"]]).astype(np.float64)
            yield xyz * scales + offsets
            remaining -= count


def voxel_keys(points):
    return np.floor(np.asarray(points, dtype=np.float64) / PROTOCOL["voxel_size_m"]).astype(np.int64)


def unique_first(points):
    if not len(points):
        return points
    _, index = np.unique(voxel_keys(points), axis=0, return_index=True)
    return points[np.sort(index)]


def bucket_ids(keys):
    # Unsigned arithmetic deliberately wraps. Stable across platforms and runs.
    keys = np.asarray(keys, dtype=np.uint64)
    value = (keys[:, 0] * np.uint64(73856093)) ^ (keys[:, 1] * np.uint64(19349663)) ^ (keys[:, 2] * np.uint64(83492791))
    return (value % np.uint64(PROTOCOL["disk_hash_buckets"])).astype(np.int16)


def append_partitioned(directory, points, streams=None):
    """Partition world points into stable disk buckets without dropping samples."""
    if not len(points):
        return
    points = np.asarray(points, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite world points")
    buckets = bucket_ids(voxel_keys(points))
    order = np.argsort(buckets, kind="stable")
    ordered = buckets[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1, len(order)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        path = Path(directory) / f"{int(ordered[start]):03d}.bin"
        if streams is None:
            with path.open("ab") as stream:
                points[order[start:end]].astype("<f8").tofile(stream)
        else:
            if path not in streams:
                streams[path] = path.open("ab")
            points[order[start:end]].astype("<f8").tofile(streams[path])


def load_bucket(path):
    count = Path(path).stat().st_size // 24
    if count > PROTOCOL["maximum_bucket_points"]:
        raise MemoryError(f"Bucket {path} contains {count} points, exceeds frozen bounded-memory limit")
    return np.fromfile(path, dtype="<f8").reshape(-1, 3)


def source_signature(path):
    status = Path(path).stat()
    return {"path": str(Path(path).resolve()), "bytes": status.st_size, "mtime_ns": status.st_mtime_ns}


class LasTiles:
    """A once-built, disk-backed fixed voxel sample with small XY tile reads."""

    def __init__(self, path, cache):
        self.path, self.cache = Path(path), Path(cache)
        signature = source_signature(path)
        metadata_path = self.cache / "identity.json"
        expected = {"source_signature": signature,
                    "sampling": PROTOCOL["las_reference_sampling"], "voxel_size_m": 0.1,
                    "xy_tile_m": PROTOCOL["las_xy_tile_m"]}
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else None
        if metadata is None or metadata.get("cache_configuration") != expected or not (self.cache / "xyz.npy").is_file():
            self.build(expected)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.metadata = metadata
        self.points = np.load(self.cache / "xyz.npy", mmap_mode="r", allow_pickle=False)
        if self.points.shape != (metadata["sampled_point_count"], 3):
            raise ValueError("LiDAR cache array shape disagrees with its committed identity")

    def build(self, expected):
        self.cache.mkdir(parents=True, exist_ok=True)
        header = las_header(self.path)
        print(f"LiDAR cache {self.path.name}: streaming {header['point_count']:,} raw points", flush=True)
        with tempfile.TemporaryDirectory(prefix="las_build_", dir=self.cache) as temporary:
            temporary = Path(temporary)
            buckets, tiles = temporary / "buckets", temporary / "tiles"
            buckets.mkdir()
            tiles.mkdir()
            bucket_streams = {}
            try:
                for index, points in enumerate(iter_las_xyz(self.path, header)):
                    append_partitioned(buckets, unique_first(points), bucket_streams)
                    if index % 50 == 0:
                        print(f"  LAS chunk {index}", flush=True)
            finally:
                for stream in bucket_streams.values():
                    stream.close()
            # Each bucket retains first raw point per voxel, including across chunks.
            # Keep tile handles open across buckets to avoid tiny-file open storms.
            tile_streams = {}
            with ExitStack() as stack:
                for path in sorted(buckets.glob("*.bin")):
                    points = unique_first(load_bucket(path))
                    tile_ids = np.floor(points[:, :2] / PROTOCOL["las_xy_tile_m"]).astype(np.int64)
                    unique, inverse = np.unique(tile_ids, axis=0, return_inverse=True)
                    order = np.argsort(inverse, kind="stable")
                    cuts = np.r_[0, np.flatnonzero(np.diff(inverse[order])) + 1, len(order)]
                    for start, end in zip(cuts[:-1], cuts[1:]):
                        x, y = unique[inverse[order[start]]]
                        tile_path = tiles / f"{x}_{y}.bin"
                        if tile_path not in tile_streams:
                            if len(tile_streams) >= 512:
                                stack.close()
                                tile_streams.clear()
                            tile_streams[tile_path] = stack.enter_context(tile_path.open("ab"))
                        points[order[start:end]].astype("<f8").tofile(tile_streams[tile_path])
                    path.unlink()
            tile_paths = sorted(tiles.glob("*.bin"), key=lambda p: tuple(map(int, p.stem.split("_"))))
            total = sum(path.stat().st_size // 24 for path in tile_paths)
            destination = temporary / "xyz.npy"
            cloud = np.lib.format.open_memmap(destination, mode="w+", dtype="<f8", shape=(total, 3))
            tile_records, offset = [], 0
            lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
            for path in tile_paths:
                count = path.stat().st_size // 24
                with path.open("rb") as stream:
                    written = 0
                    while written < count:
                        block = np.fromfile(stream, dtype="<f8", count=min(count - written, 500000) * 3).reshape(-1, 3)
                        cloud[offset + written:offset + written + len(block)] = block
                        lower, upper = np.minimum(lower, block.min(axis=0)), np.maximum(upper, block.max(axis=0))
                        written += len(block)
                tile_records.append({"xy": list(map(int, path.stem.split("_"))), "start": offset, "count": count})
                offset += count
            cloud.flush()
            del cloud
            digest = sha256(self.path)
            if source_signature(self.path) != expected["source_signature"]:
                raise RuntimeError("LAS changed during streaming or hashing")
            cache_digest = sha256(destination)
            os.replace(destination, self.cache / "xyz.npy")
            write_json(self.cache / "identity.json", {
                "cache_configuration": expected, "source_sha256": digest, "las_header": header,
                "sampled_point_count": total, "raw_point_count": header["point_count"],
                "sample_fraction_of_raw_records": total / header["point_count"],
                "sampled_world_bounds_min_m": lower.tolist(),
                "sampled_world_bounds_max_m": upper.tolist(),
                "cache_xyz_sha256": cache_digest, "tiles": tile_records,
                "coordinate_transform": "world XYZ = signed LAS XYZ integers * header scales + header offsets",
                "crs_note": "published metric Easting/Northing/Elevation, EPSG and vertical datum unspecified",
            })
        print(f"LiDAR cache committed: {total:,} fixed 0.1m voxel samples", flush=True)

    def frustum_points(self, record):
        K, T = camera(record)
        height, width = record["height"], record["width"]
        corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]], dtype=float)
        rays = corners @ np.linalg.inv(K).T
        rays /= rays[:, 2:3]
        extent = np.concatenate([rays * 0.1, rays * 200]) @ T[:3, :3].T + T[:3, 3]
        lower, upper = extent.min(axis=0), extent.max(axis=0)
        for tile in self.metadata["tiles"]:
            tile_min = np.asarray(tile["xy"]) * PROTOCOL["las_xy_tile_m"]
            if (tile_min > upper[:2]).any() or (tile_min + PROTOCOL["las_xy_tile_m"] < lower[:2]).any():
                continue
            start, stop = tile["start"], tile["start"] + tile["count"]
            for offset in range(start, stop, PROTOCOL["stream_chunk_points"]):
                points = self.points[offset:min(stop, offset + PROTOCOL["stream_chunk_points"])]
                inside = ((points >= lower) & (points <= upper)).all(axis=1)
                yield points[inside], offset + np.flatnonzero(inside)

    def project(self, record):
        shape = (record["height"], record["width"])
        z = np.full(np.prod(shape), np.inf, dtype=np.float64)
        index = np.full(np.prod(shape), -1, dtype=np.int64)
        candidates = 0
        K, T = camera(record)
        for points, ids in self.frustum_points(record):
            candidates += len(points)
            camera_points = (points - T[:3, 3]) @ T[:3, :3]
            valid = (camera_points[:, 2] > 0.1) & (camera_points[:, 2] < 200)
            camera_points, ids = camera_points[valid], ids[valid]
            projected = camera_points @ K.T
            uv = projected[:, :2] / projected[:, 2:3]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
            uv, values, ids = np.floor(uv[inside]).astype(np.int64), camera_points[inside, 2], ids[inside]
            pixels = uv[:, 1] * shape[1] + uv[:, 0]
            order = np.lexsort((ids, values, pixels))
            pixels, values, ids = pixels[order], values[order], ids[order]
            first = np.r_[True, np.diff(pixels) != 0] if len(pixels) else np.zeros(0, dtype=bool)
            pixels, values, ids = pixels[first], values[first], ids[first]
            update = (values < z[pixels]) | ((values == z[pixels]) & (ids < index[pixels]))
            z[pixels[update]], index[pixels[update]] = values[update], ids[update]
        depth = np.where(np.isfinite(z), z, 0).astype(np.float32)
        valid = np.isfinite(z) & (depth > 0.1) & (depth < 200)
        depth[~valid], index[~valid] = 0, -1
        return depth.reshape(shape), valid.reshape(shape), index.reshape(shape), candidates


class VoxelFusion:
    """Disk partitions keep scene fusion bounded, with exact per-voxel means."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.raw_count = 0
        self.streams = {}

    def add(self, points):
        self.raw_count += len(points)
        append_partitioned(self.directory, points, self.streams)

    def close(self):
        for stream in self.streams.values():
            stream.close()
        self.streams.clear()

    def finish(self, path):
        self.close()
        parts, total = [], 0
        for bucket in sorted(self.directory.glob("*.bin")):
            points = load_bucket(bucket)
            keys, inverse, counts = np.unique(voxel_keys(points), axis=0, return_inverse=True, return_counts=True)
            summed = np.zeros((len(keys), 3), dtype=np.float64)
            np.add.at(summed, inverse, points)
            means = summed / counts[:, None]
            part = bucket.with_suffix(".npy")
            atomic_npy(part, means)
            parts.append(part)
            total += len(means)
            bucket.unlink()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        cloud = np.lib.format.open_memmap(temporary, mode="w+", dtype="<f8", shape=(total, 3))
        offset = 0
        for part in parts:
            value = np.load(part, allow_pickle=False)
            cloud[offset:offset + len(value)] = value
            offset += len(value)
            part.unlink()
        cloud.flush()
        del cloud
        os.replace(temporary, destination)
        return np.load(destination, mmap_mode="r", allow_pickle=False)


def write_ply(path, points, colors=None, comment="absolute metric world XYZ"):
    """Double XYZ preserves sub-meter accuracy at projected Easting/Northing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    dtype_fields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    properties = "property double x\nproperty double y\nproperty double z\n"
    if colors is not None:
        dtype_fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        properties += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    with temporary.open("wb") as stream:
        stream.write((f"ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {len(points)}\n" + properties + "end_header\n").encode("ascii"))
        for start in range(0, len(points), 100000):
            block = np.empty(min(100000, len(points) - start), dtype=np.dtype(dtype_fields))
            for axis, name in enumerate(["x", "y", "z"]):
                block[name] = points[start:start + len(block), axis]
            if colors is not None:
                for axis, name in enumerate(["red", "green", "blue"]):
                    block[name] = colors[start:start + len(block), axis]
            block.tofile(stream)
    os.replace(temporary, path)


def query_distances(tree, points):
    distances, indices = np.empty(len(points)), np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), 100000):
        stop = min(len(points), start + 100000)
        distances[start:stop], indices[start:stop] = tree.query(points[start:stop], k=1, workers=2)
    return distances, indices


def reliable_normals(points, tree):
    normals, reliable = np.zeros((len(points), 3)), np.zeros(len(points), dtype=bool)
    if len(points) < PROTOCOL["normal_min_neighbors"]:
        return normals, reliable
    k = min(PROTOCOL["normal_neighbors"], len(points))
    for start in range(0, len(points), 20000):
        stop = min(start + 20000, len(points))
        distances, indices = tree.query(points[start:stop], k=k, workers=2)
        in_radius = distances <= PROTOCOL["normal_radius_m"]
        count = in_radius.sum(axis=1)
        neighborhood = np.asarray(points[indices], dtype=np.float64)
        mean = (neighborhood * in_radius[:, :, None]).sum(axis=1) / np.maximum(count, 1)[:, None]
        centered = (neighborhood - mean[:, None, :]) * in_radius[:, :, None]
        covariance = np.einsum("nki,nkj->nij", centered, centered) / np.maximum(count - 1, 1)[:, None, None]
        eigenvalues, vectors = np.linalg.eigh(covariance)
        surface_variation = eigenvalues[:, 0] / np.maximum(eigenvalues.sum(axis=1), 1e-20)
        good = ((count >= PROTOCOL["normal_min_neighbors"]) &
                (surface_variation <= PROTOCOL["normal_max_surface_variation"]) &
                (eigenvalues[:, 1] >= PROTOCOL["normal_min_second_eigenvalue_m2"]))
        # A reference normal is stable when its smallest eigenvalue is separated.
        good &= eigenvalues[:, 0] < 0.25 * eigenvalues[:, 1]
        normals[start:stop], reliable[start:stop] = vectors[:, :, 0], good
    return normals, reliable


def cloud_metrics(prediction, reference):
    result = {"prediction_points": len(prediction), "reference_points": len(reference), "voxel_size_m": 0.1}
    result["conservative_scoring_memory_estimate_bytes"] = int(256 * (len(prediction) + len(reference)) + 128 * 1024 ** 2)
    if not len(prediction) or not len(reference):
        result["status"] = "empty_cloud"
        return result, np.empty(0), np.empty(0), np.zeros(len(reference), dtype=bool)
    # Local double coordinates improve numerical conditioning without changing alignment.
    origin = np.asarray(reference[0], dtype=np.float64)
    pred, ref = np.asarray(prediction) - origin, np.asarray(reference) - origin
    ref_tree, pred_tree = cKDTree(ref), cKDTree(pred)
    forward, nearest_ref = query_distances(ref_tree, pred)
    reverse, nearest_pred = query_distances(pred_tree, ref)
    pooled = np.concatenate([forward, reverse])
    result.update(status="complete", pred_to_ref_mean_m=float(forward.mean()), ref_to_pred_mean_m=float(reverse.mean()),
                  symmetric_point_distance_m=float((forward.mean() + reverse.mean()) / 2),
                  distance_p90_m=float(np.percentile(pooled, 90)), distance_p95_m=float(np.percentile(pooled, 95)))
    for label, values in [("pred_to_ref", forward), ("ref_to_pred", reverse)]:
        result[f"{label}_median_m"] = float(np.median(values))
        result[f"{label}_p90_m"] = float(np.percentile(values, 90))
        result[f"{label}_p95_m"] = float(np.percentile(values, 95))
    for threshold in PROTOCOL["thresholds_m"]:
        precision, completeness = float(np.mean(forward <= threshold)), float(np.mean(reverse <= threshold))
        suffix = f"{threshold:.1f}m"
        result[f"Precision_{suffix}"] = precision
        result[f"Completeness_{suffix}"] = completeness
        result[f"F_score_{suffix}"] = 2 * precision * completeness / (precision + completeness) if precision + completeness else 0.0
    normals, reliable = reliable_normals(ref, ref_tree)
    forward_support = reliable[nearest_ref]
    forward_plane = np.abs(np.einsum("ij,ij->i", pred[forward_support] - ref[nearest_ref[forward_support]], normals[nearest_ref[forward_support]]))
    reverse_plane = np.abs(np.einsum("ij,ij->i", pred[nearest_pred[reliable]] - ref[reliable], normals[reliable]))
    result.update(reliable_reference_normal_count=int(reliable.sum()),
                  reliable_reference_normal_fraction=float(reliable.mean()),
                  pred_to_ref_plane_support=int(forward_support.sum()), ref_to_pred_plane_support=int(reliable.sum()),
                  pred_to_ref_plane_mean_m=float(forward_plane.mean()) if len(forward_plane) else None,
                  ref_to_pred_plane_mean_m=float(reverse_plane.mean()) if len(reverse_plane) else None,
                  point_to_plane_distance_m=float((forward_plane.mean() + reverse_plane.mean()) / 2) if len(forward_plane) and len(reverse_plane) else None)
    return result, forward, reverse, reliable


def error_colors(error):
    fraction = np.clip(np.asarray(error) / PROTOCOL["render_error_max_m"], 0, 1)
    return np.column_stack([255 * fraction, 180 * (1 - fraction), 230 * (1 - fraction)]).astype(np.uint8)


def render_cloud(path, points, colors, render):
    width, height = render["size_wh"]
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    if len(points):
        stride = max(1, int(np.ceil(len(points) / PROTOCOL["render_max_points"])))
        points, colors = np.asarray(points[::stride]), np.asarray(colors[::stride])
        rotation = np.asarray(render["world_to_view_rotation"])
        view = (points - np.asarray(render["origin_m"])) @ rotation.T
        bounds = render["view_xy_bounds_m"]
        scale = min((width - 40) / (bounds[1] - bounds[0]), (height - 40) / (bounds[3] - bounds[2]))
        u = np.round(20 + (view[:, 0] - bounds[0]) * scale).astype(int)
        v = np.round(height - 20 - (view[:, 1] - bounds[2]) * scale).astype(int)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        order = np.argsort(view[inside, 2], kind="stable")
        canvas[v[inside][order], u[inside][order]] = colors[inside][order]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write rendering {path}")


def render_configuration(reference, record):
    _, T = camera(record)
    rotation = T[:3, :3].T
    origin = T[:3, 3]
    lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
    for start in range(0, len(reference), 100000):
        view = (reference[start:start + 100000] - origin) @ rotation.T
        lower, upper = np.minimum(lower, view[:, :2].min(axis=0)), np.maximum(upper, view[:, :2].max(axis=0))
    if not len(reference):
        lower, upper = np.array([-1., -1.]), np.array([1., 1.])
    padding = np.maximum((upper - lower) * 0.05, 0.1)
    lower, upper = lower - padding, upper + padding
    return {"anchor_target_id": record["target_id"], "origin_m": origin.tolist(),
            "world_to_view_rotation": rotation.tolist(),
            "view_xy_bounds_m": [float(lower[0]), float(upper[0]), float(lower[1]), float(upper[1])],
            "size_wh": PROTOCOL["render_size_wh"], "projection": "orthographic optical-axis view",
            "reference_rgb": [90, 90, 90], "prediction_rgb": [35, 125, 175],
            "error_color_range_m": [0.0, PROTOCOL["render_error_max_m"]],
            "error_color_legend": "0m cyan RGB(0,180,230), 1m and above red RGB(255,0,0)"}


def find_las(project, record):
    candidates = [Path(project) / "datasets/raw/UseGeo" / record["sequence"],
                  Path(project) / "datasets/UseGeo" / record["sequence"],
                  resolve_path(project, record["pose_source"]).parent]
    name = f"LiDAR_dataset{record['sequence'][-1]}.las"
    for root in candidates:
        if (root / name).is_file():
            return root / name
    raise FileNotFoundError(f"Original UseGeo {name} is unavailable in {candidates}")


def depth_row(record, prediction, reference, support, identity):
    metrics = score_depth(prediction, reference, support)
    return {"target_id": record["target_id"], "dataset": record["dataset"], "sequence": record["sequence"],
            "reference_identity": identity, "image_pixels": int(support.size),
            "reference_coverage": float(support.mean()), **metrics,
            "ScaleBias": metrics["scale_bias"], "ShapeMAE": metrics["shape_error"]}


def run_scene(project, run_root, output, scene_records):
    first = scene_records[0]
    dataset, sequence = first["dataset"], first["sequence"]
    scene_path = safe_path(dataset, sequence)
    scene_dir = output / "pointclouds" / scene_path
    scene_dir.mkdir(parents=True, exist_ok=True)
    lidar = LasTiles(find_las(project, first), output / "reference_cache" / scene_path) if dataset == "UseGeo" else None
    input_ids = [record["target_id"] for record in scene_records]
    write_json(scene_dir / "input_targets.json", {"target_ids": input_ids, "protocol_sha256": canonical_hash(PROTOCOL)})
    rows, failures, inputs = [], [], []
    counts = {"total_work_pixels": 0, "reference_pixels": 0, "sampled_grid_pixels": 0,
              "sampled_reference_pixels": 0, "invalid_prediction_on_sampled_reference": 0,
              "valid_dense_prediction_grid_pixels": 0}
    with tempfile.TemporaryDirectory(prefix="fusion_", dir=scene_dir) as temporary, ExitStack() as stack:
        temporary = Path(temporary)
        pred_fusion = VoxelFusion(temporary / "prediction")
        ref_fusion = VoxelFusion(temporary / "reference")
        full_fusion = VoxelFusion(temporary / "prediction_all_grid")
        for fusion in [pred_fusion, ref_fusion, full_fusion]:
            stack.callback(fusion.close)
        for index, record in enumerate(scene_records):
            target_id = record["target_id"]
            prediction_path = run_root / frame_paths(record)["depth"]
            if not prediction_path.is_file():
                failures.append({"target_id": target_id, "reason": "missing_prediction", "path": str(prediction_path)})
                continue
            prediction = np.load(prediction_path, allow_pickle=False)
            if prediction.shape != (record["height"], record["width"]):
                raise ValueError(f"Prediction shape mismatch for {target_id}")
            camera(record)
            reference_path = resolve_path(project, record["reference"]["path"])
            official, official_mask = load_reference(project, record)
            if dataset == "UseGeo":
                rows.append(depth_row(record, prediction, official, official_mask, "official_range_to_optical_z"))
                reference, support, reference_index, candidate_count = lidar.project(record)
                projection_path = output / "references_lidar" / safe_path(dataset, sequence, record["frame_key"] + ".npz")
                atomic_npz(projection_path, z_m=reference, valid_mask=support, lidar_cache_index=reference_index)
                projection_id = {"target_id": target_id, "K_work": record["K"], "T_wc_optical_RDF": record["T_wc"],
                                 "work_pixel_center_offset": 0.5, "rounding": "floor continuous half-integer work coordinate to containing pixel",
                                 "z_buffer": "closest optical z per pixel, no interpolation", "valid_optical_z_m": [0.1, 200.0],
                                 "lidar_source_sha256": lidar.metadata["source_sha256"],
                                 "lidar_cache_xyz_sha256": lidar.metadata["cache_xyz_sha256"],
                                 "sampling": PROTOCOL["las_reference_sampling"],
                                 "candidate_lidar_points": candidate_count, "visible_lidar_pixels": int(support.sum()),
                                 "npz_sha256": sha256(projection_path), "protocol_sha256": canonical_hash(PROTOCOL)}
                write_json(projection_path.with_suffix(".json"), projection_id)
                row = depth_row(record, prediction, reference, support, "independent_original_lidar_fixed_0.1m_voxel_sample")
                row.update(projection_sha256=canonical_hash(projection_id), official_reference_pixels=int(official_mask.sum()),
                           intersection_with_official_pixels=int((support & official_mask).sum()),
                           sampled_lidar_candidates=candidate_count)
                rows.append(row)
            else:
                reference, support = official, official_mask
            grid = np.zeros(support.shape, dtype=bool)
            grid[::PROTOCOL["pixel_stride"], ::PROTOCOL["pixel_stride"]] = True
            sampled = support & grid
            good = np.isfinite(prediction) & (prediction > 0)
            scored = sampled & good
            counts["total_work_pixels"] += support.size
            counts["reference_pixels"] += int(support.sum())
            counts["sampled_grid_pixels"] += int(grid.sum())
            counts["sampled_reference_pixels"] += int(sampled.sum())
            counts["invalid_prediction_on_sampled_reference"] += int((sampled & ~good).sum())
            counts["valid_dense_prediction_grid_pixels"] += int((grid & good).sum())
            pred_fusion.add(unproject(prediction, scored, record))
            # All GT points remain even when a prediction is invalid.
            truth_points = np.asarray(lidar.points[reference_index[sampled]]) if lidar else unproject(reference, sampled, record)
            ref_fusion.add(truth_points)
            full_fusion.add(unproject(prediction, grid & good, record))
            inputs.append({"target_id": target_id, "prediction_sha256": sha256(prediction_path),
                           "official_reference_sha256": sha256(reference_path),
                           "camera_sha256": canonical_hash({"K": record["K"], "T_wc": record["T_wc"]}),
                           "reference_pixels": int(support.sum()), "sampled_reference_pixels": int(sampled.sum()),
                           "invalid_prediction_on_sampled_reference": int((sampled & ~good).sum())})
            if index % 10 == 0:
                print(f"{dataset}/{sequence}: {index + 1}/{len(scene_records)} targets", flush=True)
        prediction = pred_fusion.finish(scene_dir / "prediction_scored_world_xyz.npy")
        reference = ref_fusion.finish(scene_dir / "reference_world_xyz.npy")
        prediction_full = full_fusion.finish(scene_dir / "prediction_fused_world_xyz.npy")
    write_ply(scene_dir / "prediction_fused.ply", prediction_full)
    write_ply(scene_dir / "prediction_scored.ply", prediction)
    write_ply(scene_dir / "reference.ply", reference)
    invalid = counts["invalid_prediction_on_sampled_reference"]
    if failures or invalid:
        metrics = {"status": "incomplete_predictions" if failures else "invalid_prediction_on_reference",
                   "prediction_points": len(prediction), "reference_points": len(reference)}
        forward, reverse, reliable = np.empty(0), np.empty(0), np.zeros(len(reference), dtype=bool)
    else:
        metrics, forward, reverse, reliable = cloud_metrics(prediction, reference)
    atomic_npz(scene_dir / "point_distances.npz", prediction_to_reference_m=forward,
               reference_to_prediction_m=reverse, reliable_reference_normal=reliable)
    render = render_configuration(reference, first)
    write_json(scene_dir / "render.json", render)
    render_cloud(scene_dir / "reference.png", reference, np.tile([90, 90, 90], (len(reference), 1)).astype(np.uint8), render)
    render_cloud(scene_dir / "prediction.png", prediction, np.tile([35, 125, 175], (len(prediction), 1)).astype(np.uint8), render)
    if len(forward):
        colors = error_colors(forward)
        write_ply(scene_dir / "prediction_error.ply", prediction, colors)
        render_cloud(scene_dir / "prediction_error.png", prediction, colors, render)
    else:
        for name in ["prediction_error.ply", "prediction_error.png"]:
            path = scene_dir / name
            if path.exists():
                path.unlink()
    metrics.update(dataset=dataset, sequence=sequence, requested_targets=len(scene_records), processed_targets=len(inputs),
                   missing_predictions=len(failures), prediction_full_fused_points=len(prediction_full),
                   voxel_size_m=0.1, pixel_stride=PROTOCOL["pixel_stride"], **counts,
                   reference_coverage=counts["reference_pixels"] / max(1, counts["total_work_pixels"]),
                   sampled_reference_grid_coverage=counts["sampled_reference_pixels"] / max(1, counts["sampled_grid_pixels"]),
                   prediction_scored_fraction_of_full_fused=float(len(prediction) / max(1, len(prediction_full))),
                   reference_identity="original_lidar_fixed_voxel_sample" if lidar else "official_work_optical_z")
    metrics.update(prediction_points_before_voxel_fusion=pred_fusion.raw_count,
                   reference_points_before_voxel_fusion=ref_fusion.raw_count,
                   full_prediction_points_before_voxel_fusion=full_fusion.raw_count,
                   scene_array_storage_bytes=int(24 * (len(prediction) + len(reference) + len(prediction_full))))
    identity = {"dataset": dataset, "sequence": sequence, "protocol": PROTOCOL, "metrics": metrics,
                "coordinate_definition": "absolute metric world XYZ, optical RDF cameras, binary PLY float64 XYZ",
                "target_ids": input_ids, "processed_input_identities": inputs, "failures": failures,
                "support_description": PROTOCOL["support"],
                "coverage_note": "LiDAR support is restricted to nearest-z visible voxel-sampled raw returns at fixed camera pixels. Unmeasured pixels and unobserved world surfaces are excluded.",
                "reference_cloud_definition": "UseGeo original sampled LAS XYZ at visible sampled pixels, other datasets calibrated z backprojections",
                "reference_source": lidar.metadata if lidar else [record["reference"] for record in scene_records]}
    write_json(scene_dir / "identity.json", identity)
    return metrics, rows, failures


def self_test():
    """Focused executable regressions for coordinates, LAS, fusion and metrics."""
    import struct as binary
    record = {"target_id": "test/scene/0", "height": 5, "width": 7,
              "K": [[4, 0, 3.5], [0, 4, 2.5], [0, 0, 1]],
              "T_wc": np.eye(4).tolist(), "work_pixel_center_offset": 0.5}
    record["T_wc"][0][3], record["T_wc"][1][3] = 498000.0, 4379000.0
    depth, mask = np.full((5, 7), 10.0), np.zeros((5, 7), dtype=bool)
    mask[2, 3] = True
    point = unproject(depth, mask, record)
    np.testing.assert_allclose(point, [[498000, 4379000, 10]], atol=1e-10)
    with tempfile.TemporaryDirectory() as temporary:
        temporary = Path(temporary)
        header = bytearray(375)
        header[:4], header[24], header[25], header[104] = b"LASF", 1, 4, 6
        binary.pack_into("<I", header, 96, 375)
        binary.pack_into("<H", header, 105, 30)
        binary.pack_into("<Q", header, 247, 3)
        binary.pack_into("<3d", header, 131, .001, .001, .001)
        binary.pack_into("<3d", header, 155, 498000., 4379000., 0.)
        path = temporary / "cloud.las"
        with path.open("wb") as stream:
            stream.write(header)
            for xyz in [(0, 0, 10000), (0, 0, 12000), (0, 0, 5000)]:
                stream.write(binary.pack("<3i", *xyz) + bytes(18))
        assert las_header(path)["point_count"] == 3
        values = np.concatenate(list(iter_las_xyz(path)))
        np.testing.assert_allclose(values[:, 2], [10, 12, 5])
        tiled = LasTiles(path, temporary / "cache")
        projected, support, indices, _ = tiled.project(record)
        assert support.sum() == 1 and projected[2, 3] == 5 and indices[2, 3] >= 0
        np.testing.assert_allclose(tiled.points[indices[2, 3]], [498000, 4379000, 5])
        fusion = VoxelFusion(temporary / "fusion")
        fusion.add(np.array([[0.01, 0, 0], [.03, 0, 0], [.21, 0, 0]]))
        fused = fusion.finish(temporary / "fused.npy")
        assert len(fused) == 2
        np.testing.assert_allclose(np.sort(fused[:, 0]), [.02, .21])
        write_ply(temporary / "test.ply", point)
        raw = (temporary / "test.ply").read_bytes()
        assert b"property double x" in raw
        # Windows keeps memory-mapped files open until the mapping is closed.
        tiled.points._mmap.close()
        fused._mmap.close()
        # Exercise the ordinary CLI path, original LAS projection, reference
        # decoding, world fusion, CSVs, rendering and completion hashes together.
        project = temporary / "project"
        source = project / "datasets/raw/UseGeo/Dataset-1"
        source.mkdir(parents=True)
        las_path = source / "LiDAR_dataset1.las"
        las_path.write_bytes(path.read_bytes())
        profile = project / "experiments/configs/data_profile.json"
        write_json(profile, {"reference_valid_min_m": 0.1, "reference_valid_max_m": 200.0})
        fixture = dict(record)
        fixture.update(dataset="UseGeo", sequence="Dataset-1", frame_key="frame", order=0,
                       target_id="UseGeo/Dataset-1/frame", pose_source=str(source / "orientations.xyz"),
                       K=[[4., 0, .5], [0, 4., .5], [0, 0, 1.]])
        native_K = [[4., 0, 0], [0, 4., 0], [0, 0, 1.]]
        yy_native, xx_native = np.indices((5, 7))
        ranges = (5 * np.sqrt(1 + (xx_native / 4) ** 2 + (yy_native / 4) ** 2)).astype(np.float32)
        tiff = source / "range.tiff"
        assert cv2.imwrite(str(tiff), ranges)
        fixture["reference"] = {"format": "tiff_float32_range", "path": str(tiff),
                                "K": native_K, "height": 5, "width": 7}
        fixture_run = project / "run"
        manifest = fixture_run / "manifests/selected_targets.jsonl"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(fixture) + "\n", encoding="utf-8")
        atomic_npy(fixture_run / frame_paths(fixture)["depth"], np.full((5, 7), 5., dtype=np.float32))
        fixture_output = project / "evaluation"
        status = main(["--project", str(project), "--run-root", str(fixture_run),
                       "--output", str(fixture_output), "--dataset", "UseGeo"])
        assert status == 0
        assert json.loads((fixture_output / "completion.json").read_text())["status"] == "complete"
        assert len(list(csv.DictReader((fixture_output / "geometry/usegeo_dual_reference_per_frame.csv").open()))) == 2
    xx, yy = np.meshgrid(np.arange(20) * .1, np.arange(20) * .1)
    plane = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    shifted = plane + [0, 0, .1]
    metrics, forward, reverse, reliable = cloud_metrics(shifted, plane)
    np.testing.assert_allclose(metrics["symmetric_point_distance_m"], .1, atol=1e-12)
    np.testing.assert_allclose(metrics["point_to_plane_distance_m"], .1, atol=1e-12)
    assert reliable.sum() == len(plane) and metrics["F_score_0.2m"] == 1
    far_metrics, *_ = cloud_metrics(plane + [0, 0, 10], plane)
    assert far_metrics["F_score_0.2m"] == 0
    invalid = score_depth(np.array([[np.nan]]), np.array([[1.0]]), np.array([[True]]))
    assert invalid["AbsRel"] is None and invalid["invalid_prediction_on_reference"] == 1
    print(json.dumps({"self_test": "passed", "checks": ["half_integer_optical_world", "LAS14_extended_count_and_offsets", "nearest_z_projection", "exact_voxel_centroids", "double_world_PLY", "symmetric_distance", "reliable_plane_normals", "F_score_zero", "invalid_prediction", "ordinary_CLI_E02_E18_artifacts_and_hashes"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", action="append", choices=["UseGeo", "UAVScenes", "MidAir"])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if any(value is None for value in [args.project, args.run_root, args.output]):
        parser.error("--project, --run-root and --output are required unless --self-test is used")
    project, run_root, output = args.project.resolve(), args.run_root.resolve(), args.output.resolve()
    profile_path = project / "experiments/configs/data_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if (profile["reference_valid_min_m"], profile["reference_valid_max_m"]) != (0.1, 200.0):
        raise ValueError("E02/E18 require the frozen exclusive optical-z support 0.1<z<200m")
    manifest = run_root / "manifests/selected_targets.jsonl"
    if not manifest.is_file():
        manifest = project / "experiments/manifests/targets.jsonl"
    selected = [record for record in records(manifest) if record["dataset"] in (args.dataset or ["UseGeo", "UAVScenes", "MidAir"])]
    if not selected:
        raise ValueError("No requested E02/E18 target records")
    ids = [record["target_id"] for record in selected]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate target IDs in E02/E18 input manifest")
    output.mkdir(parents=True, exist_ok=True)
    groups = {}
    for record in selected:
        groups.setdefault((record["dataset"], record["sequence"]), []).append(record)
    configuration = {"protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
                     "project": str(project), "run_root": str(run_root), "target_manifest": str(manifest),
                     "manifest_sha256": sha256(manifest), "code_sha256": sha256(__file__),
                     "data_profile_sha256": sha256(profile_path),
                     "target_ids": ids, "numpy_version": np.__version__, "scipy_version": scipy.__version__,
                     "opencv_version": cv2.__version__}
    previous = output / "configuration.json"
    if previous.is_file() and json.loads(previous.read_text(encoding="utf-8")) != configuration:
        raise ValueError("Output already belongs to a different frozen configuration or target manifest")
    write_json(previous, configuration)
    # Invalidate a previous completion receipt until every scene has been rebuilt.
    completion = output / "completion.json"
    if completion.exists():
        completion.unlink()
    scene_rows, depth_rows, failures = [], [], []
    for key, scene in sorted(groups.items()):
        metrics, rows, missing = run_scene(project, run_root, output, sorted(scene, key=lambda r: (r.get("order", 0), r["target_id"])))
        scene_rows.append(metrics)
        depth_rows.extend(rows)
        failures.extend(missing)
        write_csv(output / "geometry/pointcloud_metrics.csv", scene_rows)
        write_csv(output / "geometry/usegeo_dual_reference_per_frame.csv", depth_rows)
    summaries = []
    for sequence in sorted({row["sequence"] for row in depth_rows}):
        for identity in sorted({row["reference_identity"] for row in depth_rows}):
            group = [row for row in depth_rows if row["sequence"] == sequence and row["reference_identity"] == identity]
            scored = [row for row in group if row["AbsRel"] is not None]
            summary = {"dataset": "UseGeo", "sequence": sequence, "reference_identity": identity,
                       "frames": len(group), "scored_frames": len(scored),
                       "reference_pixels": sum(row["valid_reference_count"] for row in group),
                       "invalid_prediction_on_reference": sum(row["invalid_prediction_on_reference"] for row in group)}
            for metric in ["AbsRel", "RMSE_m", "logMAE", "delta1", "signed_log_bias", "scale_bias", "shape_error", "ScaleBias", "ShapeMAE"]:
                summary[metric] = float(np.mean([row[metric] for row in scored])) if scored else None
            summaries.append(summary)
    write_csv(output / "geometry/usegeo_dual_reference_by_block.csv", summaries)
    write_json(output / "failures.json", failures)
    hashes = {path.relative_to(output).as_posix(): sha256(path) for path in sorted(output.rglob("*"))
              if path.is_file() and "reference_cache" not in path.relative_to(output).parts and path.name not in ["completion.json", "hashes.json"]}
    write_json(output / "hashes.json", hashes)
    complete = not failures and all(row["status"] == "complete" for row in scene_rows)
    write_json(completion, {"status": "complete" if complete else "incomplete", "scenes": len(scene_rows),
                            "requested_targets": len(selected), "missing_predictions": len(failures),
                            "configuration_sha256": canonical_hash(configuration), "hashes_sha256": sha256(output / "hashes.json")})
    print(json.dumps({"status": "complete" if complete else "incomplete", "output": str(output), "scenes": len(scene_rows)}))
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
