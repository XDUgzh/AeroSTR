"""Portable experiment manifests and immutable AeroSTR inputs."""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "design.json").read_text(encoding="utf8"))
ARCHIVE = Path("服务器内容/TRANSFER_ALL/01_AeroSTR")
MANIFESTS = Path("experiments/manifests")
OLD_RUN = Path("results/服务器归档_20261111/training/DepthCov-Residual/"
               "holdout_AMtown-seed17-train-20261111/manifests")
GEOMETRY = Path("datasets/processed/shared_geometry/sp_lightglue_v1")


def records(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def document(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    state = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            state.update(data)
    return state.hexdigest()


def target_digest(target):
    return hashlib.sha256(target.encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def locate(root, path):
    path = Path(str(path).removeprefix("/root/AeroSTR/"))
    candidates = [root / path, root / ARCHIVE / path]
    if path.is_relative_to(ARCHIVE):
        candidates.append(root / path.relative_to(ARCHIVE))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(path)


def input_path(root, derived, path):
    if path.startswith("derived:"):
        return derived / path.removeprefix("derived:")
    return locate(root, path)


def _anchor_index(groups):
    for label, directory in groups:
        for p in directory.glob("*/*.json"):
            if p.with_suffix(".npz").is_file():
                yield p.stem.split("-")[0], (label, directory, p)


def build_manifest(root, derived):
    man = root / MANIFESTS
    frames = {r["target_id"]: r for r in records(man / "frames.jsonl")}
    sources = {r["target_id"]: r["source_ids"] for r in records(man / "sources.jsonl")}
    bases = {r["target_id"]: r for r in records(man / "backbone_cache_noK_20261110.jsonl")}
    fold = document(man / "splits.json")["folds"][CONFIG["fold"]]
    train = records(root / OLD_RUN / "train.jsonl")
    val = records(root / OLD_RUN / "validation.jsonl")
    assert {r["sequence"] for r in train} == set(fold["train_sequences"])
    assert {r["sequence"] for r in val} == set(fold["val_sequences"])
    assert not {r["target_id"] for r in train} & {r["target_id"] for r in val}
    geometry = root / ARCHIVE / GEOMETRY / "anchors"
    groups = [("rebuilt_cpu", d) for d in sorted((derived / "geometry/anchors").glob("*"))]
    for label, prefix in (("archived_current", "aa9d4d"), ("archived_older", "7bca56")):
        groups.extend((label, d) for d in geometry.glob(prefix + "*"))
    buckets = {}
    for key, entry in _anchor_index(groups):
        buckets.setdefault(key, []).append(entry)

    @lru_cache(maxsize=None)
    def file_hash(path):
        return digest(locate(root, path))

    def attach(item):
        role, original = item
        key = original["target_id"]
        fr = frames[key]
        base = bases[key]
        ids = sources[key]
        assert len(ids) <= 3 and len(set(ids)) == len(ids)
        assert all(frames[i]["sequence"] == fr["sequence"] and
                   frames[i]["timestamp_s"] < fr["timestamp_s"] for i in ids)
        assert original["K"] == fr["K"] and original["T_wc"] == fr["T_wc"]
        locate(root, base["depth_path"])
        target_rgb = file_hash(fr["rgb_path"])
        reference_hash = file_hash(fr["reference"]["path"])
        image_hashes = [target_rgb, *(file_hash(frames[source]["rgb_path"]) for source in ids)]
        entry = dict(role=role, frame=fr, sources=ids, base=base, anchor=None,
                     rgb_sha256=target_rgb, reference_sha256=reference_hash,
                     state="missing" if ids else "no_source")
        for label, directory, path in buckets.get(target_digest(key), []):
            meta = document(path)
            identity = meta["input_identity"]
            expected_frames = [fr] + [frames[i] for i in ids]
            if not (meta["target_id"] == key and identity["source_ids"] == ids and
                    identity["loader_identity_sha256"] == directory.name and
                    identity["target_base_entry"]["depth_sha256"] == base["depth_sha256"] and
                    meta["geometry"]["view_ids"] == [key, *ids] and
                    meta["test_reference_used"] is False):
                continue
            assert len(identity["cameras"]) == len(expected_frames)
            assert all(c["frame_id"] == f["target_id"] and c["K"] == f["K"] and
                       c["T_wc"] == f["T_wc"] and c["height"] == f["height"] and
                       c["width"] == f["width"] and c["work_pixel_center_offset"] == 0.5
                       for c, f in zip(identity["cameras"], expected_frames))
            if [im["file_sha256"] for im in identity["rgb_inputs"]] != image_hashes:
                continue
            payload = path.with_suffix(".npz")
            rel = ("derived:" + payload.relative_to(derived).as_posix()
                   if label == "rebuilt_cpu" else payload.relative_to(root).as_posix())
            count = meta["geometry"]["accepted_track_count"]
            entry.update(anchor=dict(path=rel, sha256=meta["payload_sha256"], version=label,
                                     identity=directory.name, tracks=count,
                                     candidate_pool=meta["candidate_pool_sha256"]),
                         state="nonempty" if count else ("empty" if ids else "no_source"))
            break
        return entry

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(attach, [("train", r) for r in train] +
                             [("validation", r) for r in val]))
    payload = {"fold": CONFIG["fold"], "rows": rows,
               "design_sha256": digest(HERE / "design.json"),
               "reference_profile_sha256": digest(root / "experiments/configs/data_profile.json"),
               "source_sha256": digest(man / "sources.jsonl"),
               "frames_sha256": digest(man / "frames.jsonl"),
               "base_manifest_sha256": digest(man / "backbone_cache_noK_20261110.jsonl")}
    write_json(derived / "fold.json", payload)
    for role in ("train", "validation"):
        group = [r for r in rows if r["role"] == role]
        print(role, len(group), Counter(r["state"] for r in group),
              Counter(r["anchor"]["version"] for r in group if r["anchor"]), flush=True)


@lru_cache(maxsize=8192)
def _verify(path, expected, length, mtime):
    if digest(path) != expected:
        raise ValueError(f"File SHA-256 differs: {path}")


def verify(path, expected):
    stat = path.stat()
    _verify(path, expected, stat.st_size, stat.st_mtime_ns)


def load_inputs(row, root, derived):
    from aerostr_data.dataset import load_rgb

    fr = row["frame"]
    rgb_path = locate(root, fr["rgb_path"])
    if "rgb_sha256" in row:
        verify(rgb_path, row["rgb_sha256"])
    rgb = load_rgb(root, {**fr, "rgb_path": str(rgb_path)})
    base_path = locate(root, row["base"]["depth_path"])
    verify(base_path, row["base"]["depth_sha256"])
    base = np.load(base_path, allow_pickle=False)
    if base.shape != rgb.shape[:2] or base.dtype != np.float32:
        raise ValueError(f"Invalid foundation shape or dtype: {fr['target_id']}")
    if row["state"] == "missing":
        raise FileNotFoundError(f"Unmaterialized geometry: {fr['target_id']}")
    anchor = row["anchor"]
    if not anchor or not anchor["tracks"]:
        return rgb, base, None
    path = input_path(root, derived, anchor["path"])
    verify(path, anchor["sha256"])
    with np.load(path, allow_pickle=False) as f:
        meta = {k: f[k] for k in ("uv_px", "z_m", "weights", "track_inlier_mask",
                                 "reprojection_error_px", "ray_angle_deg", "xyz_target",
                                 "anchor_id", "budget_indices_512", "psc_scale")}
    views = 1 + len(row["sources"])
    inliers = meta["track_inlier_mask"]
    if (len(meta["z_m"]) != anchor["tracks"] or not views <= inliers.shape[1] <= 4
            or inliers[:, views:].any()):
        raise ValueError(f"Geometry shape differs: {fr['target_id']}")
    return rgb, base, meta


def load_gt(row, root):
    from aerostr_data.dataset import load_reference

    fr = row["frame"]
    ref_path = locate(root, fr["reference"]["path"])
    if "reference_sha256" in row:
        verify(ref_path, row["reference_sha256"])
    reference = {**fr["reference"], "path": str(ref_path)}
    return load_reference(root, {**fr, "reference": reference})


def use_project_tools(root):
    paths = (root / "tools/server_ready", root / "tools", root / ARCHIVE / "tools")
    for path in reversed(paths):
        if path.is_dir() and (path / "aerostr_data").is_dir():
            sys.path.insert(0, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    args = parser.parse_args()
    build_manifest(args.root.resolve(), args.derived.resolve())


if __name__ == "__main__":
    main()
