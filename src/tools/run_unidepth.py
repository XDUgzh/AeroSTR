#!/usr/bin/env python3
"""Offline, streaming UniDepthV2 inference against AeroSTR frame manifests."""

import argparse
import copy
import csv
import hashlib
import importlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw

PINNED_COMMIT = "8d8cfe4c7ee15297099983607febf0d4f32eb3d6"
METRICS = ["AbsRel", "RMSE_m", "logMAE", "delta1", "signed_log_bias", "scale_bias", "shape_error"]
METRIC_ALIASES = {"ScaleBias": "scale_bias", "ShapeMAE": "shape_error"}
CSV_METRICS = [*METRICS, *METRIC_ALIASES]
PROTOCOL = "2026-11-09.1"
RUNTIME_COMPATIBILITY = {
    "get_paddings": "in_bounds_exact_zero_v1",
    "reason": "Avoid floating-point width truncation and negative padding for admissible aspect ratios",
    "sm120_xformers_0_0_31_post1": "Use official PyTorch SDPA path because xformers FlashAttention3 fails on sm120",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_signature(path):
    status = Path(path).stat()
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def stable_file_sha256(path):
    before = file_signature(path)
    digest = sha256(path)
    if file_signature(path) != before:
        raise RuntimeError(f"Input changed while hashing: {path}")
    return digest


def inputs_match(project, record, committed):
    from aerostr_data.common import resolve_path
    try:
        return (committed["rgb_sha256"] == stable_file_sha256(resolve_path(project, record["rgb_path"]))
                and committed["reference_sha256"] == stable_file_sha256(resolve_path(project, record["reference"]["path"])))
    except (OSError, KeyError, RuntimeError):
        return False


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2,
                                  allow_nan=False) + "\n").encode())


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_npy(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}, line {line_number}") from error


def component(value):
    text = str(value)
    if text in ("", ".", ".."):
        raise ValueError(f"Unsafe output component {text!r}")
    return quote(text, safe="-_.")


def frame_paths(record):
    sequence = Path(*(component(part) for part in str(record["sequence"]).replace("\\", "/").split("/")))
    stem = Path(component(record["dataset"])) / sequence / component(record["frame_key"])
    return {
        "depth": Path("predictions/depth_z") / stem.with_suffix(stem.suffix + ".npy"),
        "confidence": Path("diagnostics/confidence") / stem.with_suffix(stem.suffix + ".npy"),
        "intrinsics": Path("diagnostics/intrinsics_pred") / stem.with_suffix(stem.suffix + ".npy"),
        "frame": Path("frames") / stem.with_suffix(stem.suffix + ".json"),
        "panel": Path("visualizations") / stem.with_suffix(stem.suffix + ".png"),
    }


def select_records(args, manifest):
    records, target_ids, output_names = [], set(), set()
    for record in read_jsonl(manifest):
        if args.dataset and record["dataset"] not in args.dataset:
            continue
        if args.sequence and record["sequence"] not in args.sequence:
            continue
        target_id = record["target_id"]
        name = frame_paths(record)["frame"].as_posix()
        if target_id in target_ids or name in output_names:
            raise ValueError(f"Duplicate target ID or output path for {target_id}")
        if min(record["height"], record["width"]) <= 0 or max(record["height"], record["width"]) > 1024:
            raise ValueError(f"Invalid work-image dimensions for {target_id}")
        records.append(record)
        target_ids.add(target_id)
        output_names.add(name)
        if args.limit and len(records) >= args.limit:
            break
    if not records:
        raise ValueError("No frames selected")
    return records


def score_depth(prediction, reference, valid):
    """Invalid predictions on reference support invalidate a frame's metrics."""
    if prediction.shape != reference.shape or valid.shape != reference.shape:
        raise ValueError("Prediction/reference/mask shapes differ")
    support = np.asarray(valid, bool) & np.isfinite(reference) & (reference > 0)
    invalid = ~np.isfinite(prediction) | (prediction <= 0)
    result = {name: None for name in METRICS}
    result.update(valid_reference_count=int(support.sum()),
                  invalid_prediction_count=int(invalid.sum()),
                  invalid_prediction_on_reference=int((invalid & support).sum()))
    if not support.any() or (invalid & support).any():
        return result
    pred = prediction[support].astype(np.float64)
    truth = reference[support].astype(np.float64)
    log_error = np.log(pred) - np.log(truth)
    bias = float(np.median(log_error))
    result.update(AbsRel=float(np.mean(np.abs(pred - truth) / truth)),
                  RMSE_m=float(np.sqrt(np.mean((pred - truth) ** 2))),
                  logMAE=float(np.mean(np.abs(log_error))),
                  delta1=float(np.mean(np.maximum(pred / truth, truth / pred) < 1.25)),
                  signed_log_bias=bias, scale_bias=abs(bias),
                  shape_error=float(np.mean(np.abs(log_error - bias))))
    return result


def git_output(source, *arguments):
    return subprocess.check_output(["git", "-C", str(source), *arguments], text=True).strip()


def source_metadata(source):
    commit = git_output(source, "rev-parse", "HEAD")
    if commit != PINNED_COMMIT:
        raise ValueError(f"Source commit must be {PINNED_COMMIT}, found {commit}")
    if git_output(source, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Pinned official source has modified tracked files")
    names = subprocess.check_output(["git", "-C", str(source), "ls-files", "-z"]).decode().split("\0")
    hashes = {name: sha256(source / name) for name in names if name and (source / name).is_file()}
    # Untracked Python files can shadow official modules even when tracked files are clean.
    tracked = set(names)
    extras = [p.relative_to(source).as_posix() for p in (source / "unidepth").rglob("*.py")
              if p.relative_to(source).as_posix() not in tracked]
    if extras:
        raise ValueError(f"Untracked source modules found: {extras}")
    return {"commit": commit, "tracked_sha256": hashes}


def checkpoint_metadata(weights):
    config_path, weight_path = weights / "config.json", weights / "model.safetensors"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config = config.get("config", config)
    if config["model"]["pixel_encoder"]["name"] != "dinov2_vitb14":
        raise ValueError("Checkpoint must configure dinov2_vitb14")
    from safetensors import safe_open
    with safe_open(str(weight_path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        if not keys or not any(key.startswith("pixel_encoder.") for key in keys):
            raise ValueError("Checkpoint does not contain complete UniDepth model weights")
    return config, {"config.json": sha256(config_path), "model.safetensors": sha256(weight_path),
                    "tensor_count": len(keys), "weights_bytes": weight_path.stat().st_size}


def install_padding_compatibility(module):
    """Guard pinned upstream aspect-ratio arithmetic without editing its source."""
    original = module.get_paddings
    if getattr(original, "_aerostr_in_bounds_guard", False):
        return

    def get_paddings(original_shape, aspect_ratio_range):
        height, width = original_shape
        minimum, maximum = aspect_ratio_range
        if minimum <= width / height <= maximum:
            return (0, 0, 0, 0), (height, width)
        return original(original_shape, aspect_ratio_range)

    get_paddings._aerostr_in_bounds_guard = True
    module.get_paddings = get_paddings


def load_model(config, weights, source, device, resolution_level):
    # Avoid a separate backbone download. Every parameter is supplied by strict load below.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(source))
    import torch
    from safetensors.torch import load_model as load_safetensors_model
    from unidepth.models import UniDepthV2
    install_padding_compatibility(importlib.import_module("unidepth.models.unidepthv2.unidepthv2"))
    if hardware(device)["backbone_attention"] == "pytorch_sdpa":
        importlib.import_module("unidepth.models.backbones.metadinov2.attention").XFORMERS_AVAILABLE = False
    effective = copy.deepcopy(config)
    effective["model"]["pixel_encoder"]["pretrained"] = None
    model = UniDepthV2(effective)
    load_safetensors_model(model, str(weights / "model.safetensors"), strict=True, device="cpu")
    model.requires_grad_(False).eval().to(device)
    if resolution_level is not None:
        model.resolution_level = resolution_level
    return model


def resolve_device(name):
    import torch
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no usable NVIDIA GPU is available")
    return "cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu"


def synchronize(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def hardware(device):
    import torch
    from importlib.metadata import PackageNotFoundError, version
    try:
        xformers_version = version("xformers")
    except PackageNotFoundError:
        xformers_version = None
    capability = list(torch.cuda.get_device_capability(0)) if device == "cuda" else None
    native_attention = device == "cpu" or (capability == [12, 0] and xformers_version == "0.0.31.post1")
    return {"platform": platform.platform(), "python": sys.version, "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "gpu_compute_capability": capability,
            "numpy": np.__version__, "xformers": xformers_version,
            "backbone_attention": "pytorch_sdpa" if native_attention else "upstream_auto"}


def preprocess_metadata(model, record):
    from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor
    constraints = model.shape_constraints
    bounds = [constraints["pixels_min"], constraints["pixels_max"]]
    if hasattr(model, "resolution_level"):
        interval = (bounds[1] - bounds[0]) / 10
        bounds = [bounds[0] + model.resolution_level * interval,
                  bounds[0] + (model.resolution_level + 1) * interval]
    padding, padded_shape = get_paddings((record["height"], record["width"]), constraints["ratio_bounds"])
    factor, network_shape = get_resize_factor(padded_shape, bounds)
    return {"output_hw": [record["height"], record["width"]],
            "native_hw": [record["height_native"], record["width_native"]],
            "native_to_work_scale_xy": [record["width"] / record["width_native"],
                                        record["height"] / record["height_native"]],
            "K_native": record.get("K_native"), "K_work": record.get("K"),
            "padding_lrtb": list(padding), "network_hw": list(network_shape),
            "runtime_compatibility": RUNTIME_COMPATIBILITY,
            "official_resize_factor": factor, "interpolation": "bilinear/align_corners=False"}


def choose_panels(project, records, visual_manifest):
    if visual_manifest is not None:
        ids = {row["target_id"] for row in read_jsonl(visual_manifest)}
        return [record["target_id"] for record in records if record["target_id"] in ids]
    selected, groups = [], set()
    for record in records:
        group = (record["dataset"], record["sequence"])
        if group not in groups:
            selected.append(record["target_id"])
            groups.add(group)
    return selected


def save_panel(path, rgb, reference, valid, depth, ranges):
    """Fixed linear ranges shared across all frames and recorded in the run identity."""
    h, w = depth.shape
    mask = valid & np.isfinite(reference) & (reference > 0)
    pred_valid = np.isfinite(depth) & (depth > 0)
    error = np.abs(depth - reference)
    relative = error / np.maximum(reference, np.finfo(np.float32).tiny)

    def color(values, maximum, support):
        value = np.clip(np.nan_to_num(values / maximum, nan=0, posinf=1), 0, 1)
        # Monotonic luminance blue-to-yellow ramp, with unsupported pixels black.
        colored = np.stack([value, value, 0.25 + 0.5 * (1 - value)], axis=-1)
        colored[~support] = 0
        return Image.fromarray((colored * 255).astype(np.uint8))

    tiles = [Image.fromarray(rgb), color(reference, ranges[0], mask),
             color(depth, ranges[0], pred_valid), color(error, ranges[1], mask & pred_valid),
             color(relative, ranges[2], mask & pred_valid)]
    labels = ["RGB", f"reference z [0,{ranges[0]}] m", f"prediction z [0,{ranges[0]}] m",
              f"absolute error [0,{ranges[1]}] m", f"relative error [0,{ranges[2]}]"]
    canvas = Image.new("RGB", (3 * w, 2 * (h + 28)), "white")
    drawer = ImageDraw.Draw(canvas)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        x, y = (i % 3) * w, (i // 3) * (h + 28)
        drawer.text((x + 4, y + 5), label, fill="black")
        canvas.paste(tile, (x, y + 28))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    canvas.save(temporary, format="PNG")
    os.replace(temporary, path)


def validate_committed(root, record, identity_hash, panel_required=False):
    path = root / frame_paths(record)["frame"]
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        payload_hash = saved.pop("payload_sha256")
        if canonical_hash(saved) != payload_hash:
            return None
        if saved["identity_sha256"] != identity_hash or saved["target_id"] != record["target_id"]:
            return None
        if saved["status"] == "failed":
            return None
        if not saved.get("reference_sha256"):
            return None
        shape = (record["height"], record["width"])
        for key in ("depth", "confidence", "intrinsics"):
            info = saved["outputs"][key]
            output = root / frame_paths(record)[key]
            if sha256(output) != info["sha256"]:
                return None
            array = np.load(output, mmap_mode="r", allow_pickle=False)
            expected = (3, 3) if key == "intrinsics" else shape
            if array.shape != expected or array.dtype != np.float32:
                return None
            if key != "depth" and not np.isfinite(array).all():
                return None
            if key == "depth":
                invalid = ~np.isfinite(array) | (array <= 0)
                if int(invalid.sum()) != saved["metrics"]["invalid_prediction_count"]:
                    return None
        if panel_required:
            if sha256(root / frame_paths(record)["panel"]) != saved["outputs"]["panel"]["sha256"]:
                return None
        if set(METRICS) - saved["metrics"].keys():
            return None
        return saved
    except (OSError, ValueError, KeyError, TypeError, EOFError, AttributeError):
        return None


def infer_frame(project, root, record, model, device, identity_hash, camera_mode, panel, ranges):
    from aerostr_data.common import resolve_path
    from aerostr_data.dataset import load_reference
    import torch
    started = time.perf_counter()
    rgb_path = resolve_path(project, record["rgb_path"])
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    expected = (record["height"], record["width"])
    if rgb.shape != (*expected, 3):
        raise ValueError(f"RGB shape {rgb.shape} differs from manifest {expected}")
    tensor = torch.from_numpy(np.array(rgb.transpose(2, 0, 1), copy=True))
    camera = None
    if camera_mode == "knownK":
        camera = torch.tensor(record["K"], dtype=torch.float32).unsqueeze(0)
        if camera.shape != (1, 3, 3) or not torch.isfinite(camera).all() or min(camera[0, 0, 0], camera[0, 1, 1]) <= 0:
            raise ValueError("knownK needs a finite 3x3 work-image intrinsic matrix")
    preprocess_s = time.perf_counter() - started
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    synchronize(device)
    inference_started = time.perf_counter()
    with torch.inference_mode():
        output = model.infer(tensor) if camera is None else model.infer(tensor, camera)
    synchronize(device)
    inference_s = time.perf_counter() - inference_started
    post_started = time.perf_counter()
    arrays = {"depth": output["depth"][0, 0].detach().float().cpu().numpy(),
              "confidence": output["confidence"][0, 0].detach().float().cpu().numpy(),
              "intrinsics": output["intrinsics"][0].detach().float().cpu().numpy()}
    del output
    for key, array in arrays.items():
        if array.shape != ((3, 3) if key == "intrinsics" else expected):
            raise ValueError(f"Unexpected {key} shape {array.shape}")
        if key != "depth" and not np.isfinite(array).all():
            raise ValueError(f"Nonfinite {key} output")
    if (arrays["confidence"] <= 0).any() or min(arrays["intrinsics"][0, 0], arrays["intrinsics"][1, 1]) <= 0:
        raise ValueError("Nonpositive predicted confidence or focal length")
    reference_path = resolve_path(project, record["reference"]["path"])
    reference_signature = file_signature(reference_path)
    reference, valid = load_reference(project, record)
    reference_sha256 = stable_file_sha256(reference_path)
    if file_signature(reference_path) != reference_signature:
        raise RuntimeError(f"Reference changed during decoding or hashing: {reference_path}")
    metrics = score_depth(arrays["depth"], reference, valid)
    status = "ok"
    if metrics["invalid_prediction_count"]:
        status = "invalid_prediction"
    elif metrics["valid_reference_count"] == 0:
        status = "no_reference"
    evaluate_s = time.perf_counter() - post_started
    save_started = time.perf_counter()
    outputs = {}
    paths = frame_paths(record)
    for key, array in arrays.items():
        atomic_npy(root / paths[key], array)
        outputs[key] = {"path": paths[key].as_posix(), "sha256": sha256(root / paths[key]),
                        "bytes": (root / paths[key]).stat().st_size}
    if panel:
        save_panel(root / paths["panel"], rgb, reference, valid, arrays["depth"], ranges)
        outputs["panel"] = {"path": paths["panel"].as_posix(), "sha256": sha256(root / paths["panel"])}
    runtime = {"rgb_read_preprocess_s": preprocess_s, "inference_s": inference_s,
               "copy_reference_evaluate_s": evaluate_s, "save_hash_s": time.perf_counter() - save_started,
               "total_s": time.perf_counter() - started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
               "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None}
    result = {"target_id": record["target_id"], "dataset": record["dataset"],
              "sequence": record["sequence"], "site": record.get("site"), "fold": record.get("fold"),
              "identity_sha256": identity_hash, "status": status, "fallback": False,
              "rgb_sha256": sha256(rgb_path), "reference_sha256": reference_sha256,
              "metrics": metrics, "runtime": runtime,
              "preprocess": preprocess_metadata(model, record), "outputs": outputs}
    result["payload_sha256"] = canonical_hash(result)
    if file_signature(reference_path) != reference_signature:
        raise RuntimeError(f"Reference changed before frame commit: {reference_path}")
    atomic_json(root / paths["frame"], result)  # Commit marker is always written last.
    return result


def write_csv(path, rows, fields):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


def export_tables(root, records, identity_hash, panel_ids):
    """Keep only scalar rows, never retain dense predictions across frames."""
    rows, cache, runtimes = [], [], []
    for record in records:
        result = validate_committed(root, record, identity_hash, record["target_id"] in panel_ids)
        if result is None:
            result = {"target_id": record["target_id"], "dataset": record["dataset"],
                      "sequence": record["sequence"], "site": record.get("site"), "fold": record.get("fold"),
                      "status": "failed", "fallback": False, "metrics": {}, "runtime": {}}
            failure_path = root / frame_paths(record)["frame"]
            if failure_path.is_file():
                failure = json.loads(failure_path.read_text(encoding="utf-8"))
                result["error"] = failure.get("error", "Output validation failed")
        row = {key: result.get(key) for key in ("target_id", "dataset", "sequence", "site", "fold", "status", "fallback", "error")}
        row.update(result["metrics"])
        row.update({name: row.get(machine_name) for name, machine_name in METRIC_ALIASES.items()})
        rows.append(row)
        runtimes.append({"target_id": record["target_id"], "status": result["status"], **result["runtime"]})
        if result["status"] != "failed":
            cache.append({"target_id": record["target_id"], "rgb_path": record["rgb_path"],
                          "rgb_sha256": result["rgb_sha256"], "reference_sha256": result["reference_sha256"],
                          "identity_sha256": identity_hash,
                          "status": result["status"], "outputs": result["outputs"]})
    write_csv(root / "metrics/per_frame.csv", rows,
              ["target_id", "dataset", "sequence", "site", "fold", "status", "fallback", *CSV_METRICS,
               "valid_reference_count", "invalid_prediction_count", "invalid_prediction_on_reference", "error"])
    runtime_fields = ["target_id", "status", "rgb_read_preprocess_s", "inference_s", "copy_reference_evaluate_s",
                      "save_hash_s", "total_s", "peak_allocated_bytes", "peak_reserved_bytes"]
    write_csv(root / "runtime/per_frame.csv", runtimes, runtime_fields)
    for level, keys in [("sequence", ("dataset", "site", "sequence")), ("site", ("dataset", "site")), ("dataset", ("dataset",))]:
        groups = {}
        for row in rows:
            groups.setdefault(tuple(row.get(key) for key in keys), []).append(row)
        summaries = []
        for group, items in groups.items():
            summary = dict(zip(keys, group))
            summary.update(frames=len(items), failed=sum(row["status"] == "failed" for row in items),
                           invalid_prediction=sum(row["status"] == "invalid_prediction" for row in items),
                           no_reference=sum(row["status"] == "no_reference" for row in items),
                           scored_frames=sum(row.get("AbsRel") is not None for row in items))
            for name in METRICS:
                values = [row[name] for row in items if row.get(name) is not None]
                summary[name] = float(np.mean(values)) if values else None
            summary.update({name: summary[machine_name] for name, machine_name in METRIC_ALIASES.items()})
            summaries.append(summary)
        write_csv(root / f"metrics/summary_{level}.csv", summaries,
                  [*keys, "frames", "failed", "invalid_prediction", "no_reference", "scored_frames", *CSV_METRICS])
    atomic_bytes(root / "manifests/backbone_cache.jsonl", b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in cache))
    times = [row["inference_s"] for row in runtimes if "inference_s" in row]
    runtime_summary = {"first_frame_inference_s": times[0] if times else None,
                       "median_inference_s": float(np.median(times)) if times else None,
                       "p95_inference_s": float(np.percentile(times, 95)) if times else None,
                       "saved_prediction_bytes": sum(info["outputs"][key]["bytes"] for info in cache for key in ("depth", "confidence", "intrinsics")),
                       "peak_allocated_bytes": max((row.get("peak_allocated_bytes") or 0 for row in runtimes), default=0),
                       "peak_reserved_bytes": max((row.get("peak_reserved_bytes") or 0 for row in runtimes), default=0),
                       "summary_weighting": "arithmetic mean over scored frame metrics at each level"}
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        runtime_summary["peak_process_rss_bytes"] = int(rss if sys.platform == "darwin" else rss * 1024)
    except ImportError:
        runtime_summary["peak_process_rss_bytes"] = None
    atomic_json(root / "runtime/summary.json", runtime_summary)
    return rows


class RunLock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.stream = self.path.open("a+b")
        if os.name == "nt":
            import msvcrt
            self.stream.seek(0)
            self.stream.write(b"0")
            self.stream.flush()
            self.stream.seek(0)
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *exc):
        self.stream.close()


class ConsoleLog:
    """Capture official model prints and warnings alongside runner messages."""
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a", encoding="utf-8", buffering=1)
        self.original_stdout, self.original_stderr = sys.stdout, sys.stderr

        class Tee:
            def __init__(self, original, destination):
                self.original, self.destination = original, destination

            def write(self, value):
                self.original.write(value)
                return self.destination.write(value)

            def flush(self):
                self.original.flush()
                self.destination.flush()

            def isatty(self):
                return False

            @property
            def encoding(self):
                return getattr(self.original, "encoding", "utf-8")

        sys.stdout = Tee(self.original_stdout, self.file)
        sys.stderr = Tee(self.original_stderr, self.file)
        return self

    def __exit__(self, exc_type, error, traceback):
        if error is not None:
            import traceback as traceback_module
            traceback_module.print_exception(exc_type, error, traceback, file=self.file)
        for handler in logging.getLogger().handlers:
            if getattr(handler, "stream", None) in (sys.stdout, sys.stderr):
                handler.setStream(self.original_stderr)
        sys.stdout, sys.stderr = self.original_stdout, self.original_stderr
        self.file.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--project", type=Path, default=Path(os.environ.get("AEROSTR_ROOT", "/root/AeroSTR")))
    result.add_argument("--source", type=Path)
    result.add_argument("--weights", type=Path)
    result.add_argument("--manifest", type=Path)
    result.add_argument("--dataset", action="append", help="Exact dataset name, repeatable")
    result.add_argument("--sequence", action="append", help="Exact sequence name, repeatable")
    result.add_argument("--limit", type=int, default=0, help="0 selects all matching frames")
    result.add_argument("--camera-mode", choices=["noK", "knownK"], default="noK")
    result.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    result.add_argument("--resolution-level", type=int, choices=range(10))
    result.add_argument("--resume", action="store_true")
    result.add_argument("--run-id")
    result.add_argument("--results-root", type=Path, help="Results parent on an explicitly selected storage volume")
    result.add_argument("--disk-reserve-gib", type=float, help="Explicit storage reserve, default is 20 percent of volume")
    result.add_argument("--visual-manifest", type=Path)
    result.add_argument("--panel-depth-max", type=float, default=100.0)
    result.add_argument("--panel-error-max", type=float, default=20.0)
    result.add_argument("--panel-relative-max", type=float, default=1.0)
    result.add_argument("--check-only", action="store_true")
    result.add_argument("--load-model", action="store_true", help="Also strict-load the model during check-only")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.limit < 0:
        raise ValueError("--limit must be >= 0")
    if args.disk_reserve_gib is not None and (not math.isfinite(args.disk_reserve_gib) or args.disk_reserve_gib < 1):
        raise ValueError("--disk-reserve-gib must be finite and at least 1")
    project = args.project.absolute()
    from aerostr_data.common import resolve_path
    source = resolve_path(project, args.source or "baselines/UniDepth")
    weights = resolve_path(project, args.weights or "checkpoints/UniDepthV2/vitb14")
    manifest = resolve_path(project, args.manifest or "experiments/manifests/targets.jsonl")
    visual_manifest = resolve_path(project, args.visual_manifest) if args.visual_manifest else project / "experiments/manifests/visualization.jsonl"
    if args.visual_manifest and not visual_manifest.is_file():
        raise FileNotFoundError(visual_manifest)
    visual_manifest = visual_manifest if visual_manifest.is_file() else None
    records = select_records(args, manifest)
    source_info = source_metadata(source)
    config, weights_info = checkpoint_metadata(weights)
    device = resolve_device(args.device)
    panel_ranges = [args.panel_depth_max, args.panel_error_max, args.panel_relative_max]
    if any(not math.isfinite(value) or value <= 0 for value in panel_ranges):
        raise ValueError("Panel maxima must be finite and positive")
    panel_ids = choose_panels(project, records, visual_manifest)
    adapter_dir = Path(__file__).parent / "aerostr_data"
    profile_path = project / "experiments/configs/data_profile.json"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Frozen data profile is required: {profile_path}")
    data_profile = json.loads(profile_path.read_text(encoding="utf-8"))
    runtime_info = hardware(device)
    identity = {"method": "UniDepthV2", "backbone": "vitb14", "protocol": PROTOCOL,
                "manifest_sha256": sha256(manifest), "selected_records_sha256": canonical_hash(records),
                "source": source_info, "weights": weights_info, "camera_mode": args.camera_mode,
                "precision": "official CUDA FP16 autocast" if device == "cuda" else "CPU FP32",
                "device": device, "resolution_level": args.resolution_level,
                "work_max_edge": 1024, "dataset_filter": sorted(args.dataset or []),
                "sequence_filter": sorted(args.sequence or []), "limit": args.limit,
                "panel_target_ids": panel_ids, "panel_ranges": panel_ranges,
                "runner_sha256": sha256(Path(__file__)),
                "data_profile": data_profile, "data_profile_sha256": sha256(profile_path),
                "adapter_sha256": {p.name: sha256(p) for p in sorted(adapter_dir.glob("*.py"))},
                "runtime_compatibility": RUNTIME_COMPATIBILITY,
                "numerical_runtime": {key: runtime_info[key] for key in (
                    "python", "torch", "cuda_runtime", "gpu", "gpu_compute_capability", "numpy", "xformers", "backbone_attention")},
                "constructor_override": {"model.pixel_encoder.pretrained": None}}
    identity_hash = canonical_hash(identity)
    if args.check_only:
        from aerostr_data.dataset import load_reference
        sample = records[0]
        with Image.open(resolve_path(project, sample["rgb_path"])) as image:
            if image.size != (sample["width"], sample["height"]):
                raise ValueError("Check sample RGB dimensions differ from manifest")
            image.load()
        depth, valid = load_reference(project, sample)
        if depth.shape != (sample["height"], sample["width"]) or valid.shape != depth.shape or depth.dtype != np.float32 or valid.dtype != np.bool_:
            raise ValueError("Reference adapter must return work-size float32 depth and boolean mask")
        sys.path.insert(0, str(source))
        from unidepth.models import UniDepthV2
        report = {"status": "checked", "selected_frames": len(records), "identity_sha256": identity_hash,
                  "weights": weights_info, "hardware": runtime_info, "sample_target": sample["target_id"],
                  "sample_valid_reference_pixels": int(valid.sum()), "strict_model_loaded": False}
        if args.load_model:
            model = load_model(config, weights, source, device, args.resolution_level)
            report.update(strict_model_loaded=True, parameters=sum(p.numel() for p in model.parameters()))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    run_id = args.run_id or f"{'-'.join(sorted(args.dataset or ['selected']))}-{args.camera_mode}-{identity_hash[:16]}"
    if component(run_id) != run_id:
        raise ValueError("--run-id must be a single safe ASCII path component")
    results_parent = args.results_root.absolute() if args.results_root else project / "results/UniDepthV2"
    root = results_parent / run_id
    # Dense arrays are incompressible budgeting targets. Include per-frame metadata and fixed panels.
    estimated = sum(8 * r["height"] * r["width"] + 16384 for r in records)
    estimated += sum(20 * r["height"] * r["width"] for r in records if r["target_id"] in panel_ids)
    reusable_bytes = 0
    if args.resume and root.is_dir():
        for record in records:
            committed = validate_committed(root, record, identity_hash, record["target_id"] in panel_ids)
            if committed and inputs_match(project, record, committed):
                reusable_bytes += 8 * record["height"] * record["width"] + 16384
                if record["target_id"] in panel_ids:
                    reusable_bytes += 20 * record["height"] * record["width"]
    required_free = max(0, estimated - reusable_bytes) * 1.25
    results_parent.mkdir(parents=True, exist_ok=True)
    volume = shutil.disk_usage(results_parent)
    free = volume.free
    reserve = args.disk_reserve_gib * 1024 ** 3 if args.disk_reserve_gib is not None else max(1024 ** 3, volume.total * 0.20)
    print(f"Selected {len(records)} frames. Estimated output {estimated / 1e9:.3f} GB, free {free / 1e9:.3f} GB")
    if free - required_free < reserve:
        raise OSError(f"Insufficient disk space for outputs plus {reserve / 1024 ** 3:.2f} GiB reserve")
    root.mkdir(parents=True, exist_ok=True)
    with RunLock(root / ".lock"):
        meta_path = root / "meta/run.json"
        if meta_path.exists():
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
            if previous["identity_sha256"] != identity_hash:
                raise ValueError("Run identity mismatch. Use a distinct run ID for different settings")
            if not args.resume:
                raise FileExistsError("Run already exists. Use --resume to validate and reuse committed frames")
        elif args.resume and any(path.name != ".lock" for path in root.iterdir()):
            raise ValueError("Cannot resume outputs without run identity metadata")
        for name in ("completion.json", "SHA256SUMS"):
            (root / name).unlink(missing_ok=True)
        metadata = {"identity_sha256": identity_hash, "identity": identity, "hardware": runtime_info,
                    "manifest_path": str(manifest), "source_path": str(source), "weights_path": str(weights),
                    "estimated_output_bytes": estimated,
                    "storage_policy": {"results_parent": str(results_parent), "reserve_bytes": reserve,
                                       "output_budget_multiplier": 1.25},
                    "metric_field_aliases": METRIC_ALIASES,
                    "metric_policy": "Natural logarithms, no alignment or depth clipping. Any invalid prediction on valid reference makes frame metrics null. Macro means report scored-frame support.",
                    "scope": "Single-frame depth/confidence/intrinsics, core metrics and fixed panels. Advanced geometry requires separate reference adapters."}
        atomic_json(meta_path, metadata)
        atomic_json(root / "meta/preprocess.json", {
            "input": "work-image RGB uint8 CHW, no runner resizing",
            "coordinate_convention": "half-integer pixel centers (u+0.5,v+0.5)",
            "resolution_level": args.resolution_level,
            "shape_constraints": config["data"]["augmentations"]["shape_constraints"],
            "normalization": "official ImageNet mean/std, input/255",
            "interpolation": "official bilinear/align_corners=False",
            "runtime_compatibility": RUNTIME_COMPATIBILITY,
            "output": "float32 optical z in metres at record height,width",
            "per_frame_geometry": "frames/**.json preprocess stores network shape, padding, native/work dimensions and K",
            "data_profile_sha256": identity["data_profile_sha256"]})
        atomic_bytes(root / "manifests/selected_targets.jsonl", b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in records))
        atomic_json(root / "manifests/fixed_visualizations.json", {"target_ids": panel_ids, "ranges": panel_ranges,
                                                                  "source": str(visual_manifest) if visual_manifest else "first selected frame per sequence"})
        with ConsoleLog(root / "logs/run.log"):
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                                handlers=[logging.StreamHandler()], force=True)
            import torch
            load_started = time.perf_counter()
            model = load_model(config, weights, source, device, args.resolution_level)
            synchronize(device)
            atomic_json(root / "runtime/model.json", {"model_load_s": time.perf_counter() - load_started,
                                                      "parameters": sum(p.numel() for p in model.parameters()),
                                                      "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                                                      "hardware": hardware(device),
                                                      "timing_boundary": "infer includes official preprocess, transfer and restore. CUDA synchronize immediately before/after infer. NPY copy/reference/scoring/save separate."})
            for index, record in enumerate(records):
                committed = validate_committed(root, record, identity_hash, record["target_id"] in panel_ids) if args.resume else None
                if committed and inputs_match(project, record, committed):
                    logging.info("Resume verified %s", record["target_id"])
                    continue
                try:
                    result = infer_frame(project, root, record, model, device, identity_hash,
                                         args.camera_mode, record["target_id"] in panel_ids, panel_ranges)
                    logging.info("%s/%s %s %s", index + 1, len(records), record["target_id"], result["status"])
                except Exception as error:
                    logging.exception("Frame failed %s", record["target_id"])
                    atomic_json(root / frame_paths(record)["frame"], {"target_id": record["target_id"],
                                "identity_sha256": identity_hash, "status": "failed", "error": repr(error)})
                    if device == "cuda":
                        torch.cuda.empty_cache()
            rows = export_tables(root, records, identity_hash, set(panel_ids))
            failed = sum(row["status"] in ("failed", "invalid_prediction") for row in rows)
            logging.info("Exported %s frame rows, %s failed/invalid predictions", len(rows), failed)
            for handler in logging.getLogger().handlers:
                handler.flush()
            hashes = {}
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.name not in (".lock", "completion.json", "SHA256SUMS") and not path.name.endswith(".tmp"):
                    hashes[path.relative_to(root).as_posix()] = sha256(path)
            atomic_bytes(root / "SHA256SUMS", "".join(f"{value}  {name}\n" for name, value in hashes.items()).encode())
            atomic_json(root / "completion.json", {"status": "complete" if failed == 0 else "completed_with_failures",
                        "identity_sha256": identity_hash, "selected_frames": len(records), "per_frame_rows": len(rows),
                        "valid_output_frames": sum(row["status"] != "failed" for row in rows),
                        "failed_or_invalid_frames": failed, "no_reference_frames": sum(row["status"] == "no_reference" for row in rows),
                        "sha256sums_sha256": sha256(root / "SHA256SUMS"), "files": hashes})
    print(f"Results saved to {root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
