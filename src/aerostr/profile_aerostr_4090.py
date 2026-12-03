"""Profile the frozen RGB-to-depth pipeline and its learned postprocessing on one GPU."""
import argparse
from collections import OrderedDict
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from aerostr_graph_4090 import AeroSTRGraph
from aerostr_graph_inputs_4090 import pack
from data import digest, document, locate, verify, write_json
from model import AeroSTR, prepare
from rq_residual_4090 import RQResidual
from run_rq_control import rq_function
from teacher import valid_depth


def timed(function, device):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = function()
    torch.cuda.synchronize(device)
    return value, time.perf_counter() - start


def rgb_frame(root, archive, record):
    from aerostr_data.dataset import load_rgb

    try:
        path = locate(root, record["rgb_path"])
    except FileNotFoundError:
        path = locate(archive, record["rgb_path"])
    frame = {**record, "rgb_path": str(path.resolve())}
    return frame, load_rgb(root, frame)


def profile_geometry(loader, frames, features, metadata, device):
    matching_s = 0.0

    def measure_match(target, source):
        nonlocal matching_s
        matched, elapsed = timed(lambda: loader.matcher.match(target, source), device)
        matching_s += elapsed
        return matched

    # The frozen geometry pool uses the loader only for its pair matcher.
    geometry_loader = SimpleNamespace(matcher=SimpleNamespace(match=measure_match))
    pool, elapsed = timed(
        lambda: type(loader)._geometry_pool(geometry_loader, frames, features, metadata), device)
    return pool, elapsed, matching_s


def graph_input(rgb, raw, psc, anchors, observed, target, history):
    base = raw * np.float32(psc)
    valid = valid_depth(raw)
    if not np.array_equal(valid_depth(base), valid) or not valid.any():
        raise ValueError("PSC changed the positive working grid")
    sample, graph = pack(rgb, base, anchors, observed, target, history, 3)
    return dict(sample, raw_valid=valid, psc_scale=psc, bundles=[] if graph is None else [graph])


def graph_output(model, sample, rq_depth, device):
    marks = {}

    def mark(name):
        def record(*_):
            torch.cuda.synchronize(device)
            marks[name] = time.perf_counter()
        return record

    # Forward hooks keep the timed graph identical to the training checkpoint's code.
    hooks = (model.image.register_forward_pre_hook(mark("image_start")),
             model.image.register_forward_hook(mark("image_end")),
             model.decode.register_forward_pre_hook(mark("decode_start")))
    try:
        depth, _ = model(sample)
        mark("graph_end")()
    finally:
        for hook in hooks:
            hook.remove()
    times = dict(image_encoding_s=0.0, structure_s=0.0, dense_decode_s=0.0)
    if sample["bundles"]:
        times.update(image_encoding_s=marks["image_end"] - marks["image_start"],
                     structure_s=marks["decode_start"] - marks["image_end"],
                     dense_decode_s=marks["graph_end"] - marks["decode_start"])

    scale_shift = None
    if rq_depth is not None:
        valid = sample["raw_valid"]
        if rq_depth.shape != depth.shape or not np.array_equal(valid_depth(rq_depth), valid):
            raise ValueError("RQ and the graph must use the same positive working grid")
        mask = torch.as_tensor(valid, device=depth.device)
        rq = torch.as_tensor(rq_depth, device=depth.device)
        shift = rq[mask].double().log().mean() - depth[mask].double().log().mean()
        depth = torch.where(mask, depth * shift.exp().to(depth.dtype), depth)
        scale_shift = float(shift)
    return depth.cpu().numpy(), scale_shift, times


def profile_frame(row, loader, backbone, rq, rq_config, model, args, feature_cache=None):
    torch.cuda.synchronize(args.device)
    torch.cuda.reset_peak_memory_stats(args.device)
    end_to_end = time.perf_counter()
    frame = row["frame"]
    sources = [loader.frames[key] for key in loader.sources[frame["target_id"]]]
    if loader.sources[frame["target_id"]] != row["sources"]:
        raise ValueError(f"Timing source window differs: {frame['target_id']}")
    (target, rgb), target_rgb_s = timed(lambda: rgb_frame(args.root, args.archive, frame), args.device)

    def base_prediction():
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        return backbone.infer(tensor)["depth"][0, 0].detach().float().cpu().numpy()

    base, backbone_s = timed(base_prediction, args.device)
    if base.shape != rgb.shape[:2] or not np.isfinite(base).all() or not (base > 0).all():
        raise ValueError(f"Invalid raw depth on the working grid: {frame['target_id']}")
    decoded, source_rgb_s = timed(lambda: [rgb_frame(args.root, args.archive, s) for s in sources], args.device)
    all_frames = [target, *(f for f, _ in decoded)]
    all_rgbs = [rgb, *(im for _, im in decoded)]
    cache_hits = 0

    def features():
        nonlocal cache_hits
        computed = []
        for record, image in zip(all_frames, all_rgbs, strict=True):
            identity = loader._image_identity(record)
            key = record["target_id"], identity["file_sha256"], identity["transform_sha256"]
            if feature_cache is not None and key in feature_cache:
                item = feature_cache[key]
                feature_cache.move_to_end(key)
                cache_hits += 1
            else:
                item = loader._features(image, identity)
                if item[1]["cache_hit"]:
                    raise ValueError("Profiling unexpectedly read the persistent matcher cache")
                if feature_cache is not None:
                    feature_cache[key] = item
                    if len(feature_cache) > 64:
                        feature_cache.popitem(last=False)
            computed.append(item)
        return computed

    if sources:
        values, extraction_s = timed(features, args.device)
        args_pool = ([value for value, _ in values], [meta for _, meta in values])
    else:
        args_pool, extraction_s = ([{"keypoints": np.empty((1, 0, 2), np.float32)}], []), 0.0
    (geometry_tracks, geometry), geometry_s, matching_s = profile_geometry(loader, all_frames, *args_pool,
                                                                            args.device)
    from external_models.anchors import photometric_scale

    (psc, _, _), psc_s = timed(lambda: photometric_scale(target, all_frames[1:], rgb, all_rgbs[1:],
                                                         base, loader.psc), args.device)
    anchors = {**geometry_tracks, "psc_scale": psc} if geometry["accepted_track_count"] else None
    task = {"target": target, "sources": all_frames[1:], "psc_g1": psc}
    graph = isinstance(model, AeroSTRGraph)
    needs_rq = not graph or args.graph_scale == "rq"
    rq_depth, rq_mode, rq_s = None, None, 0.0
    if needs_rq:
        (rq_depth, rq_info), rq_s = timed(lambda: rq(task, dict(D=base, A=anchors, Ds=[], rgb=rgb), rq_config, {}),
                                         args.device)
        rq_depth = np.asarray(rq_depth, dtype=np.float32)
        rq_mode = rq_info["mode"]
    packing_s, residual_s = 0.0, 0.0
    status = "ok"
    graph_stats = {}
    if graph:
        sample, packing_s = timed(lambda: graph_input(rgb, base, psc, anchors,
                                                      geometry_tracks["track_observation_uv"], target,
                                                      all_frames[1:]), args.device)
        (depth, scale_shift, model_times), residual_s = timed(
            lambda: graph_output(model, sample, rq_depth, args.device), args.device)
        used_anchors = len(sample["uv"])
        status = "invalid_depth" if not np.array_equal(valid_depth(depth), sample["raw_valid"]) else "ok"
        graph_stats = dict(graph_anchors=used_anchors, fallback=used_anchors == 0, rq_log_shift=scale_shift,
                           graph_build_s=packing_s, graph_finalize_s=residual_s - sum(model_times.values()),
                           **model_times)
    elif model is not None:
        sample_base = rq_depth if model.variant.startswith("rq-") else base
        sample, packing_s = timed(lambda: prepare(rgb, sample_base.astype(np.float32, copy=False), anchors), args.device)
        depth, residual_s = timed(lambda: model(sample)[0].cpu().numpy(), args.device)
        if not np.isfinite(depth).all() or not (depth > 0).all():
            raise ValueError(f"Invalid learned prediction: {frame['target_id']}")
    rgb_depth_s = target_rgb_s + backbone_s
    geometric_s = rgb_depth_s + source_rgb_s + extraction_s + geometry_s
    rq_total_s = geometric_s + psc_s + rq_s
    candidate_base_s = rq_total_s if model is not None and model.variant.startswith("rq-") else geometric_s
    if graph:
        candidate_base_s = rq_total_s
    result = dict(target_id=frame["target_id"], source_ids=row["sources"], sources=len(sources),
                  work_shape=list(rgb.shape[:2]), anchors=geometry["accepted_track_count"], status=status,
                  feature_cache_hits=cache_hits, rq_mode=rq_mode, target_rgb_s=target_rgb_s, backbone_s=backbone_s,
                  source_rgb_s=source_rgb_s, source_depth_s=0.0, extraction_s=extraction_s,
                  matching_s=matching_s, triangulation_s=geometry_s - matching_s,
                  matching_triangulation_s=geometry_s, psc_s=psc_s, rq_s=rq_s,
                  packing_s=packing_s, residual_s=residual_s, rgb_depth_s=rgb_depth_s,
                  candidate_pipeline_s=candidate_base_s + packing_s + residual_s,
                  combined_wall_s=time.perf_counter() - end_to_end,
                  peak_bytes=int(torch.cuda.max_memory_allocated(args.device)),
                  reserved_bytes=int(torch.cuda.max_memory_reserved(args.device)),
                  **graph_stats)
    if needs_rq:
        result["rq_pipeline_s"] = rq_total_s
    return result


def timings(rows):
    return {key: dict(median=median(r[key] for r in rows),
                      p90=float(np.quantile([r[key] for r in rows], .9)),
                      p95=float(np.quantile([r[key] for r in rows], .95)))
            for key in rows[0] if key.endswith("_s")}


def memory_and_failures(rows):
    failures = sum(row["status"] != "ok" for row in rows)
    return dict(peak_bytes=max(row["peak_bytes"] for row in rows),
                reserved_bytes=max(row["reserved_bytes"] for row in rows),
                failures=failures, failure_rate=failures / len(rows),
                fallbacks=sum(row.get("fallback", False) for row in rows))


def gpu_peers():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    return sorted({int(line.strip()) for line in output.splitlines() if line.strip()} - {os.getpid()})


def main():
    setup_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive", "manifest", "sources", "rq-source", "rq-settings", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--weight", type=Path)
    parser.add_argument("--graph-scale", choices=("native", "rq"))
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda:0")
    parser.add_argument("--role", choices=("validation", "test"), default="validation")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0:
        parser.error("Expected positive samples and nonnegative warmups")
    requested_warmup = args.warmup
    if not args.smoke:
        args.warmup = max(20, args.warmup)
    peers_before = gpu_peers()
    if peers_before and not args.smoke:
        raise RuntimeError(f"Formal GPU timing requires an exclusive window. GPU peers: {peers_before}")

    sys.path.insert(0, str(args.archive / "tools"))
    from external_models.anchors import create_anchor_loader
    from run_unidepth import PINNED_COMMIT, checkpoint_metadata, hardware, load_model

    arch_source = args.sources / "UniDepth"
    commit = subprocess.check_output(["git", "-C", str(arch_source), "rev-parse", "HEAD"], text=True).strip()
    if commit != PINNED_COMMIT:
        raise ValueError("Backbone source does not match the frozen checkpoint protocol")
    python_sources = sorted(p.relative_to(arch_source) for p in (arch_source / "unidepth").rglob("*.py"))
    source_hashes = {p.as_posix(): digest(arch_source / p) for p in python_sources}
    if any(digest(args.archive / "baselines" / "UniDepth" / p) != source_hashes[p.as_posix()]
           for p in python_sources):
        raise ValueError("Mounted backbone source files differ from the profiling copy")
    weights = args.archive / "checkpoints" / "UniDepthV2" / "vitb14"
    receipt = document(weights / "weights_manifest.json")
    for item in receipt["files"]:
        verify(weights / item["name"], item["sha256"])
    config, weights_identity = checkpoint_metadata(weights)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    backbone = load_model(config, weights, arch_source, "cuda", None).requires_grad_(False)
    loader = create_anchor_loader(args.archive, dict(matcher_repo=str(args.sources / "LightGlue"),
                                  anchors_cache_root=str(args.output.parent / "profile_anchor_scratch"),
                                  matcher_device=args.device, max_cached_feature_frames=0,
                                  max_feature_cache_gib=0))
    loader.matcher._load_models()
    rq_config = document(args.rq_settings)["best_any_config"]
    if rq_config["transfer"] or not rq_config["quality"] or rq_config["scale"] != "psc":
        raise ValueError("Expected archived RQ settings")
    rq = rq_function(args.rq_source)
    model, checkpoint_info = None, None
    if args.weight:
        state = torch.load(args.weight, map_location="cpu", weights_only=True)
        variant = state["binding"]["variant"]
        if variant == "graph":
            if args.graph_scale is None:
                parser.error("A graph checkpoint requires an explicit --graph-scale")
            factory = AeroSTRGraph
        else:
            factory = RQResidual if variant.startswith("rq-") else AeroSTR
        model = factory(variant).to(args.device).eval()
        model.load_state_dict(state["model"])
        checkpoint_info = dict(sha256=digest(args.weight), variant=variant, epoch=state["epoch"],
                               parameters=sum(p.numel() for p in model.parameters()))
    if args.graph_scale is not None and not isinstance(model, AeroSTRGraph):
        parser.error("--graph-scale requires a complete AeroSTR graph checkpoint")
    roster = [r for r in document(args.manifest)["rows"] if r["role"] == args.role]
    if args.smoke:
        roster = [r for r in roster if len(r["sources"]) == 3]
    roster.sort(key=lambda row: (row["frame"]["sequence"], row["frame"]["order"]))
    if len(roster) < args.samples + args.warmup:
        raise ValueError("Insufficient targets for fixed timing cohort")
    panel = roster[:args.samples + args.warmup]
    setup_s = time.perf_counter() - setup_started
    rolling = OrderedDict()
    with torch.inference_mode():
        measured = [profile_frame(row, loader, backbone, rq, rq_config, model, args)
                    for row in panel]
        steady = [profile_frame(row, loader, backbone, rq, rq_config, model, args, rolling)
                  for row in panel]
    peers_after = gpu_peers()
    if peers_after and not args.smoke:
        raise RuntimeError(f"Other GPU work started during the timing window. GPU peers: {peers_after}")
    durations = measured[args.warmup:]
    steady_durations = steady[args.warmup:]
    work_shapes = sorted({tuple(row["work_shape"]) for row in measured})
    if len(work_shapes) != 1:
        raise ValueError("The timing panel must have one working resolution")
    aggregate = timings(durations)
    result = dict(smoke=args.smoke, manifest_sha256=digest(args.manifest), hardware=hardware("cuda"),
                  checkpoint=checkpoint_info, source_commit=commit, source_hashes=source_hashes,
                  backbone_weights=weights_identity, matcher=loader.matcher.identity,
                  rq_source_sha256=digest(args.rq_source), rq_config=rq_config,
                  benchmark_sha256=digest(Path(__file__)), setup_s=setup_s,
                  graph_scale=args.graph_scale, batch_size=1, max_history=3,
                  work_shape=work_shapes[0], disk_cache_used=False,
                  source_depth_required=False, model_code_sha256=(
                      digest(Path(sys.modules[AeroSTRGraph.__module__].__file__)) if args.graph_scale else None),
                  cold_first_target_s=setup_s + measured[0]["combined_wall_s"],
                  warmup_requested=requested_warmup, warmup_used=args.warmup,
                  frozen_parameters=dict(backbone=sum(p.numel() for p in backbone.parameters()),
                                         matcher=loader.matcher.runtime_identity["parameter_count"]),
                  training_overlap_allowed_in_smoke=True, warmup=measured[:args.warmup],
                  gpu_peers_before=peers_before, gpu_peers_after=peers_after,
                  rows=durations, summary=aggregate, resources=memory_and_failures(durations),
                  rolling_cache_frame_limit=64,
                  rolling_feature_cache_bytes=sum(arr.nbytes for item, _ in rolling.values() for arr in item.values()),
                  rolling_warmup=steady[:args.warmup], rolling_rows=steady_durations,
                  rolling_summary=timings(steady_durations),
                  rolling_resources=memory_and_failures(steady_durations))
    write_json(args.output, result)
    print(len(durations), aggregate, flush=True)


if __name__ == "__main__":
    main()
