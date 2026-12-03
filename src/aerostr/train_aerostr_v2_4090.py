"""Train and run sealed inference for AeroSTR-V2 (Canonical RQ Prior + Narrow Epipolar Cost Volume)."""

import argparse
from collections import defaultdict
import hashlib
import io
import math
from pathlib import Path
from statistics import mean
import time

import cv2
import numpy as np
import torch

from aerostr_geo_epipolar_4090 import (
    SourceMediaCache,
    compute_epipolar_features,
    compute_rq_compatible_prior,
    upgrade_bilateral_bundle,
)
from aerostr_graph_inputs_4090 import camera_index, frozen_anchor_path, pack, psc_for_window, subset_reconstructions
from aerostr_v2_4090 import AeroSTRV2, VARIANTS_V2, v2_loss
from data import digest, document, load_gt, load_inputs, target_digest, use_project_tools, verify, write_json
from evaluate_4090 import save_depth
from independent_source_geometry_4090 import bind_cameras
from model import prepare
import run
from teacher import panel, valid_depth
from train_aerostr_graph_4090 import buckets, epoch_rate, sample_epoch


HERE = Path(__file__).resolve().parent
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 5
EFFECTIVE_BATCH = 8
SOURCE_DROPOUT = 0.20
PRIOR_MODES = ("rq", "depthpro", "enhanced")


def load_rq_index(rq_dir):
    if rq_dir is None:
        return None
    seal = document(rq_dir / "seal.json")
    return {item["target_id"]: rq_dir / item["path"] for item in seal["files"]}, {
        item["target_id"]: item["sha256"] for item in seal["files"]
    }


def load_geo_prior(tid, rq_index, omega):
    if rq_index is None:
        return None
    paths, hashes = rq_index
    if tid not in paths:
        raise KeyError(f"Target {tid} missing from Stage-I RQ seal")
    path = paths[tid]
    verify(path, hashes[tid])
    with np.load(path, allow_pickle=False) as payload:
        prior = payload["depth"].astype(np.float32)
    if prior.shape != omega.shape or not np.array_equal(valid_depth(prior), omega):
        raise ValueError(f"Stage-I prior grid differs from base valid mask: {tid}")
    return prior


def reanchor_sample(sample, geo_prior=None, rgb_full=None, epipolar=None, upgrade_graph=True):
    """Anchor bundle residuals to Stage-I geo_prior, upgrade bilateral full-image kNN, and attach epipolar tensor."""
    out = dict(sample)
    if rgb_full is not None:
        out["rgb_full"] = rgb_full
    if epipolar is not None:
        out["epipolar"] = epipolar
    if geo_prior is None:
        return out
    out["geo_prior"] = geo_prior
    h, w = geo_prior.shape
    valid = np.asarray(out["raw_valid"], dtype=bool)
    grid_shape = sample.get("grid")
    bundles = []
    for bundle in out["bundles"]:
        if upgrade_graph and grid_shape is not None:
            bundles.append(
                upgrade_bilateral_bundle(
                    bundle,
                    geo_prior,
                    rgb_full,
                    grid_shape,
                    epipolar=epipolar,
                    base_depth=out.get("base"),
                )
            )
        else:
            updated = dict(bundle)
            track = np.array(bundle["track"], dtype=np.float32, copy=True)
            uv = np.asarray(bundle["uv"], dtype=np.float64)
            xi = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, w - 1)
            yi = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, h - 1)
            d_prior = geo_prior[yi, xi]
            ok = valid[yi, xi] & np.isfinite(d_prior) & (d_prior > 0)
            z = np.asarray(bundle["anchor_z"], dtype=np.float64)
            resid = np.where(ok, np.log(np.maximum(z, 1e-3)) - np.log(np.maximum(d_prior, 1e-3)), track[:, 0])
            track[:, 0] = np.clip(resid, -2.0, 2.0).astype(np.float32)
            updated["track"] = track
            bundles.append(updated)
    out["bundles"] = bundles
    return out


def compute_auroc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    pos = int(labels.sum())
    neg = int((~labels).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(scores, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = ranks[labels].sum()
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def protocol(args, manifest, model):
    files = (
        "aerostr_geo_epipolar_4090.py",
        "aerostr_v2_4090.py",
        "aerostr_graph_geometry_4090.py",
        "aerostr_graph_inputs_4090.py",
        Path(__file__).name,
    )
    return dict(
        variant=args.variant,
        prior_mode=args.prior_mode,
        fold=digest(manifest),
        frame_manifest_sha256=digest(args.frames),
        seed=args.seed,
        max_epochs=args.epochs,
        max_targets_per_flight=args.limit,
        effective_batch=EFFECTIVE_BATCH,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,
        source_dropout=SOURCE_DROPOUT,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        checkpoint_selection="lowest held-in flight macro (AbsRel + shape_error)",
        implementation=dict(run.implementation(), **{name: digest(HERE / name) for name in files}),
    )


class GtCache:
    """Compact RAM cache of SHA-256 verified sparse LiDAR ground truth after first read."""

    def __init__(self, root):
        self.root = root
        self._items = {}

    def get(self, row):
        tid = row["frame"]["target_id"]
        cached = self._items.get(tid)
        if cached is not None:
            shape, flat_idx, vals = cached
            truth = np.zeros(shape, dtype=np.float32)
            support = np.zeros(shape, dtype=bool)
            truth.ravel()[flat_idx] = vals
            support.ravel()[flat_idx] = True
            return truth, support
        truth, support = load_gt(row, self.root)
        flat_idx = np.flatnonzero(support).astype(np.uint32)
        vals = truth.ravel()[flat_idx].astype(np.float32).copy()
        self._items[tid] = (truth.shape, flat_idx, vals)
        return truth, support


def prepare_v2_inputs(
    row,
    root,
    derived,
    cameras,
    variant,
    source_ids,
    archive,
    rq_index,
    *,
    prior_mode="rq",
    media_cache=None,
    device="cpu",
):
    frame = row["frame"]
    all_ids = list(row["sources"])
    retained = all_ids if source_ids is None else list(source_ids)
    if retained != [key for key in all_ids if key in retained]:
        raise ValueError("Graph source windows must preserve the frozen ordering")

    if retained:
        if not row.get("anchor"):
            raise FileNotFoundError(f"Missing frozen anchor metadata: {frame['target_id']}")
        resolved_anc = frozen_anchor_path(row, root, derived, archive)
        expected = row["anchor"]["sha256"]
        verify(resolved_anc, expected)
        inputs_row = dict(row, anchor=dict(row["anchor"], path=str(resolved_anc.absolute())))
    else:
        resolved_anc = None
        expected = None
        inputs_row = dict(row, anchor=None)

    rgb, raw_depth, full_tracks = load_inputs(inputs_row, root, derived)
    rgb_full = (rgb.transpose(2, 0, 1) / 255.0).astype(np.float32)
    omega = valid_depth(raw_depth)
    tid = frame["target_id"]
    scale_mode = "psc" if prior_mode == "rq" else "anchor_irls"

    if not retained:
        sample = dict(
            base=raw_depth,
            psc_scale=1.0,
            raw_valid=omega,
            uv=np.empty((0, 2), np.float32),
            bundles=[],
        )
        geo_prior, _ = compute_rq_compatible_prior(
            raw_depth,
            None,
            psc_scale=1.0,
            has_sources=False,
            scale_mode=scale_mode,
        )
        return reanchor_sample(sample, geo_prior=geo_prior, rgb_full=rgb_full, epipolar=None, upgrade_graph=True)

    sidecar = resolved_anc.with_suffix(".json")
    metadata = document(sidecar if sidecar.is_file() else resolved_anc.resolve(strict=True).with_suffix(".json"))
    history = [cameras[key] for key in all_ids]
    bind_cameras(frame, history, metadata, expected)
    with np.load(resolved_anc, allow_pickle=False) as payload:
        psc_scale = float(payload["psc_scale"]) if retained == all_ids else psc_for_window(metadata, retained)
        observed_uv = payload["track_observation_uv"]
    if not np.isfinite(psc_scale) or psc_scale <= 0:
        raise ValueError("PSC initial scale must be finite and positive")

    base = raw_depth * np.float32(psc_scale)
    if not np.array_equal(valid_depth(base), omega) or not omega.any():
        raise ValueError("PSC changed the positive working grid")

    sample = dict(base=base, psc_scale=psc_scale, raw_valid=omega, uv=np.empty((0, 2), np.float32), bundles=[])
    prior_tracks = full_tracks
    if full_tracks is not None:
        common = prepare(rgb, base, full_tracks)
        if common["has_anchors"]:
            chosen = [cameras[key] for key in retained]
            active_tracks = full_tracks
            active_uv = observed_uv
            if retained != all_ids:
                cols = [0, *(all_ids.index(key) + 1 for key in retained)]
                active_tracks, active_uv = subset_reconstructions(frame, chosen, cols, full_tracks, observed_uv)
                prior_tracks = (
                    dict(active_tracks, psc_scale=psc_scale) if active_tracks is not None else None
                )
            if active_tracks is not None:
                dims = 2 if variant == "v2-2d" else 3
                _, graph = pack(
                    rgb,
                    base,
                    active_tracks,
                    active_uv,
                    frame,
                    chosen,
                    dims,
                    prepared=common if retained == all_ids else None,
                )
                sample = dict(
                    sample,
                    image=common["image"],
                    grid=common["grid"],
                    uv=common["uv"],
                    bundles=[] if graph is None else [graph],
                )
    elif retained != all_ids:
        prior_tracks = None

    if prior_mode == "rq" and rq_index is not None and retained == all_ids:
        geo_prior = load_geo_prior(tid, rq_index, omega)
    else:
        geo_prior, _ = compute_rq_compatible_prior(
            raw_depth,
            prior_tracks,
            psc_scale=psc_scale,
            has_sources=True,
            scale_mode=scale_mode,
        )

    epipolar = None
    if variant != "v2-no-epipolar" and media_cache is not None:
        source_views = media_cache.collect_views(
            row,
            retained,
            geo_prior.shape,
            tracks=full_tracks,
            observed_uv=observed_uv,
            all_source_ids=all_ids,
        )
        epipolar = compute_epipolar_features(
            frame,
            rgb_full,
            geo_prior,
            omega,
            source_views,
            device=device,
        )

    return reanchor_sample(sample, geo_prior=geo_prior, rgb_full=rgb_full, epipolar=epipolar, upgrade_graph=True)


def train_epoch(
    args, model, optimizer, train, grouped, root, derived, cameras, epoch, rq_index, media_cache, gt_cache=None
):
    model.train()
    for param_group in optimizer.param_groups:
        param_group["lr"] = epoch_rate(epoch, args.epochs)
    rng = np.random.default_rng([args.seed, epoch])
    selected = list(sample_epoch(grouped, len(train), rng))
    optimizer.zero_grad(set_to_none=True)
    stats = defaultdict(list)
    optimizer_steps = 0
    pending_gradients = False
    batch_size = 0

    for i, row in enumerate(selected, 1):
        if batch_size == 0:
            target_count = min(EFFECTIVE_BATCH, len(selected) - i + 1)
        dropped = rng.random(len(row["sources"])) < SOURCE_DROPOUT
        retained = [key for key, drop in zip(row["sources"], dropped, strict=True) if not drop]
        sample = prepare_v2_inputs(
            row,
            root,
            derived,
            cameras,
            args.variant,
            retained,
            args.archive,
            rq_index,
            prior_mode=args.prior_mode,
            media_cache=media_cache,
            device=args.device,
        )
        prediction, state = model(sample)
        truth, support = gt_cache.get(row) if gt_cache is not None else load_gt(row, root)
        loss, terms = v2_loss(prediction, state, sample, truth, support, args.variant)
        if loss is not None:
            for name, value in terms.items():
                stats[name].append(float(value.detach()))
            stats["total"].append(float(loss.detach()))
            if loss.requires_grad:
                (loss / target_count).backward()
                pending_gradients = True
        batch_size += 1
        if batch_size == target_count:
            if pending_gradients:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)
            pending_gradients = False
            batch_size = 0
        if i % 200 == 0:
            print(f"{args.variant} epoch {epoch + 1}, observed {i}/{len(train)}, updates {optimizer_steps}", flush=True)
    if not optimizer_steps:
        raise RuntimeError("No trainable AeroSTR-V2 windows in this epoch")
    return dict(optimizer_steps=optimizer_steps, losses={k: mean(v) for k, v in stats.items()})


@torch.inference_mode()
def evaluate(
    model, rows, root, derived, cameras, archive, rq_index, prior_mode="rq", media_cache=None, device="cpu", gt_cache=None
):
    model.eval()
    results = []
    prior_results = []
    learned_scores, geom_scores, good_labels = [], [], []
    gates = []
    for row in rows:
        sample = prepare_v2_inputs(
            row,
            root,
            derived,
            cameras,
            model.variant,
            None,
            archive,
            rq_index,
            prior_mode=prior_mode,
            media_cache=media_cache,
            device=device,
        )
        prediction, details = model(sample)
        truth, support = gt_cache.get(row) if gt_cache is not None else load_gt(row, root)
        score = run.score(prediction.cpu().numpy(), truth, support, sample["uv"])
        results.append(run.result_row(row, score))
        if "geo_prior" in sample and sample["geo_prior"] is not None:
            p_score = run.score(np.asarray(sample["geo_prior"], dtype=np.float32), truth, support, sample["uv"])
            prior_results.append(run.result_row(row, p_score))
        valid = np.asarray(sample["raw_valid"], dtype=bool)
        if valid.any():
            gates.append(float(details["gate"][valid].mean()))
        if details["groups"] and support.any():
            for bundle, group in zip(sample["bundles"], details["groups"], strict=True):
                uv = np.asarray(bundle["uv"])
                xi = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, support.shape[1] - 1)
                yi = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, support.shape[0] - 1)
                has_gt = support[yi, xi] & (truth[yi, xi] > 0.1)
                if has_gt.any():
                    err = np.abs(np.log(bundle["anchor_z"][has_gt]) - np.log(truth[yi[has_gt], xi[has_gt]]))
                    is_bad = err > math.log(1.1)
                    learned_scores.append(-group["reliability"].cpu().numpy()[has_gt])
                    geom_scores.append(-bundle["quality"][has_gt])
                    good_labels.append(is_bad)

    aggregate = run.summary(results)
    if prior_results:
        aggregate["stage1_prior_flight_macro"] = run.summary(prior_results)["flight_macro"]
    absrels = sorted([r["AbsRel"] for r in results if r["AbsRel"] is not None], reverse=True)
    top5 = max(1, math.ceil(0.05 * len(absrels))) if absrels else 0
    aggregate["worst_5pct_absrel"] = float(mean(absrels[:top5])) if top5 else None
    aggregate["mean_gate"] = float(mean(gates)) if gates else None
    if good_labels:
        all_labels = np.concatenate(good_labels)
        aggregate["learned_error_auroc"] = compute_auroc(np.concatenate(learned_scores), all_labels)
        aggregate["geometric_error_auroc"] = compute_auroc(np.concatenate(geom_scores), all_labels)
    return results, aggregate


def fit(args):
    use_project_tools(args.archive)
    root, derived, manifest, rows = run.context(args)
    train_rows = [r for r in rows if r["role"] == "train"]
    val_rows = [r for r in rows if r["role"] == "validation"]
    if args.limit:
        train_rows, val_rows = panel(train_rows, args.limit), panel(val_rows, args.limit)
    if not train_rows or not val_rows or any(r["state"] == "missing" for r in train_rows + val_rows):
        raise ValueError("AeroSTR-V2 training requires materialized geometry")
    cameras = camera_index(args.frames, train_rows + val_rows)
    rq_train_idx = load_rq_index(args.rq_train) if (args.prior_mode == "rq" and args.rq_train) else None
    rq_val_idx = load_rq_index(args.rq_val) if (args.prior_mode == "rq" and args.rq_val) else None
    media_cache = (
        None
        if args.variant == "v2-no-epipolar"
        else SourceMediaCache(args.frames, train_rows + val_rows, root, args.archive, args.base_manifest)
    )
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = AeroSTRV2(args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    binding = protocol(args, manifest, model)
    output = args.run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bound = output / "protocol.json"
    last = output / "last.pt"
    start, best, history = 0, math.inf, []
    if bound.is_file() and document(bound) != binding:
        raise ValueError("AeroSTR-V2 run directory belongs to a different protocol")
    if args.resume:
        state = torch.load(last, map_location=device, weights_only=True)
        if state["binding"] != binding:
            raise ValueError("Resume protocol differs from checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, history = state["epoch"], state["best"], state["history"]
    elif last.exists():
        raise FileExistsError("Use --resume for an existing AeroSTR-V2 checkpoint")
    write_json(bound, binding)
    grouped = buckets(train_rows)
    gt_cache = GtCache(root)
    for epoch in range(start, args.epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stats = train_epoch(
            args,
            model,
            optimizer,
            train_rows,
            grouped,
            root,
            derived,
            cameras,
            epoch,
            rq_train_idx,
            media_cache,
            gt_cache=gt_cache,
        )
        seconds = time.perf_counter() - started
        val_scores, aggregate = evaluate(
            model,
            val_rows,
            root,
            derived,
            cameras,
            args.archive,
            rq_val_idx,
            prior_mode=args.prior_mode,
            media_cache=media_cache,
            device=args.device,
            gt_cache=gt_cache,
        )
        abs_val = aggregate["flight_macro"]["AbsRel"]
        shape_val = aggregate["flight_macro"]["shape_error"]
        value = abs_val + shape_val
        record = dict(
            epoch=epoch + 1,
            **stats,
            validation=aggregate,
            selection_score=value,
            training_seconds=seconds,
            elapsed_seconds=time.perf_counter() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        )
        history.append(record)
        improved = value < best
        best = min(best, value)
        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            binding=binding,
            epoch=epoch + 1,
            best=best,
            history=history,
        )
        if improved:
            run.save_checkpoint(output / "best.pt", state)
        run.save_checkpoint(last, state)
        write_json(output / "history.json", history)
        write_json(output / f"validation_epoch_{epoch + 1:02d}.json", val_scores)
        s1_abs = aggregate.get("stage1_prior_flight_macro", {}).get("AbsRel")
        s1_shape = aggregate.get("stage1_prior_flight_macro", {}).get("shape_error")
        print(
            f"{args.variant} epoch {epoch + 1}: score={value:.6f}, AbsRel={abs_val:.6f} (Stage1={s1_abs}), "
            f"shape={shape_val:.6f} (Stage1={s1_shape}), "
            f"shape_out={aggregate['flight_macro']['shape_outside']:.6f}, "
            f"gate={aggregate.get('mean_gate')}, "
            f"auroc={aggregate.get('learned_error_auroc')} vs geom={aggregate.get('geometric_error_auroc')}",
            flush=True,
        )


@torch.inference_mode()
def predict(args):
    use_project_tools(args.archive)
    use_project_tools(args.root)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    manifest = document(args.manifest)
    rows = manifest[args.domain] if args.domain else [r for r in manifest["rows"] if r["role"] == args.role]
    cameras = camera_index(args.frames, rows)
    content = args.model.read_bytes()
    checkpoint = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    variant = checkpoint["binding"]["variant"]
    prior_mode = args.prior_mode or checkpoint["binding"].get("prior_mode", "rq")
    rq_idx = load_rq_index(args.rq_dir) if (prior_mode == "rq" and args.rq_dir) else None
    media_cache = (
        None
        if variant == "v2-no-epipolar"
        else SourceMediaCache(args.frames, rows, args.root, args.archive, args.base_manifest)
    )
    model = AeroSTRV2(variant).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    args.run.mkdir(parents=True, exist_ok=True)
    prior_out_dir = args.save_stage1_dir
    if prior_out_dir is not None:
        prior_out_dir.mkdir(parents=True, exist_ok=True)
    order = [r["frame"]["target_id"] for r in rows]
    scope = dict(
        manifest_sha256=digest(args.manifest),
        checkpoint_sha256=hashlib.sha256(content).hexdigest(),
        ordered_ids=order,
        variant=variant,
        prior_mode=prior_mode,
        epoch=checkpoint["epoch"],
        seed=checkpoint["binding"]["seed"],
    )
    write_json(args.run / "prediction_scope.json", scope)
    files, prior_files = [], []
    for i, row in enumerate(rows, 1):
        tid = row["frame"]["target_id"]
        key = target_digest(tid)
        depth_path = args.run / f"{key}.npz"
        sample = prepare_v2_inputs(
            row,
            args.root,
            args.derived,
            cameras,
            variant,
            None,
            args.archive,
            rq_idx,
            prior_mode=prior_mode,
            media_cache=media_cache,
            device=args.device,
        )
        pred, _ = model(sample)
        uv_arr = np.asarray(sample["uv"])
        save_depth(depth_path, pred.cpu().numpy().astype(np.float32), uv_arr)
        files.append(dict(target_id=tid, path=depth_path.name, sha256=digest(depth_path)))
        if prior_out_dir is not None and "geo_prior" in sample:
            p_path = prior_out_dir / f"{key}.npz"
            save_depth(p_path, np.asarray(sample["geo_prior"], dtype=np.float32), uv_arr)
            prior_files.append(dict(target_id=tid, path=p_path.name, sha256=digest(p_path)))
        if i % 250 == 0:
            print(f"V2 predictions {i}/{len(rows)}", flush=True)
    write_json(args.run / "sealed.json", dict(scope=scope, files=files))
    if prior_out_dir is not None:
        write_json(prior_out_dir / "sealed.json", dict(scope=dict(scope, stage=f"Stage1-{prior_mode}"), files=prior_files))
    print(f"Sealed V2 {len(files)} targets (prior_mode={prior_mode})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train")
    for key in ("root", "derived", "archive", "frames", "run"):
        tr.add_argument(f"--{key}", type=Path, required=True)
    tr.add_argument("--rq-train", type=Path, help="Optional sealed Stage-I RQ training directory")
    tr.add_argument("--rq-val", type=Path, help="Optional sealed Stage-I RQ validation directory")
    tr.add_argument("--base-manifest", type=Path, help="Optional foundation depth JSONL manifest for source MVS consistency")
    tr.add_argument("--prior-mode", choices=PRIOR_MODES, default="rq")
    tr.add_argument("--variant", choices=VARIANTS_V2, default="v2")
    tr.add_argument("--device", default="cuda:0")
    tr.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
    tr.add_argument("--epochs", type=int, default=12)
    tr.add_argument("--threads", type=int, default=2)
    tr.add_argument("--limit", type=int)
    tr.add_argument("--resume", action="store_true")

    pr = sub.add_parser("predict")
    for key in ("root", "derived", "archive", "frames", "manifest", "model", "run"):
        pr.add_argument(f"--{key}", type=Path, required=True)
    pr.add_argument("--rq-dir", type=Path, help="Optional sealed Stage-I RQ prediction directory")
    pr.add_argument("--base-manifest", type=Path, help="Optional foundation depth JSONL manifest for source MVS consistency")
    pr.add_argument("--prior-mode", choices=PRIOR_MODES, help="Override checkpoint prior_mode if needed")
    pr.add_argument("--save-stage1-dir", type=Path, help="Optional directory to seal Stage-I predictions simultaneously")
    pr.add_argument("--role", default="test")
    pr.add_argument("--domain")
    pr.add_argument("--device", default="cuda:0")
    pr.add_argument("--threads", type=int, default=2)

    args = parser.parse_args()
    if args.command == "train":
        fit(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
