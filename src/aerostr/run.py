"""CPU verification, supervised training and sealed prediction for the AMtown fold."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

from data import CONFIG as C, HERE, digest, document, load_gt, load_inputs, target_digest, use_project_tools, verify, write_json
from model import AeroSTR, prepare, training_loss
from teacher import label_path, panel


def implementation():
    return {name: digest(HERE / name) for name in
            ("data.py", "teacher.py", "model.py", "run.py", "design.json")}


def context(args):
    root, derived = args.root.resolve(), args.derived.resolve()
    use_project_tools(root)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    manifest = derived / "fold.json"
    fold = document(manifest)
    if fold["design_sha256"] != digest(HERE / "design.json"):
        raise RuntimeError("Fold manifest belongs to a different design")
    verify(root / "experiments/configs/data_profile.json", fold["reference_profile_sha256"])
    return root, derived, manifest, fold["rows"]


def load_sample(row, root, derived):
    return prepare(*load_inputs(row, root, derived))


def labels_for(row, derived, labelled_targets):
    if row["frame"]["target_id"] not in labelled_targets:
        return None
    path = label_path(derived, row)
    verify(path, labelled_targets[row["frame"]["target_id"]])
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in ("cell", "group", "gain", "teacher_ids")}


def score(pred, gt, mask, uv):
    from run_unidepth import score_depth

    result = score_depth(pred, gt, mask)
    outside_error = None
    outside_support = 0
    if result["AbsRel"] is not None:
        y, x = np.nonzero(mask)
        points = np.column_stack((x + .5, y + .5))
        outside = (cKDTree(uv).query(points)[0] > C["support_near_px"]
                   if len(uv) else np.ones(len(points), dtype=bool))
        delta = np.log(pred[mask].astype(np.float64)) - np.log(gt[mask].astype(np.float64))
        outside_support = int(outside.sum())
        if outside_support:
            outside_error = float(np.mean(np.abs(delta[outside] - np.median(delta))))
    return dict(result, shape_outside=outside_error, outside_pixels=outside_support, anchor_count=len(uv))


def result_row(row, metrics):
    return dict(target_id=row["frame"]["target_id"], flight=row["frame"]["sequence"],
                input_state=row["state"], **metrics)


def summary(rows):
    by_flight = defaultdict(list)
    for row in rows:
        by_flight[row["flight"]].append(row)
    fields = ("AbsRel", "RMSE_m", "delta1", "shape_error", "shape_outside")
    flight = {}
    for name, group in sorted(by_flight.items()):
        stats = {}
        for metric in fields:
            values = [r[metric] for r in group if r[metric] is not None]
            stats[metric] = float(np.mean(values)) if len(values) == len(group) else None
            stats[metric + "_frames"] = len(values)
        flight[name] = {"frames": len(group), **stats}
    macro = {}
    for metric in fields:
        values = [stats[metric] for stats in flight.values()]
        macro[metric] = float(np.mean(values)) if values and all(v is not None for v in values) else None
    values = [r["AbsRel"] for r in rows if r["AbsRel"] is not None]
    p90 = float(np.quantile(values, .9)) if values and len(values) == len(rows) else None
    return dict(flight=flight, flight_macro=macro, frame_p90_absrel=p90, frames=len(rows),
                absrel_scored=len(values), no_anchor=sum(not r["anchor_count"] for r in rows))


@torch.inference_mode()
def evaluate(model, rows, root, derived):
    model.eval()
    output = []
    for row in rows:
        sample = load_sample(row, root, derived)
        pred, _ = model(sample)
        prediction = pred.cpu().numpy()
        gt, valid = load_gt(row, root)
        output.append(result_row(row, score(prediction, gt, valid, sample["uv"])))
    return output


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run_training(args):
    root, derived, manifest, rows = context(args)
    train = [r for r in rows if r["role"] == "train"]
    val = [r for r in rows if r["role"] == "validation"]
    if any(r["state"] == "missing" for r in rows):
        raise ValueError("Geometry is unresolved in the fold manifest")
    if args.limit:
        train, val = panel(train, args.limit), panel(val, args.limit)
    labelled = {}
    label_sha = None
    if args.variant == "C":
        label_file = derived / "labels_full.json"
        ledger = document(label_file)
        if ledger["fold_sha256"] != digest(manifest):
            raise ValueError("Auxiliary label ledger and input fold differ")
        labelled = {r["target_id"]: r["sha256"] for r in ledger["rows"]
                    if r["role"] == "train" and r["status"] == "labelled"}
        label_sha = digest(label_file)
        if not labelled:
            raise ValueError("C has no auxiliary training labels")
    output = args.run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "last.pt"
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = AeroSTR(args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C["learning_rate"], weight_decay=1e-4)
    binding = dict(variant=args.variant, seed=args.seed, fold=digest(manifest), label_sha256=label_sha,
                   max_targets_per_flight=args.limit, implementation=implementation())
    start, best, history = 0, math.inf, []
    if args.resume:
        state = torch.load(checkpoint, map_location=args.device, weights_only=True)
        if state["binding"] != binding:
            raise ValueError("Resume configuration differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, history = state["epoch"], state["best"], state["history"]
    elif checkpoint.exists():
        raise FileExistsError(f"Use --resume or a fresh run directory: {checkpoint}")
    if start >= args.epochs:
        print(f"{output} already at epoch {start}")
        return
    for epoch in range(start, args.epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        made, aux_count, losses = 0, 0, []
        order = np.random.default_rng(args.seed + epoch).permutation(len(train))
        for n, i in enumerate(order, 1):
            row = train[i]
            sample = load_sample(row, root, derived)
            pred, logits = model(sample)
            gt, valid = load_gt(row, root)
            labels = labels_for(row, derived, labelled)
            loss, used = training_loss(pred, logits, sample, gt, valid, labels, args.variant)
            if loss is not None and loss.requires_grad:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2., error_if_nonfinite=True)
                optimizer.step()
                made += 1
                aux_count += used or 0
                losses.append(loss.detach().item())
            if n % 200 == 0:
                print(args.variant, epoch + 1, f"{n}/{len(order)}", made, aux_count,
                      f"{time.perf_counter() - started:.1f}s", flush=True)
        if not made or (args.variant == "C" and not aux_count):
            raise RuntimeError("No effective optimizer steps or auxiliary examples")
        train_seconds = time.perf_counter() - started
        peak_allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        metrics = evaluate(model, val, root, derived)
        aggregate = summary(metrics)
        metric = aggregate["flight_macro"]["AbsRel"]
        if metric is None:
            raise RuntimeError("A validation frame lacks a valid metric. Inspect the entire denominator.")
        entry = dict(epoch=epoch + 1, train_targets=len(train), steps=made, auxiliary_examples=aux_count,
                     train_loss=float(np.mean(losses)), validation=aggregate,
                     training_seconds=train_seconds, train_peak_cuda_bytes=peak_allocated,
                     train_reserved_cuda_bytes=peak_reserved,
                     seconds=time.perf_counter() - started)
        history.append(entry)
        improved = metric < best
        best = min(best, metric)
        state = dict(epoch=epoch + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     binding=binding, best=best, history=history)
        if improved:
            save_checkpoint(output / "best.pt", state)
        save_checkpoint(checkpoint, state)
        write_json(output / "history.json", history)
        write_json(output / f"validation_epoch_{epoch + 1:02d}.json", metrics)
        print(args.variant, epoch + 1, made, aux_count, f"val AbsRel={metric:.6f}", flush=True)


@torch.inference_mode()
def predict(args):
    root, derived, manifest, rows = context(args)
    val = [r for r in rows if r["role"] == "validation"]
    if args.limit:
        val = panel(val, args.limit)
    output = args.run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "seal.json").exists():
        raise FileExistsError(output / "seal.json")
    checkpoint = args.checkpoint.resolve()
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    if state["binding"]["fold"] != digest(manifest) or state["binding"]["implementation"] != implementation():
        raise ValueError("Prediction artifacts must use the checkpoint's fold and implementation")
    model = AeroSTR(state["binding"]["variant"]).to(args.device)
    model.load_state_dict(state["model"])
    model.eval()
    items = []
    for row in val:
        sample = load_sample(row, root, derived)
        pred, _ = model(sample)
        key = row["frame"]["target_id"]
        path = output / (target_digest(key) + ".npz")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, depth=pred.cpu().numpy(), anchor_uv=sample["uv"])
        tmp.replace(path)
        items.append(dict(target_id=key, path=path.name, sha256=digest(path)))
    write_json(output / "seal.json", dict(fold_sha256=digest(manifest), checkpoint=digest(checkpoint),
                                         variant=model.variant, limit=args.limit, items=items))
    print("sealed", len(items), model.variant, flush=True)


def score_predictions(args):
    root, _, manifest, rows = context(args)
    output = args.run.resolve()
    seal = document(output / "seal.json")
    if seal["fold_sha256"] != digest(manifest):
        raise ValueError("Scoring fold changed")
    val = [r for r in rows if r["role"] == "validation"]
    if seal["limit"]:
        val = panel(val, seal["limit"])
    items = seal["items"]
    if [r["frame"]["target_id"] for r in val] != [i["target_id"] for i in items]:
        raise ValueError("Incomplete or noncanonical prediction roster")
    result = []
    for row, item in zip(val, items):
        path = output / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Prediction changed after sealing: {path}")
        with np.load(path, allow_pickle=False) as raw:
            gt, mask = load_gt(row, root)
            result.append(result_row(row, score(raw["depth"], gt, mask, raw["anchor_uv"])))
    stats = summary(result)
    write_json(output / "scores.json", dict(summary=stats, rows=result))
    print(stats, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "predict", "score"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--derived", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int, help="Smoke mode target cap per flight")
    parser.add_argument("--variant", choices=("A", "B", "C"), default="A")
    parser.add_argument("--epochs", type=int, default=C["epochs"])
    parser.add_argument("--seed", type=int, default=C["seed"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    {"train": run_training, "predict": predict, "score": score_predictions}[args.command](args)


if __name__ == "__main__":
    main()
