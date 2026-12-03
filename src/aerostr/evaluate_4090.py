"""Seal held-out and external predictions, then score the identical target roster."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from data import digest, document, load_gt, target_digest, use_project_tools, verify, write_json
from model import AeroSTR
from run import implementation, load_sample, result_row, score, summary


def initialize(args):
    use_project_tools(args.root)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    if args.domain:
        return document(args.manifest)[args.domain]
    fold = document(args.manifest)
    verify(args.root / "experiments/configs/data_profile.json", fold["reference_profile_sha256"])
    return [r for r in fold["rows"] if r["role"] == "test"]


def save_depth(path, depth, anchors):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, depth=depth, anchor_uv=anchors)
    temp.replace(path)


@torch.inference_mode()
def predict(args, rows, *, model_class=AeroSTR, sample_loader=load_sample,
            code_identity=None, extra_scope=None):
    if not rows:
        raise ValueError("Evaluation roster is empty")
    training = document(args.training_manifest)
    trained_ids = {row["frame"]["target_id"] for row in training["rows"]
                   if row["role"] in ("train", "validation")}
    order = [r["frame"]["target_id"] for r in rows]
    if set(order) & trained_ids:
        raise RuntimeError("Held-out or external targets intersect model training/selection")
    data_sha = digest(args.manifest)
    train_sha = digest(args.training_manifest)
    model_sha = digest(args.model)
    checkpoint = torch.load(args.model, map_location=args.device, weights_only=True)
    binding = checkpoint["binding"]
    if code_identity is None:
        code_identity = implementation()
    if (binding["fold"] != train_sha or binding["implementation"] != code_identity
            or binding["max_targets_per_flight"] is not None):
        raise RuntimeError("Checkpoint, training manifest, or implementation identity differs")
    model = model_class(binding["variant"]).to(args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    args.run.mkdir(parents=True, exist_ok=True)
    marker = args.run / "prediction_scope.json"
    scope = dict(manifest_sha256=data_sha, training_sha256=train_sha,
                 checkpoint_sha256=model_sha, ordered_ids=order, domain=args.domain,
                 variant=binding["variant"], epoch=checkpoint["epoch"], seed=binding["seed"])
    if extra_scope:
        if scope.keys() & extra_scope.keys():
            raise ValueError("Additional prediction scope would override a core identity")
        scope.update(extra_scope)
    if marker.exists():
        if document(marker) != scope:
            raise ValueError("Run directory already belongs to a different run")
    else:
        write_json(marker, scope)
    files = []
    for i, row in enumerate(rows, 1):
        target = row["frame"]["target_id"]
        key = target_digest(target)
        depth_path = args.run / (key + ".npz")
        commit_path = args.run / (key + ".json")
        if commit_path.exists() and depth_path.exists():
            sealed = document(commit_path)
            if sealed["target_id"] != target or sealed["path"] != depth_path.name:
                raise ValueError(f"Prediction receipt identifies another frame: {target}")
            verify(depth_path, sealed["sha256"])
        else:
            sample = sample_loader(row, args.root, args.manifest.parent)
            depth, _ = model(sample)
            save_depth(depth_path, depth.cpu().numpy(), sample["uv"])
            sealed = dict(target_id=target, path=depth_path.name, sha256=digest(depth_path))
            write_json(commit_path, sealed)
        files.append(sealed)
        if i % 250 == 0:
            print(f"Predictions {i}/{len(rows)}", flush=True)
    write_json(args.run / "sealed.json", dict(scope=scope, files=files))
    print("Sealed", len(files), flush=True)


def score_all(args, rows):
    receipt = document(args.run / "sealed.json")
    keys = [r["frame"]["target_id"] for r in rows]
    scope = receipt["scope"]
    if (scope["manifest_sha256"] != digest(args.manifest) or scope["ordered_ids"] != keys
            or [r["target_id"] for r in receipt["files"]] != keys):
        raise ValueError("Prediction seal differs from fixed scoring roster")
    metrics = []
    for i, (row, artifact) in enumerate(zip(rows, receipt["files"]), 1):
        path = args.run / artifact["path"]
        verify(path, artifact["sha256"])
        with np.load(path, allow_pickle=False) as payload:
            measure, mask = load_gt(row, args.root)
            metrics.append(result_row(row, score(payload["depth"], measure, mask, payload["anchor_uv"])))
        if i % 250 == 0:
            print(f"Scores {i}/{len(rows)}", flush=True)
    aggregate = summary(metrics)
    write_json(args.run / "metrics.json", dict(scope=scope, aggregate=aggregate,
                                              seal_sha256=digest(args.run / "sealed.json"), rows=metrics))
    if aggregate["absrel_scored"] != len(rows):
        raise RuntimeError("One or more fixed evaluation targets lack an AbsRel value")
    print(aggregate["flight_macro"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("predict", "score"))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--domain", choices=("UseGeo", "MidAir", "TartanAir"))
    p.add_argument("--training-manifest", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    fixed = initialize(a)
    (predict if a.action == "predict" else score_all)(a, fixed)
