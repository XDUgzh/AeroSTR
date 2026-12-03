"""Fair anchor-aligned baseline evaluator (Anchor-LS) using shared triangulated RGB anchors."""

import argparse
import math
from pathlib import Path

import numpy as np

from data import document, load_gt, load_inputs, locate, use_project_tools, verify, write_json
import run


def anchor_scale_align(depth, anchors, *, min_anchors=1):
    """Compute robust median log-scale from frozen RGB-triangulated anchors only (no GT)."""
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return depth.copy(), 1.0, True
    if anchors is None or len(anchors["z_m"]) < min_anchors:
        return depth.copy(), 1.0, True
    uv = np.asarray(anchors["uv_px"], dtype=np.float64)
    z = np.asarray(anchors["z_m"], dtype=np.float64)
    h, w = depth.shape
    xi = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, w - 1)
    yi = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, h - 1)
    d_a = depth[yi, xi].astype(np.float64)
    ok = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
        & np.isfinite(d_a)
        & (d_a > 0)
        & np.isfinite(z)
        & (z > 0.1)
    )
    if int(ok.sum()) < min_anchors:
        return depth.copy(), 1.0, True
    log_scale = float(np.median(np.log(z[ok]) - np.log(d_a[ok])))
    scale = math.exp(log_scale)
    if not math.isfinite(scale) or scale <= 0:
        return depth.copy(), 1.0, True
    aligned = np.where(valid, depth * np.float32(scale), depth)
    return aligned.astype(np.float32), scale, False


def load_external_depth(row, root, method_dir):
    tid = row["frame"]["target_id"]
    if method_dir is None:
        base_path = locate(root, row["base"]["depth_path"])
        verify(base_path, row["base"]["depth_sha256"])
        return np.load(base_path, allow_pickle=False).astype(np.float32)
    candidate = method_dir / f"{run.target_digest(tid)}.npy"
    if candidate.is_file():
        return np.load(candidate, allow_pickle=False).astype(np.float32)
    npz_candidate = method_dir / f"{run.target_digest(tid)}.npz"
    with np.load(npz_candidate, allow_pickle=False) as payload:
        return payload["depth"].astype(np.float32)


def evaluate_aligned(args):
    use_project_tools(args.root)
    manifest = document(args.manifest)
    rows = manifest[args.domain] if args.domain else [r for r in manifest["rows"] if r["role"] == args.role]
    results = []
    fallbacks = 0
    for row in rows:
        _, _, anchors = load_inputs(row, args.root, args.derived)
        raw = load_external_depth(row, args.root, args.depth_dir)
        aligned, scale, fallback = anchor_scale_align(raw, anchors, min_anchors=args.min_anchors)
        fallbacks += int(fallback)
        gt, mask = load_gt(row, args.root)
        uv = anchors["uv_px"] if anchors is not None else np.empty((0, 2), dtype=np.float32)
        metrics = run.score(aligned, gt, mask, uv)
        results.append(dict(run.result_row(row, metrics), anchor_scale=scale, fallback=fallback))
    summary = run.summary(results)
    summary["fallback_rate"] = fallbacks / max(1, len(rows))
    write_json(args.output, dict(summary=summary, rows=results))
    print(f"Anchor-LS macro AbsRel={summary['flight_macro']['AbsRel']:.6f}, fallback={summary['fallback_rate']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "derived", "manifest", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--depth-dir", type=Path, help="Optional directory of external method depth arrays")
    parser.add_argument("--role", default="test")
    parser.add_argument("--domain")
    parser.add_argument("--min-anchors", type=int, default=4)
    evaluate_aligned(parser.parse_args())


if __name__ == "__main__":
    main()
