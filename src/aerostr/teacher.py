"""Fixed RQ-style local propagation and paired track-group removal labels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from data import CONFIG as C, digest, document, load_gt, load_inputs, target_digest, use_project_tools, write_json

FEATURES = (
    "mean_confidence", "mean_ray_angle", "mean_reprojection", "mean_inlier_views",
    "group_count", "nearest_anchor_px", "centroid_dx_px", "centroid_dy_px",
    "signed_prior_gap", "absolute_prior_gap", "rgb_difference", "local_prior_gradient",
    "mean_anchor_residual", "prior_depth",
)


def valid_depth(depth):
    return np.isfinite(depth) & (depth > 0)


def anchor_fields(base, anchors):
    uv = anchors["uv_px"]
    coords = np.floor(uv).astype(np.int64)
    x, y = coords.T
    inlier = anchors["track_inlier_mask"].astype(bool)
    count = inlier.sum(1).clip(1)
    rms = np.sqrt((np.where(inlier, anchors["reprojection_error_px"], 0)**2).sum(1) / count)
    angle = np.max(np.where(inlier, anchors["ray_angle_deg"], 0), axis=1)
    z = anchors["z_m"]
    d = base[y.clip(0, base.shape[0] - 1), x.clip(0, base.shape[1] - 1)]
    good = ((x >= 0) & (x < base.shape[1]) & (y >= 0) & (y < base.shape[0]) &
            valid_depth(d) & np.isfinite(z) & (z > 0.1) & np.isfinite(anchors["weights"]) &
            (anchors["weights"] > 0) & np.isfinite(uv).all(axis=1))
    raw = np.log(np.where(good, z, 1)) - np.log(np.where(good, d, 1))
    return good, raw, count, angle, rms


def _accumulate(ax, ay, r, q, selected, shape, sigma):
    num = np.zeros(shape, np.float64)
    den = np.zeros(shape, np.float64)
    ii = (ay[selected], ax[selected])
    np.add.at(num, ii, q[selected] * r[selected])
    np.add.at(den, ii, q[selected])
    kernel = int(6 * sigma) | 1
    return cv2.GaussianBlur(num, (kernel, kernel), sigma), cv2.GaussianBlur(den, (kernel, kernel), sigma)


def _correction(numerator, denominator, allowed, shape):
    low = np.where(allowed, numerator / (denominator.clip(0) + 1e-12), 0)
    return cv2.resize(low, shape[::-1], interpolation=cv2.INTER_LINEAR)


def _axis_kernel(queries, sites, width, kernel):
    """Evaluate the Gaussian stencil at sites with OpenCV REFLECT_101 edges."""
    radius = len(kernel) // 2

    def coefficient(distance):
        return np.where(np.abs(distance) <= radius,
                        kernel[(distance + radius).clip(0, 2 * radius)], 0)

    queries = queries[:, None]
    sites = sites[None]
    internal = (sites > 0) & (sites < width - 1)
    return (coefficient(sites - queries) + internal *
            (coefficient(-sites - queries) + coefficient(2 * (width - 1) - sites - queries)))


def _paired_correction(full_num, full_den, allowed, y, x, shape, group_x, group_y,
                       residual, quality, kernel):
    """Evaluate the complement at labelled work-grid pixels using four low-grid corners."""
    h, w = full_num.shape
    if min(h, w) <= len(kernel):
        raise ValueError("REFLECT_101 sparse kernel requires the full work grid")
    xf = np.clip((x + 0.5) * w / shape[1] - 0.5, 0, w - 1)
    yf = np.clip((y + 0.5) * h / shape[0] - 0.5, 0, h - 1)
    x0, y0 = xf.astype(int), yf.astype(int)
    x1, y1 = (x0 + 1).clip(0, w - 1), (y0 + 1).clip(0, h - 1)
    tx, ty = xf - x0, yf - y0
    kx = (_axis_kernel(x0, group_x, w, kernel), _axis_kernel(x1, group_x, w, kernel))
    ky = (_axis_kernel(y0, group_y, h, kernel), _axis_kernel(y1, group_y, h, kernel))
    result = np.zeros(len(y), dtype=np.float64)
    for j, (yj, wy) in enumerate(((y0, 1 - ty), (y1, ty))):
        for i, (xi, wx) in enumerate(((x0, 1 - tx), (x1, tx))):
            weight = kx[i] * ky[j] * quality[None]
            den = np.maximum(full_den[yj, xi] - weight.sum(1), 0)
            num = full_num[yj, xi] - (weight * residual[None]).sum(1)
            num = np.where(den > 1e-14, num, 0)
            result += wx * wy * np.where(allowed[yj, xi], num / (den + 1e-12), 0)
    return result


def _region_average(values, valid, size):
    h, w = valid.shape
    gh, gw = (h + size - 1) // size, (w + size - 1) // size
    pad = ((0, gh * size - h), (0, gw * size - w))
    pixels = np.pad(valid, pad).reshape(gh, size, gw, size)
    count = pixels.sum(axis=(1, 3))
    padded = np.pad(values * valid[..., None], (*pad, (0, 0)))
    summed = padded.reshape(gh, size, gw, size, -1).sum(axis=(1, 3))
    return summed / np.maximum(count[..., None], 1)


def local_labels(rgb, base, anchor, gt, reference, target):
    if anchor is None:
        return None, "no_anchors"
    budget = anchor["budget_indices_512"][:C["track_budget"]]
    good, raw, inliers, angle, rms = anchor_fields(base, anchor)
    keep = budget[good[budget] & (angle[budget] >= C["teacher_min_angle"]) &
                  (rms[budget] <= C["teacher_max_rms"])]
    scale = float(anchor["psc_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid PSC scale for {target}")
    if len(keep):
        centre = np.median(raw[keep])
        spread = 1.4826 * np.median(np.abs(raw[keep] - centre)) + 1e-3
        keep = keep[np.abs(raw[keep] - centre) <= 3 * spread]
    if len(keep) < C["teacher_min_tracks"]:
        return None, "insufficient_teacher_tracks"

    h, w = base.shape
    half = (h // 2, w // 2)
    ok = valid_depth(base)
    prior = np.log(np.where(ok, base, 1))
    low_prior = np.log(cv2.resize(np.where(ok, base, 1), half[::-1], interpolation=cv2.INTER_AREA))
    allowed = cv2.resize(ok.astype(np.float32), half[::-1], interpolation=cv2.INTER_AREA) > 0.99
    uv = anchor["uv_px"]
    ax = np.floor(uv[:, 0] / 2).astype(int).clip(0, half[1] - 1)
    ay = np.floor(uv[:, 1] / 2).astype(int).clip(0, half[0] - 1)
    residual = np.log(np.where(good, anchor["z_m"], 1)) - low_prior[ay, ax] - np.log(scale)
    quality = anchor["weights"].astype(np.float64)
    sigma = C["teacher_sigma_half_grid"]
    kernel = cv2.getGaussianKernel(int(6 * sigma) | 1, sigma)[:, 0]
    full_num, full_den = _accumulate(ax, ay, residual, quality, keep, half, sigma)
    y, x = np.nonzero(reference & ok)
    if not len(y):
        return None, "no_reference_on_positive_base"
    cells = defaultdict(list)
    region = C["region_px"]
    for i, key in enumerate(zip(y // region, x // region)):
        cells[key].append(i)
    lookup = {key: np.asarray(ix) for key, ix in cells.items() if len(ix) >= C["region_min_reference"]}
    if not lookup:
        return None, "no_reference_regions"
    gt_log = np.log(gt[y, x])
    ref_prior = prior[y, x] + np.log(scale)
    full_error = np.abs(ref_prior + _correction(full_num, full_den, allowed, base.shape)[y, x] - gt_log)
    rng = np.random.default_rng(int(target_digest(target)[:16], 16) ^ C["seed"])
    groups = defaultdict(list)
    gxy = np.floor(uv[keep] / C["group_cell_px"]).astype(int)
    for a, key in zip(keep, map(tuple, gxy)):
        groups[key].append(a)
    keys = sorted(groups)
    selected = rng.choice(len(keys), min(len(keys), C["groups_per_target"]), replace=False)
    features, gains, zones, query, group_codes, references = [], [], [], [], [], []
    all_cells = np.asarray(list(lookup))
    positions = (all_cells[:, ::-1] + 0.5) * region
    grad_y, grad_x = np.gradient(prior)
    gradient_map = np.hypot(grad_y, grad_x)
    # Query features use the image region and base depth available at inference.
    maps = np.concatenate((prior[..., None], rgb.astype(np.float32) / 255.,
                           gradient_map[..., None]), axis=-1)
    means = _region_average(maps, ok, region)[tuple(all_cells.T)]
    global_dist = cKDTree(uv[keep]).query(positions, workers=1)[0]
    near_anchor = global_dist <= C["support_near_px"] + np.sqrt(2) * region / 2
    groups_selected = 0
    for gi in sorted(selected):
        ids = np.asarray(groups[keys[gi]], dtype=int)
        center = uv[ids].mean(0)
        other_count = len(keep) - len(ids)
        if other_count < C["teacher_min_tracks"]:
            continue
        groups_selected += 1
        candidate = np.flatnonzero(np.linalg.norm(positions - center, axis=1) <= C["model_radius_px"])
        distances = cKDTree(uv[ids]).query(positions[candidate])[0]
        group_floor = np.floor(uv[ids]).astype(int)
        gp = prior[group_floor[:, 1], group_floor[:, 0]]
        gc = rgb[group_floor[:, 1], group_floor[:, 0]].mean(axis=0) / 255.0
        per_zone = defaultdict(list)
        gaps = means[candidate, 0] - np.median(gp)
        for ri, dist, gap in zip(candidate, distances, gaps):
            zone = 0 if near_anchor[ri] else (2 if abs(gap) >= C["boundary_log_delta"] else 1)
            per_zone[zone].append((ri, dist, gap))
        for zone, candidates in sorted(per_zone.items()):
            n = min(len(candidates), C["regions_per_group"] // 3)
            for idx in sorted(rng.choice(len(candidates), n, replace=False)):
                ri, dist, gap = candidates[idx]
                ix = lookup[tuple(all_cells[ri])]
                dy, dx = positions[ri][::-1] - center[::-1]
                color = means[ri, 1:4]
                minus = _paired_correction(full_num, full_den, allowed, y[ix], x[ix], base.shape,
                                           ax[ids], ay[ids], residual[ids], quality[ids], kernel)
                minus_error = np.abs(ref_prior[ix] + minus - gt_log[ix])
                features.append((quality[ids].mean(), angle[ids].mean(), rms[ids].mean(), inliers[ids].mean(),
                                 len(ids), dist, dx, dy, gap, abs(gap), np.linalg.norm(color - gc),
                                 means[ri, 4], raw[ids].mean(), means[ri, 0]))
                gains.append(float((minus_error - full_error[ix]).mean()))
                zones.append(zone)
                query.append(all_cells[ri])
                group_codes.append(keys[gi])
                references.append(len(ix))
    if not gains:
        return None, "no_group_reference_overlap"
    return dict(features=np.asarray(features, np.float32), gain=np.asarray(gains, np.float32),
                zone=np.asarray(zones, np.int8), cell=np.asarray(query, np.int16),
                group=np.asarray(group_codes, np.int16), references=np.asarray(references, np.int16),
                teacher_tracks=np.int32(len(keep)), teacher_ids=anchor["anchor_id"][keep],
                teacher_groups=np.int32(groups_selected)), "labelled"


def panel(rows, number):
    by_flight = defaultdict(list)
    for entry in rows:
        by_flight[(entry["role"], entry["frame"]["sequence"])].append(entry)
    out = []
    for entries in by_flight.values():
        entries.sort(key=lambda r: (r["frame"]["timestamp_s"], r["frame"]["target_id"]))
        n = min(number, len(entries))
        if n:
            out.extend(entries[i] for i in ((np.arange(n) + 0.5) * len(entries) / n).astype(int))
    return out


def label_path(derived, row):
    return derived / "labels" / (target_digest(row["frame"]["target_id"]) + ".npz")


def generate(root, derived, pilot, jobs):
    use_project_tools(root)
    cv2.setNumThreads(1)
    manifest = derived / "fold.json"
    rows = document(manifest)["rows"]
    picked = panel(rows, C["pilot_targets_per_flight"]) if pilot else rows
    suffix = "pilot" if pilot else "full"
    ledger = derived / ("labels_" + suffix + ".json")
    write_json(derived / ("roster_" + suffix + ".json"), [r["frame"]["target_id"] for r in picked])
    (derived / "labels").mkdir(exist_ok=True, parents=True)
    implementation = digest(Path(__file__)) + digest(Path(__file__).with_name("design.json")) + ":sparse-v1:"

    def one(row):
        fr = row["frame"]
        state = row["state"]
        line = {"target_id": fr["target_id"], "flight": fr["sequence"], "role": row["role"],
                "input_state": state}
        if state in ("missing", "no_source", "empty"):
            return dict(line, status=state, examples=0)
        path = label_path(derived, row)
        gt_path = root / fr["reference"]["path"]
        if not gt_path.is_file():
            from data import locate
            gt_path = locate(root, fr["reference"]["path"])
        tag = implementation + row["anchor"]["sha256"] + digest(gt_path)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved["tag"].item() == tag:
                    return dict(line, status="labelled", examples=len(saved["gain"]), sha256=digest(path))
        rgb, base, anchor = load_inputs(row, root, derived)
        gt, mask = load_gt(row, root)
        values, status = local_labels(rgb, base, anchor, gt, mask, fr["target_id"])
        if values is not None:
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **values, tag=np.asarray(tag))
            tmp.replace(path)
            return dict(line, status=status, examples=len(values["gain"]), sha256=digest(path))
        return dict(line, status=status, examples=0)

    results = []
    with ThreadPoolExecutor(max_workers=jobs) as workers:
        for item in workers.map(one, picked):
            results.append(item)
            if len(results) % 50 == 0:
                print(len(results), "/", len(picked), Counter(r["status"] for r in results), flush=True)
    write_json(ledger, {"fold_sha256": digest(manifest), "rows": results})
    print(Counter(r["status"] for r in results), "examples", sum(r["examples"] for r in results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--derived", required=True, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    generate(a.root.resolve(), a.derived.resolve(), a.pilot, a.workers)
