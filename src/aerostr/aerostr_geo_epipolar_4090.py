"""Exact Stage-I RQ prior (+ DepthPro anchor-IRLS mode), narrow epipolar cost volume, and bilateral anchor graph."""

from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from data import ARCHIVE as LEGACY_ARCHIVE, CONFIG, records, verify
from teacher import valid_depth


EPIPOLAR_DELTAS = (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09)
EPIPOLAR_CHANNELS = len(EPIPOLAR_DELTAS) + 5  # 7 cost bins + delta_epi + conf_epi + cost_at_0 + mvs_resid + mvs_cov
EPIPOLAR_TEMP = 0.025


def _weighted_median(values, weights):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if len(values) == 0:
        return 0.0
    if len(values) == 1 or float(weights.sum()) <= 0:
        return float(np.median(values))
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = np.maximum(weights[order], 0.0)
    cdf = np.cumsum(w_sorted)
    cutoff = 0.5 * cdf[-1]
    idx = int(np.searchsorted(cdf, cutoff, side="left"))
    return float(v_sorted[min(idx, len(v_sorted) - 1)])


def compute_rq_compatible_prior(
    raw_depth,
    tracks,
    psc_scale=1.0,
    has_sources=True,
    *,
    scale_mode="psc",
    f_down=2,
    sigma_s=16.0,
    min_angle=2.0,
    max_rms=1.5,
    mad_k=3.0,
    min_anchor=8,
):
    """Exact Stage-I AeroSTR-Geo (RQ_s16_def) prior, plus 'anchor_irls' scale mode for Depth Pro.

    When scale_mode == 'psc' (default for UniDepthV2), this is bit-exact with s1_correct.py's best_any_config
    (0.05094 AMtown, 0.03806 AMvalley, 0.01812 UseGeo), while also supporting subset tracks under SOURCE_DROPOUT.
    When scale_mode == 'anchor_irls' (for Depth Pro 15x scale collapse where PSC clamps at [-1, 1]), uses
    Huber IRLS on triangulated metric anchors with slope=1.0 (no global shape distortion).
    """
    D = np.asarray(raw_depth, dtype=np.float32)
    H, W = D.shape
    psc = (
        float(tracks["psc_scale"])
        if (tracks is not None and "psc_scale" in tracks and math.isfinite(float(tracks["psc_scale"])) and float(tracks["psc_scale"]) > 0)
        else (float(psc_scale) if (psc_scale is not None and math.isfinite(psc_scale) and psc_scale > 0) else 1.0)
    )
    okD = np.isfinite(D) & (D > 0)
    Dpos = np.where(okD, D, np.nan)
    if tracks is None or len(tracks["z_m"]) < min_anchor or not has_sources:
        return (D * np.float32(psc)).astype(np.float32), dict(mode="psc_fallback", log_scale=math.log(psc))

    uv = np.asarray(tracks["uv_px"], dtype=np.float64)
    za = np.asarray(tracks["z_m"], dtype=np.float64)
    x = np.clip(np.floor(uv[:, 0]).astype(int), 0, W - 1)
    y = np.clip(np.floor(uv[:, 1]).astype(int), 0, H - 1)
    Dt_a = Dpos[y, x]
    good = np.isfinite(Dt_a) & (Dt_a > 0) & (za > 0.1)
    qw = np.asarray(tracks["weights"], dtype=np.float64)

    if "track_inlier_mask" in tracks and "reprojection_error_px" in tracks and "ray_angle_deg" in tracks:
        inl = np.asarray(tracks["track_inlier_mask"], dtype=bool)
        err = np.where(inl, tracks["reprojection_error_px"], np.nan)
        ang = np.where(inl, tracks["ray_angle_deg"], np.nan)
        with np.errstate(all="ignore"):
            rms = np.sqrt(np.nanmean(err ** 2, axis=1))
            amax = np.nanmax(ang, axis=1)
        good &= np.isfinite(amax) & np.isfinite(rms) & (amax >= min_angle) & (rms <= max_rms)

    ra = np.log(np.where(good, za, 1.0)) - np.log(np.where(good, Dt_a, 1.0))

    if scale_mode == "psc":
        ls = math.log(psc)
    else:
        gi_init = np.flatnonzero(good)
        if len(gi_init) >= 2:
            r_init = ra[gi_init]
            w_init = np.clip(qw[gi_init], 1e-4, 1.0)
            med0 = _weighted_median(r_init, w_init)
            mad0 = 1.4826 * float(np.median(np.abs(r_init - med0))) + 1e-3
            ls = med0
            for _ in range(2):
                hw = w_init / np.maximum(1.0, np.abs(r_init - ls) / max(1.5 * mad0, 0.03))
                ls = float(np.sum(hw * r_init) / np.maximum(np.sum(hw), 1e-12))
        else:
            ls = math.log(psc)

    r0 = ra - ls
    gi = np.flatnonzero(good)
    if len(gi) >= min_anchor:
        med = float(np.median(r0[gi]))
        mad = 1.4826 * float(np.median(np.abs(r0[gi] - med))) + 1e-3
        good &= np.abs(r0 - med) <= mad_k * mad
    gi = np.flatnonzero(good)
    if len(gi) < min_anchor:
        return (D * np.float32(math.exp(ls))).astype(np.float32), dict(mode="scale_only", log_scale=ls)

    h, w = max(2, H // f_down), max(2, W // f_down)
    L0 = np.log(cv2.resize(np.where(okD, D, 1.0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)) + ls
    okL = cv2.resize(okD.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.99
    xa = np.clip(np.floor(uv[gi, 0] / f_down).astype(int), 0, w - 1)
    ya = np.clip(np.floor(uv[gi, 1] / f_down).astype(int), 0, h - 1)
    lza = np.log(za[gi])

    r = lza - L0[ya, xa]
    q = qw[gi]
    ks = int(6 * sigma_s) | 1
    Sr = np.zeros((h, w), dtype=np.float64)
    Sq = np.zeros((h, w), dtype=np.float64)
    np.add.at(Sr, (ya, xa), r * q)
    np.add.at(Sq, (ya, xa), q)
    Rg = cv2.GaussianBlur(Sr, (ks, ks), sigma_s) / (cv2.GaussianBlur(Sq, (ks, ks), sigma_s) + 1e-12)

    delta = Rg.astype(np.float32)
    delta[~okL] = 0.0
    dfull = cv2.resize(delta, (W, H), interpolation=cv2.INTER_LINEAR)
    pred = D * np.exp(np.float32(ls) + dfull)
    pred = np.where(okD & np.isfinite(pred) & (pred > 0), pred, D * np.float32(math.exp(ls)))
    return pred.astype(np.float32), dict(mode="full", log_scale=ls, n_good=int(len(gi)))


def compute_enhanced_geo_prior(
    raw_depth,
    rgb=None,
    psc_scale=1.0,
    anchor_uv=None,
    anchor_z=None,
    anchor_quality=None,
    *,
    scale_mode="anchor_irls",
    min_anchors=6,
):
    """Outlier-resistant anchor-IRLS Stage-I prior (slope=1.0, zero global shape distortion) for extreme scale shifts."""
    if anchor_uv is None or anchor_z is None or len(anchor_z) == 0:
        tracks = None
    else:
        n = len(anchor_z)
        q = np.ones(n, dtype=np.float64) if anchor_quality is None else np.asarray(anchor_quality, dtype=np.float64)
        tracks = dict(uv_px=anchor_uv, z_m=anchor_z, weights=q, psc_scale=psc_scale)
    return compute_rq_compatible_prior(
        raw_depth,
        tracks,
        psc_scale=psc_scale,
        has_sources=tracks is not None,
        scale_mode=scale_mode,
        min_anchor=min_anchors,
    )


def upgrade_bilateral_bundle(bundle, geo_prior, rgb_full, grid_shape, epipolar=None, base_depth=None):
    """Replace 96-px hard-truncated 2D prior with full-image iso-depth & RGB bilateral kNN + anchor epipolar cues."""
    updated = dict(bundle)
    uv = np.asarray(bundle["uv"], dtype=np.float64)
    z = np.asarray(bundle["anchor_z"], dtype=np.float64)
    H, W = geo_prior.shape
    gh, gw = grid_shape
    if len(uv) == 0:
        return updated

    # 1. Re-anchor track residual to Stage-I geo_prior.
    track = np.array(bundle["track"], dtype=np.float32, copy=True)
    xi = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, W - 1)
    yi = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, H - 1)
    valid = valid_depth(geo_prior)
    d_prior = geo_prior[yi, xi].astype(np.float64)
    ok = valid[yi, xi] & np.isfinite(d_prior) & (d_prior > 1e-3)
    resid = np.where(ok, np.log(np.maximum(z, 1e-3)) - np.log(np.maximum(d_prior, 1e-3)), track[:, 0])
    track[:, 0] = np.clip(resid, -2.0, 2.0).astype(np.float32)
    updated["track"] = track

    # Optional dense epipolar offset & confidence sampled at each anchor for outlier detection.
    if epipolar is not None and epipolar.shape[0] >= 9:
        Hq, Wq = epipolar.shape[-2:]
        qx = np.clip(np.floor(uv[:, 0] * Wq / float(W)).astype(np.int64), 0, Wq - 1)
        qy = np.clip(np.floor(uv[:, 1] * Hq / float(H)).astype(np.int64), 0, Hq - 1)
        epi_delta_a = epipolar[7, qy, qx].astype(np.float32)
        epi_conf_a = epipolar[8, qy, qx].astype(np.float32)
        updated["anchor_epi"] = np.column_stack((epi_delta_a, epi_conf_a)).astype(np.float32)

    # 2. Build unlimited-range multi-scale spatial + iso-depth bilateral query-to-anchor graph.
    stride_y = H / gh
    stride_x = W / gw
    yy, xx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    centres = np.stack(
        (np.minimum((xx + 0.5) * stride_x, W - 0.5), np.minimum((yy + 0.5) * stride_y, H - 0.5)),
        axis=-1,
    ).reshape(-1, 2)

    k_max = CONFIG["neighbours"]
    count = min(len(uv), k_max)
    distances, idx = cKDTree(uv).query(centres, k=list(range(1, count + 1)), workers=1)
    if count < k_max:
        pad_n = k_max - count
        distances = np.pad(distances, ((0, 0), (0, pad_n)), constant_values=np.inf)
        idx = np.pad(idx, ((0, 0), (0, pad_n)), constant_values=0)

    if base_depth is not None and np.asarray(base_depth).shape == geo_prior.shape:
        base_arr = np.asarray(base_depth, dtype=np.float32)
        base_ok = valid & np.isfinite(base_arr) & (base_arr > 1e-3)
        guide_src = np.where(base_ok, base_arr, np.where(valid, np.maximum(geo_prior, 1e-3), 1.0))
    else:
        guide_src = np.where(valid, np.maximum(geo_prior, 1e-3), 1.0)
    raw_guide_log = np.log(np.maximum(guide_src, 1e-3)).astype(np.float32)
    mean_guide_log = float(raw_guide_log[valid].mean()) if valid.any() else 0.0
    safe_log = np.where(valid, raw_guide_log - np.float32(mean_guide_log), 0.0).astype(np.float32)
    grid_log = cv2.resize(safe_log, (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1)
    anc_log = safe_log[yi, xi]
    delta_log_d = np.clip(grid_log[:, None] - anc_log[idx], -2.0, 2.0)

    if rgb_full is not None:
        rgb_hwc = np.transpose(np.asarray(rgb_full, dtype=np.float32), (1, 2, 0))
        grid_rgb = cv2.resize(rgb_hwc, (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1, 3)
        anc_rgb = rgb_hwc[yi, xi]
        delta_rgb = np.clip(np.linalg.norm(grid_rgb[:, None, :] - anc_rgb[idx], axis=-1), 0.0, 2.0)
    else:
        delta_rgb = np.zeros_like(delta_log_d)

    finite_mask = np.isfinite(distances)
    d_safe = np.where(finite_mask, distances, 1e6)
    radius = float(CONFIG["model_radius_px"])
    w_spatial = 0.70 * np.exp(-0.5 * (d_safe / (0.5 * radius)) ** 2) + 0.30 * np.exp(
        -0.5 * (d_safe / (2.0 * radius)) ** 2
    )
    w_depth = np.exp(-0.5 * (delta_log_d / 0.15) ** 2)
    w_color = np.exp(-0.5 * (delta_rgb / 0.30) ** 2)
    prior = (w_spatial * w_depth * w_color * finite_mask).astype(np.float32)

    offset_2d = np.where(finite_mask[..., None], (uv[idx] - centres[:, None]) / radius, 0.0)
    geom_4d = np.concatenate(
        (
            np.clip(offset_2d, -6.0, 6.0),
            np.where(finite_mask, delta_log_d, 0.0)[..., None],
            np.where(finite_mask, delta_rgb, 0.0)[..., None],
        ),
        axis=-1,
    ).astype(np.float32)

    updated["index"] = idx.astype(np.int64)
    updated["prior"] = prior
    updated["geometry"] = geom_4d
    return updated


def _shifted_k(record, out_h, out_w):
    K = np.asarray(record["K"], dtype=np.float64).reshape(3, 3)
    shift = np.eye(3, dtype=np.float64)
    shift[:2, 2] = 0.5 - float(record.get("work_pixel_center_offset", 0.5))
    K_half = shift @ K
    sx = out_w / float(record["width"])
    sy = out_h / float(record["height"])
    return np.diag([sx, sy, 1.0]) @ K_half


def _local_contrast_norm(rgb_3hw):
    """Exposure-invariant local ZNCC luminance + signed normalized spatial gradients on (1, 3, H, W)."""
    gray = 0.2989 * rgb_3hw[:, 0:1] + 0.5870 * rgb_3hw[:, 1:2] + 0.1140 * rgb_3hw[:, 2:3]
    mean = F.avg_pool2d(gray, kernel_size=7, stride=1, padding=3)
    sq_mean = F.avg_pool2d(gray * gray, kernel_size=7, stride=1, padding=3)
    std = torch.sqrt((sq_mean - mean * mean).clamp_min(1e-5))
    zncc = ((gray - mean) / std).clamp(-4.0, 4.0)
    gx = F.pad(zncc[..., 1:] - zncc[..., :-1], (0, 1, 0, 0))
    gy = F.pad(zncc[:, :, 1:, :] - zncc[:, :, :-1, :], (0, 0, 0, 1))
    return torch.cat((zncc, gx, gy), dim=1)


@torch.no_grad()
def compute_epipolar_features(
    target_frame,
    target_rgb_full,
    geo_prior,
    raw_valid,
    source_views,
    *,
    device="cpu",
):
    """Compute 12-channel quarter-scale narrow plane-sweep epipolar & cross-view depth consistency features."""
    H, W = geo_prior.shape
    Hq, Wq = (H + 3) // 4, (W + 3) // 4
    out_zeros = np.zeros((EPIPOLAR_CHANNELS, Hq, Wq), dtype=np.float32)
    if not source_views or target_rgb_full is None or target_frame is None:
        return out_zeros

    dev = torch.device(device)
    prior_t = torch.as_tensor(geo_prior, device=dev, dtype=torch.float32)[None, None]
    valid_t = torch.as_tensor(raw_valid, device=dev, dtype=torch.bool)[None, None]
    prior_q = F.interpolate(
        torch.where(valid_t, prior_t.clamp_min(1e-2), torch.ones_like(prior_t)),
        size=(Hq, Wq),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    valid_q = F.interpolate(valid_t.float(), size=(Hq, Wq), mode="bilinear", align_corners=False)[0, 0] > 0.5
    if not bool(valid_q.any()):
        return out_zeros

    tgt_rgb = torch.as_tensor(target_rgb_full, device=dev, dtype=torch.float32)[None]
    tgt_rgb_q = F.interpolate(tgt_rgb, size=(Hq, Wq), mode="bilinear", align_corners=False)
    tgt_feat = _local_contrast_norm(tgt_rgb_q)

    Kt_q = _shifted_k(target_frame, Hq, Wq)
    Kt_inv = torch.as_tensor(np.linalg.inv(Kt_q), device=dev, dtype=torch.float32)
    Tt_wc = np.asarray(target_frame["T_wc"], dtype=np.float64).reshape(4, 4)

    yy, xx = torch.meshgrid(
        torch.arange(Hq, device=dev, dtype=torch.float32) + 0.5,
        torch.arange(Wq, device=dev, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    hom = torch.stack((xx, yy, torch.ones_like(xx)), dim=0).reshape(3, -1)
    rays = (Kt_inv @ hom).reshape(3, Hq, Wq)

    deltas = torch.tensor(EPIPOLAR_DELTAS, device=dev, dtype=torch.float32)
    M = deltas.numel()
    cand_z = prior_q[None] * deltas[:, None, None].exp()
    pts_t = rays[None] * cand_z[:, None]
    pts_flat = pts_t.reshape(M, 3, -1)

    tgt_feat_m = tgt_feat.expand(M, -1, -1, -1)
    per_source_costs = []
    per_source_valid = []
    mvs_residuals = []
    mid_idx = M // 2

    for src in source_views:
        src_rgb = src.get("rgb_quarter")
        if src_rgb is None and src.get("rgb") is not None:
            raw_rgb = np.asarray(src["rgb"], dtype=np.float32)
            if raw_rgb.ndim == 3 and raw_rgb.shape[-1] == 3:
                raw_rgb = raw_rgb.transpose(2, 0, 1) / (255.0 if raw_rgb.max() > 1.5 else 1.0)
            src_rgb_t = torch.as_tensor(raw_rgb, device=dev, dtype=torch.float32)[None]
            src_rgb_q = F.interpolate(src_rgb_t, size=(Hq, Wq), mode="bilinear", align_corners=False)
        elif src_rgb is not None:
            src_rgb_q = torch.as_tensor(src_rgb, device=dev, dtype=torch.float32)[None]
        else:
            continue

        src_feat = _local_contrast_norm(src_rgb_q).expand(M, -1, -1, -1)
        src_frame = src["frame"]
        Hs_q, Ws_q = src_rgb_q.shape[-2:]
        Ks_q = torch.as_tensor(_shifted_k(src_frame, Hs_q, Ws_q), device=dev, dtype=torch.float32)
        Ts_wc = np.asarray(src_frame["T_wc"], dtype=np.float64).reshape(4, 4)
        T_st = np.linalg.solve(Ts_wc, Tt_wc)
        R_st = torch.as_tensor(T_st[:3, :3], device=dev, dtype=torch.float32)
        t_st = torch.as_tensor(T_st[:3, 3], device=dev, dtype=torch.float32)

        pts_s = torch.einsum("ij,mjn->min", R_st, pts_flat) + t_st[None, :, None]
        z_s = pts_s[:, 2, :].reshape(M, Hq, Wq)
        proj = torch.einsum("ij,mjn->min", Ks_q, pts_s)
        u_s = (proj[:, 0, :] / proj[:, 2, :].clamp_min(0.05)).reshape(M, Hq, Wq)
        v_s = (proj[:, 1, :] / proj[:, 2, :].clamp_min(0.05)).reshape(M, Hq, Wq)

        gx = 2.0 * u_s / float(Ws_q) - 1.0
        gy = 2.0 * v_s / float(Hs_q) - 1.0
        grid = torch.stack((gx, gy), dim=-1)
        in_bounds = (z_s > 0.1) & (gx >= -0.99) & (gx <= 0.99) & (gy >= -0.99) & (gy <= 0.99) & valid_q[None]

        warped_feat = F.grid_sample(src_feat, grid, mode="bilinear", padding_mode="border", align_corners=False)
        raw_cost = (tgt_feat_m - warped_feat).abs().mean(dim=1, keepdim=True).clamp(0.0, 3.0)
        in_f = in_bounds.float()[:, None]
        patch_num = F.avg_pool2d(raw_cost * in_f, kernel_size=5, stride=1, padding=2)
        patch_den = F.avg_pool2d(in_f, kernel_size=5, stride=1, padding=2)
        cost = (patch_num / patch_den.clamp_min(1e-4)).squeeze(1)
        patch_ok = in_bounds & (patch_den.squeeze(1) > 0.6)
        per_source_costs.append(torch.where(patch_ok, cost, torch.full_like(cost, 1e3)))
        per_source_valid.append(patch_ok)

        src_depth_aligned = src.get("depth_aligned_quarter")
        if src_depth_aligned is not None:
            sd_q = torch.as_tensor(src_depth_aligned, device=dev, dtype=torch.float32)[None, None]
            sd_ok = (sd_q > 0.1) & torch.isfinite(sd_q)
            sd_safe = torch.where(sd_ok, sd_q, torch.ones_like(sd_q))
            grid0 = grid[mid_idx : mid_idx + 1]
            warped_sd = F.grid_sample(sd_safe, grid0, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            warped_ok = (
                F.grid_sample(sd_ok.float(), grid0, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
                > 0.5
            )
            ok0 = in_bounds[mid_idx] & warped_ok & (warped_sd > 0.1)
            log_diff = warped_sd.clamp_min(0.1).log() - z_s[mid_idx].clamp_min(0.1).log()
            ok0 = ok0 & (log_diff.abs() <= 0.35)
            mvs_residuals.append(torch.where(ok0, log_diff, torch.full_like(log_diff, float("nan"))))

    if not per_source_costs:
        return out_zeros

    cost_stack = torch.stack(per_source_costs, dim=0)
    valid_stack = torch.stack(per_source_valid, dim=0)
    any_valid_m = valid_stack.any(dim=0)
    all_hyp_valid = any_valid_m.all(dim=0) & valid_q

    min_cost = cost_stack.min(dim=0).values
    min_cost = torch.where(any_valid_m, min_cost, torch.zeros_like(min_cost))

    probs = F.softmax(-min_cost / EPIPOLAR_TEMP, dim=0)
    delta_epi = (probs * deltas[:, None, None]).sum(dim=0)
    entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=0)
    kappa_epi = (1.0 - entropy / math.log(M)).clamp(0.0, 1.0)

    delta_epi = torch.where(all_hyp_valid, delta_epi, torch.zeros_like(delta_epi))
    kappa_epi = torch.where(all_hyp_valid, kappa_epi, torch.zeros_like(kappa_epi))
    cost_at_0 = torch.where(any_valid_m[mid_idx], min_cost[mid_idx], torch.zeros_like(delta_epi))
    vis_frac = valid_stack[:, mid_idx].float().mean(dim=0) * valid_q.float()

    cost_centered = min_cost - min_cost.mean(dim=0, keepdim=True)
    cost_norm = torch.where(all_hyp_valid[None], cost_centered.clamp(-1.5, 1.5), torch.zeros_like(min_cost))

    if mvs_residuals:
        mvs_stack = torch.stack(mvs_residuals, dim=0)
        mvs_med = torch.nanmedian(mvs_stack, dim=0).values
        mvs_ok = torch.isfinite(mvs_med) & valid_q
        mvs_res = torch.where(mvs_ok, mvs_med.clamp(-0.25, 0.25), torch.zeros_like(delta_epi))
    else:
        mvs_res = torch.zeros_like(delta_epi)

    packed = torch.cat(
        (
            cost_norm,
            delta_epi[None],
            kappa_epi[None],
            cost_at_0[None],
            mvs_res[None],
            vis_frac[None],
        ),
        dim=0,
    )
    return packed.cpu().numpy().astype(np.float32)


def _resolve_media_path(value, root, archive):
    raw_str = str(value).replace("\\", "/")
    prefixes = ("/root/AeroSTR_scratch/", "/root/AeroSTR/", "/data/TRANSFER_ALL/01_AeroSTR/", LEGACY_ARCHIVE.as_posix() + "/")
    stripped = raw_str
    for pfx in prefixes:
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
            break
    rel = Path(stripped.lstrip("/"))
    candidates = [Path(value), root / rel, root / LEGACY_ARCHIVE / rel]
    if archive is not None:
        candidates.extend([archive / rel, archive / LEGACY_ARCHIVE / rel])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class SourceMediaCache:
    """High-hit-rate RAM cache of quarter-res historical RGB + depth (eliminates repeated SquashFS decompressions)."""

    def __init__(self, frames_path, rows, root, archive=None, base_manifest_path=None):
        self.root = Path(root)
        self.archive = Path(archive) if archive is not None else None
        needed = {sid for row in rows for sid in row.get("sources", ())}
        self.frames = {}
        if frames_path is not None and Path(frames_path).is_file() and needed:
            for rec in records(Path(frames_path)):
                tid = rec["target_id"]
                if tid in needed:
                    self.frames[tid] = {
                        k: rec[k]
                        for k in ("target_id", "dataset", "sequence", "order", "K", "T_wc", "width", "height", "work_pixel_center_offset", "rgb_path")
                        if k in rec
                    }

        self.bases = {}
        if base_manifest_path is None:
            default_base = self.root / "experiments/manifests/backbone_cache_noK_20261110.jsonl"
            if not default_base.is_file() and self.archive is not None:
                alt = self.archive / "experiments/manifests/backbone_cache_noK_20261110.jsonl"
                default_base = alt if alt.is_file() else None
            base_manifest_path = default_base if (default_base and default_base.is_file()) else None

        if base_manifest_path is not None and Path(base_manifest_path).is_file() and needed:
            for rec in records(Path(base_manifest_path)):
                tid = rec["target_id"]
                if tid in needed:
                    self.bases[tid] = rec

        # Quarter-res RGB (0.66 MB) + quarter-res depth (0.22 MB) * 6000 = ~5 GB max -> 100% RAM hit after Epoch 1!
        self._load_quarter_rgb = lru_cache(maxsize=6000)(self._read_quarter_rgb)
        self._load_quarter_depth = lru_cache(maxsize=6000)(self._read_quarter_depth)

    def _read_quarter_rgb(self, sid, hq, wq):
        fr = self.frames.get(sid)
        if fr is None or "rgb_path" not in fr:
            return None
        path = _resolve_media_path(fr["rgb_path"], self.root, self.archive)
        if path is None:
            return None
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_q = cv2.resize(rgb, (wq, hq), interpolation=cv2.INTER_AREA)
        return rgb_q.transpose(2, 0, 1).copy()

    def _read_quarter_depth(self, sid, expected_weight_sha, hq, wq):
        entry = self.bases.get(sid)
        if entry is None:
            return None
        if expected_weight_sha and entry.get("model_weight_sha256") != expected_weight_sha:
            return None
        path = _resolve_media_path(entry["depth_path"], self.root, self.archive)
        if path is None:
            return None
        if entry.get("depth_sha256"):
            verify(path, entry["depth_sha256"])
        raw_s = np.load(path, allow_pickle=False).astype(np.float32)
        clean_s = np.where(valid_depth(raw_s), raw_s, 0.0).astype(np.float32)
        return cv2.resize(clean_s, (wq, hq), interpolation=cv2.INTER_NEAREST), raw_s.shape

    def collect_views(self, row, retained_ids, target_shape, tracks=None, observed_uv=None, all_source_ids=None):
        H, W = target_shape
        Hq, Wq = (H + 3) // 4, (W + 3) // 4
        weight_sha = row.get("base", {}).get("model_weight_sha256")
        Tt = np.asarray(row["frame"]["T_wc"], dtype=np.float64).reshape(4, 4)
        views = []
        for sid in retained_ids:
            fr = self.frames.get(sid)
            if fr is None:
                continue
            rgb_q = self._load_quarter_rgb(sid, Hq, Wq)
            if rgb_q is None:
                continue
            aligned_q = None
            q_pack = self._load_quarter_depth(sid, weight_sha, Hq, Wq)
            if (
                q_pack is not None
                and tracks is not None
                and observed_uv is not None
                and all_source_ids is not None
                and sid in all_source_ids
            ):
                depth_q, (hs_full, ws_full) = q_pack
                col = all_source_ids.index(sid) + 1
                inlier = tracks["track_inlier_mask"][:, col] & np.isfinite(observed_uv[:, col, 0])
                if int(inlier.sum()) >= 6:
                    Ts = np.asarray(fr["T_wc"], dtype=np.float64).reshape(4, 4)
                    T_st = np.linalg.solve(Ts, Tt)
                    xyz_s = (T_st[:3, :3] @ tracks["xyz_target"][inlier].T + T_st[:3, 3:4]).T
                    uv_s = observed_uv[inlier, col]
                    xs_q = np.clip(np.floor(uv_s[:, 0] * Wq / float(ws_full)).astype(np.int64), 0, Wq - 1)
                    ys_q = np.clip(np.floor(uv_s[:, 1] * Hq / float(hs_full)).astype(np.int64), 0, Hq - 1)
                    ds = depth_q[ys_q, xs_q].astype(np.float64)
                    ok = (xyz_s[:, 2] > 0.1) & np.isfinite(ds) & (ds > 1e-3)
                    if int(ok.sum()) >= 6:
                        scale_s = math.exp(float(np.median(np.log(xyz_s[ok, 2]) - np.log(ds[ok]))))
                        if math.isfinite(scale_s) and scale_s > 0:
                            aligned_q = (depth_q * np.float32(scale_s)).astype(np.float32)
            views.append(dict(frame=fr, rgb_quarter=rgb_q, depth_aligned_quarter=aligned_q))
        return views
