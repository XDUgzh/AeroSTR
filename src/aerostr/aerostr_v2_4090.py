"""AeroSTR-V2: Stage-I RQ-anchored 3D bilateral graph + narrow epipolar volume + canonical scale lock."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from aerostr_geo_epipolar_4090 import EPIPOLAR_CHANNELS


VARIANTS_V2 = (
    "v2",
    "v2-no-epipolar",
    "v2-no-gate",
    "v2-no-rel-sup",
    "v2-no-multiscale",
    "v2-direct",
    "v2-2d",
    "v2-no-cross",
)
GRAPH_WIDTH = 64
IMAGE_WIDTH = 32
UPDATE_ROUNDS = 3
ANCHOR_LOG_LIMIT = 0.10
SCALE_RESID_LIMIT = 0.06
SHAPE_LOG_LIMIT = 0.24
TAU_QUALITY = 0.05
RELIABILITY_GAMMA = 2.5
GATE_FLOOR = 0.08
GATE_BIAS_INIT = -1.2
GATE_INIT_VAL = GATE_FLOOR + (1.0 - GATE_FLOOR) / (1.0 + math.exp(-GATE_BIAS_INIT))
REL_ERR_LOG_THRESH = math.log(1.1)


def _gradient_mag(field_1chw):
    dx = F.pad(field_1chw[..., 1:] - field_1chw[..., :-1], (0, 1, 0, 0))
    dy = F.pad(field_1chw[:, :, 1:, :] - field_1chw[:, :, :-1, :], (0, 0, 0, 1))
    return torch.sqrt(dx.pow(2) + dy.pow(2) + 1e-8).mean(dim=1, keepdim=True)


def _pairwise_ranking_loss(logits, abs_errors, max_pairs=512):
    n = logits.numel()
    if n < 2:
        return logits.sum() * 0
    diff_err = abs_errors[:, None] - abs_errors[None, :]
    valid_pair = diff_err < -0.01
    if not valid_pair.any():
        return logits.sum() * 0
    idx_i, idx_j = torch.nonzero(valid_pair, as_tuple=True)
    if idx_i.numel() > max_pairs:
        step = max(1, idx_i.numel() // max_pairs)
        idx_i, idx_j = idx_i[::step][:max_pairs], idx_j[::step][:max_pairs]
    margin = logits[idx_i] - logits[idx_j]
    return F.softplus(-margin).mean()


def _match_anchor_gt(coords_uv, mask_t, ref_full, prior_depth, radius=2, surface_tol=0.05):
    """Match anchors to sparse LiDAR GT within a (2r+1)x(2r+1) co-surface neighborhood (10-18x higher hit rate)."""
    H, W = mask_t.shape
    xi = coords_uv[:, 0].floor().long().clamp(0, W - 1)
    yi = coords_uv[:, 1].floor().long().clamp(0, H - 1)
    exact_ok = mask_t[yi, xi] & (ref_full[yi, xi] > 0.1)
    matched_gt = torch.where(exact_ok, ref_full[yi, xi], torch.zeros_like(ref_full[yi, xi]))
    matched_ok = exact_ok.clone()
    if radius <= 0 or bool(matched_ok.all()):
        return matched_ok, matched_gt

    prior_anc = prior_depth[yi, xi].clamp_min(1e-3).log()
    best_dist2 = torch.full_like(prior_anc, 1e6)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            yn = (yi + dy).clamp(0, H - 1)
            xn = (xi + dx).clamp(0, W - 1)
            cand_ok = (~exact_ok) & mask_t[yn, xn] & (ref_full[yn, xn] > 0.1)
            if not bool(cand_ok.any()):
                continue
            prior_n = prior_depth[yn, xn].clamp_min(1e-3).log()
            same_surface = (prior_n - prior_anc).abs() <= surface_tol
            dist2 = float(dx * dx + dy * dy)
            better = cand_ok & same_surface & (dist2 < best_dist2)
            if bool(better.any()):
                matched_gt = torch.where(better, ref_full[yn, xn], matched_gt)
                matched_ok = matched_ok | better
                best_dist2 = torch.where(better, torch.full_like(best_dist2, dist2), best_dist2)
    return matched_ok, matched_gt


def _weighted_source_reprojection_loss(optical_depth, geometry, track_weights):
    """Reliability-weighted multi-view reprojection supervision (prevents outlier anchors from corrupting dense depth)."""
    valid = torch.as_tensor(geometry["inliers"], dtype=torch.bool, device=optical_depth.device)
    if valid.ndim != 2 or optical_depth.shape != valid.shape[:1] or not valid.any():
        return optical_depth.sum() * 0
    tensors = {
        key: torch.as_tensor(geometry[key], device=optical_depth.device, dtype=optical_depth.dtype)
        for key in ("target_rays", "relative_pose", "source_k", "observed_uv")
    }
    target = tensors["target_rays"] * optical_depth[:, None]
    poses = tensors["relative_pose"]
    source = torch.einsum("vij,nj->nvi", poses[:, :, :3], target) + poses[None, :, :, 3]
    homogeneous = torch.einsum("vij,nvj->nvi", tensors["source_k"], source)
    xy = homogeneous[..., :2] / homogeneous[..., 2:].clamp_min(0.05)

    w_mat = track_weights[:, None].expand_as(valid)[valid]
    w_norm = w_mat / w_mat.mean().clamp_min(1e-6)
    pix_err = F.smooth_l1_loss(xy[valid], tensors["observed_uv"][valid], beta=0.5, reduction="none").mean(dim=-1)
    behind = F.relu(0.05 - source[:, :, 2][valid])
    return ((pix_err + behind) * w_norm).mean()


def anchor_sample(depth, uv):
    coords = torch.as_tensor(uv, device=depth.device, dtype=depth.dtype)
    normaliser = depth.new_tensor([depth.shape[1], depth.shape[0]])
    grid = (2 * coords / normaliser - 1).view(1, 1, -1, 2)
    return F.grid_sample(depth[None, None], grid, padding_mode="border", align_corners=False).flatten()


class AeroSTRV2(nn.Module):
    """Two-stage RQ-anchored 3D bilateral graph + narrow epipolar refinement network with canonical scale lock."""

    def __init__(self, variant="v2"):
        super().__init__()
        if variant not in VARIANTS_V2:
            raise ValueError(f"Unknown AeroSTR-V2 variant: {variant}")
        self.variant = variant
        w, c = GRAPH_WIDTH, IMAGE_WIDTH

        # Multi-scale edge-guided image + Stage-I prior + foundation-vs-RQ halo encoder.
        self.enc_half = nn.Sequential(
            nn.Conv2d(9, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GELU(),
        )
        self.enc_quarter = nn.Sequential(
            nn.Conv2d(24, c, 3, padding=1),
            nn.GELU(),
        )
        self.enc_grid = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GELU(),
        )

        # Narrow epipolar cost volume & cross-view depth consistency encoder at quarter resolution.
        self.enc_epipolar = nn.Sequential(
            nn.Conv2d(EPIPOLAR_CHANNELS, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GELU(),
        )

        # Outlier-aware 3D anchor graph encoder (9 base track + 2 consensus/outlier + 2 epipolar discrepancy = 13).
        self.anchor = nn.Sequential(nn.Linear(13, w), nn.GELU(), nn.Linear(w, w))
        self.messages = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * w + 4, w), nn.GELU(), nn.Linear(w, w))
            for _ in range(UPDATE_ROUNDS)
        )
        self.edge_gates = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * w + 4, w // 2), nn.GELU(), nn.Linear(w // 2, 1))
            for _ in range(UPDATE_ROUNDS)
        )
        self.normalise = nn.ModuleList(nn.LayerNorm(w) for _ in range(UPDATE_ROUNDS))
        self.update_anchor = nn.Linear(w, 1)
        self.reliability = nn.Sequential(nn.Linear(w + 4, w // 2), nn.GELU(), nn.Linear(w // 2, 1))

        # Surface-bilateral anchor-to-grid attention (4 geom dims: dx, dy, delta_log_depth, delta_rgb + residual).
        self.attend = nn.Sequential(nn.Linear(w + c + 5, c), nn.GELU(), nn.Linear(c, 1))

        # Multi-scale skip U-Net decoder: grid features + quarter skips + epipolar features -> (scale_vote, shape_raw, gate_logit).
        dec_q_in = (c + w + 4) + c + 24
        self.dec_quarter = nn.Sequential(
            nn.Conv2d(dec_q_in, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
        )
        self.dec_half = nn.Sequential(
            nn.Conv2d(64 + 24, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GELU(),
        )
        self.dec_full = nn.Sequential(
            nn.Conv2d(32, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 3, 1),
        )

        nn.init.zeros_(self.update_anchor.weight)
        nn.init.zeros_(self.update_anchor.bias)
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.zeros_(self.reliability[-1].bias)
        nn.init.zeros_(self.dec_full[-1].weight)
        with torch.no_grad():
            self.dec_full[-1].bias.copy_(torch.tensor([0.0, 0.0, GATE_BIAS_INIT]))

    def _encode_image(self, sample, prior_depth, valid):
        device = prior_depth.device
        dtype = prior_depth.dtype
        work_shape = prior_depth.shape
        if "rgb_full" in sample and sample["rgb_full"] is not None:
            rgb = torch.as_tensor(sample["rgb_full"], device=device, dtype=dtype)[None]
        else:
            coarse_rgb = torch.as_tensor(sample["image"][:3], device=device, dtype=dtype)[None]
            rgb = F.interpolate(coarse_rgb, size=work_shape, mode="bilinear", align_corners=False)

        log_p = torch.where(valid, prior_depth.clamp_min(1e-3).log(), torch.zeros_like(prior_depth))
        base_src = sample.get("base", None)
        if base_src is not None:
            base_t = torch.as_tensor(base_src, device=device, dtype=dtype)
            base_ok = valid & torch.isfinite(base_t) & (base_t > 1e-3)
            log_b = torch.where(base_ok, base_t.clamp_min(1e-3).log(), log_p)
        else:
            log_b = log_p
        if bool(valid.any()):
            p_cent = torch.where(valid, log_p - log_p[valid].mean(), torch.zeros_like(log_p))
            b_cent = torch.where(valid, log_b - log_b[valid].mean(), torch.zeros_like(log_b))
            rq_diff = (p_cent - b_cent).clamp(-1.0, 1.0)
        else:
            b_cent = torch.zeros_like(log_p)
            rq_diff = torch.zeros_like(log_p)

        safe_log = log_p / 5.0
        valid_f = valid.to(dtype)[None, None]
        log_1chw = safe_log[None, None]
        rq_diff_1chw = rq_diff[None, None]
        rgb_grad = _gradient_mag(rgb)
        depth_grad = _gradient_mag(log_1chw) * valid_f
        base_grad = _gradient_mag((b_cent / 5.0)[None, None]) * valid_f
        full_in = torch.cat((rgb, log_1chw, rq_diff_1chw, valid_f, rgb_grad, depth_grad, base_grad), dim=1)

        half = tuple((s + 1) // 2 for s in work_shape)
        quarter = tuple((s + 3) // 4 for s in work_shape)
        grid = tuple(sample["grid"])

        e_half = self.enc_half(F.interpolate(full_in, size=half, mode="bilinear", align_corners=False))
        e_quarter = self.enc_quarter(F.interpolate(e_half, size=quarter, mode="bilinear", align_corners=False))
        e_grid = self.enc_grid(F.interpolate(e_quarter, size=grid, mode="bilinear", align_corners=False))
        return e_half, e_quarter, e_grid[0].permute(1, 2, 0).flatten(0, 1)

    def _encode_epipolar(self, sample, quarter_size, device, dtype):
        if self.variant == "v2-no-epipolar" or sample.get("epipolar") is None:
            raw_epi = torch.zeros((1, EPIPOLAR_CHANNELS, *quarter_size), device=device, dtype=dtype)
        else:
            epi_t = torch.as_tensor(sample["epipolar"], device=device, dtype=dtype)[None]
            if epi_t.shape[-2:] != quarter_size:
                epi_t = F.interpolate(epi_t, size=quarter_size, mode="bilinear", align_corners=False)
            raw_epi = epi_t
        return self.enc_epipolar(raw_epi)

    def _transfer(self, bundle, f_grid, grid, work_shape):
        device = f_grid.device

        def tensor(key):
            return torch.as_tensor(bundle[key], device=device)

        source = tensor("track")
        xyz, anchor_z, quality = (tensor(k) for k in ("xyz", "anchor_z", "quality"))
        neighbours = tensor("adjacency")
        res0 = source[:, 0]

        if neighbours.shape[1]:
            w_nb = quality[neighbours]
            nb_mean = (res0[neighbours] * w_nb).sum(dim=1) / w_nb.sum(dim=1).clamp_min(1e-6)
            consensus_gap = (res0 - nb_mean).abs().clamp(0.0, 2.0)
        else:
            consensus_gap = torch.zeros_like(res0)
        abs_res = res0.abs().clamp(0.0, 2.0)

        if self.variant != "v2-no-epipolar" and "anchor_epi" in bundle and bundle["anchor_epi"] is not None:
            anc_epi = torch.as_tensor(bundle["anchor_epi"], device=device, dtype=source.dtype)
            epi_gap = ((res0 - anc_epi[:, 0]).abs() * anc_epi[:, 1]).clamp(0.0, 2.0)
            epi_conf = anc_epi[:, 1].clamp(0.0, 1.0)
        else:
            epi_gap = torch.zeros_like(res0)
            epi_conf = torch.zeros_like(res0)

        diag_feats = torch.stack((consensus_gap, abs_res, epi_gap, epi_conf), dim=-1)
        anchor_in = torch.cat((source, diag_feats), dim=-1)

        code = self.anchor(anchor_in)
        if neighbours.shape[1]:
            delta = (xyz[neighbours] - xyz[:, None]) / anchor_z.median().clamp_min(0.1)
            delta = delta.clamp(-4.0, 4.0)
            res_diff = (res0[neighbours] - res0[:, None]).clamp(-2.0, 2.0)[..., None]
            edge_geom = torch.cat((delta, res_diff), dim=-1)
            weight = quality[neighbours]
            for op, e_gate, norm in zip(self.messages, self.edge_gates, self.normalise, strict=True):
                current = code[:, None].expand(-1, neighbours.shape[1], -1)
                pair = torch.cat((current, code[neighbours], edge_geom), dim=-1)
                learned_edge = torch.sigmoid(e_gate(pair)).squeeze(-1) * weight
                message = (op(pair) * learned_edge[..., None]).sum(1) / (1.0 + learned_edge.sum(1, keepdim=True))
                code = norm(code + message)

        shift = ANCHOR_LOG_LIMIT * self.update_anchor(code).squeeze(-1).tanh()

        # Prior-anchored reliability MLP with direct access to consensus, prior gap, and epipolar discrepancy.
        q_norm = (quality / (quality + TAU_QUALITY)).clamp(0.02, 0.98)
        prior_logit = torch.logit(q_norm)
        rel_delta = RELIABILITY_GAMMA * self.reliability(torch.cat((code, diag_feats), dim=-1)).squeeze(-1).tanh()
        rel_logit = prior_logit + rel_delta
        reliability = torch.sigmoid(rel_logit)

        index, prior = tensor("index"), tensor("prior")
        geometry = tensor("geometry")
        if geometry.shape[-1] == 2:
            geometry = F.pad(geometry, (0, 2))
        local_code = code[index]
        local_context = f_grid[:, None].expand(-1, index.shape[1], -1)
        projected_residual = (res0 + shift)[index]
        attended = self.attend(
            torch.cat((local_code, local_context, geometry, projected_residual[..., None]), dim=-1)
        ).squeeze(-1).sigmoid()
        weights = prior * reliability[index] * attended
        weight_sum = weights.sum(dim=1)
        message = (weights[..., None] * local_code).sum(dim=1) / (1.0 + weight_sum[:, None])
        residual = (weights * projected_residual).sum(dim=1) / (1.0 + weight_sum)

        dispersion = torch.sqrt(
            (weights * (projected_residual - residual[:, None]).pow(2)).sum(dim=1) / (1.0 + weight_sum) + 1e-6
        )
        dist_2d = geometry[..., :2].pow(2).sum(dim=-1).sqrt()
        dist_masked = torch.where(prior > 1e-6, dist_2d, torch.full_like(dist_2d, 4.0))
        nearest_dist = dist_masked.min(dim=1).values.clamp(0.0, 4.0)
        support = -torch.expm1(-prior.sum(1))

        combined = torch.cat(
            (f_grid, message, residual[:, None], support[:, None], dispersion[:, None], nearest_dist[:, None]),
            dim=1,
        )
        coarse = combined.T.reshape(1, combined.shape[1], *grid)
        strength = F.interpolate(support.reshape(1, 1, *grid), size=work_shape, mode="bilinear", align_corners=False)[0, 0]
        diag = dict(
            depth=anchor_z * shift.exp(),
            reliability=reliability,
            rel_logit=rel_logit,
            prior_logit=prior_logit,
        )
        return coarse, strength, diag

    def forward(self, sample):
        device = self.update_anchor.weight.device
        prior_src = sample.get("geo_prior", sample["base"])
        prior_depth = torch.as_tensor(prior_src, device=device, dtype=torch.float32)
        valid = torch.as_tensor(sample["raw_valid"], device=device, dtype=torch.bool)
        bundles = sample["bundles"]
        if not bundles:
            zero = torch.zeros_like(prior_depth)
            direct = self.variant == "v2-direct"
            return prior_depth.clone(), dict(
                scale_delta=None if direct else prior_depth.new_zeros(()),
                shape=None if direct else zero,
                gate=zero,
                correction=zero,
                groups=[],
            )

        e_half, e_quarter, f_grid = self._encode_image(sample, prior_depth, valid)
        work_shape = prior_depth.shape
        estimates = [self._transfer(bundle, f_grid, sample["grid"], work_shape) for bundle in bundles]
        support_stack = torch.stack([x[1] for x in estimates])
        support = support_stack.max(dim=0).values
        if len(estimates) == 1:
            coarse = estimates[0][0]
        else:
            coarse = torch.stack([x[0] for x in estimates]).mean(dim=0)

        quarter_size = e_quarter.shape[-2:]
        half_size = e_half.shape[-2:]
        up_quarter = F.interpolate(coarse, size=quarter_size, mode="bilinear", align_corners=False)
        skip_q = torch.zeros_like(e_quarter) if self.variant == "v2-no-multiscale" else e_quarter
        epi_q = self._encode_epipolar(sample, quarter_size, device, prior_depth.dtype)
        d_quarter = self.dec_quarter(torch.cat((up_quarter, skip_q, epi_q), dim=1))

        up_half = F.interpolate(d_quarter, size=half_size, mode="bilinear", align_corners=False)
        skip_h = torch.zeros_like(e_half) if self.variant == "v2-no-multiscale" else e_half
        d_half = self.dec_half(torch.cat((up_half, skip_h), dim=1))

        logits = F.interpolate(self.dec_full(d_half), size=work_shape, mode="bilinear", align_corners=False)[0]
        gate = (
            torch.ones_like(logits[2])
            if self.variant == "v2-no-gate"
            else (GATE_FLOOR + (1.0 - GATE_FLOOR) * torch.sigmoid(logits[2]))
        )
        local = SHAPE_LOG_LIMIT * gate * logits[1].tanh()

        if self.variant == "v2-direct":
            scale, field = None, None
            vote = SCALE_RESID_LIMIT * logits[0].tanh()
            correction = vote + local
        else:
            # Canonical Stage-I Scale Lock: exact zero-mean gauge-orthogonal shape field on Omega (zero cross-domain scale drift).
            scale = prior_depth.new_zeros(())
            denom = gate[valid].sum()
            if float(denom.detach()) > 1e-9:
                center = local[valid].sum() / denom
                field = local - gate * center
            else:
                field = torch.zeros_like(local)
            correction = field

        safe_prior = torch.where(valid, prior_depth, torch.ones_like(prior_depth))
        prediction = torch.where(valid, safe_prior * correction.exp(), prior_depth)
        return prediction, dict(
            scale_delta=scale,
            shape=field,
            gate=gate,
            support=support,
            correction=correction,
            groups=[x[2] for x in estimates],
        )


def _multiscale_grad_and_pair_loss(pred_log, truth_log, valid_mask, max_pairs=2048):
    total = pred_log.new_zeros(())
    count = 0
    for stride in (1, 2, 4, 8, 16):
        for dim in (-1, -2):
            if dim == -1:
                if pred_log.shape[-1] <= stride:
                    continue
                m = valid_mask[:, :-stride] & valid_mask[:, stride:]
                dp = pred_log[:, stride:] - pred_log[:, :-stride]
                dt = truth_log[:, stride:] - truth_log[:, :-stride]
            else:
                if pred_log.shape[-2] <= stride:
                    continue
                m = valid_mask[:-stride, :] & valid_mask[stride:, :]
                dp = pred_log[stride:, :] - pred_log[:-stride, :]
                dt = truth_log[stride:, :] - truth_log[:-stride, :]
            if m.any():
                total = total + F.l1_loss(dp[m], dt[m])
                count += 1
    grid_term = total / max(1, count)

    pts_y, pts_x = torch.nonzero(valid_mask, as_tuple=True)
    n_pts = pts_y.numel()
    if n_pts < 4:
        return grid_term

    p_vals = pred_log[pts_y, pts_x]
    t_vals = truth_log[pts_y, pts_x]
    pair_losses = []
    shifts = (1, 5, 19, max(2, n_pts // 32), max(3, n_pts // 8), max(4, n_pts // 2))
    per_shift = max(1, max_pairs // len(shifts))
    for shift in shifts:
        if shift >= n_pts:
            continue
        i_idx = torch.arange(0, n_pts - shift, device=pred_log.device)
        if i_idx.numel() > per_shift:
            step = max(1, i_idx.numel() // per_shift)
            i_idx = i_idx[::step][:per_shift]
        j_idx = i_idx + shift
        dp = p_vals[i_idx] - p_vals[j_idx]
        dt = t_vals[i_idx] - t_vals[j_idx]
        pair_losses.append(F.smooth_l1_loss(dp, dt, beta=0.008))

    if not pair_losses:
        return grid_term
    pair_term = torch.stack(pair_losses).mean()
    return 0.5 * grid_term + 0.5 * pair_term if count > 0 else pair_term


def _smoothness(correction, sample, prior_depth):
    valid = torch.as_tensor(sample["raw_valid"], device=correction.device, dtype=torch.bool)
    if "rgb_full" in sample and sample["rgb_full"] is not None:
        rgb = torch.as_tensor(sample["rgb_full"], device=correction.device, dtype=correction.dtype)
    else:
        coarse = torch.as_tensor(sample["image"][:3], device=correction.device, dtype=correction.dtype)[None]
        rgb = F.interpolate(coarse, size=correction.shape, mode="bilinear", align_corners=False)[0]
    safe_log = torch.where(valid, prior_depth.clamp_min(1e-3).log(), torch.zeros_like(prior_depth))
    base_src = sample.get("base", None)
    if base_src is not None:
        base_t = torch.as_tensor(base_src, device=correction.device, dtype=correction.dtype)
        base_ok = valid & torch.isfinite(base_t) & (base_t > 1e-3)
        safe_base_log = torch.where(base_ok, base_t.clamp_min(1e-3).log(), safe_log)
    else:
        safe_base_log = safe_log
    terms = []
    for dim in (-1, -2):
        rgb_edge = torch.diff(rgb, dim=dim).abs().mean(dim=0)
        depth_edge = torch.maximum(torch.diff(safe_log, dim=dim).abs(), torch.diff(safe_base_log, dim=dim).abs())
        delta = torch.diff(correction, dim=dim).abs()
        support = (valid[:, :-1] & valid[:, 1:]) if dim == -1 else (valid[:-1] & valid[1:])
        if support.any():
            edge_stop = (-5.0 * rgb_edge[support] - 8.0 * depth_edge[support]).exp()
            terms.append((delta[support] * edge_stop).sum() / support.sum().clamp_min(1))
    return sum(terms) * 0.5 if terms else correction.new_zeros(())


def v2_loss(prediction, state, sample, reference, mask, variant="v2"):
    mask_t = torch.as_tensor(mask, device=prediction.device, dtype=torch.bool)
    depth = prediction[mask_t]
    if depth.numel() == 0:
        return None, {}
    truth_vals = torch.as_tensor(reference[mask], device=depth.device, dtype=depth.dtype)
    if not bool((torch.isfinite(depth) & (depth > 0)).all()):
        raise ValueError("Invalid prediction on fixed training support")

    prior_src = sample.get("geo_prior", sample["base"])
    prior_depth = torch.as_tensor(prior_src, device=depth.device, dtype=depth.dtype)

    log_pred = depth.log()
    log_truth = truth_vals.log()
    log_diff = log_pred - log_truth
    log_err = F.smooth_l1_loss(log_pred, log_truth, beta=0.05)
    abs_rel = ((depth - truth_vals).abs() / truth_vals.clamp_min(0.1)).clamp(0.0, 2.0).mean()
    si_shape = F.smooth_l1_loss(log_diff - log_diff.median().detach(), torch.zeros_like(log_diff), beta=0.006)
    prior_vals = prior_depth[mask_t].clamp_min(1e-3)
    b_prior = (prior_vals.log() - log_truth).median().detach()
    aligned_truth = (truth_vals * b_prior.exp()).clamp_min(0.1)
    si_absrel = ((depth - aligned_truth).abs() / aligned_truth).clamp(0.0, 2.0).mean()
    if variant == "v2-direct":
        sparse = (log_err + 0.25 * abs_rel) + 0.75 * si_shape
    else:
        sparse = 0.25 * (log_err + 0.25 * abs_rel) + 1.00 * si_shape + 0.25 * si_absrel

    safe_ref = torch.where(
        mask_t,
        torch.as_tensor(reference, device=prediction.device, dtype=prediction.dtype).clamp_min(1e-3),
        torch.ones_like(prediction),
    )
    safe_pred = torch.where(mask_t, prediction.clamp_min(1e-3), torch.ones_like(prediction))
    grad_loss = _multiscale_grad_and_pair_loss(safe_pred.log(), safe_ref.log(), mask_t)

    zero = depth.new_zeros(())
    cross, anchor_loss, rel_loss, smooth_loss, gate_reg = zero, zero, zero, zero, zero

    if state["groups"]:
        cross_terms, anchor_terms, rel_terms = [], [], []
        valid = torch.as_tensor(sample["raw_valid"], device=depth.device, dtype=torch.bool)
        safe_full = torch.where(valid, prediction, torch.ones_like(prediction))
        ref_full = torch.as_tensor(reference, device=depth.device, dtype=depth.dtype)

        for bundle, group in zip(sample["bundles"], state["groups"], strict=True):
            dense_depth = anchor_sample(safe_full, bundle["uv"])
            observed = torch.as_tensor(bundle["anchor_z"], device=depth.device, dtype=depth.dtype)
            moved = group["depth"]

            w_rel = group["reliability"].detach().clamp_min(0.05)
            w_norm = w_rel / w_rel.mean().clamp_min(0.1)

            log_dense = dense_depth.log()
            log_moved = moved.log()
            if variant == "v2-direct":
                dense_align = dense_depth
                d2m = F.smooth_l1_loss(log_dense, log_moved, beta=0.05, reduction="none")
            else:
                anc_offset = ((log_dense - log_moved).detach() * w_norm).sum() / w_norm.sum().clamp_min(1e-6)
                dense_align = (dense_depth * (-anc_offset).exp()).clamp_min(1e-3)
                d2m = F.smooth_l1_loss(
                    (log_dense - log_moved) - anc_offset, torch.zeros_like(log_dense), beta=0.02, reduction="none"
                )
            per_anc = 0.5 * (
                d2m + F.smooth_l1_loss(log_moved, observed.log(), beta=0.05, reduction="none")
            )
            anchor_terms.append((per_anc * w_norm).mean())

            if variant != "v2-no-cross":
                fixed = bundle["source_geometry"]
                cross_terms.append(
                    0.25
                    * (
                        _weighted_source_reprojection_loss(dense_align, fixed, w_rel)
                        + _weighted_source_reprojection_loss(moved, fixed, w_rel)
                    )
                )
            if variant != "v2-no-rel-sup":
                coords = torch.as_tensor(bundle["uv"], device=depth.device)
                has_gt, gt_z = _match_anchor_gt(coords, mask_t, ref_full, prior_depth, radius=2, surface_tol=0.05)
                if bool(has_gt.any()):
                    abs_err = (observed[has_gt].log() - gt_z[has_gt].log()).abs()
                    labels = (abs_err <= REL_ERR_LOG_THRESH).to(depth.dtype)
                    logits_rel = group["rel_logit"][has_gt]
                    bce = F.binary_cross_entropy_with_logits(logits_rel, labels)
                    rank = _pairwise_ranking_loss(logits_rel, abs_err)
                    rel_terms.append(bce + 1.0 * rank)

        if cross_terms:
            cross = torch.stack(cross_terms).mean()
        if anchor_terms:
            anchor_loss = torch.stack(anchor_terms).mean()
        if rel_terms:
            rel_loss = torch.stack(rel_terms).mean()

        smooth_loss = _smoothness(state["correction"], sample, prior_depth)
        if variant != "v2-no-gate" and valid.any():
            gate_reg = (state["gate"][valid] - GATE_INIT_VAL).pow(2).mean()

    total = (
        sparse
        + 0.45 * grad_loss
        + 0.20 * cross
        + 0.10 * anchor_loss
        + 0.35 * rel_loss
        + 0.01 * smooth_loss
        + 0.005 * gate_reg
    )
    terms = dict(
        sparse=sparse,
        si_shape=si_shape,
        grad=grad_loss,
        cross=cross,
        anchor=anchor_loss,
        rel=rel_loss,
        smooth=smooth_loss,
        gate=gate_reg,
    )
    return total, terms
