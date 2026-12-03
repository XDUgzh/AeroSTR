"""Trainable shared 3D anchor graph with separated metric scale and dense shape."""

import torch
from torch import nn
from torch.nn import functional as F

from aerostr_graph_geometry_4090 import source_reprojection_loss


VARIANTS = ("graph", "graph-direct", "graph-independent", "graph-2d", "graph-fixed-q", "graph-no-cross")
GRAPH_WIDTH = 64
IMAGE_WIDTH = 32
UPDATE_ROUNDS = 3
ANCHOR_LOG_LIMIT = 0.04
SCALE_LOG_LIMIT = 0.18
SHAPE_LOG_LIMIT = 0.20


class AeroSTRGraph(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown graph architecture: {variant}")
        self.variant = variant
        w, c = GRAPH_WIDTH, IMAGE_WIDTH
        self.image = nn.Sequential(nn.Conv2d(5, c, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.anchor = nn.Sequential(nn.Linear(9, w), nn.GELU(), nn.Linear(w, w))
        self.messages = nn.ModuleList(nn.Sequential(nn.Linear(2 * w + 3, w), nn.GELU(), nn.Linear(w, w))
                                      for _ in range(UPDATE_ROUNDS))
        self.normalise = nn.ModuleList(nn.LayerNorm(w) for _ in range(UPDATE_ROUNDS))
        self.update_anchor = nn.Linear(w, 1)
        self.reliability = None if variant == "graph-fixed-q" else nn.Linear(w, 1)
        self.attend = nn.Sequential(nn.Linear(w + c + 3, c), nn.GELU(), nn.Linear(c, 1))
        self.decode = nn.Sequential(nn.Conv2d(c + w + 2, 64, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(64, 96, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(96, 128, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(128, 32, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(32, 2, 1))
        for layer in (self.update_anchor, self.decode[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def transfer(self, bundle, image, grid, work_shape, *, fixed_anchors):
        device = image.device

        def tensor(key):
            return torch.as_tensor(bundle[key], device=device)

        source = tensor("track")
        xyz, anchor_z, quality = (tensor(k) for k in ("xyz", "anchor_z", "quality"))
        neighbours = tensor("adjacency")
        code = self.anchor(source)
        if neighbours.shape[1]:
            delta = (xyz[neighbours] - xyz[:, None]) / anchor_z.median().clamp_min(0.1)
            delta = delta.clamp(-4.0, 4.0)
            weight = quality[neighbours]
            for op, norm in zip(self.messages, self.normalise, strict=True):
                current = code[:, None].expand(-1, neighbours.shape[1], -1)
                pair = torch.cat((current, code[neighbours], delta), dim=-1)
                message = (op(pair) * weight[..., None]).sum(1) / (1 + weight.sum(1, keepdim=True))
                code = norm(code + message)

        shift = torch.zeros_like(anchor_z) if fixed_anchors else (
            ANCHOR_LOG_LIMIT * self.update_anchor(code).squeeze(-1).tanh())
        reliability = quality if self.reliability is None else self.reliability(code).squeeze(-1).sigmoid()
        index, prior = tensor("index"), tensor("prior")
        local_code = code[index]
        local_context = image[:, None].expand(-1, index.shape[1], -1)
        projected_residual = (source[:, 0] + shift)[index]
        attended = self.attend(torch.cat((local_code, local_context, tensor("geometry"),
                                          projected_residual[..., None]), dim=-1)).squeeze(-1).sigmoid()
        weights = prior * reliability[index] * attended
        weight_sum = weights.sum(dim=1)
        message = (weights[..., None] * local_code).sum(dim=1) / (1 + weight_sum[:, None])
        residual = (weights * projected_residual).sum(dim=1) / (1 + weight_sum)
        support = -torch.expm1(-prior.sum(1))
        combined = torch.cat((image, message, residual[:, None], support[:, None]), dim=1)
        coarse = combined.T.reshape(1, combined.shape[1], *grid)
        quarter = tuple((size + 3) // 4 for size in work_shape)
        features = F.interpolate(coarse, size=quarter, mode="bilinear", align_corners=False)
        logits = self.decode(features)
        dense = F.interpolate(logits, size=work_shape, mode="bilinear", align_corners=False)[0]
        strength = F.interpolate(support.reshape(1, 1, *grid), size=work_shape,
                                 mode="bilinear", align_corners=False)[0, 0]
        return dense, strength, dict(depth=anchor_z * shift.exp(), reliability=reliability)

    def forward(self, sample, *, fixed_scale=False, fixed_anchors=False):
        device = self.update_anchor.weight.device
        base = torch.as_tensor(sample["base"], device=device)
        bundles = sample["bundles"]
        if not bundles:
            zero = torch.zeros_like(base)
            direct = self.variant == "graph-direct" and not fixed_scale
            return base.clone(), dict(scale_delta=None if direct else base.new_zeros(()),
                                      shape=None if direct else zero, correction=zero, groups=[])

        rgbd = torch.as_tensor(sample["image"], device=device)
        image = self.image(rgbd[None])[0].permute(1, 2, 0).flatten(0, 1)
        estimates = [self.transfer(bundle, image, sample["grid"], base.shape, fixed_anchors=fixed_anchors)
                     for bundle in bundles]
        support_stack = torch.stack([x[1] for x in estimates])
        support = support_stack.max(dim=0).values
        if len(estimates) == 1:
            dense = estimates[0][0]
        else:
            channels = torch.stack([x[0] for x in estimates])
            dense = (channels * support_stack[:, None]).sum(dim=0) / support_stack.sum(dim=0).clamp_min(1e-9)
        valid = torch.as_tensor(sample["raw_valid"], device=device)
        vote = SCALE_LOG_LIMIT * dense[0].tanh()
        local = SHAPE_LOG_LIMIT * support * dense[1].tanh()
        if self.variant == "graph-direct" and not fixed_scale:
            scale, field = None, None
            correction = vote + local
        else:
            scale = base.new_zeros(()) if fixed_scale else vote[valid].mean()
            center = local[valid].sum() / support[valid].sum().clamp_min(1e-9)
            field = local - support * center
            correction = scale + field
        safe_base = torch.where(valid, base, 1)
        prediction = torch.where(valid, safe_base * correction.exp(), base)
        return prediction, dict(scale_delta=scale, shape=field, correction=correction,
                                groups=[x[2] for x in estimates])


def anchor_sample(depth, uv):
    coords = torch.as_tensor(uv, device=depth.device, dtype=depth.dtype)
    normaliser = depth.new_tensor([depth.shape[1], depth.shape[0]])
    grid = (2 * coords / normaliser - 1).view(1, 1, -1, 2)
    return F.grid_sample(depth[None, None], grid, padding_mode="border", align_corners=False).flatten()


def smoothness(correction, sample):
    valid = torch.as_tensor(sample["raw_valid"], device=correction.device)
    rgb = torch.as_tensor(sample["image"][:3], device=correction.device)
    rgb = F.interpolate(rgb[None], correction.shape, mode="bilinear", align_corners=False)[0]
    terms = []
    for dim in (-1, -2):
        rgb_edge = torch.diff(rgb, dim=dim).abs().mean(dim=0)
        delta = torch.diff(correction, dim=dim).abs()
        support = (valid[:, :-1] & valid[:, 1:]) if dim == -1 else (valid[:-1] & valid[1:])
        terms.append((delta[support] * (-5 * rgb_edge[support]).exp()).sum() / support.sum().clamp_min(1))
    return sum(terms) * 0.5


def graph_loss(prediction, state, sample, reference, mask, variant):
    depth = prediction[torch.as_tensor(mask, device=prediction.device)]
    if depth.numel() == 0:
        return None, {}
    truth = torch.as_tensor(reference[mask], device=depth.device, dtype=depth.dtype)
    if not bool((torch.isfinite(depth) & (depth > 0)).all()):
        raise ValueError("Invalid depth on the fixed training support")
    sparse = F.smooth_l1_loss(depth.log(), truth.log(), beta=0.05)
    zero = depth.new_zeros(())
    cross, observation, regularizer = zero, zero, zero
    if state["groups"]:
        cross_terms, anchor_terms = [], []
        valid = torch.as_tensor(sample["raw_valid"], device=depth.device)
        safe_pred = torch.where(valid, prediction, 1)
        for bundle, group in zip(sample["bundles"], state["groups"], strict=True):
            # At a raster boundary, the support is frozen by the positive PSC grid.
            dense_depth = anchor_sample(safe_pred, bundle["uv"])
            observed = torch.as_tensor(bundle["anchor_z"], device=depth.device, dtype=depth.dtype)
            moved = group["depth"]
            anchor_terms.append((F.smooth_l1_loss(dense_depth.log(), moved.log(), beta=0.05)
                                 + F.smooth_l1_loss(moved.log(), observed.log(), beta=0.05)) * 0.5)
            if variant != "graph-no-cross":
                fixed = bundle["source_geometry"]
                cross_terms.append((source_reprojection_loss(dense_depth, fixed)
                                    + source_reprojection_loss(moved, fixed)) * 0.25)
        if cross_terms:
            cross = torch.stack(cross_terms).mean()
        observation = torch.stack(anchor_terms).mean()
        regularizer = smoothness(state["correction"], sample)
    terms = dict(sparse=sparse, cross=cross, anchor=observation, smooth=regularizer)
    return sparse + 0.2 * cross + 0.1 * observation + 0.01 * regularizer, terms
