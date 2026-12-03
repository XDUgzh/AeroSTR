"""AeroSTR on a shared image grid with optional query-dependent track transfer."""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from data import CONFIG as C
from teacher import anchor_fields, valid_depth


def prepare(rgb, base, anchors):
    h, w = base.shape
    stride = C["query_stride"]
    gh, gw = math.ceil(h / stride), math.ceil(w / stride)
    y, x = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    centre = np.stack((np.minimum((x + .5) * stride, w - .5),
                       np.minimum((y + .5) * stride, h - .5)), axis=-1).reshape(-1, 2)
    valid = valid_depth(base)
    safe = np.log(np.where(valid, base, 1))
    pad = ((0, gh * stride - h), (0, gw * stride - w))
    vp = np.pad(valid.astype(np.float32), pad)
    denom = cv2.resize(vp, (gw, gh), interpolation=cv2.INTER_AREA)
    lp = cv2.resize(np.pad(safe, pad), (gw, gh), interpolation=cv2.INTER_AREA)
    lp = np.divide(lp, denom, out=np.zeros_like(lp), where=denom > 0)
    im = cv2.resize(np.pad(rgb, (*pad, (0, 0)), mode="edge"), (gw, gh), interpolation=cv2.INTER_AREA) / 255.0
    image = np.concatenate((im, (lp / 5)[..., None], denom[..., None]), axis=-1)
    if anchors is None:
        return dict(base=base, uv=np.empty((0, 2), np.float32), has_anchors=False)
    good, residual, views, angle, rms = anchor_fields(base, anchors)
    sel = anchors["budget_indices_512"][:C["track_budget"]]
    sel = sel[good[sel]]
    if not len(sel):
        return dict(base=base, uv=np.empty((0, 2), np.float32), has_anchors=False)
    uv = anchors["uv_px"][sel]
    z = anchors["z_m"][sel]
    xyz = anchors["xyz_target"][sel] / z[:, None]
    track = np.column_stack((residual[sel].clip(-2, 2),
                             np.log1p(anchors["weights"][sel]),
                             np.log1p(angle[sel]) / 3,
                             rms[sel] / 2, views[sel] / 4,
                             np.log(z) / 5, xyz.clip(-4, 4)))
    count = min(len(sel), C["neighbours"])
    distances, idx = cKDTree(uv).query(centre, k=list(range(1, count + 1)), workers=1)
    if count < C["neighbours"]:
        missing = C["neighbours"] - count
        distances = np.pad(distances, ((0, 0), (0, missing)), constant_values=np.inf)
        idx = np.pad(idx, ((0, 0), (0, missing)))
    radius = C["model_radius_px"]
    available = distances <= radius
    geom = (uv[idx] - centre[:, None]) / radius
    # All controls receive the same fixed spatial bandwidth and candidates.
    prior = np.exp(-0.5 * (distances / (radius / 2))**2) * available
    anchor_cell = np.floor(uv / stride).astype(int)
    flat_anchor = anchor_cell[:, 1].clip(0, gh - 1) * gw + anchor_cell[:, 0].clip(0, gw - 1)
    return dict(base=base, valid=valid, grid=(gh, gw), image=image.transpose(2, 0, 1).copy().astype(np.float32),
                track=track.astype(np.float32), uv=uv, track_cell=flat_anchor, track_id=anchors["anchor_id"][sel],
                group=np.floor(uv / C["group_cell_px"]).astype(int), index=idx,
                geometry=geom.astype(np.float32), prior=prior.astype(np.float32), has_anchors=True)


class AeroSTR(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in ("A", "B", "C"):
            raise ValueError(variant)
        self.variant = variant
        d = C["hidden"]
        self.image_encoder = nn.Sequential(nn.Conv2d(5, d, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(d, d, 3, padding=1), nn.GELU())
        self.track_encoder = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))
        self.weight = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, 1))
        self.shape = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.scale = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.shape[-1].weight)
        nn.init.zeros_(self.shape[-1].bias)
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.zeros_(self.scale[-1].bias)

    def forward(self, sample):
        device = next(self.parameters()).device

        def tensor(key):
            return torch.as_tensor(sample[key], device=device)

        base = tensor("base")
        if not sample["has_anchors"]:
            return base.clone(), None
        image = self.image_encoder(tensor("image")[None]).squeeze(0).permute(1, 2, 0).flatten(0, 1)
        track_features = self.track_encoder(tensor("track"))
        index = tensor("index")
        geometry = tensor("geometry")
        prior = tensor("prior")
        track = track_features[index]
        if self.variant == "A":
            context = image[tensor("track_cell")][index]
            relation = torch.zeros_like(geometry)
        else:
            context = image[:, None].expand_as(track)
            relation = geometry
        logits = self.weight(torch.cat((track, context, relation), dim=-1)).squeeze(-1)
        weight = prior * torch.sigmoid(logits)
        total = 1 + weight.sum(1)
        message = (weight[..., None] * track).sum(1) / total[:, None]
        fixed_residual = (weight * tensor("track")[index, 0]).sum(1) / total
        support = 1 - total.reciprocal()
        shape = fixed_residual + support * self.shape(torch.cat((image, message), dim=-1)).squeeze(-1)
        scale = 0.8 * self.scale(torch.cat((image.mean(0), track_features.mean(0)))).tanh().squeeze()
        field = F.interpolate(shape.view(1, 1, *sample["grid"]), size=base.shape,
                              mode="bilinear", align_corners=False)[0, 0]
        field = 0.7 * (field / .7).tanh()
        valid = tensor("valid")
        field = field - field[valid].mean()
        depth = torch.where(valid, torch.where(valid, base, 1) * torch.exp(scale + field), base)
        return depth, logits


def training_loss(pred, logits, sample, reference, mask, labels, variant):
    depth = pred[torch.as_tensor(mask, device=pred.device)]
    truth = torch.as_tensor(reference[mask], device=pred.device)
    if not len(depth):
        return None, None
    good = torch.isfinite(depth) & (depth > 0)
    if not bool(good.all()):
        raise ValueError("Invalid prediction on fixed reference support")
    main = F.smooth_l1_loss(depth.log(), truth.log(), beta=.05)
    if variant != "C" or labels is None or logits is None:
        return main, None
    cell = labels["cell"].astype(np.int64)
    q = cell[:, 0] * sample["grid"][1] + cell[:, 1]
    match = ((sample["group"][sample["index"][q]] == labels["group"][:, None]).all(-1) &
             (sample["prior"][q] > 0) &
             np.isin(sample["track_id"], labels["teacher_ids"])[sample["index"][q]])
    usable = match.any(1)
    if not usable.any():
        return main, None
    mask_tensor = torch.as_tensor(match[usable], device=pred.device)
    scores = logits[torch.as_tensor(q[usable], device=pred.device)]
    mean_score = (scores * mask_tensor).sum(1) / mask_tensor.sum(1)
    target = torch.as_tensor(np.clip(labels["gain"][usable] / .02, -3, 3), device=pred.device)
    auxiliary = F.smooth_l1_loss(mean_score, target, beta=.5)
    return main + C["auxiliary_weight"] * auxiliary, int(len(target))
