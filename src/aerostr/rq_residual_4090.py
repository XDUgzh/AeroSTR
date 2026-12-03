"""Train a support-limited local log-depth correction from sealed RQ inputs."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import CONFIG, digest, document, load_inputs
from diagnose_scale_4090 import load_prediction
from model import prepare
import run


class RQResidual(nn.Module):
    """Learn spatial corrections while preserving the RQ frame scale."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        width = CONFIG["hidden"]
        self.image_encoder = nn.Sequential(nn.Conv2d(5, width, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.track_encoder = nn.Sequential(nn.Linear(9, width), nn.GELU(), nn.Linear(width, width))
        self.weight = nn.Sequential(nn.Linear(2 * width + 2, width), nn.GELU(), nn.Linear(width, 1))
        self.shape = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.shape[-1].weight)
        nn.init.zeros_(self.shape[-1].bias)

    def forward(self, sample):
        device = self.shape[-1].weight.device

        def to_device(key):
            return torch.as_tensor(sample[key], device=device)

        base = to_device("base")
        if not sample["has_anchors"]:
            return base.clone(), None
        valid = to_device("valid")
        image = self.image_encoder(to_device("image")[None])[0].permute(1, 2, 0).flatten(0, 1)
        index = to_device("index")
        tracks = self.track_encoder(to_device("track"))[index]
        relation = to_device("geometry")
        prior = to_device("prior")
        if self.variant == "rq-shared":
            context = image[to_device("track_cell")][index]
            relation = torch.zeros_like(relation)
        else:
            context = image[:, None].expand_as(tracks)
        logits = self.weight(torch.cat((tracks, context, relation), dim=-1)).squeeze(-1)
        weights = prior * logits.sigmoid()
        messages = (weights[..., None] * tracks).sum(1) / (1 + weights.sum(1, keepdim=True))
        innovation = 0.12 * self.shape(torch.cat((image, messages), dim=-1)).tanh().squeeze(-1)
        fixed_support = -torch.expm1(-prior.sum(1))
        # Interpolate support and shape, then center only over the supported region.
        planes = torch.stack((innovation * fixed_support, fixed_support)).reshape(1, 2, *sample["grid"])
        field, support = F.interpolate(planes, base.shape, mode="bilinear", align_corners=False)[0]
        center = field[valid].sum() / support[valid].sum().clamp_min(1e-12)
        correction = field - support * center
        refined = torch.where(valid, torch.where(valid, base, 1) * correction.exp(), base)
        return refined, logits


def bind_rq_inputs(args):
    manifest = args.derived / "fold.json"
    roster = document(manifest)["rows"]
    fold_sha = digest(manifest)
    predictions = {}
    receipts = {}
    version = None
    for role in ("train", "validation"):
        directory = args.rq_runs / ("RQ-train" if role == "train" else "RQ-val")
        path = directory / "seal.json"
        seal = document(path)
        expected = [r["frame"]["target_id"] for r in roster if r["role"] == role]
        items = seal["files"]
        source_config = (seal["upstream_source_sha256"], seal["model_config"])
        if (seal["fold_sha256"] != fold_sha or seal["scope"] != role or not expected
                or [r["target_id"] for r in items] != expected or (version and version != source_config)):
            raise ValueError(f"RQ does not bind the complete {role} roster and source configuration")
        version = source_config
        receipts[role] = digest(path)
        for item in items:
            key = item["target_id"]
            if key in predictions:
                raise ValueError(f"RQ target repeated across the fold: {key}")
            predictions[key] = directory, item
    original_implementation = run.implementation

    def load_sample(row, root, derived):
        rgb, base, anchors = load_inputs(row, root, derived)
        directory, item = predictions[row["frame"]["target_id"]]
        rq = load_prediction(directory, item)
        if rq.shape != base.shape:
            raise ValueError(f"RQ working grid differs: {item['target_id']}")
        return prepare(rgb, rq.astype(base.dtype, copy=False), anchors)

    run.implementation = lambda: dict(original_implementation(), rq_residual=digest(Path(__file__)),
                                     rq_loader=digest(Path(__file__).with_name("diagnose_scale_4090.py")),
                                     rq_inputs=receipts)
    run.AeroSTR = RQResidual
    run.load_sample = load_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "predict", "score"))
    for key in ("root", "derived", "run", "rq-runs"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--variant", choices=("rq-shared", "rq-query"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command in ("train", "predict"):
        bind_rq_inputs(args)
    {"train": run.run_training, "predict": run.predict, "score": run.score_predictions}[args.command](args)


if __name__ == "__main__":
    main()
