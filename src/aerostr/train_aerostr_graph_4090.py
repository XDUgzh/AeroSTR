"""Train the full AeroSTR graph and its matched structural ablations on a frozen fold."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
from statistics import mean
import time

import run
import numpy as np
import torch

from aerostr_graph_4090 import AeroSTRGraph, VARIANTS, graph_loss
from aerostr_graph_inputs_4090 import camera_index, graph_sample
from data import digest, document, load_gt, use_project_tools, write_json
from teacher import panel


HERE = Path(__file__).resolve().parent
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 5
EFFECTIVE_BATCH = 8
SOURCE_DROPOUT = 0.20


def protocol(args, manifest, model):
    from external_models import anchors

    files = ("aerostr_graph_4090.py", "aerostr_graph_geometry_4090.py", "aerostr_graph_inputs_4090.py",
             "independent_source_geometry_4090.py", Path(__file__).name)
    return dict(
        variant=args.variant, fold=digest(manifest), frame_manifest_sha256=digest(args.frames),
        seed=args.seed, max_epochs=args.epochs, max_targets_per_flight=args.limit,
        effective_batch=EFFECTIVE_BATCH, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS, source_dropout=SOURCE_DROPOUT,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        checkpoint_selection="lowest held-in flight macro AbsRel",
        triangulation_source_sha256=digest(Path(anchors.__file__)),
        implementation=dict(run.implementation(), **{name: digest(HERE / name) for name in files}),
    )


def buckets(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["frame"]["site"]][row["frame"]["sequence"]].append(row)
    return [[group for _, group in sorted(flights.items())] for _, flights in sorted(grouped.items())]


def sample_epoch(grouped, draws, random):
    for _ in range(draws):
        site = grouped[random.integers(len(grouped))]
        flight = site[random.integers(len(site))]
        yield flight[random.integers(len(flight))]


def epoch_rate(index, epochs):
    if index < WARMUP_EPOCHS:
        return LEARNING_RATE * (index + 1) / WARMUP_EPOCHS
    progress = (index - WARMUP_EPOCHS + 1) / max(1, epochs - WARMUP_EPOCHS + 1)
    return LEARNING_RATE * 0.5 * (1 + math.cos(math.pi * progress))


def train_epoch(args, model, optimizer, train, grouped, root, derived, cameras, epoch):
    model.train()
    for param_group in optimizer.param_groups:
        param_group["lr"] = epoch_rate(epoch, args.epochs)
    random = np.random.default_rng([args.seed, epoch])
    selected = list(sample_epoch(grouped, len(train), random))
    optimizer.zero_grad(set_to_none=True)
    stats = defaultdict(list)
    sources = Counter()
    optimizer_steps = 0
    pending_gradients = False
    batch_size = 0
    for i, row in enumerate(selected, 1):
        if batch_size == 0:
            target_count = min(EFFECTIVE_BATCH, len(selected) - i + 1)
        dropped = random.random(len(row["sources"])) < SOURCE_DROPOUT
        retained = [key for key, drop in zip(row["sources"], dropped, strict=True) if not drop]
        sources[len(retained)] += 1
        sample = graph_sample(row, root, derived, cameras, args.variant, retained, archive=args.archive)
        prediction, state = model(sample)
        truth, support = load_gt(row, root)
        loss, terms = graph_loss(prediction, state, sample, truth, support, args.variant)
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
        raise RuntimeError("No trainable graph windows in this epoch")
    return dict(optimizer_steps=optimizer_steps, losses={key: mean(values) for key, values in stats.items()},
                history_size_counts=dict(sorted(sources.items())))


@torch.inference_mode()
def evaluate(model, rows, root, derived, cameras, archive):
    model.eval()
    result = []
    for row in rows:
        sample = graph_sample(row, root, derived, cameras, model.variant, archive=archive)
        prediction, details = model(sample)
        truth, support = load_gt(row, root)
        score = run.score(prediction.cpu().numpy(), truth, support, sample["uv"])
        scale = None if details["scale_delta"] is None else float(details["scale_delta"])
        shape = details["shape"]
        valid = torch.as_tensor(sample["raw_valid"], device=prediction.device)
        result.append(dict(run.result_row(row, score), graph_count=len(sample["bundles"]),
                           psc_scale=sample["psc_scale"], learned_log_scale=scale,
                           final_log_scale=None if scale is None else scale + math.log(sample["psc_scale"]),
                           shape_mean_on_fixed_grid=None if shape is None else float(shape[valid].mean())))
    return result


def fit(args):
    use_project_tools(args.archive)
    root, derived, manifest, rows = run.context(args)
    train = [row for row in rows if row["role"] == "train"]
    validation = [row for row in rows if row["role"] == "validation"]
    if args.limit:
        train, validation = panel(train, args.limit), panel(validation, args.limit)
    if not train or not validation or any(row["state"] == "missing" for row in train + validation):
        raise ValueError("Frozen graph training and validation need materialized geometry")
    fitted_ids = {row["frame"]["target_id"] for row in train}
    if fitted_ids & {row["frame"]["target_id"] for row in validation}:
        raise ValueError("Validation includes a training target")
    cameras = camera_index(args.frames, train + validation)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = AeroSTRGraph(args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    binding = protocol(args, manifest, model)
    output = args.run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bound = output / "protocol.json"
    last = output / "last.pt"
    start, best, history = 0, math.inf, []
    if bound.is_file() and document(bound) != binding:
        raise ValueError("Graph run directory belongs to a different protocol")
    if args.resume:
        state = torch.load(last, map_location=device, weights_only=True)
        if state["binding"] != binding:
            raise ValueError("Graph resume protocol differs from the checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, history = state["epoch"], state["best"], state["history"]
    elif last.exists():
        raise FileExistsError("Use --resume for an existing graph checkpoint")
    write_json(bound, binding)
    grouped = buckets(train)
    for epoch in range(start, args.epochs):
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stats = train_epoch(args, model, optimizer, train, grouped, root, derived, cameras, epoch)
        seconds = time.perf_counter() - started
        validation_scores = evaluate(model, validation, root, derived, cameras, args.archive)
        aggregate = run.summary(validation_scores)
        value = aggregate["flight_macro"]["AbsRel"]
        if value is None:
            raise RuntimeError("Validation did not score the full graph roster")
        record = dict(epoch=epoch + 1, **stats, validation=aggregate, training_seconds=seconds,
                      elapsed_seconds=time.perf_counter() - started,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        history.append(record)
        improved = value < best
        best = min(best, value)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), binding=binding,
                     epoch=epoch + 1, best=best, history=history)
        if improved:
            run.save_checkpoint(output / "best.pt", state)
        run.save_checkpoint(last, state)
        write_json(output / "history.json", history)
        write_json(output / f"validation_epoch_{epoch + 1:02d}.json", validation_scores)
        print(f"{args.variant} epoch {epoch + 1}, updates {stats['optimizer_steps']}, AbsRel {value:.6f}",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "derived", "archive", "frames", "run"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="graph")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, choices=(17, 29, 43), default=17)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Target cap per flight for a technical smoke run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Provide positive epochs, threads, and limit")
    fit(args)


if __name__ == "__main__":
    main()
