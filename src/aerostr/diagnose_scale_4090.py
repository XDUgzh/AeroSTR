"""Swap the global log scale of paired sealed depths on the inner validation set."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from data import digest, document, load_gt, target_digest, use_project_tools, verify, write_json


def bind(directory, rows, fold_sha, method):
    path = directory / "seal.json"
    seal = document(path)
    items = seal["files"] if method == "RQ" else seal["items"]
    if (seal["fold_sha256"] != fold_sha or seal.get("limit") is not None
            or (seal["scope"] != "validation" if method == "RQ" else seal["variant"] != method)
            or [r["target_id"] for r in items] != [r["frame"]["target_id"] for r in rows]):
        raise ValueError(f"Seal does not bind the official {method} validation predictions")
    return items, digest(path)


def load_prediction(directory, item):
    filename = target_digest(item["target_id"]) + ".npz"
    if item["path"] != filename:
        raise ValueError(f"Unexpected prediction filename for {item['target_id']}")
    path = directory / filename
    verify(path, item["sha256"])
    with np.load(path, allow_pickle=False) as stored:
        return stored["depth"]


def measure(depth, rq, truth, mask, scorer):
    if depth.shape != rq.shape or depth.shape != truth.shape:
        raise ValueError("Scale comparison uses one fixed working grid")
    valid = np.isfinite(depth) & (depth > 0)
    if not np.array_equal(valid, np.isfinite(rq) & (rq > 0)) or not valid.any():
        raise ValueError("Paired scale diagnostic requires the same positive prediction domain")
    # The means use the full prediction domain. Reference depths enter only the subsequent scorer.
    factor = float(np.exp(np.log(rq[valid], dtype=np.float64).mean() -
                          np.log(depth[valid], dtype=np.float64).mean()))
    predictions = {"model": depth, "RQ": rq, "model_shape_RQ_scale": depth * factor,
                   "RQ_shape_model_scale": rq / factor}
    return factor, {name: scorer(pred, truth, mask) for name, pred in predictions.items()}


def summarize(rows):
    result = {}
    for name in rows[0]["scores"]:
        scores = [r["scores"][name] for r in rows]
        result[name] = dict(AbsRel=mean(r["AbsRel"] for r in scores),
                            p90=float(np.quantile([r["AbsRel"] for r in scores], .9)),
                            scale_bias=mean(r["scale_bias"] for r in scores),
                            shape_error=mean(r["shape_error"] for r in scores))
    return result


def evaluate(args, scorer):
    fold_sha = digest(args.fold)
    rows = [r for r in document(args.fold)["rows"] if r["role"] == "validation"]
    if len(rows) != 910:
        raise ValueError("Scale diagnostic requires the frozen first-round inner validation set")
    dirs = {name: args.runs / f"{name}-val" for name in ("RQ", *args.models)}
    attestations = {name: bind(path, rows, fold_sha, name) for name, path in dirs.items()}
    results = defaultdict(list)
    for i, row in enumerate(rows, 1):
        frame = row["frame"]
        truth, mask = load_gt(row, args.root)
        rq = load_prediction(dirs["RQ"], attestations["RQ"][0][i - 1])
        for name in args.models:
            depth = load_prediction(dirs[name], attestations[name][0][i - 1])
            factor, scores = measure(depth, rq, truth, mask, scorer)
            results[name].append(dict(target_id=frame["target_id"], flight=frame["sequence"],
                                      state=row["state"], ratio_rq_over_model=factor, scores=scores))
        if i % 200 == 0:
            print(f"Scale diagnostic {i}/{len(rows)}", flush=True)
    summary = {}
    for name, members in results.items():
        groups = defaultdict(list)
        for row in members:
            groups[(row["flight"], "all")].append(row)
            groups[(row["flight"], row["state"])].append(row)
        summary[name] = [dict(flight=flight, state=state, frames=len(subset), scores=summarize(subset))
                         for (flight, state), subset in sorted(groups.items())]
    write_json(args.output, dict(fold_sha256=fold_sha, purpose="inner validation scale diagnostic",
                                 targets=len(rows), seal_sha256s={k: v[1] for k, v in attestations.items()},
                                 summary=summary, rows=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "fold", "runs", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("models", choices=("A", "B", "C"), nargs="+")
    args = parser.parse_args()
    use_project_tools(args.root)
    from run_unidepth import score_depth

    evaluate(args, score_depth)


if __name__ == "__main__":
    main()
