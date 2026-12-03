"""Evaluate the archived RQ algorithm with the same anchor manifest as A/B/C."""
import argparse
import ast
import math
from pathlib import Path
import time

import cv2
import numpy as np

from data import digest, document, input_path, load_gt, load_inputs, target_digest, use_project_tools, verify, write_json
from model import prepare
from run import result_row, score, summary


def rq_function(source):
    selected = ("gf", "lowres", "sample_nn", "anchor_quality", "predict")
    parsed = ast.parse(source.read_text(encoding="utf-8-sig"))
    code = ast.Module(body=[node for node in parsed.body
                           if isinstance(node, ast.FunctionDef) and node.name in selected],
                      type_ignores=[])

    def cam(frame):
        if frame["work_pixel_center_offset"] != 0.5:
            raise ValueError("RQ expects half-pixel centers")
        return np.asarray(frame["K"], np.float64), np.asarray(frame["T_wc"], np.float64)

    namespace = {"np": np, "cv2": cv2, "math": math, "cam": cam}
    exec(compile(code, str(source), "exec"), namespace)
    return namespace["predict"]


def recovered_scale(row, root, derived, archive):
    anchor = row["anchor"]
    if not anchor or row["state"] == "no_source":
        return 1.
    path = anchor["path"]
    try:
        p = input_path(root, derived, path)
    except FileNotFoundError:
        prefix = "服务器内容/TRANSFER_ALL/01_AeroSTR/"
        if not path.startswith(prefix):
            raise
        p = archive / path.removeprefix(prefix)
    verify(p, anchor["sha256"])
    with np.load(p, allow_pickle=False) as content:
        return float(content["psc_scale"])


def predict(args, rows):
    rq = rq_function(args.source)
    frozen = document(args.settings)["best_any_config"]
    if frozen["transfer"] or not frozen["quality"] or frozen["scale"] != "psc":
        raise ValueError("Expected the archived RQ baseline configuration")
    items = []
    args.run.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for i, row in enumerate(rows, 1):
        rgb, base, anchor = load_inputs(row, args.root, args.derived)
        task = dict(target=row["frame"], sources=row["sources"])
        if anchor is None:
            task["psc_g1"] = recovered_scale(row, args.root, args.derived, args.archive)
        prediction, info = rq(task, dict(D=base, A=anchor, Ds=[], rgb=rgb), frozen, {})
        sample = prepare(rgb, base, anchor)
        tid = row["frame"]["target_id"]
        path = args.run / (target_digest(tid) + ".npz")
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, depth=prediction, anchor_uv=sample["uv"])
        temp.replace(path)
        items.append(dict(target_id=tid, path=path.name, sha256=digest(path), mode=info["mode"]))
        if i % 100 == 0:
            print("RQ", i, "/", len(rows), flush=True)
    payload = dict(scope=args.role, model_config=frozen, upstream_source_sha256=digest(args.source),
                   fold_sha256=digest(args.derived / "fold.json"), elapsed_s=time.perf_counter() - started,
                   files=items)
    write_json(args.run / "seal.json", payload)


def scoring(args, rows):
    receipt = document(args.run / "seal.json")
    if receipt["fold_sha256"] != digest(args.derived / "fold.json"):
        raise RuntimeError("RQ state and score roster differ")
    if [r["frame"]["target_id"] for r in rows] != [r["target_id"] for r in receipt["files"]]:
        raise RuntimeError("Incomplete RQ predictions")
    metrics = []
    for row, item in zip(rows, receipt["files"]):
        p = args.run / item["path"]
        verify(p, item["sha256"])
        with np.load(p, allow_pickle=False) as stored:
            reference, mask = load_gt(row, args.root)
            entry = score(stored["depth"], reference, mask, stored["anchor_uv"])
        metrics.append(result_row(row, dict(entry, mode=item["mode"])))
    aggregate = summary(metrics)
    write_json(args.run / "metrics.json", {"summary": aggregate, "rows": metrics})
    print(aggregate, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("predict", "score"))
    for name in ("root", "derived", "run", "archive"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--settings", type=Path)
    p.add_argument("--role", choices=("train", "validation", "test"), default="validation")
    a = p.parse_args()
    use_project_tools(a.root)
    cv2.setNumThreads(2)
    roster = [r for r in document(a.derived / "fold.json")["rows"] if r["role"] == a.role]
    if not roster:
        raise ValueError("RQ evaluation roster is empty")
    (predict if a.action == "predict" else scoring)(a, roster)
