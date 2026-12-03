"""Audit and aggregate frozen UniDepthV2 E01-E04 and paired E15 runs."""

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASETS = ["UAVScenes", "UseGeo", "MidAir", "TartanAir"]
CONTROLS = DATASETS[:3]
EXPERIMENTS = dict(zip(DATASETS, ["E01", "E02", "E03", "E04"]))
METRICS = ["AbsRel", "RMSE_m", "logMAE", "delta1", "signed_log_bias", "scale_bias", "shape_error"]
ALIASES = {"ScaleBias": "scale_bias", "ShapeMAE": "shape_error"}
LABELS = {"AbsRel": "AbsRel (unitless)", "RMSE_m": "RMSE (m)",
          "logMAE": "logMAE (natural-log units)", "delta1": r"$\delta_1$ (fraction)",
          "signed_log_bias": "Signed log bias (natural-log units)",
          "scale_bias": "ScaleBias (natural-log units)", "shape_error": "ShapeMAE (natural-log units)"}
DISPLAY_METRICS = METRICS[:4]
RUNNER_TRANSITION = {
    "noK_runner_sha256": "95fd6b41ccec32bb2fdc9608983578d5878bdbb72416ea7bac5773e2717be76e",
    "knownK_runner_sha256": "4b4db2a849466a9dd62d2ef793b2074e1ac2a5f167fca451dd0070026c2aa826",
    "reason": "Explicit storage-only runner change adds --results-root and --disk-reserve-gib, selects output volume/reserve and records storage_policy outside numerical identity",
}
POLICY = {
    "version": "aerostr-summary-e01-e04-e15-20261110-v1",
    "frame_weighting": "arithmetic mean of scored per-frame metrics, equal weight per frame, including per-frame RMSE",
    "natural_group_macro": {
        "UAVScenes": "equal mean over four site frame-means",
        "UseGeo": "equal mean over three block frame-means",
        "MidAir": "equal mean over eight trajectory frame-means",
        "TartanAir": "equal mean over five environments, each environment an equal mean over its three trajectory frame-means",
    },
    "null_metrics": "exclude unscored frames per metric and report frame/group/reference-pixel supports",
    "E02_main_reference": "official range-to-optical-z core CSV, independent LiDAR scores are delivered by the E02/E18 evaluator",
    "paired_difference": "knownK minus noK on exactly matched target IDs and identical RGB/reference identities, retained at per-frame level",
    "units": LABELS,
    "runner_transition_exception": RUNNER_TRANSITION,
    "statistical_intervals": None,
    "cross_dataset_aggregation": None,
    "figure_contract": {
        "claim": "Dataset and natural-group point estimates describe frozen single-frame metric accuracy and the effect of given intrinsics on identical targets",
        "archetype": "quantitative grid",
        "backend": "Python matplotlib",
        "panels": DISPLAY_METRICS,
        "formats": ["png", "pdf", "svg"],
        "dimensions_inches": [7.2, 5.7],
        "center": "frame mean or explicitly labeled natural-group macro mean",
        "source_data": "raw per-frame and grouped scalar CSV tables",
    },
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(value)
    os.replace(temporary, path)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def keyed(rows, label):
    result = {}
    for row in rows:
        key = row["target_id"]
        if key in result:
            raise ValueError(f"Duplicate target {key} in {label}")
        result[key] = row
    return result


def parse_number(value):
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite metric {value}")
    return number


def parse_frame(row):
    result = dict(row)
    for metric in METRICS:
        result[metric] = parse_number(row.get(metric))
    for field in ["valid_reference_count", "invalid_prediction_count", "invalid_prediction_on_reference"]:
        result[field] = int(row.get(field) or 0)
        if result[field] < 0:
            raise ValueError("Negative frame support")
    result["fallback"] = str(row.get("fallback", False)).lower() == "true"
    if any(result[key] is None for key in METRICS) and any(result[key] is not None for key in METRICS):
        raise ValueError(f"Inconsistent per-metric support in {row['target_id']}")
    for alias, metric in ALIASES.items():
        if row.get(alias) not in [None, ""] and parse_number(row[alias]) != result[metric]:
            raise ValueError(f"Metric alias disagrees for {row['target_id']}")
    if result["AbsRel"] is not None and (result["valid_reference_count"] == 0 or result["invalid_prediction_on_reference"]):
        raise ValueError(f"Scored frame has invalid support for {row['target_id']}")
    return result


def natural_group(dataset, row):
    if dataset in ["UAVScenes", "TartanAir"]:
        value = row.get("site")
        if not value:
            raise ValueError(f"Missing natural site/environment for {row['target_id']}")
        return value
    return row["sequence"]


def summarize(rows, dataset, level, group, mode, run_id, metric_names=None):
    metric_names = metric_names or METRICS
    result = {"experiment": EXPERIMENTS[dataset], "dataset": dataset, "camera_mode": mode,
              "run_id": run_id, "level": level, "group": group, "frames": len(rows),
              "scored_frames": sum(row[metric_names[0]] is not None for row in rows),
              "reference_pixels": sum(row["valid_reference_count"] for row in rows),
              "invalid_prediction_on_reference": sum(row["invalid_prediction_on_reference"] for row in rows),
              "fallback_frames": sum(row.get("fallback", False) for row in rows),
              "fallback_rate": sum(row.get("fallback", False) for row in rows) / len(rows) if rows else None}
    for status in ["failed", "invalid_prediction", "no_reference", "ok"]:
        result[f"status_{status}_frames"] = sum(row.get("status") == status for row in rows)
    for metric in metric_names:
        supported = [row for row in rows if row[metric] is not None]
        result[metric] = float(np.mean([row[metric] for row in supported])) if supported else None
        result[f"{metric}_frame_support"] = len(supported)
        result[f"{metric}_reference_pixel_support"] = sum(row["valid_reference_count"] for row in supported)
    for alias, metric in ALIASES.items():
        if metric in result:
            result[alias] = result[metric]
    return result


def aggregate(rows, dataset, mode, run_id):
    sequences, natural = {}, {}
    for row in rows:
        sequences.setdefault(row["sequence"], []).append(row)
        natural.setdefault(natural_group(dataset, row), []).append(row)
    sequence_rows = [summarize(items, dataset, "sequence_frame_mean", group, mode, run_id)
                     for group, items in sorted(sequences.items())]
    group_rows = []
    for group, items in sorted(natural.items()):
        summary = summarize(items, dataset, "natural_group_mean", group, mode, run_id)
        if dataset == "TartanAir":
            children = [row for row in sequence_rows if any(item["sequence"] == row["group"] for item in items)]
            for metric in METRICS:
                values = [row[metric] for row in children if row[metric] is not None]
                summary[metric] = float(np.mean(values)) if values else None
                summary[f"{metric}_trajectory_support"] = len(values)
            summary["weighting"] = "equal trajectory means within environment"
        else:
            summary["weighting"] = "equal scored frames within natural group"
        summary.update({alias: summary[metric] for alias, metric in ALIASES.items()})
        group_rows.append(summary)
    frame = summarize(rows, dataset, "dataset_frame_mean", "all_targets", mode, run_id)
    frame["weighting"] = POLICY["frame_weighting"]
    macro = summarize(rows, dataset, "dataset_natural_group_macro", "all_natural_groups", mode, run_id)
    macro["weighting"] = POLICY["natural_group_macro"][dataset]
    macro["natural_groups"] = len(group_rows)
    for metric in METRICS:
        values = [row[metric] for row in group_rows if row[metric] is not None]
        macro[metric] = float(np.mean(values)) if values else None
        macro[f"{metric}_natural_group_support"] = len(values)
    macro.update({alias: macro[metric] for alias, metric in ALIASES.items()})
    return [frame, macro], group_rows, sequence_rows


def load_run(path, dataset, mode):
    path = Path(path)
    completion = read_json(path / "completion.json")
    metadata = read_json(path / "meta/run.json")
    identity = metadata["identity"]
    identity_hash = metadata["identity_sha256"]
    if completion["status"] != "complete" or completion["identity_sha256"] != identity_hash:
        raise ValueError(f"Run is incomplete or its completion identity differs for {path}")
    if canonical_hash(identity) != identity_hash or identity["camera_mode"] != mode:
        raise ValueError(f"Run identity hash/mode mismatch for {path}")
    if identity.get("method") != "UniDepthV2" or identity.get("dataset_filter") != [dataset]:
        raise ValueError(f"Wrong method/dataset identity in {path}")
    for field in ["source", "weights", "adapter_sha256", "data_profile", "data_profile_sha256",
                  "precision", "device", "numerical_runtime", "runtime_compatibility", "resolution_level",
                  "work_max_edge", "runner_sha256", "selected_records_sha256"]:
        if field not in identity:
            raise ValueError(f"Missing numerical provenance field {field} in {path}")
    required = ["meta/run.json", "metrics/per_frame.csv", "manifests/selected_targets.jsonl", "manifests/backbone_cache.jsonl"]
    source_hashes = {}
    for name in required:
        actual = digest(path / name)
        if completion.get("files", {}).get(name) != actual:
            raise ValueError(f"Frozen input hash mismatch for {path / name}")
        source_hashes[name] = actual
    target_records = read_jsonl(path / "manifests/selected_targets.jsonl")
    if canonical_hash(target_records) != identity["selected_records_sha256"]:
        raise ValueError(f"Selected-target semantic identity differs for {path}")
    targets = keyed(target_records, str(path))
    cache = keyed(read_jsonl(path / "manifests/backbone_cache.jsonl"), str(path))
    with (path / "metrics/per_frame.csv").open(encoding="utf-8-sig", newline="") as stream:
        frames = keyed([parse_frame(row) for row in csv.DictReader(stream)], str(path))
    if set(frames) != set(targets) or set(cache) != set(targets):
        raise ValueError(f"Run target/frame/cache ID sets differ for {path}")
    if len(frames) != completion["selected_frames"] or len(frames) != completion["per_frame_rows"]:
        raise ValueError(f"Completion row count differs for {path}")
    for target_id, row in frames.items():
        target, committed = targets[target_id], cache[target_id]
        if row["dataset"] != dataset or target["dataset"] != dataset:
            raise ValueError("Mixed dataset in a dataset run")
        for field in ["sequence", "site"]:
            if str(row.get(field) or "") != str(target.get(field) or ""):
                raise ValueError(f"Frame grouping differs from frozen target manifest for {target_id}")
        if committed["identity_sha256"] != identity_hash or not committed.get("rgb_sha256") or not committed.get("reference_sha256"):
            raise ValueError(f"Missing/mismatched committed identity for {target_id}")
        if row["status"] != committed["status"]:
            raise ValueError(f"CSV/cache status mismatch for {target_id}")
        row.update(rgb_sha256=committed["rgb_sha256"], reference_sha256=committed["reference_sha256"],
                   run_identity_sha256=identity_hash, camera_mode=mode, run_id=path.name,
                   natural_group=natural_group(dataset, row))
    return {"path": path, "dataset": dataset, "mode": mode, "metadata": metadata,
            "identity": identity, "frames": frames, "targets": targets, "hashes": source_hashes}


def verify_control(no_k, known_k):
    if no_k["mode"] != "noK" or known_k["mode"] != "knownK" or no_k["dataset"] != known_k["dataset"]:
        raise ValueError("E15 requires distinct noK/knownK modes for one dataset")
    if set(no_k["frames"]) != set(known_k["frames"]):
        raise ValueError("E15 rejects unmatched target IDs")
    left, right = copy.deepcopy(no_k["identity"]), copy.deepcopy(known_k["identity"])
    left.pop("camera_mode")
    right.pop("camera_mode")
    transition = None
    if left.get("runner_sha256") != right.get("runner_sha256"):
        if (left.get("runner_sha256"), right.get("runner_sha256")) != (RUNNER_TRANSITION["noK_runner_sha256"], RUNNER_TRANSITION["knownK_runner_sha256"]):
            raise ValueError("E15 rejects an unrecognized runner provenance change")
        transition = RUNNER_TRANSITION
        left.pop("runner_sha256")
        right.pop("runner_sha256")
    if left != right:
        changed = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
        raise ValueError(f"E15 numerical/config/source identities differ in {changed}")
    for target_id, row in no_k["frames"].items():
        other = known_k["frames"][target_id]
        for field in ["rgb_sha256", "reference_sha256", "valid_reference_count", "sequence", "site"]:
            if row.get(field) != other.get(field):
                raise ValueError(f"E15 paired {field} differs for {target_id}")
        a, b = no_k["targets"][target_id], known_k["targets"][target_id]
        for field in ["K", "T_wc", "width", "height", "work_pixel_center_offset"]:
            if a.get(field) != b.get(field):
                raise ValueError(f"E15 paired camera/grid {field} differs for {target_id}")
    return {"dataset": no_k["dataset"], "paired_targets": len(no_k["frames"]),
            "noK_identity_sha256": no_k["metadata"]["identity_sha256"],
            "knownK_identity_sha256": known_k["metadata"]["identity_sha256"],
            "matched_fields": "target_IDs, RGB/reference hashes, GT pixel count, camera grid, weights/config/source/numerical identities",
            "allowed_runner_transition": transition,
            "noK_storage_policy": no_k["metadata"].get("storage_policy"),
            "knownK_storage_policy": known_k["metadata"].get("storage_policy")}


def paired_rows(no_k, known_k):
    verification = verify_control(no_k, known_k)
    rows, difference_frames = [], []
    for target_id, base in sorted(no_k["frames"].items()):
        control = known_k["frames"][target_id]
        row = {key: base.get(key) for key in ["target_id", "dataset", "sequence", "site", "natural_group",
                                             "rgb_sha256", "reference_sha256", "valid_reference_count"]}
        row.update(noK_status=base["status"], knownK_status=control["status"],
                   noK_fallback=base["fallback"], knownK_fallback=control["fallback"],
                   noK_invalid_prediction_on_reference=base["invalid_prediction_on_reference"],
                   knownK_invalid_prediction_on_reference=control["invalid_prediction_on_reference"],
                   noK_identity_sha256=base["run_identity_sha256"], knownK_identity_sha256=control["run_identity_sha256"])
        difference = {key: base.get(key) for key in ["target_id", "dataset", "sequence", "site", "valid_reference_count"]}
        difference.update(status="ok" if base["AbsRel"] is not None and control["AbsRel"] is not None else "unscored_pair",
                          invalid_prediction_on_reference=max(base["invalid_prediction_on_reference"], control["invalid_prediction_on_reference"]), fallback=False)
        for metric in METRICS:
            a, b = base[metric], control[metric]
            value = b - a if a is not None and b is not None else None
            row.update({f"noK_{metric}": a, f"knownK_{metric}": b, f"knownK_minus_noK_{metric}": value})
            difference[metric] = value
        rows.append(row)
        difference_frames.append(difference)
    return rows, difference_frames, verification


def short_group(value):
    return value.rsplit("/", 1)[-1].replace("trajectory_", "traj ")


def plot_metrics(path, rows, title, source_table, series_field=None, difference=False):
    """Categorical point estimates retain editable vector text and raw values."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "legend.frameon": False})
    groups = list(dict.fromkeys(row["group"] for row in rows))
    series = list(dict.fromkeys(row[series_field] for row in rows)) if series_field else [None]
    lookup = {(row["group"], row.get(series_field) if series_field else None): row for row in rows}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.7), layout="constrained")
    colors, markers = ["#346C91", "#B16A3A"], ["o", "s"]
    for axis, metric, letter in zip(axes.flat, DISPLAY_METRICS, "abcd"):
        for index, value in enumerate(series):
            selected = [lookup.get((group, value), {}) for group in groups]
            values = [row.get(metric) if row.get(metric) is not None else np.nan for row in selected]
            offset = (index - (len(series) - 1) / 2) * .15
            axis.scatter(np.arange(len(groups)) + offset, values, s=28, color=colors[index % 2],
                         marker=markers[index % 2], label=str(value) if value is not None else None)
        axis.set_ylabel(("knownK − noK " if difference else "") + LABELS[metric])
        axis.set_xticks(np.arange(len(groups)))
        axis.set_xticklabels([short_group(group) for group in groups], rotation=35 if len(groups) > 4 else 0,
                             ha="right" if len(groups) > 4 else "center")
        axis.set_xlim(-.6, max(.6, len(groups) - .4))
        axis.grid(axis="y", alpha=.2, linewidth=.6)
        axis.text(-.13, 1.04, letter, transform=axis.transAxes, fontweight="bold", fontsize=10)
        if difference:
            axis.axhline(0, color="0.45", linewidth=.8)
        else:
            finite = [row[metric] for row in rows if row.get(metric) is not None]
            axis.set_ylim(0, max(finite) * 1.15 if finite and max(finite) > 0 else 1.0)
            if metric == "delta1":
                axis.set_ylim(0, 1.05)
    if series_field:
        axes.flat[0].legend(fontsize=7)
    support_labels = []
    for group in groups:
        members = [row for row in rows if row["group"] == group]
        counts = "/".join(str(row["scored_frames"]) for row in members)
        support_labels.append(f"{short_group(group)} n={counts}")
    support = ", ".join(support_labels)
    fig.suptitle(title, fontsize=10)
    support_definition = "Scored frames n(noK/knownK). " if series_field else "Scored target frames per group. "
    fig.supxlabel(support_definition + support, fontsize=6, wrap=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(path.with_suffix("." + extension), dpi=300)
    plt.close(fig)
    write_json(path.with_suffix(".json"), {"title": title, "source_table": source_table,
               "rows": [{"dataset": row["dataset"], "camera_mode": row["camera_mode"], "level": row["level"],
                         "group": row["group"], "frames": row["frames"], "scored_frames": row["scored_frames"]} for row in rows],
               "metrics": DISPLAY_METRICS, "units": LABELS, "point_estimate": POLICY["frame_weighting"],
               "natural_group_policy": POLICY["natural_group_macro"],
               "difference_sign": "knownK minus noK" if difference else None,
               "intervals": None, "seeds": None, "formats": ["png", "pdf", "svg"]})


def validate_group_structure(run):
    dataset, frames = run["dataset"], list(run["frames"].values())
    groups = {natural_group(dataset, row) for row in frames}
    if dataset == "UAVScenes":
        expected = {"AMtown", "AMvalley", "HKairport", "HKisland"}
    elif dataset == "UseGeo":
        expected = {"Dataset-1", "Dataset-2", "Dataset-3"}
    elif dataset == "MidAir":
        expected = {f"trajectory_{index:04d}" for index in range(8)}
        groups = {group.rsplit("/", 1)[-1] for group in groups}
    else:
        expected = {"AbandonedFactory", "Gascola", "ModernCityDowntown", "CastleFortress", "ModularNeighborhood"}
        for environment in groups:
            sequences = {row["sequence"] for row in frames if row["site"] == environment}
            if {short_group(sequence) for sequence in sequences} != {"P002", "P003", "P006"}:
                raise ValueError(f"TartanAir environment {environment} lacks its exact three fixed trajectories")
    if groups != expected:
        raise ValueError(f"Unexpected natural groups in {run['path']}: {sorted(groups)}")


def run(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    runs = {}
    for dataset in DATASETS:
        for mode in (["noK", "knownK"] if dataset in CONTROLS else ["noK"]):
            path = project / "results/UniDepthV2" / f"{dataset}-{mode}-5090-20261110"
            loaded = load_run(path, dataset, mode)
            validate_group_structure(loaded)
            runs[(dataset, mode)] = loaded
    # Verify every control before writing any aggregate tables or plots.
    audits, paired, differences = [], [], {}
    for dataset in CONTROLS:
        rows, delta, audit = paired_rows(runs[(dataset, "noK")], runs[(dataset, "knownK")])
        paired.extend(rows)
        differences[dataset] = delta
        audits.append(audit)
    configuration = {"policy": POLICY, "code_sha256": digest(__file__),
                     "matplotlib_version": matplotlib.__version__, "numpy_version": np.__version__,
                     "project": str(project), "runs": [{"dataset": dataset, "mode": mode,
                        "alias_path": str(value["path"]), "resolved_path": str(value["path"].resolve()),
                        "identity_sha256": value["metadata"]["identity_sha256"], "input_hashes": value["hashes"]}
                        for (dataset, mode), value in runs.items()]}
    for value in runs.values():
        source = value["path"].resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Summary outputs must occupy a separate directory outside every frozen inference run")
    output.mkdir(parents=True, exist_ok=True)
    prior = output / "configuration.json"
    if prior.is_file() and read_json(prior) != configuration:
        raise ValueError("Summary output already belongs to different source identities/configuration")
    write_json(prior, configuration)
    completion = output / "completion.json"
    completion.unlink(missing_ok=True)
    write_json(output / "E15_pairing_audit.json", audits)
    write_csv(output / "tables/E15_paired_per_frame.csv", paired)
    all_frame_rows, main_rows, group_rows, sequence_rows = [], [], [], []
    e15_rows, e15_groups, e15_sequences = [], [], []
    for dataset in DATASETS:
        base = runs[(dataset, "noK")]
        raw = list(base["frames"].values())
        all_frame_rows.extend(raw)
        summary, groups, sequences = aggregate(raw, dataset, "noK", base["path"].name)
        main_rows.extend(summary)
        group_rows.extend(groups)
        sequence_rows.extend(sequences)
        write_csv(output / f"tables/{EXPERIMENTS[dataset]}_{dataset}.csv", summary + groups + sequences)
        plot_metrics(output / f"figures/{EXPERIMENTS[dataset]}_{dataset}_groups", groups,
                     f"{dataset} · UniDepthV2 noK · natural groups", "tables/baseline_natural_groups.csv")
        display = [dict(row, group="Frame mean" if row["level"] == "dataset_frame_mean" else "Natural-group macro") for row in summary]
        plot_metrics(output / f"figures/{EXPERIMENTS[dataset]}_{dataset}_dataset", display,
                     f"{dataset} · UniDepthV2 noK · aggregation", "tables/baseline_dataset_summary.csv")
        if dataset in CONTROLS:
            known = runs[(dataset, "knownK")]
            control_summary, control_groups, control_sequences = aggregate(list(known["frames"].values()), dataset, "knownK", known["path"].name)
            delta_summary, delta_groups, delta_sequences = aggregate(differences[dataset], dataset, "knownK_minus_noK", "paired_control_difference")
            for row in summary + groups + sequences + control_summary + control_groups + control_sequences + delta_summary + delta_groups + delta_sequences:
                row = dict(row, experiment="E15")
                if row["level"].startswith("dataset"):
                    e15_rows.append(row)
                elif row["level"] == "natural_group_mean":
                    e15_groups.append(row)
                else:
                    e15_sequences.append(row)
            plot_metrics(output / f"figures/E15_{dataset}_groups", groups + control_groups,
                         f"{dataset} · matched noK and knownK targets", "tables/E15_natural_groups.csv", series_field="camera_mode")
            plot_metrics(output / f"figures/E15_{dataset}_difference", delta_groups,
                         f"{dataset} · paired given-intrinsics effect", "tables/E15_natural_groups.csv", difference=True)
    write_csv(output / "tables/baseline_per_frame.csv", all_frame_rows)
    write_csv(output / "tables/baseline_dataset_summary.csv", main_rows)
    write_csv(output / "tables/baseline_natural_groups.csv", group_rows)
    write_csv(output / "tables/baseline_sequences.csv", sequence_rows)
    write_csv(output / "tables/E15_dataset_summary.csv", e15_rows)
    write_csv(output / "tables/E15_natural_groups.csv", e15_groups)
    write_csv(output / "tables/E15_sequences.csv", e15_sequences)
    for value in runs.values():
        for name, expected in value["hashes"].items():
            if digest(value["path"] / name) != expected:
                raise RuntimeError(f"Frozen input changed while summarizing {value['path'] / name}")
    hashes = {path.relative_to(output).as_posix(): digest(path) for path in sorted(output.rglob("*"))
              if path.is_file() and path.name not in ["hashes.json", "completion.json"]}
    write_json(output / "hashes.json", hashes)
    write_json(completion, {"status": "complete", "runs": len(runs), "baseline_targets": len(all_frame_rows),
                           "paired_control_targets": len(paired), "baseline_dataset_rows": len(main_rows),
                           "configuration_sha256": digest(prior), "hashes_sha256": digest(output / "hashes.json")})
    print(json.dumps(read_json(completion)))


def self_test():
    def row(target_id, sequence, site, value, pixels=1):
        return {"target_id": target_id, "dataset": "UAVScenes", "sequence": sequence, "site": site,
                "valid_reference_count": pixels, "invalid_prediction_on_reference": 0,
                "fallback": False, "status": "ok", **{metric: value for metric in METRICS}}
    frames = [row("a", "a1", "A", 1, 100), row("b", "b1", "B", 3), row("c", "b1", "B", 3), row("d", "b1", "B", 3)]
    summary, *_ = aggregate(frames, "UAVScenes", "noK", "test")
    assert summary[0]["AbsRel"] == 2.5 and summary[1]["AbsRel"] == 2
    assert summary[0]["AbsRel_reference_pixel_support"] == 103
    missing = row("e", "b1", "B", None, 20)
    missing["status"] = "no_reference"
    missing["valid_reference_count"] = 0
    summary, *_ = aggregate(frames + [missing], "UAVScenes", "noK", "test")
    assert summary[0]["frames"] == 5 and summary[0]["AbsRel_frame_support"] == 4
    tartan = [row("a", "A/P002", "A", 1), row("b", "A/P003", "A", 3),
              row("c", "A/P003", "A", 3), row("d", "A/P003", "A", 3), row("e", "B/P002", "B", 5)]
    summary, groups, _ = aggregate(tartan, "TartanAir", "noK", "test")
    assert summary[1]["AbsRel"] == 3.5 and groups[0]["AbsRel"] == 2
    identity = {"camera_mode": "noK", "runner_sha256": "same", "source": {"commit": "fixed"}, "weights": {"config": "fixed"}}
    frame = row("id", "scene", "A", 1)
    frame.update(rgb_sha256="rgb", reference_sha256="ref", run_identity_sha256="noK", natural_group="A")
    target = {"K": [[1]], "T_wc": [[1]], "width": 1, "height": 1}
    no_k = {"mode": "noK", "dataset": "UAVScenes", "identity": identity,
            "metadata": {"identity_sha256": "noK"}, "frames": {"id": frame}, "targets": {"id": target}}
    known_k = copy.deepcopy(no_k)
    known_k.update(mode="knownK", identity=dict(identity, camera_mode="knownK"), metadata={"identity_sha256": "knownK"})
    known_k["frames"]["id"].update({metric: 2 for metric in METRICS})
    known_k["frames"]["id"]["run_identity_sha256"] = "knownK"
    paired, _, _ = paired_rows(no_k, known_k)
    assert paired[0]["knownK_minus_noK_AbsRel"] == 1
    bad = copy.deepcopy(known_k)
    bad["frames"]["extra"] = bad["frames"]["id"]
    try:
        verify_control(no_k, bad)
        raise AssertionError("Unmatched control accepted")
    except ValueError:
        pass
    bad = copy.deepcopy(known_k)
    bad["frames"]["id"]["reference_sha256"] = "changed"
    try:
        verify_control(no_k, bad)
        raise AssertionError("Changed reference accepted")
    except ValueError:
        pass
    old, new = copy.deepcopy(no_k), copy.deepcopy(known_k)
    old["identity"]["runner_sha256"] = RUNNER_TRANSITION["noK_runner_sha256"]
    new["identity"]["runner_sha256"] = RUNNER_TRANSITION["knownK_runner_sha256"]
    assert verify_control(old, new)["allowed_runner_transition"] == RUNNER_TRANSITION
    new["identity"]["source"]["commit"] = "changed"
    try:
        verify_control(old, new)
        raise AssertionError("Changed numerical source accepted")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as temporary:
        plot_metrics(Path(temporary) / "preview", groups, "Self-test categorical metric means", "self-test")
        assert all((Path(temporary) / f"preview.{suffix}").is_file() for suffix in ["png", "pdf", "svg", "json"])
    print(json.dumps({"self_test": "passed", "checks": ["frame_vs_site_macro", "pixel_and_frame_supports", "unscored_frame_support", "TartanAir_hierarchical_macro", "paired_difference", "unmatched_control_rejected", "changed_reference_rejected", "only_named_storage_runner_transition", "source_mismatch_rejected", "PNG_PDF_SVG_exports"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.project is None or args.output is None:
        parser.error("--project and --output are required unless --self-test is used")
    run(args.project, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
