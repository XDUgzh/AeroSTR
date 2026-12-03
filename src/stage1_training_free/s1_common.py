# -*- coding: utf-8 -*-
"""AeroSTR 第一步（免训练骨架）公共函数。只读 E:\\AeroSTR 原有数据与结果。"""
import json, sys, hashlib, os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np

PROJECT = Path(r"E:\AeroSTR")
TOOLS = PROJECT / r"results\服务器归档_20261111\tools"
MANI = PROJECT / r"experiments\manifests"
G1 = PROJECT / r"results\第一组补充_1112"
OUT = PROJECT / r"results\AeroSTR_stage1_1113"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "external_models"))
sys.path.insert(0, str(G1 / "scripts"))
from g1_common import iter_jsonl, map_root, score_depth, load_reference  # noqa: E402

VAL_SEQ = {"AMvalley03", "HKairport02", "HKisland03"}
TEST_SEQ = {"AMtown01", "AMtown02", "AMtown03"}


def tid_hash(tid):
    return hashlib.sha256(tid.encode()).hexdigest()[:24]


def anchor_path(tid):
    h = tid_hash(tid)
    return OUT / "anchors" / h[:2] / f"{h}.npz"


def select_targets(split, limit=None, every=1, dataset="UAVScenes", block=12):
    """split: val | test | site:<SITE> | dataset"""
    rows = []
    for r in iter_jsonl(MANI / "targets.jsonl"):
        if r["dataset"] != dataset:
            continue
        if split == "val" and r["sequence"] not in VAL_SEQ:
            continue
        if split == "test" and r["sequence"] not in TEST_SEQ:
            continue
        if split.startswith("site:") and r["site"] != split[5:]:
            continue
        rows.append(r)
    rows.sort(key=lambda r: (r["sequence"], float(r.get("timestamp_s") or r.get("order") or 0)))
    if every > 1:  # 按连续块抽样（每 every 个块取 1 块），保持源帧特征复用
        rows = [r for i, r in enumerate(rows) if (i // block) % every == 0]
    if limit:
        rows = rows[:limit]
    return rows
