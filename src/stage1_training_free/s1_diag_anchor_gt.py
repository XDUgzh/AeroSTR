# -*- coding: utf-8 -*-
"""验证集诊断（只读验证集，不参与测试）：锚点深度与参考深度在同像素处的偏差，用于判断锚点本身是否有偏。"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json
import numpy as np
from s1_common import *
from s1_correct import build_tasks

tasks = build_tasks("val", 3, int(sys.argv[1]) if len(sys.argv) > 1 else 60)
rows = []
for t in tasks:
    p = anchor_path(t["target"]["target_id"])
    if not p.exists():
        continue
    A = dict(np.load(p))
    if len(A["z_m"]) < 8:
        continue
    ref, valid = load_reference(t["target_eval"])
    D = np.load(t["base_paths"][t["target"]["target_id"]])
    uv = A["uv_px"]; x = np.floor(uv[:, 0]).astype(int); y = np.floor(uv[:, 1]).astype(int)
    H, W = ref.shape
    # 3x3 邻域内找参考点
    best = np.full(len(x), np.nan)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xx = np.clip(x + dx, 0, W - 1); yy = np.clip(y + dy, 0, H - 1)
            v = valid[yy, xx] & (ref[yy, xx] > 0)
            best = np.where(np.isnan(best) & v, ref[yy, xx], best)
    m = np.isfinite(best)
    la = np.log(A["z_m"][m]) - np.log(best[m])
    psc = float(A["psc_scale"])
    lp = np.log(psc * D[y[m], x[m]]) - np.log(best[m])
    sv = valid & (ref > 0)
    lpsc_all = np.median(np.log(psc * D[sv]) - np.log(ref[sv]))
    rows.append(dict(seq=t["target"]["sequence"], n=int(m.sum()), anchor_bias=float(np.median(la)) if m.any() else None,
                     anchor_mad=float(np.median(np.abs(la - np.median(la)))) if m.any() else None,
                     psc_bias_at_anchor=float(np.median(lp)) if m.any() else None, psc_bias_all=float(lpsc_all)))
    print(json.dumps(rows[-1]), flush=True)
import pandas as pd
d = pd.DataFrame(rows); print(d.groupby("seq").median(numeric_only=True)); print(d.median(numeric_only=True))
