# -*- coding: utf-8 -*-
"""测试集报告：消融行 + 同帧基线（SPR/HKSF/GPR 来自第一组逐帧表；DepthCov-Residual seed17、PTC-Depth 来自原逐帧 CSV）。
输出：AMtown 逐帧 CSV、汇总 CSV（帧均值 + 按序列宏平均 + 按地点宏平均）。"""
import os, sys, json, glob
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, pandas as pd
from s1_common import OUT, G1, PROJECT
tag = sys.argv[1]
rows = []
for l in open(OUT / "work" / f"{tag}.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") != "ok":
        continue
    for k, m in r["metrics"].items():
        dg = r.get("diag", {}).get(k, {})
        rows.append(dict(target_id=r["target_id"], sequence=r["sequence"], site=r["site"], method=k,
                         AbsRel=m["AbsRel"], RMSE_m=m["RMSE_m"], delta1=m["delta1"], fallback_px=m.get("fallback_px", 0),
                         mode=dg.get("mode", ""), n_anchor=dg.get("n_anchor"), n_good=dg.get("n_good")))
d = pd.DataFrame(rows)
ids = set(d.target_id)
g1 = pd.read_csv(G1 / "T2_内部对照_逐帧指标.csv")
g1 = g1[g1.target_id.isin(ids) & g1.method.isin(["SPR", "HKSF", "GPR", "PSC"])]
g1 = g1.assign(method=g1.method.map(lambda m: f"[第一组]{m}"))[["target_id", "sequence", "site", "method", "AbsRel", "RMSE_m", "delta1"]]
ext = []
for meth, pat in (("DepthCov-Residual_seed17", r"results\DepthCov-Residual\paper-main-AMtown-seed17-*-UAVScenes-main-*\metrics\per_frame.csv"),
                  ("PTC-Depth", r"results\PTC-Depth\*UAVScenes*\metrics\per_frame.csv")):
    fs = glob.glob(str(PROJECT / pat))
    if not fs:
        continue
    e = pd.concat([pd.read_csv(f) for f in fs])
    e = e[e.target_id.isin(ids)].drop_duplicates("target_id")
    ext.append(e.assign(method=meth)[["target_id", "sequence", "site", "method", "AbsRel", "RMSE_m", "delta1"]])
allm = pd.concat([d, g1, *ext], ignore_index=True)
allm.to_csv(OUT / f"{tag}_逐帧指标.csv", index=False, encoding="utf-8-sig")
M = ["AbsRel", "RMSE_m", "delta1"]
fm = allm.groupby("method")[M].mean().add_suffix("_frame_mean")
sq = allm.groupby(["method", "sequence"])[M].mean().groupby(level=0).mean().add_suffix("_seq_macro")
st = allm.groupby(["method", "site"])[M].mean().groupby(level=0).mean().add_suffix("_site_macro")
cnt = allm.groupby("method").AbsRel.count().rename("frames")
s = pd.concat([fm, sq, st, cnt], axis=1).sort_values("AbsRel_frame_mean")
psc = allm[allm.method == "PSC"].set_index("target_id").AbsRel
s["win_rate_vs_PSC"] = [float(np.mean(g.set_index("target_id").AbsRel.values < psc.reindex(g.target_id).values - 1e-12))
                        for _, g in allm.groupby("method")] if False else allm.groupby("method").apply(
    lambda g: float(np.mean(g.AbsRel.values < psc.reindex(g.target_id).values - 1e-12)), include_groups=False).reindex(s.index)
s.to_csv(OUT / f"{tag}_汇总.csv", encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(f"frames={len(ids)} seq={sorted(d.sequence.unique())}")
print(s[["AbsRel_frame_mean", "RMSE_m_frame_mean", "delta1_frame_mean", "AbsRel_seq_macro", "RMSE_m_seq_macro", "delta1_seq_macro", "frames", "win_rate_vs_PSC"]].to_string(float_format=lambda x: f"{x:.4f}"))
