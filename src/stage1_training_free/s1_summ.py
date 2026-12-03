# -*- coding: utf-8 -*-
"""汇总某个 work/<tag>.jsonl：各配置的逐帧均值与按地点宏平均。"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, pandas as pd
from s1_common import OUT
tag = sys.argv[1]
rows = []
for l in open(OUT / "work" / f"{tag}.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") != "ok":
        continue
    for k, m in r["metrics"].items():
        rows.append(dict(target_id=r["target_id"], site=r["site"], sequence=r["sequence"], cfg=k,
                         AbsRel=m["AbsRel"], RMSE_m=m["RMSE_m"], delta1=m["delta1"], fb=m.get("fallback_px", 0)))
d = pd.DataFrame(rows)
n = d.target_id.nunique()
fm = d.groupby("cfg")[["AbsRel", "RMSE_m", "delta1"]].mean()
sm = d.groupby(["cfg", "site"])[["AbsRel"]].mean().unstack()
fm["site_macro_AbsRel"] = d.groupby(["cfg", "site"]).AbsRel.mean().groupby(level=0).mean()
fm["frames"] = d.groupby("cfg").AbsRel.count()
base = d[d.cfg == "PSC"].set_index("target_id").AbsRel if "PSC" in set(d.cfg) else None
if base is not None:
    fm["win_vs_PSC"] = d.groupby("cfg").apply(lambda g: float(np.mean(g.set_index("target_id").AbsRel < base.reindex(g.target_id).values - 1e-12)))
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(f"frames={n}")
print(fm.sort_values("AbsRel").to_string(float_format=lambda x: f"{x:.5f}"))
if len(sys.argv) > 2:
    fm.sort_values("AbsRel").to_csv(sys.argv[2], encoding="utf-8-sig")
