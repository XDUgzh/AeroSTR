# -*- coding: utf-8 -*-
"""只在验证集结果上选最终配置：完整模型（传递+残差传播+质量）族里按地点宏平均 AbsRel 最小者。"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import pandas as pd
from s1_common import OUT
from s1_correct import DEF
tag = sys.argv[1]
cfgs = json.load(open(OUT / "work" / f"{tag}.configs.json", encoding="utf-8"))["configs"]
rows = []
for l in open(OUT / "work" / f"{tag}.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") == "ok":
        for k, m in r["metrics"].items():
            rows.append(dict(t=r["target_id"], site=r["site"], cfg=k, AbsRel=m["AbsRel"]))
d = pd.DataFrame(rows)
macro = d.groupby(["cfg", "site"]).AbsRel.mean().groupby(level=0).mean()
full = [k for k, c in cfgs.items() if c["transfer"] and c["resid"] and c["quality"]]
best_full = macro[full].idxmin()
best_any = macro.drop(["UniDepthV2_base"], errors="ignore").idxmin()
out = dict(selected_on=f"val ({tag}), {d.t.nunique()} frames, site-macro AbsRel",
           config=cfgs[best_full], name=best_full, val_site_macro_AbsRel=float(macro[best_full]),
           best_any_name=best_any, best_any_config=cfgs.get(best_any), best_any_val=float(macro[best_any]),
           val_ranking={k: float(v) for k, v in macro.sort_values().items()})
json.dump(out, open(OUT / "final_config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("name", "val_site_macro_AbsRel", "best_any_name", "best_any_val")}, ensure_ascii=False))
print(macro.sort_values().to_string())
