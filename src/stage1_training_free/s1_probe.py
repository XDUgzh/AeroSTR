import time, sys
t=time.time()
from s1_common import *
print("imp", time.time()-t, flush=True)
import subprocess
t=time.time(); print(subprocess.check_output(['git','-C',str(PROJECT/'基础组件/LightGlue'),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL,stdin=subprocess.DEVNULL), time.time()-t, flush=True)
import anchors
for p in [MANI/'sources.jsonl', MANI/'frames.jsonl', MANI/'backbone_cache_noK_20261110.jsonl']:
    t=time.time(); anchors.sha256(p); print(p.name, time.time()-t, flush=True)
import torch; torch.set_num_threads(3)
from s1_anchors import CFG
t=time.time(); L=anchors.create_anchor_loader(PROJECT, CFG); print("loader", time.time()-t, flush=True)
tg = select_targets("val", int(sys.argv[2]), int(sys.argv[1]))[int(sys.argv[3]):]
fr = {r["target_id"]: r for r in iter_jsonl(MANI/"frames.jsonl", {r["target_id"] for r in tg})}
for r in tg:
    t=time.time(); a=L(fr[r["target_id"]]); print(r["target_id"], len(a["z_m"]), a["psc_scale"], a["metadata"]["timings"], time.time()-t, flush=True)
