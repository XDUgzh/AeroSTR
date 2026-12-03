# -*- coding: utf-8 -*-
"""阶段 A：在台式机 CPU 上用冻结 SuperPoint+LightGlue（官方提交 5a650c4，与 DepthCov-Residual 相同的
anchors.SharedAnchorLoader）为目标帧计算多视图三角化锚点。只用目标帧及其正式历史源帧（sources.jsonl 前 3 个）
的 RGB、K、T_wc；不读取任何参考深度。结果写入 results/AeroSTR_stage1_1113/anchors/（紧凑 npz）。
用法：python s1_anchors.py --split val --every 3 --workers 5 --threads 2
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse, json, time
from multiprocessing import Pool
import numpy as np
from s1_common import *

CFG = {
    "base_manifest": "experiments/manifests/backbone_cache_noK_20261110.jsonl",
    "sources_manifest": "experiments/manifests/sources.jsonl",
    "frames_manifest": "experiments/manifests/frames.jsonl",
    "matcher_repo": "基础组件/LightGlue",
    "matcher_weights_root": "checkpoints/shared_matcher/torch/hub/checkpoints",
    "matcher_device": "cpu",
    "anchors_cache_root": "results/AeroSTR_stage1_1113/sp_lightglue_cache",
    "feature_cache_dtype": "float32",
    "max_feature_cache_gib": 3,
    "max_cached_feature_frames": 1200,
    "source_count": 3,
}
KEEP = ["uv_px", "z_m", "weights", "track_observation_uv", "track_inlier_mask", "reprojection_error_px",
        "ray_angle_deg", "xyz_target"]
_L = None
_FR = None


def init(threads):
    global _L
    import torch
    torch.set_num_threads(threads)
    from anchors import create_anchor_loader
    _L = create_anchor_loader(PROJECT, CFG)


def work(rec):
    t0 = time.perf_counter()
    out = dict(target_id=rec["target_id"])
    try:
        p = anchor_path(rec["target_id"])
        if p.exists():
            out["status"] = "exists"; return out
        a = _L(rec)
        md = a["metadata"]
        arr = {k: np.asarray(a[k]) for k in KEEP}
        arr["psc_scale"] = np.float64(a["psc_scale"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, view_ids=np.asarray(md["geometry"]["view_ids"]), **arr)
        os.replace(tmp, p)
        out.update(status="ok", n=int(len(arr["z_m"])), psc=float(a["psc_scale"]), cache_hit=md.get("cache_hit"),
                   timings=md.get("timings"), sources=md.get("source_count"))
    except Exception as e:
        import traceback
        out.update(status="error", error=repr(e), trace=traceback.format_exc()[-1500:])
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val"); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    tg = select_targets(a.split, a.limit, a.every)
    tids = {r["target_id"] for r in tg if not anchor_path(r["target_id"]).exists()}
    frames = {r["target_id"]: r for r in iter_jsonl(MANI / "frames.jsonl", tids)}
    recs = [frames[r["target_id"]] for r in tg if r["target_id"] in tids]
    # 连续块分配给各进程以复用源帧特征
    n = len(recs); k = max(1, a.workers)
    log = OUT / "logs" / f"anchors_{a.split}_e{a.every}.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] {a.split}: todo {n}", flush=True)
    t0 = time.time(); done = 0
    with Pool(k, initializer=init, initargs=(a.threads,)) as pool, open(log, "a", encoding="utf-8") as f:
        for res in pool.imap(work, recs, chunksize=4):
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush(); done += 1
            if res["status"] == "error":
                print("ERROR", res["target_id"], res["error"], flush=True)
            if done % 20 == 0 or done == n:
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {done}/{n} {el:.0f}s eta {el/done*(n-done):.0f}s", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
