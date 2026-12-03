# -*- coding: utf-8 -*-
"""阶段 B：AeroSTR 第一步免训练骨架（尺度—形状解耦 + 多视图 3D 锚点 + 跨视图结构传递 + 规则质量 +
RGB 引导对数域残差传播），一次读入、多配置并行打分。

防泄漏：校正只用 目标帧+正式历史源帧（sources.jsonl 前 3 个）的 RGB / K / T_wc / UniDepthV2 noK 基础深度，
以及阶段 A 由这些输入三角化的锚点。参考深度只在全部配置的预测生成之后才读取，只用于打分。
用法：python s1_correct.py --split val --every 3 --grid tune --workers 5 --tag val_tune
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, json, math, time, itertools
from multiprocessing import Pool
import numpy as np
import cv2
from s1_common import *

# ---------------- 默认配置（最终配置在验证集上选出后写入 FINAL） ----------------
DEF = dict(
    f=2,                 # 工作网格下采样倍数（最长边 1024 → 512）
    scale="psc",         # 尺度分支：psc | anchor | blend
    transfer=True,       # 跨视图结构传递
    tau_c=0.15,          # 多源一致性（对数域）高斯宽度
    occ=0.5,             # |传递-自身|>occ 视为遮挡/错配，丢弃
    src_min_anchor=8,    # 估计源帧尺度所需锚点数
    resid=True,          # 锚点残差传播
    quality=True,        # 规则质量加权/剔除
    min_angle=2.0, max_rms=1.5, mad_k=3.0, gamma=1.0,
    sigma_s=16.0,        # 归一化卷积空间尺度（工作网格像素）
    lam=0.0,             # 稀疏区收缩（相对密度）
    guide="none", sigma_r=0.1,  # 边缘感知引导：none | depth（融合对数深度）| gray（RGB 灰度）
    src_w=1.0,           # 源帧传递深度的融合权重倍数
    gf_r=0, gf_eps=1e-3, # 残差图上的 RGB 引导滤波（可选）
    min_anchor=8,
)
FINAL = None  # 由 s1_select.py 写出 final_config.json 后读取


def gf(I, p, r, eps):
    """He et al. 引导滤波（灰度引导）。"""
    k = (2 * r + 1, 2 * r + 1)
    mI = cv2.boxFilter(I, -1, k); mp = cv2.boxFilter(p, -1, k)
    cIp = cv2.boxFilter(I * p, -1, k) - mI * mp; vI = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cIp / (vI + eps); b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def cam(fr):
    from anchors import _camera
    return _camera(fr)


def read_rgb(fr):
    im = cv2.imread(str(map_root(fr["rgb_path"])), cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def lowres(K, f):
    return np.diag([1 / f, 1 / f, 1.]) @ K


def sample_nn(img, u, v, f):
    """u,v 为全分辨率半整数中心像素坐标 → 工作网格最近像素。"""
    h, w = img.shape
    x = np.clip(np.floor(u / f).astype(int), 0, w - 1); y = np.clip(np.floor(v / f).astype(int), 0, h - 1)
    return img[y, x]


def transfer_one(Ds_low, Ks_low, Kt_low, T_ts, h, w):
    """把源帧（已尺度校正）深度前向投影到目标工作网格，z-buffer 取最近。返回目标网格深度（0=空）。"""
    hs, ws = Ds_low.shape
    yy, xx = np.mgrid[0:hs, 0:ws]
    d = Ds_low.ravel(); ok = np.isfinite(d) & (d > 0)
    pix = np.stack([xx.ravel()[ok] + .5, yy.ravel()[ok] + .5, np.ones(ok.sum())])
    X = (np.linalg.inv(Ks_low) @ pix) * d[ok]
    Y = T_ts[:3, :3] @ X + T_ts[:3, 3:4]
    z = Y[2]; good = z > 0.1
    Y = Y[:, good]; z = z[good]
    u = Kt_low[0, 0] * Y[0] / z + Kt_low[0, 2]; v = Kt_low[1, 1] * Y[1] / z + Kt_low[1, 2]
    xi = np.floor(u).astype(np.int64); yi = np.floor(v).astype(np.int64)
    inb = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    zb = np.full(h * w, np.inf)
    np.minimum.at(zb, yi[inb] * w + xi[inb], z[inb])
    zb = zb.reshape(h, w)
    # 3x3 最小值闭运算补前向投影的针孔空洞（只补被有效像素包围的单像素空洞）
    zb2 = cv2.erode(np.where(np.isfinite(zb), zb, 1e9).astype(np.float32), np.ones((3, 3), np.uint8))
    hole = ~np.isfinite(zb) & (zb2 < 1e8)
    cnt = cv2.boxFilter(np.isfinite(zb).astype(np.float32), -1, (3, 3), normalize=False)
    zb[hole & (cnt >= 5)] = zb2[hole & (cnt >= 5)]
    zb[~np.isfinite(zb)] = 0
    return zb.astype(np.float32)


def anchor_quality(A, cfg):
    inl = A["track_inlier_mask"]; err = np.where(inl, A["reprojection_error_px"], np.nan)
    ang = np.where(inl, A["ray_angle_deg"], np.nan)
    with np.errstate(all="ignore"):
        rms = np.sqrt(np.nanmean(err ** 2, axis=1)); amax = np.nanmax(ang, axis=1)
    nv = inl.sum(1)
    return rms, amax, nv


def prepare(task):
    """读取输入（不含参考），返回帧级缓存。"""
    tgt, srcs = task["target"], task["sources"]
    D = np.load(task["base_paths"][tgt["target_id"]]).astype(np.float32)
    rgb = read_rgb(tgt)
    ap = anchor_path(tgt["target_id"])
    A = dict(np.load(ap)) if ap.exists() else None
    Ds = [np.load(task["base_paths"][s["target_id"]]).astype(np.float32) for s in srcs]
    return dict(D=D, rgb=rgb, A=A, Ds=Ds)


def predict(task, P, cfg, cache):
    """返回全分辨率预测与诊断。cache 跨配置复用（传递图等）。"""
    tgt, srcs = task["target"], task["sources"]
    D, A, Ds = P["D"], P["A"], P["Ds"]
    f = cfg["f"]; H, W = D.shape; h, w = H // f, W // f
    psc = float(A["psc_scale"]) if A is not None else float(task["psc_g1"])
    diag = dict(psc=psc, n_anchor=0 if A is None else int(len(A["z_m"])), n_src=len(srcs))
    okD = np.isfinite(D) & (D > 0)
    Dpos = np.where(okD, D, np.nan)
    if A is None or len(A["z_m"]) < cfg["min_anchor"] or not srcs:
        diag["mode"] = "psc_fallback"
        return D * np.float32(psc), diag
    Kt, Tt = cam(tgt); Kt_l = lowres(Kt, f)
    uv = A["uv_px"].astype(np.float64); za = A["z_m"].astype(np.float64)
    Dt_a = sample_nn(Dpos, uv[:, 0] - .5 + .5, uv[:, 1], 1)  # 全分辨率最近像素
    good = np.isfinite(Dt_a) & (Dt_a > 0) & (za > 0.1)
    rms, amax, nv = anchor_quality(A, cfg)
    qw = A["weights"].astype(np.float64)
    if cfg["quality"]:
        good &= (amax >= cfg["min_angle"]) & (rms <= cfg["max_rms"])
    ra = np.log(za) - np.log(np.where(good, Dt_a, 1))
    # ---- 尺度分支 ----
    if cfg["scale"] == "psc":
        ls = math.log(psc)
    else:
        gi = np.flatnonzero(good)
        if len(gi) >= cfg["min_anchor"]:
            la = float(np.median(ra[gi]))
            ls = la if cfg["scale"] == "anchor" else 0.5 * (la + math.log(psc))
        else:
            ls = math.log(psc)
    if cfg["quality"]:
        r0 = ra - ls; gi = np.flatnonzero(good)
        if len(gi) >= cfg["min_anchor"]:
            med = np.median(r0[gi]); mad = 1.4826 * np.median(np.abs(r0[gi] - med)) + 1e-3
            good &= np.abs(r0 - med) <= cfg["mad_k"] * mad
    gi = np.flatnonzero(good)
    diag.update(log_scale=ls, n_good=int(len(gi)))
    if len(gi) < cfg["min_anchor"]:
        diag["mode"] = "scale_only"
        return D * np.float32(math.exp(ls)), diag
    L0 = np.log(cv2.resize(np.where(okD, D, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)) + ls
    okL = cv2.resize(okD.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > .99
    xa = np.clip(np.floor(uv[gi, 0] / f).astype(int), 0, w - 1); ya = np.clip(np.floor(uv[gi, 1] / f).astype(int), 0, h - 1)
    lza = np.log(za[gi])
    F = L0.copy()
    if cfg["transfer"]:
        key = ("T", f, cfg["src_min_anchor"])
        if key not in cache:
            maps = []
            for j, (s, Dj) in enumerate(zip(srcs, Ds), 1):
                Ks, Ts = cam(s)
                inj = A["track_inlier_mask"][:, j] & np.isfinite(A["track_observation_uv"][:, j, 0])
                # 源帧尺度：锚点转到源相机后与源基础深度比较（只用 RGB 三角化锚点，无 GT）
                ls_j = None
                if inj.sum() >= cfg["src_min_anchor"]:
                    T_st = np.linalg.solve(Ts, Tt)
                    Xs = (T_st[:3, :3] @ A["xyz_target"][inj].T + T_st[:3, 3:4])
                    ouv = A["track_observation_uv"][inj, j]
                    dj = sample_nn(np.where(Dj > 0, Dj, np.nan), ouv[:, 0], ouv[:, 1], 1)
                    lr = np.log(Xs[2]) - np.log(dj)
                    lr = lr[np.isfinite(lr)]
                    if len(lr) >= cfg["src_min_anchor"]:
                        ls_j = float(np.median(lr))
                maps.append((ls_j, Ks, Ts, Dj))
            cache[key] = maps
        maps = cache[key]
        num = np.zeros((h, w)); den = np.zeros((h, w)); lays = []
        for (ls_j, Ks, Ts, Dj) in maps:
            lsj = ls_j if ls_j is not None else ls
            ck = ("Tmap", f, j_id := id(Dj), round(lsj, 9))
            if ck not in cache:
                hs, ws = Dj.shape[0] // f, Dj.shape[1] // f
                Dl = cv2.resize(np.where(Dj > 0, Dj, 0).astype(np.float32), (ws, hs), interpolation=cv2.INTER_NEAREST)
                cache[ck] = transfer_one(Dl * np.float32(math.exp(lsj)), lowres(Ks, f), Kt_l,
                                         np.linalg.solve(Tt, Ts), h, w)
            Tj = cache[ck]
            m = Tj > 0
            lt = np.where(m, np.log(np.where(m, Tj, 1)), np.nan)
            m &= np.abs(lt - L0) <= cfg["occ"]
            lt = np.where(m, lt, np.nan)
            # 源可靠度：在锚点处与锚点深度的偏差
            ea = lt[ya, xa] - lza; ea = ea[np.isfinite(ea)]
            sig = float(np.median(np.abs(ea))) if len(ea) >= cfg["min_anchor"] else np.nan
            lays.append((lt, sig))
        e0 = np.abs(L0[ya, xa] - lza); sig0 = float(np.median(e0))
        stack = [L0] + [l for l, s in lays if np.isfinite(s)]
        sigs = [sig0] + [s for l, s in lays if np.isfinite(s)]
        if len(stack) > 1:
            S = np.stack(stack); med = np.nanmedian(S, axis=0)
            for x, sg in zip(stack, sigs):
                wv = (1.0 if x is L0 else cfg["src_w"]) * (1.0 / (sg ** 2 + 1e-4)) * np.exp(-0.5 * ((x - med) / cfg["tau_c"]) ** 2)
                wv = np.where(np.isfinite(x), wv, 0)
                num += wv * np.nan_to_num(x); den += wv
            F = np.where(den > 0, num / np.maximum(den, 1e-12), L0)
        diag.update(sig0=sig0, sig_src=[s for _, s in lays], n_transfer=len(stack) - 1,
                    transfer_cov=float(np.mean(den > 0)) if len(stack) > 1 else 0.0)
    R = np.zeros((h, w))
    if cfg["resid"]:
        r = lza - F[ya, xa]
        q = qw[gi] ** cfg["gamma"] if cfg["quality"] else np.ones(len(gi))
        ks = int(6 * cfg["sigma_s"]) | 1
        dens_ref = float(q.sum()) / (2 * math.pi * cfg["sigma_s"] ** 2)
        blur = lambda X: cv2.GaussianBlur(X, (ks, ks), cfg["sigma_s"])
        if cfg["guide"] == "none":
            Sr = np.zeros((h, w)); Sq = np.zeros((h, w))
            np.add.at(Sr, (ya, xa), r * q); np.add.at(Sq, (ya, xa), q)
            Rg = blur(Sr) / (blur(Sq) + cfg["lam"] * dens_ref + 1e-12)
        else:
            # 边缘感知（引导量分层的双边网格式归一化卷积）：引导量 = 融合对数深度 F 或 RGB 灰度
            if cfg["guide"] == "depth":
                G = F.astype(np.float64)
            else:
                G = cv2.resize(cv2.cvtColor(P["rgb"], cv2.COLOR_RGB2GRAY), (w, h), interpolation=cv2.INTER_AREA).astype(np.float64) / 255
            sr = cfg["sigma_r"]
            lo, hi = np.percentile(G[np.isfinite(G)], [0.5, 99.5]); nb = int(min(24, max(2, math.ceil((hi - lo) / sr) + 1)))
            cs = np.linspace(lo, hi, nb)
            Ga = G[ya, xa]
            num = np.zeros((h, w)); den = np.zeros((h, w))
            for c in cs:
                wa = q * np.exp(-0.5 * ((Ga - c) / sr) ** 2)
                Sr = np.zeros((h, w)); Sq = np.zeros((h, w))
                np.add.at(Sr, (ya, xa), r * wa); np.add.at(Sq, (ya, xa), wa)
                bp = np.exp(-0.5 * ((G - c) / sr) ** 2)
                num += bp * blur(Sr); den += bp * blur(Sq)
            Rg = num / (den + cfg["lam"] * dens_ref + 1e-12)
            # 远离所有锚点（同层）时退回各向同性插值，避免除零/空洞
            Sr = np.zeros((h, w)); Sq = np.zeros((h, w))
            np.add.at(Sr, (ya, xa), r * q); np.add.at(Sq, (ya, xa), q)
            iso = blur(Sr) / (blur(Sq) + 1e-12)
            wgt = den / (den + 0.05 * dens_ref + 1e-12)
            Rg = wgt * Rg + (1 - wgt) * iso
        if cfg["gf_r"] > 0:
            g = cv2.resize(cv2.cvtColor(P["rgb"], cv2.COLOR_RGB2GRAY), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            Rg = gf(g, Rg.astype(np.float32), cfg["gf_r"], cfg["gf_eps"])
        R = Rg
        diag["resid_med_abs"] = float(np.median(np.abs(r)))
    delta = (F + R - L0).astype(np.float32)
    delta[~okL] = 0
    dfull = cv2.resize(delta, (W, H), interpolation=cv2.INTER_LINEAR)
    pred = D * np.exp(np.float32(ls) + dfull)
    pred = np.where(okD & np.isfinite(pred) & (pred > 0), pred, D * np.float32(math.exp(ls)))
    diag["mode"] = "full"
    return pred.astype(np.float32), diag


def work(args):
    task, cfgs = args
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    tgt = task["target"]
    out = dict(target_id=tgt["target_id"], sequence=tgt["sequence"], site=tgt["site"])
    try:
        P = prepare(task); cache = {}
        preds = {"UniDepthV2_base": (P["D"], {})}
        for name, cfg in cfgs.items():
            preds[name] = predict(task, P, {**DEF, **cfg}, cache)
        # 参考深度只在所有预测确定后读取，仅用于评分
        ref, valid = load_reference(task["target_eval"])
        out["metrics"] = {}; out["diag"] = {}
        D = P["D"]
        for name, (pr, dg) in preds.items():
            fb = ~(np.isfinite(pr) & (pr > 0))
            pr = np.where(fb, D, pr)   # 逐像素回退到基础深度并标记
            m = score_depth(pr, ref, valid); m["fallback_px"] = int(fb.sum())
            out["metrics"][name] = m
            if dg:
                out["diag"][name] = dg
        out["status"] = "ok"
    except Exception as e:
        import traceback
        out.update(status="error", error=repr(e), trace=traceback.format_exc()[-2000:])
    out["elapsed_s"] = time.perf_counter() - t0
    return out


def build_tasks(split, every=1, limit=None, need_anchor=True):
    tg = select_targets(split, limit, every)
    tids = {r["target_id"] for r in tg}
    srcmap = {r["target_id"]: r["source_ids"][:3] for r in iter_jsonl(MANI / "sources.jsonl", tids)}
    need = tids | {s for v in srcmap.values() for s in v}
    frames = {r["target_id"]: r for r in iter_jsonl(MANI / "frames.jsonl", need)}
    base = {r["target_id"]: str(map_root(r["depth_path"])) for r in iter_jsonl(MANI / "backbone_cache_noK_20261110.jsonl", need)}
    g1 = {}
    for r in iter_jsonl(G1 / "work" / "internal_UAVScenes.jsonl", tids):
        g1[r["target_id"]] = r.get("psc_scale", 1.0)
    tasks = []
    for r in tg:
        ids = srcmap[r["target_id"]]
        if need_anchor and ids and not anchor_path(r["target_id"]).exists():
            continue
        tasks.append(dict(target=frames[r["target_id"]], sources=[frames[i] for i in ids], target_eval=r,
                          base_paths={i: base[i] for i in [r["target_id"], *ids]}, psc_g1=g1.get(r["target_id"], 1.0)))
    return tasks


def grid(name):
    if name == "ablation":
        fc = json.load(open(OUT / "final_config.json", encoding="utf-8"))
        full = fc["config"]
        g = {
            "PSC": dict(transfer=False, resid=False, quality=False, scale="psc"),
            "+传递": {**full, "resid": False, "quality": False},
            "+传递+残差": {**full, "quality": False},
            "AeroSTR-S1(+传递+残差+质量)": {**full},
            "残差+质量(无传递)": {**full, "transfer": False},
            "传递+质量(无残差)": {**full, "resid": False},
        }
        if fc.get("best_any_config") and fc["best_any_name"] != fc["name"] and fc["best_any_name"] != "PSC":
            g["验证集最优变体:" + fc["best_any_name"]] = fc["best_any_config"]
        return g
    if name == "smoke":
        return {"PSC": dict(transfer=False, resid=False, quality=False), "full": {}}
    if name == "tune1":   # 第一轮：结构开关 + 尺度分支
        g = {"PSC": dict(transfer=False, resid=False, quality=False)}
        for sc in ("psc", "anchor", "blend"):
            g[f"S_{sc}"] = dict(scale=sc, transfer=False, resid=False, quality=True)
            g[f"T_{sc}"] = dict(scale=sc, resid=False, quality=True)
            for ss in (12, 24, 48):
                for lam in (0.1, 0.3, 1.0):
                    g[f"TRQ_{sc}_s{ss}_l{lam}"] = dict(scale=sc, sigma_s=ss, lam=lam)
            g[f"RQ_{sc}"] = dict(scale=sc, transfer=False)
        return g
    if name.startswith("tune2:"):  # 第二轮：在第一轮最优附近调细节
        base_cfg = json.loads(name[6:])
        g = {"best1": dict(base_cfg)}
        for tc in (0.08, 0.15, 0.3):
            for oc in (0.3, 0.5):
                g[f"tc{tc}_oc{oc}"] = {**base_cfg, "tau_c": tc, "occ": oc}
        for ma in (1.0, 2.0, 4.0):
            for mr in (1.0, 1.5, 2.0):
                g[f"ang{ma}_rms{mr}"] = {**base_cfg, "min_angle": ma, "max_rms": mr}
        for mk in (2.0, 3.0, 5.0):
            g[f"mad{mk}"] = {**base_cfg, "mad_k": mk}
        for gr, ge in ((0, 1e-3), (4, 1e-3), (8, 1e-2), (16, 1e-3)):
            g[f"gf{gr}_{ge}"] = {**base_cfg, "gf_r": gr, "gf_eps": ge}
        for ga in (0.0, 0.5):
            g[f"gamma{ga}"] = {**base_cfg, "gamma": ga}
        return g
    if name.startswith("file:"):  # 从 JSON 文件读取配置网格
        g = json.load(open(name[5:], encoding="utf-8"))
        return {k: v for k, v in g.items()}
    if name == "final":
        full = json.load(open(OUT / "final_config.json", encoding="utf-8"))["config"]
        return {"AeroSTR-S1": full}
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val"); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--grid", default="smoke"); ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    cfgs = grid(a.grid)
    path = OUT / "work" / f"{a.tag}.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {r["target_id"] for r in iter_jsonl(path) if r.get("status") == "ok"}
    tasks = [t for t in build_tasks(a.split, a.every, a.limit) if t["target"]["target_id"] not in done]
    json.dump(dict(split=a.split, every=a.every, grid=a.grid, configs={k: {**DEF, **v} for k, v in cfgs.items()}),
              open(OUT / "work" / f"{a.tag}.configs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[{time.strftime('%H:%M:%S')}] {a.tag}: todo {len(tasks)} cfgs {len(cfgs)}", flush=True)
    t0 = time.time(); n = 0
    with Pool(a.workers) as pool, open(path, "a", encoding="utf-8") as f:
        for res in pool.imap_unordered(work, [(t, cfgs) for t in tasks], chunksize=2):
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush(); n += 1
            if res["status"] != "ok":
                print("ERROR", res["target_id"], res.get("error"), res.get("trace", "")[-600:], flush=True)
            if n % 25 == 0 or n == len(tasks):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(tasks)} {el:.0f}s eta {el / n * (len(tasks) - n):.0f}s", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
