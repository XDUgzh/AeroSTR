"""Unit and invariant tests for AeroSTR-V2 (Bit-Exact RQ Stage-I Parity, Canonical Scale Lock, Epipolar Volume)."""

import json
import math
import os
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

from aerostr_geo_epipolar_4090 import (
    EPIPOLAR_CHANNELS,
    compute_enhanced_geo_prior,
    compute_epipolar_features,
    compute_rq_compatible_prior,
    upgrade_bilateral_bundle,
)
from aerostr_v2_4090 import AeroSTRV2, GATE_FLOOR, GATE_INIT_VAL, VARIANTS_V2, v2_loss
from eval_anchor_aligned_baselines import anchor_scale_align
from run_rq_control import rq_function
from test_aerostr_graph_4090 import make_sample
from train_aerostr_v2_4090 import compute_auroc, reanchor_sample


def test_v2_zero_init_equals_geo_prior_and_fallback():
    sample = make_sample()
    geo_prior = np.full((16, 16), 9.9, np.float32)
    epi = np.random.default_rng(0).normal(size=(EPIPOLAR_CHANNELS, 4, 4)).astype(np.float32)
    sample_v2 = reanchor_sample(
        sample,
        geo_prior=geo_prior,
        rgb_full=np.zeros((3, 16, 16), np.float32),
        epipolar=epi,
    )
    model = AeroSTRV2("v2")

    out, state = model(sample_v2)
    np.testing.assert_allclose(out.detach().numpy(), geo_prior, atol=1e-6)
    assert abs(state["scale_delta"].item()) < 1e-7
    assert state["shape"].abs().max().item() < 1e-7

    fb_out, fb_state = model(dict(sample_v2, bundles=[]))
    np.testing.assert_array_equal(fb_out.detach().numpy(), geo_prior)
    assert not fb_state["groups"]


def test_v2_canonical_scale_lock_and_zero_mean_shape():
    sample = reanchor_sample(make_sample(), geo_prior=np.full((16, 16), 10.0, np.float32))
    model = AeroSTRV2("v2")
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(std=0.05)
        model.dec_full[-1].bias.copy_(torch.tensor([0.8, -0.7, 0.4]))
    out, state = model(sample)
    # Shape must be strictly zero-mean AND global log-scale must remain 100% locked to Stage-I geo_prior (scale_delta == 0)!
    assert state["scale_delta"].item() == 0.0
    assert abs(state["shape"].mean().item()) < 1e-6
    change = (out / torch.as_tensor(sample["geo_prior"])).log().mean()
    assert abs(change.item()) < 1e-6


def test_rq_compatible_prior_is_bit_exact_with_archived_s1_correct():
    s1_candidates = [
        Path(os.environ["AEROSTR_S1_CORRECT"]) if os.environ.get("AEROSTR_S1_CORRECT") else None,
        Path(r"E:\AeroSTR\AeroSTR\stage1_training_free\s1_correct.py"),
        Path("/data/TRANSFER_ALL/01_AeroSTR/stage1_training_free/s1_correct.py"),
    ]
    cfg_candidates = [
        Path(os.environ["AEROSTR_S1_CONFIG"]) if os.environ.get("AEROSTR_S1_CONFIG") else None,
        Path(r"E:\AeroSTR\results\AeroSTR_stage1_1113\final_config.json"),
        Path("/data/TRANSFER_ALL/01_AeroSTR/results/AeroSTR_stage1_1113/final_config.json"),
    ]
    s1_src = next((p for p in s1_candidates if p is not None and p.is_file()), None)
    s1_cfg_path = next((p for p in cfg_candidates if p is not None and p.is_file()), None)
    if s1_src is None or s1_cfg_path is None:
        pytest.skip("Archived s1_correct.py / final_config.json not present on this host")
    rq_official = rq_function(s1_src)
    best_cfg = json.loads(s1_cfg_path.read_text(encoding="utf-8"))["best_any_config"]

    rng = np.random.default_rng(123)
    H, W = 96, 128
    raw = rng.uniform(8.0, 25.0, size=(H, W)).astype(np.float32)
    rgb = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    n_anc = 40
    uv = np.column_stack((rng.uniform(4, W - 4, n_anc), rng.uniform(4, H - 4, n_anc)))
    psc = 1.42
    z = raw[np.floor(uv[:, 1]).astype(int), np.floor(uv[:, 0]).astype(int)] * psc * np.exp(rng.normal(0, 0.06, n_anc))
    z[0] *= 2.5  # inject outlier anchor to test MAD rejection parity
    inliers = np.ones((n_anc, 4), dtype=bool)
    reproj = rng.uniform(0.2, 1.2, size=(n_anc, 4))
    angles = rng.uniform(2.5, 12.0, size=(n_anc, 4))
    weights = rng.uniform(0.1, 0.9, size=n_anc)
    tracks = dict(
        uv_px=uv,
        z_m=z,
        weights=weights,
        track_inlier_mask=inliers,
        reprojection_error_px=reproj,
        ray_angle_deg=angles,
        psc_scale=psc,
    )
    target = dict(K=np.eye(3).tolist(), T_wc=np.eye(4).tolist(), work_pixel_center_offset=0.5)
    expected, _ = rq_official(dict(target=target, sources=["s1", "s2", "s3"]), dict(D=raw, A=tracks, Ds=[], rgb=rgb), best_cfg, {})
    actual, info = compute_rq_compatible_prior(raw, tracks, psc_scale=psc, has_sources=True, scale_mode="psc")
    assert info["mode"] == "full"
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_v2_unshackled_beyond_96px_and_isodepth_edge_stopping():
    H, W = 256, 256
    geo_prior = np.full((H, W), 12.0, dtype=np.float32)
    geo_prior[:, 128:] = 36.0
    rgb_full = np.zeros((3, H, W), dtype=np.float32)
    rgb_full[:, :, 128:] = 0.8

    base_sample = make_sample()
    bundle = dict(base_sample["bundles"][0])
    bundle["uv"] = np.array([[16.5, 16.5], [24.5, 20.5]], dtype=np.float32)
    bundle["anchor_z"] = np.array([13.2, 13.2], dtype=np.float32)
    upgraded = upgrade_bilateral_bundle(bundle, geo_prior, rgb_full, (32, 32))

    prior_grid = upgraded["prior"].reshape(32, 32, -1).sum(axis=-1)
    assert prior_grid[25, 10] > 0.05
    assert prior_grid[2, 17] < 1e-3

    s_large = dict(
        base=geo_prior,
        geo_prior=geo_prior,
        rgb_full=rgb_full,
        raw_valid=np.ones((H, W), dtype=bool),
        image=np.zeros((5, 32, 32), dtype=np.float32),
        grid=(32, 32),
        uv=bundle["uv"],
        bundles=[upgraded],
    )
    model = AeroSTRV2("v2")
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(std=0.08)
        model.dec_full[-1].bias.copy_(torch.tensor([0.0, 0.4, 1.0]))
    _, state = model(s_large)
    assert np.abs(state["shape"][220:, 220:].detach().numpy()).max() > 1e-3


def test_depthpro_anchor_irls_prior_recovers_15x_scale_collapse():
    rng = np.random.default_rng(42)
    H, W = 64, 64
    gt = np.linspace(30.0, 50.0, W, dtype=np.float32)[None, :].repeat(H, axis=0)
    gt[12:36, 12:36] = 15.0
    raw = gt / 15.0  # 15x Depth Pro scale collapse where PSC clamps at e^1 = 2.718
    ys = rng.integers(4, H - 4, size=30)
    xs = rng.integers(4, W - 4, size=30)
    uv = np.column_stack((xs + 0.5, ys + 0.5))
    z = gt[ys, xs].astype(np.float64)
    z[-5:] *= 3.0  # 16.7% gross triangulation outliers
    q = np.ones(30, dtype=np.float64) * 0.8

    pred, info = compute_enhanced_geo_prior(raw, psc_scale=math.e, anchor_uv=uv, anchor_z=z, anchor_quality=q)
    abs_rel = float(np.mean(np.abs(pred - gt) / gt))
    assert info["mode"] == "full"
    assert abs_rel < 0.015


def test_narrow_epipolar_cost_volume_recovers_depth_shift_under_exposure_change():
    H, W = 128, 128
    true_z = 10.6
    geo_prior = np.full((H, W), 10.0, dtype=np.float32)
    valid = np.ones((H, W), dtype=bool)

    K = [[160.0, 0.0, 64.0], [0.0, 160.0, 64.0], [0.0, 0.0, 1.0]]
    tgt_frame = dict(K=K, T_wc=np.eye(4).tolist(), width=W, height=H, work_pixel_center_offset=0.5)
    src_pose = np.eye(4)
    src_pose[0, 3] = -1.5
    src_frame = dict(K=K, T_wc=src_pose.tolist(), width=W, height=H, work_pixel_center_offset=0.5)

    yy, xx = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    tex = 0.35 + 0.12 * np.sin(xx * 0.18) + 0.10 * np.cos(yy * 0.15) + 0.08 * np.sin((xx + yy) * 0.09)
    tgt_rgb = np.stack([tex, tex * 0.95, tex * 1.05], axis=0).astype(np.float32)

    shift_px = 160.0 * 1.5 / true_z
    x_tgt = xx - shift_px
    tex_src = 0.35 + 0.12 * np.sin(x_tgt * 0.18) + 0.10 * np.cos(yy * 0.15) + 0.08 * np.sin((x_tgt + yy) * 0.09)
    src_rgb = (1.3 * np.stack([tex_src, tex_src * 0.95, tex_src * 1.05], axis=0) + 0.05).clip(0.0, 1.0).astype(
        np.float32
    )

    epi = compute_epipolar_features(
        tgt_frame,
        tgt_rgb,
        geo_prior,
        valid,
        [dict(frame=src_frame, rgb=src_rgb)],
        device="cpu",
    )
    assert epi.shape == (EPIPOLAR_CHANNELS, 32, 32)
    delta_map = epi[7, 8:24, 10:24]
    kappa_map = epi[8, 8:24, 10:24]
    assert 0.045 < float(delta_map.mean()) < 0.072
    assert float(kappa_map.mean()) > 0.25


def test_v2_5x5_cosurface_lidar_matching_and_gradient_flow():
    sample = reanchor_sample(make_sample(), geo_prior=np.full((16, 16), 10.0, np.float32))
    model = AeroSTRV2("v2")
    ramp = np.linspace(9.5, 11.5, 16, dtype=np.float32)[None, :]
    reference = np.broadcast_to(ramp, (16, 16)).copy()
    # Sparse scanlines that MISS exact anchor pixels (7,7) and (8,10), but hit 1-2 px nearby (y=6, y=9)!
    sparse_mask = np.zeros((16, 16), dtype=bool)
    sparse_mask[6, ::2] = True
    sparse_mask[9, 1::2] = True
    sparse_mask[13, ::3] = True
    assert not sparse_mask[7, 7] and not sparse_mask[8, 10]

    pred, state = model(sample)
    loss, terms = v2_loss(pred, state, sample, reference, sparse_mask, "v2")
    # 5x5 co-surface matching must STILL match both anchors and activate reliability BCE + ranking loss!
    assert terms["rel"] > 0 and terms["grad"] > 0 and terms["cross"] > 0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_v2_depthpro_scale_invariance():
    base_sample = make_sample()
    geo_prior = np.full((16, 16), 10.0, np.float32)
    s1 = reanchor_sample(base_sample, geo_prior=geo_prior)
    s2 = reanchor_sample(dict(base_sample, base=base_sample["base"] * 0.1), geo_prior=geo_prior)
    np.testing.assert_allclose(s1["bundles"][0]["track"][:, 0], s2["bundles"][0]["track"][:, 0], atol=1e-6)
    model = AeroSTRV2("v2")
    with torch.no_grad():
        model.dec_full[-1].weight.normal_(std=0.02)
        out1, _ = model(s1)
        out2, _ = model(s2)
    np.testing.assert_allclose(out1.numpy(), out2.numpy(), rtol=1e-6)


def test_all_v2_variants_train_step():
    epi = np.ones((EPIPOLAR_CHANNELS, 4, 4), dtype=np.float32) * 0.05
    sample = reanchor_sample(make_sample(), geo_prior=np.full((16, 16), 9.5, np.float32), epipolar=epi)
    reference = np.full((16, 16), 10.0, dtype=np.float32)
    mask = np.ones((16, 16), dtype=bool)
    for variant in VARIANTS_V2:
        model = AeroSTRV2(variant)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        pred, state = model(sample)
        loss, terms = v2_loss(pred, state, sample, reference, mask, variant)
        if variant == "v2-no-cross":
            assert terms["cross"].item() == 0
        if variant == "v2-no-rel-sup":
            assert terms["rel"].item() == 0
        loss.backward()
        opt.step()
        opt.zero_grad()


def test_v2_gate_floor_prevents_saddle_point_collapse_at_zero_init():
    epi = np.ones((EPIPOLAR_CHANNELS, 4, 4), dtype=np.float32) * 0.05
    geo_prior = np.full((16, 16), 9.5, dtype=np.float32)
    sample = reanchor_sample(make_sample(), geo_prior=geo_prior, epipolar=epi)
    ramp = np.linspace(9.0, 10.5, 16, dtype=np.float32)[None, :]
    reference = np.broadcast_to(ramp, (16, 16)).copy()
    mask = np.ones((16, 16), dtype=bool)

    model = AeroSTRV2("v2")
    pred, state = model(sample)
    np.testing.assert_allclose(pred.detach().numpy(), geo_prior, atol=1e-6)
    assert float(state["gate"].min().item()) >= GATE_FLOOR - 1e-6
    assert abs(float(state["gate"].mean().item()) - GATE_INIT_VAL) < 1e-5

    loss, terms = v2_loss(pred, state, sample, reference, mask, "v2")
    assert float(terms["gate"].item()) < 1e-7
    loss.backward()
    grad_bias = model.dec_full[-1].bias.grad
    grad_weight = model.dec_full[-1].weight.grad
    # Zero unilateral gate drift at t=0, while shape channel gradient remains strictly non-vanishing.
    assert abs(float(grad_bias[2].item())) < 1e-7
    assert float(grad_weight[1].abs().max().item()) > 1e-5

    # Even under forced -30 gate logit saturation, gate stays >= GATE_FLOOR and shape gradient never vanishes.
    model.zero_grad()
    with torch.no_grad():
        model.dec_full[-1].bias[2] = -30.0
    pred2, state2 = model(sample)
    assert float(state2["gate"].min().item()) >= GATE_FLOOR - 1e-6
    loss2, _ = v2_loss(pred2, state2, sample, reference, mask, "v2")
    loss2.backward()
    assert float(model.dec_full[-1].weight.grad[1].abs().max().item()) > 1e-5


def test_v2_recovers_rq_gaussian_halo_without_sky_scale_tilt():
    H, W = 32, 32
    valid = np.ones((H, W), dtype=bool)
    mask = np.zeros((H, W), dtype=bool)
    mask[10:, :] = True  # Top 10 rows = unmasked sky/horizon (no LiDAR supervision)

    z_true = np.full((H, W), 14.0, dtype=np.float32)
    z_true[:, 16:] = 18.0
    z_true[:10, :] = 32.0
    base = (z_true * 1.04).astype(np.float32)  # Crisp foundation edge with +4% scale bias
    # Simulate RQ's Gaussian smoothing across the building/street & horizon edge within SHAPE_LOG_LIMIT (0.24)
    geo_prior = np.exp(cv2.GaussianBlur(np.log(base), (9, 9), 2.5)).astype(np.float32)

    rgb_full = np.zeros((3, H, W), dtype=np.float32)
    rgb_full[:, 10:, :16] = 0.25
    rgb_full[:, 10:, 16:] = 0.75
    rgb_full[:, :10, :] = 0.90

    base_s = make_sample()
    bundle = dict(base_s["bundles"][0])
    bundle["uv"] = np.array([[8.5, 20.5], [24.5, 20.5]], dtype=np.float32)
    bundle["anchor_z"] = np.array([14.0 * 1.04, 18.0 * 1.04], dtype=np.float32)
    raw_sample = dict(
        base=base,
        raw_valid=valid,
        image=np.zeros((5, 4, 4), dtype=np.float32),
        grid=(4, 4),
        uv=bundle["uv"],
        bundles=[bundle],
    )
    sample = reanchor_sample(
        raw_sample,
        geo_prior=geo_prior,
        rgb_full=rgb_full,
        epipolar=np.zeros((EPIPOLAR_CHANNELS, 8, 8), dtype=np.float32),
    )

    def _metrics(pred_arr):
        p_m = pred_arr[mask]
        g_m = z_true[mask]
        diff = np.log(p_m) - np.log(g_m)
        shape_mae = float(np.mean(np.abs(diff - np.median(diff))))
        abs_rel = float(np.mean(np.abs(p_m - g_m) / g_m))
        return shape_mae, abs_rel

    prior_shape, prior_abs = _metrics(geo_prior)
    torch.manual_seed(0)
    model = AeroSTRV2("v2")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(25):
        opt.zero_grad()
        pred, state = model(sample)
        loss, _ = v2_loss(pred, state, sample, z_true, mask, "v2")
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred_after, state_after = model(sample)
    after_shape, after_abs = _metrics(pred_after.numpy())
    assert state_after["scale_delta"].item() == 0.0
    assert after_shape < 0.65 * prior_shape
    assert after_abs < prior_abs


def test_anchor_scale_align_baseline_and_auroc():
    raw = np.full((16, 16), 2.0, dtype=np.float32)
    anchors = dict(uv_px=np.array([[3.5, 3.5], [11.5, 11.5]]), z_m=np.array([10.0, 10.0]))
    aligned, scale, fallback = anchor_scale_align(raw, anchors, min_anchors=2)
    assert not fallback
    np.testing.assert_allclose(scale, 5.0, rtol=1e-6)
    np.testing.assert_allclose(aligned, 10.0, rtol=1e-5)

    auc = compute_auroc([0.9, 0.7, 0.2, 0.1], [1, 1, 0, 0])
    assert auc == 1.0
