import numpy as np
import torch

from aerostr_graph_4090 import AeroSTRGraph, graph_loss
from aerostr_graph_geometry_4090 import source_geometry


def make_sample():
    camera = dict(K=[[10, 0, 8], [0, 10, 8], [0, 0, 1]],
                  T_wc=np.eye(4).tolist(), sequence="flight", dataset="UAVScenes", order=1)
    pose = np.eye(4)
    pose[0, 3] = 1
    history = [dict(camera, T_wc=pose.tolist(), order=0)]
    uv = np.array([[7.5, 7.5], [10.5, 8.5]], dtype=np.float32)
    z = np.array([10.0, 11.0], dtype=np.float32)
    ray = np.linalg.solve(np.asarray(camera["K"]), np.column_stack((uv, np.ones(len(uv)))).T).T
    xyz = ray * z[:, None]
    observed = np.stack((uv, uv - np.column_stack((10 / z, np.zeros(2)))), axis=1)
    geometry = source_geometry(camera, history, xyz, observed, np.ones((2, 2), dtype=bool))
    graph = dict(
        track=np.zeros((2, 9), np.float32), xyz=xyz.astype(np.float32), anchor_z=z,
        quality=np.ones(2, np.float32) * 0.5, adjacency=np.array([[1], [0]]), uv=uv,
        index=np.tile([0, 1], (4, 1)), prior=np.tile([0.7, 0.3], (4, 1)).astype(np.float32),
        geometry=np.zeros((4, 2, 2), np.float32), source_geometry=geometry,
    )
    image = np.zeros((5, 2, 2), dtype=np.float32)
    image[4] = 1
    return dict(base=np.full((16, 16), 9.0, np.float32), psc_scale=1.1, raw_valid=np.ones((16, 16), bool),
                image=image, grid=(2, 2), uv=uv, bundles=[graph])


def test_zero_initialization_and_no_source_fallback():
    sample = make_sample()
    model = AeroSTRGraph("graph")
    output, parts = model(sample)
    np.testing.assert_array_equal(output.detach().numpy(), sample["base"])
    assert parts["scale_delta"].item() == 0
    assert parts["shape"].abs().max().item() == 0
    output, parts = model(dict(sample, bundles=[]))
    np.testing.assert_array_equal(output.numpy(), sample["base"])
    assert not parts["groups"]


def test_shape_is_zero_mean_and_direct_control_has_equal_capacity():
    sample = make_sample()
    full, direct = AeroSTRGraph("graph"), AeroSTRGraph("graph-direct")
    assert sum(p.numel() for p in full.parameters()) == sum(p.numel() for p in direct.parameters())
    with torch.no_grad():
        full.decode[-1].bias[:] = torch.tensor([0.5, 0.8])
        direct.load_state_dict(full.state_dict())
    output, parts = full(sample)
    assert abs(parts["shape"].mean().item()) < 1e-6
    change = (output / torch.as_tensor(sample["base"])).log().mean()
    assert torch.allclose(change, parts["scale_delta"], atol=1e-6)
    assert direct(sample)[1]["scale_delta"] is None


def test_cross_removal_keeps_every_other_loss_and_fixed_reference():
    sample = make_sample()
    reference = np.full((16, 16), 10.0, dtype=np.float32)
    mask = np.ones((16, 16), dtype=bool)
    model = AeroSTRGraph("graph")
    prediction, state = model(sample)
    full, terms = graph_loss(prediction, state, sample, reference, mask, "graph")
    reduced, ablation = graph_loss(prediction, state, sample, reference, mask, "graph-no-cross")
    assert terms["cross"] > 0 and ablation["cross"] == 0
    assert all(torch.equal(terms[k], value) for k, value in ablation.items() if k != "cross")
    assert torch.allclose(full - reduced, 0.2 * terms["cross"])
    full.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_graph_profiling_stages_preserve_the_normal_prediction(monkeypatch):
    from profile_aerostr_4090 import graph_output

    sample = make_sample()
    model = AeroSTRGraph("graph")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)

    with torch.no_grad():
        model.decode[-1].weight.normal_(std=0.01)
        normal, _ = model(sample)
        measured, shift, stages = graph_output(model, sample, None, "cpu")
        prior = np.full(sample["base"].shape, 8.0, np.float32)
        rq, rq_shift, _ = graph_output(model, sample, prior, "cpu")
        fallback, _, fallback_stages = graph_output(model, dict(sample, bundles=[]), None, "cpu")
    np.testing.assert_array_equal(normal.numpy(), measured)
    assert shift is None and all(value > 0 for value in stages.values())
    np.testing.assert_allclose(np.log(rq).mean(), np.log(prior).mean(), atol=1e-6)
    np.testing.assert_allclose(rq, measured * np.exp(rq_shift), rtol=1e-6)
    assert not any(fallback_stages.values())
    np.testing.assert_array_equal(fallback, sample["base"])
