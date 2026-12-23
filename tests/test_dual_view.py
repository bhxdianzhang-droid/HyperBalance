import torch
from hyperbalance.methods.hyperbalance import HyperBalanceDualViewNet


def test_dual_view_gating_and_all_ablations():
    torch.manual_seed(42)
    X = torch.randn(5, 32)
    x_task = torch.randn(32)
    for abl in [None, "wo_dense_view", "wo_sparse_view", "wo_gating", "wo_vae", "wo_nuclear"]:
        net = HyperBalanceDualViewNet(in_dim=32, hidden_dim=16, gate_hidden=32, ablation=abl)
        topo, lp, aux, alpha = net(X, x_task, top_k=2, training=True)
        assert topo.num_hyperedges >= 1
        assert alpha.shape == (5, 5)
        assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0
        if abl == "wo_dense_view":
            assert torch.allclose(alpha, torch.zeros_like(alpha))
        elif abl == "wo_sparse_view":
            assert torch.allclose(alpha, torch.ones_like(alpha))
        (lp + aux).backward()
