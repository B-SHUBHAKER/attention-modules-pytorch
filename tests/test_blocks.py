import torch

from attention.blocks import CBAM, ECA, SE, ChannelAttention, SpatialAttention, eca_kernel_size

torch.manual_seed(0)
X = torch.randn(2, 64, 12, 10)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_shapes_preserved():
    for m in (SE(64), CBAM(64), ECA(64)):
        assert m(X).shape == X.shape


def test_parameter_counts_match_closed_forms():
    C, r = 64, 16
    assert n_params(SE(C, r)) == 2 * C * (C // r) + C // r + C       # two FC layers with bias
    assert n_params(ChannelAttention(C, r)) == 2 * C * (C // r)      # shared MLP, no bias
    assert n_params(SpatialAttention(7)) == 2 * 7 * 7
    assert n_params(ECA(C)) == eca_kernel_size(C)


def test_eca_kernel_sizes_from_paper_formula():
    # C = 64, 256, 512, 2048 give k = 3, 5, 5, 7 with gamma = 2, b = 1
    assert [eca_kernel_size(c) for c in (64, 256, 512, 2048)] == [3, 5, 5, 7]


def test_gates_lie_between_zero_and_one():
    assert ((SE(64).gate(X) > 0) & (SE(64).gate(X) < 1)).all()
    s = SpatialAttention()(X)
    assert s.shape == (2, 1, 12, 10) and ((s > 0) & (s < 1)).all()


def test_attention_never_increases_magnitude():
    for m in (SE(64), CBAM(64), ECA(64)):
        assert (m(X).abs() <= X.abs() + 1e-6).all()      # every gate is a sigmoid in (0, 1)


def test_spatial_attention_ignores_channel_order():
    perm = torch.randperm(64)
    sa = SpatialAttention()
    assert torch.allclose(sa(X), sa(X[:, perm]), atol=1e-6)


def test_se_constant_input_gives_equal_scaling_across_space():
    x = torch.ones(1, 64, 5, 5) * torch.arange(64.0)[None, :, None, None]
    y = SE(64)(x)
    assert torch.allclose(y[..., 0, 0], y[..., 4, 4])


def test_gradients_reach_every_parameter():
    m = CBAM(64)
    m(X).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
