import pytest
import torch
import torch.nn.functional as F

from src.models.mamba import MambaTorch, selective_scan


def selective_scan_sequential(u, delta, A, B, C, D, z, delta_bias):
    """Step-by-step recurrence, as mamba_ssm's selective_scan_ref."""
    delta = F.softplus(delta + delta_bias[None, :, None])
    b, d, l = u.shape
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for t in range(l):
        h = torch.exp(delta[:, :, t, None] * A) * h + delta[:, :, t, None] * B[:, None, :, t] * u[:, :, t, None]
        ys.append((h * C[:, None, :, t]).sum(-1))
    y = torch.stack(ys, dim=2) + u * D[None, :, None]
    return y * F.silu(z)


def test_chunked_scan_matches_recurrence():
    torch.manual_seed(0)
    b, d, n, l = 2, 6, 16, 77
    u, delta, z = torch.randn(b, d, l), torch.randn(b, d, l), torch.randn(b, d, l)
    A = -torch.rand(d, n) * 16
    B, C = torch.randn(b, n, l), torch.randn(b, n, l)
    D, bias = torch.randn(d), torch.randn(d)
    ref = selective_scan_sequential(*(x.double() for x in (u, delta, A, B, C, D, z, bias)))
    for chunk in (1, 8, 32, 128):
        out = selective_scan(*(x.double() for x in (u, delta, A, B, C, D, z, bias)), chunk=chunk)
        assert torch.allclose(out, ref, atol=1e-9), chunk


@pytest.mark.parametrize("chunk", [1, 16])     # step by step (CPU default) and chunked + checkpointed
def test_scan_gradients_match_recurrence(chunk):
    torch.manual_seed(1)
    b, d, n, l = 2, 4, 8, 45
    leaves = [torch.randn(b, d, l), torch.randn(b, d, l), -torch.rand(d, n) * 8, torch.randn(b, n, l),
              torch.randn(b, n, l), torch.randn(d), torch.randn(b, d, l), torch.randn(d)]
    grads = []
    for fn in (selective_scan_sequential, lambda *x: selective_scan(*x, chunk=chunk)):
        xs = [x.double().requires_grad_() for x in leaves]
        fn(*xs).pow(2).sum().backward()
        grads.append([x.grad for x in xs])
    for g_ref, g in zip(*grads):
        assert torch.allclose(g, g_ref, atol=1e-8)


def test_long_sequences_use_several_blocks():
    torch.manual_seed(2)
    b, d, n, l = 1, 3, 4, 600            # longer than one 256-step block of the step-by-step scan
    xs = [torch.randn(b, d, l), torch.randn(b, d, l), -torch.rand(d, n) * 4, torch.randn(b, n, l),
          torch.randn(b, n, l), torch.randn(d), torch.randn(b, d, l), torch.randn(d)]
    xs = [x.double() for x in xs]
    ref = selective_scan_sequential(*xs)
    assert torch.allclose(selective_scan(*xs, chunk=1), ref, atol=1e-9)
    assert torch.allclose(selective_scan(*xs, chunk=32), ref, atol=1e-9)


def test_parameters_match_mamba_ssm_layout():
    m = MambaTorch(64)
    shapes = {k: tuple(v.shape) for k, v in m.state_dict().items()}
    assert shapes == {
        "in_proj.weight": (256, 64), "conv1d.weight": (128, 1, 4), "conv1d.bias": (128,),
        "x_proj.weight": (36, 128), "dt_proj.weight": (128, 4), "dt_proj.bias": (128,),
        "A_log": (128, 16), "D": (128,), "out_proj.weight": (64, 128)}


def test_layer_is_causal():
    torch.manual_seed(0)
    m = MambaTorch(8).eval()
    x = torch.randn(1, 20, 8)
    y = m(x)
    x2 = x.clone()
    x2[:, 10:] += 1.0
    with torch.no_grad():
        assert torch.allclose(m(x2)[:, :10], y[:, :10], atol=1e-6)
        assert not torch.allclose(m(x2)[:, 10:], y[:, 10:])
