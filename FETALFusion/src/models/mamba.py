"""The Mamba layer used by every state-space block in this repository.

On a CUDA machine with the `mamba-ssm` package installed, `Mamba` is the official
`mamba_ssm.Mamba` (fused selective-scan kernel). Everywhere else (CPU, Apple
silicon, or a GPU without `mamba-ssm`) it is `MambaTorch`, a plain PyTorch version
of the same layer: same parameters, same names and shapes, same computation, so a
checkpoint trained with one loads into the other.

Choose with the environment variable FETALFUSION_SSM=auto|mamba_ssm|torch (default auto).
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _scan_chunk(dt, u, B, C, A, h):
    """One chunk of the recurrence, all steps at once. dt, u: (b, d, t); B, C: (b, n, t); A: (d, n);
    h: (b, d, n) state before the chunk. Returns y (b, d, t) and the state after the chunk."""
    t = dt.shape[-1]
    log_a = torch.cumsum(dt.unsqueeze(-1) * A[None, :, None, :], dim=2)          # (b, d, t, n), <= 0
    bu = (dt * u).unsqueeze(-1) * B.transpose(1, 2).unsqueeze(1)                   # (b, d, t, n)
    diff = log_a.unsqueeze(3) - log_a.unsqueeze(2)                                 # (b, d, t_out, t_in, n)
    causal = torch.ones(t, t, dtype=torch.bool, device=dt.device).tril()
    w = torch.exp(diff.masked_fill(~causal[None, None, :, :, None], float("-inf")))
    hs = torch.einsum("bdtsn,bdsn->bdtn", w, bu) + torch.exp(log_a) * h.unsqueeze(2)
    return torch.einsum("bdtn,bnt->bdt", hs, C), hs[:, :, -1].contiguous()


def _scan_steps(dt, u, B, C, A, h, block=256):
    """The recurrence one step at a time (same arguments as _scan_chunk, any length)."""
    ys = []
    for s in range(0, dt.shape[-1], block):
        d_blk = dt[:, :, s:s + block]
        # unbind once per block: indexing step i of a tensor would cost a full-size gradient per step
        decay = torch.exp(d_blk.unsqueeze(-1) * A[None, :, None, :]).unbind(2)              # t x (b, d, n)
        bu = ((d_blk * u[:, :, s:s + block]).unsqueeze(-1)
              * B[:, :, s:s + block].transpose(1, 2).unsqueeze(1)).unbind(2)                 # t x (b, d, n)
        c = C[:, :, s:s + block].unsqueeze(-1).unbind(2)                                     # t x (b, n, 1)
        for i in range(len(bu)):
            h = torch.addcmul(bu[i], decay[i], h)
            ys.append(torch.bmm(h, c[i]))                                                    # (b, d, 1)
    return torch.cat(ys, dim=2), h


def selective_scan(u, delta, A, B, C, D, z, delta_bias, chunk=None):
    """y_t = C_t . h_t with h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t, then (y + D u) * silu(z).

    u, delta, z: (b, d, l); A: (d, n); B, C: (b, n, l); D, delta_bias: (d,).
    Same maths as mamba_ssm.ops.selective_scan_interface.selective_scan_ref.

    chunk=1 runs the recurrence step by step, the fastest way on a CPU. chunk > 1
    cuts the sequence into chunks and computes each chunk in parallel as a
    lower-triangular product (all exponents are <= 0, so nothing overflows),
    carrying the state from chunk to chunk; that suits a GPU. With gradients, each
    chunk is checkpointed (its (b, d, t, t, n) intermediates are recomputed in the
    backward pass rather than stored). Default: 1 on CPU, 32 elsewhere.
    """
    if chunk is None:
        chunk = 1 if u.device.type == "cpu" else 32
    dtype = u.dtype
    ct = torch.promote_types(dtype, torch.float32)       # at least fp32 inside the scan, as mamba_ssm
    u, delta, A, B, C, D, z = (x.to(ct) for x in (u, delta, A, B, C, D, z))
    delta = F.softplus(delta + delta_bias.to(ct)[None, :, None])
    b, d, l = u.shape
    h = u.new_zeros(b, d, A.shape[1])
    if chunk == 1:
        y, _ = _scan_steps(delta, u, B, C, A, h)
    else:
        grad = torch.is_grad_enabled() and any(x.requires_grad for x in (u, delta, A, B, C))
        ys = []
        for s in range(0, l, chunk):
            args = (delta[:, :, s:s + chunk], u[:, :, s:s + chunk], B[:, :, s:s + chunk], C[:, :, s:s + chunk], A, h)
            y, h = checkpoint(_scan_chunk, *args, use_reentrant=False) if grad else _scan_chunk(*args)
            ys.append(y)
        y = torch.cat(ys, dim=2)
    y = y + u * D[None, :, None]
    y = y * F.silu(z)
    return y.to(dtype)


class MambaTorch(nn.Module):
    """Plain PyTorch Mamba layer with the parameters of mamba_ssm.Mamba (mamba_simple.py)."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001,
                 dt_max=0.1, dt_init_floor=1e-4, conv_bias=True, bias=False):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner,
                                padding=d_conv - 1, bias=conv_bias)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states):
        """(batch, length, d_model) -> (batch, length, d_model)"""
        length = hidden_states.shape[1]
        xz = self.in_proj(hidden_states).transpose(1, 2)          # (b, 2 d_inner, l)
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :length])                  # causal depthwise conv
        x_dbl = self.x_proj(x.transpose(1, 2))                    # (b, l, dt_rank + 2 d_state)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = (dt @ self.dt_proj.weight.t()).transpose(1, 2)    # (b, d_inner, l), bias added in the scan
        A = -torch.exp(self.A_log.float())
        y = selective_scan(x, delta, A, B.transpose(1, 2), C.transpose(1, 2), self.D, z, self.dt_proj.bias)
        return self.out_proj(y.transpose(1, 2))


def _official():
    try:
        from mamba_ssm import Mamba as M
        return M
    except Exception:
        return None


def ssm_backend():
    """'mamba_ssm' or 'torch', from FETALFUSION_SSM and what is installed."""
    choice = os.environ.get("FETALFUSION_SSM", "auto").lower()
    if choice == "torch":
        return "torch"
    if choice == "mamba_ssm":
        if _official() is None:
            raise ImportError("FETALFUSION_SSM=mamba_ssm but mamba-ssm is not installed")
        return "mamba_ssm"
    return "mamba_ssm" if (_official() is not None and torch.cuda.is_available()) else "torch"


def Mamba(d_model, d_state=16, d_conv=4, expand=2):
    if ssm_backend() == "mamba_ssm":
        return _official()(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return MambaTorch(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
