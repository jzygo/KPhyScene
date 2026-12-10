"""Optional inference-only kernels for the resident synthetic-object exporter.

The RMS normalization retains FP32 accumulation, the original epsilon and
gamma/scale order, and the input/output dtype. Reduction order can differ by
roundoff from PyTorch. Training and unsupported inputs use the original module.
"""
import types

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['N', 'L', 'S0'])
def _head_norm_kernel(X, G, Y, N, L,
                      H: tl.constexpr, D: tl.constexpr,
                      S0, S1: tl.constexpr,
                      S2: tl.constexpr, S3: tl.constexpr,
                      GS0: tl.constexpr, GS1: tl.constexpr,
                      SCALE: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    batch, token, head = row // (L * H), row // H % L, row % H
    x = tl.load(X + batch[:, None] * S0 + token[:, None] * S1
                + head[:, None] * S2 + col[None, :] * S3,
                (row[:, None] < N * L * H) & (col[None, :] < D), other=0).to(tl.float32)
    norm = tl.maximum(tl.sqrt(tl.sum(x * x, 1)), 1.e-12)
    gamma = tl.load(G + head[:, None] * GS0 + col[None, :] * GS1,
                    col[None, :] < D, other=0).to(tl.float32)
    y = ((x / norm[:, None]) * gamma) * SCALE
    tl.store(Y + row[:, None] * D + col[None, :], y,
             (row[:, None] < N * L * H) & (col[None, :] < D))


def _head_norm_forward(self, x):
    if (self.training or torch.is_grad_enabled() or x.device.type != 'cuda'
            or x.ndim != 4 or x.shape[-1] not in (32, 64, 128, 256)
            or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
        return self._unfused_forward(x)
    n, length, heads, dim = x.shape
    # Conditioning lengths vary per object. Keep length/batch stride runtime
    # values so a dataset does not compile and write a new kernel per length.
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _head_norm_kernel[(triton.cdiv(n * length * heads, 4),)](
        x, self.gamma, output, n, length, heads, dim,
        *x.stride(), *self.gamma.stride(), self.scale, 4,
        triton.next_power_of_2(dim), num_warps=4, enable_fp_fusion=False)
    return output


@triton.jit
def _modulated_norm_kernel(X, S, B, Y, L: tl.constexpr, D: tl.constexpr,
                           SS: tl.constexpr, BS: tl.constexpr,
                           EPS: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, C)
    batch = row // L
    x = tl.load(X + row * D + col, col < D, other=0).to(tl.float32)
    mean = tl.sum(x, 0) / D
    centered = tl.where(col < D, x - mean, 0.)
    variance = tl.sum(centered * centered, 0) / D
    normal = centered * tl.rsqrt(variance + EPS)
    scale = tl.load(S + batch * SS + col, col < D, other=0)
    shift = tl.load(B + batch * BS + col, col < D, other=0).to(tl.float32)
    # PyTorch rounds 1+scale to the modulation dtype before multiplying the
    # FP32 LayerNorm output. Keep this intermediate rounding explicitly.
    gain = (1. + scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
    tl.store(Y + row * D + col, normal * gain + shift, col < D)


def _modulated_norm(x, scale, shift, eps):
    if not x.is_contiguous() or x.shape[-1] > 8192 or scale.stride(-1) != 1 or shift.stride(-1) != 1:
        return torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=eps) * (1 + scale[:, None]) + shift[:, None]
    n, length, dim = x.shape
    # CUDA autocast computes LayerNorm and its following modulation in FP32.
    output = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _modulated_norm_kernel[(n * length,)](
        x, scale, shift, output, length, dim, scale.stride(0), shift.stride(0),
        eps, triton.next_power_of_2(dim), num_warps=4, enable_fp_fusion=False)
    return output


def install_flow_kernels(flow):
    """Install after checkpoint restore; retain modules/parameters/state keys."""
    count = 0
    for module in flow.modules():
        if type(module).__name__ == 'MultiHeadRMSNorm' and not hasattr(module, '_unfused_forward'):
            module._unfused_forward = module.forward
            module.forward = types.MethodType(_head_norm_forward, module)
            count += 1
    modulated = 0
    for block in flow.blocks:
        if not block.norm1.elementwise_affine and not block.norm3.elementwise_affine:
            block._inference_norm_mod = _modulated_norm
            modulated += 2
    return dict(stage1_fused_head_norms=count, stage1_fused_modulated_norms=modulated)
