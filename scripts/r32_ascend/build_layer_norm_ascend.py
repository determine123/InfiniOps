"""R32 Ascend 910B2C Pure NineToothed General LayerNorm Builder & Tier-1 Verify.

Strictly NineToothed DSL (zero hand-written Ascend C).
  - BF16 / FP16 inputs & outputs, two-pass centered FP32 internal reduction
  - BLOCK_N = 128 (fits comfortably within Ascend 910B2C 192 KB UB)
  - Supports arbitrary hidden size D (including SigLIP D=1152, Resampler D=3584, odd D)
  - Optional bias via `has_bias` scalar (1.0 with bias, 0.0 without bias)
  - Preserves `infini::ops::LayerNorm` interface unchanged
"""

import argparse
import pathlib
import time

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

BLOCK_N = 128


def arrangement(x_red, x_out, w, b, eps, has_bias, out):
    out_t = out.tile((1, 1, BLOCK_N))
    out_t.dtype = out_t.dtype.squeeze(0).squeeze(0)

    xo_t = x_out.tile((1, 1, BLOCK_N))
    xo_t.dtype = xo_t.dtype.squeeze(0).squeeze(0)

    w_t = (
        w.tile((BLOCK_N,))
        .unsqueeze(0)
        .unsqueeze(0)
        .expand((out_t.shape[0], out_t.shape[1], -1))
    )
    b_t = (
        b.tile((BLOCK_N,))
        .unsqueeze(0)
        .unsqueeze(0)
        .expand((out_t.shape[0], out_t.shape[1], -1))
    )

    xr_t = (
        x_red.tile((1, 1, BLOCK_N))
        .tile((1, 1, -1))
        .expand((-1, -1, out_t.shape[2]))
    )
    xr_t.dtype = xr_t.dtype.squeeze(0).squeeze(0)
    xr_t.dtype.dtype = xr_t.dtype.dtype.squeeze(0).squeeze(0)

    return xr_t, xo_t, w_t, b_t, eps, has_bias, out_t


def application(x_red, x_out, w, b, eps, has_bias, out):
    d_len = x_out.source.shape[-1]
    d_f32 = ntl.cast(d_len, ntl.float32)
    eps_f32 = ntl.cast(eps, ntl.float32)
    hb_f32 = ntl.cast(has_bias, ntl.float32)

    sum_vec = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(x_red.shape[0]):
        valid = x_red[k].offsets(-1) < d_len
        xk = ntl.where(valid, ntl.cast(x_red[k], ntl.float32), 0.0)
        sum_vec += xk
    mean = ntl.sum(sum_vec, 0) / d_f32

    var_vec = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(x_red.shape[0]):
        valid = x_red[k].offsets(-1) < d_len
        diff = ntl.where(valid, ntl.cast(x_red[k], ntl.float32) - mean, 0.0)
        var_vec += diff * diff
    inv_std = 1.0 / ntl.sqrt(ntl.sum(var_vec, 0) / d_f32 + eps_f32)

    xo_f32 = ntl.cast(x_out, ntl.float32)
    w_f32 = ntl.cast(w, ntl.float32)
    b_f32 = ntl.cast(b, ntl.float32)
    y_f32 = (xo_f32 - mean) * inv_std * w_f32 + hb_f32 * b_f32
    out = y_f32


def premake(dtype):
    tensors = (
        Tensor(3, dtype=dtype, other=0),
        Tensor(3, dtype=dtype, other=0),
        Tensor(1, dtype=dtype, other=0),
        Tensor(1, dtype=dtype, other=0),
        Tensor(0, dtype=ninetoothed.float32),
        Tensor(0, dtype=ninetoothed.float32),
        Tensor(3, dtype=dtype, other=0),
    )
    return arrangement, application, tensors


def build_aot(out_dir: pathlib.Path, backend: str = "ascendc"):
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel_name = "nt_layer_norm_ascend"
    configs = [((ninetoothed.bfloat16,), {}, {}), ((ninetoothed.float16,), {}, {})]
    ninetoothed.build(
        premake,
        configs,
        caller="cuda" if backend == "triton" else backend,
        kernel_name=kernel_name,
        output_dir=out_dir,
        backend=backend,
        platform="ascend-910b2c",
    )
    print(f"[R32_ASCEND_LN] AOT built backend={backend} out_dir={out_dir}")


def verify_tier1():
    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401

    torch.manual_seed(0)
    cases = [
        ((1, 4, 1152), "bf16", torch.bfloat16, ninetoothed.bfloat16),
        ((1, 4, 1152), "fp16", torch.float16,  ninetoothed.float16),
        ((1, 2, 3584), "bf16", torch.bfloat16, ninetoothed.bfloat16),
        ((1, 2, 3584), "fp16", torch.float16,  ninetoothed.float16),
        ((2, 3, 773),  "bf16", torch.bfloat16, ninetoothed.bfloat16),
        ((2, 3, 773),  "fp16", torch.float16,  ninetoothed.float16),
        ((1, 4, 128),  "bf16", torch.bfloat16, ninetoothed.bfloat16),
        ((1, 4, 128),  "fp16", torch.float16,  ninetoothed.float16),
    ]
    eps = 1e-6
    for (B, S, D), name, torch_dtype, nt_dtype in cases:
        if True:
            for has_bias in (True, False):
                x = torch.randn(B, S, D, device="npu", dtype=torch_dtype)
                w = torch.randn(D, device="npu", dtype=torch_dtype)
                b = torch.randn(D, device="npu", dtype=torch_dtype)
                out = torch.empty_like(x)

                ref = F.layer_norm(
                    x.float(), (D,), w.float(), b.float() if has_bias else None, eps=eps
                )
                kernel = ninetoothed.make(*premake(nt_dtype), platform="ascend-910b2c", backend="ascendc")
                hb = 1.0 if has_bias else 0.0
                kernel(x, x, w, b, float(eps), float(hb), out)
                torch.npu.synchronize()

                y = out.float()
                cos = F.cosine_similarity(y.reshape(-1), ref.reshape(-1), dim=0).item()
                rel_l2 = (torch.norm(y - ref) / (torch.norm(ref) + 1e-12)).item()
                ok = cos > 0.9995 and rel_l2 < 5e-3

                t0 = time.perf_counter()
                for _ in range(1):
                    kernel(x, x, w, b, float(eps), float(hb), out)
                torch.npu.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / 1.0
                print(
                    f"[TIER1_ASCEND_LN:{name}] shape={(B, S, D)} bias={has_bias} "
                    f"cos={cos:.7f} rel_L2={rel_l2:.3e} latency={ms:.4f}ms PASS={ok}",
                    flush=True,
                )
                assert ok
    print("ALL_R32_ASCEND_LN_TIER1_PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("./aot_ascend_ln"))
    ap.add_argument("--backend", choices=["ascendc", "triton"], default="ascendc")
    ap.add_argument("--build-aot", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.build_aot:
        build_aot(args.out_dir, args.backend)
    if args.verify:
        verify_tier1()


if __name__ == "__main__":
    main()
