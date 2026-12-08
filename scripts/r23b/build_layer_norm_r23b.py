"""R23-B Pure NineToothed General LayerNorm AOT Builder & Tier-1 Verification.

Requirements satisfied:
  - BF16 / FP16 inputs & outputs (`ninetoothed.bfloat16`, `ninetoothed.float16`)
  - Two-pass centered FP32 internal reduction:
      Pass 1: mean = sum(x_fp32) / D
      Pass 2: var  = sum((x_fp32 - mean)^2) / D   (tail elements d >= D strictly masked to 0.0)
      Pass 3: out  = ((x_fp32 - mean) / sqrt(var + eps)) * weight + has_bias * bias
  - Arbitrary hidden size D (tail blocks, non-power-of-2, odd D, D < BLOCK_N and D > BLOCK_N)
  - Contiguous and arbitrary non-contiguous 3D strides (sB, sS, sD) + strided 1D weight/bias
  - Optional bias via `has_bias` scalar (1.0f with bias, 0.0f without bias)
  - Preserves `infini::ops::LayerNorm` public interface unchanged
"""

import argparse
import pathlib
import sys

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

BLOCK_N = 1024


def arrangement(x_red, x_out, w, b, eps, has_bias, out):
    # out, x_out: (B, S, D) -> outer grid (B, S, ceil(D / BLOCK_N)), inner tile (BLOCK_N,)
    out_t = out.tile((1, 1, BLOCK_N))
    out_t.dtype = out_t.dtype.squeeze(0).squeeze(0)

    xo_t = x_out.tile((1, 1, BLOCK_N))
    xo_t.dtype = xo_t.dtype.squeeze(0).squeeze(0)

    # w, b: (1, 1, D) with strides (0, 0, stride_wb) -> broadcast to (B, S, ceil(D / BLOCK_N))
    w_t = w.tile((1, 1, BLOCK_N)).expand((out_t.shape[0], out_t.shape[1], -1))
    w_t.dtype = w_t.dtype.squeeze(0).squeeze(0)

    b_t = b.tile((1, 1, BLOCK_N)).expand((out_t.shape[0], out_t.shape[1], -1))
    b_t.dtype = b_t.dtype.squeeze(0).squeeze(0)

    # x_red: full-row reduction tiles (ceil(D / BLOCK_N),) of (BLOCK_N,) for every output CTA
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
    out = ntl.cast(y_f32, out.dtype)


def premake(dtype):
    tensors = (
        Tensor(3, dtype=dtype, other=0),
        Tensor(3, dtype=dtype, other=0),
        Tensor(3, dtype=dtype, other=0),
        Tensor(3, dtype=dtype, other=0),
        Tensor(0, dtype=ninetoothed.float32),
        Tensor(0, dtype=ninetoothed.float32),
        Tensor(3, dtype=dtype),
    )
    return arrangement, application, tensors


def run_tier1():
    import torch

    torch.manual_seed(20261207)
    cases = [
        # (tag, shape_3d, noncontig_mode, has_bias, eps, mean_shift)
        ("siglip_sample", (5, 1024, 1152), "contig", True, 1e-6, 0.0),
        ("siglip_radar", (7, 1024, 1152), "contig", True, 1e-6, 0.0),
        ("resampler_kv", (5, 1024, 3584), "contig", True, 1e-6, 0.0),
        ("resampler_q_2d", (1, 64, 3584), "contig", True, 1e-6, 0.0),
        ("nobias_d1152", (2, 128, 1152), "contig", False, 1e-5, 0.0),
        ("tail_odd_d17", (3, 19, 17), "contig", True, 1e-5, 0.0),
        ("tail_d257", (2, 33, 257), "contig", True, 1e-6, 0.0),
        ("tail_d1025", (2, 16, 1025), "contig", False, 1e-5, 0.0),
        ("large_d5123", (2, 8, 5123), "contig", True, 1e-6, 0.0),
        ("shifted_mean_cancel", (2, 32, 1152), "contig", True, 1e-6, 500.0),
        ("strided_col_step2", (3, 29, 768), "col_step2", True, 1e-5, 0.0),
        ("strided_batch_perm", (4, 31, 1152), "perm01", True, 1e-6, 0.0),
        ("strided_wb_step2", (2, 25, 1024), "wb_step2", True, 1e-5, 0.0),
        ("ptr_offset_4B", (3, 32, 1152), "offset_2elem", True, 1e-6, 0.0),
    ]

    all_pass = True
    total = 0
    for dt_name, torch_dt, nt_dt in (
        ("bf16", torch.bfloat16, ninetoothed.bfloat16),
        ("fp16", torch.float16, ninetoothed.float16),
    ):
        kernel = ninetoothed.make(*premake(nt_dt))
        for tag, (B, S, D), mode, use_bias, eps, shift in cases:
            total += 1
            if mode == "col_step2":
                raw_x = torch.randn(B, S, D * 2, device="cuda", dtype=torch_dt) + shift
                x = raw_x[:, :, ::2]
                raw_o = torch.zeros(B, S, D * 2, device="cuda", dtype=torch_dt)
                out = raw_o[:, :, ::2]
            elif mode == "perm01":
                raw_x = torch.randn(S, B, D, device="cuda", dtype=torch_dt) + shift
                x = raw_x.permute(1, 0, 2)
                raw_o = torch.zeros(S, B, D, device="cuda", dtype=torch_dt)
                out = raw_o.permute(1, 0, 2)
            elif mode == "offset_2elem":
                buf_x = torch.randn(B * S * D + 2, device="cuda", dtype=torch_dt) + shift
                x = buf_x[2:].view(B, S, D)
                buf_o = torch.zeros(B * S * D + 2, device="cuda", dtype=torch_dt)
                out = buf_o[2:].view(B, S, D)
            else:
                x = torch.randn(B, S, D, device="cuda", dtype=torch_dt) + shift
                out = torch.empty(B, S, D, device="cuda", dtype=torch_dt)

            if mode == "wb_step2":
                w_1d = (torch.randn(D * 2, device="cuda", dtype=torch_dt) * 0.5 + 1.0)[::2]
                b_1d = torch.randn(D * 2, device="cuda", dtype=torch_dt)[::2]
            else:
                w_1d = torch.randn(D, device="cuda", dtype=torch_dt) * 0.5 + 1.0
                b_1d = torch.randn(D, device="cuda", dtype=torch_dt)

            # Unrounded FP32 ground-truth reference
            ref_fp32 = torch.nn.functional.layer_norm(
                x.float(),
                (D,),
                weight=w_1d.float(),
                bias=b_1d.float() if use_bias else None,
                eps=eps,
            )

            w_3d = torch.as_strided(w_1d, (1, 1, D), (0, 0, w_1d.stride(0)))
            b_src = b_1d if use_bias else w_1d
            b_3d = torch.as_strided(b_src, (1, 1, D), (0, 0, b_src.stride(0)))

            kernel(x, x, w_3d, b_3d, float(eps), 1.0 if use_bias else 0.0, out)
            torch.cuda.synchronize()

            out_f32 = out.float()
            finite = torch.isfinite(out_f32).all().item()
            diff = (out_f32 - ref_fp32).abs()
            cos = torch.nn.functional.cosine_similarity(
                out_f32.flatten(), ref_fp32.flatten(), dim=0
            ).item()
            rel_l2 = (diff.norm() / (ref_fp32.norm() + 1e-12)).item()
            ref_round = ref_fp32.to(torch_dt)
            exact = (out.contiguous().view(torch.uint16) == ref_round.contiguous().view(torch.uint16)).float().mean().item()
            ok = finite and cos > 0.9995 and rel_l2 < 5e-3
            all_pass = all_pass and ok
            print(
                f"[R23B_TIER1:{dt_name}:{tag}] status={'PASS' if ok else 'FAIL'} "
                f"shape={(B,S,D)} mode={mode} bias={use_bias} "
                f"cos={cos:.7f} rel_L2={rel_l2:.3e} max_abs={diff.max().item():.6f} "
                f"exact_vs_round={exact*100:.2f}%"
            )

    print(f"R23B_TIER1_SUMMARY: total={total} ALL_PASS={all_pass}")
    if not all_pass:
        sys.exit(1)


def build_aot(output_dir: pathlib.Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        ((), {"dtype": dtype}, {"num_warps": 4, "num_stages": 2})
        for dtype in (ninetoothed.bfloat16, ninetoothed.float16)
    ]
    ninetoothed.build(
        premake,
        configs,
        caller="cuda",
        kernel_name="nt_layer_norm_r23b",
        output_dir=output_dir,
        lazy=False,
    )
    print("R23B_AOT_BUILD_OK", sorted(p.name for p in output_dir.iterdir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier1", action="store_true")
    parser.add_argument("--build-aot", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/work/r23_bi150/aot_ln"),
    )
    args = parser.parse_args()
    if args.tier1:
        run_tier1()
    if args.build_aot:
        build_aot(args.output_dir)
    if not args.tier1 and not args.build_aot:
        run_tier1()
