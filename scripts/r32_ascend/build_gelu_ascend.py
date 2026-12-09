"""R32 Ascend 910B2C Pure NineToothed Gelu Builder & Tier-1 Verify.

Strictly NineToothed DSL (zero hand-written Ascend C).
  - BF16 / FP16 inputs & outputs, FP32 internal math
  - BLOCK_N = 1024 (fits comfortably within Ascend 910B2C 192 KB UB)
  - Supports both `approximate == "tanh"` (SigLIP MLP) and `approximate == "none"`
  - Preserves `infini::ops::Gelu` interface unchanged
"""

import argparse
import math
import pathlib
import time

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

BLOCK_N = 1024


def arrangement(x, out):
    return x.tile((BLOCK_N,)), out.tile((BLOCK_N,))


def application_tanh(x, out):
    xf = ntl.cast(x, ntl.float32)
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    inner = 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
    # tanh(u) = (exp(2u) - 1) / (exp(2u) + 1) with clamping for numerical safety
    e2 = ntl.exp(2.0 * ntl.where(inner > 10.0, 10.0, ntl.where(inner < -10.0, -10.0, inner)))
    th = (e2 - 1.0) / (e2 + 1.0)
    yf = 0.5 * xf * (1.0 + th)
    out = ntl.cast(yf, out.dtype)


def application_exact(x, out):
    xf = ntl.cast(x, ntl.float32)
    # Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Abramowitz & Stegun 7.1.26 rational approximation (max abs err < 1.5e-7)
    ax = ntl.abs(xf * 0.7071067811865475)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t
    erf_abs = 1.0 - poly * ntl.exp(-ax * ax)
    erf_val = ntl.where(xf >= 0.0, erf_abs, -erf_abs)
    yf = 0.5 * xf * (1.0 + erf_val)
    out = ntl.cast(yf, out.dtype)


def premake_tanh(dtype):
    return arrangement, application_tanh, (
        Tensor(1, dtype=dtype, other=0),
        Tensor(1, dtype=dtype, other=0),
    )


def premake_exact(dtype):
    return arrangement, application_exact, (
        Tensor(1, dtype=dtype, other=0),
        Tensor(1, dtype=dtype, other=0),
    )


def build_aot(out_dir: pathlib.Path, backend: str = "ascendc"):
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [((ninetoothed.bfloat16,), {}, {}), ((ninetoothed.float16,), {}, {})]
    for suffix, fn in (("tanh", premake_tanh), ("exact", premake_exact)):
        ninetoothed.build(
            fn,
            configs,
            caller="cuda" if backend == "triton" else backend,
            kernel_name=f"nt_gelu_{suffix}_ascend",
            output_dir=out_dir,
            backend=backend,
        platform="ascend-910b2c",
        )
    print(f"[R32_ASCEND_GELU] AOT built (tanh+exact) backend={backend} out_dir={out_dir}")


def verify_tier1():
    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401

    torch.manual_seed(0)
    sizes = [
        5 * 1024 * 4304,  # SigLIP sample.jpg MLP exact size
        1024 * 4304,
        13337,            # non-aligned tail
    ]
    for approx, pm_fn in (("tanh", premake_tanh), ("none", premake_exact)):
        for n in sizes:
            for name, torch_dtype, nt_dtype in (
                ("bf16", torch.bfloat16, ninetoothed.bfloat16),
                ("fp16", torch.float16, ninetoothed.float16),
            ):
                x = torch.randn(n, device="npu", dtype=torch_dtype)
                out = torch.empty_like(x)
                ref = F.gelu(x.float(), approximate=approx)

                kernel = ninetoothed.make(*pm_fn(nt_dtype), platform="ascend-910b2c", backend="ascendc")
                kernel(x, out)
                torch.npu.synchronize()

                y = out.float()
                cos = F.cosine_similarity(y, ref, dim=0).item()
                rel_l2 = (torch.norm(y - ref) / (torch.norm(ref) + 1e-12)).item()
                ok = cos > 0.9995 and rel_l2 < 5e-3

                t0 = time.perf_counter()
                for _ in range(1):
                    kernel(x, out)
                torch.npu.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / 1.0
                print(
                    f"[TIER1_ASCEND_GELU:{approx}:{name}] n={n} cos={cos:.7f} "
                    f"rel_L2={rel_l2:.3e} latency={ms:.4f}ms PASS={ok}",
                    flush=True,
                )
                assert ok
    print("ALL_R32_ASCEND_GELU_TIER1_PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("./aot_ascend_gelu"))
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
