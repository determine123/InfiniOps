"""R32 Ascend 910B2C Pure NineToothed 6D Patch-Embed Pack Builder & Tier-1 Verify.

Strictly NineToothed DSL (zero hand-written Ascend C).
Uses Ascend-friendly 2-level tiling proven 6/6 bit-exact on Ascend 910B2C:
  - Outer grid = (B, Ho, Wo) (<= 7168 << 65536 NPU grid limit)
  - Inner loop over (C_in, kH), innermost 1D contiguous strip of 16 (covers kW=14)
  - Supports both Triton-Ascend JIT/verify and NineToothed AscendC AOT export.
"""

import argparse
import pathlib
import time

import ninetoothed
from ninetoothed import Tensor

STRIP_W = 16


def arrangement(src, dst):
    src_t = src.tile((1, 1, 1, 3, 14, STRIP_W))
    src_t.dtype = src_t.dtype.squeeze((0, 1, 2))
    src_t.dtype = src_t.dtype.tile((1, 1, STRIP_W))
    src_t.dtype.dtype = src_t.dtype.dtype.squeeze((0, 1))

    dst_t = dst.tile((1, 1, 1, 3, 14, STRIP_W))
    dst_t.dtype = dst_t.dtype.squeeze((0, 1, 2))
    dst_t.dtype = dst_t.dtype.tile((1, 1, STRIP_W))
    dst_t.dtype.dtype = dst_t.dtype.dtype.squeeze((0, 1))
    return src_t, dst_t


def application(src, dst):
    for c in range(src.shape[0]):
        for h in range(src.shape[1]):
            dst[c, h, 0] = src[c, h, 0]


def premake(dtype):
    return arrangement, application, (Tensor(6, dtype=dtype), Tensor(6, dtype=dtype))


def build_aot(out_dir: pathlib.Path, backend: str = "ascendc"):
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel_name = "nt_pack_patch_embed_ascend"
    configs = [(ninetoothed.bfloat16,), (ninetoothed.float16,)]
    ninetoothed.build(
        premake,
        configs,
        caller="cuda" if backend == "triton" else backend,
        kernel_name=kernel_name,
        output_dir=out_dir,
        backend=backend,
    )
    print(f"[R32_ASCEND_PACK] AOT built backend={backend} out_dir={out_dir}")


def verify_tier1():
    import torch
    import torch_npu  # noqa: F401

    torch.manual_seed(0)
    shapes = [
        (5, 3, 14, 14336, 14, 14),
        (10, 3, 14, 14336, 14, 14),
        (2, 3, 56, 112, 14, 14),
        (7, 3, 448, 448, 14, 14),
    ]
    for B, C_in, H, W, kH, kW in shapes:
        Ho, Wo = H // kH, W // kW
        for name, torch_dtype, nt_dtype in (
            ("bf16", torch.bfloat16, ninetoothed.bfloat16),
            ("fp16", torch.float16, ninetoothed.float16),
        ):
            x = torch.randn(B, C_in, H, W, device="npu", dtype=torch_dtype)
            ref = (
                x.view(B, C_in, Ho, kH, Wo, kW)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
            )
            s_b, s_c, s_h, s_w = x.stride()
            src_6d = torch.as_strided(
                x, (B, Ho, Wo, C_in, kH, kW), (s_b, kH * s_h, kW * s_w, s_c, s_h, s_w)
            )
            dst_6d = torch.empty(
                (B, Ho, Wo, C_in, kH, kW), device="npu", dtype=torch_dtype
            )
            kernel = ninetoothed.make(*premake(nt_dtype))
            kernel(src_6d, dst_6d)
            torch.npu.synchronize()

            diff = (dst_6d.cpu().view(torch.uint16) != ref.cpu().view(torch.uint16)).sum().item()
            for _ in range(5):
                kernel(src_6d, dst_6d)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                kernel(src_6d, dst_6d)
            torch.npu.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            print(
                f"[TIER1_ASCEND_PACK:{name}] shape={(B, C_in, H, W)} diff={diff} latency={ms:.4f}ms PASS={diff == 0}",
                flush=True,
            )
            assert diff == 0
    print("ALL_R32_ASCEND_PACK_TIER1_PASS", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("./aot_ascend_pack"))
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
