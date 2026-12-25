# R21 累积优化交付包（R9 + R14-B + R15 + R16 + R18 + R19 + R20 + R21）

> **验收状态 honest 披露（延续 [`../验收复核_20261204.md`](../验收复核_20261204.md) 纪律）**：
> - **R21 新增算子本体（`Split-K GQA FlashDecoding`，`Sq == 1`）**：[`kernels/tier1_r21.py`](./kernels/tier1_r21.py) 严格以 FP32 参考（无 SDPA 放行、无 TF32 放行）实测 **`15/15 PASS`**（`cos = 0.9999975–1.0000000`, `rel_l2 = 0–2.194e-3`）；长上下文 `needle4096`（`out=8` 与 `out=64`）两次交替均通过 **`N0`**（与 `R20` 和 `TRUE_R0` 逐 token 全同，`has_7429=[True, True]`）。
> - **累积包待协同复核项**：(1) 短程多模态 `sample_8`/`sample_64`/`radar_32` 因 Decode Attention 由 BF16 舍入的 `SoftmaxInfinilmKernel + CUTLASS` 改为纯九齿 FP32 累加在线 softmax，从第 2/3 个 token 起与 `R20`/`TRUE_R0` 产生分叉（`N1_prefix_2_of_8`、`N1_prefix_2_of_64`、`N1_prefix_1_of_32`，尚未做 teacher-forcing logit margin 复核），语义正常；`MMLU-100 = 35/100` 与 HF FP16 SDPA 预测一致 **`99/100`**（`pred_diffs=1`）、BF16 SDPA **`98/100`**（`tok_diffs=5`）。(2) R21 累积补丁包含 R20 算子栈，后者遗留的 `resampler_nc_bf16` 严格 FP32 对拍项仍待协同复核。

本目录为 **2026 秋季启元大赛 · 九齿开发赛道 · 赛题 1-1（子题 2：MiniCPM-V-2_6）** **R21 轮（纯 NineToothed Split-K GQA FlashDecoding for `Sq == 1` Decode）** 的完整可复现交付档案：

- **R21 唯一核心变量**：针对 R19/R20 `InfiniLM/csrc/layers/attention/backends/static_attn.cpp` 仅接管 `seq_len > 1` Prefill、导致 `seq_len == 1` Decode 退回非融合 `q_reshaped->contiguous()` + 奇数长度 `cutlass_75_..._align1` + `SoftmaxInfinilmKernel` + `P@V` + `out->contiguous()`（`needle_4096` Decode Attention + Copy 占 GPU 耗时 `2.333 ms/tok`）的热点，编写 **两阶段纯 NineToothed Split-K GQA FlashDecoding AOT 内核**（16 cubins：`{bf16, fp16} × {D=64, 128} × {partial BN=128, reduce} × {spec16, gen}`，`partial` 内置 `G`-tile 环对齐网格并复用 `OperatorBase::workspace_`），同时在 `static_attn.cpp` 将接入条件由 `seq_len > 1` 扩展为 **`seq_len >= 1`**。

## 目录结构

```text
PR收口_R21_Cumulative/
├── PR_DESCRIPTION_R21.md                        # R21 PR 描述与审计披露正文
├── README.md                                    # 本说明与洁净上游复现指令
├── build_all_aot_r21.py                         # 6 组纯 NineToothed AOT 一键再生脚本
├── compute_r21_metrics.py                       # 从 eval/ 重算 MFU/MBU/SOL%/Nsight/SQLite 的脚本
├── r21_metrics_report.json                      # 完整指标实测报告
├── pr_diffs/
│   ├── infiniops_r21_cumulative.patch           # 基于干净 InfiniOps 5c597e4b 的累积补丁（11 files）
│   ├── infiniops_r20_to_r21_delta.patch         # R20 -> R21 最小增量 diff（2 files）
│   └── infinilm_r21_siglip_resampler_static.patch # 基于干净 InfiniLM 3a630d18 的补丁（3 files）
├── kernels/
│   ├── build_flash_decode_r21.py                # R21 Split-K GQA FlashDecoding AOT 构造器（16 cubins）
│   ├── tier1_r21.py                             # R21 15 项严格 FP32 Tier-1 对拍与微基准脚本
│   ├── nt_flash_attn_r9.py                      # R9 SigLIP FlashAttention AOT 构造器
│   ├── build_pack_patch_embed_r14.py            # R14-B Pack+Conv+Reshape+Bias AOT 构造器
│   ├── build_add_r16.py                         # R16 2D Add AOT 构造器
│   ├── build_conv2d_r18_tc.py                   # R18 Tensor-Core 3D Conv2d AOT 构造器
│   └── build_flash_attn_cgqa_r20.py             # R20 Causal GQA FlashAttention AOT 构造器
├── src_snapshots/
│   ├── nt_flash_decode_r21.h / _dispatch.cpp
│   ├── NativeFlashAttention.cmake
│   ├── flash_attn_with_kvcache_kernel.cc
│   └── static_attn.cpp
└── eval/
    ├── tier1_r21.log                            # Tier-1 15/15 PASS（0.0114–0.0240 ms/L）
    ├── r21_ab_summary.json                      # sample_8 / sample_64 / radar_32 交替 A/B + TRUE_R0
    ├── r21_needle_summary.json                  # needle_4096（out=8 & gen64, N0 vs R20 & TRUE_R0）
    ├── r21_vram_probe.json                      # R20 vs R21 显存峰值（0 MiB 增幅）
    ├── r21_mmlu_comparison.json / mmlu.r21.100.json
    ├── r21_nsys_summary.json / r21_sqlite_breakdown.json + *.nsys-rep + *_kernels.csv
    └── sha256_binaries.txt / hw_and_model_calibration.json / siglip_attn_cal.json
```

## 洁净上游构建与复现步骤

> 已在 RTX 5090 (`sm_120`) 基于真实上游 `InfiniOps @ 5c597e4b`（`CLEAN_R21_FULL_REPRO_OK`）与 `InfiniLM @ 3a630d18`（`INFINILM_CLEAN_APPLY_OK`）实测验证。

```bash
# 1. InfiniOps (base 5c597e4b09d6717fb17727d6232eb410e6a0879f)
git -C /path/to/InfiniOps checkout 5c597e4b
git -C /path/to/InfiniOps apply pr_diffs/infiniops_r21_cumulative.patch
python3 build_all_aot_r21.py --infiniops-dir /path/to/InfiniOps
cmake -S /path/to/InfiniOps -B /path/to/build_ops -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DINFINI_RT_ROOT=/data/work/infini_root \
  -DWITH_NVIDIA=ON -DBUILD_NVIDIA_FLASH_INFERENCE=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/data/work/deps/nlohmann_json \
  -DFETCHCONTENT_SOURCE_DIR_CUTLASS=/data/work/deps/cutlass
cmake --build /path/to/build_ops -j$(nproc)

# 2. InfiniLM (base 3a630d18024f781d58450ada534c9318ac3c04f9)
git -C /path/to/InfiniLM checkout 3a630d18
git -C /path/to/InfiniLM apply pr_diffs/infinilm_r21_siglip_resampler_static.patch
```

## 重算评测指标（Linux / Python 环境）

```bash
python3 compute_r21_metrics.py
```
