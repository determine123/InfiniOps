# R21 Full NineToothed Showcase (Isolated from Formal PR #1064)

- **Formal PR `#1064`** (`2026-autumn-determine123-1-1 @ 21acaa17`) stays untouched and contains only the minimal zero-`InfiniLM`-change `R14-B` patch.
- **This showcase branch** (`exp/r21-minicpmv-full-nt`) archives the cumulative **R21** stack (`R9 + R14-B + R15 + R16 + R18 + R19 + R20 + R21 Split-K GQA FlashDecoding`) on top of `InfiniOps @ 5c597e4b`, together with the companion `infinilm_r21_siglip_resampler_static.patch` (`InfiniLM @ 3a630d18`).
- **Key RTX 5090 (`sm_120`) results**:
  - `tier1_r20_strict_verify.py` (TF32 disabled): **`11/11 PASS`** (`resampler_nc_bf16`: `cos=0.9999972`, `rel_l2=2.349e-03`)
  - `tier1_r21.py` (`Split-K GQA FlashDecoding`): **`15/15 PASS`** (`cos=0.9999975-1.0000000`, `rel_l2=0-2.194e-03`)
  - `sample_8` TTFT **`4.808x`** (`Total 2.922x`), `radar_32` TTFT **`4.987x`** (`Total 2.229x`)
  - `needle_4096`: TTFT **`2.001x`** (`MFU 83.67% / 88.95%`), Decode ITL `12.14 -> 10.49 ms` (**`1.161x`**, **`86.78%` MBU**, strict **`N0`**, `7429` recalled)
  - `MMLU-100`: `35/100`, **`99/100` match with HF PyTorch FP16 SDPA** (vs `TRUE_R0` `73/100` due to BF16 softmax rounding)
- **AI-assisted disclosure**: kernel generation, script automation, and documentation formatting were AI-assisted; optimization hypotheses, verification review, and submission decisions were performed by the author (`determine123`).
