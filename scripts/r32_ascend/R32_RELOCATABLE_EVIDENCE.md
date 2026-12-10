# R32 Ascend 910B2C Relocatable Verification & SHA-256 Index

> Recorded from hardware verification of `exp/r32-ascend-3ops` (`d913c4b` + `convolution/kernel.h` sub-op/stream patch + `fix_r32_relocatable_aot.sh` wrapper & ELF relocation) on Ascend 910B2C (`CANN 9.0.0`, `bisheng dav-c220`).
> Raw logs and checksums are archived outside the git working tree (`ascend_910b2c_logs/reloc_fix_archive/logs_reloc_fix/`). No generated `.so` binaries are committed to this branch.

---

## 1. Tier-1 NineToothed Kernel Parity (`36 / 36 PASS`)

- `build_pack_patch_embed_ascend.py`: **8 / 8 bit-exact (`diff=0`)** across BF16/FP16 (`ALL_R32_ASCEND_PACK_TIER1_PASS`)
- `build_layer_norm_ascend.py`: **16 / 16 PASS** (`cos > 0.999998`, `rel_L2 <= 1.686e-03`) across BF16/FP16, `D in {1152, 3584, 773, 128}`, `bias in {True, False}` (`ALL_R32_ASCEND_LN_TIER1_PASS`)
- `build_gelu_ascend.py`: **12 / 12 PASS** (`cos > 0.999998`, `rel_L2 <= 1.749e-03`) across BF16/FP16, `approximate in {"tanh", "none"}`, `n in {22036480, 4407296, 13337}` (`ALL_R32_ASCEND_GELU_TIER1_PASS`)

---

## 2. Clean `OFF` / `ON` Build & Symbol Isolation

- **`OFF` Build (`-DINFINIOPS_ENABLE_NT_ASCEND_3OPS=OFF`)** (`off_cmake.log`, `off_build.log`, `off_install.log`, `off_nm_check.log`):
  - Ninja `[6/7]` + install (`611` lines) completed with **`OFF_BUILD_EXIT=0`**.
  - `nm -D` check: `OFF_NM_CLEAN_ZERO_NT_SYMBOLS (/root/r32_ascend/install_ops_off_v2/lib64/libinfiniops.so)`.
- **`ON` Build (`-DINFINIOPS_ENABLE_NT_ASCEND_3OPS=ON`)** (`on_cmake.log`, `on_build.log`, `on_install.log`, `wrap_recompile.log`, `aot_elf_after.log`):
  - All 4 wrappers recompiled cleanly (`RECOMPILED: libnt_{pack_patch_embed,layer_norm,gelu_tanh,gelu_exact}_ascend.so`).
  - `aot_elf_after.log` (`readelf -d`) confirms each `libnt_*_ascend.so` has `RPATH: [$ORIGIN]` and filename-only `DT_NEEDED` entries `[nt_*_ascend_0.ascendc.so]` and `[nt_*_ascend_1.ascendc.so]`.
  - Ninja `[6/7]` + install (`624` lines) completed with **`ON_BUILD_EXIT=0`** and **`ON_INSTALL_AOT_LIBS_VERIFIED (/root/r32_ascend/install_ops_on_v2/lib64)`**.

---

## 3. Isolated Relocation (`aot_ascend_3ops` Hidden) + Real C++ NPU 3-Op Execution

With original build AOT directory renamed to `aot_ascend_3ops.hidden_reloc_check` and installed libraries copied to `/tmp/r32_isolated_reloc_test/ops` under `env -i`:

- `relocated_ldd.log` (`96` lines) & `reloc_smoke_ldd.log` (`97` lines): **`0` occurrences** of `/root/r32_ascend` and **`0` occurrences** of `not found`; all 4 `libnt_*_ascend.so` and all 8 `*.ascendc.so` resolve inside `/tmp/r32_isolated_reloc_test/ops/lib64/`.
- `relocated_dlopen.log`:
  ```text
  RELOCATED_DLOPEN_OK
  ```
- `reloc_smoke_run.log` (C++ calls to `Gelu::Call`, `LayerNorm::Call`, `Convolution::Call` on Ascend NPU):
  ```text
  RELOC_CALL_GELU_OK max_err_tanh=0.00183558 max_err_exact=0.00190449
  RELOC_CALL_LAYERNORM_OK mean_out=0.49984 (expected ~0.5)
  RELOC_CALL_CONV2D_OK out[0]=147 (expected 147.0)
  RELOC_CALL_FP16_ALL3_OK gelu=0.841309 ln0=0 conv0=147
  RELOC_ALL_3_OPS_CALL_PASS
  ```

---

## 4. SHA-256 Checksums

- **Source patch `convolution_kernel_h.patch`** (`51` lines):
  `AD1D6AD5DB131E9AE432450DDF24B625B0F70829EBB21C379BE8E4F1807C688F`
- **Verified runtime binaries & patched wrappers (`sha256sums_v2.log`, verbatim 30 entries)**:
  ```text
  14b759f8da88963973b02282d6f8db1c8a4e321126cf04b713d58adb23c9de2c  /tmp/r32_isolated_reloc_test/ops/lib64/libinfiniops.so
  518da465df1f1d70b4002dde2f8ca2bf1c23c4fa2179bf0610ebf874dd55614f  /tmp/r32_isolated_reloc_test/ops/lib64/libnt_gelu_exact_ascend.so
  155678fc6cb42e22fdfc015948f0208a1bf71d080b9a8d0f1c445dd8c3bf2a04  /tmp/r32_isolated_reloc_test/ops/lib64/libnt_gelu_tanh_ascend.so
  3deed613a4472ca52f37161ffe60f6f9fdbca451a252e4b4c48271d8569ccc40  /tmp/r32_isolated_reloc_test/ops/lib64/libnt_layer_norm_ascend.so
  91b9bffa9711537f3ab53a94bf7c29aea61495478d0361eafc9f4b4f8b6d7318  /tmp/r32_isolated_reloc_test/ops/lib64/libnt_pack_patch_embed_ascend.so
  b272ab7521a402e2cc23e85a9f563586c697c317c82b86cb772a98c928112b8b  /tmp/r32_isolated_reloc_test/ops/lib64/nt_gelu_exact_ascend_0.ascendc.so
  4f6da720b8fd93f15662a1cfed0f127bfcc30ec243bbe7fdf1586f81773a6676  /tmp/r32_isolated_reloc_test/ops/lib64/nt_gelu_exact_ascend_1.ascendc.so
  02830a015087888f4e79b22db524f108370ee635d343d7cf8d98c4e733c8d90b  /tmp/r32_isolated_reloc_test/ops/lib64/nt_gelu_tanh_ascend_0.ascendc.so
  979a445d4036873fd76794cb96d0195b639a07f50850863f3bf757545eea5930  /tmp/r32_isolated_reloc_test/ops/lib64/nt_gelu_tanh_ascend_1.ascendc.so
  a6c025ddcf88fd8dcb96186549f7a8960287950d238557ce303b974ba24eccce  /tmp/r32_isolated_reloc_test/ops/lib64/nt_layer_norm_ascend_0.ascendc.so
  386aad2a258ed37187de82b45fc42a59bf9ff133c6b0e56d2068081d3fde18ae  /tmp/r32_isolated_reloc_test/ops/lib64/nt_layer_norm_ascend_1.ascendc.so
  f449d07a0058211b713dbcf604a11b9fcc248dc45e5671bb1ec30c463b780ae9  /tmp/r32_isolated_reloc_test/ops/lib64/nt_pack_patch_embed_ascend_0.ascendc.so
  71718489455018cb5e3b4a2ed77b4cb30aae6943a3ffc30ec36305418d0f8ae4  /tmp/r32_isolated_reloc_test/ops/lib64/nt_pack_patch_embed_ascend_1.ascendc.so
  7bc767bb176820a826149dd258c87aed9255c799d49977274f2ca8d6fb9837cc  /root/r32_ascend/install_ops_off_v2/lib64/libinfiniops.so
  518da465df1f1d70b4002dde2f8ca2bf1c23c4fa2179bf0610ebf874dd55614f  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/libnt_gelu_exact_ascend.so
  155678fc6cb42e22fdfc015948f0208a1bf71d080b9a8d0f1c445dd8c3bf2a04  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/libnt_gelu_tanh_ascend.so
  3deed613a4472ca52f37161ffe60f6f9fdbca451a252e4b4c48271d8569ccc40  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/libnt_layer_norm_ascend.so
  91b9bffa9711537f3ab53a94bf7c29aea61495478d0361eafc9f4b4f8b6d7318  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/libnt_pack_patch_embed_ascend.so
  b272ab7521a402e2cc23e85a9f563586c697c317c82b86cb772a98c928112b8b  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_gelu_exact_ascend_0.ascendc.so
  4f6da720b8fd93f15662a1cfed0f127bfcc30ec243bbe7fdf1586f81773a6676  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_gelu_exact_ascend_1.ascendc.so
  02830a015087888f4e79b22db524f108370ee635d343d7cf8d98c4e733c8d90b  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_gelu_tanh_ascend_0.ascendc.so
  979a445d4036873fd76794cb96d0195b639a07f50850863f3bf757545eea5930  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_gelu_tanh_ascend_1.ascendc.so
  a6c025ddcf88fd8dcb96186549f7a8960287950d238557ce303b974ba24eccce  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_layer_norm_ascend_0.ascendc.so
  386aad2a258ed37187de82b45fc42a59bf9ff133c6b0e56d2068081d3fde18ae  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_layer_norm_ascend_1.ascendc.so
  f449d07a0058211b713dbcf604a11b9fcc248dc45e5671bb1ec30c463b780ae9  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_pack_patch_embed_ascend_0.ascendc.so
  71718489455018cb5e3b4a2ed77b4cb30aae6943a3ffc30ec36305418d0f8ae4  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_pack_patch_embed_ascend_1.ascendc.so
  b53d9f7d516fe82aa6a463f066683731573040038e52cc1d85c16379c96690b1  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_gelu_exact_ascend_wrap.cpp
  60cf8f4f1304eb1f6b399687e2f5a19ab342324db1d34b4d711dce75484d7746  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_gelu_tanh_ascend_wrap.cpp
  383b125635968002b3616aa4d2f1bb76051ad25393def5f17179a1ba21461080  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_layer_norm_ascend_wrap.cpp
  e5e65a69eee568ec3892c9636301b9d1f113980bbdb0c72daff7073745ef246b  /root/r32_ascend/aot_ascend_3ops.hidden_reloc_check/nt_pack_patch_embed_ascend_wrap.cpp
  ```
