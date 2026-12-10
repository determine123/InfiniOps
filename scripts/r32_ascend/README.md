# R32 Ascend 910B2C · Pure NineToothed 3-Op Reproducible Build & Relocation Guide

This directory holds the experimental pure-NineToothed Ascend 910B2C operators for `Convolution` (6D Patch-Embed Pack + `Gemm` + optional `Add` + `Copy`), `LayerNorm`, and `Gelu` (`tanh` / `none`), together with reproducible AOT relocation and `OFF`/`ON` verification tooling.

> **Verification Scope Boundary**: Verified at the **operator Tier-1 level (`36/36 PASS`)** and the **isolated `InfiniOps` C++ shared-library / 3-op NPU execution level (`RELOC_ALL_3_OPS_CALL_PASS`)**. This branch does **not** claim `InfiniLM` Ascend end-to-end model execution (`N0`/`MMLU` pending missing model operators). Also note that `src/CMakeLists.txt` currently wires `INFINIOPS_ENABLE_NT_ASCEND_3OPS` for the C++ `infiniops` target; if building Python bindings via `GENERATE_PYTHON_BINDINGS=ON`, additional installation rules are needed to bundle `libnt_*_ascend.so` and `*.ascendc.so` into the Python extension directory.

---

## 1. Root Causes Fixed Beyond Baseline `d913c4b`

1. **`src/native/ascend/ops/convolution/kernel.h`** (`INFINIOPS_ENABLE_NT_ASCEND_3OPS=ON`):
   - Added `#include <memory>`, `"base/copy.h"`, and `"native/ascend/ops/{add,copy,gemm}/kernel.h"` so `Gemm`, `Add`, and `Copy` Ascend specializations are always visible in `operator_call_instantiations_0.cc` (prevents `-O2` inlining `DefaultConfig` with an empty `ActiveImplementations<Gemm, kAscend>` list).
   - Replaced single-argument sub-operator `Call(...)` invocations with `*active_handle` + `DefaultConfig(...)` stream/workspace forwarding.
2. **AOT Wrapper `aclrtStream nt_stream` Forwarding (`nt_*_ascend_wrap.cpp`)**:
   - Under `ninetoothed` (`ascendc` emitter with `ninetoothed_ascendc_native_bf16.patch`), generated `launch_nt_*_{0,1}` entrypoints append a trailing `aclrtStream nt_stream` (`void* nt_stream`) parameter.
   - `scripts/r32_ascend/fix_r32_relocatable_aot.sh` step `[1/4]` updates all four generated `nt_*_ascend_wrap.cpp` files to declare trailing `void* nt_stream` and forward `(void*)stream` instead of `(void)stream;`.
3. **AOT Shared-Library ELF Relocatability (`*.ascendc.so` + `libnt_*_ascend.so`)**:
   - Ensures each generated `*.ascendc.so` carries a filename-only `DT_SONAME`, recompiles `libnt_*_ascend.so` with `-Wl,-rpath,$ORIGIN`, and uses `patchelf --force-rpath --set-rpath '$ORIGIN'` + `patchelf --replace-needed` so `DT_NEEDED` references use `nt_*_ascend_{0,1}.ascendc.so` filenames rather than absolute build paths.

---

## 2. Reproducible Build & Verification Steps

### Prerequisites
- Ascend CANN (`9.0.0` verified with `bisheng dav-c220`), `cmake`, `ninja`, `patchelf`, `readelf`, `InfiniRT` (`WITH_ASCEND=ON`).
- NineToothed with `scripts/r32_ascend/ninetoothed_ascendc_native_bf16.patch` applied (`backend="ascendc"`, `platform="ascend-910b2c"`).

### Step A: Optional Tier-1 Operator Parity (`36/36`) & Generate AOT Artifacts
```bash
python3 scripts/r32_ascend/build_pack_patch_embed_ascend.py --verify
python3 scripts/r32_ascend/build_layer_norm_ascend.py --verify
python3 scripts/r32_ascend/build_gelu_ascend.py --verify

AOT_DIR=/path/to/aot_ascend_3ops
python3 scripts/r32_ascend/build_pack_patch_embed_ascend.py --out-dir "${AOT_DIR}" --backend ascendc --build-aot
python3 scripts/r32_ascend/build_layer_norm_ascend.py --out-dir "${AOT_DIR}" --backend ascendc --build-aot
python3 scripts/r32_ascend/build_gelu_ascend.py --out-dir "${AOT_DIR}" --backend ascendc --build-aot
```

### Step B: Patch Wrappers/ELF, Verify `OFF`/`ON` Clean Builds, and Run Isolated NPU Smoke
```bash
WORK_ROOT=/path/to/r32_work \
REPO_DIR="$(pwd)" \
AOT_DIR="${AOT_DIR}" \
INFINIRT_INSTALL=/path/to/install_infinirt \
bash scripts/r32_ascend/fix_r32_relocatable_aot.sh
```
This executes:
1. `[1/4]` & `[1b/4]`: Updates `nt_*_ascend_wrap.cpp` + ELF `DT_SONAME` / `DT_NEEDED` / `$ORIGIN` and ensures `src/native/ascend/ops/convolution/kernel.h` contains sub-op includes and `*active_handle` forwarding.
2. `[2/4]`: Clean `-DINFINIOPS_ENABLE_NT_ASCEND_3OPS=OFF` configure/build/install and verifies `nm -D libinfiniops.so` exports zero `launch_nt_` symbols.
3. `[3/4]`: Clean `-DINFINIOPS_ENABLE_NT_ASCEND_3OPS=ON -DINFINIOPS_NT_ASCEND_AOT_DIR="${AOT_DIR}"` configure/build/install and compares installed `libnt_*_ascend.so` with `AOT_DIR` via `cmp -s`.
4. `[4/4]`: Copies `install_ops_on_v2` to `/tmp/r32_isolated_reloc_test/ops`, renames original `AOT_DIR` to `aot_ascend_3ops.hidden_reloc_check`, verifies `env -i` `ldd` (zero references to `AOT_DIR`, zero `not found`) and `dlopen`, then compiles and executes `reloc_smoke` invoking Ascend `Gelu` (`tanh` / `none`), `LayerNorm` (with and without bias), and `Convolution` in both `BF16` and `FP16`.

See [`R32_RELOCATABLE_EVIDENCE.md`](./R32_RELOCATABLE_EVIDENCE.md) for the recorded build logs, isolated relocation checks, C++ execution results, and SHA-256 digests.
