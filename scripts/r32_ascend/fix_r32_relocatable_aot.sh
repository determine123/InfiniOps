#!/usr/bin/env bash
set -euo pipefail

# R32 Ascend relocation + OFF build verification helper for exp/r32-ascend-3ops.
# Requires: patchelf, readelf, ninja, cmake, and prebuilt AOT artifacts.

WORK_ROOT="${WORK_ROOT:-/root/r32_ascend}"
REPO_DIR="${REPO_DIR:-${WORK_ROOT}/InfiniOps}"
AOT_DIR="${AOT_DIR:-${WORK_ROOT}/aot_ascend_3ops}"
INFINIRT_INSTALL="${INFINIRT_INSTALL:-${WORK_ROOT}/install_infinirt}"
LOG_DIR="${LOG_DIR:-${WORK_ROOT}/logs_reloc_fix}"
mkdir -p "${LOG_DIR}"

echo "[1/4] Fixing wrap.cpp aclrtStream forwarding & patching ELF SONAME/RPATH on AOT .so in ${AOT_DIR}"
command -v patchelf >/dev/null || { echo "patchelf not found"; exit 1; }
rm -f "${LOG_DIR}/aot_elf_after.log" "${LOG_DIR}/wrap_recompile.log"

python3 - "${AOT_DIR}" <<'PYEOF'
import glob, os, re, sys

aot_dir = sys.argv[1]
for path in sorted(glob.glob(os.path.join(aot_dir, "nt_*_ascend_wrap.cpp"))):
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    lines = src.splitlines()
    out = []
    for line in lines:
        if re.match(r"^\s*int launch_nt_.*_[01]\(", line) and "nt_stream" not in line:
            line = re.sub(r"\);\s*$", ", void* nt_stream);", line)
        elif line.strip() == "(void)stream;":
            continue
        elif re.search(r"return launch_nt_.*_[01]\(", line) and "(void*)stream" not in line:
            line = re.sub(r"\);\s*$", ", (void*)stream);", line)
        out.append(line)
    patched = "\n".join(out) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(patched)
    print(f"WRAP_PATCHED: {os.path.basename(path)}")
PYEOF

for dev_so in "${AOT_DIR}"/*.ascendc.so; do
  base="$(basename "${dev_so}")"
  patchelf --set-soname "${base}" "${dev_so}"
done

(
  cd "${AOT_DIR}"
  for stem in pack_patch_embed layer_norm gelu_tanh gelu_exact; do
    g++ -std=c++17 -O2 -shared -fPIC "nt_${stem}_ascend_wrap.cpp" \
      -L. -Wl,-rpath,'$ORIGIN' \
      "nt_${stem}_ascend_0.ascendc.so" "nt_${stem}_ascend_1.ascendc.so" \
      -o "libnt_${stem}_ascend.so"
    echo "RECOMPILED: libnt_${stem}_ascend.so" | tee -a "${LOG_DIR}/wrap_recompile.log"
  done
)

for host_so in \
  "${AOT_DIR}/libnt_pack_patch_embed_ascend.so" \
  "${AOT_DIR}/libnt_layer_norm_ascend.so" \
  "${AOT_DIR}/libnt_gelu_tanh_ascend.so" \
  "${AOT_DIR}/libnt_gelu_exact_ascend.so"; do
  patchelf --force-rpath --set-rpath '$ORIGIN' "${host_so}"
  while IFS= read -r needed; do
    if [[ "${needed}" == /*".ascendc.so" ]]; then
      patchelf --replace-needed "${needed}" "$(basename "${needed}")" "${host_so}"
    fi
  done < <(patchelf --print-needed "${host_so}")
  echo "--- readelf ${host_so} ---" | tee -a "${LOG_DIR}/aot_elf_after.log"
  readelf -d "${host_so}" | tee -a "${LOG_DIR}/aot_elf_after.log"
done

echo "[1b/4] Patching InfiniOps convolution/kernel.h sub-op visibility & stream handle forwarding"
python3 - "${REPO_DIR}/src/native/ascend/ops/convolution/kernel.h" "${LOG_DIR}/convolution_kernel_h.patch" <<'PYEOF'
import difflib, os, sys

kpath, patch_out = sys.argv[1], sys.argv[2]
with open(kpath, "r", encoding="utf-8") as f:
    orig = f.read()

patched = orig
inc_target = '#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS\n#include "nt_pack_patch_embed_ascend.h"\n#endif'
inc_repl = (
    '#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS\n'
    '#include <memory>\n'
    '#include "base/copy.h"\n'
    '#include "native/ascend/ops/add/kernel.h"\n'
    '#include "native/ascend/ops/copy/kernel.h"\n'
    '#include "native/ascend/ops/gemm/kernel.h"\n'
    '#include "nt_pack_patch_embed_ascend.h"\n'
    '#endif'
)
if inc_target in patched and '"native/ascend/ops/gemm/kernel.h"' not in patched:
    patched = patched.replace(inc_target, inc_repl, 1)

call_target = (
    '    Gemm::Call(packed_t, weight_t, std::optional<Tensor>{}, std::optional<float>{1.0f}, std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, gemm_t);\n'
    '\n'
    '    // Optional bias broadcast add [M, C_out] + [1, C_out]\n'
    '    if (bias.has_value()) {\n'
    '      Tensor bias_2d(const_cast<void*>(bias->data()), std::vector<uint64_t>{1, C_out},\n'
    '                     bias->dtype(), bias->device(), std::vector<int64_t>{0, 1});\n'
    '      Add::Call(gemm_t, bias_2d, 1.0, gemm_t);\n'
    '    }\n'
    '\n'
    '    // Copy/transpose [B, Ho*Wo, C_out] -> out [B, C_out, Ho*Wo] via strided Copy\n'
    '    Tensor gemm_3d(gemm_buf, std::vector<uint64_t>{B, C_out, Ho * Wo},\n'
    '                   out.dtype(), out.device(),\n'
    '                   std::vector<int64_t>{static_cast<int64_t>(Ho * Wo * C_out), 1,\n'
    '                                        static_cast<int64_t>(C_out)});\n'
    '    Tensor out_3d(out.data(), std::vector<uint64_t>{B, C_out, Ho * Wo},\n'
    '                  out.dtype(), out.device(),\n'
    '                  std::vector<int64_t>{static_cast<int64_t>(C_out * Ho * Wo),\n'
    '                                       static_cast<int64_t>(Ho * Wo), 1});\n'
    '    Copy::Call(gemm_3d, true, out_3d);'
)
call_repl = (
    '    std::unique_ptr<Handle> fallback_handle;\n'
    '    const Handle* active_handle = handle_ptr_.get();\n'
    '    if (!active_handle) {\n'
    '      fallback_handle = std::make_unique<Handle>();\n'
    '      fallback_handle->set_stream(stream_);\n'
    '      fallback_handle->set_workspace(workspace_);\n'
    '      fallback_handle->set_workspace_size_in_bytes(workspace_size_in_bytes_);\n'
    '      active_handle = fallback_handle.get();\n'
    '    }\n'
    '    const Config gemm_cfg = Gemm::DefaultConfig(input.device().type());\n'
    '    Gemm::Call(*active_handle, gemm_cfg, packed_t, weight_t, std::optional<Tensor>{}, std::optional<float>{1.0f}, std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, gemm_t);\n'
    '\n'
    '    // Optional bias broadcast add [M, C_out] + [1, C_out]\n'
    '    if (bias.has_value()) {\n'
    '      Tensor bias_2d(const_cast<void*>(bias->data()), std::vector<uint64_t>{1, C_out},\n'
    '                     bias->dtype(), bias->device(), std::vector<int64_t>{0, 1});\n'
    '      const Config add_cfg = Add::DefaultConfig(input.device().type());\n'
    '      Add::Call(*active_handle, add_cfg, gemm_t, bias_2d, 1.0, gemm_t);\n'
    '    }\n'
    '\n'
    '    // Copy/transpose [B, Ho*Wo, C_out] -> out [B, C_out, Ho*Wo] via strided Copy\n'
    '    Tensor gemm_3d(gemm_buf, std::vector<uint64_t>{B, C_out, Ho * Wo},\n'
    '                   out.dtype(), out.device(),\n'
    '                   std::vector<int64_t>{static_cast<int64_t>(Ho * Wo * C_out), 1,\n'
    '                                        static_cast<int64_t>(C_out)});\n'
    '    Tensor out_3d(out.data(), std::vector<uint64_t>{B, C_out, Ho * Wo},\n'
    '                  out.dtype(), out.device(),\n'
    '                  std::vector<int64_t>{static_cast<int64_t>(C_out * Ho * Wo),\n'
    '                                       static_cast<int64_t>(Ho * Wo), 1});\n'
    '    const Config copy_cfg = Copy::DefaultConfig(input.device().type());\n'
    '    Copy::Call(*active_handle, copy_cfg, gemm_3d, true, out_3d);'
)
if call_target in patched and "active_handle" not in patched:
    patched = patched.replace(call_target, call_repl, 1)

if patched != orig:
    orig_bak = kpath + ".orig_aa08dd4"
    if not os.path.exists(orig_bak):
        with open(orig_bak, "w", encoding="utf-8") as f:
            f.write(orig)
    with open(kpath, "w", encoding="utf-8") as f:
        f.write(patched)
    print("CONVOLUTION_KERNEL_H_PATCHED")
else:
    print("CONVOLUTION_KERNEL_H_ALREADY_PATCHED")

orig_bak = kpath + ".orig_aa08dd4"
ref_text = open(orig_bak, "r", encoding="utf-8").read() if os.path.exists(orig_bak) else orig
diff = "".join(difflib.unified_diff(
    ref_text.splitlines(keepends=True),
    patched.splitlines(keepends=True),
    fromfile="a/src/native/ascend/ops/convolution/kernel.h",
    tofile="b/src/native/ascend/ops/convolution/kernel.h",
))
with open(patch_out, "w", encoding="utf-8") as f:
    f.write(diff)
PYEOF

echo "[2/4] Clean OFF build & install verification"
NLOHMANN_ARG=()
if [[ -d "${WORK_ROOT}/nlohmann_json/json-3.12.0" ]]; then
  NLOHMANN_ARG+=("-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=${WORK_ROOT}/nlohmann_json/json-3.12.0")
fi

cmake -S "${REPO_DIR}" -B "${WORK_ROOT}/build_ops_off_v2" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${WORK_ROOT}/install_ops_off_v2" \
  -DINFINI_RT_ROOT="${INFINIRT_INSTALL}" \
  -DWITH_CPU=ON -DWITH_ASCEND=ON -DBUILD_ASCEND_CUSTOM=OFF \
  -DINFINIOPS_ENABLE_NT_ASCEND_3OPS=OFF \
  "${NLOHMANN_ARG[@]}" | tee "${LOG_DIR}/off_cmake.log"
ninja -C "${WORK_ROOT}/build_ops_off_v2" | tee "${LOG_DIR}/off_build.log"
cmake --install "${WORK_ROOT}/build_ops_off_v2" | tee "${LOG_DIR}/off_install.log"
echo "OFF_BUILD_EXIT=0" | tee -a "${LOG_DIR}/off_build.log"
OFF_LIBSO="$(find "${WORK_ROOT}/install_ops_off_v2" -name 'libinfiniops.so' | head -n1)"
nm -D "${OFF_LIBSO}" | grep -E "launch_nt_" > "${LOG_DIR}/off_nm_check.log" || true
if [[ -s "${LOG_DIR}/off_nm_check.log" ]]; then
  echo "OFF_BUILD_LEAKED_NT_SYMBOLS"
  cat "${LOG_DIR}/off_nm_check.log"
  exit 1
fi
echo "OFF_NM_CLEAN_ZERO_NT_SYMBOLS (${OFF_LIBSO})" | tee -a "${LOG_DIR}/off_nm_check.log"

echo "[3/4] Clean ON build & install with patched AOT dir"
cmake -S "${REPO_DIR}" -B "${WORK_ROOT}/build_ops_on_v2" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${WORK_ROOT}/install_ops_on_v2" \
  -DINFINI_RT_ROOT="${INFINIRT_INSTALL}" \
  -DWITH_CPU=ON -DWITH_ASCEND=ON -DBUILD_ASCEND_CUSTOM=OFF \
  -DINFINIOPS_ENABLE_NT_ASCEND_3OPS=ON \
  -DINFINIOPS_NT_ASCEND_AOT_DIR="${AOT_DIR}" \
  "${NLOHMANN_ARG[@]}" | tee "${LOG_DIR}/on_cmake.log"
ninja -C "${WORK_ROOT}/build_ops_on_v2" | tee "${LOG_DIR}/on_build.log"
cmake --install "${WORK_ROOT}/build_ops_on_v2" | tee "${LOG_DIR}/on_install.log"
echo "ON_BUILD_EXIT=0" | tee -a "${LOG_DIR}/on_build.log"
ON_LIB_DIR="$(dirname "$(find "${WORK_ROOT}/install_ops_on_v2" -name 'libinfiniops.so' | head -n1)")"
for so_name in libnt_pack_patch_embed_ascend.so libnt_layer_norm_ascend.so libnt_gelu_tanh_ascend.so libnt_gelu_exact_ascend.so; do
  cmp -s "${AOT_DIR}/${so_name}" "${ON_LIB_DIR}/${so_name}" || {
    echo "ON_INSTALL_STALE_${so_name}"
    exit 1
  }
done
echo "ON_INSTALL_AOT_LIBS_VERIFIED (${ON_LIB_DIR})" | tee -a "${LOG_DIR}/on_install.log"

echo "[4/4] Isolated relocation test (hiding original AOT_DIR)"
ISOLATED="/tmp/r32_isolated_reloc_test"
rm -rf "${ISOLATED}" && mkdir -p "${ISOLATED}"
cp -a "${WORK_ROOT}/install_ops_on_v2" "${ISOLATED}/ops"
cp -a "${INFINIRT_INSTALL}" "${ISOLATED}/infinirt"

HIDDEN_AOT="${AOT_DIR}.hidden_reloc_check"
mv "${AOT_DIR}" "${HIDDEN_AOT}"
trap 'mv "${HIDDEN_AOT}" "${AOT_DIR}" 2>/dev/null || true' EXIT

LIBSO="$(find "${ISOLATED}/ops" -name 'libinfiniops.so' | head -n1)"
INF_LIB_DIR="$(dirname "${LIBSO}")"
RT_LIB_DIR="$(dirname "$(find "${ISOLATED}/infinirt" -name 'libinfinirt.so' | head -n1)")"

env -i PATH="$PATH" HOME="$HOME" \
  LD_LIBRARY_PATH="${RT_LIB_DIR}:${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}/lib64:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/driver/lib64/driver" \
  ldd "${LIBSO}" | tee "${LOG_DIR}/relocated_ldd.log"

if grep -qE "not found|${AOT_DIR}" "${LOG_DIR}/relocated_ldd.log"; then
  echo "RELOCATION_LDD_FAILED"
  exit 1
fi

env -i PATH="$PATH" HOME="$HOME" \
  LD_LIBRARY_PATH="${RT_LIB_DIR}:${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}/lib64:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/driver/lib64/driver" \
  python3 -c "import ctypes; ctypes.CDLL('${LIBSO}'); print('RELOCATED_DLOPEN_OK')" | tee "${LOG_DIR}/relocated_dlopen.log"

cat > "${ISOLATED}/reloc_smoke.cc" <<'CPPEOF'
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "base/convolution.h"
#include "base/gelu.h"
#include "base/layer_norm.h"
#include "config.h"
#include "data_type.h"
#include "device.h"
#include "handle.h"
#include "infini/ops.h"
#include "infini/rt/ascend/runtime_.h"
#include "tensor.h"

static uint16_t F32ToBF16(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>(u >> 16);
}
static float BF16ToF32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}
static float FP16ToF32(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t frac = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (frac == 0) u = sign;
    else {
      float v = std::ldexp(static_cast<float>(frac), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (frac << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}

int main() {
  std::cout << std::unitbuf;
  using namespace infini::ops;
  using RT = infini::rt::runtime::Runtime<Device::Type::kAscend>;
  if (RT::SetDevice(0) != RT::kSuccess) {
    throw std::runtime_error("SetDevice(0) failed");
  }
  RT::Stream stream = nullptr;
  if (RT::StreamCreate(&stream) != RT::kSuccess) {
    throw std::runtime_error("StreamCreate failed");
  }
  void* ws_ptr = nullptr;
  constexpr std::size_t ws_bytes = 16 * 1024 * 1024;
  if (RT::Malloc(&ws_ptr, ws_bytes) != RT::kSuccess) {
    throw std::runtime_error("Workspace Malloc failed");
  }
  Handle handle;
  handle.set_stream(stream);
  handle.set_workspace(ws_ptr);
  handle.set_workspace_size_in_bytes(ws_bytes);

  Device npu{Device::Type::kAscend, 0};
  Config cfg;

  // 1. Gelu tanh & exact on BF16 [2, 8]
  {
    std::vector<uint16_t> h_in(16), h_tanh(16, 0), h_exact(16, 0);
    for (int i = 0; i < 16; ++i) h_in[i] = F32ToBF16(0.25f * (i - 8));
    void *d_in = nullptr, *d_tanh = nullptr, *d_exact = nullptr;
    RT::Malloc(&d_in, 32);
    RT::Malloc(&d_tanh, 32);
    RT::Malloc(&d_exact, 32);
    RT::Memcpy(d_in, h_in.data(), 32, RT::kMemcpyHostToDevice);
    Tensor t_in{d_in, {2, 8}, DataType::kBFloat16, npu, {8, 1}};
    Tensor t_tanh{d_tanh, {2, 8}, DataType::kBFloat16, npu, {8, 1}};
    Tensor t_exact{d_exact, {2, 8}, DataType::kBFloat16, npu, {8, 1}};
    Gelu::Call(handle, cfg, t_in, std::string("tanh"), t_tanh);
    Gelu::Call(handle, cfg, t_in, std::string("none"), t_exact);
    RT::StreamSynchronize(stream);
    RT::Memcpy(h_tanh.data(), d_tanh, 32, RT::kMemcpyDeviceToHost);
    RT::Memcpy(h_exact.data(), d_exact, 32, RT::kMemcpyDeviceToHost);
    float max_err_tanh = 0.0f, max_err_exact = 0.0f;
    for (int i = 0; i < 16; ++i) {
      float x = BF16ToF32(h_in[i]);
      float ref_exact = 0.5f * x * (1.0f + std::erff(x / std::sqrt(2.0f)));
      float inner = std::sqrt(2.0f / 3.14159265f) * (x + 0.044715f * x * x * x);
      float ref_tanh = 0.5f * x * (1.0f + std::tanh(inner));
      max_err_tanh = std::max(max_err_tanh, std::abs(BF16ToF32(h_tanh[i]) - ref_tanh));
      max_err_exact = std::max(max_err_exact, std::abs(BF16ToF32(h_exact[i]) - ref_exact));
    }
    RT::Free(d_in); RT::Free(d_tanh); RT::Free(d_exact);
    std::cout << "RELOC_CALL_GELU_OK max_err_tanh=" << max_err_tanh
              << " max_err_exact=" << max_err_exact << "\n";
    if (max_err_tanh > 0.02f || max_err_exact > 0.02f) return 2;
  }

  // 2. LayerNorm on BF16 [2, 128]
  {
    std::vector<uint16_t> h_x(256), h_w(128, F32ToBF16(1.0f)), h_b(128, F32ToBF16(0.5f)), h_o(256, 0);
    for (int i = 0; i < 256; ++i) h_x[i] = F32ToBF16((i % 128) * 0.01f);
    void *d_x = nullptr, *d_w = nullptr, *d_b = nullptr, *d_o = nullptr;
    RT::Malloc(&d_x, 512); RT::Malloc(&d_w, 256); RT::Malloc(&d_b, 256); RT::Malloc(&d_o, 512);
    RT::Memcpy(d_x, h_x.data(), 512, RT::kMemcpyHostToDevice);
    RT::Memcpy(d_w, h_w.data(), 256, RT::kMemcpyHostToDevice);
    RT::Memcpy(d_b, h_b.data(), 256, RT::kMemcpyHostToDevice);
    Tensor tx{d_x, {2, 128}, DataType::kBFloat16, npu, {128, 1}};
    Tensor tw{d_w, {128}, DataType::kBFloat16, npu, {1}};
    Tensor tb{d_b, {128}, DataType::kBFloat16, npu, {1}};
    Tensor to{d_o, {2, 128}, DataType::kBFloat16, npu, {128, 1}};
    LayerNorm::Call(handle, cfg, tx, tw, std::optional<Tensor>{tb}, 1e-5f, to);
    RT::StreamSynchronize(stream);
    RT::Memcpy(h_o.data(), d_o, 512, RT::kMemcpyDeviceToHost);
    float mean_out = 0.0f;
    for (int i = 0; i < 128; ++i) mean_out += BF16ToF32(h_o[i]);
    mean_out /= 128.0f;
    RT::Free(d_x); RT::Free(d_w); RT::Free(d_b); RT::Free(d_o);
    std::cout << "RELOC_CALL_LAYERNORM_OK mean_out=" << mean_out << " (expected ~0.5)\n";
    if (std::abs(mean_out - 0.5f) > 0.02f) return 3;
  }

  // 3. Convolution 6D Pack+GEMM on BF16 [1, 3, 14, 14] * [16, 3, 14, 14] -> [1, 16, 1, 1]
  {
    const int in_n = 1 * 3 * 14 * 14;
    const int w_n = 16 * 3 * 14 * 14;
    std::vector<uint16_t> h_x(in_n, F32ToBF16(1.0f)), h_w(w_n, F32ToBF16(0.25f)), h_o(16, 0);
    void *d_x = nullptr, *d_w = nullptr, *d_o = nullptr;
    RT::Malloc(&d_x, in_n * 2); RT::Malloc(&d_w, w_n * 2); RT::Malloc(&d_o, 32);
    RT::Memcpy(d_x, h_x.data(), in_n * 2, RT::kMemcpyHostToDevice);
    RT::Memcpy(d_w, h_w.data(), w_n * 2, RT::kMemcpyHostToDevice);
    Tensor tx{d_x, {1, 3, 14, 14}, DataType::kBFloat16, npu, {588, 196, 14, 1}};
    Tensor tw{d_w, {16, 3, 14, 14}, DataType::kBFloat16, npu, {588, 196, 14, 1}};
    Tensor to{d_o, {1, 16, 1, 1}, DataType::kBFloat16, npu, {16, 1, 1, 1}};
    Convolution::Call(handle, cfg, tx, tw, std::optional<Tensor>{std::nullopt},
                      std::vector<int64_t>{14, 14}, std::vector<int64_t>{0, 0},
                      std::vector<int64_t>{1, 1}, false,
                      std::vector<int64_t>{0, 0}, static_cast<int64_t>(1), to);
    RT::StreamSynchronize(stream);
    RT::Memcpy(h_o.data(), d_o, 32, RT::kMemcpyDeviceToHost);
    float v0 = BF16ToF32(h_o[0]);  // 3*14*14 * 0.25 = 147.0
    RT::Free(d_x); RT::Free(d_w); RT::Free(d_o);
    std::cout << "RELOC_CALL_CONV2D_OK out[0]=" << v0 << " (expected 147.0)\n";
    if (std::abs(v0 - 147.0f) > 2.0f) return 4;
  }

  // 4. Quick FP16 (_1 kernels) sanity check for Gelu + LayerNorm(no bias) + Convolution
  {
    void *d_x = nullptr, *d_o = nullptr, *d_w = nullptr;
    // Gelu FP16 [4] with x = 1.0 (0x3C00)
    std::vector<uint16_t> h_in(4, 0x3C00u), h_out(4, 0);
    RT::Malloc(&d_x, 8); RT::Malloc(&d_o, 8);
    RT::Memcpy(d_x, h_in.data(), 8, RT::kMemcpyHostToDevice);
    Tensor tx{d_x, {4}, DataType::kFloat16, npu, {1}};
    Tensor to{d_o, {4}, DataType::kFloat16, npu, {1}};
    Gelu::Call(handle, cfg, tx, std::string("tanh"), to);
    RT::StreamSynchronize(stream);
    RT::Memcpy(h_out.data(), d_o, 8, RT::kMemcpyDeviceToHost);
    float g1 = FP16ToF32(h_out[0]);
    if (std::abs(g1 - 0.84119f) > 0.02f) return 5;
    RT::Free(d_x); RT::Free(d_o);

    // LayerNorm FP16 without bias [2, 128]
    std::vector<uint16_t> h_lx(256, 0x3C00u), h_lw(128, 0x3C00u), h_lo(256, 0);
    RT::Malloc(&d_x, 512); RT::Malloc(&d_w, 256); RT::Malloc(&d_o, 512);
    RT::Memcpy(d_x, h_lx.data(), 512, RT::kMemcpyHostToDevice);
    RT::Memcpy(d_w, h_lw.data(), 256, RT::kMemcpyHostToDevice);
    Tensor tlx{d_x, {2, 128}, DataType::kFloat16, npu, {128, 1}};
    Tensor tlw{d_w, {128}, DataType::kFloat16, npu, {1}};
    Tensor tlo{d_o, {2, 128}, DataType::kFloat16, npu, {128, 1}};
    LayerNorm::Call(handle, cfg, tlx, tlw, std::optional<Tensor>{std::nullopt}, 1e-5f, tlo);
    RT::StreamSynchronize(stream);
    RT::Memcpy(h_lo.data(), d_o, 512, RT::kMemcpyDeviceToHost);
    float ln0 = FP16ToF32(h_lo[0]);
    if (std::abs(ln0) > 0.02f) return 6;
    RT::Free(d_x); RT::Free(d_w); RT::Free(d_o);

    // Convolution FP16 [1, 3, 14, 14] * [16, 3, 14, 14] (x=1.0, w=0.25 -> 147.0)
    const int in_n = 1 * 3 * 14 * 14, w_n = 16 * 3 * 14 * 14;
    std::vector<uint16_t> h_cx(in_n, 0x3C00u), h_cw(w_n, 0x3400u), h_co(16, 0);
    RT::Malloc(&d_x, in_n * 2); RT::Malloc(&d_w, w_n * 2); RT::Malloc(&d_o, 32);
    RT::Memcpy(d_x, h_cx.data(), in_n * 2, RT::kMemcpyHostToDevice);
    RT::Memcpy(d_w, h_cw.data(), w_n * 2, RT::kMemcpyHostToDevice);
    Tensor tcx{d_x, {1, 3, 14, 14}, DataType::kFloat16, npu, {588, 196, 14, 1}};
    Tensor tcw{d_w, {16, 3, 14, 14}, DataType::kFloat16, npu, {588, 196, 14, 1}};
    Tensor tco{d_o, {1, 16, 1, 1}, DataType::kFloat16, npu, {16, 1, 1, 1}};
    Convolution::Call(handle, cfg, tcx, tcw, std::optional<Tensor>{std::nullopt},
                      std::vector<int64_t>{14, 14}, std::vector<int64_t>{0, 0},
                      std::vector<int64_t>{1, 1}, false,
                      std::vector<int64_t>{0, 0}, static_cast<int64_t>(1), tco);
    RT::StreamSynchronize(stream);
    RT::Memcpy(h_co.data(), d_o, 32, RT::kMemcpyDeviceToHost);
    float cv0 = FP16ToF32(h_co[0]);
    RT::Free(d_x); RT::Free(d_w); RT::Free(d_o);
    std::cout << "RELOC_CALL_FP16_ALL3_OK gelu=" << g1 << " ln0=" << ln0 << " conv0=" << cv0 << "\n";
    if (std::abs(cv0 - 147.0f) > 2.0f) return 7;
  }

  RT::Free(ws_ptr);
  RT::StreamDestroy(stream);
  std::cout << "RELOC_ALL_3_OPS_CALL_PASS\n";
  return 0;
}
CPPEOF

ASCEND_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}"
ASCEND_ACL_H="$(find "${ASCEND_ROOT}" -maxdepth 4 -path '*/include/acl/acl.h' | head -n1)"
ASCEND_INC="$(dirname "$(dirname "${ASCEND_ACL_H}")")"
ASCEND_LIB="${ASCEND_ROOT}/lib64"
g++ -std=c++20 -O2 "${ISOLATED}/reloc_smoke.cc" \
  -I"${ISOLATED}/ops/include" \
  -I"${ISOLATED}/infinirt/include" \
  -I"${ASCEND_INC}" \
  -L"${INF_LIB_DIR}" -L"${RT_LIB_DIR}" -L"${ASCEND_LIB}" \
  -Wl,-rpath,"${INF_LIB_DIR}:${RT_LIB_DIR}" \
  -linfiniops -linfinirt -lascendcl \
  -o "${ISOLATED}/reloc_smoke"

env -i PATH="$PATH" HOME="$HOME" \
  LD_LIBRARY_PATH="${RT_LIB_DIR}:${ASCEND_ROOT}/lib64:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/driver/lib64/driver" \
  ldd "${ISOLATED}/reloc_smoke" | tee "${LOG_DIR}/reloc_smoke_ldd.log"

if grep -q "${AOT_DIR}" "${LOG_DIR}/reloc_smoke_ldd.log"; then
  echo "RELOC_SMOKE_LDD_LEAKED_AOT_DIR"
  exit 1
fi

env -i PATH="$PATH" HOME="$HOME" \
  ASCEND_HOME_PATH="${ASCEND_ROOT}" \
  ASCEND_OPP_PATH="${ASCEND_OPP_PATH:-${ASCEND_ROOT}/opp}" \
  ASCEND_AICPU_PATH="${ASCEND_AICPU_PATH:-${ASCEND_ROOT}}" \
  ATB_HOME_PATH="${ATB_HOME_PATH:-/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1}" \
  LD_LIBRARY_PATH="${RT_LIB_DIR}:${ASCEND_ROOT}/lib64:${ASCEND_ROOT}/lib64/plugin/opskernel:${ASCEND_ROOT}/lib64/plugin/nnengine:${ASCEND_ROOT}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:/usr/local/Ascend/driver/lib64/driver" \
  "${ISOLATED}/reloc_smoke" | tee "${LOG_DIR}/reloc_smoke_run.log"

sha256sum "${INF_LIB_DIR}"/*.so "${OFF_LIBSO}" "${HIDDEN_AOT}"/*.so "${HIDDEN_AOT}"/*_wrap.cpp > "${LOG_DIR}/sha256sums_v2.log"

echo "ALL_R32_RELOC_AND_OFF_CHECKS_PASS"
