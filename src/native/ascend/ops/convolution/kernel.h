#ifndef INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_
#define INFINI_OPS_ASCEND_CONVOLUTION_KERNEL_H_

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "base/add.h"
#include "base/convolution.h"
#include "base/gemm.h"
#include "data_type.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/runtime_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
#include <memory>
#include "base/copy.h"
#include "native/ascend/ops/add/kernel.h"
#include "native/ascend/ops/copy/kernel.h"
#include "native/ascend/ops/gemm/kernel.h"
#include "nt_pack_patch_embed_ascend.h"
#endif

namespace infini::ops {

template <>
class Operator<Convolution, Device::Type::kAscend> : public Convolution {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       std::optional<Tensor> bias,
                       const std::vector<int64_t> stride,
                       const std::vector<int64_t> padding,
                       const std::vector<int64_t> dilation,
                       const bool transposed,
                       const std::vector<int64_t> output_padding,
                       const int64_t groups, const Tensor out) {
#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
    if (transposed || groups != 1 || input.ndim() != 4 || weight.ndim() != 4 ||
        out.ndim() != 4) {
      return false;
    }
    const bool dtype_ok = (input.dtype() == DataType::kBFloat16 ||
                           input.dtype() == DataType::kFloat16) &&
                          input.dtype() == weight.dtype() &&
                          input.dtype() == out.dtype() &&
                          (!bias.has_value() || bias->dtype() == input.dtype());
    const bool patch_embed_ok =
        stride.size() == 2 && padding.size() == 2 && dilation.size() == 2 &&
        output_padding.size() == 2 && stride[0] == weight.shape()[2] &&
        stride[1] == weight.shape()[3] && padding[0] == 0 && padding[1] == 0 &&
        dilation[0] == 1 && dilation[1] == 1 && output_padding[0] == 0 &&
        output_padding[1] == 0 && weight.shape()[1] == 3 &&
        weight.shape()[2] == 14 && weight.shape()[3] == 14;
    return dtype_ok && patch_embed_ok && input.IsContiguous() &&
           weight.IsContiguous() && out.IsContiguous();
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)stride;
    (void)padding;
    (void)dilation;
    (void)transposed;
    (void)output_padding;
    (void)groups;
    (void)out;
    return false;
#endif
  }

  Operator(const Tensor input, const Tensor weight, std::optional<Tensor> bias,
           const std::vector<int64_t> stride,
           const std::vector<int64_t> padding,
           const std::vector<int64_t> dilation, const bool transposed,
           const std::vector<int64_t> output_padding, const int64_t groups,
           Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed,
                    output_padding, groups, out) {}

  void operator()(const Tensor input, const Tensor weight,
                  std::optional<Tensor> bias,
                  const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  const std::vector<int64_t> dilation, const bool transposed,
                  const std::vector<int64_t> output_padding,
                  const int64_t groups, Tensor out) const override {
#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
    (void)stride;
    (void)padding;
    (void)dilation;
    (void)transposed;
    (void)output_padding;
    (void)groups;
    auto acl_stream = static_cast<aclrtStream>(stream_);
    auto nt_stream = reinterpret_cast<NineToothedStream>(acl_stream);

    const uint64_t B = static_cast<uint64_t>(input.shape()[0]);
    const uint64_t C_in = static_cast<uint64_t>(input.shape()[1]);
    const uint64_t H = static_cast<uint64_t>(input.shape()[2]);
    const uint64_t W = static_cast<uint64_t>(input.shape()[3]);
    const uint64_t C_out = static_cast<uint64_t>(weight.shape()[0]);
    const uint64_t kH = static_cast<uint64_t>(weight.shape()[2]);
    const uint64_t kW = static_cast<uint64_t>(weight.shape()[3]);
    const uint64_t Ho = H / kH;
    const uint64_t Wo = W / kW;
    const uint64_t K = C_in * kH * kW;
    const uint64_t M = B * Ho * Wo;

    // 1. Allocate packed scratch buffer [B, Ho, Wo, C_in, kH, kW]
    const size_t elem_size = kDataTypeToSize.at(input.dtype());
    void* packed_buf = nullptr;
    ascend::CheckAcl(
        aclrtMalloc(&packed_buf, M * K * elem_size, ACL_MEM_MALLOC_NORMAL_ONLY),
        "Ascend Convolution NineToothed 6D Pack buffer malloc");

    // 2. Pure NineToothed 6D Patch-Embed Pack
    const auto& s = input.strides();
    uint64_t shape6[6] = {B, Ho, Wo, C_in, kH, kW};
    int64_t src_strides6[6] = {s[0], static_cast<int64_t>(kH) * s[2],
                               static_cast<int64_t>(kW) * s[3], s[1], s[2],
                               s[3]};
    int64_t dst_strides6[6] = {
        static_cast<int64_t>(Ho * Wo * K), static_cast<int64_t>(Wo * K),
        static_cast<int64_t>(K), static_cast<int64_t>(kH * kW),
        static_cast<int64_t>(kW), 1};
    NineToothedTensor nt_src{const_cast<void*>(input.data()), shape6,
                             src_strides6};
    NineToothedTensor nt_dst{packed_buf, shape6, dst_strides6};
    const int dtype_id = (input.dtype() == DataType::kBFloat16) ? 9 : 8;
    const int status =
        launch_nt_pack_patch_embed_ascend(nt_stream, nt_src, nt_dst, dtype_id);
    if (status != 0) {
      aclrtFree(packed_buf);
      throw std::runtime_error(
          "NineToothed Ascend 6D Pack AOT launch failed");
    }

    // 3. NPU Cube GEMM: packed [M, K] @ weight^T [K, C_out] -> out_tmp [M, C_out]
    //    Then permute / write NCHW [B, C_out, Ho, Wo] + bias via InfiniOps Gemm/Add
    void* gemm_buf = nullptr;
    ascend::CheckAcl(
        aclrtMalloc(&gemm_buf, M * C_out * elem_size, ACL_MEM_MALLOC_NORMAL_ONLY),
        "Ascend Convolution GEMM buffer malloc");

    Tensor packed_t(packed_buf, std::vector<uint64_t>{M, K}, input.dtype(),
                    input.device(), std::vector<int64_t>{static_cast<int64_t>(K), 1});
    Tensor weight_t(const_cast<void*>(weight.data()), std::vector<uint64_t>{K, C_out},
                    weight.dtype(), weight.device(),
                    std::vector<int64_t>{1, static_cast<int64_t>(K)});
    Tensor gemm_t(gemm_buf, std::vector<uint64_t>{M, C_out}, out.dtype(),
                  out.device(), std::vector<int64_t>{static_cast<int64_t>(C_out), 1});
    std::unique_ptr<Handle> fallback_handle;
    const Handle* active_handle = handle_ptr_.get();
    if (!active_handle) {
      fallback_handle = std::make_unique<Handle>();
      fallback_handle->set_stream(stream_);
      fallback_handle->set_workspace(workspace_);
      fallback_handle->set_workspace_size_in_bytes(workspace_size_in_bytes_);
      active_handle = fallback_handle.get();
    }
    const Config gemm_cfg = Gemm::DefaultConfig(input.device().type());
    Gemm::Call(*active_handle, gemm_cfg, packed_t, weight_t, std::optional<Tensor>{}, std::optional<float>{1.0f}, std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, gemm_t);

    // Optional bias broadcast add [M, C_out] + [1, C_out]
    if (bias.has_value()) {
      Tensor bias_2d(const_cast<void*>(bias->data()), std::vector<uint64_t>{1, C_out},
                     bias->dtype(), bias->device(), std::vector<int64_t>{0, 1});
      const Config add_cfg = Add::DefaultConfig(input.device().type());
      Add::Call(*active_handle, add_cfg, gemm_t, bias_2d, 1.0, gemm_t);
    }

    // Copy/transpose [B, Ho*Wo, C_out] -> out [B, C_out, Ho*Wo] via strided Copy
    Tensor gemm_3d(gemm_buf, std::vector<uint64_t>{B, C_out, Ho * Wo},
                   out.dtype(), out.device(),
                   std::vector<int64_t>{static_cast<int64_t>(Ho * Wo * C_out), 1,
                                        static_cast<int64_t>(C_out)});
    Tensor out_3d(out.data(), std::vector<uint64_t>{B, C_out, Ho * Wo},
                  out.dtype(), out.device(),
                  std::vector<int64_t>{static_cast<int64_t>(C_out * Ho * Wo),
                                       static_cast<int64_t>(Ho * Wo), 1});
    const Config copy_cfg = Copy::DefaultConfig(input.device().type());
    Copy::Call(*active_handle, copy_cfg, gemm_3d, true, out_3d);

    ascend::CheckAcl(aclrtSynchronizeStream(acl_stream),
                     "Ascend Convolution scratch sync");
    aclrtFree(gemm_buf);
    aclrtFree(packed_buf);
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)stride;
    (void)padding;
    (void)dilation;
    (void)transposed;
    (void)output_padding;
    (void)groups;
    (void)out;
    throw std::runtime_error(
        "Ascend Convolution requires -DINFINIOPS_ENABLE_NT_ASCEND_3OPS=ON");
#endif
  }
};

}  // namespace infini::ops

#endif
