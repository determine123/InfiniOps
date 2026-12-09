#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include <cstdint>
#include <stdexcept>
#include <string>

#include "acl/acl.h"
#include "base/gelu.h"
#include "data_type.h"
#include "native/ascend/common.h"
#include "native/ascend/runtime_.h"
#include "operator.h"

#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
#include "nt_gelu_exact_ascend.h"
#include "nt_gelu_tanh_ascend.h"
#endif

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  static bool supports(const Tensor input, const std::string approximate,
                       const Tensor out) {
#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
    const bool dtype_ok = (input.dtype() == DataType::kBFloat16 ||
                           input.dtype() == DataType::kFloat16) &&
                          input.dtype() == out.dtype();
    const bool approx_ok = (approximate == "tanh" || approximate == "none");
    return dtype_ok && approx_ok && input.IsContiguous() && out.IsContiguous();
#else
    (void)input;
    (void)approximate;
    (void)out;
    return false;
#endif
  }

  Operator(const Tensor input, const std::string approximate, Tensor out)
      : Gelu(input, approximate, out) {}

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
    auto stream =
        reinterpret_cast<NineToothedStream>(Runtime<Device::Type::kAscend>::CurrentStream());
    uint64_t shape[1] = {static_cast<uint64_t>(out.numel())};
    int64_t strides[1] = {1};
    NineToothedTensor nt_x{const_cast<void*>(input.data()), shape, strides};
    NineToothedTensor nt_o{out.data(), shape, strides};
    const int dtype_id = (input.dtype() == DataType::kBFloat16) ? 9 : 8;
    int status = 0;
    if (approximate == "tanh") {
      status = launch_nt_gelu_tanh_ascend(stream, nt_x, nt_o, dtype_id);
    } else {
      status = launch_nt_gelu_exact_ascend(stream, nt_x, nt_o, dtype_id);
    }
    if (status != 0) {
      throw std::runtime_error("NineToothed Ascend Gelu AOT launch failed");
    }
#else
    (void)input;
    (void)approximate;
    (void)out;
    throw std::runtime_error(
        "Ascend Gelu requires -DINFINIOPS_ENABLE_NT_ASCEND_3OPS=ON");
#endif
  }
};

}  // namespace infini::ops

#endif
