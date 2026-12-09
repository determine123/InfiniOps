#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "acl/acl.h"
#include "base/layer_norm.h"
#include "data_type.h"
#include "native/ascend/common.h"
#include "native/ascend/runtime_.h"
#include "operator.h"

#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
#include "nt_layer_norm_ascend.h"
#endif

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float,
                       const Tensor out) {
#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
    const bool dtype_ok = (input.dtype() == DataType::kBFloat16 ||
                           input.dtype() == DataType::kFloat16) &&
                          input.dtype() == weight.dtype() &&
                          input.dtype() == out.dtype() &&
                          (!bias.has_value() || bias->dtype() == input.dtype());
    return dtype_ok && input.ndim() >= 1 && input.IsContiguous() &&
           out.IsContiguous() && weight.IsContiguous() &&
           (!bias.has_value() || bias->IsContiguous());
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)out;
    return false;
#endif
  }

  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out) {}

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
#ifdef INFINIOPS_ENABLE_NT_ASCEND_3OPS
    auto stream = reinterpret_cast<NineToothedStream>(
        Runtime<Device::Type::kAscend>::CurrentStream());
    const uint64_t d = static_cast<uint64_t>(input.shape().back());
    const uint64_t rows = static_cast<uint64_t>(input.numel()) / d;
    uint64_t shape3[3] = {1, rows, d};
    int64_t strides3[3] = {static_cast<int64_t>(rows * d),
                           static_cast<int64_t>(d), 1};
    uint64_t shape1[1] = {d};
    int64_t strides1[1] = {1};

    NineToothedTensor nt_x{const_cast<void*>(input.data()), shape3, strides3};
    NineToothedTensor nt_w{const_cast<void*>(weight.data()), shape1, strides1};
    NineToothedTensor nt_b{
        const_cast<void*>(bias.has_value() ? bias->data() : weight.data()),
        shape1, strides1};
    NineToothedTensor nt_o{out.data(), shape3, strides3};

    const double eps_d = static_cast<double>(eps);
    const double has_bias_d = bias.has_value() ? 1.0 : 0.0;
    const int dtype_id = (input.dtype() == DataType::kBFloat16) ? 9 : 8;
    const int status = launch_nt_layer_norm_ascend(
        stream, nt_x, nt_x, nt_w, nt_b, eps_d, has_bias_d, nt_o, dtype_id);
    if (status != 0) {
      throw std::runtime_error("NineToothed Ascend LayerNorm AOT launch failed");
    }
#else
    (void)input;
    (void)weight;
    (void)bias;
    (void)eps;
    (void)out;
    throw std::runtime_error(
        "Ascend LayerNorm requires -DINFINIOPS_ENABLE_NT_ASCEND_3OPS=ON");
#endif
  }
};

}  // namespace infini::ops

#endif
