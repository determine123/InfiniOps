#ifndef INFINI_OPS_CUDA_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_LAYER_NORM_KERNEL_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "base/layer_norm.h"
#include "data_type.h"
#include "native/cuda/caster.cuh"
#include "native/cuda/ops/layer_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"
#include "tensor.h"
#ifdef INFINIOPS_ENABLE_NT_LAYERNORM_R23
#include "nt_layer_norm_r23b.h"
#endif

namespace infini::ops {
namespace cuda_layer_norm_detail {

inline bool SpanBytes(const Tensor tensor, std::size_t* bytes) {
  if (tensor.shape().size() != tensor.strides().size() ||
      !tensor.element_size()) {
    return false;
  }
  for (auto dim : tensor.shape()) {
    if (!dim) {
      *bytes = 0;
      return true;
    }
  }

  std::size_t last = 0;
  for (std::size_t i = 0; i < tensor.ndim(); ++i) {
    if (tensor.strides()[i] < 0) return false;
    const auto stride = static_cast<std::size_t>(tensor.strides()[i]);
    const auto extent = tensor.shape()[i] - 1;
    if (extent &&
        stride > (std::numeric_limits<std::size_t>::max() - last) / extent) {
      return false;
    }
    last += extent * stride;
  }
  if (last == std::numeric_limits<std::size_t>::max() ||
      last + 1 >
          std::numeric_limits<std::size_t>::max() / tensor.element_size()) {
    return false;
  }
  *bytes = (last + 1) * tensor.element_size();
  return !*bytes || tensor.data();
}

inline bool NonOverlappingOutput(const Tensor out) {
  if (out.shape().size() != out.strides().size()) return false;
  if (out.HasBroadcastDim()) return false;
  for (auto dim : out.shape()) {
    if (!dim) return true;
  }

  std::vector<std::pair<std::size_t, std::size_t>> dimensions;
  for (std::size_t i = 0; i < out.ndim(); ++i) {
    if (out.strides()[i] < 0) return false;
    if (out.shape()[i] > 1) {
      dimensions.emplace_back(static_cast<std::size_t>(out.strides()[i]),
                              out.shape()[i]);
    }
  }
  std::sort(dimensions.begin(), dimensions.end());

  std::size_t span = 1;
  for (const auto& [stride, extent] : dimensions) {
    if (stride < span ||
        extent - 1 >
            (std::numeric_limits<std::size_t>::max() - span) / stride) {
      return false;
    }
    span += (extent - 1) * stride;
  }
  return true;
}

inline bool Overlaps(const Tensor a, std::size_t a_bytes, const Tensor b,
                     std::size_t b_bytes) {
  if (!a_bytes || !b_bytes) return false;
  const auto lhs = reinterpret_cast<std::uintptr_t>(a.data());
  const auto rhs = reinterpret_cast<std::uintptr_t>(b.data());
  return lhs <= rhs ? rhs - lhs < a_bytes : lhs - rhs < b_bytes;
}

}  // namespace cuda_layer_norm_detail

template <typename Backend>
class CudaLayerNorm : public LayerNorm {
 public:
  static bool supports(const Tensor input, const Tensor weight,
                       const std::optional<Tensor> bias, float, Tensor out) {
    using namespace cuda_layer_norm_detail;
    const auto rank = input.shape().size();
    if (input.device().type() != Backend::kDeviceType ||
        input.device() != weight.device() || input.device() != out.device() ||
        (bias && input.device() != bias->device()) || rank < 1 || rank > 8 ||
        rank != input.strides().size() || rank != out.strides().size() ||
        out.shape() != input.shape() || weight.shape().size() != 1 ||
        weight.strides().size() != 1 ||
        (bias && (bias->shape().size() != 1 || bias->strides().size() != 1)) ||
        input.shape()[rank - 1] == 0 ||
        weight.shape()[0] != input.shape()[rank - 1] ||
        (bias && bias->shape()[0] != input.shape()[rank - 1]) ||
        input.dtype() != weight.dtype() || input.dtype() != out.dtype() ||
        (bias && bias->dtype() != input.dtype()) ||
        (input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32) ||
        !NonOverlappingOutput(out)) {
      return false;
    }

    int current = -1;
    if (Backend::GetDevice(&current) != Backend::kSuccess ||
        current != input.device().index()) {
      return false;
    }

    std::size_t rows = 1;
    for (std::size_t i = 0; i + 1 < rank; ++i) {
      if (input.shape()[i] &&
          rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) /
                     input.shape()[i]) {
        return false;
      }
      rows *= input.shape()[i];
    }
    if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        input.shape()[rank - 1] >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        weight.strides()[0] < 0 || (bias && bias->strides()[0] < 0)) {
      return false;
    }

    std::size_t input_bytes = 0;
    std::size_t weight_bytes = 0;
    std::size_t out_bytes = 0;
    std::size_t bias_bytes = 0;
    if (!SpanBytes(input, &input_bytes) || !SpanBytes(weight, &weight_bytes) ||
        !SpanBytes(out, &out_bytes) ||
        (bias && !SpanBytes(*bias, &bias_bytes))) {
      return false;
    }

    const auto width = input.element_size();
    if ((input_bytes &&
         reinterpret_cast<std::uintptr_t>(input.data()) % width) ||
        (weight_bytes &&
         reinterpret_cast<std::uintptr_t>(weight.data()) % width) ||
        (out_bytes && reinterpret_cast<std::uintptr_t>(out.data()) % width) ||
        (bias_bytes &&
         reinterpret_cast<std::uintptr_t>(bias->data()) % width)) {
      return false;
    }

    const bool exact_inplace = input.data() == out.data() &&
                               input.strides() == out.strides() &&
                               NonOverlappingOutput(input);
    return !Overlaps(out, out_bytes, weight, weight_bytes) &&
           (!bias || !Overlaps(out, out_bytes, *bias, bias_bytes)) &&
           (!Overlaps(out, out_bytes, input, input_bytes) || exact_inplace);
  }

  CudaLayerNorm(const Tensor input, const Tensor weight,
                const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(checked(input, weight, bias, eps, out), weight, bias, eps,
                  out) {
    using namespace cuda_layer_norm_detail;
    SpanBytes(input, &input_bytes_);
    SpanBytes(weight, &weight_bytes_);
    SpanBytes(out, &out_bytes_);
    if (bias) SpanBytes(*bias, &bias_bytes_);
    exact_inplace_layout_ = input_meta_.strides() == out_meta_.strides();

    layout_.rank = static_cast<unsigned>(input.ndim());
    layout_.dim = input.size(-1);
    layout_.weight_stride = static_cast<std::size_t>(weight.stride(0));
    layout_.bias_stride = bias ? static_cast<std::size_t>(bias->stride(0)) : 0;
    for (std::size_t i = 0; i < input.ndim(); ++i) {
      layout_.shape[i] = input.shape()[i];
      layout_.input_strides[i] = static_cast<std::size_t>(input.strides()[i]);
      layout_.out_strides[i] = static_cast<std::size_t>(out.strides()[i]);
      if (i + 1 < input.ndim()) rows_ *= input.shape()[i];
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    using namespace cuda_layer_norm_detail;
    if (!std::equal_to<Tensor>{}(input, input_meta_) ||
        !std::equal_to<Tensor>{}(weight, weight_meta_) ||
        !std::equal_to<Tensor>{}(out, out_meta_) ||
        bias.has_value() != bias_meta_.has_value() ||
        (bias && !std::equal_to<Tensor>{}(*bias, *bias_meta_)) ||
        bits(eps) != bits(eps_)) {
      throw std::invalid_argument(
          "CUDA LayerNorm call metadata or alias changed after Make");
    }

    int current = -1;
    if (Backend::GetDevice(&current) != Backend::kSuccess ||
        current != device_.index() ||
        Overlaps(out, out_bytes_, weight, weight_bytes_) ||
        (bias && Overlaps(out, out_bytes_, *bias, bias_bytes_)) ||
        (Overlaps(out, out_bytes_, input, input_bytes_) &&
         !(input.data() == out.data() && exact_inplace_layout_))) {
      throw std::invalid_argument(
          "CUDA LayerNorm current device or alias changed after Make");
    }
    if (!rows_) return;

    auto stream = static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

#ifdef INFINIOPS_ENABLE_NT_LAYERNORM_R23
    const char* r23_ln_env = std::getenv("R23_NATIVE_LAYERNORM");
    const bool r23_force_native =
        (r23_ln_env != nullptr && r23_ln_env[0] != '\0' &&
         std::strcmp(r23_ln_env, "0") != 0);
    // Multi-CTA per row (dim > 1024) must not run in-place (input == out) to
    // prevent cross-CTA read/write races; single-CTA (dim <= 1024) is race-free.
    const bool r23_alias_safe =
        (input.data() != out.data()) || (layout_.dim <= 1024);
    if ((input_meta_.dtype() == DataType::kBFloat16 ||
         input_meta_.dtype() == DataType::kFloat16) &&
        !r23_force_native && r23_alias_safe) {
      uint64_t shape_3d[3] = {1, 1, static_cast<uint64_t>(layout_.dim)};
      int64_t in_st_3d[3] = {0, 0,
                             static_cast<int64_t>(
                                 layout_.input_strides[layout_.rank - 1])};
      int64_t out_st_3d[3] = {0, 0,
                              static_cast<int64_t>(
                                  layout_.out_strides[layout_.rank - 1])};
      bool collapsed_ok = true;
      if (layout_.rank == 1) {
        // Already (1, 1, D)
      } else if (layout_.rank == 2) {
        shape_3d[1] = static_cast<uint64_t>(layout_.shape[0]);
        in_st_3d[1] = static_cast<int64_t>(layout_.input_strides[0]);
        out_st_3d[1] = static_cast<int64_t>(layout_.out_strides[0]);
      } else if (layout_.rank == 3) {
        shape_3d[0] = static_cast<uint64_t>(layout_.shape[0]);
        shape_3d[1] = static_cast<uint64_t>(layout_.shape[1]);
        in_st_3d[0] = static_cast<int64_t>(layout_.input_strides[0]);
        in_st_3d[1] = static_cast<int64_t>(layout_.input_strides[1]);
        out_st_3d[0] = static_cast<int64_t>(layout_.out_strides[0]);
        out_st_3d[1] = static_cast<int64_t>(layout_.out_strides[1]);
      } else {
        // Collapse contiguous outer axes [0 .. rank-2] into <= 2 outer axes.
        std::vector<uint64_t> o_sh;
        std::vector<int64_t> o_ist, o_ost;
        for (unsigned ax = 0; ax + 1 < layout_.rank; ++ax) {
          uint64_t d = static_cast<uint64_t>(layout_.shape[ax]);
          int64_t is = static_cast<int64_t>(layout_.input_strides[ax]);
          int64_t os = static_cast<int64_t>(layout_.out_strides[ax]);
          if (d == 1) continue;
          if (!o_sh.empty() &&
              o_ist.back() == static_cast<int64_t>(d) * is &&
              o_ost.back() == static_cast<int64_t>(d) * os) {
            o_sh.back() *= d;
            o_ist.back() = is;
            o_ost.back() = os;
          } else {
            o_sh.push_back(d);
            o_ist.push_back(is);
            o_ost.push_back(os);
          }
        }
        if (o_sh.size() <= 2) {
          if (o_sh.size() == 1) {
            shape_3d[1] = o_sh[0];
            in_st_3d[1] = o_ist[0];
            out_st_3d[1] = o_ost[0];
          } else if (o_sh.size() == 2) {
            shape_3d[0] = o_sh[0];
            shape_3d[1] = o_sh[1];
            in_st_3d[0] = o_ist[0];
            in_st_3d[1] = o_ist[1];
            out_st_3d[0] = o_ost[0];
            out_st_3d[1] = o_ost[1];
          }
        } else {
          collapsed_ok = false;
        }
      }

      if (collapsed_ok) {
        NineToothedStream nt_stream{stream};
        const int nt_dtype =
            (input_meta_.dtype() == DataType::kBFloat16) ? 9 : 8;
        uint64_t wb_shape[3] = {1, 1, static_cast<uint64_t>(layout_.dim)};
        int64_t w_strides[3] = {0, 0,
                                static_cast<int64_t>(layout_.weight_stride)};
        int64_t b_strides[3] = {
            0, 0,
            static_cast<int64_t>(bias ? layout_.bias_stride
                                      : layout_.weight_stride)};
        float eps_val = eps_;
        float hb_val = bias.has_value() ? 1.0f : 0.0f;

        NineToothedTensor x_nt{const_cast<void*>(input.data()), shape_3d,
                               in_st_3d};
        NineToothedTensor w_nt{const_cast<void*>(weight.data()), wb_shape,
                               w_strides};
        NineToothedTensor b_nt{
            const_cast<void*>(bias ? bias->data() : weight.data()), wb_shape,
            b_strides};
        NineToothedTensor eps_nt{&eps_val, nullptr, nullptr};
        NineToothedTensor hb_nt{&hb_val, nullptr, nullptr};
        NineToothedTensor out_nt{out.data(), shape_3d, out_st_3d};

        auto rc = launch_nt_layer_norm_r23b(
            nt_stream, x_nt, x_nt, w_nt, b_nt, eps_nt, hb_nt, out_nt, nt_dtype);
        if (rc != 0) {
          throw std::runtime_error(
              "R23-B launch_nt_layer_norm_r23b failed with non-zero rc");
        }
        if (std::getenv("R23_TRACE_NT_LN") != nullptr) {
          static std::atomic<int> logged{0};
          if (logged.fetch_add(1) < 4) {
            std::fprintf(stderr,
                         "[R23B_NT_LN_HIT] dtype=%d shape=(%llu,%llu,%llu) "
                         "has_bias=%d\n",
                         nt_dtype,
                         static_cast<unsigned long long>(shape_3d[0]),
                         static_cast<unsigned long long>(shape_3d[1]),
                         static_cast<unsigned long long>(shape_3d[2]),
                         bias.has_value() ? 1 : 0);
          }
        }
        return;
      }
    }
#endif

    switch (input_meta_.dtype()) {
      case DataType::kFloat16:
        LaunchKernel<TypeMapType<Backend::kDeviceType, DataType::kFloat16>>(
            input, weight, bias, out, stream);
        break;
      case DataType::kBFloat16:
        LaunchKernel<TypeMapType<Backend::kDeviceType, DataType::kBFloat16>>(
            input, weight, bias, out, stream);
        break;
      case DataType::kFloat32:
        LaunchKernel<TypeMapType<Backend::kDeviceType, DataType::kFloat32>>(
            input, weight, bias, out, stream);
        break;
      default:
        throw std::invalid_argument("CUDA LayerNorm unsupported dtype");
    }
  }

 private:
  template <typename T>
  void LaunchKernel(const Tensor input, const Tensor weight,
                    const std::optional<Tensor> bias, Tensor out,
                    typename Backend::Stream stream) const {
    CudaLayerNormKernel<256, Backend::kDeviceType, T>
        <<<static_cast<unsigned>(rows_), 256, 0, stream>>>(
            static_cast<const T*>(input.data()),
            static_cast<const T*>(weight.data()),
            bias ? static_cast<const T*>(bias->data()) : nullptr,
            static_cast<T*>(out.data()), layout_, eps_);
  }

  static Tensor checked(const Tensor input, const Tensor weight,
                        const std::optional<Tensor> bias, float eps,
                        Tensor out) {
    if (!supports(input, weight, bias, eps, out)) {
      throw std::invalid_argument(
          "unsupported CUDA LayerNorm metadata, device or alias");
    }
    return input;
  }

  static std::uint32_t bits(float value) {
    std::uint32_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
  }

  CudaLayerNormLayout layout_{};
  std::size_t rows_ = 1;
  std::size_t input_bytes_ = 0;
  std::size_t weight_bytes_ = 0;
  std::size_t out_bytes_ = 0;
  std::size_t bias_bytes_ = 0;
  bool exact_inplace_layout_ = false;
};

}  // namespace infini::ops

#endif
