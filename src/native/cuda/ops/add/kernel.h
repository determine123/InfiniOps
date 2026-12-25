#ifndef INFINI_OPS_CUDA_ADD_KERNEL_H_
#define INFINI_OPS_CUDA_ADD_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/add.h"
#include "common/generic_utils.h"
#include "host_range_profiler.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/add/kernel.cuh"
#include "native/cuda/runtime_utils.h"
#ifdef WITH_NVIDIA
#include "nt_add_r16.h"
#endif

namespace infini::ops {

template <typename Backend>
class CudaAdd : public Add {
 public:
  CudaAdd(const Tensor input, const Tensor other, const double alpha,
          Tensor out)
      : Add{input, other, alpha, out}, init_alpha_{alpha} {
#ifdef WITH_NVIDIA
    if constexpr (Backend::kDeviceType == Device::Type::kNvidia) {
      nt_use_r16_ = InitNtFastPath();
    }
#endif
    if (nt_use_r16_) {
      return;
    }

    const size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    const size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 3 * (shape_size + strides_size);
    if (!metadata_size) return;
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_other_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, other_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_other_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, other_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    if (Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaAdd metadata copy failed");
  }

  CudaAdd(const Tensor input, const Tensor other, Tensor out)
      : CudaAdd{input, other, 1.0, out} {}

  void operator()(const Tensor input, const Tensor other, const double alpha,
                  Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    [[maybe_unused]] HostRangeScope host_range_backend_submit{
        HostRangeLayer::kBackendSubmit};

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

#ifdef WITH_NVIDIA
    if constexpr (Backend::kDeviceType == Device::Type::kNvidia) {
      if (nt_use_r16_) {
        if (alpha != 1.0) {
          throw std::runtime_error("R16 nt_add_r16 alpha mismatch after guard");
        }
        const void* x_ptr = nt_swap_xy_ ? other.data() : input.data();
        const void* y_ptr = nt_swap_xy_ ? input.data() : other.data();
        const int is_bf16 = (out_type_ == DataType::kBFloat16) ? 1 : 0;
        const int rc = nt_add_r16_launch(
            static_cast<void*>(cuda_stream), is_bf16,
            nt_M_, nt_N_,
            x_ptr, nt_N_,
            y_ptr, nt_ys0_,
            out.data(), nt_N_);
        if (rc != 0) {
          throw std::runtime_error("R16 nt_add_r16_launch failed");
        }
        return;
      }
    }
#endif

    DispatchFunc<AllTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          const T* d_other = reinterpret_cast<const T*>(other.data());

          AddKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_other, d_out_shape_, d_input_shape_,
                  d_other_shape_, d_out_strides_, d_input_strides_,
                  d_other_strides_, output_size_, ndim_, is_out_contiguous_,
                  is_input_contiguous_, is_other_contiguous_, alpha);
        },
        "CudaAdd::operator()");
  }

 private:
#ifdef WITH_NVIDIA
  bool MatchContiguousSuffixBroadcast(const Tensor::Strides& b_strides,
                                      int64_t& out_M, int64_t& out_N) const {
    if (ndim_ == 0) return false;
    // Find largest leading prefix [0..split-1] whose strides are all 0 while [split..ndim_-1] matches contiguous out_strides_.
    std::size_t split = 0;
    while (split < ndim_ && b_strides[split] == 0) {
      ++split;
    }
    if (split == ndim_) {
      // Pure scalar broadcast (single element broadcast across entire tensor): skip here.
      return false;
    }
    for (std::size_t d = split; d < ndim_; ++d) {
      if (out_shape_[d] != 1 && b_strides[d] != out_strides_[d]) {
        return false;
      }
    }
    int64_t M = 1;
    for (std::size_t d = 0; d < split; ++d) {
      M *= static_cast<int64_t>(out_shape_[d]);
    }
    int64_t N = 1;
    for (std::size_t d = split; d < ndim_; ++d) {
      N *= static_cast<int64_t>(out_shape_[d]);
    }
    if (M <= 1) return false;
    out_M = M;
    out_N = N;
    return true;
  }

  bool InitNtFastPath() {
    if (init_alpha_ != 1.0) return false;
    if (output_size_ < 65536 || ndim_ == 0) return false;
    if (!is_out_contiguous_) return false;
    if (out_type_ != DataType::kBFloat16 && out_type_ != DataType::kFloat16) {
      return false;
    }
    if (input_type_ != out_type_ || other_type_ != out_type_) {
      return false;
    }
    if (is_input_contiguous_ && is_other_contiguous_) {
      int64_t last_n = static_cast<int64_t>(out_shape_.back());
      int64_t N = last_n;
      if (N < 512 && (output_size_ % 4096) == 0) {
        N = 4096;
      }
      if (N <= 0 || (static_cast<int64_t>(output_size_) % N) != 0) {
        return false;
      }
      nt_swap_xy_ = false;
      nt_M_ = static_cast<int64_t>(output_size_) / N;
      nt_N_ = N;
      nt_ys0_ = N;
      return true;
    }
    if (is_input_contiguous_) {
      int64_t M = 0, N = 0;
      if (MatchContiguousSuffixBroadcast(other_strides_, M, N)) {
        nt_swap_xy_ = false;
        nt_M_ = M;
        nt_N_ = N;
        nt_ys0_ = 0;
        return true;
      }
    }
    if (is_other_contiguous_) {
      int64_t M = 0, N = 0;
      if (MatchContiguousSuffixBroadcast(input_strides_, M, N)) {
        nt_swap_xy_ = true;
        nt_M_ = M;
        nt_N_ = N;
        nt_ys0_ = 0;
        return true;
      }
    }
    return false;
  }
#endif

  const double init_alpha_{1.0};
  bool nt_use_r16_{false};
  bool nt_swap_xy_{false};
  int64_t nt_M_{0};
  int64_t nt_N_{0};
  int64_t nt_ys0_{0};

  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_other_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_other_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
