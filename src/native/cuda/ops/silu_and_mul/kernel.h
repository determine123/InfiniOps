#ifndef INFINI_OPS_CUDA_SILU_AND_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_SILU_AND_MUL_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/silu_and_mul.h"
#include "common/generic_utils.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/silu_and_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"
#ifdef INFINIOPS_ENABLE_NT_R25_PERF
#include "nt_silu_and_mul_r22.h"
#endif

namespace infini::ops {

template <typename Backend>
class CudaSiluAndMul : public SiluAndMul {
 public:
  CudaSiluAndMul(const Tensor input, Tensor out) : SiluAndMul{input, out} {
#ifdef INFINIOPS_ENABLE_NT_R25_PERF
    if (std::getenv("R25_NT_SILU") != nullptr) {
      nt_use_r22_ = InitNtFastPath();
    }
#endif
    if (output_size_ == 0 || nt_use_r22_ ||
        (is_input_contiguous_ && is_out_contiguous_))
      return;

    size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    size_t strides_size = ndim_ * sizeof(*d_input_strides_);

    const size_t metadata_size = 2 * (shape_size + strides_size);
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    if (Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaSiluAndMul metadata copy failed");
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

#ifdef INFINIOPS_ENABLE_NT_R25_PERF
    if (nt_use_r22_) {
      const int is_bf16 = (out_type_ == DataType::kBFloat16) ? 1 : 0;
      const auto* up_ptr =
          static_cast<const std::uint8_t*>(input.data()) +
          static_cast<std::size_t>(nt_N_) * 2u;
      const int rc = nt_silu_and_mul_r22_launch(
          static_cast<void*>(cuda_stream), is_bf16, nt_M_, nt_N_,
          input.data(), nt_in_s0_, static_cast<const void*>(up_ptr),
          nt_in_s0_, out.data(), nt_out_s0_);
      if (rc != 0) {
        throw std::runtime_error("R25 nt_silu_and_mul_r22_launch failed");
      }
      return;
    }
#endif

    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          SiluAndMulKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_out_shape_, d_input_shape_, d_out_strides_,
                  d_input_strides_, output_size_, ndim_, hidden_size_,
                  is_out_contiguous_, is_input_contiguous_);
        },
        "CudaSiluAndMul::operator()");
  }

 private:
#ifdef INFINIOPS_ENABLE_NT_R25_PERF
  bool InitNtFastPath() {
    if (output_size_ == 0 || ndim_ == 0 || hidden_size_ == 0) return false;
    if (out_type_ != DataType::kBFloat16 && out_type_ != DataType::kFloat16) {
      return false;
    }
    if (input_type_ != out_type_) return false;
    const int64_t H = static_cast<int64_t>(hidden_size_);
    if (is_input_contiguous_ && is_out_contiguous_) {
      if ((static_cast<int64_t>(output_size_) % H) != 0) return false;
      nt_M_ = static_cast<int64_t>(output_size_) / H;
      nt_N_ = H;
      nt_in_s0_ = 2 * H;
      nt_out_s0_ = H;
      return true;
    }
    if (ndim_ == 2 && input_strides_[1] == 1 && out_strides_[1] == 1 &&
        input_strides_[0] >= 2 * H && out_strides_[0] >= H) {
      nt_M_ = static_cast<int64_t>(out_shape_[0]);
      nt_N_ = H;
      nt_in_s0_ = static_cast<int64_t>(input_strides_[0]);
      nt_out_s0_ = static_cast<int64_t>(out_strides_[0]);
      return true;
    }
    return false;
  }
#endif

  bool nt_use_r22_{false};
  int64_t nt_M_{0};
  int64_t nt_N_{0};
  int64_t nt_in_s0_{0};
  int64_t nt_out_s0_{0};

  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
