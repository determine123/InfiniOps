#include "kernel.h"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

#include "nt_flash_attn_r9.h"
#include "nt_flash_attn_cgqa_r20.h"
#include "nt_flash_decode_r21.h"

namespace infini::ops {
namespace {

bool plain_4d(const Tensor& t) {
  return t.ndim() == 4 && t.stride(3) == 1;
}

bool use_decode_splitk_r21(const Tensor& q, const Tensor& k, bool causal) {
  return (q.size(1) == 1) && (causal || (q.size(2) != k.size(2))) &&
         nt_flash_decode_r21_supports_dim(q.size(3));
}

class DeviceScope {
 public:
  explicit DeviceScope(int index) {
    cudaGetDevice(&prev_);
    if (prev_ != index) cudaSetDevice(index);
    target_ = index;
  }
  ~DeviceScope() {
    if (prev_ >= 0 && prev_ != target_) cudaSetDevice(prev_);
  }
 private:
  int prev_{-1};
  int target_{0};
};

}  // namespace

struct Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 0>::Impl {
  int device_index{0};
  std::optional<double> scale;
  float scale_f32{0.0f};
  int64_t requested_splits{0};
  bool requested_causal{false};
  std::array<int64_t, 2> requested_window{-1, -1};
  bool lengths_present{false};
  bool use_decode_r21{false};
  std::size_t decode_workspace_bytes{0};
  mutable void* fallback_ws{nullptr};
  mutable std::size_t fallback_ws_bytes{0};

  ~Impl() {
    if (fallback_ws != nullptr) {
      DeviceScope device(device_index);
      cudaFree(fallback_ws);
      fallback_ws = nullptr;
      fallback_ws_bytes = 0;
    }
  }
};

bool Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 0>::supported_layout(
    const Tensor q, Tensor k, Tensor v, std::optional<Tensor> lengths,
    std::optional<Tensor> blocks, bool causal, Tensor out) {
  if (lengths || blocks) return false;
  if (!plain_4d(q) || !plain_4d(k) || !plain_4d(v) || !plain_4d(out))
    return false;
  if (q.size(0) != k.size(0) || k.size(0) != v.size(0)) return false;
  if (q.size(2) <= 0 || k.size(2) <= 0 || (q.size(2) % k.size(2)) != 0 ||
      k.size(2) != v.size(2))
    return false;
  if (k.size(1) != v.size(1) || q.size(3) != v.size(3)) return false;
  if (q.device().type() != Device::Type::kNvidia) return false;
  if (use_decode_splitk_r21(q, k, causal)) {
    if (causal && k.size(1) < q.size(1)) return false;
    int major = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                  q.device().index()) == cudaSuccess &&
           major >= 8;
  }
  const bool use_cgqa =
      causal || (q.size(2) != k.size(2)) ||
      (!nt_flash_attn_r9_supports_dim(q.size(3)) &&
       nt_flash_attn_cgqa_r20_supports_dim(q.size(3)));
  if (use_cgqa) {
    if (causal && k.size(1) < q.size(1)) return false;
    if (!nt_flash_attn_cgqa_r20_supports_dim(q.size(3))) return false;
  } else {
    if (!nt_flash_attn_r9_supports_dim(q.size(3))) return false;
  }
  int major = 0;
  return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                q.device().index()) == cudaSuccess &&
         major >= 8;
}

void Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 0>::prepare(
    const Tensor q, Tensor cache, std::optional<Tensor> lengths,
    std::optional<Tensor> blocks, std::optional<double> scale, bool causal,
    const std::vector<int64_t>& window_size, int64_t splits, Tensor out,
    int64_t logical_bound) {
  (void)out;
  (void)logical_bound;
  DeviceScope device(device_index_);
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             device_index_) != cudaSuccess ||
      major < 8) {
    throw std::invalid_argument("NineToothed Attention requires SM80 or newer");
  }
  auto state = std::make_shared<Impl>();
  state->device_index = device_index_;
  state->scale = scale;
  const double d_scale =
      scale.value_or(1.0 / std::sqrt(static_cast<double>(q.size(3))));
  if (!std::isfinite(d_scale))
    throw std::invalid_argument("nonfinite Attention scale");
  state->scale_f32 = static_cast<float>(d_scale);
  state->requested_splits = splits;
  state->requested_causal = causal;
  state->requested_window = {window_size[0], window_size[1]};
  state->lengths_present = lengths.has_value();
  state->use_decode_r21 = use_decode_splitk_r21(q, cache, causal);
  if (state->use_decode_r21) {
    state->decode_workspace_bytes = nt_flash_decode_r21_workspace_bytes(
        q.size(0), q.size(2), cache.size(2), cache.size(1), q.size(3));
  }
  (void)blocks;
  impl_ = std::move(state);
}

std::size_t Operator<FlashAttnWithKvcache, Device::Type::kNvidia,
                     0>::workspace_size_in_bytes() const {
  return impl_ ? impl_->decode_workspace_bytes : 0;
}

Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 0>::~Operator() {
  impl_.reset();
}

void Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 0>::execute(
    const Tensor q, Tensor k, Tensor v, std::optional<Tensor> lengths,
    std::optional<Tensor> blocks, std::optional<double> scale, bool causal,
    const std::vector<int64_t>& window_size, int64_t splits, Tensor out) const {
  if (q.shape() != q_shape_ || q.strides() != q_strides_ ||
      k.shape() != k_cache_shape_ || k.strides() != k_cache_strides_ ||
      v.shape() != v_cache_shape_ || v.strides() != v_cache_strides_ ||
      out.shape() != out_shape_ || out.strides() != out_strides_ ||
      blocks.has_value() || lengths.has_value() != impl_->lengths_present ||
      scale != impl_->scale || causal != impl_->requested_causal ||
      window_size.size() != 2 || window_size[0] != impl_->requested_window[0] ||
      window_size[1] != impl_->requested_window[1] ||
      splits != impl_->requested_splits ||
      q.device().index() != device_index_ || q.dtype() != q_dtype_) {
    throw std::invalid_argument("NineToothed Attention prepared metadata changed");
  }
  DeviceScope device(device_index_);
  const int is_bf16 = (q.dtype() == DataType::kBFloat16) ? 1 : 0;
  if (impl_->use_decode_r21) {
    void* ws_ptr = workspace_;
    std::size_t ws_bytes = workspace_size_in_bytes_;
    if (ws_ptr == nullptr || ws_bytes < impl_->decode_workspace_bytes) {
      if (impl_->fallback_ws == nullptr ||
          impl_->fallback_ws_bytes < impl_->decode_workspace_bytes) {
        if (impl_->fallback_ws != nullptr) {
          cudaFree(impl_->fallback_ws);
          impl_->fallback_ws = nullptr;
          impl_->fallback_ws_bytes = 0;
        }
        if (cudaMalloc(&impl_->fallback_ws, impl_->decode_workspace_bytes) !=
            cudaSuccess) {
          throw std::runtime_error("R21 fallback workspace cudaMalloc failed");
        }
        impl_->fallback_ws_bytes = impl_->decode_workspace_bytes;
      }
      ws_ptr = impl_->fallback_ws;
      ws_bytes = impl_->fallback_ws_bytes;
    }
    const int rc = nt_flash_decode_r21_launch(
        stream_, is_bf16,
        q.size(0), q.size(2), k.size(2), k.size(1), q.size(3),
        impl_->scale_f32,
        q.data(), q.stride(0), q.stride(2),
        k.data(), k.stride(0), k.stride(2), k.stride(1),
        v.data(), v.stride(0), v.stride(2), v.stride(1),
        out.data(), out.stride(0), out.stride(2),
        ws_ptr, ws_bytes);
    if (rc != 0) {
      throw std::runtime_error("nt_flash_decode_r21_launch failed");
    }
    return;
  }
  const bool use_cgqa =
      causal || (q.size(2) != k.size(2)) ||
      (!nt_flash_attn_r9_supports_dim(q.size(3)) &&
       nt_flash_attn_cgqa_r20_supports_dim(q.size(3)));
  if (use_cgqa) {
    const int rc = nt_flash_attn_cgqa_r20_launch(
        stream_, is_bf16, causal ? 1 : 0,
        q.size(0), q.size(2), k.size(2), q.size(1), k.size(1), q.size(3),
        impl_->scale_f32,
        q.data(), q.stride(0), q.stride(2), q.stride(1),
        k.data(), k.stride(0), k.stride(2), k.stride(1),
        v.data(), v.stride(0), v.stride(2), v.stride(1),
        out.data(), out.stride(0), out.stride(2), out.stride(1));
    if (rc != 0) {
      throw std::runtime_error("nt_flash_attn_cgqa_r20_launch failed");
    }
    return;
  }
  const int rc = nt_flash_attn_r9_launch(
      stream_, is_bf16, q.size(0), q.size(2), q.size(1), k.size(1), q.size(3),
      impl_->scale_f32,
      q.data(), q.stride(0), q.stride(2), q.stride(1),
      k.data(), k.stride(0), k.stride(2), k.stride(1),
      v.data(), v.stride(0), v.stride(2), v.stride(1),
      out.data(), out.stride(0), out.stride(2), out.stride(1));
  if (rc != 0) {
    throw std::runtime_error("nt_flash_attn_r9_launch failed");
  }
}

}  // namespace infini::ops
