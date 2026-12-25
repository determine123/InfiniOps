#ifndef INFINI_OPS_NVIDIA_FLASH_ATTN_VARLEN_FUNC_MLA_KERNEL_H_
#define INFINI_OPS_NVIDIA_FLASH_ATTN_VARLEN_FUNC_MLA_KERNEL_H_

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/runtime_utils.h"

#define INFINI_NATIVE_VARLEN_MLA_ARGS                                        \
  const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q, \
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,   \
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,   \
      const int64_t max_seqlen_k, const double dropout_p,                    \
      const std::optional<double> softmax_scale, const bool causal,          \
      const std::vector<int64_t> window_size, const double softcap,          \
      const bool deterministic, const bool return_attn_probs, Tensor out,    \
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask
#define INFINI_NATIVE_VARLEN_MLA_VALUES                             \
  q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,   \
      max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal, \
      window_size, softcap, deterministic, return_attn_probs, out,  \
      softmax_lse, s_dmask

namespace infini::ops {

// MLA-packed paged prefill over the fused latent KV cache: q/k head dim 576
// (kv_lora_rank 512 + rope 64) with a separate 512-dim value latent. This
// provider backs the base interface where the pinned FlashAttention kernels
// stop at head dim 256; all other shapes stay with the pinned provider.
template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 1>
    : public FlashAttnVarlenFunc {
 public:
  static bool is_mla_layout(const Tensor& k, const Tensor& v) {
    return k.shape() != v.shape();
  }

  static bool supports(INFINI_NATIVE_VARLEN_MLA_ARGS) {
    return false;

  }

  Operator(INFINI_NATIVE_VARLEN_MLA_ARGS)
      : FlashAttnVarlenFunc(
            checked_q(INFINI_NATIVE_VARLEN_MLA_VALUES), k, v, cu_seqlens_q,
            cu_seqlens_k, alibi_slopes, block_table, max_seqlen_q, max_seqlen_k,
            dropout_p, softmax_scale, causal, window_size, softcap,
            deterministic, return_attn_probs, out, softmax_lse, s_dmask) {
    prepare(INFINI_NATIVE_VARLEN_MLA_VALUES);
  }
  ~Operator() override;
  using FlashAttnVarlenFunc::operator();

  void operator()(INFINI_NATIVE_VARLEN_MLA_ARGS) const override;

  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override { return 0; }

 private:
  static Tensor checked_q(INFINI_NATIVE_VARLEN_MLA_ARGS) {
    if (!supports(INFINI_NATIVE_VARLEN_MLA_VALUES))
      throw std::invalid_argument(
          "unsupported native MLA varlen Attention configuration");
    return q;
  }
  struct Impl;
  std::shared_ptr<Impl> impl_;
  void prepare(INFINI_NATIVE_VARLEN_MLA_ARGS);
};

}  // namespace infini::ops

#undef INFINI_NATIVE_VARLEN_MLA_ARGS
#undef INFINI_NATIVE_VARLEN_MLA_VALUES

#endif
