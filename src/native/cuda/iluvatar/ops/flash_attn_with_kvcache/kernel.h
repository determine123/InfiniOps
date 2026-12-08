#ifndef INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/paged_attention_infinilm/kernel.h"
#ifdef INFINIOPS_ENABLE_NT_R26_FA
#include "nt_fa_r26.h"
#endif

namespace infini::ops {
namespace flash_attn_with_kvcache_iluvatar_detail {

inline Tensor DecodeView(Tensor tensor) {
  return {tensor.data(),
          {tensor.size(0), tensor.size(2), tensor.size(3)},
          tensor.dtype(),
          tensor.device(),
          {tensor.stride(0), tensor.stride(2), tensor.stride(3)}};
}

inline Tensor LegacyCacheView(Tensor cache) {
  return {cache.data(),
          {cache.size(0), cache.size(2), cache.size(1), cache.size(3)},
          cache.dtype(),
          cache.device(),
          {cache.stride(0), cache.stride(2), cache.stride(1), cache.stride(3)}};
}

}  // namespace flash_attn_with_kvcache_iluvatar_detail

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kIluvatar>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;
  using FlashAttnWithKvcache::operator();

  template <typename Lengths>
  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const Lengths cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    if constexpr (std::is_convertible_v<Lengths, int64_t>) {
      return false;
    } else {
      if (!FlashAttnWithKvcache::supports(
              q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
              cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
              softmax_scale, causal, window_size, softcap, rotary_interleaved,
              num_splits, return_softmax_lse, out, softmax_lse)) {
        return false;
      }
      const std::optional<Tensor> lengths{cache_seqlens};
#ifdef INFINIOPS_ENABLE_NT_R26_FA
      if (std::getenv("R26_NT_FA") != nullptr && !block_table.has_value() &&
          !lengths.has_value() && !k && !v && !rotary_cos && !rotary_sin &&
          !cache_batch_idx && !cache_leftpad && !alibi_slopes &&
          window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
          !return_softmax_lse && !softmax_lse &&
          (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16) &&
          k_cache.dtype() == q.dtype() && v_cache.dtype() == q.dtype() &&
          out.dtype() == q.dtype() && q.ndim() == 4 && k_cache.ndim() == 4 &&
          v_cache.ndim() == 4 && out.ndim() == 4 &&
          q.size(3) > 0 && q.size(3) <= 128 &&
          q.stride(3) == 1 && k_cache.stride(3) == 1 &&
          v_cache.stride(3) == 1 && out.stride(3) == 1 &&
          k_cache.size(2) > 0 && (q.size(2) % k_cache.size(2) == 0)) {
        return true;
      }
#endif
      return (q.size(3) == 64 || q.size(3) == 128) && q.size(1) == 1 && !k &&
             !v && !rotary_cos && !rotary_sin && lengths.has_value() &&
             !cache_batch_idx && !cache_leftpad && block_table.has_value() &&
             causal && window_size == std::vector<int64_t>({-1, -1}) &&
             softcap == 0.0 && !return_softmax_lse && !softmax_lse &&
             (!alibi_slopes || alibi_slopes->ndim() == 1);
    }
  }

  static bool supports(const Tensor, Tensor, Tensor,
                       const std::optional<Tensor>,
                       const std::optional<Tensor>, const int64_t, Tensor) {
    return false;
  }

  std::size_t workspace_size_in_bytes() const override {
    return static_cast<std::size_t>(kMaxSplits) * q_shape_[0] * q_shape_[2] *
           (head_size_ + 2) * sizeof(float);
  }

  void operator()(const Tensor, Tensor, Tensor, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const int64_t,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<Tensor>, const std::optional<Tensor>,
                  const std::optional<double>, const bool,
                  const std::vector<int64_t>, const double, const bool,
                  const int64_t, const bool, Tensor,
                  std::optional<Tensor>) const override {
    assert(false &&
           "Iluvatar native `FlashAttnWithKvcache` requires tensor "
           "`cache_seqlens`.");
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool /*rotary_interleaved*/,
                  const int64_t /*num_splits*/, const bool return_softmax_lse,
                  Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
#ifdef INFINIOPS_ENABLE_NT_R26_FA
    if (!block_table.has_value()) {
      const int64_t B = q.size(0);
      const int64_t Sq = q.size(1);
      const int64_t Hq = q.size(2);
      const int64_t D = q.size(3);
      const int64_t Sk = k_cache.size(1);
      const int64_t Hkv = k_cache.size(2);
      const int64_t G = Hq / Hkv;
      const double scale = softmax_scale.value_or(
          1.0 / std::sqrt(static_cast<double>(D)));
      const double scale_log2 = scale * 1.4426950408889634;
      const int64_t causal_shift = causal ? (Sk - Sq) : Sk;
      const int is_bf16 = (q.dtype() == DataType::kBFloat16) ? 1 : 0;

      const int64_t qs0 = q.stride(0), qs3 = q.stride(1), qs2 = q.stride(2),
                    qs1 = G * qs2;
      const int64_t ks0 = k_cache.stride(0), ks3 = k_cache.stride(1),
                    ks1 = k_cache.stride(2);
      const int64_t vs0 = v_cache.stride(0), vs3 = v_cache.stride(1),
                    vs1 = v_cache.stride(2);
      const int64_t os0 = out.stride(0), os3 = out.stride(1),
                    os2 = out.stride(2), os1 = G * os2;

      const int rc = nt_fa_r26_launch(
          stream_, is_bf16, B, Hkv, G, Sq, Sk, D,
          q.data(), qs0, qs1, qs2, qs3,
          k_cache.data(), ks0, ks1, ks3,
          v_cache.data(), vs0, vs1, vs3,
          out.data(), os0, os1, os2, os3,
          scale_log2, causal_shift);
      if (rc != 0) {
        throw std::runtime_error("R26 nt_fa_r26_launch failed");
      }
      return;
    }
#endif
    assert((head_size_ == 64 || head_size_ == 128) &&
           "Iluvatar native `FlashAttnWithKvcache` supports only head "
           "dimensions 64 and 128.");
    assert(q.size(1) == 1 && !k && !v && !rotary_cos && !rotary_sin &&
           cache_seqlens && !cache_batch_idx && !cache_leftpad && block_table &&
           causal && window_size == std::vector<int64_t>({-1, -1}) &&
           softcap == 0.0 && !return_softmax_lse && !softmax_lse &&
           (!alibi_slopes || alibi_slopes->ndim() == 1) &&
           "Iluvatar native `FlashAttnWithKvcache` supports only causal paged "
           "decode without KV update, rotary inputs, local windows, softcap, "
           "or auxiliary outputs.");

    auto q_view = flash_attn_with_kvcache_iluvatar_detail::DecodeView(q);
    auto out_view = flash_attn_with_kvcache_iluvatar_detail::DecodeView(out);
    auto legacy_k_cache =
        flash_attn_with_kvcache_iluvatar_detail::LegacyCacheView(k_cache);
    auto legacy_v_cache =
        flash_attn_with_kvcache_iluvatar_detail::LegacyCacheView(v_cache);
    const float scale = static_cast<float>(softmax_scale.value_or(
        1.0 / std::sqrt(static_cast<double>(head_size_))));

    CudaPagedAttentionInfinilm<Runtime<Device::Type::kIluvatar>> provider{
        q_view,         legacy_k_cache, legacy_v_cache, *block_table,
        *cache_seqlens, alibi_slopes,   scale,          out_view};
    provider.set_stream(stream_);
    provider.set_workspace(workspace_);
    provider.set_workspace_size_in_bytes(workspace_size_in_bytes_);
    provider(q_view, legacy_k_cache, legacy_v_cache, *block_table,
             *cache_seqlens, alibi_slopes, scale, out_view);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
