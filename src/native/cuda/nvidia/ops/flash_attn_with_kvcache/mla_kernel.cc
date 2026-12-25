#include "mla_kernel.h"
#include <stdexcept>
namespace infini::ops {
struct Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 1>::Impl {};
void Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 1>::prepare(
    const Tensor&, Tensor, Tensor, const std::optional<Tensor>&,
    const std::optional<Tensor>&, const std::optional<double>&,
    const std::vector<int64_t>&) {
  throw std::invalid_argument("MLA KV Attention disabled in NineToothed-only R9");
}
Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 1>::~Operator() = default;
void Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 1>::execute(
    const Tensor&, Tensor, Tensor, const std::optional<Tensor>&,
    const std::optional<Tensor>&, const std::optional<double>&,
    const std::vector<int64_t>&, Tensor) const {
  throw std::invalid_argument("MLA KV Attention disabled in NineToothed-only R9");
}
}  // namespace infini::ops
