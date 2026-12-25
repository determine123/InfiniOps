#include "mla_kernel.h"
#include <stdexcept>
namespace infini::ops {
struct Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 1>::Impl {};
void Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 1>::prepare(
    const Tensor, const Tensor, const Tensor, const Tensor, const Tensor,
    const std::optional<Tensor>, const std::optional<Tensor>, const int64_t,
    const int64_t, const double, const std::optional<double>, const bool,
    const std::vector<int64_t>, const double, const bool, const bool, Tensor,
    std::optional<Tensor>, std::optional<Tensor>) {
  throw std::invalid_argument("MLA Varlen disabled in NineToothed-only R9");
}
Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 1>::~Operator() = default;
void Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 1>::operator()(
    const Tensor, const Tensor, const Tensor, const Tensor, const Tensor,
    const std::optional<Tensor>, const std::optional<Tensor>, const int64_t,
    const int64_t, const double, const std::optional<double>, const bool,
    const std::vector<int64_t>, const double, const bool, const bool, Tensor,
    std::optional<Tensor>, std::optional<Tensor>) const {
  throw std::invalid_argument("MLA Varlen disabled in NineToothed-only R9");
}
}  // namespace infini::ops
