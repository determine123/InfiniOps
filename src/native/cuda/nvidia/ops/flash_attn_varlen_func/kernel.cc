#include "kernel.h"
#include <stdexcept>
namespace infini::ops {
struct Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 0>::Impl {};
bool Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 0>::supports(
    const Tensor, const Tensor, const Tensor, const Tensor, const Tensor,
    const std::optional<Tensor>, const std::optional<Tensor>, const int64_t,
    const int64_t, const double, const std::optional<double>, const bool,
    const std::vector<int64_t>, const double, const bool, const bool, Tensor,
    std::optional<Tensor>, std::optional<Tensor>) {
  return false;
}
void Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 0>::prepare(
    const Tensor, const Tensor, const Tensor, const Tensor, const Tensor,
    const std::optional<Tensor>, const std::optional<Tensor>, const int64_t,
    const int64_t, const double, const std::optional<double>, const bool,
    const std::vector<int64_t>, const double, const bool, const bool, Tensor,
    std::optional<Tensor>, std::optional<Tensor>) {
  throw std::invalid_argument("Varlen Attention disabled in NineToothed-only R9");
}
Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 0>::~Operator() = default;
std::size_t Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 0>::workspace_size_in_bytes() const { return 0; }
void Operator<FlashAttnVarlenFunc, Device::Type::kNvidia, 0>::operator()(
    const Tensor, const Tensor, const Tensor, const Tensor, const Tensor,
    const std::optional<Tensor>, const std::optional<Tensor>, const int64_t,
    const int64_t, const double, const std::optional<double>, const bool,
    const std::vector<int64_t>, const double, const bool, const bool, Tensor,
    std::optional<Tensor>, std::optional<Tensor>) const {
  throw std::invalid_argument("Varlen Attention disabled in NineToothed-only R9");
}
}  // namespace infini::ops
