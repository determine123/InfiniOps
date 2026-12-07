#ifndef INFINI_OPS_ILUVATAR_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ILUVATAR_LAYER_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/layer_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<LayerNorm, Device::Type::kIluvatar, 0>
    : public CudaLayerNorm<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaLayerNorm<Runtime<Device::Type::kIluvatar>>::CudaLayerNorm;
};

}  // namespace infini::ops

#endif
