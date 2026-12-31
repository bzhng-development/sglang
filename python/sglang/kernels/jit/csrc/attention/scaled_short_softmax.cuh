#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <math_constants.h>

namespace sglang {

// Preserve PyTorch's FP32 short-row reduction order after the BF16 scale.
template <int Capacity>
__global__ void scaled_short_softmax_kernel(
    const bf16_t* __restrict__ input, bf16_t* __restrict__ output, int rows, int width, float scale) {
  constexpr int kWarp = 32;
  constexpr int kItems = Capacity / kWarp;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp;
  if (row >= rows) return;
  const int lane = threadIdx.x % kWarp;
  float values[kItems];
  float maximum = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    const int col = lane + i * kWarp;
    const float x = col < width ? __bfloat162float(input[row * width + col]) : -CUDART_INF_F;
    values[i] = __bfloat162float(__float2bfloat16_rn(x * scale));
    maximum = fmaxf(values[i], maximum);
  }
#pragma unroll
  for (int step = kWarp / 2; step; step /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, step));
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    values[i] = expf(values[i] - maximum);
    sum += values[i];
  }
#pragma unroll
  for (int step = kWarp / 2; step; step /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, step);
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    const int col = lane + i * kWarp;
    if (col < width) output[row * width + col] = __float2bfloat16_rn(__fdiv_rn(values[i], sum));
  }
}

void scaled_short_softmax(const tvm::ffi::TensorView input, const tvm::ffi::TensorView output, double scale) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto width = SymbolicSize{"width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  TensorMatcher({rows, width}).with_dtype<bf16_t>().with_device(device).verify(input);
  TensorMatcher({rows, width}).with_dtype<bf16_t>().with_device(device).verify(output);
  RuntimeCheck(width.unwrap() >= 32 && width.unwrap() <= 2048, "width must be in [32, 2048]");
  RuntimeCheck(rows.unwrap() > 0 && rows.unwrap() <= INT_MAX / width.unwrap(), "invalid row count");
  RuntimeCheck(scale > 0, "attention scale must be positive");
  const auto n = static_cast<int>(rows.unwrap());
  const auto d = static_cast<int>(width.unwrap());
  auto kernel = d <= 256    ? scaled_short_softmax_kernel<256>
                : d <= 512  ? scaled_short_softmax_kernel<512>
                : d <= 1024 ? scaled_short_softmax_kernel<1024>
                : d <= 1280 ? scaled_short_softmax_kernel<1280>
                : d <= 1536 ? scaled_short_softmax_kernel<1536>
                : d <= 1792 ? scaled_short_softmax_kernel<1792>
                            : scaled_short_softmax_kernel<2048>;
  LaunchKernel((n + 3) / 4, 128, device.unwrap())(
      kernel,
      static_cast<const bf16_t*>(input.data_ptr()),
      static_cast<bf16_t*>(output.data_ptr()),
      n,
      d,
      static_cast<float>(scale));
}
}  // namespace sglang
