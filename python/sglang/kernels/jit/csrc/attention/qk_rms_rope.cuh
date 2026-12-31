#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>

namespace sglang {

struct alignas(16) QKHeadFragment {
  bf16_t x[8];
};

// One half-warp owns a head. Use the same eight-element local sum and
// descending shuffle order as ATen's BF16 D=128 affine-free RMSNorm.
template <bool Rotate>
__global__ void qk_rms_rope_kernel(
    const QKHeadFragment* __restrict__ qkv,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    QKHeadFragment* __restrict__ q,
    QKHeadFragment* __restrict__ k,
    int n,
    int qh,
    int kh,
    float eps,
    float scale) {
  constexpr int lanes = 16;
  const int head = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
  if (head >= n * (qh + kh)) return;
  const int row = head / (qh + kh);
  const int h = head % (qh + kh);
  const int lane = threadIdx.x % lanes;
  const unsigned mask = 0xffffu << (threadIdx.x & 16);
  const bool is_q = h < qh;
  const QKHeadFragment in = qkv[(row * (qh + kh * 2) + h) * lanes + lane];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float x = __bfloat162float(in.x[i]);
    sum = __fadd_rn(sum, __fmul_rn(x, x));
  }
#pragma unroll
  for (int step = 8; step > 0; step >>= 1)
    sum += __shfl_xor_sync(mask, sum, step, lanes);
  const float inv = rsqrtf(sum * (1.0f / 128.0f) + eps);
  QKHeadFragment out;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float z = __bfloat162float(__float2bfloat16_rn(__bfloat162float(in.x[i]) * inv));
    if (is_q) z = __bfloat162float(__float2bfloat16_rn(z * scale));
    if constexpr (Rotate) {
      // The corresponding NeoX component is eight lanes away. Both products
      // round to BF16 before the add or subtract, including the phase factors.
      const float other = __shfl_xor_sync(mask, z, 8, lanes);
      const int j = row * 64 + (lane % 8) * 8 + i;
      const float c = __bfloat162float(__float2bfloat16_rn(cos[j]));
      const float s = __bfloat162float(__float2bfloat16_rn(sin[j]));
      const float a = __bfloat162float(__float2bfloat16_rn(z * c));
      const float b = __bfloat162float(__float2bfloat16_rn(other * s));
      z = lane < 8 ? a - b : a + b;
    }
    out.x[i] = __float2bfloat16_rn(z);
  }
  if (is_q)
    q[(row * qh + h) * lanes + lane] = out;
  else
    k[(row * kh + h - qh) * lanes + lane] = out;
}

void qk_rms_rope(
    const tvm::ffi::TensorView qkv,
    const tvm::ffi::TensorView cos,
    const tvm::ffi::TensorView sin,
    const tvm::ffi::TensorView q,
    const tvm::ffi::TensorView k,
    double eps,
    double scale,
    bool rotate) {
  using namespace host;
  auto n = SymbolicSize{"tokens"};
  auto w = SymbolicSize{"projection"};
  auto qd = SymbolicSize{"query"};
  auto kd = SymbolicSize{"key"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  TensorMatcher({n, w}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({n, 64}).with_dtype<float>().with_device(device).verify(cos);
  TensorMatcher({n, 64}).with_dtype<float>().with_device(device).verify(sin);
  TensorMatcher({n, qd}).with_dtype<bf16_t>().with_device(device).verify(q);
  TensorMatcher({n, kd}).with_dtype<bf16_t>().with_device(device).verify(k);
  RuntimeCheck(n.unwrap() > 0 && w.unwrap() > 0 && w.unwrap() <= INT_MAX / n.unwrap(), "invalid projection size");
  RuntimeCheck(
      qd.unwrap() > 0 && kd.unwrap() > 0 && qd.unwrap() % 128 == 0 && kd.unwrap() % 128 == 0 &&
          qd.unwrap() + 2 * kd.unwrap() == w.unwrap(),
      "need packed QKV and head width 128");
  RuntimeCheck(
      (reinterpret_cast<uintptr_t>(qkv.data_ptr()) | reinterpret_cast<uintptr_t>(q.data_ptr()) |
       reinterpret_cast<uintptr_t>(k.data_ptr())) %
              16 ==
          0,
      "need aligned input and outputs");
  auto count = static_cast<int>(n.unwrap());
  auto qh = static_cast<int>(qd.unwrap() / 128);
  auto kh = static_cast<int>(kd.unwrap() / 128);
  auto kernel = rotate ? qk_rms_rope_kernel<true> : qk_rms_rope_kernel<false>;
  LaunchKernel((count * (qh + kh) + 7) / 8, 128, device.unwrap())(
      kernel,
      static_cast<const QKHeadFragment*>(qkv.data_ptr()),
      static_cast<const float*>(cos.data_ptr()),
      static_cast<const float*>(sin.data_ptr()),
      static_cast<QKHeadFragment*>(q.data_ptr()),
      static_cast<QKHeadFragment*>(k.data_ptr()),
      count,
      qh,
      kh,
      static_cast<float>(eps),
      static_cast<float>(scale));
}
}  // namespace sglang
