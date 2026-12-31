// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang::ordered_bf16 {

constexpr int kRows = 8;
constexpr int kCols = 24;
constexpr int kK = 19968;
constexpr int kN = 3328;
constexpr int kTile = 64;
constexpr int kGroup = 13;
constexpr int kStages = 4;
constexpr int kSteps = kK / (kTile * kGroup);
constexpr int kXBytes = kRows * kTile * sizeof(bf16_t);
constexpr int kWBytes = kCols * kTile * sizeof(bf16_t);
constexpr int kBytes = kGroup * (kXBytes + kWBytes);
static_assert(kK % (kTile * kGroup) == 0);

// One CTA owns an entire K fold. Grouping adjacent K tiles reduces barrier traffic
// while preserving the original order of all 1248 BF16 tensor core instructions.
__global__ void __launch_bounds__(64, 1) ordered_bf16_kernel(
    const __grid_constant__ CUtensorMap x, const __grid_constant__ CUtensorMap weight, bf16_t* output, int rows) {
  namespace ptx = device::ptx;
  using TC = ptx::TCGen05<1>;
  extern __shared__ __align__(1024) unsigned char storage[];
  __shared__ uint64_t ready[kStages], consumed[kStages];
  __shared__ uint32_t taddr;

  const int tid = threadIdx.x;
  const int col = blockIdx.x * kCols;
  if (tid < kStages) {
    ptx::mbar_init(&ready[tid], 1);
    ptx::mbar_init(&consumed[tid], 1);
  }
  ptx::fence_proxy_async_shared();
  __syncthreads();

  if (tid >= 32) {
    if (device::warp::elect_one_lane()) {
#pragma unroll 1
      for (int step = 0; step < kSteps; ++step) {
        const int s = step % kStages;
        auto* slot = storage + s * kBytes;
        if (step >= kStages) {
          ptx::mbar_wait_parity(&consumed[s], ((step / kStages) & 1) ^ 1);
        }
        ptx::mbar_arrive_expect_tx(&ready[s], kBytes);
#pragma unroll
        for (int tile = 0; tile < kGroup; ++tile) {
          const int k = (step * kGroup + tile) * kTile;
          ptx::cp_async_bulk_tensor_2d(slot + tile * kXBytes, &x, k, 0, &ready[s]);
          ptx::cp_async_bulk_tensor_2d(slot + kGroup * kXBytes + tile * kWBytes, &weight, k, col, &ready[s]);
        }
      }
    }
    return;
  }

  TC::alloc(&taddr, 32);
  TC::relinquish_alloc_permit();
  __syncwarp();
  const auto dst = taddr;
  if (device::warp::elect_one_lane()) {
    const auto desc = TC::make_instr_desc_bf16<64, kCols>();
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
      const int s = step % kStages;
      auto a = TC::make_desc_kmajor_sw128(storage + s * kBytes);
      auto b = a.advance_bytes(kGroup * kXBytes);
      ptx::mbar_wait_parity(&ready[s], (step / kStages) & 1);
      TC::fence_after_thread_sync();
      // MMA reads 64 rows. Only the leading eight are stored. The other
      // rows overlap ready, immutable tiles in this same stage.
      static_assert(kGroup * kWBytes >= (64 - kRows) * kTile * sizeof(bf16_t));
#pragma unroll
      for (int i = 0; i < kGroup * 4; ++i) {
        const auto lhs = a.advance_bytes(i / 4 * kXBytes + (i % 4) * 32);
        const auto rhs = b.advance_bytes(i / 4 * kWBytes + (i % 4) * 32);
        TC::mma_f16_ss(dst, lhs.bits, rhs.bits, desc.bits, step | i);
      }
      TC::commit(&consumed[s]);
    }
    ptx::mbar_wait_parity(&consumed[(kSteps - 1) % kStages], ((kSteps - 1) / kStages) & 1);
    TC::fence_before_thread_sync();
  }
  __syncwarp();
  TC::fence_after_thread_sync();
  uint32_t acc[kCols];
#pragma unroll
  for (int j = 0; j < kCols; j += 8)
    TC::ld_32x32b<8>(dst + j, acc + j);
  TC::wait_ld();
  TC::dealloc(dst, 32);
  if (tid < rows) {
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
      if (col + j < kN) output[tid * kN + col + j] = __float2bfloat16_rn(__uint_as_float(acc[j]));
    }
  }
}

inline void run(tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView output) {
  using namespace host;
  SymbolicSize m = {"rows"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({m, kK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(x);
  TensorMatcher({kN, kK}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(weight);
  TensorMatcher({m, kN}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(output);
  CHECK_HOST(m.unwrap() >= 1 && m.unwrap() <= kRows);
  const int rows = m.unwrap();
  constexpr auto params =
      tma::TensorMapParams{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B, .l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE};
  const auto a = tma::make_map(
      x.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      {kK, static_cast<cuuint64_t>(rows)},
      {2 * kK},
      {kTile, kRows},
      params);
  const auto b =
      tma::make_map(weight.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, {kK, kN}, {2 * kK}, {kTile, kCols}, params);
  auto dev = device.unwrap();
  runtime::set_max_dynamic_smem_per_device<ordered_bf16_kernel>(dev, kBytes * kStages);
  LaunchKernel((kN + kCols - 1) / kCols, 64, dev, kBytes * kStages)(
      ordered_bf16_kernel, a, b, static_cast<bf16_t*>(output.data_ptr()), rows);
}
}  // namespace sglang::ordered_bf16
