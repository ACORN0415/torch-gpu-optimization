// CUTLASS SIMT partial producer for a benchmark with a shared Triton reducer.
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm_splitk_parallel.h>

using Row = cutlass::layout::RowMajor;
using E = cutlass::epilogue::thread::LinearCombination<float, 1, float, float,
    cutlass::epilogue::thread::ScaleType::Nothing>;
using Convert = cutlass::epilogue::thread::Convert<float, 1, float>;
using Reduce = cutlass::reduction::thread::ReduceAdd<float, float, 1>;
using Swizzle = cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle;
template<int M, int N, int K> using Tile = cutlass::gemm::GemmShape<M, N, K>;

template<class Weight>
int launch(const float* a, const Weight* w, float* partials, int m, int n, int k,
           int lda, int ldw, int span, cudaStream_t stream) {
  using Operator = cutlass::gemm::device::GemmSplitKParallel<
      float, Row, Weight, Row, float, Row, float,
      cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
      Tile<16, 64, 8>, Tile<16, 32, 8>, Tile<1, 1, 1>, E, Convert, Reduce, Swizzle,
      2, 1, 1, cutlass::arch::OpMultiplyAdd>;
  using Kernel = typename Operator::GemmKernel;
  auto partitions = 1 + (k - 1) / span;
  cutlass::gemm::GemmCoord shape(m, n, k);
  Swizzle swizzle;
  auto tiled = swizzle.get_tiled_shape(shape, {16, 64, 8}, partitions);
  typename Kernel::Params params(shape, tiled, {const_cast<float*>(a), lda},
      {const_cast<Weight*>(w), ldw}, {partials, n}, {}, int64_t(m) * n);
  params.gemm_k_size = span;
  cutlass::Kernel<Kernel><<<swizzle.get_grid_shape(tiled), Kernel::kThreadCount,
      sizeof(typename Kernel::SharedStorage), stream>>>(params);
  return int(cudaGetLastError());
}

extern "C" int cutlass_ieee_partials(
    int dtype, const float* a, const void* w, float* partials,
    int m, int n, int k, int lda, int ldw, int span, cudaStream_t stream) {
  if (!a || !w || !partials || m <= 0 || m > 65535 * 16 || n <= 0 || k <= 0 || lda < k ||
      (k > 1 && ldw < n) || span <= 0 || span % 8 || 1 + (k - 1) / span > 65535) {
    return int(cudaErrorInvalidValue);
  }
  if (dtype == 0) {
    return launch(a, static_cast<const cutlass::half_t*>(w), partials, m, n, k, lda, ldw, span, stream);
  }
  if (dtype == 1) {
    return launch(a, static_cast<const cutlass::bfloat16_t*>(w), partials, m, n, k, lda, ldw, span, stream);
  }
  if (dtype == 2) {
    return launch(a, static_cast<const float*>(w), partials, m, n, k, lda, ldw, span, stream);
  }
  return int(cudaErrorInvalidValue);
}
