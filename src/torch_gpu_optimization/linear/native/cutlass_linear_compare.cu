// CUDA ABI for a fixed-input/output CUTLASS plan, called from the PyTorch harness.
#include <cstdint>
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/gemm/device/gemm_splitk_parallel.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle_streamk.h>

using Half = cutlass::half_t;
using A = cutlass::layout::RowMajor;
using B = cutlass::layout::ColumnMajor;
using C = cutlass::layout::RowMajor;
using Op = cutlass::arch::OpClassTensorOp;
using Arch = cutlass::arch::Sm80;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Output = cutlass::epilogue::thread::LinearCombination<Half,8,float,float>;

template<class Block, class Warp, class Swizzle>
using Universal = cutlass::gemm::device::GemmUniversal<
    Half,A,Half,B,Half,C,float,Op,Arch,Block,Warp,Inst,Output,Swizzle,3,8,8>;
template<class Block, class Warp>
using Parallel = cutlass::gemm::device::GemmSplitKParallel<
    Half,A,Half,B,Half,C,float,Op,Arch,Block,Warp,Inst,Output>;

struct Plan {
  void* workspace = nullptr;
  size_t bytes = 0;
  virtual ~Plan() { if (workspace) cudaFree(workspace); }
  virtual int run(cudaStream_t stream) = 0;
};

template<class Gemm>
struct DevicePlan : Plan {
  Gemm gemm;
  int run(cudaStream_t stream) override { return int(gemm.run(stream)); }
};

template<class Gemm, bool ParallelSplit = false>
int initialize(Plan** output, typename Gemm::Arguments const& args, cudaStream_t stream) {
  auto* plan = new DevicePlan<Gemm>();
  auto status = plan->gemm.can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    delete plan;
    return int(status);
  }
  plan->bytes = Gemm::get_workspace_size(args);
  if (plan->bytes && cudaMalloc(&plan->workspace, plan->bytes) != cudaSuccess) {
    delete plan;
    return -1;
  }
  if constexpr (ParallelSplit) {
    status = plan->gemm.initialize(args, plan->workspace);
  } else {
    status = plan->gemm.initialize(args, plan->workspace, stream);
  }
  if (status != cutlass::Status::kSuccess) {
    delete plan;
    return int(status);
  }
  *output = plan;
  return 0;
}

template<class Block, class Warp>
int create_tiled_plan(Plan** plan, int method, int m, int n, int k, int splits,
                           void* a, void* b, void* out, cudaStream_t stream) {
  using Basic = Universal<Block, Warp, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>;
  using StreamK = Universal<Block, Warp, cutlass::gemm::threadblock::ThreadblockSwizzleStreamK>;
  using Mode = cutlass::gemm::GemmUniversalMode;
  cutlass::gemm::GemmCoord shape(m,n,k);
  if (method == 0) {
    return initialize<Basic>(plan, {Mode::kGemm, shape, 1, {1.f,0.f}, a,b,out,out,
                                     int64_t(m)*k,int64_t(n)*k,int64_t(m)*n,int64_t(m)*n,
                                     k,k,n,n}, stream);
  }
  if (method == 1) {
    return initialize<Parallel<Block, Warp>, true>(plan, {shape, {static_cast<Half*>(a),k},
                                              {static_cast<Half*>(b),k},
                                              {static_cast<Half*>(out),n},
                                              {static_cast<Half*>(out),n},
                                              {1.f,0.f}, splits}, stream);
  }
  if (method == 2) {
    return initialize<StreamK>(plan, {Mode::kGemm, shape, 1, {1.f,0.f}, a,b,out,out,
                                       int64_t(m)*k,int64_t(n)*k,int64_t(m)*n,int64_t(m)*n,
                                       k,k,n,n}, stream);
  }
  return -2;
}

extern "C" int create_plan(Plan** plan, int method, int m, int n, int k, int splits,
                           void* a, void* b, void* out, cudaStream_t stream) {
  // The parallel Split-K wrapper does not validate its vector load/store alignment.
  constexpr int alignment = 8;
  constexpr int alignment_bytes = alignment * sizeof(Half);
  if (n % alignment || k % alignment ||
      reinterpret_cast<uintptr_t>(a) % alignment_bytes ||
      reinterpret_cast<uintptr_t>(b) % alignment_bytes ||
      reinterpret_cast<uintptr_t>(out) % alignment_bytes) {
    return int(cutlass::Status::kErrorMisalignedOperand);
  }
  using cutlass::gemm::GemmShape;
  if (method < 3) {
    return create_tiled_plan<GemmShape<128,128,32>, GemmShape<64,64,32>>(
        plan, method, m, n, k, splits, a, b, out, stream);
  }
  return create_tiled_plan<GemmShape<64,64,32>, GemmShape<32,32,32>>(
      plan, method - 3, m, n, k, splits, a, b, out, stream);
}

extern "C" int run_plan(Plan* plan, cudaStream_t stream) { return plan->run(stream); }
extern "C" size_t workspace_bytes(Plan* plan) { return plan->bytes; }
extern "C" void destroy_plan(Plan* plan) { delete plan; }
