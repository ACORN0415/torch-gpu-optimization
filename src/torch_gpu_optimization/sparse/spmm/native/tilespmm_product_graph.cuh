// Timing helper for a complete SpMM with an output reset and up to three streams.
#include <cstdlib>
#include <cuda_runtime.h>
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#else
extern "C" cudaError_t CUDARTAPI cudaProfilerStart(void);
extern "C" cudaError_t CUDARTAPI cudaProfilerStop(void);
#endif

template <class Launch>
void benchmark_product_graph(void* out, size_t out_bytes, const cudaStream_t (&workers)[3],
                             cudaEvent_t start, cudaEvent_t stop, int repeats, Launch launch) {
    cudaStream_t graph_stream;
    cudaEvent_t ready, done[3];
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    checkCuda(cudaStreamCreateWithFlags(&graph_stream, cudaStreamNonBlocking), "create graph stream");
    checkCuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create reset event");
    for (auto& event : done) {
        checkCuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "create worker event");
    }
    checkCuda(cudaDeviceSynchronize(), "finish native warmup");
    checkCuda(cudaStreamBeginCapture(graph_stream, cudaStreamCaptureModeGlobal), "capture SpMM");
    checkCuda(cudaMemsetAsync(out, 0, out_bytes, graph_stream), "reset independent SpMM output");
    checkCuda(cudaEventRecord(ready, graph_stream), "record reset");
    for (auto worker : workers) {
        checkCuda(cudaStreamWaitEvent(worker, ready), "wait for reset");
    }
    launch();
    for (int i = 0; i < 3; ++i) {
        checkCuda(cudaEventRecord(done[i], workers[i]), "record worker completion");
        checkCuda(cudaStreamWaitEvent(graph_stream, done[i]), "join worker into graph");
    }
    checkCuda(cudaStreamEndCapture(graph_stream, &graph), "end SpMM capture");
    checkCuda(cudaGraphInstantiate(&executable, graph, 0), "instantiate SpMM graph");
    checkCuda(cudaGraphLaunch(executable, graph_stream), "warm SpMM graph");
    checkCuda(cudaStreamSynchronize(graph_stream), "finish graph warmup");

    const bool profile = std::getenv("TILESPMM_PROFILE_PRODUCT") != nullptr;
    if (profile) checkCuda(cudaProfilerStart(), "profiler start");
    checkCuda(cudaEventRecord(start, graph_stream), "start SpMM graph timer");
    for (int i = 0; i < repeats; ++i) {
        checkCuda(cudaGraphLaunch(executable, graph_stream), "replay SpMM");
    }
    checkCuda(cudaEventRecord(stop, graph_stream), "stop SpMM graph timer");
    checkCuda(cudaEventSynchronize(stop), "finish SpMM graph benchmark");
    if (profile) checkCuda(cudaProfilerStop(), "profiler stop");

    checkCuda(cudaGraphExecDestroy(executable), "destroy graph executable");
    checkCuda(cudaGraphDestroy(graph), "destroy graph");
    for (auto event : done) {
        checkCuda(cudaEventDestroy(event), "destroy worker event");
    }
    checkCuda(cudaEventDestroy(ready), "destroy reset event");
    checkCuda(cudaStreamDestroy(graph_stream), "destroy graph stream");
}
