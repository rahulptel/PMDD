#include <cassert>
#include <cmath>
#include <string>
#include <vector>
#include "../../src/pmdd/util/timing.hpp"
#include "../../src/pmdd/enum/gpu/cuda_timing.cuh"
#include "../../src/pmdd/enum/gpu/cuda_memory.cuh"

static int creates = 0, destroys = 0;
static bool fail_wait = false;
static std::vector<std::string> calls;
static size_t used_bytes = 0;
static bool fail_memory = false;

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    if (fail_memory) return 1;
    *total_bytes = 1024;
    *free_bytes = *total_bytes - used_bytes;
    return cudaSuccess;
}

cudaError_t cudaEventCreate(cudaEvent_t *event) { *event = new int(++creates); return 0; }
cudaError_t cudaEventDestroy(cudaEvent_t event) { delete event; ++destroys; return 0; }
cudaError_t cudaEventRecord(cudaEvent_t) { calls.push_back("record"); return 0; }
cudaError_t cudaEventSynchronize(cudaEvent_t) {
    calls.push_back("wait");
    return fail_wait ? 1 : 0;
}
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t, cudaEvent_t) { *ms = 2.0f; return 0; }
cudaError_t cudaDeviceSynchronize() { calls.push_back("device_wait"); return 0; }
cudaError_t cudaGetLastError() { return 0; }
const char *cudaGetErrorString(cudaError_t) { return "injected error"; }

static void check_memory_peak() {
    EnumerationStats stats;
    CoupledMemoryPeak memory(&stats);
    std::string reason;
    used_bytes = 100;
    assert(memory.begin(&reason));
    used_bytes = 80;
    assert(memory.sample(&reason));
    assert(stats.gpu_mem_peak_used_bytes == 0 && stats.gpu_mem_peak_reserved_bytes == 100);
    used_bytes = 300;
    assert(sample_gpu_memory_peak(&reason, memory.baseline, memory.used, memory.reserved));
    assert(stats.gpu_mem_peak_used_bytes == 200);
    used_bytes = 700;
    assert(memory.sample(&reason));
    used_bytes = 150;
    assert(memory.sample(&reason));
    assert(stats.gpu_mem_peak_used_bytes == 600 && stats.gpu_mem_peak_reserved_bytes == 700);
    fail_memory = true;
    assert(!memory.sample(&reason) && reason.find("cudaMemGetInfo") != std::string::npos);
    assert(!memory.begin(&reason));
    CoupledMemoryPeak disabled(nullptr);
    assert(disabled.begin(&reason) && disabled.sample(&reason));
    fail_memory = false;
}

int main() {
    check_memory_peak();
    EnumerationTiming timing;
    timing.wall_enumeration_s = 20;
    timing.wall_propagation_td_s = 2;
    timing.wall_propagation_bu_s = 3;
    timing.wall_join_s = 5;
    timing.wall_cutset_convolution_s = 4;
    timing.wall_cutset_partial_merge_s = 1;
    timing.finalize(false);
    assert(timing.wall_cpu_other_s == 10); // Nested join components are not added twice.
    timing.wall_pack_transfer_s = 4;
    timing.wall_initial_upload_s = 1;
    timing.wall_frontier_init_s = 1;
    timing.wall_result_transfer_s = 1;
    timing.wall_gpu_setup_s = 1;
    timing.finalize(true);
    assert(timing.wall_gpu_other_s == 3);
    assert(timing.wall_host_pack_s == 3);
    timing.reset();
    assert(timing.wall_join_s == 0 && timing.wall_gpu_other_s == 0);

    double elapsed = 0;
    {
        ScopedWallTimer timer(&elapsed);
        timer.stop();
        const double stopped = elapsed;
        timer.stop();
        assert(elapsed == stopped);
    }

    std::string reason;
    DeviceTiming device;
    {
        CudaTimingContext timer(&device, &reason);
        assert(timer.begin(&DeviceTiming::generation_s));
        calls.push_back("launch");
        assert(timer.end(true));
        assert((calls == std::vector<std::string>{"record", "launch", "record", "wait"}));
        assert(std::abs(device.generation_s - 0.002) < 1e-12);
        assert(timer.begin(&DeviceTiming::filtering_s));
        assert(timer.end());
        assert(creates == 2); // Reuse events; storage does not grow with batches.
        assert(!timer.end()); // Missing begin must not write through a null target.
        assert(timer.begin(&DeviceTiming::scan_reduce_s));
        assert(!timer.begin(&DeviceTiming::copy_s)); // Reject overlapping intervals.
        assert(timer.end());
    }
    assert(destroys == creates);
    {
        CudaTimingContext timer(&device, &reason);
        assert(timer.begin(&DeviceTiming::compaction_s));
        fail_wait = true;
        assert(!timer.end());
        assert(device.compaction_s == 0);
        fail_wait = false;
    }
    assert(destroys == creates);
    const int previous_creates = creates;
    {
        CudaTimingContext disabled(nullptr, &reason);
        assert(disabled.begin(&DeviceTiming::generation_s));
        calls.clear();
        assert(disabled.end());
        assert(calls.empty()); // Synchronous Thrust needs no additional wait.
        assert(disabled.begin(&DeviceTiming::filtering_s));
        assert(disabled.end(true));
        assert((calls == std::vector<std::string>{"device_wait"}));
    }
    assert(creates == previous_creates);
}
