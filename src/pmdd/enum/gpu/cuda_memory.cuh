#ifndef CUDA_MEMORY_CUH_
#define CUDA_MEMORY_CUH_

#include "../../util/stats.hpp"
#include "cuda_error.cuh"

inline bool capture_gpu_memory_used(std::string *reason, long long *used_bytes_out) {
    if (used_bytes_out == NULL) {
        return set_reason(reason, "capture_gpu_memory_used: output pointer is NULL");
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (!cuda_ok(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo", reason)) {
        return false;
    }
    *used_bytes_out = static_cast<long long>(total_bytes) - static_cast<long long>(free_bytes);
    return true;
}

inline bool sample_gpu_memory_peak(std::string *reason, const long long baseline_used_bytes,
                                   long long *peak_used_bytes, long long *peak_reserved_bytes) {
    long long used_bytes = 0;
    if (!capture_gpu_memory_used(reason, &used_bytes)) return false;
    if (peak_reserved_bytes != NULL && used_bytes > *peak_reserved_bytes) {
        *peak_reserved_bytes = used_bytes;
    }

    long long delta_used_bytes = used_bytes - baseline_used_bytes;
    if (delta_used_bytes < 0) {
        delta_used_bytes = 0;
    }
    if (peak_used_bytes != NULL && delta_used_bytes > *peak_used_bytes) {
        *peak_used_bytes = delta_used_bytes;
    }
    return true;
}

// Coupled traversal and its join share one pre-packing baseline.
struct CoupledMemoryPeak {
    long long baseline = 0;
    long long *used;
    long long *reserved;

    explicit CoupledMemoryPeak(EnumerationStats *stats)
        : used(stats ? &stats->gpu_mem_peak_used_bytes : nullptr),
          reserved(stats ? &stats->gpu_mem_peak_reserved_bytes : nullptr) {}

    bool begin(std::string *reason) {
        if (!used) return true;
        if (!capture_gpu_memory_used(reason, &baseline)) return false;
        *used = 0;
        *reserved = baseline;
        return true;
    }

    bool sample(std::string *reason) const {
        return !used || sample_gpu_memory_peak(reason, baseline, used, reserved);
    }
};

#endif
