#ifndef CUDA_TIMING_CUH_
#define CUDA_TIMING_CUH_

#include "../../util/timing.hpp"
#include "cuda_error.cuh"

// A bounded, reusable event pair, enabled when data is non-null.
// end(true) replaces an existing kernel sync; end() follows synchronous
// Thrust calls and adds no synchronization when profiling is disabled.
class CudaTimingContext {
    DeviceTiming *data_;
    double *batch_prepare_;
    std::string *reason_;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
    double *target_ = nullptr;
public:
    CudaTimingContext(DeviceTiming *data, std::string *reason, double *batch_prepare = nullptr)
        : data_(data), batch_prepare_(batch_prepare), reason_(reason) {}
    double *batch_prepare() const { return batch_prepare_; }
    bool begin(double DeviceTiming::*field) {
        if (data_ == nullptr) return true;
        if (target_ != nullptr) return set_reason(reason_, "Nested CUDA timing measurement");
        if (start_ == nullptr && !cuda_ok(cudaEventCreate(&start_), "timing/create start", reason_)) return false;
        if (stop_ == nullptr && !cuda_ok(cudaEventCreate(&stop_), "timing/create stop", reason_)) return false;
        target_ = &(data_->*field);
        return cuda_ok(cudaEventRecord(start_), "timing/start", reason_);
    }
    bool end(bool kernel = false) {
        if (!cuda_ok(cudaGetLastError(), "timed GPU operation", reason_)) return false;
        // Preserve the pre-instrumentation kernel sync, but do not add a
        // device-wide wait after synchronous Thrust operations when disabled.
        if (data_ == nullptr) {
            return !kernel || cuda_ok(cudaDeviceSynchronize(), "GPU kernel", reason_);
        }
        if (target_ == nullptr) return set_reason(reason_, "CUDA timing end without begin");
        if (!cuda_ok(cudaEventRecord(stop_), "timing/stop", reason_) ||
            !cuda_ok(cudaEventSynchronize(stop_), "timing/wait", reason_)) return false;
        float ms = 0.0f;
        if (!cuda_ok(cudaEventElapsedTime(&ms, start_, stop_), "timing/elapsed", reason_)) return false;
        *target_ += static_cast<double>(ms) / 1000.0;
        target_ = nullptr;
        return true;
    }
    ~CudaTimingContext() {
        if (start_ != nullptr) cudaEventDestroy(start_);
        if (stop_ != nullptr) cudaEventDestroy(stop_);
    }
    CudaTimingContext(const CudaTimingContext &) = delete;
    CudaTimingContext &operator=(const CudaTimingContext &) = delete;
};

#endif
