#ifndef ENUMERATION_TIMING_HPP_
#define ENUMERATION_TIMING_HPP_

#include <chrono>

// Device-operation measurements are nested diagnostics, never wall-time summands.
struct DeviceTiming {
    double generation_s = 0.0;
    double filtering_s = 0.0;
    double scan_reduce_s = 0.0;
    double compaction_s = 0.0;
    double sort_s = 0.0;
    double copy_s = 0.0;
};

struct EnumerationTiming {
    double cpu_state_dominance_s = 0.0;
    double cpu_read_s = 0.0;
    double wall_read_s = 0.0;
    double wall_total_s = 0.0;
    double cpu_compile_s = 0.0;
    double cpu_enumeration_s = 0.0;
    double cpu_total_s = 0.0;
    double wall_compile_s = 0.0;
    double wall_enumeration_s = 0.0;
    double wall_propagation_td_s = 0.0;
    double wall_propagation_bu_s = 0.0;
    double wall_direction_score_s = 0.0;
    double wall_cpu_other_s = 0.0;
    double wall_state_dominance_s = 0.0;
    double wall_cutset_sort_s = 0.0;
    double wall_cutset_convolution_s = 0.0;
    double wall_cutset_partial_merge_s = 0.0;
    double wall_pack_transfer_s = 0.0;
    double wall_join_s = 0.0;
    double kernel_expand_td_s = 0.0;
    double kernel_dominance_s = 0.0;
    double kernel_total_s = 0.0;
    double wall_gpu_setup_s = 0.0;
    double wall_frontier_init_s = 0.0;
    double wall_result_transfer_s = 0.0;
    double wall_gpu_other_s = 0.0;
    double wall_host_pack_s = 0.0;
    double wall_initial_upload_s = 0.0;
    double wall_propagation_prepare_s = 0.0;
    double wall_join_prepare_s = 0.0;
    double wall_join_merge_s = 0.0;
    DeviceTiming propagation_device;
    DeviceTiming coupling_device;
    DeviceTiming state_dominance_device;

    void reset() { *this = EnumerationTiming(); }

    void finalize(bool gpu) {
        const double accounted = wall_propagation_td_s + wall_propagation_bu_s +
            wall_direction_score_s + wall_state_dominance_s + wall_cutset_sort_s + wall_join_s;
        if (gpu) {
            wall_host_pack_s = wall_pack_transfer_s - wall_initial_upload_s;
            wall_gpu_other_s = wall_enumeration_s - accounted - wall_gpu_setup_s -
                wall_pack_transfer_s - wall_frontier_init_s - wall_result_transfer_s;
        } else {
            wall_cpu_other_s = wall_enumeration_s - accounted;
        }
    }
};

// Timers are used on the orchestration thread around complete parallel regions.
// stop() supports phases whose outputs must remain in scope afterwards.
class ScopedWallTimer {
    double *seconds_;
    std::chrono::steady_clock::time_point begin_;
public:
    explicit ScopedWallTimer(double *seconds)
        : seconds_(seconds), begin_(std::chrono::steady_clock::now()) {}
    void stop() {
        if (seconds_ != nullptr) {
            *seconds_ += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - begin_).count();
            seconds_ = nullptr;
        }
    }
    ~ScopedWallTimer() { stop(); }
    ScopedWallTimer(const ScopedWallTimer &) = delete;
    ScopedWallTimer &operator=(const ScopedWallTimer &) = delete;
};

#endif
