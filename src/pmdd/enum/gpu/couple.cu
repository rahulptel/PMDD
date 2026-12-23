// ----------------------------------------------------------
// BDD/MDD cutset join and global Pareto filtering.
// enum.cu selects the meeting layer and passes both frontiers here.
// ----------------------------------------------------------

#include "enum_types.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iostream>
#include <vector>

#include <cuda_runtime.h>

#include "../multiobj_enum.hpp"
#include "dominance_utils.cuh"
#include "enum_types.cuh"

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

namespace {

constexpr int kThreadsPerBlock = 128;

__host__ __device__ inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

struct HasBothFrontiers {
    const int *td_off;
    const int *bu_off;

    __host__ __device__ bool operator()(int node) const {
        return (td_off[node + 1] - td_off[node]) > 0 && (bu_off[node + 1] - bu_off[node]) > 0;
    }
};

struct FrontierSumScore {
    const int *td_off;
    const int *bu_off;

    __host__ __device__ long long operator()(int node) const {
        return static_cast<long long>(td_off[node + 1] - td_off[node]) +
               static_cast<long long>(bu_off[node + 1] - bu_off[node]);
    }
};

// ---------------------------------------------------------------
// Cutset coupling kernels for BDD and MDD
// ---------------------------------------------------------------

__global__ void compact_alive_points_kernel(const int *alive, const int *prefix,
                                            const ObjType *in_pts, ObjType *out_pts, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !alive[i])
        return;
    const int oi = prefix[i];
    for (int o = 0; o < NOBJS; ++o)
        out_pts[oi * NOBJS + o] = in_pts[i * NOBJS + o];
}

// Cartesian product: for each node, td[i] + bu[j] for all pairs
__global__ void materialize_cutset_products_kernel(const ObjType *td_pts, const int *td_off,
                                                   const ObjType *bu_pts, const int *bu_off,
                                                   const int *td_sz, const int *bu_sz,
                                                   const int *prod_off, int num_nodes,
                                                   ObjType *out) {
    const int node = blockIdx.x;
    if (node >= num_nodes)
        return;
    const int ts = td_sz[node], bs = bu_sz[node];
    const int total = ts * bs;
    if (total <= 0)
        return;
    const int tbase = td_off[node], bbase = bu_off[node];
    const int obase = prod_off[node];

    for (int p = threadIdx.x; p < total; p += blockDim.x) {
        const int ti = p / bs, bi = p % bs;
        const int oi = obase + p;
#pragma unroll
        for (int o = 0; o < NOBJS; ++o)
            out[oi * NOBJS + o] =
                td_pts[(tbase + ti) * NOBJS + o] + bu_pts[(bbase + bi) * NOBJS + o];
    }
}

// Global dominance filter across all points (single flat array)
__global__ void mark_globally_dominated_kernel(const ObjType *points, int num_points, int *alive) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (i < num_points);

    ObjType pi[NOBJS];
    if (valid) {
#pragma unroll
        for (int o = 0; o < NOBJS; ++o)
            pi[o] = points[i * NOBJS + o];
    }

    bool dom = false;
    __shared__ ObjType sh[kThreadsPerBlock * NOBJS];
    for (int jb = 0; jb < num_points; jb += blockDim.x) {
        const int jl = jb + threadIdx.x;
        if (jl < num_points) {
#pragma unroll
            for (int o = 0; o < NOBJS; ++o)
                sh[threadIdx.x * NOBJS + o] = points[jl * NOBJS + o];
        }
        __syncthreads();
        if (valid && !dom) {
            const int tc = min(num_points - jb, (int)blockDim.x);
            for (int jj = 0; jj < tc && !dom; ++jj) {
                const int gj = jb + jj;
                if (gj == i)
                    continue;
                bool ge = true, strict = false;
#pragma unroll
                for (int o = 0; o < NOBJS; ++o) {
                    ge = ge && (sh[jj * NOBJS + o] >= pi[o]);
                    strict = strict || (sh[jj * NOBJS + o] > pi[o]);
                }
                if (ge && (strict || gj < i))
                    dom = true;
            }
        }
        __syncthreads();
    }
    if (valid)
        alive[i] = dom ? 0 : 1;
}

// Discard candidates dominated by or equal to a point in the running
// frontier. On equality the existing copy survives.
__global__ void mark_dominated_or_equal_by_frontier_kernel(const ObjType *candidates, int num_cand,
                                                           const ObjType *frontier,
                                                           int num_frontier, int *alive) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (i < num_cand);

    ObjType ci[NOBJS];
    if (valid) {
#pragma unroll
        for (int o = 0; o < NOBJS; ++o)
            ci[o] = candidates[i * NOBJS + o];
    }

    bool dom = false;
    __shared__ ObjType sh[kThreadsPerBlock * NOBJS];
    for (int jb = 0; jb < num_frontier; jb += blockDim.x) {
        const int jl = jb + threadIdx.x;
        if (jl < num_frontier) {
#pragma unroll
            for (int o = 0; o < NOBJS; ++o)
                sh[threadIdx.x * NOBJS + o] = frontier[jl * NOBJS + o];
        }
        __syncthreads();
        if (valid && !dom) {
            const int tc = min(num_frontier - jb, (int)blockDim.x);
            for (int jj = 0; jj < tc && !dom; ++jj) {
                bool ge = true;
#pragma unroll
                for (int o = 0; o < NOBJS; ++o) {
                    ge = ge && (sh[jj * NOBJS + o] >= ci[o]);
                }
                if (ge)
                    dom = true;
            }
        }
        __syncthreads();
    }
    if (valid)
        alive[i] = dom ? 0 : 1;
}

// Check which frontier points are dominated by any of the new candidates
// alive[i] = 0 if some candidate strictly dominates frontier[i], else 1.
__global__ void mark_frontier_dominated_by_batch_kernel(const ObjType *frontier, int num_frontier,
                                                        const ObjType *candidates, int num_cand,
                                                        int *alive) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = (i < num_frontier);

    ObjType fi[NOBJS];
    if (valid) {
#pragma unroll
        for (int o = 0; o < NOBJS; ++o)
            fi[o] = frontier[i * NOBJS + o];
    }

    bool dom = false;
    __shared__ ObjType sh[kThreadsPerBlock * NOBJS];
    for (int jb = 0; jb < num_cand; jb += blockDim.x) {
        const int jl = jb + threadIdx.x;
        if (jl < num_cand) {
#pragma unroll
            for (int o = 0; o < NOBJS; ++o)
                sh[threadIdx.x * NOBJS + o] = candidates[jl * NOBJS + o];
        }
        __syncthreads();
        if (valid && !dom) {
            const int tc = min(num_cand - jb, (int)blockDim.x);
            for (int jj = 0; jj < tc && !dom; ++jj) {
                bool ge = true, strict = false;
#pragma unroll
                for (int o = 0; o < NOBJS; ++o) {
                    ge = ge && (sh[jj * NOBJS + o] >= fi[o]);
                    strict = strict || (sh[jj * NOBJS + o] > fi[o]);
                }
                if (ge && strict)
                    dom = true;
            }
        }
        __syncthreads();
    }
    if (valid)
        alive[i] = dom ? 0 : 1;
}

// Host helpers for compaction, batch pruning and frontier merging

bool compact_points_by_alive(thrust::device_vector<ObjType> &points, int &num_points,
                             const thrust::device_vector<int> &alive, int live_points,
                             const char *kernel_name, std::string *reason, CudaTimingContext &timer,
                             const CoupledMemoryPeak &memory) {
    if (live_points == num_points) {
        return memory.sample(reason);
    }

    thrust::device_vector<int> prefix(num_points, 0);
    if (!timer.begin(&DeviceTiming::scan_reduce_s)) return false;
    thrust::exclusive_scan(alive.begin(), alive.end(), prefix.begin());
    if (!timer.end()) return false;

    thrust::device_vector<ObjType> compacted(live_points * NOBJS);
    // Sample before swapping out the source, while flags and prefix are live.
    if (!memory.sample(reason)) return false;
    if (live_points > 0) {
        if (!timer.begin(&DeviceTiming::compaction_s)) return false;
        compact_alive_points_kernel<<<ceil_div(num_points, kThreadsPerBlock), kThreadsPerBlock>>>(
            thrust::raw_pointer_cast(alive.data()), thrust::raw_pointer_cast(prefix.data()),
            thrust::raw_pointer_cast(points.data()), thrust::raw_pointer_cast(compacted.data()),
            num_points);
        if (!timer.end(true))
            return false;
    }

    points.swap(compacted);
    num_points = live_points;
    return true;
}

bool self_prune_points(thrust::device_vector<ObjType> &points, int &num_points,
                       std::string *reason, CudaTimingContext &timer,
                       const CoupledMemoryPeak &memory) {
    if (num_points <= 1) {
        return true;
    }

    thrust::device_vector<int> alive(num_points, 0);
    if (!timer.begin(&DeviceTiming::filtering_s)) return false;
    mark_globally_dominated_kernel<<<ceil_div(num_points, kThreadsPerBlock), kThreadsPerBlock>>>(
        thrust::raw_pointer_cast(points.data()), num_points,
        thrust::raw_pointer_cast(alive.data()));
    if (!timer.end(true))
        return false;

    if (!timer.begin(&DeviceTiming::scan_reduce_s)) return false;
    const int live_points = thrust::reduce(alive.begin(), alive.end(), 0);
    if (!timer.end()) return false;
    return compact_points_by_alive(points, num_points, alive, live_points,
                                   "local_self_prune_compact", reason, timer, memory);
}

bool merge_clean_points_into_frontier(thrust::device_vector<ObjType> &frontier, int &frontier_size,
                                      thrust::device_vector<ObjType> &incoming, int &incoming_size,
                                      std::string *reason, CudaTimingContext &timer,
                                      const CoupledMemoryPeak &memory) {
    if (incoming_size <= 0) {
        return true;
    }

    if (frontier_size <= 0) {
        frontier.swap(incoming);
        frontier_size = incoming_size;
        incoming_size = 0;
        return true;
    }

    thrust::device_vector<int> alive_new(incoming_size, 0);
    if (!timer.begin(&DeviceTiming::filtering_s)) return false;
    mark_dominated_or_equal_by_frontier_kernel<<<ceil_div(incoming_size, kThreadsPerBlock),
                                                 kThreadsPerBlock>>>(
        thrust::raw_pointer_cast(incoming.data()), incoming_size,
        thrust::raw_pointer_cast(frontier.data()), frontier_size,
        thrust::raw_pointer_cast(alive_new.data()));
    if (!timer.end(true))
        return false;

    if (!timer.begin(&DeviceTiming::scan_reduce_s)) return false;
    const int kept_new = thrust::reduce(alive_new.begin(), alive_new.end(), 0);
    if (!timer.end()) return false;
    if (!compact_points_by_alive(incoming, incoming_size, alive_new, kept_new, "merge_compact_new",
                                 reason, timer, memory)) {
        return false;
    }
    if (incoming_size <= 0) {
        return true;
    }

    int kept_frontier = frontier_size;
    thrust::device_vector<int> alive_old(frontier_size, 0);
    if (!timer.begin(&DeviceTiming::filtering_s)) return false;
    mark_frontier_dominated_by_batch_kernel<<<ceil_div(frontier_size, kThreadsPerBlock),
                                              kThreadsPerBlock>>>(
        thrust::raw_pointer_cast(frontier.data()), frontier_size,
        thrust::raw_pointer_cast(incoming.data()), incoming_size,
        thrust::raw_pointer_cast(alive_old.data()));
    if (!timer.end(true))
        return false;

    if (!timer.begin(&DeviceTiming::scan_reduce_s)) return false;
    kept_frontier = thrust::reduce(alive_old.begin(), alive_old.end(), 0);
    if (!timer.end()) return false;
    if (!compact_points_by_alive(frontier, frontier_size, alive_old, kept_frontier,
                                 "merge_compact_old", reason, timer, memory)) {
        return false;
    }

    const int new_total = frontier_size + incoming_size;
    frontier.resize(new_total * NOBJS);
    if (!memory.sample(reason)) return false;
    if (!timer.begin(&DeviceTiming::copy_s)) return false;
    thrust::copy_n(incoming.begin(), incoming_size * NOBJS,
                   frontier.begin() + frontier_size * NOBJS);
    if (!timer.end()) return false;
    frontier_size = new_total;
    incoming.clear();
    incoming_size = 0;
    return true;
}

} // anonymous namespace

// ---------------------------------------------------------------
// Pair prefixes and suffixes only at the same cutset node. Batch the
// Cartesian products and merge surviving points into one global frontier.
// ---------------------------------------------------------------

ParetoFrontier *couple_cutsets_cuda(int cutset_nodes,
                                    const thrust::device_vector<int> &d_td_offsets,
                                    const thrust::device_vector<ObjType> &d_td_points,
                                    const thrust::device_vector<int> &d_bu_offsets,
                                    const thrust::device_vector<ObjType> &d_bu_points,
                                    EnumerationStats *stats, std::string *reason,
                                    long long gpu_max_prod, const CoupledMemoryPeak &memory) {

    CudaTimingContext timer(stats != NULL && stats->profile ? &stats->timing.coupling_device : NULL, reason);
    ScopedWallTimer join_timer(stats != NULL ? &stats->timing.wall_join_s : NULL);
    ScopedWallTimer prepare_timer(stats != NULL ? &stats->timing.wall_join_prepare_s : NULL);

    thrust::host_vector<int> h_td_off = d_td_offsets;
    thrust::host_vector<int> h_bu_off = d_bu_offsets;

    long long total_products = 0;
    for (int i = 0; i < cutset_nodes; ++i) {
        int ts = h_td_off[i + 1] - h_td_off[i];
        int bs = h_bu_off[i + 1] - h_bu_off[i];
        long long p = (long long)ts * bs;
        total_products += p;
    }
    if (stats != NULL) {
        stats->work_join_products_total += total_products;
    }

    // Collect nonzero nodes and sort on device by CPU-like cutset priority:
    // td frontier size + bu frontier size (largest first).
    thrust::device_vector<int> d_all_nodes(cutset_nodes);
    if (!timer.begin(&DeviceTiming::copy_s)) return NULL;
    thrust::copy(thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(cutset_nodes),
                 d_all_nodes.begin());
    if (!timer.end()) return NULL;

    thrust::device_vector<int> d_nz_nodes(cutset_nodes);
    HasBothFrontiers has_both{thrust::raw_pointer_cast(d_td_offsets.data()),
                              thrust::raw_pointer_cast(d_bu_offsets.data())};
    if (!timer.begin(&DeviceTiming::compaction_s)) return NULL;
    auto nz_end =
        thrust::copy_if(d_all_nodes.begin(), d_all_nodes.end(), d_nz_nodes.begin(), has_both);
    if (!timer.end()) return NULL;
    d_nz_nodes.resize(static_cast<int>(nz_end - d_nz_nodes.begin()));

    thrust::device_vector<long long> d_nz_scores(d_nz_nodes.size());
    FrontierSumScore score_fn{thrust::raw_pointer_cast(d_td_offsets.data()),
                              thrust::raw_pointer_cast(d_bu_offsets.data())};
    if (!timer.begin(&DeviceTiming::generation_s)) return NULL;
    thrust::transform(d_nz_nodes.begin(), d_nz_nodes.end(), d_nz_scores.begin(), score_fn);
    if (!timer.end()) return NULL;
    if (!timer.begin(&DeviceTiming::sort_s)) return NULL;
    thrust::sort_by_key(d_nz_scores.begin(), d_nz_scores.end(), d_nz_nodes.begin(),
                        thrust::greater<long long>());
    if (!timer.end()) return NULL;

    thrust::host_vector<int> h_nz_nodes = d_nz_nodes;
    std::vector<int> nz_nodes(h_nz_nodes.begin(), h_nz_nodes.end());

    prepare_timer.stop();
    if (!memory.sample(reason)) return NULL;

    // Running frontier stored on device
    thrust::device_vector<ObjType> d_frontier_pts;
    int frontier_size = 0;

    const long long MAX_BATCH_PRODUCTS = gpu_max_prod;

    // Batch whole nodes. If one prefix/suffix product exceeds --max-prod,
    // process that node alone so the loop always advances.
    int batch_begin = 0;
    while (batch_begin < static_cast<int>(nz_nodes.size())) {
        ScopedWallTimer batch_timer(stats != NULL ? &stats->timing.wall_join_prepare_s : NULL);
        long long bprod_total = 0;
        int batch_end = batch_begin;
        while (batch_end < static_cast<int>(nz_nodes.size())) {
            const int ni = nz_nodes[batch_end];
            const long long p = static_cast<long long>(h_td_off[ni + 1] - h_td_off[ni]) *
                                static_cast<long long>(h_bu_off[ni + 1] - h_bu_off[ni]);
            if (bprod_total + p > MAX_BATCH_PRODUCTS && bprod_total > 0)
                break;
            bprod_total += p;
            ++batch_end;
        }
        if (bprod_total == 0) {
            batch_begin = batch_end;
            continue;
        }

        const int batch_node_count = batch_end - batch_begin;
        std::vector<int> h_btd_off(batch_node_count), h_bbu_off(batch_node_count);
        std::vector<int> h_btd_sz(batch_node_count), h_bbu_sz(batch_node_count);
        std::vector<int> h_bprod_off(batch_node_count + 1, 0);
        for (int j = 0; j < batch_node_count; ++j) {
            const int ni = nz_nodes[batch_begin + j];
            h_btd_off[j] = h_td_off[ni];
            h_bbu_off[j] = h_bu_off[ni];
            h_btd_sz[j] = h_td_off[ni + 1] - h_td_off[ni];
            h_bbu_sz[j] = h_bu_off[ni + 1] - h_bu_off[ni];
            h_bprod_off[j + 1] = h_bprod_off[j] + h_btd_sz[j] * h_bbu_sz[j];
        }

        const int batch_product_count = h_bprod_off[batch_node_count];

        thrust::device_vector<int> d_btd_off(h_btd_off.begin(), h_btd_off.end());
        thrust::device_vector<int> d_bbu_off(h_bbu_off.begin(), h_bbu_off.end());
        thrust::device_vector<int> d_btd_sz(h_btd_sz.begin(), h_btd_sz.end());
        thrust::device_vector<int> d_bbu_sz(h_bbu_sz.begin(), h_bbu_sz.end());
        thrust::device_vector<int> d_bprod_off(h_bprod_off.begin(), h_bprod_off.end());

        batch_timer.stop();
        thrust::device_vector<ObjType> d_batch_points(batch_product_count * NOBJS, 0);
        if (!memory.sample(reason)) return NULL;
        if (!timer.begin(&DeviceTiming::generation_s)) return NULL;
        materialize_cutset_products_kernel<<<batch_node_count, kThreadsPerBlock>>>(
            thrust::raw_pointer_cast(d_td_points.data()),
            thrust::raw_pointer_cast(d_btd_off.data()),
            thrust::raw_pointer_cast(d_bu_points.data()),
            thrust::raw_pointer_cast(d_bbu_off.data()), thrust::raw_pointer_cast(d_btd_sz.data()),
            thrust::raw_pointer_cast(d_bbu_sz.data()), thrust::raw_pointer_cast(d_bprod_off.data()),
            batch_node_count, thrust::raw_pointer_cast(d_batch_points.data()));
        if (!timer.end(true))
            return NULL;

        // Products now represent complete paths, so dominance applies across
        // nodes. Filter against earlier batches before the pairwise batch scan.
        int batch_frontier_size = batch_product_count;
        if (frontier_size > 0) {
            thrust::device_vector<int> alive_batch(batch_frontier_size, 0);
            if (!timer.begin(&DeviceTiming::filtering_s)) return NULL;
            mark_dominated_or_equal_by_frontier_kernel<<<
                ceil_div(batch_frontier_size, kThreadsPerBlock), kThreadsPerBlock>>>(
                thrust::raw_pointer_cast(d_batch_points.data()), batch_frontier_size,
                thrust::raw_pointer_cast(d_frontier_pts.data()), frontier_size,
                thrust::raw_pointer_cast(alive_batch.data()));
            if (!timer.end(true))
                return NULL;

            if (!timer.begin(&DeviceTiming::scan_reduce_s)) return NULL;
            const int kept_batch = thrust::reduce(alive_batch.begin(), alive_batch.end(), 0);
            if (!timer.end()) return NULL;
            if (!compact_points_by_alive(d_batch_points, batch_frontier_size, alive_batch,
                                         kept_batch, "batch_filter_global_compact", reason, timer, memory)) {
                return NULL;
            }
        }

        if (!self_prune_points(d_batch_points, batch_frontier_size, reason, timer, memory)) {
            return NULL;
        }
        ScopedWallTimer merge_timer(stats != NULL ? &stats->timing.wall_join_merge_s : NULL);
        if (!merge_clean_points_into_frontier(d_frontier_pts, frontier_size, d_batch_points,
                                              batch_frontier_size, reason, timer, memory)) {
            return NULL;
        }
        merge_timer.stop();

        batch_begin = batch_end;
    }
    join_timer.stop();

    // Later batches can dominate earlier survivors. Count the final join once,
    // keeping its products separate from propagation candidates as on CPU.
    if (stats != NULL) {
        stats->work_frontier_survivors_total += frontier_size;
        stats->work_frontier_peak_points =
            std::max(stats->work_frontier_peak_points, static_cast<long long>(frontier_size));
    }

    ScopedWallTimer result_timer(stats != NULL ? &stats->timing.wall_result_transfer_s : NULL);
    // Copy final frontier to host
    ParetoFrontier *frontier = new ParetoFrontier;
    frontier->sols.resize(frontier_size * NOBJS, 0);
    if (frontier_size > 0) {
        thrust::host_vector<ObjType> h_res(d_frontier_pts.begin(),
                                           d_frontier_pts.begin() + frontier_size * NOBJS);
        std::copy(h_res.begin(), h_res.end(), frontier->sols.begin());
    }

    if (reason)
        reason->clear();
    return frontier;
}
