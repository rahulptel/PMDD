# GPU enumeration timing (breakdown version 2)

Request JSONL statistics with `--stats-out <path>` or `--save-stats`.
`timing.breakdown_version` is `2`. All times are seconds. The three-line
stdout format and the existing compilation/enumeration timing keys are unchanged.

## Ownership and helpers

`EnumerationStats::timing` owns an `EnumerationTiming` object in
`src/pmdd/util/timing.hpp`. It contains wall/CPU totals, phase accumulators,
and three `DeviceTiming` groups. Resetting and final accounting live there.
`ScopedWallTimer` is shared by CPU and GPU orchestration and supports an
explicit, idempotent `stop()` when results must remain in scope.

`CudaTimingContext` in `src/pmdd/enum/gpu/cuda_timing.cuh` owns a reusable
event pair and writes to one `DeviceTiming` group. Shared layer helpers and
coupling helpers receive the context; there is no global timing state.
The BDD state-dominance path passes its context through the existing
`LayerDominanceContext`. CUDA headers are not required by CPU-only builds.

Event storage is bounded: two events per context, created lazily and reused.
For kernels, the stop event is recorded immediately after launch, before
waiting. Event synchronization replaces the existing kernel synchronization.
Thrust calls retain their synchronous execution policy; event intervals around
them can include host dispatch/return gaps. These are device-operation event
intervals, not a claim to measure every kernel's isolated execution time.
Errors propagate through the existing failure return/reason mechanism.

## Complete wall-clock accounting

The following `metrics` fields are disjoint and sum to
`timing.wall.wall_enumeration_s`, up to six-decimal JSON rounding:

| Field | Boundary |
| --- | --- |
| `wall_gpu_setup_s` | Device availability checks and device selection. Deferred CUDA initialization is charged where it actually occurs. |
| `wall_pack_transfer_s` | Complete DD packing and initial device-array allocation/upload. |
| `wall_frontier_init_s` | Root/terminal frontier initialization, including allocations and scans. |
| `wall_propagation_td_s` | Top-down layer expansion, including generation, Pareto filtering, compaction, and batch processing. |
| `wall_propagation_bu_s` | Corresponding bottom-up expansion in coupled enumeration. |
| `wall_direction_score_s` | Coupled direction-selection scoring, including its device work and scalar retrieval. |
| `wall_state_dominance_s` | Separate problem-specific state dominance in the supported BDD top-down path. |
| `wall_cutset_sort_s` | CPU-only field; zero on GPU, whose cutset preparation is included in join. |
| `wall_join_s` | Complete cutset preparation and batched coupling, ending before final host retrieval. |
| `wall_result_transfer_s` | Final frontier/offset retrieval and host frontier construction. |
| `wall_gpu_other_s` | Residual: total enumeration minus the phases above. Includes remaining statistics collection, cleanup, dispatch, and timer overhead. |

Compilation remains separate. Final lexicographic sorting and file output
remain outside the existing enumeration timer. Timers account for elapsed
wall time, not sums of CPU-thread time.

The following wall measurements are **nested**, not additional summands:

- `wall_initial_upload_s`: device-vector assignments during DD packing,
  including allocation and transfer. It does not include later frontier
  initialization or transfers inside propagation/coupling.
- `wall_host_pack_s`: packing total minus initial upload time, including host
  construction, allocation, destruction, and intervening bookkeeping.
- `wall_propagation_prepare_s`: batch-boundary selection and batch metadata
  preparation in batched expansion, including associated allocations/scans.
- `wall_join_prepare_s`: initial cutset preparation/sorting plus per-batch
  metadata preparation and upload.
- `wall_join_merge_s`: merging each cleaned batch into the running frontier,
  including its filtering, compaction, and copy operations.

These definitions cover BDD/MDD top-down and coupled execution. Unsupported
or unexecuted phases are zero. The CPU convolution/partial-merge fields are
not populated by GPU execution.

## Nested device-operation diagnostics

`timing.device_operations` has `propagation`, `coupling`, and
`state_dominance` groups. Each has:

| Field | Operations |
| --- | --- |
| `generation_s` | Candidate/product materialization and counts; state-dominance pair/size construction; cutset priority-score generation. |
| `filtering_s` | Pareto marking kernels, including batch/global comparisons; state-dominance marking in its separate group. |
| `scan_reduce_s` | Instrumented prefix scans and reductions used by the algorithm. |
| `compaction_s` | Survivor scatter kernels and compacting `copy_if` operations. |
| `sort_s` | Instrumented device sorting. |
| `copy_s` | Instrumented device copies, concatenation, and gathers. |

Propagation device measurements aggregate top-down and bottom-up work;
their wall times are separate. Device fields do not include all allocations,
initialization, transfers, or diagnostic-statistic reductions. They are
neither a complete device-time total nor extra wall-clock summands.
For CPU runs and GPU runs without `--profile`, `device_operations` is `null`.

The old `timing.kernel.kernel_expand_td_s`, `kernel_dominance_s`, and
`kernel_total_s` fields had incompatible coverage across GPU paths. They
are now `null` on GPU runs rather than silently receiving new meanings.
Consumers must use the versioned device-operation groups instead. CPU
records retain zero for these legacy fields.

Detailed CUDA event instrumentation is off by default. Use `--profile` with
`--backend gpu` to enable it. Coarse wall-clock phases, counters, and memory
sampling remain available in both modes. `--save-stats` controls serialization;
it does not enable detailed profiling. JSON `identity.profile` records the flag.
CPU runs reject `--profile`, since detailed CPU profiling is not implemented.

Without profiling, explicit kernels retain their existing error checks and
synchronization, while synchronous Thrust calls gain no extra device-wide wait.
With profiling, event recording and waits add overhead: compare the same input,
method, batch caps, and resource settings with/without `--profile`, using repeated
runs and alternating mode order. Compare `timing.wall.wall_enumeration_s` and
verify saved frontiers agree. No profiling-overhead result has been measured yet.

For example (use a binary built for the instance's objective count):

```sh
resources/bin/pmdd/multiobj_nobjs3 data/3/knapsack/KP_p-3_n-10_ins-1.dat 1 3 0 --backend gpu --stats-out normal.jsonl
resources/bin/pmdd/multiobj_nobjs3 data/3/knapsack/KP_p-3_n-10_ins-1.dat 1 3 0 --backend gpu --profile --stats-out profiled.jsonl
```

## GPU memory

Both profiling modes report sampled byte counts in `memory.gpu`.
`gpu_mem_peak_used_bytes` is the largest increase over device usage measured
after CUDA setup and before packing the diagram, floored at zero.
`gpu_mem_peak_reserved_bytes` is the highest observed total usage on the
visible device, including the baseline. It can include other processes.
The fields describe the same samples and should not be added together.

Coupled BDD and MDD runs share the baseline through both propagation directions
and the cutset join. Samples cover the uploaded diagram and initial frontiers,
layer candidates and compacted outputs, cutset preparation, materialized
products, compaction scratch space, and the growing merged frontier.
These are `cudaMemGetInfo` snapshots. Short-lived allocations between samples
can be missed, and a small instance may show zero incremental usage.

Earlier coupled MDD runs left both fields at zero. Earlier coupled BDD runs
started measuring after packing and did not sample inside the join. Use fresh
runs for comparisons that depend on these peaks.

## Work counters

PMDD JSONL records with top-level `work_version: 2` use the same definitions
on CPU and GPU. This version is independent of the timing schema.

- `work_candidates_total` counts propagation candidates. Its peak is the
  largest count in one layer.
- `work_join_products_total` counts cutset products. Add it to propagation
  candidates for total generated candidates.
- `work_frontier_survivors_total` sums the surviving points across expanded
  layers and, for coupled enumeration, the final joined frontier once.
  `work_frontier_peak_points` is the largest of those counts. Intermediate
  batch frontiers are excluded from both counters.

Earlier coupled GPU records without this marker included join products in
`work_candidates_total`. Subtract `work_join_products_total` to recover the
propagation count. Historical survivor totals and peaks can depend on batch
boundaries and generally cannot be converted from aggregate counts alone.
CPU and top-down records already used the current definitions.

## Verification

Host-only helper/accounting test (uses a fake CUDA runtime, not a GPU):

```sh
g++ -std=c++11 -Itests/pmdd/fake_cuda tests/pmdd/timing_test.cpp -o /tmp/pmdd-timing-test
/tmp/pmdd-timing-test
g++ -std=c++11 -fopenmp tests/pmdd/profile_cli_test.cpp src/pmdd/util/cli_parser.cpp -o /tmp/pmdd-profile-cli-test
/tmp/pmdd-profile-cli-test
```

Exact-frontier and JSON/accounting regression checks, with a 3-objective
OpenMP build:

```sh
python3 tests/pmdd/check_runtime_timings.py /path/to/multiobj_nobjs3 --reference /path/to/previous/binary
```

On a CUDA machine, use a CUDA-enabled binary and add `--gpu`. This exercises
profiling on/off and forced-small-batch top-down/coupled execution for knapsack,
set packing, and TSP, comparing GPU frontiers with CPU reference runs.

Instance reading is recorded separately from DD compilation in JSON schema 2.
See [instance and compilation timing](instance-and-compilation-timing.md) for
field definitions and total-runtime accounting.
