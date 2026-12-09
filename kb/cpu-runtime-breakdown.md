# CPU enumeration runtime breakdown

Use `--save-stats` or `--stats-out <path>` to save the breakdown in JSONL.
The three-line stdout format is unchanged. All `wall_*` fields below are
elapsed seconds measured on the orchestrating thread with `steady_clock`,
including OpenMP scheduling and waiting within the timed parallel region.
They are not sums of per-thread CPU times.

For CPU runs, the following disjoint fields in `metrics` account for
`timing.wall.wall_enumeration_s` (up to JSON rounding):

| Field | Contents |
| --- | --- |
| `wall_propagation_td_s` | Top-down expansion, including candidate generation, fused Pareto filtering/merging, and frontier allocation. Includes cleanup performed inside expansion helpers and the BDD coupled completion filter. |
| `wall_propagation_bu_s` | Bottom-up expansion with fused Pareto filtering/merging, allocation, and previous-layer cleanup. |
| `wall_direction_score_s` | Computing direction-selection scores in coupled enumeration, including parallel reductions. |
| `wall_state_dominance_s` | Problem-specific state dominance; distinct from ordinary Pareto filtering within a frontier. |
| `wall_cutset_sort_s` | Sorting cutset nodes before coupling. |
| `wall_join_s` | Coupling and reduction of partial frontiers, including fused Pareto filtering. |
| `wall_cpu_other_s` | Outer enumeration time minus the phases above: initialization, counters/statistics, cleanup outside expansion, dispatch, and timer bookkeeping. This is a residual, not a separately measured operation. |

`wall_cutset_convolution_s` and `wall_cutset_partial_merge_s` are existing
subcomponents of `wall_join_s`: do **not** add them to the disjoint total.
Convolution includes product generation and local nondominated merging.
Partial merge measures the parallel reduction of thread-local frontiers;
it is zero for serial coupling. Join may also contain small gaps between
these subcomponent timers.

CPU generation and Pareto filtering are interleaved in the existing merge
and convolution routines. These fields deliberately report their combined
wall time, not a standalone dominance-filter cost. Establishing that filtering
is the bottleneck requires additional sampling/profiling. There are no
per-candidate clock calls in this instrumentation.

Top-down-only runs have zero bottom-up, direction-score, and cutset/join
times; bottom-up-only runs have zero top-down and cutset/join times. All CPU
BDD methods and the supported MDD methods (top-down and coupled) are covered.
Shared propagation, direction-score, and state-dominance wall fields are also
used by GPU runs. GPU accounting has additional phases and a separate
`wall_gpu_other_s` residual; see [GPU timing](gpu-runtime-breakdown.md).
CPU-specific cutset convolution/partial-merge and `wall_cpu_other_s` fields
remain zero for GPU runs.

Compilation is separately reported as `timing.wall.wall_compile_s`. Final
lexicographic sorting and file output are outside the existing enumeration
timer and therefore outside this breakdown. Existing historical records
without the new fields cannot recover the missing phase measurements.

Instance reading is recorded separately from DD compilation in JSON schema 2.
See [instance and compilation timing](instance-and-compilation-timing.md) for
field definitions and total-runtime accounting.
