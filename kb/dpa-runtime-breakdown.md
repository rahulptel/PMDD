# DPA runtime accounting

Both DPA-TS and DPA-A now write `runtime_timing_version: 2` and labeled
CPU/wall component measurements into the `.sol` footer, after `---`.
Frontier rows and the final `<value> seconds` runtime line retain their format.

| Component | Boundary |
| --- | --- |
| `read` | `cplex.importModel`: LP import, including CPLEX's parsing/model import work. |
| `initialization` | Solver-object construction, import-container setup, objective/constraint extraction, internal model construction and CPLEX extraction. |
| `preprocessing` | Initial global bounds (including initial CPLEX solves) and initial box-list construction. |
| `enumeration` | `ComputeNondominatedSet`, matching the old runtime region. |
| `total` | Sum of all four components. |

Fields use `wall_<component>_s` and `cpu_<component>_s`, in seconds with six
decimal places. Wall time uses `steady_clock`; CPU time uses `std::clock`.
The CLI times solver construction before import, including member construction
such as the CPLEX environment. This caller measurement is required if using
`DefiningPoint` from another entry point and expecting the same total.

`RunTime` and the final `<value> seconds` line now contain **total wall time**.
The existing `scripts/summarize_pareto_enumeration.py` parser reads that line,
so new results automatically include import, initialization, and initial bounds.
Logging, solution-file output, command-line parsing, and final destruction are
excluded, consistent with excluding output from PMDD benchmark totals. The total
is a sum of stage intervals, not whole-process elapsed time. Timings are exported
for successfully completed runs; failed or externally terminated runs do not
acquire a successful runtime record.

Historical files without the version marker still contain enumeration-only
runtime. Their missing preprocessing costs cannot be recovered from the runtime
line: rerun them for the corrected DPA comparison and avoid mixing the two timing
conventions in the same results table.

Verification used CPLEX 12.10: both variants were compared against the previous
implementation on small three-objective knapsack and TSP LPs. Exact frontier rows
were unchanged, CPU/wall components summed to their totals, and the existing
runtime parser returned `wall_total_s` from new files.
