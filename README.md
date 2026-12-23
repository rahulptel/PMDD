# Parallel Multiobjective Decision Diagrams

Parallel Multiobjective Decision Diagrams (`PMDD`) computes exact Pareto frontiers
for multiobjective optimization by combining decision-diagram representations
with parallel frontier enumeration. Supported problem classes are represented as
binary or multivalued decision diagrams, and the enumeration algorithms run on
parallel CPU and GPU backends.

The active parallel decision-diagram implementation now lives under `src/pmdd`.
Baseline implementations used for comparison live under `src/baseline`.

The main PMDD executable is compiled for a fixed number of objectives:

```bash
multiobj_nobjs<NUM_OBJS>
```

For example, a 3-objective build produces `multiobj_nobjs3`. Use a binary whose
`NUM_OBJS` matches the objective count in the input instance.

## Project Layout

```text
.
|-- data/                         # Benchmark/test instances grouped by objective count (3..7)
|   `-- dd2dpa.py                 # Converts .dat instances to DPA-compatible .lp files
|-- run/                          # Benchmark table generator and local/cluster runners
|   |-- gen_table.py              # Generates experiment tables under run/local and run/cc
|   |-- local/                    # Local benchmark tables and filtered runner (run_local.sh)
|   `-- cc/                       # Compute Canada Slurm farm configs, scripts, and tables
|-- scripts/                      # Post-processing scripts (CSV/LaTeX runtime summaries)
|-- src/
|   |-- pmdd/                     # Active parallel decision-diagram implementation
|   |   |-- makefile              # PMDD build file
|   |   |-- compile_all           # Helper script for NUM_OBJS=3..7 builds
|   |   |-- main.cpp              # CLI entry point and problem dispatch
|   |   |-- bdd/                  # BDD structures and constructors
|   |   |-- mdd/                  # MDD structures and TSP constructor
|   |   |-- instances/            # Knapsack, set packing, independent set, TSP parsers
|   |   |-- enum/                 # Pareto frontier enumeration
|   |   |   |-- cpu/              # CPU top-down, bottom-up, and coupled algorithms
|   |   |   `-- gpu/              # CUDA kernels/wrappers and CPU-only stubs
|   |   `-- util/                 # CLI parsing, output, stats, timing, OpenMP helpers
|   `-- baseline/
|       |-- README.md             # Baseline-specific build, run, and timing details
|       |-- dd/                   # Decision-diagram/network-model baseline
|       `-- dpa/                  # Defining-point algorithm baseline
|-- resources/bin/pmdd/           # Generated PMDD binaries (gitignored)
|-- resources/bin/baseline/dd/    # Generated DD baseline binaries (gitignored)
|-- resources/bin/baseline/dpa/   # Generated DPA baseline binary (gitignored)
`-- outputs/                      # Local/cluster run outputs (gitignored)
```

The currently wired PMDD problem types are:

- `1`: multiobjective knapsack, represented as a BDD.
- `2`: multiobjective set packing, converted to an independent-set BDD.
- `3`: multiobjective TSP, represented as an MDD.

The available PMDD enumeration methods are:

- `1`: top-down BFS frontier propagation.
- `2`: bottom-up BFS frontier propagation.
- `3`: dynamic layer cutset coupling.

## PMDD Build

Builds are controlled by `src/pmdd/makefile`. Run `make` from `src/pmdd`, or use
`make -C src/pmdd` from the repository root.

Important options:

- `NUM_OBJS=<N>`: compile-time objective dimension. Default: `3`.
- `ENABLE_CUDA=0|1`: include CUDA kernels. Default: `1`.
- `ENABLE_OPENMP=0|1`: include OpenMP CPU parallelism. Default: `1`.
- `machine=cc`: use `BOOST_ROOT` as the Boost location.
- `NVCC=<path>`: override CUDA compiler auto-detection.

The makefile uses `g++` for C++ sources and expects Boost headers under
`/opt/boost/include` by default. CUDA builds require detected `nvcc >= 12`.

CPU-only build:

```bash
make -C src/pmdd clean
make -C src/pmdd NUM_OBJS=3 ENABLE_CUDA=0 ENABLE_OPENMP=1
```

CUDA build:

```bash
make -C src/pmdd clean
make -C src/pmdd NUM_OBJS=3 ENABLE_CUDA=1 ENABLE_OPENMP=1
```

If Boost is installed elsewhere:

```bash
make -C src/pmdd BOOSTDIR=/path/to/boost-prefix NUM_OBJS=3 ENABLE_CUDA=0 ENABLE_OPENMP=1
```

The makefile and helper script write binaries to `resources/bin/pmdd`. The helper
script builds `multiobj_nobjs3` through `multiobj_nobjs7` by default:

```bash
src/pmdd/compile_all
```

Useful overrides:

```bash
ENABLE_CUDA=0 ENABLE_OPENMP=1 src/pmdd/compile_all
NUM_OBJS_MIN=4 NUM_OBJS_MAX=6 src/pmdd/compile_all
CLEAN_FIRST=0 MAKE_JOBS=-j8 src/pmdd/compile_all
```

On Compute Canada-style environments using `machine=cc`, set `BOOST_ROOT`:

```bash
BOOST_ROOT=/path/to/boost machine=cc ENABLE_CUDA=0 src/pmdd/compile_all
```

## PMDD Run

General CLI:

```bash
resources/bin/pmdd/multiobj_nobjs3 <input-file> <problem-type> <method> <state_dominance> [options]
```

Arguments:

- `<input-file>`: path to an instance under `data/` or another compatible file.
- `<problem-type>`: `1` knapsack, `2` set packing, `3` TSP.
- `<method>`: `1` top-down, `2` bottom-up, `3` dynamic layer cutset.
- `<state_dominance>`: `0` disabled, `1` enabled where implemented.

Backend options:

```bash
--backend cpu|gpu
cpu [num_threads]
gpu
```

Omitting the backend defaults to `cpu`. Optional arguments can be provided in
any order.

CPU options:

```bash
--cpu-threads <N>
```

When built with `ENABLE_OPENMP=1`, CPU thread count defaults to
`OMP_NUM_THREADS` if valid, otherwise `1`. When built with `ENABLE_OPENMP=0`,
CPU runs serially (1 thread) and `--cpu-threads` / `cpu <N>` are rejected.

GPU options:

```bash
--max-cand <N>
--max-prod <N>
--profile
```

`--max-cand` defaults to `20M`; `--max-prod` defaults to `625K`. Both accept
plain positive integers or `K`, `M`, `B` decimal suffixes. `--profile` enables
detailed CUDA event timings (recorded under `timing.device_operations` in JSONL
stats; GPU only, off by default). The token `cuda` is intentionally rejected;
use `gpu`.

Output options:

```bash
--save-frontier
--frontier-out <path>
--save-stats
--stats-out <path>
```

`--save-frontier` writes a gzip-compressed CSV frontier to
`<input_stem>.frontier.csv.gz` unless `--frontier-out` is provided.
`--save-stats` appends one JSONL record to `<input_stem>.stats.jsonl` unless
`--stats-out` is provided. Passing `--frontier-out` or `--stats-out` implies the
corresponding save option.

### Supported Backend/Method Combinations

For knapsack and set packing BDDs:

- CPU supports methods `1`, `2`, and `3`.
- GPU supports methods `1` and `3`.
- GPU method `2` fails fast as unsupported.

For TSP MDDs:

- CPU supports methods `1` and `3`.
- GPU supports methods `1` and `3`.
- Method `2` is not accepted for TSP.

## Small PMDD Tests

The commands below use 3-objective instances included in `data/`.

```bash
make -C src/pmdd clean
make -C src/pmdd NUM_OBJS=3 ENABLE_CUDA=0 ENABLE_OPENMP=1
```

CPU top-down knapsack:

```bash
resources/bin/pmdd/multiobj_nobjs3 data/3/knapsack/KP_p-3_n-10_ins-1.dat 1 1 0 \
  --backend cpu --cpu-threads 4 \
  --save-stats --stats-out test.cpu.stats.jsonl
```

CPU dynamic layer cutset knapsack:

```bash
resources/bin/pmdd/multiobj_nobjs3 data/3/knapsack/KP_p-3_n-10_ins-1.dat 1 3 0 \
  --backend cpu --cpu-threads 4 \
  --save-frontier --frontier-out test.cpu.frontier.csv.gz
```

TSP MDD:

```bash
resources/bin/pmdd/multiobj_nobjs3 data/3/tsp/tsp-nobj3-ncities5-seed495.dat 3 1 0 \
  --backend cpu --cpu-threads 4
```

Successful PMDD runs always print three lines:

1. Number of Pareto solutions.
2. CPU total time, equal to read time plus compile time plus enumeration time.
3. Tab-separated run statistics: 13 fields for BDD problem types (method,
   dominance, original/reduced width and node counts, CPU compile/enumeration
   time, layer coupling, dominance filtered count, CPU dominance time, and wall
   compile/enumeration time) and 4 fields for TSP (CPU compile/enumeration time
   and wall compile/enumeration time).

## PMDD Code Map

- `src/pmdd/main.cpp`: CLI dispatch, instance loading, BDD/MDD construction,
  method/backend selection, output calls.
- `src/pmdd/util/`: CLI parsing, gzip frontier output, JSONL stats (schema v2),
  timing helpers, OpenMP compatibility, CPU affinity, common helpers.
- `src/pmdd/bdd/`: BDD node/arc structure, reduction logic, knapsack and
  independent-set BDD constructors.
- `src/pmdd/mdd/`: MDD node/arc structure and exact TSP MDD constructor.
- `src/pmdd/enum/`: central multiobjective frontier enumeration dispatch and
  Pareto frontier container.
- `src/pmdd/enum/cpu/`: CPU top-down, bottom-up, coupled, and state-dominance
  implementations.
- `src/pmdd/enum/gpu/`: CUDA top-down/coupled implementations, dominance helpers,
  device-side types, wrappers, and CPU-only stubs.
- `src/pmdd/instances/`: parsers for knapsack, set packing, independent set, and
  TSP. `assignment_instance.*` is stubbed and not integrated in `main`.

## Baselines

The benchmark baselines are under `src/baseline`.

- `dd/`: the older decision-diagram/network-model baseline. It builds an
  executable named `multiobj` (with `NUM_OBJS` defaulting to `4` in the
  makefile). This code depends on CPLEX, Concert, CP Optimizer, and Boost. Its
  makefile writes `multiobj` and `compile_all.sh` writes `multiobj3`..`multiobj7`
  to `resources/bin/baseline/dd`.
- `dpa/`: the defining-point algorithm baseline. It builds an executable named
  `main`, writes it to `resources/bin/baseline/dpa`, and reads CPLEX `.lp`
  instances (which can be generated from `.dat` instances via `data/dd2dpa.py`).
  This code depends on CPLEX and Concert.

Baseline build examples:

```bash
make -C src/baseline/dd NUM_OBJS=3
src/baseline/dd/compile_all.sh
make -C src/baseline/dpa
```

See `src/baseline/README.md` for baseline-specific CLI, timing, and format
details.

## Benchmark Runners & Analysis

Experiment tables and runners live under `run/`, and result aggregation scripts
live under `scripts/`:

- Generate benchmark tables for local (`run/local/*.dat`) and Compute Canada
  (`run/cc/<farm>/table.dat`) farms:

  ```bash
  python3 run/gen_table.py
  ```

- Run filtered local benchmark cases (outputs saved under
  `outputs/local/<farm>/RUN<N>/` with a 1-hour timeout per case):

  ```bash
  ./run/local/run_local.sh pmddc-coup-4 -p knapsack -k 3 -n 70
  ```

- Aggregate farm outputs into CSV and LaTeX runtime tables:

  ```bash
  python3 scripts/summarize_pareto_enumeration.py --help
  ```

## Input Format Cheat Sheet

- Knapsack (`src/pmdd/instances/knapsack_instance.cpp`):
  - `n_vars n_cons num_objs`
  - `num_objs` rows of `n_vars` objective coefficients
  - For each constraint: `n_vars` coefficients followed by one RHS.
- Set packing (`src/pmdd/instances/setpacking_instance.hpp`):
  - `n_vars n_cons n_objs`
  - Objective matrix of shape `n_objs x n_vars`
  - For each constraint: `count` followed by `count` 1-based variable ids.
  - The parser converts constraint variable ids to 0-based indices.
- TSP (`src/pmdd/instances/tsp_instance.cpp`):
  - `n_objs n_cities`
  - For each objective: full `n_cities x n_cities` cost matrix.

## Notes

- `NOBJS` consistency matters. Rebuild when changing objective dimension.
- There is no dedicated unit-test suite in this repo.
- `data/` contains sample benchmark files, so prefer small checked-in instances
  for smoke tests.
- `write_frontier_gzip_csv` shells out to `gzip`; frontier saving requires
  `gzip` on `PATH`.
