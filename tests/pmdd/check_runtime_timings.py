"""Check emitted timing accounting and exact frontiers on small instances.

python3 tests/pmdd/check_runtime_timings.py /path/to/multiobj_nobjs3
Add --reference /path/to/prechange/binary for before/after frontier checks.
Add --gpu on a CUDA machine to exercise both normal and forced-batch paths.
"""

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
PHASES = [
    "wall_propagation_td_s", "wall_propagation_bu_s", "wall_direction_score_s",
    "wall_state_dominance_s", "wall_cutset_sort_s", "wall_join_s",
]
GPU_PHASES = [
    "wall_gpu_setup_s", "wall_pack_transfer_s", "wall_frontier_init_s",
    "wall_result_transfer_s", "wall_gpu_other_s",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    binary = args.binary.resolve()
    reference = (args.reference or args.binary).resolve()
    checks = 0
    with tempfile.TemporaryDirectory(prefix="pmdd-timing-check-") as directory:
        work = Path(directory)
        # Capacity one, two items. The middle cutset has two products, one
        # dominated. --max-prod 1 puts them in separate batches.
        tiny = work / "two-items.dat"
        tiny.write_text("2 1 3\n1 2\n1 2\n1 2\n1 1 1\n")
        setpacking = work / "setpacking.dat"
        setpacking.write_text(
            "6 3 3\n1 4 2 6 3 5\n6 2 5 1 4 3\n3 6 1 4 5 2\n"
            "2 1 2\n3 2 3 4\n2 5 6\n"
        )
        cases = [
            (tiny, 1),
            (ROOT / "data/3/knapsack/KP_p-3_n-10_ins-1.dat", 1),
            (setpacking, 2),
            (ROOT / "data/3/tsp/tsp-nobj3-ncities5-seed16302.dat", 3),
        ]

        def run(executable, path, problem, method, dominance, backend, extra):
            stats = work / "stats.jsonl"
            stats.unlink(missing_ok=True)
            frontier = work / "frontier.csv.gz"
            result = subprocess.run(
                [str(executable), str(path), str(problem), str(method), str(dominance),
                 "--backend", backend, "--stats-out", str(stats),
                 "--frontier-out", str(frontier), *extra],
                capture_output=True, text=True, timeout=60, check=True,
            )
            assert len(result.stdout.strip().splitlines()) == 3, result.stdout
            with gzip.open(frontier, "rt") as stream:
                points = sorted(stream.read().splitlines())
            return json.loads(stats.read_text()), points

        for path, problem in cases:
            methods = [1, 3] if problem == 3 or args.gpu else [1, 2, 3]
            if path == tiny:
                methods = [3]
            for method in methods:
                for dominance in ([0] if problem == 3 or path == tiny else [0, 1]):
                    _, expected = run(reference, path, problem, method, dominance,
                                      "cpu", ["--cpu-threads", "1"])
                    configurations = ([[], ["--max-cand", "1", "--max-prod", "1"]]
                                      if args.gpu else
                                      [["--cpu-threads", "1"], ["--cpu-threads", "4"]])
                    if args.gpu:
                        configurations += [extra + ["--profile"] for extra in configurations]
                    expected_work = None
                    for extra in configurations:
                        backend = "gpu" if args.gpu else "cpu"
                        record, points = run(binary, path, problem, method, dominance,
                                             backend, extra)
                        assert points == expected, (problem, method, dominance, extra)
                        timing, metrics = record["timing"], record["metrics"]
                        assert record["schema_version"] == 2
                        assert record["work_version"] == 2
                        if expected_work is None:
                            expected_work = record["work"]
                        assert record["work"] == expected_work, (problem, method, dominance, extra)
                        if path == tiny:
                            # Two forward candidates, three backward. Each layer
                            # retains two labels and the final join retains one.
                            assert record["work"] == {
                                "work_candidates_total": 5,
                                "work_candidates_peak": 3,
                                "work_frontier_survivors_total": 5,
                                "work_frontier_peak_points": 2,
                                "work_join_products_total": 2,
                            }
                        for clock in ("cpu", "wall"):
                            values = timing[clock]
                            components = [values[f"{clock}_{phase}_s"]
                                          for phase in ("read", "compile", "enumeration")]
                            assert all(value >= 0 for value in components)
                            assert abs(sum(components) - values[f"{clock}_total_s"]) < 3e-6
                        assert record["identity"]["profile"] == ("--profile" in extra)
                        assert timing["breakdown_version"] == 2
                        phases = PHASES + (GPU_PHASES if args.gpu else ["wall_cpu_other_s"])
                        assert all(metrics[key] >= 0 for key in phases), metrics
                        total = timing["wall"]["wall_enumeration_s"]
                        assert abs(sum(metrics[key] for key in phases) - total) < 1e-5
                        if method != 3:
                            assert metrics["wall_join_s"] == 0
                            assert metrics["wall_direction_score_s"] == 0
                        if args.gpu:
                            gpu = record["memory"]["gpu"]
                            assert gpu["gpu_mem_peak_reserved_bytes"] > 0
                            assert 0 <= gpu["gpu_mem_peak_used_bytes"] <= gpu["gpu_mem_peak_reserved_bytes"]
                            assert all(value is None for value in timing["kernel"].values())
                            assert abs(metrics["wall_host_pack_s"] +
                                       metrics["wall_initial_upload_s"] -
                                       metrics["wall_pack_transfer_s"]) < 3e-6
                            if "--profile" in extra:
                                for group in timing["device_operations"].values():
                                    assert all(value >= 0 for value in group.values())
                            else:
                                assert timing["device_operations"] is None
                        else:
                            assert timing["device_operations"] is None
                            assert metrics["wall_cutset_convolution_s"] + metrics[
                                "wall_cutset_partial_merge_s"] <= metrics["wall_join_s"] + 2e-6
                        checks += 1
    print(f"PASS: {checks} {backend} cases; frontier equality, timing sums, JSON, and stdout")


if __name__ == "__main__":
    main()
