// --------------------------------------------------
// Multiobjective
// --------------------------------------------------

// General includes
#include <chrono>
#include <ctime>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include "bdd/bdd.hpp"
#include "bdd/bdd_alg.hpp"
#include "enum/multiobj_enum.hpp"
#include "enum/pareto_frontier.hpp"
#include "util/cli_parser.hpp"
#include "util/omp_compat.hpp"
#include "util/output_utils.hpp"
#include "util/stats.hpp"
#include "util/util.hpp"

// Knapsack includes
#include "bdd/knapsack_bdd.hpp"
#include "instances/knapsack_instance.hpp"

// Set packing / Independent set includes
#include "bdd/indepset_bdd.hpp"
#include "instances/indepset_instance.hpp"
#include "instances/setpacking_instance.hpp"

// TSP instance
#include "instances/tsp_instance.hpp"
#include "mdd/tsp_mdd.hpp"

using namespace std;

struct PhaseTime {
    double cpu_s;
    double wall_s;
};

struct PhaseTimer {
    chrono::steady_clock::time_point wall_begin = chrono::steady_clock::now();
    clock_t cpu_begin = clock();

    PhaseTime elapsed() const {
        const double cpu_s = static_cast<double>(clock() - cpu_begin) / CLOCKS_PER_SEC;
        return {cpu_s, chrono::duration<double>(chrono::steady_clock::now() - wall_begin).count()};
    }
};

template <typename DD>
static void record_structure(DD *dd, DDStats &summary) {
    summary.max_num_nodes_per_layer.reserve(dd->num_layers);
    for (int l = 0; l < dd->num_layers; ++l) {
        summary.max_num_nodes_per_layer.push_back(static_cast<long>(dd->layers[l].size()));
    }
    summary.max_num_in_arcs = dd->get_max_num_in_arcs();
    summary.total_num_in_arcs = dd->get_total_num_in_arcs();
}

static BDD *build_bdd(const CliOptions &options, DDStats &summary, PhaseTime &read_time,
                      PhaseTime &compile_time) {
    BDD *bdd = NULL;
    PhaseTimer timer;
    if (options.problem_type == PROBLEM_KNAPSACK) {
        KnapsackInstance inst;
        inst.read(const_cast<char *>(options.input_path.c_str()));
        read_time = timer.elapsed();
        timer = PhaseTimer();

        KnapsackBDDConstructor constructor(&inst);
        bdd = constructor.generate_exact();
        summary.original_width = bdd->get_width();
        summary.original_num_nodes = bdd->get_num_nodes();

        BDDAlg::reduce(bdd);
        constructor.update_node_weights(bdd);
        BDDAlg::reduce(bdd);
        constructor.update_node_weights(bdd);
    } else {
        SetPackingInstance setpack(options.input_path.c_str());
        read_time = timer.elapsed();
        timer = PhaseTimer();

        IndepSetInst *inst = setpack.create_indepset_instance();
        IndepSetBDDConstructor constructor(inst, setpack.objs);
        bdd = constructor.generate_exact();
        summary.original_width = bdd->get_width();
        summary.original_num_nodes = bdd->get_num_nodes();
    }

    summary.reduced_width = bdd->get_width();
    summary.reduced_num_nodes = bdd->get_num_nodes();
    record_structure(bdd, summary);
    compile_time = timer.elapsed();
    return bdd;
}

static ParetoFrontier *dispatch(BDD *bdd, const CliOptions &options, EnumerationStats *stats,
                                string &cuda_reason) {
    const bool maximization = true;
    const int problem = options.problem_type;
    const int dominance = options.state_dominance;
    switch (options.method) {
    case METHOD_TOPDOWN:
        if (options.backend == BACKEND_GPU) {
            return MultiobjEnum::pareto_frontier_topdown_cuda(
                bdd, maximization, problem, dominance, stats, &cuda_reason, options.gpu_batch_size);
        }
        return MultiobjEnum::pareto_frontier_topdown(
            bdd, maximization, problem, dominance, stats, options.cpu_threads);
    case METHOD_BOTTOMUP:
        if (options.backend == BACKEND_GPU) {
            cout << "Error - GPU backend is unsupported for method 2." << endl;
            exit(1);
        }
        return MultiobjEnum::pareto_frontier_bottomup(
            bdd, maximization, problem, dominance, stats, options.cpu_threads);
    case METHOD_COUPLED:
        if (options.backend == BACKEND_GPU) {
            return MultiobjEnum::pareto_frontier_dynamic_layer_cutset_cuda(
                bdd, maximization, problem, dominance, stats, &cuda_reason,
                options.gpu_batch_size, options.gpu_max_prod);
        }
        return MultiobjEnum::pareto_frontier_dynamic_layer_cutset(
            bdd, maximization, problem, dominance, stats, options.cpu_threads);
    default:
        cout << "Error - method not recognized" << endl;
        exit(1);
    }
}

static ParetoFrontier *dispatch(MDD *mdd, const CliOptions &options, EnumerationStats *stats,
                                string &cuda_reason) {
    switch (options.method) {
    case METHOD_TOPDOWN:
        if (options.backend == BACKEND_GPU) {
            return MultiobjEnum::pareto_frontier_topdown_cuda(
                mdd, stats, &cuda_reason, options.gpu_batch_size);
        }
        return MultiobjEnum::pareto_frontier_topdown(mdd, stats, options.cpu_threads);
    case METHOD_COUPLED:
        if (options.backend == BACKEND_GPU) {
            return MultiobjEnum::pareto_frontier_dynamic_layer_cutset_cuda(
                mdd, stats, &cuda_reason, options.gpu_batch_size, options.gpu_max_prod);
        }
        return MultiobjEnum::pareto_frontier_dynamic_layer_cutset(mdd, stats, options.cpu_threads);
    default:
        cout << "Error - method " << options.method << " not valid for TSP" << endl;
        exit(1);
    }
}

template <typename DD>
static ParetoFrontier *enumerate(DD *dd, const CliOptions &options, EnumerationStats &stats) {
    string reason;
    if (options.backend == BACKEND_GPU) {
        ParetoFrontier *frontier = dispatch(dd, options, &stats, reason);
        if (frontier == NULL) {
            const char *method = options.method == METHOD_TOPDOWN ? "top-down" : "coupled";
            cout << "Error - GPU backend requested but " << method << " enumeration failed";
            if (!reason.empty()) cout << ": " << reason;
            cout << endl;
            exit(1);
        }
        return frontier;
    }

    try {
        ParetoFrontier *frontier = dispatch(dd, options, &stats, reason);
        if (frontier == NULL) {
            cout << "\nError - pareto frontier not computed" << endl;
            exit(1);
        }
        return frontier;
    } catch (const std::exception &e) {
        cout << "Error - CPU backend enumeration failed: " << e.what() << endl;
        exit(1);
    }
}

static void report_results(const CliOptions &options, ParetoFrontier *frontier,
                           const DDStats &summary, EnumerationStats &stats,
                           PhaseTime read_time, PhaseTime compile_time, PhaseTime enum_time) {
    frontier->sort_lexicographic_ascending();
    if (options.save_frontier) {
        string error;
        if (!write_frontier_gzip_csv(frontier, options.frontier_out_path, &error)) {
            cout << "Error - failed to save frontier to '" << options.frontier_out_path << "'";
            if (!error.empty()) cout << ": " << error;
            cout << endl;
            exit(1);
        }
    }

    // Solvers reset their timing counters on entry, so add run times after enumeration.
    EnumerationTiming &timing = stats.timing;
    timing.cpu_read_s = read_time.cpu_s;
    timing.wall_read_s = read_time.wall_s;
    timing.cpu_compile_s = compile_time.cpu_s;
    timing.wall_compile_s = compile_time.wall_s;
    timing.cpu_enumeration_s = enum_time.cpu_s;
    timing.wall_enumeration_s = enum_time.wall_s;
    timing.cpu_total_s = read_time.cpu_s + compile_time.cpu_s + enum_time.cpu_s;
    timing.wall_total_s = read_time.wall_s + compile_time.wall_s + enum_time.wall_s;
    timing.finalize(options.backend == BACKEND_GPU);
    stats.num_solutions = frontier->get_num_sols();
    stats.cpu_mem_peak_bytes = get_cpu_peak_memory_bytes();
    print_and_save_run_summary(options, &stats, summary, frontier);
}

static void run_bdd(const CliOptions &options) {
    DDStats summary;
    PhaseTime read_time, compile_time;
    BDD *bdd = build_bdd(options, summary, read_time, compile_time);

    EnumerationStats stats;
    stats.profile = options.profile;
    PhaseTimer enum_timer;
    ParetoFrontier *frontier = enumerate(bdd, options, stats);
    report_results(options, frontier, summary, stats, read_time, compile_time, enum_timer.elapsed());
}

static void run_tsp(const CliOptions &options) {
    DDStats summary;
    PhaseTimer read_timer;
    TSPInstance inst;
    inst.read(options.input_path.c_str());
    const PhaseTime read_time = read_timer.elapsed();

    PhaseTimer compile_timer;
    MDDTSPConstructor constructor(&inst);
    MDD *mdd = constructor.generate_exact();
    assert(mdd != NULL);
    record_structure(mdd, summary);
    const PhaseTime compile_time = compile_timer.elapsed();

    // Historical TSP timings include stats initialization in enumeration.
    PhaseTimer enum_timer;
    EnumerationStats stats;
    stats.profile = options.profile;
    ParetoFrontier *frontier = enumerate(mdd, options, stats);
    report_results(options, frontier, summary, stats, read_time, compile_time, enum_timer.elapsed());
}

int main(int argc, char *argv[]) {
    CliOptions options;
    string parse_error;
    if (!parse_cli_args(argc, argv, &options, &parse_error)) {
        if (!parse_error.empty()) {
            cout << parse_error << endl;
        }
        print_usage();
        return 1;
    }

    if (options.backend == BACKEND_CPU) {
        cumodd_bind_openmp_threads_to_cores_if_applicable(options.cpu_threads);
    }

    if (options.problem_type == PROBLEM_TSP) {
        run_tsp(options);
    } else {
        run_bdd(options);
    }
    return 0;
}
