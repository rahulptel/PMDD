// --------------------------------------------------
// Multiobjective
// --------------------------------------------------

// General includes
#include <iostream>
#include <cstdlib>

#include "bdd/bdd.hpp"
#include "bdd/bdd_alg.hpp"
#include "bdd/bdd_multiobj.hpp"
#include "util/timing_output.hpp"
#include "util/util.hpp"
#include "bdd/pareto_frontier.hpp"

// Knapsack includes
#include "instances/knapsack_instance.hpp"
#include "bdd/knapsack_bdd.hpp"

// Set packing / Independent set includes
#include "instances/indepset_instance.hpp"
#include "instances/setpacking_instance.hpp"
#include "bdd/indepset_bdd.hpp"

// Set covering includes
#include "instances/setcovering_instance.hpp"
#include "bdd/setcovering_bdd.hpp"

// Portfolio optimization includes
#include "instances/portfolio_opt_instance.hpp"
#include "bdd/portfolio_opt_bdd.hpp"

// Absolute value instance
#include "instances/absval_instance.hpp"
#include "bdd/absval_bdd.hpp"

// TSP instance
#include "instances/tsp_instance.hpp"
#include "mdd/tsp_mdd.hpp"

using namespace std;

//
// Main function
//
int main(int argc, char *argv[])
{
    if (argc < 8)
    {
        cout << '\n';
        cout << "Usage: multiobj [input file] [problem type] [preprocess?] [method] [appr-S and T] [dominance] [--save-stats | --stats-out <path>]\n";

        cout << "\n\twhere:";

        cout << "\n";
        cout << "\t\tproblem_type = 1: knapsack\n";
        cout << "\t\tproblem_type = 2: set packing\n";
        cout << "\t\tproblem_type = 3: set covering\n";
        cout << "\t\tproblem_type = 4: portfolio optimization\n";
        cout << "\t\tproblem_type = 5: absolute value\n";
        cout << "\t\tproblem_type = 6: TSP\n";

        cout << "\n";
        cout << "\t\tpreprocess = 0: do not preprocess instance\n";
        cout << "\t\tpreprocess = 1: preprocess input to minimize BDD size\n";

        cout << "\n";
        cout << "\t\tmethod = 1: top-down BFS\n";
        cout << "\t\tmethod = 2: bottom-up BFS\n";
        cout << "\t\tmethod = 3: dynamic layer cutset\n";

        cout << "\n";
        cout << "\t\tapprox = n m: approximate n-sized S set and m-sized T set (n=0 if disabled)\n";

        cout << "\n";
        cout << "\t\tdominance = 0:  disable state dominance\n";
        cout << "\t\tdominance = 1:  state dominance strategy 1\n";

        cout << endl;
        exit(1);
    }

    // Read input
    int problem_type = atoi(argv[2]);
    bool preprocess = (argv[3][0] == '1');
    int method = atoi(argv[4]);
    bool maximization = true;
    // argv[5] and argv[6] are reserved for the disabled approximation methods.
    int dominance = atoi(argv[7]);
    
    string stats_path;
    for (int i = 8; i < argc; ++i) {
        string arg = argv[i];
        // Older scripts append a variable count and order, which DD ignores.
        if (!arg.empty() && arg.find_first_not_of("0123456789") == string::npos)
            continue;
        if (arg == "--save-stats") {
            if (stats_path.empty()) {
                string base = argv[1];
                base = base.substr(base.find_last_of("/\\") + 1);
                base = base.substr(0, base.find_last_of('.'));
                stats_path = (base.empty() ? "stats" : base) + ".stats.jsonl";
            }
        } else if (arg == "--stats-out" && i + 1 < argc && argv[i + 1][0]
                   && string(argv[i + 1]).find("--") != 0) {
            stats_path = argv[++i];
        } else {
            cerr << "Invalid option or missing argument: " << arg << endl;
            return 1;
        }
    }

    MultiObjectiveStats stats;
    EnumerationTiming &timing = stats.timing;
    MDD *mdd = NULL;
    long int original_width;
    long int reduced_width;
    long int original_num_nodes;
    long int reduced_num_nodes;

    // Read problem instance and construct BDD
    BDD *bdd = NULL;
    vector<vector<int>> obj_coeffs;
    PhaseTimer timer;
    auto finish_read = [&]() {
        timer.finish(timing.cpu_read_s, timing.wall_read_s);
        timer = PhaseTimer();
    };

    // --- Knapsack ---
    if (problem_type == 1)
    {

        // Read instance
        KnapsackInstance inst;
        inst.read(argv[1]);
        finish_read();

        // if (preprocess) {
        //     // Reorder variables
        //     inst.reorder_coefficients();
        // }

        // Construct BDD
        KnapsackBDDConstructor bddCons(&inst);
        bdd = bddCons.generate_exact();
        // obj_coeffs = inst.obj_coeffs;

        original_width = bdd->get_width();
        original_num_nodes = bdd->get_num_nodes();

        // cout << "Original width: " << original_width << " - number of nodes: " << original_num_nodes << endl;

        // Reduce BDD
        BDDAlg::reduce(bdd);

        reduced_width = bdd->get_width();
        reduced_num_nodes = bdd->get_num_nodes();

        // cout << "Reduced width: " << reduced_width << " - number of nodes: " << reduced_num_nodes << endl;

        // Update node weights
        bddCons.update_node_weights(bdd);

        // Reduce BDD
        BDDAlg::reduce(bdd);

        reduced_width = bdd->get_width();
        reduced_num_nodes = bdd->get_num_nodes();

        // cout << "Reduced-2 width: " << reduced_width << " - number of nodes: " << reduced_num_nodes << endl;

        // Update node weights
        bddCons.update_node_weights(bdd);

        //        bdd->print();
    }

    // --- Set Packing ---
    else if (problem_type == 2)
    {

        // read instance
        SetPackingInstance setpack(argv[1]);
        finish_read();

        // create associated independent set instance
        IndepSetInst *inst = setpack.create_indepset_instance();

        // generate independent set BDD
        IndepSetBDDConstructor bddConstructor(inst, setpack.objs);
        bdd = bddConstructor.generate_exact();

        original_width = bdd->get_width();
        original_num_nodes = bdd->get_num_nodes();

        reduced_width = bdd->get_width();
        reduced_num_nodes = bdd->get_num_nodes();
    }

    // --- Set Covering ---
    else if (problem_type == 3)
    {
        // set objective sense
        maximization = false;

        // read instance
        SetCoveringInstance setcover(argv[1]);
        finish_read();

        // preprocess
        if (preprocess)
        {
            setcover.minimize_bandwidth();
        }

        // create BDD
        SetCoveringBDDConstructor bddConstructor(&setcover, setcover.objs);
        bdd = bddConstructor.generate_exact();

        original_width = bdd->get_width();
        original_num_nodes = bdd->get_num_nodes();

        // Reduce BDD
        // BDDAlg::reduce(bdd);

        reduced_width = bdd->get_width();
        reduced_num_nodes = bdd->get_num_nodes();
    }

    // --- Portfolio Optimization ---
    else if (problem_type == 4)
    {

        // Read instance
        PortfolioInstance inst;
        inst.read_BDD(argv[1]);
        finish_read();

        // Construct BDD
        PortfolioOptBDDConstructor bddCons(&inst);
        bdd = bddCons.generate_exact();

        assert(bdd != NULL);
        original_width = bdd->get_width();
        original_num_nodes = bdd->get_num_nodes();

        // Reduce BDD
        // BDDAlg::reduce(bdd);

        reduced_width = bdd->get_width();
        reduced_num_nodes = bdd->get_num_nodes();
    }

    // --- AbsVal ---
    else if (problem_type == 5)
    {
        // Set objective sense
        maximization = false;

        AbsValInstance inst;
        inst.read_BDD(argv[1]);
        finish_read();

        AbsValBDDConstructor bddCons(&inst);
        bdd = bddCons.generate_exact();

        assert(bdd != NULL);
        original_width = bdd->get_width();
        original_num_nodes = bdd->get_num_nodes();

        // Reduce BDD
        // BDDAlg::reduce(bdd);

        reduced_width = bdd->get_width();
        reduced_num_nodes = bdd->get_num_nodes();
    }

    // --- TSP ---
    else if (problem_type == 6)
    {

        // Read instance
        TSPInstance inst;
        inst.read(argv[1]);
        finish_read();

        // Construct MDD
        MDDTSPConstructor mddCons(&inst);
        mdd = mddCons.generate_exact();
        assert(mdd != NULL);

        // The baseline always uses coupled enumeration for TSP.
        method = 3;
    }
    else
    {
        cout << "Error - problem type not recognized" << endl;
        exit(1);
    }

    timer.finish(timing.cpu_compile_s, timing.wall_compile_s);
    ParetoFrontier *pareto_frontier = NULL;
    timer = PhaseTimer();
    if (problem_type == 6)
    {
        pareto_frontier = BDDMultiObj::pareto_frontier_dynamic_layer_cutset(mdd, &stats);
    }
    else if (method == 1)
    {
        // -- Optimal BFS algorithm: top-down --
        pareto_frontier = BDDMultiObj::pareto_frontier_topdown(bdd, maximization, problem_type, dominance, &stats);
    }
    else if (method == 2)
    {
        // -- Optimal BFS algorithm: bottom-up --
        pareto_frontier = BDDMultiObj::pareto_frontier_bottomup(bdd, maximization, problem_type, dominance, &stats);
    }
    else if (method == 3)
    {
        // -- Dynamic layer cutset --
        pareto_frontier = BDDMultiObj::pareto_frontier_dynamic_layer_cutset(bdd, maximization, problem_type, dominance, &stats);
    }

    if (pareto_frontier == NULL)
    {
        cout << "\nError - pareto frontier not computed" << endl;
        exit(1);
    }

    timer.finish(timing.cpu_enumeration_s, timing.wall_enumeration_s);
    timing.cpu_total_s = timing.cpu_read_s + timing.cpu_compile_s + timing.cpu_enumeration_s;
    timing.wall_total_s = timing.wall_read_s + timing.wall_compile_s + timing.wall_enumeration_s;
    timing.cpu_state_dominance_s = double(stats.pareto_dominance_time) / CLOCKS_PER_SEC;
    timing.finalize(false);

    cout << pareto_frontier->get_num_sols() << endl;
    cout << timing.cpu_total_s << endl;
    if (problem_type != 6) {
        cout << method << "\t" << dominance << "\t" << original_width << "\t" << reduced_width
             << "\t" << original_num_nodes << "\t" << reduced_num_nodes << "\t";
    }
    cout << timing.cpu_compile_s << "\t" << timing.cpu_enumeration_s;
    if (problem_type != 6) {
        cout << "\t" << stats.layer_coupling << "\t" << stats.pareto_dominance_filtered
             << "\t" << timing.cpu_state_dominance_s;
    }
    cout << "\t" << timing.wall_compile_s << "\t" << timing.wall_enumeration_s << endl;

    if (!stats_path.empty() && !save_timing(stats_path, argv[1], problem_type, method,
                                             dominance, pareto_frontier->get_num_sols(), stats)) {
        cerr << "Failed to write stats to " << stats_path << endl;
        return 1;
    }
    return 0;
}
