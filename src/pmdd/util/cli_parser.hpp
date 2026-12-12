// --------------------------------------------------
// CLI parser
// --------------------------------------------------

#ifndef CLI_PARSER_HPP_
#define CLI_PARSER_HPP_

#include <string>

const long long DEFAULT_GPU_BATCH_SIZE = 20000000LL;
const long long DEFAULT_GPU_MAX_PROD = 625000LL;

// Numeric IDs are part of the CLI and stats output.
enum ProblemType { PROBLEM_KNAPSACK = 1, PROBLEM_SET_PACKING = 2, PROBLEM_TSP = 3 };
enum Method { METHOD_TOPDOWN = 1, METHOD_BOTTOMUP = 2, METHOD_COUPLED = 3 };
enum Backend { BACKEND_CPU = 0, BACKEND_GPU = 1 };

struct CliOptions {
    std::string input_path;
    int problem_type;
    int method;
    int state_dominance;
    Backend backend;
    int cpu_threads;
    long long gpu_batch_size;
    long long gpu_max_prod;
    bool profile;
    bool save_frontier;
    std::string frontier_out_path;
    bool save_stats;
    std::string stats_out_path;

    CliOptions();
};

const char *backend_to_string(Backend backend);
void print_usage();
bool parse_cli_args(int argc, char *argv[], CliOptions *out, std::string *error);

#endif
