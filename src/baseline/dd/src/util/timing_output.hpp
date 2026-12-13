#ifndef DD_TIMING_OUTPUT_HPP_
#define DD_TIMING_OUTPUT_HPP_

#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include "../bdd/bdd_multiobj.hpp"

struct PhaseTimer {
    std::chrono::steady_clock::time_point wall_begin = std::chrono::steady_clock::now();
    clock_t cpu_begin = clock();

    void finish(double &cpu_s, double &wall_s) const {
        cpu_s = double(clock() - cpu_begin) / CLOCKS_PER_SEC;
        wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_begin).count();
    }
};

inline std::string json_path(const std::string &path) {
    std::ostringstream out;
    for (unsigned char c : path) {
        if (c < 32)
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else {
            if (c == '"' || c == '\\') out << '\\';
            out << c;
        }
    }
    return out.str();
}

inline bool save_timing(const std::string &path, const std::string &input, int problem,
                        int method, int dominance, long solutions, const MultiObjectiveStats &stats) {
    const EnumerationTiming &t = stats.timing;
    std::ofstream out(path, std::ios::app);
    out << std::fixed << std::setprecision(9)
        << R"({"schema_version":2,"identity":{"solver":"baseline/dd","input_path":")"
        << json_path(input) << R"(","problem_type":)" << problem
        << R"(,"method":)" << method << R"(,"state_dominance":)" << dominance
        << R"(,"backend":"cpu","cpu_threads":1,"profile":false},"outputs":{"num_solutions":)" << solutions
        << R"(},"timing":{"cpu":{"cpu_read_s":)" << t.cpu_read_s
        << R"(,"cpu_compile_s":)" << t.cpu_compile_s
        << R"(,"cpu_enumeration_s":)" << t.cpu_enumeration_s
        << R"(,"cpu_total_s":)" << t.cpu_total_s
        << R"(,"cpu_state_dominance_s":)" << t.cpu_state_dominance_s
        << R"(},"wall":{"wall_read_s":)" << t.wall_read_s
        << R"(,"wall_compile_s":)" << t.wall_compile_s
        << R"(,"wall_enumeration_s":)" << t.wall_enumeration_s
        << R"(,"wall_total_s":)" << t.wall_total_s
        << R"(},"breakdown_version":2,"device_operations":null})"
        << R"(,"dominance":{"dominance_filtered_total":)" << stats.pareto_dominance_filtered
        << R"(},"structure":{"layer_coupling":)" << stats.layer_coupling
        << R"(},"metrics":{"wall_propagation_td_s":)" << t.wall_propagation_td_s
        << R"(,"wall_propagation_bu_s":)" << t.wall_propagation_bu_s
        << R"(,"wall_direction_score_s":)" << t.wall_direction_score_s
        << R"(,"wall_state_dominance_s":)" << t.wall_state_dominance_s
        << R"(,"wall_cutset_sort_s":)" << t.wall_cutset_sort_s
        << R"(,"wall_cutset_convolution_s":)" << t.wall_cutset_convolution_s
        << R"(,"wall_cutset_partial_merge_s":)" << t.wall_cutset_partial_merge_s
        << R"(,"wall_join_s":)" << t.wall_join_s
        << R"(,"wall_cpu_other_s":)" << t.wall_cpu_other_s
        << R"(},"status":{"status_state":"ok","status_error_message":""}})" << '\n';
    out.close();
    return out.good();
}

#endif
