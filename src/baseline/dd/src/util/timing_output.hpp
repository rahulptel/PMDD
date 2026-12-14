#ifndef DD_TIMING_OUTPUT_HPP_
#define DD_TIMING_OUTPUT_HPP_

#include <ctime>
#include <sys/resource.h>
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

inline long long peak_memory_bytes() {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) return -1;
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return usage.ru_maxrss * 1024LL;
#endif
}

inline long incoming_arcs(const Node *node) {
    return node->prev[0].size() + node->prev[1].size();
}

inline long incoming_arcs(const MDDNode *node) {
    return node->in_arcs_list.size();
}

struct DiagramStats {
    long original_width = 0;
    long reduced_width = 0;
    long original_num_nodes = 0;
    long reduced_num_nodes = 0;
    long max_num_in_arcs = 0;
    long total_num_in_arcs = 0;
    std::vector<long> max_num_nodes_per_layer;

    template <class Diagram>
    void record_layers(Diagram *dd) {
        for (int l = 0; l < dd->num_layers; ++l) {
            long nodes = dd->layers[l].size();
            max_num_nodes_per_layer.push_back(nodes);
            reduced_width = std::max(reduced_width, nodes);
            reduced_num_nodes += nodes;
            long arcs = 0;
            for (auto node : dd->layers[l])
                arcs += incoming_arcs(node);
            max_num_in_arcs = std::max(max_num_in_arcs, arcs);
            total_num_in_arcs += arcs;
        }
    }
};

template <class T>
inline void write_array(std::ostream &out, const std::vector<T> &values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}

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
                        int method, int dominance, long solutions, const MultiObjectiveStats &stats,
                        const DiagramStats &dd) {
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
        << R"(,"memory":{"cpu":{"cpu_mem_peak_bytes":)" << stats.cpu_mem_peak_bytes << "}}"
        << R"(,"work":{"work_candidates_total":)" << stats.work_candidates_total
        << R"(,"work_candidates_peak":)" << stats.work_candidates_peak
        << R"(,"work_frontier_survivors_total":)" << stats.work_frontier_survivors_total
        << R"(,"work_frontier_peak_points":)" << stats.work_frontier_peak_points
        << R"(,"work_join_products_total":)" << stats.work_join_products_total << "}"
        << R"(,"dominance":{"dominance_filtered_total":)" << stats.pareto_dominance_filtered
        << R"(},"structure":{"is_tsp_branch":)" << (problem == 6 ? "true" : "false")
        << R"(,"postprocess_sort_applied":false,"original_width":)" << dd.original_width
        << R"(,"reduced_width":)" << dd.reduced_width
        << R"(,"original_num_nodes":)" << dd.original_num_nodes
        << R"(,"reduced_num_nodes":)" << dd.reduced_num_nodes
        << R"(,"max_num_nodes_per_layer":)";
    write_array(out, dd.max_num_nodes_per_layer);
    out << R"(,"max_num_in_arcs":)" << dd.max_num_in_arcs
        << R"(,"total_num_in_arcs":)" << dd.total_num_in_arcs
        << R"(,"layer_coupling":)" << stats.layer_coupling
        << R"(},"metrics":{"wall_propagation_td_s":)" << t.wall_propagation_td_s
        << R"(,"wall_propagation_bu_s":)" << t.wall_propagation_bu_s
        << R"(,"wall_direction_score_s":)" << t.wall_direction_score_s
        << R"(,"wall_state_dominance_s":)" << t.wall_state_dominance_s
        << R"(,"wall_cutset_sort_s":)" << t.wall_cutset_sort_s
        << R"(,"wall_cutset_convolution_s":)" << t.wall_cutset_convolution_s
        << R"(,"wall_cutset_partial_merge_s":)" << t.wall_cutset_partial_merge_s
        << R"(,"wall_join_s":)" << t.wall_join_s
        << R"(,"wall_cpu_other_s":)" << t.wall_cpu_other_s
        << R"(,"cpu_layers_td":)" << stats.cpu_layers_td
        << R"(,"cpu_layers_bu":)" << stats.cpu_layers_bu
        << R"(,"cpu_nodes_expanded":)" << stats.cpu_nodes_expanded
        << R"(,"cpu_cutset_size":)" << stats.cpu_cutset_size
        << R"(,"std_candidates_per_layer":)";
    write_array(out, stats.std_candidates_per_layer);
    out << R"(,"std_frontier_survivors_per_layer":)";
    write_array(out, stats.std_frontier_survivors_per_layer);
    out << R"(},"status":{"status_state":"ok","status_error_message":""}})" << '\n';
    out.close();
    return out.good();
}

#endif
