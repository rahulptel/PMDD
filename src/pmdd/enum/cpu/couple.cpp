// ----------------------------------------------------------
// CPU Coupled Cutset Expansion Kernels - Implementation
// ----------------------------------------------------------

#include "cpu_helpers.hpp"
#include "cpu_wrappers.hpp"

#include <algorithm>
#include <cassert>
#include <vector>

// Each outgoing arc propagates every point in the prefix frontier.
int topdown_expansion_score(BDD *bdd, Node *node) {
    int total = 0;
    for (int t = 0; t < 2; ++t) {
        if (node->arcs[t] != NULL) {
            total += node->pareto_frontier->get_num_sols();
        }
    }
    return total;
}

// Propagate suffix points along incoming arcs. The CPU truncates the weighted
// score per node before summing, while the GPU weights the layer total.
int bottomup_expansion_score(BDD *bdd, Node *node) {
    int total = 0;
    for (int t = 0; t < 2; ++t) {
        total += node->pareto_frontier_bu->get_num_sols() * node->prev[t].size();
    }
    return BOTTOMUP_SCORE_WEIGHT * total;
}

// Each outgoing arc propagates every point in the prefix frontier.
int topdown_expansion_score(MDD *mdd, MDDNode *node) {
    return node->pareto_frontier->get_num_sols() * node->out_arcs_list.size();
}

// Propagate suffix points along incoming arcs. The CPU truncates the weighted
// score per node before summing, while the GPU weights the layer total.
int bottomup_expansion_score(MDD *mdd, MDDNode *node) {
    return BOTTOMUP_SCORE_WEIGHT * node->pareto_frontier_bu->get_num_sols() * node->in_arcs_list.size();
}
