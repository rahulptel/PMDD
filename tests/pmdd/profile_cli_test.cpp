#include <cassert>
#include <string>
#include <vector>
#include "../../src/pmdd/util/cli_parser.hpp"
#include "../../src/pmdd/util/stats.hpp"

static bool parse(std::vector<std::string> tokens, CliOptions &options) {
    std::vector<char *> argv;
    for (std::string &token : tokens) argv.push_back(&token[0]);
    std::string error;
    return parse_cli_args(argv.size(), argv.data(), &options, &error);
}

int main() {
    CliOptions options;
    assert(parse({"pmdd", "instance.dat", "1", "1", "0"}, options));
    assert(!options.profile);
    assert(parse({"pmdd", "instance.dat", "1", "3", "0", "--profile",
                  "--backend", "gpu", "--stats-out", "profile.jsonl"}, options));
    assert(options.profile && options.save_stats && options.backend == BACKEND_GPU);
    assert(parse({"pmdd", "instance.dat", "3", "1", "0", "gpu", "--profile"}, options));
    assert(options.profile);
    assert(!parse({"pmdd", "instance.dat", "1", "1", "0", "--profile"}, options));

    EnumerationStats stats;
    stats.profile = true;
    stats.timing.propagation_device.generation_s = 1;
    stats.reset_enumeration_metrics();
    assert(stats.profile); // Configuration must survive the backend's reset.
    assert(stats.timing.propagation_device.generation_s == 0);
}
