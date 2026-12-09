#pragma once

#include <chrono>
#include <ctime>
#include <iomanip>
#include <ostream>

struct RuntimeDuration {
    double wall = 0.0;
    double cpu = 0.0;
};

class RuntimeStopwatch {
    std::chrono::steady_clock::time_point wallBegin = std::chrono::steady_clock::now();
    std::clock_t cpuBegin = std::clock();
public:
    void AddTo(RuntimeDuration &duration) const {
        duration.wall += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wallBegin).count();
        duration.cpu += static_cast<double>(std::clock() - cpuBegin) / CLOCKS_PER_SEC;
    }
};

struct RuntimeTiming {
    RuntimeDuration read;
    RuntimeDuration initialization;
    RuntimeDuration preprocessing;
    RuntimeDuration enumeration;

    double WallTotal() const {
        return read.wall + initialization.wall + preprocessing.wall + enumeration.wall;
    }
    double CpuTotal() const {
        return read.cpu + initialization.cpu + preprocessing.cpu + enumeration.cpu;
    }
    void Write(std::ostream &out) const {
        out << std::fixed << std::setprecision(6);
        out << "runtime_timing_version: 2\n";
        const char *names[] = {"read", "initialization", "preprocessing", "enumeration"};
        const RuntimeDuration *phases[] = {&read, &initialization, &preprocessing, &enumeration};
        for (int i = 0; i < 4; ++i) {
            out << "wall_" << names[i] << "_s: " << phases[i]->wall << "\n";
            out << "cpu_" << names[i] << "_s: " << phases[i]->cpu << "\n";
        }
        out << "wall_total_s: " << WallTotal() << "\n";
        out << "cpu_total_s: " << CpuTotal() << "\n";
    }
};
