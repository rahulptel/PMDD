#ifndef CUDA_ERROR_CUH_
#define CUDA_ERROR_CUH_

#include <cuda_runtime.h>
#include <string>

inline bool set_reason(std::string *reason, const std::string &message) {
    if (reason != NULL) {
        *reason = message;
    }
    return false;
}

inline bool cuda_ok(cudaError_t err, const char *where, std::string *reason) {
    if (err == cudaSuccess) {
        return true;
    }
    std::string msg = where;
    msg += ": ";
    msg += cudaGetErrorString(err);
    return set_reason(reason, msg);
}

inline bool sync_kernel(const char *where, std::string *reason) {
    if (!cuda_ok(cudaGetLastError(), where, reason))
        return false;
    return cuda_ok(cudaDeviceSynchronize(), where, reason);
}

#endif
