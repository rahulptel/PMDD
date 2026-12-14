#ifndef TEST_CUDA_RUNTIME_H_
#define TEST_CUDA_RUNTIME_H_

#include <stddef.h>

// Runtime calls used by the timing and memory helpers.
typedef int cudaError_t;
typedef int *cudaEvent_t;
const cudaError_t cudaSuccess = 0;
cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes);
cudaError_t cudaEventCreate(cudaEvent_t *event);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t stop);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaGetLastError();
const char *cudaGetErrorString(cudaError_t error);

#endif
