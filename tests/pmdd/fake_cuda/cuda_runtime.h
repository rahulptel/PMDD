#ifndef TEST_CUDA_RUNTIME_H_
#define TEST_CUDA_RUNTIME_H_

// Only the runtime surface used by cuda_timing.cuh; no GPU required.
typedef int cudaError_t;
typedef int *cudaEvent_t;
const cudaError_t cudaSuccess = 0;
cudaError_t cudaEventCreate(cudaEvent_t *event);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t stop);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaGetLastError();
const char *cudaGetErrorString(cudaError_t error);

#endif
