#include <cuda_runtime.h>

__global__ void stress(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  #pragma unroll 8
  for (int k = 0; k < 256; k++) {
    x = fmaf(x, 0.9999f, 0.0001f);
  }
  a[i] = x;
}

int main() {
  const int n = 1 << 22;
  float* d = nullptr;
  if (cudaMalloc(&d, n * sizeof(float)) != cudaSuccess) return 1;
  if (cudaMemset(d, 0, n * sizeof(float)) != cudaSuccess) return 1;
  dim3 block(256);
  dim3 grid((n + block.x - 1) / block.x);
  for (int it = 0; it < 20; it++) {
    stress<<<grid, block>>>(d, n);
  }
  cudaDeviceSynchronize();
  cudaFree(d);
  return 0;
}
