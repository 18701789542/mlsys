#include <cuda_runtime.h>
#include <cstdio>
__global__ void k() {}
int main() {
  k<<<1,1>>>();
  cudaDeviceSynchronize();
  printf("AGENT_RESULT_KEY=dummy_latency_cycles\nAGENT_RESULT_VALUE=123\n");
  return 0;
}