// nvcc -std=c++20 -arch=sm_86 -O3 -lineinfo racecheck_min.cu -o repro
// compute-sanitizer --tool racecheck --error-exitcode 9 ./repro 32
#include <cstdio>
#include <cstdlib>
#include <cuda/atomic>
#include <cuda_runtime.h>

__global__ void probe(int *result, unsigned reader) {
    __shared__ int word;
    if (threadIdx.x == 0)
        word = 0;
    __syncthreads();
    cuda::atomic_ref<int, cuda::thread_scope_block> value(word);
    if (threadIdx.x == 0)
        value.store(1, cuda::memory_order_release);
    if (threadIdx.x == reader)
        *result = value.load(cuda::memory_order_acquire);
}

#define CHECK(call)                                                                                \
    do {                                                                                           \
        auto e = (call);                                                                           \
        if (e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s\n", cudaGetErrorString(e));                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main(int argc, char **argv) {
    unsigned reader = argc == 2 ? std::atoi(argv[1]) : 32;
    if (reader != 2 && reader != 32)
        return 2;
    int *result, observed;
    CHECK(cudaMalloc(&result, sizeof(int)));
    CHECK(cudaMemset(result, 0xff, sizeof(int)));
    probe<<<1, 64>>>(result, reader);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(&observed, result, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(result));
    std::printf("reader=%u value=%d\n", reader, observed);
    return observed != 0 && observed != 1;
}
