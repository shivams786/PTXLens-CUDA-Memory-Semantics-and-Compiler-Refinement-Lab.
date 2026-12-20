#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
struct Row {
    int x[GMML_WORDS], r[8];
    unsigned sm[4], done[4];
};
static_assert(sizeof(int) == 4 && std::is_trivially_copyable_v<Row>);
static_assert(alignof(int) >= cuda::atomic_ref<int, cuda::thread_scope_device>::required_alignment);
template <typename T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) {
        if (n)
            check(cudaMalloc(&p, n * sizeof(T)));
    }
    void release() {
        if (p) {
            check(cudaFree(p));
            p = nullptr;
        }
    }
    ~Device() {
        if (p)
            cudaFree(p);
    }
    Device(const Device &) = delete;
};
struct Config {
    int roles, regs, stride;
    Row init;
    void (*launch)(Row *, int, int, unsigned, unsigned);
};
// This kernel runs only after the entire measured grid has completed.
// A full batch falls back to exact host aggregation for any non-binary tuple.
constexpr int threads = 256, sameBin = 256, invalidBin = 257, fallbackBin = 258, width = 259;
struct Partial {
    unsigned bins[width];
};
__global__ void collectRows(const Row *rows, int n, int roles, int regs, Partial *partial) {
    __shared__ unsigned bins[width];
    int lane = threadIdx.x;
    for (int j = lane; j < width; j += threads)
        bins[j] = 0;
    __syncthreads();
    int i = blockIdx.x * threads + lane;
    if (i < n) {
        const Row &row = rows[i];
        bool complete = true, same = true, binary = true;
        for (int j = 0; j < roles; j++) {
            complete &= row.done[j] == 1;
            same &= row.sm[j] == row.sm[0];
        }
        unsigned key = 0;
        for (int j = 0; j < regs; j++) {
            unsigned value = static_cast<unsigned>(row.r[j]);
            binary &= value <= 1;
            key |= (value & 1u) << j;
        }
        if (!complete)
            atomicAdd(&bins[invalidBin], 1u);
        else {
            atomicAdd(&bins[binary ? key : fallbackBin], 1u);
            if (same)
                atomicAdd(&bins[sameBin], 1u);
        }
    }
    __syncthreads();
    for (int j = lane; j < width; j += threads)
        partial[blockIdx.x].bins[j] = bins[j];
}

struct Counts {
    std::map<std::array<int, 8>, uint64_t> hist;
    uint64_t same = 0, invalid = 0;
    bool operator==(const Counts &) const = default;
    void add(const Row &h, const Config &c) {
        if (std::count(h.done, h.done + c.roles, 1u) != c.roles) {
            invalid++;
            return;
        }
        same += std::count(h.sm, h.sm + c.roles, h.sm[0]) == c.roles;
        std::array<int, 8> key{};
        std::copy_n(h.r, c.regs, key.begin());
        hist[key]++;
    }
    void add(const Partial &p, int regs) {
        same += p.bins[sameBin];
        invalid += p.bins[invalidBin];
        for (int k = 0; k < (1 << regs); ++k)
            if (p.bins[k]) {
                std::array<int, 8> key{};
                for (int j = 0; j < regs; ++j)
                    key[j] = (k >> j) & 1;
                hist[key] += p.bins[k];
            }
    }
};

// GENERATED

template <typename T> T number(std::string_view text) {
    T result{};
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error("invalid unsigned argument");
    return result;
}

int main(int argc, char **argv) try {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 7 || prop.warpSize != 32)
        throw std::runtime_error("requires SM70+ with 32 lanes");
    if (argc != 8 && argc != 9)
        throw std::runtime_error(
            "index iterations batch block seed delay memoryMiB [host|gpu|verify]");
    std::string mode = argc == 9 ? argv[8] : "host";
    if (mode != "host" && mode != "gpu" && mode != "verify")
        throw std::runtime_error("invalid aggregation");
    auto c = configs.at(number<unsigned>(argv[1]));
    auto total = number<uint64_t>(argv[2]);
    size_t batch = number<unsigned>(argv[3]);
    unsigned block = number<unsigned>(argv[4]), seed = number<unsigned>(argv[5]),
             delay = number<unsigned>(argv[6]);
    size_t budget = number<unsigned>(argv[7]);
    size_t freeBytes, capacity;
    check(cudaMemGetInfo(&freeBytes, &capacity));
    size_t blocks = mode == "host" ? 0 : (batch + threads - 1) / threads;
    if (!total || total > 1000000000000ULL || budget > 4096 || !batch || batch > 1000000 ||
        batch * sizeof(Row) + blocks * sizeof(Partial) >
            std::min(freeBytes / 2, budget * size_t(1048576)) ||
        block > unsigned(prop.maxThreadsPerBlock) || block <= (c.roles - 1) * c.stride ||
        delay > 1000000)
        throw std::runtime_error("unsafe launch or memory budget");
    Device<Row> dev(batch);
    Device<Partial> partial(blocks);
    std::vector<Partial> sums(blocks);
    std::vector<Row> host(batch);
    Counts result;
    uint64_t reduced = 0, fallback = 0;
    double ms = 0, collection = 0;
    auto start = std::chrono::steady_clock::now();
    for (uint64_t offset = 0; offset < total; offset += batch) {
        size_t n = std::min<uint64_t>(batch, total - offset);
        std::fill_n(host.begin(), n, c.init);
        check(cudaMemcpy(dev.p, host.data(), n * sizeof(Row), cudaMemcpyHostToDevice));
        auto before = std::chrono::steady_clock::now();
        c.launch(dev.p, n, block, seed + unsigned(offset), delay);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before)
                  .count();
        auto collected = std::chrono::steady_clock::now();
        bool raw = mode == "host";
        Counts gpu;
        if (!raw) {
            unsigned groups = (n + threads - 1) / threads;
            collectRows<<<groups, threads>>>(dev.p, n, c.roles, c.regs, partial.p);
            check(cudaGetLastError());
            check(cudaMemcpy(sums.data(), partial.p, groups * sizeof(Partial),
                             cudaMemcpyDeviceToHost));
            for (unsigned j = 0; j < groups; j++) {
                if (sums[j].bins[fallbackBin]) {
                    raw = true;
                    break;
                }
                gpu.add(sums[j], c.regs);
            }
            if (raw)
                fallback++;
            else
                reduced++;
        }
        if (raw || mode == "verify") {
            check(cudaMemcpy(host.data(), dev.p, n * sizeof(Row), cudaMemcpyDeviceToHost));
            Counts reference;
            for (size_t i = 0; i < n; i++)
                reference.add(host[i], c);
            if (!raw && !(reference == gpu))
                throw std::runtime_error("collector mismatch");
            if (raw)
                gpu = std::move(reference);
        } else if (offset == 0)
            check(cudaMemcpy(host.data(), dev.p, sizeof(Row), cudaMemcpyDeviceToHost));
        result.invalid += gpu.invalid;
        result.same += gpu.same;
        for (auto &[key, count] : gpu.hist)
            result.hist[key] += count;
        collection +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - collected)
                .count();
        if (offset == 0) {
            std::cout << "SM";
            for (int j = 0; j < c.roles; j++)
                std::cout << " " << host[0].sm[j];
            std::cout << "\n";
        }
        std::cerr << offset + n << "/" << total << "\r";
    }
    double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "COLLECT " << reduced << " " << fallback << " " << collection << "\n";
    std::cout << "META " << result.same << " " << result.invalid << " " << elapsed << " " << ms
              << " " << prop.major << prop.minor << "\n";
    for (auto &[key, count] : result.hist) {
        std::cout << "H " << count;
        for (int i = 0; i < c.regs; i++)
            std::cout << " " << key[i];
        std::cout << "\n";
    }
    partial.release();
    dev.release();
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
