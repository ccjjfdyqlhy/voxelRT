// Terrain generation micro-benchmark.
//
// Measures pure terrainGenerateChunk() throughput and content hashes for a
// single thread and for a set of worker counts. The hash covers every byte
// of the generated Chunk (cells, subdiv table, sub-grids), so parallel runs
// must print the same value as the single-threaded baseline.
//
//   ./build/bench_terrain [--cy N] [--chunks N] [--cx N] [--cz N]
//
// Defaults: cy=-5 (underground cave band), 1024 chunks in a 32x32 XZ area
// at chunk x/z 200..231 (natural terrain away from the flat spawn zone).

#include "terrain.h"
#include "world.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

static uint64_t chunkHash(const Chunk& c) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    };
    mix(c.cells, sizeof(c.cells));
    for (int i = 0; i < CHUNK_CELLS; ++i) {
        int32_t s = c.subdiv[i];
        mix(&s, sizeof(s));
    }
    if (!c.sub.empty()) mix(c.sub.data(), c.sub.size());
    return h;
}

int main(int argc, char** argv) {
    int cy = -5;
    int count = 1024;
    int64_t c0x = 200, c0z = 200;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--cy") && i + 1 < argc) cy = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunks") && i + 1 < argc) count = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cx") && i + 1 < argc) c0x = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--cz") && i + 1 < argc) c0z = atoll(argv[++i]);
        else {
            fprintf(stderr, "usage: bench_terrain [--cy N] [--chunks N] [--cx N] [--cz N]\n");
            return 2;
        }
    }
    if (count < 1) count = 1;
    const int span = 32;

    // single thread (also warms the main thread's thread_local caches)
    { Chunk warm; terrainGenerateChunk(c0x, cy, c0z, warm); }
    auto t0 = Clock::now();
    uint64_t baselineHash = 0;
    for (int i = 0; i < count; ++i) {
        Chunk ch;
        terrainGenerateChunk(c0x + (i % span), cy, c0z + (i / span), ch);
        baselineHash ^= chunkHash(ch);
    }
    double singleMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    printf("threads=1 cy=%d chunks=%d ms=%.3f us_per_chunk=%.2f hash=%016llx\n",
           cy, count, singleMs, singleMs * 1000.0 / count,
           (unsigned long long)baselineHash);

    unsigned hw = std::thread::hardware_concurrency();
    std::vector<int> threadCounts;
    for (int n : {2, 4, 6, 8, 12})
        if (n <= (int)std::max(hw, 2u)) threadCounts.push_back(n);
    if (threadCounts.empty()) threadCounts.push_back(2);

    for (int nt : threadCounts) {
        std::vector<Chunk> out((size_t)count);
        std::atomic<int> next{0};
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> workers;
        workers.reserve((size_t)nt);
        for (int k = 0; k < nt; ++k) {
            workers.emplace_back([&]() {
                // warm this worker's thread_local memo tables before timing
                Chunk warm;
                terrainGenerateChunk(c0x, cy, c0z, warm);
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                int i;
                while ((i = next.fetch_add(1)) < count)
                    terrainGenerateChunk(c0x + (i % span), cy, c0z + (i / span), out[(size_t)i]);
            });
        }
        while (ready.load(std::memory_order_acquire) < nt) std::this_thread::yield();
        auto start = Clock::now();
        go.store(true, std::memory_order_release);
        for (auto& w : workers) w.join();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        uint64_t hash = 0;
        for (const Chunk& ch : out) hash ^= chunkHash(ch);
        printf("threads=%d cy=%d chunks=%d ms=%.3f us_per_chunk=%.2f hash=%016llx match=%d\n",
               nt, cy, count, ms, ms * 1000.0 / count,
               (unsigned long long)hash, hash == baselineHash ? 1 : 0);
        if (hash != baselineHash) return 1;
    }
    return 0;
}
