#pragma once
// Background terrain chunk generation.
//
// Workers only ever call the pure generator terrainGenerateChunk() on their
// own Chunk objects: they never touch a World, its cache or save files. The
// main/loader thread remains responsible for cache lookup, save I/O, packing
// the window mirror and uploading to the GPU.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

struct Chunk;

struct GenChunkJob {
    int64_t cx = 0, cy = 0, cz = 0;
    int     slot = -1;
    uint64_t epoch = 0;
    std::unique_ptr<Chunk> chunk;
    std::atomic<bool> done{false};
    std::atomic<bool> cancel{false};
    double genMs = 0.0;

    GenChunkJob();
    ~GenChunkJob();
    GenChunkJob(const GenChunkJob&) = delete;
    GenChunkJob& operator=(const GenChunkJob&) = delete;
};

class TerrainPool {
public:
    static TerrainPool& instance();

    int threadCount() const { return (int)m_workers.size(); }

    void submit(std::shared_ptr<GenChunkJob> job);
    void submitBatch(const std::vector<std::shared_ptr<GenChunkJob>>& jobs);
    // Blocks until every job in the list has been processed (or cancelled).
    void waitJobs(const std::vector<std::shared_ptr<GenChunkJob>>& jobs);

private:
    TerrainPool();
    ~TerrainPool();
    TerrainPool(const TerrainPool&) = delete;
    TerrainPool& operator=(const TerrainPool&) = delete;

    void workerLoop();
    void enqueue(std::shared_ptr<GenChunkJob> job);

    std::mutex m_mutex;
    std::condition_variable m_workCv;
    std::condition_variable m_doneCv;
    std::deque<std::shared_ptr<GenChunkJob>> m_queue;
    std::vector<std::thread> m_workers;
    bool m_stop = false;
};
