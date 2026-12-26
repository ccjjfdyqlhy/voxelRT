#include "terrain_pool.h"
#include "terrain.h"
#include "world.h"

#include <algorithm>
#include <chrono>

GenChunkJob::GenChunkJob() = default;
GenChunkJob::~GenChunkJob() = default;

TerrainPool& TerrainPool::instance() {
    static TerrainPool pool;
    return pool;
}

TerrainPool::TerrainPool() {
    unsigned hw = std::thread::hardware_concurrency();
    int n = hw > 1 ? (int)hw - 1 : 1;
    n = std::max(1, std::min(8, n));
    m_workers.reserve((size_t)n);
    for (int i = 0; i < n; ++i)
        m_workers.emplace_back([this]() { workerLoop(); });
}

TerrainPool::~TerrainPool() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
        for (auto& job : m_queue) job->cancel.store(true, std::memory_order_relaxed);
    }
    m_workCv.notify_all();
    for (auto& t : m_workers)
        if (t.joinable()) t.join();
}

void TerrainPool::workerLoop() {
    // Pre-touch the thread_local terrain memo tables (each several MB) once
    // per worker: otherwise the first frames of a parallel slide pay their
    // page-fault cost. The dummy chunks are deterministic and discarded.
    {
        Chunk warm;
        terrainGenerateChunk(200, -5, 200, warm);
        Chunk warmSky;
        terrainGenerateChunk(200, 130, 200, warmSky);
    }

    for (;;) {
        std::shared_ptr<GenChunkJob> job;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_workCv.wait(lock, [this]() { return m_stop || !m_queue.empty(); });
            if (m_stop && m_queue.empty()) return;
            job = std::move(m_queue.front());
            m_queue.pop_front();
        }
        if (job->cancel.load(std::memory_order_relaxed)) {
            job->done.store(true, std::memory_order_release);
            { std::lock_guard<std::mutex> lock(m_mutex); }
            m_doneCv.notify_all();
            continue;
        }
        auto out = std::make_unique<Chunk>();
        auto t0 = std::chrono::steady_clock::now();
        terrainGenerateChunk(job->cx, job->cy, job->cz, *out);
        job->genMs = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
        if (!job->cancel.load(std::memory_order_relaxed))
            job->chunk = std::move(out);
        job->done.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lock(m_mutex); }
        m_doneCv.notify_all();
    }
}

void TerrainPool::enqueue(std::shared_ptr<GenChunkJob> job) {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_queue.push_back(std::move(job));
    }
    m_workCv.notify_one();
}

void TerrainPool::submit(std::shared_ptr<GenChunkJob> job) {
    enqueue(std::move(job));
}

void TerrainPool::submitBatch(const std::vector<std::shared_ptr<GenChunkJob>>& jobs) {
    if (jobs.empty()) return;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& job : jobs) m_queue.push_back(job);
    }
    m_workCv.notify_all();
}

void TerrainPool::waitJobs(const std::vector<std::shared_ptr<GenChunkJob>>& jobs) {
    if (jobs.empty()) return;
    std::unique_lock<std::mutex> lock(m_mutex);
    m_doneCv.wait(lock, [&jobs]() {
        for (const auto& job : jobs)
            if (!job->done.load(std::memory_order_acquire)) return false;
        return true;
    });
}
