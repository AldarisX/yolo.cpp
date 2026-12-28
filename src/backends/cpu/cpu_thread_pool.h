// cpu_thread_pool.h - persistent thread pool used by the CPU backend.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#define CPU_PAUSE() _mm_pause()
#else
#define CPU_PAUSE() __builtin_ia32_pause()
#endif

namespace yolo {

class Pool {
public:
    explicit Pool(int n) : n_(std::max(1, n)), nw_(n_ - 1) {
        // Spin before parking only when asked: measured on 16C/32T, spinning is neutral at
        // one-thread-per-core and clearly worse when the pool is oversubscribed (SMT), so the
        // default is the plain condition-variable handshake.
        const char* s = getenv("YOLO_SPIN");
        spin_ = (s && *s) ? std::atoi(s) : 8000;
        for (int i = 0; i < nw_; i++) th_.emplace_back([this] { worker(); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true);
            gen_.fetch_add(1);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }

    void run(int count, const std::function<void(int)>& fn) {
        if (count <= 0) return;
        if (nw_ <= 0 || count == 1) {
            for (int i = 0; i < count; i++) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = &fn;
            count_ = count;
            next_.store(0, std::memory_order_relaxed);
            done_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        // The calling thread pulls tasks too, so `--threads N` means N threads in total rather
        // than N workers plus an idle waiter on an N-core machine.
        for (;;) {
            const int i = next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }
        for (int s = 0; s < spin_; s++) {
            if (done_.load(std::memory_order_acquire) == nw_) return;
            CPU_PAUSE();
        }
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [this] { return done_.load(std::memory_order_acquire) == nw_; });
    }

private:
    void worker() {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            // spin for the next generation, then park
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (spins++ > spin_) {
                    std::unique_lock<std::mutex> lk(m_);
                    cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen || stop_.load(); });
                    break;
                }
                CPU_PAUSE();
            }
            seen = gen_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;
            const std::function<void(int)>* job = job_;
            const int count = count_;
            for (;;) {
                const int i = next_.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                (*job)(i);
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == nw_) cv_done_.notify_one();
            }
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, cv_done_;
    const std::function<void(int)>* job_ = nullptr;
    int count_ = 0;
    std::atomic<int> next_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    int n_ = 1;
    int nw_ = 0;
    int spin_ = 0;
};

}  // namespace yolo
