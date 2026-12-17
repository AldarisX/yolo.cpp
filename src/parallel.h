// parallel.h - minimal, race-free parallel_for (spawn-based; replaced a buggy pool)
#pragma once
#include <algorithm>
#include <functional>
#include <thread>
#include <vector>

namespace yolo {

inline void parallel_for(int count, int max_threads, const std::function<void(int)>& fn) {
    if (count <= 0) return;
    const int T = std::max(1, std::min(max_threads, count));
    if (T == 1) {
        for (int i = 0; i < count; i++) fn(i);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t)(T - 1));
    for (int t = 1; t < T; t++) {
        th.emplace_back([&fn, t, T, count] {
            for (int i = t; i < count; i += T) fn(i);
        });
    }
    for (int i = 0; i < count; i += T) fn(i);
    for (auto& x : th) x.join();
}

}  // namespace yolo
