#pragma once
// Persistent sticky-device 2-GPU executor (`Rank 0` on caller thread, `Rank 1` on dedicated worker thread)
// with hot atomic spin-wakeup (~100 ns wake latency) and lockstep host barrier.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "core/error.h"

namespace axd::engine {

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324)  // intentional alignas(64) cacheline separation on hot spin atomics
#endif
class DualRankExecutor {
 public:
  explicit DualRankExecutor(int dev0, int dev1) : dev_{dev0, dev1} {
    worker_ = std::thread([this]() { worker_loop(); });
    std::exception_ptr init_err = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return worker_ready_; });
      init_err = worker_init_err_;
      worker_init_err_ = nullptr;
    }
    if (init_err) {
      stop();
      std::rethrow_exception(init_err);
    }
  }

  ~DualRankExecutor() { stop(); }

  DualRankExecutor(const DualRankExecutor&) = delete;
  DualRankExecutor& operator=(const DualRankExecutor&) = delete;

  int device(int rank) const { return dev_[rank & 1]; }

  template <typename Fn>
  void run_both(Fn&& fn) {
    std::function<void(int)> job = std::forward<Fn>(fn);
    err1_ = nullptr;
    std::exception_ptr err0 = nullptr;
    job_aborted_.store(false, std::memory_order_release);

    cur_job_ = &job;
    const uint64_t next_gen = job_gen_ + 1;
    job_gen_ = next_gen;
    job_gen_fast_.store(next_gen, std::memory_order_release);
    if (worker_sleeping_.load(std::memory_order_acquire)) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        worker_done_ = false;
      }
      cv_start_.notify_one();
    }

    try {
      const cudaError_t e0 = cudaSetDevice(dev_[0]);
      if (e0 != cudaSuccess) {
        vx::fail("DualRankExecutor: cudaSetDevice({}) failed: {}", dev_[0], cudaGetErrorString(e0));
      }
      job(0);
    } catch (...) {
      job_aborted_.store(true, std::memory_order_release);
      err0 = std::current_exception();
    }

    for (int spin = 0; spin < 60000; ++spin) {
      if (worker_done_fast_.load(std::memory_order_acquire) == next_gen) break;
      pause_hint();
    }
    if (worker_done_fast_.load(std::memory_order_acquire) != next_gen) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return worker_done_fast_.load(std::memory_order_acquire) == next_gen; });
    }
    cur_job_ = nullptr;

    if (job_aborted_.load(std::memory_order_acquire)) {
      const uint64_t sync_g = std::max(barrier_gen_[0], barrier_gen_[1]);
      barrier_gen_[0] = sync_g;
      barrier_gen_[1] = sync_g;
      barrier_arrived_[0].store(sync_g, std::memory_order_release);
      barrier_arrived_[1].store(sync_g, std::memory_order_release);
    }

    if (err0) std::rethrow_exception(err0);
    if (err1_) std::rethrow_exception(err1_);
  }

  void host_barrier(int rank) {
    if (job_aborted_.load(std::memory_order_acquire)) {
      vx::fail("DualRankExecutor: peer rank aborted before host_barrier");
    }
    const uint64_t g = barrier_gen_[rank] + 1;
    barrier_gen_[rank] = g;
    barrier_arrived_[rank].store(g, std::memory_order_release);
    const int peer = 1 - rank;
    while (barrier_arrived_[peer].load(std::memory_order_acquire) < g) {
      if (job_aborted_.load(std::memory_order_acquire)) {
        vx::fail("DualRankExecutor: peer rank aborted during host_barrier");
      }
      pause_hint();
    }
  }

 private:
  static inline void pause_hint() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
  }

  void stop() {
    if (!worker_.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++job_gen_;
      job_gen_fast_.store(job_gen_, std::memory_order_release);
    }
    cv_start_.notify_one();
    worker_.join();
  }

  void worker_loop() {
    std::exception_ptr local_init_err = nullptr;
    try {
      const cudaError_t e1 = cudaSetDevice(dev_[1]);
      if (e1 != cudaSuccess) {
        vx::fail("DualRankExecutor: cudaSetDevice({}) failed: {}", dev_[1], cudaGetErrorString(e1));
      }
    } catch (...) {
      local_init_err = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      worker_init_err_ = local_init_err;
      worker_ready_ = true;
    }
    cv_done_.notify_one();
    if (local_init_err) return;

    uint64_t seen_gen = 0;
    for (;;) {
      uint64_t g = job_gen_fast_.load(std::memory_order_acquire);
      if (g == seen_gen) {
        for (int spin = 0; spin < 80000; ++spin) {
          g = job_gen_fast_.load(std::memory_order_acquire);
          if (g != seen_gen) break;
          pause_hint();
        }
      }
      if (g == seen_gen) {
        worker_sleeping_.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() { return job_gen_fast_.load(std::memory_order_acquire) != seen_gen || stop_; });
        worker_sleeping_.store(false, std::memory_order_release);
        g = job_gen_fast_.load(std::memory_order_acquire);
      }
      seen_gen = g;
      if (stop_) return;
      std::function<void(int)>* job = cur_job_;
      try {
        const cudaError_t e1 = cudaSetDevice(dev_[1]);
        if (e1 != cudaSuccess) {
          vx::fail("DualRankExecutor: cudaSetDevice({}) failed: {}", dev_[1], cudaGetErrorString(e1));
        }
        (*job)(1);
      } catch (...) {
        job_aborted_.store(true, std::memory_order_release);
        err1_ = std::current_exception();
      }
      worker_done_fast_.store(seen_gen, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(mu_);
        worker_done_ = true;
      }
      cv_done_.notify_one();
    }
  }

  int dev_[2] = {0, 1};
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  bool worker_ready_ = false;
  bool stop_ = false;
  bool worker_done_ = true;
  uint64_t job_gen_ = 0;
  alignas(64) std::atomic<uint64_t> job_gen_fast_{0};
  alignas(64) std::atomic<uint64_t> worker_done_fast_{0};
  alignas(64) std::atomic<bool> worker_sleeping_{false};
  alignas(64) std::atomic<bool> job_aborted_{false};
  std::function<void(int)>* cur_job_ = nullptr;
  std::exception_ptr worker_init_err_ = nullptr;
  std::exception_ptr err1_ = nullptr;
  alignas(64) std::atomic<uint64_t> barrier_arrived_[2]{{0}, {0}};
  uint64_t barrier_gen_[2] = {0, 0};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

}  // namespace axd::engine
