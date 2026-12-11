#include "slinky/base/thread_pool_impl.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#if !defined(__APPLE__)
#include <chrono>
#include <cstdint>
#include <limits>
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__ANDROID__)
#include <cstring>
#include <sys/system_properties.h>
#endif

namespace slinky {

thread_pool_impl::task_impl::task_impl(std::size_t shard_count, std::size_t n, task_body body, int max_workers)
    : body_(std::move(body)), shard_count_(shard_count), max_workers_(max_workers), todo_(n) {
  std::size_t begin = 0;
  // Divide the work evenly among the shards we have.
  for (std::size_t i = 0; i < shard_count_; ++i) {
    shard& s = shards_[i];
    s.i = begin;
    s.end = ((i + 1) * n) / shard_count_;
    begin = s.end;
  }
}

// We want to allocate memory and use placement new, that is aligned to a cache line. To do that, we'll allocate an
// array of this struct, and then placement new into that array.
struct cache_line {
  alignas(cache_line_size) char data[cache_line_size];
};

slinky::ref_count<thread_pool_impl::task_impl> thread_pool_impl::task_impl::make(
    std::size_t shard_count, std::size_t n, task_body body, int max_workers) {
  static_assert(sizeof(cache_line) == cache_line_size);
  static_assert(sizeof(shard) == cache_line_size, "");
  cache_line* memory = new cache_line[sizeof(task_impl) / cache_line_size + (shard_count - 1)];
  return new (memory) task_impl(shard_count, n, std::move(body), max_workers);
}

void thread_pool_impl::task_impl::destroy() {
  this->~task_impl();
  delete[] reinterpret_cast<cache_line*>(this);
}

std::size_t thread_pool_impl::task_impl::shard::work(task_body& body) {
  std::size_t done = 0;
  while (true) {
    std::size_t i = this->i.fetch_add(1, std::memory_order_relaxed);
    if (i >= end) {
      // There are no more iterations to run.
      break;
    }
    body(i);
    ++done;
  }
  return done;
}

bool thread_pool_impl::task_impl::work(std::size_t worker) {
  std::size_t done = 0;
  {
    task_body body = body_;
    // The first iteration of this loop runs the work allocated to this worker. Subsequent iterations of this loop are
    // stealing work from other workers.
    const std::size_t i0 = worker % shard_count_;
    for (std::size_t i = i0; i < shard_count_; ++i) {
      done += shards_[i].work(body);
    }
    for (std::size_t i = 0; i < i0; ++i) {
      done += shards_[i].work(body);
    }
    // Destroy `body` before decrementing active_workers_ below, so the destructor does not run after the caller
    // disposes of it.
  }
  if (done > 0) {
    todo_ -= done;
  }
  return --active_workers_ == 0;
}

bool thread_pool_impl::task_impl::work() {
  int worker = allocate_worker();
  if (worker >= 0) {
    return work(worker);
  } else {
    return false;
  }
}

bool thread_pool_impl::task_impl::all_work_started() const {
  if (todo_ == 0) return true;
  for (std::size_t i = 0; i < shard_count_; ++i) {
    const shard& s = shards_[i];
    if (s.i < s.end) return false;
  }
  return true;
}

thread_pool_impl::thread_pool_impl(int workers, function_ref<void()> init) : stop_(false) {
  expect_workers(workers);
  auto worker = [this, init]() {
    if (init) init();
    run_worker([this]() -> bool { return stop_.load(std::memory_order_relaxed); }, /*lock_free_condition=*/true);
  };
  for (int i = 0; i < workers; ++i) {
    threads_.push_back(std::thread(worker));
  }
}

thread_pool_impl::~thread_pool_impl() {
  atomic_call([this]() { stop_ = true; });
  cv_worker_.notify_all();
  for (std::thread& i : threads_) {
    i.join();
  }
}

void thread_pool_impl::run_worker(predicate_ref condition, bool lock_free_condition) {
  ++worker_count_;
  wait_for(condition, cv_worker_, lock_free_condition);
  --worker_count_;
}

namespace {

thread_local std::vector<const thread_pool::task*> task_stack;

template <typename... Args>
bool work_on_task(thread_pool_impl::task_impl* t, Args... args) {
  assert(std::find(task_stack.begin(), task_stack.end(), t) == task_stack.end());
  task_stack.push_back(&*t);
  bool completed = t->work(args...);
  task_stack.pop_back();
  return completed;
}

#if defined(__aarch64__) || defined(__arm__)
void yield() { asm volatile("yield" ::: "memory"); }
#elif defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
void yield() { _mm_pause(); }
#else
void yield() { std::this_thread::yield(); }
#endif

#if !defined(__APPLE__)
struct spin_policy {
  int64_t spin_ns;
  int64_t yield_period_ns;
};

const spin_policy& get_spin_policy() {
  static const spin_policy policy = []() -> spin_policy {
#if defined(__ANDROID__)
    // Most Android SoCs (Qualcomm WALT, Tensor G4/G5) hold clocks across short
    // sleeps and regress if idle workers spin across multi-millisecond
    // competing ops (e.g. XNNPACK), so default to a 1 ms spin with 100 us
    // yields. Tensor G6's sched_pixel governor aggressively drops clocks when
    // workers sleep between layers, so keep a 25 ms spin budget with a 250 us
    // periodic yield there.
    char soc_model[PROP_VALUE_MAX] = {};
    if (__system_property_get("ro.soc.model", soc_model) > 0 &&
        std::strcmp(soc_model, "Tensor G6") == 0) {
      return {25000000LL, 250000LL};
    }
    return {1000000LL, 100000LL};
#else
    // Keep desktop/server cores warm across short inter-op gaps without burning
    // CPU when truly idle.
    return {500000LL, 50000LL};
#endif
  }();
  return policy;
}

int64_t monotonic_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
#endif

}  // namespace

ref_count<thread_pool_impl::task_impl> thread_pool_impl::dequeue(int& worker) {
  ref_count<task_impl> result = nullptr;
  for (auto i = task_queue_.begin(); i != task_queue_.end();) {
    ref_count<task_impl>& loop = *i;
    if (loop->all_work_started()) {
      // No more threads can start working on this loop.
      i = task_queue_.erase(i);
    } else if (std::find(task_stack.begin(), task_stack.end(), &*loop) != task_stack.end()) {
      // Don't run the same loop multiple times on the same thread.
      ++i;
    } else {
      // We want to work on this loop, find out which worker we will be.
      worker = loop->allocate_worker();
      if (worker < 0) {
        // No more threads can start working on this loop.
        i = task_queue_.erase(i);
      } else {
        if (worker == 0) {
          // This is the last worker for this loop.
          result = std::move(loop);
          task_queue_.erase(i);
        } else {
          result = loop;
        }
        break;
      }
    }
  }
  if (task_queue_.empty()) {
    has_queued_work_.store(false, std::memory_order_relaxed);
  }
  return result;
}

void thread_pool_impl::wait_for(predicate_ref condition, std::condition_variable& cv, bool lock_free_condition) {
#if defined(__APPLE__)
  // Apple Silicon (particularly 2P+4E A-series chips) regresses if idle
  // workers spin longer and contend for P-cores, so keep a brief fixed spin.
  const int spin_count = lock_free_condition ? 700 : 0;
  int spins = spin_count;
  auto reset_spin = [&]() { spins = spin_count; };
  auto can_spin = [&]() { return spins > 0; };
#else
  // Spin for a bounded duration before sleeping in the OS so back-to-back
  // dispatches stay hot without starving competing pools or burning power.
  const spin_policy& policy = get_spin_policy();
  bool spin_enabled = lock_free_condition && policy.spin_ns > 0;
  int64_t spin_start_ns = 0;
  auto reset_spin = [&]() {
    spin_enabled = lock_free_condition && policy.spin_ns > 0;
    spin_start_ns = 0;
  };
  auto can_spin = [&]() { return spin_enabled; };
#endif

  std::unique_lock l(mutex_);
  while (!condition()) {
    int worker;
    if (auto task = dequeue(worker)) {
      l.unlock();

      // Run the task.
      bool completed = work_on_task(task, worker);

      // We did a task, reset the spin budget.
      reset_spin();

      l.lock();

      if (completed) {
        // We completed the loop, notify the helper CV in case it is waiting for this loop to complete.
        cv_helper_.notify_all();
      }
    } else if (can_spin() && task_queue_.empty()) {
      l.unlock();
#if defined(__APPLE__)
      while (spins-- > 0 && !has_queued_work_.load(std::memory_order_acquire) && !condition()) {
        yield();
      }
#else
      constexpr int min_polls_per_clock_read = 1 << 9;
      constexpr int max_polls_per_clock_read = 1 << 16;
      int64_t next_yield =
          policy.yield_period_ns > 0 ? policy.yield_period_ns : std::numeric_limits<int64_t>::max();
      for (int i = 0;; ++i) {
        if (has_queued_work_.load(std::memory_order_acquire) || condition()) {
          break;
        }
        yield();
        // Amortize clock reads: skip the first 512 polls so short waits never
        // read the clock, then sample at powers of two up to 65,536 and once
        // every 65,536 polls thereafter.
        if (i < min_polls_per_clock_read ||
            ((i & (i - 1)) != 0 && (i % max_polls_per_clock_read) != 0)) {
          continue;
        }
        const int64_t now = monotonic_ns();
        if (spin_start_ns == 0) {
          spin_start_ns = now;
          continue;
        }
        const int64_t elapsed = now - spin_start_ns;
        if (elapsed >= policy.spin_ns) {
          spin_enabled = false;
          break;
        }
        if (elapsed >= next_yield) {
          std::this_thread::yield();
          next_yield = elapsed + policy.yield_period_ns;
        }
      }
#endif
      l.lock();
    } else {
      cv.wait(l);
      reset_spin();
    }
  }
}

void thread_pool_impl::work_until_idle() {
  std::unique_lock l(mutex_);
  int worker;
  while (auto task = dequeue(worker)) {
    l.unlock();

    // Run the task.
    bool completed = work_on_task(task, worker);

    l.lock();

    if (completed) {
      // We completed the loop, notify the helper CV in case it is waiting for this loop to complete.
      cv_helper_.notify_all();
    }
  }
}

void thread_pool_impl::atomic_call(function_ref<void()> t) {
  std::unique_lock l(mutex_);
  t();
  cv_worker_.notify_all();
  cv_helper_.notify_all();
}

ref_count<thread_pool::task> thread_pool_impl::enqueue(std::size_t n, task_body t, int max_workers) {
  assert(n > 0);
  constexpr int max_shards = 8;

  // If the number of workers is less than "infinite", we assume the caller wants a single loop counter.
  // TODO: This is a hack that should be removed when we remove pipelined loops.
  const bool ordered = max_workers < std::numeric_limits<int>::max();

  // Don't try to run more workers than there are work items.
  max_workers = std::min<std::size_t>(n, max_workers);
  const std::size_t shard_count = ordered ? 1 : std::min(max_shards, max_workers);
  auto loop = task_impl::make(shard_count, n, std::move(t), max_workers);
  std::unique_lock l(mutex_);
  task_queue_.push_back(loop);
  has_queued_work_.store(true, std::memory_order_release);
  if (max_workers == 1) {
    cv_worker_.notify_one();
    cv_helper_.notify_one();
  } else {
    cv_worker_.notify_all();
    cv_helper_.notify_all();
  }
  return loop;
}

void thread_pool_impl::wait_for(task* t) {
  task_impl* task = reinterpret_cast<task_impl*>(t);
  bool completed = work_on_task(task);
  if (!completed || !task->done()) {
    // We want to spin a few times before letting the OS take over. This spinning is especially useful because we don't
    // need to lock the mutex.
    const int spin_count = 1000;
    for (int i = 0; i < spin_count; ++i) {
      yield();
      if (task->done()) return;
    }

    // The loop isn't done, work on other tasks while waiting for it to complete.
    wait_for([&]() { return task->done(); }, cv_helper_, /*lock_free_condition=*/true);
  }
}

}  // namespace slinky

