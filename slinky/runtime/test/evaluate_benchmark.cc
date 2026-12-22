#include <benchmark/benchmark.h>

#include <atomic>
#include <chrono>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "slinky/base/span.h"
#include "slinky/base/thread_pool_impl.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

node_context ctx;
var buf(ctx, "buf");
var src(ctx, "src");
var dst(ctx, "dst");
var buf2(ctx, "buf2");
var x(ctx, "x");
var y(ctx, "y");
var z(ctx, "z");
var w(ctx, "w");

constexpr index_t iterations = 100000;

using clock = std::chrono::steady_clock;
using nanoseconds = std::chrono::nanoseconds;

// These benchmarks mostly work by generating nodes around a call counter, and wrapping that node with a loop.
stmt make_call_counter(std::atomic<int>& calls) {
  return call_stmt::make(
      [&](const call_stmt*, eval_context& ctx) -> index_t {
        ++calls;
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});
}
stmt make_call_counter(std::atomic<int>& calls, nanoseconds task_size) {
  return call_stmt::make(
      [&, task_size](const call_stmt*, eval_context& ctx) -> index_t {
        ++calls;
        auto end = std::chrono::steady_clock::now() + task_size;
        while (clock::now() < end) {}
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});
}

stmt make_loop(stmt body) { return loop::make(x, loop::serial, range(0, iterations), 1, body); }

eval_context& bench_context() {
  static char stack[4096];
  static eval_context ctx;
  static const bool init = [&] {
    ctx.reserve(w.id + 1);
    ctx.stack = stack;
    ctx.stack_size = sizeof(stack);
    return true;
  }();
  (void)init;
  return ctx;
}

// For nodes that need a buffer, we can add a buffer outside that loop, the cost of constructing it will be negligible.
std::vector<dim_expr> make_dims(int rank) {
  std::vector<dim_expr> dims;
  index_t stride = 1;
  for (int i = 0; i < rank; ++i) {
    dims.push_back({{0, i + 1}, stride, dim::unfolded});
    stride *= i + 1;
  }
  return dims;
}

stmt make_buf(var buf, int rank, stmt body) { return make_buffer::make(buf, 0, 1, make_dims(rank), body); }

void BM_call(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt body = make_loop(make_call_counter(calls));

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_call);

void BM_let(benchmark::State& state) {
  std::atomic<int> calls = 0;
  std::vector<std::pair<var, expr>> values = {
      {y, constant_buffer::make(raw_buffer::make(1, 1))},
      {z, constant_buffer::make(raw_buffer::make(1, 1))},
      {w, constant_buffer::make(raw_buffer::make(1, 1))},
  };
  values.resize(state.range(0));
  stmt body = make_loop(let_stmt::make(values, make_call_counter(calls)));

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_let)->DenseRange(1, 3);

void BM_block(benchmark::State& state) {
  std::atomic<int> calls = 0;
  std::vector<stmt> call_counters(state.range(0), make_call_counter(calls));
  stmt body = make_loop(block::make(call_counters));

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_block)->RangeMultiplier(2)->Range(2, 16);

void BM_crop_dim(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt c = crop_dim::make(state.range(0) ? src : dst, src, 0, {1, 10}, make_call_counter(calls));
  stmt l = make_loop(c);
  stmt body = make_buf(src, 3, l);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_crop_dim)->DenseRange(0, 1);

void BM_crop_buffer(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt c = crop_buffer::make(state.range(0) ? src : dst, src, {{1, 10}, {}, {2, 20}}, make_call_counter(calls));
  stmt l = make_loop(c);
  stmt body = make_buf(src, 3, l);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_crop_buffer)->DenseRange(0, 1);

void BM_slice_dim(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt c = slice_dim::make(state.range(0) ? src : dst, src, 1, 10, make_call_counter(calls));
  stmt l = make_loop(c);
  stmt body = make_buf(src, 3, l);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_slice_dim)->DenseRange(0, 1);

void BM_slice_dim_by_axis(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt c = slice_dim::make(state.range(0) ? src : dst, src, state.range(1), 0, make_call_counter(calls));
  stmt l = make_loop(c);
  stmt body = make_buf(src, 3, l);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_slice_dim_by_axis)->Args({0, 0})->Args({0, 1})->Args({0, 2})->Args({1, 0})->Args({1, 1})->Args({1, 2});

void BM_slice_buffer(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt c = slice_buffer::make(state.range(0) ? src : dst, src, {10, {}, 20}, make_call_counter(calls));
  stmt l = make_loop(c);
  stmt body = make_buf(src, 3, l);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_slice_buffer)->DenseRange(0, 1);

void BM_transpose(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt c = transpose::make(state.range(0) ? src : dst, src, {0, 1, 2}, make_call_counter(calls));
  stmt l = make_loop(c);
  stmt body = make_buf(src, 3, l);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_transpose)->DenseRange(0, 1);

void BM_allocate(benchmark::State& state) {
  std::atomic<int> calls = 0;
  stmt op = allocate::make(buf, memory_type::stack, 1, make_dims(state.range(0)), make_call_counter(calls));
  stmt body = make_loop(op);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

BENCHMARK(BM_allocate)->DenseRange(0, 4);

enum class dim_type {
  constant,
  expr,
};

void BM_make_buffer(benchmark::State& state, dim_type kind) {
  const int rank = state.range(0);
  std::atomic<int> calls = 0;
  stmt op;
  expr at = buffer_at(src);
  expr elem_size = buffer_elem_size(src);
  stmt call_counter = make_call_counter(calls);
  switch (kind) {
  case dim_type::expr: op = make_buffer::make(buf, at, elem_size, buffer_dims(src, rank), call_counter); break;
  case dim_type::constant: op = make_buffer::make(buf, at, elem_size, make_dims(rank), call_counter); break;
  }
  stmt l = make_loop(op);
  stmt body = make_buf(src, rank, l);

  for (auto _ : state) {
    evaluate(body, bench_context());
  }

  state.SetItemsProcessed(calls);
}

void BM_make_buffer_constant(benchmark::State& state) { BM_make_buffer(state, dim_type::constant); }
void BM_make_buffer_expr(benchmark::State& state) { BM_make_buffer(state, dim_type::expr); }

BENCHMARK(BM_make_buffer_constant)->DenseRange(1, 4);
BENCHMARK(BM_make_buffer_expr)->DenseRange(1, 4);

void benchmark_parallel_loop(benchmark::State& state, bool synchronize, nanoseconds task_size = nanoseconds{1000}) {
  const int workers = state.range(0);

  std::atomic<int> calls = 0;
  stmt body = let_stmt::make({{x, x}}, make_call_counter(calls, task_size), /*is_closure=*/true);

  index_t sem = workers;
  if (synchronize) {
    body = block::make({check::make(semaphore_wait(reinterpret_cast<index_t>(&sem))), body,
        check::make(semaphore_signal(reinterpret_cast<index_t>(&sem)))});
  }
  const int iterations = std::chrono::milliseconds(1) / task_size;
  body = loop::make(x, workers, range(0, iterations), 1, body);

  eval_context eval_ctx;
  eval_ctx.reserve(w.id + 1);
  eval_config config;
  thread_pool_impl t(workers - 1);
  config.thread_pool = &t;
  eval_ctx.config = &config;

  for (auto _ : state) {
    evaluate(body, eval_ctx);
  }

  state.SetItemsProcessed(calls);
}

void BM_parallel_loop_10ns(benchmark::State& state) {
  benchmark_parallel_loop(state, /*synchronize=*/false, nanoseconds{10});
}
void BM_parallel_loop_100ns(benchmark::State& state) {
  benchmark_parallel_loop(state, /*synchronize=*/false, nanoseconds{100});
}
void BM_parallel_loop_1us(benchmark::State& state) {
  benchmark_parallel_loop(state, /*synchronize=*/false, nanoseconds{1000});
}
void BM_parallel_loop_10us(benchmark::State& state) {
  benchmark_parallel_loop(state, /*synchronize=*/false, nanoseconds{10000});
}
void BM_semaphores(benchmark::State& state) { benchmark_parallel_loop(state, /*synchronize=*/true); }

BENCHMARK(BM_parallel_loop_10ns)->RangeMultiplier(2)->Range(1, 16);
BENCHMARK(BM_parallel_loop_100ns)->RangeMultiplier(2)->Range(1, 16);
BENCHMARK(BM_parallel_loop_1us)->RangeMultiplier(2)->Range(1, 16);
BENCHMARK(BM_parallel_loop_10us)->RangeMultiplier(2)->Range(1, 16);
BENCHMARK(BM_semaphores)->RangeMultiplier(2)->Range(1, 16);

}  // namespace slinky
