#include <gtest/gtest.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "slinky/base/span.h"
#include "slinky/base/thread_pool_impl.h"
#include "slinky/base/util.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

namespace {

node_context ctx;
var x(ctx, "x");
var y(ctx, "y");

eval_context make_context() {
  eval_context result;
  result.reserve(y.id + 1);
  return result;
}

}  // namespace

bool operator==(const raw_buffer& a, const raw_buffer& b) {
  if (a.base != b.base) return false;
  if (a.elem_size != b.elem_size) return false;
  if (a.rank != b.rank) return false;
  for (std::size_t d = 0; d < a.rank; ++d) {
    if (a.dim(d) != b.dim(d)) return false;
  }
  return true;
}

TEST(evaluate, arithmetic) {
  eval_context context = make_context();
  context[x] = 4;

  ASSERT_EQ(evaluate(x + 5, context), 9);
  ASSERT_EQ(evaluate(x - 3, context), 1);
  ASSERT_EQ(evaluate(x * 2, context), 8);
  ASSERT_EQ(evaluate(x / 2, context), 2);
  ASSERT_EQ(evaluate(x % 3, context), 1);
  ASSERT_EQ(evaluate(x < 4, context), 0);
  ASSERT_EQ(evaluate(x < 5, context), 1);
  ASSERT_EQ(evaluate(x <= 3, context), 0);
  ASSERT_EQ(evaluate(x <= 4, context), 1);
  ASSERT_EQ(evaluate(x > 3, context), 1);
  ASSERT_EQ(evaluate(x > 4, context), 0);
  ASSERT_EQ(evaluate(x >= 4, context), 1);
  ASSERT_EQ(evaluate(x >= 5, context), 0);
  ASSERT_EQ(evaluate(x == 4, context), 1);
  ASSERT_EQ(evaluate(x == 5, context), 0);
  ASSERT_EQ(evaluate(x != 4, context), 0);
  ASSERT_EQ(evaluate(x != 5, context), 1);

  ASSERT_EQ(evaluate((x + 2) / 3, context), 2);

  bool called = false;
  expr fail = call::make(
      [&called](const call*, eval_context&) -> index_t {
        called = true;
        return 0;
      },
      {x});
  ASSERT_EQ(evaluate(and_then(expr(true), expr(true))), true);
  ASSERT_EQ(evaluate(and_then(expr(true), expr(false))), false);
  ASSERT_EQ(evaluate(and_then(expr(false), fail)), false);
  ASSERT_FALSE(called);
  ASSERT_EQ(evaluate(or_else(expr(true), expr(true))), true);
  ASSERT_EQ(evaluate(or_else(expr(false), expr(true))), true);
  ASSERT_EQ(evaluate(or_else(expr(false), expr(false))), false);
  ASSERT_EQ(evaluate(or_else(expr(true), fail)), true);
  ASSERT_FALSE(called);
}

TEST(evaluate, buffer_fields) {
  eval_context context = make_context();
  buffer<int, 1> buf({10});
  context[x] = reinterpret_cast<index_t>(&buf);

  ASSERT_EQ(evaluate(buffer_rank(x), context), 1);
  ASSERT_EQ(evaluate(buffer_elem_size(x), context), 4);
  ASSERT_EQ(evaluate(buffer_size_bytes(x), context), 40);
  ASSERT_EQ(evaluate(buffer_min(x, 0), context), 0);
  ASSERT_EQ(evaluate(buffer_max(x, 0), context), 9);
  ASSERT_EQ(evaluate(buffer_stride(x, 0), context), 4);
  ASSERT_EQ(evaluate(buffer_fold_factor(x, 0), context), dim::unfolded);
}

TEST(evaluate, user_defined_call) {
  auto fn = [](const call* op, eval_context& ctx) {
    index_t x = evaluate(op->args[0], ctx);
    index_t y = evaluate(op->args[1], ctx);
    return x * y;
  };

  eval_context context = make_context();
  context[x] = 3;
  context[y] = 4;
  ASSERT_EQ(evaluate(call::make(intrinsic::none, fn, {x, y}), context), 12);
}

TEST(evaluate, call) {
  std::vector<index_t> calls;
  stmt c = call_stmt::make(
      [&](const call_stmt*, eval_context& ctx) -> index_t {
        calls.push_back(ctx[x]);
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});

  eval_context context = make_context();
  context[x] = 2;

  int result = evaluate(c, context);
  ASSERT_EQ(result, 0);
  ASSERT_EQ(calls.size(), 1);
  ASSERT_EQ(calls[0], 2);
}

TEST(evaluate, loop) {
  eval_context ctx = make_context();
  thread_pool_impl t;
  eval_config cfg;
  cfg.thread_pool = &t;
  ctx.config = &cfg;

  for (int max_workers : {loop::serial, 2, 3, loop::parallel}) {
    std::atomic<index_t> sum_x = 0;
    stmt c = call_stmt::make(
        [&](const call_stmt*, eval_context& ctx) -> index_t {
          sum_x += ctx[x];
          return 0;
        },
        span<var>{}, span<var>{}, {}, {});

    stmt l = loop::make(x, max_workers, range(2, 12), 3, c);

    int result = evaluate(l, ctx);
    ASSERT_EQ(result, 0);
    ASSERT_EQ(sum_x, 2 + 5 + 8 + 11);
  }
}

void assert_buffer_extents_are(const raw_buffer& buf, const std::vector<int>& extents) {
  ASSERT_EQ(buf.rank, extents.size());
  for (std::size_t d = 0; d < extents.size(); ++d) {
    ASSERT_EQ(extents[d], buf.dim(d).extent());
  }
}

const void* not_null = &ctx;  // any global

stmt make_check(var buffer, std::vector<int> extents, const void* base = nullptr) {
  return call_stmt::make(
      [=](const call_stmt*, eval_context& ctx) -> index_t {
        const raw_buffer& buf = *ctx.lookup_buffer(buffer);
        assert_buffer_extents_are(buf, extents);
        if (base == not_null) {
          assert(buf.base);
        } else {
          assert(buf.base == base);
        }
        return 0;
      },
      span<var>{}, {&buffer, 1}, {}, {});
}

TEST(evaluate, buffer_fields_broadcast) {
  eval_context ctx = make_context();
  buffer<int, 1> buf({10});
  ctx[x] = reinterpret_cast<index_t>(&buf);

  ASSERT_EQ(evaluate(buffer_rank(x), ctx), 1);
  ASSERT_EQ(evaluate(buffer_stride(x, 1), ctx), 0);
  ASSERT_EQ(evaluate(buffer_fold_factor(x, 1), ctx), 0);
}

TEST(evaluate, allocate) {
  eval_context ctx = make_context();
  expr elem_size = 1;
  evaluate(allocate::make(x, memory_type::automatic, elem_size, {{{0, 3}, 1}}, make_check(x, {4}, not_null)), ctx);
  evaluate(allocate::make(
               x, memory_type::automatic, elem_size, {{{0, 3}, 1}, dim::broadcast()}, make_check(x, {4}, not_null)),
      ctx);
  evaluate(allocate::make(x, memory_type::automatic, elem_size, {{{0, 3}, 1}, dim::broadcast(), dim::broadcast()},
               make_check(x, {4}, not_null)),
      ctx);
}

TEST(evaluate, allocate_stack) {
  std::vector<char> storage(256);
  std::size_t heap_allocs = 0;
  std::size_t heap_frees = 0;

  eval_config cfg;
  cfg.base_alignment = 32;
  cfg.use_memory_pool = false;
  cfg.auto_stack_threshold = 64;
  cfg.allocate = [&](std::size_t size, std::size_t alignment) {
    ++heap_allocs;
    return allocate_bytes(size, alignment);
  };
  cfg.free = [&](void* ptr, std::size_t size) {
    ++heap_frees;
    deallocate_bytes(ptr, size);
  };

  eval_context ctx = make_context();
  ctx.config = &cfg;
  // Start from an unaligned address to exercise alignment padding.
  ctx.stack = storage.data() + 1;
  ctx.stack_size = storage.size() - 1;

  auto in_storage = [&](const void* ptr, std::size_t size) {
    const auto base = reinterpret_cast<std::uintptr_t>(ptr);
    const auto begin = reinterpret_cast<std::uintptr_t>(storage.data() + 1);
    const auto end = reinterpret_cast<std::uintptr_t>(storage.data() + storage.size());
    return base >= begin && base + size <= end;
  };

  // Nested allocations use disjoint, aligned slices of `ctx.stack`, and restore `ctx.stack` on exit.
  const void* outer_base = nullptr;
  const void* inner_base = nullptr;
  stmt inner = allocate::make(y, memory_type::automatic, 1, {{{0, 19}, 1}},
      call_stmt::make(
          [&](const call_stmt*, eval_context& c) -> index_t {
            const raw_buffer* bx = c.lookup_buffer(x);
            const raw_buffer* by = c.lookup_buffer(y);
            outer_base = bx->base;
            inner_base = by->base;
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(outer_base) % cfg.base_alignment, 0u);
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(inner_base) % cfg.base_alignment, 0u);
            EXPECT_TRUE(in_storage(outer_base, 40));
            EXPECT_TRUE(in_storage(inner_base, 20));
            EXPECT_GE(reinterpret_cast<std::uintptr_t>(inner_base), reinterpret_cast<std::uintptr_t>(outer_base) + 40);
            std::memset(bx->base, 0x11, 40);
            std::memset(by->base, 0x22, 20);
            EXPECT_LT(c.stack_size, storage.size() - 1);
            return 0;
          },
          span<var>{}, span<var>{}, {}, {}));
  stmt outer = allocate::make(x, memory_type::stack, 1, {{{0, 39}, 1}}, inner);

  ASSERT_EQ(evaluate(outer, ctx), 0);
  EXPECT_EQ(heap_allocs, 0u);
  EXPECT_EQ(heap_frees, 0u);
  EXPECT_EQ(ctx.stack, storage.data() + 1);
  EXPECT_EQ(ctx.stack_size, storage.size() - 1);

  // Sequential allocations reuse the same stack region.
  const void* first_base = nullptr;
  const void* second_base = nullptr;
  stmt seq = block::make({
      allocate::make(x, memory_type::stack, 1, {{{0, 31}, 1}},
          call_stmt::make(
              [&](const call_stmt*, eval_context& c) -> index_t {
                first_base = c.lookup_buffer(x)->base;
                return 0;
              },
              span<var>{}, span<var>{}, {}, {})),
      allocate::make(x, memory_type::stack, 1, {{{0, 31}, 1}},
          call_stmt::make(
              [&](const call_stmt*, eval_context& c) -> index_t {
                second_base = c.lookup_buffer(x)->base;
                return 0;
              },
              span<var>{}, span<var>{}, {}, {})),
  });
  ASSERT_EQ(evaluate(seq, ctx), 0);
  EXPECT_EQ(first_base, second_base);
  EXPECT_EQ(heap_allocs, 0u);
  EXPECT_EQ(ctx.stack, storage.data() + 1);
  EXPECT_EQ(ctx.stack_size, storage.size() - 1);

  // `memory_type::heap` never uses `ctx.stack`.
  stmt heap_only = allocate::make(x, memory_type::heap, 1, {{{0, 15}, 1}},
      call_stmt::make(
          [&](const call_stmt*, eval_context& c) -> index_t {
            EXPECT_FALSE(in_storage(c.lookup_buffer(x)->base, 16));
            EXPECT_EQ(c.stack, storage.data() + 1);
            EXPECT_EQ(c.stack_size, storage.size() - 1);
            return 0;
          },
          span<var>{}, span<var>{}, {}, {}));
  ASSERT_EQ(evaluate(heap_only, ctx), 0);
  EXPECT_EQ(heap_allocs, 1u);
  EXPECT_EQ(heap_frees, 1u);
}

TEST(evaluate, allocate_stack_overflow_and_pool) {
  std::size_t heap_allocs = 0;
  std::size_t heap_frees = 0;

  eval_config cfg;
  cfg.base_alignment = 32;
  cfg.use_memory_pool = false;
  cfg.auto_stack_threshold = 64;
  cfg.allocate = [&](std::size_t size, std::size_t alignment) {
    ++heap_allocs;
    return allocate_bytes(size, alignment);
  };
  cfg.free = [&](void* ptr, std::size_t size) {
    ++heap_frees;
    deallocate_bytes(ptr, size);
  };

  eval_context ctx = make_context();
  ctx.config = &cfg;

  // Zero-byte stack allocations do not allocate a stack buffer when `ctx.stack` is null or lacks alignment padding.
  for (memory_type storage : {memory_type::automatic, memory_type::stack}) {
    auto check_zero = call_stmt::make(
        [&](const call_stmt*, eval_context& c) -> index_t {
          EXPECT_EQ(c.lookup_buffer(x)->base, nullptr);
          EXPECT_EQ(c.stack, nullptr);
          EXPECT_EQ(c.stack_size, 0u);
          return 0;
        },
        span<var>{}, span<var>{}, {}, {});
    ASSERT_EQ(evaluate(allocate::make(x, storage, 0, {{{0, 3}, 0}}, check_zero), ctx), 0);
  }
  {
    std::vector<char> tiny(64);
    char* unaligned = align_up(tiny.data(), cfg.base_alignment) + 1;
    ctx.stack = unaligned;
    ctx.stack_size = 4;
    auto check_zero_unaligned = call_stmt::make(
        [&](const call_stmt*, eval_context& c) -> index_t {
          EXPECT_EQ(c.lookup_buffer(x)->base, nullptr);
          EXPECT_EQ(c.stack, unaligned);
          EXPECT_EQ(c.stack_size, 4u);
          return 0;
        },
        span<var>{}, span<var>{}, {}, {});
    ASSERT_EQ(evaluate(allocate::make(x, memory_type::stack, 0, {{{0, 3}, 0}}, check_zero_unaligned), ctx), 0);
    ctx.stack = nullptr;
    ctx.stack_size = 0;
  }
  EXPECT_EQ(heap_allocs, 0u);
  EXPECT_EQ(ctx.stack, nullptr);
  EXPECT_EQ(ctx.stack_size, 0u);

  // Null stack checks out a pooled stack buffer (not `config.allocate`), installs its remainder into `ctx.stack` for
  // nested allocations, and restores `ctx.stack` on exit.
  const void* first_pooled = nullptr;
  const void* second_pooled = nullptr;
  stmt nested_pooled = allocate::make(x, memory_type::stack, 1, {{{0, 15}, 1}},
      allocate::make(y, memory_type::automatic, 1, {{{0, 31}, 1}},
          call_stmt::make(
              [&](const call_stmt*, eval_context& c) -> index_t {
                const raw_buffer* bx = c.lookup_buffer(x);
                const raw_buffer* by = c.lookup_buffer(y);
                first_pooled = bx->base;
                EXPECT_NE(bx->base, nullptr);
                EXPECT_EQ(reinterpret_cast<std::uintptr_t>(bx->base) % cfg.base_alignment, 0u);
                EXPECT_EQ(reinterpret_cast<std::uintptr_t>(by->base) % cfg.base_alignment, 0u);
                // `y` should be bump-allocated from the same pooled stack buffer right after `x`.
                EXPECT_EQ(by->base, align_up(static_cast<char*>(bx->base) + 16, cfg.base_alignment));
                EXPECT_GE(c.stack_size, cfg.auto_stack_threshold * 4 - 64);
                return 0;
              },
              span<var>{}, span<var>{}, {}, {})));
  ASSERT_EQ(evaluate(nested_pooled, ctx), 0);
  EXPECT_EQ(heap_allocs, 0u);
  EXPECT_EQ(ctx.stack, nullptr);
  EXPECT_EQ(ctx.stack_size, 0u);

  // Subsequent stack allocation with null `ctx.stack` reuses the buffer from the thread-local pool.
  ASSERT_EQ(evaluate(allocate::make(x, memory_type::automatic, 1, {{{0, 15}, 1}},
                         call_stmt::make(
                             [&](const call_stmt*, eval_context& c) -> index_t {
                               second_pooled = c.lookup_buffer(x)->base;
                               return 0;
                             },
                             span<var>{}, span<var>{}, {}, {})),
                ctx),
      0);
  EXPECT_EQ(second_pooled, first_pooled);
  EXPECT_EQ(heap_allocs, 0u);
  EXPECT_EQ(ctx.stack, nullptr);
  EXPECT_EQ(ctx.stack_size, 0u);

  // Allocation exceeding `auto_stack_threshold` still goes to heap even when `ctx.stack` has room.
  std::vector<char> storage(256);
  ctx.stack = storage.data();
  ctx.stack_size = storage.size();
  ASSERT_EQ(
      evaluate(allocate::make(x, memory_type::automatic, 1, {{{0, 99}, 1}}, make_check(x, {100}, not_null)), ctx), 0);
  EXPECT_EQ(heap_allocs, 1u);
  EXPECT_EQ(heap_frees, 1u);
  EXPECT_EQ(ctx.stack, storage.data());
  EXPECT_EQ(ctx.stack_size, storage.size());

  // Allocation whose raw size fits `stack_size`, but not after alignment padding, allocates a new stack buffer.
  char* aligned = align_up(storage.data(), cfg.base_alignment);
  ctx.stack = aligned + 1;
  ctx.stack_size = 32;
  ASSERT_EQ(evaluate(allocate::make(x, memory_type::stack, 1, {{{0, 31}, 1}},
                         call_stmt::make(
                             [&](const call_stmt*, eval_context& c) -> index_t {
                               const void* base = c.lookup_buffer(x)->base;
                               EXPECT_EQ(reinterpret_cast<std::uintptr_t>(base) % cfg.base_alignment, 0u);
                               const auto addr = reinterpret_cast<std::uintptr_t>(base);
                               const auto begin = reinterpret_cast<std::uintptr_t>(storage.data());
                               EXPECT_TRUE(addr < begin || addr >= begin + storage.size());
                               return 0;
                             },
                             span<var>{}, span<var>{}, {}, {})),
                ctx),
      0);
  EXPECT_EQ(heap_allocs, 1u);
  EXPECT_EQ(ctx.stack, aligned + 1);
  EXPECT_EQ(ctx.stack_size, 32u);

  // Nested overflow: outer fits in caller's stack, inner overflows into a new pooled stack buffer, and a third
  // allocation inside inner bumps from that new stack buffer.
  var z(slinky::ctx, "z");
  ctx.reserve(z.id + 1);
  ctx.stack = aligned;
  ctx.stack_size = 64;
  stmt nested = allocate::make(x, memory_type::stack, 1, {{{0, 47}, 1}},
      allocate::make(y, memory_type::stack, 1, {{{0, 31}, 1}},
          allocate::make(z, memory_type::stack, 1, {{{0, 15}, 1}},
              call_stmt::make(
                  [&](const call_stmt*, eval_context& c) -> index_t {
                    EXPECT_EQ(c.lookup_buffer(x)->base, aligned);
                    const void* y_base = c.lookup_buffer(y)->base;
                    const void* z_base = c.lookup_buffer(z)->base;
                    const auto by = reinterpret_cast<std::uintptr_t>(y_base);
                    const auto begin = reinterpret_cast<std::uintptr_t>(aligned);
                    EXPECT_TRUE(by < begin || by >= begin + 64);
                    // `z` should bump-allocate right after `y` in the new pooled stack buffer.
                    EXPECT_EQ(z_base, align_up(static_cast<const char*>(y_base) + 32, cfg.base_alignment));
                    EXPECT_GT(c.stack_size, 0u);
                    std::memset(c.lookup_buffer(x)->base, 0x11, 48);
                    std::memset(c.lookup_buffer(y)->base, 0x22, 32);
                    std::memset(c.lookup_buffer(z)->base, 0x33, 16);
                    return 0;
                  },
                  span<var>{}, span<var>{}, {}, {}))));
  ASSERT_EQ(evaluate(nested, ctx), 0);
  EXPECT_EQ(heap_allocs, 1u);
  EXPECT_EQ(ctx.stack, aligned);
  EXPECT_EQ(ctx.stack_size, 64u);

  // Stack allocation larger than the default pooled stack buffer size succeeds without using `config.allocate`.
  constexpr index_t large_size = 128 * 1024;
  ASSERT_EQ(evaluate(allocate::make(x, memory_type::stack, 1, {{{0, large_size - 1}, 1}},
                         call_stmt::make(
                             [&](const call_stmt*, eval_context& c) -> index_t {
                               const raw_buffer* bx = c.lookup_buffer(x);
                               EXPECT_NE(bx->base, nullptr);
                               EXPECT_EQ(reinterpret_cast<std::uintptr_t>(bx->base) % cfg.base_alignment, 0u);
                               std::memset(bx->base, 0x33, large_size);
                               return 0;
                             },
                             span<var>{}, span<var>{}, {}, {})),
                ctx),
      0);
  EXPECT_EQ(heap_allocs, 1u);
  EXPECT_EQ(ctx.stack, aligned);
  EXPECT_EQ(ctx.stack_size, 64u);
}

TEST(evaluate, allocate_stack_copy_and_parallel) {
  std::vector<char> storage(256);
  eval_context ctx = make_context();
  ctx.stack = storage.data();
  ctx.stack_size = storage.size();

  // Copy construction and copy assignment clear `stack` and `stack_size`.
  eval_context copy_constructed(ctx);
  EXPECT_EQ(copy_constructed.stack, nullptr);
  EXPECT_EQ(copy_constructed.stack_size, 0u);

  eval_context copy_assigned;
  copy_assigned.stack = storage.data();
  copy_assigned.stack_size = storage.size();
  copy_assigned = ctx;
  EXPECT_EQ(copy_assigned.stack, nullptr);
  EXPECT_EQ(copy_assigned.stack_size, 0u);

  // Parallel loop without `init_context` uses the thread-local stack pool for workers (zero `config.allocate` calls),
  // and does not clobber live outer stack allocations even when the calling thread participates in the parallel loop.
  thread_pool_impl t(3);
  std::atomic<std::size_t> heap_allocs = 0;
  eval_config cfg;
  cfg.thread_pool = &t;
  cfg.use_memory_pool = false;
  cfg.allocate = [&](std::size_t size, std::size_t alignment) {
    ++heap_allocs;
    return allocate_bytes(size, alignment);
  };
  cfg.free = [](void* ptr, std::size_t size) { deallocate_bytes(ptr, size); };
  ctx.config = &cfg;

  // Test with null `ctx.stack` too so the outer allocation itself comes from the thread-local pool.
  ctx.stack = nullptr;
  ctx.stack_size = 0;

  stmt init_outer = call_stmt::make(
      [&](const call_stmt*, eval_context& c) -> index_t {
        std::memset(c.lookup_buffer(y)->base, 0x5A, 64);
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});
  stmt check_outer = call_stmt::make(
      [&](const call_stmt*, eval_context& c) -> index_t {
        const auto* bytes = static_cast<const unsigned char*>(c.lookup_buffer(y)->base);
        for (int i = 0; i < 64; ++i) {
          EXPECT_EQ(bytes[i], 0x5Au);
        }
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});
  stmt inner_body = allocate::make(y, memory_type::stack, 1, {{{0, 63}, 1}},
      call_stmt::make(
          [&](const call_stmt*, eval_context& c) -> index_t {
            std::memset(c.lookup_buffer(y)->base, 0xA5, 64);
            return 0;
          },
          span<var>{}, span<var>{}, {}, {}));
  stmt outer_parallel = allocate::make(y, memory_type::stack, 1, {{{0, 63}, 1}},
      block::make({init_outer, loop::make(x, loop::parallel, range(0, 16), 1, inner_body), check_outer}));
  ASSERT_EQ(evaluate(outer_parallel, ctx), 0);
  EXPECT_EQ(heap_allocs.load(), 0u);
  EXPECT_EQ(ctx.stack, nullptr);
  EXPECT_EQ(ctx.stack_size, 0u);

  // Parallel loop with `init_context` supplying per-context stacks uses the caller-supplied worker stacks directly.
  std::mutex m;
  std::deque<std::vector<char>> worker_stacks;
  cfg.init_context = [&](eval_context& worker_ctx, const eval_context&) {
    std::unique_lock l(m);
    worker_stacks.emplace_back(256);
    worker_ctx.stack = worker_stacks.back().data();
    worker_ctx.stack_size = worker_stacks.back().size();
  };
  stmt check_worker_stack = allocate::make(y, memory_type::stack, 1, {{{0, 31}, 1}},
      call_stmt::make(
          [&](const call_stmt*, eval_context& c) -> index_t {
            std::memset(c.lookup_buffer(y)->base, 1, 32);
            EXPECT_LT(c.stack_size, 256u);
            return 0;
          },
          span<var>{}, span<var>{}, {}, {}));
  ctx.stack = storage.data();
  ctx.stack_size = storage.size();
  ASSERT_EQ(evaluate(loop::make(x, loop::parallel, range(0, 8), 1, check_worker_stack), ctx), 0);
  EXPECT_EQ(heap_allocs.load(), 0u);
  EXPECT_EQ(ctx.stack, storage.data());
  EXPECT_EQ(ctx.stack_size, storage.size());
}

TEST(evaluate, make_buffer) {
  eval_context ctx = make_context();
  expr base = 0;
  expr elem_size = 1;
  evaluate(make_buffer::make(x, base, elem_size, {{{0, 3}, 1}}, make_check(x, {4})), ctx);
  evaluate(make_buffer::make(x, base, elem_size, {{{0, 3}, 1}, dim::broadcast()}, make_check(x, {4})), ctx);
  evaluate(make_buffer::make(x, base, elem_size, {{{0, 3}, 1}, dim::broadcast(), dim::broadcast()}, make_check(x, {4})),
      ctx);
}

TEST(evaluate, crop_dim) {
  eval_context ctx = make_context();
  buffer<int, 2> buf({10, 20});
  buf.allocate();
  ctx[x] = reinterpret_cast<index_t>(&buf);
  buffer<int, 1> y_buf({3});
  ctx[y] = reinterpret_cast<index_t>(&y_buf);

  auto buf_before = buf;

  evaluate(crop_dim::make(x, x, 0, {1, 3}, make_check(x, {3, 20}, buf.address_at(1, slinky::slice))), ctx);
  evaluate(crop_dim::make(y, x, 0, {1, 3},
               block::make({
                   make_check(x, {10, 20}, buf.base()),
                   make_check(y, {3, 20}, buf.address_at(1, slinky::slice)),
               })),
      ctx);
  evaluate(crop_dim::make(y, x, 0, buffer_bounds(y, 0),
               block::make({
                   make_check(x, {10, 20}, buf.base()),
                   make_check(y, {3, 20}, buf.base()),
               })),
      ctx);
  ASSERT_EQ(buf_before, buf);

  // crop_dim on a trailing broadcast dimension is a no-op.
  evaluate(crop_dim::make(y, x, 2, {5, 15}, make_check(y, {10, 20}, buf.base())), ctx);
}

TEST(evaluate, crop_buffer) {
  eval_context ctx = make_context();
  buffer<int, 4> buf({10, 20, 30, 40});
  buf.allocate();
  ctx[x] = reinterpret_cast<index_t>(&buf);
  buffer<int, 4> y_buf({3, 4, 5, 6});
  ctx[y] = reinterpret_cast<index_t>(&y_buf);

  auto buf_before = buf;

  evaluate(
      crop_buffer::make(x, x, {{1, 3}, {}, {2, 5}}, make_check(x, {3, 20, 4, 40}, buf.address_at(1, slinky::slice, 2))),
      ctx);
  evaluate(crop_buffer::make(y, x, {{1, 3}, {}, {2, 5}},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {3, 20, 4, 40}, buf.address_at(1, slinky::slice, 2)),
               })),
      ctx);
  evaluate(crop_buffer::make(y, x, {buffer_bounds(y, 0), buffer_bounds(y, 1)},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {3, 4, 30, 40}, buf.base()),
               })),
      ctx);
  ASSERT_EQ(buf_before, buf);

  // crop_buffer with bounds beyond rank is a no-op for those dimensions.
  evaluate(crop_buffer::make(y, x, {{1, 3}, {}, {2, 5}, {}, {10, 30}},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {3, 20, 4, 40}, buf.address_at(1, slinky::slice, 2)),
               })),
      ctx);
}

TEST(evaluate, slice_dim) {
  eval_context ctx = make_context();
  buffer<int, 3> buf({10, 20, 30});
  buf.allocate();
  ctx[x] = reinterpret_cast<index_t>(&buf);

  auto buf_before = buf;

  evaluate(slice_dim::make(x, x, 0, 3, make_check(x, {20, 30}, buf.address_at(3))), ctx);
  ASSERT_EQ(buf_before, buf);
  evaluate(slice_dim::make(x, x, 1, 2, make_check(x, {10, 30}, buf.address_at(slinky::slice, 2))), ctx);
  ASSERT_EQ(buf_before, buf);
  evaluate(slice_dim::make(x, x, 2, 5, make_check(x, {10, 20}, buf.address_at(slinky::slice, slinky::slice, 5))), ctx);
  ASSERT_EQ(buf_before, buf);
  // Out-of-bounds shadowed slice_dim must set base to nullptr and restore on exit.
  evaluate(slice_dim::make(x, x, 2, 99, make_check(x, {10, 20}, nullptr)), ctx);
  ASSERT_EQ(buf_before, buf);
  // Nested shadowed slice_dim (leading + middle + trailing).
  evaluate(slice_dim::make(
               x, x, 0, 3, slice_dim::make(x, x, 1, 5, make_check(x, {20}, buf.address_at(3, slinky::slice, 5)))),
      ctx);
  ASSERT_EQ(buf_before, buf);
  // Shadowed slice_dim on a trailing broadcast dimension is a no-op.
  evaluate(slice_dim::make(x, x, 3, 5, make_check(x, {10, 20, 30}, buf.base())), ctx);
  ASSERT_EQ(buf_before, buf);
  evaluate(slice_dim::make(y, x, 1, 2,
               block::make({
                   make_check(x, {10, 20, 30}, buf.base()),
                   make_check(y, {10, 30}, buf.address_at(slinky::slice, 2)),
               })),
      ctx);
  ASSERT_EQ(buf_before, buf);

  // slice_dim on a trailing broadcast dimension is a no-op.
  evaluate(slice_dim::make(y, x, 3, 5, make_check(y, {10, 20, 30}, buf.base())), ctx);
}

TEST(evaluate, slice_buffer) {
  eval_context ctx = make_context();
  buffer<int, 4> buf({10, 20, 30, 40});
  buf.allocate();
  ctx[x] = reinterpret_cast<index_t>(&buf);

  auto buf_before = buf;

  // Shadowed slice_buffer: middle + trailing.
  evaluate(slice_buffer::make(
               x, x, {{}, 4, {}, 2}, make_check(x, {10, 30}, buf.address_at(slinky::slice, 4, slinky::slice, 2))),
      ctx);
  ASSERT_EQ(buf_before, buf);
  // Shadowed slice_buffer: leading only.
  evaluate(slice_buffer::make(x, x, {3, 4}, make_check(x, {30, 40}, buf.address_at(3, 4))), ctx);
  ASSERT_EQ(buf_before, buf);
  // Shadowed slice_buffer: trailing only.
  evaluate(slice_buffer::make(
               x, x, {{}, {}, 5, 2}, make_check(x, {10, 20}, buf.address_at(slinky::slice, slinky::slice, 5, 2))),
      ctx);
  ASSERT_EQ(buf_before, buf);
  // Shadowed slice_buffer: leading + trailing.
  evaluate(slice_buffer::make(
               x, x, {3, {}, {}, 2}, make_check(x, {20, 30}, buf.address_at(3, slinky::slice, slinky::slice, 2))),
      ctx);
  ASSERT_EQ(buf_before, buf);
  // Shadowed slice_buffer: out of bounds.
  evaluate(slice_buffer::make(x, x, {{}, {}, 99, 2}, make_check(x, {10, 20}, nullptr)), ctx);
  ASSERT_EQ(buf_before, buf);
  // Shadowed slice_buffer: beyond rank.
  evaluate(slice_buffer::make(x, x, {{}, {}, 5, 2, {}, 7},
               make_check(x, {10, 20}, buf.address_at(slinky::slice, slinky::slice, 5, 2))),
      ctx);
  ASSERT_EQ(buf_before, buf);
  evaluate(slice_buffer::make(y, x, {{}, 4, {}, 2},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {10, 30}, buf.address_at(slinky::slice, 4, slinky::slice, 2)),
               })),
      ctx);
  evaluate(slice_buffer::make(y, x, {{}, 21, {}, 2},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {10, 30}, nullptr),
               })),
      ctx);
  evaluate(slice_buffer::make(y, x, {{}, 21, {}, 42},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {10, 30}, nullptr),
               })),
      ctx);
  ASSERT_EQ(buf_before, buf);

  evaluate(slice_buffer::make(y, x, {{}, 4, {}, 2, {}, 7},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {10, 30}, buf.address_at(slinky::slice, 4, slinky::slice, 2)),
               })),
      ctx);
}

TEST(evaluate, transpose) {
  eval_context ctx = make_context();
  buffer<int, 4> buf({10, 20, 30, 40});
  buf.allocate();
  ctx[x] = reinterpret_cast<index_t>(&buf);

  auto buf_before = buf;

  evaluate(transpose::make(x, x, std::vector<int>{0, 1}, make_check(x, {10, 20}, buf.base())), ctx);
  evaluate(transpose::make(x, x, std::vector<int>{3, 1}, make_check(x, {40, 20}, buf.base())), ctx);
  evaluate(transpose::make(y, x, std::vector<int>{0, 1},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {10, 20}, buf.base()),
               })),
      ctx);
  evaluate(transpose::make(y, x, std::vector<int>{2, 1},
               block::make({
                   make_check(x, {10, 20, 30, 40}, buf.base()),
                   make_check(y, {30, 20}, buf.base()),
               })),
      ctx);
  evaluate(
      transpose::make(y, x, std::vector<int>{0, 1, 2, 3, 0}, make_check(y, {10, 20, 30, 40, 10}, buf.base())), ctx);

  // The last dimension is a broadcast and is dropped.
  evaluate(transpose::make(y, x, std::vector<int>{0, 5}, make_check(y, {10}, buf.base())), ctx);
  ASSERT_EQ(buf_before, buf);
}

TEST(evaluate, clone_buffer) {
  eval_context ctx = make_context();
  buffer<int, 2> buf({10, 20});
  buf.allocate();
  ctx[y] = reinterpret_cast<index_t>(&buf);

  auto buf_before = buf;

  evaluate(clone_buffer::make(x, y,
               block::make({
                   make_check(x, {10, 20}, buf.base()),
                   make_check(y, {10, 20}, buf.base()),
               })),
      ctx);
  ASSERT_EQ(buf_before, buf);
}

TEST(evaluate, semaphore) {
  eval_context ctx = make_context();
  thread_pool_impl t;
  eval_config cfg;
  cfg.thread_pool = &t;
  ctx.config = &cfg;

  index_t sem1 = 0;
  index_t sem2 = 0;
  index_t sem3 = 0;
  auto make_wait = [&](index_t& sem) { return check::make(semaphore_wait(reinterpret_cast<index_t>(&sem))); };
  auto make_signal = [&](index_t& sem) { return check::make(semaphore_signal(reinterpret_cast<index_t>(&sem))); };

  std::atomic<int> state = 0;

  std::thread th([&]() {
    evaluate(make_wait(sem1), ctx);
    state++;
    evaluate(make_signal(sem2), ctx);
    evaluate(make_wait(sem3), ctx);
    state++;
  });
  ASSERT_EQ(state, 0);
  evaluate(make_signal(sem1), ctx);
  evaluate(make_wait(sem2), ctx);
  ASSERT_EQ(state, 1);
  evaluate(make_signal(sem3), ctx);
  th.join();
  ASSERT_EQ(state, 2);
}

TEST(evaluate, async) {
  eval_context ctx = make_context();
  thread_pool_impl t;
  eval_config cfg;
  cfg.thread_pool = &t;
  ctx.config = &cfg;

  std::atomic<int> state = 0;

  stmt increment_state = call_stmt::make(
      [&](const call_stmt* op, eval_context& ctx) -> index_t {
        ++state;
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});
  auto make_check_state = [&](index_t value) {
    return call_stmt::make(
        [value, &state](const call_stmt* op, eval_context& ctx) -> index_t {
          assert(state == value);
          return 0;
        },
        span<var>{}, span<var>{}, {}, {});
  };

  stmt test = async::make(x,
      block::make({
          increment_state,
      }),
      block::make({
          check::make(wait_for(x)),
          make_check_state(1),
      }));

  evaluate(test, ctx);
}

// A unique identifier for the calling thread.
void* this_thread_id() {
  thread_local int id;
  return &id;
}

TEST(evaluate, init_context) {
  // The loop below has fewer tasks than the thread pool has threads, so all of them can run at the same time.
  const index_t n = 3;
  thread_pool_impl t(n + 1);
  eval_config cfg;
  cfg.thread_pool = &t;

  // Tag each new context with the thread it was made on, and remember the context it came from.
  std::mutex m;
  index_t contexts = 0;
  std::set<void*> parents;
  cfg.init_context = [&](eval_context& ctx, const eval_context& parent) {
    ctx.user_data = this_thread_id();
    std::unique_lock l(m);
    ++contexts;
    parents.insert(parent.user_data);
  };

  eval_context ctx = make_context();
  ctx.config = &cfg;
  ctx.user_data = this_thread_id();

  // No iteration returns until all of them have started, so the loop really does run on `n` different threads,
  // instead of one thread running every iteration before the others wake up.
  std::set<void*> threads;
  index_t started = 0;
  std::condition_variable all_started;
  stmt c = call_stmt::make(
      [&](const call_stmt*, eval_context& ctx) -> index_t {
        std::unique_lock l(m);
        // This iteration is running on the thread its context was made on.
        EXPECT_EQ(ctx.user_data, this_thread_id());
        threads.insert(ctx.user_data);
        if (++started == n) {
          all_started.notify_all();
        } else {
          // If this times out, the iterations did not run in parallel, and the assertions below fail.
          all_started.wait_for(l, std::chrono::seconds(1), [&]() { return started == n; });
        }
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});

  ASSERT_EQ(evaluate(loop::make(x, loop::parallel, range(0, n), 1, c), ctx), 0);
  ASSERT_EQ(started, n);

  // Each task ran on a thread of its own, in a context `init_context` made for that thread...
  ASSERT_EQ(threads.size(), static_cast<std::size_t>(n));
  // ...once per context, not once per iteration...
  ASSERT_EQ(contexts, n);
  // ...from the context we passed to `evaluate`, which slinky did not touch.
  ASSERT_EQ(parents, std::set<void*>({this_thread_id()}));
  ASSERT_EQ(ctx.user_data, this_thread_id());
}

TEST(evaluate, init_context_async) {
  thread_pool_impl t;
  eval_config cfg;
  cfg.thread_pool = &t;

  // `init_context` runs on the thread the new context will be used on, which is not the thread its parent came from.
  void* main_thread = this_thread_id();
  std::atomic<index_t> contexts = 0;
  cfg.init_context = [&](eval_context& ctx, const eval_context& parent) {
    EXPECT_EQ(parent.user_data, main_thread);
    ctx.user_data = this_thread_id();
    ++contexts;
  };

  eval_context ctx = make_context();
  ctx.config = &cfg;
  ctx.user_data = main_thread;

  stmt c = call_stmt::make(
      [&](const call_stmt*, eval_context& ctx) -> index_t {
        EXPECT_EQ(ctx.user_data, this_thread_id());
        return 0;
      },
      span<var>{}, span<var>{}, {}, {});

  // `async` runs its task and its body in new contexts.
  ASSERT_EQ(evaluate(async::make(x, c, c), ctx), 0);
  ASSERT_EQ(contexts, 2);
}

TEST(evaluate, box_intersection) {
  auto expect_bounds = [](const interval_expr& actual, index_t min, index_t max) {
    ASSERT_TRUE(actual.min.defined());
    ASSERT_TRUE(actual.max.defined());
    EXPECT_EQ(evaluate(actual.min), min);
    EXPECT_EQ(evaluate(actual.max), max);
  };

  // Equal sizes.
  {
    box_expr a = {bounds(0, 10), bounds(5, 15)};
    box_expr b = {bounds(2, 8), bounds(3, 20)};
    box_expr c = a & b;
    ASSERT_EQ(c.size(), 2u);
    expect_bounds(c[0], 2, 8);
    expect_bounds(c[1], 5, 15);
  }

  // a.size() > b.size(): trailing dimensions of a are preserved without reading past b.
  {
    box_expr a = {bounds(0, 10), bounds(5, 15), bounds(20, 30)};
    box_expr b = {bounds(2, 8)};
    box_expr c = a & b;
    ASSERT_EQ(c.size(), 3u);
    expect_bounds(c[0], 2, 8);
    expect_bounds(c[1], 5, 15);
    expect_bounds(c[2], 20, 30);

    box_expr d = a & box_expr{};
    ASSERT_EQ(d.size(), 3u);
    expect_bounds(d[0], 0, 10);
    expect_bounds(d[1], 5, 15);
    expect_bounds(d[2], 20, 30);
  }

  // a.size() < b.size(): trailing dimensions of b are preserved.
  {
    box_expr a = {bounds(2, 8)};
    box_expr b = {bounds(0, 10), bounds(5, 15), bounds(20, 30)};
    box_expr c = a & b;
    ASSERT_EQ(c.size(), 3u);
    expect_bounds(c[0], 2, 8);
    expect_bounds(c[1], 5, 15);
    expect_bounds(c[2], 20, 30);

    box_expr d = box_expr{} & b;
    ASSERT_EQ(d.size(), 3u);
    expect_bounds(d[0], 0, 10);
    expect_bounds(d[1], 5, 15);
    expect_bounds(d[2], 20, 30);
  }

  // Partially defined intervals with mismatched sizes.
  {
    box_expr a = {interval_expr{expr(), 10}, interval_expr{5, expr()}};
    box_expr b = {interval_expr{2, expr()}};

    for (const box_expr& c : {a & b, b & a}) {
      ASSERT_EQ(c.size(), 2u);
      expect_bounds(c[0], 2, 10);
      ASSERT_TRUE(c[1].min.defined());
      EXPECT_EQ(evaluate(c[1].min), 5);
      EXPECT_FALSE(c[1].max.defined());
    }
  }
}

}  // namespace slinky
