#include <algorithm>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "slinky/base/thread_pool_impl.h"
#include "slinky/builder/pipeline.h"
#include "slinky/builder/simplify.h"
#include "slinky/builder/test/context.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/depends_on.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/pipeline.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

namespace {

using ::testing::UnorderedElementsAre;

index_t run_pipeline(const pipeline& p,
                     std::initializer_list<const raw_buffer*> ins,
                     std::initializer_list<const raw_buffer*> outs,
                     eval_context& ctx) {
  return p.evaluate(pipeline::buffers(ins.begin(), ins.size()),
                    pipeline::buffers(outs.begin(), outs.size()), ctx);
}

// Reads `values[idx]` for an arbitrary (possibly unsorted) buffer using
// `range_min` / `range_max` over `(lo, hi)` pairs.
expr lookup_in_range(var buf, const expr& idx) {
  expr b = variable::make(buf);
  return call::make(
      intrinsic::range_max,
      [](const call* op, eval_context& ctx) -> index_t {
        const auto* b =
            reinterpret_cast<const raw_buffer*>(evaluate(op->args[0], ctx));
        if (b->dim(0).empty()) return 0;
        const index_t lo =
            std::max(evaluate(op->args[2], ctx), b->dim(0).min());
        const index_t hi =
            std::min(evaluate(op->args[3], ctx), b->dim(0).max());
        if (lo > hi) return 0;
        if (op->intrinsic == intrinsic::range_min) {
          index_t best = std::numeric_limits<index_t>::max();
          for (index_t i = lo; i <= hi; ++i) {
            best = std::min<index_t>(
                best, *static_cast<const int32_t*>(b->address_at(i)));
          }
          return best;
        }
        index_t best = std::numeric_limits<index_t>::min();
        for (index_t i = lo; i <= hi; ++i) {
          best = std::max<index_t>(
              best, *static_cast<const int32_t*>(b->address_at(i)));
        }
        return best;
      },
      {b, b, idx, idx});
}

TEST(functional_bounds, range_call_has_no_side_effects_and_bounds_of) {
  node_context ctx;
  var buf(ctx, "buf");
  var y(ctx, "y");
  expr max_call = lookup_in_range(buf, y);
  const call* max_node = max_call.as<call>();
  ASSERT_NE(max_node, nullptr);
  expr min_call = call::make(
      intrinsic::range_min, max_node->target,
      std::vector<expr>(max_node->args.begin(), max_node->args.end()));
  EXPECT_FALSE(has_side_effects(max_call));
  EXPECT_FALSE(has_side_effects(min_call));

  // Invariant point arguments with `lo != hi` must stay a point (not widen to
  // `{range_min, range_max}`).
  expr b_sym = variable::make(buf);
  expr inv_min = call::make(intrinsic::range_min, max_node->target,
                            {b_sym, b_sym, expr(0), expr(5)});
  interval_expr inv_bounds = bounds_of(inv_min);
  EXPECT_TRUE(inv_bounds.is_point());
  EXPECT_TRUE(inv_bounds.min.same_as(inv_min));

  // Non-point interval on `y` widens to `{range_min(0, 5), range_max(0, 5)}`.
  symbol_map<interval_expr> sym_bounds;
  sym_bounds[y] = {expr(0), expr(5)};
  interval_expr widened = bounds_of(max_call, sym_bounds);
  ASSERT_TRUE(widened.min.defined());
  ASSERT_TRUE(widened.max.defined());
  EXPECT_EQ(widened.min.as<call>()->intrinsic, intrinsic::range_min);
  EXPECT_EQ(widened.max.as<call>()->intrinsic, intrinsic::range_max);
  EXPECT_EQ(as_constant(widened.min.as<call>()->args[2]), 0);
  EXPECT_EQ(as_constant(widened.min.as<call>()->args[3]), 5);

  // Unbounded interval on `y` produces an unbounded interval.
  sym_bounds[y] = interval_expr{};
  interval_expr unbounded = bounds_of(max_call, sym_bounds);
  EXPECT_FALSE(unbounded.min.defined());
  EXPECT_FALSE(unbounded.max.defined());
}

TEST(functional_bounds, range_min_and_range_max_root_bounds) {
  node_context ctx;
  var k(ctx, "k");
  var m(ctx, "m");
  var y(ctx, "y");

  auto starts = buffer_expr::make(ctx, "starts", 1, sizeof(int32_t));
  auto ends = buffer_expr::make(ctx, "ends", 1, sizeof(int32_t));
  auto tokens = buffer_expr::make(ctx, "tokens", 2, sizeof(int32_t));
  auto scaled = buffer_expr::make(ctx, "scaled", 2, sizeof(int32_t));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int32_t));

  std::pair<index_t, index_t> seen_range = {-1, -1};
  func scale_tokens = func::make(
      [&](const buffer<const int32_t>& tok,
          const buffer<int32_t>& sc) -> index_t {
        seen_range = {sc.dim(1).begin(), sc.dim(1).end()};
        for (index_t mi = sc.dim(1).begin(); mi < sc.dim(1).end(); ++mi) {
          for (index_t ki = sc.dim(0).begin(); ki < sc.dim(0).end(); ++ki) {
            sc(ki, mi) = tok(ki, mi) * 2;
          }
        }
        return 0;
      },
      {{tokens, {point(k), point(m)}}}, {{scaled, {k, m}}});

  func sum_expert = func::make(
      [](const buffer<const int32_t>& st, const buffer<const int32_t>& en,
         const buffer<const int32_t>& sc, const buffer<int32_t>& o) -> index_t {
        for (index_t e = o.dim(1).begin(); e < o.dim(1).end(); ++e) {
          for (index_t ki = o.dim(0).begin(); ki < o.dim(0).end(); ++ki) {
            int32_t s = 0;
            for (index_t mi = st(e); mi < en(e); ++mi) s += sc(ki, mi);
            o(ki, e) = s;
          }
        }
        return 0;
      },
      {{starts, {point(y)}},
       {ends, {point(y)}},
       {scaled,
        {point(k), range(lookup_in_range(starts->sym(), y),
                         lookup_in_range(ends->sym(), y))}}},
      {{out, {k, y}}});

  // Unsorted ranges starting at non-zero offset 3 and ending at 11:
  // `range_min(starts)` = 3, `range_max(ends)` = 11.
  const std::vector<int32_t> st_vals = {7, 3, 5};
  const std::vector<int32_t> en_vals = {11, 6, 8};
  const int E = static_cast<int>(st_vals.size());
  const int K = 2;
  const int M = 14;

  buffer<int32_t, 1> st_buf({E});
  st_buf.allocate();
  buffer<int32_t, 1> en_buf({E});
  en_buf.allocate();
  for (int e = 0; e < E; ++e) {
    st_buf(e) = st_vals[e];
    en_buf(e) = en_vals[e];
  }
  buffer<int32_t, 2> tok_buf({K, M});
  tok_buf.allocate();
  for (int mi = 0; mi < M; ++mi) {
    for (int ki = 0; ki < K; ++ki) tok_buf(ki, mi) = mi * 10 + ki;
  }
  buffer<int32_t, 2> out_buf({K, E});
  out_buf.allocate();

  pipeline p = build_pipeline(ctx, {starts, ends, tokens}, {out});
  test_context ectx;
  ASSERT_EQ(run_pipeline(p, {&st_buf, &en_buf, &tok_buf}, {&out_buf}, ectx), 0);
  EXPECT_EQ(seen_range, (std::pair<index_t, index_t>{3, 11}));
  for (int e = 0; e < E; ++e) {
    for (int ki = 0; ki < K; ++ki) {
      int32_t expected = 0;
      for (int mi = st_vals[e]; mi < en_vals[e]; ++mi) {
        expected += (mi * 10 + ki) * 2;
      }
      EXPECT_EQ(out_buf(ki, e), expected);
    }
  }
}

TEST(functional_bounds, inner_loop_exact_allocation_serial_and_parallel) {
  for (bool parallel : {false, true}) {
    node_context ctx;
    var x(ctx, "x");
    var t(ctx, "t");
    var y(ctx, "y");

    auto sizes = buffer_expr::make(ctx, "expert_sizes", 1, sizeof(int32_t));
    auto intermediate =
        buffer_expr::make(ctx, "intermediate", 3, sizeof(int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(int32_t));

    std::mutex mu;
    std::vector<std::pair<index_t, index_t>> seen_extents;

    func ragged_dot = func::make(
        [&](const buffer<const int32_t>& sz,
            const buffer<int32_t>& inter) -> index_t {
          const index_t e = inter.dim(2).min();
          const index_t ext_t = inter.dim(1).extent();
          {
            std::lock_guard<std::mutex> lock(mu);
            seen_extents.push_back({e, ext_t});
          }
          EXPECT_EQ(ext_t, sz(e));
          for (index_t ti = inter.dim(1).begin(); ti < inter.dim(1).end();
               ++ti) {
            for (index_t xi = inter.dim(0).begin(); xi < inter.dim(0).end();
                 ++xi) {
              inter(xi, ti, e) =
                  static_cast<int32_t>((e + 1) * 100 + ti * 10 + xi);
            }
          }
          return 0;
        },
        {{sizes, {point(y)}}}, {{intermediate, {x, t, y}}});

    func reduce = func::make(
        [](const buffer<const int32_t>& inter,
           const buffer<int32_t>& o) -> index_t {
          for (index_t e = o.dim(1).begin(); e < o.dim(1).end(); ++e) {
            for (index_t xi = o.dim(0).begin(); xi < o.dim(0).end(); ++xi) {
              int32_t sum = 0;
              for (index_t ti = inter.dim(1).begin(); ti < inter.dim(1).end();
                   ++ti) {
                sum += inter(xi, ti, e);
              }
              o(xi, e) = sum;
            }
          }
          return 0;
        },
        {{intermediate,
          {point(x), range(0, lookup_in_range(sizes->sym(), y)), point(y)}}},
        {{out, {x, y}}});

    loop_nest loops;
    loop_ref ly =
        loops.add_loop({out, y}, 1, parallel ? loop::parallel : loop::serial);
    loops.place(intermediate, ly);
    loops.store(intermediate, ly);

    pipeline p = build_pipeline(ctx, {sizes}, {out}, loops);

    const std::vector<int32_t> expert_sizes = {4, 0, 7, 1, 0, 3};
    const int num_experts = static_cast<int>(expert_sizes.size());
    const int X = 3;
    buffer<int32_t, 1> sizes_buf({num_experts});
    sizes_buf.allocate();
    for (int e = 0; e < num_experts; ++e) sizes_buf(e) = expert_sizes[e];
    buffer<int32_t, 2> out_buf({X, num_experts});
    out_buf.allocate();

    thread_pool_impl pool(3);
    eval_config cfg;
    cfg.thread_pool = &pool;
    eval_context ectx;
    ectx.config = &cfg;
    ASSERT_EQ(run_pipeline(p, {&sizes_buf}, {&out_buf}, ectx), 0);

    EXPECT_THAT(seen_extents,
                UnorderedElementsAre(std::pair<index_t, index_t>{0, 4},
                                     std::pair<index_t, index_t>{1, 0},
                                     std::pair<index_t, index_t>{2, 7},
                                     std::pair<index_t, index_t>{3, 1},
                                     std::pair<index_t, index_t>{4, 0},
                                     std::pair<index_t, index_t>{5, 3}));

    for (int e = 0; e < num_experts; ++e) {
      for (int xi = 0; xi < X; ++xi) {
        int32_t expected = 0;
        for (int ti = 0; ti < expert_sizes[e]; ++ti) {
          expected += (e + 1) * 100 + ti * 10 + xi;
        }
        EXPECT_EQ(out_buf(xi, e), expected);
      }
    }
  }
}

TEST(functional_bounds, root_allocation_max_over_experts) {
  node_context ctx;
  var x(ctx, "x");
  var t(ctx, "t");
  var y(ctx, "y");

  auto sizes = buffer_expr::make(ctx, "expert_sizes", 1, sizeof(int32_t));
  auto intermediate =
      buffer_expr::make(ctx, "intermediate", 3, sizeof(int32_t));
  auto out = buffer_expr::make(ctx, "out", 2, sizeof(int32_t));

  index_t allocated_t_extent = -1;
  func ragged_dot = func::make(
      [&](const buffer<const int32_t>& sz,
          const buffer<int32_t>& inter) -> index_t {
        allocated_t_extent = inter.dim(1).extent();
        for (index_t e = inter.dim(2).begin(); e < inter.dim(2).end(); ++e) {
          for (index_t ti = 0; ti < sz(e); ++ti) {
            for (index_t xi = inter.dim(0).begin(); xi < inter.dim(0).end();
                 ++xi) {
              inter(xi, ti, e) = static_cast<int32_t>(e * 10 + ti + xi);
            }
          }
        }
        return 0;
      },
      {{sizes, {point(y)}}}, {{intermediate, {x, t, y}}});

  func reduce = func::make(
      [](const buffer<const int32_t>& sz, const buffer<const int32_t>& inter,
         const buffer<int32_t>& o) -> index_t {
        for (index_t e = o.dim(1).begin(); e < o.dim(1).end(); ++e) {
          for (index_t xi = o.dim(0).begin(); xi < o.dim(0).end(); ++xi) {
            int32_t sum = 0;
            for (index_t ti = 0; ti < sz(e); ++ti) sum += inter(xi, ti, e);
            o(xi, e) = sum;
          }
        }
        return 0;
      },
      {{sizes, {point(y)}},
       {intermediate,
        {point(x), range(0, lookup_in_range(sizes->sym(), y)), point(y)}}},
      {{out, {x, y}}});

  pipeline p = build_pipeline(ctx, {sizes}, {out});
  test_context ectx;

  auto run_case = [&](const std::vector<int32_t>& vals, index_t expected_max) {
    const int E = static_cast<int>(vals.size());
    const int X = 2;
    buffer<int32_t, 1> sizes_buf({E});
    sizes_buf.allocate();
    for (int e = 0; e < E; ++e) sizes_buf(e) = vals[e];
    buffer<int32_t, 2> out_buf({X, E});
    out_buf.allocate();

    allocated_t_extent = -1;
    ASSERT_EQ(run_pipeline(p, {&sizes_buf}, {&out_buf}, ectx), 0);
    EXPECT_EQ(allocated_t_extent, expected_max);

    for (int e = 0; e < E; ++e) {
      for (int xi = 0; xi < X; ++xi) {
        int32_t expected = 0;
        for (int ti = 0; ti < vals[e]; ++ti) expected += e * 10 + ti + xi;
        EXPECT_EQ(out_buf(xi, e), expected);
      }
    }
  };

  run_case({3, 0, 9, 2, 5}, 9);
  run_case({2, 4, 1, 0, 1}, 4);
  run_case({0, 0, 0}, 0);
}

TEST(functional_bounds, zero_copy_indirect_weight_slicing_unsorted) {
  for (int mode : {0, 1, 2}) {
    // mode 0: serial step-1 loop (zero-copy alias)
    // mode 1: parallel step-1 loop (zero-copy alias)
    // mode 2: untiled multi-element fallback (copies, no alias)
    node_context ctx;
    var n(ctx, "n");
    var k(ctx, "k");
    var r(ctx, "r");

    constexpr int N = 4;
    constexpr int K = 3;
    constexpr int G = 6;
    // Unsorted with duplicates — no monotonicity required.
    const std::vector<int32_t> group_values = {5, 0, 2, 0, 4};
    const int R = static_cast<int>(group_values.size());

    auto b = buffer_expr::make(ctx, "b", 3, sizeof(int32_t));
    for (int d = 0; d < 3; ++d) b->dim(d).fold_factor = dim::unfolded;
    auto groups = buffer_expr::make(ctx, "groups", 1, sizeof(int32_t));
    auto b_r = buffer_expr::make(ctx, "b_r", 3, sizeof(int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(int32_t));

    test_context ectx;
    thread_pool_impl pool(3);
    ectx.config.thread_pool = &pool;
    // b_r(n, k, r) = b(n, k, groups[r])
    func slice_b = func::make_copy(
        {b, {point(n), point(k), point(lookup_in_range(groups->sym(), r))}},
        {b_r, {n, k, r}}, ectx.copy);
    func sum_k = func::make(
        [](const buffer<const int32_t>& w,
           const buffer<int32_t>& o) -> index_t {
          for (index_t ri = o.dim(1).begin(); ri < o.dim(1).end(); ++ri) {
            for (index_t ni = o.dim(0).begin(); ni < o.dim(0).end(); ++ni) {
              int32_t s = 0;
              for (index_t ki = w.dim(1).begin(); ki < w.dim(1).end(); ++ki) {
                s += w(ni, ki, ri);
              }
              o(ni, ri) = s;
            }
          }
          return 0;
        },
        {{b_r, {point(n), bounds(0, K - 1), point(r)}}}, {{out, {n, r}}});

    loop_nest loops;
    if (mode != 2) {
      loops.add_loop({out, r}, 1, mode == 1 ? loop::parallel : loop::serial);
    }

    pipeline p = build_pipeline(ctx, {b, groups}, {out}, loops);

    buffer<int32_t, 3> b_buf({N, K, G});
    b_buf.allocate();
    for (int gi = 0; gi < G; ++gi) {
      for (int ki = 0; ki < K; ++ki) {
        for (int ni = 0; ni < N; ++ni) {
          b_buf(ni, ki, gi) = gi * 100 + ki * 10 + ni;
        }
      }
    }
    buffer<int32_t, 1> g_buf({R});
    g_buf.allocate();
    for (int ri = 0; ri < R; ++ri) g_buf(ri) = group_values[ri];
    buffer<int32_t, 2> out_buf({N, R});
    out_buf.allocate();

    ASSERT_EQ(run_pipeline(p, {&b_buf, &g_buf}, {&out_buf}, ectx), 0);
    if (mode != 2) {
      // `b_r` must be aliased directly to `b(:, :, groups[r])` with zero
      // copies!
      EXPECT_EQ(ectx.copy_calls.load(), 0);
    } else {
      // Multi-element `b_r` cannot alias; fallback copy produces exact results.
      EXPECT_GT(ectx.copy_calls.load(), 0);
    }

    for (int ri = 0; ri < R; ++ri) {
      for (int ni = 0; ni < N; ++ni) {
        int32_t expected = 0;
        for (int ki = 0; ki < K; ++ki) {
          expected += b_buf(ni, ki, group_values[ri]);
        }
        EXPECT_EQ(out_buf(ni, ri), expected);
      }
    }
  }
}

TEST(functional_bounds, parallel_loop_empty_interval_does_not_wrap) {
  node_context ctx;
  var i(ctx, "i");
  std::atomic<int> calls{0};

  stmt body = call_stmt::make(
      [&](const call_stmt*, eval_context&) {
        calls.fetch_add(1);
        return 0;
      },
      {}, {}, {}, {});

  thread_pool_impl pool(2);
  eval_config cfg;
  cfg.thread_pool = &pool;
  eval_context ectx;
  ectx.config = &cfg;

  for (const interval_expr& empty :
       {interval_expr{1, 0}, interval_expr{1, -1}, interval_expr{5, 0}}) {
    stmt l = loop::make(i, loop::parallel, empty, 1, body);
    EXPECT_EQ(evaluate(l, ectx), 0);
  }
  EXPECT_EQ(calls.load(), 0);
}

}  // namespace

}  // namespace slinky
