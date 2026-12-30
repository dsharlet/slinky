#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <iterator>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "slinky/base/span.h"
#include "slinky/builder/node_mutator.h"
#include "slinky/builder/optimizations.h"
#include "slinky/builder/simplify.h"
#include "slinky/builder/substitute.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/print.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

namespace {

node_context symbols;

var x(symbols, "x");
var y(symbols, "y");
var z(symbols, "z");
var w(symbols, "w");
var u(symbols, "u");
var v(symbols, "v");

MATCHER_P(matches, expected, "") { return match(arg, expected); }

class node_counter : public node_mutator {
public:
  std::set<const void*> visited;

  expr mutate(const expr& e) override {
    if (visited.count(e.get())) return e;
    visited.insert(e.get());
    return node_mutator::mutate(e);
  }
  stmt mutate(const stmt& s) override {
    if (visited.count(s.get())) return s;
    visited.insert(s.get());
    return node_mutator::mutate(s);
  }
  using node_mutator::mutate;
};

int count_unique_nodes(const stmt& s) {
  node_counter c;
  c.mutate(s);
  return c.visited.size();
}
int count_unique_nodes(const expr& s) {
  node_counter c;
  c.mutate(s);
  return c.visited.size();
}

MATCHER_P(unique_node_count_is, n, "") { return count_unique_nodes(arg) == n; }

stmt dummy_call(std::vector<var> inputs, std::vector<var> outputs, call_stmt::attributes attrs = {}) {
  return call_stmt::make(nullptr, std::move(inputs), std::move(outputs), {}, std::move(attrs));
}

}  // namespace

TEST(optimizations, fuse_siblings) {
  auto use_buffer = [](var x) { return call_stmt::make(nullptr, span<var>{}, span<var>{&x, 1}, {}, {}); };

  ASSERT_THAT(fuse_siblings(block::make({
                  allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
                  allocate::make(y, memory_type::heap, 1, span<dim_expr>{}, use_buffer(y)),
              })),
      matches(allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, block::make({use_buffer(x), use_buffer(x)}))));

  ASSERT_THAT(fuse_siblings(block::make({
                  allocate::make(x, memory_type::heap, 1, span<dim_expr>{},
                      allocate::make(y, memory_type::heap, 1, span<dim_expr>{}, use_buffer(y))),
                  allocate::make(z, memory_type::heap, 1, span<dim_expr>{},
                      allocate::make(w, memory_type::heap, 1, span<dim_expr>{}, use_buffer(w))),
              })),
      matches(allocate::make(x, memory_type::heap, 1, span<dim_expr>{},
          allocate::make(y, memory_type::heap, 1, span<dim_expr>{}, block::make({use_buffer(y), use_buffer(y)})))));

  ASSERT_THAT(fuse_siblings(block::make({
                  allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
                  allocate::make(y, memory_type::heap, 2, span<dim_expr>{}, use_buffer(y)),
              })),
      matches(fuse_siblings(block::make({
          allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
          allocate::make(y, memory_type::heap, 2, span<dim_expr>{}, use_buffer(y)),
      }))));

  ASSERT_THAT(fuse_siblings(block::make({
                  allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
                  allocate::make(y, memory_type::stack, 1, span<dim_expr>{}, use_buffer(y)),
              })),
      matches(fuse_siblings(block::make({
          allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
          allocate::make(y, memory_type::stack, 1, span<dim_expr>{}, use_buffer(y)),
      }))));

  ASSERT_THAT(fuse_siblings(block::make({
                  allocate::make(x, memory_type::heap, 1, std::vector<dim_expr>{{}}, use_buffer(x)),
                  allocate::make(y, memory_type::heap, 1, span<dim_expr>{}, use_buffer(y)),
              })),
      matches(fuse_siblings(block::make({
          allocate::make(x, memory_type::heap, 1, std::vector<dim_expr>{{}}, use_buffer(x)),
          allocate::make(y, memory_type::heap, 1, span<dim_expr>{}, use_buffer(y)),
      }))));

  ASSERT_THAT(fuse_siblings(block::make({
                  allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
                  use_buffer(z),
                  allocate::make(y, memory_type::heap, 1, span<dim_expr>{}, use_buffer(y)),
              })),
      matches(block::make({
          allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
          use_buffer(z),
          allocate::make(y, memory_type::heap, 1, span<dim_expr>{}, use_buffer(y)),
      })));
  ASSERT_THAT(fuse_siblings(block::make({
                  crop_dim::make(x, y, 0, {0, 10}, crop_dim::make(z, x, 1, {0, 10}, use_buffer(z))),
                  crop_dim::make(z, y, 0, {0, 10}, crop_dim::make(w, z, 1, {0, 10}, use_buffer(w))),
              })),
      matches(crop_dim::make(
          x, y, 0, {0, 10}, crop_dim::make(z, x, 1, {0, 10}, block::make({use_buffer(z), use_buffer(z)})))));

  ASSERT_THAT(
      fuse_siblings(block::make({
          allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, use_buffer(x)),
          allocate::make(y, memory_type::heap, 1, span<dim_expr>{},
              allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, block::make({use_buffer(x), use_buffer(y)}))),
      })),
      matches(allocate::make(x, memory_type::heap, 1, span<dim_expr>{},
          block::make({
              use_buffer(x),
              let_stmt::make(y, x,
                  allocate::make(
                      x, memory_type::heap, 1, span<dim_expr>{}, block::make({use_buffer(x), use_buffer(y)}))),
          }))));
}

TEST(optimizations, remove_pure_dims) {
  auto check_in_bounds = [](var buf, int d, expr lo, expr hi) {
    return check::make(buffer_min(buf, d) <= lo && hi <= buffer_max(buf, d));
  };

  {
    // Test support for crop_dim when provably in-bounds.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt crop = block::make({check_in_bounds(z, 1, 0, 0), crop_dim::make(y, z, 1, {0, 0}, call)});

    stmt result = remove_pure_dims(crop);
    ASSERT_THAT(
        result, matches(block::make({check_in_bounds(z, 1, 0, 0),
                    crop_dim::make(y, z, 1, {0, 0}, slice_buffer::make(y, y, {expr{}, buffer_min(y, 1)}, call))})));
  }

  {
    // Potentially-empty crop_dim (unconstrained src) must NOT be sliced.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt crop = crop_dim::make(y, z, 1, {0, 0}, call);

    stmt result = remove_pure_dims(crop);
    ASSERT_THAT(result, matches(crop));
  }

  {
    // Test support for crop_buffer when provably in-bounds.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt crop = block::make({check_in_bounds(z, 1, 0, 0), crop_buffer::make(y, z, {{}, {0, 0}}, call)});

    stmt result = remove_pure_dims(crop);
    ASSERT_THAT(
        result, matches(block::make({check_in_bounds(z, 1, 0, 0),
                    crop_buffer::make(y, z, {{}, {0, 0}}, slice_buffer::make(y, y, {{}, buffer_min(y, 1)}, call))})));
  }

  {
    // Test support for allocate.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt alloc = allocate::make(y, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}}, call);

    stmt result = remove_pure_dims(alloc);
    ASSERT_THAT(result, matches(allocate::make(y, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}},
                            slice_buffer::make(y, y, {{}, buffer_min(y, 1)}, call))));
  }

  {
    // Test slicing inputs as well as outputs.
    stmt call = dummy_call({x}, {y}, {.min_rank = 0});
    stmt crop = block::make({check_in_bounds(z, 1, 0, 0), crop_dim::make(y, z, 1, {0, 0}, call)});

    stmt result = remove_pure_dims(crop);
    ASSERT_THAT(result, matches(block::make({check_in_bounds(z, 1, 0, 0),
                            crop_dim::make(y, z, 1, {0, 0},
                                slice_buffer::make(x, x, {expr{}, buffer_min(y, 1)},
                                    slice_buffer::make(y, y, {expr{}, buffer_min(y, 1)}, call)))})));
  }

  {
    // Test propagation of sliceable dims through clone_buffer.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt alloc = allocate::make(
        z, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}}, clone_buffer::make(y, z, call));

    stmt result = remove_pure_dims(alloc);
    ASSERT_THAT(result, matches(allocate::make(z, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}},
                            clone_buffer::make(y, z, slice_buffer::make(y, y, {{}, buffer_min(y, 1)}, call)))));
  }

  {
    // Test propagation of sliceable dims through non-extent-1 crop_dim.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt alloc = allocate::make(
        z, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}}, crop_dim::make(y, z, 0, {1, 3}, call));

    stmt result = remove_pure_dims(alloc);
    ASSERT_THAT(result, matches(allocate::make(z, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}},
                            crop_dim::make(y, z, 0, {1, 3}, slice_buffer::make(y, y, {{}, buffer_min(y, 1)}, call)))));
  }

  {
    // Test propagation of sliceable dims through transpose.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt alloc = allocate::make(
        z, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}}, transpose::make(y, z, {1, 0}, call));

    stmt result = remove_pure_dims(alloc);
    ASSERT_THAT(result, matches(allocate::make(z, memory_type::heap, 1, {{interval_expr{0, 5}}, {interval_expr{0, 0}}},
                            transpose::make(y, z, {1, 0}, slice_buffer::make(y, y, {buffer_min(y, 0)}, call)))));
  }

  {
    // Test slicing more than one dimension.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt crop1 = block::make({check_in_bounds(w, 1, 0, 0), check_in_bounds(w, 2, 0, 0),
        crop_dim::make(z, w, 1, {0, 0}, crop_dim::make(y, z, 2, {0, 0}, call))});

    stmt result = remove_pure_dims(crop1);
    ASSERT_THAT(result, matches(block::make({check_in_bounds(w, 1, 0, 0), check_in_bounds(w, 2, 0, 0),
                            crop_dim::make(z, w, 1, {0, 0},
                                crop_dim::make(y, z, 2, {0, 0},
                                    slice_buffer::make(y, y, {expr{}, buffer_min(y, 1), buffer_min(y, 2)}, call)))})));
  }

  {
    // Test slicing the correct dimension under shadowing.
    stmt call = dummy_call({y}, {y}, {.min_rank = 0});
    stmt crop1 = block::make({check_in_bounds(z, 1, 0, 0), check_in_bounds(z, 2, 0, 0),
        crop_dim::make(y, z, 1, {0, 0}, crop_dim::make(y, z, 2, {0, 0}, call))});

    stmt result = remove_pure_dims(crop1);
    ASSERT_THAT(result, matches(block::make({check_in_bounds(z, 1, 0, 0), check_in_bounds(z, 2, 0, 0),
                            crop_dim::make(y, z, 1, {0, 0},
                                crop_dim::make(y, z, 2, {0, 0},
                                    slice_buffer::make(y, y, {expr{}, expr{}, buffer_min(y, 2)}, call)))})));
  }

  {
    // Test slicing two dimensions under shadowing and overlapping input/output.
    stmt call = dummy_call({x}, {x}, {.min_rank = 0});
    stmt crop1 = block::make({check_in_bounds(x, 1, 0, 0), check_in_bounds(x, 2, 0, 0),
        crop_dim::make(x, x, 1, {0, 0}, crop_dim::make(x, x, 2, {0, 0}, call))});
    stmt result = remove_pure_dims(crop1);
    ASSERT_THAT(result, matches(block::make({check_in_bounds(x, 1, 0, 0), check_in_bounds(x, 2, 0, 0),
                            crop_dim::make(x, x, 1, {0, 0},
                                crop_dim::make(x, x, 2, {0, 0},
                                    slice_buffer::make(x, x, {expr{}, buffer_min(x, 1), buffer_min(x, 2)}, call)))})));
  }

  {
    // Test loop over buffer_bounds proves crop_dim is in-bounds.
    stmt call = dummy_call({x}, {y}, {.min_rank = 0});
    stmt body = crop_dim::make(y, z, 1, {w, w}, call);
    stmt lp = loop::make(w, loop::serial, buffer_bounds(z, 1), 1, body);
    stmt result = remove_pure_dims(lp);
    ASSERT_THAT(result, matches(loop::make(w, loop::serial, buffer_bounds(z, 1), 1,
                            crop_dim::make(y, z, 1, {w, w},
                                slice_buffer::make(x, x, {expr{}, buffer_min(y, 1)},
                                    slice_buffer::make(y, y, {expr{}, buffer_min(y, 1)}, call))))));
  }

  {
    // Test learning extent-1 dim directly from check statements.
    stmt call = dummy_call({x}, {y}, {.min_rank = 1});
    stmt s = block::make({check::make(buffer_min(y, 1) == 0), check::make(buffer_max(y, 1) == 0), call});
    stmt result = remove_pure_dims(s);
    ASSERT_THAT(result, matches(block::make({check::make(buffer_min(y, 1) == 0), check::make(buffer_max(y, 1) == 0),
                            slice_buffer::make(x, x, {expr{}, buffer_min(y, 1)},
                                slice_buffer::make(y, y, {expr{}, buffer_min(y, 1)}, call))})));
  }

  {
    // Test per-operand input_min_ranks / output_min_ranks with non-participating operand.
    constexpr int kDisabled = std::numeric_limits<int>::max();
    call_stmt::attributes attrs;
    attrs.input_min_ranks = {3, kDisabled};
    attrs.output_min_ranks = {2, kDisabled};
    stmt call = dummy_call({x, w}, {y, z}, attrs);
    stmt alloc = allocate::make(
        y, memory_type::heap, 1, {{interval_expr{0, 7}}, {interval_expr{0, 7}}, {interval_expr{0, 0}}}, call);
    stmt result = remove_pure_dims(alloc);
    ASSERT_THAT(result, matches(allocate::make(y, memory_type::heap, 1,
                            {{interval_expr{0, 7}}, {interval_expr{0, 7}}, {interval_expr{0, 0}}},
                            slice_buffer::make(x, x, {expr{}, expr{}, expr{}, buffer_min(y, 2)},
                                slice_buffer::make(y, y, {expr{}, expr{}, buffer_min(y, 2)}, call)))));
  }

  {
    // Rank-0 outputs (implicit trailing broadcasts) slice explicit extent-1 input dims at 0,
    // without slicing higher non-extent-1 dims (e.g. a trailing [0, 1] min/max dim) or wrapping rank-0 outputs.
    stmt call = dummy_call({x}, {y, z}, {.min_rank = 1});
    stmt s = allocate::make(y, memory_type::heap, 4, span<dim_expr>{},
        allocate::make(z, memory_type::heap, 4, span<dim_expr>{},
            allocate::make(x, memory_type::heap, 4,
                {{interval_expr{0, 0}}, {interval_expr{0, 0}}, {interval_expr{0, 0}}, {interval_expr{0, 1}}}, call)));
    stmt result = remove_pure_dims(s);
    ASSERT_THAT(result,
        matches(allocate::make(y, memory_type::heap, 4, span<dim_expr>{},
            allocate::make(z, memory_type::heap, 4, span<dim_expr>{},
                allocate::make(x, memory_type::heap, 4,
                    {{interval_expr{0, 0}}, {interval_expr{0, 0}}, {interval_expr{0, 0}}, {interval_expr{0, 1}}},
                    slice_buffer::make(x, x, {expr{}, 0, 0}, call))))));
  }

  {
    // Unknown-rank external input must NOT be sliced when output only has implicit trailing broadcasts.
    stmt call = dummy_call({x}, {y}, {.min_rank = 1});
    stmt s = allocate::make(y, memory_type::heap, 4, span<dim_expr>{}, call);
    ASSERT_THAT(remove_pure_dims(s), matches(s));
  }

  {
    // Lower-rank input is skipped when sliced batch dims are >= its known_rank.
    stmt call = dummy_call({x}, {y}, {.min_rank = 1});
    stmt s = allocate::make(x, memory_type::heap, 4, std::vector<dim_expr>{{interval_expr{0, 7}}},
        allocate::make(
            y, memory_type::heap, 4, {{interval_expr{0, 7}}, {interval_expr{0, 0}}, {interval_expr{0, 0}}}, call));
    ASSERT_THAT(remove_pure_dims(s),
        matches(allocate::make(x, memory_type::heap, 4, std::vector<dim_expr>{{interval_expr{0, 7}}},
            allocate::make(y, memory_type::heap, 4,
                {{interval_expr{0, 7}}, {interval_expr{0, 0}}, {interval_expr{0, 0}}},
                slice_buffer::make(y, y, {expr{}, buffer_min(y, 1), buffer_min(y, 2)}, call)))));
  }

  {
    // Mixed rank-0 output and non-zero-min extent-1 output uses the explicit output's buffer_min coordinate.
    stmt call = dummy_call({x}, {y, z}, {.min_rank = 1});
    stmt s = allocate::make(y, memory_type::heap, 4, span<dim_expr>{},
        allocate::make(z, memory_type::heap, 4, {{interval_expr{0, 7}}, {interval_expr{5, 5}}},
            allocate::make(x, memory_type::heap, 4, {{interval_expr{0, 7}}, {interval_expr{5, 5}}}, call)));
    ASSERT_THAT(remove_pure_dims(s),
        matches(allocate::make(y, memory_type::heap, 4, span<dim_expr>{},
            allocate::make(z, memory_type::heap, 4, {{interval_expr{0, 7}}, {interval_expr{5, 5}}},
                allocate::make(x, memory_type::heap, 4, {{interval_expr{0, 7}}, {interval_expr{5, 5}}},
                    slice_buffer::make(x, x, {expr{}, buffer_min(z, 1)},
                        slice_buffer::make(z, z, {expr{}, buffer_min(z, 1)}, call)))))));
  }
}

TEST(optimizations, optimize_symbols) {
  auto make_dummy_decl = [](var x, stmt body) {
    return allocate::make(x, memory_type::heap, 1, span<dim_expr>{}, body);
  };
  auto empty_let = [](stmt body) { return let_stmt::make(std::vector<std::pair<var, expr>>{}, std::move(body)); };
  // `optimize_symbols` also renumbers declarations to be dense, so the symbols in the results below are not
  // necessarily the ones in the inputs.

  {
    // We don't know about x, we can't mutate it.
    node_context ctx = symbols;
    var external[] = {x};
    ASSERT_THAT(optimize_symbols(crop_dim::make(y, x, 0, {0, 0}, check::make(y)), ctx, external),
        matches(empty_let(crop_dim::make(y, x, 0, {0, 0}, check::make(y)))));
  }

  {
    // We know about x, we can mutate it.
    node_context ctx = symbols;
    ASSERT_THAT(optimize_symbols(make_dummy_decl(x, crop_dim::make(y, x, 0, {0, 0}, check::make(y))), ctx, {}),
        matches(empty_let(make_dummy_decl(x, crop_dim::make(x, x, 0, {0, 0}, check::make(x))))));
  }

  {
    node_context ctx = symbols;
    ASSERT_THAT(
        optimize_symbols(
            make_dummy_decl(x, crop_dim::make(y, x, 0, {0, 0}, crop_dim::make(z, y, 0, {0, 0}, check::make(z)))), ctx,
            {}),
        matches(empty_let(
            make_dummy_decl(x, crop_dim::make(x, x, 0, {0, 0}, crop_dim::make(x, x, 0, {0, 0}, check::make(x)))))));
  }

  {
    node_context ctx = symbols;
    ASSERT_THAT(optimize_symbols(make_dummy_decl(y, crop_dim::make(x, y, 0, {0, 0}, check::make(y))), ctx, {}),
        matches(empty_let(make_dummy_decl(x, crop_dim::make(y, x, 0, {0, 0}, check::make(x))))));
  }
}

TEST(optimizations, deshadow_speed) {
  node_context ctx = symbols;
  stmt s = dummy_call({x}, {y});
  for (int i = 0; i < 1000; ++i) {
    s = crop_dim::make(y, y, 0, {0, 0}, s);
  }
  stmt s2 = deshadow(s, {}, ctx);
}

TEST(optimizations, canonicalize_nodes) {
  ASSERT_THAT(canonicalize_nodes(x + x), unique_node_count_is(2));
  ASSERT_THAT(canonicalize_nodes(x + y), unique_node_count_is(3));
  ASSERT_THAT(canonicalize_nodes(block::make({copy_stmt::make(nullptr, x, {z, w}, y, {z, w}, {}),
                  copy_stmt::make(nullptr, x, {z, w}, y, {z, w}, {})})),
      unique_node_count_is(4));
  ASSERT_THAT(canonicalize_nodes(block::make({dummy_call({x}, {y}), dummy_call({x}, {y})})), unique_node_count_is(3));
}

TEST(optimizations, parallelize_tasks) {
  // Two independent consumers.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({x}, {z}),
              })),
      matches(async::make(var(), dummy_call({x}, {y}), dummy_call({x}, {z}))));

  // One producer, one consumer.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
              })),
      matches(block::make({
          dummy_call({x}, {y}),
          dummy_call({y}, {z}),
      })));

  // And with an unrelated check.
  ASSERT_THAT(parallelize_tasks(block::make({
                  check::make(w),
                  dummy_call({x}, {y}),
                  dummy_call({x}, {z}),
              })),
      matches(async::make(var(), dummy_call({x}, {y}),
          block::make({
              check::make(w),
              dummy_call({x}, {z}),
          }))));
  ASSERT_THAT(parallelize_tasks(block::make({
                  check::make(w),
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
              })),
      matches(block::make({
          check::make(w),
          dummy_call({x}, {y}),
          dummy_call({y}, {z}),
      })));

  // One producer, one consumer computed in-place.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {y}),
              })),
      matches(block::make({
          dummy_call({x}, {y}),
          dummy_call({y}, {y}),
      })));

  // One producer, two independent consumers.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
                  dummy_call({y}, {w}),
              })),
      matches(block::make({
          dummy_call({x}, {y}),
          async::make(var(), dummy_call({y}, {z}), dummy_call({y}, {w})),
      })));
  // One producer, three independent consumers.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
                  dummy_call({y}, {w}),
                  dummy_call({y}, {u}),
              })),
      matches(block::make({
          dummy_call({x}, {y}),
          async::make(var(), dummy_call({y}, {z}), async::make(var(), dummy_call({y}, {w}), dummy_call({y}, {u}))),
      })));

  // A check that both independent consumers depends on.
  ASSERT_THAT(parallelize_tasks(block::make({
                  check::make(buffer_min(x, 0) < buffer_max(x, 0)),
                  dummy_call({x}, {y}),
                  dummy_call({x}, {z}),
              })),
      matches(block::make({
          check::make(buffer_min(x, 0) < buffer_max(x, 0)),
          async::make(var(), dummy_call({x}, {y}), dummy_call({x}, {z})),
      })));

  // A producer-consumer, with an unrelated stage.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
                  dummy_call({x}, {w}),
              })),
      matches(block::make({
          async::make(var(),
              block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
              }),
              dummy_call({x}, {w})),
      })));

  // Two unrelated producer-consumers.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
                  dummy_call({x}, {w}),
                  dummy_call({w}, {u}),
              })),
      matches(async::make(var(),
          block::make({
              dummy_call({x}, {y}),
              dummy_call({y}, {z}),
          }),
          block::make({
              dummy_call({x}, {w}),
              dummy_call({w}, {u}),
          }))));

  // Two unrelated producer-consumers, where both consumers are consumed by the same stage.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
                  dummy_call({x}, {w}),
                  dummy_call({w}, {u}),
                  dummy_call({z, u}, {v}),
              })),
      matches(block::make({
          async::make(var(),
              block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
              }),
              block::make({
                  dummy_call({x}, {w}),
                  dummy_call({w}, {u}),
              })),
          dummy_call({z, u}, {v}),
      })));

  // One producer, two independent consumers, one of which is computed in-place.
  ASSERT_THAT(parallelize_tasks(block::make({
                  dummy_call({x}, {y}),
                  dummy_call({y}, {z}),
                  dummy_call({y}, {y}),
              })),
      matches(block::make({
          dummy_call({x}, {y}),
          dummy_call({y}, {z}),
          dummy_call({y}, {y}),
      })));
}

TEST(optimizations, lift_constants) {
  auto buf1 = raw_buffer::make_scalar<float>(1.0f);
  auto buf2 = raw_buffer::make_scalar<int>(2);

  // Constants inside inner blocks or loops or lets get lifted to root let_stmt.
  stmt s = loop::make(x, loop::serial, {0, 10}, expr(),
      let_stmt::make(y, constant_buffer::make(buf1),
          let_stmt::make(z, x + 1, let_stmt::make(w, constant_buffer::make(buf2), dummy_call({y, w, z}, {})))));

  stmt expected = let_stmt::make({{y, constant_buffer::make(buf1)}, {w, constant_buffer::make(buf2)}},
      loop::make(x, loop::serial, {0, 10}, expr(), let_stmt::make(z, x + 1, dummy_call({y, w, z}, {}))));

  ASSERT_THAT(lift_constants(s), matches(expected));

  // If no constants, stmt is returned unchanged.
  stmt no_consts = loop::make(x, loop::serial, {0, 10}, expr(), dummy_call({x}, {}));
  ASSERT_THAT(lift_constants(no_consts), matches(no_consts));
}

TEST(optimizations, alias_copies_unshadowed_crop_preserves_expanded_bounds) {
  node_context ctx;
  var src(ctx, "src");
  var src_crop(ctx, "src_crop");
  var dst(ctx, "dst");
  var pad(ctx, "pad");
  var d0(ctx, "d0");
  var loop_var(ctx, "loop_var");

  // `src` is allocated at [0, 9]. Inside an unshadowed `crop_dim(src_crop, src, ...)`,
  // a padded copy aliases `dst` (at [loop_var, loop_var] for loop_var in [0, 10]) to `src`
  // with offset -1, which must expand `src`'s shared allocation to [-1, 9] rather than
  // having the unexpanded `src_crop` entry overwrite `src`'s dims in `merge_buffer_info`.
  stmt body = allocate::make(
      dst, memory_type::automatic, 4, {{{loop_var, loop_var}, expr(), expr()}},
      block::make({
          copy_stmt::make(slinky::copy, src, {d0 - 1}, dst, {d0}, pad),
          dummy_call({dst}, {}),
      }));
  body = crop_dim::make(src_crop, src, 0, {loop_var - 1, loop_var - 1}, body);
  body = loop::make(loop_var, loop::serial, {0, 10}, 1, body);
  stmt s = allocate::make(src, memory_type::automatic, 4, {{{0, 9}, expr(), expr()}}, body);

  stmt aliased = simplify(alias_copies(s, ctx, {}, {}));

  const allocate* alloc = aliased.as<allocate>();
  ASSERT_NE(alloc, nullptr);
  ASSERT_EQ(alloc->dims.size(), 1u);
  EXPECT_TRUE(prove_true(alloc->dims[0].bounds.min <= -1)) << alloc->dims[0].bounds;
  EXPECT_TRUE(prove_true(alloc->dims[0].bounds.max >= 9)) << alloc->dims[0].bounds;
}

}  // namespace slinky
