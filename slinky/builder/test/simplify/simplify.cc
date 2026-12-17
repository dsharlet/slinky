#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "slinky/base/arithmetic.h"
#include "slinky/base/modulus_remainder.h"
#include "slinky/base/span.h"
#include "slinky/base/test/seeded_test.h"
#include "slinky/builder/simplify.h"
#include "slinky/builder/substitute.h"
#include "slinky/builder/test/simplify/expr_generator.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/print.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

// Hackily get at this function in evaluate.cc that we don't want to put in the public API.
void dump_context_for_expr(
    std::ostream&, const eval_context&, const expr& = expr(), const node_context* symbols = nullptr);

// And this one too.
const node_context* set_default_print_context(const node_context* ctx);

namespace {

node_context symbols;

var x(symbols, "x");
var y(symbols, "y");
var z(symbols, "z");
var w(symbols, "w");
var u(symbols, "u");
var v(symbols, "v");
var b0(symbols, "b0");
var b1(symbols, "b1");
var b2(symbols, "b2");
var b3(symbols, "b3");
var b4(symbols, "b4");
var b5(symbols, "b5");
var b6(symbols, "b6");

// Make test failures easier to read.
auto _ = []() {
  set_default_print_context(&symbols);
  return 0;
}();

MATCHER_P(matches, x, "") { return match(arg, x); }

stmt dummy_call(std::vector<var> inputs, std::vector<var> outputs, call_stmt::attributes attrs = {}) {
  return call_stmt::make(nullptr, inputs, outputs, std::vector<expr>{}, std::move(attrs));
}

}  // namespace

template <typename T>
void dump_symbol_map(std::ostream& s, const symbol_map<T>& m) {
  for (std::size_t n = 0; n < m.size(); ++n) {
    const std::optional<T>& value = m[n];
    if (value) {
      s << "  " << symbols.name(var(n)) << " = " << *value << std::endl;
    }
  }
}

TEST(simplify, basic) {
  ASSERT_THAT(simplify(expr() == 1), matches(expr()));
  ASSERT_THAT(simplify(expr(1) + 2), matches(3));
  ASSERT_THAT(simplify(expr(1) - 2), matches(-1));
  ASSERT_THAT(simplify(expr(1) < 2), matches(1));
  ASSERT_THAT(simplify(expr(1) > 2), matches(0));

  ASSERT_THAT(simplify(min(1, 2)), matches(1));
  ASSERT_THAT(simplify(max(1, 2)), matches(2));
  ASSERT_THAT(simplify(min(x, y)), matches(min(x, y)));
  ASSERT_THAT(simplify(max(x, y)), matches(max(x, y)));
  ASSERT_THAT(simplify(min(x, x)), matches(x));
  ASSERT_THAT(simplify(max(x, x)), matches(x));
  ASSERT_THAT(simplify(min(x / 2, y / 2)), matches(min(y, x) / 2));
  ASSERT_THAT(simplify(max(x / 2, y / 2)), matches(max(y, x) / 2));
  ASSERT_THAT(simplify(min(min(x, 7), min(y, 7))), matches(min(min(x, y), 7)));
  ASSERT_THAT(simplify(min(min(x, 7), min(7, y))), matches(min(min(x, y), 7)));
  ASSERT_THAT(simplify(min(min(7, x), min(y, 7))), matches(min(min(x, y), 7)));
  ASSERT_THAT(simplify(min(min(7, x), min(7, y))), matches(min(min(x, y), 7)));

  ASSERT_THAT(simplify(min(x, 3) / 2 == 1), matches(2 <= x));
  ASSERT_THAT(simplify(max(x, 0) / -1 == 0), matches(x <= 0));
  ASSERT_THAT(simplify(min(x, 0) / -1 == 0), matches(x >= 0));

  ASSERT_THAT(simplify(x + 0), matches(x));
  ASSERT_THAT(simplify(x - 0), matches(x));
  ASSERT_THAT(simplify(0 + x + 0), matches(x));
  ASSERT_THAT(simplify(x - 0), matches(x));
  ASSERT_THAT(simplify(1 * x * 1), matches(x));
  ASSERT_THAT(simplify(x * 0), matches(0));
  ASSERT_THAT(simplify(0 * x), matches(0));
  ASSERT_THAT(simplify(x / 1), matches(x));

  ASSERT_THAT(simplify(x / x), matches(x != 0));
  ASSERT_THAT(simplify(0 / x), matches(0));

  ASSERT_THAT(simplify((y + x / -2) / 3), matches((y + x / -2) / 3));

  ASSERT_THAT(simplify(((x + 1) - (y - 1)) + 1), matches(x - y + 3));
  ASSERT_THAT(simplify(2 * y - 2 * z), matches(2 * (y - z)));

  ASSERT_THAT(simplify(select(x, y, y)), matches(y));
  ASSERT_THAT(simplify(select(x == x, y, z)), matches(y));
  ASSERT_THAT(simplify(select(x != x, y, z)), matches(z));

  ASSERT_THAT(simplify(x && false), matches(false));
  ASSERT_THAT(simplify(x || true), matches(true));
  ASSERT_THAT(simplify(false && x), matches(false));
  ASSERT_THAT(simplify(true || x), matches(true));

  ASSERT_THAT(simplify(x < x + 1), matches(true));
  ASSERT_THAT(simplify(x - 1 < x + 1), matches(true));
  ASSERT_THAT(simplify(min(x + 1, z) < x + 2), matches(true));

  ASSERT_THAT(simplify(abs(abs(x))), matches(abs(x)));
  ASSERT_THAT(simplify(max(abs(x), 0)), matches(abs(x)));
  ASSERT_THAT(simplify(min(abs(x), 0)), matches(0));

  ASSERT_THAT(simplify(select(z == z, x, y)), matches(x));
  ASSERT_THAT(simplify(select(z != z, x, y)), matches(y));

  ASSERT_THAT(simplify(select(x, y + 1, y + 2)), matches(y + select(x, 1, 2)));
  ASSERT_THAT(simplify(select(x, 1, 2) + 1), matches(select(x, 2, 3)));

  ASSERT_THAT(simplify(max(select(x, y, z), select(x, y, w))), matches(select(x, y, max(w, z))));
  ASSERT_THAT(simplify(max(select(x, y, z), select(x, w, z))), matches(select(x, max(w, y), z)));
  ASSERT_THAT(simplify(min(select(x, y, z), select(x, y, w))), matches(select(x, y, min(w, z))));
  ASSERT_THAT(simplify(min(select(x, y, z), select(x, w, z))), matches(select(x, min(w, y), z)));
  ASSERT_THAT(simplify((select(x, y, z) < select(x, y, w))), matches(((expr(z) < expr(w)) && !x)));

  ASSERT_THAT(simplify(select(x == 1, y, select(x == 1, z, w))), matches(select(x == 1, y, w)));
  ASSERT_THAT(simplify(select(x == 1, select(x == 1, y, z), w)), matches(select(x == 1, y, w)));

  ASSERT_THAT(simplify(select(x == y, x, y)), matches(y));

  ASSERT_THAT(simplify(max((x + -1), select((1 < x), (max(min(x, 128), 118) + -1), 0))),
      matches(select(1 < x, max(x, 118), 1) + -1));
  ASSERT_THAT(simplify(min((y + -1), max((x + -1), max(min(x, (((z / 16) * 16) + 16)) + -1, select((1 < x), 117, 0))))),
      matches((min(y, select((1 < x), max(x, 118), 1)) + -1)));

  ASSERT_THAT(simplify(min(y, z) <= y + 1), matches(true));
  ASSERT_THAT(simplify((min(x, y + -1) <= min(x, y))), matches(true));

  ASSERT_THAT(simplify(and_then(expr(false), x)), matches(false));
  ASSERT_THAT(simplify(and_then(expr(true), x)), matches(boolean(x)));
  ASSERT_THAT(simplify(and_then(x, expr(false))), matches(and_then(x, expr(false))));
  ASSERT_THAT(simplify(and_then(x, expr(true))), matches(boolean(x)));
  ASSERT_THAT(simplify(or_else(expr(true), x)), matches(true));
  ASSERT_THAT(simplify(or_else(expr(false), x)), matches(boolean(x)));
  ASSERT_THAT(simplify(or_else(x, expr(false))), matches(boolean(x)));

  ASSERT_THAT(simplify((expr(x) != y) < 1), matches(expr(x) == y));
  ASSERT_THAT(simplify((x && y) < 2), matches(true));
  ASSERT_THAT(simplify((x && y) < 0), matches(false));
  ASSERT_THAT(simplify(-1 < (x || y)), matches(true));
  ASSERT_THAT(simplify(2 < (x || y)), matches(false));

  ASSERT_THAT(simplify(min(x < y, 0)), matches(0));
  ASSERT_THAT(simplify(max(x && y, 0)), matches(x && y));
  ASSERT_THAT(simplify(min(!x, 1)), matches(!x));
  ASSERT_THAT(simplify(max(x == y, 1)), matches(1));

  ASSERT_THAT(simplify(0 <= x % 4), matches(true));
  ASSERT_THAT(simplify(4 <= x % 4), matches(false));
  ASSERT_THAT(simplify((y / 4) * 4 <= y - 4), matches(false));
  ASSERT_THAT(simplify((y / 4) * 4 <= y - 3), matches(3 <= y % 4));
  ASSERT_THAT(simplify((y / 4) * 4 <= y - 1), matches(boolean(y % 4)));
  ASSERT_THAT(simplify((y / 4) * 4 <= y), matches(true));

  ASSERT_THAT(simplify(x % -4 <= 1), matches(x % -4 <= 1));

  ASSERT_THAT(
      simplify(max(((y + 14) / 16) * 2 + 1, (y + 6) / 8) <= max(((y + 15) / 16) * 2 + 1, (y + 7) / 8)), matches(true));

  ASSERT_THAT(simplify((x < 1) != 0), matches(x < 1));

  ASSERT_THAT(simplify(select(x == 3 && y == 2, x == 3 && y == 2, true)), matches(true));
  ASSERT_THAT(simplify(select(x == 3 && y == 2, x == 3, true)), matches(true));
  ASSERT_THAT(simplify(select(x == 3 || y == 2, x == 3, y == 2)), matches(x == 3));
  ASSERT_THAT(simplify(select(x == 3 || y == 2, false, y == 2)), matches(false));
  ASSERT_THAT(simplify(select(!(x == 3) && y, x == 3, false)), matches(false));
  ASSERT_THAT(simplify(select(x != 3 && y, x == 3, false)), matches(false));

  ASSERT_THAT(simplify(select(x == 0 && y == 0, x == 0 && y == 0, true)), matches(true));
  ASSERT_THAT(simplify(select(x == 0 && y == 0, x == 0, true)), matches(true));
  ASSERT_THAT(simplify(select(x == 0 || y == 0, x == 0, y == 0)), matches(x == 0));
  ASSERT_THAT(simplify(select(x == 0 || y == 0, false, y == 0)), matches(false));
  ASSERT_THAT(simplify(select(!(x == 0) && y, x == 0, false)), matches(false));
  ASSERT_THAT(simplify(select(x != 0 && y, x == 0, false)), matches(false));

  ASSERT_THAT(simplify(select(x, z, 2) == 1), matches(x && z == 1));
  ASSERT_THAT(simplify(!select(x, z, true)), matches(x && !z));

  ASSERT_THAT(simplify(min(select(x, 0, y) + 4, select(x, z, min(y, 113) + 4))),
      matches(select(x, min(z, 4), min(y, 113) + 4)));

  ASSERT_THAT(simplify(min(x + 64, max(min(x, 113) + 5, min(y, 128)))),
      matches(min(min(x + 64, max(y, min(x, 113) + 5)), 128)));

  ASSERT_THAT(simplify(select(x, (y - 4), 2) + 4), matches(select(x, y, 6)));
  ASSERT_THAT(simplify(select(x, y + 3, 5) - 1), matches(select(x, y, 2) + 2));
  ASSERT_THAT(simplify(min(x + 2, select(y, 3, z + 4)) - 1), matches((min(x + -2, select(y, -1, z)) + 3)));

  ASSERT_THAT(simplify(select((y <= 0), select((x <= 0), z, x), z)), matches(select(0 < x && y <= 0, x, z)));

  ASSERT_THAT(simplify(crop_dim::make(y, x, 1, {expr(), expr()}, dummy_call({}, {y}))), matches(dummy_call({}, {x})));
  ASSERT_THAT(simplify(crop_buffer::make(y, x, std::vector<interval_expr>{}, dummy_call({}, {y}))),
      matches(dummy_call({}, {x})));
  ASSERT_THAT(
      simplify(slice_buffer::make(y, x, std::vector<expr>{}, dummy_call({}, {y}))), matches(dummy_call({}, {x})));

  ASSERT_THAT(simplify(max(select(z <= 0, -1, select(1 <= y, min(x, z + -1), 0)) + 1, select((1 <= y), z, 0))),
      matches(select((1 <= y), max(z, 0), (0 < z))));

  ASSERT_THAT(simplify(min(min(x / 16 + -2, y) + 1, min(y + 1, x / 16)) + 2), matches(min(y, x / 16 + -2) + 3));

  ASSERT_THAT(simplify((x / 2) * 2 + x % 2), matches(x));
  ASSERT_THAT(simplify((x / 5) * 5 + x % 5), matches(x));

  ASSERT_THAT(simplify(((x / 2) * 2 - (x % 2 + -1) / -2)), matches(x + -1));

  ASSERT_THAT(simplify(max(x, 0) / 32 == 0), matches(x < 32));

  ASSERT_THAT(simplify(min(x, (min(z, (min(u, (w + -4)) + 8)) + -7)) + 4),
      matches(min(x, (min(z, (min(u, (w + -4)) + 8)) + -7)) + 4));

  ASSERT_TRUE(prove_true((max(x, 0) + 1) * (max(y, 0) + 1) >= 0));
  ASSERT_TRUE(prove_true(max(x, 0) * max(y, 0) >= 0));
}

TEST(simplify, bounds_of_unbounded) {
  symbol_map<interval_expr> bounds;
  bounds[x] = slinky::bounds(expr(), 5);
  bounds[y] = slinky::bounds(0, 10);
  // An unbounded arm of a select makes that side of its bounds unbounded.
  ASSERT_THAT(bounds_of(select(z, x, y), bounds).min, matches(expr()));
  ASSERT_THAT(bounds_of(select(z, y, x), bounds).min, matches(expr()));

  // x * 0 is 0, even if x is unbounded.
  ASSERT_THAT(bounds_of(static_cast<const mul*>(nullptr), interval_expr::all(), point(0)), matches(point(0)));

  // Products and quotients of unbounded intervals with values of unknown sign are unbounded.
  bounds[x] = slinky::bounds(0, expr());
  ASSERT_THAT(bounds_of(x * z, bounds), matches(interval_expr::all()));
  ASSERT_THAT(bounds_of(x * y, bounds), matches(slinky::bounds(0, expr())));
  ASSERT_THAT(bounds_of(x / z, bounds), matches(interval_expr::all()));
  bounds[y] = slinky::bounds(1, 10);
  ASSERT_THAT(bounds_of(x / y, bounds), matches(slinky::bounds(0, expr())));

  // Arithmetic, min/max, comparisons, mod, abs, and division with unbounded endpoints.
  bounds[x] = slinky::bounds(expr(), 5);
  bounds[y] = slinky::bounds(1, expr());
  ASSERT_THAT(bounds_of(x + y, bounds), matches(interval_expr::all()));
  ASSERT_THAT(bounds_of(x - y, bounds), matches(slinky::bounds(expr(), 4)));
  ASSERT_THAT(bounds_of(min(x, y), bounds), matches(slinky::bounds(expr(), 5)));
  ASSERT_THAT(bounds_of(max(x, y), bounds), matches(slinky::bounds(1, expr())));
  ASSERT_THAT(bounds_of(x < y + 5, bounds), matches(point(1)));
  ASSERT_THAT(bounds_of(y + 5 < x, bounds), matches(point(0)));
  ASSERT_THAT(bounds_of(abs(x), bounds), matches(slinky::bounds(0, expr())));
  ASSERT_THAT(bounds_of(abs(y), bounds), matches(slinky::bounds(1, expr())));
  ASSERT_THAT(bounds_of(z % y, bounds), matches(slinky::bounds(0, expr())));
  bounds[x] = slinky::bounds(10, 20);
  ASSERT_THAT(bounds_of(x / y, bounds), matches(slinky::bounds(0, 20)));
  bounds[x] = slinky::bounds(0, expr());
  bounds[y] = slinky::bounds(-10, 0);
  ASSERT_THAT(bounds_of(x * y, bounds), matches(slinky::bounds(expr(), 0)));

  // Unbounded bounds don't constrain intersections.
  ASSERT_THAT(simplify_intersection({expr(), x}, {y, expr()}), matches(slinky::bounds(y, x)));

  // and_then and or_else constant folding.
  ASSERT_THAT(simplify(and_then(true, x)), matches(x != 0));
  ASSERT_THAT(simplify(or_else(false, x < y)), matches(x < y));
}

TEST(simplify, undefined_short_circuit) {
  // Absorbing constants short-circuit undefined operands consistently across ::make, simplify(Op*, ...), and simplify().
  ASSERT_THAT(simplify(static_cast<const logical_and*>(nullptr), false, expr()), matches(false));
  ASSERT_THAT(simplify(static_cast<const logical_and*>(nullptr), expr(), false), matches(false));
  ASSERT_FALSE(simplify(static_cast<const logical_and*>(nullptr), true, expr()).defined());
  ASSERT_FALSE(simplify(static_cast<const logical_and*>(nullptr), expr(), true).defined());
  ASSERT_FALSE(simplify(static_cast<const logical_and*>(nullptr), x, expr()).defined());

  ASSERT_THAT(simplify(static_cast<const logical_or*>(nullptr), true, expr()), matches(true));
  ASSERT_THAT(simplify(static_cast<const logical_or*>(nullptr), expr(), true), matches(true));
  ASSERT_FALSE(simplify(static_cast<const logical_or*>(nullptr), false, expr()).defined());
  ASSERT_FALSE(simplify(static_cast<const logical_or*>(nullptr), expr(), false).defined());
  ASSERT_FALSE(simplify(static_cast<const logical_or*>(nullptr), x, expr()).defined());

  ASSERT_FALSE((!expr()).defined());
  ASSERT_FALSE(simplify(static_cast<const logical_not*>(nullptr), expr()).defined());

  // select with an undefined condition returns the shared value when both arms match, and undefined otherwise.
  // select with a non-constant condition and any undefined arm returns undefined (no defined expr holds undefined).
  expr ex(x);
  ASSERT_THAT(select(expr(), false, false), matches(false));
  ASSERT_THAT(select(expr(), ex, ex), matches(ex));
  ASSERT_FALSE(select(expr(), x, y).defined());
  ASSERT_FALSE(select(x, expr(), y).defined());
  ASSERT_FALSE(select(x, y, expr()).defined());
  ASSERT_THAT(select(true, y, expr()), matches(y));
  ASSERT_THAT(select(false, expr(), y), matches(y));
  ASSERT_THAT(simplify(static_cast<const class select*>(nullptr), expr(), false, false), matches(false));
  ASSERT_THAT(simplify(static_cast<const class select*>(nullptr), expr(), x, x), matches(x));
  ASSERT_THAT(simplify(static_cast<const class select*>(nullptr), expr(), x + 1, x + 1), matches(x + 1));
  ASSERT_FALSE(simplify(static_cast<const class select*>(nullptr), expr(), x, y).defined());
  ASSERT_FALSE(simplify(static_cast<const class select*>(nullptr), x, expr(), y).defined());
  ASSERT_FALSE(simplify(static_cast<const class select*>(nullptr), x, y, expr()).defined());
  ASSERT_THAT(simplify(static_cast<const class select*>(nullptr), false, expr(), false), matches(false));
  ASSERT_THAT(simplify(static_cast<const class select*>(nullptr), true, true, expr()), matches(true));
  ASSERT_FALSE(simplify(static_cast<const class select*>(nullptr), true, expr(), false).defined());
  ASSERT_FALSE(simplify(static_cast<const class select*>(nullptr), false, true, expr()).defined());

  // Full simplifier pass when subexpressions mutate to undefined / absorbing constants during simplify().
  // semaphore_wait(expr()) is a defined call node that simplifies to expr().
  expr undef_on_simplify = semaphore_wait(expr());
  ASSERT_TRUE(undef_on_simplify.defined());
  ASSERT_FALSE(simplify(undef_on_simplify).defined());
  ASSERT_THAT(simplify(undef_on_simplify && (expr(y) < expr(y))), matches(false));
  ASSERT_THAT(simplify((expr(y) < expr(y)) && undef_on_simplify), matches(false));
  ASSERT_THAT(simplify(undef_on_simplify || (expr(y) <= expr(y))), matches(true));
  ASSERT_THAT(simplify((expr(y) <= expr(y)) || undef_on_simplify), matches(true));
  ASSERT_THAT(simplify(select(undef_on_simplify, x + 1, 1 + x)), matches(x + 1));
  ASSERT_FALSE(simplify(select(undef_on_simplify, y, z)).defined());
  ASSERT_FALSE(simplify(select(x, undef_on_simplify, y)).defined());
  ASSERT_FALSE(simplify(select(x, y, undef_on_simplify)).defined());
  ASSERT_THAT(simplify(select(expr(x) == expr(x), y, undef_on_simplify)), matches(y));
  ASSERT_THAT(simplify(select(expr(x) != expr(x), undef_on_simplify, y)), matches(y));
  ASSERT_THAT(simplify(undef_on_simplify * (expr(y) - expr(y))), matches(0));
  ASSERT_THAT(simplify((expr(y) - expr(y)) / undef_on_simplify), matches(0));
  ASSERT_THAT(simplify(undef_on_simplify % (expr(y) - expr(y))), matches(0));

  // and_then / or_else with undefined operands.
  ASSERT_THAT(simplify(and_then(false, expr())), matches(false));
  ASSERT_THAT(simplify(or_else(true, expr())), matches(true));
  ASSERT_FALSE(simplify(and_then(true, expr())).defined());
  ASSERT_FALSE(simplify(or_else(false, expr())).defined());
  ASSERT_FALSE(simplify(and_then(expr(), x)).defined());
  ASSERT_FALSE(simplify(and_then(x, expr())).defined());
  ASSERT_FALSE(simplify(or_else(expr(), x)).defined());
  ASSERT_FALSE(simplify(or_else(x, expr())).defined());

  // Arithmetic absorbing constants match ::make.
  ASSERT_THAT(simplify(static_cast<const mul*>(nullptr), 0, expr()), matches(0));
  ASSERT_THAT(simplify(static_cast<const mul*>(nullptr), expr(), 0), matches(0));
  ASSERT_THAT(simplify(static_cast<const div*>(nullptr), 0, expr()), matches(0));
  ASSERT_THAT(simplify(static_cast<const div*>(nullptr), expr(), 0), matches(0));
  ASSERT_THAT(simplify(static_cast<const mod*>(nullptr), 0, expr()), matches(0));
  ASSERT_THAT(simplify(static_cast<const mod*>(nullptr), expr(), 0), matches(0));
  ASSERT_THAT(simplify(static_cast<const mod*>(nullptr), expr(), 1), matches(0));
  ASSERT_THAT(simplify(static_cast<const mod*>(nullptr), expr(), -1), matches(0));
}

TEST(simplify, staircase) {
  ASSERT_THAT(simplify(min(((x + 7) / 8) * 8, x)), matches(x));
  ASSERT_THAT(simplify(max(((x + 7) / 8) * 8, x)), matches(((x + 7) / 8) * 8));

  ASSERT_THAT(simplify(max((x / 8) * 8, x)), matches(x));
  ASSERT_THAT(simplify(min((x / 8) * 8, x)), matches((x / 8) * 8));
}

TEST(simplify, optional) {
  ASSERT_THAT(simplify(x == x), matches(true));
  ASSERT_THAT(simplify(x + y == x), matches(y == 0));
  ASSERT_THAT(simplify(x + y == x + z), matches(expr(y) == z));
  ASSERT_THAT(simplify(y + (x + w) == x + z), matches(w + y == z));
  ASSERT_THAT(simplify(y + (x + w) == u + (x + z)), matches(w + y == z + u));
  ASSERT_THAT(simplify(x < x + y), matches(0 < y));
  ASSERT_THAT(simplify(x + y < x), matches(y < 0));
  ASSERT_THAT(simplify(x < z + (x + y)), matches(0 < y + z));
  ASSERT_THAT(simplify(z + (x + y) < x), matches(y + z < 0));
  ASSERT_THAT(simplify(x + y < x + z), matches(expr(y) < z));
  ASSERT_THAT(simplify(w + (x + y) < x + z), matches(y + w < z));
  ASSERT_THAT(simplify(x + z < w + (x + y)), matches(z < y + w));
  ASSERT_THAT(simplify(x || (y || x)), matches(x || y));
  ASSERT_THAT(simplify(x || (y || (z || x))), matches(x || (y || z)));
  ASSERT_THAT(simplify(x || (y || (z || (w || x)))), matches(x || (y || (z || w))));
}

TEST(simplify, let) {
  // lets that should be removed
  ASSERT_THAT(simplify(let::make(x, y, z)), matches(z));                      // Dead let
  ASSERT_THAT(simplify(let::make(x, y, (x + 1) / x)), matches((y + 1) / y));  // Trivial value, substitute
  ASSERT_THAT(simplify(let::make(x, 10, x / x)), matches(1));                 // Trivial value, substitute

  ASSERT_THAT(simplify(let_stmt::make(x, y, loop::make(z, loop::serial, bounds(0, 3), 1, check::make(x + z)))),
      matches(loop::make(z, loop::serial, bounds(0, 3), 1, check::make(y + z))));  // Trivial value, substitute

  // lets that should be kept
  ASSERT_THAT(simplify(let::make(x, y * 2, (x + 1) / x)),
      matches(let::make(x, y * 2, (x + 1) / x)));  // Non-trivial, used more than once.

  ASSERT_THAT(simplify(let_stmt::make(x, y * w, loop::make(z, loop::serial, bounds(0, 3), 1, check::make(x + z)))),
      matches(let_stmt::make(
          x, y * w, loop::make(z, loop::serial, bounds(0, 3), 1, check::make(x + z)))));  // Non-trivial, used in loop

  ASSERT_THAT(simplify(let_stmt::make(x, y * w, block::make({check::make(x > 0), check::make(x < 10)}))),
      matches(let_stmt::make(
          x, y * w, block::make({check::make(x > 0), check::make(x < 10)}))));  // Non-trivial, used twice

  // Compound lets with dependencies between let values.
  ASSERT_THAT(simplify(let::make({{x, y}, {z, x}}, z)), matches(y));
  ASSERT_THAT(simplify(let::make({{x, y}, {z, x * 2}}, z)), matches(let::make(z, y * 2, z)));
  ASSERT_THAT(simplify(let::make({{x, y * 2}, {z, x}}, z)), matches(let::make(x, y * 2, x)));
  ASSERT_THAT(simplify(let::make({{x, y * 2}, {z, y}}, z)), matches(y));
  ASSERT_THAT(simplify(let::make({{x, y}, {z, (x + 1) / x}}, (z + 1) / z)),
      matches(let::make({{z, (y + 1) / y}}, (z + 1) / z)));
  ASSERT_THAT(simplify(let::make({{x, y * 2}, {z, x + 1}, {w, u * 2}}, w)), matches(let::make(w, u * 2, w)));
  ASSERT_THAT(
      simplify(let::make({{x, y * 2}, {z, x + 1}, {w, u * 2}}, z)), matches(let::make({{x, y * 2}, {z, x + 1}}, z)));

  // Duplicate lets
  ASSERT_THAT(simplify(let::make({{x, y * 2}, {z, y * 2}}, x + z)), matches(let::make(x, y * 2, x * 2)));

  // Nested lets
  ASSERT_THAT(
      simplify(let::make(x, y * 2, let::make(z, w + 2, x + z))), matches(let::make({{x, y * 2}, {z, w + 2}}, x + z)));
}

TEST(simplify, loop) {
  auto make_call = [](var out) { return dummy_call({}, {out}); };

  ASSERT_THAT(simplify(loop::make(
                  x, loop::serial, buffer_bounds(b0, 0), 1, crop_dim::make(b1, b0, 0, point(x), make_call(b1)))),
      matches(make_call(b0)));
  ASSERT_THAT(simplify(loop::make(
                  x, loop::serial, buffer_bounds(b3, 0), 1, crop_dim::make(b1, b0, 0, point(x), make_call(b1)))),
      matches(crop_dim::make(b1, b0, 0, buffer_bounds(b3, 0), make_call(b1))));
  for (expr min : {expr(-1), expr(0), expr(1), expr(3), expr(z)}) {
    ASSERT_THAT(simplify(loop::make(x, loop::serial, bounds(min, buffer_max(b0, 0)), 1,
                    crop_dim::make(b1, b0, 0, point(x), make_call(b1)))),
        matches(crop_dim::make(b1, b0, 0, bounds(min, expr()), make_call(b1))));
  }
  ASSERT_THAT(simplify(loop::make(
                  x, loop::serial, buffer_bounds(b0, 0), y, crop_dim::make(b1, b0, 0, point(x), make_call(b1)))),
      matches(
          loop::make(x, loop::serial, buffer_bounds(b0, 0), y, crop_dim::make(b1, b0, 0, point(x), make_call(b1)))));
  ASSERT_THAT(simplify(loop::make(x, loop::serial, buffer_bounds(b0, 0), y,
                  crop_dim::make(b1, b0, 0, min_extent(x, y), make_call(b1)))),
      matches(make_call(b0)));
  ASSERT_THAT(simplify(loop::make(x, loop::serial, buffer_bounds(b3, 0), y,
                  crop_dim::make(b1, b0, 0, bounds(x, min(x + y - 1, buffer_max(b3, 0))), make_call(b1)))),
      matches(crop_dim::make(b1, b0, 0, buffer_bounds(b3, 0), make_call(b1))));
  ASSERT_THAT(simplify(loop::make(x, loop::serial, bounds(0, buffer_max(b3, 0)), y,
                  crop_dim::make(b1, b0, 0, bounds(x, min(x + y - 1, buffer_max(b3, 0))), make_call(b1)))),
      matches(crop_dim::make(b1, b0, 0, bounds(0, buffer_max(b3, 0)), make_call(b1))));

  // Check that we can learn enough from buffer bounds checks to simplify away a loop and associated crop.
  ASSERT_THAT(simplify(block::make({
                  check::make(buffer_min(b0, 0) >= 0 && buffer_max(b0, 0) <= 9),
                  loop::make(x, loop::serial, {buffer_min(b0, 0), buffer_max(b0, 0)}, 10,
                      crop_dim::make(b1, b0, 0, min_extent(x, 10), dummy_call({}, {b1}))),
              })),
      matches(block::make({
          check::make(0 <= buffer_min(b0, 0) && buffer_max(b0, 0) <= 9),
          dummy_call({}, {b0}),
      })));
}

TEST(simplify, siblings) {
  auto make_call = [](var out) { return dummy_call({}, {out}); };
  auto make_crop_x = [](var out, var in, int dim, const stmt& body) {
    return crop_dim::make(out, in, dim, point(x), body);
  };

  ASSERT_THAT(simplify(make_crop_x(b1, b0, 0, block::make({make_call(b1), make_call(b0)}))),
      matches(block::make({make_crop_x(b1, b0, 0, make_call(b1)), make_call(b0)})));
  ASSERT_THAT(simplify(make_crop_x(b1, b0, 0, block::make({make_call(b0), make_call(b1)}))),
      matches(block::make({make_call(b0), make_crop_x(b1, b0, 0, make_call(b1))})));
  ASSERT_THAT(
      simplify(make_crop_x(b1, b0, 0, block::make({make_call(b1), make_call(b0), make_call(b1), make_call(b0)}))),
      matches(block::make({make_crop_x(b1, b0, 0, make_call(b1)), make_call(b0), make_crop_x(b1, b0, 0, make_call(b1)),
          make_call(b0)})));
  ASSERT_THAT(
      simplify(make_crop_x(b1, b0, 0, block::make({make_call(b0), make_call(b1), make_call(b1), make_call(b0)}))),
      matches(block::make(
          {make_call(b0), make_crop_x(b1, b0, 0, block::make({make_call(b1), make_call(b1)})), make_call(b0)})));
}

TEST(simplify, licm) {
  // Use parallel loops so loops of one call don't get rewritten to a single call.
  auto make_loop_x = [](const stmt& body) { return loop::make(x, loop::parallel, bounds(0, 10), 1, body); };
  auto make_loop_y = [](const stmt& body) { return loop::make(y, loop::parallel, bounds(0, 10), 1, body); };
  auto make_call = [](var in, var out) { return dummy_call({in}, {out}); };
  auto make_crop_x = [](var dst, var src, int dim, const stmt& body) {
    return crop_dim::make(dst, src, dim, point(x), body);
  };
  auto make_crop_y = [](var dst, var src, int dim, const stmt& body) {
    return crop_dim::make(dst, src, dim, point(y), body);
  };

  // One call doesn't depend on the loop.
  ASSERT_THAT(simplify(make_loop_x(make_call(b0, b1))), matches(make_call(b0, b1)));
  // Two calls don't depend on the loop.
  ASSERT_THAT(simplify(make_loop_x(block::make({
                  make_call(b0, b1),
                  make_call(b0, b2),
              }))),
      matches(block::make({
          make_call(b0, b1),
          make_call(b0, b2),
      })));
  // Last call depends on the loop, first call does not.
  ASSERT_THAT(simplify(make_loop_x(block::make({
                  make_call(b0, b1),
                  make_crop_x(b3, b2, 0, make_call(b0, b3)),
              }))),
      matches(block::make({
          make_call(b0, b1),
          make_loop_x(make_crop_x(b3, b2, 0, make_call(b0, b3))),
      })));
  // A call in the middle of the loop depends on the loop.
  ASSERT_THAT(simplify(make_loop_x(block::make({
                  make_call(b0, b1),
                  make_crop_x(b3, b2, 0, make_call(b0, b3)),
                  make_call(b0, b3),
              }))),
      matches(block::make({
          make_call(b0, b1),
          make_call(b0, b3),
          make_loop_x(make_crop_x(b3, b2, 0, make_call(b0, b3))),
      })));
  // A call in the middle of the loop does not depend on the loop, but does depend on the first call.
  ASSERT_THAT(simplify(make_loop_x(block::make({
                  make_crop_x(b2, b1, 0, make_call(b0, b2)),
                  make_call(b1, b2),
                  make_crop_x(b2, b3, 0, make_call(b0, b2)),
              }))),
      matches(make_loop_x(block::make({
          make_crop_x(b2, b1, 0, make_call(b0, b2)),
          make_call(b1, b2),
          make_crop_x(b2, b3, 0, make_call(b0, b2)),
      }))));
  // A call in the middle of the loop does not depend on the loop, but does depend on the first call, and we know that
  // the first call doesn't write a folded buffer.
  ASSERT_THAT(simplify(allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, dim::unfolded}},
                  make_loop_x(block::make({
                      make_crop_x(b2, b1, 0, make_call(b0, b2)),
                      make_call(b1, b2),
                      make_call(b1, b3),
                      make_crop_x(b1, b4, 0, make_call(b0, b1)),
                  })))),
      matches(block::make({
          allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, expr()}},
              block::make({
                  make_call(b0, b1),
                  make_call(b1, b2),
                  make_call(b1, b3),
              })),
          make_loop_x(make_crop_x(b1, b4, 0, make_call(b0, b1))),
      })));
  // A call at the end of the loop does not depend on the loop, but each call depends on the previous, and the first
  // call writes a folded buffer.
  ASSERT_THAT(simplify(allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, dim::unfolded}},
                  make_loop_x(block::make({
                      make_crop_x(b2, b1, 0, make_call(b0, b2)),
                      make_crop_x(b3, b2, 0, make_call(b1, b3)),
                      make_call(b2, b3),
                  })))),
      matches(allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, expr()}},
          make_loop_x(block::make({
              make_crop_x(b2, b1, 0, make_call(b0, b2)),
              make_crop_x(b3, b2, 0, make_call(b1, b3)),
              make_call(b2, b3),
          })))));
  // Same as above, but with another loop invariant stmt that does get lifted.
  ASSERT_THAT(simplify(allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, dim::unfolded}},
                  make_loop_x(block::make({
                      make_crop_x(b2, b1, 0, make_call(b0, b2)),
                      make_crop_x(b3, b2, 0, make_call(b1, b3)),
                      make_call(b0, b4),
                      make_call(b2, b3),
                  })))),
      matches(block::make({
          make_call(b0, b4),
          allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, expr()}},
              make_loop_x(block::make({
                  make_crop_x(b2, b1, 0, make_call(b0, b2)),
                  make_crop_x(b3, b2, 0, make_call(b1, b3)),
                  make_call(b2, b3),
              }))),
      })));
  // A call at the end of the loop that is loop invariant.
  ASSERT_THAT(simplify(make_loop_x(block::make({
                  make_crop_x(b2, b1, 0, make_call(b0, b2)),
                  make_crop_x(b3, b2, 0, make_call(b1, b3)),
                  make_call(b0, b3),
              }))),
      matches(block::make({
          make_call(b0, b3),
          make_loop_x(block::make({
              make_crop_x(b2, b1, 0, make_call(b0, b2)),
              make_crop_x(b3, b2, 0, make_call(b1, b3)),
          })),
      })));
  // A nested loop.
  ASSERT_THAT(simplify(make_loop_y(make_crop_y(b3, b2, 1,
                  make_loop_x(block::make({
                      make_call(b0, b1),
                      make_crop_x(b4, b3, 0, make_call(b0, b4)),
                  }))))),
      matches(block::make({
          make_call(b0, b1),
          make_loop_y(make_crop_y(b3, b2, 1, make_loop_x(make_crop_x(b4, b3, 0, make_call(b0, b4))))),
      })));

  // A call that is loop invariant, but with a transitive dependency on a loop variant.
  ASSERT_THAT(simplify(make_loop_x(block::make({
                  make_crop_x(b2, b1, 0, make_call(b0, b2)),
                  make_call(b1, b2),
                  make_call(b2, b3),
                  make_crop_x(b0, b4, 0, make_call(b3, b0)),
              }))),
      matches(make_loop_x(block::make({
          make_crop_x(b2, b1, 0, make_call(b0, b2)),
          make_call(b1, b2),
          make_call(b2, b3),
          make_crop_x(b0, b4, 0, make_call(b3, b0)),
      }))));

  // A call that is loop invariant, but with a transitive dependency on a loop variant.
  ASSERT_THAT(simplify(make_loop_x(block::make({
                  make_crop_x(b2, b1, 0, make_call(b0, b2)),
                  make_call(b5, b6),
                  make_call(b1, b2),
                  make_call(b2, b3),
                  make_crop_x(b0, b4, 0, make_call(b3, b0)),
              }))),
      matches(block::make({
          make_call(b5, b6),
          make_loop_x(block::make({
              make_crop_x(b2, b1, 0, make_call(b0, b2)),
              make_call(b1, b2),
              make_call(b2, b3),
              make_crop_x(b0, b4, 0, make_call(b3, b0)),
          })),
      })));

  // Lifting a crop whose bound is a select depending on the loop var must widen that bound to unbounded, not prune to
  // the other select arm.
  ASSERT_THAT(simplify(allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, dim::unfolded}},
                  make_loop_x(block::make({
                      crop_dim::make(b2, b1, 0, bounds(select(y, x, 5), 10), make_call(b0, b2)),
                      make_call(b1, b3),
                      make_crop_x(b1, b4, 0, make_call(b0, b1)),
                  })))),
      matches(block::make({
          allocate::make(b1, memory_type::heap, 1, {{{0, 10}, 1, expr()}},
              block::make({
                  make_call(b0, b1),
                  make_call(b1, b3),
              })),
          make_loop_x(make_crop_x(b1, b4, 0, make_call(b0, b1))),
      })));
}

TEST(simplify, bounds) {
  ASSERT_THAT(simplify(min(x, y), {{x, {y, z}}}), matches(y));
  ASSERT_THAT(simplify(max(x, y), {{x, {y, z}}}), matches(x));
  ASSERT_THAT(simplify(min(x, z), {{x, {y, z}}}), matches(x));
  ASSERT_THAT(simplify(max(x, z), {{x, {y, z}}}), matches(z));
  ASSERT_THAT(simplify(min(x + 1, y), {{x, {y, z}}}), matches(y));
  ASSERT_THAT(simplify(min(x, y - 1), {{x, {y, z}}}), matches(y + -1));
  ASSERT_THAT(simplify(max(x + 2, y), {{x, {y, z}}}), matches(x + 2));
  ASSERT_THAT(simplify(max(x, y - 2), {{x, {y, z}}}), matches(x));
  ASSERT_THAT(simplify(min(x, y), {{x, {y + 1, z}}}), matches(y));
  ASSERT_THAT(simplify(min(x, y), {{x, {y + abs(w), z}}}), matches(y));

  ASSERT_THAT(simplify(expr(x) == y, {{x, {y, y}}}), matches(true));

  ASSERT_THAT(simplify(loop::make(x, loop::serial, bounds(y - 2, z), 2, check::make(y - 2 <= x))), matches(stmt()));
  ASSERT_THAT(simplify(loop::make(x, loop::serial, min_extent(x, z), z, check::make(y))), matches(check::make(y)));

  // Tricky case because want to use the bounds of x but the value of y.
  symbol_map<interval_expr> xy_bounds = {{x, {0, y}}, {y, {z, w}}};
  ASSERT_THAT(simplify(min(x, y + 1), xy_bounds), matches(x));

  ASSERT_THAT(simplify(let::make(x, select(1 < y, y, max(z, 1)), max(x, 0))),
      matches(let::make(x, select(1 < y, y, max(z, 1)), x)));

  ASSERT_THAT(simplify(let::make({{x, select(1 < y, y, max(z, 1))}, {w, select(1 < x, x, max(u, 1))}}, max(w, 0))),
      matches(let::make({{x, select(1 < y, y, max(z, 1))}, {w, select(1 < x, x, max(u, 1))}}, w)));
}

TEST(simplify, buffer_bounds) {
  auto decl_bounds = [](var buf, std::vector<interval_expr> bounds, stmt body) {
    std::vector<dim_expr> dims;
    for (auto i : bounds) {
      dims.push_back({i});
    }
    return allocate::make(buf, memory_type::heap, 1, dims, body);
  };
  auto use_buffer = [](var b) { return dummy_call({}, {b}); };
  auto use_buffers = [](std::vector<var> bs) { return call_stmt::make(nullptr, span<var>{}, bs, {}, {}); };
  ASSERT_THAT(simplify(decl_bounds(b0, {buffer_bounds(b1, 0)},
                  crop_dim::make(b2, b0, 0, buffer_bounds(b1, 0) & bounds(x, y), use_buffer(b2)))),
      matches(decl_bounds(b0, {{buffer_bounds(b1, 0)}}, crop_dim::make(b2, b0, 0, bounds(x, y), use_buffer(b2)))));

  ASSERT_THAT(simplify(decl_bounds(x, {bounds(2, 3)}, check::make(buffer_min(x, 0) == 2))), matches(stmt()));
  ASSERT_THAT(simplify(decl_bounds(
                  x, {bounds(2, 3)}, crop_dim::make(x, x, 0, bounds(1, 4), check::make(buffer_min(x, 0) == 2)))),
      matches(stmt()));
  ASSERT_THAT(simplify(decl_bounds(x, {{bounds(y, z)}},
                  crop_dim::make(x, x, 0, bounds(y - 1, z + 1), check::make(buffer_min(x, 0) == y && buffer_at(x))))),
      matches(decl_bounds(x, {{bounds(y, z)}}, check::make(buffer_at(x)))));
  ASSERT_THAT(simplify(decl_bounds(x, {{buffer_bounds(b0, 0) + 2}},
                  crop_dim::make(x, x, 0, bounds(expr(), min(z, buffer_max(b0, 0)) + 2), use_buffer(x)))),
      matches(
          decl_bounds(x, {{buffer_bounds(b0, 0) + 2}}, crop_dim::make(x, x, 0, bounds(expr(), z + 2), use_buffer(x)))));
  ASSERT_THAT(simplify(decl_bounds(x, {{buffer_bounds(b0, 0) + 2}},
                  crop_dim::make(x, x, 0, bounds(expr(), max(z, buffer_max(b0, 0)) + 2), use_buffer(x)))),
      matches(decl_bounds(x, {{buffer_bounds(b0, 0) + 2}}, use_buffer(x))));

  ASSERT_THAT(
      simplify(decl_bounds(b0, {{x, y}}, crop_dim::make(b1, b0, 0, bounds(max(x, w), min(y, z)), use_buffer(b1)))),
      matches(decl_bounds(b0, {{x, y}}, crop_dim::make(b1, b0, 0, bounds(w, z), use_buffer(b1)))));
  ASSERT_THAT(simplify(decl_bounds(x, {{x, y}}, crop_dim::make(x, x, 0, bounds(min(x, w), max(y, z)), use_buffer(x)))),
      matches(decl_bounds(x, {{x, y}}, use_buffer(x))));

  ASSERT_THAT(simplify(decl_bounds(b0, {{0, x + -1}},
                  decl_bounds(b1, {{0, x + -1}},
                      crop_dim::make(b2, b0, 0, {expr(), buffer_max(b1, 0)},
                          crop_dim::make(b3, b0, 0, {expr(), buffer_max(b2, 0)}, use_buffers({b1, b3})))))),
      matches(decl_bounds(b0, {{0, x + -1}}, decl_bounds(b1, {{0, x + -1}}, use_buffers({b1, b0})))));

  ASSERT_THAT(simplify(let_stmt::make(x, select(1 < y, y, max(w, 1)),
                  decl_bounds(b0, {{0, x + -1}},
                      decl_bounds(b1, {{0, x + -1}},
                          crop_dim::make(b2, b0, 0, {expr(), buffer_max(b1, 0)},
                              crop_dim::make(b3, b0, 0, {expr(), buffer_max(b2, 0)}, use_buffers({b1, b3}))))))),
      matches(let_stmt::make(x, select(1 < y, y, max(w, 1)),
          decl_bounds(b0, {{0, x + -1}}, decl_bounds(b1, {{0, x + -1}}, use_buffers({b1, b0}))))));

  ASSERT_THAT(simplify(decl_bounds(b0, {{0, select(1 <= x, ((y + 15) / 16) * 16, 16) + -1}},
                  decl_bounds(b1, {{0, select(1 <= x, y + -1, 0)}},
                      crop_dim::make(b2, b0, 0, {expr(), (buffer_max(b0, 0) / 16) * 16 + 15}, use_buffer(b2))))),
      matches(decl_bounds(b0, {{0, select(1 <= x, ((y + 15) / 16) * 16, 16) + -1}}, use_buffer(b0))));

  ASSERT_THAT(simplify(decl_bounds(b0, {{0, max(x, 0)}},
                  decl_bounds(b1, {{0, ((max(x, 0) / 16) * 16) + 15}, {0, 20}},
                      crop_dim::make(b2, b0, 0, {expr(), buffer_max(b1, 0)}, use_buffers({b2}))))),
      matches(decl_bounds(b0, {{0, max(x, 0)}}, use_buffers({b0}))));

  ASSERT_THAT(simplify(decl_bounds(b0, {{0, max(x, 0)}},
                  decl_bounds(b1, {{0, ((max(x, 0) / 16) * 16) + 15}, {0, 20}},
                      crop_dim::make(b3, b1, 1, {1, 10},
                          crop_dim::make(b2, b0, 0, {expr(), buffer_max(b3, 0)}, use_buffers({b2, b3})))))),
      matches(decl_bounds(b0, {{0, max(x, 0)}},
          decl_bounds(b1, {{0, ((max(x, 0) / 16) * 16) + 15}, {0, 20}},
              crop_dim::make(b3, b1, 1, {1, 10}, use_buffers({b0, b3}))))));

  ASSERT_THAT(simplify(loop::make(x, loop::parallel, {0, 256}, 16,
                  crop_dim::make(b1, b0, 0, {(x / 16) * 16, (x / 16) * 16 + 15}, use_buffer(b1)))),
      matches(loop::make(x, loop::parallel, {0, 256}, 16, crop_dim::make(b1, b0, 0, {x, x + 15}, use_buffer(b1)))));

  ASSERT_THAT(simplify(decl_bounds(b0, {{0, select(1 < z, 127, 15)}},
                  loop::make(x, loop::parallel, {0, select((1 < z), 117, 0)}, y,
                      crop_dim::make(
                          b1, b0, 0, {x, ((min((x + y), select((1 < z), 118, 1)) + 15) / 16) * 16}, use_buffer(b1))))),
      matches(decl_bounds(b0, {{0, select(1 < z, 127, 15)}},
          loop::make(x, loop::parallel, {0, select((1 < z), 117, 0)}, y,
              crop_dim::make(b1, b0, 0, {x, (((x + y) + 15) / 16) * 16}, use_buffer(b1))))));

  ASSERT_THAT(simplify(loop::make(x, loop::serial, {0, y}, z,
                  crop_dim::make(b1, b0, 0, {select(x <= 0, x, w), y}, use_buffer(b1)))),
      matches(loop::make(
          x, loop::serial, {0, y}, z, crop_dim::make(b1, b0, 0, {select(x <= 0, 0, w), y}, use_buffer(b1)))));

  ASSERT_THAT(
      simplify(decl_bounds(b0, {{-10, 10}},
          loop::make(x, loop::serial, buffer_bounds(b0, 1), 1, crop_dim::make(b1, b0, 0, point(x), use_buffer(b1))))),
      matches(decl_bounds(b0, {{-10, 10}}, crop_dim::make(b1, b0, 0, point(0), use_buffer(b1)))));
}

TEST(simplify, crop_not_needed) {
  ASSERT_THAT(simplify(crop_dim::make(b0, b0, 1, {x, y}, check::make(b0))), matches(check::make(b0)));
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 1, {y, z}, check::make(b1))), matches(check::make(b0)));
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 1, {y, z}, check::make(b0))), matches(check::make(b0)));
}

TEST(simplify, clone) {
  ASSERT_THAT(simplify(clone_buffer::make(b1, b0, check::make(b0))), matches(check::make(b0)));
  ASSERT_THAT(simplify(clone_buffer::make(b1, b0, check::make(b1))), matches(check::make(b0)));
  ASSERT_THAT(simplify(clone_buffer::make(b1, b0, check::make(b0 && b1))), matches(check::make(b0)));
  ASSERT_THAT(
      simplify(clone_buffer::make(b1, b0, clone_buffer::make(b2, b1, check::make(b2)))), matches(check::make(b0)));
  ASSERT_THAT(simplify(clone_buffer::make(b1, b0, clone_buffer::make(b2, b1, check::make(b0 && b2)))),
      matches(check::make(b0)));

  ASSERT_THAT(
      simplify(clone_buffer::make(b1, b0, transpose::make(b2, b1, std::vector<int>{1, 0}, dummy_call({}, {b0, b2})))),
      matches(transpose::make(b2, b0, std::vector<int>{1, 0}, dummy_call({}, {b0, b2}))));

  // Clone should be substituted.
  ASSERT_THAT(simplify(clone_buffer::make(y, x, crop_dim::make(z, y, 0, {0, 0}, dummy_call({w}, {z})))),
      matches(crop_dim::make(z, x, 0, {0, 0}, dummy_call({w}, {z}))));

  ASSERT_THAT(simplify(crop_dim::make(x, u, 1, point(10),
                  clone_buffer::make(y, x,
                      make_buffer::make(z, buffer_at(w), buffer_elem_size(w), {buffer_dim(y, 0), buffer_dim(y, 1)},
                          dummy_call({}, {x, z}))))),
      matches(crop_dim::make(x, u, 1, point(10),
          make_buffer::make(
              z, buffer_at(w), buffer_elem_size(w), {buffer_dim(x, 0), buffer_dim(x, 1)}, dummy_call({}, {x, z})))));
}

TEST(simplify, allocate) {
  // Pull statements that don't use the buffer out of allocate nodes.
  ASSERT_THAT(simplify(allocate::make(x, memory_type::heap, 1, {{bounds(2, 3), 4, 5}},
                  block::make({check::make(y), check::make(buffer_at(x)), check::make(z)}))),
      matches(block::make({check::make(y),
          allocate::make(x, memory_type::heap, 1, {{bounds(2, 3), 4, expr()}}, check::make(buffer_at(x))),
          check::make(z)})));

  // Make sure clone_buffer doesn't hide uses of buffers or bounds.
  ASSERT_THAT(simplify(allocate::make(x, memory_type::heap, 1, {{bounds(2, 3), 4, 5}},
                  block::make({check::make(y), clone_buffer::make(w, x, check::make(buffer_at(w))), check::make(z)}))),
      matches(block::make({check::make(y),
          allocate::make(x, memory_type::heap, 1, {{bounds(2, 3), 4, expr()}}, check::make(buffer_at(x))),
          check::make(z)})));

  // Drop trailing broadcast dimensions.
  ASSERT_THAT(simplify(allocate::make(
                  x, memory_type::heap, 1, {{bounds(2, 3), 4, 5}, dim::broadcast()}, check::make(buffer_at(x)))),
      matches(allocate::make(x, memory_type::heap, 1, {{bounds(2, 3), 4, expr()}}, check::make(buffer_at(x)))));

  // Drop multiple trailing broadcast dimensions.
  ASSERT_THAT(simplify(allocate::make(x, memory_type::heap, 1,
                  {{bounds(2, 3), 4, 5}, dim::broadcast(), dim::broadcast()}, check::make(buffer_at(x)))),
      matches(allocate::make(x, memory_type::heap, 1, {{bounds(2, 3), 4, expr()}}, check::make(buffer_at(x)))));

  // A broadcast dimension that is not trailing should not be removed.
  ASSERT_THAT(simplify(allocate::make(
                  x, memory_type::heap, 1, {dim::broadcast(), {bounds(2, 3), 4, 5}}, check::make(buffer_at(x)))),
      matches(allocate::make(
          x, memory_type::heap, 1, {dim::broadcast(), {bounds(2, 3), 4, expr()}}, check::make(buffer_at(x)))));

  // An allocate with elem_size == 0 is rewritten to constant_buffer.
  slinky::dim zero_dims[] = {{0, 255, 0, dim::unfolded}};
  auto expected_zero_buf = raw_buffer::make(1, 0, zero_dims);
  ASSERT_THAT(
      simplify(allocate::make(x, memory_type::automatic, 0, {{{0, 255}, 0, dim::unfolded}}, check::make(buffer_at(x)))),
      matches(let_stmt::make(x, constant_buffer::make(expected_zero_buf), check::make(buffer_at(x)))));
}

TEST(simplify, constant_buffer) {
  auto zero_float = raw_buffer::make_scalar<float>(0.0f);
  auto zero_int = raw_buffer::make_scalar<std::int32_t>(0);
  ASSERT_THAT(simplify(let_stmt::make(x, constant_buffer::make(zero_int),
                  let_stmt::make(y, constant_buffer::make(zero_float), dummy_call({x, y}, {z})))),
      matches(let_stmt::make(x, constant_buffer::make(zero_int), dummy_call({x, x}, {z}))));

  auto one = raw_buffer::make_scalar<float>(1.0f);
  ASSERT_THAT(simplify(let_stmt::make(x, constant_buffer::make(zero_int),
                  let_stmt::make(y, constant_buffer::make(one), dummy_call({x, y}, {z})))),
      matches(let_stmt::make(
          {{x, constant_buffer::make(zero_int)}, {y, constant_buffer::make(one)}}, dummy_call({x, y}, {z}))));

  // This has the same size and memory contents as the above buffers, but a different shape.
  slinky::dim dims[] = {{0, 1, 2, dim::unfolded}};
  auto zero_int16x2 = raw_buffer::make(1, 2, dims);
  std::memset(zero_int16x2->base, 0, 4);
  ASSERT_THAT(simplify(let_stmt::make(x, constant_buffer::make(zero_int),
                  let_stmt::make(y, constant_buffer::make(zero_int16x2), dummy_call({x, y}, {z})))),
      matches(let_stmt::make(
          {{x, constant_buffer::make(zero_int)}, {y, constant_buffer::make(zero_int16x2)}}, dummy_call({x, y}, {z}))));

  // Trailing broadcast dims are stripped from constant_buffer, enabling deduplication with a scalar.
  slinky::dim trailing_bcast[] = {dim::broadcast(), dim::broadcast()};
  auto zero_int_bcast = raw_buffer::make(2, 4, trailing_bcast);
  std::memset(zero_int_bcast->base, 0, 4);
  ASSERT_THAT(simplify(let_stmt::make(x, constant_buffer::make(zero_int),
                  let_stmt::make(y, constant_buffer::make(zero_int_bcast), dummy_call({x, y}, {z})))),
      matches(let_stmt::make(x, constant_buffer::make(zero_int), dummy_call({x, x}, {z}))));

  // Non-trailing broadcast dims are preserved, while trailing ones are stripped.
  slinky::dim mixed_dims[] = {dim::broadcast(), {0, 3, 4, dim::unfolded}, dim::broadcast()};
  auto mixed_buf = raw_buffer::make(3, 4, mixed_dims);
  for (int i = 0; i < 4; ++i)
    reinterpret_cast<int32_t*>(mixed_buf->base)[i] = i + 10;
  slinky::dim expected_mixed_dims[] = {dim::broadcast(), {0, 3, 4, dim::unfolded}};
  auto expected_mixed_buf = raw_buffer::make(2, 4, expected_mixed_dims);
  std::memcpy(expected_mixed_buf->base, mixed_buf->base, 16);
  ASSERT_THAT(simplify(let_stmt::make(b0, constant_buffer::make(mixed_buf), dummy_call({b0}, {}))),
      matches(let_stmt::make(b0, constant_buffer::make(expected_mixed_buf), dummy_call({b0}, {}))));

  // Transpose of a constant_buffer folds into a constant_buffer (dropping leading broadcast dim).
  slinky::dim vec4_dims[] = {{0, 3, 4, dim::unfolded}};
  auto expected_vec4 = raw_buffer::make(1, 4, vec4_dims);
  std::memcpy(expected_vec4->base, mixed_buf->base, 16);
  ASSERT_THAT(simplify(let_stmt::make(b0, constant_buffer::make(mixed_buf),
                  transpose::make(b1, b0, std::vector<int>{1}, dummy_call({b1}, {})))),
      matches(let_stmt::make(b1, constant_buffer::make(expected_vec4), dummy_call({b1}, {}))));

  // Transpose inserting a broadcast dim in the middle folds cleanly (trailing new_dim dropped).
  slinky::dim ins_dims[] = {dim::broadcast(), {0, 3, 4, dim::unfolded}};
  auto expected_ins = raw_buffer::make(2, 4, ins_dims);
  std::memcpy(expected_ins->base, expected_vec4->base, 16);
  ASSERT_THAT(
      simplify(let_stmt::make(b0, constant_buffer::make(expected_vec4),
          transpose::make(b1, b0, std::vector<int>{transpose::new_dim, 0, transpose::new_dim}, dummy_call({b1}, {})))),
      matches(let_stmt::make(b1, constant_buffer::make(expected_ins), dummy_call({b1}, {}))));

  // Slice of a constant_buffer with constant index folds into a constant_buffer.
  slinky::dim mat_dims[] = {{0, 3, 4, dim::unfolded}, {0, 2, 16, dim::unfolded}};
  auto mat_buf = raw_buffer::make(2, 4, mat_dims);
  for (int i = 0; i < 12; ++i)
    reinterpret_cast<int32_t*>(mat_buf->base)[i] = i;
  auto expected_row1 = raw_buffer::make(1, 4, vec4_dims);
  for (int i = 0; i < 4; ++i)
    reinterpret_cast<int32_t*>(expected_row1->base)[i] = 4 + i;
  ASSERT_THAT(
      simplify(let_stmt::make(b0, constant_buffer::make(mat_buf), slice_dim::make(b1, b0, 1, 1, dummy_call({b1}, {})))),
      matches(let_stmt::make(b1, constant_buffer::make(expected_row1), dummy_call({b1}, {}))));

  // Slice of a non-trailing broadcast dim on a constant_buffer drops that dim.
  ASSERT_THAT(simplify(let_stmt::make(
                  b0, constant_buffer::make(mixed_buf), slice_dim::make(b1, b0, 0, 0, dummy_call({b1}, {})))),
      matches(let_stmt::make(b1, constant_buffer::make(expected_vec4), dummy_call({b1}, {}))));

  // Out-of-bounds constant slice sets base to nullptr.
  auto expected_oob = raw_buffer::make(1, 4, vec4_dims);
  expected_oob->base = nullptr;
  ASSERT_THAT(
      simplify(let_stmt::make(b0, constant_buffer::make(mat_buf), slice_dim::make(b1, b0, 1, 5, dummy_call({b1}, {})))),
      matches(let_stmt::make(b1, constant_buffer::make(expected_oob), dummy_call({b1}, {}))));

  // Dynamic slice does not fold, and clears constant info so downstream transpose does not falsely fold.
  ASSERT_THAT(simplify(let_stmt::make(b0, constant_buffer::make(mat_buf),
                  slice_dim::make(b1, b0, 1, x,
                      transpose::make(b2, b1, std::vector<int>{transpose::new_dim, 0}, dummy_call({b2}, {}))))),
      matches(let_stmt::make(b0, constant_buffer::make(mat_buf),
          slice_dim::make(
              b1, b0, 1, x, transpose::make(b2, b1, std::vector<int>{transpose::new_dim, 0}, dummy_call({b2}, {}))))));

  // Constant crop used by a copy_stmt folds into a cropped constant_buffer.
  slinky::dim cropped_dims[] = {{1, 2, 4, dim::unfolded}, {0, 2, 16, dim::unfolded}};
  auto expected_cropped = raw_buffer::make(2, 4, cropped_dims);
  for (int y_i = 0; y_i < 3; ++y_i) {
    for (int x_i = 1; x_i <= 2; ++x_i) {
      expected_cropped->at<int32_t>(x_i, y_i) = mat_buf->at<int32_t>(x_i, y_i);
    }
  }
  ASSERT_THAT(simplify(let_stmt::make(b0, constant_buffer::make(mat_buf),
                  crop_dim::make(b1, b0, 0, {1, 2}, copy_stmt::make(nullptr, b1, {}, b2, std::vector<var>{}, var())))),
      matches(let_stmt::make(b1, constant_buffer::make(expected_cropped),
          copy_stmt::make(nullptr, b1, {}, b2, std::vector<var>{}, var()))));

  // Constant crop used only as a call input still substitutes the source buffer without folding.
  ASSERT_THAT(simplify(let_stmt::make(
                  b0, constant_buffer::make(mat_buf), crop_dim::make(b1, b0, 0, {1, 2}, dummy_call({b1}, {})))),
      matches(let_stmt::make(b0, constant_buffer::make(mat_buf), dummy_call({b0}, {}))));

  // Dynamic crop does not fold and clears constant info for downstream transpose.
  ASSERT_THAT(simplify(let_stmt::make(b0, constant_buffer::make(mat_buf),
                  crop_dim::make(b1, b0, 0, {0, x},
                      transpose::make(b2, b1, std::vector<int>{1, 0},
                          copy_stmt::make(nullptr, b2, {}, b3, std::vector<var>{}, var()))))),
      matches(let_stmt::make(b0, constant_buffer::make(mat_buf),
          crop_dim::make(b1, b0, 0, {expr(), x},
              transpose::make(
                  b2, b1, std::vector<int>{1, 0}, copy_stmt::make(nullptr, b2, {}, b3, std::vector<var>{}, var()))))));

  // Chained crop -> slice -> transpose on a constant_buffer collapses to a single constant_buffer.
  auto make_chained = [&](stmt leaf) {
    return let_stmt::make(b0, constant_buffer::make(mat_buf),
        crop_dim::make(b1, b0, 0, {1, 3},
            slice_dim::make(
                b2, b1, 1, 2, transpose::make(b3, b2, std::vector<int>{transpose::new_dim, 0}, std::move(leaf)))));
  };
  stmt chained = make_chained(dummy_call({b3}, {}));
  stmt chained_simplified = simplify(chained);
  slinky::dim chained_dims[] = {dim::broadcast(), {1, 3, 4, dim::unfolded}};
  auto expected_chained = raw_buffer::make(2, 4, chained_dims);
  for (int x_i = 1; x_i <= 3; ++x_i) {
    expected_chained->at<int32_t>(0, x_i) = mat_buf->at<int32_t>(x_i, 2);
  }
  ASSERT_THAT(
      chained_simplified, matches(let_stmt::make(b3, constant_buffer::make(expected_chained), dummy_call({b3}, {}))));

  // Verify evaluation equivalence between original and simplified chained crop -> slice -> transpose,
  // and that the derived constant buffer shares the underlying backing pointer without copying data.
  raw_buffer_ptr orig_eval, simp_eval;
  void* orig_base = nullptr;
  void* simp_base = nullptr;
  auto make_capture = [](raw_buffer_ptr& out, void*& raw_base) {
    return call_stmt::make(
        [&](const call_stmt* op, eval_context& c) -> index_t {
          const raw_buffer* buf = reinterpret_cast<const raw_buffer*>(c.lookup(op->inputs[0]));
          raw_base = buf->base;
          out = buf->base ? raw_buffer::make_copy(*buf) : nullptr;
          return 0;
        },
        std::vector<var>{b3}, std::vector<var>{}, {}, {});
  };
  eval_context ctx;
  ctx.reserve(std::max({b0.id, b1.id, b2.id, b3.id}) + 1);
  evaluate(make_chained(make_capture(orig_eval, orig_base)), ctx);
  evaluate(simplify(make_chained(make_capture(simp_eval, simp_base))), ctx);
  ASSERT_NE(orig_eval, nullptr);
  ASSERT_NE(simp_eval, nullptr);
  ASSERT_EQ(orig_base, simp_base);
  ASSERT_EQ(orig_eval->rank, simp_eval->rank);
  for (std::size_t d = 0; d < orig_eval->rank; ++d) {
    ASSERT_EQ(orig_eval->dims[d], simp_eval->dims[d]);
  }
  for (int x_i = 1; x_i <= 3; ++x_i) {
    ASSERT_EQ(orig_eval->at<int32_t>(0, x_i), simp_eval->at<int32_t>(0, x_i));
  }

  // Folded dim constant slice uses flat_offset_bytes (modulo fold_factor).
  slinky::dim folded_dims[] = {{0, 3, 4, dim::unfolded}, {0, 5, 16, /*fold_factor=*/2}};
  auto folded_buf = raw_buffer::make(2, 4, folded_dims);
  for (int i = 0; i < 8; ++i)
    reinterpret_cast<int32_t*>(folded_buf->base)[i] = 100 + i;
  auto expected_folded_slice = raw_buffer::make(1, 4, vec4_dims);
  for (int i = 0; i < 4; ++i)
    reinterpret_cast<int32_t*>(expected_folded_slice->base)[i] = 104 + i;
  ASSERT_THAT(simplify(let_stmt::make(
                  b0, constant_buffer::make(folded_buf), slice_dim::make(b1, b0, 1, 3, dummy_call({b1}, {})))),
      matches(let_stmt::make(b1, constant_buffer::make(expected_folded_slice), dummy_call({b1}, {}))));

  // Printing a null-base constant_buffer with non-zero size_bytes (e.g. OOB slice) must not crash.
  {
    stmt oob_folded = simplify(
        let_stmt::make(b0, constant_buffer::make(mat_buf), slice_dim::make(b1, b0, 1, 99, dummy_call({b1}, {}))));
    std::ostringstream os;
    os << oob_folded;
    ASSERT_NE(os.str().find("constant_buffer(null,"), std::string::npos);
  }

  // Rank-changing transpose on a constant_buffer whose body uses buffer_rank must bind the folded buffer.
  {
    slinky::dim expected_rank2_dims[] = {dim::broadcast(), {0, 3, 4, dim::unfolded}};
    auto expected_rank2 = raw_buffer::make(2, 4, expected_rank2_dims);
    std::memcpy(expected_rank2->base, expected_vec4->base, 16);
    ASSERT_THAT(
        simplify(let_stmt::make(b0, constant_buffer::make(expected_vec4),
            transpose::make(b1, b0, std::vector<int>{transpose::new_dim, 0}, check::make(buffer_rank(b1) == 2)))),
        matches(let_stmt::make(b1, constant_buffer::make(expected_rank2), check::make(buffer_rank(b1) == 2))));
  }

  // Trailing dim with min=0, max=0, stride=0 but non-zero fold_factor must NOT be stripped as dim::broadcast().
  {
    slinky::dim folded_zero_dims[] = {{0, 0, 0, /*fold_factor=*/4}};
    auto folded_zero = raw_buffer::make(1, 0, folded_zero_dims);
    ASSERT_THAT(simplify(let_stmt::make(b0, constant_buffer::make(folded_zero), dummy_call({b0}, {}))),
        matches(let_stmt::make(b0, constant_buffer::make(folded_zero), dummy_call({b0}, {}))));
  }
}

TEST(simplify, slice_of_crop) {
  stmt body = dummy_call({}, {b3});

  // Slicing a different dimension lifts above crop_dim.
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 1, {0, 3}, slice_dim::make(b3, b1, 2, 0, body))),
      matches(slice_dim::make(b1, b0, 2, 0, crop_dim::make(b3, b1, 1, {0, 3}, body))));

  // Slicing in-bounds cropped dims drops those crop dims and lifts slice_buffer above the remaining crop_dim.
  ASSERT_THAT(
      simplify(crop_buffer::make(b1, b0, {{0, 3}, {0, 4}, {0, 5}}, slice_buffer::make(b3, b1, {{1}, {2}}, body))),
      matches(slice_buffer::make(b1, b0, {{1}, {2}}, crop_dim::make(b3, b1, 0, {0, 5}, body))));

  // Slicing a cropped dim at an out-of-bounds coordinate cannot lift past crop_dim.
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 1, {0, 3}, slice_dim::make(b3, b1, 1, 5, body))),
      matches(crop_dim::make(b1, b0, 1, {0, 3}, slice_dim::make(b3, b1, 1, 5, body))));

  // Test support for slice_dim.
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 1, {0, 3}, slice_dim::make(b3, b1, 1, 0, body))),
      matches(slice_dim::make(b3, b0, 1, 0, body)));

  // Test support for slice_buffer.
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 1, {0, 3}, slice_buffer::make(b3, b1, std::vector<expr>{{}, 0}, body))),
      matches(slice_dim::make(b3, b0, 1, 0, body)));

  // Test support for slicing multiple dimensions.
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 1, {0, 3}, slice_buffer::make(b3, b1, {{1}, {0}}, body))),
      matches(slice_buffer::make(b3, b0, {{1}, {0}}, body)));

  // Slice entries beyond the known source rank are broadcast and can be trimmed.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}},
                  slice_buffer::make(b1, b0, {y, z}, dummy_call({b1}, {})))),
      matches(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}},
          slice_dim::make(b1, b0, 0, y, dummy_call({b1}, {})))));

  // Slice of only broadcast dimensions is a no-op.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}},
                  slice_buffer::make(b1, b0, {expr(), z}, dummy_call({b1}, {})))),
      matches(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}}, dummy_call({b0}, {}))));

  // Slicing a sole-use non-trailing broadcast dim on allocate deletes that dim from the allocate.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}},
                  slice_dim::make(b1, b0, 0, y, dummy_call({b1}, {})))),
      matches(allocate::make(
          b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x), 1, expr()}}, dummy_call({b0}, {}))));

  // Slicing a non-trailing broadcast dim and a higher dynamic dim strips the broadcast dim from allocate
  // and keeps the dynamic slice (shifted down to dim 0).
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}},
                  slice_buffer::make(b1, b0, {y, z}, dummy_call({b1}, {})))),
      matches(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x), 1, expr()}},
          slice_dim::make(b1, b0, 0, z, dummy_call({b1}, {})))));
}

TEST(simplify, crop) {
  stmt body = dummy_call({}, {b2});

  ASSERT_THAT(simplify(crop_dim::make(b2, b0, 0, {buffer_min(b0, 0), x}, body)),
      matches(crop_dim::make(b2, b0, 0, {expr(), x}, body)));
  ASSERT_THAT(simplify(crop_dim::make(b2, b0, 0, {x, buffer_max(b0, 0)}, body)),
      matches(crop_dim::make(b2, b0, 0, {x, expr()}, body)));

  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 0, {x, y}, crop_dim::make(b2, b1, 0, {z, w}, body))),
      matches(crop_dim::make(b2, b0, 0, {max(x, z), min(y, w)}, body)));
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 0, {x, y}, crop_dim::make(b2, b1, 1, {z, w}, body))),
      matches(crop_buffer::make(b2, b0, {{x, y}, {z, w}}, body)));
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 0, {x, y}, crop_dim::make(b2, b1, 2, {z, w}, body))),
      matches(crop_buffer::make(b2, b0, {{x, y}, {}, {z, w}}, body)));
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 0, {x, y}, crop_dim::make(b2, b1, 2, {z, w}, body))),
      matches(crop_buffer::make(b2, b0, {{x, y}, {}, {z, w}}, body)));

  ASSERT_THAT(simplify(crop_buffer::make(b1, b0, {{x, y}}, crop_buffer::make(b2, b1, {{z, w}}, body))),
      matches(crop_dim::make(b2, b0, 0, {max(x, z), min(y, w)}, body)));
  ASSERT_THAT(simplify(crop_buffer::make(b1, b0, {{x, y}}, crop_buffer::make(b2, b1, {{z, w}, {u, v}}, body))),
      matches(crop_buffer::make(b2, b0, {{max(x, z), min(y, w)}, {u, v}}, body)));
  ASSERT_THAT(simplify(crop_buffer::make(b1, b0, {{z, w}, {u, v}}, crop_buffer::make(b2, b1, {{x, y}}, body))),
      matches(crop_buffer::make(b2, b0, {{max(z, x), min(w, y)}, {u, v}}, body)));
  ASSERT_THAT(
      simplify(crop_buffer::make(b1, b0, {{x, y}, {z, w}}, crop_buffer::make(b2, b1, {{}, {z, w}, {u, v}}, body))),
      matches(crop_buffer::make(b2, b0, {{x, y}, {z, w}, {u, v}}, body)));

  // The inner crop uses dimensions from the original buffer, and the crop bounds.
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 0, {x, y}, crop_dim::make(b2, b1, 1, buffer_bounds(b1, 1), body))),
      matches(crop_dim::make(b1, b0, 0, {x, y}, crop_buffer::make(b2, b0, {{x, y}, buffer_bounds(b1, 1)}, body))));

  // Nested crops of the same buffer.
  ASSERT_THAT(simplify(crop_dim::make(b1, b0, 0, {x, y}, crop_dim::make(b2, b0, 0, {x, y}, dummy_call({}, {b1, b2})))),
      matches(crop_dim::make(b1, b0, 0, {x, y}, dummy_call({}, {b1, b1}))));
  ASSERT_THAT(simplify(clone_buffer::make(b1, b0,
                  crop_buffer::make(b2, b1, {buffer_bounds(b0, 0)},
                      crop_dim::make(b3, b1, 0, {x, y}, crop_dim::make(b4, b2, 0, {x, y}, dummy_call({}, {b3, b4})))))),
      matches(crop_dim::make(b3, b0, 0, {x, y}, dummy_call({}, {b3, b3}))));

  ASSERT_THAT(simplify(block::make({
                  check::make(buffer_min(b0, 0) == 0),
                  crop_dim::make(b2, b0, 0,
                      {select(buffer_max(b0, 0) < 0, buffer_max(b0, 0) + 32, 0), buffer_max(b0, 0) + 31}, body),
              })),
      matches(block::make({
          check::make(buffer_min(b0, 0) == 0),
          crop_dim::make(b2, b0, 0, {select(buffer_max(b0, 0) < 0, buffer_max(b0, 0), -32) + 32, expr()}, body),
      })));

  // Bounds beyond the known source rank are broadcast and can be trimmed.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}},
                  crop_buffer::make(b1, b0, {{y, z}, {w, u}}, dummy_call({}, {b1})))),
      matches(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}},
          crop_dim::make(b1, b0, 0, {y, z}, dummy_call({}, {b1})))));

  // Crop of a dimension beyond the known rank is a no-op.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}},
                  crop_dim::make(b1, b0, 1, {y, z}, dummy_call({}, {b1})))),
      matches(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, x)}}, dummy_call({}, {b0}))));

  // Cropping a dimension known to be broadcast is a no-op.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}},
                  crop_dim::make(b1, b0, 0, {y, z}, dummy_call({}, {b1})))),
      matches(allocate::make(
          b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}}, dummy_call({}, {b0}))));

  // Cropping broadcast and non-broadcast dimensions only removes the broadcast crop.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}},
                  crop_buffer::make(b1, b0, {{y, z}, {w, u}}, dummy_call({}, {b1})))),
      matches(allocate::make(b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}},
          crop_dim::make(b1, b0, 1, {w, u}, dummy_call({}, {b1})))));
}

TEST(simplify, slice_dedup) {
  // Self-shadowing no-op truncate after slice_dim (as produced by make_buffer -> slice + make_truncate)
  // must drop the truncate without entering a cyclic self-substitution for the symbol.
  ASSERT_THAT(
      simplify(allocate::make(b0, memory_type::heap, 1, {{bounds(0, x), 1, expr()}, {bounds(0, y), x + 1, expr()}},
          slice_dim::make(b1, b0, 1, 0, transpose::make_truncate(b1, b1, 1, dummy_call({b1}, {}))))),
      matches(allocate::make(b0, memory_type::heap, 1, {{bounds(0, x), 1, expr()}, {bounds(0, y), x + 1, expr()}},
          slice_dim::make(b1, b0, 1, 0, dummy_call({b1}, {})))));

  // Identical nested slice_dim reuses the outer sliced buffer.
  ASSERT_THAT(simplify(slice_dim::make(b1, b0, 0, x, slice_dim::make(b2, b0, 0, x, dummy_call({}, {b1, b2})))),
      matches(slice_dim::make(b1, b0, 0, x, dummy_call({}, {b1, b1}))));

  // Self-shadowing nested slices slice subsequent dimensions and must NOT be deduplicated.
  {
    stmt s = slice_dim::make(b0, b0, 0, x, slice_dim::make(b0, b0, 0, x, dummy_call({b0}, {})));
    ASSERT_THAT(simplify(s), matches(s));
  }
  {
    stmt s = slice_buffer::make(b0, b0, {x, y}, slice_buffer::make(b0, b0, {x, y}, dummy_call({b0}, {})));
    ASSERT_THAT(simplify(s), matches(s));
  }
}

TEST(simplify, make_buffer) {
  stmt body = dummy_call({}, {b1});
  auto make_slice = [body](var sym, var src, std::vector<expr> at, std::vector<dim_expr> dims) {
    for (int i = static_cast<int>(at.size()) - 1; i >= 0; --i) {
      if (at[i].defined()) {
        dims.erase(dims.begin() + i);
      }
    }
    return make_buffer::make(sym, buffer_at(src, at), buffer_elem_size(src), dims, body);
  };

  auto make_crop = [body](var sym, var src, std::vector<expr> at, std::vector<interval_expr> bounds,
                       std::vector<dim_expr> dims) {
    for (int d = 0; d < static_cast<int>(bounds.size()); ++d) {
      if (bounds[d].min.defined()) dims[d].bounds.min = bounds[d].min;
      if (bounds[d].max.defined()) dims[d].bounds.max = bounds[d].max;
    }
    return make_buffer::make(sym, buffer_at(src, at), buffer_elem_size(src), dims, body);
  };

  // Slices
  ASSERT_THAT(simplify(make_slice(b1, b0, {}, buffer_dims(b0, 0))), matches(transpose::make_truncate(b1, b0, 0, body)));
  ASSERT_THAT(simplify(make_slice(b1, b0, {}, buffer_dims(b0, 1))), matches(transpose::make_truncate(b1, b0, 1, body)));
  ASSERT_THAT(simplify(make_slice(b1, b0, {}, buffer_dims(b0, 3))), matches(transpose::make_truncate(b1, b0, 3, body)));
  ASSERT_THAT(simplify(make_slice(b1, b0, {x}, buffer_dims(b0, 1))),
      matches(slice_dim::make(b1, b0, 0, x, transpose::make_truncate(b1, b1, 0, body))));
  ASSERT_THAT(simplify(make_slice(b1, b0, {x}, buffer_dims(b0, 2))),
      matches(slice_dim::make(b1, b0, 0, x, transpose::make_truncate(b1, b1, 1, body))));
  ASSERT_THAT(simplify(make_slice(b1, b0, {x, y}, buffer_dims(b0, 2))),
      matches(slice_buffer::make(b1, b0, {x, y}, transpose::make_truncate(b1, b1, 0, body))));
  ASSERT_THAT(simplify(make_slice(b1, b0, {expr(), y}, buffer_dims(b0, 2))),
      matches(slice_dim::make(b1, b0, 1, y, transpose::make_truncate(b1, b1, 1, body))));
  ASSERT_THAT(simplify(make_slice(b1, b0, {expr(), y}, buffer_dims(b0, 3))),
      matches(slice_dim::make(b1, b0, 1, y, transpose::make_truncate(b1, b1, 2, body))));

  // Not slices
  ASSERT_THAT(
      simplify(make_slice(b1, b0, {}, buffer_dims(b1, 1))), matches(make_slice(b1, b0, {}, buffer_dims(b1, 1))));
  ASSERT_THAT(simplify(make_crop(b1, b0, {}, {buffer_bounds(b0, 0)}, buffer_dims(b1, 1))),
      matches(make_crop(b1, b0, {}, {buffer_bounds(b0, 0)}, buffer_dims(b1, 1))));

  // Crops
  ASSERT_THAT(
      simplify(make_crop(b1, b0, {}, {}, buffer_dims(b0, 0))), matches(transpose::make_truncate(b1, b0, 0, body)));
  ASSERT_THAT(
      simplify(make_crop(b1, b0, {}, {}, buffer_dims(b0, 1))), matches(transpose::make_truncate(b1, b0, 1, body)));
  ASSERT_THAT(simplify(make_crop(b1, b0, {x}, {{x, y}}, buffer_dims(b0, 1))),
      matches(crop_dim::make(b1, b0, 0, {x, y}, transpose::make_truncate(b1, b1, 1, body))));
  ASSERT_THAT(simplify(make_crop(b1, b0, {x}, {{x, y}}, buffer_dims(b0, 2))),
      matches(crop_dim::make(b1, b0, 0, {x, y}, transpose::make_truncate(b1, b1, 2, body))));
  ASSERT_THAT(simplify(make_crop(b1, b0, {x, z}, {{x, y}, {z, w}}, buffer_dims(b0, 2))),
      matches(crop_buffer::make(b1, b0, {{x, y}, {z, w}}, transpose::make_truncate(b1, b1, 2, body))));
  ASSERT_THAT(simplify(make_crop(b1, b0, {expr(), z}, {{expr(), expr()}, {z, w}}, buffer_dims(b0, 2))),
      matches(crop_dim::make(b1, b0, 1, {z, w}, transpose::make_truncate(b1, b1, 2, body))));
  ASSERT_THAT(simplify(make_crop(b1, b0, {expr(), z}, {{expr(), expr()}, {z, w}}, buffer_dims(b0, 3))),
      matches(crop_dim::make(b1, b0, 1, {z, w}, transpose::make_truncate(b1, b1, 3, body))));
  ASSERT_THAT(simplify(make_crop(b1, b0, {expr(), z}, {{expr(), expr()}, {z, w}}, buffer_dims(b0, 3))),
      matches(crop_dim::make(b1, b0, 1, {z, w}, transpose::make_truncate(b1, b1, 3, body))));

  // Not crops
  ASSERT_THAT(simplify(make_crop(b1, b0, {}, {{x, y}}, buffer_dims(b0, 1))),
      matches(make_crop(b1, b0, {}, {{x, y}}, buffer_dims(b0, 1))));
  ASSERT_THAT(simplify(make_crop(b1, b0, {y}, {{x, y}}, buffer_dims(b0, 1))),
      matches(make_crop(b1, b0, {y}, {{x, y}}, buffer_dims(b0, 1))));

  // Transpose
  ASSERT_THAT(simplify(make_buffer::make(b1, buffer_at(b0), buffer_elem_size(b0), {buffer_dim(b0, 2)}, body)),
      matches(transpose::make(b1, b0, std::vector<int>{2}, body)));
  ASSERT_THAT(simplify(make_buffer::make(
                  b1, buffer_at(b0), buffer_elem_size(b0), {buffer_dim(b0, 0), buffer_dim(b0, 2)}, body)),
      matches(transpose::make(b1, b0, std::vector<int>{0, 2}, body)));

  ASSERT_THAT(simplify(make_buffer::make(b1, buffer_at(b0), buffer_elem_size(b0),
                  {buffer_dim(b0, 0), dim::broadcast(), buffer_dim(b0, 2)}, body)),
      matches(transpose::make(b1, b0, std::vector<int>{0, transpose::new_dim, 2}, body)));

  ASSERT_THAT(
      simplify(allocate::make(b0, memory_type::heap, 4, {{{0, 10}, {}, {}}, {{0, 20}, {}, {}}, {{0, 30}, {}, {}}},
          make_buffer::make(b1, buffer_at(b0), buffer_elem_size(b0),
              {{{0, 10}, buffer_stride(b0, 0), {}}, {{0, 20}, buffer_stride(b0, 1), {}}}, dummy_call({}, {b0, b1})))),
      matches(allocate::make(b0, memory_type::heap, 4, {{{0, 10}, {}, {}}, {{0, 20}, {}, {}}, {{0, 30}, {}, {}}},
          transpose::make(b1, b0, std::vector<int>{0, 1}, dummy_call({}, {b0, b1})))));

  // Truncating a constant buffer whose dims are all trailing broadcasts collapses to a rank-0 constant buffer.
  const dim const_dims[] = {dim::broadcast(), dim::broadcast()};
  auto const_buffer = slinky::raw_buffer::make(/*rank=*/2, /*elem_size=*/1, const_dims);
  std::memset(const_buffer->base, 0, 1);
  auto expected_rank0 = slinky::raw_buffer::make(/*rank=*/0, /*elem_size=*/1, nullptr);
  std::memset(expected_rank0->base, 0, 1);
  ASSERT_THAT(simplify(let_stmt::make(b0, constant_buffer::make(const_buffer),
                  make_buffer::make(b1, buffer_at(b0, 0, 0), 1, std::vector<dim_expr>{}, body))),
      matches(let_stmt::make(b0, constant_buffer::make(expected_rank0), dummy_call({}, {b0}))));

  // The same buffer
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 4, {{{0, 255}, {}, {}}, {{0, 0}, {}, {}}},
                  make_buffer::make(b1, buffer_at(b0), buffer_elem_size(b0), {buffer_dim(b0, 0), buffer_dim(b0, 1)},
                      dummy_call({}, {b1})))),
      matches(allocate::make(b0, memory_type::heap, 4, {{{0, 255}, {}, {}}, {{0, 0}, {}, {}}}, dummy_call({}, {b0}))));
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 4, {{{0, 255}, {}, {}}, {{0, 0}, {}, {}}},
                  make_buffer::make(b1, buffer_at(b0), buffer_elem_size(b0), {buffer_dim(b0, 0), buffer_dim(b0, 1)},
                      dummy_call({}, {b1})))),
      matches(allocate::make(b0, memory_type::heap, 4, {{{0, 255}, {}, {}}, {{0, 0}, {}, {}}}, dummy_call({}, {b0}))));

  // Dims with min=max=0 but different strides (explicit 0 vs auto_stride) must not be canonicalized to the same dim.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 4, {{{0, 0}, 0}, {{0, 0}, {}}},
                  make_buffer::make(b1, buffer_at(b0), buffer_elem_size(b0),
                      {{{0, 0}, buffer_stride(b0, 1), {}}, {{0, 0}, buffer_stride(b0, 0)}}, dummy_call({}, {b1})))),
      matches(allocate::make(b0, memory_type::heap, 4, {{{0, 0}, 0}, {{0, 0}, {}}},
          transpose::make(b1, b0, std::vector<int>{1}, dummy_call({}, {b1})))));
}

TEST(simplify, nested_make_buffers_without_base) {
  // Nested make_buffers without a base are substituted, including when they shadow each other. The uses of b1 after the
  // make_buffers refer to the outer b1, not the declarations.
  stmt nested = make_buffer::make(b1, expr(), expr(), {{{0, 10}, {}, {}}},
      make_buffer::make(b2, expr(), expr(), {{{0, buffer_max(b1, 0) + 1}, {}, {}}},
          make_buffer::make(b1, expr(), expr(), {{{0, buffer_max(b2, 0) + 1}, {}, {}}},
              make_buffer::make(b3, expr(), expr(), {{{0, 20}, {}, {}}}, check::make(x == buffer_max(b1, 0))))));
  ASSERT_THAT(simplify(block::make({nested, check::make(y == buffer_max(b1, 0))})),
      matches(block::make({check::make(x == 12), check::make(y == buffer_max(b1, 0))})));
}

TEST(simplify, transpose) {
  ASSERT_THAT(simplify(transpose::make(b1, b0, std::vector<int>{2, 1, 0},
                  transpose::make(b2, b1, std::vector<int>{2, 1, 0}, dummy_call({}, {b2})))),
      matches(transpose::make(b2, b0, std::vector<int>{0, 1, 2}, dummy_call({}, {b2}))));
  ASSERT_THAT(simplify(transpose::make(b1, b0, std::vector<int>{3, 2, 1},
                  transpose::make(b2, b1, std::vector<int>{1, 0}, dummy_call({}, {b2})))),
      matches(transpose::make(b2, b0, std::vector<int>{2, 3}, dummy_call({}, {b2}))));

  ASSERT_THAT(simplify(transpose::make(b1, b0, std::vector<int>{2, 3},
                  transpose::make(b2, b1, std::vector<int>{0, transpose::new_dim, 1},
                      check::make(buffer_min(b2, 2) == buffer_min(b0, 3))))),
      matches(transpose::make(
          b2, b0, std::vector<int>{2, transpose::new_dim, 3}, check::make(buffer_min(b2, 2) == buffer_min(b0, 3)))));

  // Make sure that an intermediate transpose that drops dimensions is not skipped.
  ASSERT_THAT(simplify(transpose::make(b1, b0, std::vector<int>{2, 1, 0},
                  transpose::make(b2, b1, std::vector<int>{},
                      transpose::make(b3, b2, std::vector<int>{0, 1}, dummy_call({}, {b3}))))),
      matches(transpose::make(b3, b0, std::vector<int>{transpose::new_dim, transpose::new_dim}, dummy_call({}, {b3}))));

  ASSERT_THAT(
      simplify(crop_buffer::make(b1, b0, {{x, y}, {z, w}}, transpose::make_truncate(b2, b1, 3, dummy_call({}, {b2})))),
      matches(crop_buffer::make(b1, b0, {{x, y}, {z, w}}, transpose::make_truncate(b2, b1, 3, dummy_call({}, {b2})))));

  ASSERT_THAT(simplify(crop_buffer::make(b1, b0, {{x, y}, {z, w}},
                  transpose::make(b2, b1, std::vector<int>{1, 0}, check::make(buffer_max(b2, 0) <= w)))),
      matches(stmt()));
  ASSERT_THAT(simplify(crop_buffer::make(b1, b0, {{x, y}, {z, w}},
                  transpose::make(b2, b1, std::vector<int>{1, 0}, check::make(buffer_max(b2, 1) <= w)))),
      matches(crop_buffer::make(b1, b0, {{x, y}, {z, w}},
          transpose::make(b2, b1, std::vector<int>{1, 0}, check::make(buffer_max(b2, 1) <= w)))));

  // Outer dim index exceeds the inner transpose's dims size; out-of-bounds dims become new_dim.
  ASSERT_THAT(simplify(transpose::make(b1, b0, std::vector<int>{1, 0},
                  transpose::make(b2, b1, std::vector<int>{0, 2, 1}, dummy_call({}, {b2})))),
      matches(transpose::make(b2, b0, std::vector<int>{1, transpose::new_dim, 0}, dummy_call({}, {b2}))));

  // A new_dim where the src dimension is provably a broadcast can use the src dimension instead, which makes this
  // transpose a no-op.
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::heap, 4, {{{0, 10}, {}, {}}, {{0, 0}, 0, {}}, {{0, 30}, {}, {}}},
                  transpose::make(b1, b0, std::vector<int>{0, transpose::new_dim, 2}, dummy_call({}, {b1})))),
      matches(allocate::make(
          b0, memory_type::heap, 4, {{{0, 10}, {}, {}}, {{0, 0}, 0, {}}, {{0, 30}, {}, {}}}, dummy_call({}, {b0}))));

  // The same, but the new_dim is the last dimension, so the transpose is a no-op instead of a truncate. The allocate
  // then drops the trailing broadcast dimension it no longer needs.
  ASSERT_THAT(
      simplify(allocate::make(b0, memory_type::heap, 4, std::vector<dim_expr>{{{0, 10}, {}, {}}, {{0, 0}, 0, {}}},
          transpose::make(b1, b0, std::vector<int>{0, transpose::new_dim}, dummy_call({}, {b1})))),
      matches(
          allocate::make(b0, memory_type::heap, 4, std::vector<dim_expr>{{{0, 10}, {}, {}}}, dummy_call({}, {b0}))));

  // The src dimension is not provably a broadcast, so the new_dim must be kept.
  ASSERT_THAT(
      simplify(allocate::make(b0, memory_type::heap, 4, {{{0, 10}, {}, {}}, {{0, 20}, {}, {}}, {{0, 30}, {}, {}}},
          transpose::make(b1, b0, std::vector<int>{0, transpose::new_dim, 2}, dummy_call({}, {b1})))),
      matches(allocate::make(b0, memory_type::heap, 4, {{{0, 10}, {}, {}}, {{0, 20}, {}, {}}, {{0, 30}, {}, {}}},
          transpose::make(b1, b0, std::vector<int>{0, transpose::new_dim, 2}, dummy_call({}, {b1})))));

  // Transposes that put trailing broadcasts at the end of the buffer should be dropped.
  ASSERT_THAT(simplify(block::make({check::make(buffer_rank(b0) == 2),
                  transpose::make(b1, b0, std::vector<int>{1, 4, 0, 3, 2}, dummy_call({}, {b1}))})),
      matches(block::make({check::make(buffer_rank(b0) == 2),
          transpose::make(b1, b0, std::vector<int>{1, 4, 0}, dummy_call({}, {b1}))})));

  // We want to say that we don't allow shadowing in the simplifier. However, the simplifier does generate self-shadowed
  // transposes. This test case covers an issue where such self-shadowed transposes produced an infinite loop.
  ASSERT_THAT(simplify(transpose::make(
                  b0, b0, std::vector<int>{}, transpose::make(b0, b0, std::vector<int>{}, dummy_call({}, {b0})))),
      matches(transpose::make(
          b0, b0, std::vector<int>{}, transpose::make(b0, b0, std::vector<int>{}, dummy_call({}, {b0})))));
}

TEST(simplify, knowledge) {
  ASSERT_THAT(simplify(select(expr(x) < y, min(x, y), z)), matches(select(expr(x) < y, x, z)));
  ASSERT_THAT(simplify(select(expr(x) < y, max(x, y), z)), matches(select(expr(x) < y, y, z)));
  ASSERT_THAT(simplify(select(expr(x) < y, z, min(x, y))), matches(select(expr(x) < y, z, y)));
  ASSERT_THAT(simplify(select(expr(x) < y, z, max(x, y))), matches(select(expr(x) < y, z, x)));
  ASSERT_THAT(simplify(select(expr(x) <= y, min(x, y), z)), matches(select(expr(x) <= y, x, z)));
  ASSERT_THAT(simplify(select(expr(x) <= y, max(x, y), z)), matches(select(expr(x) <= y, y, z)));
  ASSERT_THAT(simplify(select(expr(x) <= y, z, min(x, y))), matches(select(expr(x) <= y, z, y)));
  ASSERT_THAT(simplify(select(expr(x) <= y, z, max(x, y))), matches(select(expr(x) <= y, z, x)));

  ASSERT_THAT(simplify(select(expr(x) == y, z, select(expr(x) == y, 2, w))), matches(select(expr(x) == y, z, w)));

  ASSERT_THAT(simplify(select(x <= 1, y, min(x, 1))), matches(select(x <= 1, y, 1)));
  ASSERT_THAT(simplify(select(x > 0 && x < 4, max(x, 1), y)), matches(select(x > 0 && x < 4, x, y)));

  ASSERT_THAT(simplify(select(x < 5, y, abs(x))), matches(select(x < 5, y, x)));
  ASSERT_THAT(simplify(select(x < -3, abs(x), y)), matches(select(x < -3, -x, y)));

  ASSERT_THAT(simplify(let::make(x, (y / 8) * 8, (x / 8) * 8)), matches(let::make(x, (y / 8) * 8, x)));
  ASSERT_THAT(simplify(let::make(x, (y / 8) * 8, (x / 8) * 16)), matches(let::make(x, (y / 8) * 8, x * 2)));
  ASSERT_THAT(simplify(let::make(x, (y / 8) * 8, (x / 8) * 4)), matches(let::make(x, (y / 8) * 8, x / 2)));
  ASSERT_THAT(simplify(let::make(x, (y / 8) * 8, (x / 4) * 4)), matches(let::make(x, (y / 8) * 8, x)));
  ASSERT_THAT(simplify(let::make(x, (y / 8) * 8, (x / 16) * 16)), matches(let::make(x, (y / 8) * 8, (x / 16) * 16)));
  ASSERT_THAT(simplify(let::make(x, (y / 8) * 8, (x / 3) * 3)), matches(let::make(x, (y / 8) * 8, (x / 3) * 3)));

  ASSERT_THAT(simplify(block::make({check::make(x % 8 == 0), check::make((x / 8) * 8 == x)})),
      matches(check::make(x % 8 == 0)));
  ASSERT_THAT(simplify(block::make({check::make(x % 2 == 0), check::make(x % 3 == 0), check::make(x % 6 == 0)})),
      matches(block::make({check::make(x % 2 == 0), check::make(x % 3 == 0)})));
  ASSERT_THAT(simplify(let::make(x, y % 2 == 0, x && y % 2 == 1)), matches(false));

  ASSERT_THAT(simplify(block::make({check::make(x % 2 == 0), check::make((x / 2) * 2 == x)})),
      matches(check::make(x % 2 == 0)));
  ASSERT_THAT(simplify(block::make({check::make(x % 2 == 1), check::make((x / 2) * 2 != x)})),
      matches(check::make(x % 2 == 1)));
  ASSERT_THAT(simplify(block::make({check::make(x % 6 == 4), check::make((x / 2) * 2 == x)})),
      matches(check::make(x % 6 == 4)));
  ASSERT_THAT(simplify(block::make({check::make(x % 6 == 3), check::make((x / 2) * 2 != x)})),
      matches(check::make(x % 6 == 3)));

  ASSERT_THAT(
      simplify(block::make({check::make(3 <= min(x, y)), check::make(3 <= x)})), matches(check::make(3 <= min(x, y))));
  ASSERT_THAT(simplify(block::make({check::make(3 <= max(x, y)), check::make(3 <= x)})),
      matches(block::make({check::make(3 <= max(x, y)), check::make(3 <= x)})));
  ASSERT_THAT(
      simplify(block::make({check::make(3 < min(x, y)), check::make(3 < x)})), matches(check::make(3 < min(x, y))));
  ASSERT_THAT(simplify(block::make({check::make(3 < max(x, y)), check::make(3 < x)})),
      matches(block::make({check::make(3 < max(x, y)), check::make(3 < x)})));

  ASSERT_THAT(
      simplify(block::make({check::make(max(x, y) <= 4), check::make(x <= 4)})), matches(check::make(max(x, y) <= 4)));
  ASSERT_THAT(simplify(block::make({check::make(min(x, y) <= 4), check::make(x <= 4)})),
      matches(block::make({check::make(min(x, y) <= 4), check::make(x <= 4)})));
  ASSERT_THAT(
      simplify(block::make({check::make(max(x, y) < 4), check::make(x < 4)})), matches(check::make(max(x, y) < 4)));
  ASSERT_THAT(simplify(block::make({check::make(min(x, y) < 4), check::make(x < 4)})),
      matches(block::make({check::make(min(x, y) < 4), check::make(x < 4)})));

  ASSERT_THAT(simplify(block::make({check::make(x == 3), check::make(x == 3)})), matches(check::make(x == 3)));
  ASSERT_THAT(simplify(block::make({check::make(x < 3), check::make(x < 4)})), matches(check::make(x < 3)));
  ASSERT_THAT(simplify(block::make({
                  check::make(buffer_min(b0, 0) == 0),
                  check::make(buffer_max(b0, 1) == 10),
                  check::make(buffer_min(b0, 2) == x + 1),
                  crop_buffer::make(b1, b0, {{0, 1}, {0, 20}, {x, 3}}, dummy_call({}, {b1})),
              })),
      matches(block::make({
          check::make(buffer_min(b0, 0) == 0),
          check::make(buffer_max(b0, 1) == 10),
          check::make(buffer_min(b0, 2) == x + 1),
          crop_buffer::make(b1, b0, {{expr(), 1}, {0, expr()}, {expr(), 3}}, dummy_call({}, {b1})),
      })));

  ASSERT_THAT(simplify(let_stmt::make(x, max((buffer_max(b1, 0) + 1) * (buffer_max(b1, 1) + 1), 10) / 10,
                  make_buffer::make(b0, expr(), expr(), {{{0, max(abs(x), 1) - 1}}},
                      check::make(buffer_max(b0, 0) <= ((buffer_max(b0, 0) + 16) / 16) * 16 - 1)))),
      matches(stmt()));

  ASSERT_THAT(simplify(let::make(x, clamp(y, 0, 10), select(x <= 0, x, 0))), matches(0));

  expr huge_select = 1;
  for (int i = 0; i < 100; ++i) {
    switch (i % 4) {
    case 0: huge_select = select(var(i) < i, huge_select, i); break;
    case 1: huge_select = select(var(i) <= i, huge_select, i); break;
    case 2: huge_select = select(var(i) == i, huge_select, i); break;
    case 3: huge_select = select(var(i) != i, huge_select, i); break;
    }
  }
  simplify(huge_select);
}

TEST(simplify, buffer_at) {
  ASSERT_THAT(simplify(allocate::make(b0, memory_type::automatic, 1, {dim::broadcast(), {{0, 10}, 1}},
                  check::make(buffer_at(b0, 2, 3, 4)))),
      matches(allocate::make(
          b0, memory_type::automatic, 1, {dim::broadcast(), {{0, 10}, 1}}, check::make(buffer_at(b0, expr(), 3)))));
  ASSERT_THAT(
      simplify(allocate::make(b0, memory_type::automatic, 1, {{{0, 10}, 1}}, check::make(buffer_at(b0, 2, 3, 4)))),
      matches(allocate::make(b0, memory_type::automatic, 1, {{{0, 10}, 1}}, check::make(buffer_at(b0, 2)))));
}

TEST(simplify, bounds_of) {
  // Test bounds_of by testing expressions of up to two operands, and setting the
  // bounds of the two operands to all possible cases of overlap. This approach
  // to testing should be great at finding cases where bounds are incorrectly tight,
  // but this test doesn't cover regressions that relax the bounds produced.
  int scale = 3;
  expr exprs[] = {
      x + y,
      x - y,
      x * y,
      x / y,
      x % y,
      slinky::min(x, y),
      slinky::max(x, y),
      x < y,
      x <= y,
      x == y,
      x != y,
      !(x < y),
      x < y && x != y,
      x < y || x == y,
      abs(x),
  };

  for (const expr& e : exprs) {
    for (int x_min_sign : {-2, -1, 0, 1, 2}) {
      for (int x_max_sign : {-2, -1, 0, 1, 2}) {
        if (x_max_sign < x_min_sign) continue;
        int x_min = x_min_sign * scale;
        int x_max = x_max_sign * scale;
        for (int y_min_sign : {-2, -1, 0, 1, 2}) {
          for (int y_max_sign : {-2, -1, 0, 1, 2}) {
            if (y_max_sign < y_min_sign) continue;
            int y_min = y_min_sign * scale;
            int y_max = y_max_sign * scale;

            symbol_map<interval_expr> bounds;
            bounds[x] = slinky::bounds(x_min, x_max);
            bounds[y] = slinky::bounds(y_min, y_max);

            interval_expr bounds_e = bounds_of(e, bounds);

            // These bounds should be fully simplified (constants in this case).
            ASSERT_TRUE(as_constant(bounds_e.min));
            ASSERT_TRUE(as_constant(bounds_e.max));

            eval_context ctx;
            for (int y_val = y_min; y_val <= y_max; ++y_val) {
              for (int x_val = x_min; x_val <= x_max; ++x_val) {
                ctx[x] = x_val;
                ctx[y] = y_val;

                index_t result = evaluate(e, ctx);
                index_t min = evaluate(bounds_e.min);
                index_t max = evaluate(bounds_e.max);

                if (result < min || result > max) {
                  std::cerr << "bounds_of failure: " << e << " -> " << bounds_e << std::endl;
                  std::cerr << result << " not in [" << min << ", " << max << "]" << std::endl;
                  std::cerr << "ctx: " << std::endl;
                  dump_context_for_expr(std::cerr, ctx, e, &symbols);
                  std::cerr << std::endl;
                  std::cerr << "bounds: " << std::endl;
                  dump_symbol_map(std::cerr, bounds);
                  std::cerr << std::endl;
                  std::abort();
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST(constant_lower_bound, basic) {
  ASSERT_THAT(constant_lower_bound(min(x, 0)), matches(min(x, 0)));
  ASSERT_THAT(constant_lower_bound(max(x, 0)), matches(0));
  ASSERT_THAT(constant_lower_bound(!min(x, 0)), matches(0));
  ASSERT_THAT(constant_lower_bound(!min(x, -1)), matches(0));
  ASSERT_THAT(constant_lower_bound(!max(x, 0)), matches(0));
  ASSERT_THAT(constant_lower_bound(min(x, 0) < 0), matches(0));
  ASSERT_THAT(constant_lower_bound(min(x, 0) * 256 < 0), matches(0));
  ASSERT_THAT(constant_lower_bound(max(x, 0) < 0), matches(0));
  ASSERT_THAT(constant_lower_bound(max(x, 0) * 256 < 0), matches(0));
  ASSERT_THAT(constant_lower_bound(x % 4), matches(0));
  ASSERT_THAT(constant_lower_bound(abs(x)), matches(0));
  ASSERT_THAT(constant_lower_bound(abs(min(x, -5))), matches(5));
  ASSERT_THAT(constant_lower_bound(min(1, max(x, 1))), matches(1));
  ASSERT_THAT(constant_lower_bound(clamp(x, -2, 3)), matches(-2));
  ASSERT_THAT(constant_lower_bound((max(x, 0) + 1) * (max(y, 0) + 1)), matches(1));
  ASSERT_THAT(constant_lower_bound(clamp(x, 1, 3) * clamp(y, 2, 5)), matches(2));
  ASSERT_THAT(constant_lower_bound(max(x, 0) * min(y, 0)), matches(max(x, 0) * min(y, 0)));

  ASSERT_THAT(constant_lower_bound(x || false), matches(false));
  ASSERT_THAT(constant_lower_bound(false || x), matches(false));
  ASSERT_THAT(constant_lower_bound(x || true), matches(true));
  ASSERT_THAT(constant_lower_bound(true || x), matches(true));
  ASSERT_THAT(constant_lower_bound(x && false), matches(false));
  ASSERT_THAT(constant_lower_bound(false && x), matches(false));
  ASSERT_THAT(constant_lower_bound(x && true), matches(false));
  ASSERT_THAT(constant_lower_bound(true && x), matches(false));
}

TEST(constant_upper_bound, basic) {
  ASSERT_THAT(constant_upper_bound(min(x, 4)), matches(4));
  ASSERT_THAT(constant_upper_bound(max(x, 4)), matches(max(x, 4)));
  ASSERT_THAT(constant_upper_bound(!min(x, 0)), matches(1));
  ASSERT_THAT(constant_upper_bound(!min(x, -1)), matches(0));
  ASSERT_THAT(constant_upper_bound(!max(x, 0)), matches(1));
  ASSERT_THAT(constant_upper_bound(!max(x, 1)), matches(0));
  ASSERT_THAT(constant_upper_bound(x - min(y, 4)), matches(x - min(y, 4)));
  ASSERT_THAT(constant_upper_bound(x - max(y, 4)), matches(x - 4));
  ASSERT_THAT(constant_upper_bound(x * 3), matches(x * 3));
  ASSERT_THAT(constant_upper_bound(min(x, 4) * 2), matches(8));
  ASSERT_THAT(constant_upper_bound(min(x, 4) * -2), matches(min(x, 4) * -2));
  ASSERT_THAT(constant_upper_bound(max(x, 4) * -2), matches(-8));
  ASSERT_THAT(constant_upper_bound(min(x, 4) / 2), matches(2));
  ASSERT_THAT(constant_upper_bound(max(x, 4) / 2), matches(max(x, 4) / 2));
  ASSERT_THAT(constant_upper_bound(min(x, 4) / -2), matches(min(x, 4) / -2));
  ASSERT_THAT(constant_upper_bound(max(x, 4) / -2), matches(-2));
  ASSERT_THAT(constant_upper_bound(select(x, 3, 1)), matches(3));
  ASSERT_THAT(constant_upper_bound(x % 4), matches(3));
  ASSERT_THAT(constant_upper_bound(clamp(x, -2, 3)), matches(3));
  ASSERT_THAT(constant_upper_bound(max(x, 0) * max(y, 0)), matches(max(x, 0) * max(y, 0)));
  ASSERT_THAT(constant_upper_bound(max(x, 0) * min(y, 0)), matches(0));
  ASSERT_THAT(constant_upper_bound(max(x, 0) * min(y, 4)), matches(max(x, 0) * 4));
  ASSERT_THAT(constant_upper_bound(clamp(x, -3, 2) * clamp(y, -5, 1)), matches(15));
  ASSERT_THAT(constant_upper_bound(min(x, 10) / max(y, 1)), matches(10));
  ASSERT_THAT(constant_upper_bound(clamp(x, 0, 3) % y), matches(3));

  ASSERT_THAT(constant_upper_bound(min(x, 0) < 0), matches(1));
  ASSERT_THAT(constant_upper_bound(min(x, 0) * 256 < 0), matches(1));
  ASSERT_THAT(constant_upper_bound(max(x, 0) < 0), matches(0));
  ASSERT_THAT(constant_upper_bound(max(x, 0) * 256 < 0), matches(0));

  ASSERT_THAT(constant_upper_bound(x || false), matches(true));
  ASSERT_THAT(constant_upper_bound(false || x), matches(true));
  ASSERT_THAT(constant_upper_bound(x || true), matches(true));
  ASSERT_THAT(constant_upper_bound(true || x), matches(true));
  ASSERT_THAT(constant_upper_bound(x && false), matches(false));
  ASSERT_THAT(constant_upper_bound(false && x), matches(false));
  ASSERT_THAT(constant_upper_bound(x && true), matches(true));
  ASSERT_THAT(constant_upper_bound(true && x), matches(true));
}

TEST(evaluate_constant_lower_bound, basic) {
  ASSERT_EQ(evaluate_constant_lower_bound(min(x, 0) < 0), 0);
  ASSERT_EQ(evaluate_constant_lower_bound(min(x, 0) * 256 < 0), 0);
  ASSERT_EQ(evaluate_constant_lower_bound(max(x, 0) < 0), 0);
  ASSERT_EQ(evaluate_constant_lower_bound(max(x, 0) * 256 < 0), 0);
  ASSERT_EQ(evaluate_constant_lower_bound(x % 4), 0);
  ASSERT_EQ(evaluate_constant_lower_bound(abs(x)), 0);
  ASSERT_EQ(evaluate_constant_lower_bound(abs(min(x, -5))), 5);
  ASSERT_EQ(evaluate_constant_lower_bound(min(1, max(x, 1))), 1);
  ASSERT_EQ(evaluate_constant_lower_bound(clamp(x, -2, 3)), -2);
  ASSERT_EQ(evaluate_constant_lower_bound(clamp(x, -3, 2) * clamp(y, -5, 1)), -10);
  ASSERT_EQ(evaluate_constant_lower_bound(clamp(x, -10, 10) / y), -10);
  ASSERT_EQ(evaluate_constant_lower_bound(min(x, 10) / max(y, 1)), std::nullopt);
  ASSERT_EQ(evaluate_constant_lower_bound(max(x, 0) / max(y, 1)), 0);
  ASSERT_EQ(evaluate_constant_lower_bound(clamp(x, 5, 10) / clamp(y, 1, 2)), 2);
  ASSERT_EQ(evaluate_constant_lower_bound(clamp(x, 5, 10) / clamp(y, -2, -1)), -10);

  ASSERT_EQ(evaluate_constant_lower_bound(x || false), false);
  ASSERT_EQ(evaluate_constant_lower_bound(false || x), false);
  ASSERT_EQ(evaluate_constant_lower_bound(x || true), true);
  ASSERT_EQ(evaluate_constant_lower_bound(true || x), true);
  ASSERT_EQ(evaluate_constant_lower_bound(x && false), false);
  ASSERT_EQ(evaluate_constant_lower_bound(false && x), false);
  ASSERT_EQ(evaluate_constant_lower_bound(x && true), false);
  ASSERT_EQ(evaluate_constant_lower_bound(true && x), false);
}

TEST(evaluate_constant_upper_bound, basic) {
  ASSERT_EQ(evaluate_constant_upper_bound(min(x, 4)), 4);
  ASSERT_EQ(evaluate_constant_upper_bound(max(x, 4)), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(x - min(y, 4)), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(x - max(y, 4)), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(x * 3), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(min(x, 4) * 2), 8);
  ASSERT_EQ(evaluate_constant_upper_bound(min(x, 4) * -2), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(max(x, 4) * -2), -8);
  ASSERT_EQ(evaluate_constant_upper_bound(min(x, 4) / 2), 2);
  ASSERT_EQ(evaluate_constant_upper_bound(max(x, 4) / 2), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(min(x, 4) / -2), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(max(x, 4) / -2), -2);
  ASSERT_EQ(evaluate_constant_upper_bound(select(x, 3, 1)), 3);
  ASSERT_EQ(evaluate_constant_upper_bound(x % 4), 3);
  ASSERT_EQ(evaluate_constant_upper_bound(clamp(x, -2, 3)), 3);
  ASSERT_EQ(evaluate_constant_upper_bound(max(x, 0) * min(y, 0)), 0);
  ASSERT_EQ(evaluate_constant_upper_bound(clamp(x, -3, 2) * clamp(y, -5, 1)), 15);
  ASSERT_EQ(evaluate_constant_upper_bound(clamp(x, -10, 10) / y), 10);
  ASSERT_EQ(evaluate_constant_upper_bound(clamp(x, -10, 10) / max(y, 0)), 10);
  ASSERT_EQ(evaluate_constant_upper_bound(clamp(x, 0, 3) % y), 3);
  ASSERT_EQ(evaluate_constant_upper_bound(abs(clamp(x, -5, 3))), 5);

  ASSERT_EQ(evaluate_constant_upper_bound(min(x, 0) < 0), 1);
  ASSERT_EQ(evaluate_constant_upper_bound(min(x, 0) * 256 < 0), 1);
  ASSERT_EQ(evaluate_constant_upper_bound(max(x, 0) < 0), 0);
  ASSERT_EQ(evaluate_constant_upper_bound(max(x, 0) * 256 < 0), 0);

  ASSERT_EQ(evaluate_constant_upper_bound(x || false), true);
  ASSERT_EQ(evaluate_constant_upper_bound(false || x), true);
  ASSERT_EQ(evaluate_constant_upper_bound(x || true), true);
  ASSERT_EQ(evaluate_constant_upper_bound(true || x), true);
  ASSERT_EQ(evaluate_constant_upper_bound(x && false), false);
  ASSERT_EQ(evaluate_constant_upper_bound(false && x), false);
  ASSERT_EQ(evaluate_constant_upper_bound(x && true), true);
  ASSERT_EQ(evaluate_constant_upper_bound(true && x), true);
}

TEST(simplify, deep_product_bounds) {
  // Bounds of deep products should not take exponential time.
  expr e = clamp(x, 1, 2);
  for (int i = 0; i < 100; ++i) {
    e = e * clamp(y, 1, 2);
  }
  ASSERT_THAT(constant_lower_bound(e), matches(1));
  // The upper bound overflows.
  ASSERT_EQ(evaluate_constant_upper_bound(e), std::nullopt);

  expr short_product = clamp(x, 1, 2);
  for (int i = 0; i < 10; ++i) {
    short_product = short_product * clamp(y, 1, 2);
  }
  ASSERT_THAT(constant_upper_bound(short_product), matches(2048));

  // Bounds of abs require both bounds of the operand.
  expr nested_abs = clamp(x, -3, 2);
  for (int i = 0; i < 100; ++i) {
    nested_abs = abs(nested_abs - 1);
  }
  ASSERT_EQ(evaluate_constant_lower_bound(nested_abs), 0);
  ASSERT_THAT(constant_upper_bound(nested_abs), matches(1));
}

TEST(evaluate_constant, basic) {
  ASSERT_EQ(evaluate_constant(x || false), std::nullopt);
  ASSERT_EQ(evaluate_constant(false || x), std::nullopt);
  ASSERT_EQ(evaluate_constant(x || true), true);
  ASSERT_EQ(evaluate_constant(true || x), true);
  ASSERT_EQ(evaluate_constant(x && false), false);
  ASSERT_EQ(evaluate_constant(false && x), false);
  ASSERT_EQ(evaluate_constant(x && true), std::nullopt);
  ASSERT_EQ(evaluate_constant(true && x), std::nullopt);
  ASSERT_EQ(evaluate_constant(select(x, 1, 1)), 1);
  ASSERT_EQ(evaluate_constant(x * 0), 0);
  ASSERT_EQ(evaluate_constant(x / 0), 0);
  ASSERT_EQ(evaluate_constant(x % 1), 0);
  ASSERT_EQ(evaluate_constant(min(x, 0) == 1), false);

  // Multiplying an unknown bound by -1 should not produce a finite bound.
  ASSERT_EQ(evaluate_constant_lower_bound(x * -1), std::nullopt);
  ASSERT_EQ(evaluate_constant_upper_bound(x * -1), std::nullopt);
  ASSERT_THAT(constant_lower_bound(x * -1), matches(x * -1));

  const index_t int_max = std::numeric_limits<index_t>::max();
  const index_t int_min = std::numeric_limits<index_t>::min();

  // Products and quotients of points are exact, even if they are the min or max index_t. Use clamp to make a point that
  // is not a constant, so the expression is not constant folded when it is constructed.
  auto point = [](index_t c) { return clamp(x, c, c); };
  ASSERT_EQ(evaluate_constant(point(int_max) * point(1)), int_max);
  ASSERT_EQ(evaluate_constant(point(int_max) * point(-1)), -int_max);
  ASSERT_EQ(evaluate_constant(point(int_min) * point(1)), int_min);
  ASSERT_EQ(evaluate_constant(point(int_max) * point(2)), std::nullopt);
  ASSERT_EQ(evaluate_constant(point(int_max) / point(2)), int_max / 2);
  ASSERT_EQ(evaluate_constant(point(int_max) / point(int_max)), 1);
  ASSERT_EQ(evaluate_constant(point(int_min) / point(1)), int_min);
  ASSERT_EQ(evaluate_constant(point(int_min) / point(-1)), std::nullopt);
  ASSERT_EQ(evaluate_constant(point(int_min) / point(0)), 0);

  // The min and max index_t are treated as unknown bounds, but must not produce incorrect bounds.
  for (const expr& e : {expr(int_max) / int_max, expr(int_min) / int_min, expr(int_max) * -1,
           expr(int_max) / clamp(x, 1, 2), clamp(x, 1, 2) / int_max}) {
    interval<index_t> bounds = evaluate_constant_bounds(e);
    for (index_t x_val : {1, 2}) {
      eval_context ctx;
      ctx[x] = x_val;
      const index_t value = evaluate(e, ctx);
      if (bounds.min) {
        ASSERT_LE(*bounds.min, value) << e;
      }
      if (bounds.max) {
        ASSERT_GE(*bounds.max, value) << e;
      }
    }
  }
}

TEST(simplify, modulus_remainder) {
  ASSERT_THAT(simplify((x + 15) / 16), matches((x + 15) / 16));
  ASSERT_THAT(simplify((x + 15) / 16, {}, {{x, {16, 0}}}), matches(x / 16));
  ASSERT_THAT(simplify((x + 15) / 16, {}, {{x, {16, 1}}}), matches(x / 16 + 1));
  ASSERT_THAT(simplify((x + 15) / 16, {}, {{x, {32, 0}}}), matches(x / 16));
  ASSERT_THAT(simplify((x + 15) / 16, {}, {{x, {32, 1}}}), matches(x / 16 + 1));
  ASSERT_THAT(simplify((x + 15) / 16, {}, {{x, {32, 2}}}), matches(x / 16 + 1));
  ASSERT_THAT(simplify((x + 15) / 16, {}, {{x, {8, 0}}}), matches((x + 15) / 16));
}

TEST(simplify, div_mod_min_negative_one) {
  const index_t int_min = std::numeric_limits<index_t>::min();
  eval_context ctx;
  ctx[x] = int_min;

  // Simplification removes / -1 without overflow; runtime evaluation must remain consistent and well-defined.
  expr div_twice = (x / -1) / -1;
  ASSERT_THAT(simplify(div_twice), matches(x));
  ASSERT_EQ(evaluate(simplify(div_twice), ctx), int_min);
  ASSERT_EQ(evaluate(div_twice, ctx), evaluate(simplify(div_twice), ctx));

  expr div_twice_const = (expr(int_min) / -1) / -1;
  ASSERT_THAT(simplify(div_twice_const), matches(int_min));
  ASSERT_EQ(evaluate(div_twice_const), evaluate(simplify(div_twice_const)));

  // Bounds analysis proves % -1 is 0; both evaluate() and simplify() must handle it without UB in modulus_of.
  expr mod_const = expr(int_min) % -1;
  ASSERT_EQ(evaluate_constant(mod_const), 0);
  ASSERT_EQ(evaluate(mod_const), 0);
  ASSERT_EQ(evaluate(simplify(mod_const)), 0);

  expr mod_var = x % -1;
  ASSERT_THAT(simplify(mod_var), matches(0));
  ASSERT_EQ(evaluate_constant(mod_var), 0);
  ASSERT_EQ(evaluate(mod_var, ctx), 0);
}

TEST(simplify, fuzz) {
  gtest_seeded_mt19937 rng;
  expr_generator<gtest_seeded_mt19937> gen(rng, 4);

  constexpr int checks = 10;

  eval_context ctx;

  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    expr test = gen.random_expr(2);
    expr simplified = simplify(test);

    // Also test bounds_of and constant_lower/upper_bound.
    interval_expr bounds = bounds_of(test, gen.var_bounds());
    expr lower_bound = constant_lower_bound(test);
    expr upper_bound = constant_upper_bound(test);
    std::optional<index_t> evaluated_lower_bound = evaluate_constant_lower_bound(test);
    std::optional<index_t> evaluated_upper_bound = evaluate_constant_upper_bound(test);

    if (evaluate_constant(lower_bound)) {
      // constant_lower_bound and evaluate_constant_lower_bound should never leave constants to be folded.
      ASSERT_EQ(!as_constant(lower_bound), !evaluated_lower_bound) << test << " -> " << lower_bound;
    }
    if (evaluate_constant(upper_bound)) {
      ASSERT_EQ(!as_constant(upper_bound), !evaluated_upper_bound) << test << " -> " << upper_bound;
    }

    for (int j = 0; j < checks; ++j) {
      gen.init_context(ctx);

      index_t eval_test = evaluate(test, ctx);
      index_t eval_simplified = evaluate(simplified, ctx);
      if (eval_test != eval_simplified) {
        std::cerr << "simplify failure: " << std::endl;
        print(std::cerr, test, &symbols);
        std::cerr << " -> " << eval_test << std::endl;
        print(std::cerr, simplified, &symbols);
        std::cerr << " -> " << eval_simplified << std::endl;
        dump_context_for_expr(std::cerr, ctx, test, &symbols);
        ASSERT_EQ(eval_test, eval_simplified);
      } else {
        index_t min = bounds.min.defined() ? evaluate(bounds.min, ctx) : std::numeric_limits<index_t>::min();
        index_t max = bounds.max.defined() ? evaluate(bounds.max, ctx) : std::numeric_limits<index_t>::max();
        index_t constant_min =
            lower_bound.defined() ? evaluate(lower_bound, ctx) : std::numeric_limits<index_t>::min();
        index_t constant_max =
            upper_bound.defined() ? evaluate(upper_bound, ctx) : std::numeric_limits<index_t>::max();
        if (eval_test < min) {
          std::cerr << "bounds_of lower bound failure: " << std::endl;
          print(std::cerr, test, &symbols);
          std::cerr << " -> " << eval_test << std::endl;
          print(std::cerr, bounds.min, &symbols);
          std::cerr << " -> " << min << std::endl;
          dump_context_for_expr(std::cerr, ctx, test, &symbols);
          std::cerr << std::endl;
          ASSERT_LE(min, eval_test);
        }
        if (eval_test > max) {
          std::cerr << "bounds_of upper bound failure: " << std::endl;
          print(std::cerr, test, &symbols);
          std::cerr << " -> " << eval_test << std::endl;
          print(std::cerr, bounds.max, &symbols);
          std::cerr << " -> " << max << std::endl;
          dump_context_for_expr(std::cerr, ctx, test, &symbols);
          std::cerr << std::endl;
          ASSERT_LE(eval_test, max);
        }
        if (eval_test > constant_max) {
          std::cerr << "constant_upper_bound failure: " << std::endl;
          print(std::cerr, test, &symbols);
          std::cerr << " -> " << eval_test << std::endl;
          print(std::cerr, upper_bound, &symbols);
          std::cerr << " -> " << constant_max << std::endl;
          dump_context_for_expr(std::cerr, ctx, test, &symbols);
          std::cerr << std::endl;
          ASSERT_LE(eval_test, constant_max);
        }
        if (eval_test < constant_min) {
          std::cerr << "constant_lower_bound failure: " << std::endl;
          print(std::cerr, test, &symbols);
          std::cerr << " -> " << eval_test << std::endl;
          print(std::cerr, lower_bound, &symbols);
          std::cerr << " -> " << constant_min << std::endl;
          dump_context_for_expr(std::cerr, ctx, test, &symbols);
          std::cerr << std::endl;
          ASSERT_LE(constant_min, eval_test);
        }
        if (evaluated_upper_bound && eval_test > *evaluated_upper_bound) {
          std::cerr << "evaluate_constant_upper_bound failure: " << std::endl;
          print(std::cerr, test, &symbols);
          std::cerr << " -> " << eval_test << std::endl;
          std::cerr << *evaluated_upper_bound << std::endl;
          dump_context_for_expr(std::cerr, ctx, test, &symbols);
          std::cerr << std::endl;
          ASSERT_LE(eval_test, *evaluated_upper_bound);
        }
        if (evaluated_lower_bound && eval_test < *evaluated_lower_bound) {
          std::cerr << "evaluate_constant_lower_bound failure: " << std::endl;
          print(std::cerr, test, &symbols);
          std::cerr << " -> " << eval_test << std::endl;
          std::cerr << *evaluated_lower_bound << std::endl;
          dump_context_for_expr(std::cerr, ctx, test, &symbols);
          std::cerr << std::endl;
          ASSERT_LE(constant_min, *evaluated_lower_bound);
        }
      }
    }
  }
}

TEST(simplify, fuzz_idempotent) {
  gtest_seeded_mt19937 rng;
  expr_generator<gtest_seeded_mt19937> gen(rng, 4);

  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    expr test = gen.random_expr(2);

    const bool use_bounds = rng() & 1;
    const bounds_map no_bounds;
    const bounds_map& bounds = use_bounds ? gen.var_bounds() : no_bounds;

    expr simplified = simplify(test, bounds);
    expr resimplified = simplify(simplified, bounds);
    if (!match(simplified, resimplified)) {
      std::cerr << "simplify is not idempotent" << (use_bounds ? " (with bounds)" : "") << ": " << std::endl;
      print(std::cerr, test, &symbols);
      std::cerr << std::endl << " -> ";
      print(std::cerr, simplified, &symbols);
      std::cerr << std::endl << " -> ";
      print(std::cerr, resimplified, &symbols);
      std::cerr << std::endl;
      ASSERT_THAT(resimplified, matches(simplified));
    }
  }
}

TEST(simplify, fuzz_correlated_bounds) {
  gtest_seeded_mt19937 rng;
  expr_generator<gtest_seeded_mt19937> gen(rng, 4);

  constexpr int checks = 10;

  eval_context ctx;

  auto random_staircase = [&](index_t a, index_t b) {
    if (rng() & 1) {
      return ((x + gen.random_constant()) / a) * b;
    } else {
      return ((gen.random_constant() - x) / a) * b;
    }
  };

  int finite_bounds_count = 0;
  int total_count = 0;

  for (auto _ : fuzz_test(std::chrono::seconds(1))) {
    index_t a = gen.random_constant(16);
    index_t b = gen.random_constant(16);
    index_t c = gen.random_constant(16);
    index_t d = euclidean_div(b * c, a);
    expr lhs = random_staircase(a, b);
    expr rhs = random_staircase(c, d);
    expr test = rng() & 1 ? lhs + rhs : lhs - rhs;

    interval_expr bounds = bounds_of(test, gen.var_bounds());

    finite_bounds_count += bounds.min.defined();
    finite_bounds_count += bounds.max.defined();
    total_count += 2;

    for (int j = 0; j < checks; ++j) {
      gen.init_context(ctx);
      index_t eval_test = evaluate(test, ctx);
      index_t min = bounds.min.defined() ? evaluate(bounds.min, ctx) : std::numeric_limits<index_t>::min();
      index_t max = bounds.max.defined() ? evaluate(bounds.max, ctx) : std::numeric_limits<index_t>::max();
      if (eval_test < min) {
        std::cerr << "bounds_of lower bound failure: " << std::endl;
        print(std::cerr, test, &symbols);
        std::cerr << " -> " << eval_test << std::endl;
        print(std::cerr, bounds.min, &symbols);
        std::cerr << " -> " << min << std::endl;
        dump_context_for_expr(std::cerr, ctx, test, &symbols);
        std::cerr << std::endl;
        ASSERT_LE(min, eval_test);
      }
      if (eval_test > max) {
        std::cerr << "bounds_of upper bound failure: " << std::endl;
        print(std::cerr, test, &symbols);
        std::cerr << " -> " << eval_test << std::endl;
        print(std::cerr, bounds.max, &symbols);
        std::cerr << " -> " << max << std::endl;
        dump_context_for_expr(std::cerr, ctx, test, &symbols);
        std::cerr << std::endl;
        ASSERT_LE(eval_test, max);
      }
    }
  }

  // Half the time, the staircases should be correlated, and the other half of the time, they should be anti-correlated,
  // so we should be able to simplify ~half of the cases. However, it's random, so give an extra 50% tolerance.
  ASSERT_GE(finite_bounds_count, total_count / 3);
}

TEST(simplify, lift_and_strip_slice) {
  // Single slice_dim consumer strips unfolded extent-1 dim and elides slice_dim.
  {
    stmt alloc = allocate::make(b0, memory_type::heap, 1, {{bounds(0, 5)}, {bounds(w, w)}},
        slice_dim::make(b1, b0, 1, w, dummy_call({b1}, {b2})));
    stmt simplified = simplify(alloc);
    ASSERT_THAT(simplified, matches(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, 5)}},
                                dummy_call({b0}, {b2}))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Multiple consumers nested inside inner allocations lift, merge, and strip the outer allocate dim.
  {
    stmt inner_a = allocate::make(b3, memory_type::heap, 1, {{bounds(0, 3)}, {bounds(0, 0)}},
        block::make({
            dummy_call({}, {b3}),
            slice_dim::make(b1, b0, 1, 0, slice_dim::make(b2, b3, 1, 0, dummy_call({b2}, {b1}))),
        }));
    stmt inner_b = slice_dim::make(b2, b0, 1, 0, dummy_call({b2}, {}));
    stmt alloc =
        allocate::make(b0, memory_type::heap, 1, {{bounds(0, 5)}, {bounds(0, 0)}}, block::make({inner_a, inner_b}));
    stmt simplified = simplify(alloc);
    ASSERT_THAT(simplified, matches(allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, 5)}},
                                block::make({
                                    allocate::make(b3, memory_type::heap, 1, {{bounds(0, 3)}, {bounds(0, 0)}},
                                        block::make({
                                            dummy_call({}, {b3}),
                                            slice_dim::make(b2, b3, 1, 0, dummy_call({b2}, {b0})),
                                        })),
                                    dummy_call({b0}, {}),
                                }))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Folded dim on allocate must NOT be stripped (would change allocated memory size / folding).
  {
    dim_expr folded_dim = {bounds(0, 7), expr(), expr(4)};
    stmt alloc = allocate::make(
        b0, memory_type::heap, 1, {{bounds(0, 5)}, folded_dim}, slice_dim::make(b1, b0, 1, 2, dummy_call({b1}, {b2})));
    stmt simplified = simplify(alloc);
    ASSERT_THAT(simplified, matches(alloc));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Direct unsliced use of allocate sym prevents stripping and keeps slice_dim scoped below the unsliced use.
  {
    stmt alloc = allocate::make(b0, memory_type::heap, 1, {{bounds(0, 5)}, {bounds(w, w)}},
        block::make({
            slice_dim::make(b1, b0, 1, w, dummy_call({b1}, {b2})),
            dummy_call({b0}, {b2}),
        }));
    stmt simplified = simplify(alloc);
    ASSERT_THAT(simplified, matches(alloc));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Non-trailing broadcast dim stays when allocate has another unsliced use, simplifying its slice coord to 0.
  {
    stmt alloc = allocate::make(b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}},
        block::make({
            slice_dim::make(b1, b0, 0, y, dummy_call({b1}, {})),
            dummy_call({b0}, {}),
        }));
    stmt simplified = simplify(alloc);
    ASSERT_THAT(
        simplified, matches(allocate::make(b0, memory_type::heap, 1, {dim::broadcast(), {bounds(0, x), 1, expr()}},
                        block::make({
                            slice_dim::make(b1, b0, 0, 0, dummy_call({b1}, {})),
                            dummy_call({b0}, {}),
                        }))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Loop-invariant slice_dim lifts out of loops.
  {
    stmt lp = loop::make(x, loop::serial, {0, 7}, 2,
        slice_dim::make(b1, b0, 2, 0, crop_dim::make(b2, b1, 0, {x, x}, dummy_call({}, {b2}))));
    stmt simplified = simplify(lp);
    ASSERT_THAT(simplified,
        matches(slice_dim::make(b1, b0, 2, 0,
            loop::make(x, loop::serial, {0, 7}, 2, crop_dim::make(b2, b1, 0, {x, x}, dummy_call({}, {b2}))))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Commuting slice_dim above transpose turns transpose({1, 0, 2}) + slice_dim(1, 0) into slice_dim(0, 0) alone.
  {
    stmt s = allocate::make(b0, memory_type::heap, 1, {{bounds(0, 0)}, {bounds(0, 7)}, {bounds(0, 3)}},
        block::make({
            dummy_call({}, {b0}),
            transpose::make(b1, b0, std::vector<int>{1, 0, 2}, slice_dim::make(b2, b1, 1, 0, dummy_call({b2}, {}))),
        }));
    stmt simplified = simplify(s);
    ASSERT_THAT(
        simplified, matches(allocate::make(b0, memory_type::heap, 1, {{bounds(0, 0)}, {bounds(0, 7)}, {bounds(0, 3)}},
                        block::make({
                            dummy_call({}, {b0}),
                            slice_dim::make(b1, b0, 0, 0, dummy_call({b1}, {})),
                        }))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Stripping an allocate dim whose body contains an unrelated sibling statement is idempotent.
  {
    stmt s = allocate::make(b0, memory_type::heap, 1, {{bounds(0, 0)}, {bounds(0, 7)}},
        block::make({
            dummy_call({b2}, {}),
            slice_dim::make(b1, b0, 0, 0, dummy_call({}, {b1})),
        }));
    stmt simplified = simplify(s);
    ASSERT_THAT(simplified,
        matches(block::make({
            dummy_call({b2}, {}),
            allocate::make(b0, memory_type::heap, 1, std::vector<dim_expr>{{bounds(0, 7)}}, dummy_call({}, {b0})),
        })));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Lifting slices does not capture outer variables referenced by sibling statements or let bindings.
  {
    stmt s = let_stmt::make({{x, buffer_min(b1, 0)}},
        slice_dim::make(b1, b0, 0, 0, crop_dim::make(b2, b1, 1, {x, x}, dummy_call({}, {b2}))));
    stmt simplified = simplify(s);
    ASSERT_THAT(simplified, matches(s));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Self-shadowing transpose + slice commutes cleanly.
  {
    stmt s = allocate::make(b0, memory_type::heap, 1, {{bounds(0, 0)}, {bounds(0, 7)}, {bounds(0, 3)}},
        block::make({
            dummy_call({}, {b0}),
            transpose::make(b1, b0, std::vector<int>{1, 0, 2}, slice_dim::make(b1, b1, 1, 0, dummy_call({b1}, {}))),
        }));
    stmt simplified = simplify(s);
    ASSERT_THAT(
        simplified, matches(allocate::make(b0, memory_type::heap, 1, {{bounds(0, 0)}, {bounds(0, 7)}, {bounds(0, 3)}},
                        block::make({
                            dummy_call({}, {b0}),
                            slice_dim::make(b1, b0, 0, 0, dummy_call({b1}, {})),
                        }))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Metadata-only uses of a cropped buffer (e.g. buffer_max on an unsliced dim) do not block slice hoisting
  // or crop+slice commutation, allowing both the outer slice to lift out of a loop and inner allocate dims to strip.
  {
    stmt s = loop::make(x, loop::serial, {0, 7}, 2,
        crop_dim::make(b1, b0, 2, {x, x + 1},
            allocate::make(b2, memory_type::heap, 4, {{bounds(0, 7)}, dim::broadcast(), {bounds(x, buffer_max(b1, 2))}},
                block::make({
                    slice_dim::make(b3, b2, 1, 0, dummy_call({}, {b3})),
                    slice_dim::make(b4, b1, 3, 0, slice_dim::make(b5, b2, 1, 0, dummy_call({b5}, {b4}))),
                }))));
    stmt simplified = simplify(s);
    ASSERT_THAT(simplified,
        matches(slice_dim::make(b1, b0, 3, 0,
            loop::make(x, loop::serial, {0, 7}, 2,
                crop_dim::make(b4, b1, 2, {x, x + 1},
                    allocate::make(b2, memory_type::heap, 4, {{bounds(0, 7)}, {bounds(x, buffer_max(b4, 2))}},
                        block::make({
                            dummy_call({}, {b2}),
                            dummy_call({b2}, {b4}),
                        })))))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }

  // Commuting slice_dim above transpose preserves transpose::new_dim rather than shifting it as a source dim.
  {
    stmt s = allocate::make(b0, memory_type::heap, 1, {{bounds(0, 7)}, {bounds(0, 3)}},
        block::make({
            dummy_call({}, {b0}),
            transpose::make(b1, b0, std::vector<int>{0, transpose::new_dim, 1},
                slice_dim::make(b2, b1, 0, 0, dummy_call({b2}, {}))),
        }));
    stmt simplified = simplify(s);
    ASSERT_THAT(
        simplified, matches(allocate::make(b0, memory_type::heap, 1, {{bounds(0, 7)}, {bounds(0, 3)}},
                        block::make({
                            dummy_call({}, {b0}),
                            slice_dim::make(b1, b0, 0, 0,
                                transpose::make(b2, b1, std::vector<int>{transpose::new_dim, 0}, dummy_call({b2}, {}))),
                        }))));
    ASSERT_THAT(simplify(simplified), matches(simplified));
  }
}

}  // namespace slinky
