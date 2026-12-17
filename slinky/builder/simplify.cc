#include "slinky/builder/simplify.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "slinky/base/arithmetic.h"
#include "slinky/base/chrome_trace.h"
#include "slinky/base/set.h"
#include "slinky/base/span.h"
#include "slinky/builder/node_mutator.h"
#include "slinky/builder/rewrite.h"
#include "slinky/builder/substitute.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/depends_on.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/print.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

namespace {

expr strip_boolean(expr x) {
  if (const not_equal* ne = x.as<not_equal>()) {
    if (is_zero(ne->b)) {
      return strip_boolean(ne->a);
    }
    // This should be canonicalized to the RHS.
    assert(!is_zero(ne->a));
  }
  return x;
}

bool deep_is_point(const interval_expr& x) { return x.is_point() || (x.min.defined() && match(x.min, x.max)); }

// Ensure that an interval that is a point in a deep equality sense is also a point in a shallow equality sense.
void ensure_is_point(interval_expr& x) {
  if (!x.is_point() && x.min.defined() && match(x.min, x.max)) {
    x.max = x.min;
  }
}

// Rewrite `make_decl(block::make(stmts))` to be `block::make(make_decl(i) for i in stmts if i depends on sym else i)`.
template <class Fn>
stmt lift_decl_invariants(stmt body, var sym, Fn&& make_decl) {
  if (const block* b = body.as<block>()) {
    std::vector<stmt> result;
    result.reserve(b->stmts.size());
    for (auto i = b->stmts.begin(); i != b->stmts.end();) {
      if (depends_on(*i, sym).any()) {
        std::vector<stmt> result_i;
        result_i.reserve(b->stmts.size());
        do {
          result_i.push_back(*i++);
        } while (i != b->stmts.end() && depends_on(*i, sym).any());
        if (result.empty() && i == b->stmts.end()) {
          // Every stmt in the body depended on the decl, we aren't changing it.
          return make_decl(std::move(body));
        } else {
          result.push_back(make_decl(block::make(std::move(result_i))));
        }
        if (i != b->stmts.end()) result.push_back(*i++);
      } else {
        result.push_back(*i++);
      }
    }
    return block::make(std::move(result));
  } else {
    return make_decl(std::move(body));
  }
}

// If a constant can be added to an expression without creating new nodes, this helper produces that expression,
// otherwise expr().
class constant_adder : public node_mutator {
public:
  index_t c;
  int cancelled = 0;

  constant_adder(index_t c) : c(c) {}

  void visit(const constant* op) override {
    if (!add_overflows(op->value, c)) {
      set_result(op->value + c);
    } else {
      set_result(expr());
    }
  };
  void visit(const variable* op) override { set_result(expr()); }
  void visit(const constant_buffer* op) override { set_result(expr()); }

  void visit(const let* op) override {
    expr body = mutate(op->body);
    if (body.defined()) {
      set_result(let::make(op->lets, std::move(body)));
    } else {
      set_result(expr());
    }
  }

  template <typename T>
  void visit_add_sub(const T* op, int sign_b) {
    if (is_constant(op->b, c * -sign_b)) {
      set_result(op->a);
      cancelled++;
      return;
    }
    expr a = mutate(op->a);
    if (a.defined()) {
      set_result(T::make(std::move(a), op->b));
      return;
    }
    c *= sign_b;
    expr b = mutate(op->b);
    c *= sign_b;
    if (b.defined()) {
      set_result(T::make(op->a, std::move(b)));
      return;
    }
    set_result(expr());
  }

  void visit(const add* op) override { visit_add_sub(op, /*sign_b=*/1); }
  void visit(const sub* op) override { visit_add_sub(op, /*sign_b=*/-1); }

  template <typename T>
  void visit_min_max(const T* op) {
    // Here, we want to rewrite something like max(x + 2, y) - 2 to max(x, y - 2), but we don't want to rewrite
    // something like max(x, 2) - 2 to max(x - 2, 0). To do this, we need to know if we cancelled something.
    int old_cancelled = cancelled;
    expr a = mutate(op->a);
    expr b = mutate(op->b);
    if (a.defined() && b.defined()) {
      set_result(T::make(std::move(a), std::move(b)));
    } else if (a.defined() && cancelled > old_cancelled) {
      set_result(T::make(std::move(a), add::make(op->b, c)));
      cancelled--;
    } else if (b.defined() && cancelled > old_cancelled) {
      set_result(T::make(add::make(op->a, c), std::move(b)));
      cancelled--;
    } else {
      set_result(expr());
    }
  }
  void visit(const class min* op) override { visit_min_max(op); }
  void visit(const class max* op) override { visit_min_max(op); }
  void visit(const class select* op) override {
    expr t = mutate(op->true_value);
    if (t.defined()) {
      expr f = mutate(op->false_value);
      if (f.defined()) {
        set_result(select::make(op->condition, std::move(t), std::move(f)));
        return;
      }
    }
    set_result(expr());
  }

  void visit(const mul* op) override {
    if (auto b = as_constant(op->b)) {
      // a*b + c == (a + c/b)*b if c%b == 0
      if (*b != 0 && euclidean_mod(c, *b) == 0) {
        c = euclidean_div(c, *b);
        expr a = mutate(op->a);
        c *= *b;
        if (a.defined()) {
          set_result(mul::make(std::move(a), op->b));
          return;
        }
      }
    }
    set_result(expr());
  }
  void visit(const div* op) override { set_result(expr()); }
  void visit(const mod* op) override { set_result(expr()); }
  void visit(const equal*) override { set_result(expr()); }
  void visit(const not_equal*) override { set_result(expr()); }
  void visit(const less*) override { set_result(expr()); }
  void visit(const less_equal*) override { set_result(expr()); }
  void visit(const logical_and*) override { set_result(expr()); }
  void visit(const logical_or*) override { set_result(expr()); }
  void visit(const logical_not*) override { set_result(expr()); }
  void visit(const call*) override { set_result(expr()); }
};

expr add_constant(const expr& a, index_t b) {
  if (b == 0) return a;
  return constant_adder(b).mutate(a);
}

// Remap buffer dim metadata (`min`, `max`, `stride`, `fold_factor`) of `old_sym`
// on unsliced dimensions to the corresponding shifted dimensions of `new_sym`.
class unsliced_buffer_dim_remapper : public substitutor {
  var old_sym;
  var new_sym;
  const std::vector<expr>& s_at;

public:
  unsliced_buffer_dim_remapper(var old_sym, var new_sym, const std::vector<expr>& s_at)
      : old_sym(old_sym), new_sym(new_sym), s_at(s_at) {}

  var enter_decl(var x) override { return x != old_sym && x != new_sym ? x : var(); }

  void visit(const variable* v) override {
    if (v->sym == old_sym && v->dim >= 0 &&
        (v->field == buffer_field::min || v->field == buffer_field::max || v->field == buffer_field::stride ||
            v->field == buffer_field::fold_factor) &&
        (static_cast<std::size_t>(v->dim) >= s_at.size() || !s_at[v->dim].defined())) {
      int shift = 0;
      for (int k = 0; k < v->dim && k < static_cast<int>(s_at.size()); ++k) {
        if (s_at[k].defined()) ++shift;
      }
      set_result(variable::make(new_sym, v->field, v->dim - shift));
    } else {
      set_result(v);
    }
  }
};

// This is based on the simplifier in Halide: https://github.com/halide/Halide/blob/main/src/Simplify_Internal.h
struct derived_raw_buffer {
  const_raw_buffer_ptr owner;
  raw_buffer buf;
  std::vector<slinky::dim> dims;
};

const_raw_buffer_ptr make_derived_constant_buffer(
    const_raw_buffer_ptr owner, void* base, std::size_t elem_size, std::vector<slinky::dim> dims) {
  while (!dims.empty() && dims.back() == dim::broadcast()) {
    dims.pop_back();
  }
  auto holder = std::make_shared<derived_raw_buffer>();
  holder->owner = std::move(owner);
  holder->dims = std::move(dims);
  holder->buf.base = base;
  holder->buf.elem_size = elem_size;
  holder->buf.rank = holder->dims.size();
  holder->buf.dims = holder->dims.empty() ? nullptr : holder->dims.data();
  const raw_buffer* buf_ptr = &holder->buf;
  return const_raw_buffer_ptr(std::move(holder), buf_ptr);
}

class simplifier : public node_mutator {
public:
  struct expr_info {
    interval_expr bounds;
    alignment_type alignment;
    // The value this variable/buffer field is known to equal, if any. Scalar variables are substituted by this
    // directly; buffer fields are substituted by it subject to policy in `visit(const variable*)`.
    expr known_value;

    expr_info() = default;
    expr_info(interval_expr bounds, alignment_type alignment = {}, expr known_value = expr())
        : bounds(std::move(bounds)), alignment(alignment), known_value(std::move(known_value)) {}

    // Construct an `expr_info` representing a known exact (possibly symbolic) value `v`. This is used for buffer-field
    // metadata, where `v` is the field's value (e.g. the expression for `buffer_min(b, d)`). `bounds`/`alignment` then
    // carry the additional range/alignment knowledge that scalar variables also enjoy.
    expr_info(expr v) {
      if (v.defined()) {
        known_value = v;
        bounds = point(v);
        if (auto c = as_constant(v)) alignment = {0, *c};
      }
    }

    static expr_info substitution(expr known_value) {
      expr_info result;
      result.known_value = known_value;
      return result;
    }

    // The known exact value of this variable/field, if any (the symbolic substitution if we have one, otherwise the
    // value implied by point bounds).
    expr value() const {
      if (known_value.defined()) return known_value;
      return bounds.as_point();
    }

    // Record `v` as this field's known value, keeping the bounds/alignment already computed for it. If `v` is undefined
    // (e.g. a fold factor that canonicalized to "unfolded"), the field is unknown, so reset to empty.
    void set_value(const expr& v) {
      if (v.defined()) {
        known_value = v;
      } else {
        *this = expr_info();
      }
    }

    // Merge newly-learned `bounds`/`alignment` into this info (the same logic for scalar variables and buffer fields).
    // If the result is a known constant, record it as the known value.
    void merge(interval_expr new_bounds, alignment_type new_alignment) {
      bounds = simplify_intersection(std::move(bounds), std::move(new_bounds));
      alignment = alignment & new_alignment;
      if (auto value = as_constant(bounds.as_point())) {
        known_value = *value;
      }
    }

    void trim_bounds_using_alignment() {
      if (alignment.modulus == 0) {
        bounds = point(alignment.remainder);
      } else if (alignment.modulus > 1) {
        auto bounds_min = as_constant(bounds.min);
        if (bounds_min) {
          index_t adjustment;
          bool no_overflow =
              !sub_with_overflow(alignment.remainder, euclidean_mod(*bounds_min, alignment.modulus), adjustment);
          adjustment = euclidean_mod(adjustment, alignment.modulus);
          index_t new_min;
          no_overflow &= !add_with_overflow(*bounds_min, adjustment, new_min);
          if (no_overflow) {
            bounds.min = new_min;
          }
        }
        auto bounds_max = as_constant(bounds.max);
        if (bounds_max) {
          index_t adjustment;
          bool no_overflow =
              !sub_with_overflow(euclidean_mod(*bounds_max, alignment.modulus), alignment.remainder, adjustment);
          adjustment = euclidean_mod(adjustment, alignment.modulus);
          index_t new_max;
          no_overflow &= !sub_with_overflow(*bounds_max, adjustment, new_max);
          if (no_overflow) {
            bounds.max = new_max;
          }
        }
      }

      if (auto c = as_constant(bounds.as_point())) {
        alignment.modulus = 0;
        alignment.remainder = *c;
      }
    }
  };

  // The metadata for one dimension of a buffer. Each field is an `expr_info` (rather than a bare `expr`) so that buffer
  // fields get the same bounds/alignment tracking as scalar variables. The exact (symbolic) value of each field, when
  // known, is in `expr_info::value()`.
  struct dim_info {
    expr_info min, max, stride, fold_factor;

    dim_info() = default;
    // Build from a plain `dim_expr`, treating each expr as an exact known value.
    dim_info(const dim_expr& d) : min(d.bounds.min), max(d.bounds.max), stride(d.stride), fold_factor(d.fold_factor) {}

    expr_info& field(buffer_field f) {
      switch (f) {
      case buffer_field::min: return min;
      case buffer_field::max: return max;
      case buffer_field::stride: return stride;
      case buffer_field::fold_factor: return fold_factor;
      default: assert(false); return min;
      }
    }
    const expr_info& field(buffer_field f) const { return const_cast<dim_info*>(this)->field(f); }

    // The known exact values of this dimension as a plain `dim_expr` (fields are undefined where the value is unknown).
    dim_expr value() const { return dim_expr{{min.value(), max.value()}, stride.value(), fold_factor.value()}; }
  };

  struct buffer_info {
    expr_info elem_size;

    // The dimension metadata for this buffer.
    std::vector<dim_info> dims;

    dim_info& dim(size_t d) {
      if (d >= dims.size()) dims.resize(d + 1);
      return dims[d];
    }
    dim_info dim(size_t d) const { return d < dims.size() ? dims[d] : dim_info{}; }

    // The known exact values of the dimensions as a plain `std::vector<dim_expr>`, e.g. for reconstructing a `make`.
    std::vector<dim_expr> dim_exprs() const {
      std::vector<dim_expr> result(dims.size());
      for (std::size_t d = 0; d < dims.size(); ++d) {
        result[d] = dims[d].value();
      }
      return result;
    }

    // If non-negative, we know how many dimensions are in this buffer.
    int rank = -1;

    // The op that defined this buffer.
    stmt decl;

    // Identifies the buffer this buffer is a descendent of, if any.
    var src;

    // How many loops out is the `decl` found.
    int loop_depth = 0;

    // Monotonic pre-order declaration order (0 for external buffers).
    // Outermost buffers have strictly smaller `decl_order`, giving a strict
    // total order `(decl_order, sym)` for lifting nested slices.
    int decl_order = 0;

    // If this buffer is a constant, a pointer to the constant value.
    const_raw_buffer_ptr constant;

    buffer_info() = default;

    buffer_info(expr_info elem_size) : elem_size(std::move(elem_size)) {}

    buffer_info(const_raw_buffer_ptr value) : elem_size(expr(value->elem_size)), constant(value) {
      dims.resize(value->rank);
      for (std::size_t d = 0; d < value->rank; ++d) {
        dims[d] = dim_info(dim_expr(value->dim(d)));
      }
      rank = value->rank;
    }

    buffer_info(var sym) { elem_size = buffer_elem_size(sym); }
  };

private:
  symbol_map<buffer_info> buffers;
  symbol_map<expr_info> vars;
  bool proving = false;
  int next_decl_order = 1;

  struct lifted_slice {
    var sym;
    var src;
    int dim;               // >= 0 for slice_dim, -1 for slice_buffer
    expr at_dim;           // used when dim >= 0
    std::vector<expr> at;  // used when dim < 0

    stmt wrap(stmt body) const {
      if (dim >= 0) {
        return slice_dim::make(sym, src, dim, at_dim, std::move(body));
      } else {
        return slice_buffer::make(sym, src, at, std::move(body));
      }
    }

    std::vector<expr> at_vector() const {
      if (dim >= 0) {
        std::vector<expr> v(dim + 1);
        v[dim] = at_dim;
        return v;
      }
      return at;
    }
  };

  static bool as_slice(const stmt& s, lifted_slice& out, stmt& inner) {
    if (const slice_dim* sd = s.as<slice_dim>()) {
      out = {sd->sym, sd->src, sd->dim, sd->at, {}};
      inner = sd->body;
      return true;
    } else if (const slice_buffer* sb = s.as<slice_buffer>()) {
      out = {sb->sym, sb->src, -1, expr(), to_vector(sb->at)};
      inner = sb->body;
      return true;
    }
    return false;
  }

  static bool slices_match(const lifted_slice& a, const lifted_slice& b) {
    if (a.src != b.src || a.dim != b.dim) return false;
    if (a.dim >= 0) return match(a.at_dim, b.at_dim);
    return a.at.size() == b.at.size() &&
           std::equal(a.at.begin(), a.at.end(), b.at.begin(), [](const expr& x, const expr& y) { return match(x, y); });
  }

  static bool expr_depends_on(const expr& e, var v) { return e.defined() && depends_on(e, v).any(); }

  static bool expr_has_side_effects(const expr& e) { return e.defined() && has_side_effects(e); }

  static bool buffer_info_depends_on(const buffer_info& info, var v) {
    if (expr_depends_on(info.elem_size.value(), v)) return true;
    for (const dim_info& d : info.dims) {
      if (expr_depends_on(d.min.value(), v) || expr_depends_on(d.max.value(), v) ||
          expr_depends_on(d.stride.value(), v) || expr_depends_on(d.fold_factor.value(), v)) {
        return true;
      }
    }
    return false;
  }

  static bool bounds_depend_on(const box_expr& bounds, var v) {
    for (const interval_expr& b : bounds) {
      if (expr_depends_on(b.min, v) || expr_depends_on(b.max, v)) return true;
    }
    return false;
  }

  static bool exprs_depend_on(const std::vector<expr>& es, var v) {
    for (const expr& e : es) {
      if (expr_depends_on(e, v)) return true;
    }
    return false;
  }

  static bool slice_at_depends_on(const lifted_slice& s, var v) {
    if (s.dim >= 0) return depends_on(s.at_dim, v).any();
    return exprs_depend_on(s.at, v);
  }

  static bool slice_depends_on(const lifted_slice& s, var v) {
    return s.src == v || s.sym == v || slice_at_depends_on(s, v);
  }

  static bool slice_at_depends_on(const lifted_slice& s, span<var> vs) {
    if (s.dim >= 0) return depends_on(s.at_dim, vs).any();
    for (const expr& e : s.at) {
      if (e.defined() && depends_on(e, vs).any()) return true;
    }
    return false;
  }

  static bool slice_is_pure(const lifted_slice& s) {
    if (s.dim >= 0) return !has_side_effects(s.at_dim);
    for (const expr& e : s.at) {
      if (e.defined() && has_side_effects(e)) return false;
    }
    return true;
  }

  std::pair<int, int> slice_order(var buf) const {
    const std::optional<buffer_info>& info = buffers.lookup(buf);
    return {info ? info->decl_order : 0, buf.id};
  }

  static stmt rewrap_slices(const std::vector<lifted_slice>& slices, stmt body) {
    for (auto i = slices.rbegin(); i != slices.rend(); ++i) {
      body = i->wrap(std::move(body));
    }
    return body;
  }

  // Peel leading slice_dim / slice_buffer nodes from `body` that do not depend on `sym`.
  template <typename Pred>
  static void lift_leading_slices(stmt& body, std::vector<lifted_slice>& lifted, Pred&& can_lift) {
    lifted_slice s;
    stmt inner;
    while (as_slice(body, s, inner) && can_lift(s)) {
      lifted.push_back(std::move(s));
      body = std::move(inner);
    }
  }

  // Lift and merge identical slices inside a block without crossing checks or unsliced uses of `src`.
  stmt hoist_block_slices(std::vector<stmt> stmts, bool& changed) {
    auto has_leading_slice = [](const std::vector<stmt>& v) {
      for (const stmt& s : v) {
        if (s.as<slice_dim>() || s.as<slice_buffer>()) return true;
      }
      return false;
    };
    if (stmts.size() <= 1 || !has_leading_slice(stmts)) {
      return changed ? block::make(std::move(stmts)) : stmt();
    }

    std::vector<lifted_slice> whole_block_lifted;
    while (true) {
      // Pick the candidate slice with the smallest (decl_order(src), src.id) so outermost buffers lift first.
      int best_idx = -1;
      lifted_slice best;
      std::pair<int, int> best_order = {std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
      int best_lo = 0, best_hi = 0;

      const int n = static_cast<int>(stmts.size());
      for (int i = 0; i < n; ++i) {
        lifted_slice cand;
        stmt inner;
        if (!as_slice(stmts[i], cand, inner) || !slice_is_pure(cand)) continue;
        const auto ord = slice_order(cand.src);
        if (best_idx >= 0 && ord >= best_order) continue;

        auto is_compatible = [&](int j, bool& is_match) -> bool {
          lifted_slice other;
          stmt other_inner;
          if (as_slice(stmts[j], other, other_inner) && slices_match(cand, other)) {
            if (other.sym != cand.sym && depends_on(other_inner, cand.sym).any()) {
              is_match = false;
              return false;
            }
            is_match = true;
            return true;
          }
          is_match = false;
          if (stmts[j].as<check>()) return false;
          auto src_deps = depends_on(stmts[j], cand.src);
          if (src_deps.buffer_data() || src_deps.var) return false;
          if (depends_on(stmts[j], cand.sym).any()) return false;
          return true;
        };

        // Expand maximal compatible contiguous range [lo, hi) around i.
        int lo = i;
        int matches = 1;
        while (lo > 0) {
          bool m = false;
          if (!is_compatible(lo - 1, m)) break;
          --lo;
          if (m) ++matches;
        }
        int hi = i + 1;
        while (hi < n) {
          bool m = false;
          if (!is_compatible(hi, m)) break;
          ++hi;
          if (m) ++matches;
        }

        // Hoist across the entire block (enabling further lifting past enclosing decls/loops),
        // or merge >= 2 identical slices across a sub-range.
        if ((lo == 0 && hi == n) || matches >= 2) {
          best_idx = i;
          best = std::move(cand);
          best_order = ord;
          best_lo = lo;
          best_hi = hi;
        }
      }

      if (best_idx < 0) break;
      changed = true;

      if (best_lo == 0 && best_hi == n) {
        for (int j = 0; j < n; ++j) {
          lifted_slice other;
          stmt other_inner;
          if (as_slice(stmts[j], other, other_inner) && slices_match(best, other)) {
            stmts[j] = (other.sym == best.sym) ? std::move(other_inner) : substitute(other_inner, other.sym, best.sym);
          }
        }
        whole_block_lifted.push_back(std::move(best));
      } else {
        std::vector<stmt> sub;
        sub.reserve(best_hi - best_lo);
        for (int j = best_lo; j < best_hi; ++j) {
          lifted_slice other;
          stmt other_inner;
          if (as_slice(stmts[j], other, other_inner) && slices_match(best, other)) {
            sub.push_back(
                (other.sym == best.sym) ? std::move(other_inner) : substitute(other_inner, other.sym, best.sym));
          } else {
            sub.push_back(std::move(stmts[j]));
          }
        }
        stmts[best_lo] = best.wrap(block::make(std::move(sub)));
        stmts.erase(stmts.begin() + best_lo + 1, stmts.begin() + best_hi);
      }
    }

    if (!changed) return stmt();
    return rewrap_slices(whole_block_lifted, block::make(std::move(stmts)));
  }

  template <class Fn>
  static stmt sink_slice_past_block_barriers(stmt body, var op_sym, var op_src, Fn&& make_slice) {
    const block* b = body.as<block>();
    if (!b) return make_slice(std::move(body));
    auto is_barrier = [&](const stmt& s) {
      if (depends_on(s, op_sym).any()) return false;
      if (s.as<check>() != nullptr) return true;
      auto src_deps = depends_on(s, op_src);
      return src_deps.buffer_data() || src_deps.var;
    };
    bool any_barrier = false;
    for (const stmt& s : b->stmts) {
      if (is_barrier(s)) {
        any_barrier = true;
        break;
      }
    }
    if (!any_barrier) return make_slice(std::move(body));

    std::vector<stmt> result;
    result.reserve(b->stmts.size());
    for (auto i = b->stmts.begin(); i != b->stmts.end();) {
      if (is_barrier(*i)) {
        result.push_back(*i++);
      } else {
        auto run_begin = i;
        bool uses_sym = false;
        while (i != b->stmts.end() && !is_barrier(*i)) {
          uses_sym = uses_sym || depends_on(*i, op_sym).any();
          ++i;
        }
        if (uses_sym) {
          result.push_back(make_slice(block::make({run_begin, i})));
        } else {
          result.insert(result.end(), run_begin, i);
        }
      }
    }
    return block::make(std::move(result));
  }

  expr_info result_info;

  void set_result(expr e, expr_info info) {
    assert(!result_info.bounds.min.defined() && !result_info.bounds.max.defined());
    result_info = std::move(info);
    ensure_is_point(result_info.bounds);
    node_mutator::set_result(std::move(e));
  }
  void set_result(const base_expr_node* e, expr_info info) { set_result(expr(e), std::move(info)); }
  void set_result(stmt s) { node_mutator::set_result(std::move(s)); }
  void set_result(const base_stmt_node* s) { set_result(stmt(s)); }
  // Dummy for template code.
  void set_result(stmt s, const expr_info&) { set_result(std::move(s)); }
  void set_result(const base_stmt_node* s, const expr_info&) { set_result(stmt(s)); }

public:
  simplifier() {}
  simplifier(const bounds_map& bounds, const alignment_map& alignment) {
    for (size_t ix = 0; ix < bounds.size(); ix++) {
      var id = var(ix);
      if (!bounds[id]) continue;
      vars[id] = {*bounds[id], alignment_type()};
    }

    for (size_t ix = 0; ix < alignment.size(); ix++) {
      var id = var(ix);
      if (!alignment[id]) continue;
      if (vars[id]) {
        vars[id]->alignment = *alignment[id];
      } else {
        vars[id] = {point(variable::make(id)), *alignment[id]};
      }
    }
  }

  expr mutate(const expr& e, expr_info* info) {
    expr result = node_mutator::mutate(e);
    if (result.defined() && info) {
      if (info != &result_info) {
        *info = std::move(result_info);
      }
    } else {
      result_info = {{expr(), expr()}, alignment_type()};
    }
    return result;
  }
  // Dummy for template code.
  stmt mutate(const stmt& s, expr_info* info) { return node_mutator::mutate(s); }
  expr mutate(const expr& e) override { return mutate(e, nullptr); }
  stmt mutate(const stmt& s) override { return mutate(s, nullptr); }

  // When mutating a value x interpreted as boolean, we need to effectively mutate x != 0, but we can't do that directly
  // because it risks breaking the simplifiers ability to check if an expression has not changed. This helper emulates
  // this.
  expr mutate_boolean(const expr& e, expr_info* info) {
    expr result = strip_boolean(mutate(e, info));
    if (info && !is_boolean(result)) {
      info->bounds = bounds_of(static_cast<const not_equal*>(nullptr), std::move(info->bounds), point(0));
    }
    return result;
  }

  void mutate_and_set_result(const expr& e) {
    assert(!result_info.bounds.min.defined() && !result_info.bounds.max.defined());
    node_mutator::set_result(mutate(e, &result_info));
  }

  void mutate_and_set_result(const stmt& s) { node_mutator::set_result(mutate(s)); }

  interval_expr mutate(const interval_expr& x, expr_info* min_info, expr_info* max_info) {
    if (deep_is_point(x)) {
      expr result = mutate(x.min, min_info);
      if (min_info && max_info) {
        *max_info = *min_info;
      }
      return point(std::move(result));
    } else {
      interval_expr result = {mutate(x.min, min_info), mutate(x.max, max_info)};
      // If the interval is of the form [select(b < a, b + 1, a), b], i.e. checking if the interval is empty, we can
      // just rewrite it to [a, b], because all empty intervals are equivalent.
      rewrite::pattern_wildcard<0> a;
      rewrite::pattern_wildcard<1> b;
      rewrite::match_context ctx;
      if (match(ctx, select(b < a, b + 1, a), result.min) && match(ctx.matched(b), result.max)) {
        result = {ctx.matched(a), ctx.matched(b)};
      }
      ensure_is_point(result);

      return result;
    }
  }
  interval_expr mutate(const interval_expr& x) override { return mutate(x, nullptr, nullptr); }

  // This class manages information learned from conditions that can be used to improve bounds.
  class knowledge {
    // This could be made a variant if we need to be able to update more than one kind of symbol_map.
    std::vector<scoped_value_in_symbol_map<expr_info>> vk;
    std::vector<scoped_value_in_symbol_map<buffer_info>> bk;
    std::vector<std::pair<expr, expr>> facts;

    symbol_map<expr_info>& vars;
    symbol_map<buffer_info>& buffers;

    void add_var_info(const variable* x, interval_expr bounds, alignment_type alignment = {}) {
      if (x->field == buffer_field::none) {
        expr_info info;
        if (vars.contains(x->sym)) {
          info = *vars[x->sym];
        } else {
          if (!bounds.min.defined()) bounds.min = expr(x);
          if (!bounds.max.defined()) bounds.max = expr(x);
        }
        info.merge(std::move(bounds), alignment);
        vk.push_back(set_value_in_scope(vars, x->sym, std::move(info)));
      } else {
        // Learn about a field of a buffer. Like the scalar case above, the field's knowledge is stored as an
        // `expr_info` on the buffer metadata, so it gets the same bounds/alignment treatment as a scalar. We only learn
        // bounds that don't reference buffer metadata (i.e. are `is_pure`), to avoid a circular dependency where a
        // field's bounds reference the field itself. Alignment is always safe to learn.
        if (bounds.min.defined() && !is_pure(bounds.min)) bounds.min = expr();
        if (bounds.max.defined() && !is_pure(bounds.max)) bounds.max = expr();
        if (!bounds.min.defined() && !bounds.max.defined() && alignment.modulus == 1) {
          // We didn't learn anything we can use.
          return;
        }
        var buf = x->sym;
        if (std::find_if(bk.begin(), bk.end(), [buf](const auto& i) { return i.sym() == buf; }) == bk.end()) {
          // Save the value if we haven't already, but we set the new values below. We seed the scope with a copy of the
          // current value so that learning a field here preserves any knowledge already learned about this buffer in an
          // enclosing scope (rather than building on a moved-from value).
          bk.push_back(scoped_value_in_symbol_map<buffer_info>(buffers, buf, buffers[buf]));
        }
        std::optional<buffer_info>& info = buffers[buf];
        if (!info) info = buffer_info(buf);
        if (x->dim >= 0) {
          switch (x->field) {
          case buffer_field::min:
          case buffer_field::max:
          case buffer_field::stride:
          case buffer_field::fold_factor: info->dim(x->dim).field(x->field).merge(std::move(bounds), alignment); break;
          default: break;
          }
        } else if (x->field == buffer_field::elem_size) {
          info->elem_size.merge(std::move(bounds), alignment);
        } else if (x->field == buffer_field::rank) {
          if (auto rank = as_constant(bounds.as_point())) {
            info->rank = *rank;
          }
        }
      }
    }

  public:
    knowledge(symbol_map<expr_info>& vars, symbol_map<buffer_info>& buffers) : vars(vars), buffers(buffers) {}
    knowledge(const knowledge&) = delete;
    knowledge(knowledge&&) = default;
    ~knowledge() { exit_scope(); }

    void exit_scope() {
      // Destroy our knowledge in reverse order.
      while (!vk.empty()) {
        vk.pop_back();
      }
      while (!bk.empty()) {
        bk.pop_back();
      }
    }

    void learn_from_equal(const expr& a, const expr& b) {
      if (const variable* v = a.as<variable>()) {
        add_var_info(v, point(b));
      } else if (const mod* md = a.as<mod>()) {
        if (const variable* v = md->a.as<variable>()) {
          if (auto m = as_constant(md->b)) {
            if (auto r = as_constant(b)) {
              add_var_info(v, {}, {*m, *r});
            }
          }
        }
      } else {
        // If a is not a variable, then b is not a variable (because we canonicalize variables to the left hand side),
        // so if we're going to learn from this, we need to just learn it as a fact.
        facts.push_back({a == b, true});
      }
      if (const variable* v = b.as<variable>()) {
        add_var_info(v, point(a));
      }
    }

    void learn_from_less(const expr& a, const expr& b) {
      if (const class min* r = b.as<class min>()) {
        // a < min(x, y) ==> a < x && a < y
        learn_from_less(a, r->a);
        learn_from_less(a, r->b);
      } else if (const class max* l = a.as<class max>()) {
        // max(x, y) < b ==> x < b && y < b
        learn_from_less(l->a, b);
        learn_from_less(l->b, b);
      } else {
        const variable* av = a.as<variable>();
        const variable* bv = b.as<variable>();
        if (av) add_var_info(av, {expr(), simplify(static_cast<const add*>(nullptr), b, -1)});
        if (bv) add_var_info(bv, {simplify(static_cast<const add*>(nullptr), a, 1), expr()});
        if (!(av || bv)) {
          // We couldn't learn from this, just remember it as a fact.
          facts.push_back({a < b, true});
        }
      }
    }
    void learn_from_less_equal(const expr& a, const expr& b) {
      if (const class min* r = b.as<class min>()) {
        // a <= min(x, y) ==> a <= x && a <= y
        learn_from_less_equal(a, r->a);
        learn_from_less_equal(a, r->b);
      } else if (const class max* l = a.as<class max>()) {
        // max(x, y) <= b ==> x <= b && y <= b
        learn_from_less_equal(l->a, b);
        learn_from_less_equal(l->b, b);
      } else {
        const variable* av = a.as<variable>();
        const variable* bv = b.as<variable>();
        if (av) add_var_info(av, {expr(), b});
        if (bv) add_var_info(bv, {a, expr()});
        if (!(av || bv)) {
          // We couldn't learn from this, just remember it as a fact.
          facts.push_back({a <= b, true});
        }
      }
    }

    void learn_from_true(const expr& c) {
      if (const logical_and* a = c.as<logical_and>()) {
        learn_from_true(a->a);
        learn_from_true(a->b);
      } else if (const logical_not* n = c.as<logical_not>()) {
        learn_from_false(n->a);
      } else if (const less* lt = c.as<less>()) {
        learn_from_less(lt->a, lt->b);
      } else if (const less_equal* lt = c.as<less_equal>()) {
        learn_from_less_equal(lt->a, lt->b);
      } else if (const equal* eq = c.as<equal>()) {
        learn_from_equal(eq->a, eq->b);
      } else if (!as_constant(c) && is_boolean(c)) {
        // We couldn't learn anything, just add the whole expression as a fact, if it isn't a constant or variable,
        // which could rewrite the value from any x not zero to 1.
        facts.push_back({c, expr(true)});
      }
    }
    void learn_from_false(const expr& c) {
      if (const logical_or* a = c.as<logical_or>()) {
        learn_from_false(a->a);
        learn_from_false(a->b);
      } else if (const logical_not* n = c.as<logical_not>()) {
        learn_from_true(n->a);
      } else if (const less* lt = c.as<less>()) {
        learn_from_less_equal(lt->b, lt->a);
      } else if (const less_equal* lt = c.as<less_equal>()) {
        learn_from_less(lt->b, lt->a);
      } else if (const not_equal* ne = c.as<not_equal>()) {
        learn_from_equal(ne->a, ne->b);
      } else if (!as_constant(c)) {
        // We couldn't learn anything, just add the whole expression as a fact.
        facts.push_back({c, expr(false)});
      }
    }

    expr substitute(expr x) const {
      for (const auto& i : facts) {
        x = slinky::substitute(x, i.first, i.second);
      }
      return x;
    }
  };

  knowledge learn_from_true(const expr& c) {
    knowledge result(vars, buffers);
    result.learn_from_true(c);
    return result;
  }
  knowledge learn_from_false(const expr& c) {
    knowledge result(vars, buffers);
    result.learn_from_false(c);
    return result;
  }

  // When we attempt to prove things about bounds, we sometimes get constant expressions, but we can't recursively
  // simplify without a high risk of infinite recursion. We can evaluate these as constants instead.
  static bool prove_constant_true(const expr& e) {
    if (!e.defined()) return false;

    // e is constant true if we know it has bounds that don't include zero.
    interval<index_t> b = evaluate_constant_bounds(e);
    return (b.min && *b.min > 0) || (b.max && *b.max < 0);
  }

  static bool prove_constant_false(const expr& e) {
    if (!e.defined()) return false;

    // e is constant false if we know its bounds are [0, 0].
    interval<index_t> b = evaluate_constant_bounds(e);
    return b.min && *b.min == 0 && b.max && *b.max == 0;
  }

  // Attempt to prove that the interval only contains true or false.
  static std::optional<bool> attempt_to_prove(const interval_expr& e) {
    if (prove_constant_true(e.min)) {
      return true;
    } else if (prove_constant_false(e.max)) {
      return false;
    } else {
      return std::nullopt;
    }
  }

  // Find the interval where `x` is true.
  interval_expr where_true(const expr& x) {
    scoped_trace trace("where_true");
    expr_info info;
    bool old_proving = proving;
    proving = true;
    mutate_boolean(x, &info);
    proving = old_proving;
    return info.bounds;
  }

  std::optional<bool> attempt_to_prove(const expr& e) { return attempt_to_prove(where_true(e)); }
  bool prove_true(const expr& e) { return prove_constant_true(where_true(e).min); }
  bool prove_false(const expr& e) { return prove_constant_false(where_true(e).max); }

  void visit(const variable* op) override {
    if (op->field != buffer_field::none) {
      var new_sym = op->sym;
      if (vars.contains(op->sym)) {
        const expr_info& info = *vars[op->sym];
        if (auto sym = as_variable(info.known_value)) {
          new_sym = *sym;
        }
      }
      const std::optional<buffer_info>& info = buffers[new_sym];
      expr result = new_sym == op->sym ? expr(op) : variable::make(new_sym, op->field, op->dim);

      // Find what we know about this field of the buffer.
      const expr_info* field = nullptr;
      if (info) {
        switch (op->field) {
        case buffer_field::elem_size: field = &info->elem_size; break;
        case buffer_field::min:
        case buffer_field::max:
        case buffer_field::stride:
        case buffer_field::fold_factor:
          if (info->rank >= 0 && op->dim >= info->rank) {
            // This buffer metadata refers to an implicit broadcast dimension.
            mutate_and_set_result(0);
            return;
          }
          if (op->dim < static_cast<index_t>(info->dims.size())) {
            field = &info->dims[op->dim].field(op->field);
          }
          break;
        default: break;
        }
      }

      expr_info result_info;
      if (field) {
        expr x = field->value();
        // There are many conditions in which we should substitute the field's value:
        // - We're being asked to substitute it (the buffer's decl is undefined).
        // - The value is something we should substitute (it's simple and pure).
        // - The value is another buffer meta expression.
        // - We're trying to prove something (as opposed to producing a simplified expression).
        // TODO: We substitute here because we can't prove things like buffer_elem_size(x) == buffer_elem_size(y) where
        // x is a crop of y. If we can fix that, we don't need to substitute here, which seems better.
        if (x.defined() && (!info->decl.defined() || should_substitute(x) || x.as<variable>() || proving) &&
            !match(x, op)) {
          mutate_and_set_result(x);
          return;
        }
        // Keep the field symbolic, but carry its learned bounds/alignment.
        result_info.bounds = field->bounds;
        result_info.alignment = field->alignment;
      }
      // Fill in the default bound (the field itself) for any side we didn't learn a tighter bound for; for
      // rank/elem_size the natural lower bound is 0.
      if (!result_info.bounds.min.defined()) {
        result_info.bounds.min =
            op->field == buffer_field::rank || op->field == buffer_field::elem_size ? expr(0) : result;
      }
      if (!result_info.bounds.max.defined()) result_info.bounds.max = result;
      set_result(std::move(result), std::move(result_info));
      return;
    } else {
      if (vars.contains(op->sym)) {
        expr_info info = *vars[op->sym];
        if (info.known_value.defined()) {
          // TODO: This seems like it might be expensive, but it's the simplest way to get correct bounds and alignment
          // information.
          // TODO: Maybe we should intersect any information we already had with this?
          mutate_and_set_result(info.known_value);
          return;
        } else if (auto c = as_constant(info.bounds.as_point())) {
          set_result(info.bounds.min, {point(info.bounds.min), alignment_type()});
          return;
        } else {
          set_result(op, std::move(info));
          return;
        }
      }
    }
    set_result(op, {point(expr(op)), alignment_type()});
  }

  var visit_symbol(var x) {
    while (vars.contains(x)) {
      const expr_info& info = *vars[x];
      if (auto sym = as_variable(info.known_value)) {
        if (*sym == x) break;
        x = *sym;
      } else {
        break;
      }
    }
    return x;
  }

  void visit(const constant* op) override {
    set_result(op, {point(expr(op)), {0, op->value}});
  }

  template <typename T>
  void visit_min_max(const T* op) {
    expr_info a_info;
    expr a = mutate(op->a, &a_info);
    if (!a.defined()) return set_result(expr(), expr_info());
    expr_info b_info;
    expr b = mutate(op->b, &b_info);
    if (!b.defined()) return set_result(expr(), expr_info());

    // We need to check between the bounds and a/b themselves to avoid the possibility of something like:
    // min(x, y + 1) not simplifying if we know the bounds of x are [0, y] and the bounds of y are [z, w],
    // because we end up looking at min(y, z + 1) instead of min(y, y + 1).
    // TODO: This is quite expensive, we should try to find a better way.
    auto less_equal = [](const expr& a, const expr& a_max, const expr& b, const expr& b_min) {
      return prove_constant_false(simplify(static_cast<const less*>(nullptr), b_min, a_max)) ||
             (!match(a, a_max) && prove_constant_false(simplify(static_cast<const less*>(nullptr), b_min, a))) ||
             (!match(b, b_min) && prove_constant_false(simplify(static_cast<const less*>(nullptr), b, a_max)));
    };
    if (less_equal(a, a_info.bounds.max, b, b_info.bounds.min)) {
      if (T::static_type == expr_node_type::min) {
        set_result(std::move(a), std::move(a_info));
      } else {
        set_result(std::move(b), std::move(b_info));
      }
      return;
    } else if (less_equal(b, b_info.bounds.max, a, a_info.bounds.min)) {
      if (T::static_type == expr_node_type::min) {
        set_result(std::move(b), std::move(b_info));
      } else {
        set_result(std::move(a), std::move(a_info));
      }
      return;
    }

    expr result = simplify(op, std::move(a), std::move(b));
    if (!result.same_as(op)) {
      mutate_and_set_result(result);
    } else {
      set_result(std::move(result),
          {bounds_of(op, std::move(a_info.bounds), std::move(b_info.bounds)), a_info.alignment | b_info.alignment});
    }
  }

  void visit(const class min* op) override { visit_min_max(op); }
  void visit(const class max* op) override { visit_min_max(op); }

  alignment_type modulus_of(const add* op, const alignment_type& a, const alignment_type& b) { return a + b; }
  alignment_type modulus_of(const sub* op, const alignment_type& a, const alignment_type& b) { return a - b; }
  alignment_type modulus_of(const mul* op, const alignment_type& a, const alignment_type& b) { return a * b; }
  alignment_type modulus_of(const div* op, const alignment_type& a, const alignment_type& b) { return a / b; }
  alignment_type modulus_of(const mod* op, const alignment_type& a, const alignment_type& b) { return a % b; }

  template <typename T>
  void visit_binary(const T* op) {
    expr_info a_info;
    expr a = mutate(op->a, &a_info);
    expr_info b_info;
    expr b = mutate(op->b, &b_info);
    if (!a.defined() || !b.defined()) {
      expr result = simplify(op, std::move(a), std::move(b));
      if (result.defined()) {
        mutate_and_set_result(result);
      } else {
        set_result(expr(), expr_info());
      }
      return;
    }

    if (T::static_type == expr_node_type::mul) {
      // TODO: This is really ugly, we should have a better way of expressing such simplifications.
      if (auto c1 = as_constant(b)) {
        if (const div* d = a.as<div>()) {
          if (auto c0 = as_constant(d->b)) {
            if (*c0 != 0) {
              // This is (x/c0)*c1. If we know x is aligned to c0, the result is x*(c1/c0).
              expr_info x_info;
              expr x = mutate(d->a, &x_info);
              if (x_info.alignment.modulus > 0 && x_info.alignment.modulus % *c0 == 0 &&
                  x_info.alignment.remainder % *c0 == 0) {
                mutate_and_set_result((x * *c1) / *c0);
                return;
              }
            }
          }
        }
      }
    }

    auto a_mod = a_info.alignment.modulus;
    auto a_rem = a_info.alignment.remainder;

    rewrite::pattern_wildcard<0> x;

    rewrite::pattern_constant<0> c0;
    rewrite::pattern_constant<1> c1;

    // It's really ugly to have rules here instead of simplify_rules, but plumbing bounds and alignment seems difficult.
    if (T::static_type == expr_node_type::div) {
      auto r = rewrite::make_rewriter(rewrite::pattern_expr{a} / rewrite::pattern_expr{b});
      // Taken from https://github.com/halide/Halide/blob/main/src/Simplify_Div.cpp#L125-L167.
      // clang-format off
      if (r((x + c0) / c1, when(a_mod % c1 == 0, x / c1 + eval(a_rem / c1 - (a_rem - c0) / c1))) ||
          r((c0 - x) / c1, when(a_mod % c1 == 0, eval(a_rem / c1 + (c0 - a_rem) / c1) - x / c1)) ||
          false) {
        mutate_and_set_result(r.result);
        return;
      }
      // clang-format on
    } else if (T::static_type == expr_node_type::mod) {
      auto r = rewrite::make_rewriter(rewrite::pattern_expr{a} % rewrite::pattern_expr{b});
      // Taken from https://github.com/halide/Halide/blob/main/src/Simplify_Div.cpp#L125-L167.
      // clang-format off
      if (r(x % c0, when(eval(a_mod % c0 == 0), eval(a_rem % c0))) ||
          false) {
        mutate_and_set_result(r.result);
        return;
      }
      // clang-format on
    }

    expr result = simplify(op, std::move(a), std::move(b));
    if (!result.same_as(op)) {
      mutate_and_set_result(result);
    } else {
      expr_info info = {bounds_of(op, std::move(a_info.bounds), std::move(b_info.bounds)),
          modulus_of(op, a_info.alignment, b_info.alignment)};
      info.trim_bounds_using_alignment();
      set_result(std::move(result), std::move(info));
    }
  }
  void visit(const add* op) override {
    if (auto bc = as_constant(op->b)) {
      // We have a lot of rules that pull constants out of expressions. Sometimes we end up with complicated expressions
      // that add a constant, e.g. select(x, max(2, y + 3), 4) - 1 and we could put that constant back inside. However,
      // writing rules for all of these rewrites would be very tedious, so we handle it here instead.
      expr result = add_constant(op->a, *bc);
      if (result.defined()) {
        mutate_and_set_result(result);
        return;
      }
    }
    visit_binary(op);
  }
  void visit(const sub* op) override { visit_binary(op); }
  void visit(const mul* op) override { visit_binary(op); }
  void visit(const div* op) override { visit_binary(op); }
  void visit(const mod* op) override { visit_binary(op); }

  template <typename T>
  void visit_logical(const T* op, bool coerce_boolean = false) {
    expr_info a_info;
    expr a = coerce_boolean ? mutate_boolean(op->a, &a_info) : mutate(op->a, &a_info);
    if (!coerce_boolean && !a.defined()) return set_result(expr(), expr_info());
    expr_info b_info;
    expr b = coerce_boolean ? mutate_boolean(op->b, &b_info) : mutate(op->b, &b_info);
    if (!coerce_boolean && !b.defined()) return set_result(expr(), expr_info());

    expr result = simplify(op, a, b);
    if (!result.defined()) {
      set_result(expr(), expr_info());
    } else if (!result.same_as(op)) {
      mutate_and_set_result(result);
    } else {
      // Similar to the way we handle min/max, we need to check the bounds against the expression itself.
      interval_expr result_bounds = bounds_of(op, a_info.bounds, b_info.bounds);
      if (auto proven = attempt_to_prove(result_bounds)) {
        set_result(expr(*proven), {point(*proven), alignment_type()});
      } else if (!a_info.bounds.is_point() && (proven = attempt_to_prove(bounds_of(op, point(a), b_info.bounds)))) {
        set_result(expr(*proven), {point(*proven), alignment_type()});
      } else if (!b_info.bounds.is_point() && (proven = attempt_to_prove(bounds_of(op, a_info.bounds, point(b))))) {
        set_result(expr(*proven), {point(*proven), alignment_type()});
      } else {
        set_result(std::move(result), {std::move(result_bounds), alignment_type()});
      }
    }
  }
  void visit(const less* op) override { visit_logical(op); }
  void visit(const less_equal* op) override { visit_logical(op); }
  void visit(const equal* op) override { visit_logical(op); }
  void visit(const not_equal* op) override { visit_logical(op); }
  void visit(const logical_and* op) override { visit_logical(op, /*coerce_boolean=*/true); }
  void visit(const logical_or* op) override { visit_logical(op, /*coerce_boolean=*/true); }

  void visit(const logical_not* op) override {
    expr_info info;
    expr a = mutate_boolean(op->a, &info);

    if (!a.defined()) {
      set_result(expr(), expr_info());
    } else if (auto proven = attempt_to_prove(info.bounds)) {
      set_result(expr(!*proven), {point(!*proven), alignment_type()});
    } else {
      expr result = simplify(op, std::move(a));
      if (result.same_as(op)) {
        set_result(std::move(result), {bounds_of(op, std::move(info.bounds)), alignment_type()});
      } else {
        mutate_and_set_result(result);
      }
    }
  }

  void visit(const class select* op) override {
    expr_info c_info;
    // When simplifying expressions treated as bools, we need to force them to have the result 0 or 1.
    expr c = mutate_boolean(op->condition, &c_info);
    if (!c.defined()) {
      expr_info t_info, f_info;
      expr t = mutate(op->true_value, &t_info);
      expr f = mutate(op->false_value, &f_info);
      if (t.defined() && match(t, f)) {
        set_result(std::move(t), std::move(t_info));
      } else {
        set_result(expr(), expr_info());
      }
      return;
    } else if (auto proven = attempt_to_prove(c_info.bounds)) {
      mutate_and_set_result(*proven ? op->true_value : op->false_value);
      return;
    }

    expr t, f;
    expr_info t_info, f_info;
    {
      auto k = learn_from_true(c);
      t = mutate(op->true_value, &t_info);
      expr learned = k.substitute(t);
      if (!learned.same_as(t)) {
        t = mutate(learned, &t_info);
      }
    }
    {
      auto k = learn_from_false(c);
      f = mutate(op->false_value, &f_info);
      expr learned = k.substitute(f);
      if (!learned.same_as(f)) {
        f = mutate(learned, &f_info);
      }
    }

    if (!t.defined() || !f.defined()) {
      set_result(expr(), expr_info());
      return;
    }

    expr e = simplify(op, std::move(c), std::move(t), std::move(f));
    if (e.same_as(op)) {
      expr_info info = {bounds_of(op, std::move(c_info.bounds), std::move(t_info.bounds), std::move(f_info.bounds)),
          t_info.alignment | f_info.alignment};
      info.trim_bounds_using_alignment();
      set_result(std::move(e), std::move(info));
    } else {
      mutate_and_set_result(e);
    }
  }

  static bool should_substitute(const expr& e) {
    return e.as<constant>() || (e.as<variable>() && e.as<variable>()->field == buffer_field::none);
  }

  void visit(const call* op) override {
    std::vector<expr> args;
    std::vector<interval_expr> args_bounds;
    args.reserve(op->args.size());
    args_bounds.reserve(op->args.size());
    for (const expr& i : op->args) {
      expr_info i_info;
      args.push_back(mutate(i, &i_info));
      args_bounds.push_back(std::move(i_info.bounds));
    }

    if (op->intrinsic == intrinsic::buffer_at) {
      assert(args.size() >= 1);
      if (!args[0].defined()) {
        set_result(expr(), expr_info());
        return;
      }
      auto buf = as_variable(args[0]);
      assert(buf);
      const std::optional<buffer_info>& info = buffers[*buf];
      if (info) {
        if (info->rank >= 0 && args.size() > info->rank + 1) {
          // These indices are trailing broadcast dimensions.
          args.resize(info->rank + 1);
        }
        for (int d = 0; d < static_cast<int>(std::min(info->dims.size(), args.size() - 1)); ++d) {
          dim_expr dim = info->dims[d].value();
          if (!dim.fold_factor.defined() && prove_true(args[d + 1] == dim.bounds.min)) {
            // This argument is equal to the default value, and we know it is in bounds.
            args[d + 1] = expr();
          } else if (dim.fold_factor.defined() && prove_true(args[d + 1] == 0)) {
            // This argument is equal to the default value, and we know it is in bounds.
            args[d + 1] = expr();
          } else if (prove_constant_true(dim.is_broadcast())) {
            // This argument is to a broadcast dimension.
            args[d + 1] = expr();
          }
        }
      }
    } else if (op->intrinsic == intrinsic::abs) {
      assert(args.size() == 1);
      assert(args_bounds.size() == 1);
      if (!args[0].defined()) {
        set_result(expr(), expr_info());
        return;
      } else if (prove_constant_true(args_bounds[0].min >= 0)) {
        set_result(std::move(args[0]), {std::move(args_bounds[0]), alignment_type()});
        return;
      } else if (prove_constant_true(args_bounds[0].max <= 0)) {
        mutate_and_set_result(-args[0]);
        return;
      }
    }

    expr e = simplify(op, op->intrinsic, op->target, std::move(args));
    if (!e.defined()) {
      set_result(expr(), expr_info());
    } else if (e.same_as(op)) {
      set_result(std::move(e), {bounds_of(op, std::move(args_bounds)), alignment_type()});
    } else {
      mutate_and_set_result(e);
    }
  }

  template <typename T>
  void visit_let(const T* op) {
    std::vector<std::pair<var, expr>> lets;
    lets.reserve(op->lets.size());

    using sv_type = scoped_value_in_symbol_map<expr_info>;
    std::vector<sv_type> scoped_values;
    scoped_values.reserve(op->lets.size());

    using sv_buf_type = scoped_value_in_symbol_map<buffer_info>;
    std::vector<sv_buf_type> scoped_buffers;
    scoped_buffers.reserve(op->lets.size());

    std::map<expr, var, node_less> reverse_lets;

    bool values_changed = false;
    auto add_lets = [&](const auto& op_lets) {
      for (const auto& s : op_lets) {
        expr_info value_info;
        expr value = mutate(s.second, &value_info);

        var& name = reverse_lets[value];
        if (name.defined()) {
          // This value is the same as another let value, use that variable instead.
          value = expr(name);
        } else {
          name = s.first;
        }
        if (should_substitute(value)) {
          value_info = expr_info::substitution(std::move(value));
          values_changed = true;
        } else {
          lets.emplace_back(s.first, std::move(value));
          values_changed = values_changed || !lets.back().second.same_as(s.second);
        }

        assert(!vars.contains(s.first));
        scoped_values.push_back(set_value_in_scope(vars, s.first, std::move(value_info)));

        if (const constant_buffer* cb = lets.empty() ? nullptr : lets.back().second.as<constant_buffer>()) {
          if (lets.back().first == s.first) {
            buffer_info cb_info(cb->value);
            cb_info.decl_order = next_decl_order++;
            scoped_buffers.push_back(set_value_in_scope(buffers, s.first, std::move(cb_info)));
          }
        }
      }
    };

    add_lets(op->lets);
    auto body_node = op->body;
    while (const T* let_body = body_node.template as<T>()) {
      add_lets(let_body->lets);
      body_node = let_body->body;
      values_changed = true;
    }

    expr_info body_info;
    auto body = mutate(body_node, &body_info);

    scoped_buffers.clear();
    scoped_values.clear();
    std::vector<depends_on_result> deps(lets.size());
    std::vector<std::pair<var, depends_on_result&>> deps_map;
    deps_map.reserve(lets.size());
    for (std::size_t i = 0; i < lets.size(); ++i) {
      deps_map.push_back({lets[i].first, deps[i]});
    }
    depends_on(body, deps_map);

    span<std::pair<var, depends_on_result&>> deps_map_span(deps_map);
    for (std::size_t i = lets.size(); i-- > 0;) {
      if (!deps[i].any()) {
        values_changed = true;
      } else if (i > 0) {
        depends_on(lets[i].second, deps_map_span.subspan(0, i));
      }
    }

    std::size_t w = 0;
    for (std::size_t i = 0; i < lets.size(); ++i) {
      if (deps[i].any()) {
        if (w != i) {
          lets[w] = std::move(lets[i]);
        }
        ++w;
      }
    }
    lets.resize(w);

    if (lets.empty()) {
      // All lets were removed.
      set_result(std::move(body), std::move(body_info));
    } else {
      if constexpr (std::is_same_v<T, let_stmt>) {
        std::vector<lifted_slice> lifted;
        if (body.template as<slice_dim>() || body.template as<slice_buffer>()) {
          std::vector<var> let_vars;
          let_vars.reserve(lets.size());
          for (const auto& p : lets)
            let_vars.push_back(p.first);
          lift_leading_slices(body, lifted, [&](const lifted_slice& s) {
            for (const auto& p : lets) {
              if (s.src == p.first || s.sym == p.first || depends_on(p.second, s.sym).any()) return false;
            }
            return !slice_at_depends_on(s, let_vars);
          });
        }
        if (!lifted.empty()) {
          stmt inner = T::make(std::move(lets), std::move(body));
          set_result(rewrap_slices(lifted, std::move(inner)), std::move(body_info));
          return;
        }
      }
      if (!values_changed && body.same_as(op->body)) {
        set_result(op, std::move(body_info));
      } else {
        set_result(T::make(std::move(lets), std::move(body)), std::move(body_info));
      }
    }
  }

  void visit(const let* op) override { visit_let(op); }
  void visit(const let_stmt* op) override { visit_let(op); }

  scoped_value_in_symbol_map<buffer_info> set_buffer_in_scope(
      const base_stmt_node* decl, var buf, var src, std::optional<buffer_info> buffer) {
    if (buffer) {
      buffer->decl = stmt(decl);
      buffer->src = src;
      buffer->decl_order = next_decl_order++;
    }
    assert(!vars.contains(buf));
    return set_value_in_scope(buffers, buf, std::move(buffer));
  }
  stmt mutate_with_buffer(const base_stmt_node* decl, stmt body, var buf, var src, std::optional<buffer_info> buffer) {
    auto set_buffer = set_buffer_in_scope(decl, buf, src, std::move(buffer));
    return mutate(body);
  }
  // if `decl` is nullptr, the buffer will be substituted.
  stmt mutate_with_buffer(const base_stmt_node* decl, stmt body, var buf, std::optional<buffer_info> buffer) {
    if (buffer) {
      buffer->decl = stmt(decl);
      buffer->decl_order = next_decl_order++;
    }
    auto set_buffer = set_value_in_scope(buffers, buf, std::move(buffer));
    return mutate(body);
  }

  stmt mutate_with_bounds(stmt body, var v, interval_expr bounds, alignment_type alignment = {}) {
    assert(!vars.contains(v));
    auto set_bounds = set_value_in_scope(vars, v, {std::move(bounds), alignment});
    return mutate(body);
  }

  // Find all buffers accessed in `s`, adding them, and all the aliases of them, to `bufs`.
  void buffers_accessed_via_aliases(const stmt& s, bool consumed, std::set<var>& bufs) {
    std::vector<var> raw = find_buffer_dependencies(s, consumed, !consumed);
    for (var i : raw) {
      while (i.defined()) {
        bufs.insert(i);
        const std::optional<buffer_info>& info = buffers.lookup(i);
        if (info && i != info->src) {
          i = info->src;
        } else {
          break;
        }
      }
    }
  }

  // Drop crop bounds that depend on loop_var within s, and only if those crop bounds do not crop a folded dimension.
  stmt remove_loop_var_in_crop_bounds(const stmt& s, var loop_var) {
    class m : public node_mutator {
      symbol_map<buffer_info>& buffers;
      var loop_var;

    public:
      m(symbol_map<buffer_info>& buffers, var loop_var) : buffers(buffers), loop_var(loop_var) {}

      interval_expr mutate_crop_bounds(var src, int dim, const interval_expr& bounds) {
        std::optional<buffer_info>& src_info = buffers[src];
        if (!src_info || dim >= static_cast<int>(src_info->dims.size())) {
          // We don't know about this buffer or dimension, it might be folded.
          return bounds;
        }
        expr fold_factor = src_info->dims[dim].fold_factor.value();
        if (fold_factor.defined() && !is_constant(fold_factor, dim::unfolded)) {
          // This dimension is folded, don't drop crops.
          return bounds;
        }
        interval_expr result = bounds;
        if (depends_on(result.min, loop_var).var) result.min = expr();
        if (depends_on(result.max, loop_var).var) result.max = expr();
        return result;
      }

      void visit(const crop_dim* op) override {
        interval_expr bounds = mutate_crop_bounds(op->src, op->dim, op->bounds);
        stmt body = mutate(op->body);
        if (!bounds.same_as(op->bounds) || !body.same_as(op->body)) {
          set_result(crop_dim::make(op->sym, op->src, op->dim, std::move(bounds), std::move(body)));
        } else {
          set_result(op);
        }
      }
      void visit(const crop_buffer* op) override {
        box_expr bounds(op->bounds.size());
        bool changed = false;
        for (std::size_t d = 0; d < op->bounds.size(); ++d) {
          bounds[d] = mutate_crop_bounds(op->src, d, op->bounds[d]);
          changed = changed || !bounds[d].same_as(op->bounds[d]);
        }
        stmt body = mutate(op->body);
        if (changed || !body.same_as(op->body)) {
          set_result(crop_buffer::make(op->sym, op->src, std::move(bounds), std::move(body)));
        } else {
          set_result(op);
        }
      }
    };
    return m(buffers, loop_var).mutate(s);
  }

  // Attempts to remove dependencies on a loop variable `loop`. If unsuccessful, the original `body` is returned.
  stmt drop_loop(stmt body, var loop, const interval_expr& bounds, const expr& step) {
    scoped_trace trace("drop_loop");
    stmt result = body;
    std::vector<std::tuple<var, var, int, interval_expr>> new_crops;
    while (true) {
      // For now, we only handle crop_dim. I don't think crop_buffer can ever yield this simplification?
      if (const crop_dim* crop = result.as<crop_dim>()) {
        // If we can prove that the union of either the current and next iteration, or previous and current iteration,
        // is the whole iteration domain, then we can drop the loop. It's helpful to check both, because usually
        // clamps that make this proof hard only exist in one direction.
        interval_expr next_iter = substitute(crop->bounds, loop, expr(loop) + step);
        interval_expr prev_iter = substitute(crop->bounds, loop, expr(loop) - step);
        auto set_bounds_of_sym = set_value_in_scope(vars, loop, {bounds, alignment_type()});
        // TODO: Currently we only support crops that monotonically increase the crop bounds as the loop progresses.
        if (prove_true((next_iter.min > crop->bounds.min && crop->bounds.max + 1 >= next_iter.min) ||
                       (crop->bounds.min > prev_iter.min && prev_iter.max + 1 >= crop->bounds.min))) {
          result = crop->body;
          expr_info info_of_min, info_of_max;
          mutate(crop->bounds, &info_of_min, &info_of_max);
          // The union of all crop intervals over the loop is [min of lower bounds, max of upper bounds].
          interval_expr crop_bounds = {info_of_min.bounds.min, info_of_max.bounds.max};
          new_crops.emplace_back(crop->sym, crop->src, crop->dim, std::move(crop_bounds));
        } else {
          // This crop was not contiguous, we can't drop the loop.
          return body;
        }
      } else if (result.as<call_stmt>() || result.as<copy_stmt>()) {
        // We've found the actual body of the loop.
        break;
      } else {
        // TODO: We might be able to handle other cases too, like blocks of copies all to the same buffer (a
        // concatenate?).
        return body;
      }
    }
    // Rewrite the crops to cover the whole loop, and drop the loop.
    for (auto i = new_crops.rbegin(); i != new_crops.rend(); ++i) {
      result = crop_dim::make(std::get<0>(*i), std::get<1>(*i), std::get<2>(*i), std::get<3>(*i), result);
    }
    return result;
  }

  void visit(const loop* op) override {
    interval_expr bounds = mutate(op->bounds);
    expr step = mutate(op->step);
    expr max_workers = mutate(op->max_workers);

    // TODO: Try not to assume that step > 0.
    auto knowledge = learn_from_true(step > 0);

    if (prove_true(bounds.min > bounds.max)) {
      // This loop is dead.
      set_result(stmt());
      return;
    } else if (prove_true(bounds.min + step > bounds.max)) {
      // The loop only runs at most once. It's safe to run the body even if the loop is empty, because we assume we can
      // move loops freely in and out of calls, even if the buffers are empty.
      auto s = set_value_in_scope(vars, op->sym, expr_info::substitution(bounds.min));
      set_result(mutate(op->body));
      return;
    }

    for (auto& i : buffers) {
      if (i) ++i->loop_depth;
    }
    alignment_type alignment;
    if (auto cstep = as_constant(step)) alignment.modulus = *cstep;
    if (auto cmin = as_constant(bounds.min)) alignment.remainder = *cmin;
    // If we're in the body of the loop, then we know that bounds.max >= bounds.min.
    stmt body = mutate_with_bounds(op->body, op->sym, {bounds.min, mutate(max(bounds.min, bounds.max))}, alignment);
    for (auto& i : buffers) {
      if (i) --i->loop_depth;
    }
    scoped_trace trace("visit(const loop*)");
    if (!body.defined()) {
      set_result(stmt());
      return;
    } else if (!depends_on(body, op->sym).any()) {
      // The body does not depend on the loop, drop the loop.
      set_result(std::move(body));
      return;
    } else if (const block* b = body.as<block>()) {
      scoped_trace trace("licm");
      // This LICM is more aggressive than the typical compiler. Because we can freely add or remove loops around calls,
      // if we find a loop invariant stmt that consumes a loop variant stmt, we can try to force the loop varying stmt
      // to be loop invariant, and remove both from the loop.
      // These accumulate results in reverse order.
      // Here, we keep the original stmt, in case we need to put it back in the loop.
      std::vector<std::pair<stmt, stmt>> lifted;
      std::vector<stmt> loop_body;
      loop_body.reserve(b->stmts.size());

      // Find out if i produces something consumed by a loop invariant.
      for (auto ri = b->stmts.rbegin(); ri != b->stmts.rend(); ++ri) {
        stmt i = *ri;

        if (!depends_on(i, op->sym).var) {
          // i is loop invariant. Add it to the lifted result.
          lifted.push_back({i, i});
        } else {
          // i depends on the loop. We are effectively reordering result ahead of i, we need to make sure we can do
          // that.
          std::set<var> produced_by_i;
          buffers_accessed_via_aliases(i, /*consumed=*/false, produced_by_i);

          // The loop invariants might depend on i. If so, we need to figure out what to do.
          // We need to start with the first statement we lifted (lifted is in reverse order, so we insert this before
          // the first dependency.
          for (std::size_t j = lifted.size(); j > 0 && j <= lifted.size();) {
            std::set<var> consumed_by_j;
            buffers_accessed_via_aliases(lifted[j - 1].first, /*consumed=*/true, consumed_by_j);

            if (empty_intersection(produced_by_i, consumed_by_j)) {
              // This loop invariant is independent of i.
              --j;
              continue;
            }

            // j depends on i, so j is not loop invariant. Can we make i loop invariant? We can if we can delete the
            // references to the loop variable.
            stmt i_lifted = remove_loop_var_in_crop_bounds(i, op->sym);
            if (!depends_on(i_lifted, op->sym).var) {
              // We made i loop invariant, add it to the loop invariant result before it is used.
              lifted.insert(lifted.begin() + j, {mutate(i_lifted), i});
              --j;
              i = stmt();
            } else {
              // We can't delete the references to the loop variable here, so j is not loop invariant. Put the original
              // stmts back in the loop.
              // TODO: We could be a bit more careful here, and only put the stmts that actually depend on this stmt
              // back in the loop.
              std::transform(lifted.begin(), lifted.begin() + j, std::back_inserter(loop_body),
                  [](const auto& i) { return i.second; });
              lifted.erase(lifted.begin(), lifted.begin() + j);
            }
            break;
          }

          if (i.defined()) {
            // We didn't lift i, put it in the loop.
            loop_body.push_back(std::move(i));
          }
        }
      }
      if (!lifted.empty()) {
        // We found something to lift out of the loop.
        std::vector<stmt> result;
        result.reserve(lifted.size() + 1);
        for (auto i = lifted.rbegin(); i != lifted.rend(); ++i) {
          result.push_back(i->first);
        }
        std::reverse(loop_body.begin(), loop_body.end());
        result.push_back(
            mutate(loop::make(op->sym, std::move(max_workers), bounds, step, block::make(std::move(loop_body)))));
        set_result(block::make(std::move(result)));
        return;
      } else {
        // We didn't find anything to lift out of the loop, proceed on to other possible simplifications.
      }
    }

    std::vector<lifted_slice> lifted;
    lift_leading_slices(body, lifted, [&](const lifted_slice& s) {
      return !slice_depends_on(s, op->sym) && slice_is_pure(s) && !expr_depends_on(max_workers, s.sym) &&
             !expr_depends_on(bounds.min, s.sym) && !expr_depends_on(bounds.max, s.sym) &&
             !expr_depends_on(step, s.sym);
    });

    if (prove_true(max_workers == loop::serial)) {
      scoped_trace trace("drop_loop");
      // Due to either scheduling or other simplifications, we can end up with a loop that runs a single call or copy on
      // contiguous crops of a buffer. In these cases, we can drop the loop in favor of just calling the body on the
      // union of the bounds covered by the loop.
      stmt result = drop_loop(body, op->sym, bounds, step);
      if (!result.same_as(body)) {
        // Here we make the bounds of the loop such that the loop runs 0 or 1 times, depending on if the loop was empty.
        bounds = {bounds.min > bounds.max, 0};
        set_result(rewrap_slices(lifted, mutate(loop::make(op->sym, max_workers, bounds, 1, result))));
        return;
      }
    }

    if (lifted.empty() && bounds.same_as(op->bounds) && step.same_as(op->step) &&
        max_workers.same_as(op->max_workers) && body.same_as(op->body)) {
      set_result(op);
    } else {
      stmt lp = loop::make(op->sym, std::move(max_workers), std::move(bounds), std::move(step), std::move(body));
      set_result(rewrap_slices(lifted, std::move(lp)));
    }
  }

  void visit(const call_stmt* op) override {
    call_stmt::symbol_list inputs = to_vector(op->inputs);
    call_stmt::symbol_list outputs = to_vector(op->outputs);
    bool changed = false;
    auto visit_symbol_list = [&, this](call_stmt::symbol_list& list) {
      for (var& i : list) {
        var new_i = visit_symbol(i);
        if (new_i != i) {
          i = new_i;
          changed = true;
        }
      }
    };
    visit_symbol_list(inputs);
    visit_symbol_list(outputs);

    std::vector<expr> scalars = to_vector(op->scalars);
    for (expr& i : scalars) {
      expr new_i = mutate(i);
      if (!new_i.same_as(i)) {
        i = std::move(new_i);
        changed = true;
      }
    }
    if (changed) {
      set_result(call_stmt::make(op->target, std::move(inputs), std::move(outputs), std::move(scalars), *op->attrs));
    } else {
      set_result(op);
    }
  }

  void visit(const copy_stmt* op) override {
    var src = visit_symbol(op->src);
    var dst = visit_symbol(op->dst);
    var pad = visit_symbol(op->pad);

    std::vector<scoped_value_in_symbol_map<expr_info>> decls;
    for (var i : op->dst_x) {
      decls.push_back(set_value_in_scope(vars, i, std::nullopt));
    }

    std::vector<expr> src_x;
    src_x.reserve(op->src_x.size());
    bool changed = false;
    for (const expr& i : op->src_x) {
      src_x.push_back(mutate(i));
      changed = changed || !src_x.back().same_as(i);
    }

    if (changed || src != op->src || dst != op->dst || pad != op->pad) {
      set_result(copy_stmt::make(op->impl, src, std::move(src_x), dst, op->dst_x, pad));
    } else {
      set_result(op);
    }
  }

  void visit(const block* op) override {
    std::vector<stmt> stmts;
    stmts.reserve(op->stmts.size());
    bool changed = false;
    // Learn from checks in this scope and store the knowledge in k.
    knowledge k(vars, buffers);
    for (const stmt& s : op->stmts) {
      stmts.push_back(mutate(s));
      if (const check* c = stmts.back().as<check>()) {
        k.learn_from_true(c->condition);
      }
      changed = changed || !stmts.back().same_as(s);
    }

    stmt hoisted = hoist_block_slices(std::move(stmts), changed);
    if (!changed) {
      set_result(op);
    } else {
      set_result(std::move(hoisted));
    }
  }

  dim_info mutate_dim(const dim_expr& d) {
    // Mutate each field directly into `result`, capturing its bounds/alignment, then attach the (possibly
    // canonicalized) value.
    dim_info result;
    interval_expr bounds = mutate(d.bounds, &result.min, &result.max);
    expr stride = mutate(d.stride, &result.stride);
    expr fold_factor = mutate(d.fold_factor, &result.fold_factor);
    if (is_constant(fold_factor, dim::unfolded)) fold_factor = expr();
    if (fold_factor.defined() && !is_constant(fold_factor, 0) && !is_constant(stride, 0) &&
        !(is_constant(bounds.min, 0) && is_constant(bounds.max, 0)) &&
        prove_true(bounds.min / fold_factor == bounds.max / fold_factor))
      fold_factor = expr();
    if (is_constant(stride, dim::auto_stride)) stride = expr();
    result.min.set_value(bounds.min);
    result.max.set_value(bounds.max);
    result.stride.set_value(stride);
    result.fold_factor.set_value(fold_factor);
    return result;
  }

  template <typename T>
  bool mutate_buffer(const T* op, buffer_info& info) {
    scoped_trace trace("mutate_buffer");
    info = buffer_info();
    expr elem_size = mutate(op->elem_size, &info.elem_size);
    info.elem_size.set_value(elem_size);
    bool changed = !info.elem_size.value().same_as(op->elem_size);
    info.dims.reserve(op->dims.size());
    for (std::size_t d = 0; d < op->dims.size(); ++d) {
      info.dims.push_back(mutate_dim(op->dims[d]));
      changed = changed || !info.dims.back().value().same_as(op->dims[d]);
    }
    // Remove trailing broadcast dimensions.
    while (!info.dims.empty() && prove_constant_true(info.dims.back().value().is_broadcast())) {
      info.dims.pop_back();
      changed = true;
    }
    info.rank = info.dims.size();
    info.decl = stmt(op);
    return changed;
  }

  void visit(const allocate* op) override {
    buffer_info info;
    bool changed = mutate_buffer(op, info);
    stmt body = mutate_with_buffer(op, op->body, op->sym, info);
    scoped_trace trace("visit(const allocate*)");
    auto deps = depends_on(body, op->sym);
    if (!deps.any()) {
      set_result(std::move(body));
      return;
    } else if (!deps.buffer_data()) {
      // We only needed the buffer meta, not the allocation itself.
      set_result(mutate_with_buffer(nullptr, op->body, op->sym, std::move(info)));
      return;
    }

    stmt before, after;
    if (const block* b = body.as<block>()) {
      // Split the body into 3 parts: the part that depends on the allocation, and anything before or after that.
      const auto depends_on_alloc = [=](const stmt& s) { return depends_on(s, op->sym).any(); };
      auto end_before = std::find_if(b->stmts.begin(), b->stmts.end(), depends_on_alloc);
      if (end_before != b->stmts.end()) {
        before = block::make({b->stmts.begin(), end_before});
        auto end_body = std::find_if(b->stmts.rbegin(), b->stmts.rend(), depends_on_alloc).base();
        after = block::make({end_body, b->stmts.end()});
        body = block::make({end_before, end_body});
      } else {
        set_result(block::make({b->stmts.begin(), end_before}));
        return;
      }
    }

    std::vector<lifted_slice> lifted;
    bool stripped_any_iter = false;
    while (true) {
      lift_leading_slices(body, lifted,
          [&](const lifted_slice& s) { return !slice_depends_on(s, op->sym) && !buffer_info_depends_on(info, s.sym); });

      // If `op->sym` has no uses other than a leading slice, delete unfolded in-bounds sliced dimensions directly from
      // the allocation.
      lifted_slice s;
      stmt s_body;
      if (!as_slice(body, s, s_body) || s.src != op->sym || slice_at_depends_on(s, op->sym) ||
          (s.sym != op->sym && depends_on(s_body, op->sym).any())) {
        break;
      }

      std::vector<expr> s_at = s.at_vector();
      std::vector<bool> strip_dim(info.dims.size(), false);
      bool stripped_any = false;
      for (std::size_t d = 0; d < info.dims.size() && d < s_at.size(); ++d) {
        if (!s_at[d].defined() || expr_has_side_effects(s_at[d])) continue;
        const dim_expr dim_d = info.dims[d].value();
        if (expr_has_side_effects(dim_d.bounds.min) || expr_has_side_effects(dim_d.bounds.max) ||
            expr_has_side_effects(dim_d.stride) || expr_has_side_effects(dim_d.fold_factor)) {
          continue;
        }
        const bool unfolded = !dim_d.fold_factor.defined() || is_constant(dim_d.fold_factor, dim::unfolded) ||
                              is_constant(dim_d.fold_factor, 0);
        if (unfolded && dim_d.bounds.min.defined() && dim_d.bounds.max.defined() &&
            prove_true(dim_d.bounds.min <= s_at[d] && s_at[d] <= dim_d.bounds.max)) {
          strip_dim[d] = true;
          stripped_any = true;
        }
      }
      if (!stripped_any) break;

      changed = true;
      stripped_any_iter = true;
      std::vector<dim_info> new_dims;
      new_dims.reserve(info.dims.size());
      for (std::size_t d = 0; d < info.dims.size(); ++d) {
        if (!strip_dim[d]) new_dims.push_back(std::move(info.dims[d]));
      }
      // Trim newly exposed trailing broadcast dimensions (preserving folded dims).
      while (!new_dims.empty()) {
        const dim_expr last = new_dims.back().value();
        const bool unfolded = !last.fold_factor.defined() || is_constant(last.fold_factor, dim::unfolded) ||
                              is_constant(last.fold_factor, 0);
        if (unfolded && prove_constant_true(last.is_broadcast())) {
          new_dims.pop_back();
        } else {
          break;
        }
      }
      info.dims = std::move(new_dims);
      info.rank = static_cast<int>(info.dims.size());

      std::vector<expr> rem_at;
      rem_at.reserve(s_at.size());
      for (std::size_t d = 0; d < s_at.size(); ++d) {
        if (d < strip_dim.size() && strip_dim[d]) continue;
        rem_at.push_back(std::move(s_at[d]));
      }
      while (!rem_at.empty() && !rem_at.back().defined()) {
        rem_at.pop_back();
      }
      if (rem_at.empty()) {
        body = (s.sym == op->sym) ? std::move(s_body) : substitute(s_body, s.sym, op->sym);
        continue;
      } else {
        int rem_count = 0;
        for (const expr& e : rem_at) {
          if (e.defined()) ++rem_count;
        }
        if (rem_count == 1) {
          int d = static_cast<int>(rem_at.size()) - 1;
          body = slice_dim::make(s.sym, op->sym, d, rem_at[d], std::move(s_body));
        } else {
          body = slice_buffer::make(s.sym, op->sym, std::move(rem_at), std::move(s_body));
        }
        break;
      }
    }

    // If stripping exposed a block whose leading/trailing statements do not use `op->sym`,
    // split them outside the allocation (inside `lifted`) so a second pass is idempotent.
    stmt inner_before, inner_after;
    if (stripped_any_iter) {
      if (const block* b = body.as<block>()) {
        const auto depends_on_alloc = [=](const stmt& s) { return depends_on(s, op->sym).any(); };
        auto end_before = std::find_if(b->stmts.begin(), b->stmts.end(), depends_on_alloc);
        if (end_before != b->stmts.end()) {
          inner_before = block::make({b->stmts.begin(), end_before});
          auto end_body = std::find_if(b->stmts.rbegin(), b->stmts.rend(), depends_on_alloc).base();
          inner_after = block::make({end_body, b->stmts.end()});
          body = block::make({end_before, end_body});
        }
      }
    }

    if (is_zero(info.elem_size.value())) {
      // This buffer doesn't actually allocate any memory, we might be able to rewrite it as a constant.
      std::vector<slinky::dim> dims(info.dims.size());
      bool all_constants = true;
      for (std::size_t d = 0; d < info.dims.size(); ++d) {
        const dim_expr& dim_d = info.dims[d].value();
        auto min = as_constant(dim_d.bounds.min);
        auto max = as_constant(dim_d.bounds.max);
        auto stride = dim_d.stride.defined() ? as_constant(dim_d.stride) : std::optional<index_t>(0);
        auto fold_factor = dim_d.fold_factor.defined() ? as_constant(dim_d.fold_factor)
                                                       : std::optional<index_t>(slinky::dim::unfolded);
        if (min && max && stride && fold_factor) {
          dims[d].set_bounds(*min, *max);
          dims[d].set_stride(*stride);
          dims[d].set_fold_factor(*fold_factor);
        } else {
          all_constants = false;
          break;
        }
      }
      if (all_constants) {
        raw_buffer_ptr buf = raw_buffer::make(dims.size(), 0, dims.empty() ? nullptr : dims.data());
        stmt inner = block::make({std::move(inner_before),
            let_stmt::make(op->sym, constant_buffer::make(std::move(buf)), std::move(body)), std::move(inner_after)});
        set_result(block::make({std::move(before), rewrap_slices(lifted, std::move(inner)), std::move(after)}));
        return;
      }
    }

    if (changed || !lifted.empty() || !body.same_as(op->body)) {
      stmt inner = block::make({std::move(inner_before),
          allocate::make(op->sym, op->storage, info.elem_size.value(), info.dim_exprs(), std::move(body)),
          std::move(inner_after)});
      set_result(block::make({std::move(before), rewrap_slices(lifted, std::move(inner)), std::move(after)}));
    } else {
      set_result(op);
    }
  }

  // If d is equal to buffer_dim(sym, x), return x, otherwise return -1.
  int is_buffer_dim(const dim_expr& d, var sym) {
    if (is_variable(d.bounds.min, sym, buffer_field::min)) {
      int dim = d.bounds.min.as<variable>()->dim;
      if (is_variable(d.bounds.max, sym, buffer_field::max, dim) &&
          is_variable(d.stride, sym, buffer_field::stride, dim) &&
          is_variable(d.fold_factor, sym, buffer_field::fold_factor, dim)) {
        return dim;
      }
    }
    return -1;
  }

  // Returns true if x is equivalent to a variable (sym, field, dim).
  bool is_buffer_meta(
      const expr& x, const expr& value, var sym, buffer_field field, int dim, const expr& def = expr()) {
    if (!x.defined() && !value.defined()) return true;
    if (is_variable(x, sym, field, dim)) return true;
    expr effective_value = value.defined() ? value : variable::make(sym, field, dim);
    if (prove_true(x == effective_value)) return true;
    if (!x.defined() && def.defined() && prove_true(effective_value == def)) return true;
    return false;
  }

  // Returns true if d can be represented as buffer_dim(sym, dim)
  bool is_buffer_dim(const dim_expr& d, const dim_expr& src, var sym, int dim) {
    return is_buffer_meta(d.bounds.min, src.bounds.min, sym, buffer_field::min, dim) &&
           is_buffer_meta(d.bounds.max, src.bounds.max, sym, buffer_field::max, dim) &&
           is_buffer_meta(d.stride, src.stride, sym, buffer_field::stride, dim, slinky::dim::auto_stride) &&
           is_buffer_meta(d.fold_factor, src.fold_factor, sym, buffer_field::fold_factor, dim, slinky::dim::unfolded);
  }

  // If we know that buffer metadata has some values, rewrite references to that dim to use buffer intrinsics
  // when those references use the same values.
  void canonicalize_buffer_meta(expr_info& x, const expr& value, buffer_field field, var sym) {
    expr v = x.value();
    if (v.defined() && !is_variable(v, sym, field) && prove_true(v == value)) {
      x = variable::make(sym, field);
    }
  }
  void canonicalize_buffer(buffer_info& buf, const buffer_info& src, var sym) {
    scoped_trace trace("canonicalize_buffer");
    canonicalize_buffer_meta(buf.elem_size, src.elem_size.value(), buffer_field::elem_size, sym);
    for (int buf_d = 0; buf_d < static_cast<int>(buf.dims.size()); ++buf_d) {
      dim_expr d = buf.dims[buf_d].value();
      // Try buf_d first, to prefer making identical buffers.
      if (buf_d < static_cast<int>(src.dims.size()) && is_buffer_dim(d, src.dims[buf_d].value(), sym, buf_d)) {
        buf.dims[buf_d] = dim_info(buffer_dim(sym, buf_d));
      } else {
        for (int src_d = 0; src_d < static_cast<int>(src.dims.size()); ++src_d) {
          if (src_d != buf_d && is_buffer_dim(d, src.dims[src_d].value(), sym, src_d)) {
            buf.dims[buf_d] = dim_info(buffer_dim(sym, src_d));
            break;
          }
        }
      }
    }
  }

  // make_buffers without a base describe the bounds of allocations, and can be deeply nested. They are (almost?) always
  // unused, or only their metadata is used. To avoid deep recursion, we handle nested make_buffers without a base in a
  // loop. This is equivalent to running the beginning of `visit_make_buffer` for each of them.
  void visit_make_buffer_no_base(const make_buffer* op) {
    std::vector<const make_buffer*> ops;
    for (const make_buffer* i = op; i && !i->base.defined(); i = i->body.as<make_buffer>()) {
      ops.push_back(i);
    }
    // Find the dependencies of the body of each make_buffer on its buffer at once, to avoid traversing the inner
    // make_buffers once per make_buffer. The body of ops[i] is the declarations of ops[i + 1...], and the body of the
    // innermost make_buffer. If a buffer is shadowed, depends_on attributes uses to the innermost declaration.
    std::vector<depends_on_result> deps(ops.size());
    std::vector<std::pair<var, depends_on_result&>> deps_map;
    deps_map.reserve(ops.size());
    for (std::size_t i = 0; i < ops.size(); ++i) {
      deps_map.push_back({ops[i]->sym, deps[i]});
    }
    span<std::pair<var, depends_on_result&>> deps_span(deps_map);
    depends_on(ops.back()->body, deps_span);
    for (std::size_t i = 1; i < ops.size(); ++i) {
      span<std::pair<var, depends_on_result&>> outer = deps_span.subspan(0, i);
      depends_on(ops[i]->elem_size, outer);
      for (const dim_expr& d : ops[i]->dims) {
        depends_on(d.bounds.min, outer);
        depends_on(d.bounds.max, outer);
        depends_on(d.stride, outer);
        depends_on(d.fold_factor, outer);
      }
    }

    std::vector<scoped_value_in_symbol_map<buffer_info>> substituted;
    substituted.reserve(ops.size());
    std::size_t i = 0;
    for (; i < ops.size(); ++i) {
      if (!deps[i].any()) {
        // This make_buffer is unused.
        continue;
      } else if (!can_substitute_buffer(deps[i])) {
        break;
      }
      // We only needed the buffer meta, not the buffer itself.
      buffer_info info;
      mutate_buffer(ops[i], info);
      substituted.push_back(set_buffer_in_scope(nullptr, ops[i]->sym, var(), std::move(info)));
    }
    if (i < ops.size()) {
      // We need to declare this buffer. This should be rare, so we just use the recursive implementation.
      visit_make_buffer(ops[i]);
    } else {
      mutate_and_set_result(ops.back()->body);
    }
    // Exit the scopes innermost first, because these buffers might shadow each other.
    while (!substituted.empty()) {
      substituted.pop_back();
    }
  }

  void visit(const make_buffer* op) override {
    if (!op->base.defined()) {
      visit_make_buffer_no_base(op);
    } else {
      visit_make_buffer(op);
    }
  }

  void visit_make_buffer(const make_buffer* op) {
    // To avoid redundant nested simplifications, try to substitute the buffer both before and after mutating the body.
    // TODO: It may be impossible for depends_on_result::buffer_data() to change due to simplification, so the second
    // check below could be unnecessary.
    auto deps = depends_on(op->body, op->sym);
    if (!deps.any()) {
      mutate_and_set_result(op->body);
      return;
    }

    expr base = mutate(op->base);
    buffer_info info;
    bool changed = mutate_buffer(op, info);

    if (can_substitute_buffer(deps)) {
      // We only needed the buffer meta, not the buffer itself.
      set_result(mutate_with_buffer(nullptr, op->body, op->sym, find_buffer_data_dependency(base), std::move(info)));
      return;
    }

    if (const call* bc = as_intrinsic(base, intrinsic::buffer_at)) {
      // Check if this make_buffer is equivalent to transpose, slice_buffer or crop_buffer
      auto src_buf = as_variable(bc->args[0]);
      assert(src_buf);

      const std::optional<buffer_info>& src_info = buffers[*src_buf];
      if (src_info) {
        // Before trying to do anything, try to normalize the dimensions to be in terms of src_buf metadata.
        canonicalize_buffer(info, *src_info, *src_buf);
      }

      // The known exact values of the buffer metadata, for the structural checks below.
      std::vector<dim_expr> dims = info.dim_exprs();
      expr elem_size = info.elem_size.value();

      auto make_truncate = [&](var src, int rank, stmt body) {
        if (src_info && src_info->rank <= rank) {
          // We know all the dims, and the rank is already what we want to truncate to.
          return body;
        }
        // In this special case, we allow shadowing.
        return transpose::make_truncate(src, src, rank, std::move(body));
      };

      if (match(elem_size, buffer_elem_size(*src_buf))) {
        // To be a slice, we need every dimension that is present in the buffer_at call to be skipped, and the rest of
        // the dimensions to be identity.
        auto is_slice = [&]() {
          int dim = 0;
          int slice_rank = 0;
          int at_rank = std::count_if(bc->args.begin() + 1, bc->args.end(), [](const expr& i) { return i.defined(); });
          for (int d = 0; d < static_cast<int>(dims.size() + at_rank); ++d) {
            if (d + 1 < static_cast<index_t>(bc->args.size()) && bc->args[d + 1].defined()) {
              // Skip this dimension.
              ++dim;
            } else if (slice_rank < static_cast<int>(dims.size())) {
              // This arg is undefined. We need to find the next dimension here to be a slice.
              if (is_buffer_dim(dims[slice_rank++], *src_buf) != dim++) return false;
            } else {
              return false;
            }
          }
          return slice_rank == static_cast<int>(dims.size());
        };
        if (is_slice()) {
          // make_buffer drops trailing dims, do the same here.
          stmt body = make_truncate(op->sym, dims.size(), op->body);
          std::vector<expr> at(bc->args.begin() + 1, bc->args.end());
          set_result(mutate(slice_buffer::make(op->sym, *src_buf, std::move(at), std::move(body))));
          return;
        }

        // To be a crop, we need dimensions to either be identity, or the buffer_at argument is the same as the min.
        auto is_crop = [&]() {
          if (bc->args.size() > dims.size() + 1) return false;
          for (index_t d = 0; d < static_cast<index_t>(dims.size()); ++d) {
            if (!is_variable(dims[d].stride, *src_buf, buffer_field::stride, d) ||
                !is_variable(dims[d].fold_factor, *src_buf, buffer_field::fold_factor, d)) {
              return false;
            }

            // If the argument to buffer_at is defined, we need the min to be the same as the argument.
            // If it is not defined, it must be buffer_min(buf, d).
            bool has_at_d = d + 1 < static_cast<index_t>(bc->args.size()) && bc->args[d + 1].defined();
            expr crop_min = has_at_d ? bc->args[d + 1] : buffer_min(*src_buf, d);
            if (!match(dims[d].bounds.min, crop_min)) {
              return false;
            }
          }
          return true;
        };
        if (is_crop()) {
          // make_buffer drops trailing dims, do the same here.
          stmt body = make_truncate(op->sym, dims.size(), op->body);
          set_result(mutate(crop_buffer::make(op->sym, *src_buf, dims_bounds(dims), std::move(body))));
          return;
        }

        // To be a transpose, we need buffer_at to be the base of src_buf, and each dimension to be a dimension of the
        // original buffer, or a broadcast.
        // TODO: This could probably be built into the slice check above.
        std::vector<int> permutation;
        auto is_transpose = [&]() {
          if (bc->args.size() != 1) return false;
          permutation.reserve(dims.size());
          for (std::size_t d = 0; d < dims.size(); ++d) {
            int dim = is_buffer_dim(dims[d], *src_buf);
            if (dim >= 0) {
              permutation.push_back(dim);
            } else if (prove_constant_true(dims[d].is_broadcast())) {
              permutation.push_back(transpose::new_dim);
            } else {
              return false;
            }
          }
          return true;
        };
        if (is_transpose()) {
          set_result(mutate(transpose::make(op->sym, *src_buf, std::move(permutation), op->body)));
          return;
        }
      }
    }

    stmt body = mutate_with_buffer(op, op->body, op->sym, find_buffer_data_dependency(base), info);
    scoped_trace trace("visit(const make_buffer*)");

    std::vector<lifted_slice> lifted;
    lift_leading_slices(body, lifted, [&](const lifted_slice& s) {
      return !slice_depends_on(s, op->sym) && !expr_depends_on(base, s.sym) && !buffer_info_depends_on(info, s.sym);
    });

    changed = changed || !base.same_as(op->base);
    auto make_make_buffer = [&](stmt body) {
      auto deps = depends_on(body, op->sym);
      if (!deps.any()) {
        // This make_buffer is unused.
        return body;
      } else if (can_substitute_buffer(deps)) {
        // We only needed the buffer meta, not the buffer itself.
        return mutate_with_buffer(nullptr, body, op->sym, find_buffer_data_dependency(base), info);
      } else if (changed || !lifted.empty() || !body.same_as(op->body)) {
        return make_buffer::make(op->sym, base, info.elem_size.value(), info.dim_exprs(), std::move(body));
      } else {
        return stmt(op);
      }
    };

    set_result(rewrap_slices(lifted, lift_decl_invariants(body, op->sym, make_make_buffer)));
  }

  void visit(const constant_buffer* op) override {
    if (op->value && op->value->rank > 0 && op->value->dims[op->value->rank - 1] == dim::broadcast()) {
      std::size_t new_rank = op->value->rank;
      while (new_rank > 0 && op->value->dims[new_rank - 1] == dim::broadcast()) {
        --new_rank;
      }
      auto view = make_derived_constant_buffer(op->value, op->value->base, op->value->elem_size,
          std::vector<slinky::dim>(op->value->dims, op->value->dims + new_rank));
      expr res = constant_buffer::make(std::move(view));
      set_result(res, {point(res), alignment_type()});
      return;
    }
    set_result(op, {point(expr(op)), alignment_type()});
  }

  std::optional<buffer_info> get_buffer_info(var buf) {
    std::optional<buffer_info> info = buffers[buf];
    if (!info) info = buffer_info(buf);
    return info;
  }

  template <typename T>
  static void enumerate_bounds(expr x, std::set<expr, node_less>& bounds, index_t offset = 0) {
    if (const add* a = x.as<add>()) {
      if (auto c = as_constant(a->b)) {
        // Remove constant adds and remember the offset for later.
        x = a->a;
        offset += *c;
      }
    }
    auto add_offset = [offset](expr x) {
      return offset ? simplify(static_cast<const class add*>(nullptr), std::move(x), offset) : x;
    };
    if (const T* t = x.as<T>()) {
      enumerate_bounds<T>(t->a, bounds, offset);
      enumerate_bounds<T>(t->b, bounds, offset);
    } else if (const class select* s = x.as<class select>()) {
      // Move constants into select here.
      if (offset) {
        bounds.insert(select(s->condition, add_offset(s->true_value), add_offset(s->false_value)));
      } else {
        bounds.insert(x);
      }
    } else if (x.defined()) {
      bounds.insert(add_offset(std::move(x)));
    }
  }

  template <typename T>
  expr remove_redundant_bounds(expr x, const std::set<expr, node_less>& bounds, const expr& def) {
    auto is_redundant = [&](const expr& x) {
      // A bound x is redundant if the bounds already have a value i such that T(x, i) == i
      for (const expr& i : bounds) {
        if (std::is_same<T, class min>::value && prove_true(i <= x)) return true;
        if (std::is_same<T, class max>::value && prove_true(i >= x)) return true;
      }
      return false;
    };
    if (const T* t = x.as<T>()) {
      bool a_redundant = is_redundant(t->a);
      bool b_redundant = is_redundant(t->b);
      if (a_redundant && b_redundant) {
        return def;
      } else if (a_redundant) {
        return remove_redundant_bounds<T>(t->b, bounds, def);
      } else if (b_redundant) {
        return remove_redundant_bounds<T>(t->a, bounds, def);
      }
    } else {
      if (is_redundant(x)) return def;
    }
    if (const add* xa = x.as<add>()) {
      if (as_constant(xa->b)) {
        // We have T(x + y, b). We can rewrite to T(x, b - y) + y, and if we can eliminate the bound, the whole
        // bound is redundant.
        for (const expr& i : bounds) {
          expr removed = remove_redundant_bounds<T>(xa->a, {mutate(i - xa->b)}, def - xa->b);
          if (!removed.same_as(xa->a)) {
            return std::move(removed) + xa->b;
          }
        }
      }
    } else if (const div* xa = x.as<div>()) {
      if (as_constant(xa->b)) {
        // We have T(x / y, b). We can rewrite to T(x, b * y) / y, and if we can eliminate the bound, the whole
        // bound is redundant.
        for (const expr& i : bounds) {
          expr removed = remove_redundant_bounds<T>(xa->a, {mutate(i * xa->b)}, def * xa->b);
          if (!removed.same_as(xa->a)) {
            return std::move(removed) / xa->b;
          }
        }
      }
    } else if (const mul* xa = x.as<mul>()) {
      if (as_constant(xa->b)) {
        // We have T(x * y, b). We can do something similar to the above, but we need to be careful because division
        // is not invertible. Since we're looking for bounds, we can use a conservative rounding. If we're looking for
        // redundant mins, we should round up, and redundant maxes should round down.
        for (const expr& i : bounds) {
          auto div = [](const expr& a, const expr& b) {
            return std::is_same<T, class min>::value ? ceil_div(a, b) : floor_div(a, b);
          };
          expr removed = remove_redundant_bounds<T>(xa->a, {mutate(div(i, xa->b))}, div(def, xa->b));
          if (!removed.same_as(xa->a)) {
            return std::move(removed) * xa->b;
          }
        }
      }
    } else if (const class select* xs = x.as<class select>()) {
      for (const expr& i : bounds) {
        if (const class select* bs = i.as<class select>()) {
          if (match(xs->condition, bs->condition)) {
            // We have T(select(c, xt, xf), select(c, bt, bf)), rewrite to select(c, T(xt, bt), T(xf, bf)) and attempt
            // to eliminate bounds.
            expr t = remove_redundant_bounds<T>(xs->true_value, {bs->true_value}, def);
            expr f = remove_redundant_bounds<T>(xs->false_value, {bs->false_value}, def);
            if (!t.same_as(xs->true_value) || !f.same_as(xs->false_value)) {
              return select(xs->condition, std::move(t), std::move(f));
            }
          }
        }
      }
      // Also try select(x, T(xt, b), T(xf, b))
      expr t = remove_redundant_bounds<T>(xs->true_value, bounds, def);
      expr f = remove_redundant_bounds<T>(xs->false_value, bounds, def);
      if (!t.same_as(xs->true_value) || !f.same_as(xs->false_value)) {
        return select(xs->condition, std::move(t), std::move(f));
      }
    }
    return x;
  }

  interval_expr mutate_crop_bounds(const interval_expr& crop, var buf, int dim, interval_expr& buffer) {
    if (!crop.min.defined() && !crop.max.defined()) return crop;
    scoped_trace trace("mutate_crop_bounds");

    interval_expr result = mutate(crop);

    // Find and remove redundant clamps in the crop bounds.
    // TODO: This seems like a hack. We should be able to do this with the simplifier itself. We basically want to do
    // something like:
    //
    //   result = simplify(result & x, {{x, buffer}})
    //
    // and then remove the clamps of x. But this is pretty tricky.
    std::set<expr, node_less> mins;
    std::set<expr, node_less> maxs;
    enumerate_bounds<class max>(buffer.min, mins);
    enumerate_bounds<class min>(buffer.max, maxs);
    interval_expr deduped = {
        remove_redundant_bounds<class max>(result.min, mins, buffer_min(buf, dim)),
        remove_redundant_bounds<class min>(result.max, maxs, buffer_max(buf, dim)),
    };
    if (!deduped.same_as(result)) {
      result = mutate(deduped);
    }

    // We might have written a select into an interval that tries to preserve the empty-ness of the interval.
    // But this might be unnecessary. Try to remove unnecessary selects here.
    rewrite::pattern_wildcard<0> x;
    rewrite::pattern_wildcard<1> y;
    rewrite::pattern_wildcard<2> z;
    rewrite::pattern_wildcard<3> w;
    rewrite::match_context ctx;
    if (match(ctx, select(x < y, z, w), result.min)) {
      if (is_variable(ctx.matched(x), buf, buffer_field::max, dim) &&
          is_variable(ctx.matched(y), buf, buffer_field::min, dim)) {
        // This select is a check that the dimension we are cropping is empty.
        // If the buffer is empty, it doesn't matter what we do, the resulting crop will still be empty, so we can
        // just take the new min.
        result.min = ctx.matched(w);
      }
    } else if (match(ctx, x + min(y, z), result.min)) {
      // This is the same as above, but the select was simplified.
      if (is_variable(ctx.matched(y), buf, buffer_field::max, dim) || match(ctx.matched(y), result.max)) {
        result.min = mutate(ctx.matched(x) + ctx.matched(z));
      } else if (is_variable(ctx.matched(z), buf, buffer_field::max, dim) || match(ctx.matched(z), result.max)) {
        result.min = mutate(ctx.matched(x) + ctx.matched(y));
      }
    }

    // The default value of the buffer bounds is the min/max of the buffer itself.
    expr buf_min = buffer.min.defined() ? buffer.min : buffer_min(buf, dim);
    expr buf_max = buffer.max.defined() ? buffer.max : buffer_max(buf, dim);

    if (result.min.defined() && prove_true(result.min <= buf_min)) result.min = expr();
    if (result.max.defined() && prove_true(result.max >= buf_max)) result.max = expr();

    // TODO: I think it might be possible to avoid generating these min/max + mutate in some cases.
    if (result.min.defined()) buffer.min = mutate(max(buf_min, result.min));
    if (result.max.defined()) buffer.max = mutate(min(buf_max, result.max));

    return result;
  }

  static bool crop_needed(const depends_on_result& deps) {
    // We don't need a crop if the buffer is only used as an input to a call. But we do need the crop if it is used as
    // an input to a copy, which uses the bounds of the input for padding.
    return deps.buffer_output || deps.buffer_src || deps.buffer_dst || deps.buffer_bounds;
  }

  void visit_crop(const base_stmt_node* op, var op_sym, var op_src, box_expr op_bounds, stmt op_body) {
    std::optional<buffer_info> info = get_buffer_info(op_src);

    while (info && info->decl.defined() && info->loop_depth == 0) {
      if (const crop_buffer* c = info->decl.as<crop_buffer>()) {
        // Substitute the outer crop bounds into this crop's bounds.
        auto c_dims = make_dims_from_bounds(c->bounds);
        for (interval_expr& i : op_bounds) {
          i = substitute_buffer(i, op_src, c_dims, c->sym);
        }
        // Nested crops of the same buffer, and the crop isn't used.
        op_bounds.resize(std::max(op_bounds.size(), c->bounds.size()));
        op_bounds = to_vector(c->bounds) & op_bounds;
        op_src = c->src;
        info = get_buffer_info(op_src);
        op = nullptr;
      } else if (const crop_dim* c = info->decl.as<crop_dim>()) {
        // Substitute the outer crop bounds into this crop's bounds.
        auto c_dims = make_dims_from_bounds(c->dim, c->bounds);
        for (interval_expr& i : op_bounds) {
          i = substitute_buffer(i, op_src, c_dims, c->sym);
        }
        // Nested crops of the same buffer, and the crop isn't used.
        op_bounds.resize(std::max<int>(op_bounds.size(), c->dim + 1));
        op_bounds[c->dim] = c->bounds & op_bounds[c->dim];
        op_src = c->src;
        info = get_buffer_info(op_src);
        op = nullptr;
      } else {
        break;
      }
    }

    const_raw_buffer_ptr src_constant = info ? info->constant : nullptr;
    if (info) info->constant = nullptr;

    // If possible, rewrite crop_buffer of one dimension to crop_dim.
    bool changed = op == nullptr;
    box_expr bounds(op_bounds.size());
    // Remove crops of trailing broadcast dimensions.
    if (info && info->rank >= 0 && static_cast<int>(bounds.size()) > info->rank) {
      bounds.resize(info->rank);
    }

    for (index_t i = 0; i < static_cast<index_t>(bounds.size()); ++i) {
      if (i < static_cast<index_t>(info->dims.size()) && prove_constant_true(info->dims[i].value().is_broadcast())) {
        bounds[i] = {expr(), expr()};
      } else {
        dim_info& di = info->dim(i);
        // `mutate_crop_bounds` reads and updates the known min/max of this dimension as it narrows the crop.
        interval_expr buffer = {di.min.value(), di.max.value()};
        bounds[i] = mutate_crop_bounds(op_bounds[i], op_src, i, buffer);
        di.min = buffer.min;
        di.max = buffer.max;
      }
      changed = changed || !bounds[i].same_as(op_bounds[i]);
    }

    // Remove trailing undefined bounds.
    while (!bounds.empty() && !bounds.back().min.defined() && !bounds.back().max.defined()) {
      bounds.pop_back();
    }

    if (bounds.empty()) {
      // This crop was a no-op.
      if (op_src != op_sym) {
        auto s = set_value_in_scope(vars, op_sym, expr_info::substitution(variable::make(op_src)));
        set_result(mutate(op_body));
      } else {
        set_result(mutate(op_body));
      }
      return;
    }

    if (src_constant) {
      bool all_constant = true;
      for (const interval_expr& b : bounds) {
        if ((b.min.defined() && !as_constant(b.min)) || (b.max.defined() && !as_constant(b.max))) {
          all_constant = false;
          break;
        }
      }
      if (all_constant) {
        raw_buffer tmp = *src_constant;
        std::vector<slinky::dim> new_dims(src_constant->dims, src_constant->dims + src_constant->rank);
        tmp.dims = new_dims.empty() ? nullptr : new_dims.data();
        const std::size_t crop_rank = std::min(bounds.size(), new_dims.size());
        for (std::size_t d = 0; d < crop_rank; ++d) {
          if (bounds[d].min.defined() || bounds[d].max.defined()) {
            const index_t lo = bounds[d].min.defined() ? *as_constant(bounds[d].min) : tmp.dims[d].min();
            const index_t hi = bounds[d].max.defined() ? *as_constant(bounds[d].max) : tmp.dims[d].max();
            tmp.crop(d, lo, hi);
          }
        }
        const_raw_buffer_ptr folded =
            make_derived_constant_buffer(std::move(src_constant), tmp.base, tmp.elem_size, std::move(new_dims));
        buffer_info folded_info(folded);
        stmt body = mutate_with_buffer(nullptr, op_body, op_sym, std::move(folded_info));
        auto deps = depends_on(body, op_sym);
        if (!deps.any()) {
          set_result(std::move(body));
        } else if (!crop_needed(deps)) {
          set_result(substitute(body, op_sym, op_src));
        } else {
          set_result(let_stmt::make(op_sym, constant_buffer::make(std::move(folded)), std::move(body)));
        }
        return;
      }
    }

    stmt body = mutate_with_buffer(op, op_body, op_sym, op_src, std::move(info));
    scoped_trace trace("visit_crop");
    auto deps = depends_on(body, op_sym);
    if (!deps.any()) {
      set_result(std::move(body));
      return;
    } else if (!crop_needed(deps)) {
      set_result(substitute(body, op_sym, op_src));
      return;
    }

    std::vector<lifted_slice> lifted;
    lift_leading_slices(body, lifted, [&](const lifted_slice& s) {
      return !slice_depends_on(s, op_sym) && s.sym != op_src && !bounds_depend_on(bounds, s.sym);
    });

    // Commute `y = crop(x, bounds) { z = slice(y, at) { inner } }` to `y = slice(x, at) { z = crop(y, new_bounds) }`
    // when `y` has no other non-metadata uses (any remaining `buffer_dims` uses on unsliced dims are remapped to `z`)
    // and every cropped sliced dim provably contains its slice coordinate.
    {
      lifted_slice s;
      stmt s_body;
      if (as_slice(body, s, s_body) && s.src == op_sym && slice_is_pure(s) && !slice_at_depends_on(s, op_sym)) {
        depends_on_result s_body_deps = (s.sym == op_sym) ? depends_on_result{} : depends_on(s_body, op_sym);
        if (!s_body_deps.buffer_data() && !s_body_deps.var) {
          std::vector<expr> s_at = s.at_vector();
          bool can_commute = !bounds_depend_on(bounds, op_sym);
          for (std::size_t d = 0; can_commute && d < bounds.size(); ++d) {
            if (d < s_at.size() && s_at[d].defined() && (bounds[d].min.defined() || bounds[d].max.defined())) {
              if (expr_has_side_effects(bounds[d].min) || expr_has_side_effects(bounds[d].max) ||
                  !prove_true(bounds[d].contains(s_at[d]))) {
                can_commute = false;
                break;
              }
            }
          }
          if (can_commute && s_body_deps.any()) {
            stmt remapped = unsliced_buffer_dim_remapper(op_sym, s.sym, s_at).mutate(s_body);
            if (depends_on(remapped, op_sym).any()) {
              can_commute = false;
            } else {
              s_body = std::move(remapped);
            }
          }
          if (can_commute) {
            box_expr new_bounds;
            new_bounds.reserve(bounds.size());
            for (std::size_t d = 0; d < bounds.size(); ++d) {
              if (d < s_at.size() && s_at[d].defined()) continue;
              new_bounds.push_back(bounds[d]);
            }
            while (!new_bounds.empty() && !new_bounds.back().min.defined() && !new_bounds.back().max.defined()) {
              new_bounds.pop_back();
            }
            stmt inner_crop = new_bounds.empty()
                                  ? (s.sym == op_sym ? std::move(s_body) : substitute(s_body, s.sym, op_sym))
                                  : crop_buffer::make(s.sym, op_sym, std::move(new_bounds), std::move(s_body));
            lifted_slice outer_slice = s;
            outer_slice.sym = op_sym;
            outer_slice.src = op_src;
            set_result(rewrap_slices(lifted, mutate(outer_slice.wrap(std::move(inner_crop)))));
            return;
          }
        }
      }
    }

    // If this was a crop_buffer, and we only have one dim, we're going to change it to a crop_dim.
    const int dims_count = std::count_if(
        bounds.begin(), bounds.end(), [](const interval_expr& i) { return i.min.defined() || i.max.defined(); });
    changed = changed || (dims_count == 1 && op->type != crop_dim::static_type) || !body.same_as(op_body);

    auto make_crop = [&](const stmt& body) -> stmt {
      if (const crop_dim* c = body.as<crop_dim>()) {
        if (dims_count == 1 && static_cast<int>(bounds.size()) == c->dim + 1 && c->src == op_src &&
            match(c->bounds, bounds.back())) {
          // This is an identical crop, re-use the buffer.
          return crop_dim::make(op_sym, c->src, c->dim, c->bounds, substitute(c->body, c->sym, op_sym));
        }
      } else if (const crop_buffer* c = body.as<crop_buffer>()) {
        if (c->src == op_src && match(c->bounds, bounds)) {
          // This is an identical crop, re-use the buffer.
          return crop_buffer::make(op_sym, c->src, c->bounds, substitute(c->body, c->sym, op_sym));
        }
      }

      if (!changed && body.same_as(op_body)) {
        return stmt(op);
      } else if (dims_count == 1) {
        // This crop is of one dimension, replace it with crop_dim.
        // We removed undefined trailing bounds, so this must be the dim we want.
        int d = static_cast<int>(bounds.size()) - 1;
        return crop_dim::make(op_sym, op_src, d, bounds[d], body);
      } else {
        return crop_buffer::make(op_sym, op_src, bounds, body);
      }
    };

    set_result(rewrap_slices(lifted, lift_decl_invariants(body, op_sym, make_crop)));
  }

  void visit(const crop_buffer* op) override {
    var src = visit_symbol(op->src);
    visit_crop(src == op->src ? op : nullptr, op->sym, src, to_vector(op->bounds), op->body);
  }

  void visit(const crop_dim* op) override {
    var src = visit_symbol(op->src);
    box_expr bounds(op->dim + 1);
    bounds[op->dim] = op->bounds;
    visit_crop(src == op->src ? op : nullptr, op->sym, src, std::move(bounds), op->body);
  }

  bool prove_slice_unaffected_by_crop(span<interval_expr> bounds, span<expr> at) {
    for (size_t dim = at.size(); dim < bounds.size(); ++dim) {
      if (bounds[dim].min.defined() || bounds[dim].max.defined()) {
        return false;
      }
    }
    for (size_t dim = 0; dim < std::min(bounds.size(), at.size()); ++dim) {
      if (!prove_true(bounds[dim].contains(at[dim]))) {
        return false;
      }
    }
    return true;
  }

  bool prove_slice_unaffected_by_crop(int dim, interval_expr bounds, span<expr> at) {
    return dim >= static_cast<int>(at.size()) ? !(bounds.min.defined() || bounds.max.defined())
                                              : prove_true(bounds.contains(at[dim]));
  }

  void visit_slice(const base_stmt_node* op, var op_sym, var op_src, span<expr> op_at, stmt op_body) {
    std::vector<expr> at(op_at.size());
    std::optional<buffer_info> info = buffers[op_src];

    while (info) {
      if (const crop_buffer* c = info->decl.as<crop_buffer>()) {
        if (!prove_slice_unaffected_by_crop(c->bounds, op_at)) {
          break;
        }
        op_src = c->src;
        info = buffers[op_src];
        op = nullptr;
      } else if (const crop_dim* c = info->decl.as<crop_dim>()) {
        if (!prove_slice_unaffected_by_crop(c->dim, c->bounds, op_at)) {
          break;
        }
        op_src = c->src;
        info = buffers[op_src];
        op = nullptr;
      } else {
        break;
      }
    }

    bool changed = op == nullptr;

    const_raw_buffer_ptr src_constant = info ? info->constant : nullptr;
    if (info) info->constant = nullptr;

    // Remove slices of trailing broadcast dimensions.
    const int src_rank = info ? info->rank : -1;
    if (src_rank >= 0 && static_cast<int>(at.size()) > src_rank) {
      at.resize(src_rank);
    }

    for (index_t i = static_cast<index_t>(at.size()) - 1; i >= 0; --i) {
      if (op_at[i].defined()) {
        if (info && i < static_cast<index_t>(info->dims.size()) &&
            prove_constant_true(info->dims[i].value().is_broadcast())) {
          // Slicing a non-trailing broadcast dimension still removes it and shifts
          // higher dimensions down, though the slice coordinate does not matter.
          at[i] = 0;
        } else {
          at[i] = mutate(op_at[i]);
        }
        changed = changed || !at[i].same_as(op_at[i]);
        if (info) {
          if (static_cast<index_t>(info->dims.size()) > i) info->dims.erase(info->dims.begin() + i);
          if (info->rank > i) --info->rank;
        }
      }
    }

    // Remove trailing undefined bounds.
    while (!at.empty() && !at.back().defined()) {
      at.pop_back();
    }

    if (at.empty()) {
      // This slice is a no-op.
      set_result(mutate(substitute(op_body, op_sym, op_src)));
      return;
    }

    if (src_constant) {
      bool all_constant = true;
      for (const expr& e : at) {
        if (e.defined() && !as_constant(e)) {
          all_constant = false;
          break;
        }
      }
      if (all_constant) {
        void* base = src_constant->base;
        const std::size_t elem_size = src_constant->elem_size;
        std::vector<slinky::dim> new_dims;
        new_dims.reserve(src_constant->rank);
        for (std::size_t d = 0; d < src_constant->rank; ++d) {
          if (d < at.size() && at[d].defined()) {
            const index_t c = *as_constant(at[d]);
            if (base) {
              if (src_constant->dims[d].contains(c)) {
                base = offset_bytes_non_null(base, src_constant->dims[d].flat_offset_bytes(c));
              } else {
                base = nullptr;
              }
            }
          } else {
            new_dims.push_back(src_constant->dims[d]);
          }
        }
        const_raw_buffer_ptr folded =
            make_derived_constant_buffer(std::move(src_constant), base, elem_size, std::move(new_dims));
        buffer_info folded_info(folded);
        stmt body = mutate_with_buffer(nullptr, op_body, op_sym, std::move(folded_info));
        if (!depends_on(body, op_sym).any()) {
          set_result(std::move(body));
        } else {
          set_result(let_stmt::make(op_sym, constant_buffer::make(std::move(folded)), std::move(body)));
        }
        return;
      }
    }

    stmt body = mutate_with_buffer(op, op_body, op_sym, op_src, std::move(info));
    if (!depends_on(body, op_sym).any()) {
      set_result(std::move(body));
      return;
    }

    // Lift slices of outer-declared buffers above this slice so nested slices
    // follow a canonical `(decl_order(src), src.id)` order and can bubble up to
    // their source declarations.
    std::vector<lifted_slice> lifted;
    const auto my_order = slice_order(op_src);
    lift_leading_slices(body, lifted, [&](const lifted_slice& s) {
      return !slice_depends_on(s, op_sym) && s.sym != op_src && !exprs_depend_on(at, s.sym) &&
             slice_order(s.src) < my_order;
    });

    changed = changed || at.size() != op_at.size() || !body.same_as(op_body);

    // If this was a slice_buffer, and we only have one dimension, we're going to change it to a slice_dim.
    const int at_count = std::count_if(at.begin(), at.end(), [](const expr& i) { return i.defined(); });
    changed = changed || (at_count == 1 && op->type != slice_dim::static_type);

    auto make_slice = [&](const stmt& body) -> stmt {
      if (op_sym != op_src) {
        if (const slice_dim* s = body.as<slice_dim>()) {
          if (at_count == 1 && static_cast<int>(at.size()) == s->dim + 1 && s->src == op_src &&
              match(s->at, at.back())) {
            // This is an identical slice, re-use the buffer.
            return slice_dim::make(op_sym, s->src, s->dim, s->at, substitute(s->body, s->sym, op_sym));
          }
        } else if (const slice_buffer* s = body.as<slice_buffer>()) {
          if (s->src == op_src && s->at.size() == at.size() &&
              std::equal(
                  s->at.begin(), s->at.end(), at.begin(), [](const expr& a, const expr& b) { return match(a, b); })) {
            // This is an identical slice, re-use the buffer.
            return slice_buffer::make(op_sym, s->src, s->at, substitute(s->body, s->sym, op_sym));
          }
        }
      }

      if (!changed && body.same_as(op_body)) {
        return stmt(op);
      } else if (at_count == 1) {
        // This slice is of one dimension, replace it with slice_dim.
        // We removed undefined trailing bounds, so this must be the dim we want.
        int d = static_cast<int>(at.size()) - 1;
        return slice_dim::make(op_sym, op_src, d, at[d], body);
      } else {
        return slice_buffer::make(op_sym, op_src, at, body);
      }
    };

    set_result(rewrap_slices(lifted, sink_slice_past_block_barriers(std::move(body), op_sym, op_src, make_slice)));
  }

  void visit(const slice_buffer* op) override {
    var src = visit_symbol(op->src);
    visit_slice(src == op->src ? op : nullptr, op->sym, src, op->at, op->body);
  }

  void visit(const slice_dim* op) override {
    var src = visit_symbol(op->src);
    std::vector<expr> at(op->dim + 1);
    at[op->dim] = op->at;
    visit_slice(src == op->src ? op : nullptr, op->sym, src, at, op->body);
  }

  void visit(const transpose* op) override {
    const std::optional<buffer_info>* src_info = &buffers[op->src];

    var src = visit_symbol(op->src);
    std::vector<int> dims = to_vector(op->dims);
    while (src_info && *src_info) {
      if (const transpose* t = (*src_info)->decl.as<transpose>()) {
        if (t->sym == src) {
          if (t->src == src) {
            // This is a self shadowing transpose, which the make_buffer simplification can generate
            // (we don't allow shadowing in the simplifier inputs.
            break;
          }
          // This is a transpose of another transpose. Rewrite this to directly transpose the parent.
          dims = permute(dims, to_vector(t->dims), transpose::new_dim);
          src = t->src;
          src_info = &buffers[src];
          continue;
        }
      }
      break;
    }

    buffer_info sym_info{expr_info{}};
    if (src_info && *src_info) {
      const int src_rank = (*src_info)->rank;
      if (src_rank >= 0) {
        for (std::size_t i = 0; i < dims.size(); ++i) {
          if (dims[i] >= src_rank && prove_constant_true((*src_info)->dim(i).value().is_broadcast())) {
            // A new broadcast dimension is the same as the dimension it replaces in src, which is also a broadcast.
            // Using the src dimension can make this transpose a no-op.
            dims[i] = static_cast<int>(i);
          }
        }

        while (dims.size() > 0 && dims.back() >= src_rank) {
          // The last dimension would be an implicit broadcast.
          dims.pop_back();
        }

        if (transpose::is_truncate(dims) && src_rank <= static_cast<int>(dims.size())) {
          // This truncate is a no-op.
          if (src != op->sym) {
            auto s = set_value_in_scope(vars, op->sym, expr_info::substitution(variable::make(src)));
            set_result(mutate(op->body));
          } else {
            set_result(mutate(op->body));
          }
          return;
        }
      }

      if ((*src_info)->constant) {
        const raw_buffer& src_buf = *(*src_info)->constant;
        std::vector<slinky::dim> new_dims(dims.size());
        for (std::size_t i = 0; i < dims.size(); ++i) {
          new_dims[i] = (0 <= dims[i] && dims[i] < static_cast<int>(src_buf.rank)) ? src_buf.dims[dims[i]]
                                                                                   : slinky::dim::broadcast();
        }
        const_raw_buffer_ptr folded =
            make_derived_constant_buffer((*src_info)->constant, src_buf.base, src_buf.elem_size, std::move(new_dims));
        buffer_info folded_info(folded);
        stmt body = mutate_with_buffer(nullptr, op->body, op->sym, std::move(folded_info));
        auto deps = depends_on(body, op->sym);
        if (!deps.any()) {
          set_result(std::move(body));
        } else if (!deps.buffer_dims && !deps.var) {
          set_result(substitute(body, op->sym, src));
        } else {
          set_result(let_stmt::make(op->sym, constant_buffer::make(std::move(folded)), std::move(body)));
        }
        return;
      }

      sym_info.elem_size = (*src_info)->elem_size;
      // This is like `permute`, but we can't guarantee that we know all the dimensions of src_info (it could be a
      // buffer external to the pipeline).
      sym_info.dims.resize(dims.size());
      sym_info.rank = sym_info.dims.size();
      for (size_t i = 0; i < dims.size(); ++i) {
        if (0 <= dims[i] && dims[i] < static_cast<int>((*src_info)->dims.size())) {
          sym_info.dims[i] = (*src_info)->dims[dims[i]];
        } else {
          sym_info.dims[i] = buffer_dim(src, dims[i]);
        }
      }
    }

    stmt body = mutate_with_buffer(op, op->body, op->sym, src, std::move(sym_info));

    std::vector<lifted_slice> lifted;
    lift_leading_slices(
        body, lifted, [&](const lifted_slice& s) { return !slice_depends_on(s, op->sym) && s.sym != src; });

    // Commute `y = transpose(x, dims) { z = slice(y, at) { inner } }` to slice `x` before transposing
    // when `y` has no other uses and each sliced source dim appears only once in `dims`.
    {
      lifted_slice s;
      stmt s_body;
      if (as_slice(body, s, s_body) && s.src == op->sym && slice_is_pure(s) && !slice_at_depends_on(s, op->sym) &&
          (s.sym == op->sym || !depends_on(s_body, op->sym).any())) {
        std::vector<expr> s_at = s.at_vector();
        bool can_commute = true;
        std::vector<expr> src_at;
        for (std::size_t d = 0; d < s_at.size() && d < dims.size(); ++d) {
          if (!s_at[d].defined()) continue;
          const int sd = dims[d];
          if (sd == transpose::new_dim || sd < 0) continue;
          if (std::count(dims.begin(), dims.end(), sd) != 1) {
            can_commute = false;
            break;
          }
          if (static_cast<std::size_t>(sd) >= src_at.size()) src_at.resize(sd + 1);
          src_at[sd] = s_at[d];
        }
        if (can_commute) {
          std::vector<int> new_dims;
          new_dims.reserve(dims.size());
          for (std::size_t d = 0; d < dims.size(); ++d) {
            if (d < s_at.size() && s_at[d].defined()) continue;
            int sd = dims[d];
            if (sd >= 0 && sd != transpose::new_dim) {
              int shift = 0;
              for (int k = 0; k < sd && k < static_cast<int>(src_at.size()); ++k) {
                if (src_at[k].defined()) ++shift;
              }
              sd -= shift;
            }
            new_dims.push_back(sd);
          }
          while (!src_at.empty() && !src_at.back().defined())
            src_at.pop_back();
          if (src_at.empty()) {
            stmt tr = transpose::make(s.sym, src, std::move(new_dims), std::move(s_body));
            set_result(rewrap_slices(lifted, mutate(std::move(tr))));
          } else {
            stmt tr = transpose::make(s.sym, op->sym, std::move(new_dims), std::move(s_body));
            stmt sl = slice_buffer::make(op->sym, src, std::move(src_at), std::move(tr));
            set_result(rewrap_slices(lifted, mutate(std::move(sl))));
          }
          return;
        }
      }
    }

    auto make_transpose = [&](stmt body) {
      auto deps = depends_on(body, op->sym);
      if (!deps.any()) {
        return body;
      } else if (!deps.buffer_dims) {
        return substitute(body, op->sym, src);
      } else if (body.same_as(op->body) && src == op->src &&
                 std::equal(dims.begin(), dims.end(), op->dims.begin(), op->dims.end())) {
        return stmt(op);
      } else {
        return transpose::make(op->sym, src, dims, std::move(body));
      }
    };

    set_result(rewrap_slices(lifted, lift_decl_invariants(body, op->sym, make_transpose)));
  }

  void visit(const clone_buffer* op) override {
    // Because we disallow shadowing (i.e. mutating buffers in place), clone_buffer can always be removed :)
    // Essentially, every operation is also a clone here.
    var src = visit_symbol(op->src);
    if (src != op->sym) {
      auto s = set_value_in_scope(vars, op->sym, expr_info::substitution(variable::make(src)));
      set_result(mutate(op->body));
    } else {
      set_result(mutate(op->body));
    }
  }

  void visit(const check* op) override {
    expr_info c_info;
    expr c = mutate_boolean(op->condition, &c_info);

    if (!c.defined()) {
      set_result(stmt());
    } else if (auto proven = attempt_to_prove(c_info.bounds)) {
      if (*proven) {
        set_result(stmt());
      } else {
        std::cerr << op->condition << " is statically false." << std::endl;
        std::abort();
      }
    } else if (c.same_as(op->condition)) {
      set_result(op);
    } else {
      set_result(check::make(std::move(c)));
    }
  }

  using node_mutator::visit;
};

}  // namespace

expr simplify(const expr& e, const bounds_map& bounds, const alignment_map& alignment) {
  return simplifier(bounds, alignment).mutate(e, nullptr);
}

stmt simplify(const stmt& s, const bounds_map& bounds, const alignment_map& alignment) {
  scoped_trace trace("simplify");
  return simplifier(bounds, alignment).mutate(s);
}

interval_expr simplify(const interval_expr& e, const bounds_map& bounds, const alignment_map& alignment) {
  simplifier s(bounds, alignment);
  return s.mutate(e);
}

interval_expr bounds_of(const expr& x, const bounds_map& expr_bounds, const alignment_map& alignment) {
  scoped_trace trace("bounds_of");
  simplifier s(expr_bounds, alignment);
  simplifier::expr_info result;
  s.mutate(x, &result);
  return result.bounds;
}

interval_expr bounds_of(const interval_expr& x, const bounds_map& expr_bounds, const alignment_map& alignment) {
  if (deep_is_point(x)) {
    return bounds_of(x.min, expr_bounds, alignment);
  } else {
    scoped_trace trace("bounds_of");
    simplifier s(expr_bounds, alignment);
    simplifier::expr_info info_of_min, info_of_max;
    s.mutate(x, &info_of_min, &info_of_max);
    return {info_of_min.bounds.min, info_of_max.bounds.max};
  }
}

namespace {

// To compute the bounds of products and quotients from the corners of the bounds of their operands, we represent
// unknown bounds with +/-max index_t, and treat them (and anything beyond them) as infinities. This makes saturating
// arithmetic behave like arithmetic with infinities. A bound that is actually one of these values is lost, but that is
// conservative.
constexpr index_t pos_inf = std::numeric_limits<index_t>::max();
constexpr index_t neg_inf = -pos_inf;
bool is_inf(index_t x) { return x <= neg_inf || x >= pos_inf; }
index_t signed_inf(int sign) { return sign > 0 ? pos_inf : neg_inf; }

// Requires b != 0.
index_t div_corner(index_t a, index_t b) {
  assert(b != 0);
  // This must come first, so a bound that is actually the max index_t divided by itself is not 0.
  if (is_inf(a)) return signed_inf(sign(a) * sign(b));
  // This is the limit of the Euclidean quotient as b goes to infinity.
  if (is_inf(b)) return a < 0 ? -sign(b) : 0;
  return euclidean_div(a, b);
}

// Make an interval from the range of a set of corners, where infinite bounds (including overflow) are unknown.
interval<index_t> interval_of_corners(index_t min, index_t max) {
  return {
      is_inf(min) ? std::nullopt : std::optional<index_t>(min),
      is_inf(max) ? std::nullopt : std::optional<index_t>(max),
  };
}

interval<index_t> boolean_bounds(bool is_true, bool is_false) {
  assert(!(is_true && is_false));
  return {is_true ? 1 : 0, is_false ? 0 : 1};
}

bool is_true(const interval<index_t>& x) { return (x.min && *x.min > 0) || (x.max && *x.max < 0); }
bool is_false(const interval<index_t>& x) { return x.min && x.max && *x.min == 0 && *x.max == 0; }
bool is_non_negative(const interval<index_t>& x) { return x.min && *x.min >= 0; }
bool is_non_positive(const interval<index_t>& x) { return x.max && *x.max <= 0; }

// The min or max of two lower bounds or two upper bounds, where a missing lower bound is -infinity and a missing upper
// bound is +infinity.
std::optional<index_t> min_lower(std::optional<index_t> a, std::optional<index_t> b) {
  return a && b ? std::optional<index_t>(std::min(*a, *b)) : std::nullopt;
}
std::optional<index_t> max_upper(std::optional<index_t> a, std::optional<index_t> b) {
  return a && b ? std::optional<index_t>(std::max(*a, *b)) : std::nullopt;
}
std::optional<index_t> min_upper(std::optional<index_t> a, std::optional<index_t> b) {
  return a && b ? std::optional<index_t>(std::min(*a, *b)) : (a ? a : b);
}
std::optional<index_t> max_lower(std::optional<index_t> a, std::optional<index_t> b) {
  return a && b ? std::optional<index_t>(std::max(*a, *b)) : (a ? a : b);
}

std::optional<index_t> negate(std::optional<index_t> x) {
  index_t result;
  if (!x || sub_with_overflow<index_t>(0, *x, result)) return std::nullopt;
  return result;
}

interval<index_t> bounds_of(const add*, const interval<index_t>& a, const interval<index_t>& b) {
  interval<index_t> result;
  index_t r;
  if (a.min && b.min && !add_with_overflow(*a.min, *b.min, r)) result.min = r;
  if (a.max && b.max && !add_with_overflow(*a.max, *b.max, r)) result.max = r;
  return result;
}

interval<index_t> bounds_of(const sub*, const interval<index_t>& a, const interval<index_t>& b) {
  interval<index_t> result;
  index_t r;
  if (a.min && b.max && !sub_with_overflow(*a.min, *b.max, r)) result.min = r;
  if (a.max && b.min && !sub_with_overflow(*a.max, *b.min, r)) result.max = r;
  return result;
}

interval<index_t> bounds_of(const mul*, const interval<index_t>& a, const interval<index_t>& b) {
  if (a.is_point() && b.is_point()) {
    // Compute the exact result, which might be one of the values we treat as infinity below.
    index_t result;
    if (mul_with_overflow(*a.min, *b.min, result)) return {};
    return interval<index_t>(result);
  }
  const index_t a_corners[] = {a.min.value_or(neg_inf), a.max.value_or(pos_inf)};
  const index_t b_corners[] = {b.min.value_or(neg_inf), b.max.value_or(pos_inf)};
  index_t min = pos_inf;
  index_t max = neg_inf;
  for (index_t i : a_corners) {
    for (index_t j : b_corners) {
      const index_t c = mul_sat(i, j);
      min = std::min(min, c);
      max = std::max(max, c);
    }
  }
  return interval_of_corners(min, max);
}

interval<index_t> bounds_of(const div*, const interval<index_t>& a, const interval<index_t>& b) {
  if (a.is_point() && b.is_point()) {
    // Compute the exact result, which might be one of the values we treat as infinity below.
    if (div_overflows(*a.min, *b.min)) return {};  // Overflow
    return interval<index_t>(euclidean_div(*a.min, *b.min));
  }
  const index_t a_corners[] = {a.min.value_or(neg_inf), a.max.value_or(pos_inf)};
  index_t min = pos_inf;
  index_t max = neg_inf;
  // Euclidean division is monotonic in each operand when the sign of b is fixed, so the extremes are at the corners.
  auto include_corners = [&](index_t b_min, index_t b_max) {
    for (index_t i : a_corners) {
      const index_t c_min = div_corner(i, b_min);
      const index_t c_max = div_corner(i, b_max);
      min = std::min({min, c_min, c_max});
      max = std::max({max, c_min, c_max});
    }
  };
  const index_t b_min = b.min.value_or(neg_inf);
  const index_t b_max = b.max.value_or(pos_inf);
  if (b_min > 0 || b_max < 0) {
    include_corners(b_min, b_max);
  } else {
    // b might be zero, and x / 0 is 0. Split the rest of the interval into negative and positive parts.
    min = std::min<index_t>(min, 0);
    max = std::max<index_t>(max, 0);
    if (b_min < 0) include_corners(b_min, -1);
    if (b_max > 0) include_corners(1, b_max);
  }
  return interval_of_corners(min, max);
}

interval<index_t> bounds_of(const mod*, const interval<index_t>& a, const interval<index_t>& b) {
  if (a.is_point() && b.is_point() && !mod_overflows(*a.min, *b.min)) {
    return interval<index_t>(euclidean_mod(*a.min, *b.min));
  }
  // We know that 0 <= a % b < max(abs(b), 1).
  interval<index_t> result = {0, std::nullopt};
  if (b.min && b.max) {
    // Compute abs(b) - 1 without overflow.
    auto abs_minus_one = [](index_t x) { return x < 0 ? -(x + 1) : x - 1; };
    result.max = std::max<index_t>({0, abs_minus_one(*b.min), abs_minus_one(*b.max)});
  }
  if (is_non_negative(a)) {
    // If a is non-negative, a % b <= a.
    result.max = min_upper(result.max, a.max);
  }
  return result;
}

interval<index_t> bounds_of(const class min*, const interval<index_t>& a, const interval<index_t>& b) {
  return {min_lower(a.min, b.min), min_upper(a.max, b.max)};
}

interval<index_t> bounds_of(const class max*, const interval<index_t>& a, const interval<index_t>& b) {
  return {max_lower(a.min, b.min), max_upper(a.max, b.max)};
}

interval<index_t> bounds_of_abs(const interval<index_t>& a) {
  if (is_non_negative(a)) {
    return a;
  } else if (is_non_positive(a)) {
    return {negate(a.max), negate(a.min)};
  } else {
    return {0, max_upper(negate(a.min), a.max)};
  }
}

interval<index_t> bounds_of_union(const interval<index_t>& a, const interval<index_t>& b) {
  return {min_lower(a.min, b.min), max_upper(a.max, b.max)};
}

interval<index_t> bounds_of(const less*, const interval<index_t>& a, const interval<index_t>& b) {
  return boolean_bounds(a.max && b.min && *a.max < *b.min, a.min && b.max && *a.min >= *b.max);
}
interval<index_t> bounds_of(const less_equal*, const interval<index_t>& a, const interval<index_t>& b) {
  return boolean_bounds(a.max && b.min && *a.max <= *b.min, a.min && b.max && *a.min > *b.max);
}
interval<index_t> bounds_of(const equal*, const interval<index_t>& a, const interval<index_t>& b) {
  const bool disjoint = (a.max && b.min && *a.max < *b.min) || (b.max && a.min && *b.max < *a.min);
  return boolean_bounds(a.is_point() && b.is_point() && *a.min == *b.min, disjoint);
}
interval<index_t> bounds_of(const not_equal*, const interval<index_t>& a, const interval<index_t>& b) {
  interval<index_t> eq = bounds_of(static_cast<const equal*>(nullptr), a, b);
  return {1 - *eq.max, 1 - *eq.min};
}

// Computes constant bounds of an expression in a single pass, by visiting each node once.
interval<index_t> bounds_of_constant(expr_ref x);

interval<index_t> bounds_of_logical_and(expr_ref a, expr_ref b) {
  interval<index_t> ba = bounds_of_constant(a);
  if (is_false(ba)) return interval<index_t>(0);
  interval<index_t> bb = bounds_of_constant(b);
  return boolean_bounds(is_true(ba) && is_true(bb), is_false(bb));
}

interval<index_t> bounds_of_logical_or(expr_ref a, expr_ref b) {
  interval<index_t> ba = bounds_of_constant(a);
  if (is_true(ba)) return interval<index_t>(1);
  interval<index_t> bb = bounds_of_constant(b);
  return boolean_bounds(is_true(bb), is_false(ba) && is_false(bb));
}

template <typename T>
interval<index_t> bounds_of_binary(const T* op) {
  return bounds_of(op, bounds_of_constant(op->a), bounds_of_constant(op->b));
}

interval<index_t> bounds_of_constant(expr_ref x) {
  switch (x.type()) {
  case expr_node_type::constant: return interval<index_t>(static_cast<const constant*>(x.get())->value);
  case expr_node_type::add: return bounds_of_binary(static_cast<const add*>(x.get()));
  case expr_node_type::sub: return bounds_of_binary(static_cast<const sub*>(x.get()));
  case expr_node_type::mul: return bounds_of_binary(static_cast<const mul*>(x.get()));
  case expr_node_type::div: return bounds_of_binary(static_cast<const div*>(x.get()));
  case expr_node_type::mod: return bounds_of_binary(static_cast<const mod*>(x.get()));
  case expr_node_type::min: return bounds_of_binary(static_cast<const class min*>(x.get()));
  case expr_node_type::max: return bounds_of_binary(static_cast<const class max*>(x.get()));
  case expr_node_type::equal: return bounds_of_binary(static_cast<const equal*>(x.get()));
  case expr_node_type::not_equal: return bounds_of_binary(static_cast<const not_equal*>(x.get()));
  case expr_node_type::less: return bounds_of_binary(static_cast<const less*>(x.get()));
  case expr_node_type::less_equal: return bounds_of_binary(static_cast<const less_equal*>(x.get()));
  case expr_node_type::logical_and: {
    const logical_and* op = static_cast<const logical_and*>(x.get());
    return bounds_of_logical_and(op->a, op->b);
  }
  case expr_node_type::logical_or: {
    const logical_or* op = static_cast<const logical_or*>(x.get());
    return bounds_of_logical_or(op->a, op->b);
  }
  case expr_node_type::logical_not: {
    interval<index_t> a = bounds_of_constant(static_cast<const logical_not*>(x.get())->a);
    return boolean_bounds(is_false(a), is_true(a));
  }
  case expr_node_type::select: {
    const class select* op = static_cast<const class select*>(x.get());
    interval<index_t> c = bounds_of_constant(op->condition);
    if (is_true(c)) return bounds_of_constant(op->true_value);
    if (is_false(c)) return bounds_of_constant(op->false_value);
    interval<index_t> t = bounds_of_constant(op->true_value);
    if (!t.min && !t.max) return t;
    return bounds_of_union(t, bounds_of_constant(op->false_value));
  }
  case expr_node_type::let:
    // We don't know anything about the let variables, so the bounds of the body are bounds of the let.
    return bounds_of_constant(static_cast<const let*>(x.get())->body);
  case expr_node_type::call: {
    const call* op = static_cast<const call*>(x.get());
    switch (op->intrinsic) {
    case intrinsic::abs: assert(op->args.size() == 1); return bounds_of_abs(bounds_of_constant(op->args[0]));
    case intrinsic::and_then: assert(op->args.size() == 2); return bounds_of_logical_and(op->args[0], op->args[1]);
    case intrinsic::or_else: assert(op->args.size() == 2); return bounds_of_logical_or(op->args[0], op->args[1]);
    default: return {};
    }
  }
  default: return {};
  }
}

// Finds a lower or upper bound of an expression, replacing subexpressions with constant bounds where possible. The
// result is constant if and only if `bounds_of_constant` finds the corresponding constant bound.
class symbolic_bound_evaluator : public node_mutator {
  // > 0 -> we are looking for an upper bound
  // < 0 -> we are looking for a lower bound
  int sign;

public:
  symbolic_bound_evaluator(int sign) : sign(sign) { assert(sign != 0); }

  using node_mutator::mutate;
  expr mutate(const expr& x) override {
    switch (x.type()) {
    case expr_node_type::constant:
    case expr_node_type::variable: return x;
    default: return node_mutator::mutate(x);
    }
  }
  expr mutate(const expr& x, int sign) {
    int old_sign = this->sign;
    this->sign = sign;
    expr result = mutate(x);
    this->sign = old_sign;
    return result;
  }

  std::optional<index_t> bound(const interval<index_t>& x) const { return sign < 0 ? x.min : x.max; }

  // Use the constant bound of `op` if there is one, otherwise `op` is a bound of itself.
  template <typename T>
  void set_constant_bound_or_op(const T* op) {
    if (std::optional<index_t> c = bound(bounds_of_constant(op))) {
      set_result(*c);
    } else {
      set_result(op);
    }
  }

  template <typename T>
  void set_binary_result(const T* op, expr a, expr b) {
    auto ca = as_constant(a);
    auto cb = as_constant(b);
    if (ca && cb) {
      set_result(make_or_eval_binary<T>(*ca, *cb));
    } else if (a.same_as(op->a) && b.same_as(op->b)) {
      set_result(op);
    } else {
      set_result(T::make(std::move(a), std::move(b)));
    }
  }

  template <typename T>
  void visit_min_max(const T* op, bool take_constant) {
    expr a = mutate(op->a);
    expr b = mutate(op->b);
    auto ca = as_constant(a);
    auto cb = as_constant(b);
    if (take_constant && ca && !cb) {
      set_result(std::move(a));
    } else if (take_constant && cb && !ca) {
      set_result(std::move(b));
    } else {
      set_binary_result(op, std::move(a), std::move(b));
    }
  }
  void visit(const class min* op) override { visit_min_max(op, /*take_constant=*/sign > 0); }
  void visit(const class max* op) override { visit_min_max(op, /*take_constant=*/sign < 0); }

  void visit(const add* op) override { set_binary_result(op, mutate(op->a), mutate(op->b)); }
  void visit(const sub* op) override { set_binary_result(op, mutate(op->a), mutate(op->b, -sign)); }

  template <typename T>
  void visit_mul_div(const T* op) {
    interval<index_t> a = bounds_of_constant(op->a);
    interval<index_t> b = bounds_of_constant(op->b);
    if (std::optional<index_t> c = bound(bounds_of(op, a, b))) {
      return set_result(*c);
    }
    // If one operand has a known sign, we can find a bound of the result from a bound of the other operand.
    expr op_a = a.is_point() ? expr(*a.min) : op->a;
    expr op_b = b.is_point() ? expr(*b.min) : op->b;
    // TODO: We should be able to handle the numerator of div too, it's just tricky.
    if (std::is_same<T, mul>::value && is_non_negative(a)) {
      set_binary_result(op, std::move(op_a), mutate(op->b, sign));
    } else if (std::is_same<T, mul>::value && is_non_positive(a)) {
      set_binary_result(op, std::move(op_a), mutate(op->b, -sign));
    } else if (is_non_negative(b)) {
      // This is also correct for div if b might be 0, because x / 0 = 0.
      set_binary_result(op, mutate(op->a, sign), std::move(op_b));
    } else if (is_non_positive(b)) {
      set_binary_result(op, mutate(op->a, -sign), std::move(op_b));
    } else {
      set_result(op);
    }
  }
  void visit(const mul* op) override { visit_mul_div(op); }
  void visit(const div* op) override { visit_mul_div(op); }

  void visit(const mod* op) override {
    if (std::optional<index_t> c = bound(bounds_of_constant(op))) return set_result(*c);
    // The lower bound is always known (0), so we are looking for an upper bound.
    assert(sign > 0);
    expr equiv = max(0, max(-op->b, op->b) - 1);
    expr result = mutate(equiv);
    set_result(!equiv.same_as(result) ? std::move(result) : expr(op));
  }

  void visit(const class select* op) override {
    interval<index_t> c = bounds_of_constant(op->condition);
    if (is_true(c)) return set_result(mutate(op->true_value));
    if (is_false(c)) return set_result(mutate(op->false_value));

    expr t = mutate(op->true_value);
    expr f = mutate(op->false_value);
    auto ct = as_constant(t);
    auto cf = as_constant(f);
    if (ct && cf) {
      set_result(sign < 0 ? std::min(*ct, *cf) : std::max(*ct, *cf));
    } else if (t.same_as(op->true_value) && f.same_as(op->false_value)) {
      set_result(op);
    } else {
      set_result(select::make(op->condition, std::move(t), std::move(f)));
    }
  }

  void visit(const call* op) override {
    if (std::optional<index_t> c = bound(bounds_of_constant(op))) return set_result(*c);
    if (op->intrinsic == intrinsic::abs && sign > 0) {
      assert(op->args.size() == 1);
      expr equiv = max(op->args[0], -op->args[0]);
      expr result = mutate(equiv);
      if (!equiv.same_as(result)) return set_result(std::move(result));
    }
    set_result(op);
  }

  // The constant bounds of these are always known, because the result is either 0 or 1.
  void visit(const equal* op) override { set_constant_bound_or_op(op); }
  void visit(const not_equal* op) override { set_constant_bound_or_op(op); }
  void visit(const less* op) override { set_constant_bound_or_op(op); }
  void visit(const less_equal* op) override { set_constant_bound_or_op(op); }
  void visit(const logical_and* op) override { set_constant_bound_or_op(op); }
  void visit(const logical_or* op) override { set_constant_bound_or_op(op); }
  void visit(const logical_not* op) override { set_constant_bound_or_op(op); }
  void visit(const let* op) override { set_constant_bound_or_op(op); }
};

}  // namespace

expr constant_lower_bound(const expr& x) { return symbolic_bound_evaluator(-1).mutate(x); }
expr constant_upper_bound(const expr& x) { return symbolic_bound_evaluator(1).mutate(x); }
interval<index_t> evaluate_constant_bounds(const expr& x) { return bounds_of_constant(x); }
std::optional<index_t> evaluate_constant(const expr& x) {
  interval<index_t> bounds = bounds_of_constant(x);
  return bounds.is_point() ? bounds.min : std::nullopt;
}
std::optional<index_t> evaluate_constant_lower_bound(const expr& x) { return bounds_of_constant(x).min; }
std::optional<index_t> evaluate_constant_upper_bound(const expr& x) { return bounds_of_constant(x).max; }

std::optional<bool> attempt_to_prove(
    const expr& condition, const bounds_map& expr_bounds, const alignment_map& alignment) {
  simplifier s(expr_bounds, alignment);
  return s.attempt_to_prove(condition);
}

bool prove_true(const expr& condition, const bounds_map& expr_bounds, const alignment_map& alignment) {
  simplifier s(expr_bounds, alignment);
  return s.prove_true(condition);
}

bool prove_false(const expr& condition, const bounds_map& expr_bounds, const alignment_map& alignment) {
  simplifier s(expr_bounds, alignment);
  return s.prove_false(condition);
}

}  // namespace slinky
