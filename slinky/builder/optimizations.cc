#include "slinky/builder/optimizations.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "slinky/base/chrome_trace.h"
#include "slinky/base/function_ref.h"
#include "slinky/base/set.h"
#include "slinky/builder/node_mutator.h"
#include "slinky/builder/pipeline.h"
#include "slinky/builder/simplify.h"
#include "slinky/builder/substitute.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/depends_on.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

namespace {

std::vector<int> iota(int size) {
  std::vector<int> result(size);
  std::iota(result.begin(), result.end(), 0);
  return result;
}

// A select that simplifies assuming that if t or f are undefined, the value can be anything.
expr select_or_undef(const expr& c, expr t, expr f) {
  if (t.defined() && f.defined()) {
    return select(c, std::move(t), std::move(f));
  } else if (t.defined()) {
    return t;
  } else {
    return f;
  }
}

dim_expr select(const expr& c, dim_expr t, dim_expr f) {
  return {
      select(c, std::move(t.bounds), std::move(f.bounds)),
      select_or_undef(c, std::move(t.stride), std::move(f.stride)),
      select_or_undef(c, std::move(t.fold_factor), std::move(f.fold_factor)),
  };
}

// Try to find a, b such that y = a*x + b
bool is_linear(const expr& y, var x, expr& a, expr& b) {
  if (match(y, x)) {
    // y = x
    a = 1;
    b = 0;
    return true;
  } else if (!depends_on(y, x).var) {
    // y = b
    a = 0;
    b = y;
    return true;
  } else if (const add* op = y.as<add>()) {
    expr aa, ab;
    expr ba, bb;
    if (is_linear(op->a, x, aa, ab) && is_linear(op->b, x, ba, bb)) {
      a = aa + ba;
      b = ab + bb;
      return true;
    }
  } else if (const sub* op = y.as<sub>()) {
    expr aa, ab;
    expr ba, bb;
    if (is_linear(op->a, x, aa, ab) && is_linear(op->b, x, ba, bb)) {
      a = aa - ba;
      b = ab - bb;
      return true;
    }
  } else if (const mul* op = y.as<mul>()) {
    if (is_linear(op->a, x, a, b) && !depends_on(op->b, x).var) {
      a *= op->b;
      b *= op->b;
      return true;
    } else if (is_linear(op->b, x, a, b) && !depends_on(op->a, x).var) {
      a *= op->a;
      b *= op->a;
      return true;
    }
  }

  return false;
}

// Checks if the copy operands `src_x` and `dst_x[dst_d]` represent a simple copy that can be handled by slinky::copy.
// dst_x dimensions other than `dst_d` are assumed to be handled by a different `is_copy` call.
bool is_copy(var src, expr src_x, int src_d, var dst, span<var> dst_x, int dst_d, expr& at, dim_expr& src_dim) {
  if (const class select* s = src_x.as<class select>()) {
    // The src is a select of two things that might both be copies.
    expr at_t;
    expr at_f;
    dim_expr src_dim_t;
    dim_expr src_dim_f;
    if (is_copy(src, s->true_value, src_d, dst, dst_x, dst_d, at_t, src_dim_t) &&
        is_copy(src, s->false_value, src_d, dst, dst_x, dst_d, at_f, src_dim_f)) {
      at = select(s->condition, at_t, at_f);
      src_dim = select(s->condition, src_dim_t, src_dim_f);
      return true;
    } else {
      return false;
    }
  } else if (!depends_on(src_x, dst_x).var) {
    // This is a broadcast because the src_x is constant w.r.t. dst_x.
    at = src_x;
    src_dim.bounds = buffer_bounds(dst, dst_d);
    src_dim.stride = 0;
    // It doesn't matter what we choose for the fold factor because the stride is 0.
    src_dim.fold_factor = expr();
    return true;
  } else {
    // If a src_x depends on multiple dst_x, only consider this dst dim for now.
    for (int i = 0; i < static_cast<int>(dst_x.size()); ++i) {
      if (i != dst_d) {
        src_x = substitute(src_x, dst_x[i], buffer_min(dst, i));
      }
    }
    src_x = simplify(src_x);

    // Try to parse src_x = dst_x * scale + offset
    expr scale, offset;
    if (!is_linear(src_x, dst_x[dst_d], scale, offset)) {
      return false;
    }
    scale = simplify(scale);
    offset = simplify(offset);

    std::optional<index_t> scale_bound = evaluate_constant_lower_bound(scale);
    if (!scale_bound || *scale_bound < 0) {
      // TODO: Maybe we could handle negative stride copies.
      return false;
    }

    src_dim.stride = buffer_stride(src, src_d) * scale;
    src_dim.fold_factor = buffer_fold_factor(src, src_d);

    // Both branches of this if should be equivalent if the copy is fully in bounds (not padded).
    if (!depends_on(offset, dst).any()) {
      // The smallest src index >= buffer_min(src, src_d) such that (at - offset) is divisible by scale.
      at = align_up(buffer_min(src, src_d) - offset, scale) + offset;
      src_dim.bounds = {(at - offset) / scale, (buffer_max(src, src_d) - offset) / scale};
    } else {
      // This formulation is simpler and would be nice to use all the time, however, it assumes there is no padding on
      // the copy.
      src_dim.bounds = buffer_bounds(dst, dst_d);
      at = buffer_min(dst, dst_d) * scale + offset;
    }

    return true;
  }
}

bool is_copy(const copy_stmt* op, int src_d, int dst_d, expr& at, dim_expr& src_dim) {
  // We might not have an src dim if we're trying to broadcast.
  expr src_x = src_d != transpose::new_dim ? op->src_x[src_d] : expr();
  return is_copy(op->src, src_x, src_d, op->dst, op->dst_x, dst_d, at, src_dim);
}

// `dst_d` may be a copy dim of `op` if it is used by exactly one src dim, where it might be a copy, or zero src dims,
// where it is a broadcast.
bool is_copy_dst_dim(const copy_stmt* op, int dst_d, int& src_d) {
  src_d = transpose::new_dim;
  for (int i = 0; i < static_cast<int>(op->src_x.size()); ++i) {
    if (depends_on(op->src_x[i], op->dst_x[dst_d]).any()) {
      if (src_d == transpose::new_dim) {
        src_d = i;
      } else {
        // dst_x[dst_d] is used by more than one src, we can't handle it with a copy.
        return false;
      }
    }
  }
  return true;
}

std::vector<expr> buffer_mins(var buf, std::size_t rank) {
  std::vector<expr> result(rank);
  for (int i = 0; i < static_cast<int>(rank); ++i) {
    result[i] = buffer_min(buf, i);
  }
  return result;
}

// Remove the copy statement that was aliased.
class copy_remover : public stmt_mutator {
  const base_stmt_node* copy;

public:
  explicit copy_remover(const base_stmt_node* copy) : copy(copy) {}

  void visit(const copy_stmt* op) override {
    if (op == copy && !op->pad.defined()) {
      // No padding, this copy is now a no-op.
      set_result(stmt());
      return;
    }
    set_result(op);
  }

  void visit(const call_stmt* op) override {
    if (op == copy && op->attrs->name == "memcpy" && op->inputs.size() == 1 && op->outputs.size() == 1) {
      expr input_size = buffer_size_bytes(op->inputs[0]);
      expr output_size = buffer_size_bytes(op->outputs[0]);
      set_result(check::make(input_size == output_size));
    } else {
      set_result(op);
    }
  }
};

stmt remove_copy(const stmt& s, const base_stmt_node* copy) {
  scoped_trace trace("remove_copy");
  return copy_remover(copy).mutate(s);
}

bool dim_has_stride(const dim_expr& d) {
  if (d.bounds.is_point()) {
    // If the dim has extent 1, the stride doesn't matter.
    return false;
  }
  return d.stride.defined();
}
bool any_stride_defined(span<dim_expr> dims) { return std::any_of(dims.begin(), dims.end(), dim_has_stride); }

class copy_aliaser : public stmt_mutator {
  node_context& ctx;

  struct alias_info {
    var target;
    const base_stmt_node* copy = nullptr;

    // Parameters for this alias's make_buffer call.
    std::vector<dim_expr> dims;
    expr elem_size;

    // Coordinates to pass to buffer_at to get the base pointer for the alias.
    std::vector<expr> at;

    // Mapping of dimensions of the alias to the original buffer's dimensions.
    std::vector<int> permutation;

    // If true, we know this alias is a subset of the aliased buffer.
    bool assume_in_bounds = false;

    bool is_contiguous_copy = false;

    // If true, this alias is only valid for the original bounds of the
    // allocation.
    bool requires_original_bounds = false;

    bool disabled = false;
  };

  class buffer_info {
  public:
    // The buffer allocation parameters.
    std::vector<dim_expr> dims;
    expr elem_size;

    bool is_input;
    bool is_output;

    int producers = 0;

    // Possible aliases of this allocation.
    std::vector<alias_info> aliases;

    // If we decided to alias this buffer, we might have grown the bounds. If so, we need to make a new allocation with
    // this symbol, but make a crop of it for the original bounds.
    std::vector<var> shared_alloc_syms;

    buffer_info(std::vector<dim_expr> dims, expr elem_size, bool is_input = false, bool is_output = false)
        : dims(std::move(dims)), elem_size(std::move(elem_size)), is_input(is_input), is_output(is_output) {}

    void do_not_alias(var t) {
      for (alias_info& i : aliases) {
        if (i.target == t) {
          i.disabled = true;
        }
      }
    }
  };
  symbol_map<buffer_info> buffers;

  // The crops enclosing the node we are currently visiting, outermost first.
  struct crop_info {
    var sym;
    var src;
    // The bounds of `sym`, for use with `substitute_buffer`.
    std::vector<dim_expr> dims;
  };
  std::vector<crop_info> crops;
  // The number of crops enclosing each allocation.
  symbol_map<std::size_t> alloc_crop_depth;

  // Returns true if we can prove that dimension `d` of the allocation `buf` has
  // at most one element.
  bool has_at_most_one_element(var buf, int d) {
    std::optional<std::size_t> crop_depth = alloc_crop_depth.lookup(buf);
    const std::optional<buffer_info>& info = buffers[buf];
    if (!crop_depth || !info || d >= static_cast<int>(info->dims.size()))
      return false;

    // The bounds of the allocation may be defined by the bounds of a buffer
    // cropped outside the allocation (e.g. by a loop), which tells us the
    // bounds of that buffer.
    interval_expr bounds = info->dims[d].bounds;
    for (std::size_t i = *crop_depth; i > 0; --i) {
      const crop_info& crop = crops[i - 1];
      bounds = substitute_buffer(bounds, crop.sym, crop.dims, crop.src);
    }
    return prove_true(bounds.max <= bounds.min);
  }

  // Checks if `op` can safely be replaced by `alias` targeting a buffer `target` described by `target_info`.
  // This updates some fields of `alias` from what we learn from `target_info`.
  static bool alias_compatible(
      const buffer_info& alloc_info, alias_info& alias, var target, const buffer_info& target_info) {
    scoped_trace trace("alias_compatible");
    assert(alloc_info.dims.size() == alias.dims.size());

    if (alias.is_contiguous_copy) {
      assert(alias.assume_in_bounds);
      // Don't alias if the allocation was grown by another alias, a contiguous copy is likely incorrect.
      if (!alloc_info.shared_alloc_syms.empty()) {
        return false;
      }
      return true;
    }
    if (alias.requires_original_bounds &&
        !alloc_info.shared_alloc_syms.empty()) {
      return false;
    }
    const bool target_has_stride = any_stride_defined(target_info.dims);
    const bool alloc_has_stride = any_stride_defined(alloc_info.dims);

    // Figure out what the actual alias dimension will be by substituting the target into it.
    std::vector<dim_expr> alloc_dims = alloc_info.dims;

    for (dim_expr& i : alloc_dims) {
      i.bounds = substitute_buffer(i.bounds, target, target_info.dims);
      i.stride = substitute_buffer(i.stride, target, target_info.dims);
      i.fold_factor = substitute_buffer(i.fold_factor, target, target_info.dims);
    }

    std::vector<dim_expr> alias_dims = alias.dims;

    for (dim_expr& i : alias_dims) {
      i.bounds = substitute_buffer(i.bounds, target, target_info.dims);
      i.stride = substitute_buffer(i.stride, target, target_info.dims);
      i.fold_factor = substitute_buffer(i.fold_factor, target, target_info.dims);
    }

    // If the allocation was grown to accommodate another alias, we can't trust assume_in_bounds
    // and need to re-check whether the (possibly grown) allocation fits within the target.
    bool assume_in_bounds = alias.assume_in_bounds && alloc_info.shared_alloc_syms.empty();
    if (!assume_in_bounds) {
      bool in_bounds = true;
      for (std::size_t d = 0; d < alloc_dims.size(); ++d) {
        if (d < alias.permutation.size() && alias.permutation[d] == transpose::new_dim) {
          // This dimension is not a dimension of the target (e.g. a broadcast, or a dimension of extent 1), so it
          // can't be out of bounds of the target.
          continue;
        }
        const dim_expr& alias_dim = alias_dims[d];
        if (!prove_true(alloc_dims[d].bounds.min >= alias_dim.bounds.min) ||
            !prove_true(alloc_dims[d].bounds.max <= alias_dim.bounds.max)) {
          // We don't know if this target is big enough for this allocation.
          if (target_info.is_input || target_info.is_output) {
            // We can't reallocate this buffer.
            return false;
          }
          in_bounds = false;
        }
      }

      alias.assume_in_bounds = in_bounds;
    }

    // If we plan to propagate strides from the alloc to the target (alloc has strides, target doesn't),
    // the propagated strides must be valid for the target's (possibly different) extents.
    if (alias.assume_in_bounds && alloc_has_stride && !target_has_stride) {
      if (std::all_of(alloc_dims.begin(), alloc_dims.end(), [&](const dim_expr& d) {
            return !d.stride.defined() || d.bounds.is_point() || prove_true(d.stride == alloc_info.elem_size);
          })) {
        // The only defined stride is elem_size, it can be propagated safely.
      } else {
        for (std::size_t d = 0; d < alloc_dims.size(); ++d) {
          const int target_d = alias.permutation[d];
          if (target_d < 0 || target_d >= static_cast<int>(target_info.dims.size())) continue;
          if (alloc_dims[d].bounds.is_point() || target_info.dims[target_d].bounds.is_point()) continue;
          if (!prove_true(alloc_dims[d].bounds.extent() == target_info.dims[target_d].bounds.extent())) {
            return false;
          }
        }
      }
    }

    // If the target doesn't have strides, we can propagate our strides there, but we need to make sure there are no
    // contradictions when we do so. This tracks what we want the strides to be.
    std::vector<expr> target_stride(target_info.dims.size());
    for (std::size_t d = 0; d < alloc_dims.size(); ++d) {
      const dim_expr& alias_dim = alias_dims[d];
      if (!alias.assume_in_bounds) {
        // The alias might grow the target allocation, so we can't use the target's strides.
        if (alloc_dims[d].stride.defined() || simplify(alias_dim.stride).defined()) {
          if (!prove_true(alloc_dims[d].stride == alias_dim.stride)) {
            // This alias would violate a constraint on the stride of the buffer.
            return false;
          }
        }
      } else if (!alloc_has_stride) {
        // The allocation doesn't care what the strides are.
      } else if (!target_has_stride) {
        if (!alloc_info.dims[d].stride.defined()) continue;
        int target_d = alias.permutation[d];
        if (target_d < static_cast<int>(target_stride.size())) {
          expr& target_stride_d = target_stride[target_d];
          if (target_stride_d.defined() && !prove_true(target_stride_d == alloc_info.dims[d].stride)) {
            // We tried to set the same dimension to two different strides.
            return false;
          }
          target_stride_d = alloc_info.dims[d].stride;
        } else if (!prove_true(alloc_info.dims[d].stride == 0)) {
          // This dimension must have stride 0, or we can't alias an implicit broadcast.
          return false;
        }
      } else if (alloc_dims[d].stride.defined()) {
        // There are strides on both the allocation and the target, they must be equal.
        if (!prove_true(alloc_dims[d].stride == alias_dim.stride)) {
          // This alias would violate a constraint on the stride of the buffer.
          return false;
        }
      }

      if (alloc_dims[d].fold_factor.defined()) {
        if (!alias_dim.fold_factor.defined() || is_constant(alias_dim.fold_factor, dim::unfolded)) {
          // The target isn't folded, we can alias this buffer. We lose our fold factor, but it's not going to occupy
          // any memory anyways if it's an alias.
        } else if (!prove_true(alias_dim.fold_factor >= alloc_dims[d].fold_factor)) {
          // The fold factor of this allocation does not evenly divide the target fold factor.
          // TODO: We could increase the fold factor like we do the bounds.
          return false;
        } else if (!prove_true((alias_dim.bounds.min % alias_dim.fold_factor) ==
                               (alloc_dims[d].bounds.min % alloc_dims[d].fold_factor))) {
          // The mins of folded buffers are not aligned.
          return false;
        }
      } else if ((alias_dim.fold_factor.defined() && !is_constant(alias_dim.fold_factor, dim::unfolded)) &&
                 !prove_true(alloc_dims[d].extent() <= alias_dim.fold_factor)) {
        // If the target is folded, but the op is not, we can only alias it if the extent of this dimension
        // is less than the fold factor.
        return false;
      }
    }
    return true;
  }

  void substitute_bounds_into_allocs(var sym, var src, const std::vector<dim_expr>& dims) {
    for (std::optional<buffer_info>& i : buffers) {
      if (!i) continue;
      for (dim_expr& d : i->dims) {
        d.bounds = substitute_buffer(d.bounds, sym, dims, src);
      }
    }
  }

public:
  copy_aliaser(
      node_context& ctx, const std::vector<buffer_expr_ptr>& inputs, const std::vector<buffer_expr_ptr>& outputs)
      : ctx(ctx) {
    for (const buffer_expr_ptr& i : inputs) {
      buffers[i->sym()] = buffer_info(i->dims(), i->elem_size(), /*is_input=*/true, /*is_output=*/false);
    }
    for (const buffer_expr_ptr& i : outputs) {
      buffers[i->sym()] = buffer_info(i->dims(), i->elem_size(), /*is_input=*/false, /*is_output=*/true);
    }
  }

  void visit(const let_stmt* op) override {
    std::vector<scoped_value_in_symbol_map<buffer_info>> scoped_buffers;
    for (const auto& p : op->lets) {
      if (const constant_buffer* cb = p.second.as<constant_buffer>()) {
        scoped_buffers.push_back(set_value_in_scope(
            buffers, p.first, buffer_info(buffer_dims(*cb->value), cb->value->elem_size, /*is_input=*/true)));
      }
    }
    stmt_mutator::visit(op);

    // When an allocation goes out of scope, we should remove it as an aliasing candidate.
    for (const auto& p : op->lets) {
      if (p.second.as<constant_buffer>()) {
        for (std::optional<buffer_info>& i : buffers) {
          if (i) i->do_not_alias(p.first);
        }
      }
    }
  }

  void visit(const allocate* op) override {
    auto s = set_value_in_scope(buffers, op->sym, buffer_info(to_vector(op->dims), op->elem_size));
    auto crop_depth =
        set_value_in_scope(alloc_crop_depth, op->sym, crops.size());
    stmt body = mutate(op->body);

    scoped_trace trace("visit(const allocate*)");
    buffer_info info = std::move(*buffers[op->sym]);
    var sym = !info.shared_alloc_syms.empty() ? info.shared_alloc_syms.back() : op->sym;

    // When an allocation goes out of scope, we should remove it as an aliasing candidate.
    for (std::optional<buffer_info>& i : buffers) {
      if (i) i->do_not_alias(op->sym);
    }

    // Make a set of dims for substituting the bounds (but not the stride or fold factor) of this symbol.
    std::vector<dim_expr> op_dims_bounds = info.dims;
    for (dim_expr& i : op_dims_bounds) {
      i.stride = expr();
      i.fold_factor = expr();
    }

    // We're leaving this scope, we should substitute any uses of this buffer's bounds in other buffers with the values
    // of those bounds.
    substitute_bounds_into_allocs(op->sym, var(), op_dims_bounds);

    if (info.producers > 1) {
      // Don't try to alias a buffer with more than one producer (e.g. copies that concatenate).
      // TODO: We might be able to handle this case, if all the producers have a compatible alias with the same target?
    } else {
      for (alias_info& alias : info.aliases) {
        if (alias.disabled) {
          continue;
        }

        var target_var = alias.target;
        std::optional<buffer_info>& target_info = buffers[target_var];
        assert(target_info);

        if (!alias_compatible(info, alias, target_var, *target_info)) {
          continue;
        }

        // The alias might have used the bounds/stride/fold_factor of this symbol, substitute them now.
        for (dim_expr& i : alias.dims) {
          i.bounds = substitute_buffer(i.bounds, op->sym, op->elem_size, op_dims_bounds);
          i.stride = substitute_buffer(i.stride, op->sym, op->elem_size, op_dims_bounds);
          i.fold_factor = substitute_buffer(i.fold_factor, op->sym, op->elem_size, op_dims_bounds);
        }
        for (expr& i : alias.at) {
          i = substitute_buffer(i, op->sym, op->elem_size, op_dims_bounds);
        }

        var alloc_var = target_var;
        if (!alias.assume_in_bounds) {
          assert(!target_info->is_output);
          assert(!target_info->is_input);  // We shouldn't be trying to write to an input anyways.
          // We allocated this buffer, make it big enough to share with this buffer.
          var old_sym = !target_info->shared_alloc_syms.empty() ? target_info->shared_alloc_syms.back() : target_var;
          std::string old_name = ctx.name(old_sym);
          alloc_var = ctx.insert_unique(old_name + "/" + ctx.name(sym));
          target_info->shared_alloc_syms.push_back(alloc_var);
          for (std::size_t d = 0; d < alias.permutation.size(); ++d) {
            // TODO: We may have proven this is unnecessary in alias_compatible, we can avoid this in such cases.
            // We need the bounds of the alias, as it exists in the target buffer. `alias.at` tells us where this alias
            // starts.
            int target_d = alias.permutation[d];
            if (target_d < static_cast<int>(target_info->dims.size())) {
              target_info->dims[target_d].bounds |= alias.at[target_d] + min_extent(0, alias.dims[d].bounds.extent());
            }
          }
        } else if (!any_stride_defined(target_info->dims) && !alias.is_contiguous_copy) {
          assert(info.dims.size() == alias.permutation.size());
          // The target doesn't have any strides, we might have some strides we assumed we could propagate.
          for (std::size_t d = 0; d < info.dims.size(); ++d) {
            const int target_d = alias.permutation[d];
            if (!info.dims[d].stride.defined() ||
                is_variable(info.dims[d].stride, target_var, buffer_field::stride, target_d)) {
              // This alias is asking for the stride of the target buffer.
            } else if (info.dims[d].bounds.is_point()) {
              // The alias dimension is extent 1, don't mess with strides.
            } else if (target_d >= static_cast<int>(target_info->dims.size())) {
              // This alias is a broadcast.
              assert(prove_true(info.dims[d].stride == 0));
            } else if (target_info->dims[target_d].stride.defined()) {
              // The target has a stride, and the alias wants a specific stride, they need to match.
              assert(prove_true(info.dims[d].stride == target_info->dims[target_d].stride));
            } else {
              target_info->dims[target_d].stride = info.dims[d].stride;
            }
          }
        }

        // Replace the allocation with a buffer using the dims (and maybe elem_size) the alias wants.
        expr elem_size = alias.elem_size.defined() ? alias.elem_size : op->elem_size;
        if (sym != op->sym) {
          body = crop_buffer::make(op->sym, sym, dims_bounds(op->dims), std::move(body));
        }
        // We want the bounds of the original allocation, but the strides and fold factor of the alias. This is related
        // to the `!depends_on(offset, dst).any()` branch in `is_copy`. We want to track two sets of bounds of aliases:
        // 1. The original bounds (the ones used here)
        // 2. The bounds the alias refers to.
        // These are often identical, as the `is_copy` code suggests. When they are not, we need the bounds the alias
        // refers to to check if the alias would grow the allocation (or it is out of bounds), but we still need the
        // original bounds, which we get here.
        std::vector<dim_expr> alias_dims = alias.dims;
        for (std::size_t d = 0; d < alias_dims.size(); ++d) {
          alias_dims[d].bounds = info.dims[d].bounds;
        }
        stmt result =
            make_buffer::make(sym, buffer_at(alloc_var, alias.at), elem_size, std::move(alias_dims), std::move(body));
        // Wrap with the original buffer in case we want to use the metadata in the construction of the buffer.
        result = make_buffer::make(sym, expr(), elem_size, op->dims, std::move(result));

        for (auto& i : target_info->aliases) {
          i.assume_in_bounds = i.assume_in_bounds && alias.assume_in_bounds;
        }

        if (elem_size.defined()) {
          result = block::make({check::make(elem_size == op->elem_size), result});
        }

        // If we aliased the source and destination of a copy with no padding, the copy can be removed.
        result = remove_copy(result, alias.copy);

        set_result(std::move(result));
        return;
      }
    }
    if (!body.same_as(op->body)) {
      if (!info.shared_alloc_syms.empty()) {
        // This allocation's bounds were expanded to accommodate aliases. Make a new expanded allocation, and make the
        // original allocation a crop of the expanded allocation.
        const std::vector<var>& syms = info.shared_alloc_syms;
        for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
          body = substitute(body, syms[i], syms.back());
        }
        body = crop_buffer::make(op->sym, syms.back(), dims_bounds(op->dims), std::move(body));
      }
      stmt result = allocate::make(sym, op->storage, op->elem_size, std::move(info.dims), std::move(body));
      // Wrap with the original buffer in case we want to use the metadata in the construction of the buffer.
      result = make_buffer::make(op->sym, expr(), op->elem_size, op->dims, std::move(result));
      set_result(std::move(result));
    } else {
      set_result(op);
    }
  }

  void visit(const loop* op) override {
    stmt body = mutate(op->body);
    if (body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(clone_with(op, std::move(body)));
    }

    symbol_map<interval_expr> loop_bounds;
    loop_bounds[op->sym] = op->bounds;

    for (std::optional<buffer_info>& i : buffers) {
      if (!i) continue;
      for (dim_expr& d : i->dims) {
        if (depends_on(d.bounds, op->sym).any()) {
          d.bounds = bounds_of(d.bounds, loop_bounds);
        }
      }
    }
  }

  void visit(const call_stmt* op) override {
    set_result(op);
    if (op->attrs->name == "memcpy") {
      assert(op->inputs.size() == 1);
      assert(op->outputs.size() == 1);
      var in = op->inputs[0];
      var out = op->outputs[0];
      std::optional<buffer_info>& input_info = buffers[in];
      std::optional<buffer_info>& output_info = buffers[out];
      if (output_info) output_info->producers++;
      if (input_info && output_info) {
        alias_info fwd;
        fwd.target = out;
        fwd.copy = op;
        fwd.dims = input_info->dims;
        fwd.at = buffer_mins(out, output_info->dims.size());
        fwd.is_contiguous_copy = true;
        fwd.assume_in_bounds = true;
        input_info->aliases.push_back(std::move(fwd));

        alias_info back;
        back.target = in;
        back.copy = op;
        back.dims = output_info->dims;
        back.at = buffer_mins(in, input_info->dims.size());
        back.is_contiguous_copy = true;
        back.assume_in_bounds = true;
        output_info->aliases.push_back(std::move(back));
      }
    }
  }

  // Returns true if the dst dim `dst_d` of `op` is a slice of `src_d`: the dst
  // has at most one element in this dimension, and the src coordinate only
  // depends on that dst dimension.
  bool is_slice(const copy_stmt* op, int src_d, int dst_d) {
    if (op->pad.defined() || src_d == transpose::new_dim) return false;
    for (int i = 0; i < static_cast<int>(op->dst_x.size()); ++i) {
      if (i != dst_d && depends_on(op->src_x[src_d], op->dst_x[i]).var)
        return false;
    }
    return has_at_most_one_element(op->dst, dst_d);
  }

  void alias_copy_dst(const copy_stmt* op) {
    scoped_trace trace("alias_copy_dst");
    std::optional<buffer_info>& info = buffers[op->dst];
    if (info) info->producers++;
    if (!info || info->is_output) {
      // We didn't allocate the dst.
      return;
    }
    // We allocated the dst. We might be able to replace the allocation with an alias of the src.
    // This case is a straightforward use of is_copy, which produces the dims that should be the src of a copy, which
    // are the same dimensions we want the dst to be.

    alias_info a;
    a.target = op->src;
    a.copy = op;
    a.at = to_vector(op->src_x);
    a.permutation.assign(info->dims.size(), transpose::new_dim);
    a.dims.resize(info->dims.size());
    for (int dst_d = 0; dst_d < static_cast<int>(op->dst_x.size()); ++dst_d) {
      int src_d;
      if (!is_copy_dst_dim(op, dst_d, src_d)) {
        return;
      }

      dim_expr src_dim;
      expr at;
      if (!is_copy(op, src_d, dst_d, at, src_dim)) {
        if (!is_slice(op, src_d, dst_d)) {
          return;
        }
        // The dst has at most one element in this dimension, so this is a slice
        // of the src, even though the src coordinate is not a linear function
        // of the dst coordinate. The stride of this dimension doesn't matter.
        a.at[src_d] = substitute(op->src_x[src_d], op->dst_x[dst_d],
                                 buffer_min(op->dst, dst_d));
        if (dst_d < static_cast<int>(a.dims.size())) {
          const expr& stride = info->dims[dst_d].stride;
          a.dims[dst_d] = {buffer_bounds(op->dst, dst_d),
                           stride.defined() ? stride : expr(0), expr()};
          a.requires_original_bounds = true;
        }
        continue;
      }

      if (at.defined()) {
        a.at[src_d] = at - src_dim.bounds.min + buffer_min(op->dst, dst_d);
      }

      if (dst_d >= static_cast<int>(a.dims.size())) {
        // This dst dim was simplified away (it was a broadcast dim beyond the allocation rank). Skip it.
        continue;
      }

      // We want the bounds of the original dst dimension, but the memory layout of the src dimension. This may
      // require the allocation to be expanded to accommodate this alias.
      a.dims[dst_d] = {buffer_bounds(op->dst, dst_d), src_dim.stride, src_dim.fold_factor};
      a.permutation[dst_d] = src_d;
    }

    // If there is no padding, we can assume that the src is always in bounds of dst.
    a.assume_in_bounds = !op->pad.defined();

    a.elem_size = buffer_elem_size(op->src);

    info->aliases.push_back(std::move(a));
  }

  void alias_copy_src(const copy_stmt* op) {
    scoped_trace trace("alias_copy_src");
    std::optional<buffer_info>& info = buffers[op->src];
    if (!info || info->is_input) {
      // We didn't allocate the src.
      return;
    }
    // We allocated the src. We might be able to replace the allocation with an alias of the dst.
    // In this case, we're going to make the src an alias of another buffer. We're more limited in what we can do here
    // vs. the above case, because we can't expect producers to handle everything the copy is doing (such as
    // broadcasting).

    alias_info a;
    a.target = op->dst;
    a.copy = op;
    a.at.resize(op->dst_x.size());
    a.dims.resize(info->dims.size());
    a.permutation.assign(info->dims.size(), transpose::new_dim);
    for (int dst_d = 0; dst_d < static_cast<int>(op->dst_x.size()); ++dst_d) {
      int src_d;
      if (!is_copy_dst_dim(op, dst_d, src_d)) {
        return;
      }

      if (src_d == transpose::new_dim) {
        // We can't handle a broadcast here, because we can't ask the producer of our src to produce more dimensions.
        return;
      }

      expr offset = simplify(op->src_x[src_d] - op->dst_x[dst_d]);
      if (depends_on(offset, op->dst_x).any()) {
        // This is not a simple copy, we can't handle it here.
        return;
      }

      // We want the intersection of the bounds of the src and dst, but with dst's memory layout.
      // Conceptually, we really just want the bounds of the src, but including the bounds of the dst enables us to
      // detect when the dst is smaller than the src, which makes the alias invalid.
      if (src_d < static_cast<int>(info->dims.size())) {
        a.dims[src_d] = {
            info->dims[src_d].bounds & (buffer_bounds(op->dst, dst_d) + offset),
            buffer_stride(op->dst, dst_d),
            buffer_fold_factor(op->dst, dst_d),
        };
        a.at[dst_d] = info->dims[src_d].bounds.min - offset;
        a.permutation[src_d] = dst_d;
      } else {
        a.at[dst_d] = -offset;
      }
    }

    for (std::size_t src_d = 0; src_d < a.dims.size(); ++src_d) {
      dim_expr& d = a.dims[src_d];
      if (d.stride.defined()) continue;
      const dim_expr& src_dim = info->dims[src_d];
      if (a.permutation[src_d] != transpose::new_dim || !prove_true(src_dim.bounds.min == src_dim.bounds.max)) {
        // We didn't define all the dimensions of the buffer we want to replace.
        return;
      }
      // This dimension of the src is not a dimension of the dst, but it has extent 1, so the stride doesn't matter.
      d.stride = src_dim.stride.defined() ? src_dim.stride : expr(0);
    }

    a.assume_in_bounds = false;
    a.elem_size = buffer_elem_size(op->dst);

    info->aliases.push_back(std::move(a));
  }

  void visit(const copy_stmt* op) override {
    set_result(op);

    alias_copy_dst(op);
    alias_copy_src(op);
  }

  void merge_buffer_info(symbol_map<buffer_info>& old_buffers, var sym, var src,
      function_ref<void(alias_info&)> handler, span<int> dim_map) {
    // Build sub_dims to substitute buffer metadata of sym with the corresponding src dimensions.
    // dim_map remaps dimensions: sym.dim[d] corresponds to src.dim[dim_map[d]].
    std::vector<dim_expr> sub_dims(dim_map.size());
    for (std::size_t d = 0; d < dim_map.size(); ++d) {
      sub_dims[d] = {
          buffer_bounds(src, dim_map[d]),
          buffer_stride(src, dim_map[d]),
          buffer_fold_factor(src, dim_map[d]),
      };
    }

    for (std::size_t i = 0; i < buffers.size(); ++i) {
      if (!buffers[i]) continue;
      for (auto& a : buffers[i]->aliases) {
        if (a.target == sym) {
          handler(a);
        }
        if (a.target != sym && var(i) != sym) {
          continue;
        }
        // Substitute buffer metadata of sym with the corresponding src dimensions.
        for (dim_expr& d : a.dims) {
          d = substitute_buffer(d, sym, sub_dims, src);
        }
        a.elem_size = substitute_buffer(a.elem_size, sym, sub_dims, src);
        for (expr& at : a.at) {
          at = substitute_buffer(at, sym, sub_dims, src);
        }
        // Substitute remaining non-buffer references to sym.
        for (dim_expr& d : a.dims) {
          d = substitute(d, sym, src);
        }
        a.elem_size = substitute(a.elem_size, sym, src);
        for (expr& at : a.at) {
          at = substitute(at, sym, src);
        }
      }
    }

    // Add the old alias candidates back to the alias info.
    old_buffers.reserve(std::max(buffers.size(), old_buffers.size()));
    const std::size_t orig_src_shared_size =
        old_buffers[src] ? old_buffers[src]->shared_alloc_syms.size() : 0;
    bool merged_src = false;
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      if (!buffers[i]) continue;
      std::optional<buffer_info> info = std::move(buffers[i]);
      const var target_var = var(i) != sym ? var(i) : src;
      const bool merging_second_src = (target_var == src && merged_src);
      std::optional<buffer_info>& old_info = old_buffers[target_var];
      if (!old_info) {
        old_info = buffer_info(info->dims, info->elem_size, info->is_input, info->is_output);
      } else if (merging_second_src) {
        // Both `src` and `sym` (with `sym != src`) exist in `buffers` and map to `old_buffers[src]`.
        // Merge their dims and shared_alloc_syms instead of overwriting the first with the second.
        assert(old_info->dims.size() == info->dims.size());
        for (std::size_t d = 0; d < old_info->dims.size(); ++d) {
          if (!old_info->dims[d].bounds.same_as(info->dims[d].bounds)) {
            old_info->dims[d].bounds = simplify(old_info->dims[d].bounds | info->dims[d].bounds);
          }
          if (!old_info->dims[d].stride.defined() && info->dims[d].stride.defined()) {
            old_info->dims[d].stride = info->dims[d].stride;
          }
        }
        old_info->producers += info->producers;
      } else {
        old_info->dims = std::move(info->dims);
        old_info->elem_size = std::move(info->elem_size);
        old_info->producers += info->producers;
      }
      if (target_var == src) merged_src = true;
      if (!info->shared_alloc_syms.empty()) {
        if (merging_second_src) {
          for (std::size_t k = orig_src_shared_size; k < info->shared_alloc_syms.size(); ++k) {
            if (std::find(old_info->shared_alloc_syms.begin(), old_info->shared_alloc_syms.end(),
                          info->shared_alloc_syms[k]) == old_info->shared_alloc_syms.end()) {
              old_info->shared_alloc_syms.push_back(info->shared_alloc_syms[k]);
            }
          }
        } else {
          old_info->shared_alloc_syms = std::move(info->shared_alloc_syms);
        }
      }
      for (alias_info& a : info->aliases) {
        if (a.target == sym) {
          a.target = src;
        }
        old_info->aliases.push_back(std::move(a));
      }
    }
    std::swap(old_buffers, buffers);
  }

  template <typename T>
  void visit_buffer_mutator(const T* op, function_ref<void(alias_info&)> handler, span<int> dim_map) {
    // We need to know which alias candidates are added inside this mutator.
    symbol_map<buffer_info> old_buffers(buffers.size());
    std::swap(old_buffers, buffers);
    // Copy the buffer info, but not alias candidates, we'll copy those back later below.
    for (std::size_t i = 0; i < old_buffers.size(); ++i) {
      if (old_buffers[i]) {
        buffers[i] = buffer_info(
            old_buffers[i]->dims, old_buffers[i]->elem_size, old_buffers[i]->is_input, old_buffers[i]->is_output);
        buffers[i]->shared_alloc_syms = old_buffers[i]->shared_alloc_syms;
      }
    }

    auto set_info_sym = set_value_in_scope(buffers, op->sym, buffers[op->src]);
    stmt_mutator::visit(op);

    scoped_trace trace("visit_buffer_mutator");
    merge_buffer_info(old_buffers, op->sym, op->src, handler, dim_map);
  }

  void visit(const slice_buffer* op) override {
    // Build dim_map: sym has fewer dims than src (sliced dims removed).
    std::size_t src_rank = buffers[op->src] ? buffers[op->src]->dims.size() : 0;
    std::vector<int> dim_map;
    for (std::size_t d = 0; d < src_rank; ++d) {
      if (d < op->at.size() && op->at[d].defined()) continue;
      dim_map.push_back(d);
    }
    visit_buffer_mutator(
        op,
        [=](alias_info& alias) {
          for (std::size_t d = 0; d < op->at.size(); ++d) {
            if (!op->at[d].defined()) continue;
            alias.at.insert(alias.at.begin() + d, op->at[d]);
            for (int& p : alias.permutation) {
              if (p >= static_cast<int>(d)) ++p;
            }
          }
        },
        dim_map);
  }

  void visit(const slice_dim* op) override {
    // Build dim_map: sym.dim[d] = src.dim[d < op->dim ? d : d + 1].
    std::size_t src_rank = buffers[op->src] ? buffers[op->src]->dims.size() : 0;
    std::vector<int> dim_map(src_rank > 0 ? src_rank - 1 : 0);
    for (int d = 0; d < static_cast<int>(dim_map.size()); ++d) {
      dim_map[d] = d < op->dim ? d : d + 1;
    }
    visit_buffer_mutator(
        op,
        [=](alias_info& alias) {
          alias.at.insert(alias.at.begin() + op->dim, op->at);
          for (int& p : alias.permutation) {
            if (p >= op->dim) ++p;
          }
        },
        dim_map);
  }

  void visit(const crop_buffer* op) override {
    std::size_t rank = buffers[op->src] ? buffers[op->src]->dims.size() : 0;

    std::vector<dim_expr> subs(op->bounds.size());
    for (std::size_t i = 0; i < subs.size(); ++i) {
      subs[i].bounds = op->bounds[i] & buffer_bounds(op->src, i);
    }
    crops.push_back({op->sym, op->src, subs});
    visit_buffer_mutator(op, [](alias_info&) {}, iota(rank));
    crops.pop_back();

    substitute_bounds_into_allocs(op->sym, op->src, subs);
  }

  void visit(const crop_dim* op) override {
    std::size_t rank = buffers[op->src] ? buffers[op->src]->dims.size() : 0;

    std::vector<dim_expr> subs(op->dim + 1);
    subs[op->dim].bounds = op->bounds & buffer_bounds(op->src, op->dim);
    crops.push_back({op->sym, op->src, subs});
    visit_buffer_mutator(op, [](alias_info&) {}, iota(rank));
    crops.pop_back();

    substitute_bounds_into_allocs(op->sym, op->src, subs);
  }

  void visit(const clone_buffer* op) override {
    std::size_t rank = buffers[op->src] ? buffers[op->src]->dims.size() : 0;
    visit_buffer_mutator(op, [](alias_info&) {}, iota(rank));
  }

  void visit(const transpose* op) override {
    // op->dims maps new -> old: sym.dim[i] = src.dim[op->dims[i]].
    visit_buffer_mutator(
        op,
        [=](alias_info& alias) {
          // Reorder at from sym's dim order to src's dim order.
          std::vector<expr> new_at(op->dims.size());
          for (std::size_t i = 0; i < op->dims.size() && i < alias.at.size(); ++i) {
            new_at[op->dims[i]] = std::move(alias.at[i]);
          }
          alias.at = std::move(new_at);
          // Update permutation: sym's dim p maps to src's dim op->dims[p].
          for (int& p : alias.permutation) {
            if (p < static_cast<int>(op->dims.size())) {
              p = op->dims[p];
            }
          }
        },
        op->dims);
  }
};

}  // namespace

stmt alias_copies(const stmt& s, node_context& ctx, const std::vector<buffer_expr_ptr>& inputs,
    const std::vector<buffer_expr_ptr>& outputs) {
  scoped_trace trace("alias_copies");
  return copy_aliaser(ctx, inputs, outputs).mutate(s);
}

namespace {

class in_place_aliaser : public stmt_mutator {
  struct buffer_info {
    // The name of the allocation or output variable that this buffer is derived from.
    var root;

    std::vector<dim_expr> dims;

    // Which loop level this allocation appears at. We assume that buffers allocated outside the pipeline
    // get this default, which indicates that the buffer is effectively inside any possible loop, allowing it to be
    // reused as an output.
    int loop_level = std::numeric_limits<int>::max();

    bool allow_alias = true;
  };
  // Tracks buffer symbols that are actually the same buffer.
  symbol_map<buffer_info> buffers;

  // Tracks buffers that we intend to replace with a crop.
  symbol_map<var> backward;
  symbol_map<var> forward;

  // Tracks if a buffer is used. Buffers start out unused, and we visit block stmts in reverse order, so the first use
  // we encounter is the last use of the buffer.
  symbol_map<int> use_count;

  int loop_level = 0;

public:
  in_place_aliaser(const std::vector<buffer_expr_ptr>& outputs) {
    for (const buffer_expr_ptr& i : outputs) {
      // Treat outputs as being used to preserve their results.
      buffers[i->sym()] = {i->sym()};
      use_count[i->sym()] = 1;
    }
  }

  bool fold_factors_strides_same(span<dim_expr> alloc_dims, span<dim_expr> alias_dims) {
    if (alloc_dims.size() > alias_dims.size()) {
      return !(std::any_of(alloc_dims.begin(), alloc_dims.end(),
          [&](const dim_expr& i) { return i.stride.defined() || i.fold_factor.defined(); }));
    }
    for (std::size_t ix = 0; ix < alloc_dims.size(); ++ix) {
      if (alloc_dims[ix].stride.defined() && !prove_true(alloc_dims[ix].stride == alias_dims[ix].stride)) return false;
      if (alloc_dims[ix].fold_factor.defined() && !prove_true(alloc_dims[ix].fold_factor == alias_dims[ix].fold_factor))
        return false;
    }
    return true;
  }

  // Update the available aliasing opportunities to account for an aliasing. This allows a chain of multiple operations
  // to alias an input and an output to the same buffer.
  static void inherit_aliases(symbol_map<var>& used, symbol_map<var>& other, var alias, var target) {
    std::optional<var> inherited = other.lookup(alias);
    if (inherited && inherited->defined() && *inherited != target) {
      other[target] = *inherited;
      if (used.lookup(*inherited) == alias) used[*inherited] = target;
    } else {
      other.erase(target);
    }
  }

  void visit(const allocate* op) override {
    auto set_buffer = set_value_in_scope(buffers, op->sym, {op->sym, to_vector(op->dims), loop_level});
    auto set_back = set_value_in_scope(backward, op->sym, var());
    auto set_fwd = set_value_in_scope(forward, op->sym, var());
    auto set_used = set_value_in_scope(use_count, op->sym, 0);
    stmt body = mutate(op->body);

    std::optional<var> back = backward.lookup(op->sym);
    std::optional<var> fwd = forward.lookup(op->sym);
    int uses = *use_count.lookup(op->sym);

    bool can_alias = true;
    if (uses != 1) {
      // TODO: Try to relax constraint that there is only one use. We already limit aliases to be the last use. The
      // problem with multiple uses is the buffer we use instead of this allocation might be bigger, and the other use
      // needs those values missing from this allocation.
      can_alias = false;
    }

    if (can_alias && back && back->defined() && buffers.lookup(*back) &&
        fold_factors_strides_same(op->dims, buffers[*back]->dims)) {
      inherit_aliases(backward, forward, op->sym, *back);
      set_result(crop_buffer::make(op->sym, *back, dims_bounds(op->dims), std::move(body)));
    } else if (can_alias && fwd && fwd->defined() && buffers.lookup(*fwd) &&
               fold_factors_strides_same(op->dims, buffers[*fwd]->dims)) {
      inherit_aliases(forward, backward, op->sym, *fwd);
      set_result(crop_buffer::make(op->sym, *fwd, dims_bounds(op->dims), std::move(body)));
    } else if (!body.same_as(op->body)) {
      set_result(clone_with(op, std::move(body)));
    } else {
      set_result(op);
    }
  }

  void add_use(var buf) {
    std::optional<int>& uses = use_count[buf];
    if (!uses) uses = 0;
    ++(*uses);
  }

  void visit(const call_stmt* op) override {
    set_result(op);

    for (var i : op->inputs) {
      std::optional<buffer_info>& input_alloc = buffers[i];
      if (!input_alloc) continue;
      add_use(input_alloc->root);
    }

    if (op->attrs->name == "memcpy") {
      // We can't handle this, it should have been handled by copy_aliaser if it could be aliased.
      return;
    }

    for (std::size_t o = 0; o < op->outputs.size(); ++o) {
      std::optional<buffer_info> output_alloc = buffers.lookup(op->outputs[o]);
      if (!output_alloc || !output_alloc->allow_alias) {
        // We don't know how to alias this buffer.
        continue;
      }
      if (output_alloc->loop_level < loop_level) {
        // This allocation is at an outer loop level.
        // TODO: We could still alias this if we can prove that this allocation is written everywhere it's read inside
        // this loop.
        continue;
      }
      for (std::size_t i = 0; i < op->inputs.size(); ++i) {
        const std::size_t bit = o * op->inputs.size() + i;
        if (bit > 31) break;
        if ((op->attrs->allow_in_place & (1 << bit)) == 0) {
          continue;
        }

        std::optional<buffer_info>& input_alloc = buffers[op->inputs[i]];
        if (!input_alloc) continue;
        if (input_alloc->root == output_alloc->root) {
          // This call is already computed in place, there's nothing to alias.
          continue;
        }
        if (!input_alloc->allow_alias || !use_count[input_alloc->root] || *use_count[input_alloc->root] > 1) {
          // We're traversing blocks backwards, if we already had a use, this is not the last use of the buffer, we
          // can't alias it.
          continue;
        }
        if (input_alloc->loop_level < loop_level) {
          // This allocation is at an outer loop level.
          continue;
        }

        backward[output_alloc->root] = input_alloc->root;
        forward[input_alloc->root] = output_alloc->root;
        break;
      }
    }
  }

  void visit(const copy_stmt* op) override {
    set_result(op);
    std::optional<buffer_info> src = buffers.lookup(op->src);
    if (src) add_use(src->root);
  }

  // TODO: We can handle some of these buffer mutators here.
  template <typename T>
  void visit_opaque_buffer_decl(const T* op, var src) {
    // These are buffer declarations that we don't want to allow aliasing through.
    std::optional<buffer_info> info = buffers.lookup(src);
    if (info) info->allow_alias = false;
    auto s = set_value_in_scope(buffers, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const make_buffer* op) override { visit_opaque_buffer_decl(op, find_buffer_data_dependency(op->base)); }
  void visit(const slice_buffer* op) override { visit_opaque_buffer_decl(op, op->src); }
  void visit(const slice_dim* op) override { visit_opaque_buffer_decl(op, op->src); }
  void visit(const transpose* op) override { visit_opaque_buffer_decl(op, op->src); }

  template <typename T>
  void visit_buffer_decl(const T* op, var src) {
    auto s = set_value_in_scope(buffers, op->sym, buffers.lookup(src));
    stmt_mutator::visit(op);
  }

  void visit(const crop_buffer* op) override { visit_buffer_decl(op, op->src); }
  void visit(const crop_dim* op) override { visit_buffer_decl(op, op->src); }
  void visit(const clone_buffer* op) override { visit_buffer_decl(op, op->src); }

  void visit(const block* op) override {
    std::vector<stmt> stmts;
    stmts.reserve(op->stmts.size());
    bool changed = false;
    for (auto i = op->stmts.rbegin(); i != op->stmts.rend(); ++i) {
      stmts.push_back(mutate(*i));
      changed = changed || !stmts.back().same_as(*i);
    }
    if (!changed) {
      set_result(op);
    } else {
      std::reverse(stmts.begin(), stmts.end());
      set_result(block::make(std::move(stmts)));
    }
  }

  void visit(const loop* op) override {
    ++loop_level;
    stmt_mutator::visit(op);
    --loop_level;
  }
};

}  // namespace

stmt alias_in_place(const stmt& s, const std::vector<buffer_expr_ptr>& outputs) {
  scoped_trace trace("alias_in_place");
  return in_place_aliaser(outputs).mutate(s);
}

namespace {

template <typename T>
bool match(span<T> a, span<T> b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!match(a[i], b[i])) return false;
  }
  return true;
}

class sibling_fuser : public stmt_mutator {
  // Sibling buffer declarations can be fused if they produce the same buffer (same parameters).
  static bool can_fuse(const allocate* a, const allocate* b) {
    return a->storage == b->storage && match(a->elem_size, b->elem_size) && match<dim_expr>(a->dims, b->dims);
  }
  static bool can_fuse(const make_buffer* a, const make_buffer* b) {
    return match(a->base, b->base) && match(a->elem_size, b->elem_size) && match<dim_expr>(a->dims, b->dims);
  }
  static bool can_fuse(const crop_dim* a, const crop_dim* b) {
    return a->src == b->src && a->dim == b->dim && match(a->bounds, b->bounds);
  }
  static bool can_fuse(const crop_buffer* a, const crop_buffer* b) {
    return a->src == b->src && match<interval_expr>(a->bounds, b->bounds);
  }
  static bool can_fuse(const slice_dim* a, const slice_dim* b) {
    return a->src == b->src && a->dim == b->dim && match(a->at, b->at);
  }
  static bool can_fuse(const slice_buffer* a, const slice_buffer* b) {
    return a->src == b->src && match<expr>(a->at, b->at);
  }
  static bool can_fuse(const transpose* a, const transpose* b) { return a->src == b->src && a->dims == b->dims; }

  template <typename T>
  static bool fuse(const T* a, const T* b, stmt& result) {
    if (!a || !b || !can_fuse(a, b)) return false;

    stmt body = block::make({a->body, substitute(b->body, b->sym, a->sym)});
    result = clone_with(a, std::move(body));
    return true;
  }

  static bool fuse(stmt& a, const stmt& b) {
    return fuse(a.as<allocate>(), b.as<allocate>(), a) || fuse(a.as<make_buffer>(), b.as<make_buffer>(), a) ||
           fuse(a.as<crop_dim>(), b.as<crop_dim>(), a) || fuse(a.as<crop_buffer>(), b.as<crop_buffer>(), a) ||
           fuse(a.as<slice_dim>(), b.as<slice_dim>(), a) || fuse(a.as<slice_buffer>(), b.as<slice_buffer>(), a) ||
           fuse(a.as<transpose>(), b.as<transpose>(), a);
  }

public:
  void visit(const block* op) override {
    if (op->stmts.empty()) {
      set_result(op);
      return;
    }
    std::vector<stmt> result;
    result.reserve(op->stmts.size());

    // TODO: This currently only looks for immediately adjacent nodes that can be fused. We can also try to fuse
    // ops with intervening ops, but this isn't obviously a simplification, and in the case of allocations, may
    // increase peak memory usage.
    result.push_back(op->stmts.front());
    bool changed = false;
    auto mutate_back = [&]() {
      stmt m = mutate(result.back());
      if (!m.same_as(result.back())) {
        result.back() = std::move(m);
        changed = true;
      }
    };
    for (std::size_t i = 1; i < op->stmts.size(); ++i) {
      if (!fuse(result.back(), op->stmts[i])) {
        mutate_back();
        result.push_back(op->stmts[i]);
      } else {
        changed = true;
      }
    }
    mutate_back();

    if (changed) {
      set_result(block::make(std::move(result)));
    } else {
      set_result(op);
    }
  }
};

}  // namespace

stmt fuse_siblings(const stmt& s) {
  scoped_trace trace("fuse_siblings");
  return sibling_fuser().mutate(s);
}

stmt implement_copy(const copy_stmt* op, node_context& ctx) {
  scoped_trace trace("implement_copy");
  // Start by making a call to copy.
  // We're going to slice this buffer, to avoid messing with metadata in the user expressions, work on a clone instead.
  var dst = ctx.insert_unique(ctx.name(op->dst) + ".sliced");
  call_stmt::attributes copy_attrs;
  copy_attrs.name = "copy";
  stmt result;
  if (!op->pad.defined()) {
    // Unpadded copy requires dst to be in bounds of src, so extent-1 batch dims
    // on dst can safely be sliced off both src and dst.
    copy_attrs.min_rank = 0;
    var inputs[] = {op->src};
    var outputs[] = {dst};
    result = call_stmt::make(
        [impl = op->impl](const call_stmt* op, const eval_context& ctx) -> index_t {
          const raw_buffer* src_buf = ctx.lookup_buffer(op->inputs[0]);
          const raw_buffer* dst_buf = ctx.lookup_buffer(op->outputs[0]);
          assert(src_buf);
          assert(dst_buf);
          impl(*src_buf, *dst_buf, no_padding);
          return 0;
        },
        inputs, outputs, {}, std::move(copy_attrs));
  } else {
    var args[] = {op->src, dst, op->pad};
    result = call_stmt::make(
        [impl = op->impl](const call_stmt* op, const eval_context& ctx) -> index_t {
          // TODO: This passes the src buffer as an output, not an input, because slinky thinks the bounds of inputs
          // don't matter. But in this case, they do...
          const raw_buffer* src_buf = ctx.lookup_buffer(op->outputs[0]);
          const raw_buffer* dst_buf = ctx.lookup_buffer(op->outputs[1]);
          const raw_buffer* pad_buf = ctx.lookup_buffer(op->outputs[2]);
          assert(src_buf);
          assert(dst_buf);
          assert(pad_buf);
          impl(*src_buf, *dst_buf, *pad_buf);
          return 0;
        },
        span<var>{}, args, {}, std::move(copy_attrs));
  }

  std::vector<expr> src_x = to_vector(op->src_x);
  std::vector<var> dst_x = to_vector(op->dst_x);
  std::vector<dim_expr> src_dims;

  // If we just leave these two arrays alone, the copy will be correct, but slow.
  // We can speed it up by finding dimensions we can let pass through to the copy.
  for (int dst_d = 0; dst_d < static_cast<int>(dst_x.size()); ++dst_d) {
    int src_d;
    if (!is_copy_dst_dim(op, dst_d, src_d)) {
      continue;
    }

    dim_expr src_dim;
    expr at;
    if (is_copy(op, src_d, dst_d, at, src_dim)) {
      src_dims.push_back(src_dim);
      if (at.defined()) {
        src_x[src_d] = at;
      }
      dst_x[dst_d] = var();
    }
  }

  // TODO: Try to optimize reshapes, where the index of the input is an "unpacking" of a flat index of the output.
  // This will require the simplifier to understand the constraints implied by the checks on the buffer metadata
  // at the beginning of the pipeline, e.g. that
  // buffer_stride(dst, d) == buffer_stride(dst, d - 1) * buffer_extent(dst, d - 1).

  // Rewrite the source buffer to be only the dimensions of the src we want to pass to copy.
  result = make_buffer::make(op->src, buffer_at(op->src, src_x), buffer_elem_size(op->src), src_dims, result);

  // Any dimensions left need loops and slices.
  for (int d = 0; d < static_cast<index_t>(dst_x.size()); ++d) {
    if (!dst_x[d].defined()) continue;
    result = slice_dim::make(dst, dst, d, dst_x[d], result);
    result = loop::make(dst_x[d], loop::serial, buffer_bounds(dst, d), 1, result);
  }
  return clone_buffer::make(dst, op->dst, std::move(result));
}

stmt implement_copies(const stmt& s, node_context& ctx) {
  scoped_trace trace("implement_copies");
  return recursive_mutate<copy_stmt>(s, [&](const copy_stmt* op) { return implement_copy(op, ctx); });
}

namespace {

class insert_free_into_allocate : public stmt_mutator {
  // Contains the sym of the allocate node + all other buffer nodes which reference it.
  std::vector<var> names;
  // If we found some statement which references anything from `names`.
  bool found = false;
  // We don't want to insert into the very last statement of the block,
  // so use this flag to mark that we visited at least one.
  bool visited_something = false;

public:
  insert_free_into_allocate(var name) { names.push_back(name); }

  void visit(const block* op) override {
    // Visit blocks in reverse order.
    std::vector<stmt> stmts(op->stmts.size());
    bool changed = false;
    for (int i = static_cast<int>(op->stmts.size()) - 1; i >= 0; --i) {
      // Don't mutate the rest if we changed one of the block's statements.
      if (changed || found) {
        stmts[i] = op->stmts[i];
      } else {
        stmts[i] = mutate(op->stmts[i]);
      }
      // We don't want to insert into the very last statement of the block,
      // so use this flag to mark that we visited at least one.
      visited_something = true;
      changed = changed || !stmts[i].same_as(op->stmts[i]);
    }
    if (!changed) {
      set_result(op);
    } else {
      set_result(block::make(std::move(stmts)));
    }
  }

  // Handler for the `terminal` nodes.
  void visit_terminal(stmt s) {
    if (!found && depends_on(s, names).any()) {
      found = true;
      if (visited_something) {
        s = block::make({std::move(s), check::make(call::make(intrinsic::free, {names.front()}))});
      }
    }

    set_result(std::move(s));
  }

  void visit(const loop* op) override { visit_terminal(stmt(op)); }
  void visit(const call_stmt* op) override { visit_terminal(stmt(op)); }
  void visit(const copy_stmt* op) override { visit_terminal(stmt(op)); }
  void visit(const check* op) override { visit_terminal(stmt(op)); }
  void visit(const let_stmt* op) override { visit_terminal(stmt(op)); }

  // Remaining functions collect all the buffer symbols which refer the original allocate
  // symbol or its dependencies.
  void visit(const make_buffer* op) override {
    bool base_depends = depends_on(op->base, names).any();
    found = found || base_depends;
    if (std::find(names.begin(), names.end(), op->sym) != names.end()) {
      // Don't look inside if shadowing names.
      set_result(op);
    } else {
      if (base_depends) {
        names.push_back(op->sym);
      }
      stmt_mutator::visit(op);
      if (base_depends) {
        names.pop_back();
      }
    }
  }

  template <typename T>
  void visit_buffer_mutator(const T* op) {
    const bool found_src = std::find(names.begin(), names.end(), op->src) != names.end();
    found = found || found_src;
    if (std::find(names.begin(), names.end(), op->sym) != names.end()) {
      // Don't look inside if shadowing names.
      set_result(op);
    } else {
      if (found_src) {
        names.push_back(op->sym);
      }
      stmt_mutator::visit(op);
      if (found_src) {
        names.pop_back();
      }
    }
  }

  void visit(const clone_buffer* op) override { visit_buffer_mutator(op); }
  void visit(const crop_buffer* op) override { visit_buffer_mutator(op); }
  void visit(const crop_dim* op) override { visit_buffer_mutator(op); }
  void visit(const slice_buffer* op) override { visit_buffer_mutator(op); }
  void visit(const slice_dim* op) override { visit_buffer_mutator(op); }
  void visit(const transpose* op) override { visit_buffer_mutator(op); }
};

class early_free_inserter : public stmt_mutator {
public:
  void visit(const allocate* op) override {
    stmt body = mutate(op->body);
    if (op->storage == memory_type::heap) {
      body = insert_free_into_allocate(op->sym).mutate(body);
    }
    if (body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(allocate::make(op->sym, op->storage, op->elem_size, op->dims, body));
    }
  }
};

}  // namespace

stmt insert_early_free(const stmt& s) {
  scoped_trace trace("insert_early_free");
  return early_free_inserter().mutate(s);
}

namespace {

class pure_dims_remover : public stmt_mutator {
  // Track dimensions of buffers that are provably non-empty with extent 1.
  using sliceable_dims = std::bitset<64>;

  struct dim_bounds_info {
    // Guaranteed inner bounds: at runtime buffer_min <= inner.min and inner.max <= buffer_max.
    interval_expr inner;
    // Exact bounds when known (from allocate/make_buffer/check ==).
    interval_expr exact;
    // True if this dim was modified by a crop (so it no longer inherits untouched bounds from base_sym).
    bool cropped = false;
  };

  struct buf_info {
    sliceable_dims sliceable;
    std::vector<dim_bounds_info> dims;
    // Ancestor symbol for untouched dims whose bounds were not overridden by a crop/transpose/slice.
    var base_sym;
    // Static rank when known (dims >= known_rank are implicit broadcasts [0, 0]).
    int known_rank = -1;
  };

  static sliceable_dims implicit_broadcast_mask(int known_rank) {
    if (known_rank < 0 || known_rank >= 64) return {};
    sliceable_dims mask;
    mask.set();
    return mask << known_rank;
  }

  symbol_map<buf_info> symbol_to_info_;
  bounds_map expr_bounds_;

  static sliceable_dims erase_dim(sliceable_dims src_sd, int d) {
    sliceable_dims sd = {};
    for (int dim = 0; dim < d; ++dim) {
      sd[dim] = src_sd[dim];
    }
    for (int dim = d; dim + 1 < static_cast<int>(sd.size()); ++dim) {
      sd[dim] = src_sd[dim + 1];
    }
    return sd;
  }

  static bool is_extent_one(const interval_expr& interval) {
    return interval.min.defined() && interval.max.defined() &&
           (interval.is_point() || match(interval.min, interval.max));
  }
  static bool is_extent_one(const dim_expr& d) { return is_extent_one(d.bounds); }

  static buf_info make_info_from_dims(span<dim_expr> dims) {
    buf_info info;
    info.dims.resize(dims.size());
    info.known_rank = static_cast<int>(dims.size());
    for (std::size_t i = 0; i < dims.size(); ++i) {
      if (i < 64 && is_extent_one(dims[i])) {
        info.sliceable.set(i);
      }
      info.dims[i].inner = dims[i].bounds;
      info.dims[i].exact = dims[i].bounds;
    }
    return info;
  }

  static bool match_buffer_bound(const expr& e, buffer_field field, var& buf, int& dim) {
    const variable* v = e.as<variable>();
    if (!v || v->field != field || v->dim < 0 || v->dim >= 64) return false;
    buf = v->sym;
    dim = v->dim;
    return true;
  }

  static expr combine_max(const expr& a, const expr& b) {
    if (a.same_as(b) || match(a, b)) return a;
    if (auto ca = as_constant(a), cb = as_constant(b); ca && cb) {
      return *ca >= *cb ? a : b;
    }
    return max(a, b);
  }

  static expr combine_min(const expr& a, const expr& b) {
    if (a.same_as(b) || match(a, b)) return a;
    if (auto ca = as_constant(a), cb = as_constant(b); ca && cb) {
      return *ca <= *cb ? a : b;
    }
    return min(a, b);
  }

  bool prove_le_fast(const expr& a, const expr& b) const {
    if (a.same_as(b) || match(a, b)) return true;
    if (auto ca = as_constant(a), cb = as_constant(b); ca && cb) {
      return *ca <= *cb;
    }
    if (auto vb = as_variable(b)) {
      if (const std::optional<interval_expr>& bi = expr_bounds_.lookup(*vb)) {
        if (bi->min.defined() && !bi->min.same_as(b)) {
          if (a.same_as(bi->min) || match(a, bi->min)) return true;
          if (auto ca = as_constant(a), cm = as_constant(bi->min); ca && cm && *ca <= *cm) return true;
        }
      }
    }
    if (auto va = as_variable(a)) {
      if (const std::optional<interval_expr>& ai = expr_bounds_.lookup(*va)) {
        if (ai->max.defined() && !ai->max.same_as(a)) {
          if (ai->max.same_as(b) || match(ai->max, b)) return true;
          if (auto cm = as_constant(ai->max), cb = as_constant(b); cm && cb && *cm <= *cb) return true;
        }
      }
    }
    return false;
  }

  bool prove_le(const expr& a, const expr& b) const { return prove_le_fast(a, b) || prove_true(a <= b, expr_bounds_); }

  bool is_point_in_bounds(var src, const buf_info& src_info, int d, const expr& pt) const {
    const dim_bounds_info* di = static_cast<std::size_t>(d) < src_info.dims.size() ? &src_info.dims[d] : nullptr;
    const bool untouched = !di || !di->cropped;
    const bool has_base = untouched && src_info.base_sym.defined() && src_info.base_sym != src;

    bool min_ok = (di && di->inner.min.defined() && prove_le_fast(di->inner.min, pt));
    if (!min_ok) {
      const expr src_min = buffer_min(src, d);
      min_ok = prove_le_fast(src_min, pt) || (has_base && prove_le_fast(buffer_min(src_info.base_sym, d), pt)) ||
               (di && di->inner.min.defined() && prove_true(di->inner.min <= pt, expr_bounds_)) ||
               prove_true(src_min <= pt, expr_bounds_) ||
               (has_base && prove_true(buffer_min(src_info.base_sym, d) <= pt, expr_bounds_));
    }
    if (!min_ok) return false;

    bool max_ok = (di && di->inner.max.defined() && prove_le_fast(pt, di->inner.max));
    if (!max_ok) {
      const expr src_max = buffer_max(src, d);
      max_ok = prove_le_fast(pt, src_max) || (has_base && prove_le_fast(pt, buffer_max(src_info.base_sym, d))) ||
               (di && di->inner.max.defined() && prove_true(pt <= di->inner.max, expr_bounds_)) ||
               prove_true(pt <= src_max, expr_bounds_) ||
               (has_base && prove_true(pt <= buffer_max(src_info.base_sym, d), expr_bounds_));
    }
    return max_ok;
  }

  void apply_crop_dim(var src, const buf_info& src_info, int d, const interval_expr& crop_bounds, buf_info& out) const {
    if (d < 0 || d >= 64) return;
    if (!crop_bounds.min.defined() && !crop_bounds.max.defined()) return;
    if (static_cast<std::size_t>(d) >= out.dims.size()) {
      out.dims.resize(d + 1);
    }
    dim_bounds_info& di = out.dims[d];
    di.cropped = true;

    if (is_extent_one(crop_bounds)) {
      const expr& pt = crop_bounds.min;
      if (is_point_in_bounds(src, src_info, d, pt)) {
        out.sliceable.set(d);
        di.inner = {pt, pt};
        di.exact = {pt, pt};
      } else {
        out.sliceable.reset(d);
        di.inner = {};
        di.exact = {};
      }
      return;
    }

    if (out.sliceable.test(d)) {
      const expr pt = di.exact.min.defined() ? di.exact.min : buffer_min(src, d);
      const bool min_ok = !crop_bounds.min.defined() || prove_le(crop_bounds.min, pt);
      const bool max_ok = !crop_bounds.max.defined() || prove_le(pt, crop_bounds.max);
      if (!min_ok || !max_ok) {
        out.sliceable.reset(d);
      }
    }
    if (crop_bounds.min.defined()) {
      const bool shared = di.exact.min.same_as(di.inner.min);
      if (di.inner.min.defined()) {
        di.inner.min = combine_max(di.inner.min, crop_bounds.min);
      }
      if (shared) {
        di.exact.min = di.inner.min;
      } else if (di.exact.min.defined()) {
        di.exact.min = combine_max(di.exact.min, crop_bounds.min);
      }
    }
    if (crop_bounds.max.defined()) {
      const bool shared = di.exact.max.same_as(di.inner.max);
      if (di.inner.max.defined()) {
        di.inner.max = combine_min(di.inner.max, crop_bounds.max);
      }
      if (shared) {
        di.exact.max = di.inner.max;
      } else if (di.exact.max.defined()) {
        di.exact.max = combine_min(di.exact.max, crop_bounds.max);
      }
    }
  }

  void learn_from_check(const expr& c, std::vector<scoped_value_in_symbol_map<buf_info>>& scoped_infos) {
    if (!c.defined()) return;
    if (const logical_and* a = c.as<logical_and>()) {
      learn_from_check(a->a, scoped_infos);
      learn_from_check(a->b, scoped_infos);
      return;
    }
    auto update_info = [&](var buf, auto fn) {
      buf_info info = symbol_to_info_.lookup(buf, buf_info{});
      fn(info);
      scoped_infos.push_back(set_value_in_scope(symbol_to_info_, buf, std::move(info)));
    };
    if (const equal* eq = c.as<equal>()) {
      var b1, b2;
      int d1 = -1, d2 = -1;
      if ((match_buffer_bound(eq->a, buffer_field::min, b1, d1) &&
              match_buffer_bound(eq->b, buffer_field::max, b2, d2)) ||
          (match_buffer_bound(eq->a, buffer_field::max, b1, d1) &&
              match_buffer_bound(eq->b, buffer_field::min, b2, d2))) {
        if (b1 == b2 && d1 == d2) {
          update_info(b1, [d1](buf_info& info) { info.sliceable.set(d1); });
        }
        return;
      }
      auto handle_eq_bound = [&](buffer_field field, const expr& lhs, const expr& rhs) -> bool {
        var b;
        int d = -1;
        if (!match_buffer_bound(lhs, field, b, d)) return false;
        update_info(b, [field, d, &rhs](buf_info& info) {
          if (static_cast<std::size_t>(d) >= info.dims.size()) info.dims.resize(d + 1);
          dim_bounds_info& di = info.dims[d];
          if (field == buffer_field::min) {
            di.exact.min = rhs;
            di.inner.min = rhs;
          } else {
            di.exact.max = rhs;
            di.inner.max = rhs;
          }
          if (di.exact.min.defined() && di.exact.max.defined() && match(di.exact.min, di.exact.max)) {
            info.sliceable.set(d);
          }
        });
        return true;
      };
      if (handle_eq_bound(buffer_field::min, eq->a, eq->b)) return;
      if (handle_eq_bound(buffer_field::min, eq->b, eq->a)) return;
      if (handle_eq_bound(buffer_field::max, eq->a, eq->b)) return;
      handle_eq_bound(buffer_field::max, eq->b, eq->a);
    } else if (const less_equal* le = c.as<less_equal>()) {
      var b;
      int d = -1;
      if (match_buffer_bound(le->a, buffer_field::min, b, d)) {
        update_info(b, [d, val = le->b](buf_info& info) {
          if (static_cast<std::size_t>(d) >= info.dims.size()) info.dims.resize(d + 1);
          info.dims[d].inner.min = val;
        });
      }
      if (match_buffer_bound(le->b, buffer_field::max, b, d)) {
        update_info(b, [d, val = le->a](buf_info& info) {
          if (static_cast<std::size_t>(d) >= info.dims.size()) info.dims.resize(d + 1);
          info.dims[d].inner.max = val;
        });
      }
    } else if (const less* lt = c.as<less>()) {
      var b;
      int d = -1;
      if (match_buffer_bound(lt->a, buffer_field::min, b, d)) {
        update_info(b, [d, val = lt->b - 1](buf_info& info) {
          if (static_cast<std::size_t>(d) >= info.dims.size()) info.dims.resize(d + 1);
          info.dims[d].inner.min = val;
        });
      }
      if (match_buffer_bound(lt->b, buffer_field::max, b, d)) {
        update_info(b, [d, val = lt->a + 1](buf_info& info) {
          if (static_cast<std::size_t>(d) >= info.dims.size()) info.dims.resize(d + 1);
          info.dims[d].inner.max = val;
        });
      }
    }
  }

public:
  pure_dims_remover() = default;

  void visit(const block* op) override {
    std::vector<scoped_value_in_symbol_map<buf_info>> scoped_infos;
    std::vector<stmt> stmts;
    stmts.reserve(op->stmts.size());
    bool changed = false;
    for (const stmt& s : op->stmts) {
      stmt mutated = mutate(s);
      changed = changed || !mutated.same_as(s);
      if (const check* chk = mutated.as<check>()) {
        learn_from_check(chk->condition, scoped_infos);
      }
      stmts.push_back(std::move(mutated));
    }
    if (!changed) {
      set_result(op);
    } else {
      set_result(block::make(std::move(stmts)));
    }
  }

  void visit(const loop* op) override {
    const auto step_c = as_constant(op->step);
    const bool pos_step = !op->step.defined() || (step_c ? *step_c > 0 : prove_true(op->step > 0, expr_bounds_));
    if (op->bounds.min.defined() && op->bounds.max.defined() && pos_step) {
      auto s = set_value_in_scope(expr_bounds_, op->sym, op->bounds);
      stmt_mutator::visit(op);
    } else {
      stmt_mutator::visit(op);
    }
  }

  void visit(const crop_dim* op) override {
    static const buf_info empty_info;
    const std::optional<buf_info>& src_opt = symbol_to_info_.lookup(op->src);
    const buf_info& src_info = src_opt ? *src_opt : empty_info;
    buf_info info = src_info;
    if (!info.base_sym.defined()) {
      info.base_sym = op->src;
    }
    apply_crop_dim(op->src, src_info, op->dim, op->bounds, info);
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const crop_buffer* op) override {
    static const buf_info empty_info;
    const std::optional<buf_info>& src_opt = symbol_to_info_.lookup(op->src);
    const buf_info& src_info = src_opt ? *src_opt : empty_info;
    buf_info info = src_info;
    if (!info.base_sym.defined()) {
      info.base_sym = op->src;
    }
    for (std::size_t d = 0; d < op->bounds.size(); ++d) {
      apply_crop_dim(op->src, src_info, static_cast<int>(d), op->bounds[d], info);
    }
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const allocate* op) override {
    buf_info info = make_info_from_dims(op->dims);
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const make_buffer* op) override {
    buf_info info = make_info_from_dims(op->dims);
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const let_stmt* op) override {
    std::vector<scoped_value_in_symbol_map<buf_info>> scoped_infos;
    std::vector<scoped_value_in_symbol_map<interval_expr>> scoped_exprs;
    for (const auto& p : op->lets) {
      if (const constant_buffer* cb = p.second.as<constant_buffer>()) {
        buf_info info;
        info.dims.resize(cb->value->rank);
        info.known_rank = static_cast<int>(cb->value->rank);
        for (std::size_t dim = 0; dim < cb->value->rank; ++dim) {
          const slinky::dim& d = cb->value->dim(dim);
          interval_expr b{expr(d.min()), expr(d.max())};
          info.dims[dim].inner = b;
          info.dims[dim].exact = b;
          if (dim < 64 && d.extent() == 1) {
            info.sliceable.set(dim);
          }
        }
        scoped_infos.push_back(set_value_in_scope(symbol_to_info_, p.first, std::move(info)));
      } else if (p.second.defined()) {
        scoped_exprs.push_back(set_value_in_scope(expr_bounds_, p.first, interval_expr{p.second, p.second}));
      }
    }
    stmt_mutator::visit(op);
  }

  void visit(const clone_buffer* op) override {
    buf_info info = symbol_to_info_.lookup(op->src, buf_info{});
    if (!info.base_sym.defined()) {
      info.base_sym = op->src;
    }
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const transpose* op) override {
    static const buf_info empty_info;
    const std::optional<buf_info>& src_opt = symbol_to_info_.lookup(op->src);
    const buf_info& src_info = src_opt ? *src_opt : empty_info;
    buf_info info;
    info.dims.resize(op->dims.size());
    info.known_rank = static_cast<int>(op->dims.size());
    for (std::size_t dim = 0; dim < op->dims.size(); ++dim) {
      int src_dim = op->dims[dim];
      if (src_dim >= 0 && src_dim < 64) {
        if (dim < 64) info.sliceable[dim] = src_info.sliceable[src_dim];
        if (static_cast<std::size_t>(src_dim) < src_info.dims.size()) {
          info.dims[dim] = src_info.dims[src_dim];
        } else {
          var base = src_info.base_sym.defined() ? src_info.base_sym : op->src;
          info.dims[dim].inner = {buffer_min(base, src_dim), buffer_max(base, src_dim)};
        }
        info.dims[dim].cropped = true;
      }
    }
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const slice_dim* op) override {
    static const buf_info empty_info;
    const std::optional<buf_info>& src_opt = symbol_to_info_.lookup(op->src);
    const buf_info& src_info = src_opt ? *src_opt : empty_info;
    buf_info info;
    info.sliceable = erase_dim(src_info.sliceable, op->dim);
    info.dims = src_info.dims;
    info.known_rank = (src_info.known_rank >= 0 && op->dim >= 0 && op->dim < src_info.known_rank)
                          ? src_info.known_rank - 1
                          : src_info.known_rank;
    if (op->dim >= 0 && static_cast<std::size_t>(op->dim) < info.dims.size()) {
      info.dims.erase(info.dims.begin() + op->dim);
    }
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const slice_buffer* op) override {
    static const buf_info empty_info;
    const std::optional<buf_info>& src_opt = symbol_to_info_.lookup(op->src);
    const buf_info& src_info = src_opt ? *src_opt : empty_info;
    buf_info info;
    info.sliceable = src_info.sliceable;
    info.dims = src_info.dims;
    info.known_rank = src_info.known_rank;
    for (int dim = static_cast<int>(std::min(info.sliceable.size(), op->at.size())) - 1; dim >= 0; --dim) {
      if (op->at[dim].defined()) {
        info.sliceable = erase_dim(info.sliceable, dim);
        if (static_cast<std::size_t>(dim) < info.dims.size()) {
          info.dims.erase(info.dims.begin() + dim);
        }
        if (info.known_rank > dim) {
          --info.known_rank;
        }
      }
    }
    auto s = set_value_in_scope(symbol_to_info_, op->sym, std::move(info));
    stmt_mutator::visit(op);
  }

  void visit(const call_stmt* op) override {
    if (!op->attrs->has_min_rank()) {
      return set_result(stmt{op});
    }

    // Intersect sliceable batch offsets across all participating outputs first so
    // non-sliceable calls bail out with zero heap allocations.
    int primary_out = -1;
    sliceable_dims explicit_out_batches;
    sliceable_dims full_out_batches;
    explicit_out_batches.set();
    full_out_batches.set();
    for (std::size_t o = 0; o < op->outputs.size(); ++o) {
      const int mr = op->attrs->output_min_rank(o);
      if (mr >= 64) continue;
      if (primary_out < 0) {
        primary_out = static_cast<int>(o);
      }
      if (!op->outputs[o].defined()) {
        explicit_out_batches.reset();
        full_out_batches.reset();
        break;
      }
      const std::optional<buf_info>& out_info = symbol_to_info_.lookup(op->outputs[o]);
      if (!out_info) {
        explicit_out_batches.reset();
        full_out_batches.reset();
        break;
      }
      explicit_out_batches &= (out_info->sliceable >> mr);
      full_out_batches &= ((out_info->sliceable | implicit_broadcast_mask(out_info->known_rank)) >> mr);
      if (full_out_batches.none()) break;
    }

    if (primary_out < 0 || full_out_batches.none()) {
      set_result(op);
      return;
    }

    // For batch offsets where at least one output relies on implicit trailing
    // broadcasts (dim >= known_rank), only slice if every participating input
    // also proves that dim is sliceable or implicit broadcast, and at least one
    // participating operand has an explicit extent-1 dim to remove.
    sliceable_dims extra_batches = full_out_batches & ~explicit_out_batches;
    if (extra_batches.any()) {
      sliceable_dims any_explicit;
      for (std::size_t o = 0; o < op->outputs.size(); ++o) {
        const int mr = op->attrs->output_min_rank(o);
        if (mr >= 64 || !op->outputs[o].defined()) continue;
        const std::optional<buf_info>& out_info = symbol_to_info_.lookup(op->outputs[o]);
        if (out_info) any_explicit |= (out_info->sliceable >> mr);
      }
      for (std::size_t i = 0; i < op->inputs.size(); ++i) {
        const int mr = op->attrs->input_min_rank(i);
        if (mr >= 64 || !op->inputs[i].defined()) continue;
        const std::optional<buf_info>& in_info = symbol_to_info_.lookup(op->inputs[i]);
        if (!in_info) {
          extra_batches.reset();
          break;
        }
        any_explicit |= (in_info->sliceable >> mr);
        extra_batches &= ((in_info->sliceable | implicit_broadcast_mask(in_info->known_rank)) >> mr);
        if (extra_batches.none()) break;
      }
      extra_batches &= any_explicit;
    }

    const sliceable_dims sliceable_batches = explicit_out_batches | extra_batches;
    if (sliceable_batches.none()) {
      set_result(op);
      return;
    }

    // Verify any repeated var across inputs/outputs agrees on min_rank.
    std::vector<std::pair<var, int>> seen;
    seen.reserve(op->outputs.size() + op->inputs.size());
    auto check_var_min_rank = [&](var v, int mr) -> bool {
      if (!v.defined()) return true;
      for (const auto& p : seen) {
        if (p.first == v) return p.second == mr;
      }
      seen.emplace_back(v, mr);
      return true;
    };
    for (std::size_t o = 0; o < op->outputs.size(); ++o) {
      if (!check_var_min_rank(op->outputs[o], op->attrs->output_min_rank(o))) {
        return set_result(op);
      }
    }
    for (std::size_t i = 0; i < op->inputs.size(); ++i) {
      if (!check_var_min_rank(op->inputs[i], op->attrs->input_min_rank(i))) {
        return set_result(op);
      }
    }

    int max_batch = -1;
    for (int b = 63; b >= 0; --b) {
      if (sliceable_batches.test(b)) {
        max_batch = b;
        break;
      }
    }
    if (max_batch < 0) {
      set_result(op);
      return;
    }

    auto batch_coord = [&](int b) -> expr {
      for (std::size_t o = 0; o < op->outputs.size(); ++o) {
        const int mr = op->attrs->output_min_rank(o);
        if (mr >= 64 || !op->outputs[o].defined()) continue;
        const std::optional<buf_info>& o_info = symbol_to_info_.lookup(op->outputs[o]);
        if (!o_info || o_info->known_rank < 0 || mr + b < o_info->known_rank) {
          return buffer_min(op->outputs[o], mr + b);
        }
      }
      return expr(0);
    };

    auto make_slices_for = [&](int mr, int known_rank) {
      std::vector<expr> slices;
      for (int b = 0; b <= max_batch; ++b) {
        if (!sliceable_batches.test(b)) continue;
        if (known_rank >= 0 && mr + b >= known_rank) continue;
        if (static_cast<int>(slices.size()) <= mr + b) {
          slices.resize(mr + b + 1);
        }
        slices[mr + b] = batch_coord(b);
      }
      return slices;
    };

    stmt result{op};
    std::vector<var> sliced;
    sliced.reserve(seen.size());
    auto mark_sliced = [&](var v) -> bool {
      for (var s : sliced) {
        if (s == v) return false;
      }
      sliced.push_back(v);
      return true;
    };
    for (std::size_t o = 0; o < op->outputs.size(); ++o) {
      const int mr = op->attrs->output_min_rank(o);
      var v = op->outputs[o];
      if (mr < 64 && v.defined() && mark_sliced(v)) {
        const std::optional<buf_info>& v_info = symbol_to_info_.lookup(v);
        std::vector<expr> slices = make_slices_for(mr, v_info ? v_info->known_rank : -1);
        if (!slices.empty()) {
          result = slice_buffer::make(v, v, std::move(slices), result);
        }
      }
    }
    for (std::size_t i = 0; i < op->inputs.size(); ++i) {
      const int mr = op->attrs->input_min_rank(i);
      var v = op->inputs[i];
      if (mr < 64 && v.defined() && mark_sliced(v)) {
        const std::optional<buf_info>& v_info = symbol_to_info_.lookup(v);
        std::vector<expr> slices = make_slices_for(mr, v_info ? v_info->known_rank : -1);
        if (!slices.empty()) {
          result = slice_buffer::make(v, v, std::move(slices), result);
        }
      }
    }
    set_result(result);
  }

  void visit(const copy_stmt* op) override { set_result(op); }
};

}  // namespace

stmt remove_pure_dims(const stmt& s) {
  scoped_trace trace("remove_pure_dims");
  return pure_dims_remover{}.mutate(s);
}

namespace {

class deshadower : public substitutor {
  node_context& ctx;
  symbol_map<var> symbols;
  var in_loop;

  std::vector<scoped_value_in_symbol_map<var>> decls;

public:
  deshadower(node_context& ctx, span<var> external_symbols) : ctx(ctx) {
    for (var i : external_symbols) {
      symbols[i] = i;
    }
  }

  var rename(var x) {
    std::string suffix = in_loop.defined() ? "." + ctx.name(in_loop) : "";
    return ctx.insert_unique(ctx.name(x) + suffix);
  }

  var visit_symbol(var x) override {
    std::optional<var> new_x = symbols.lookup(x);
    return new_x ? *new_x : x;
  }

  var enter_decl(var x) override {
    var renamed = symbols.contains(x) ? rename(x) : x;
    decls.push_back(set_value_in_scope(symbols, x, renamed));
    return renamed;
  }

  void exit_decls(int n) override { decls.erase(decls.begin() + decls.size() - n, decls.end()); }

  void visit(const loop* op) override {
    interval_expr bounds = mutate(op->bounds);
    expr step = mutate(op->step);
    expr max_workers = mutate(op->max_workers);
    var sym = symbols.contains(op->sym) ? rename(op->sym) : op->sym;
    auto s = set_value_in_scope(symbols, op->sym, sym);
    var old_in_loop = in_loop;
    in_loop = sym;
    stmt body = mutate(op->body);
    in_loop = old_in_loop;
    if (sym == op->sym && bounds.same_as(op->bounds) && step.same_as(op->step) &&
        max_workers.same_as(op->max_workers) && body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(loop::make(sym, std::move(max_workers), std::move(bounds), std::move(step), std::move(body)));
    }
  }

  void visit(const allocate* op) override {
    expr elem_size = mutate(op->elem_size);
    std::vector<dim_expr> dims;
    dims.reserve(op->dims.size());
    bool changed = false;
    for (const dim_expr& i : op->dims) {
      dims.push_back({mutate(i.bounds), mutate(i.stride), mutate(i.fold_factor)});
      changed = changed || !dims.back().same_as(i);
    }
    // We don't rename allocations.
    // TODO: We don't want to rename allocations that shadow make_buffer (we rename make_buffer instead below), but we
    // do want to rename allocations that shadow anything else.
    auto s = set_value_in_scope(symbols, op->sym, op->sym);
    stmt body = mutate(op->body);
    if (!changed && elem_size.same_as(op->elem_size) && body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(allocate::make(op->sym, op->storage, std::move(elem_size), std::move(dims), std::move(body)));
    }
  }

  void visit(const make_buffer* op) override {
    struct mutated_make_buffer {
      var sym;
      expr base;
      expr elem_size;
      std::vector<dim_expr> dims;
    };
    std::vector<mutated_make_buffer> ops;
    std::vector<scoped_value_in_symbol_map<var>> scopes;
    stmt body;
    for (const make_buffer* i = op; i; i = i->body.as<make_buffer>()) {
      expr base = mutate(i->base);
      expr elem_size = mutate(i->elem_size);
      std::vector<dim_expr> dims;
      dims.reserve(i->dims.size());
      for (const dim_expr& d : i->dims) {
        dims.push_back({mutate(d.bounds), mutate(d.stride), mutate(d.fold_factor)});
      }
      // We want to keep the name of allocates that shadow make_buffers, so rename the make_buffer instead.
      // TODO: We should only do this if there is actually an allocate shadowing this buffer.
      var sym = rename(i->sym);
      scopes.push_back(set_value_in_scope(symbols, i->sym, sym));
      ops.push_back({sym, std::move(base), std::move(elem_size), std::move(dims)});
      body = i->body;
    }
    body = mutate(body);
    // Exit the scopes innermost first, because these buffers might shadow each other.
    while (!scopes.empty()) {
      scopes.pop_back();
    }
    for (auto i = ops.rbegin(); i != ops.rend(); ++i) {
      body = make_buffer::make(
          i->sym, std::move(i->base), std::move(i->elem_size), std::move(i->dims), std::move(body));
    }
    set_result(std::move(body));
  }

  using node_mutator::visit;
};

class compact_symbols : public substitutor {
  symbol_map<var> renames;
  std::vector<scoped_value_in_symbol_map<var>> decls;
  std::vector<bool> in_scope;

  // Find an unused symbol to use for a new declaration.
  var allocate_symbol() {
    std::size_t i = 0;
    while (i < in_scope.size() && in_scope[i]) {
      ++i;
    }
    if (i == in_scope.size()) in_scope.push_back(false);
    in_scope[i] = true;
    return var(i);
  }

public:
  compact_symbols(span<var> external_symbols) {
    for (var i : external_symbols) {
      if (!i.defined()) continue;
      if (i.id >= in_scope.size()) in_scope.resize(i.id + 1, false);
      in_scope[i.id] = true;
    }
  }

  var visit_symbol(var x) override {
    std::optional<var> renamed = renames.lookup(x);
    return renamed ? *renamed : x;
  }

  // Remove the names of symbols we reallocated from the context.
  void clear_names(node_context& ctx) const {
    for (std::size_t i = 0; i < in_scope.size(); ++i) {
      if (!in_scope[i]) ctx.clear_name(var(i));
    }
  }

  var enter_decl(var x) override {
    var renamed = allocate_symbol();
    decls.push_back(set_value_in_scope(renames, x, renamed));
    return renamed;
  }

  void exit_decls(int n) override {
    for (int i = 0; i < n; ++i) {
      in_scope[renames.lookup(decls.back().sym())->id] = false;
      decls.pop_back();
    }
  }

  using node_mutator::visit;
};

// This mutator attempts to re-write buffer mutators to be performed in-place when possible. Most mutators are more
// efficient when performed in place.
class reuse_shadows : public stmt_mutator {
  // Buffers that can be mutated in place are true in this map.
  symbol_map<bool> can_mutate;

  void declare(var x) {
    if (x.defined()) max_symbol_id = std::max<int>(max_symbol_id, x.id);
  }

public:
  // The largest symbol id declared in the scope we are mutating.
  int max_symbol_id = -1;

  template <typename T>
  void visit_buffer_mutator(const T* op) {
    stmt body = op->body;
    var sym = op->sym;
    // If we don't know about a buffer, we assume we cannot mutate it in place. This covers input and output buffers.
    bool can_mutate_src = can_mutate[op->src] && *can_mutate[op->src];
    // TODO: This mutator has quadratic complexity. It's hard to do this in one pass...
    if (can_mutate_src && !depends_on(body, op->src).any()) {
      // We can re-use the src because the body doesn't use it, and it will not create a data race.
      sym = op->src;
      body = substitute(body, op->sym, sym);
    }
    declare(sym);

    // Buffers start out mutable.
    can_mutate[op->sym] = true;

    body = mutate(body);

    if (sym == op->sym && body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(clone_with(op, sym, std::move(body)));
    }
  }

  template <typename T>
  void visit_buffer_decl(const T* op, bool decl_mutable = true) {
    declare(op->sym);
    can_mutate[op->sym] = decl_mutable;
    stmt_mutator::visit(op);
  }

  stmt make_closure(stmt s, var extra_sym = var()) {
    // We're entering a stmt executed in parallel. All the buffers in scope cannot be mutated in this scope.
    symbol_map<bool> old_can_mutate;
    std::swap(can_mutate, old_can_mutate);
    s = mutate(s);
    can_mutate = std::move(old_can_mutate);

    std::vector<var> referenced = find_dependencies(s);
    std::vector<std::pair<var, expr>> lets;
    for (var i : referenced) {
      lets.push_back({i, expr(i)});
      declare(i);
    }
    return let_stmt::make(std::move(lets), std::move(s), /*is_closure=*/true, max_symbol_id);
  }

  void visit(const loop* op) override {
    declare(op->sym);
    if (!prove_true(op->max_workers == loop::serial)) {
      // The closure is its own let_stmt with its own max_symbol_id.
      const int old_max_symbol_id = max_symbol_id;
      max_symbol_id = -1;

      // Include the loop variable declaration in the closure.
      declare(op->sym);
      stmt body = make_closure(op->body);
      set_result(loop::make(op->sym, op->max_workers, op->bounds, op->step, std::move(body)));

      max_symbol_id = old_max_symbol_id;
    } else {
      stmt_mutator::visit(op);
    }
  }

  void visit(const async* op) override {
    declare(op->sym);
    // We're entering an async task. All the buffers in scope cannot be mutated in this scope.
    const int old_max_symbol_id = max_symbol_id;
    max_symbol_id = -1;
    stmt task = make_closure(op->task);
    max_symbol_id = -1;
    stmt body = make_closure(op->body);
    set_result(async::make(op->sym, std::move(task), std::move(body)));
    max_symbol_id = old_max_symbol_id;
  }

  void visit(const allocate* op) override { visit_buffer_decl(op); }
  void visit(const make_buffer* op) override { visit_buffer_decl(op); }
  void visit(const clone_buffer* op) override {
    declare(op->sym);
    stmt_mutator::visit(op);
  }
  void visit(const let_stmt* op) override {
    const int old_max_symbol_id = max_symbol_id;
    max_symbol_id = -1;

    for (const auto& p : op->lets) {
      declare(p.first);
      if (p.second.as<constant_buffer>()) {
        can_mutate[p.first] = false;
      }
    }
    stmt body = mutate(op->body);
    set_result(let_stmt::make(op->lets, std::move(body), op->is_closure, max_symbol_id));

    max_symbol_id = old_max_symbol_id;
  }

  void visit(const crop_buffer* op) override { visit_buffer_mutator(op); }
  void visit(const crop_dim* op) override { visit_buffer_mutator(op); }
  void visit(const slice_buffer* op) override { visit_buffer_mutator(op); }
  void visit(const slice_dim* op) override { visit_buffer_mutator(op); }
  void visit(const transpose* op) override { visit_buffer_mutator(op); }
};

}  // namespace

stmt deshadow(const stmt& s, span<var> symbols, node_context& ctx) {
  scoped_trace trace("deshadow");
  return deshadower(ctx, symbols).mutate(s);
}
stmt optimize_symbols(const stmt& s, node_context& ctx, span<var> external_symbols) {
  scoped_trace trace("optimize_symbols");
  compact_symbols compactor(external_symbols);
  stmt result = compactor.mutate(s);
  compactor.clear_names(ctx);

  reuse_shadows mutator;
  result = mutator.mutate(result);

  if (const let_stmt* let = result.as<let_stmt>()) {
    int max_symbol_id = std::max(mutator.max_symbol_id, let->max_symbol_id);
    if (!let->is_constant) {
      // We can help optimize `pipeline::evaluate` if we separate the constant and non-constant lets.
      // This is definitely safe because a constant cannot depend on another let.
      std::vector<std::pair<var, expr>> constants;
      std::vector<std::pair<var, expr>> non_constants;
      constants.reserve(let->lets.size());
      non_constants.reserve(let->lets.size());
      for (const auto& p : let->lets) {
        if (p.second.as<constant>() || p.second.as<constant_buffer>()) {
          constants.push_back(p);
        } else {
          non_constants.push_back(p);
        }
      }
      stmt inner = let_stmt::make(std::move(non_constants), let->body, let->is_closure);
      result = let_stmt::make(std::move(constants), std::move(inner), /*is_closure=*/false, max_symbol_id);
    } else if (max_symbol_id >= 0 && max_symbol_id != let->max_symbol_id) {
      result = let_stmt::make(let->lets, let->body, let->is_closure, max_symbol_id);
    }
  } else if (mutator.max_symbol_id >= 0) {
    // Some symbols were declared outside of any let_stmt.
    result = let_stmt::make(
        std::vector<std::pair<var, expr>>{}, std::move(result), /*is_closure=*/false, mutator.max_symbol_id);
  }
  return result;
}

namespace {

class node_canonicalizer : public node_mutator {
  std::map<expr, expr, node_less> exprs;
  std::map<stmt, stmt, node_less> stmts;

public:
  using node_mutator::mutate;

  stmt mutate(const stmt& s) override {
    if (s.as<call_stmt>()) {
      // calls can capture state in their target that we can't compare for equality here.
      return s;
    }
    stmt& result = stmts[s];
    if (!result.defined()) result = node_mutator::mutate(s);
    return result;
  }

  expr mutate(const expr& e) override {
    expr& result = exprs[e];
    if (!result.defined()) result = node_mutator::mutate(e);
    return result;
  }
};

}  // namespace

expr canonicalize_nodes(const expr& e) { return node_canonicalizer().mutate(e); }
stmt canonicalize_nodes(const stmt& s) {
  scoped_trace trace("canonicalize_nodes");
  return node_canonicalizer().mutate(s);
}

namespace {

class task_parallelizer : public node_mutator {
  std::set<var> consumed, produced;
  bool barrier = false;
  symbol_map<var> aliases;

  var lookup_alias(var x) {
    auto alias = aliases.lookup(x);
    return alias ? *alias : x;
  }

  template <typename T>
  static void remove_from_set(std::set<T>& set, const T& x) {
    auto it = set.find(x);
    if (it != set.end()) set.erase(it);
  }

  static bool should_async(const stmt& s) {
    if (const block* b = s.as<block>()) {
      for (const stmt& i : b->stmts) {
        if (should_async(i)) return true;
      }
      return false;
    } else if (s.as<check>()) {
      return false;
    } else {
      return true;
    }
  }

  // Here we are going to construct a DAG of stmts with their dependencies determining the edges.
  struct stage {
    stmt body;

    // Set of buffers consumed (read by a call or copy), or produced (written by a call or copy) in this stage.
    std::set<var> consumed, produced;

    // Stages consuming something we produce, and producing something we consume, respectively.
    std::set<stage*> consumers, producers;

    // Fuse the producer `p` into this stage, the consumer, making `p` a no-op.
    void fuse(stage* p) {
      body = block::make(std::move(p->body), std::move(body));
      for (stage* i : p->consumers) {
        remove_from_set(i->producers, p);
        i->producers.insert(this);
      }
      for (stage* i : p->producers) {
        remove_from_set(i->consumers, p);
        i->consumers.insert(this);
      }
      consumers.insert(p->consumers.begin(), p->consumers.end());
      producers.insert(p->producers.begin(), p->producers.end());
      consumed.insert(p->consumed.begin(), p->consumed.end());
      produced.insert(p->produced.begin(), p->produced.end());

      remove_from_set(consumers, this);
      remove_from_set(consumers, p);
      remove_from_set(producers, this);
      remove_from_set(producers, p);
    }
  };

  stage mutate_stage(const stmt& s) {
    consumed.clear();
    produced.clear();
    stage result = {mutate(s)};
    result.consumed = std::move(consumed);
    result.produced = std::move(produced);
    return result;
  }

public:
  void visit(const block* b) override {
    std::vector<stage> stages;
    stages.reserve(b->stmts.size());

    // Mutating the statements in the block, and determine which stages are producers for prior stages.
    bool changed = false;
    for (const stmt& i : b->stmts) {
      stages.push_back(mutate_stage(i));
      changed = changed || !stages.back().body.same_as(i);
      for (stage& s : stages) {
        if (&s == &stages.back()) continue;
        if (!empty_intersection(s.produced, stages.back().consumed) ||
            !empty_intersection(s.produced, stages.back().produced) ||
            !empty_intersection(s.consumed, stages.back().produced)) {
          // We are a consumer of this stage, or we are a producer of something this stage consumes.
          stages.back().producers.insert(&s);
          s.consumers.insert(&stages.back());
        }
      }
    }

    // Populate the consumers, and the outer produced/consumed set result for this block.
    produced.clear();
    consumed.clear();
    for (stage& s : stages) {
      consumed.insert(s.consumed.begin(), s.consumed.end());
      produced.insert(s.produced.begin(), s.produced.end());
    }

    if (barrier) {
      // For now, give up and don't parallelize anything. We could do better here, and parallelize between barriers.
      // Currently, the only barriers are `semaphore_*` intrinsics, which we hope to get rid of anyways.
      if (changed) {
        std::vector<stmt> stmts;
        stmts.reserve(stages.size());
        for (stage& i : stages) {
          stmts.push_back(std::move(i.body));
        }
        set_result(block::make(std::move(stmts)));
      } else {
        set_result(b);
      }
      return;
    }

    // From here onwards, we track which nodes we've produced.
    std::set<stage*> produced;
    auto produce = [&](stage* s) {
      for (stage* j : s->producers) {
        remove_from_set(j->consumers, s);
      }
      produced.insert(s);
    };

    // Fuse nodes that we don't want to compute in their own task.
    for (stage& p : stages) {
      stage* fuse = nullptr;
      if (p.consumers.size() == 1) {
        // This producer only has one consumer, fuse into the consumer if it also only has one producer.
        fuse = *p.consumers.begin();
        if (fuse->producers.size() == 1) {
          // This edge should be collapsed into one task.
          fuse->fuse(&p);
          produced.insert(&p);
        }
      }
    }

    // Build the result. We start at the end of the body, and produce everything that has no consumers. Producing these
    // stages results in other stages having no consumers, which can then run on the next iteration.
    // TODO: This synchronizes between each group of tasks that can be executed, which is excessive synchronization,
    // we should be able to wait for the specific tasks that we need to complete using `wait_for`.
    stmt result;
    while (true) {
      // All of the stages that are ready to compute (have no remaining consumers) either go in this set, or go in the
      // `synchronous` vector, for stmts we don't want to bother computing asynchronously.
      std::set<stage*, std::greater<stage*>> to_produce;
      std::vector<stmt> synchronous;
      for (stage& s : stages) {
        if (produced.count(&s)) continue;

        assert(s.body.defined());
        if (s.consumers.empty()) {
          // This stage can start now.
          if (!should_async(s.body)) {
            synchronous.push_back(std::move(s.body));
            produce(&s);
          } else {
            to_produce.insert(&s);
          }
        }
      }

      // Put the synchronous stages together with the first task to compute asynchronously.
      if (!to_produce.empty()) {
        stage* s = *to_produce.begin();
        synchronous.push_back(std::move(s->body));
        produce(s);
        to_produce.erase(to_produce.begin());
      }

      stmt tasks = block::make(std::move(synchronous));

      // Build the rest of the tasks asynchronously.
      for (stage* s : to_produce) {
        assert(tasks.defined());
        tasks = async::make(var(), std::move(s->body), std::move(tasks));
        produce(s);
      }
      if (!tasks.defined()) {
        break;
      }
      result = block::make(std::move(tasks), std::move(result));
    }
    assert(produced.size() == stages.size());
    set_result(std::move(result));
  }

  void visit(const call_stmt* op) override {
    for (var i : op->inputs) {
      consumed.insert(lookup_alias(i));
    }
    for (var i : op->outputs) {
      produced.insert(lookup_alias(i));
    }
    set_result(op);
  }

  void visit(const copy_stmt* op) override {
    consumed.insert(lookup_alias(op->src));
    produced.insert(lookup_alias(op->dst));
    set_result(op);
  }

  bool in_check = false;

  void visit(const variable* op) override {
    set_result(op);
    if (in_check && op->field != buffer_field::none) {
      // Treat buffers accessed by a check as being produced, so we don't compute reorder a check w.r.t. the things its
      // checking.
      produced.insert(lookup_alias(op->sym));
    }
  }

  static bool is_barrier(intrinsic fn) {
    switch (fn) {
    case intrinsic::semaphore_init:
    case intrinsic::semaphore_wait:
    case intrinsic::semaphore_signal: return true;
    default: return false;
    }
  }

  void visit(const call* op) override {
    node_mutator::visit(op);
    if (op->intrinsic == intrinsic::buffer_at) {
      assert(op->args.size() >= 1);
      auto buf = as_variable(op->args[0]);
      // Assume we are both producing and consuming this buffer.
      consumed.insert(lookup_alias(*buf));
      produced.insert(lookup_alias(*buf));
    } else if (in_check &&
               (op->intrinsic == intrinsic::buffer_size_bytes || op->intrinsic == intrinsic::validate_buffer)) {
      assert(op->args.size() == 1);
      if (auto buf = as_variable(op->args[0])) {
        produced.insert(lookup_alias(*buf));
      }
    }
    barrier = barrier || is_barrier(op->intrinsic);
  }

  void visit(const check* op) override {
    in_check = true;
    node_mutator::visit(op);
    in_check = false;
  }

  template <typename T>
  void visit_buffer_decl(const T* op, var src = var()) {
    if (src.defined()) {
      // Just remember what this is an alias of.
      auto s = set_value_in_scope(aliases, op->sym, lookup_alias(src));
      node_mutator::visit(op);
    } else {
      // Handle shadowing of op->sym by saving the state of op->sym being produced or consumed, then clearing it.
      auto consumed_i = consumed.find(op->sym);
      auto produced_i = produced.find(op->sym);
      bool was_consumed = consumed_i != consumed.end();
      bool was_produced = produced_i != produced.end();
      if (was_consumed) consumed.erase(consumed_i);
      if (was_produced) produced.erase(produced_i);

      node_mutator::visit(op);

      // Restore the state of op->sym being produced or consumed.
      if (was_produced) {
        produced.insert(op->sym);
      } else {
        auto i = produced.find(op->sym);
        if (i != produced.end()) produced.erase(i);
      }
      if (was_consumed) {
        consumed.insert(op->sym);
      } else {
        auto i = consumed.find(op->sym);
        if (i != consumed.end()) consumed.erase(i);
      }
    }
  }

  void visit(const allocate* op) override { visit_buffer_decl(op); }
  void visit(const make_buffer* op) override { visit_buffer_decl(op, find_buffer_data_dependency(op->base)); }
  void visit(const clone_buffer* op) override { visit_buffer_decl(op, op->src); }
  void visit(const crop_dim* op) override { visit_buffer_decl(op, op->src); }
  void visit(const crop_buffer* op) override { visit_buffer_decl(op, op->src); }
  void visit(const slice_dim* op) override { visit_buffer_decl(op, op->src); }
  void visit(const slice_buffer* op) override { visit_buffer_decl(op, op->src); }
  void visit(const transpose* op) override { visit_buffer_decl(op, op->src); }

  using node_mutator::visit;
};

}  // namespace

stmt parallelize_tasks(const stmt& s) {
  scoped_trace trace("parallelize_tasks");
  return task_parallelizer().mutate(s);
}

namespace {
class semaphore_cleaner : public node_mutator {
  struct alloc_info {
    // Is this allocation semaphores?
    bool is_semaphores = false;

    // Is this allocation used asynchronously anywhere?
    bool used_async = false;

    // Depth of this allocation node.
    int async_depth = 0;
  };

  // Each async stmt increases the depth by one. This includes loops and async
  // nodes.
  int async_depth = 0;
  symbol_map<alloc_info> allocations;

public:
  using node_mutator::visit;

  void visit(const call_stmt* op) override {
    if (op->attrs->name == "init_semaphores") {
      allocations[op->outputs[0]]->is_semaphores = true;
    }

    node_mutator::visit(op);
  }

  void visit(const allocate* op) override {
    auto s = set_value_in_scope(allocations, op->sym, alloc_info{false, false, async_depth});
    stmt body = mutate(op->body);
    auto info = allocations.lookup(op->sym);
    if (info->is_semaphores && !info->used_async) {
      // These semaphores are not needed.
      const block* maybe_block = body.as<block>();
      if (maybe_block) {
        // Remove the initialization call, because otherwise the following
        // substitute call will fail.
        const call_stmt* maybe_init = maybe_block->stmts[0].as<call_stmt>();
        if (maybe_init && maybe_init->attrs->name == "init_semaphores") {
          std::vector<stmt> new_block(maybe_block->stmts.begin() + 1, maybe_block->stmts.end());
          body = block::make(new_block);
          body = substitute(body, op->sym, expr());
          set_result(std::move(body));
          return;
        }
      }
    }

    if (body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(allocate::make(op->sym, op->storage, op->elem_size, op->dims, std::move(body)));
    }
  }

  void visit(const loop* op) override {
    int op_async_depth = !is_constant(op->max_workers, 1);
    async_depth += op_async_depth;
    node_mutator::visit(op);
    async_depth -= op_async_depth;
  }

  void visit(const async* op) override {
    async_depth++;
    node_mutator::visit(op);
    async_depth--;
  }

  void visit(const call* op) override {
    if (op->intrinsic == intrinsic::semaphore_wait || op->intrinsic == intrinsic::semaphore_signal) {
      for (size_t sem_arg = 0; sem_arg < op->args.size(); sem_arg += 2) {
        auto buffer_at = as_intrinsic(op->args[sem_arg], intrinsic::buffer_at);
        assert(buffer_at);
        auto var = as_variable(buffer_at->args[0]);
        assert(var);
        alloc_info& info = *allocations[*var];
        info.used_async = info.used_async || info.async_depth != async_depth;
      }
    }

    node_mutator::visit(op);
    return;
  }
};
}  // namespace

stmt cleanup_semaphores(const stmt& s) {
  scoped_trace trace("cleanup_semaphores");
  return semaphore_cleaner().mutate(s);
}

namespace {

class constant_lifter : public stmt_mutator {
public:
  std::vector<std::pair<var, expr>> lifted;
  std::set<var> lifted_syms;

  void visit(const let_stmt* op) override {
    std::vector<std::pair<var, expr>> remaining_lets;
    remaining_lets.reserve(op->lets.size());
    for (const auto& p : op->lets) {
      if (p.second.as<constant_buffer>() || p.second.as<constant>()) {
        if (lifted_syms.insert(p.first).second) {
          lifted.push_back(p);
        }
      } else {
        remaining_lets.push_back(p);
      }
    }
    stmt body = mutate(op->body);
    if (remaining_lets.empty()) {
      set_result(std::move(body));
    } else if (remaining_lets.size() == op->lets.size() && body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(let_stmt::make(std::move(remaining_lets), std::move(body), op->is_closure));
    }
  }

  void visit(const make_buffer* op) override { set_result(mutate_make_buffers(this, op)); }
};

}  // namespace

stmt lift_constants(const stmt& s) {
  scoped_trace trace("lift_constants");
  constant_lifter lifter;
  stmt body = lifter.mutate(s);
  if (lifter.lifted.empty()) {
    return s;
  }
  return let_stmt::make(std::move(lifter.lifted), std::move(body));
}

}  // namespace slinky
