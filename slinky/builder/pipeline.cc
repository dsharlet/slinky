#include "slinky/builder/pipeline.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "slinky/base/arithmetic.h"
#include "slinky/base/chrome_trace.h"
#include "slinky/base/function_ref.h"
#include "slinky/base/modulus_remainder.h"
#include "slinky/builder/node_mutator.h"
#include "slinky/builder/optimizations.h"
#include "slinky/builder/simplify.h"
#include "slinky/builder/substitute.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/depends_on.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/pipeline.h"
#include "slinky/runtime/print.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

// in print.cc, don't want to expose this.
const node_context* set_default_print_context(const node_context* ctx);

loop_ref loop_nest::add_loop(loop_ref parent, std::vector<output_dim> dims,
                             expr step, expr max_workers) {
  assert(parent.index_ >= 0 &&
         static_cast<std::size_t>(parent.index_) < loops_.size());
  assert(!dims.empty());
  assert(step.defined());
  for (const output_dim& d : dims) {
    (void)d;
    assert(d.buf != nullptr);
    assert(d.dim.defined());
  }
  const int index = static_cast<int>(loops_.size());
  loop l;
  l.parent = parent;
  l.dims = std::move(dims);
  l.step = std::move(step);
  l.max_workers = std::move(max_workers);
  loops_.push_back(std::move(l));
  return loop_ref(index);
}

void loop_nest::place(const buffer_expr_ptr& buf, loop_ref at) {
  assert(buf != nullptr);
  assert(at.index_ >= 0 && static_cast<std::size_t>(at.index_) < loops_.size());
  placements_[buf->sym()] = at;
}

void loop_nest::store(const buffer_expr_ptr& buf, loop_ref at) {
  assert(buf != nullptr);
  assert(at.index_ >= 0 && static_cast<std::size_t>(at.index_) < loops_.size());
  stores_[buf->sym()] = at;
}

std::optional<loop_ref> loop_nest::placed_at(var buf) const {
  auto it = placements_.find(buf);
  if (it == placements_.end()) return std::nullopt;
  return it->second;
}

std::optional<loop_ref> loop_nest::stored_at(var buf) const {
  auto it = stores_.find(buf);
  if (it == stores_.end()) return std::nullopt;
  return it->second;
}

bool loop_nest::is_ancestor(loop_ref ancestor, loop_ref descendant) const {
  assert(ancestor.index_ >= 0 &&
         static_cast<std::size_t>(ancestor.index_) < loops_.size());
  assert(descendant.index_ >= 0 &&
         static_cast<std::size_t>(descendant.index_) < loops_.size());
  for (loop_ref cur = descendant;; cur = loops_[cur.index_].parent) {
    if (cur == ancestor) return true;
    if (cur.is_root()) return false;
  }
}

loop_ref loop_nest::lca(loop_ref a, loop_ref b) const {
  assert(a.index_ >= 0 && static_cast<std::size_t>(a.index_) < loops_.size());
  assert(b.index_ >= 0 && static_cast<std::size_t>(b.index_) < loops_.size());
  auto depth_of = [this](loop_ref l) {
    int d = 0;
    while (!l.is_root()) {
      l = loops_[l.index_].parent;
      ++d;
    }
    return d;
  };
  int da = depth_of(a);
  int db = depth_of(b);
  while (da > db) {
    a = loops_[a.index_].parent;
    --da;
  }
  while (db > da) {
    b = loops_[b.index_].parent;
    --db;
  }
  while (a != b) {
    a = loops_[a.index_].parent;
    b = loops_[b.index_].parent;
  }
  return a;
}

buffer_expr::buffer_expr(var sym, std::size_t rank, expr elem_size)
    : sym_(sym), elem_size_(std::move(elem_size)), producer_(nullptr), constant_(nullptr) {
  dims_.reserve(rank);
  for (index_t i = 0; i < static_cast<index_t>(rank); ++i) {
    interval_expr bounds = buffer_bounds(sym, i);
    expr stride = buffer_stride(sym, i);
    expr fold_factor = buffer_fold_factor(sym, i);
    dims_.push_back({bounds, stride, fold_factor});
  }
}

buffer_expr::buffer_expr(var sym, const_raw_buffer_ptr constant_buffer)
    : sym_(sym), elem_size_(constant_buffer->elem_size), producer_(nullptr), constant_(std::move(constant_buffer)) {
  assert(constant_ != nullptr);
  dims_.reserve(constant_->rank);

  for (index_t d = 0; d < static_cast<index_t>(constant_->rank); ++d) {
    expr min = constant_->dims[d].min();
    expr max = constant_->dims[d].max();
    expr stride = constant_->dims[d].stride();
    expr fold_factor = constant_->dims[d].fold_factor();
    dims_.push_back({slinky::bounds(min, max), stride, fold_factor});
  }
}

buffer_expr_ptr buffer_expr::make(var sym, std::size_t rank, expr elem_size) {
  return buffer_expr_ptr(new buffer_expr(sym, rank, std::move(elem_size)));
}

buffer_expr_ptr buffer_expr::make(node_context& ctx, const std::string& sym, std::size_t rank, expr elem_size) {
  return buffer_expr_ptr(new buffer_expr(ctx.insert_unique(sym), rank, std::move(elem_size)));
}

buffer_expr_ptr buffer_expr::make_constant(var sym, const_raw_buffer_ptr constant_buffer) {
  return buffer_expr_ptr(new buffer_expr(sym, std::move(constant_buffer)));
}
buffer_expr_ptr buffer_expr::make_constant(
    node_context& ctx, const std::string& sym, const_raw_buffer_ptr constant_buffer) {
  return buffer_expr_ptr(new buffer_expr(ctx.insert_unique(sym), std::move(constant_buffer)));
}

void buffer_expr::set_producer(func* f) {
  assert(producer_ == nullptr || f == nullptr);
  producer_ = f;
}

box_expr buffer_expr::bounds() const {
  box_expr result(rank());
  for (std::size_t d = 0; d < rank(); ++d) {
    result[d] = dim(d).bounds;
  }
  return result;
}

func::func(call_stmt::callable impl, std::vector<input> inputs, std::vector<output> outputs, std::vector<expr> scalars,
    call_stmt::attributes attrs)
    : impl_(std::move(impl)), attrs_(std::move(attrs)), inputs_(std::move(inputs)), outputs_(std::move(outputs)),
      scalars_(std::move(scalars)) {
  add_this_to_buffers();
}

func::func(copy_stmt::callable impl, std::vector<input> src, output dst)
    : copy_impl_(std::move(impl)), inputs_(std::move(src)), outputs_({std::move(dst)}) {
  add_this_to_buffers();
}

func::func(copy_stmt::callable impl, input src, output dst, input pad)
    : func(std::move(impl), {std::move(src), std::move(pad)}, std::move(dst)) {
  is_padded_copy_ = true;
}

func::func(func&& m) noexcept { *this = std::move(m); }
func& func::operator=(func&& m) noexcept {
  if (this == &m) return *this;
  m.remove_this_from_buffers();
  impl_ = std::move(m.impl_);
  copy_impl_ = std::move(m.copy_impl_);
  inputs_ = std::move(m.inputs_);
  outputs_ = std::move(m.outputs_);
  scalars_ = std::move(m.scalars_);
  loops_ = std::move(m.loops_);
  compute_at_ = std::move(m.compute_at_);
  is_padded_copy_ = m.is_padded_copy_;
  attrs_ = std::move(m.attrs_);
  user_data_ = m.user_data_;
  add_this_to_buffers();
  return *this;
}

func::~func() { remove_this_from_buffers(); }

void func::add_this_to_buffers() {
  for (auto& i : outputs_) {
    i.buffer->set_producer(this);
  }
}
void func::remove_this_from_buffers() {
  for (auto& i : outputs_) {
    i.buffer->set_producer(nullptr);
  }
}

namespace {

stmt make_copy_func(copy_stmt::callable impl, const func::input& src, const func::output& dst, var padding = var()) {
  std::vector<expr> src_x;
  std::vector<var> dst_x;
  for (const interval_expr& i : src.bounds) {
    assert(match(i.min, i.max));
    src_x.push_back(i.min);
  }
  for (const var& i : dst.dims) {
    dst_x.push_back(i);
  }
  stmt copy = copy_stmt::make(impl, src.sym(), src_x, dst.sym(), dst_x, padding);
  if (!src.input_crop.empty()) {
    copy = crop_buffer::make(src.sym(), src.sym(), src.input_crop, copy);
  }
  if (!src.output_crop.empty()) {
    copy = crop_buffer::make(dst.sym(), dst.sym(), src.output_crop, copy);
  }
  if (!src.output_slice.empty()) {
    copy = slice_buffer::make(dst.sym(), dst.sym(), src.output_slice, copy);
  }
  return copy;
}

}  // namespace

stmt func::make_call() const {
  if (impl_) {
    call_stmt::symbol_list inputs;
    call_stmt::symbol_list outputs;
    for (const func::input& i : inputs_) {
      inputs.push_back(i.sym());
    }
    for (const func::output& i : outputs_) {
      outputs.push_back(i.sym());
    }
    return call_stmt::make(impl_, std::move(inputs), std::move(outputs), scalars_, attrs_);
  } else if (is_padded_copy_) {
    assert(inputs_.size() == 2);
    assert(outputs_.size() == 1);
    return make_copy_func(copy_impl_, inputs_[0], outputs_[0], inputs_[1].sym());
  } else {
    std::vector<stmt> copies;
    assert(outputs_.size() == 1);
    for (const func::input& input : inputs_) {
      copies.push_back(make_copy_func(copy_impl_, input, outputs_[0]));
    }
    return block::make(std::move(copies));
  }
}

func func::make_concat(
    std::vector<buffer_expr_ptr> src, output dst, std::size_t dim, std::vector<expr> bounds, copy_stmt::callable impl) {
  assert(src.size() + 1 == bounds.size());
  std::size_t rank = dst.buffer->rank();

  std::vector<func::input> inputs;
  for (std::size_t i = 0; i < src.size(); ++i) {
    // Prepare the input.
    assert(src[i]->rank() == rank);
    func::input input;

    input.buffer = src[i];
    input.bounds.resize(rank);
    for (std::size_t d = 0; d < rank; ++d) {
      input.bounds[d] = point(dst.dims[d]);
    }
    // We translate the input by the bounds to make concatenation a bit more natural (the concatenated buffers will
    // start at index 0 in the concatenated dimension).
    input.bounds[dim] -= bounds[i];

    // Translate the bounds into the crop needed by make_copy.
    // We leave the dimensions not concatenated undefined so infer_bounds will require each input to provide the full
    // output in those dimensions.
    input.input_crop.resize(dim + 1);
    input.input_crop[dim] = range(0, bounds[i + 1] - bounds[i]);
    input.output_crop.resize(dim + 1);
    input.output_crop[dim] = range(bounds[i], bounds[i + 1]);

    inputs.push_back(std::move(input));
  }
  return make_copy(std::move(inputs), std::move(dst), std::move(impl));
}

func func::make_stack(std::vector<buffer_expr_ptr> src, output dst, std::size_t dim, copy_stmt::callable impl) {
  std::size_t rank = dst.buffer->rank();
  assert(dst.dims.size() == rank);
  assert(rank > 0);
  dim = std::min(rank - 1, dim);

  std::vector<func::input> inputs;
  for (std::size_t i = 0; i < src.size(); ++i) {
    // Prepare the input.
    func::input input;
    input.buffer = src[i];
    input.bounds.resize(rank);
    for (std::size_t d = 0; d < rank; ++d) {
      input.bounds[d] = point(dst.dims[d]);
    }

    // Remove the stack dimension of the output from the input bounds, and slice the output at this point.
    input.bounds.erase(input.bounds.begin() + dim);
    input.output_slice.resize(dim + 1);
    input.output_slice[dim] = static_cast<index_t>(i);

    if (input.bounds.size() > src[i]->rank()) {
      input.bounds.resize(src[i]->rank());
    }

    inputs.push_back(std::move(input));
  }
  // Also apply the slice to the output dimensions.
  dst.dims.erase(dst.dims.begin() + dim);
  return make_copy(std::move(inputs), std::move(dst), std::move(impl));
}

namespace {

// This mutator replaces uses of buffer metadata with variables, and later defines those symbols.
// This is used to avoid a massive footgun for users of slinky: when defining bounds expressions, crops, and so on, it
// is very tempting to use buffer metadata. Doing this is problematic because the buffer metadata will be affected by
// crops and slices generated by slinky, which change the meaning of the expressions. This avoids this problem by
// replacing buffer metadata expressions with variables, and remembers the values to define these replacements outside
// of the relevant crops.
class sanitize_user_exprs : public node_mutator {
public:
  node_context& ctx;
  std::map<expr, var, node_less> replacements;
  std::vector<var> external;

  sanitize_user_exprs(node_context& ctx) : ctx(ctx) {}

  stmt define_replacements(stmt s) const {
    std::vector<std::pair<var, expr>> lets;
    lets.reserve(replacements.size());
    for (const auto& i : replacements) {
      lets.push_back({i.second, i.first});
    }
    return let_stmt::make(std::move(lets), std::move(s));
  }

  void visit(const variable* op) override {
    if (op->field == buffer_field::none) {
      node_mutator::visit(op);
      return;
    }

    // Don't lift internally allocated buffer metadata expressions.
    // TODO: This should be a proper API error.
    assert(std::binary_search(external.begin(), external.end(), op->sym));

    auto i = replacements.insert(std::pair<const expr, var>(op, 0));
    if (i.second) {
      i.first->second = ctx.insert_unique("g");
    }
    set_result(variable::make(i.first->second));
  }

  void visit(const call* op) override {
    if (op->intrinsic != intrinsic::buffer_at) {
      node_mutator::visit(op);
      return;
    }

    // Don't lift internally allocated buffer metadata expressions.
    assert(op->args.size() >= 1 && as_variable(op->args[0]));
    // TODO: This should be a proper API error.
    assert(std::binary_search(external.begin(), external.end(), *as_variable(op->args[0])));

    auto i = replacements.insert(std::pair<const expr, var>(op, 0));
    if (i.second) {
      i.first->second = ctx.insert_unique("g");
    }
    set_result(variable::make(i.first->second));
  }
};

int unsliced_dim(const std::vector<expr>& slices, int d) {
  int od = d;
  for (int slice_d = 0; slice_d <= od && slice_d < static_cast<int>(slices.size()); ++slice_d) {
    if (slices[slice_d].defined()) {
      ++od;
    }
  }
  return od;
}

bool is_unfolded_expr(const expr& ff) {
  return !ff.defined() || is_constant(ff, dim::unfolded);
}

std::vector<expr> buffer_mins(var buf, std::size_t rank) {
  std::vector<expr> result(rank);
  for (int i = 0; i < static_cast<int>(rank); ++i) {
    result[i] = buffer_min(buf, i);
  }
  return result;
}

bool is_memcpy_func(const func* f) {
  return f->impl() && f->attrs().name == "memcpy" && f->inputs().size() == 1 && f->outputs().size() == 1;
}

// Find a maximum value of x which makes `condition` true, searching backwards from `initial_guess`.
expr where_true_upper_bound(const expr& condition, var x, const expr& initial_guess, const bounds_map& expr_bounds,
    const alignment_map& expr_alignment) {
  scoped_trace trace("where_true_upper_bound");
  const int max_search_depth = 10;
  for (int ix = 0; ix < max_search_depth; ++ix) {
    expr shifted = substitute(condition, x, initial_guess - ix);
    if (prove_true(shifted, expr_bounds, expr_alignment)) {
      return simplify(initial_guess - ix, expr_bounds, expr_alignment);
    }
  }
  return expr();
}

// Reduce a required-extent bound to a constant fold factor independent of `loop_var`, or return undefined.
expr constant_fold_factor(
    expr extent_bound, var loop_var, const bounds_map& expr_bounds, const alignment_map& expr_alignment) {
  expr fold_factor = simplify(std::move(extent_bound), expr_bounds, expr_alignment);
  fold_factor = simplify(constant_upper_bound(fold_factor), expr_bounds, expr_alignment);
  if (is_finite(fold_factor) && !depends_on(fold_factor, loop_var).any()) {
    return fold_factor;
  }
  return expr();
}

void topological_sort_impl(const func* f, std::set<const func*>& processing, std::set<const func*>& visited,
    std::vector<const func*>& order, std::map<const func*, std::vector<const func*>>& deps) {
  if (visited.count(f) > 0) {
    return;
  }

  assert(processing.count(f) == 0);
  processing.insert(f);
  for (const auto& i : f->inputs()) {
    const auto& input = i.buffer;
    if (!input->producer()) continue;
    // Record that f is consumer of input->producer.
    deps[input->producer()].push_back(f);
    topological_sort_impl(input->producer(), processing, visited, order, deps);
  }
  processing.erase(f);
  visited.insert(f);
  order.push_back(f);
}

void topological_sort(const std::vector<buffer_expr_ptr>& outputs, std::vector<const func*>& order,
    std::map<const func*, std::vector<const func*>>& deps) {
  std::set<const func*> processing;
  std::set<const func*> visited;
  for (const auto& i : outputs) {
    if (!i->producer()) continue;
    topological_sort_impl(i->producer(), processing, visited, order, deps);
  }

  // Reverse the order, so outputs go first.
  std::reverse(order.begin(), order.end());
}

// Update expr / interval / dims by substituting expressions from a map.
expr substitute_from_map(expr e, span<std::pair<expr, expr>> substitutions) {
  for (const std::pair<expr, expr>& j : substitutions) {
    e = substitute(e, j.first, j.second);
  }
  return e;
}

interval_expr substitute_from_map(interval_expr b, span<std::pair<expr, expr>> substitutions) {
  if (b.is_point()) {
    return point(substitute_from_map(std::move(b.min), substitutions));
  }
  return {
      substitute_from_map(std::move(b.min), substitutions),
      substitute_from_map(std::move(b.max), substitutions),
  };
}

// Analyzes one dimension of a forward copy (`dst` aliasing `src`).
// Produces:
// - `stride_expr`: expression for `dst`'s stride (in terms of `buffer_stride(src_sym, src_d)`, or `0` for broadcast).
// - `fold_expr`: expression for `dst`'s fold_factor (in terms of `buffer_fold_factor(src_sym, src_d)`, or undef).
// - `scale_out`: scale factor if purely linear (undefined if `select` / non-simple).
// - `offset_out`: offset if purely linear with `scale == 1` (undefined otherwise).
bool analyze_copy_dst_dim(var src_sym, const expr& src_x, int src_d, span<var> dst_x, int dst_d,
    const box_expr& dst_bounds, expr& stride_expr, expr& fold_expr, expr& scale_out, expr& offset_out) {
  if (const class select* s = src_x.as<class select>()) {
    expr st_t, ff_t, sc_t, off_t;
    expr st_f, ff_f, sc_f, off_f;
    if (analyze_copy_dst_dim(src_sym, s->true_value, src_d, dst_x, dst_d, dst_bounds, st_t, ff_t, sc_t, off_t) &&
        analyze_copy_dst_dim(src_sym, s->false_value, src_d, dst_x, dst_d, dst_bounds, st_f, ff_f, sc_f, off_f)) {
      stride_expr = select(s->condition, std::move(st_t), std::move(st_f));
      fold_expr = select_or_undef(s->condition, std::move(ff_t), std::move(ff_f));
      scale_out = expr();
      offset_out = expr();
      return true;
    }
    return false;
  } else if (!src_x.defined() || !depends_on(src_x, dst_x).var) {
    // Broadcast: constant w.r.t. dst_x.
    stride_expr = 0;
    fold_expr = expr();
    scale_out = 0;
    offset_out = expr();
    return true;
  } else {
    expr e = src_x;
    for (int i = 0; i < static_cast<int>(dst_x.size()); ++i) {
      if (i != dst_d && i < static_cast<int>(dst_bounds.size()) && dst_bounds[i].min.defined()) {
        e = substitute(e, dst_x[i], dst_bounds[i].min);
      }
    }
    e = simplify(e);

    expr scale, offset;
    if (!is_linear(e, dst_x[dst_d], scale, offset)) {
      return false;
    }
    scale = simplify(scale);
    offset = simplify(offset);

    std::optional<index_t> scale_bound = evaluate_constant_lower_bound(scale);
    if (!scale_bound || *scale_bound < 0) {
      return false;
    }

    stride_expr = simplify(buffer_stride(src_sym, src_d) * scale);
    fold_expr = buffer_fold_factor(src_sym, src_d);
    scale_out = scale;
    // `offset` is only a pure per-dim offset if `src_x` did not depend on any other `dst_x`.
    bool depends_on_other = false;
    for (int i = 0; i < static_cast<int>(dst_x.size()); ++i) {
      if (i != dst_d && depends_on(src_x, dst_x[i]).var) {
        depends_on_other = true;
        break;
      }
    }
    offset_out = depends_on_other ? expr() : offset;
    return true;
  }
}

// Lowers a DAG of `func`s and a `loop_nest` schedule directly into Slinky IR:
//
// 1. Schedule normalization & resolution (`build_loop_nest_from_funcs`,
//    `resolve_loop_nest`): resolves `compute_at_[f]`, `store_at_[buf]`,
//    per-loop `loop_crops_` and `loop_funcs_`, and execution order
//    (`scope_order_`).
//
// 2. Top-down symbolic bounds propagation & sliding/folding (`analyze_scopes`):
//    - Computes exact bounds for every buffer at root and at every loop scope
//      directly in terms of external buffer metadata (sanitized via
//      `sanitizer_`), user `lets`, and enclosing loop variables — eliminating
//      the need for metadata-only `make_buffer` chains.
//    - Performs sliding-window and storage-folding analysis (and pipelined loop
//      semaphore scheduling) directly on the DAG and `loop_nest`.
//
// 3. DAG-level copy aliasing (`alias_copies_dag`):
//    - Inspects copy `func`s (`make_copy`, `make_concat`, `make_stack`) and
//      `memcpy` calls directly on the DAG without being constrained by IR
//      allocation ordering.
//    - Builds an alias forest rooted at external buffers or single `allocate`
//      owners, supporting both forward (`dst -> src`) and backward (`src -> dst`)
//      aliasing, chained aliases, bounds growth, and stride propagation.
//
// 4. Balanced IR emission (`build`):
//    - Emits each loop scope, laying out root allocations and alias
//      `make_buffer`s in a balanced ~O(log N)-depth tree ordered by lifetime
//      length while ensuring alias parents enclose their children.
//    - Emits per-iteration crops only for buffers stored outside a loop whose
//      producer runs inside that loop and whose bounds change at that loop.
//    - Emits all constant buffers in a single root `let_stmt`.
class pipeline_builder {
  node_context& ctx;

  struct scope_item {
    const func* direct_func = nullptr;
    loop_ref child_loop;
  };

  struct dim_fold_info {
    expr factor;
    expr overlap;
    int loop_idx = -1;
  };

  struct scope_info {
    loop_ref ref;
    var loop_var;
    var orig_min_var;
    expr step;
    expr orig_max_workers;
    expr effective_max_workers;
    interval_expr orig_loop_bounds;
    interval_expr loop_bounds;
    bool data_parallel = true;
    var semaphores;
    int sync_stages = 0;

    std::vector<scope_item> items;
    std::vector<int> item_stage;
    std::vector<loop_ref> child_loops;

    // Sparse map of buffers whose bounds in this scope differ from parent scope.
    std::map<var, box_expr> bounds;
    // Un-simplified-with-loop-bounds copy of bounds (used to detect hidden loop deps when sliding).
    std::map<var, box_expr> raw_bounds;
  };

  struct alias_transform {
    const func* copy_func = nullptr;
    int copy_input_idx = 0;
    bool is_forward = true;  // true: dst aliases src; false: src aliases dst
    bool is_contiguous_copy = false;
    bool is_padded = false;
    bool is_multi_input = false;

    // Mapping child dim `d` -> parent dim (`transpose::new_dim` for broadcast / extent-1).
    std::vector<int> permutation;
    // Per child dim: stride & fold_factor expressed in terms of `parent` buffer_stride/buffer_fold_factor.
    std::vector<expr> stride_exprs;
    std::vector<expr> fold_exprs;
    // Pure linear scale/offset per child dim (when defined).
    std::vector<expr> scales;
    std::vector<expr> offsets;

    // For forward copies: sanitized `src_x` and `dst_x` to compute `at` and projected bounds from any child box.
    std::vector<expr> src_x;
    std::vector<var> dst_x;
    // For backward copies: sliced dims of `dst` (`output_slice`).
    std::vector<expr> output_slice;
    // For backward copies: per parent dim `pd`, the child dim mapping to it (or -1).
    std::vector<int> inv_permutation;
    std::vector<expr> inv_offsets;

    // Whether `assume_in_bounds` held initially (unpadded forward copy).
    bool assume_in_bounds = false;
    // Set when `child` inherits `parent`'s fold factor on dim `d` (so `at[pd]` must be undef).
    std::vector<bool> inherit_parent_fold;
  };

  struct buffer_node {
    buffer_expr_ptr expr_ptr;
    var sym;
    bool is_input = false;
    bool is_output = false;
    bool is_constant = false;
    bool is_zero_elem = false;
    loop_ref store_at;

    // Logical bounds at `store_at` (before any alias growth).
    box_expr orig_bounds;
    // Physical bounds at `store_at` (may be expanded by aliases).
    box_expr phys_bounds;
    bool was_grown = false;
    bool has_contiguous_alias = false;

    // Effective elem_size, strides, and fold factors at `store_at`.
    expr elem_size;
    std::vector<expr> strides;
    std::vector<expr> fold_factors;
    // True if the user explicitly set `dim(d).fold_factor` to a finite value or `dim::unfolded`.
    std::vector<bool> user_fold_constrained;
    // True if the user customized `dim(d).bounds` (so we may need allocation bounds checks).
    bool has_custom_bounds = false;
    box_expr req_bounds_at_store;

    // Alias tree linkage.
    var parent;
    alias_transform alias;
    std::vector<var> children;

    // Symbols created during emission.
    var shared_sym;
    var uncropped_sym;
    bool needs_uncropped = false;

    // Execution index range [start, end] covering this buffer and its entire alias subtree.
    int own_start = std::numeric_limits<int>::max();
    int own_end = std::numeric_limits<int>::min();
    int tree_start = std::numeric_limits<int>::max();
    int tree_end = std::numeric_limits<int>::min();
    int alias_depth = 0;
  };

  struct consumer_ref {
    const func* consumer;
    int input_idx;
  };

  struct statement_with_range {
    stmt body;
    int start = 0;
    int end = 0;

    static statement_with_range merge(const statement_with_range& a, const statement_with_range& b) {
      assert(a.end + 1 == b.start);
      return {block::make({a.body, b.body}), a.start, b.end};
    }
  };

  // Topologically sorted functions (consumers first, producers last).
  std::vector<const func*> order_;
  std::map<const func*, std::vector<const func*>> deps_;
  std::map<var, std::vector<consumer_ref>> consumers_;
  std::map<const func*, int> func_exec_idx_;

  loop_nest loops_;
  std::vector<std::vector<std::pair<var, int>>> loop_crops_;
  std::vector<std::vector<const func*>> loop_funcs_;
  std::map<const func*, loop_ref> compute_at_;
  std::map<var, loop_ref> store_at_;
  std::vector<scope_info> scopes_;
  std::vector<int> loop_depth_;

  // Like `symbol_map<T>`, but `const operator[]` returns `const std::optional<T>&` without copying.
  template <typename T>
  class ref_symbol_map {
    std::vector<std::optional<T>> values_;

  public:
    const std::optional<T>& operator[](var v) const {
      static const std::optional<T> empty;
      if (v.id < values_.size()) return values_[v.id];
      return empty;
    }
    std::optional<T>& operator[](var v) {
      if (v.id >= values_.size()) {
        values_.resize(std::max(values_.size() * 2, static_cast<std::size_t>(v.id) + 1));
      }
      return values_[v.id];
    }
    bool contains(var v) const { return v.id < values_.size() && values_[v.id].has_value(); }
  };

  // Root-level bounds for all buffers.
  ref_symbol_map<box_expr> root_bounds_;
  ref_symbol_map<box_expr> root_req_bounds_;
  // Sliding/folding state for internal buffers.
  ref_symbol_map<std::vector<dim_fold_info>> fold_info_;
  ref_symbol_map<bool> did_overlapped_fold_;

  std::map<var, buffer_expr_ptr> input_syms_;
  std::map<var, buffer_expr_ptr> output_syms_;
  std::map<var, buffer_expr_ptr> constants_;
  std::vector<var> internal_syms_;  // in reverse order_ (producers before consumers)
  std::vector<std::vector<var>> scope_owned_syms_;
  ref_symbol_map<buffer_node> nodes_;

  // Eliminated copy edges: `(func*, input_idx)` whose copy_stmt is now a no-op (or memcpy check).
  std::set<std::pair<const func*, int>> eliminated_copies_;
  std::set<const func*> aliased_memcpys_;
  std::set<const func*> multi_input_grew_parent_;

  bounds_map root_expr_bounds_;
  alignment_map root_expr_alignment_;
  sanitize_user_exprs sanitizer_;
  bool no_alias_buffers_ = false;
  bool has_semaphores_ = false;

  bool has_external_output(const func* f) const {
    return std::any_of(f->outputs().begin(), f->outputs().end(),
                       [this](const func::output& o) { return output_syms_.count(o.sym()) > 0; });
  }

  loop_nest build_loop_nest_from_funcs() const {
    loop_nest loops;
    std::map<std::pair<const func*, var>, loop_ref> id_to_ref;
    std::map<const func*, loop_ref> func_innermost;

    auto resolve_id = [&](const loop_id& id) {
      if (id.root()) return loops.root();
      auto it = id_to_ref.find({id.func, id.var});
      assert(it != id_to_ref.end());
      return it->second;
    };

    for (const func* f : order_) {
      loop_ref compute_at = loops.root();
      auto deps_it = deps_.find(f);
      if (!has_external_output(f) && deps_it != deps_.end() && !deps_it->second.empty()) {
        compute_at = func_innermost.at(deps_it->second[0]);
        for (std::size_t k = 1; k < deps_it->second.size(); ++k) {
          compute_at = loops.lca(compute_at, func_innermost.at(deps_it->second[k]));
        }
      }
      if (f->compute_at()) {
        loop_ref explicit_at = resolve_id(*f->compute_at());
        assert(loops.is_ancestor(explicit_at, compute_at));
        compute_at = explicit_at;
      }

      loop_ref parent = compute_at;
      for (auto l = f->loops().rbegin(); l != f->loops().rend(); ++l) {
        assert(!f->outputs().empty());
        parent = loops.add_loop(parent, {f->outputs()[0].buffer, l->var}, l->step, l->max_workers);
        id_to_ref[{f, l->var}] = parent;
      }
      func_innermost[f] = parent;
      if (f->compute_at() && !f->outputs().empty()) {
        loops.place(f->outputs()[0].buffer, parent);
      }

      for (const func::output& o : f->outputs()) {
        if (output_syms_.count(o.sym())) continue;
        const buffer_expr_ptr& b = o.buffer;
        if (!b->store_at()) {
          loops.store(b, loops.root());
        } else if (b->store_at()->innermost(f)) {
          loops.store(b, compute_at);
        } else {
          loops.store(b, resolve_id(*b->store_at()));
        }
      }
    }

    return loops;
  }

  void resolve_loop_nest() {
    std::map<const func*, std::vector<loop_ref>> func_tiling_loops;
    loop_crops_.resize(loops_.size());
    loop_funcs_.resize(loops_.size());
    scopes_.resize(loops_.size());
    loop_depth_.resize(loops_.size(), 0);
    scopes_[0].ref = loops_.root();

    const std::set<const func*> reachable_funcs(order_.begin(), order_.end());
    for (std::size_t idx = 1; idx < loops_.size(); ++idx) {
      loop_ref l = loops_.loop_at(idx);
      scopes_[idx].ref = l;
      loop_ref parent = loops_[l].parent;
      scopes_[parent.index()].child_loops.push_back(l);
      loop_depth_[idx] = loop_depth_[parent.index()] + 1;

      std::vector<std::pair<var, int>>& crops = loop_crops_[idx];
      for (const loop_nest::output_dim& out_dim : loops_[l].dims) {
        const func* f = out_dim.buf->producer();
        assert(f != nullptr);
        if (reachable_funcs.count(f) == 0) continue;
        std::vector<loop_ref>& tiling = func_tiling_loops[f];
        if (std::find(tiling.begin(), tiling.end(), l) == tiling.end()) {
          tiling.push_back(l);
        }
        const std::vector<expr> no_slices;
        const std::vector<expr>& slices = f->inputs().empty() ? no_slices : f->inputs()[0].output_slice;
        bool matched = false;
        for (const func::output& o : f->outputs()) {
          for (int d = 0; d < static_cast<int>(o.dims.size()); ++d) {
            if (o.dims[d] == out_dim.dim) {
              matched = true;
              const auto pair = std::make_pair(o.sym(), unsliced_dim(slices, d));
              if (std::find(crops.begin(), crops.end(), pair) == crops.end()) {
                crops.push_back(pair);
              }
            }
          }
        }
        assert(matched);
        (void)matched;
      }

      if (!crops.empty()) {
        const loop_nest::output_dim& primary = loops_[l].dims[0];
        const func* f = primary.buf->producer();
        std::string name;
        if (f->outputs().size() == 1) {
          name = ctx.name(primary.buf->sym()) + ".";
        }
        name += ctx.name(primary.dim);
        scopes_[idx].loop_var = ctx.insert_unique(name);
      }
    }

    std::map<var, loop_ref> buf_consumer_lca;
    for (const func* f : order_) {
      std::optional<loop_ref> explicit_place;
      for (const func::output& o : f->outputs()) {
        if (std::optional<loop_ref> p = loops_.placed_at(o.sym())) {
          assert(!explicit_place || *explicit_place == *p);
          explicit_place = *p;
        }
      }

      loop_ref innermost_tiling = loops_.root();
      loop_ref outermost_tiling = loops_.root();
      auto tiling_it = func_tiling_loops.find(f);
      if (tiling_it != func_tiling_loops.end()) {
        innermost_tiling = outermost_tiling = tiling_it->second[0];
        for (std::size_t k = 1; k < tiling_it->second.size(); ++k) {
          loop_ref l = tiling_it->second[k];
          if (loops_.is_ancestor(innermost_tiling, l)) {
            innermost_tiling = l;
          } else {
            assert(loops_.is_ancestor(l, innermost_tiling));
            if (loops_.is_ancestor(l, outermost_tiling)) {
              outermost_tiling = l;
            }
          }
        }
      }

      const bool is_external = has_external_output(f);
      loop_ref compute_at = loops_.root();
      if (explicit_place) {
        assert(loops_.is_ancestor(innermost_tiling, *explicit_place));
        compute_at = *explicit_place;
      } else if (!innermost_tiling.is_root()) {
        compute_at = innermost_tiling;
      } else if (!is_external) {
        bool first = true;
        for (const func::output& o : f->outputs()) {
          auto it = buf_consumer_lca.find(o.sym());
          if (it == buf_consumer_lca.end()) continue;
          compute_at = first ? it->second : loops_.lca(compute_at, it->second);
          first = false;
        }
      }
      if (is_external) {
        for (loop_ref l = compute_at; !l.is_root(); l = loops_[l].parent) {
          assert(tiling_it != func_tiling_loops.end() &&
                 std::find(tiling_it->second.begin(), tiling_it->second.end(), l) != tiling_it->second.end());
        }
      }
      compute_at_[f] = compute_at;
      for (loop_ref l = compute_at; !l.is_root(); l = loops_[l].parent) {
        loop_funcs_[l.index()].push_back(f);
      }

      const loop_ref def_scope = outermost_tiling.is_root() ? compute_at : loops_[outermost_tiling].parent;
      for (const func::output& o : f->outputs()) {
        var sym = o.sym();
        if (tiling_it != func_tiling_loops.end() && f->outputs().size() > 1 && deps_.count(f)) {
          for (loop_ref l : tiling_it->second) {
            const auto& l_crops = loop_crops_[l.index()];
            if (std::any_of(l_crops.begin(), l_crops.end(), [sym](const auto& p) { return p.first == sym; })) {
              continue;
            }
            for (const func* c : deps_.at(f)) {
              for (const func::input& in : c->inputs()) {
                if (in.sym() == sym) {
                  assert(!loops_.is_ancestor(l, compute_at_.at(c)));
                }
              }
            }
          }
        }
        if (output_syms_.count(sym)) continue;
        auto cons_it = buf_consumer_lca.find(sym);
        const loop_ref min_store =
            (cons_it != buf_consumer_lca.end()) ? loops_.lca(def_scope, cons_it->second) : def_scope;
        if (std::optional<loop_ref> explicit_store = loops_.stored_at(sym)) {
          assert(loops_.is_ancestor(*explicit_store, min_store));
          store_at_[sym] = *explicit_store;
        } else {
          store_at_[sym] = min_store;
        }
      }

      for (const func::input& in : f->inputs()) {
        auto [it, inserted] = buf_consumer_lca.try_emplace(in.sym(), compute_at);
        if (!inserted) {
          it->second = loops_.lca(it->second, compute_at);
        }
      }
    }

    // Order scope items and stamp monotonic execution indices across the entire tree.
    int exec_counter = 0;
    auto order_and_stamp = [&](auto& self, loop_ref here) -> void {
      scope_info& s = scopes_[here.index()];
      s.items = order_scope_items(here);
      s.item_stage.assign(s.items.size(), -1);
      for (const scope_item& item : s.items) {
        if (item.direct_func) {
          func_exec_idx_[item.direct_func] = exec_counter++;
        } else {
          self(self, item.child_loop);
        }
      }
    };
    order_and_stamp(order_and_stamp, loops_.root());
  }

  std::vector<scope_item> order_scope_items(loop_ref here) const {
    const std::vector<const func*>& funcs = here.is_root() ? order_ : loop_funcs_[here.index()];
    std::vector<scope_item> items;
    std::vector<std::vector<std::size_t>> preds;
    std::map<const func*, std::size_t> func_to_item;
    std::map<loop_ref, std::size_t> child_to_item;

    for (auto it = funcs.rbegin(); it != funcs.rend(); ++it) {
      const func* f = *it;
      loop_ref loc = compute_at_.at(f);

      std::size_t item_idx = items.size();
      if (loc == here) {
        items.push_back({f, loop_ref()});
        preds.emplace_back();
      } else {
        while (loops_[loc].parent != here) {
          loc = loops_[loc].parent;
        }
        auto [child_it, inserted] = child_to_item.try_emplace(loc, item_idx);
        if (inserted) {
          items.push_back({nullptr, loc});
          preds.emplace_back();
        }
        item_idx = child_it->second;
      }
      func_to_item[f] = item_idx;

      for (const func::input& in : f->inputs()) {
        auto pit = func_to_item.find(in.buffer->producer());
        if (pit != func_to_item.end() && pit->second != item_idx) {
          preds[item_idx].push_back(pit->second);
        }
      }
    }

    enum class visit_state { unvisited, visiting, visited };
    std::vector<visit_state> state(items.size(), visit_state::unvisited);
    std::vector<scope_item> ordered;
    ordered.reserve(items.size());

    auto visit = [&](auto& self, std::size_t item_idx) -> void {
      const visit_state cur_state = state[item_idx];
      if (cur_state == visit_state::visited) return;
      assert(cur_state == visit_state::unvisited);
      state[item_idx] = visit_state::visiting;
      for (std::size_t pred_idx : preds[item_idx]) {
        self(self, pred_idx);
      }
      state[item_idx] = visit_state::visited;
      ordered.push_back(items[item_idx]);
    };
    for (std::size_t i = 0; i < items.size(); ++i) {
      visit(visit, i);
    }
    return ordered;
  }

  // Look up a buffer's bounds at scope `here` by walking up to `root()`.
  const box_expr& get_bounds(loop_ref here, var sym) const {
    for (loop_ref l = here; !l.is_root(); l = loops_[l].parent) {
      auto it = scopes_[l.index()].bounds.find(sym);
      if (it != scopes_[l.index()].bounds.end()) return it->second;
    }
    assert(root_bounds_[sym]);
    return *root_bounds_[sym];
  }

  const box_expr& get_raw_bounds(loop_ref here, var sym) const {
    for (loop_ref l = here; !l.is_root(); l = loops_[l].parent) {
      auto it = scopes_[l.index()].raw_bounds.find(sym);
      if (it != scopes_[l.index()].raw_bounds.end()) return it->second;
    }
    assert(root_bounds_[sym]);
    return *root_bounds_[sym];
  }

  // Compute the intersection of `sym`'s bounds across `here` and all ancestor scopes up to root.
  box_expr get_clamped_bounds(loop_ref here, var sym) const {
    assert(root_bounds_[sym]);
    if (here.is_root()) return *root_bounds_[sym];
    box_expr result = *root_bounds_[sym];
    // Collect ancestor scopes from outermost to innermost so intersections simplify cleanly.
    std::vector<loop_ref> chain;
    for (loop_ref l = here; !l.is_root(); l = loops_[l].parent) {
      chain.push_back(l);
    }
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
      auto bit = scopes_[it->index()].bounds.find(sym);
      if (bit == scopes_[it->index()].bounds.end()) continue;
      for (std::size_t d = 0; d < result.size() && d < bit->second.size(); ++d) {
        if (!match(result[d], bit->second[d])) {
          result[d] = simplify_intersection(std::move(result[d]), bit->second[d]);
        }
      }
    }
    return result;
  }

  // Apply user-customized `b->dims()[d].bounds` to required bounds `req`.
  box_expr apply_buffer_dim_bounds(const buffer_expr_ptr& b, const box_expr& req, bool& customized) {
    box_expr result(b->rank());
    customized = false;
    std::vector<std::pair<expr, expr>> subs;
    for (index_t d = 0; d < static_cast<index_t>(b->rank()); ++d) {
      const interval_expr& orig_d = b->dim(d).bounds;
      if (is_variable(orig_d.min, b->sym(), buffer_field::min, d) &&
          is_variable(orig_d.max, b->sym(), buffer_field::max, d)) {
        result[d] = req[d];
      } else {
        customized = true;
        if (orig_d.min.as<constant>() && orig_d.max.as<constant>()) {
          result[d] = orig_d;
        } else if (!depends_on(orig_d, b->sym()).buffer_bounds) {
          result[d] = sanitizer_.mutate(orig_d);
        } else {
          if (subs.empty()) {
            subs.reserve(req.size() * 2);
            for (index_t k = 0; k < static_cast<index_t>(req.size()); ++k) {
              subs.emplace_back(buffer_min(b->sym(), k), req[k].min);
              subs.emplace_back(buffer_max(b->sym(), k), req[k].max);
            }
          }
          interval_expr subbed = substitute_from_map(orig_d, subs);
          result[d] = sanitizer_.mutate(subbed);
        }
      }
    }
    return result;
  }

  // Compute required input bounds for `f->inputs()[input_idx]` given `f`'s output bounds.
  box_expr compute_input_bounds_from_outputs(const func* f, const func::input& i,
      const std::vector<const box_expr*>& out_boxes, bounds_map* expr_bounds,
      const alignment_map& expr_alignment) {
    // Collect output dimension bounds into a tiny vector (typically 1-4 entries) for O(1) fast-path lookups.
    std::vector<std::pair<var, interval_expr>> dim_bounds;
    dim_bounds.reserve(4);
    for (std::size_t oi = 0; oi < f->outputs().size(); ++oi) {
      const func::output& o = f->outputs()[oi];
      const box_expr& ob = *out_boxes[oi];
      for (index_t d = 0; d < static_cast<index_t>(o.dims.size()); ++d) {
        index_t od = unsliced_dim(i.output_slice, d);
        if (od >= static_cast<index_t>(ob.size())) continue;
        var dv = o.dims[d];
        bool found = false;
        for (auto& [k, iv] : dim_bounds) {
          if (k == dv) {
            if (!match(iv, ob[od])) iv |= ob[od];
            found = true;
            break;
          }
        }
        if (!found) {
          dim_bounds.emplace_back(dv, ob[od]);
        }
      }
    }

    auto find_dim = [&](var v) -> const interval_expr* {
      for (const auto& [k, iv] : dim_bounds) {
        if (k == v) return &iv;
      }
      return nullptr;
    };

    // Lazily populate `fallback_bounds` only if an input bound needs general `bounds_of`.
    bounds_map local_bounds;
    bounds_map* bound_map = nullptr;
    std::vector<scoped_value_in_symbol_map<interval_expr>> scoped_dims;
    auto ensure_bound_map = [&]() -> const bounds_map& {
      if (!bound_map) {
        bound_map = expr_bounds ? expr_bounds : &local_bounds;
        scoped_dims.reserve(dim_bounds.size());
        for (const auto& [k, iv] : dim_bounds) {
          scoped_dims.push_back(set_value_in_scope(*bound_map, k, iv));
        }
      }
      return *bound_map;
    };

    auto try_fast_bound = [&](const expr& e, interval_expr& out) -> bool {
      if (!e.defined()) {
        out = interval_expr();
        return true;
      }
      if (e.as<constant>()) {
        out = point(e);
        return true;
      }
      if (const variable* v = e.as<variable>()) {
        if (v->field == buffer_field::none) {
          if (const interval_expr* ob = find_dim(v->sym)) {
            out = *ob;
            return true;
          }
          if (!expr_bounds || !expr_bounds->contains(v->sym)) {
            out = point(e);
            return true;
          }
          return false;
        }
        // External buffer metadata variable: sanitize to its replacement symbol (never in `expr_bounds`).
        out = point(sanitizer_.mutate(e));
        return true;
      }
      if (const add* a = e.as<add>()) {
        if (auto cb = as_constant(a->b)) {
          if (const variable* v = a->a.as<variable>()) {
            interval_expr base;
            if (v->field == buffer_field::none) {
              if (const interval_expr* ob = find_dim(v->sym)) {
                base = *ob;
              } else if (!expr_bounds || !expr_bounds->contains(v->sym)) {
                base = point(a->a);
              } else {
                return false;
              }
            } else {
              base = point(sanitizer_.mutate(a->a));
            }
            if (auto cmin = as_constant(base.min), cmax = as_constant(base.max); cmin && cmax) {
              out = {*cmin + *cb, *cmax + *cb};
              return true;
            }
          }
        }
      }
      if (const sub* s = e.as<sub>()) {
        if (auto cb = as_constant(s->b)) {
          if (const variable* v = s->a.as<variable>()) {
            interval_expr base;
            if (v->field == buffer_field::none) {
              if (const interval_expr* ob = find_dim(v->sym)) {
                base = *ob;
              } else if (!expr_bounds || !expr_bounds->contains(v->sym)) {
                base = point(s->a);
              } else {
                return false;
              }
            } else {
              base = point(sanitizer_.mutate(s->a));
            }
            if (auto cmin = as_constant(base.min), cmax = as_constant(base.max); cmin && cmax) {
              out = {*cmin - *cb, *cmax - *cb};
              return true;
            }
          }
        }
      }
      return false;
    };

    box_expr crop(i.buffer->rank());
    for (std::size_t d = 0; d < std::min(crop.size(), i.bounds.size()); ++d) {
      const interval_expr& ib = i.bounds[d];
      bool resolved_fast = false;
      if (ib.min.same_as(ib.max)) {
        resolved_fast = try_fast_bound(ib.min, crop[d]);
      } else {
        interval_expr lo, hi;
        if (try_fast_bound(ib.min, lo) && try_fast_bound(ib.max, hi)) {
          crop[d] = {std::move(lo.min), std::move(hi.max)};
          resolved_fast = true;
        }
      }

      if (!resolved_fast) {
        crop[d] = bounds_of(sanitizer_.mutate(ib), ensure_bound_map(), expr_alignment);
        crop[d] = simplify(crop[d]);
      }

      if (d < i.input_crop.size() && (i.input_crop[d].min.defined() || i.input_crop[d].max.defined())) {
        crop[d] = simplify_intersection(std::move(crop[d]), sanitizer_.mutate(i.input_crop[d]));
        crop[d] = simplify(crop[d]);
      }
    }
    return crop;
  }

  void analyze_root_bounds(const std::vector<std::pair<var, expr>>& lets) {
    scoped_trace trace("analyze_root_bounds");
    for (const auto& [v, e] : lets) {
      root_expr_bounds_[v] = bounds_of(e, root_expr_bounds_);
    }

    for (const auto& [sym, b] : output_syms_) {
      box_expr bnds(b->rank());
      for (std::size_t d = 0; d < b->rank(); ++d) {
        bnds[d] = simplify(sanitizer_.mutate(b->dim(d).bounds), root_expr_bounds_, root_expr_alignment_);
      }
      root_bounds_[sym] = std::move(bnds);
    }

    for (const func* f : order_) {
      // Collect constants and consumer refs.
      for (int idx = 0; idx < static_cast<int>(f->inputs().size()); ++idx) {
        const buffer_expr_ptr& in_buf = f->inputs()[idx].buffer;
        if (in_buf->constant()) {
          constants_[in_buf->sym()] = in_buf;
        }
        consumers_[in_buf->sym()].push_back({f, idx});
      }

      for (const func::output& o : f->outputs()) {
        const buffer_expr_ptr& b = o.buffer;
        if (!output_syms_.count(b->sym())) {
          box_expr req;
          if (root_req_bounds_[b->sym()]) {
            req = *root_req_bounds_[b->sym()];
          } else {
            req.assign(b->rank(), interval_expr{1, 0});
            root_req_bounds_[b->sym()] = req;
          }
          bool customized = false;
          box_expr produced = apply_buffer_dim_bounds(b, req, customized);
          if (customized) {
            for (interval_expr& iv : produced) {
              iv = simplify(iv, root_expr_bounds_, root_expr_alignment_);
            }
          }
          root_bounds_[b->sym()] = std::move(produced);
        }
      }
      // Collect pointers after all writes to `root_bounds_` so vector reallocation cannot dangle them.
      std::vector<const box_expr*> out_boxes;
      out_boxes.reserve(f->outputs().size());
      for (const func::output& o : f->outputs()) {
        out_boxes.push_back(&*root_bounds_[o.sym()]);
      }

      for (const func::input& i : f->inputs()) {
        box_expr crop =
            compute_input_bounds_from_outputs(f, i, out_boxes, &root_expr_bounds_, root_expr_alignment_);
        auto& bound = root_req_bounds_[i.sym()];
        if (bound) {
          for (std::size_t d = 0; d < bound->size() && d < crop.size(); ++d) {
            if (!match((*bound)[d], crop[d])) {
              (*bound)[d] = simplify((*bound)[d] | crop[d], root_expr_bounds_, root_expr_alignment_);
            }
          }
        } else {
          root_req_bounds_[i.sym()] = std::move(crop);
        }
      }
    }

    for (const auto& [sym, b] : input_syms_) {
      if (root_req_bounds_[sym]) {
        root_bounds_[sym] = *root_req_bounds_[sym];
      } else {
        box_expr bnds(b->rank());
        for (std::size_t d = 0; d < b->rank(); ++d) {
          bnds[d] = simplify(sanitizer_.mutate(b->dim(d).bounds), root_expr_bounds_, root_expr_alignment_);
        }
        root_bounds_[sym] = std::move(bnds);
      }
    }

    for (const auto& [sym, b] : constants_) {
      box_expr bnds(b->rank());
      for (std::size_t d = 0; d < b->rank(); ++d) {
        bnds[d] = b->dim(d).bounds;
      }
      root_bounds_[sym] = std::move(bnds);
    }

    // Initialize fold_info for all internal buffers (in reverse topological order: producers first).
    for (auto it = order_.rbegin(); it != order_.rend(); ++it) {
      const func* f = *it;
      for (const func::output& o : f->outputs()) {
        const buffer_expr_ptr& b = o.buffer;
        if (output_syms_.count(b->sym())) continue;
        internal_syms_.push_back(b->sym());

        std::vector<dim_fold_info> finfo(b->rank());
        const bool is_zero_elem = is_constant(b->elem_size(), 0);
        for (std::size_t d = 0; d < b->rank(); ++d) {
          if (is_zero_elem) {
            finfo[d].factor = dim::unfolded;
          } else {
            const expr& ff = b->dim(d).fold_factor;
            if (!is_variable(ff, b->sym(), buffer_field::fold_factor, static_cast<int>(d)) && is_finite(ff)) {
              finfo[d].factor = sanitizer_.mutate(ff);
            }
          }
        }
        fold_info_[b->sym()] = std::move(finfo);
        did_overlapped_fold_[b->sym()] = false;
      }
    }
  }

  static bool box_depends_on_var(const box_expr& box, var v, int skip_dim = -1) {
    for (int d = 0; d < static_cast<int>(box.size()); ++d) {
      if (d == skip_dim) continue;
      if (depends_on(box[d], v).any()) return true;
    }
    return false;
  }

  // Returns true if any buffer produced in `item` is folded at loop `L` or tiled by `L`.
  bool scope_item_syncs_at(const scope_item& item, loop_ref L) const {
    auto func_syncs = [&](const func* f) {
      for (const func::output& o : f->outputs()) {
        var sym = o.sym();
        if (fold_info_[sym]) {
          for (const dim_fold_info& fi : *fold_info_[sym]) {
            if (fi.loop_idx == L.index() && is_finite(fi.factor)) return true;
          }
        }
        for (const auto& [c_sym, c_dim] : loop_crops_[L.index()]) {
          if (c_sym == sym) return true;
        }
      }
      return false;
    };
    if (item.direct_func) {
      return func_syncs(item.direct_func);
    }
    for (const func* f : loop_funcs_[item.child_loop.index()]) {
      if (func_syncs(f)) return true;
    }
    return false;
  }

  // Recursively propagate bounds and run sliding/folding for loop `L` and its child loops.
  void analyze_loop(loop_ref L, bounds_map& expr_bounds, alignment_map& expr_alignment) {
    scoped_trace trace("analyze_loop");
    scope_info& info = scopes_[L.index()];
    const loop_ref parent = loops_[L].parent;
    const auto& crops = loop_crops_[L.index()];
    assert(!crops.empty());

    info.step = simplify(sanitizer_.mutate(loops_[L].step), expr_bounds, expr_alignment);
    info.orig_max_workers = simplify(sanitizer_.mutate(loops_[L].max_workers), expr_bounds, expr_alignment);

    std::optional<interval_expr> lbounds;
    for (const auto& [buf, dim] : crops) {
      interval_expr b = get_clamped_bounds(parent, buf)[dim];
      lbounds = lbounds ? (*lbounds | std::move(b)) : std::move(b);
    }
    info.orig_loop_bounds = simplify(*lbounds, expr_bounds, expr_alignment);
    info.loop_bounds = info.orig_loop_bounds;

    var lv = info.loop_var;
    interval_expr tile = slinky::bounds(expr(lv), simplify(expr(lv) + info.step - 1));

    // Set loop variable bounds and alignment for analysis inside `L`.
    interval_expr lv_bounds = {
        info.orig_loop_bounds.min,
        info.orig_loop_bounds.min + align_down(info.orig_loop_bounds.max - info.orig_loop_bounds.min, info.step),
    };
    auto maybe_min = as_constant(info.orig_loop_bounds.min);
    auto maybe_step = as_constant(info.step);
    index_t modulus = (maybe_step && *maybe_step > 0) ? *maybe_step : 1;
    index_t remainder = (maybe_min && maybe_step && *maybe_step > 0) ? euclidean_mod(*maybe_min, *maybe_step) : 0;

    auto scoped_lv_bounds = set_value_in_scope(expr_bounds, lv, lv_bounds);
    auto scoped_lv_align = set_value_in_scope(expr_alignment, lv, alignment_type{modulus, remainder});

    const auto& funcs_in_L = loop_funcs_[L.index()];
    auto is_func_in_L = [&](const func* f) -> bool {
      auto it = compute_at_.find(f);
      return it != compute_at_.end() && loops_.is_ancestor(L, it->second);
    };

    // Pre-populate bounds for buffers explicitly cropped by `L`.
    // Keep `tile` unclamped here (just like runtime `crop_dim` clamps against the parent buffer),
    // so sliding/folding sees clean linear expressions of `lv` without boundary `min`/`max` clamps.
    const bool orig_is_serial =
        is_constant(info.orig_max_workers, loop::serial) || prove_true(info.orig_max_workers == loop::serial);
    std::vector<std::pair<var, int>> folded_in_L;
    std::vector<std::tuple<var, int, interval_expr>> deferred_disjoint_folds;

    std::map<var, box_expr> req_in_L;
    for (const auto& [buf, dim] : crops) {
      auto& raw = info.raw_bounds[buf];
      if (raw.empty()) raw = get_raw_bounds(parent, buf);
      raw[dim] = tile;
      info.bounds[buf] = raw;
    }

    // Walk `funcs_in_L` (consumers before producers, same order as `order_`).
    for (const func* f : funcs_in_L) {
      // 1. Finalize each output's bounds in `L` (before sliding).
      for (const func::output& o : f->outputs()) {
        var sym = o.sym();
        if (output_syms_.count(sym)) continue;

        auto req_it = req_in_L.find(sym);
        if (req_it == req_in_L.end()) {
          // Not demanded by any consumer inside `L` (either tiled directly by `L` or unused inside `L`).
          continue;
        }

        box_expr req = req_it->second;
        // If `sym` also has consumers outside `L`, union their parent-scope requirements so we never
        // under-compute elements needed outside `L`.
        auto cons_it = consumers_.find(sym);
        if (cons_it != consumers_.end()) {
          for (const consumer_ref& cref : cons_it->second) {
            if (is_func_in_L(cref.consumer)) continue;
            std::vector<const box_expr*> ext_out_boxes;
            ext_out_boxes.reserve(cref.consumer->outputs().size());
            for (const func::output& co : cref.consumer->outputs()) {
              ext_out_boxes.push_back(&get_bounds(parent, co.sym()));
            }
            box_expr ext_req = compute_input_bounds_from_outputs(
                cref.consumer, cref.consumer->inputs()[cref.input_idx], ext_out_boxes, nullptr, alignment_map());
            req = req | ext_req;
          }
        }

        bool customized = false;
        box_expr raw = apply_buffer_dim_bounds(o.buffer, req, customized);
        if (customized) {
          for (std::size_t d = 0; d < raw.size(); ++d) {
            raw[d] = simplify(raw[d]);
          }
        }
        for (const auto& [cbuf, cdim] : crops) {
          if (cbuf == sym) {
            raw[cdim] = simplify_intersection(std::move(raw[cdim]), tile);
          }
        }

        info.raw_bounds[sym] = raw;
        info.bounds[sym] = raw;
      }

      // 2. Try sliding and folding on each internal output of `f` stored strictly outside `L`.
      for (const func::output& o : f->outputs()) {
        var sym = o.sym();
        if (output_syms_.count(sym)) continue;
        if (is_constant(o.buffer->elem_size(), 0)) continue;
        // Only fold/slide if allocated strictly outside `L`.
        if (!loops_.is_ancestor(store_at_.at(sym), parent)) continue;

        auto raw_it = info.raw_bounds.find(sym);
        if (raw_it == info.raw_bounds.end()) continue;
        const box_expr& raw_b = raw_it->second;
        box_expr& cur_b = info.bounds[sym];

        // Folding is only valid if all consumers of `sym` execute inside `L`.
        bool all_consumers_in_L = true;
        auto cons_it = consumers_.find(sym);
        if (cons_it != consumers_.end()) {
          for (const consumer_ref& cref : cons_it->second) {
            if (!loops_.is_ancestor(L, compute_at_.at(cref.consumer))) {
              all_consumers_in_L = false;
              break;
            }
          }
        }

        std::vector<dim_fold_info>& finfo = *fold_info_[sym];
        bool& did_overlap = *did_overlapped_fold_[sym];

        for (int d = 0; d < static_cast<int>(cur_b.size()); ++d) {
          if (is_finite(finfo[d].factor)) continue;
          if (!depends_on(raw_b[d], lv).any()) continue;

          // Fast path: `cur_b[d]` is exactly `tile` (`[lv, lv + step - 1]`), which is provably disjoint across iterations.
          if (match(cur_b[d], tile)) {
            if (all_consumers_in_L) {
              if (orig_is_serial || !info.data_parallel) {
                expr ff = maybe_step ? expr(*maybe_step)
                                     : constant_fold_factor(bounds_of(info.step, expr_bounds, expr_alignment).max, lv,
                                                            expr_bounds, expr_alignment);
                if (ff.defined()) {
                  finfo[d] = {ff, ff, L.index()};
                  folded_in_L.emplace_back(sym, d);
                }
              } else {
                deferred_disjoint_folds.emplace_back(sym, d, cur_b[d]);
              }
            }
            continue;
          }

          interval_expr cur_d = simplify(cur_b[d], expr_bounds, expr_alignment);
          interval_expr prev_d = {
              substitute(cur_d.min, lv, expr(lv) - info.step),
              substitute(cur_d.max, lv, expr(lv) - info.step),
          };
          interval_expr overlap = prev_d & cur_d;

          if (prove_true(overlap.empty(), expr_bounds, expr_alignment)) {
            if (all_consumers_in_L) {
              if (orig_is_serial || !info.data_parallel) {
                expr ext = simplify(cur_d.extent(), expr_bounds, expr_alignment);
                expr ff = constant_fold_factor(bounds_of(ext, expr_bounds, expr_alignment).max, lv, expr_bounds,
                                               expr_alignment);
                if (ff.defined()) {
                  finfo[d] = {ff, ff, L.index()};
                  folded_in_L.emplace_back(sym, d);
                }
              } else {
                deferred_disjoint_folds.emplace_back(sym, d, cur_d);
              }
            }
            continue;
          }

          // Check whether sliding along `d` is sound: no other dim of `sym` and no dim of any sibling output
          // may depend on `lv`.
          bool can_slide = !box_depends_on_var(raw_b, lv, d);
          if (can_slide && f->outputs().size() > 1) {
            for (const func::output& sib : f->outputs()) {
              if (sib.sym() == sym) continue;
              const box_expr& sib_raw = get_raw_bounds(L, sib.sym());
              if (box_depends_on_var(sib_raw, lv)) {
                can_slide = false;
                break;
              }
            }
          }
          if (!can_slide) continue;

          expr is_mono_inc = prev_d.min <= cur_d.min && prev_d.max <= cur_d.max;
          if (prove_true(is_mono_inc, expr_bounds, expr_alignment)) {
            expr old_min = cur_d.min;
            expr new_min = simplify(prev_d.max + 1, expr_bounds, expr_alignment);

            if (all_consumers_in_L && !did_overlap) {
              expr ext = simplify(cur_d.extent(), expr_bounds, expr_alignment);
              expr ff = constant_fold_factor(bounds_of(ext, expr_bounds, expr_alignment).max, lv,
                                             expr_bounds, expr_alignment);
              if (ff.defined()) {
                expr ov_ext = simplify(cur_d.max - new_min + 1, expr_bounds, expr_alignment);
                expr ov = simplify(
                    constant_upper_bound(bounds_of(ov_ext, expr_bounds, expr_alignment).max),
                    expr_bounds);
                finfo[d] = {ff, ov, L.index()};
                folded_in_L.emplace_back(sym, d);
                did_overlap = true;
              }
            }

            expr old_min_at_lmin = substitute(old_min, lv, info.loop_bounds.min);
            expr new_lmin =
                where_true_upper_bound(new_min <= old_min_at_lmin, lv, info.loop_bounds.min, expr_bounds, expr_alignment);
            if (new_lmin.defined()) {
              info.loop_bounds.min = new_lmin;
              cur_b[d].min = new_min;
            } else {
              if (!info.orig_min_var.defined()) {
                info.orig_min_var = ctx.insert_unique(ctx.name(lv) + ".min_orig");
              }
              cur_b[d].min = select(expr(lv) <= info.orig_min_var, old_min, new_min);
            }
            info.data_parallel = false;
          }
        }
      }

      // 3. Propagate `f`'s (possibly slid) output bounds to inputs produced inside `L`.
      std::vector<const box_expr*> out_boxes;
      out_boxes.reserve(f->outputs().size());
      for (const func::output& o : f->outputs()) {
        out_boxes.push_back(&get_bounds(L, o.sym()));
      }

      for (const func::input& i : f->inputs()) {
        if (!i.buffer->producer() || !is_func_in_L(i.buffer->producer())) continue;
        // Note: pass nullptr expr_bounds here so raw bounds retain any loop-var clamping (e.g. `min(10, y)`).
        box_expr crop = compute_input_bounds_from_outputs(f, i, out_boxes, nullptr, alignment_map());
        auto it = req_in_L.find(i.sym());
        if (it != req_in_L.end()) {
          for (std::size_t d = 0; d < it->second.size() && d < crop.size(); ++d) {
            if (!match(it->second[d], crop[d])) {
              it->second[d] = simplify(it->second[d] | crop[d]);
            }
          }
        } else {
          req_in_L.emplace(i.sym(), std::move(crop));
        }
      }
    }

    // If any buffer slid in `L`, resolve deferred disjoint folds that were skipped while `L` looked parallel.
    if (!info.data_parallel && !deferred_disjoint_folds.empty()) {
      for (const auto& [sym, d, cur_d] : deferred_disjoint_folds) {
        std::vector<dim_fold_info>& finfo = *fold_info_[sym];
        if (is_finite(finfo[d].factor)) continue;
        expr ext = simplify(cur_d.extent(), expr_bounds, expr_alignment);
        expr ff = constant_fold_factor(bounds_of(ext, expr_bounds, expr_alignment).max, lv, expr_bounds, expr_alignment);
        if (ff.defined()) {
          finfo[d] = {ff, ff, L.index()};
          folded_in_L.emplace_back(sym, d);
        }
      }
    }

    // Simplify stored bounds with `L`'s `expr_bounds` where safe (for non-raw bounds).
    // Only touch dimensions that actually depend on `lv`.
    if (match(info.loop_bounds.min, info.orig_loop_bounds.min)) {
      for (auto& [sym, b] : info.bounds) {
        for (interval_expr& iv : b) {
          if (depends_on(iv, lv).any() && !match(iv, tile)) {
            iv = simplify(iv, expr_bounds, expr_alignment);
          }
        }
      }
    }

    // Recurse into immediate child loops.
    for (loop_ref child : info.child_loops) {
      analyze_loop(child, expr_bounds, expr_alignment);
    }

    // Finalize pipelining & worker count for `L`.
    if (!info.data_parallel) {
      for (std::size_t idx = 0; idx < info.items.size(); ++idx) {
        if (!scope_item_syncs_at(info.items[idx], L)) continue;
        if (prove_true(info.sync_stages + 1 >= info.orig_max_workers)) continue;
        info.item_stage[idx] = info.sync_stages++;
      }
      info.effective_max_workers = simplify(std::max(1, info.sync_stages));
      if (info.sync_stages > 1) {
        info.semaphores = ctx.insert_unique(ctx.name(lv) + "_semaphores");
        has_semaphores_ = true;
      }

      // Scale fold factors for buffers folded at `L` by `(effective_max_workers - 1) * overlap`.
      if (!is_constant(info.effective_max_workers, 1)) {
        for (const auto& [sym, d] : folded_in_L) {
          dim_fold_info& fi = (*fold_info_[sym])[d];
          if (fi.loop_idx != L.index() || !is_finite(fi.factor)) continue;
          if (!depends_on(fi.factor, lv).any()) {
            fi.factor = simplify(fi.factor + (info.effective_max_workers - 1) * fi.overlap);
          }
        }
      }
    } else {
      info.effective_max_workers = info.orig_max_workers;
      if (!orig_is_serial) {
        // Data-parallel loop cannot share a folded buffer across workers.
        for (const auto& [sym, d] : folded_in_L) {
          dim_fold_info& fi = (*fold_info_[sym])[d];
          if (fi.loop_idx == L.index()) {
            fi = dim_fold_info();
          }
        }
      }
    }
  }

  void analyze_scopes(const std::vector<std::pair<var, expr>>& lets) {
    scoped_trace trace("analyze_scopes");
    analyze_root_bounds(lets);

    bounds_map expr_bounds = root_expr_bounds_;
    alignment_map expr_alignment = root_expr_alignment_;
    for (loop_ref child : scopes_[0].child_loops) {
      analyze_loop(child, expr_bounds, expr_alignment);
    }
  }

  // Initialize `nodes_` for all external, constant, and internal buffers with their resolved dims at `store_at`.
  void init_buffer_nodes() {
    scoped_trace trace("init_buffer_nodes");

    auto init_external = [&](const buffer_expr_ptr& b, bool is_input, bool is_output, bool is_const) {
      buffer_node n;
      n.expr_ptr = b;
      n.sym = b->sym();
      n.is_input = is_input;
      n.is_output = is_output;
      n.is_constant = is_const;
      n.is_zero_elem = is_const ? (b->constant()->elem_size == 0) : is_constant(b->elem_size(), 0);
      n.store_at = loops_.root();
      n.elem_size = is_const ? expr(static_cast<index_t>(b->constant()->elem_size)) : sanitizer_.mutate(b->elem_size());
      n.orig_bounds.resize(b->rank());
      n.strides.resize(b->rank());
      n.fold_factors.resize(b->rank());
      n.user_fold_constrained.assign(b->rank(), true);
      for (std::size_t d = 0; d < b->rank(); ++d) {
        if (is_const) {
          n.orig_bounds[d] = b->dim(d).bounds;
          n.strides[d] = b->dim(d).stride;
          n.fold_factors[d] = b->dim(d).fold_factor;
        } else {
          n.orig_bounds[d] = simplify(sanitizer_.mutate(b->dim(d).bounds), root_expr_bounds_, root_expr_alignment_);
          // Keep buffer_stride / buffer_fold_factor for external buffers (reflecting user constraints if any).
          n.strides[d] = b->dim(d).stride;
          n.fold_factors[d] = b->dim(d).fold_factor;
        }
      }
      n.phys_bounds = n.orig_bounds;
      nodes_[b->sym()] = std::move(n);
    };

    for (const auto& [sym, b] : input_syms_) {
      init_external(b, /*is_input=*/true, /*is_output=*/false, /*is_constant=*/false);
    }
    for (const auto& [sym, b] : output_syms_) {
      init_external(b, /*is_input=*/false, /*is_output=*/true, /*is_constant=*/false);
    }
    for (const auto& [sym, b] : constants_) {
      if (!nodes_[sym]) {
        init_external(b, /*is_input=*/false, /*is_output=*/false, /*is_constant=*/true);
      }
    }

    // Build internal buffer nodes from `order_`.
    for (auto it = order_.rbegin(); it != order_.rend(); ++it) {
      const func* f = *it;
      for (const func::output& o : f->outputs()) {
        const buffer_expr_ptr& b = o.buffer;
        if (output_syms_.count(b->sym())) continue;

        buffer_node n;
        n.expr_ptr = b;
        n.sym = b->sym();
        n.is_zero_elem = is_constant(b->elem_size(), 0);
        n.store_at = store_at_.at(b->sym());
        n.elem_size = sanitizer_.mutate(b->elem_size());

        // Bounds at `store_at` (clamped against all enclosing scopes and root bounds).
        n.orig_bounds = get_clamped_bounds(n.store_at, b->sym());
        n.phys_bounds = n.orig_bounds;

        // Check if user customized `b->dims()[d].bounds`.
        for (std::size_t d = 0; d < b->rank(); ++d) {
          const interval_expr& orig_d = b->dim(d).bounds;
          if (!is_variable(orig_d.min, b->sym(), buffer_field::min, static_cast<int>(d)) ||
              !is_variable(orig_d.max, b->sym(), buffer_field::max, static_cast<int>(d))) {
            n.has_custom_bounds = true;
            break;
          }
        }
        if (n.has_custom_bounds) {
          // Compute required bounds at `store_at` for bounds check using clamped consumer output bounds.
          if (n.store_at.is_root()) {
            n.req_bounds_at_store = *root_req_bounds_[b->sym()];
          } else {
            box_expr req;
            auto cons_it = consumers_.find(b->sym());
            if (cons_it != consumers_.end()) {
              for (const consumer_ref& cref : cons_it->second) {
                std::vector<box_expr> cob_storage;
                cob_storage.reserve(cref.consumer->outputs().size());
                for (const func::output& co : cref.consumer->outputs()) {
                  cob_storage.push_back(get_clamped_bounds(n.store_at, co.sym()));
                }
                std::vector<const box_expr*> cob;
                cob.reserve(cob_storage.size());
                for (const box_expr& cb : cob_storage) {
                  cob.push_back(&cb);
                }
                box_expr c = compute_input_bounds_from_outputs(
                    cref.consumer, cref.consumer->inputs()[cref.input_idx], cob, &root_expr_bounds_,
                    root_expr_alignment_);
                if (req.empty()) {
                  req = std::move(c);
                } else {
                  for (std::size_t d = 0; d < req.size() && d < c.size(); ++d) {
                    if (!match(req[d], c[d])) req[d] |= c[d];
                  }
                }
              }
            }
            if (req.empty()) req.assign(b->rank(), interval_expr{1, 0});
            if (root_req_bounds_[b->sym()]) {
              const box_expr& rreq = *root_req_bounds_[b->sym()];
              for (std::size_t d = 0; d < req.size() && d < rreq.size(); ++d) {
                if (!match(req[d], rreq[d])) {
                  req[d] = simplify_intersection(std::move(req[d]), rreq[d]);
                }
              }
            }
            n.req_bounds_at_store = std::move(req);
          }
        }

        // Substitute bounds, auto strides, and computed fold factors into `b->dims()`, lazily building `subs`.
        std::vector<std::pair<expr, expr>> subs;
        auto ensure_subs = [&]() {
          if (!subs.empty()) return;
          const std::vector<dim_fold_info>& finfo = *fold_info_[b->sym()];
          subs.reserve(b->rank() * 4);
          for (index_t d = 0; d < static_cast<index_t>(b->rank()); ++d) {
            subs.emplace_back(buffer_min(b->sym(), d), n.orig_bounds[d].min);
            subs.emplace_back(buffer_max(b->sym(), d), n.orig_bounds[d].max);
            subs.emplace_back(buffer_stride(b->sym(), d), expr());
            subs.emplace_back(buffer_fold_factor(b->sym(), d), finfo[d].factor);
          }
        };

        const std::vector<dim_fold_info>& finfo = *fold_info_[b->sym()];
        n.strides.resize(b->rank());
        n.fold_factors.resize(b->rank());
        n.user_fold_constrained.assign(b->rank(), false);
        for (std::size_t d = 0; d < b->rank(); ++d) {
          const expr& orig_st = b->dim(d).stride;
          if (!orig_st.defined() || is_variable(orig_st, b->sym(), buffer_field::stride, static_cast<int>(d))) {
            n.strides[d] = expr();
          } else if (orig_st.as<constant>()) {
            n.strides[d] = orig_st;
          } else {
            ensure_subs();
            expr st = substitute_from_map(orig_st, subs);
            if (st.defined()) st = simplify(sanitizer_.mutate(st));
            n.strides[d] = std::move(st);
          }

          const expr& orig_ff = b->dim(d).fold_factor;
          if (is_variable(orig_ff, b->sym(), buffer_field::fold_factor, static_cast<int>(d))) {
            n.fold_factors[d] = finfo[d].factor;
          } else {
            n.user_fold_constrained[d] = true;
            if (!orig_ff.defined() || orig_ff.as<constant>()) {
              n.fold_factors[d] = orig_ff;
            } else {
              ensure_subs();
              expr ff = substitute_from_map(orig_ff, subs);
              if (ff.defined()) ff = simplify(sanitizer_.mutate(ff));
              n.fold_factors[d] = std::move(ff);
            }
          }
        }

        nodes_[b->sym()] = std::move(n);
      }
    }
  }

  std::vector<dim_expr> make_node_dims(const buffer_node& n, bool physical) const {
    const box_expr& bnds = physical ? n.phys_bounds : n.orig_bounds;
    std::vector<dim_expr> dims(bnds.size());
    for (std::size_t d = 0; d < bnds.size(); ++d) {
      dims[d] = {bnds[d], n.strides[d], n.fold_factors[d]};
    }
    return dims;
  }

  // Project a box expression from `inner` scope up to `outer` scope (ancestor of `inner`)
  // by taking `bounds_of` over all intervening loop variables.
  box_expr project_box_to_scope(box_expr box, loop_ref inner, loop_ref outer) const {
    assert(loops_.is_ancestor(outer, inner));
    for (loop_ref l = inner; l != outer; l = loops_[l].parent) {
      const scope_info& si = scopes_[l.index()];
      bounds_map lb;
      bool lb_init = false;
      for (interval_expr& iv : box) {
        if (depends_on(iv, si.loop_var).any()) {
          if (!lb_init) {
            lb[si.loop_var] = si.loop_bounds;
            lb_init = true;
          }
          iv = simplify(bounds_of(iv, lb));
        }
      }
    }
    return box;
  }

  // Compute the box of coordinates in `parent` covered by `child_box` through `tr`.
  box_expr map_child_box_to_parent(const alias_transform& tr, const box_expr& child_box, std::size_t parent_rank) const {
    box_expr parent_box(parent_rank);
    if (tr.is_forward) {
      bounds_map dst_bnds;
      bool dst_bnds_init = false;
      auto ensure_dst_bnds = [&]() -> const bounds_map& {
        if (!dst_bnds_init) {
          for (std::size_t d = 0; d < tr.dst_x.size() && d < child_box.size(); ++d) {
            dst_bnds[tr.dst_x[d]] = child_box[d];
          }
          dst_bnds_init = true;
        }
        return dst_bnds;
      };
      for (std::size_t pd = 0; pd < tr.src_x.size() && pd < parent_rank; ++pd) {
        const expr& sx = tr.src_x[pd];
        if (sx.as<constant>()) {
          parent_box[pd] = point(sx);
          continue;
        }
        if (const variable* v = sx.as<variable>(); v && v->field == buffer_field::none) {
          bool matched = false;
          for (std::size_t d = 0; d < tr.dst_x.size() && d < child_box.size(); ++d) {
            if (tr.dst_x[d] == v->sym) {
              parent_box[pd] = child_box[d];
              matched = true;
              break;
            }
          }
          if (matched) continue;
          parent_box[pd] = point(sx);
          continue;
        }
        parent_box[pd] = simplify(bounds_of(sx, ensure_dst_bnds()));
      }
    } else {
      for (std::size_t pd = 0; pd < parent_rank; ++pd) {
        if (pd < tr.output_slice.size() && tr.output_slice[pd].defined()) {
          parent_box[pd] = point(tr.output_slice[pd]);
        } else if (pd < tr.inv_permutation.size() && tr.inv_permutation[pd] >= 0) {
          int cd = tr.inv_permutation[pd];
          if (cd < static_cast<int>(child_box.size())) {
            if (is_zero(tr.inv_offsets[pd])) {
              parent_box[pd] = child_box[cd];
            } else {
              parent_box[pd] = simplify(child_box[cd] - tr.inv_offsets[pd]);
            }
          } else {
            parent_box[pd] = point(is_zero(tr.inv_offsets[pd]) ? expr(0) : simplify(-tr.inv_offsets[pd]));
          }
        }
      }
    }
    return parent_box;
  }

  var find_alias_root(var sym) const {
    while (nodes_[sym] && nodes_[sym]->parent.defined()) {
      sym = nodes_[sym]->parent;
    }
    return sym;
  }

  bool may_be_zero_stride(const expr& e, bool allow_output_stride = false) const {
    if (!e.defined()) return false;
    if (prove_true(e == 0)) return true;
    if (const class select* s = e.as<class select>()) {
      return may_be_zero_stride(s->true_value, allow_output_stride) ||
             may_be_zero_stride(s->false_value, allow_output_stride);
    }
    if (const mul* m = e.as<mul>()) {
      return may_be_zero_stride(m->a, allow_output_stride) || may_be_zero_stride(m->b, allow_output_stride);
    }
    if (const variable* v = e.as<variable>(); v && v->field == buffer_field::stride) {
      // Internal buffers with non-zero element size receive non-zero auto-strides from `init_strides`
      // (explicit stride constraints are checked via `n.strides`). External inputs/constants may carry
      // runtime stride 0 (broadcast). External outputs are writable destinations assumed non-broadcast
      // only when `allow_output_stride` is enabled (single-consumer backward padded copy).
      if (const auto& node = nodes_[v->sym];
          node && !node->is_input && !node->is_constant && !node->is_zero_elem && prove_true(node->elem_size != 0)) {
        if (!node->is_output || allow_output_stride) return false;
      }
      return true;
    }
    return !prove_true(e != 0);
  }

  bool has_zero_stride_in_chain(var sym, bool allow_output_stride = false) const {
    for (var cur = sym; cur.defined() && nodes_[cur]; cur = nodes_[cur]->parent) {
      const buffer_node& n = *nodes_[cur];
      for (const expr& st : n.strides) {
        if (may_be_zero_stride(st, allow_output_stride)) return true;
      }
      if (n.parent.defined() && !n.alias.is_contiguous_copy) {
        for (std::size_t d = 0; d < n.alias.permutation.size(); ++d) {
          if (n.alias.permutation[d] == transpose::new_dim) return true;
          if (d < n.alias.stride_exprs.size() && may_be_zero_stride(n.alias.stride_exprs[d], allow_output_stride)) {
            return true;
          }
        }
      }
    }
    return false;
  }

  // Returns true if growing a child alias (at `child_scope`) from `raw_old_in_parent` to
  // `raw_needed_in_parent` (both unprojected, in `child_scope`) could overwrite coordinates already
  // owned by `parent.phys_bounds` outside the child's prior per-iteration footprint, or collide
  // across iterations of intervening loops between `parent.store_at` and `child_scope`.
  bool growth_overlaps_parent(const box_expr& raw_old_in_parent, const box_expr& raw_needed_in_parent,
      loop_ref child_scope, const buffer_node& parent) const {
    for (std::size_t pd = 0; pd < parent.phys_bounds.size() && pd < raw_needed_in_parent.size(); ++pd) {
      if (!raw_needed_in_parent[pd].min.defined() || !raw_needed_in_parent[pd].max.defined()) continue;
      if (pd >= raw_old_in_parent.size() || !raw_old_in_parent[pd].min.defined() ||
          !raw_old_in_parent[pd].max.defined()) {
        return true;
      }
      const bool grew_min = !prove_true(raw_needed_in_parent[pd].min >= raw_old_in_parent[pd].min);
      const bool grew_max = !prove_true(raw_needed_in_parent[pd].max <= raw_old_in_parent[pd].max);
      if (!grew_min && !grew_max) continue;

      if (grew_min && !prove_true(parent.phys_bounds[pd].min >= raw_old_in_parent[pd].min)) {
        return true;
      }
      if (grew_max && !prove_true(parent.phys_bounds[pd].max <= raw_old_in_parent[pd].max)) {
        return true;
      }
      for (loop_ref l = child_scope; l != parent.store_at; l = loops_[l].parent) {
        if (!prove_true(scopes_[l.index()].effective_max_workers == loop::serial)) {
          return true;
        }
        const var lv = scopes_[l.index()].loop_var;
        if (depends_on(raw_old_in_parent[pd], lv).any() || depends_on(raw_needed_in_parent[pd], lv).any()) {
          return true;
        }
      }
    }
    return false;
  }

  // Returns true if `target` (and its alias ancestors up to root) can be grown to cover `needed_in_target`
  // (already projected to `target.store_at`). Collects planned growths into `planned_growth`.
  bool can_grow_chain(var target_sym, const box_expr& needed_in_target,
      std::vector<std::pair<var, box_expr>>& planned_growth) const {
    const buffer_node& target = *nodes_[target_sym];
    box_expr new_phys = target.phys_bounds;
    bool grew_any = false;
    for (std::size_t d = 0; d < std::min(new_phys.size(), needed_in_target.size()); ++d) {
      if (!needed_in_target[d].min.defined() || !needed_in_target[d].max.defined()) continue;
      const bool min_ok = prove_true(needed_in_target[d].min >= new_phys[d].min);
      const bool max_ok = prove_true(needed_in_target[d].max <= new_phys[d].max);
      if (!min_ok || !max_ok) {
        grew_any = true;
        new_phys[d] = simplify(new_phys[d] | needed_in_target[d]);
      }
    }
    if (!grew_any) return true;

    if (target.is_input || target.is_output || target.is_constant) return false;
    if (target.has_contiguous_alias) return false;
    // A multi-input alias (concat/stack) only owns its slice of `target.parent`; growing it would overwrite siblings.
    if (target.parent.defined() && target.alias.is_multi_input) return false;

    // Cannot grow if `target` has non-elem_size stride constraints (growing changes extents and invalidates strides),
    // and cannot grow a stride-0 (broadcast) dimension since all coordinates alias the same memory.
    for (std::size_t d = 0; d < target.strides.size(); ++d) {
      const bool dim_grew = d < new_phys.size() && !match(new_phys[d], target.phys_bounds[d]);
      if (dim_grew && target.parent.defined() && !target.alias.is_contiguous_copy) {
        if (d < target.alias.permutation.size() && target.alias.permutation[d] == transpose::new_dim) {
          return false;
        }
        if (d < target.alias.stride_exprs.size() && may_be_zero_stride(target.alias.stride_exprs[d])) {
          return false;
        }
        if (target.alias.is_forward && (d >= target.alias.offsets.size() || !target.alias.offsets[d].defined())) {
          return false;
        }
        if (d < target.alias.permutation.size()) {
          for (std::size_t d2 = 0; d2 < target.alias.permutation.size(); ++d2) {
            if (d2 != d && target.alias.permutation[d2] == target.alias.permutation[d]) {
              return false;
            }
          }
        }
      }
      if (!target.strides[d].defined()) continue;
      if (dim_grew && may_be_zero_stride(target.strides[d])) {
        return false;
      }
      if (!dim_grew &&
          (target.phys_bounds[d].is_point() ||
           (target.phys_bounds[d].min.defined() && target.phys_bounds[d].max.defined() &&
            match(target.phys_bounds[d].min, target.phys_bounds[d].max)))) {
        continue;
      }
      if (!prove_true(target.strides[d] == target.elem_size) && !prove_true(target.strides[d] == 0)) {
        return false;
      }
    }

    // Cannot grow a folded dimension unless fold factor still accommodates it — conservatively forbid growing folded dims.
    for (std::size_t d = 0; d < new_phys.size(); ++d) {
      if (!match(new_phys[d], target.phys_bounds[d]) && !is_unfolded_expr(target.fold_factors[d])) {
        return false;
      }
    }

    planned_growth.push_back({target_sym, new_phys});

    if (target.parent.defined()) {
      if (target.alias.is_contiguous_copy) return false;
      const buffer_node& root = *nodes_[find_alias_root(target_sym)];
      if (root.is_input || root.is_output || root.is_constant) return false;
      const buffer_node& gp = *nodes_[target.parent];
      box_expr raw_old_in_gp = map_child_box_to_parent(target.alias, target.phys_bounds, gp.phys_bounds.size());
      box_expr raw_needed_in_gp = map_child_box_to_parent(target.alias, new_phys, gp.phys_bounds.size());
      if (growth_overlaps_parent(raw_old_in_gp, raw_needed_in_gp, target.store_at, gp)) {
        return false;
      }
      box_expr needed_in_gp = project_box_to_scope(std::move(raw_needed_in_gp), target.store_at, gp.store_at);
      return can_grow_chain(target.parent, needed_in_gp, planned_growth);
    }
    return true;
  }

  // Try to propagate new stride constraints on `target_sym` up its alias chain.
  bool can_propagate_strides_chain(var target_sym, const std::vector<expr>& new_strides,
      std::vector<std::pair<var, std::vector<expr>>>& planned_strides) const {
    const buffer_node& target = *nodes_[target_sym];
    const bool target_has_stride =
        std::any_of(target.strides.begin(), target.strides.end(), [](const expr& s) { return s.defined(); });
    bool any_new = false;
    std::vector<expr> merged = target.strides;
    for (std::size_t d = 0; d < merged.size() && d < new_strides.size(); ++d) {
      if (!new_strides[d].defined()) continue;
      if (!merged[d].defined()) {
        if (target.is_input || target.is_output || target.is_constant || target_has_stride) return false;
        merged[d] = new_strides[d];
        any_new = true;
      } else if (!prove_true(merged[d] == new_strides[d])) {
        return false;
      }
    }
    if (!any_new) return true;

    planned_strides.push_back({target_sym, merged});
    if (!target.parent.defined()) return true;

    // Also propagate up to `target.parent`.
    if (target.alias.is_contiguous_copy) return false;
    const buffer_node& gp = *nodes_[target.parent];
    std::vector<expr> gp_new(gp.strides.size());
    // Check extent safety if any newly propagated stride != elem_size.
    bool all_elem_or_zero = true;
    for (std::size_t d = 0; d < merged.size(); ++d) {
      if (!new_strides[d].defined()) continue;
      if (!prove_true(new_strides[d] == target.elem_size) && !prove_true(new_strides[d] == 0)) {
        all_elem_or_zero = false;
        break;
      }
    }
    if (!all_elem_or_zero) {
      for (std::size_t d = 0; d < target.alias.permutation.size(); ++d) {
        int pd = target.alias.permutation[d];
        if (pd < 0 || pd >= static_cast<int>(gp.phys_bounds.size())) continue;
        if (target.phys_bounds[d].is_point() || gp.phys_bounds[pd].is_point()) continue;
        if (!prove_true(target.phys_bounds[d].extent() == gp.phys_bounds[pd].extent())) return false;
      }
    }
    for (std::size_t d = 0; d < new_strides.size() && d < target.alias.permutation.size(); ++d) {
      if (!new_strides[d].defined()) continue;
      int pd = target.alias.permutation[d];
      if (pd == transpose::new_dim) {
        if (!prove_true(new_strides[d] == 0)) return false;
        continue;
      }
      if (d < target.alias.scales.size() && target.alias.scales[d].defined() &&
          !prove_true(target.alias.scales[d] == 1)) {
        return false;
      }
      if (gp_new[pd].defined() && !prove_true(gp_new[pd] == new_strides[d])) return false;
      gp_new[pd] = new_strides[d];
    }
    return can_propagate_strides_chain(target.parent, gp_new, planned_strides);
  }

  // Analyze forward alias candidate (`dst` aliasing `src`).
  bool build_forward_transform(const func* f, int input_idx, alias_transform& tr) {
    const func::input& in = f->inputs()[input_idx];
    const func::output& out = f->outputs()[0];
    const buffer_node& src_node = *nodes_[in.sym()];
    const buffer_node& dst_node = *nodes_[out.sym()];

    tr.copy_func = f;
    tr.copy_input_idx = input_idx;
    tr.is_forward = true;
    tr.is_padded = f->is_padded_copy();
    tr.is_multi_input = !f->impl() && !f->is_padded_copy() && f->inputs().size() > 1;

    if (is_memcpy_func(f)) {
      tr.is_contiguous_copy = true;
      tr.assume_in_bounds = true;
      return true;
    }

    // Multi-input copies (concat/stack) have >1 producers on dst; dst cannot alias a single src.
    if (tr.is_multi_input) return false;
    // Output slices on a single-input copy only fill one slice of dst unless extent == 1.
    if (!in.output_slice.empty()) return false;

    const std::size_t dst_rank = dst_node.orig_bounds.size();
    tr.src_x.resize(in.bounds.size());
    for (std::size_t d = 0; d < in.bounds.size(); ++d) {
      assert(match(in.bounds[d].min, in.bounds[d].max));
      tr.src_x[d] = sanitizer_.mutate(in.bounds[d].min);
    }
    tr.dst_x = out.dims;
    tr.permutation.assign(dst_rank, transpose::new_dim);
    tr.stride_exprs.resize(dst_rank);
    tr.fold_exprs.resize(dst_rank);
    tr.scales.resize(dst_rank);
    tr.offsets.resize(dst_rank);
    tr.inherit_parent_fold.assign(dst_rank, false);

    for (int dst_d = 0; dst_d < static_cast<int>(tr.dst_x.size()); ++dst_d) {
      int src_d;
      if (!is_copy_dst_dim(tr.src_x, tr.dst_x, dst_d, src_d)) return false;

      expr st_e, ff_e, sc_e, off_e;
      expr sx = (src_d != transpose::new_dim) ? tr.src_x[src_d] : expr();
      if (!analyze_copy_dst_dim(in.sym(), sx, src_d, tr.dst_x, dst_d, dst_node.orig_bounds, st_e, ff_e, sc_e, off_e)) {
        return false;
      }
      if (dst_d >= static_cast<int>(dst_rank)) continue;

      tr.permutation[dst_d] = src_d;
      tr.stride_exprs[dst_d] = std::move(st_e);
      tr.fold_exprs[dst_d] = std::move(ff_e);
      tr.scales[dst_d] = std::move(sc_e);
      tr.offsets[dst_d] = std::move(off_e);
    }

    // If unpadded and dst wasn't customized beyond the copy's bounds, dst is guaranteed in-bounds of src.
    tr.assume_in_bounds = !tr.is_padded && !dst_node.has_custom_bounds && !dst_node.was_grown;
    (void)src_node;
    return true;
  }

  // Analyze backward alias candidate (`src` aliasing `dst`).
  bool build_backward_transform(const func* f, int input_idx, alias_transform& tr) {
    const func::input& in = f->inputs()[input_idx];
    const func::output& out = f->outputs()[0];
    const buffer_node& src_node = *nodes_[in.sym()];
    const buffer_node& dst_node = *nodes_[out.sym()];

    tr.copy_func = f;
    tr.copy_input_idx = input_idx;
    tr.is_forward = false;
    tr.is_padded = f->is_padded_copy();
    tr.is_multi_input = !f->impl() && !f->is_padded_copy() && f->inputs().size() > 1;

    if (is_memcpy_func(f)) {
      tr.is_contiguous_copy = true;
      tr.assume_in_bounds = true;
      return true;
    }

    const std::size_t src_rank = src_node.orig_bounds.size();
    const std::size_t dst_rank = dst_node.orig_bounds.size();

    std::vector<expr> src_x(in.bounds.size());
    for (std::size_t d = 0; d < in.bounds.size(); ++d) {
      assert(match(in.bounds[d].min, in.bounds[d].max));
      src_x[d] = sanitizer_.mutate(in.bounds[d].min);
    }
    const std::vector<var>& dst_x = out.dims;

    tr.output_slice.resize(in.output_slice.size());
    for (std::size_t d = 0; d < in.output_slice.size(); ++d) {
      if (in.output_slice[d].defined()) {
        tr.output_slice[d] = sanitizer_.mutate(in.output_slice[d]);
      }
    }

    tr.permutation.assign(src_rank, transpose::new_dim);
    tr.stride_exprs.resize(src_rank);
    tr.fold_exprs.resize(src_rank);
    tr.scales.assign(src_rank, expr(1));
    tr.offsets.resize(src_rank);
    tr.inherit_parent_fold.assign(src_rank, false);
    tr.inv_permutation.assign(dst_rank, -1);
    tr.inv_offsets.resize(dst_rank);

    for (int dst_d = 0; dst_d < static_cast<int>(dst_x.size()); ++dst_d) {
      int src_d;
      if (!is_copy_dst_dim(src_x, dst_x, dst_d, src_d)) return false;
      if (src_d == transpose::new_dim) {
        // Cannot broadcast backwards into producer of `src`.
        return false;
      }
      expr offset = simplify(src_x[src_d] - dst_x[dst_d]);
      if (depends_on(offset, dst_x).any()) return false;

      int od = unsliced_dim(in.output_slice, dst_d);
      if (od >= static_cast<int>(dst_rank)) return false;
      if (tr.inv_permutation[od] != -1) return false;
      tr.inv_permutation[od] = src_d;
      tr.inv_offsets[od] = offset;

      if (src_d < static_cast<int>(src_rank)) {
        if (tr.permutation[src_d] != transpose::new_dim) return false;
        tr.permutation[src_d] = od;
        tr.stride_exprs[src_d] = buffer_stride(out.sym(), od);
        tr.fold_exprs[src_d] = buffer_fold_factor(out.sym(), od);
        // `parent_coord = child_coord - offset` => offset in `parent = child + off` convention is `-offset`.
        tr.offsets[src_d] = simplify(-offset);
      }
    }

    // Any remaining unmapped dim of `src` must have extent 1 (e.g., squeezed dim or trailing broadcast).
    for (std::size_t src_d = 0; src_d < src_rank; ++src_d) {
      if (tr.permutation[src_d] != transpose::new_dim) continue;
      if (!prove_true(src_node.orig_bounds[src_d].min == src_node.orig_bounds[src_d].max)) {
        return false;
      }
      tr.stride_exprs[src_d] = src_node.strides[src_d].defined() ? src_node.strides[src_d] : expr(0);
      tr.fold_exprs[src_d] = dim::unfolded;
      tr.scales[src_d] = 0;
    }

    tr.assume_in_bounds = false;
    return true;
  }

  // Check if `child_sym` can alias `parent_sym` via `tr`, and if so, commit the alias!
  bool try_commit_alias(var child_sym, var parent_sym, alias_transform tr) {
    scoped_trace trace("try_commit_alias");
    buffer_node& child = *nodes_[child_sym];
    buffer_node& parent = *nodes_[parent_sym];

    // Basic structural preconditions.
    if (child.is_input || child.is_output || child.is_constant) return false;
    if (child.parent.defined()) return false;
    if (find_alias_root(child_sym) == find_alias_root(parent_sym)) return false;
    if (!loops_.is_ancestor(parent.store_at, child.store_at)) return false;

    // For padded copies, verify that padding cannot overwrite live/read-only elements.
    if (tr.is_padded) {
      const buffer_node& parent_root = *nodes_[find_alias_root(parent_sym)];
      if (parent_root.is_input || parent_root.is_constant) return false;
      bool allow_output_stride = false;
      if (!tr.is_forward && parent_root.is_output) {
        // Backward-aliasing `src` onto an external output is safe with unconstrained output strides only
        // when `src` and all intermediate aliases up to `out` have no other consumers outside the chain.
        allow_output_stride = true;
        if (auto cons_it = consumers_.find(child_sym); cons_it != consumers_.end()) {
          for (const consumer_ref& cref : cons_it->second) {
            if (cref.consumer != tr.copy_func) {
              allow_output_stride = false;
              break;
            }
          }
        }
        for (var cur = parent_sym; allow_output_stride && cur != parent_root.sym; cur = nodes_[cur]->parent) {
          const func* cur_copy = nodes_[cur]->alias.copy_func;
          if (auto cons_it = consumers_.find(cur); cons_it != consumers_.end()) {
            for (const consumer_ref& cref : cons_it->second) {
              if (cref.consumer != cur_copy) {
                allow_output_stride = false;
                break;
              }
            }
          }
        }
      }
      if (has_zero_stride_in_chain(parent_sym, allow_output_stride)) return false;
      if (tr.is_forward) {
        // Forward-aliasing a padded copy writes padding outside `src`'s original bounds into `parent`'s backing
        // allocation. Reject if `parent` is already an alias (would write into its parent's live region), an external
        // output, or already grown by another alias.
        if (parent.parent.defined() || parent.is_output || parent.was_grown) return false;
        // Reject if any intervening loop between `child.store_at` and `parent.store_at` may run in parallel,
        // since worker threads would concurrently write padding into `parent`'s shared allocation.
        for (loop_ref l = child.store_at; l != parent.store_at; l = loops_[l].parent) {
          if (!prove_true(scopes_[l.index()].effective_max_workers == loop::serial)) {
            return false;
          }
        }
        // Also reject if any dimension is a broadcast (stride 0), since writing padding would overwrite in-bounds data.
        for (std::size_t d = 0; d < child.orig_bounds.size(); ++d) {
          if (tr.permutation[d] == transpose::new_dim || may_be_zero_stride(tr.stride_exprs[d])) return false;
        }
      }
      const func::input& in = tr.copy_func->inputs()[tr.copy_input_idx];
      const buffer_node& src_node = *nodes_[in.sym()];
      if (!in.input_crop.empty()) {
        for (std::size_t d = 0; d < std::min(src_node.orig_bounds.size(), in.input_crop.size()); ++d) {
          interval_expr ic = sanitizer_.mutate(in.input_crop[d]);
          if (ic.min.defined() && !prove_true(src_node.orig_bounds[d].min >= ic.min)) return false;
          if (ic.max.defined() && !prove_true(src_node.orig_bounds[d].max <= ic.max)) return false;
        }
      }
    }

    // Special handling for contiguous (`memcpy`) copies.
    if (tr.is_contiguous_copy) {
      if (child.was_grown || parent.was_grown) return false;
      if (child.store_at != parent.store_at) return false;
      // Neither side may be statically folded for a contiguous reshape alias.
      for (const expr& ff : child.fold_factors) {
        if (!is_unfolded_expr(ff) && is_finite(ff)) return false;
      }
      for (const expr& ff : parent.fold_factors) {
        if (!is_unfolded_expr(ff) && is_finite(ff)) return false;
      }
      // Mark the root as having a contiguous alias so it cannot be grown later.
      var root_sym = find_alias_root(parent_sym);
      nodes_[root_sym]->has_contiguous_alias = true;
      parent.has_contiguous_alias = true;
      child.has_contiguous_alias = true;
      child.parent = parent_sym;
      child.alias = std::move(tr);
      parent.children.push_back(child_sym);
      aliased_memcpys_.insert(child.alias.copy_func);
      return true;
    }

    // 1. Check bounds fit & plan any required growth up `parent`'s chain.
    std::vector<std::pair<var, box_expr>> planned_growth;
    bool needs_growth = false;
    bool multi_input_grow = false;
    bool assume_in_bounds = tr.assume_in_bounds && !child.was_grown;
    if (!assume_in_bounds) {
      box_expr raw_needed_in_parent = map_child_box_to_parent(tr, child.phys_bounds, parent.phys_bounds.size());
      box_expr needed_in_parent = project_box_to_scope(raw_needed_in_parent, child.store_at, parent.store_at);

      if (parent.was_grown) {
        if (child.was_grown) return false;
        // `parent.phys_bounds` includes extra coordinates outside `parent.orig_bounds` reserved for an
        // existing alias (e.g., padding writes). Only allow `child` to alias `parent` if it stays within
        // `parent.orig_bounds`.
        for (std::size_t pd = 0; pd < parent.orig_bounds.size() && pd < needed_in_parent.size(); ++pd) {
          if (!needed_in_parent[pd].min.defined() || !needed_in_parent[pd].max.defined()) continue;
          if (!prove_true(needed_in_parent[pd].min >= parent.orig_bounds[pd].min) ||
              !prove_true(needed_in_parent[pd].max <= parent.orig_bounds[pd].max)) {
            return false;
          }
        }
      }

      if (child.was_grown) {
        // `child` was already grown beyond `child.orig_bounds` by an inner alias (e.g., padded copy).
        // Ensure aliasing `child` onto `parent` cannot cause those writes to land on read-only/external
        // roots, broadcast dims, or live coordinates already owned by `parent`.
        const buffer_node& parent_root = *nodes_[find_alias_root(parent_sym)];
        if (parent_root.is_input || parent_root.is_output || parent_root.is_constant) return false;
        if (has_zero_stride_in_chain(parent_sym)) return false;
        for (std::size_t d = 0; d < child.orig_bounds.size(); ++d) {
          if (match(child.phys_bounds[d], child.orig_bounds[d])) continue;
          if (tr.permutation[d] == transpose::new_dim || may_be_zero_stride(tr.stride_exprs[d])) {
            return false;
          }
          if (tr.is_forward && (d >= tr.offsets.size() || !tr.offsets[d].defined())) {
            return false;
          }
          for (std::size_t d2 = 0; d2 < tr.permutation.size(); ++d2) {
            if (d2 != d && tr.permutation[d2] == tr.permutation[d]) {
              return false;
            }
          }
        }
        box_expr raw_orig_in_parent = map_child_box_to_parent(tr, child.orig_bounds, parent.phys_bounds.size());
        if (growth_overlaps_parent(raw_orig_in_parent, raw_needed_in_parent, child.store_at, parent)) {
          return false;
        }
      }

      // For multi-input copies (concat/stack), `src` normally must fit within `output_crop` of `dst`
      // so distinct inputs write disjoint slices. If it does not fit (e.g. duplicate input in concat),
      // we may still grow `parent` provided `child` is only consumed by `copy_func` and no other input
      // of `copy_func` aliases `parent`.
      if (tr.is_multi_input) {
        if (multi_input_grew_parent_.count(tr.copy_func) > 0) return false;
        const func::input& in = tr.copy_func->inputs()[tr.copy_input_idx];
        bool fits_slice = true;
        for (std::size_t pd = 0; pd < needed_in_parent.size(); ++pd) {
          if (!needed_in_parent[pd].min.defined() || !needed_in_parent[pd].max.defined()) continue;
          // Sliced dims on an external output (from `make_stack`) are assumed in bounds of the output.
          if (!tr.is_forward && pd < tr.inv_permutation.size() && tr.inv_permutation[pd] == -1 && parent.is_output) {
            continue;
          }
          interval_expr limit = parent.phys_bounds[pd];
          if (pd < in.output_crop.size()) {
            limit = simplify_intersection(std::move(limit), sanitizer_.mutate(in.output_crop[pd]));
          }
          if (!prove_true(needed_in_parent[pd].min >= limit.min) ||
              !prove_true(needed_in_parent[pd].max <= limit.max)) {
            fits_slice = false;
            break;
          }
        }
        if (!fits_slice) {
          // Only allow growing `parent` if `child` has no consumers outside `copy_func`, and no other
          // input of `copy_func` has already aliased `parent`.
          bool only_consumed_by_copy = true;
          auto cons_it = consumers_.find(child_sym);
          if (cons_it != consumers_.end()) {
            for (const consumer_ref& cref : cons_it->second) {
              if (cref.consumer != tr.copy_func) {
                only_consumed_by_copy = false;
                break;
              }
            }
          }
          bool parent_has_copy_child = false;
          for (var c : parent.children) {
            if (nodes_[c]->alias.copy_func == tr.copy_func) {
              parent_has_copy_child = true;
              break;
            }
          }
          if (!only_consumed_by_copy || parent_has_copy_child) return false;
          if (!can_grow_chain(parent_sym, needed_in_parent, planned_growth)) return false;
          needs_growth = !planned_growth.empty();
          multi_input_grow = true;
        }
      } else {
        if (!can_grow_chain(parent_sym, needed_in_parent, planned_growth)) {
          return false;
        }
        needs_growth = !planned_growth.empty();
      }
    }

    // 2. Check fold factor compatibility.
    const std::size_t child_rank = child.orig_bounds.size();
    std::vector<dim_expr> parent_dims;
    auto ensure_parent_dims = [&]() -> const std::vector<dim_expr>& {
      if (parent_dims.empty()) parent_dims = make_node_dims(parent, /*physical=*/true);
      return parent_dims;
    };
    auto eval_parent_fold = [&](const expr& fe) -> expr {
      if (is_unfolded_expr(fe)) return fe;
      if (const variable* v = fe.as<variable>();
          v && v->sym == parent_sym && v->field == buffer_field::fold_factor &&
          v->dim >= 0 && v->dim < static_cast<int>(parent.fold_factors.size())) {
        return parent.fold_factors[v->dim];
      }
      return simplify(substitute_buffer(fe, parent_sym, ensure_parent_dims()));
    };
    auto eval_parent_stride = [&](const expr& se) -> expr {
      if (!se.defined() || se.as<constant>()) return se;
      if (const variable* v = se.as<variable>();
          v && v->sym == parent_sym && v->field == buffer_field::stride &&
          v->dim >= 0 && v->dim < static_cast<int>(parent.strides.size())) {
        return parent.strides[v->dim];
      }
      return simplify(substitute_buffer(se, parent_sym, ensure_parent_dims()));
    };
    std::vector<int8_t> child_is_point_cache(child_rank, -1);
    auto is_child_point = [&](std::size_t d) -> bool {
      if (child_is_point_cache[d] < 0) {
        child_is_point_cache[d] =
            (match(child.phys_bounds[d].min, child.phys_bounds[d].max) ||
             prove_true(child.phys_bounds[d].min == child.phys_bounds[d].max))
                ? 1
                : 0;
      }
      return child_is_point_cache[d] != 0;
    };

    for (std::size_t d = 0; d < child_rank; ++d) {
      int pd = tr.permutation[d];
      if (pd == transpose::new_dim) continue;

      expr alias_ff = eval_parent_fold(tr.fold_exprs[d]);
      if (is_unfolded_expr(alias_ff)) {
        // Parent is unfolded: child can always alias parent (it loses its fold factor since it allocates no memory).
        continue;
      }

      // Parent is folded or has unknown fold_factor (e.g. external buffer without dim::unfolded).
      if (is_child_point(d)) {
        // An extent-1 dim only accesses a single point, so folding on parent doesn't matter.
        continue;
      }
      const expr& child_ff = child.fold_factors[d];
      if (child.user_fold_constrained[d] && is_constant(child_ff, dim::unfolded)) {
        // User explicitly demanded child be unfolded, cannot inherit a folded parent.
        return false;
      }
      // Cannot alias strided/dilated or non-simple view onto a folded dimension.
      if (!tr.scales[d].defined() || !prove_true(tr.scales[d] == 1)) {
        return false;
      }
      // Parent's fold factor must be concrete/finite and >= child's fold factor (if child was folded).
      if (!is_finite(alias_ff)) {
        // Unknown external fold_factor (e.g. buffer_fold_factor(out, pd)): only safe if extent <= fold_factor.
        if (!prove_true(child.phys_bounds[d].extent() <= alias_ff)) {
          return false;
        }
        continue;
      }
      if (!is_unfolded_expr(child_ff) && !prove_true(alias_ff >= child_ff)) {
        return false;
      }
      // Offset must be a multiple of parent's fold factor so `(x + offset) % ff == x % ff`.
      if (!tr.offsets[d].defined() || !prove_true((tr.offsets[d] % alias_ff) == 0)) {
        return false;
      }
      // Cannot alias across a loop boundary into a folded dimension if child's store_at is deeper than parent's
      // and parent's fold is for a loop enclosing child? Actually if parent is folded for loop L, `buffer_at`
      // skips dim `pd`, so child inherits `parent`'s fold factor seamlessly!
      tr.inherit_parent_fold[d] = true;
    }

    // 3. Check stride compatibility & plan stride propagation up `parent`'s chain.
    const bool child_has_stride =
        std::any_of(child.strides.begin(), child.strides.end(), [](const expr& s) { return s.defined(); });
    const bool parent_has_stride =
        std::any_of(parent.strides.begin(), parent.strides.end(), [](const expr& s) { return s.defined(); });
    std::vector<std::pair<var, std::vector<expr>>> planned_strides;

    if (needs_growth) {
      // Growing `parent` may change its extents; only allow if strides match (or both unconstrained).
      for (std::size_t d = 0; d < child_rank; ++d) {
        if (is_child_point(d)) continue;
        expr alias_st = eval_parent_stride(tr.stride_exprs[d]);
        if (child.strides[d].defined() || alias_st.defined()) {
          if (!prove_true(child.strides[d] == alias_st)) return false;
        }
      }
    } else if (child_has_stride) {
      // Check if every defined non-point stride on `child` can be satisfied by `parent` (either already matching
      // `parent`'s stride, or propagated to an unconstrained dim of `parent`).
      std::vector<expr> propagated_to_parent(parent.strides.size());
      bool needs_propagation = false;

      for (std::size_t d = 0; d < child_rank; ++d) {
        if (!child.strides[d].defined()) continue;
        if (is_child_point(d)) continue;

        int pd = tr.permutation[d];
        if (pd == transpose::new_dim) {
          if (!prove_true(child.strides[d] == 0)) return false;
          continue;
        }

        expr alias_st = eval_parent_stride(tr.stride_exprs[d]);
        if (parent.strides[pd].defined()) {
          if (!prove_true(child.strides[d] == alias_st)) return false;
        } else {
          // Parent dim `pd` has no stride yet — can we propagate `child.strides[d]` to `parent.strides[pd]`?
          if (!tr.scales[d].defined() || !prove_true(tr.scales[d] == 1)) {
            return false;
          }
          if (propagated_to_parent[pd].defined() && !prove_true(propagated_to_parent[pd] == child.strides[d])) {
            return false;
          }
          propagated_to_parent[pd] = child.strides[d];
          needs_propagation = true;
        }
      }

      if (needs_propagation) {
        if (parent_has_stride || parent.is_input || parent.is_output || parent.is_constant) {
          return false;
        }
        // Check extent safety when propagating non-elem_size strides.
        bool all_elem_or_zero = true;
        for (std::size_t d = 0; d < child_rank; ++d) {
          if (!child.strides[d].defined()) continue;
          if (is_child_point(d)) continue;
          if (!prove_true(child.strides[d] == child.elem_size) && !prove_true(child.strides[d] == 0)) {
            all_elem_or_zero = false;
            break;
          }
        }
        if (!all_elem_or_zero) {
          for (std::size_t d = 0; d < child_rank; ++d) {
            int pd = tr.permutation[d];
            if (pd < 0 || pd >= static_cast<int>(parent.phys_bounds.size())) continue;
            if (is_child_point(d) ||
                prove_true(parent.phys_bounds[pd].min == parent.phys_bounds[pd].max)) {
              continue;
            }
            if (!prove_true(child.phys_bounds[d].extent() == parent.phys_bounds[pd].extent())) {
              return false;
            }
          }
        }
        if (!can_propagate_strides_chain(parent_sym, propagated_to_parent, planned_strides)) {
          return false;
        }
        if (tr.is_padded || child.was_grown) {
          for (const auto& [sym, new_st] : planned_strides) {
            for (const expr& st : new_st) {
              if (may_be_zero_stride(st)) return false;
            }
          }
        }
      }
    }

    // All checks passed! Commit growth, stride propagation, and alias link.
    for (auto& [sym, new_phys] : planned_growth) {
      buffer_node& gn = *nodes_[sym];
      gn.phys_bounds = std::move(new_phys);
      gn.was_grown = true;
    }
    for (auto& [sym, new_st] : planned_strides) {
      nodes_[sym]->strides = std::move(new_st);
    }

    child.parent = parent_sym;
    child.alias = std::move(tr);
    parent.children.push_back(child_sym);

    if (multi_input_grow) {
      multi_input_grew_parent_.insert(child.alias.copy_func);
    }
    if (!child.alias.is_padded) {
      eliminated_copies_.insert({child.alias.copy_func, child.alias.copy_input_idx});
    }
    return true;
  }

  void alias_copies_dag() {
    scoped_trace trace("alias_copies_dag");
    if (no_alias_buffers_) return;

    struct copy_edge {
      const func* f;
      int input_idx;
      var src;
      var dst;
      bool is_padded;
      bool is_multi_input;
      bool is_memcpy;
      int max_depth;
    };

    std::vector<copy_edge> edges;
    int max_loop_depth = 0;
    for (const func* f : order_) {
      if (is_memcpy_func(f)) {
        var src = f->inputs()[0].sym();
        var dst = f->outputs()[0].sym();
        int d = std::max(loop_depth_[nodes_[src]->store_at.index()], loop_depth_[nodes_[dst]->store_at.index()]);
        max_loop_depth = std::max(max_loop_depth, d);
        edges.push_back({f, 0, src, dst, /*is_padded=*/false, /*is_multi_input=*/false, /*is_memcpy=*/true, d});
      } else if (!f->impl()) {
        const bool is_padded = f->is_padded_copy();
        const int num_inputs = is_padded ? 1 : static_cast<int>(f->inputs().size());
        const bool is_multi_input = !is_padded && num_inputs > 1;
        var dst = f->outputs()[0].sym();
        for (int i = 0; i < num_inputs; ++i) {
          var src = f->inputs()[i].sym();
          int d = std::max(loop_depth_[nodes_[src]->store_at.index()], loop_depth_[nodes_[dst]->store_at.index()]);
          max_loop_depth = std::max(max_loop_depth, d);
          edges.push_back({f, i, src, dst, is_padded, is_multi_input, /*is_memcpy=*/false, d});
        }
      }
    }
    if (edges.empty()) return;

    auto try_forward = [&](const copy_edge& e) {
      alias_transform tr;
      if (!build_forward_transform(e.f, e.input_idx, tr)) return false;
      return try_commit_alias(e.dst, e.src, std::move(tr));
    };
    auto try_backward = [&](const copy_edge& e) {
      alias_transform tr;
      if (!build_backward_transform(e.f, e.input_idx, tr)) return false;
      return try_commit_alias(e.src, e.dst, std::move(tr));
    };

    auto try_edge = [&](const copy_edge& e, bool only_to_external) -> bool {
      const buffer_node& s = *nodes_[e.src];
      const buffer_node& d = *nodes_[e.dst];
      const bool s_ext_root =
          nodes_[find_alias_root(e.src)]->is_input || nodes_[find_alias_root(e.src)]->is_output ||
          nodes_[find_alias_root(e.src)]->is_constant;
      const bool d_ext_root =
          nodes_[find_alias_root(e.dst)]->is_input || nodes_[find_alias_root(e.dst)]->is_output ||
          nodes_[find_alias_root(e.dst)]->is_constant;

      if (only_to_external && !s_ext_root && !d_ext_root) return false;

      // Determine which direction(s) are possible based on store_at nesting.
      const bool can_fwd = !e.is_multi_input && loops_.is_ancestor(s.store_at, d.store_at) && !d.parent.defined() &&
                           !d.is_output;
      const bool can_bwd = loops_.is_ancestor(d.store_at, s.store_at) && !s.parent.defined() && !s.is_input &&
                           !s.is_constant;

      if (only_to_external) {
        if (s_ext_root && can_fwd && try_forward(e)) return true;
        if (d_ext_root && can_bwd && try_backward(e)) return true;
        return false;
      }

      if (can_fwd && !can_bwd) return try_forward(e);
      if (can_bwd && !can_fwd) return try_backward(e);
      if (!can_fwd && !can_bwd) return false;

      // Both directions are legal (same store_at). Choose the best preferred direction first:
      // 1. Alias into an external-rooted tree if one side is external-rooted.
      // 2. For padded copies, prefer backward (`src -> dst`) first since `src` typically fits inside padded `dst`
      //    without growth.
      // 3. If one side has stride constraints and the other doesn't (or has fewer), alias the less-constrained side
      //    into the more-constrained side.
      // 4. Otherwise try forward first, then fall back to backward.
      auto count_strides = [](const buffer_node& n) {
        int c = 0;
        for (const expr& st : n.strides) {
          if (st.defined()) ++c;
        }
        return c;
      };
      bool prefer_bwd = false;
      if (d_ext_root && !s_ext_root) {
        prefer_bwd = true;
      } else if (s_ext_root && !d_ext_root) {
        prefer_bwd = false;
      } else if (e.is_padded) {
        prefer_bwd = true;
      } else if (count_strides(d) > count_strides(s)) {
        prefer_bwd = true;
      }

      if (prefer_bwd) {
        return try_backward(e) || try_forward(e);
      } else {
        return try_forward(e) || try_backward(e);
      }
    };

    // Process from deepest loop level up to root so inner-loop allocations are eliminated first
    // (preventing outer aliases from blocking inner-loop alias opportunities).
    for (int depth = max_loop_depth; depth >= 0; --depth) {
      // Phase 1: Unpadded copies connected to external-rooted trees (iterate to fixed point for chains).
      bool changed = true;
      while (changed) {
        changed = false;
        for (const copy_edge& e : edges) {
          if (e.max_depth != depth || e.is_padded) continue;
          if (try_edge(e, /*only_to_external=*/true)) changed = true;
        }
      }
      // Phase 2: Remaining unpadded copies at this depth.
      changed = true;
      while (changed) {
        changed = false;
        for (const copy_edge& e : edges) {
          if (e.max_depth != depth || e.is_padded) continue;
          if (try_edge(e, /*only_to_external=*/false)) changed = true;
        }
      }
      // Phase 3: Padded copies at this depth.
      for (const copy_edge& e : edges) {
        if (e.max_depth != depth || !e.is_padded) continue;
        try_edge(e, /*only_to_external=*/false);
      }
    }
  }

  bool is_eliminated_copy_func(const func* f) const {
    if (f->impl() || f->is_padded_copy()) return false;
    for (int i = 0; i < static_cast<int>(f->inputs().size()); ++i) {
      if (eliminated_copies_.count({f, i}) == 0) return false;
    }
    return true;
  }

  // Compute alias depths, `.uncropped` requirements, and tree lifetimes for allocation layout.
  void finalize_alias_metadata() {
    scoped_trace trace("finalize_alias_metadata");

    // Determine which internal buffers are cropped inside a loop strictly below their `store_at`.
    for (std::size_t idx = 1; idx < loops_.size(); ++idx) {
      loop_ref L = loops_.loop_at(idx);
      const scope_info& si = scopes_[idx];
      for (const func* f : loop_funcs_[idx]) {
        if (is_eliminated_copy_func(f)) continue;
        for (const func::output& o : f->outputs()) {
          var sym = o.sym();
          if (output_syms_.count(sym)) continue;
          buffer_node& n = *nodes_[sym];
          if (!loops_.is_ancestor(n.store_at, loops_[L].parent)) continue;
          if (si.bounds.count(sym) > 0) {
            n.needs_uncropped = true;
          }
        }
      }
    }

    // Create `.shared` and `.uncropped` symbols where needed, and bucket internal buffers by `store_at`.
    scope_owned_syms_.assign(loops_.size(), {});
    for (var sym : internal_syms_) {
      buffer_node& n = *nodes_[sym];
      scope_owned_syms_[n.store_at.index()].push_back(sym);
      if (n.was_grown) {
        n.shared_sym = ctx.insert_unique(ctx.name(sym) + ".shared");
      }
      if (n.needs_uncropped) {
        n.uncropped_sym = ctx.insert_unique(ctx.name(sym) + ".uncropped");
      }
    }

    // Compute each buffer's own execution lifetime [own_start, own_end].
    for (const func* f : order_) {
      const int idx = func_exec_idx_.at(f);
      for (const func::output& o : f->outputs()) {
        if (output_syms_.count(o.sym())) continue;
        buffer_node& n = *nodes_[o.sym()];
        n.own_start = std::min(n.own_start, idx);
        n.own_end = std::max(n.own_end, idx);
      }
      for (int i = 0; i < static_cast<int>(f->inputs().size()); ++i) {
        var sym = f->inputs()[i].sym();
        if (!nodes_[sym] || nodes_[sym]->is_input || nodes_[sym]->is_output || nodes_[sym]->is_constant) continue;
        buffer_node& n = *nodes_[sym];
        n.own_start = std::min(n.own_start, idx);
        n.own_end = std::max(n.own_end, idx);
      }
    }

    // Compute alias_depth and bottom-up tree_start / tree_end on the alias forest.
    auto compute_tree = [&](auto& self, var sym, int depth) -> void {
      buffer_node& n = *nodes_[sym];
      n.alias_depth = depth;
      n.tree_start = n.own_start;
      n.tree_end = n.own_end;
      for (var c : n.children) {
        self(self, c, depth + 1);
        const buffer_node& cn = *nodes_[c];
        n.tree_start = std::min(n.tree_start, cn.tree_start);
        n.tree_end = std::max(n.tree_end, cn.tree_end);
      }
    };
    for (const auto& [sym, _] : input_syms_) compute_tree(compute_tree, sym, 0);
    for (const auto& [sym, _] : output_syms_) compute_tree(compute_tree, sym, 0);
    for (const auto& [sym, _] : constants_) {
      if (nodes_[sym] && !nodes_[sym]->parent.defined()) compute_tree(compute_tree, sym, 0);
    }
    for (var sym : internal_syms_) {
      if (!nodes_[sym]->parent.defined()) compute_tree(compute_tree, sym, 0);
    }
  }

  // Returns the uncropped backing symbol of `sym` for use as a `buffer_at` parent or call/copy input.
  var backing_sym_for_alias(var sym) const {
    const buffer_node& n = *nodes_[sym];
    if (n.was_grown) return n.shared_sym;
    if (n.needs_uncropped) return n.uncropped_sym;
    return sym;
  }

  var input_sym_for_use(var sym) const {
    const buffer_node& n = *nodes_[sym];
    if (n.needs_uncropped) return n.uncropped_sym;
    return sym;
  }

  stmt emit_copy_edge(const func* f, int input_idx, var pad_sym = var()) {
    const func::input& src = f->inputs()[input_idx];
    const func::output& dst = f->outputs()[0];

    std::vector<expr> src_x;
    src_x.reserve(src.bounds.size());
    for (const interval_expr& i : src.bounds) {
      assert(match(i.min, i.max));
      src_x.push_back(sanitizer_.mutate(i.min));
    }

    var src_var = input_sym_for_use(src.sym());
    var pad_var = pad_sym.defined() ? input_sym_for_use(pad_sym) : var();
    var dst_var = dst.sym();

    var copy_src = src_var;
    var copy_dst = dst_var;

    box_expr in_crop;
    if (!src.input_crop.empty()) {
      in_crop.resize(src.input_crop.size());
      for (std::size_t d = 0; d < src.input_crop.size(); ++d) {
        in_crop[d] = sanitizer_.mutate(src.input_crop[d]);
      }
      copy_src = ctx.insert_unique(ctx.name(src.sym()) + ".in_crop");
    }
    box_expr out_crop;
    if (!src.output_crop.empty()) {
      out_crop.resize(src.output_crop.size());
      for (std::size_t d = 0; d < src.output_crop.size(); ++d) {
        out_crop[d] = sanitizer_.mutate(src.output_crop[d]);
      }
      copy_dst = ctx.insert_unique(ctx.name(dst.sym()) + ".out_crop");
    }
    std::vector<expr> out_slice;
    var pre_slice_dst = copy_dst;
    if (!src.output_slice.empty()) {
      out_slice.resize(src.output_slice.size());
      for (std::size_t d = 0; d < src.output_slice.size(); ++d) {
        if (src.output_slice[d].defined()) {
          out_slice[d] = sanitizer_.mutate(src.output_slice[d]);
        }
      }
      copy_dst = ctx.insert_unique(ctx.name(dst.sym()) + ".out_slice");
    }

    // Emit copy_stmt via `f->make_call()`'s copy callable (extract from `make_call` or keep helper).
    stmt s = f->make_call();
    // Extract the copy_stmt callable cleanly.
    copy_stmt::callable impl = slinky::copy;
    struct copy_impl_finder : public recursive_node_visitor {
      copy_stmt::callable impl;
      void visit(const copy_stmt* op) override {
        if (!impl) impl = op->impl;
      }
    } finder;
    if (s.defined()) s.accept(&finder);
    if (finder.impl) impl = finder.impl;

    stmt copy = copy_stmt::make(std::move(impl), copy_src, std::move(src_x), copy_dst, dst.dims, pad_var);
    if (!out_slice.empty()) {
      copy = slice_buffer::make(copy_dst, pre_slice_dst, std::move(out_slice), std::move(copy));
    }
    if (!out_crop.empty()) {
      copy = crop_buffer::make(pre_slice_dst, dst_var, std::move(out_crop), std::move(copy));
    }
    if (!in_crop.empty()) {
      copy = crop_buffer::make(copy_src, src_var, std::move(in_crop), std::move(copy));
    }
    return copy;
  }

  statement_with_range emit_func(const func* f) {
    const int idx = func_exec_idx_.at(f);

    if (aliased_memcpys_.count(f) > 0) {
      var src = input_sym_for_use(f->inputs()[0].sym());
      var dst = f->outputs()[0].sym();
      stmt chk = check::make(buffer_size_bytes(src) == buffer_size_bytes(dst));
      return {std::move(chk), idx, idx};
    }

    if (f->impl()) {
      stmt call = sanitizer_.mutate(f->make_call());
      const call_stmt* cs = call.as<call_stmt>();
      assert(cs != nullptr);
      call_stmt::symbol_list ins;
      ins.reserve(cs->inputs.size());
      for (var i : cs->inputs) {
        ins.push_back(input_sym_for_use(i));
      }
      call = call_stmt::make(cs->target, std::move(ins), cs->outputs, to_vector(cs->scalars), *cs->attrs);
      return {std::move(call), idx, idx};
    }

    if (f->is_padded_copy()) {
      assert(f->inputs().size() == 2);
      assert(f->outputs().size() == 1);
      return {emit_copy_edge(f, 0, f->inputs()[1].sym()), idx, idx};
    }

    std::vector<stmt> copies;
    for (int i = 0; i < static_cast<int>(f->inputs().size()); ++i) {
      if (eliminated_copies_.count({f, i}) > 0) continue;
      copies.push_back(emit_copy_edge(f, i));
    }
    return {block::make(std::move(copies)), idx, idx};
  }

  // Emit `allocate` (for a root buffer) or `make_buffer` (for an aliased buffer) wrapping `s`.
  statement_with_range emit_buffer_decl(var sym, statement_with_range s) {
    const buffer_node& n = *nodes_[sym];
    stmt body = std::move(s.body);

    if (n.needs_uncropped) {
      body = clone_buffer::make(n.uncropped_sym, sym, std::move(body));
    }
    if (n.was_grown) {
      body = crop_buffer::make(sym, n.shared_sym, n.orig_bounds, std::move(body));
    }

    var decl_sym = n.was_grown ? n.shared_sym : sym;

    if (!n.parent.defined()) {
      // Root allocation.
      std::vector<dim_expr> dims = make_node_dims(n, /*physical=*/true);
      body = allocate::make(decl_sym, n.expr_ptr->storage(), n.elem_size, std::move(dims), std::move(body));
    } else {
      // Aliased buffer (`make_buffer` view of `n.parent`).
      const buffer_node& p = *nodes_[n.parent];
      const alias_transform& tr = n.alias;
      var parent_ref = backing_sym_for_alias(n.parent);

      if (tr.is_contiguous_copy) {
        std::vector<dim_expr> dims = make_node_dims(n, /*physical=*/true);
        std::vector<expr> at = buffer_mins(parent_ref, p.orig_bounds.size());
        body = make_buffer::make(decl_sym, buffer_at(parent_ref, at), n.elem_size, std::move(dims), std::move(body));
      } else {
        const std::size_t rank = n.phys_bounds.size();
        const std::size_t parent_rank = p.phys_bounds.size();

        std::vector<expr> at(parent_rank);
        if (tr.is_forward) {
          std::vector<std::pair<expr, expr>> dst_min_subs;
          dst_min_subs.reserve(tr.dst_x.size());
          for (std::size_t d = 0; d < tr.dst_x.size() && d < rank; ++d) {
            dst_min_subs.emplace_back(expr(tr.dst_x[d]), n.phys_bounds[d].min);
          }
          for (std::size_t pd = 0; pd < tr.src_x.size() && pd < parent_rank; ++pd) {
            at[pd] = simplify(substitute_from_map(tr.src_x[pd], dst_min_subs));
          }
        } else {
          for (std::size_t pd = 0; pd < parent_rank; ++pd) {
            if (pd < tr.output_slice.size() && tr.output_slice[pd].defined()) {
              at[pd] = tr.output_slice[pd];
            } else if (pd < tr.inv_permutation.size() && tr.inv_permutation[pd] >= 0) {
              int cd = tr.inv_permutation[pd];
              expr cmin = (cd < static_cast<int>(rank)) ? n.phys_bounds[cd].min : expr(0);
              at[pd] = simplify(cmin - tr.inv_offsets[pd]);
            }
          }
        }

        // For dimensions inheriting `parent`'s fold factor, omit `at[pd]` so `buffer_at` does not double-offset.
        for (std::size_t d = 0; d < rank; ++d) {
          if (d < tr.inherit_parent_fold.size() && tr.inherit_parent_fold[d]) {
            int pd = tr.permutation[d];
            if (pd >= 0 && pd < static_cast<int>(parent_rank)) {
              at[pd] = expr();
            }
          }
        }

        // Trim trailing undefined `at` entries.
        while (!at.empty() && !at.back().defined()) {
          at.pop_back();
        }

        std::vector<dim_expr> alias_dims(rank);
        for (std::size_t d = 0; d < rank; ++d) {
          expr st = tr.stride_exprs[d];
          expr ff = tr.fold_exprs[d];
          if (parent_ref != n.parent) {
            st = substitute(st, n.parent, parent_ref);
            ff = substitute(ff, n.parent, parent_ref);
          }
          alias_dims[d] = {n.phys_bounds[d], std::move(st), std::move(ff)};
        }

        expr alias_elem_size = buffer_elem_size(parent_ref);
        body = make_buffer::make(decl_sym, buffer_at(parent_ref, at), alias_elem_size, std::move(alias_dims),
                                 std::move(body));
        if (!match(p.elem_size, n.elem_size) && !prove_true(p.elem_size == n.elem_size)) {
          body = block::make({check::make(alias_elem_size == n.elem_size), std::move(body)});
        }
      }
    }

    if (n.has_custom_bounds) {
      std::vector<stmt> checks;
      const std::vector<dim_expr> orig_dims = make_node_dims(n, /*physical=*/false);
      for (std::size_t d = 0; d < std::min(orig_dims.size(), n.req_bounds_at_store.size()); ++d) {
        if (is_zero(orig_dims[d].stride)) continue;
        const interval_expr& req_d = n.req_bounds_at_store[d];
        auto rmin_c = as_constant(req_d.min);
        auto rmax_c = as_constant(req_d.max);
        if (rmin_c && rmax_c && *rmax_c < *rmin_c) continue;
        auto omin_c = as_constant(orig_dims[d].min());
        auto omax_c = as_constant(orig_dims[d].max());
        const bool min_trivial =
            match(orig_dims[d].min(), req_d.min) || (omin_c && rmin_c && *omin_c <= *rmin_c);
        const bool max_trivial =
            match(orig_dims[d].max(), req_d.max) || (omax_c && rmax_c && *omax_c >= *rmax_c);
        if (min_trivial && max_trivial) continue;
        expr skip = orig_dims[d].is_broadcast() || req_d.max < req_d.min;
        if (!min_trivial) checks.push_back(check::make(skip || orig_dims[d].min() <= req_d.min));
        if (!max_trivial) checks.push_back(check::make(skip || orig_dims[d].max() >= req_d.max));
      }
      if (!checks.empty()) {
        body = block::make(std::move(checks), std::move(body));
      }
    }

    return {std::move(body), s.start, s.end};
  }

  // Lay out all buffer declarations (allocations and alias views) owned by scope `here` into a balanced
  // ~O(log N)-depth tree, ensuring every alias parent wraps its same-scope children.
  statement_with_range lay_out_declarations(loop_ref here, std::vector<statement_with_range> results) {
    if (results.empty()) return {};

    auto merge_results = [](std::vector<statement_with_range>& rs) -> statement_with_range {
      if (rs.size() == 1) return std::move(rs.front());
      const int start = rs.front().start;
      const int end = rs.back().end;
      std::vector<stmt> stmts;
      stmts.reserve(rs.size());
      for (auto& r : rs) {
        stmts.push_back(std::move(r.body));
      }
      return {block::make(std::move(stmts)), start, end};
    };

    const std::vector<var>& owned = scope_owned_syms_[here.index()];
    if (owned.empty()) {
      return merge_results(results);
    }

    // Map each owned symbol to its local index [0, owned.size()) for O(1) flat tracking.
    ref_symbol_map<int> sym_to_idx;
    std::vector<int> unplaced_children(owned.size(), 0);
    std::vector<uint8_t> is_remaining(owned.size(), 1);
    std::size_t remaining_count = owned.size();
    for (std::size_t i = 0; i < owned.size(); ++i) {
      sym_to_idx[owned[i]] = static_cast<int>(i);
      const buffer_node& n = *nodes_[owned[i]];
      int cnt = 0;
      for (var c : n.children) {
        if (nodes_[c]->store_at == here) ++cnt;
      }
      unplaced_children[i] = cnt;
    }

    auto candidate_less = [&](int ia, int ib) {
      var a = owned[ia];
      var b = owned[ib];
      const buffer_node& na = *nodes_[a];
      const buffer_node& nb = *nodes_[b];
      const int len_a = na.tree_end - na.tree_start;
      const int len_b = nb.tree_end - nb.tree_start;
      if (len_a != len_b) return len_a < len_b;
      if (na.tree_start != nb.tree_start) return na.tree_start < nb.tree_start;
      if (na.alias_depth != nb.alias_depth) return na.alias_depth > nb.alias_depth;
      return a < b;
    };

    std::vector<int> ready;
    ready.reserve(owned.size());
    while (remaining_count > 0) {
      ready.clear();
      for (std::size_t i = 0; i < owned.size(); ++i) {
        if (is_remaining[i] && unplaced_children[i] == 0) {
          ready.push_back(static_cast<int>(i));
        }
      }
      if (ready.empty()) break;
      std::sort(ready.begin(), ready.end(), candidate_less);

      std::vector<statement_with_range> new_results;
      new_results.reserve(results.size());
      bool placed_any = false;
      std::size_t r_idx = 0;

      for (std::size_t i = 0; i < ready.size() && r_idx < results.size();) {
        const int oidx = ready[i];
        var sym = owned[oidx];
        const buffer_node& n = *nodes_[sym];

        // Skip blocks strictly before this buffer's lifetime.
        while (r_idx < results.size() && results[r_idx].end < n.tree_start) {
          new_results.push_back(std::move(results[r_idx++]));
        }

        int new_min = std::numeric_limits<int>::max();
        int new_max = std::numeric_limits<int>::min();
        std::vector<stmt> new_block;
        while (r_idx < results.size() && results[r_idx].start <= n.tree_end && n.tree_start <= results[r_idx].end) {
          new_min = std::min(new_min, results[r_idx].start);
          new_max = std::max(new_max, results[r_idx].end);
          new_block.push_back(std::move(results[r_idx].body));
          ++r_idx;
        }

        if (!new_block.empty()) {
          statement_with_range wrapped = {block::make(std::move(new_block)), new_min, new_max};
          wrapped = emit_buffer_decl(sym, std::move(wrapped));
          new_results.push_back(std::move(wrapped));
          is_remaining[oidx] = 0;
          --remaining_count;
          if (n.parent.defined() && nodes_[n.parent]->store_at == here) {
            if (const auto& pidx = sym_to_idx[n.parent]) {
              --unplaced_children[*pidx];
            }
          }
          placed_any = true;
        }

        ++i;
        while (i < ready.size() && nodes_[owned[ready[i]]]->tree_start <= new_max) {
          ++i;
        }
      }

      while (r_idx < results.size()) {
        new_results.push_back(std::move(results[r_idx++]));
      }
      results = std::move(new_results);

      if (!placed_any) break;
    }

    statement_with_range result = merge_results(results);

    // Wrap any remaining declarations in decreasing alias_depth order (children before parents).
    if (remaining_count > 0) {
      std::vector<var> rest;
      rest.reserve(remaining_count);
      for (std::size_t i = 0; i < owned.size(); ++i) {
        if (is_remaining[i]) rest.push_back(owned[i]);
      }
      std::sort(rest.begin(), rest.end(), [&](var a, var b) {
        const buffer_node& na = *nodes_[a];
        const buffer_node& nb = *nodes_[b];
        if (na.alias_depth != nb.alias_depth) return na.alias_depth > nb.alias_depth;
        return a < b;
      });
      for (var sym : rest) {
        result = emit_buffer_decl(sym, std::move(result));
      }
    }

    return result;
  }

  stmt add_crop(stmt body, var sym, const box_expr& bounds, const std::vector<int>& changed_dims) {
    if (changed_dims.size() > 1) {
      std::vector<interval_expr> needed(bounds.size(), {expr(), expr()});
      for (int d : changed_dims) {
        needed[d] = bounds[d];
      }
      return crop_buffer::make(sym, sym, std::move(needed), std::move(body));
    } else if (changed_dims.size() == 1) {
      int d = changed_dims[0];
      return crop_dim::make(sym, sym, d, bounds[d], std::move(body));
    }
    return body;
  }

  // Emit per-iteration crops for buffers stored strictly outside `here` whose producer runs inside `here`.
  stmt emit_loop_crops(loop_ref here, stmt body) {
    const scope_info& si = scopes_[here.index()];
    const loop_ref parent = loops_[here].parent;
    const auto& crops = loop_crops_[here.index()];

    for (auto it = loop_funcs_[here.index()].rbegin(); it != loop_funcs_[here.index()].rend(); ++it) {
      const func* f = *it;
      if (is_eliminated_copy_func(f)) continue;
      for (const func::output& o : f->outputs()) {
        var sym = o.sym();
        if (output_syms_.count(sym)) continue;
        const buffer_node& n = *nodes_[sym];
        if (!loops_.is_ancestor(n.store_at, parent)) continue;
        auto bit = si.bounds.find(sym);
        if (bit == si.bounds.end()) continue;

        const box_expr& cur_b = bit->second;
        const box_expr& par_b = get_bounds(parent, sym);
        std::vector<int> changed_dims;
        for (int d = 0; d < static_cast<int>(cur_b.size()); ++d) {
          // Skip dims already cropped by `crops` (emitted right below as the loop's own tile crops).
          if (std::find(crops.begin(), crops.end(), std::make_pair(sym, d)) != crops.end()) continue;
          if (d >= static_cast<int>(par_b.size()) || !match(cur_b[d], par_b[d])) {
            changed_dims.push_back(d);
          }
        }
        body = add_crop(std::move(body), sym, cur_b, changed_dims);
      }
    }
    return body;
  }

  stmt emit_synchronization_buffers(const scope_info& si, stmt loop_stmt) {
    if (si.data_parallel || si.sync_stages <= 1) return loop_stmt;

    const int stage_count = si.sync_stages;
    interval_expr sem_bounds = {0, stage_count - 1};
    index_t sem_size = sizeof(index_t);
    call_stmt::attributes init_sems_attrs;
    init_sems_attrs.name = "init_semaphores";
    stmt init_sems = call_stmt::make(
        [stage_count](const call_stmt* s, eval_context& ctx) -> index_t {
          const buffer<index_t>& sems = *ctx.lookup_buffer<index_t>(s->outputs[0]);
          assert(sems.rank == 2);
          assert(sems.dim(0).min() == 0);
          assert(sems.dim(0).extent() == stage_count);
          memset(sems.base(), 0, sems.size_bytes());
          assert(sems.dim(0).stride() == sizeof(index_t));
          std::fill_n(&sems(0, sems.dim(1).min()), stage_count, 1);
          return 0;
        },
        span<var>{}, span<var>{&si.semaphores, 1}, {}, std::move(init_sems_attrs));

    expr sem_fold_factor = stage_count;
    std::vector<dim_expr> sem_dims = {
        {sem_bounds, sem_size},
        {{floor_div(si.loop_bounds.min, si.step) - 1, floor_div(si.loop_bounds.max, si.step)},
         sem_size * sem_bounds.extent(), sem_fold_factor},
    };
    return allocate::make(
        si.semaphores, memory_type::stack, sem_size, std::move(sem_dims),
        block::make({std::move(init_sems), std::move(loop_stmt)}));
  }

  statement_with_range make_loop(loop_ref here) {
    const scope_info& si = scopes_[here.index()];
    if (si.items.empty()) return {};

    std::vector<statement_with_range> results;
    results.reserve(si.items.size());
    for (std::size_t idx = 0; idx < si.items.size(); ++idx) {
      const scope_item& item = si.items[idx];
      statement_with_range r = item.direct_func ? emit_func(item.direct_func) : make_loop(item.child_loop);
      if (!here.is_root() && !si.data_parallel && si.sync_stages > 1 && si.item_stage[idx] >= 0) {
        const int stage = si.item_stage[idx];
        r.body = block::make({
            check::make(semaphore_wait(buffer_at(si.semaphores, stage, floor_div(expr(si.loop_var), si.step) - 1))),
            std::move(r.body),
            check::make(semaphore_signal(buffer_at(si.semaphores, stage, floor_div(expr(si.loop_var), si.step)))),
        });
      }
      results.push_back(std::move(r));
    }

    statement_with_range body = lay_out_declarations(here, std::move(results));
    if (here.is_root()) return body;

    body.body = emit_loop_crops(here, std::move(body.body));

    // Crop `here`'s tiled dimensions to `[loop_var, loop_var + step - 1]` and wrap in `loop`.
    interval_expr tile = slinky::bounds(expr(si.loop_var), simplify(expr(si.loop_var) + si.step - 1));
    for (const auto& [buf, dim] : loop_crops_[here.index()]) {
      body.body = crop_dim::make(buf, buf, dim, tile, std::move(body.body));
    }
    body.body = loop::make(si.loop_var, si.effective_max_workers, si.loop_bounds, si.step, std::move(body.body));
    body.body = emit_synchronization_buffers(si, std::move(body.body));

    if (si.orig_min_var.defined()) {
      body.body = let_stmt::make(si.orig_min_var, si.orig_loop_bounds.min, std::move(body.body));
    }
    return body;
  }

  stmt add_input_checks(stmt body) {
    std::vector<stmt> checks;
    for (const auto& [sym, b] : input_syms_) {
      const std::optional<box_expr>& bounds = root_req_bounds_[sym];
      if (!bounds) continue;
      for (int d = 0; d < static_cast<int>(bounds->size()); ++d) {
        if ((*bounds)[d].min.defined()) {
          checks.push_back(check::make(b->dim(d).min() <= (*bounds)[d].min));
        }
        if ((*bounds)[d].max.defined()) {
          checks.push_back(check::make(b->dim(d).max() >= (*bounds)[d].max));
        }
      }
    }
    return block::make(std::move(checks), std::move(body));
  }

  stmt define_constants(stmt body) {
    if (constants_.empty()) return body;
    std::vector<std::pair<var, expr>> const_lets;
    const_lets.reserve(constants_.size());
    for (const auto& [sym, b] : constants_) {
      const_lets.push_back({sym, constant_buffer::make(b->constant())});
    }
    return let_stmt::make(std::move(const_lets), std::move(body));
  }

public:
  pipeline_builder(node_context& ctx, const std::vector<buffer_expr_ptr>& inputs,
      const std::vector<buffer_expr_ptr>& outputs, const std::vector<std::pair<var, expr>>& lets,
      bool no_alias_buffers, const loop_nest* loops = nullptr)
      : ctx(ctx), sanitizer_(ctx), no_alias_buffers_(no_alias_buffers) {
    topological_sort(outputs, order_, deps_);

    sanitizer_.external.reserve(outputs.size() + inputs.size());
    for (const auto& i : outputs) {
      output_syms_[i->sym()] = i;
      sanitizer_.external.push_back(i->sym());
    }
    for (const buffer_expr_ptr& i : inputs) {
      input_syms_[i->sym()] = i;
      sanitizer_.external.push_back(i->sym());
    }
    std::sort(sanitizer_.external.begin(), sanitizer_.external.end());

    if (loops != nullptr) {
      assert(std::all_of(order_.begin(), order_.end(), [](const func* f) {
        return f->loops().empty() && !f->compute_at() &&
               std::all_of(f->outputs().begin(), f->outputs().end(),
                           [](const func::output& o) { return !o.buffer->store_at(); });
      }));
      loops_ = *loops;
    } else {
      loops_ = build_loop_nest_from_funcs();
    }
    resolve_loop_nest();
    analyze_scopes(lets);
    init_buffer_nodes();
    alias_copies_dag();
    finalize_alias_metadata();
  }

  const std::vector<var>& external_symbols() const { return sanitizer_.external; }
  bool has_semaphores() const { return has_semaphores_; }

  stmt build() {
    stmt result = make_loop(loops_.root()).body;
    result = add_input_checks(std::move(result));
    result = define_constants(std::move(result));
    result = sanitizer_.define_replacements(std::move(result));
    return result;
  }
};

void check_buffer(const buffer_expr_ptr& b, std::vector<stmt>& checks) {
  int rank = static_cast<int>(b->rank());
  checks.push_back(check::make(expr(b->sym()) != 0));
  checks.push_back(check::make(buffer_rank(b->sym()) == rank));
  checks.push_back(check::make(validate_buffer(b->sym())));
}

void check_buffer_constraints(const buffer_expr_ptr& b, bool output, std::vector<stmt>& checks) {
  int rank = static_cast<int>(b->rank());
  checks.push_back(check::make(buffer_elem_size(b->sym()) == b->elem_size()));
  for (int d = 0; d < rank; ++d) {
    expr fold_factor = buffer_fold_factor(b->sym(), d);
    checks.push_back(check::make(b->dim(d).min() == buffer_min(b->sym(), d)));
    checks.push_back(check::make(b->dim(d).max() == buffer_max(b->sym(), d)));
    checks.push_back(check::make(or_else(b->dim(d).extent() == 1, b->dim(d).stride == buffer_stride(b->sym(), d))));
    checks.push_back(check::make(or_else(b->dim(d).extent() == 1, b->dim(d).fold_factor == fold_factor)));
    if (output) {
      checks.push_back(check::make(or_else(fold_factor <= 0, b->dim(d).extent() <= fold_factor)));
    }
  }
}

bool is_verbose() {
  auto* s = std::getenv("SLINKY_VERBOSE");
  return (s && std::atoi(s) == 1);
}

class check_remover : public stmt_mutator {
public:
  template <typename T>
  void mutate_body(const T* op) {
    stmt body = mutate(op->body);
    if (!body.defined()) {
      set_result(stmt());
    } else if (body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(clone_with(op, std::move(body)));
    }
  }

  void visit(const check* op) override { set_result(has_side_effects(op->condition) ? stmt(op) : stmt()); }
  void visit(const let_stmt* op) override {
    stmt body = mutate(op->body);
    if (!body.defined()) {
      bool any_side_effects = false;
      for (const auto& [sym, val] : op->lets) {
        if (has_side_effects(val)) {
          any_side_effects = true;
          break;
        }
      }
      set_result(any_side_effects ? clone_with(op, check::make(expr(1))) : stmt());
    } else if (body.same_as(op->body)) {
      set_result(op);
    } else {
      set_result(clone_with(op, std::move(body)));
    }
  }
  void visit(const loop* op) override { mutate_body(op); }
  void visit(const allocate* op) override { mutate_body(op); }
  void visit(const make_buffer* op) override { mutate_body(op); }
  void visit(const clone_buffer* op) override { mutate_body(op); }
  void visit(const crop_buffer* op) override { mutate_body(op); }
  void visit(const crop_dim* op) override { mutate_body(op); }
  void visit(const slice_buffer* op) override { mutate_body(op); }
  void visit(const slice_dim* op) override { mutate_body(op); }
  void visit(const transpose* op) override { mutate_body(op); }
  void visit(const async* op) override {
    stmt task = mutate(op->task);
    stmt body = mutate(op->body);
    if (!task.defined()) {
      if (!body.defined()) {
        set_result(stmt());
      } else if (op->sym.defined()) {
        set_result(let_stmt::make(op->sym, expr(0), std::move(body)));
      } else {
        set_result(std::move(body));
      }
    } else if (!body.defined()) {
      set_result(std::move(task));
    } else if (body.same_as(op->body) && task.same_as(op->task)) {
      set_result(op);
    } else {
      set_result(async::make(op->sym, std::move(task), std::move(body)));
    }
  }
};

stmt remove_checks(const stmt& s) { return check_remover().mutate(s); }

// This function inserts calls to trace_begin and trace_end around calls and loops.
stmt inject_traces(const stmt& s, node_context& ctx) {
  class injector : public stmt_mutator {
  public:
    node_context& ctx;
    var token;
    var names_buf;
    std::vector<char> names;
    std::map<std::string, index_t> name_to_offset;

    injector(node_context& ctx) : ctx(ctx), token(ctx, "__trace_token"), names_buf(ctx, "__trace_names") {}

    // Returns a pointer to the names buffer for the argument.
    expr get_trace_arg(const std::string& arg) {
      // If we already have this name, use it. Otherwise, add it to the names buffer.
      auto i = name_to_offset.insert(std::pair<std::string, index_t>(arg, names.size()));
      if (i.second) {
        names.insert(names.end(), arg.begin(), arg.end());
        names.push_back(0);
      }
      expr args[] = {i.first->second};
      return buffer_at(names_buf, args);
    }

    expr get_trace_arg(const call_stmt* op) {
      if (!op->attrs->name.empty()) {
        return get_trace_arg(op->attrs->name);
      } else {
        return get_trace_arg("call");
      }
    }

    stmt add_trace(stmt s, expr trace_arg) {
      expr trace_begin = call::make(intrinsic::trace_begin, {trace_arg});
      expr trace_end = call::make(intrinsic::trace_end, {token});
      return let_stmt::make({{token, trace_begin}}, block::make({std::move(s), check::make(trace_end)}));
    }

    void visit(const call_stmt* op) override { set_result(add_trace(stmt(op), get_trace_arg(op))); }
    void visit(const loop* op) override {
      expr iter_name = get_trace_arg("loop " + ctx.name(op->sym) + " iteration");
      expr loop_name = get_trace_arg("loop " + ctx.name(op->sym));
      stmt body = add_trace(mutate(op->body), iter_name);
      stmt result = clone_with(op, std::move(body));
      set_result(add_trace(std::move(result), loop_name));
    }
    void visit(const async* op) override {
      expr task_name = get_trace_arg("task " + ctx.name(op->sym));
      stmt task = add_trace(mutate(op->task), task_name);
      set_result(async::make(op->sym, std::move(task), mutate(op->body)));
    }
  };

  injector m(ctx);
  stmt result = m.mutate(s);
  result = m.add_trace(result, m.get_trace_arg("pipeline"));
  buffer<char, 1> names_const_buf(m.names.data(), m.names.size());
  result = let_stmt::make(m.names_buf, constant_buffer::make(raw_buffer::make_copy(names_const_buf)), result);
  return result;
}

std::vector<var> vars(const std::vector<buffer_expr_ptr>& bufs) {
  std::vector<var> result;
  result.reserve(bufs.size());
  for (const buffer_expr_ptr& i : bufs) {
    result.push_back(i->sym());
  }
  return result;
}

pipeline build_pipeline_impl(node_context& ctx, std::vector<var> args,
                             const std::vector<buffer_expr_ptr>& inputs,
                             const std::vector<buffer_expr_ptr>& outputs,
                             std::vector<std::pair<var, expr>> lets,
                             const build_options& options,
                             const loop_nest* loops) {
  scoped_trace trace("build_pipeline");
  const node_context* old_context = set_default_print_context(&ctx);

  pipeline_builder builder(ctx, inputs, outputs, lets, options.no_alias_buffers, loops);

  stmt result = builder.build();

  std::vector<stmt> constraint_checks;
  for (const buffer_expr_ptr& i : inputs) {
    check_buffer_constraints(i, /*output=*/false, constraint_checks);
  }
  for (const buffer_expr_ptr& i : outputs) {
    check_buffer_constraints(i, /*output=*/true, constraint_checks);
  }
  result = block::make(std::move(constraint_checks), std::move(result));

  // Add user provided lets after checking buffers are non-null and of expected rank, but before checking constraints,
  // which may use these lets.
  result = let_stmt::make(std::move(lets), result);

  std::vector<stmt> buffer_checks;
  for (const buffer_expr_ptr& i : inputs) {
    check_buffer(i, buffer_checks);
  }
  for (const buffer_expr_ptr& i : outputs) {
    check_buffer(i, buffer_checks);
  }
  result = block::make(std::move(buffer_checks), std::move(result));

  // Try to reuse buffers in place for calls that support it.
  if (!options.no_alias_buffers) {
    result = alias_in_place(result, outputs);
  }

  // `evaluate` currently can't handle `copy_stmt`, so this is required.
  result = implement_copies(result, ctx);

  result = remove_pure_dims(result);

  // `implement_copies` and loop crops add shadowed declarations, remove them before simplifying.
  result = deshadow(result, builder.external_symbols(), ctx);

  result = lift_constants(result);

  if (builder.has_semaphores()) {
    result = cleanup_semaphores(result);
  }

  result = simplify(result);

  result = fuse_siblings(result);

  if (options.no_checks) {
    result = remove_checks(result);
  }

  result = insert_early_free(result);

  if (options.trace) {
    result = inject_traces(result, ctx);
  }

  // This pass adds closures around parallel loop bodies, any following passes need to maintain this closure.
  // The args, inputs, and outputs are bound by `pipeline::setup` even if they are unused, so we must not reuse them.
  std::vector<var> external_symbols(args.begin(), args.end());
  external_symbols.insert(external_symbols.end(), builder.external_symbols().begin(), builder.external_symbols().end());
  result = optimize_symbols(result, ctx, external_symbols);

  result = canonicalize_nodes(result);

  // This pass rewrites the nodes to be compact in memory, the stmt should not be modified after this.
  result = compact_nodes(result);

  if (is_verbose()) {
    std::cout << result << std::endl;
  }

  set_default_print_context(old_context);

  pipeline p;
  p.args = std::move(args);
  p.inputs = vars(inputs);
  p.outputs = vars(outputs);
  p.body = std::move(result);
  return p;
}

}  // namespace

pipeline build_pipeline(node_context& ctx, std::vector<var> args,
                        const std::vector<buffer_expr_ptr>& inputs,
                        const std::vector<buffer_expr_ptr>& outputs,
                        std::vector<std::pair<var, expr>> lets,
                        const build_options& options) {
  return build_pipeline_impl(ctx, std::move(args), inputs, outputs,
                             std::move(lets), options, nullptr);
}

pipeline build_pipeline(node_context& ctx,
                        const std::vector<buffer_expr_ptr>& inputs,
                        const std::vector<buffer_expr_ptr>& outputs,
                        const build_options& options) {
  return build_pipeline(ctx, {}, inputs, outputs, {}, options);
}

pipeline build_pipeline(node_context& ctx, std::vector<var> args,
                        const std::vector<buffer_expr_ptr>& inputs,
                        const std::vector<buffer_expr_ptr>& outputs,
                        const loop_nest& loops,
                        std::vector<std::pair<var, expr>> lets,
                        const build_options& options) {
  return build_pipeline_impl(ctx, std::move(args), inputs, outputs,
                             std::move(lets), options, &loops);
}

pipeline build_pipeline(node_context& ctx,
                        const std::vector<buffer_expr_ptr>& inputs,
                        const std::vector<buffer_expr_ptr>& outputs,
                        const loop_nest& loops, const build_options& options) {
  return build_pipeline(ctx, {}, inputs, outputs, loops, {}, options);
}

}  // namespace slinky
