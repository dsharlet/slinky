#ifndef SLINKY_RUNTIME_STMT_H
#define SLINKY_RUNTIME_STMT_H

#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "slinky/runtime/expr.h"

namespace slinky {

enum class stmt_node_type {
  call_stmt,
  copy_stmt,
  let_stmt,
  block,
  loop,
  allocate,
  make_buffer,
  clone_buffer,
  crop_buffer,
  crop_dim,
  slice_buffer,
  slice_dim,
  transpose,
  async,
  check,

  none,  // Putting this last avoids a subtraction when computing a jump table offset in `evaluate`.
};

enum class memory_type {
  // Automatically place small allocations on `eval_context::stack`, as determined by
  // `eval_config::auto_stack_threshold`.
  automatic,
  // Place allocations on `eval_context::stack`.
  stack,
  heap,
};

class stmt_visitor;

using base_stmt_node = base_node<stmt_node_type, stmt_visitor>;

class stmt;

// `stmt_ref` is a non-owning reference to a `base_stmt_node`.
class stmt_ref {
  const base_stmt_node* n_;

public:
  SLINKY_INLINE stmt_ref(const stmt_ref&) = default;
  SLINKY_INLINE stmt_ref(stmt_ref&&) = default;
  SLINKY_INLINE stmt_ref& operator=(const stmt_ref&) = default;
  SLINKY_INLINE stmt_ref& operator=(stmt_ref&&) = default;

  SLINKY_INLINE stmt_ref(const stmt& e);
  SLINKY_INLINE stmt_ref(const base_stmt_node* n) : n_(n) {}

  SLINKY_INLINE void accept(stmt_visitor* v) const {
    assert(defined());
    n_->accept(v);
  }

  SLINKY_INLINE bool defined() const { return n_ != nullptr; }
  SLINKY_INLINE stmt_node_type type() const { return n_ ? n_->type : stmt_node_type::none; }
  SLINKY_INLINE const base_stmt_node* get() const { return n_; }

  template <typename T>
  SLINKY_INLINE const T* as() const {
    if (n_ && type() == T::static_type) {
      return static_cast<const T*>(&*n_);
    } else {
      return nullptr;
    }
  }
};

// `stmt` is an owner of a reference counted pointer to a `base_stmt_node`.
class stmt {
  ref_count<const base_stmt_node> n_;

public:
  SLINKY_INLINE stmt() = default;
  SLINKY_INLINE stmt(const stmt&) = default;
  SLINKY_INLINE stmt(stmt&&) = default;
  SLINKY_INLINE stmt(stmt_ref s) : n_(s.get()) {}
  SLINKY_INLINE explicit stmt(const base_stmt_node* n) : n_(n) {}

  SLINKY_INLINE stmt& operator=(const stmt&) = default;
  SLINKY_INLINE stmt& operator=(stmt&&) noexcept = default;

  SLINKY_INLINE void accept(stmt_visitor* v) const {
    assert(defined());
    n_->accept(v);
  }

  SLINKY_INLINE bool defined() const { return n_ != nullptr; }
  SLINKY_INLINE bool same_as(const stmt& other) const { return n_ == other.n_; }
  SLINKY_INLINE bool same_as(const base_stmt_node* other) const { return n_ == other; }
  SLINKY_INLINE stmt_node_type type() const { return n_ ? n_->type : stmt_node_type::none; }
  SLINKY_INLINE const base_stmt_node* get() const { return n_; }

  template <typename T>
  SLINKY_INLINE const T* as() const {
    if (n_ && type() == T::static_type) {
      return reinterpret_cast<const T*>(&*n_);
    } else {
      return nullptr;
    }
  }
};

SLINKY_INLINE stmt_ref::stmt_ref(const stmt& s) : n_(s.get()) {}

template <typename T>
class stmt_node : public base_stmt_node {
public:
  stmt_node() : base_stmt_node(T::static_type) {}
};

class eval_context;

// Call `target`.
class call_stmt : public stmt_node<call_stmt> {
public:
  // TODO: I think it would be cleaner to pass two spans for the input and output symbol lists here, but the overhead
  // might be significant.
  using callable = std::function<index_t(const call_stmt*, eval_context&)>;
  using symbol_list = std::vector<var>;

  struct attributes {
    // A bit mask where the bit `o * inputs.size() + i` being set to 1 indicates that the input `i` may be computed in
    // place with the output `o`.
    // TODO: This being a bitmask limits the number of inputs and outputs that can indicate `allow_in_place` is true...
    int allow_in_place = 0;

    // For each operand with effective rank `r = input_min_rank(i)` or
    // `output_min_rank(o)` (defaulting to `min_rank` when unset), dimensions
    // `< r` are operand-local non-batch dimensions and dimensions `>= r` are
    // "shift invariant" batch dimensions aligned across all participating
    // operands: for every `b >= 0`, dimension `r + b` of every participating
    // operand corresponds to the same batch dimension `b`. If batch dimension
    // `b` can be proved to be non-empty with extent 1 across all participating
    // operands, dimension `r + b` can be sliced off each participating operand
    // simultaneously without changing the semantics of the computation.
    //
    // `input_min_ranks` and `output_min_ranks` allow operands with different
    // numbers of leading non-batch dimensions (e.g. matrix multiplication or
    // reductions) to still participate in batch slicing; setting an entry to
    // `std::numeric_limits<int>::max()` marks that operand as non-participating
    // (never sliced).
    int min_rank = std::numeric_limits<int>::max();
    std::vector<int> input_min_ranks;
    std::vector<int> output_min_ranks;

    int input_min_rank(std::size_t i) const { return i < input_min_ranks.size() ? input_min_ranks[i] : min_rank; }
    int output_min_rank(std::size_t o) const { return o < output_min_ranks.size() ? output_min_ranks[o] : min_rank; }
    bool has_min_rank() const {
      if (min_rank != std::numeric_limits<int>::max()) return true;
      for (int r : output_min_ranks) {
        if (r != std::numeric_limits<int>::max()) return true;
      }
      return false;
    }

    // A name for the callable. This is only a tag that is passed through slinky and used for printing, it doesn't
    // affect any slinky logic, *except* for if this is named `memcpy`, slinky assumes that the implementation of this
    // callback is:
    // assert(inputs[0]->size_bytes() == outputs[0]->size_bytes());
    // memcpy(outputs[0]->base(), inputs[0]->base(), outputs[0]->size_bytes());
    std::string name;
  };

  callable target;
  // These are not actually used during evaluation. They are only here for analyzing the IR, so we can know what will be
  // accessed (and how) by the callable.
  span<var> inputs;
  span<var> outputs;
  span<expr> scalars;
  std::unique_ptr<attributes> attrs;

  call_stmt() = default;
  call_stmt(const call_stmt& other);
  ~call_stmt();

  void accept(stmt_visitor* v) const override;

  static stmt make(callable target, span<var> inputs, span<var> outputs, std::vector<expr> scalars, attributes attrs);

  static constexpr stmt_node_type static_type = stmt_node_type::call_stmt;
};

class copy_stmt : public stmt_node<copy_stmt> {
public:
  using callable = std::function<void(const raw_buffer&, const raw_buffer&, const raw_buffer& pad)>;

  var src;
  span<expr> src_x;
  var dst;
  span<var> dst_x;
  // If defined, the copy will be padded with the values from this buffer when `src` is out of bounds of `dst`.
  var pad;

  // This function implements the copy operation. `slinky::copy` is always a suitable implementation of this.
  // The implementation must only perform a copy and no other operations.
  callable impl;

  ~copy_stmt();

  void accept(stmt_visitor* v) const override;

  static stmt make(callable impl, var src, std::vector<expr> src_x, var dst, std::vector<var> dst_x, var pad);
  static stmt make(callable impl, var src, std::vector<expr> src_x, var dst, span<var> dst_x, var pad);

  static constexpr stmt_node_type static_type = stmt_node_type::copy_stmt;
};

// Allows lifting a list of common subexpressions (specified by var/stmt pairs)
// out of another stmt.
class let_stmt : public stmt_node<let_stmt> {
public:
  // Conceptually, these are evaluated and placed on the stack in order, i.e. lets later in this
  // list can use the values defined by earlier lets in the list.
  span<std::pair<var, expr>> lets;
  stmt body;

  ~let_stmt();

  // If this is true, then the body does not access any symbols outside of those defined by `lets`.
  // The values of every let must be a `variable` expression.
  bool is_closure;

  // If true, all let values are either `constant` or `constant_buffer` exprs.
  bool is_constant;

  // The maximum symbol id that `evaluate` may assign while evaluating this node, or -1 if it is unknown.
  // Any symbol `x` evaluated by `evaluate` must be contained in a `let_stmt` with `max_symbol_id > x`.
  int max_symbol_id = -1;

  void accept(stmt_visitor* v) const override;

  static stmt make(std::vector<std::pair<var, expr>> lets, stmt body, bool is_closure = false, int max_symbol_id = -1);
  static stmt make(span<std::pair<var, expr>> lets, stmt body, bool is_closure = false, int max_symbol_id = -1);

  static stmt make(var sym, expr value, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::let_stmt;
};

class block : public stmt_node<block> {
public:
  span<stmt> stmts;

  ~block();

  void accept(stmt_visitor* v) const override;

  // Create a single block to contain all of the `stmts`.
  // Nested block statements are flattened, and undef stmts are removed.
  // Note that this may not produce a block at all if `stmts` contains < 2 items.
  static stmt make(std::vector<stmt> stmts);
  static stmt make(stmt a, stmt b);

  // Convenience for the not-uncommon case that we have a vector of stmts
  // (eg checks) followed by a result.
  static stmt make(std::vector<stmt> stmts, stmt tail_stmt);

  static constexpr stmt_node_type static_type = stmt_node_type::block;
};

// Runs `body` for each value i in the interval `bounds` with `sym` set to i.
class loop : public stmt_node<loop> {
public:
  var sym;
  expr max_workers;
  interval_expr bounds;
  expr step;
  stmt body;

  static constexpr int serial = 1;
  static constexpr int parallel = std::numeric_limits<int>::max();

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, expr max_workers, interval_expr bounds, expr step, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::loop;
};

// Enqueues `task` to run in parallel, storing the task handle in `sym`, which can be waited on using `wait_for`.
// `body` then runs, and after it is complete, waits for `task` to complete.
class async : public stmt_node<async> {
public:
  var sym;
  stmt task;
  stmt body;

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, stmt task, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::async;
};

// Allocates memory and creates a buffer pointing to that memory. When control flow exits `body`, the buffer is freed.
// `sym` refers to a pointer to a `raw_buffer` object, the fields are initialized by the corresponding expressions in
// this node (`rank` is the size of `dims`).
class allocate : public stmt_node<allocate> {
public:
  var sym;
  memory_type storage;
  expr elem_size;
  span<dim_expr> dims;
  stmt body;

  ~allocate();

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, memory_type storage, expr elem_size, std::vector<dim_expr> dims, stmt body);
  static stmt make(var sym, memory_type storage, expr elem_size, span<dim_expr> dims, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::allocate;
};

// Make a `raw_buffer` object around an existing pointer `base` with fields corresponding to the expressions in this
// node (`rank` is the size of `dims`).
class make_buffer : public stmt_node<make_buffer> {
public:
  var sym;
  expr base;
  expr elem_size;
  span<dim_expr> dims;
  stmt body;

  ~make_buffer();

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, expr base, expr elem_size, std::vector<dim_expr> dims, stmt body);
  static stmt make(var sym, expr base, expr elem_size, span<dim_expr> dims, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::make_buffer;
};

// Makes a clone of an existing buffer.
class clone_buffer : public stmt_node<clone_buffer> {
public:
  var sym;
  var src;
  stmt body;

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, var src, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::clone_buffer;
};

// Makes a new buffer `sym` that is a cropped view of the buffer `src` to `bounds`. If the expressions in `bounds` are
// undefined, they default to their original values in the existing buffer. The rank of the buffer is unchanged. If the
// size of `bounds` is less than the rank, the missing values are considered undefined.
class crop_buffer : public stmt_node<crop_buffer> {
public:
  var sym;
  var src;
  span<interval_expr> bounds;
  stmt body;

  ~crop_buffer();

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, var src, std::vector<interval_expr> bounds, stmt body);
  static stmt make(var sym, var src, span<interval_expr> bounds, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::crop_buffer;
};

// Similar to `crop_buffer`, but only crops the dimension `dim`.
class crop_dim : public stmt_node<crop_dim> {
public:
  var sym;
  var src;
  int dim;
  interval_expr bounds;
  stmt body;

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, var src, int dim, interval_expr bounds, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::crop_dim;
};

// Makes a new buffer `sym` that is a sliced view of the buffer `src` at the coordinate `at`. The `at` expressions can
// be undefined, indicating that the corresponding dimension is preserved in the sliced buffer. The sliced buffer will
// have `rank` equal to the rank of the existing buffer, less the number of sliced dimensions. If `at` is smaller than
// the rank of the buffer, the missing values are considered undefined.
class slice_buffer : public stmt_node<slice_buffer> {
public:
  var sym;
  var src;
  span<expr> at;
  stmt body;

  ~slice_buffer();

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, var src, std::vector<expr> at, stmt body);
  static stmt make(var sym, var src, span<expr> at, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::slice_buffer;
};

// Similar to `slice_buffer`, but only slices one dimension `dim`. The rank of the result is one less than the original
// buffer.
class slice_dim : public stmt_node<slice_dim> {
public:
  var sym;
  var src;
  int dim;
  expr at;
  stmt body;

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, var src, int dim, expr at, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::slice_dim;
};

// Make a new buffer `sym` that is a copy of the `dims` dimensions of `src`.
class transpose : public stmt_node<transpose> {
public:
  // TODO: We might want a placeholder dim index that indicates any un-selected dims appear there.

  var sym;
  var src;
  span<int> dims;
  stmt body;

  ~transpose();

  static constexpr int new_dim = max_rank;

  static bool is_truncate(span<int> dims);
  bool is_truncate() const;

  void accept(stmt_visitor* v) const override;

  static stmt make(var sym, var src, std::vector<int> dims, stmt body);
  static stmt make(var sym, var src, span<int> dims, stmt body);
  static stmt make_truncate(var sym, var src, int rank, stmt body);

  static constexpr stmt_node_type static_type = stmt_node_type::transpose;
};

// Basically an assert.
class check : public stmt_node<check> {
public:
  expr condition;

  void accept(stmt_visitor* v) const override;

  static stmt make(expr condition);

  static constexpr stmt_node_type static_type = stmt_node_type::check;
};

SLINKY_INLINE const let_stmt* is_closure(const stmt& s) {
  const let_stmt* let = s.as<let_stmt>();
  return let && let->is_closure ? let : nullptr;
}

class stmt_visitor {
public:
  virtual ~stmt_visitor() = default;

  virtual void visit(const let_stmt*) = 0;
  virtual void visit(const block*) = 0;
  virtual void visit(const loop*) = 0;
  virtual void visit(const call_stmt*) = 0;
  virtual void visit(const copy_stmt*) = 0;
  virtual void visit(const allocate*) = 0;
  virtual void visit(const make_buffer*) = 0;
  virtual void visit(const clone_buffer*) = 0;
  virtual void visit(const crop_buffer*) = 0;
  virtual void visit(const crop_dim*) = 0;
  virtual void visit(const slice_buffer*) = 0;
  virtual void visit(const slice_dim*) = 0;
  virtual void visit(const transpose*) = 0;
  virtual void visit(const async*) = 0;
  virtual void visit(const check*) = 0;
};

class recursive_node_visitor : public expr_visitor, public stmt_visitor {
public:
  void visit(const variable*) override;
  void visit(const constant*) override;
  void visit(const constant_buffer*) override;
  void visit(const let* op) override;

  void visit(const add* op) override;
  void visit(const sub* op) override;
  void visit(const mul* op) override;
  void visit(const div* op) override;
  void visit(const mod* op) override;
  void visit(const class min* op) override;
  void visit(const class max* op) override;
  void visit(const equal* op) override;
  void visit(const not_equal* op) override;
  void visit(const less* op) override;
  void visit(const less_equal* op) override;
  void visit(const logical_and* op) override;
  void visit(const logical_or* op) override;
  void visit(const logical_not* op) override;
  void visit(const class select* op) override;
  void visit(const call* op) override;

  void visit(const let_stmt* op) override;
  void visit(const block* op) override;
  void visit(const loop* op) override;
  void visit(const call_stmt* op) override;
  void visit(const copy_stmt* op) override;
  void visit(const allocate* op) override;
  void visit(const make_buffer* op) override;
  void visit(const clone_buffer* op) override;
  void visit(const crop_buffer* op) override;
  void visit(const crop_dim* op) override;
  void visit(const slice_buffer* op) override;
  void visit(const slice_dim* op) override;
  void visit(const transpose* op) override;
  void visit(const async* op) override;
  void visit(const check* op) override;
};

inline void let_stmt::accept(stmt_visitor* v) const { v->visit(this); }
inline void block::accept(stmt_visitor* v) const { v->visit(this); }
inline void loop::accept(stmt_visitor* v) const { v->visit(this); }
inline void call_stmt::accept(stmt_visitor* v) const { v->visit(this); }
inline void copy_stmt::accept(stmt_visitor* v) const { v->visit(this); }
inline void allocate::accept(stmt_visitor* v) const { v->visit(this); }
inline void make_buffer::accept(stmt_visitor* v) const { v->visit(this); }
inline void clone_buffer::accept(stmt_visitor* v) const { v->visit(this); }
inline void crop_buffer::accept(stmt_visitor* v) const { v->visit(this); }
inline void crop_dim::accept(stmt_visitor* v) const { v->visit(this); }
inline void slice_buffer::accept(stmt_visitor* v) const { v->visit(this); }
inline void slice_dim::accept(stmt_visitor* v) const { v->visit(this); }
inline void transpose::accept(stmt_visitor* v) const { v->visit(this); }
inline void async::accept(stmt_visitor* v) const { v->visit(this); }
inline void check::accept(stmt_visitor* v) const { v->visit(this); }

}  // namespace slinky

#endif  // SLINKY_RUNTIME_STMT_H
