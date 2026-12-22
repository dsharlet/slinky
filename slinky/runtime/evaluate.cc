#include "slinky/runtime/evaluate.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>

#include "slinky/base/arithmetic.h"
#include "slinky/base/function_ref.h"
#include "slinky/base/ref_count.h"
#include "slinky/base/span.h"
#include "slinky/base/thread_pool.h"
#include "slinky/base/util.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/depends_on.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/print.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

void dump_context_for_expr(
    std::ostream& s, const eval_context& ctx, const expr& deps_of, const node_context* symbols = nullptr) {
  for (std::size_t i = 0; i < ctx.size(); ++i) {
    std::string sym = symbols ? symbols->name(var(i)) : to_string(var(i));
    auto deps = depends_on(deps_of, var(i));
    if (!deps_of.defined() || deps.var) {
      s << "  " << sym << " = " << ctx.lookup(var(i)) << std::endl;
    } else if (!deps_of.defined() || deps.buffer_dims || deps.buffer_bounds) {
      const raw_buffer* buf = ctx.lookup_buffer(var(i));
      if (buf) {
        s << "  " << sym << " = " << *buf << std::endl;
      } else {
        s << "  " << sym << " = <null buffer>" << std::endl;
      }
    }
  }
}

eval_context::eval_context() {
  static eval_config default_config;
  config = &default_config;
}

namespace {

struct interval {
  index_t min, max;
};

struct allocated_buffer : public raw_buffer {
  void* allocation;
  // The size of `allocation` in bytes.
  std::size_t size;
};

// Provide memory for `buffer`, of `size` bytes aligned to `config->base_alignment`: a reused block from the
// context's pool when one fits, a fresh block from `config->allocate` otherwise.
void allocate_buffer(allocated_buffer& buffer, std::size_t size, eval_context& ctx) {
  const eval_config& config = *ctx.config;
  memory_pool::block block;
  if (config.use_memory_pool) {
    block = ctx.pool.allocate(size, config.base_alignment);
  }
  if (!block.ptr) {
    // The pool couldn't serve this request; release the blocks it no longer considers worth retaining.
    for (memory_pool::block b = ctx.pool.evict_stale(); b.ptr; b = ctx.pool.evict_stale()) {
      config.free(b.ptr, b.size);
    }
    block = {config.allocate(size, config.base_alignment), size};
  }
  buffer.allocation = block.ptr;
  buffer.base = block.ptr;
  buffer.size = block.size;
}

// A thread-local pool of heap-allocated buffers used as scratch stacks when `eval_context::stack` is unset or does not
// have enough remaining space for a stack allocation.
class stack_pool {
  memory_pool pool_;

public:
  ~stack_pool() {
    for (memory_pool::block b = pool_.evict_any(); b.ptr; b = pool_.evict_any()) {
      deallocate_bytes(b.ptr, b.size);
    }
  }

  memory_pool::block allocate(std::size_t size, std::size_t alignment) {
    alignment = std::max(alignment, alignof(std::max_align_t));
    memory_pool::block block = pool_.allocate(size, alignment);
    if (!block.ptr) {
      for (memory_pool::block b = pool_.evict_stale(); b.ptr; b = pool_.evict_stale()) {
        deallocate_bytes(b.ptr, b.size);
      }
      block = {allocate_bytes(size, alignment), size};
    }
    return block;
  }

  void free(memory_pool::block block) {
    if (block.ptr) {
      pool_.free(block.ptr, block.size);
    }
  }
};

stack_pool& thread_stack_pool() {
  thread_local stack_pool pool;
  return pool;
}

// Release the memory of `buffer`, allocated by `allocate_buffer`.
void free_buffer(allocated_buffer& buffer, eval_context& ctx) {
  if (!buffer.allocation) return;
  const eval_config& config = *ctx.config;
  if (config.use_memory_pool) {
    ctx.pool.free(buffer.allocation, buffer.size);
  } else {
    config.free(buffer.allocation, buffer.size);
  }
  buffer.allocation = nullptr;
}
SLINKY_INLINE const let_stmt* as_closure(stmt_ref s) {
  const let_stmt* l = s.as<let_stmt>();
  return l && l->is_closure ? l : nullptr;
}

SLINKY_INLINE index_t eval_variable(index_t value, buffer_field field, int d) {
  const raw_buffer* buf = reinterpret_cast<const raw_buffer*>(value);
  switch (field) {
  case buffer_field::none: return value;
  case buffer_field::rank: return buf->rank;
  case buffer_field::elem_size: return buf->elem_size;
  case buffer_field::min: return buf->dim(d).min();
  case buffer_field::max: return buf->dim(d).max();
  case buffer_field::stride: return buf->dim(d).stride();
  case buffer_field::fold_factor: return buf->dim(d).fold_factor();
  default: SLINKY_UNREACHABLE << "unkonwn var field " << to_string(field);
  }
}

// To maximize performance, we need to tightly control inlining behavior. `eval` functions are always inlined.
SLINKY_INLINE index_t eval(expr_ref e, eval_context& ctx);
SLINKY_INLINE index_t eval(const let* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const call* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const variable* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const constant* op, eval_context&);
SLINKY_INLINE index_t eval(const constant_buffer* op, eval_context&);
SLINKY_INLINE index_t eval(const add* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const sub* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const mul* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const div* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const mod* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const class min* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const class max* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const equal* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const not_equal* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const less* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const less_equal* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const logical_and* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const logical_or* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const logical_not* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const class select* op, eval_context& ctx);

SLINKY_INLINE index_t eval(stmt_ref op, eval_context& ctx);
SLINKY_INLINE index_t eval(const call_stmt* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const copy_stmt* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const let_stmt* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const block* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const loop* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const allocate* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const make_buffer* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const clone_buffer* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const crop_buffer* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const crop_dim* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const slice_buffer* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const slice_dim* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const transpose* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const async* op, eval_context& ctx);
SLINKY_INLINE index_t eval(const check* op, eval_context& ctx);

// These helpers dispatch an unknown type `expr` or `stmt` to the appropriate `eval` function.
SLINKY_NO_INLINE index_t eval_non_inlined(expr_ref e, eval_context& ctx);
SLINKY_NO_INLINE index_t eval_non_inlined(stmt_ref e, eval_context& ctx);

// If `e` is defined, evaluate it and return the result. Otherwise, return default `def`.
SLINKY_INLINE index_t eval(expr_ref e, index_t def, eval_context& ctx) {
  if (e.defined()) {
    return eval(e, ctx);
  } else {
    return def;
  }
}

// Assume `e` is defined, evaluate it and return the result, optimized assuming that this expression is a buffer field.
template <buffer_field Field>
SLINKY_INLINE index_t eval_field(expr_ref e, eval_context& ctx) {
  switch (e.type()) {
  case expr_node_type::constant: return static_cast<const constant*>(e.get())->value;
  case expr_node_type::variable: {
    const variable* op = static_cast<const variable*>(e.get());
    index_t value = ctx.lookup(op->sym);
    if (op->field == buffer_field::none) return value;
    if (op->field == Field) return eval_variable(value, Field, op->dim);
    break;
  }
  default: break;
  }
  return eval_non_inlined(e, ctx);
}

template <buffer_field Field>
SLINKY_INLINE index_t eval_field(expr_ref e, index_t def, eval_context& ctx) {
  return e.defined() ? eval_field<Field>(e, ctx) : def;
}

SLINKY_INLINE interval eval(const interval_expr& x, eval_context& ctx) {
  index_t min = eval_field<buffer_field::min>(x.min, ctx);
  if (x.is_point()) {
    return {min, min};
  } else {
    return {min, eval_field<buffer_field::max>(x.max, ctx)};
  }
}
SLINKY_INLINE interval eval(const interval_expr& x, interval def, eval_context& ctx) {
  if (x.is_point()) {
    index_t result = eval_field<buffer_field::min>(x.min, ctx);
    return {result, result};
  } else {
    return {eval_field<buffer_field::min>(x.min, def.min, ctx), eval_field<buffer_field::max>(x.max, def.max, ctx)};
  }
}

SLINKY_INLINE index_t eval_let_value(expr_ref e, eval_context& ctx) {
  // The simplifier should substitute constant and variable let values, so we don't bother with inlining them here.
  if (e.type() == expr_node_type::constant_buffer) {
    return reinterpret_cast<index_t>(static_cast<const constant_buffer*>(e.get())->value.get());
  }
  return eval_non_inlined(e, ctx);
}

SLINKY_INLINE void reserve_symbols(const let_stmt* op, eval_context& ctx) { ctx.reserve(op->max_symbol_id + 1); }
SLINKY_INLINE void reserve_symbols(const let* op, eval_context& ctx) {}

template <typename T>
SLINKY_NO_STACK_PROTECTOR SLINKY_INLINE index_t eval_let(const T* op, eval_context& ctx) {
  // This is a bit ugly but we really want to avoid heap allocations here.
  const size_t size = op->lets.size();
  index_t* old_values = SLINKY_ALLOCA(index_t, size);

  reserve_symbols(op, ctx);

  for (size_t i = 0; i < size; ++i) {
    const auto& let = op->lets[i];
    old_values[i] = ctx.set(let.first, eval_let_value(let.second, ctx));
  }
  index_t result = eval(op->body, ctx);
  for (size_t i = 0; i < size; ++i) {
    ctx.set(op->lets[i].first, old_values[i]);
  }
  return result;
}

SLINKY_INLINE index_t eval(const let* op, eval_context& ctx) { return eval_let(op, ctx); }

SLINKY_INLINE index_t eval(const variable* op, eval_context& ctx) {
  return eval_variable(ctx.lookup(op->sym), op->field, op->dim);
}

SLINKY_INLINE index_t eval(const constant* op, eval_context&) { return op->value; }
SLINKY_INLINE index_t eval(const constant_buffer* op, eval_context&) {
  return reinterpret_cast<index_t>(op->value.get());
}

template <typename T>
SLINKY_INLINE index_t eval_binary(const T* op, eval_context& ctx) {
  index_t a = eval(op->a, ctx);
  index_t b = eval(op->b, ctx);
  return make_binary<T>(a, b);
}

SLINKY_INLINE index_t eval(const add* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const sub* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const mul* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const div* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const mod* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const class min* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const class max* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const equal* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const not_equal* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const less* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const less_equal* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const logical_and* op, eval_context& ctx) { return eval_binary(op, ctx); }
SLINKY_INLINE index_t eval(const logical_or* op, eval_context& ctx) { return eval_binary(op, ctx); }

SLINKY_INLINE index_t eval(const logical_not* op, eval_context& ctx) { return eval(op->a, ctx) == 0; }

SLINKY_INLINE index_t eval(const class select* op, eval_context& ctx) {
  return eval(eval(op->condition, ctx) ? op->true_value : op->false_value, ctx);
}

SLINKY_NO_INLINE bool eval_short_circuit_op(const call* op, eval_context& ctx) {
  for (expr_ref i : op->args) {
    index_t x = eval(i, ctx);
    if (!x && op->intrinsic == intrinsic::and_then) {
      return false;
    } else if (x && op->intrinsic == intrinsic::or_else) {
      return true;
    }
  }
  return op->intrinsic == intrinsic::and_then;
}

SLINKY_NO_INLINE void* eval_buffer_at(const call* op, eval_context& ctx) {
  assert(op->args.size() >= 1);
  auto sym = as_variable(op->args[0]);
  assert(sym);
  const raw_buffer* buf = ctx.lookup_buffer(*sym);
  assert(buf);
  void* result = buf->base;
  if (!result) return nullptr;
  for (std::size_t d = 0; d < std::min(buf->rank, op->args.size() - 1); ++d) {
    if (op->args[d + 1].defined()) {
      index_t at = eval(op->args[d + 1], ctx);
      if (!buf->dims[d].contains(at)) return nullptr;
      result = offset_bytes_non_null(result, buf->dims[d].flat_offset_bytes(at));
    }
  }
  return result;
}

SLINKY_NO_INLINE index_t eval_semaphore_init(const call* op, eval_context& ctx) {
  assert(op->args.size() == 2);
  index_t* sem = reinterpret_cast<index_t*>(eval(op->args[0], ctx));
  index_t count = eval(op->args[1], 0, ctx);
  ctx.config->thread_pool->atomic_call([=]() { *sem = count; });
  return 1;
}

SLINKY_NO_STACK_PROTECTOR SLINKY_NO_INLINE index_t eval_semaphore_signal(const call* op, eval_context& ctx) {
  assert(op->args.size() % 2 == 0);
  std::size_t sem_count = op->args.size() / 2;
  index_t** sems = SLINKY_ALLOCA(index_t*, sem_count);
  index_t* counts = SLINKY_ALLOCA(index_t, sem_count);
  for (std::size_t i = 0; i < sem_count; ++i) {
    sems[i] = reinterpret_cast<index_t*>(eval(op->args[i * 2 + 0], ctx));
    counts[i] = eval(op->args[i * 2 + 1], 1, ctx);
  }
  ctx.config->thread_pool->atomic_call([=]() {
    for (std::size_t i = 0; i < sem_count; ++i) {
      *sems[i] += counts[i];
    }
  });
  return 1;
}

SLINKY_NO_STACK_PROTECTOR SLINKY_NO_INLINE index_t eval_semaphore_wait(const call* op, eval_context& ctx) {
  assert(op->args.size() % 2 == 0);
  std::size_t sem_count = op->args.size() / 2;
  index_t** sems = SLINKY_ALLOCA(index_t*, sem_count);
  index_t* counts = SLINKY_ALLOCA(index_t, sem_count);
  for (std::size_t i = 0; i < sem_count; ++i) {
    sems[i] = reinterpret_cast<index_t*>(eval(op->args[i * 2 + 0], ctx));
    counts[i] = eval(op->args[i * 2 + 1], 1, ctx);
  }
  ctx.config->thread_pool->wait_for([=]() {
    // Check we can acquire all of the semaphores before acquiring any of them.
    for (std::size_t i = 0; i < sem_count; ++i) {
      if (*sems[i] < counts[i]) return false;
    }
    // Acquire them all.
    for (std::size_t i = 0; i < sem_count; ++i) {
      *sems[i] -= counts[i];
    }
    return true;
  });
  return 1;
}

SLINKY_NO_INLINE index_t eval_trace_begin(const call* op, eval_context& ctx) {
  assert(op->args.size() == 1);
  const char* name = reinterpret_cast<const char*>(eval(op->args[0], ctx));
  return ctx.config->trace_begin ? ctx.config->trace_begin(name) : 0;
}

SLINKY_NO_INLINE index_t eval_trace_end(const call* op, eval_context& ctx) {
  assert(op->args.size() == 1);
  if (ctx.config->trace_end) {
    ctx.config->trace_end(eval(op->args[0], ctx));
  }
  return 1;
}

SLINKY_NO_INLINE index_t eval_free(const call* op, eval_context& ctx) {
  assert(op->args.size() == 1);
  var sym = *as_variable(op->args[0]);
  allocated_buffer* buf = reinterpret_cast<allocated_buffer*>(ctx.lookup(sym));
  free_buffer(*buf, ctx);
  buf->allocation = nullptr;
  return 1;
}

SLINKY_NO_INLINE index_t eval_validate_buffer(const call* op, eval_context& ctx) {
  assert(op->args.size() == 1);
  var sym = *as_variable(op->args[0]);
  const raw_buffer* buf = ctx.lookup_buffer(sym);
  if (!buf) return 0;
  return validate_buffer(*buf) ? 1 : 0;
}

SLINKY_NO_INLINE index_t eval_buffer_size_bytes(const call* op, eval_context& ctx) {
  assert(op->args.size() == 1);
  var sym = *as_variable(op->args[0]);
  const raw_buffer* buf = ctx.lookup_buffer(sym);
  return buf ? buf->size_bytes() : 0;
}

SLINKY_NO_INLINE index_t eval_wait_for(const call* op, eval_context& ctx) {
  assert(op->args.size() >= 1);
  for (expr_ref i : op->args) {
    var sym = *as_variable(i);
    thread_pool::task* t = reinterpret_cast<thread_pool::task*>(ctx.lookup(sym));
    if (!t) continue;
    assert(ctx.config->thread_pool);
    ctx.config->thread_pool->wait_for(t);
  }
  return op->args.size();
}

SLINKY_NO_INLINE index_t eval_call(const call* op, eval_context& ctx) {
  assert(op->target);
  return op->target(op, ctx);
}

SLINKY_INLINE index_t eval(const call* op, eval_context& ctx) {
  switch (op->intrinsic) {
  case intrinsic::none:
  case intrinsic::range_min:
  case intrinsic::range_max: return eval_call(op, ctx);

  case intrinsic::abs: assert(op->args.size() == 1); return std::abs(eval(op->args[0], ctx));

  case intrinsic::and_then:
  case intrinsic::or_else: return eval_short_circuit_op(op, ctx);

  case intrinsic::buffer_at: return reinterpret_cast<index_t>(eval_buffer_at(op, ctx));
  case intrinsic::buffer_size_bytes: return eval_buffer_size_bytes(op, ctx);

  case intrinsic::semaphore_init: return eval_semaphore_init(op, ctx);
  case intrinsic::semaphore_signal: return eval_semaphore_signal(op, ctx);
  case intrinsic::semaphore_wait: return eval_semaphore_wait(op, ctx);

  case intrinsic::wait_for: return eval_wait_for(op, ctx);

  case intrinsic::trace_begin: return eval_trace_begin(op, ctx);
  case intrinsic::trace_end: return eval_trace_end(op, ctx);

  case intrinsic::free: return eval_free(op, ctx);
  case intrinsic::validate_buffer: return eval_validate_buffer(op, ctx);

  default: SLINKY_UNREACHABLE << "unknown intrinsic: " << to_string(op->intrinsic);
  }
}

// Call `eval(op, ctx)`, which should inline into this function, but this function itself is not inlined.
template <typename T>
SLINKY_NO_INLINE index_t eval_non_inlined(const T* op, eval_context& ctx) {
  return eval(op, ctx);
}

// In this dispatcher, only functions that use registers that don't need to be saved/restored should be inlined.
// This should allow this function to be implemented as table of tail calls.
SLINKY_NO_INLINE index_t eval_non_inlined(expr_ref e, eval_context& ctx) {
  switch (e.type()) {
  case expr_node_type::variable: return eval(static_cast<const variable*>(e.get()), ctx);
  case expr_node_type::constant: return eval(static_cast<const constant*>(e.get()), ctx);
  case expr_node_type::constant_buffer: return eval(static_cast<const constant_buffer*>(e.get()), ctx);
  case expr_node_type::call: return eval_non_inlined(static_cast<const call*>(e.get()), ctx);
  case expr_node_type::let: return eval_non_inlined(static_cast<const let*>(e.get()), ctx);
  case expr_node_type::logical_not: return eval(static_cast<const logical_not*>(e.get()), ctx);
  case expr_node_type::select: return eval_non_inlined(static_cast<const class select*>(e.get()), ctx);
  case expr_node_type::add: return eval_non_inlined(static_cast<const add*>(e.get()), ctx);
  case expr_node_type::sub: return eval_non_inlined(static_cast<const sub*>(e.get()), ctx);
  case expr_node_type::mul: return eval_non_inlined(static_cast<const mul*>(e.get()), ctx);
  case expr_node_type::div: return eval_non_inlined(static_cast<const div*>(e.get()), ctx);
  case expr_node_type::mod: return eval_non_inlined(static_cast<const mod*>(e.get()), ctx);
  case expr_node_type::min: return eval_non_inlined(static_cast<const class min*>(e.get()), ctx);
  case expr_node_type::max: return eval_non_inlined(static_cast<const class max*>(e.get()), ctx);
  case expr_node_type::equal: return eval_non_inlined(static_cast<const equal*>(e.get()), ctx);
  case expr_node_type::not_equal: return eval_non_inlined(static_cast<const not_equal*>(e.get()), ctx);
  case expr_node_type::less: return eval_non_inlined(static_cast<const less*>(e.get()), ctx);
  case expr_node_type::less_equal: return eval_non_inlined(static_cast<const less_equal*>(e.get()), ctx);
  case expr_node_type::logical_and: return eval_non_inlined(static_cast<const logical_and*>(e.get()), ctx);
  case expr_node_type::logical_or: return eval_non_inlined(static_cast<const logical_or*>(e.get()), ctx);
  default: SLINKY_UNREACHABLE << "unknown expr type " << to_string(e.type());
  }
}

SLINKY_INLINE index_t eval(expr_ref e, eval_context& ctx) {
  // It helps a lot to inline this for common node types, but we don't want to do that for every node everywhere. So
  // we handle common node types here, and call a non-inlined handler for the less common nodes below.
  switch (e.type()) {
  case expr_node_type::variable: return eval(static_cast<const variable*>(e.get()), ctx);
  case expr_node_type::constant: return eval(static_cast<const constant*>(e.get()), ctx);
  default: return eval_non_inlined(e, ctx);
  }
}

template <typename T>
SLINKY_INLINE bool eval_if(stmt_ref op, eval_context& ctx, index_t& result) {
  if (op.type() != T::static_type) return false;
  result = eval(reinterpret_cast<const T*>(op.get()), ctx);
  return true;
}

// evaluate a stmt, inlining the evaluation of `Ts` node types.
template <typename... Ts>
SLINKY_INLINE index_t eval(stmt_ref op, eval_context& ctx) {
  index_t result = 0;
  if ((eval_if<Ts>(op, ctx, result) || ...)) return result;
  return eval_non_inlined(op, ctx);
}

SLINKY_INLINE index_t eval(stmt_ref op, eval_context& ctx) { return eval<call_stmt>(op, ctx); }

template <typename... Ts>
SLINKY_INLINE index_t eval_with_value(stmt_ref op, var sym, index_t value, eval_context& ctx) {
  index_t old_value = ctx.set(sym, value);
  index_t result = eval<Ts...>(op, ctx);
  ctx.set(sym, old_value);
  return result;
}

SLINKY_INLINE index_t eval(const let_stmt* op, eval_context& ctx) { return eval_let(op, ctx); }

SLINKY_INLINE index_t eval(const block* op, eval_context& ctx) {
  for (const auto& s : op->stmts) {
    index_t result = eval<call_stmt>(s, ctx);
    if (result) return result;
  }
  return 0;
}

SLINKY_NO_INLINE void init_context(
    eval_context& context, const eval_context& parent_context, const let_stmt* closure, var exclude = var()) {
  if (closure) {
    // The body is a closure, so we know exactly which symbols we need to copy to the new local context, and how big
    // it needs to be.
    assert(closure->max_symbol_id >= 0);
    context.reserve(closure->max_symbol_id + 1);
    context.config = parent_context.config;

    // Assume that this let_stmt is a closure for this loop. We'll evaluate the values using the parent
    // context, but assign them to our local context.
    for (const std::pair<var, expr>& i : closure->lets) {
      if (i.first == exclude) {
        // The loop variable is part of the closure, because it is defined outside the closure and used inside
        // it. However, we are going to overwrite it below.
        continue;
      }
      context.set(i.first, parent_context.lookup(i.first));
    }
  } else {
    // We don't have a closure, just copy the whole context.
    context = parent_context;
  }

  if (context.config->init_context) {
    context.config->init_context(context, parent_context);
  }
}

SLINKY_NO_INLINE index_t eval_loop_parallel(const loop* op, index_t max_workers, eval_context& ctx) {
  interval bounds = eval(op->bounds, ctx);
  index_t step = eval(op->step, 1, ctx);
  assert(step != 0);
  if (step > 0 && bounds.max < bounds.min) {
    return 0;
  }
  std::size_t n = ceil_div(bounds.max - bounds.min + 1, step);

  if (n == 0) {
    return 0;
  }

  stmt_ref body = op->body;
  const let_stmt* closure = as_closure(body);
  if (closure) {
    body = closure->body;
  }

  if (n == 1) {
    if (closure) {
      // The closure is a no-op, except for this, don't drop it.
      ctx.reserve(closure->max_symbol_id + 1);
    }
    return eval_with_value<block, crop_dim, slice_dim>(body, op->sym, bounds.min, ctx);
  } else {
    thread_pool* pool = ctx.config->thread_pool;
    assert(pool);

    // Make a struct of the shared state that doesn't need to be captured by value.
    struct shared_state {
      const eval_context& context;
      index_t step;
      index_t min;
      var sym;
      stmt_ref body;
      const let_stmt* closure;
      std::atomic<index_t> result{0};
    };

    shared_state state = {ctx, step, bounds.min, op->sym, body, closure};

    auto task = [&state, context = eval_context()](index_t i) mutable {
      if (context.size() == 0) {
        // We store the context in the lambda so we can initialize it once per worker. This assumes that the thread
        // pool makes a copy of the worker function, which is perhaps sketchy, but it does do that.
        init_context(context, state.context, state.closure, state.sym);
      }

      context.set(state.sym, i * state.step + state.min);
      // Evaluate the parallel loop body with our copy of the context.
      index_t result_i = eval<block, crop_dim, slice_dim>(state.body, context);
      if (result_i != 0) {
        index_t zero = 0;
        state.result.compare_exchange_strong(zero, result_i);
      }
    };

    pool->parallel_for(n, std::move(task), max_workers);

    return state.result;
  }
}

SLINKY_INLINE index_t eval_loop_serial(const loop* op, eval_context& ctx) {
  interval bounds = eval(op->bounds, ctx);
  index_t step = eval(op->step, 1, ctx);
  assert(step != 0);
  // We don't get a reference to ctx[op->sym] here because the context could grow and invalidate the reference.
  index_t old_value = ctx.set(op->sym, 0);
  index_t result = 0;
  if (step > 0) {
    for (index_t i = bounds.min; result == 0 && i <= bounds.max; i += step) {
      ctx.set(op->sym, i);
      result = eval<block, crop_dim, slice_dim>(op->body, ctx);
    }
  } else {
    ctx.set(op->sym, bounds.min);
    result = eval<block, crop_dim, slice_dim>(op->body, ctx);
  }
  ctx.set(op->sym, old_value);
  return result;
}

SLINKY_INLINE index_t eval(const loop* op, eval_context& ctx) {
  index_t max_workers = eval(op->max_workers, ctx);
  if (max_workers > 1) {
    return eval_loop_parallel(op, max_workers, ctx);
  } else {
    return eval_loop_serial(op, ctx);
  }
}

SLINKY_INLINE index_t eval_with_new_context(stmt_ref task, eval_context& ctx) {
  eval_context new_ctx;
  const let_stmt* closure = as_closure(task);
  if (closure) task = closure->body;
  init_context(new_ctx, ctx, closure);

  return eval(task, new_ctx);
}

SLINKY_INLINE index_t eval(const async* op, eval_context& ctx) {
  index_t task_result = 0;
  auto task_body = [&]() { task_result = eval_with_new_context(op->task, ctx); };
  ref_count<thread_pool::task> task;
  thread_pool* pool = ctx.config->thread_pool;
  if (pool) {
    task = pool->enqueue(task_body);
  } else {
    task_body();
  }

  index_t old_sym = 0;
  if (op->sym.defined()) ctx.set(op->sym, reinterpret_cast<index_t>(&*task));

  index_t result = eval_with_new_context(op->body, ctx);

  if (op->sym.defined()) ctx.set(op->sym, old_sym);

  if (pool) {
    pool->wait_for(&*task);
  }

  return task_result != 0 ? task_result : result;
}

SLINKY_NO_INLINE void call_failed(index_t result, const call_stmt* op, eval_context& ctx) {
  if (ctx.config->call_failed) {
    ctx.config->call_failed(op);
  } else {
    std::cerr << "call_stmt failed: " << stmt(op) << "->" << result << std::endl;
    std::abort();
  }
}

SLINKY_INLINE index_t eval(const call_stmt* op, eval_context& ctx) {
  index_t result = op->target(op, ctx);
  if (result) {
    call_failed(result, op, ctx);
  }
  return result;
}

SLINKY_INLINE index_t eval(const copy_stmt* op, eval_context& ctx) {
  SLINKY_UNREACHABLE << "copy_stmt should have been implemented by calls to copy/pad.";
}

SLINKY_NO_INLINE index_t allocate_failed(const allocate* op, eval_context& ctx) {
  std::cerr << "allocate of " << op->sym << " failed." << std::endl;
  return -1;
}

SLINKY_NO_INLINE index_t eval_allocate_new_stack(
    const allocate* op, allocated_buffer& buffer, std::size_t size, eval_context& ctx) {
  const std::size_t alloc_size = std::max(size, ctx.config->auto_stack_threshold * 4);
  memory_pool::block block = thread_stack_pool().allocate(alloc_size, ctx.config->base_alignment);
  if (!block.ptr) {
    if (buffer.elem_count() > 0) {
      return allocate_failed(op, ctx);
    }
    buffer.base = nullptr;
    buffer.allocation = nullptr;
    return eval_with_value<slinky::block>(op->body, op->sym, reinterpret_cast<index_t>(&buffer), ctx);
  }
  void* old_stack = ctx.stack;
  std::size_t old_stack_size = ctx.stack_size;
  ctx.stack = static_cast<char*>(block.ptr) + size;
  ctx.stack_size = block.size - size;
  buffer.base = block.ptr;
  buffer.allocation = nullptr;
  index_t result = eval_with_value<slinky::block>(op->body, op->sym, reinterpret_cast<index_t>(&buffer), ctx);
  ctx.stack = old_stack;
  ctx.stack_size = old_stack_size;
  thread_stack_pool().free(block);
  return result;
}

SLINKY_NO_STACK_PROTECTOR SLINKY_INLINE index_t eval(const allocate* op, eval_context& ctx) {
  allocated_buffer buffer;
  buffer.elem_size = eval_field<buffer_field::elem_size>(op->elem_size, ctx);
  std::size_t rank = op->dims.size();
  buffer.dims = SLINKY_ALLOCA(dim, rank);

  // Evaluate the dims in reverse, so we can drop trailing broadcast dims as we encounter them, avoiding a separate
  // `remove_trailing_broadcasts` pass.
  buffer.rank = rank;
  bool trailing = true;
  for (std::size_t d = rank; d-- > 0;) {
    const dim_expr& op_d = op->dims[d];
    dim& buf_d = buffer.dims[d];
    interval bounds = eval(op_d.bounds, ctx);
    buf_d.set_bounds(bounds.min, bounds.max);
    buf_d.set_stride(eval_field<buffer_field::stride>(op_d.stride, dim::auto_stride, ctx));
    buf_d.set_fold_factor(eval_field<buffer_field::fold_factor>(op_d.fold_factor, dim::unfolded, ctx));
    if (trailing) {
      if (buf_d.is_broadcast()) {
        buffer.rank = d;
      } else {
        trailing = false;
      }
    }
  }

  std::optional<std::size_t> size = buffer.init_strides(ctx.config->stride_alignment);
  if (!size) {
    return -1;
  }
  if ((op->storage == memory_type::automatic && *size <= ctx.config->auto_stack_threshold) ||
      op->storage == memory_type::stack) {
    if (ctx.stack && *size <= ctx.stack_size) {
      const std::size_t alignment = ctx.config->base_alignment;
      assert(alignment > 0 && (alignment & (alignment - 1)) == 0);
      const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ctx.stack);
      const std::uintptr_t aligned_addr = (addr + alignment - 1) & ~static_cast<std::uintptr_t>(alignment - 1);
      const std::size_t padding = aligned_addr - addr;
      if (padding <= ctx.stack_size - *size) {
        void* old_stack = ctx.stack;
        std::size_t old_stack_size = ctx.stack_size;
        const std::size_t used = padding + *size;
        ctx.stack = static_cast<char*>(old_stack) + used;
        ctx.stack_size = old_stack_size - used;
        buffer.base = static_cast<char*>(old_stack) + padding;
        buffer.allocation = nullptr;
        index_t result = eval_with_value<block>(op->body, op->sym, reinterpret_cast<index_t>(&buffer), ctx);
        ctx.stack = old_stack;
        ctx.stack_size = old_stack_size;
        return result;
      }
    }
    return eval_allocate_new_stack(op, buffer, *size, ctx);
  }
  allocate_buffer(buffer, *size, ctx);

  index_t result;
  if (!buffer.base && buffer.elem_count() > 0) {
    result = allocate_failed(op, ctx);
  } else {
    result = eval_with_value<block>(op->body, op->sym, reinterpret_cast<index_t>(&buffer), ctx);
  }
  free_buffer(buffer, ctx);
  return result;
}

SLINKY_NO_INLINE index_t make_buffer_failed(const make_buffer* op, eval_context& ctx) {
  std::cerr << "make_buffer of " << op->sym << " failed." << std::endl;
  return -1;
}

SLINKY_NO_STACK_PROTECTOR SLINKY_INLINE index_t eval(const make_buffer* op, eval_context& ctx) {
  raw_buffer buffer;
  buffer.elem_size = eval_field<buffer_field::elem_size>(op->elem_size, 0, ctx);
  // The base is very likely a buffer_at call, try to skip the eval overhead.
  if (const call* c = as_intrinsic(op->base, intrinsic::buffer_at)) {
    buffer.base = reinterpret_cast<void*>(eval_buffer_at(c, ctx));
  } else {
    buffer.base = reinterpret_cast<void*>(eval_field<buffer_field::none>(op->base, 0, ctx));
  }
  std::size_t rank = op->dims.size();
  buffer.dims = SLINKY_ALLOCA(dim, rank);

  // Evaluate dimensions in reverse, removing trailing broadcasts as we go.
  buffer.rank = rank;
  bool trailing = true;
  for (std::size_t d = rank; d-- > 0;) {
    const dim_expr& op_d = op->dims[d];
    dim& buf_d = buffer.dims[d];
    interval bounds = eval(op_d.bounds, ctx);
    buf_d.set_bounds(bounds.min, bounds.max);
    buf_d.set_stride(eval_field<buffer_field::stride>(op_d.stride, ctx));
    buf_d.set_fold_factor(eval_field<buffer_field::fold_factor>(op_d.fold_factor, dim::unfolded, ctx));
    if (trailing) {
      if (buf_d.is_broadcast()) {
        buffer.rank = d;
      } else {
        trailing = false;
      }
    }
  }

  if (!validate_buffer(buffer)) {
    return make_buffer_failed(op, ctx);
  }

  return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&buffer), ctx);
}

SLINKY_NO_STACK_PROTECTOR SLINKY_INLINE index_t eval(const clone_buffer* op, eval_context& ctx) {
  raw_buffer* src_buf = reinterpret_cast<raw_buffer*>(ctx.lookup(op->src));
  assert(src_buf);

  raw_buffer clone = *src_buf;
  clone.dims = SLINKY_ALLOCA(dim, src_buf->rank);
  internal::copy_small_n(src_buf->dims, src_buf->rank, clone.dims);
  return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&clone), ctx);
}

// For these evaluators, it's easier to assume the op is always shadowed.
SLINKY_NO_STACK_PROTECTOR SLINKY_NO_INLINE index_t eval_shadowed(const crop_buffer* op, eval_context& ctx) {
  raw_buffer* buffer = reinterpret_cast<raw_buffer*>(ctx.lookup(op->sym));
  assert(buffer);

  std::size_t crop_rank = std::min(op->bounds.size(), buffer->rank);
  interval* old_bounds = SLINKY_ALLOCA(interval, crop_rank);

  void* old_base = buffer->base;
  for (std::size_t d = 0; d < crop_rank; ++d) {
    slinky::dim& dim = buffer->dims[d];
    index_t old_min = dim.min();
    index_t old_max = dim.max();
    old_bounds[d].min = old_min;
    old_bounds[d].max = old_max;

    const interval_expr& bounds_d = op->bounds[d];
    if (bounds_d.min.defined() || bounds_d.max.defined()) {
      interval bounds = eval(bounds_d, {old_min, old_max}, ctx);
      buffer->crop(d, bounds.min, bounds.max);
    }
  }

  index_t result = eval<call_stmt>(op->body, ctx);

  buffer->base = old_base;
  for (std::size_t d = 0; d < crop_rank; ++d) {
    buffer->dims[d].set_bounds(old_bounds[d].min, old_bounds[d].max);
  }
  return result;
}

SLINKY_NO_STACK_PROTECTOR SLINKY_NO_INLINE index_t eval_unshadowed(const crop_buffer* op, eval_context& ctx) {
  // The operation is not shadowed. Make a clone and use eval_shadowed on the clone.
  const raw_buffer* src_buf = reinterpret_cast<raw_buffer*>(ctx.lookup(op->src));
  assert(src_buf);

  raw_buffer sym_buf = *src_buf;
  sym_buf.dims = SLINKY_ALLOCA(dim, src_buf->rank);
  internal::copy_small_n(src_buf->dims, src_buf->rank, sym_buf.dims);
  // Dims beyond rank are broadcasts; cropping them is a no-op.
  for (std::size_t d = 0; d < std::min(op->bounds.size(), src_buf->rank); ++d) {
    const slinky::dim& dim = static_cast<const raw_buffer&>(sym_buf).dims[d];

    const interval_expr& bounds_d = op->bounds[d];
    if (bounds_d.min.defined() || bounds_d.max.defined()) {
      interval bounds = eval(bounds_d, {dim.min(), dim.max()}, ctx);
      sym_buf.crop(d, bounds.min, bounds.max);
    }
  }

  return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&sym_buf), ctx);
}

SLINKY_NO_INLINE index_t eval_shadowed(const crop_dim* op, eval_context& ctx) {
  raw_buffer* buffer = reinterpret_cast<raw_buffer*>(ctx.lookup(op->sym));
  assert(buffer);

  if (op->dim >= static_cast<int>(buffer->rank)) {
    // Cropping a broadcast dimension is a no-op.
    return eval<call_stmt>(op->body, ctx);
  }

  slinky::dim& dim = buffer->dims[op->dim];
  index_t old_min = dim.min();
  index_t old_max = dim.max();
  void* old_base = buffer->base;

  interval bounds = eval(op->bounds, {old_min, old_max}, ctx);
  buffer->crop(op->dim, bounds.min, bounds.max);
  index_t result = eval<call_stmt>(op->body, ctx);

  buffer->base = old_base;
  dim.set_bounds(old_min, old_max);

  return result;
}

SLINKY_NO_STACK_PROTECTOR SLINKY_NO_INLINE index_t eval_unshadowed(const crop_dim* op, eval_context& ctx) {
  // The operation is not shadowed. Make a clone and use eval_shadowed on the clone.
  const raw_buffer* src_buf = reinterpret_cast<raw_buffer*>(ctx.lookup(op->src));
  assert(src_buf);

  raw_buffer sym_buf = *src_buf;
  sym_buf.dims = SLINKY_ALLOCA(dim, src_buf->rank);
  internal::copy_small_n(src_buf->dims, src_buf->rank, sym_buf.dims);
  // dim() returns broadcast for op->dim >= rank, and crop is a no-op in that case.
  const slinky::dim& dim = static_cast<const raw_buffer&>(sym_buf).dim(op->dim);
  interval bounds = eval(op->bounds, {dim.min(), dim.max()}, ctx);
  sym_buf.crop(op->dim, bounds.min, bounds.max);

  return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&sym_buf), ctx);
}

SLINKY_NO_STACK_PROTECTOR SLINKY_INLINE index_t eval(const slice_buffer* op, eval_context& ctx) {
  const raw_buffer* src_buf = reinterpret_cast<const raw_buffer*>(ctx.lookup(op->src));
  assert(src_buf);
  raw_buffer sym_buf;
  sym_buf.base = src_buf->base;
  sym_buf.elem_size = src_buf->elem_size;
  sym_buf.dims = SLINKY_ALLOCA(dim, src_buf->rank);
  sym_buf.rank = 0;

  for (std::size_t d = 0; d < src_buf->rank; ++d) {
    if (d < op->at.size() && op->at[d].defined()) {
      if (sym_buf.base) {
        index_t at_d = eval(op->at[d], ctx);
        if (src_buf->dims[d].contains(at_d)) {
          sym_buf.base = offset_bytes_non_null(sym_buf.base, src_buf->dims[d].flat_offset_bytes(at_d));
        } else {
          sym_buf.base = nullptr;
        }
      }
    } else {
      sym_buf.dims[sym_buf.rank++] = src_buf->dims[d];
    }
  }

  return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&sym_buf), ctx);
}

SLINKY_NO_INLINE index_t eval_shadowed(const slice_dim* op, eval_context& ctx) {
  raw_buffer* buffer = reinterpret_cast<raw_buffer*>(ctx.lookup(op->sym));
  assert(buffer);

  const std::size_t rank = buffer->rank;
  const std::size_t d = static_cast<std::size_t>(op->dim);
  if (d >= rank) {
    // Slicing a broadcast dimension is a no-op.
    return eval<call_stmt>(op->body, ctx);
  }

  void* old_base = buffer->base;
  if (old_base) {
    index_t at = eval(op->at, ctx);
    const slinky::dim& dim_d = buffer->dims[d];
    if (dim_d.contains(at)) {
      buffer->base = offset_bytes_non_null(old_base, dim_d.flat_offset_bytes(at));
    } else {
      buffer->base = nullptr;
    }
  }

  index_t result;
  if (d == rank - 1) {
    buffer->rank = rank - 1;
    result = eval<call_stmt>(op->body, ctx);
    buffer->rank = rank;
  } else if (d == 0) {
    ++buffer->dims;
    buffer->rank = rank - 1;
    result = eval<call_stmt>(op->body, ctx);
    --buffer->dims;
    buffer->rank = rank;
  } else {
    slinky::dim saved = buffer->dims[d];
    const std::size_t tail = rank - 1 - d;
    internal::copy_small_n(buffer->dims + d + 1, tail, buffer->dims + d);
    buffer->rank = rank - 1;
    result = eval<call_stmt>(op->body, ctx);
    internal::copy_small_n_backward(buffer->dims + d, tail, buffer->dims + d + 1);
    buffer->dims[d] = saved;
    buffer->rank = rank;
  }

  buffer->base = old_base;
  return result;
}

SLINKY_NO_STACK_PROTECTOR SLINKY_NO_INLINE index_t eval_unshadowed(const slice_dim* op, eval_context& ctx) {
  const raw_buffer* src_buf = reinterpret_cast<const raw_buffer*>(ctx.lookup(op->src));
  assert(src_buf);

  const std::size_t rank = src_buf->rank;
  const std::size_t d = static_cast<std::size_t>(op->dim);
  if (d >= rank) {
    // Slicing a broadcast dimension is a no-op: base and dims are unchanged.
    raw_buffer sym_buf = *src_buf;
    sym_buf.dims = SLINKY_ALLOCA(dim, rank);
    internal::copy_small_n(src_buf->dims, rank, sym_buf.dims);
    return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&sym_buf), ctx);
  }

  raw_buffer sym_buf;
  sym_buf.base = nullptr;
  sym_buf.elem_size = src_buf->elem_size;
  sym_buf.rank = rank - 1;
  if (src_buf->base) {
    index_t at = eval(op->at, ctx);
    const slinky::dim& dim_d = src_buf->dims[d];
    if (dim_d.contains(at)) {
      sym_buf.base = offset_bytes_non_null(src_buf->base, dim_d.flat_offset_bytes(at));
    }
  }
  sym_buf.dims = SLINKY_ALLOCA(dim, sym_buf.rank);
  internal::copy_small_n(src_buf->dims, d, sym_buf.dims);
  internal::copy_small_n(src_buf->dims + d + 1, sym_buf.rank - d, sym_buf.dims + d);

  return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&sym_buf), ctx);
}

template <typename T>
SLINKY_INLINE index_t eval_maybe_shadowed(const T* op, eval_context& ctx) {
  return op->sym == op->src ? eval_shadowed(op, ctx) : eval_unshadowed(op, ctx);
}

SLINKY_INLINE index_t eval(const crop_buffer* op, eval_context& ctx) { return eval_maybe_shadowed(op, ctx); }
SLINKY_INLINE index_t eval(const crop_dim* op, eval_context& ctx) { return eval_maybe_shadowed(op, ctx); }
SLINKY_INLINE index_t eval(const slice_dim* op, eval_context& ctx) { return eval_maybe_shadowed(op, ctx); }

SLINKY_NO_STACK_PROTECTOR SLINKY_INLINE index_t eval(const transpose* op, eval_context& ctx) {
  const raw_buffer* src_buf = reinterpret_cast<const raw_buffer*>(ctx.lookup(op->src));
  assert(src_buf);

  // Make the transposed dims.
  raw_buffer sym_buf;
  sym_buf.base = src_buf->base;
  sym_buf.elem_size = src_buf->elem_size;

  // Drop trailing broadcasts in the result first.
  std::size_t rank = op->dims.size();
  while (rank > 0 && src_buf->dim_is_broadcast(op->dims[rank - 1])) {
    --rank;
  }
  sym_buf.rank = rank;
  sym_buf.dims = SLINKY_ALLOCA(dim, rank);

  for (std::size_t i = 0; i < rank; ++i) {
    sym_buf.dims[i] = src_buf->dim(op->dims[i]);
  }

  return eval_with_value<call_stmt>(op->body, op->sym, reinterpret_cast<index_t>(&sym_buf), ctx);
}

// In this dispatcher, only functions that use registers that don't need to be saved/restored should be inlined.
// This should allow this function to be implemented as table of tail calls.
SLINKY_NO_INLINE index_t eval_non_inlined(stmt_ref op, eval_context& ctx) {
  switch (op.type()) {
  case stmt_node_type::call_stmt: return eval_non_inlined(reinterpret_cast<const call_stmt*>(op.get()), ctx);
  case stmt_node_type::crop_dim: return eval(reinterpret_cast<const crop_dim*>(op.get()), ctx);
  case stmt_node_type::copy_stmt: return eval_non_inlined(reinterpret_cast<const copy_stmt*>(op.get()), ctx);
  case stmt_node_type::let_stmt: return eval_non_inlined(reinterpret_cast<const let_stmt*>(op.get()), ctx);
  case stmt_node_type::block: return eval_non_inlined(reinterpret_cast<const block*>(op.get()), ctx);
  case stmt_node_type::loop: return eval_non_inlined(reinterpret_cast<const loop*>(op.get()), ctx);
  case stmt_node_type::allocate: return eval_non_inlined(reinterpret_cast<const allocate*>(op.get()), ctx);
  case stmt_node_type::make_buffer: return eval_non_inlined(reinterpret_cast<const make_buffer*>(op.get()), ctx);
  case stmt_node_type::clone_buffer: return eval_non_inlined(reinterpret_cast<const clone_buffer*>(op.get()), ctx);
  case stmt_node_type::crop_buffer: return eval(reinterpret_cast<const crop_buffer*>(op.get()), ctx);
  case stmt_node_type::slice_buffer: return eval_non_inlined(reinterpret_cast<const slice_buffer*>(op.get()), ctx);
  case stmt_node_type::slice_dim: return eval(reinterpret_cast<const slice_dim*>(op.get()), ctx);
  case stmt_node_type::transpose: return eval_non_inlined(reinterpret_cast<const transpose*>(op.get()), ctx);
  case stmt_node_type::async: return eval_non_inlined(reinterpret_cast<const async*>(op.get()), ctx);
  case stmt_node_type::check: return eval_non_inlined(reinterpret_cast<const check*>(op.get()), ctx);
  default: SLINKY_UNREACHABLE << "unknown stmt type " << to_string(op.type());
  }
}

SLINKY_NO_INLINE index_t check_failed(const check* op, eval_context& ctx) {
  if (ctx.config->check_failed) {
    ctx.config->check_failed(op->condition);
  } else {
    std::cerr << "Check failed: " << op->condition << std::endl;
    std::cerr << "Context: " << std::endl;
    dump_context_for_expr(std::cerr, ctx, op->condition);
    std::abort();
  }
  return 1;
}

SLINKY_INLINE index_t eval(const check* op, eval_context& ctx) {
  if (!eval(op->condition, ctx)) {
    return check_failed(op, ctx);
  } else {
    return 0;
  }
}

}  // namespace

namespace internal {

index_t evaluate_impl(expr_ref e, eval_context& context) { return eval(e, context); }
index_t evaluate_impl(expr_ref e) {
  eval_context ctx;
  return evaluate_impl(e, ctx);
}

}  // namespace internal

index_t evaluate(stmt_ref s, eval_context& context) { return eval(s, context); }
index_t evaluate(stmt_ref s) {
  eval_context ctx;
  return evaluate(s, ctx);
}

}  // namespace slinky
