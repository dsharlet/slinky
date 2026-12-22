#ifndef SLINKY_RUNTIME_EVALUATE_H
#define SLINKY_RUNTIME_EVALUATE_H

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <vector>

#include "slinky/base/allocator.h"
#include "slinky/base/util.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/memory_pool.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

class thread_pool;
class eval_context;

struct eval_config {
  // A pointer to a thread pool, required for parallel
  slinky::thread_pool* thread_pool = nullptr;

  // Alignment of the base pointer of allocations.
  std::size_t base_alignment = alignof(std::max_align_t);

  // Alignment to use for `raw_buffer::init_strides` calls.
  std::size_t stride_alignment = 1;

  // Allocations with storage `memory_type::automatic` not bigger than this size (bytes) will be placed on
  // `eval_context::stack`.
  std::size_t auto_stack_threshold = 4 * 1024;

  // Whether to retain freed blocks in the context's `pool` for reuse. If false, every allocation calls `allocate`
  // and every free calls `free`.
  bool use_memory_pool = true;

  // These two functions implement allocation of buffer memory. `allocate` returns a pointer to at least `size` bytes
  // aligned to `alignment` (a power of 2); `free` releases a pointer returned by `allocate`, passing the size it was
  // allocated with. Freed blocks are retained in the context's `pool` for reuse: `allocate` is only called when no
  // retained block fits, and `free` when a block is released from the pool.
  std::function<void*(std::size_t, std::size_t)> allocate = slinky::allocate_bytes;
  std::function<void(void*, std::size_t)> free = slinky::deallocate_bytes;

  // Functions called when there is a failure in the pipeline.
  // If these functions are not defined, the default handler will write a
  // message to cerr and abort.
  std::function<void(const expr&)> check_failed;
  std::function<void(const call_stmt*)> call_failed;

  // Functions implementing the `trace_begin` and `trace_end` intrinsics.
  std::function<index_t(const char*)> trace_begin;
  std::function<void(index_t)> trace_end;

  // Function called when a context is created for a new thread.
  std::function<void(eval_context&, const eval_context&)> init_context;
};

// `eval_context` objects are only used by one thread at a time.
class eval_context {
  // Leave uninitialized to avoid overhead and to detect uninitialized memory access via msan.
  std::vector<index_t, uninitialized_allocator<index_t>> values_;

public:
  eval_context();
  ~eval_context() { free_pool(); }

  // Copies carry the values and config, but not the pool or stack: each copy starts with an empty pool and no stack,
  // so the per-worker context copies made for parallel loops never share retained blocks or stack memory between
  // threads.
  eval_context(const eval_context& other) : values_(other.values_), config(other.config) {}
  eval_context& operator=(const eval_context& other) {
    if (this == &other) return *this;
    free_pool();
    values_ = other.values_;
    config = other.config;
    stack = nullptr;
    stack_size = 0;
    return *this;
  }

  SLINKY_INLINE void reserve(std::size_t size) {
    if (SLINKY_UNLIKELY(size > values_.size())) {
      values_.resize(std::max(values_.size() * 2, size));
    }
  }

  index_t& operator[](var id) {
    reserve(id.id + 1);
    return values_[id.id];
  }
  index_t operator[](var id) const { return values_[id.id]; }

  // This is always inlined to avoid msan false positives if the value hasn't been set already yet.
  SLINKY_INLINE index_t set(var id, index_t value) {
    assert(id.id < values_.size());
    index_t& value_ref = values_[id.id];
    index_t old_value = value_ref;
    value_ref = value;
    return old_value;
  }

  index_t lookup(var id) const {
    assert(id.id < values_.size());
    return values_[id.id];
  }
  const raw_buffer* lookup_buffer(var id) const { return reinterpret_cast<const raw_buffer*>(lookup(id)); }
  template <typename T>
  const buffer<T>* lookup_buffer(var id) const {
    const raw_buffer* buf = lookup_buffer(id);
    return buf ? &buf->cast<T>() : nullptr;
  }

  std::size_t size() const { return values_.size(); }

  const eval_config* config;

  // Heap blocks freed by this context are kept here for reuse. A pipeline allocates and frees every internal buffer
  // on every evaluation; the system allocator typically serves large allocations with fresh pages, so each evaluation
  // pays for the page faults of first touching them, inside the kernels that write the buffers. Reusing freed blocks
  // avoids that. Each context has its own pool, so blocks stay on the thread that freed them.
  memory_pool pool;

  // Releases the blocks retained in `pool` through `config->free`.
  void free_pool() {
    for (memory_pool::block b = pool.evict_any(); b.ptr; b = pool.evict_any()) {
      config->free(b.ptr, b.size);
    }
  }

  // Optional caller-supplied memory used for stack-like allocations (`memory_type::stack` and `memory_type::automatic`
  // allocations up to `config->auto_stack_threshold`). Allocations bump `stack` forward and shrink `stack_size`,
  // restoring both when their scope exits. If null or too small for an allocation, slinky checks out a new stack
  // buffer from a thread-local pool for that scope and returns it on exit. Not copied when copying an `eval_context`;
  // worker contexts may either have their own stack set via `eval_config::init_context` or use the thread-local pool.
  void* stack = nullptr;
  std::size_t stack_size = 0;

  // Not used or modified by slinky.
  void* user_data = nullptr;
};

namespace internal {

index_t evaluate_impl(expr_ref e, eval_context& context);
index_t evaluate_impl(expr_ref e);

}  // namespace internal

inline index_t evaluate(expr_ref e, eval_context& context) {
  if (auto c = as_constant(e)) return *c;
  return internal::evaluate_impl(e, context);
}
inline index_t evaluate(expr_ref e) {
  if (auto c = as_constant(e)) return *c;
  return internal::evaluate_impl(e);
}

index_t evaluate(stmt_ref s, eval_context& context);
index_t evaluate(stmt_ref s);

}  // namespace slinky

#endif  // SLINKY_RUNTIME_EVALUATE_H
