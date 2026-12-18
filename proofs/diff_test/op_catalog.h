#ifndef SLINKY_PROOFS_DIFF_TEST_OP_CATALOG_H
#define SLINKY_PROOFS_DIFF_TEST_OP_CATALOG_H

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "slinky/base/arithmetic.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/stmt.h"

namespace slinky::diff_test {

// Generic N-D coordinate traversal over a `raw_buffer`'s logical domain.
template <typename Fn>
inline void for_each_coord_rec(
    const raw_buffer& buf, std::size_t d, std::vector<index_t>& coord, const Fn& fn) {
  if (d == buf.rank) {
    fn(coord);
    return;
  }
  const dim& dd = buf.dim(d);
  if (dd.empty()) return;
  for (index_t i = dd.min(); i <= dd.max(); ++i) {
    coord[d] = i;
    for_each_coord_rec(buf, d + 1, coord, fn);
  }
}

template <typename Fn>
inline void for_each_coord(const raw_buffer& buf, const Fn& fn) {
  if (!buf.base) return;
  for (std::size_t d = 0; d < buf.rank; ++d) {
    if (buf.dim(d).empty()) return;
  }
  std::vector<index_t> coord(buf.rank, 0);
  for_each_coord_rec(buf, 0, coord, fn);
}

inline std::int32_t read_i32(const raw_buffer& buf, const std::vector<index_t>& coord) {
  return *reinterpret_cast<const std::int32_t*>(
      buf.address_at(span<index_t>(const_cast<index_t*>(coord.data()), buf.rank)));
}

inline void write_i32(const raw_buffer& buf, const std::vector<index_t>& coord, std::int32_t v) {
  *reinterpret_cast<std::int32_t*>(
      buf.address_at(span<index_t>(const_cast<index_t*>(coord.data()), buf.rank))) = v;
}

inline index_t eval_unary(const call_stmt* op, eval_context& ctx, std::int32_t (*f)(std::int32_t)) {
  const raw_buffer* src = ctx.lookup_buffer(op->inputs[0]);
  const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
  for_each_coord(*dst, [&](const std::vector<index_t>& c) {
    write_i32(*dst, c, f(read_i32(*src, c)));
  });
  return 0;
}

inline index_t eval_binary(
    const call_stmt* op, eval_context& ctx, std::int32_t (*f)(std::int32_t, std::int32_t)) {
  const raw_buffer* a = ctx.lookup_buffer(op->inputs[0]);
  const raw_buffer* b = ctx.lookup_buffer(op->inputs[1]);
  const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
  for_each_coord(*dst, [&](const std::vector<index_t>& c) {
    std::vector<index_t> cb(c.begin(), c.begin() + std::min(c.size(), b->rank));
    write_i32(*dst, c, f(read_i32(*a, c), read_i32(*b, cb)));
  });
  return 0;
}

// Build a C++ `call_stmt::callable` matching `Slinky/Interop/OpCatalog.lean` by name.
inline call_stmt::callable make_catalog_callable(const std::string& name) {
  if (name == "add1") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      return eval_unary(op, ctx, [](std::int32_t v) { return v + 1; });
    };
  }
  if (name == "mul2") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      return eval_unary(op, ctx, [](std::int32_t v) { return v * 2; });
    };
  }
  if (name == "neg") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      return eval_unary(op, ctx, [](std::int32_t v) { return -v; });
    };
  }
  if (name == "bin_add") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      return eval_binary(op, ctx, [](std::int32_t a, std::int32_t b) { return a + b; });
    };
  }
  if (name == "bin_mul") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      return eval_binary(op, ctx, [](std::int32_t a, std::int32_t b) { return a * b; });
    };
  }
  if (name == "stencil3_1d") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      const raw_buffer* src = ctx.lookup_buffer(op->inputs[0]);
      const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
      for_each_coord(*dst, [&](const std::vector<index_t>& c) {
        index_t x = c[0];
        std::int32_t a = read_i32(*src, {x - 1});
        std::int32_t b = read_i32(*src, {x});
        std::int32_t d = read_i32(*src, {x + 1});
        write_i32(*dst, c, a + 2 * b + d);
      });
      return 0;
    };
  }
  if (name == "sum3x3") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      const raw_buffer* src = ctx.lookup_buffer(op->inputs[0]);
      const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
      for_each_coord(*dst, [&](const std::vector<index_t>& c) {
        index_t x = c[0];
        index_t y = c[1];
        std::int32_t total = 0;
        for (index_t dy = -1; dy <= 1; ++dy) {
          for (index_t dx = -1; dx <= 1; ++dx) {
            total += read_i32(*src, {x + dx, y + dy});
          }
        }
        write_i32(*dst, c, total);
      });
      return 0;
    };
  }
  if (name == "add_scalar") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      const raw_buffer* src = ctx.lookup_buffer(op->inputs[0]);
      const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
      std::int32_t k = static_cast<std::int32_t>(evaluate(op->scalars[0], ctx));
      for_each_coord(*dst, [&](const std::vector<index_t>& c) {
        write_i32(*dst, c, read_i32(*src, c) + k);
      });
      return 0;
    };
  }
  if (name == "scale_bias") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      const raw_buffer* x = ctx.lookup_buffer(op->inputs[0]);
      const raw_buffer* b = ctx.lookup_buffer(op->inputs[1]);
      const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
      std::int32_t s = static_cast<std::int32_t>(evaluate(op->scalars[0], ctx));
      for_each_coord(*dst, [&](const std::vector<index_t>& c) {
        std::int32_t vx = read_i32(*x, c);
        std::int32_t vb = read_i32(*b, {c[0]});
        write_i32(*dst, c, vx * s + vb);
      });
      return 0;
    };
  }
  if (name == "split2") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      const raw_buffer* src = ctx.lookup_buffer(op->inputs[0]);
      const raw_buffer* dst0 = ctx.lookup_buffer(op->outputs[0]);
      const raw_buffer* dst1 = ctx.lookup_buffer(op->outputs[1]);
      for_each_coord(*dst0, [&](const std::vector<index_t>& c) {
        write_i32(*dst0, c, read_i32(*src, c) + 1);
      });
      for_each_coord(*dst1, [&](const std::vector<index_t>& c) {
        write_i32(*dst1, c, read_i32(*src, c) * 3);
      });
      return 0;
    };
  }
  if (name == "upsample2_1d") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      const raw_buffer* src = ctx.lookup_buffer(op->inputs[0]);
      const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
      for_each_coord(*dst, [&](const std::vector<index_t>& c) {
        index_t sx = euclidean_div(c[0], static_cast<index_t>(2));
        write_i32(*dst, c, read_i32(*src, {sx}));
      });
      return 0;
    };
  }
  if (name == "downsample2_1d") {
    return [](const call_stmt* op, eval_context& ctx) -> index_t {
      const raw_buffer* src = ctx.lookup_buffer(op->inputs[0]);
      const raw_buffer* dst = ctx.lookup_buffer(op->outputs[0]);
      for_each_coord(*dst, [&](const std::vector<index_t>& c) {
        index_t x = c[0];
        write_i32(*dst, c, read_i32(*src, {2 * x}) + read_i32(*src, {2 * x + 1}));
      });
      return 0;
    };
  }
  throw std::runtime_error("unknown op in C++ catalog: " + name);
}

inline int op_name_to_id(const std::string& name) {
  if (name == "add1") return 1;
  if (name == "mul2") return 2;
  if (name == "neg") return 3;
  if (name == "bin_add") return 4;
  if (name == "bin_mul") return 5;
  if (name == "stencil3_1d") return 6;
  if (name == "sum3x3") return 7;
  if (name == "add_scalar") return 8;
  if (name == "scale_bias") return 9;
  if (name == "split2") return 10;
  if (name == "upsample2_1d") return 11;
  if (name == "downsample2_1d") return 12;
  if (name == "copy") return 100;
  if (name == "init_semaphores") return 101;
  throw std::runtime_error("unknown op_name for op_id: " + name);
}

}  // namespace slinky::diff_test

#endif  // SLINKY_PROOFS_DIFF_TEST_OP_CATALOG_H
