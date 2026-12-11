#ifndef SLINKY_BUILDER_OPTIMIZATIONS_H
#define SLINKY_BUILDER_OPTIMIZATIONS_H

#include <vector>

#include "slinky/base/span.h"
#include "slinky/builder/pipeline.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/stmt.h"

namespace slinky {

// A select that simplifies assuming that if t or f are undefined, the value can be anything.
expr select_or_undef(const expr& c, expr t, expr f);

// Try to find a, b such that y = a * x + b.
bool is_linear(const expr& y, var x, expr& a, expr& b);

// Returns true if `dst_x[dst_d]` is used by at most one `src_x` dim; sets `src_d` to that dim or `transpose::new_dim`.
bool is_copy_dst_dim(span<expr> src_x, span<var> dst_x, int dst_d, int& src_d);

// Replace allocations of input buffers to calls that can be computed in place with crops of the output buffer.
stmt alias_in_place(const stmt& s, const std::vector<buffer_expr_ptr>& outputs);

// Replace sibling stmts with a single stmt of a block where possible.
stmt fuse_siblings(const stmt& s);

// Given a copy_stmt, produce an implementation that calls `slinky::copy`, possibly inside loops that implement copy
// operations that `slinky::copy` cannot express.
stmt implement_copy(const copy_stmt* c, node_context& ctx);

// Replace every `copy_stmt` with the result of `implement_copy`
stmt implement_copies(const stmt& s, node_context& ctx);

// Find allocate nodes and try to insert free into them.
stmt insert_early_free(const stmt& s);

// Find call_stmt nodes and try to decrease the rank of the operation
// using the optionally specificed function min_rank.
stmt remove_pure_dims(const stmt& s);

// The simplifier can't handle shadowed symbols. This mutator rewrites all declarations to avoid any shadowing.
stmt deshadow(const stmt& s, span<var> external_symbols, node_context& ctx);

// We can improve `evaluate`'s performance and memory usage if:
// - Buffer mutators are self-shadowing, so they can be performed in-place on existing buffers.
// - Make closures for parallel loop bodies, so evaluate doesn't need to copy the entire context.
// - Symbols are indexed such that there are no unused symbol indices.
// `external_symbols` must contain all of the symbols used but not declared by `s`. These symbols are not reused for
// declarations, even if they are not used by `s`.
stmt optimize_symbols(const stmt& s, node_context& ctx, span<var> external_symbols);

// Guarantees that if match(a, b) is true, then a.same_as(b) is true, i.e. it rewrites matching nodes to be the same
// object.
expr canonicalize_nodes(const expr& s);
stmt canonicalize_nodes(const stmt& s);

// Find opportunities to run stmts in parallel tasks.
stmt parallelize_tasks(const stmt& s);

// Clean-up semaphores remaining after simplifications.
stmt cleanup_semaphores(const stmt& s);

// Lift constant lets to a single root let_stmt.
stmt lift_constants(const stmt& s);

// Rewrite the stmt into a single allocation. The allocation will only be freed after all the nodes stored in the
// allocation are freed.
stmt compact_nodes(const stmt& s);

}  // namespace slinky

#endif  // SLINKY_BUILDER_OPTIMIZATIONS_H
