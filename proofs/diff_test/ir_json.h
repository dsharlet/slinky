#ifndef SLINKY_PROOFS_DIFF_TEST_IR_JSON_H
#define SLINKY_PROOFS_DIFF_TEST_IR_JSON_H

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "proofs/diff_test/json_util.h"
#include "slinky/builder/pipeline.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/pipeline.h"
#include "slinky/runtime/stmt.h"

namespace slinky::diff_test {

// --- C++ -> JSON serializers ---

JsonValue expr_to_json(const expr& e);
JsonValue opt_expr_to_json(const expr& e);
JsonValue interval_expr_to_json(const interval_expr& iv);
JsonValue dim_expr_to_json(const dim_expr& d);
JsonValue dim_to_json(const dim& d);
JsonValue const_buffer_to_json(const raw_buffer& buf);
JsonValue concrete_buf_to_json(const raw_buffer& buf, bool include_entries = true);
JsonValue stmt_to_json(const stmt& s);
JsonValue pipeline_to_json(const pipeline& p);

// Serialize a C++ input IR specification (`args`, `inputs`, `outputs`, `buffers`, `funcs`,
// `loops`, `lets`, `options`) to the `PipelineSpec` JSON wire format.
JsonValue pipeline_spec_to_json(
    const std::vector<var>& args,
    const std::vector<buffer_expr_ptr>& inputs,
    const std::vector<buffer_expr_ptr>& outputs,
    const std::vector<buffer_expr_ptr>& all_buffers,
    const std::vector<const func*>& funcs,
    const loop_nest& loops,
    const std::vector<std::pair<var, expr>>& lets = {},
    const build_options& options = {});

// --- JSON -> C++ deserializers ---

// Holds a reconstructed C++ pipeline specification & concrete buffers loaded from a `DiffCase` JSON.
struct LoadedDiffCase {
  std::string name;
  node_context ctx;
  std::vector<var> args;
  std::vector<buffer_expr_ptr> inputs;
  std::vector<buffer_expr_ptr> outputs;
  std::vector<buffer_expr_ptr> all_buffers;
  std::vector<std::unique_ptr<func>> funcs;
  loop_nest loops;
  std::vector<std::pair<var, expr>> lets;
  build_options options;

  std::vector<index_t> arg_vals;
  std::vector<raw_buffer_ptr> in_bufs;
  std::vector<raw_buffer_ptr> out_bufs;
};

LoadedDiffCase load_diff_case_from_json(const JsonValue& j);

}  // namespace slinky::diff_test

#endif  // SLINKY_PROOFS_DIFF_TEST_IR_JSON_H
