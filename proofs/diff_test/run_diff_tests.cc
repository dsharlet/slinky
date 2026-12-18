#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "proofs/diff_test/ir_json.h"
#include "proofs/diff_test/json_util.h"
#include "proofs/diff_test/op_catalog.h"
#include "slinky/base/thread_pool_impl.h"
#include "slinky/builder/pipeline.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/pipeline.h"

namespace fs = std::filesystem;

namespace slinky::diff_test {
namespace {

std::string read_file(const fs::path& p) {
  std::ifstream ifs(p);
  if (!ifs) throw std::runtime_error("failed to open file for reading: " + p.string());
  std::ostringstream ss;
  ss << ifs.rdbuf();
  return ss.str();
}

void write_file(const fs::path& p, const std::string& content) {
  std::ofstream ofs(p);
  if (!ofs) throw std::runtime_error("failed to open file for writing: " + p.string());
  ofs << content;
}

int run_subprocess(const std::vector<std::string>& argv) {
  pid_t pid = fork();
  if (pid < 0) throw std::runtime_error("fork failed");
  if (pid == 0) {
    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& s : argv) c_argv.push_back(const_cast<char*>(s.c_str()));
    c_argv.push_back(nullptr);
    execv(c_argv[0], c_argv.data());
    std::perror("execv");
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) throw std::runtime_error("waitpid failed");
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return 128;
}

raw_buffer_ptr make_i32_buf(const std::vector<std::pair<index_t, index_t>>& bounds,
                            std::function<std::int32_t(const std::vector<index_t>&)> init = nullptr) {
  std::vector<dim> dims;
  dims.reserve(bounds.size());
  index_t stride = sizeof(std::int32_t);
  for (const auto& [lo, hi] : bounds) {
    dims.emplace_back(lo, hi, stride, dim::unfolded);
    stride *= (hi >= lo ? (hi - lo + 1) : 0);
  }
  raw_buffer_ptr buf = raw_buffer::make(dims.size(), sizeof(std::int32_t), dims.empty() ? nullptr : dims.data());
  if (buf->base && buf->size_bytes() > 0) std::memset(buf->base, 0, buf->size_bytes());
  if (init) {
    for_each_coord(*buf, [&](const std::vector<index_t>& c) { write_i32(*buf, c, init(c)); });
  }
  return buf;
}

func make_named_call(const std::string& name, std::vector<func::input> ins, std::vector<func::output> outs,
                     std::vector<expr> scalars = {}, int allow_in_place = 0,
                     int min_rank = std::numeric_limits<int>::max()) {
  call_stmt::attributes attrs;
  attrs.name = name;
  attrs.allow_in_place = allow_in_place;
  attrs.min_rank = min_rank;
  return func(make_catalog_callable(name), std::move(ins), std::move(outs), std::move(scalars), std::move(attrs));
}

struct CanonicalSpec {
  std::string name;
  bool check_concurrent = false;
  JsonValue case_json;
};

// Evaluate a C++ pipeline, serialize its spec + C++ outputs + lowered `stmt` AST into a `DiffCase` JSON.
JsonValue run_cpp_and_export(
    const std::string& name,
    node_context& ctx,
    const std::vector<var>& args,
    const std::vector<buffer_expr_ptr>& inputs,
    const std::vector<buffer_expr_ptr>& outputs,
    const std::vector<buffer_expr_ptr>& all_buffers,
    const std::vector<const func*>& funcs,
    const loop_nest& loops,
    const std::vector<std::pair<var, expr>>& lets,
    const build_options& options,
    const std::vector<index_t>& arg_vals,
    const std::vector<raw_buffer_ptr>& in_bufs,
    const std::vector<raw_buffer_ptr>& out_bufs,
    thread_pool_impl& pool,
    bool check_concurrent) {
  pipeline p = build_pipeline(ctx, args, inputs, outputs, loops, lets, options);

  eval_config cfg;
  cfg.thread_pool = &pool;
  cfg.check_failed = [&](const expr&) {
    throw std::runtime_error("C++ check_failed during evaluate of " + name);
  };
  cfg.call_failed = [&](const call_stmt*) {
    throw std::runtime_error("C++ call_failed during evaluate of " + name);
  };
  eval_context ectx;
  ectx.config = &cfg;

  std::vector<const raw_buffer*> in_ptrs, out_ptrs;
  for (const auto& b : in_bufs) in_ptrs.push_back(b.get());
  for (const auto& b : out_bufs) out_ptrs.push_back(b.get());

  index_t rc = p.evaluate(
      span<index_t>(const_cast<index_t*>(arg_vals.data()), arg_vals.size()),
      span<const raw_buffer*>(in_ptrs.data(), in_ptrs.size()),
      span<const raw_buffer*>(out_ptrs.data(), out_ptrs.size()),
      ectx);
  if (rc != 0) {
    throw std::runtime_error("C++ pipeline::evaluate returned non-zero (" + std::to_string(rc) + ") for " + name);
  }

  JsonValue::Array j_args, j_in_bufs, j_out_bufs, j_cpp_outs;
  for (index_t a : arg_vals) j_args.push_back(static_cast<std::int64_t>(a));
  for (const auto& b : in_bufs) j_in_bufs.push_back(concrete_buf_to_json(*b, true));
  for (const auto& b : out_bufs) {
    j_out_bufs.push_back(concrete_buf_to_json(*b, false));
    j_cpp_outs.push_back(concrete_buf_to_json(*b, true));
  }

  JsonValue spec_j = pipeline_spec_to_json(args, inputs, outputs, all_buffers, funcs, loops, lets, options);
  return JsonValue::object({
      {"schema_version", 1},
      {"name", name},
      {"spec", std::move(spec_j)},
      {"args", std::move(j_args)},
      {"in_bufs", std::move(j_in_bufs)},
      {"out_bufs", std::move(j_out_bufs)},
      {"cpp_build_ok", true},
      {"cpp_outputs", std::move(j_cpp_outs)},
      {"cpp_pipeline", pipeline_to_json(p)},
      {"check_concurrent", check_concurrent},
  });
}

// Build 12 canonical hand-crafted C++ pipelines covering all major Slinky features.
JsonValue::Array build_canonical_cases(thread_pool_impl& pool) {
  JsonValue::Array cases;

  // 1. 1D tiled elementwise: mul2 -> add1
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 1, sizeof(std::int32_t));
    auto mid = buffer_expr::make(ctx, "mid", 1, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 1, sizeof(std::int32_t));
    var x(ctx, "x");
    func f0 = make_named_call("mul2", {{in, {point(x)}}}, {{mid, {x}}});
    func f1 = make_named_call("add1", {{mid, {point(x)}}}, {{out, {x}}});
    loop_nest loops;
    loop_ref lx = loops.add_loop({out, x}, 3);
    loops.place(mid, lx);
    auto in_b = make_i32_buf({{0, 11}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] + 10); });
    auto out_b = make_i32_buf({{0, 11}});
    cases.push_back(run_cpp_and_export("cpp_elementwise_1d", ctx, {}, {in}, {out}, {in, mid, out}, {&f0, &f1},
                                       loops, {}, {}, {}, {in_b}, {out_b}, pool, false));
  }

  // 2. 2D sliding-window + ring-folded stencil: add1 -> sum3x3
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(std::int32_t));
    auto mid = buffer_expr::make(ctx, "mid", 2, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var x(ctx, "x"), y(ctx, "y");
    func f0 = make_named_call("add1", {{in, {point(x), point(y)}}}, {{mid, {x, y}}});
    func f1 = make_named_call("sum3x3", {{mid, {bounds(x - 1, x + 1), bounds(y - 1, y + 1)}}}, {{out, {x, y}}});
    loop_nest loops;
    loop_ref ly = loops.add_loop({out, y}, 1);
    loops.place(mid, ly);
    loops.store(mid, loops.root());
    auto in_b = make_i32_buf({{-1, 5}, {-1, 6}},
                             [](const auto& c) { return static_cast<std::int32_t>(c[0] + 7 * c[1] + 3); });
    auto out_b = make_i32_buf({{0, 4}, {0, 5}});
    cases.push_back(run_cpp_and_export("cpp_stencil_2d_slide_fold", ctx, {}, {in}, {out}, {in, mid, out}, {&f0, &f1},
                                       loops, {}, {}, {}, {in_b}, {out_b}, pool, false));
  }

  // 3. 2D sliding stencil with symbolic step argument
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(std::int32_t));
    auto mid = buffer_expr::make(ctx, "mid", 2, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var x(ctx, "x"), y(ctx, "y"), step(ctx, "step");
    func f0 = make_named_call("add1", {{in, {point(x), point(y)}}}, {{mid, {x, y}}});
    func f1 = make_named_call("sum3x3", {{mid, {bounds(x - 1, x + 1), bounds(y - 1, y + 1)}}}, {{out, {x, y}}});
    loop_nest loops;
    loop_ref ly = loops.add_loop({out, y}, expr(step));
    loops.place(mid, ly);
    loops.store(mid, loops.root());
    auto in_b = make_i32_buf({{-1, 4}, {-1, 6}},
                             [](const auto& c) { return static_cast<std::int32_t>(2 * c[0] - c[1] + 5); });
    auto out_b = make_i32_buf({{0, 3}, {0, 5}});
    cases.push_back(run_cpp_and_export("cpp_stencil_2d_symbolic_step", ctx, {step}, {in}, {out}, {in, mid, out},
                                       {&f0, &f1}, loops, {}, {}, {2}, {in_b}, {out_b}, pool, false));
  }

  // 4. 2D parallel pipelined sliding stencil (triggers semaphores & init_semaphores!)
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(std::int32_t));
    auto mid = buffer_expr::make(ctx, "mid", 2, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var x(ctx, "x"), y(ctx, "y");
    func f0 = make_named_call("add1", {{in, {point(x), point(y)}}}, {{mid, {x, y}}});
    func f1 = make_named_call("sum3x3", {{mid, {bounds(x - 1, x + 1), bounds(y - 1, y + 1)}}}, {{out, {x, y}}});
    loop_nest loops;
    loop_ref ly = loops.add_loop({out, y}, 1, loop::parallel);
    loops.place(mid, ly);
    loops.store(mid, loops.root());
    auto in_b = make_i32_buf({{-1, 4}, {-1, 5}},
                             [](const auto& c) { return static_cast<std::int32_t>(c[0] * 3 + c[1] + 1); });
    auto out_b = make_i32_buf({{0, 3}, {0, 4}});
    cases.push_back(run_cpp_and_export("cpp_stencil_2d_parallel_pipelined", ctx, {}, {in}, {out}, {in, mid, out},
                                       {&f0, &f1}, loops, {}, {}, {}, {in_b}, {out_b}, pool, true));
  }

  // 5. 2D data-parallel diamond DAG
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(std::int32_t));
    auto a = buffer_expr::make(ctx, "a", 2, sizeof(std::int32_t));
    auto b = buffer_expr::make(ctx, "b", 2, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var x(ctx, "x"), y(ctx, "y");
    func fa = make_named_call("add1", {{in, {point(x), point(y)}}}, {{a, {x, y}}});
    func fb = make_named_call("mul2", {{in, {point(x), point(y)}}}, {{b, {x, y}}});
    func fo = make_named_call("bin_add", {{a, {point(x), point(y)}}, {b, {point(x), point(y)}}}, {{out, {x, y}}});
    loop_nest loops;
    loop_ref ly = loops.add_loop({out, y}, 2, loop::parallel);
    loops.place(a, ly);
    loops.place(b, ly);
    auto in_b = make_i32_buf({{0, 4}, {0, 5}},
                             [](const auto& c) { return static_cast<std::int32_t>(c[0] - 2 * c[1] + 4); });
    auto out_b = make_i32_buf({{0, 4}, {0, 5}});
    cases.push_back(run_cpp_and_export("cpp_diamond_parallel", ctx, {}, {in}, {out}, {in, a, b, out}, {&fa, &fb, &fo},
                                       loops, {}, {}, {}, {in_b}, {out_b}, pool, true));
  }

  // 6. 2D nested loop_nest with hoisted 1D producer (mirrors loop_nest.cc)
  {
    node_context ctx;
    auto x_buf = buffer_expr::make(ctx, "x", 2, sizeof(std::int32_t));
    auto w_buf = buffer_expr::make(ctx, "w", 1, sizeof(std::int32_t));
    auto w_packed = buffer_expr::make(ctx, "w_packed", 1, sizeof(std::int32_t));
    auto scaled = buffer_expr::make(ctx, "scaled", 2, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var d0(ctx, "d0"), d1(ctx, "d1"), s(ctx, "scale");
    func fp = make_named_call("mul2", {{w_buf, {point(d0)}}}, {{w_packed, {d0}}});
    func fs = make_named_call("scale_bias", {{x_buf, {point(d0), point(d1)}}, {w_packed, {point(d0)}}},
                              {{scaled, {d0, d1}}}, {expr(s)});
    func fo = make_named_call("add1", {{scaled, {point(d0), point(d1)}}}, {{out, {d0, d1}}});
    loop_nest loops;
    loop_ref l0 = loops.add_loop({out, d0}, 2);
    loops.add_loop(l0, {out, d1}, 3);
    loops.place(w_packed, l0);
    auto xb = make_i32_buf({{0, 5}, {0, 5}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] + c[1]); });
    auto wb = make_i32_buf({{0, 5}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] * 2 - 3); });
    auto ob = make_i32_buf({{0, 5}, {0, 5}});
    cases.push_back(run_cpp_and_export("cpp_scale_bias_2d_hoisted", ctx, {s}, {x_buf, w_buf}, {out},
                                       {x_buf, w_buf, w_packed, scaled, out}, {&fp, &fs, &fo}, loops, {}, {}, {3},
                                       {xb, wb}, {ob}, pool, false));
  }

  // 7a. Padded copy from internal producer (constant scalar pad + input_crop, full checks) -> stencil3_1d
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 1, sizeof(std::int32_t));
    auto src = buffer_expr::make(ctx, "src", 1, sizeof(std::int32_t));
    auto pad = buffer_expr::make_scalar<std::int32_t>(ctx, "pad", -5);
    auto padded = buffer_expr::make(ctx, "padded", 1, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 1, sizeof(std::int32_t));
    var x(ctx, "x");
    func fpre = make_named_call("add1", {{in, {point(x)}}}, {{src, {x}}});
    func::input src_in;
    src_in.buffer = src;
    src_in.bounds = {point(x)};
    src_in.input_crop = {bounds(0, 7)};
    func fpad = func::make_copy(src_in, {padded, {x}}, {pad, {}});
    func fout = make_named_call("stencil3_1d", {{padded, {bounds(x - 1, x + 1)}}}, {{out, {x}}});
    loop_nest loops;
    loop_ref lx = loops.add_loop({out, x}, 3);
    loops.place(padded, lx);
    auto in_b = make_i32_buf({{0, 7}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] * 4 + 1); });
    auto out_b = make_i32_buf({{0, 7}});
    cases.push_back(run_cpp_and_export("cpp_padded_copy_internal_stencil", ctx, {}, {in}, {out},
                                       {in, src, pad, padded, out}, {&fpre, &fpad, &fout}, loops, {}, {}, {},
                                       {in_b}, {out_b}, pool, false));
  }

  // 7b. Padded copy from external input (`no_checks = true`, out-of-bounds falls back to pad) -> stencil3_1d
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 1, sizeof(std::int32_t));
    auto pad = buffer_expr::make_scalar<std::int32_t>(ctx, "pad", -5);
    auto padded = buffer_expr::make(ctx, "padded", 1, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 1, sizeof(std::int32_t));
    var x(ctx, "x");
    func fpad = func::make_copy({in, {point(x)}}, {padded, {x}}, {pad, {}});
    func fout = make_named_call("stencil3_1d", {{padded, {bounds(x - 1, x + 1)}}}, {{out, {x}}});
    loop_nest loops;
    loop_ref lx = loops.add_loop({out, x}, 3);
    loops.place(padded, lx);
    build_options opts;
    opts.no_checks = true;
    auto in_b = make_i32_buf({{0, 7}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] * 4 + 1); });
    auto out_b = make_i32_buf({{0, 7}});
    cases.push_back(run_cpp_and_export("cpp_padded_copy_external_nochecks", ctx, {}, {in}, {out},
                                       {in, pad, padded, out}, {&fpad, &fout}, loops, {}, opts, {},
                                       {in_b}, {out_b}, pool, false));
  }

  // 8. make_concat of two internal producers (backward alias into output)
  {
    node_context ctx;
    auto in0 = buffer_expr::make(ctx, "in0", 1, sizeof(std::int32_t));
    auto in1 = buffer_expr::make(ctx, "in1", 1, sizeof(std::int32_t));
    auto p0 = buffer_expr::make(ctx, "p0", 1, sizeof(std::int32_t));
    auto p1 = buffer_expr::make(ctx, "p1", 1, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 1, sizeof(std::int32_t));
    var x(ctx, "x");
    func f0 = make_named_call("add1", {{in0, {point(x)}}}, {{p0, {x}}});
    func f1 = make_named_call("mul2", {{in1, {point(x)}}}, {{p1, {x}}});
    func fcat = func::make_concat({p0, p1}, {out, {x}}, 0, {0, 4, 9});
    loop_nest loops;
    auto b0 = make_i32_buf({{0, 3}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] + 10); });
    auto b1 = make_i32_buf({{0, 4}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] - 2); });
    auto ob = make_i32_buf({{0, 8}});
    cases.push_back(run_cpp_and_export("cpp_concat_backward_alias", ctx, {}, {in0, in1}, {out},
                                       {in0, in1, p0, p1, out}, {&f0, &f1, &fcat}, loops, {}, {}, {}, {b0, b1}, {ob},
                                       pool, false));
  }

  // 9. make_stack of two internal 1D producers into 2D output
  {
    node_context ctx;
    auto in0 = buffer_expr::make(ctx, "in0", 1, sizeof(std::int32_t));
    auto in1 = buffer_expr::make(ctx, "in1", 1, sizeof(std::int32_t));
    auto p0 = buffer_expr::make(ctx, "p0", 1, sizeof(std::int32_t));
    auto p1 = buffer_expr::make(ctx, "p1", 1, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var x(ctx, "x"), y(ctx, "y");
    func f0 = make_named_call("add1", {{in0, {point(x)}}}, {{p0, {x}}});
    func f1 = make_named_call("neg", {{in1, {point(x)}}}, {{p1, {x}}});
    func fstk = func::make_stack({p0, p1}, {out, {x, y}}, 1);
    loop_nest loops;
    auto b0 = make_i32_buf({{0, 5}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] + 2); });
    auto b1 = make_i32_buf({{0, 5}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] * 3); });
    auto ob = make_i32_buf({{0, 5}, {0, 1}});
    cases.push_back(run_cpp_and_export("cpp_stack_backward_alias", ctx, {}, {in0, in1}, {out},
                                       {in0, in1, p0, p1, out}, {&f0, &f1, &fstk}, loops, {}, {}, {}, {b0, b1}, {ob},
                                       pool, false));
  }

  // 10. 2D transpose copy -> add1
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(std::int32_t));
    auto tr = buffer_expr::make(ctx, "tr", 2, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var x(ctx, "x"), y(ctx, "y");
    func ftr = func::make_copy({in, {point(y), point(x)}}, {tr, {x, y}});
    func fo = make_named_call("add1", {{tr, {point(x), point(y)}}}, {{out, {x, y}}});
    loop_nest loops;
    auto ib = make_i32_buf({{0, 3}, {0, 4}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] * 10 + c[1]); });
    auto ob = make_i32_buf({{0, 4}, {0, 3}});
    cases.push_back(run_cpp_and_export("cpp_transpose_alias", ctx, {}, {in}, {out}, {in, tr, out}, {&ftr, &fo},
                                       loops, {}, {}, {}, {ib}, {ob}, pool, false));
  }

  // 11. In-place buffer reuse chain (`allow_in_place = 1`)
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 1, sizeof(std::int32_t));
    auto a = buffer_expr::make(ctx, "a", 1, sizeof(std::int32_t));
    auto b = buffer_expr::make(ctx, "b", 1, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 1, sizeof(std::int32_t));
    var x(ctx, "x");
    func f0 = make_named_call("mul2", {{in, {point(x)}}}, {{a, {x}}}, {}, 0);
    func f1 = make_named_call("add1", {{a, {point(x)}}}, {{b, {x}}}, {}, 1);
    func f2 = make_named_call("neg", {{b, {point(x)}}}, {{out, {x}}}, {}, 1);
    loop_nest loops;
    auto ib = make_i32_buf({{0, 9}}, [](const auto& c) { return static_cast<std::int32_t>(c[0] - 4); });
    auto ob = make_i32_buf({{0, 9}});
    cases.push_back(run_cpp_and_export("cpp_inplace_chain", ctx, {}, {in}, {out}, {in, a, b, out}, {&f0, &f1, &f2},
                                       loops, {}, {}, {}, {ib}, {ob}, pool, false));
  }

  // 12. Unchecked pipeline (`options.no_checks = true`)
  {
    node_context ctx;
    auto in = buffer_expr::make(ctx, "in", 2, sizeof(std::int32_t));
    auto mid = buffer_expr::make(ctx, "mid", 2, sizeof(std::int32_t));
    auto out = buffer_expr::make(ctx, "out", 2, sizeof(std::int32_t));
    var x(ctx, "x"), y(ctx, "y");
    func f0 = make_named_call("add1", {{in, {point(x), point(y)}}}, {{mid, {x, y}}});
    func f1 = make_named_call("sum3x3", {{mid, {bounds(x - 1, x + 1), bounds(y - 1, y + 1)}}}, {{out, {x, y}}});
    loop_nest loops;
    loop_ref ly = loops.add_loop({out, y}, 2);
    loops.place(mid, ly);
    loops.store(mid, loops.root());
    build_options opts;
    opts.no_checks = true;
    auto in_b = make_i32_buf({{-1, 4}, {-1, 4}},
                             [](const auto& c) { return static_cast<std::int32_t>(c[0] + c[1] * 3); });
    auto out_b = make_i32_buf({{0, 3}, {0, 3}});
    cases.push_back(run_cpp_and_export("cpp_no_checks_stencil", ctx, {}, {in}, {out}, {in, mid, out}, {&f0, &f1},
                                       loops, {}, opts, {}, {in_b}, {out_b}, pool, false));
  }

  return cases;
}

// Execute a single loaded fuzz case in C++ and enrich its JSON object with `cpp_build_ok`,
// `cpp_outputs`, and `cpp_pipeline`.
void execute_fuzz_case_in_cpp(JsonValue& case_json, thread_pool_impl& pool) {
  LoadedDiffCase dc = load_diff_case_from_json(case_json);
  pipeline p = build_pipeline(dc.ctx, dc.args, dc.inputs, dc.outputs, dc.loops, dc.lets, dc.options);

  eval_config cfg;
  cfg.thread_pool = &pool;
  cfg.check_failed = [&](const expr&) {
    throw std::runtime_error("C++ check_failed during fuzz evaluate of " + dc.name);
  };
  cfg.call_failed = [&](const call_stmt*) {
    throw std::runtime_error("C++ call_failed during fuzz evaluate of " + dc.name);
  };
  eval_context ectx;
  ectx.config = &cfg;

  std::vector<const raw_buffer*> in_ptrs, out_ptrs;
  for (const auto& b : dc.in_bufs) in_ptrs.push_back(b.get());
  for (const auto& b : dc.out_bufs) out_ptrs.push_back(b.get());

  index_t rc = p.evaluate(
      span<index_t>(dc.arg_vals.data(), dc.arg_vals.size()),
      span<const raw_buffer*>(in_ptrs.data(), in_ptrs.size()),
      span<const raw_buffer*>(out_ptrs.data(), out_ptrs.size()),
      ectx);
  if (rc != 0) {
    throw std::runtime_error("C++ evaluate returned " + std::to_string(rc) + " for fuzz case " + dc.name);
  }

  JsonValue::Array cpp_outs;
  for (const auto& b : dc.out_bufs) cpp_outs.push_back(concrete_buf_to_json(*b, true));
  case_json.set("cpp_build_ok", true);
  case_json.set("cpp_outputs", std::move(cpp_outs));
  case_json.set("cpp_pipeline", pipeline_to_json(p));
}

}  // namespace
}  // namespace slinky::diff_test

int main(int argc, char** argv) {
  using namespace slinky::diff_test;

  std::string oracle_path;
  int fuzz_cases = 100;
  std::uint64_t seed = 1337;
  fs::path work_dir = fs::temp_directory_path() / "slinky_diff_test_work";
  bool keep_artifacts = false;
  bool run_canonical = true;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--oracle" && i + 1 < argc) {
      oracle_path = argv[++i];
    } else if (arg == "--fuzz-cases" && i + 1 < argc) {
      fuzz_cases = std::stoi(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      seed = std::stoull(argv[++i]);
    } else if (arg == "--work-dir" && i + 1 < argc) {
      work_dir = argv[++i];
    } else if (arg == "--keep-artifacts") {
      keep_artifacts = true;
    } else if (arg == "--only-fuzz") {
      run_canonical = false;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n"
                << "Usage: run_diff_tests --oracle <path/to/slinky_oracle> [--fuzz-cases N] [--seed S] [--only-fuzz]\n";
      return 2;
    }
  }

  if (oracle_path.empty()) {
    std::cerr << "Error: --oracle <path/to/slinky_oracle> is required.\n";
    return 2;
  }

  fs::create_directories(work_dir);
  slinky::thread_pool_impl pool(4);

  try {
    // --- Part 1: Canonical hand-crafted C++ pipelines ---
    if (run_canonical) {
      std::cout << "=== Part 1: Canonical C++ Pipelines (oracle + exec-cpp-stmt) ===\n";
      JsonValue::Array canonical = build_canonical_cases(pool);
      fs::path canonical_path = work_dir / "canonical_cases.json";
      write_file(canonical_path, JsonValue::array(std::move(canonical)).dump());

      int rc1 = run_subprocess({oracle_path, "--mode=oracle", canonical_path.string()});
      int rc2 = run_subprocess({oracle_path, "--mode=exec-cpp-stmt", canonical_path.string()});
      if (rc1 != 0 || rc2 != 0) {
        std::cerr << "[FAIL] Canonical differential tests failed (oracle=" << rc1
                  << ", exec-cpp-stmt=" << rc2 << "). Artifacts kept at " << canonical_path << "\n";
        return 1;
      }
    }

    // --- Part 2: Seeded Differential Fuzz Corpus ---
    if (fuzz_cases > 0) {
      std::cout << "\n=== Part 2: Seeded Fuzz Corpus (" << fuzz_cases << " cases, seed=" << seed
                << ", oracle + exec-cpp-stmt) ===\n";
      fs::path fuzz_in_path = work_dir / "fuzz_generated.json";
      fs::path fuzz_out_path = work_dir / "fuzz_cpp_results.json";
      int rc_gen = run_subprocess({
          oracle_path,
          "--mode=fuzz",
          "--seed=" + std::to_string(seed),
          "--count=" + std::to_string(fuzz_cases),
          "--out=" + fuzz_in_path.string(),
      });
      if (rc_gen != 0) {
        std::cerr << "[FAIL] slinky_oracle --mode=fuzz exited with " << rc_gen << "\n";
        return 1;
      }

      JsonValue fuzz_arr = JsonValue::parse(read_file(fuzz_in_path));
      for (auto& case_json : fuzz_arr.as_arr()) {
        execute_fuzz_case_in_cpp(case_json, pool);
      }
      write_file(fuzz_out_path, fuzz_arr.dump());

      int rc3 = run_subprocess({oracle_path, "--mode=oracle", fuzz_out_path.string()});
      int rc4 = run_subprocess({oracle_path, "--mode=exec-cpp-stmt", fuzz_out_path.string()});
      if (rc3 != 0 || rc4 != 0) {
        std::cerr << "[FAIL] Fuzz differential tests failed (oracle=" << rc3
                  << ", exec-cpp-stmt=" << rc4 << "). Artifacts kept at " << fuzz_out_path << "\n";
        return 1;
      }
    }

    if (!keep_artifacts) {
      std::error_code ec;
      fs::remove_all(work_dir, ec);
    }

    std::cout << "\n[PASS] All C++ <-> Lean differential tests (canonical + " << fuzz_cases
              << " fuzz cases, both --mode=oracle and --mode=exec-cpp-stmt) passed!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[ERROR] Exception in run_diff_tests: " << e.what() << "\n";
    return 1;
  }
}
