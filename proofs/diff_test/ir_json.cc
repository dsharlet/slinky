#include "proofs/diff_test/ir_json.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "proofs/diff_test/op_catalog.h"

namespace slinky::diff_test {

namespace {

std::string memory_type_to_str(memory_type m) {
  switch (m) {
    case memory_type::automatic: return "automatic";
    case memory_type::stack: return "stack";
    case memory_type::heap: return "heap";
    default: throw std::runtime_error("unknown memory_type");
  }
}

memory_type str_to_memory_type(const std::string& s) {
  if (s == "automatic") return memory_type::automatic;
  if (s == "stack") return memory_type::stack;
  if (s == "heap") return memory_type::heap;
  throw std::runtime_error("unknown memory_type string: " + s);
}

std::string intrinsic_to_str(intrinsic fn) {
  switch (fn) {
    case intrinsic::abs: return "abs";
    case intrinsic::and_then: return "and_then";
    case intrinsic::or_else: return "or_else";
    case intrinsic::buffer_at: return "buffer_at";
    case intrinsic::buffer_size_bytes: return "buffer_size_bytes";
    case intrinsic::semaphore_init: return "semaphore_init";
    case intrinsic::semaphore_signal: return "semaphore_signal";
    case intrinsic::semaphore_wait: return "semaphore_wait";
    case intrinsic::wait_for: return "wait_for";
    case intrinsic::trace_begin: return "trace_begin";
    case intrinsic::trace_end: return "trace_end";
    case intrinsic::free: return "free";
    case intrinsic::validate_buffer: return "validate_buffer";
    case intrinsic::none: throw std::runtime_error("unexpected intrinsic::none");
    default:
      throw std::runtime_error("unsupported intrinsic: " + std::to_string(static_cast<int>(fn)));
  }
}

intrinsic str_to_intrinsic(const std::string& s) {
  if (s == "abs") return intrinsic::abs;
  if (s == "and_then") return intrinsic::and_then;
  if (s == "or_else") return intrinsic::or_else;
  if (s == "buffer_at") return intrinsic::buffer_at;
  if (s == "buffer_size_bytes") return intrinsic::buffer_size_bytes;
  if (s == "semaphore_init") return intrinsic::semaphore_init;
  if (s == "semaphore_signal") return intrinsic::semaphore_signal;
  if (s == "semaphore_wait") return intrinsic::semaphore_wait;
  if (s == "wait_for") return intrinsic::wait_for;
  if (s == "trace_begin") return intrinsic::trace_begin;
  if (s == "trace_end") return intrinsic::trace_end;
  if (s == "free") return intrinsic::free;
  if (s == "validate_buffer") return intrinsic::validate_buffer;
  throw std::runtime_error("unknown intrinsic string: " + s);
}

JsonValue buffer_field_to_json(buffer_field f, int dim) {
  switch (f) {
    case buffer_field::rank:
      return JsonValue::object({{"kind", "rank"}});
    case buffer_field::elem_size:
      return JsonValue::object({{"kind", "elem_size"}});
    case buffer_field::min:
      return JsonValue::object({{"kind", "min"}, {"dim", dim}});
    case buffer_field::max:
      return JsonValue::object({{"kind", "max"}, {"dim", dim}});
    case buffer_field::stride:
      return JsonValue::object({{"kind", "stride"}, {"dim", dim}});
    case buffer_field::fold_factor:
      return JsonValue::object({{"kind", "fold_factor"}, {"dim", dim}});
    case buffer_field::none:
      throw std::runtime_error("unexpected buffer_field::none");
    default:
      throw std::runtime_error("unsupported buffer_field");
  }
}

JsonValue call_attrs_to_json(const call_stmt::attributes& attrs) {
  JsonValue min_rank = (attrs.min_rank == std::numeric_limits<int>::max())
                           ? JsonValue(nullptr)
                           : JsonValue(attrs.min_rank);
  return JsonValue::object({
      {"allow_in_place", attrs.allow_in_place},
      {"min_rank", std::move(min_rank)},
      {"name", attrs.name},
  });
}

class ExprSerializer : public expr_visitor {
public:
  JsonValue out;

  JsonValue convert(const expr& e) {
    if (!e.defined()) return JsonValue(nullptr);
    e.accept(this);
    return std::move(out);
  }

  void visit(const variable* op) override {
    if (op->field == buffer_field::none) {
      out = JsonValue::object({{"tag", "var"}, {"sym", op->sym.id}});
    } else {
      out = JsonValue::object({
          {"tag", "buf_field"},
          {"sym", op->sym.id},
          {"field", buffer_field_to_json(op->field, op->dim)},
      });
    }
  }

  void visit(const constant* op) override {
    out = JsonValue::object({{"tag", "const"}, {"val", static_cast<std::int64_t>(op->value)}});
  }

  void visit(const constant_buffer* op) override {
    if (!op->value) throw std::runtime_error("null constant_buffer value");
    out = JsonValue::object({{"tag", "const_buf"}, {"buf", const_buffer_to_json(*op->value)}});
  }

  void visit(const let* op) override {
    JsonValue::Array lets;
    lets.reserve(op->lets.size());
    for (const auto& [v, val] : op->lets) {
      lets.push_back(JsonValue::object({{"sym", v.id}, {"val", convert(val)}}));
    }
    out = JsonValue::object({{"tag", "let"}, {"lets", std::move(lets)}, {"body", convert(op->body)}});
  }

  void visit_bin(const char* name, const binary_op* op) {
    out = JsonValue::object({
        {"tag", "bin_op"},
        {"op", name},
        {"a", convert(op->a)},
        {"b", convert(op->b)},
    });
  }

  void visit(const add* op) override { visit_bin("add", op); }
  void visit(const sub* op) override { visit_bin("sub", op); }
  void visit(const mul* op) override { visit_bin("mul", op); }
  void visit(const div* op) override { visit_bin("div", op); }
  void visit(const mod* op) override { visit_bin("mod", op); }
  void visit(const class min* op) override { visit_bin("min", op); }
  void visit(const class max* op) override { visit_bin("max", op); }
  void visit(const equal* op) override { visit_bin("eq", op); }
  void visit(const not_equal* op) override { visit_bin("ne", op); }
  void visit(const less* op) override { visit_bin("lt", op); }
  void visit(const less_equal* op) override { visit_bin("le", op); }
  void visit(const logical_and* op) override { visit_bin("and", op); }
  void visit(const logical_or* op) override { visit_bin("or", op); }

  void visit(const logical_not* op) override {
    out = JsonValue::object({{"tag", "not"}, {"a", convert(op->a)}});
  }

  void visit(const class select* op) override {
    out = JsonValue::object({
        {"tag", "select"},
        {"cond", convert(op->condition)},
        {"t", convert(op->true_value)},
        {"f", convert(op->false_value)},
    });
  }

  void visit(const call* op) override {
    if (op->intrinsic == intrinsic::none) {
      throw std::runtime_error("cannot serialize opaque non-intrinsic call expr");
    }
    JsonValue::Array args;
    args.reserve(op->args.size());
    for (const expr& a : op->args) {
      args.push_back(opt_expr_to_json(a));
    }
    out = JsonValue::object({
        {"tag", "intrinsic"},
        {"fn", intrinsic_to_str(op->intrinsic)},
        {"args", std::move(args)},
    });
  }
};

class StmtSerializer : public stmt_visitor {
public:
  JsonValue out;

  JsonValue convert(const stmt& s) {
    if (!s.defined()) return JsonValue::object({{"tag", "nop"}});
    s.accept(this);
    return std::move(out);
  }

  void visit(const call_stmt* op) override {
    call_stmt::attributes attrs = op->attrs ? *op->attrs : call_stmt::attributes{};
    JsonValue::Array ins;
    for (var v : op->inputs) {
      if (v.defined()) ins.push_back(v.id);
    }
    JsonValue::Array outs;
    for (var v : op->outputs) {
      if (v.defined()) outs.push_back(v.id);
    }
    JsonValue::Array scalars;
    for (const expr& e : op->scalars) {
      scalars.push_back(expr_to_json(e));
    }
    int op_id = op_name_to_id(attrs.name);
    out = JsonValue::object({
        {"tag", "call_stmt"},
        {"op_id", op_id},
        {"op_name", attrs.name},
        {"inputs", std::move(ins)},
        {"outputs", std::move(outs)},
        {"scalars", std::move(scalars)},
        {"attrs", call_attrs_to_json(attrs)},
    });
  }

  void visit(const copy_stmt* op) override {
    JsonValue::Array src_x;
    for (const expr& e : op->src_x) src_x.push_back(expr_to_json(e));
    JsonValue::Array dst_x;
    for (var v : op->dst_x) dst_x.push_back(v.id);
    JsonValue pad = op->pad.defined() ? JsonValue(op->pad.id) : JsonValue(nullptr);
    out = JsonValue::object({
        {"tag", "copy_stmt"},
        {"copy_op_id", nullptr},
        {"src", op->src.id},
        {"src_x", std::move(src_x)},
        {"dst", op->dst.id},
        {"dst_x", std::move(dst_x)},
        {"pad", std::move(pad)},
    });
  }

  void visit(const let_stmt* op) override {
    JsonValue::Array lets;
    for (const auto& [v, val] : op->lets) {
      lets.push_back(JsonValue::object({{"sym", v.id}, {"val", expr_to_json(val)}}));
    }
    JsonValue max_sym = (op->max_symbol_id >= 0) ? JsonValue(op->max_symbol_id) : JsonValue(nullptr);
    out = JsonValue::object({
        {"tag", "let_stmt"},
        {"lets", std::move(lets)},
        {"body", convert(op->body)},
        {"is_closure", op->is_closure},
        {"is_constant", op->is_constant},
        {"max_symbol_id", std::move(max_sym)},
    });
  }

  void visit(const block* op) override {
    JsonValue::Array ss;
    ss.reserve(op->stmts.size());
    for (const stmt& s : op->stmts) ss.push_back(convert(s));
    out = JsonValue::object({{"tag", "block"}, {"stmts", std::move(ss)}});
  }

  void visit(const loop* op) override {
    out = JsonValue::object({
        {"tag", "loop"},
        {"sym", op->sym.id},
        {"max_workers", expr_to_json(op->max_workers)},
        {"bounds", interval_expr_to_json(op->bounds)},
        {"step", opt_expr_to_json(op->step)},
        {"body", convert(op->body)},
    });
  }

  void visit(const allocate* op) override {
    JsonValue::Array dims;
    for (const dim_expr& d : op->dims) dims.push_back(dim_expr_to_json(d));
    out = JsonValue::object({
        {"tag", "allocate"},
        {"sym", op->sym.id},
        {"storage", memory_type_to_str(op->storage)},
        {"elem_size", expr_to_json(op->elem_size)},
        {"dims", std::move(dims)},
        {"body", convert(op->body)},
    });
  }

  void visit(const make_buffer* op) override {
    JsonValue::Array dims;
    for (const dim_expr& d : op->dims) dims.push_back(dim_expr_to_json(d));
    out = JsonValue::object({
        {"tag", "make_buffer"},
        {"sym", op->sym.id},
        {"base", opt_expr_to_json(op->base)},
        {"elem_size", opt_expr_to_json(op->elem_size)},
        {"dims", std::move(dims)},
        {"body", convert(op->body)},
    });
  }

  void visit(const clone_buffer* op) override {
    out = JsonValue::object({
        {"tag", "clone_buffer"},
        {"sym", op->sym.id},
        {"src", op->src.id},
        {"body", convert(op->body)},
    });
  }

  void visit(const crop_buffer* op) override {
    JsonValue::Array bounds;
    for (const interval_expr& iv : op->bounds) bounds.push_back(interval_expr_to_json(iv));
    out = JsonValue::object({
        {"tag", "crop_buffer"},
        {"sym", op->sym.id},
        {"src", op->src.id},
        {"bounds", std::move(bounds)},
        {"body", convert(op->body)},
    });
  }

  void visit(const crop_dim* op) override {
    out = JsonValue::object({
        {"tag", "crop_dim"},
        {"sym", op->sym.id},
        {"src", op->src.id},
        {"dim", op->dim},
        {"bounds", interval_expr_to_json(op->bounds)},
        {"body", convert(op->body)},
    });
  }

  void visit(const slice_buffer* op) override {
    JsonValue::Array at;
    for (const expr& e : op->at) at.push_back(opt_expr_to_json(e));
    out = JsonValue::object({
        {"tag", "slice_buffer"},
        {"sym", op->sym.id},
        {"src", op->src.id},
        {"at", std::move(at)},
        {"body", convert(op->body)},
    });
  }

  void visit(const slice_dim* op) override {
    out = JsonValue::object({
        {"tag", "slice_dim"},
        {"sym", op->sym.id},
        {"src", op->src.id},
        {"dim", op->dim},
        {"at", expr_to_json(op->at)},
        {"body", convert(op->body)},
    });
  }

  void visit(const transpose* op) override {
    JsonValue::Array dims;
    for (int d : op->dims) {
      if (d == transpose::new_dim) dims.push_back(nullptr);
      else dims.push_back(d);
    }
    out = JsonValue::object({
        {"tag", "transpose"},
        {"sym", op->sym.id},
        {"src", op->src.id},
        {"dims", std::move(dims)},
        {"body", convert(op->body)},
    });
  }

  void visit(const async* op) override {
    JsonValue sym = op->sym.defined() ? JsonValue(op->sym.id) : JsonValue(nullptr);
    out = JsonValue::object({
        {"tag", "async"},
        {"sym", std::move(sym)},
        {"task", convert(op->task)},
        {"body", convert(op->body)},
    });
  }

  void visit(const check* op) override {
    out = JsonValue::object({{"tag", "check"}, {"condition", expr_to_json(op->condition)}});
  }
};

// --- JSON -> C++ helpers ---

var json_to_var(const JsonValue& j) {
  return var(static_cast<var::type>(j.as_int()));
}

dim json_to_dim(const JsonValue& j) {
  index_t lo = static_cast<index_t>(j.at("min").as_int());
  index_t hi = static_cast<index_t>(j.at("max").as_int());
  index_t st = j.find("stride") ? static_cast<index_t>(j.at("stride").as_int()) : 0;
  index_t ff = j.find("fold_factor") ? static_cast<index_t>(j.at("fold_factor").as_int()) : dim::unfolded;
  return dim(lo, hi, st, ff);
}

raw_buffer_ptr json_to_raw_buffer(const JsonValue& j, bool fill_entries) {
  std::size_t elem_size = static_cast<std::size_t>(j.at("elem_size").as_int());
  const auto& dims_arr = j.at("dims").as_arr();
  std::vector<dim> dims;
  dims.reserve(dims_arr.size());
  for (const auto& dj : dims_arr) dims.push_back(json_to_dim(dj));
  raw_buffer_ptr buf = raw_buffer::make(dims.size(), elem_size, dims.empty() ? nullptr : dims.data());
  if (buf->base && buf->size_bytes() > 0) {
    std::memset(buf->base, 0, buf->size_bytes());
  }
  if (fill_entries) {
    if (const JsonValue* def = j.find("default_val"); def && !def->is_null()) {
      std::int32_t dv = static_cast<std::int32_t>(def->as_int());
      for_each_coord(*buf, [&](const std::vector<index_t>& c) { write_i32(*buf, c, dv); });
    }
    if (const JsonValue* entries = j.find("entries"); entries && entries->is_arr()) {
      for (const auto& ej : entries->as_arr()) {
        std::vector<index_t> coord;
        for (const auto& cj : ej.at("coord").as_arr()) {
          coord.push_back(static_cast<index_t>(cj.as_int()));
        }
        std::int32_t val = static_cast<std::int32_t>(ej.at("val").as_int());
        write_i32(*buf, coord, val);
      }
    }
  }
  return buf;
}

expr json_to_expr(const JsonValue& j);

expr json_to_opt_expr(const JsonValue& j) {
  if (j.is_null()) return expr();
  return json_to_expr(j);
}

expr json_to_expr(const JsonValue& j) {
  const std::string& tag = j.at("tag").as_str();
  if (tag == "var") {
    return variable::make(json_to_var(j.at("sym")));
  }
  if (tag == "buf_field") {
    var sym = json_to_var(j.at("sym"));
    const JsonValue& fj = j.at("field");
    const std::string& kind = fj.at("kind").as_str();
    if (kind == "rank") return variable::make(sym, buffer_field::rank);
    if (kind == "elem_size") return variable::make(sym, buffer_field::elem_size);
    int d = static_cast<int>(fj.at("dim").as_int());
    if (kind == "min") return variable::make(sym, buffer_field::min, d);
    if (kind == "max") return variable::make(sym, buffer_field::max, d);
    if (kind == "stride") return variable::make(sym, buffer_field::stride, d);
    if (kind == "fold_factor") return variable::make(sym, buffer_field::fold_factor, d);
    throw std::runtime_error("unknown buf_field kind: " + kind);
  }
  if (tag == "const") {
    return constant::make(static_cast<index_t>(j.at("val").as_int()));
  }
  if (tag == "const_buf") {
    raw_buffer_ptr cb = json_to_raw_buffer(j.at("buf"), true);
    return constant_buffer::make(std::move(cb));
  }
  if (tag == "let") {
    std::vector<std::pair<var, expr>> lets;
    for (const auto& item : j.at("lets").as_arr()) {
      lets.emplace_back(json_to_var(item.at("sym")), json_to_expr(item.at("val")));
    }
    return let::make(std::move(lets), json_to_expr(j.at("body")));
  }
  if (tag == "bin_op") {
    const std::string& op = j.at("op").as_str();
    expr a = json_to_expr(j.at("a"));
    expr b = json_to_expr(j.at("b"));
    if (op == "add") return add::make(std::move(a), std::move(b));
    if (op == "sub") return sub::make(std::move(a), std::move(b));
    if (op == "mul") return mul::make(std::move(a), std::move(b));
    if (op == "div") return div::make(std::move(a), std::move(b));
    if (op == "mod") return mod::make(std::move(a), std::move(b));
    if (op == "min") return min::make(std::move(a), std::move(b));
    if (op == "max") return max::make(std::move(a), std::move(b));
    if (op == "eq") return equal::make(std::move(a), std::move(b));
    if (op == "ne") return not_equal::make(std::move(a), std::move(b));
    if (op == "lt") return less::make(std::move(a), std::move(b));
    if (op == "le") return less_equal::make(std::move(a), std::move(b));
    if (op == "and") return logical_and::make(std::move(a), std::move(b));
    if (op == "or") return logical_or::make(std::move(a), std::move(b));
    throw std::runtime_error("unknown bin_op: " + op);
  }
  if (tag == "not") {
    return logical_not::make(json_to_expr(j.at("a")));
  }
  if (tag == "select") {
    return select::make(json_to_expr(j.at("cond")), json_to_expr(j.at("t")), json_to_expr(j.at("f")));
  }
  if (tag == "intrinsic") {
    intrinsic fn = str_to_intrinsic(j.at("fn").as_str());
    std::vector<expr> args;
    for (const auto& aj : j.at("args").as_arr()) args.push_back(json_to_opt_expr(aj));
    return call::make(fn, std::move(args));
  }
  throw std::runtime_error("unknown expr tag: " + tag);
}

interval_expr json_to_interval_expr(const JsonValue& j) {
  expr lo = j.find("min") ? json_to_opt_expr(j.at("min")) : expr();
  expr hi = j.find("max") ? json_to_opt_expr(j.at("max")) : expr();
  return interval_expr(std::move(lo), std::move(hi));
}

box_expr json_to_box_expr(const JsonValue& j) {
  box_expr box;
  for (const auto& iv : j.as_arr()) box.push_back(json_to_interval_expr(iv));
  return box;
}

dim_expr json_to_dim_expr(const JsonValue& j) {
  interval_expr b = json_to_interval_expr(j.at("bounds"));
  expr st = j.find("stride") ? json_to_opt_expr(j.at("stride")) : expr();
  expr ff = j.find("fold_factor") ? json_to_opt_expr(j.at("fold_factor")) : expr();
  return dim_expr(std::move(b), std::move(st), std::move(ff));
}

// Find the maximum `var::type` ID mentioned anywhere in a `PipelineSpec` JSON so we can
// pre-populate `node_context` without collisions.
void scan_max_var_id(const JsonValue& j, std::uint32_t& max_id) {
  if (j.is_arr()) {
    for (const auto& x : j.as_arr()) scan_max_var_id(x, max_id);
  } else if (j.is_obj()) {
    for (const auto& [k, v] : j.as_obj()) {
      if ((k == "sym" || k == "buffer" || k == "buf" || k == "dim") && v.is_int()) {
        if (v.as_int() >= 0) {
          max_id = std::max<std::uint32_t>(max_id, static_cast<std::uint32_t>(v.as_int()));
        }
      } else if ((k == "args" || k == "inputs" || k == "outputs" || k == "dims") && v.is_arr()) {
        for (const auto& elem : v.as_arr()) {
          if (elem.is_int() && elem.as_int() >= 0) {
            max_id = std::max<std::uint32_t>(max_id, static_cast<std::uint32_t>(elem.as_int()));
          } else {
            scan_max_var_id(elem, max_id);
          }
        }
      } else {
        scan_max_var_id(v, max_id);
      }
    }
  }
}

}  // namespace

JsonValue expr_to_json(const expr& e) {
  if (!e.defined()) throw std::runtime_error("expr_to_json called on undefined expr");
  ExprSerializer s;
  return s.convert(e);
}

JsonValue opt_expr_to_json(const expr& e) {
  if (!e.defined()) return JsonValue(nullptr);
  return expr_to_json(e);
}

JsonValue interval_expr_to_json(const interval_expr& iv) {
  return JsonValue::object({{"min", opt_expr_to_json(iv.min)}, {"max", opt_expr_to_json(iv.max)}});
}

JsonValue dim_expr_to_json(const dim_expr& d) {
  return JsonValue::object({
      {"bounds", interval_expr_to_json(d.bounds)},
      {"stride", opt_expr_to_json(d.stride)},
      {"fold_factor", opt_expr_to_json(d.fold_factor)},
  });
}

JsonValue dim_to_json(const dim& d) {
  return JsonValue::object({
      {"min", static_cast<std::int64_t>(d.min())},
      {"max", static_cast<std::int64_t>(d.max())},
      {"stride", static_cast<std::int64_t>(d.stride())},
      {"fold_factor", static_cast<std::int64_t>(d.fold_factor())},
  });
}

JsonValue const_buffer_to_json(const raw_buffer& buf) {
  JsonValue::Array dims;
  for (std::size_t d = 0; d < buf.rank; ++d) dims.push_back(dim_to_json(buf.dim(d)));
  JsonValue::Array entries;
  if (buf.elem_size == sizeof(std::int32_t)) {
    for_each_coord(buf, [&](const std::vector<index_t>& c) {
      JsonValue::Array cj;
      for (index_t x : c) cj.push_back(static_cast<std::int64_t>(x));
      entries.push_back(JsonValue::object({{"coord", std::move(cj)}, {"val", read_i32(buf, c)}}));
    });
  }
  return JsonValue::object({
      {"elem_size", static_cast<std::int64_t>(buf.elem_size)},
      {"dims", std::move(dims)},
      {"entries", std::move(entries)},
      {"default_val", nullptr},
  });
}

JsonValue concrete_buf_to_json(const raw_buffer& buf, bool include_entries) {
  JsonValue::Array dims;
  for (std::size_t d = 0; d < buf.rank; ++d) dims.push_back(dim_to_json(buf.dim(d)));
  JsonValue::Array entries;
  if (include_entries && buf.elem_size == sizeof(std::int32_t)) {
    for_each_coord(buf, [&](const std::vector<index_t>& c) {
      JsonValue::Array cj;
      for (index_t x : c) cj.push_back(static_cast<std::int64_t>(x));
      entries.push_back(JsonValue::object({{"coord", std::move(cj)}, {"val", read_i32(buf, c)}}));
    });
  }
  return JsonValue::object({
      {"elem_size", static_cast<std::int64_t>(buf.elem_size)},
      {"dims", std::move(dims)},
      {"entries", std::move(entries)},
  });
}

JsonValue stmt_to_json(const stmt& s) {
  StmtSerializer ser;
  return ser.convert(s);
}

JsonValue pipeline_to_json(const pipeline& p) {
  JsonValue::Array args, ins, outs;
  for (var v : p.args) args.push_back(v.id);
  for (var v : p.inputs) ins.push_back(v.id);
  for (var v : p.outputs) outs.push_back(v.id);
  return JsonValue::object({
      {"args", std::move(args)},
      {"inputs", std::move(ins)},
      {"outputs", std::move(outs)},
      {"body", stmt_to_json(p.body)},
  });
}

JsonValue pipeline_spec_to_json(
    const std::vector<var>& args,
    const std::vector<buffer_expr_ptr>& inputs,
    const std::vector<buffer_expr_ptr>& outputs,
    const std::vector<buffer_expr_ptr>& all_buffers,
    const std::vector<const func*>& funcs,
    const loop_nest& loops,
    const std::vector<std::pair<var, expr>>& lets,
    const build_options& options) {
  JsonValue::Array j_args, j_ins, j_outs, j_bufs, j_funcs, j_lets;
  for (var v : args) j_args.push_back(v.id);
  for (const auto& b : inputs) j_ins.push_back(b->sym().id);
  for (const auto& b : outputs) j_outs.push_back(b->sym().id);

  for (const auto& b : all_buffers) {
    JsonValue::Array b_dims;
    for (const auto& d : b->dims()) b_dims.push_back(dim_expr_to_json(d));
    JsonValue j_const = b->constant() ? const_buffer_to_json(*b->constant()) : JsonValue(nullptr);
    j_bufs.push_back(JsonValue::object({
        {"sym", b->sym().id},
        {"elem_size", expr_to_json(b->elem_size())},
        {"dims", std::move(b_dims)},
        {"constant", std::move(j_const)},
        {"storage", memory_type_to_str(b->storage())},
    }));
  }

  for (std::size_t fi = 0; fi < funcs.size(); ++fi) {
    const func* f = funcs[fi];
    JsonValue kind;
    if (f->impl()) {
      stmt call_s = f->make_call();
      const call_stmt* cs = call_s.as<call_stmt>();
      JsonValue::Array j_scalars;
      if (cs) {
        for (const expr& sc : cs->scalars) j_scalars.push_back(expr_to_json(sc));
      }
      int op_id = op_name_to_id(f->attrs().name);
      kind = JsonValue::object({
          {"kind", "call"},
          {"op_id", op_id},
          {"op_name", f->attrs().name},
          {"scalars", std::move(j_scalars)},
          {"attrs", call_attrs_to_json(f->attrs())},
      });
    } else {
      kind = JsonValue::object({
          {"kind", "copy"},
          {"copy_op_id", nullptr},
          {"is_padded", f->is_padded_copy()},
      });
    }
    JsonValue::Array f_ins;
    for (const func::input& inp : f->inputs()) {
      JsonValue::Array bnds, icrop, ocrop, oslice;
      for (const auto& iv : inp.bounds) bnds.push_back(interval_expr_to_json(iv));
      for (const auto& iv : inp.input_crop) icrop.push_back(interval_expr_to_json(iv));
      for (const auto& iv : inp.output_crop) ocrop.push_back(interval_expr_to_json(iv));
      for (const auto& e : inp.output_slice) oslice.push_back(opt_expr_to_json(e));
      f_ins.push_back(JsonValue::object({
          {"buffer", inp.buffer->sym().id},
          {"bounds", std::move(bnds)},
          {"input_crop", std::move(icrop)},
          {"output_crop", std::move(ocrop)},
          {"output_slice", std::move(oslice)},
      }));
    }
    JsonValue::Array f_outs;
    for (const func::output& o : f->outputs()) {
      JsonValue::Array odims;
      for (var d : o.dims) odims.push_back(d.id);
      f_outs.push_back(JsonValue::object({
          {"buffer", o.buffer->sym().id},
          {"dims", std::move(odims)},
      }));
    }
    j_funcs.push_back(JsonValue::object({
        {"id", fi},
        {"kind", std::move(kind)},
        {"inputs", std::move(f_ins)},
        {"outputs", std::move(f_outs)},
    }));
  }

  JsonValue::Array j_loops, j_places, j_stores;
  for (std::size_t i = 1; i < loops.size(); ++i) {
    loop_ref lr = loops.loop_at(i);
    const auto& ln = loops[lr];
    JsonValue::Array ldims;
    for (const auto& od : ln.dims) {
      ldims.push_back(JsonValue::object({{"buf", od.buf->sym().id}, {"dim", od.dim.id}}));
    }
    j_loops.push_back(JsonValue::object({
        {"parent", ln.parent.index()},
        {"dims", std::move(ldims)},
        {"step", expr_to_json(ln.step)},
        {"max_workers", expr_to_json(ln.max_workers)},
    }));
  }
  for (const auto& b : all_buffers) {
    if (auto p = loops.placed_at(b)) {
      j_places.push_back(JsonValue::object({{"buf", b->sym().id}, {"loop", p->index()}}));
    }
    if (auto s = loops.stored_at(b)) {
      j_stores.push_back(JsonValue::object({{"buf", b->sym().id}, {"loop", s->index()}}));
    }
  }
  JsonValue j_nest = JsonValue::object({
      {"loops", std::move(j_loops)},
      {"placements", std::move(j_places)},
      {"stores", std::move(j_stores)},
  });

  for (const auto& [v, e] : lets) {
    j_lets.push_back(JsonValue::object({{"sym", v.id}, {"val", expr_to_json(e)}}));
  }
  JsonValue j_opts = JsonValue::object({
      {"no_checks", options.no_checks},
      {"no_alias_buffers", options.no_alias_buffers},
      {"trace", options.trace},
  });

  return JsonValue::object({
      {"args", std::move(j_args)},
      {"inputs", std::move(j_ins)},
      {"outputs", std::move(j_outs)},
      {"buffers", std::move(j_bufs)},
      {"funcs", std::move(j_funcs)},
      {"loops", std::move(j_nest)},
      {"lets", std::move(j_lets)},
      {"options", std::move(j_opts)},
  });
}

LoadedDiffCase load_diff_case_from_json(const JsonValue& j) {
  LoadedDiffCase dc;
  dc.name = j.at("name").as_str();
  const JsonValue& spec = j.at("spec");

  // Pre-populate node_context so var IDs 0..max_id exist and fresh vars never collide.
  std::uint32_t max_id = 0;
  scan_max_var_id(spec, max_id);
  for (std::uint32_t i = 0; i <= max_id; ++i) {
    dc.ctx.insert("v" + std::to_string(i));
  }

  // Buffers map
  std::map<var::type, buffer_expr_ptr> buf_map;
  for (const auto& bj : spec.at("buffers").as_arr()) {
    var sym = json_to_var(bj.at("sym"));
    buffer_expr_ptr bp;
    if (const JsonValue* cj = bj.find("constant"); cj && !cj->is_null()) {
      raw_buffer_ptr cb = json_to_raw_buffer(*cj, true);
      bp = buffer_expr::make_constant(sym, std::move(cb));
    } else {
      const auto& dims_arr = bj.at("dims").as_arr();
      bp = buffer_expr::make(sym, dims_arr.size(), json_to_expr(bj.at("elem_size")));
      for (std::size_t d = 0; d < dims_arr.size(); ++d) {
        bp->dim(static_cast<int>(d)) = json_to_dim_expr(dims_arr[d]);
      }
    }
    if (const JsonValue* sj = bj.find("storage"); sj && sj->is_str()) {
      bp->store_in(str_to_memory_type(sj->as_str()));
    }
    buf_map[sym.id] = bp;
    dc.all_buffers.push_back(bp);
  }

  if (const JsonValue* aj = spec.find("args"); aj && aj->is_arr()) {
    for (const auto& v : aj->as_arr()) dc.args.push_back(json_to_var(v));
  }
  for (const auto& v : spec.at("inputs").as_arr()) {
    dc.inputs.push_back(buf_map.at(json_to_var(v).id));
  }
  for (const auto& v : spec.at("outputs").as_arr()) {
    dc.outputs.push_back(buf_map.at(json_to_var(v).id));
  }

  // Funcs
  for (const auto& fj : spec.at("funcs").as_arr()) {
    std::vector<func::input> fins;
    for (const auto& ij : fj.at("inputs").as_arr()) {
      func::input inp;
      inp.buffer = buf_map.at(json_to_var(ij.at("buffer")).id);
      inp.bounds = json_to_box_expr(ij.at("bounds"));
      if (const JsonValue* ic = ij.find("input_crop"); ic && ic->is_arr()) {
        inp.input_crop = json_to_box_expr(*ic);
      }
      if (const JsonValue* oc = ij.find("output_crop"); oc && oc->is_arr()) {
        inp.output_crop = json_to_box_expr(*oc);
      }
      if (const JsonValue* os = ij.find("output_slice"); os && os->is_arr()) {
        for (const auto& e : os->as_arr()) inp.output_slice.push_back(json_to_opt_expr(e));
      }
      fins.push_back(std::move(inp));
    }
    std::vector<func::output> fouts;
    for (const auto& oj : fj.at("outputs").as_arr()) {
      func::output o;
      o.buffer = buf_map.at(json_to_var(oj.at("buffer")).id);
      for (const auto& dj : oj.at("dims").as_arr()) o.dims.push_back(json_to_var(dj));
      fouts.push_back(std::move(o));
    }
    const JsonValue& kj = fj.at("kind");
    const std::string& kind = kj.at("kind").as_str();
    if (kind == "call") {
      call_stmt::attributes attrs;
      if (const JsonValue* atj = kj.find("attrs"); atj && atj->is_obj()) {
        if (const JsonValue* ip = atj->find("allow_in_place")) {
          attrs.allow_in_place = static_cast<int>(ip->as_int());
        }
        if (const JsonValue* mr = atj->find("min_rank"); mr && !mr->is_null()) {
          attrs.min_rank = static_cast<int>(mr->as_int());
        }
        if (const JsonValue* nm = atj->find("name"); nm && nm->is_str()) {
          attrs.name = nm->as_str();
        }
      }
      if (attrs.name.empty()) attrs.name = kj.at("op_name").as_str();
      std::vector<expr> scalars;
      if (const JsonValue* scj = kj.find("scalars"); scj && scj->is_arr()) {
        for (const auto& s : scj->as_arr()) scalars.push_back(json_to_expr(s));
      }
      dc.funcs.push_back(std::make_unique<func>(
          make_catalog_callable(attrs.name), std::move(fins), std::move(fouts), std::move(scalars), std::move(attrs)));
    } else if (kind == "copy") {
      bool is_padded = kj.find("is_padded") ? kj.at("is_padded").as_bool() : false;
      if (is_padded) {
        if (fins.size() != 2 || fouts.size() != 1) {
          throw std::runtime_error("padded copy requires 2 inputs and 1 output");
        }
        dc.funcs.push_back(std::make_unique<func>(
            func::make_copy(std::move(fins[0]), std::move(fouts[0]), std::move(fins[1]))));
      } else {
        if (fouts.size() != 1) throw std::runtime_error("copy requires 1 output");
        dc.funcs.push_back(std::make_unique<func>(func::make_copy(std::move(fins), std::move(fouts[0]))));
      }
    } else {
      throw std::runtime_error("unknown func kind: " + kind);
    }
  }

  // LoopNest
  if (const JsonValue* lj = spec.find("loops"); lj && lj->is_obj()) {
    std::vector<loop_ref> refs;
    refs.push_back(dc.loops.root());
    if (const JsonValue* larr = lj->find("loops"); larr && larr->is_arr()) {
      for (const auto& node : larr->as_arr()) {
        std::size_t parent_idx = static_cast<std::size_t>(node.at("parent").as_int());
        std::vector<loop_nest::output_dim> ldims;
        for (const auto& od : node.at("dims").as_arr()) {
          ldims.push_back({buf_map.at(json_to_var(od.at("buf")).id), json_to_var(od.at("dim"))});
        }
        expr step = node.find("step") ? json_to_expr(node.at("step")) : expr(1);
        expr mw = node.find("max_workers") ? json_to_expr(node.at("max_workers")) : expr(loop::serial);
        refs.push_back(dc.loops.add_loop(refs.at(parent_idx), std::move(ldims), std::move(step), std::move(mw)));
      }
    }
    if (const JsonValue* parr = lj->find("placements"); parr && parr->is_arr()) {
      for (const auto& p : parr->as_arr()) {
        dc.loops.place(buf_map.at(json_to_var(p.at("buf")).id), refs.at(static_cast<std::size_t>(p.at("loop").as_int())));
      }
    }
    if (const JsonValue* sarr = lj->find("stores"); sarr && sarr->is_arr()) {
      for (const auto& s : sarr->as_arr()) {
        dc.loops.store(buf_map.at(json_to_var(s.at("buf")).id), refs.at(static_cast<std::size_t>(s.at("loop").as_int())));
      }
    }
  }

  // Root lets & options
  if (const JsonValue* ltj = spec.find("lets"); ltj && ltj->is_arr()) {
    for (const auto& item : ltj->as_arr()) {
      dc.lets.emplace_back(json_to_var(item.at("sym")), json_to_expr(item.at("val")));
    }
  }
  if (const JsonValue* oj = spec.find("options"); oj && oj->is_obj()) {
    if (const JsonValue* nc = oj->find("no_checks")) dc.options.no_checks = nc->as_bool();
    if (const JsonValue* na = oj->find("no_alias_buffers")) dc.options.no_alias_buffers = na->as_bool();
    if (const JsonValue* tr = oj->find("trace")) dc.options.trace = tr->as_bool();
  }

  // Runtime args & concrete buffers
  if (const JsonValue* avj = j.find("args"); avj && avj->is_arr()) {
    for (const auto& a : avj->as_arr()) dc.arg_vals.push_back(static_cast<index_t>(a.as_int()));
  }
  for (const auto& ibj : j.at("in_bufs").as_arr()) {
    dc.in_bufs.push_back(json_to_raw_buffer(ibj, true));
  }
  for (const auto& obj : j.at("out_bufs").as_arr()) {
    dc.out_bufs.push_back(json_to_raw_buffer(obj, false));
  }

  return dc;
}

}  // namespace slinky::diff_test
