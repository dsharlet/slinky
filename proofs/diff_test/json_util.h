#ifndef SLINKY_PROOFS_DIFF_TEST_JSON_UTIL_H
#define SLINKY_PROOFS_DIFF_TEST_JSON_UTIL_H

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace slinky::diff_test {

// Minimal, deterministic, dependency-free JSON DOM for the C++ <-> Lean bridge.
struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::vector<std::pair<std::string, JsonValue>>;

  std::variant<std::nullptr_t, bool, std::int64_t, std::string, Array, Object> data;

  JsonValue() : data(nullptr) {}
  JsonValue(std::nullptr_t) : data(nullptr) {}
  JsonValue(bool b) : data(b) {}
  JsonValue(std::int64_t i) : data(i) {}
  JsonValue(int i) : data(static_cast<std::int64_t>(i)) {}
  JsonValue(std::uint32_t i) : data(static_cast<std::int64_t>(i)) {}
  JsonValue(std::size_t i) : data(static_cast<std::int64_t>(i)) {}
  JsonValue(std::string s) : data(std::move(s)) {}
  JsonValue(const char* s) : data(std::string(s)) {}
  JsonValue(Array a) : data(std::move(a)) {}
  JsonValue(Object o) : data(std::move(o)) {}

  static JsonValue array(Array a = {}) { return JsonValue(std::move(a)); }
  static JsonValue object(Object o = {}) { return JsonValue(std::move(o)); }

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
  bool is_bool() const { return std::holds_alternative<bool>(data); }
  bool is_int() const { return std::holds_alternative<std::int64_t>(data); }
  bool is_str() const { return std::holds_alternative<std::string>(data); }
  bool is_arr() const { return std::holds_alternative<Array>(data); }
  bool is_obj() const { return std::holds_alternative<Object>(data); }

  bool as_bool() const { return std::get<bool>(data); }
  std::int64_t as_int() const { return std::get<std::int64_t>(data); }
  const std::string& as_str() const { return std::get<std::string>(data); }
  const Array& as_arr() const { return std::get<Array>(data); }
  Array& as_arr() { return std::get<Array>(data); }
  const Object& as_obj() const { return std::get<Object>(data); }
  Object& as_obj() { return std::get<Object>(data); }

  const JsonValue* find(std::string_view key) const {
    if (!is_obj()) return nullptr;
    for (const auto& [k, v] : as_obj()) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  JsonValue* find(std::string_view key) {
    if (!is_obj()) return nullptr;
    for (auto& [k, v] : as_obj()) {
      if (k == key) return &v;
    }
    return nullptr;
  }

  const JsonValue& at(std::string_view key) const {
    const JsonValue* v = find(key);
    if (!v) throw std::runtime_error("missing JSON field: " + std::string(key));
    return *v;
  }

  void set(std::string key, JsonValue val) {
    auto& obj = as_obj();
    for (auto& [k, v] : obj) {
      if (k == key) {
        v = std::move(val);
        return;
      }
    }
    obj.emplace_back(std::move(key), std::move(val));
  }

  std::string dump() const {
    std::string out;
    dump_to(out);
    return out;
  }

  static JsonValue parse(std::string_view text) {
    Parser p(text);
    JsonValue v = p.parse_value();
    p.skip_ws();
    if (p.pos != p.src.size()) {
      throw std::runtime_error("trailing characters in JSON");
    }
    return v;
  }

private:
  static void escape_str(std::string_view s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
          } else {
            out.push_back(static_cast<char>(c));
          }
      }
    }
    out.push_back('"');
  }

  void dump_to(std::string& out) const {
    if (is_null()) {
      out += "null";
    } else if (is_bool()) {
      out += as_bool() ? "true" : "false";
    } else if (is_int()) {
      out += std::to_string(as_int());
    } else if (is_str()) {
      escape_str(as_str(), out);
    } else if (is_arr()) {
      out.push_back('[');
      const auto& a = as_arr();
      for (std::size_t i = 0; i < a.size(); ++i) {
        if (i > 0) out.push_back(',');
        a[i].dump_to(out);
      }
      out.push_back(']');
    } else {
      out.push_back('{');
      const auto& o = as_obj();
      for (std::size_t i = 0; i < o.size(); ++i) {
        if (i > 0) out.push_back(',');
        escape_str(o[i].first, out);
        out.push_back(':');
        o[i].second.dump_to(out);
      }
      out.push_back('}');
    }
  }

  struct Parser {
    std::string_view src;
    std::size_t pos = 0;

    explicit Parser(std::string_view s) : src(s) {}

    void skip_ws() {
      while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos;
    }

    char peek() const {
      if (pos >= src.size()) throw std::runtime_error("unexpected end of JSON");
      return src[pos];
    }

    char get() {
      char c = peek();
      ++pos;
      return c;
    }

    void expect(std::string_view lit) {
      if (src.substr(pos, lit.size()) != lit) {
        throw std::runtime_error("expected JSON literal: " + std::string(lit));
      }
      pos += lit.size();
    }

    std::string parse_string() {
      if (get() != '"') throw std::runtime_error("expected '\"'");
      std::string out;
      while (true) {
        char c = get();
        if (c == '"') break;
        if (c == '\\') {
          char esc = get();
          switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
              if (pos + 4 > src.size()) throw std::runtime_error("truncated \\u escape");
              unsigned code = std::stoul(std::string(src.substr(pos, 4)), nullptr, 16);
              pos += 4;
              if (code < 0x80) {
                out.push_back(static_cast<char>(code));
              } else {
                out.push_back('?');
              }
              break;
            }
            default: throw std::runtime_error("invalid JSON escape");
          }
        } else {
          out.push_back(c);
        }
      }
      return out;
    }

    JsonValue parse_number() {
      std::size_t start = pos;
      if (peek() == '-') ++pos;
      if (pos >= src.size() || !std::isdigit(static_cast<unsigned char>(src[pos]))) {
        throw std::runtime_error("invalid JSON number");
      }
      while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) ++pos;
      std::string num(src.substr(start, pos - start));
      return JsonValue(static_cast<std::int64_t>(std::stoll(num)));
    }

    JsonValue parse_value() {
      skip_ws();
      char c = peek();
      if (c == 'n') {
        expect("null");
        return JsonValue(nullptr);
      }
      if (c == 't') {
        expect("true");
        return JsonValue(true);
      }
      if (c == 'f') {
        expect("false");
        return JsonValue(false);
      }
      if (c == '"') {
        return JsonValue(parse_string());
      }
      if (c == '[') {
        ++pos;
        Array arr;
        skip_ws();
        if (peek() == ']') {
          ++pos;
          return JsonValue(std::move(arr));
        }
        while (true) {
          arr.push_back(parse_value());
          skip_ws();
          char sep = get();
          if (sep == ']') break;
          if (sep != ',') throw std::runtime_error("expected ',' or ']'");
        }
        return JsonValue(std::move(arr));
      }
      if (c == '{') {
        ++pos;
        Object obj;
        skip_ws();
        if (peek() == '}') {
          ++pos;
          return JsonValue(std::move(obj));
        }
        while (true) {
          skip_ws();
          std::string key = parse_string();
          skip_ws();
          if (get() != ':') throw std::runtime_error("expected ':'");
          JsonValue val = parse_value();
          obj.emplace_back(std::move(key), std::move(val));
          skip_ws();
          char sep = get();
          if (sep == '}') break;
          if (sep != ',') throw std::runtime_error("expected ',' or '}'");
        }
        return JsonValue(std::move(obj));
      }
      return parse_number();
    }
  };
};

}  // namespace slinky::diff_test

#endif  // SLINKY_PROOFS_DIFF_TEST_JSON_UTIL_H
