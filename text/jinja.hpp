#ifndef __TAPE_TEXT_JINJA_HPP__
#define __TAPE_TEXT_JINJA_HPP__
// ============================================================================
// text/jinja.hpp — a compact, dependency-free Jinja2 subset for Tape.
//
// Purpose: render HuggingFace `chat_template` strings natively (no Python at
// runtime).  The subset is driven by real chat templates (Qwen3.5 / ChatML):
//
//   statements : if/elif/else/endif, for/else/endfor (with tuple targets and
//                `loop` object: index, index0, first, last, length, previtem,
//                nextitem), set (variable and `ns.attr`), macro/endmacro
//   expressions: literals (str/num/bool/none), names, attr/index/slice
//                (`a[::-1]`), calls with kwargs, filters (`|trim`, `|length`,
//                `|items`, `|tojson`, `|safe`, `|string`, `|default`),
//                string methods (startswith/endswith/split/rstrip/lstrip/
//                strip/replace/lower/upper), unary/binary ops, `~` concat,
//                comparisons, `in` / `not in`, `is` tests (defined/string/
//                mapping/iterable/sequence/number/none), ternary `a if c else b`
//   globals    : namespace(**kwargs), raise_exception(msg), range(...)
//   whitespace : `{%-`/`-%}`/`{{-`/`-}}` control plus trim_blocks and
//                lstrip_blocks (the HuggingFace transformers Jinja defaults)
//
// Boundaries: this is an interpreter for the chat-template subset, not a full
// Jinja2 implementation (no imports/includes/extends, no async, no arbitrary
// Python expressions, sandboxing differences not relevant because templates
// are trusted model config data).
// ============================================================================

#include "unicode.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Tape::text::jinja
{

// ============================================================================
// Value
// ============================================================================
struct Value
{
    enum class Kind : uint8_t
    {
        Undefined,
        None,
        Bool,
        Int,
        Double,
        String,
        Array,
        Object,
        Function
    };

    Kind kind = Kind::Undefined;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::shared_ptr<std::vector<Value>> arr;
    std::shared_ptr<std::vector<std::pair<std::string, Value>>> obj;
    std::function<Value(const std::vector<Value> &,
                        const std::vector<std::pair<std::string, Value>> &)>
        fn;

    static Value undefined() { return {}; }
    static Value none()
    {
        Value v;
        v.kind = Kind::None;
        return v;
    }
    static Value boolean(bool x)
    {
        Value v;
        v.kind = Kind::Bool;
        v.b = x;
        return v;
    }
    static Value integer(int64_t x)
    {
        Value v;
        v.kind = Kind::Int;
        v.i = x;
        return v;
    }
    static Value number(double x)
    {
        Value v;
        v.kind = Kind::Double;
        v.d = x;
        return v;
    }
    static Value string(std::string x)
    {
        Value v;
        v.kind = Kind::String;
        v.s = std::move(x);
        return v;
    }
    static Value array(std::vector<Value> x = {})
    {
        Value v;
        v.kind = Kind::Array;
        v.arr = std::make_shared<std::vector<Value>>(std::move(x));
        return v;
    }
    static Value object(std::vector<std::pair<std::string, Value>> x = {})
    {
        Value v;
        v.kind = Kind::Object;
        v.obj = std::make_shared<std::vector<std::pair<std::string, Value>>>(std::move(x));
        return v;
    }
    static Value function(std::function<Value(const std::vector<Value> &,
                                              const std::vector<std::pair<std::string, Value>> &)>
                              f)
    {
        Value v;
        v.kind = Kind::Function;
        v.fn = std::move(f);
        return v;
    }

    bool is_undefined() const { return kind == Kind::Undefined; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Double; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }

    bool truthy() const
    {
        switch (kind)
        {
        case Kind::Undefined:
        case Kind::None: return false;
        case Kind::Bool: return b;
        case Kind::Int: return i != 0;
        case Kind::Double: return d != 0.0;
        case Kind::String: return !s.empty();
        case Kind::Array: return arr && !arr->empty();
        case Kind::Object: return obj && !obj->empty();
        case Kind::Function: return true;
        }
        return false;
    }

    double as_double() const
    {
        if (kind == Kind::Int) return (double)i;
        if (kind == Kind::Double) return d;
        if (kind == Kind::Bool) return b ? 1.0 : 0.0;
        if (kind == Kind::None) return 0.0;
        return 0.0;
    }

    int64_t as_int() const
    {
        if (kind == Kind::Int) return i;
        if (kind == Kind::Double) return (int64_t)d;
        if (kind == Kind::Bool) return b ? 1 : 0;
        return 0;
    }

    std::string to_string() const
    {
        switch (kind)
        {
        case Kind::Undefined: return "";
        case Kind::None: return "None";
        case Kind::Bool: return b ? "True" : "False";
        case Kind::Int: return std::to_string(i);
        case Kind::Double:
        {
            std::ostringstream os;
            os.precision(15);
            os << d;
            std::string out = os.str();
            if (out.find('.') == std::string::npos &&
                out.find('e') == std::string::npos && out.find('E') == std::string::npos)
                out += ".0";
            return out;
        }
        case Kind::String: return s;
        case Kind::Array: return "<list>";
        case Kind::Object: return "<dict>";
        case Kind::Function: return "<function>";
        }
        return "";
    }

    const Value *find(const std::string &key) const
    {
        if (kind != Kind::Object || !obj) return nullptr;
        for (const auto &kv : *obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }

    bool set(const std::string &key, Value v)
    {
        if (kind != Kind::Object || !obj) return false;
        for (auto &kv : *obj)
            if (kv.first == key)
            {
                kv.second = std::move(v);
                return true;
            }
        obj->emplace_back(key, std::move(v));
        return true;
    }

    size_t length() const
    {
        if (kind == Kind::Array) return arr ? arr->size() : 0;
        if (kind == Kind::Object) return obj ? obj->size() : 0;
        if (kind == Kind::String)
        {
            size_t n = 0;
            for (size_t p = 0; p < s.size();)
            {
                unsigned char c = (unsigned char)s[p];
                size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
                p += std::min(len, s.size() - p);
                ++n;
            }
            return n;
        }
        return 0;
    }
};

// ============================================================================
// JSON serialization (filter `tojson`, HTML-safe like Jinja2)
// ============================================================================
namespace detail
{
    inline void json_escape_string(const std::string &in, std::string &out)
    {
        out += '"';
        for (unsigned char c : in)
        {
            switch (c)
            {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '<': out += "\\u003c"; break;
            case '>': out += "\\u003e"; break;
            case '&': out += "\\u0026"; break;
            case '\'': out += "\\u0027"; break;
            default:
                if (c < 0x20)
                {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned)c);
                    out += buf;
                }
                else
                {
                    out += (char)c;
                }
            }
        }
        out += '"';
    }

    inline void to_json_into(const Value &v, std::string &out, int depth = 0)
    {
        if (depth > 64) throw std::runtime_error("jinja tojson: nesting too deep");
        switch (v.kind)
        {
        case Value::Kind::Undefined:
        case Value::Kind::None: out += "null"; break;
        case Value::Kind::Bool: out += v.b ? "true" : "false"; break;
        case Value::Kind::Int: out += std::to_string(v.i); break;
        case Value::Kind::Double:
        {
            if (!std::isfinite(v.d))
            {
                out += "null";
                break;
            }
            std::ostringstream os;
            os.precision(15);
            os << v.d;
            out += os.str();
            break;
        }
        case Value::Kind::String: json_escape_string(v.s, out); break;
        case Value::Kind::Array:
        {
            out += '[';
            if (v.arr)
                for (size_t i = 0; i < v.arr->size(); ++i)
                {
                    if (i) out += ", ";
                    to_json_into((*v.arr)[i], out, depth + 1);
                }
            out += ']';
            break;
        }
        case Value::Kind::Object:
        {
            out += '{';
            if (v.obj)
                for (size_t i = 0; i < v.obj->size(); ++i)
                {
                    if (i) out += ", ";
                    json_escape_string((*v.obj)[i].first, out);
                    out += ": ";
                    to_json_into((*v.obj)[i].second, out, depth + 1);
                }
            out += '}';
            break;
        }
        case Value::Kind::Function: out += "null"; break;
        }
    }

    inline bool is_space_cp(int cp)
    {
        return cp >= 0 && unicode_tbl::is_whitespace(cp);
    }

    inline int utf8_cp_at(const std::string &s, size_t &p)
    {
        if (p >= s.size()) return -1;
        unsigned char c = (unsigned char)s[p];
        int len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
        if (p + (size_t)len > s.size()) len = (int)(s.size() - p);
        int cp = len == 1 ? c : len == 2 ? ((c & 0x1F) << 6) | ((unsigned char)s[p + 1] & 0x3F)
                   : len == 3 ? ((c & 0x0F) << 12) | (((unsigned char)s[p + 1] & 0x3F) << 6) |
                                    ((unsigned char)s[p + 2] & 0x3F)
                              : ((c & 0x07) << 18) | (((unsigned char)s[p + 1] & 0x3F) << 12) |
                                    (((unsigned char)s[p + 2] & 0x3F) << 6) |
                                    ((unsigned char)s[p + 3] & 0x3F);
        p += (size_t)len;
        return cp;
    }

    inline std::string utf8_encode_cp(int cp)
    {
        std::string r;
        if (cp < 0x80)
            r += (char)cp;
        else if (cp < 0x800)
        {
            r += (char)(0xC0 | (cp >> 6));
            r += (char)(0x80 | (cp & 0x3F));
        }
        else if (cp < 0x10000)
        {
            r += (char)(0xE0 | (cp >> 12));
            r += (char)(0x80 | ((cp >> 6) & 0x3F));
            r += (char)(0x80 | (cp & 0x3F));
        }
        else
        {
            r += (char)(0xF0 | (cp >> 18));
            r += (char)(0x80 | ((cp >> 12) & 0x3F));
            r += (char)(0x80 | ((cp >> 6) & 0x3F));
            r += (char)(0x80 | (cp & 0x3F));
        }
        return r;
    }

    inline std::string str_strip_chars(const std::string &s, const std::string &chars, bool left,
                                       bool right)
    {
        auto in_set = [&](int cp) {
            for (size_t p = 0; p < chars.size();)
            {
                int c = utf8_cp_at(chars, p);
                if (c == cp) return true;
            }
            return false;
        };
        size_t a = 0, b = s.size();
        if (right)
        {
            // walk codepoints from the end
            std::vector<std::pair<size_t, int>> cps;
            for (size_t p = 0; p < s.size();)
            {
                size_t st = p;
                int cp = utf8_cp_at(s, p);
                cps.emplace_back(st, cp);
            }
            while (b > 0 && !cps.empty() && in_set(cps.back().second))
            {
                b = cps.back().first;
                cps.pop_back();
            }
        }
        if (left && a < b)
        {
            while (a < b)
            {
                size_t p = a;
                int cp = utf8_cp_at(s, p);
                if (!in_set(cp)) break;
                a = p;
            }
        }
        return s.substr(a, b - a);
    }

    inline std::string str_strip_ws(const std::string &s, bool left, bool right)
    {
        size_t a = 0, b = s.size();
        while (a < b)
        {
            size_t p = a;
            int cp = utf8_cp_at(s, p);
            if (!is_space_cp(cp)) break;
            a = p;
        }
        if (right)
        {
            while (b > a)
            {
                size_t st = b - 1;
                while (st > a && (((unsigned char)s[st] & 0xC0) == 0x80)) --st;
                size_t p = st;
                int cp = utf8_cp_at(s, p);
                if (!is_space_cp(cp)) break;
                b = st;
            }
        }
        return s.substr(a, b - a);
    }
} // namespace detail

inline std::string to_json(const Value &v)
{
    std::string out;
    detail::to_json_into(v, out);
    return out;
}

// ============================================================================
// Expression AST
// ============================================================================
struct Expr
{
    virtual ~Expr() = default;
};
using ExprPtr = std::shared_ptr<Expr>;

struct LitExpr : Expr
{
    Value v;
};
struct NameExpr : Expr
{
    std::string name;
};
struct AttrExpr : Expr
{
    ExprPtr obj;
    std::string attr;
};
struct IndexExpr : Expr
{
    ExprPtr obj, index;
};
struct SliceExpr : Expr
{
    ExprPtr obj, start, stop, step;
};
struct CallExpr : Expr
{
    ExprPtr callee;
    std::vector<ExprPtr> args;
    std::vector<std::pair<std::string, ExprPtr>> kwargs;
};
struct FilterExpr : Expr
{
    ExprPtr value;
    std::string name;
    std::vector<ExprPtr> args;
    std::vector<std::pair<std::string, ExprPtr>> kwargs;
};
struct UnaryExpr : Expr
{
    std::string op;
    ExprPtr operand;
};
struct BinaryExpr : Expr
{
    std::string op;
    ExprPtr lhs, rhs;
};
struct TestExpr : Expr
{
    ExprPtr value;
    std::string test;
    bool negated = false;
};
struct TernaryExpr : Expr
{
    ExprPtr then_expr, cond, else_expr;
};
struct ListExpr : Expr
{
    std::vector<ExprPtr> items;
};
struct DictExpr : Expr
{
    std::vector<std::pair<ExprPtr, ExprPtr>> items;
};

// ============================================================================
// Expression tokenizer + parser
// ============================================================================
namespace detail
{
    struct ETok
    {
        enum class Type
        {
            End,
            Ident,
            Number,
            String,
            Op,
            Punct
        };
        Type type = Type::End;
        std::string text;
        double num = 0.0;
        size_t pos = 0;
    };

    inline std::vector<ETok> tokenize_expr(const std::string &src)
    {
        std::vector<ETok> out;
        size_t i = 0, n = src.size();
        while (i < n)
        {
            unsigned char c = (unsigned char)src[i];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
            {
                ++i;
                continue;
            }
            size_t start = i;
            if (std::isalpha(c) || c == '_')
            {
                size_t j = i + 1;
                while (j < n && (std::isalnum((unsigned char)src[j]) || src[j] == '_')) ++j;
                out.push_back({ETok::Type::Ident, src.substr(i, j - i), 0.0, i});
                i = j;
                continue;
            }
            if (std::isdigit(c))
            {
                size_t j = i;
                bool flt = false;
                while (j < n && (std::isdigit((unsigned char)src[j]) || src[j] == '.'))
                {
                    if (src[j] == '.')
                    {
                        if (flt) break;
                        flt = true;
                    }
                    ++j;
                }
                if (j < n && (src[j] == 'e' || src[j] == 'E'))
                {
                    flt = true;
                    ++j;
                    if (j < n && (src[j] == '+' || src[j] == '-')) ++j;
                    while (j < n && std::isdigit((unsigned char)src[j])) ++j;
                }
                std::string t = src.substr(i, j - i);
                out.push_back({ETok::Type::Number, t, std::strtod(t.c_str(), nullptr), i});
                i = j;
                continue;
            }
            if (c == '\'' || c == '"')
            {
                char quote = (char)c;
                size_t j = i + 1;
                std::string val;
                bool closed = false;
                while (j < n)
                {
                    char ch = src[j];
                    if (ch == quote)
                    {
                        closed = true;
                        ++j;
                        break;
                    }
                    if (ch == '\\' && j + 1 < n)
                    {
                        char e = src[j + 1];
                        j += 2;
                        switch (e)
                        {
                        case 'n': val += '\n'; break;
                        case 'r': val += '\r'; break;
                        case 't': val += '\t'; break;
                        case 'b': val += '\b'; break;
                        case 'f': val += '\f'; break;
                        case '\\': val += '\\'; break;
                        case '\'': val += '\''; break;
                        case '"': val += '"'; break;
                        case '0': val += '\0'; break;
                        case 'u':
                        {
                            if (j + 4 <= n)
                            {
                                unsigned cp = 0;
                                for (int k = 0; k < 4; ++k)
                                {
                                    char h = src[j + k];
                                    cp <<= 4;
                                    if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                                    else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                                    else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                                    else cp = 0xFFFD;
                                }
                                val += utf8_encode_cp((int)cp);
                                j += 4;
                            }
                            break;
                        }
                        default: val += e; break;
                        }
                    }
                    else
                    {
                        val += ch;
                        ++j;
                    }
                }
                if (!closed)
                    throw std::runtime_error("jinja: unterminated string literal at " +
                                             std::to_string(start));
                out.push_back({ETok::Type::String, val, 0.0, start});
                i = j;
                continue;
            }
            // operators / punctuation
            auto push_op = [&](size_t len, const char *txt) {
                out.push_back({ETok::Type::Op, txt, 0.0, start});
                i += len;
            };
            if (i + 1 < n)
            {
                std::string two = src.substr(i, 2);
                if (two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "//" ||
                    two == "**")
                {
                    push_op(2, two == "==" ? "==" : two == "!=" ? "!=" : two == "<=" ? "<="
                                     : two == ">=" ? ">=" : two == "//" ? "//" : "**");
                    continue;
                }
            }
            if (c == '=' || c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '~' ||
                c == '|' || c == '<' || c == '>' || c == '.' || c == ':' || c == ',')
            {
                std::string op(1, (char)c);
                out.push_back({c == '.' || c == ':' || c == ',' ? ETok::Type::Punct
                                                               : ETok::Type::Op,
                               op, 0.0, start});
                ++i;
                continue;
            }
            if (c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}')
            {
                out.push_back({ETok::Type::Punct, std::string(1, (char)c), 0.0, start});
                ++i;
                continue;
            }
            throw std::runtime_error(std::string("jinja: unexpected character '") + (char)c +
                                     "' in expression");
        }
        out.push_back({ETok::Type::End, "", 0.0, n});
        return out;
    }

    class ExprParser
    {
    public:
        explicit ExprParser(std::vector<ETok> toks) : toks_(std::move(toks)) {}

        ExprPtr parse()
        {
            ExprPtr e = parse_conditional();
            if (cur().type != ETok::Type::End)
                throw std::runtime_error("jinja: unexpected token '" + cur().text +
                                         "' in expression");
            return e;
        }

    private:
        const ETok &cur() const { return toks_[p_]; }
        const ETok &peek(size_t k = 1) const
        {
            return toks_[std::min(p_ + k, toks_.size() - 1)];
        }
        bool at_ident(const char *s) const
        {
            return cur().type == ETok::Type::Ident && cur().text == s;
        }
        bool at_op(const char *s) const
        {
            return cur().type == ETok::Type::Op && cur().text == s;
        }
        bool at_punct(const char *s) const
        {
            return cur().type == ETok::Type::Punct && cur().text == s;
        }
        bool accept_ident(const char *s)
        {
            if (!at_ident(s)) return false;
            ++p_;
            return true;
        }
        bool accept_op(const char *s)
        {
            if (!at_op(s)) return false;
            ++p_;
            return true;
        }
        bool accept_punct(const char *s)
        {
            if (!at_punct(s)) return false;
            ++p_;
            return true;
        }
        void expect_punct(const char *s)
        {
            if (!accept_punct(s))
                throw std::runtime_error(std::string("jinja: expected '") + s + "' near '" +
                                         cur().text + "'");
        }

        ExprPtr parse_conditional()
        {
            ExprPtr e = parse_or();
            if (accept_ident("if"))
            {
                auto t = std::make_shared<TernaryExpr>();
                t->then_expr = e;
                t->cond = parse_or();
                if (!accept_ident("else"))
                    throw std::runtime_error("jinja: inline conditional requires 'else'");
                t->else_expr = parse_conditional();
                return t;
            }
            return e;
        }
        ExprPtr parse_or()
        {
            ExprPtr e = parse_and();
            while (accept_ident("or"))
            {
                auto b = std::make_shared<BinaryExpr>();
                b->op = "or";
                b->lhs = e;
                b->rhs = parse_and();
                e = b;
            }
            return e;
        }
        ExprPtr parse_and()
        {
            ExprPtr e = parse_not();
            while (accept_ident("and"))
            {
                auto b = std::make_shared<BinaryExpr>();
                b->op = "and";
                b->lhs = e;
                b->rhs = parse_not();
                e = b;
            }
            return e;
        }
        ExprPtr parse_not()
        {
            if (accept_ident("not"))
            {
                auto u = std::make_shared<UnaryExpr>();
                u->op = "not";
                u->operand = parse_not();
                return u;
            }
            return parse_compare();
        }
        ExprPtr parse_compare()
        {
            ExprPtr e = parse_concat();
            while (true)
            {
                std::string op;
                if (at_op("==") || at_op("!=") || at_op("<") || at_op("<=") || at_op(">") ||
                    at_op(">="))
                {
                    op = cur().text;
                    ++p_;
                }
                else if (accept_ident("in"))
                {
                    op = "in";
                }
                else if (at_ident("not") && peek().type == ETok::Type::Ident &&
                         peek().text == "in")
                {
                    p_ += 2;
                    op = "not in";
                }
                else if (accept_ident("is"))
                {
                    bool neg = accept_ident("not");
                    if (cur().type != ETok::Type::Ident)
                        throw std::runtime_error("jinja: expected test name after 'is'");
                    auto t = std::make_shared<TestExpr>();
                    t->value = e;
                    t->test = cur().text;
                    t->negated = neg;
                    ++p_;
                    e = t;
                    continue;
                }
                else
                {
                    break;
                }
                auto b = std::make_shared<BinaryExpr>();
                b->op = op;
                b->lhs = e;
                b->rhs = parse_concat();
                e = b;
            }
            return e;
        }
        ExprPtr parse_concat()
        {
            ExprPtr e = parse_add();
            while (accept_op("~"))
            {
                auto b = std::make_shared<BinaryExpr>();
                b->op = "~";
                b->lhs = e;
                b->rhs = parse_add();
                e = b;
            }
            return e;
        }
        ExprPtr parse_add()
        {
            ExprPtr e = parse_mul();
            while (at_op("+") || at_op("-"))
            {
                std::string op = cur().text;
                ++p_;
                auto b = std::make_shared<BinaryExpr>();
                b->op = op;
                b->lhs = e;
                b->rhs = parse_mul();
                e = b;
            }
            return e;
        }
        ExprPtr parse_mul()
        {
            ExprPtr e = parse_unary();
            while (at_op("*") || at_op("/") || at_op("//") || at_op("%") || at_op("**"))
            {
                std::string op = cur().text;
                ++p_;
                auto b = std::make_shared<BinaryExpr>();
                b->op = op;
                b->lhs = e;
                b->rhs = parse_unary();
                e = b;
            }
            return e;
        }
        ExprPtr parse_unary()
        {
            if (at_op("-") || at_op("+"))
            {
                std::string op = cur().text;
                ++p_;
                auto u = std::make_shared<UnaryExpr>();
                u->op = op;
                u->operand = parse_unary();
                return u;
            }
            return parse_postfix();
        }
        ExprPtr parse_postfix()
        {
            ExprPtr e = parse_primary();
            while (true)
            {
                if (accept_punct("."))
                {
                    if (cur().type != ETok::Type::Ident)
                        throw std::runtime_error("jinja: expected attribute name after '.'");
                    auto a = std::make_shared<AttrExpr>();
                    a->obj = e;
                    a->attr = cur().text;
                    ++p_;
                    e = a;
                }
                else if (accept_punct("["))
                {
                    ExprPtr first, second, third;
                    bool is_slice = false;
                    if (!at_punct(":") && !at_punct("]")) first = parse_conditional();
                    if (accept_punct(":"))
                    {
                        is_slice = true;
                        if (!at_punct(":") && !at_punct("]")) second = parse_conditional();
                        if (accept_punct(":"))
                        {
                            if (!at_punct("]")) third = parse_conditional();
                        }
                    }
                    expect_punct("]");
                    if (is_slice)
                    {
                        auto sl = std::make_shared<SliceExpr>();
                        sl->obj = e;
                        sl->start = first;
                        sl->stop = second;
                        sl->step = third;
                        e = sl;
                    }
                    else
                    {
                        if (!first)
                            throw std::runtime_error("jinja: empty index expression");
                        auto ix = std::make_shared<IndexExpr>();
                        ix->obj = e;
                        ix->index = first;
                        e = ix;
                    }
                }
                else if (accept_punct("("))
                {
                    auto call = std::make_shared<CallExpr>();
                    call->callee = e;
                    if (!accept_punct(")"))
                    {
                        while (true)
                        {
                            if (cur().type == ETok::Type::Ident && peek().type == ETok::Type::Op &&
                                peek().text == "=")
                            {
                                std::string key = cur().text;
                                p_ += 2;
                                call->kwargs.emplace_back(key, parse_conditional());
                            }
                            else
                            {
                                call->args.push_back(parse_conditional());
                            }
                            if (accept_punct(","))
                            {
                                if (at_punct(")")) break;
                                continue;
                            }
                            break;
                        }
                        expect_punct(")");
                    }
                    e = call;
                }
                else if (accept_op("|"))
                {
                    if (cur().type != ETok::Type::Ident)
                        throw std::runtime_error("jinja: expected filter name after '|'");
                    auto f = std::make_shared<FilterExpr>();
                    f->value = e;
                    f->name = cur().text;
                    ++p_;
                    if (accept_punct("("))
                    {
                        if (!accept_punct(")"))
                        {
                            while (true)
                            {
                                if (cur().type == ETok::Type::Ident &&
                                    peek().type == ETok::Type::Op && peek().text == "=")
                                {
                                    std::string key = cur().text;
                                    p_ += 2;
                                    f->kwargs.emplace_back(key, parse_conditional());
                                }
                                else
                                {
                                    f->args.push_back(parse_conditional());
                                }
                                if (accept_punct(","))
                                {
                                    if (at_punct(")")) break;
                                    continue;
                                }
                                break;
                            }
                            expect_punct(")");
                        }
                    }
                    e = f;
                }
                else
                {
                    break;
                }
            }
            return e;
        }
        ExprPtr parse_primary()
        {
            const ETok &t = cur();
            if (t.type == ETok::Type::Number)
            {
                auto l = std::make_shared<LitExpr>();
                if (t.text.find('.') != std::string::npos || t.text.find('e') != std::string::npos ||
                    t.text.find('E') != std::string::npos)
                    l->v = Value::number(t.num);
                else
                    l->v = Value::integer((int64_t)std::strtoll(t.text.c_str(), nullptr, 10));
                ++p_;
                return l;
            }
            if (t.type == ETok::Type::String)
            {
                auto l = std::make_shared<LitExpr>();
                l->v = Value::string(t.text);
                ++p_;
                return l;
            }
            if (t.type == ETok::Type::Ident)
            {
                if (t.text == "true" || t.text == "True")
                {
                    ++p_;
                    auto l = std::make_shared<LitExpr>();
                    l->v = Value::boolean(true);
                    return l;
                }
                if (t.text == "false" || t.text == "False")
                {
                    ++p_;
                    auto l = std::make_shared<LitExpr>();
                    l->v = Value::boolean(false);
                    return l;
                }
                if (t.text == "none" || t.text == "None")
                {
                    ++p_;
                    auto l = std::make_shared<LitExpr>();
                    l->v = Value::none();
                    return l;
                }
                auto n = std::make_shared<NameExpr>();
                n->name = t.text;
                ++p_;
                return n;
            }
            if (accept_punct("("))
            {
                if (accept_punct(")"))
                {
                    auto l = std::make_shared<ListExpr>();
                    return l;
                }
                ExprPtr e = parse_conditional();
                if (accept_punct(","))
                {
                    auto l = std::make_shared<ListExpr>();
                    l->items.push_back(e);
                    while (!accept_punct(")"))
                    {
                        l->items.push_back(parse_conditional());
                        if (!accept_punct(",")) break;
                        if (at_punct(")")) break;
                    }
                    expect_punct(")");
                    return l;
                }
                expect_punct(")");
                return e;
            }
            if (accept_punct("["))
            {
                auto l = std::make_shared<ListExpr>();
                if (!accept_punct("]"))
                {
                    while (true)
                    {
                        l->items.push_back(parse_conditional());
                        if (accept_punct(","))
                        {
                            if (at_punct("]")) break;
                            continue;
                        }
                        break;
                    }
                    expect_punct("]");
                }
                return l;
            }
            if (accept_punct("{"))
            {
                auto d = std::make_shared<DictExpr>();
                if (!accept_punct("}"))
                {
                    while (true)
                    {
                        ExprPtr k = parse_conditional();
                        expect_punct(":");
                        ExprPtr v = parse_conditional();
                        d->items.emplace_back(k, v);
                        if (accept_punct(","))
                        {
                            if (at_punct("}")) break;
                            continue;
                        }
                        break;
                    }
                    expect_punct("}");
                }
                return d;
            }
            throw std::runtime_error("jinja: unexpected token '" + t.text + "' in expression");
        }

        std::vector<ETok> toks_;
        size_t p_ = 0;
    };

    inline ExprPtr parse_expr(const std::string &src)
    {
        ExprParser p(tokenize_expr(src));
        return p.parse();
    }
} // namespace detail

// ============================================================================
// Template AST nodes
// ============================================================================
struct Node
{
    virtual ~Node() = default;
};
using NodePtr = std::unique_ptr<Node>;

struct TextNode : Node
{
    std::string text;
};
struct OutputNode : Node
{
    ExprPtr expr;
};
struct IfNode : Node
{
    std::vector<std::pair<ExprPtr, std::vector<NodePtr>>> branches;
    std::vector<NodePtr> else_body;
};
struct ForNode : Node
{
    std::vector<std::string> targets;
    ExprPtr iter;
    std::vector<NodePtr> body;
    std::vector<NodePtr> else_body;
};
struct SetNode : Node
{
    std::vector<std::string> target; // name(.attr)*
    ExprPtr value;
};
struct MacroNode : Node
{
    std::string name;
    struct Param
    {
        std::string name;
        ExprPtr def;
    };
    std::vector<Param> params;
    std::vector<NodePtr> body;
};

struct Program
{
    std::vector<NodePtr> nodes;
};

// ============================================================================
// Lexer for template tags (with Jinja whitespace control)
// ============================================================================
namespace detail
{
    struct TTok
    {
        enum class Type
        {
            Text,
            Output,
            Statement,
            Comment
        };
        Type type = Type::Text;
        std::string text;
        bool trim_left = false, trim_right = false;
    };

    inline std::string rtrim_ws(const std::string &s)
    {
        size_t b = s.size();
        while (b > 0 && std::isspace((unsigned char)s[b - 1])) --b;
        return s.substr(0, b);
    }
    inline std::string ltrim_ws(const std::string &s)
    {
        size_t a = 0;
        while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
        return s.substr(a);
    }

    inline std::vector<TTok> lex_template(const std::string &src, bool trim_blocks,
                                          bool lstrip_blocks)
    {
        std::vector<TTok> toks;
        size_t i = 0, n = src.size();
        std::string text;
        auto flush_text = [&]() {
            if (!text.empty())
            {
                toks.push_back({TTok::Type::Text, text, false, false});
                text.clear();
            }
        };
        while (i < n)
        {
            size_t next = n;
            int kind = 0; // 1 {{, 2 {%, 3 {#
            for (size_t p = i; p + 1 < n; ++p)
            {
                if (src[p] == '{' && (src[p + 1] == '{' || src[p + 1] == '%' || src[p + 1] == '#'))
                {
                    next = p;
                    kind = src[p + 1] == '{' ? 1 : src[p + 1] == '%' ? 2 : 3;
                    break;
                }
            }
            if (next >= n)
            {
                text.append(src, i, n - i);
                break;
            }
            text.append(src, i, next - i);
            size_t p = next + 2;
            bool trim_left = false;
            if (p < n && (src[p] == '-' || src[p] == '+'))
            {
                trim_left = src[p] == '-';
                ++p;
            }
            const char *close = kind == 1 ? "}}" : kind == 2 ? "%}" : "#}";
            size_t q = p;
            char quote = 0;
            while (q + 1 < n)
            {
                char c = src[q];
                if (quote)
                {
                    if (c == '\\') ++q;
                    else if (c == quote) quote = 0;
                }
                else if (c == '\'' || c == '"')
                {
                    quote = c;
                }
                else if (c == close[0] && src[q + 1] == close[1])
                {
                    break;
                }
                ++q;
            }
            if (q + 1 >= n)
                throw std::runtime_error("jinja: unterminated tag");
            size_t end_content = q;
            bool trim_right = false;
            if (end_content > p && src[end_content - 1] == '-')
            {
                trim_right = true;
                --end_content;
            }
            else if (end_content > p && src[end_content - 1] == '+')
            {
                --end_content;
            }
            std::string content = src.substr(p, end_content - p);
            // trim surrounding spaces inside tag
            size_t a = 0, b = content.size();
            while (a < b && std::isspace((unsigned char)content[a])) ++a;
            while (b > a && std::isspace((unsigned char)content[b - 1])) --b;
            content = content.substr(a, b - a);

            // lstrip_blocks: remove leading spaces/tabs on the current line before a block tag
            if (kind != 1 && lstrip_blocks && !trim_left)
            {
                size_t line_start = text.rfind('\n');
                size_t start = line_start == std::string::npos ? 0 : line_start + 1;
                bool only_ws = true;
                for (size_t k = start; k < text.size(); ++k)
                    if (text[k] != ' ' && text[k] != '\t' && text[k] != '\r')
                    {
                        only_ws = false;
                        break;
                    }
                if (only_ws) text.erase(start);
            }
            if (kind == 3)
            {
                // comment: keep whitespace control effects
                if (trim_left) text = rtrim_ws(text);
                flush_text();
                i = q + 2;
                if (trim_right)
                    while (i < n && std::isspace((unsigned char)src[i])) ++i;
                continue;
            }
            if (trim_left) text = rtrim_ws(text);
            flush_text();
            toks.push_back({kind == 1 ? TTok::Type::Output : TTok::Type::Statement,
                            content, trim_left, trim_right});

            i = q + 2;
            if (trim_right)
            {
                while (i < n && std::isspace((unsigned char)src[i])) ++i;
            }
            else if (kind == 2 && trim_blocks)
            {
                if (i < n && src[i] == '\r') ++i;
                if (i < n && src[i] == '\n') ++i;
            }
        }
        flush_text();

        // Remove empty text tokens.
        std::vector<TTok> filtered;
        filtered.reserve(toks.size());
        for (auto &t : toks)
            if (t.type != TTok::Type::Text || !t.text.empty()) filtered.push_back(std::move(t));
        return filtered;
    }

    inline std::pair<std::string, std::string> split_command(const std::string &s)
    {
        size_t a = 0;
        while (a < s.size() && !std::isspace((unsigned char)s[a]) && s[a] != '(') ++a;
        std::string cmd = s.substr(0, a);
        size_t b = a;
        while (b < s.size() && std::isspace((unsigned char)s[b])) ++b;
        return {cmd, s.substr(b)};
    }

    // Parse a macro/for header with balanced parentheses.
    inline size_t find_top_level(const std::string &s, const std::string &needle, size_t from = 0)
    {
        int paren = 0, bracket = 0, brace = 0;
        char quote = 0;
        for (size_t i = from; i < s.size(); ++i)
        {
            char c = s[i];
            if (quote)
            {
                if (c == '\\') ++i;
                else if (c == quote) quote = 0;
                continue;
            }
            if (c == '\'' || c == '"')
            {
                quote = c;
                continue;
            }
            if (paren == 0 && bracket == 0 && brace == 0 &&
                i + needle.size() <= s.size() && s.compare(i, needle.size(), needle) == 0)
                return i;
            if (c == '(') ++paren;
            else if (c == ')') --paren;
            else if (c == '[') ++bracket;
            else if (c == ']') --bracket;
            else if (c == '{') ++brace;
            else if (c == '}') --brace;
        }
        return std::string::npos;
    }

    inline std::vector<std::string> split_top_level_commas(const std::string &s)
    {
        std::vector<std::string> out;
        int paren = 0, bracket = 0, brace = 0;
        char quote = 0;
        size_t start = 0;
        for (size_t i = 0; i < s.size(); ++i)
        {
            char c = s[i];
            if (quote)
            {
                if (c == '\\') ++i;
                else if (c == quote) quote = 0;
                continue;
            }
            if (c == '\'' || c == '"')
            {
                quote = c;
                continue;
            }
            if (c == '(') ++paren;
            else if (c == ')') --paren;
            else if (c == '[') ++bracket;
            else if (c == ']') --bracket;
            else if (c == '{') ++brace;
            else if (c == '}') --brace;
            if (c == ',' && paren == 0 && bracket == 0 && brace == 0)
            {
                out.push_back(s.substr(start, i - start));
                start = i + 1;
            }
        }
        if (start < s.size()) out.push_back(s.substr(start));
        for (auto &x : out)
        {
            size_t a = 0, b = x.size();
            while (a < b && std::isspace((unsigned char)x[a])) ++a;
            while (b > a && std::isspace((unsigned char)x[b - 1])) --b;
            x = x.substr(a, b - a);
        }
        return out;
    }

    class TemplateParser
    {
    public:
        explicit TemplateParser(std::vector<TTok> toks) : toks_(std::move(toks)) {}

        std::shared_ptr<Program> parse_program()
        {
            auto prog = std::make_shared<Program>();
            std::string stop_cmd, stop_rest;
            prog->nodes = parse_nodes({}, stop_cmd, stop_rest);
            if (!stop_cmd.empty())
                throw std::runtime_error("jinja: unexpected tag '" + stop_cmd + "'");
            return prog;
        }

    private:
        std::vector<TTok> toks_;
        size_t idx_ = 0;

        std::vector<NodePtr> parse_nodes(const std::vector<std::string> &stops,
                                         std::string &stop_cmd, std::string &stop_rest)
        {
            std::vector<NodePtr> nodes;
            while (idx_ < toks_.size())
            {
                const TTok &t = toks_[idx_];
                if (t.type == TTok::Type::Text)
                {
                    auto n = std::make_unique<TextNode>();
                    n->text = t.text;
                    nodes.push_back(std::move(n));
                    ++idx_;
                    continue;
                }
                if (t.type == TTok::Type::Output)
                {
                    auto n = std::make_unique<OutputNode>();
                    n->expr = parse_expr(t.text);
                    nodes.push_back(std::move(n));
                    ++idx_;
                    continue;
                }
                // Statement
                auto [cmd, rest] = split_command(t.text);
                for (const auto &s : stops)
                    if (cmd == s)
                    {
                        stop_cmd = cmd;
                        stop_rest = rest;
                        return nodes; // caller consumes
                    }
                if (cmd == "if")
                {
                    auto n = std::make_unique<IfNode>();
                    ExprPtr cond = parse_expr(rest);
                    ++idx_;
                    while (true)
                    {
                        std::string sc, sr;
                        auto body = parse_nodes({"elif", "else", "endif"}, sc, sr);
                        n->branches.emplace_back(cond, std::move(body));
                        if (sc == "elif")
                        {
                            cond = parse_expr(sr);
                            ++idx_;
                            continue;
                        }
                        if (sc == "else")
                        {
                            ++idx_;
                            std::string sc2, sr2;
                            n->else_body = parse_nodes({"endif"}, sc2, sr2);
                            if (sc2 != "endif")
                                throw std::runtime_error("jinja: missing endif");
                            ++idx_;
                            break;
                        }
                        if (sc == "endif")
                        {
                            ++idx_;
                            break;
                        }
                        throw std::runtime_error("jinja: missing endif");
                    }
                    nodes.push_back(std::move(n));
                    continue;
                }
                if (cmd == "for")
                {
                    size_t pin = find_top_level(rest, " in ");
                    if (pin == std::string::npos)
                        throw std::runtime_error("jinja: malformed for tag: " + t.text);
                    auto n = std::make_unique<ForNode>();
                    std::string targets = rest.substr(0, pin);
                    for (auto &x : split_top_level_commas(targets))
                    {
                        if (x.empty())
                            throw std::runtime_error("jinja: empty for target");
                        n->targets.push_back(x);
                    }
                    n->iter = parse_expr(rest.substr(pin + 4));
                    ++idx_;
                    std::string sc, sr;
                    n->body = parse_nodes({"else", "endfor"}, sc, sr);
                    if (sc == "else")
                    {
                        ++idx_;
                        std::string sc2, sr2;
                        n->else_body = parse_nodes({"endfor"}, sc2, sr2);
                        if (sc2 != "endfor") throw std::runtime_error("jinja: missing endfor");
                        ++idx_;
                    }
                    else if (sc == "endfor")
                    {
                        ++idx_;
                    }
                    else
                    {
                        throw std::runtime_error("jinja: missing endfor");
                    }
                    nodes.push_back(std::move(n));
                    continue;
                }
                if (cmd == "set")
                {
                    size_t eq = find_top_level(rest, "=");
                    if (eq == std::string::npos)
                        throw std::runtime_error("jinja: malformed set tag: " + t.text);
                    auto n = std::make_unique<SetNode>();
                    std::string lhs = rest.substr(0, eq);
                    size_t a = 0, b = lhs.size();
                    while (a < b && std::isspace((unsigned char)lhs[a])) ++a;
                    while (b > a && std::isspace((unsigned char)lhs[b - 1])) --b;
                    lhs = lhs.substr(a, b - a);
                    size_t p = 0, st = 0;
                    while (p <= lhs.size())
                    {
                        if (p == lhs.size() || lhs[p] == '.')
                        {
                            std::string part = lhs.substr(st, p - st);
                            if (part.empty())
                                throw std::runtime_error("jinja: bad set target: " + lhs);
                            n->target.push_back(part);
                            st = p + 1;
                        }
                        ++p;
                    }
                    n->value = parse_expr(rest.substr(eq + 1));
                    ++idx_;
                    nodes.push_back(std::move(n));
                    continue;
                }
                if (cmd == "macro")
                {
                    size_t lp = find_top_level(rest, "(");
                    size_t rp = rest.rfind(')');
                    if (lp == std::string::npos || rp == std::string::npos || rp < lp)
                        throw std::runtime_error("jinja: malformed macro tag: " + t.text);
                    auto n = std::make_unique<MacroNode>();
                    n->name = rest.substr(0, lp);
                    while (!n->name.empty() && std::isspace((unsigned char)n->name.back()))
                        n->name.pop_back();
                    std::string plist = rest.substr(lp + 1, rp - lp - 1);
                    if (!plist.empty())
                    {
                        for (auto &p : split_top_level_commas(plist))
                        {
                            if (p.empty()) continue;
                            size_t peq = find_top_level(p, "=");
                            if (peq == std::string::npos)
                                n->params.push_back({p, nullptr});
                            else
                            {
                                std::string pn = p.substr(0, peq);
                                while (!pn.empty() && std::isspace((unsigned char)pn.back()))
                                    pn.pop_back();
                                n->params.push_back({pn, parse_expr(p.substr(peq + 1))});
                            }
                        }
                    }
                    ++idx_;
                    std::string sc, sr;
                    n->body = parse_nodes({"endmacro"}, sc, sr);
                    if (sc != "endmacro") throw std::runtime_error("jinja: missing endmacro");
                    ++idx_;
                    nodes.push_back(std::move(n));
                    continue;
                }
                throw std::runtime_error("jinja: unsupported/unknown tag '" + cmd + "'");
            }
            return nodes;
        }
    };
} // namespace detail

// ============================================================================
// Renderer
// ============================================================================
class Renderer
{
public:
    explicit Renderer(const Program &prog) : prog_(prog) {}

    std::string render(const std::unordered_map<std::string, Value> &vars)
    {
        out_.clear();
        // Chat prompts are a few KB: one reserve beats the ~6 geometric
        // reallocations a growing string does per rendered turn.
        if (out_.capacity() < 4096) out_.reserve(4096);
        scopes_.clear();
        scopes_.emplace_back();
        scopes_.back().vars.reserve(vars.size());
        for (auto &kv : vars) scopes_.back().vars.emplace(kv.first, kv.second);
        exec_nodes(prog_.nodes);
        return std::move(out_);
    }

private:
    struct Scope
    {
        std::unordered_map<std::string, Value> vars;
    };

    const Program &prog_;
    std::vector<Scope> scopes_;
    std::string out_;

    static std::string type_name(const Value &v)
    {
        switch (v.kind)
        {
        case Value::Kind::Undefined: return "undefined";
        case Value::Kind::None: return "NoneType";
        case Value::Kind::Bool: return "bool";
        case Value::Kind::Int: return "int";
        case Value::Kind::Double: return "float";
        case Value::Kind::String: return "str";
        case Value::Kind::Array: return "list";
        case Value::Kind::Object: return "dict";
        case Value::Kind::Function: return "function";
        }
        return "";
    }

    [[noreturn]] void fail(const std::string &msg) const
    {
        throw std::runtime_error("jinja: " + msg);
    }

    void exec_nodes(const std::vector<NodePtr> &nodes)
    {
        for (const auto &np : nodes) exec_node(*np);
    }

    void exec_node(const Node &node)
    {
        if (auto *t = dynamic_cast<const TextNode *>(&node))
        {
            out_ += t->text;
            return;
        }
        if (auto *o = dynamic_cast<const OutputNode *>(&node))
        {
            out_ += eval(*o->expr).to_string();
            return;
        }
        if (auto *s = dynamic_cast<const SetNode *>(&node))
        {
            Value v = eval(*s->value);
            assign(s->target, std::move(v));
            return;
        }
        if (auto *f = dynamic_cast<const ForNode *>(&node))
        {
            exec_for(*f);
            return;
        }
        if (auto *i = dynamic_cast<const IfNode *>(&node))
        {
            for (auto &[cond, body] : i->branches)
                if (eval(*cond).truthy())
                {
                    exec_nodes(body);
                    return;
                }
            exec_nodes(i->else_body);
            return;
        }
        if (auto *m = dynamic_cast<const MacroNode *>(&node))
        {
            const MacroNode *mp = m;
            Value fn = Value::function(
                [this, mp](const std::vector<Value> &args,
                           const std::vector<std::pair<std::string, Value>> &kwargs) -> Value {
                    return Value::string(invoke_macro(*mp, args, kwargs));
                });
            define_var(m->name, std::move(fn));
            return;
        }
        fail("unknown template node");
    }

    void define_var(const std::string &name, Value v)
    {
        if (scopes_.empty()) scopes_.emplace_back();
        scopes_.back().vars[name] = std::move(v);
    }

    void assign(const std::vector<std::string> &path, Value v)
    {
        if (path.empty()) fail("empty assignment target");
        if (path.size() == 1)
        {
            define_var(path[0], std::move(v));
            return;
        }
        Value *cur = lookup_ptr(path[0]);
        if (!cur) fail("undefined assignment target '" + path[0] + "'");
        for (size_t k = 1; k + 1 < path.size(); ++k)
        {
            Value *nxt = nullptr;
            if (cur->kind == Value::Kind::Object && cur->obj)
                for (auto &kv : *cur->obj)
                    if (kv.first == path[k])
                    {
                        nxt = &kv.second;
                        break;
                    }
            if (!nxt) fail("undefined assignment attribute '" + path[k] + "'");
            cur = nxt;
        }
        if (cur->kind != Value::Kind::Object || !cur->obj)
            fail("cannot assign attribute on non-object");
        if (!cur->set(path.back(), std::move(v)))
            fail("cannot assign attribute '" + path.back() + "'");
    }

    Value *lookup_ptr(const std::string &name)
    {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it)
        {
            auto f = it->vars.find(name);
            if (f != it->vars.end()) return &f->second;
        }
        return nullptr;
    }

    Value lookup(const std::string &name)
    {
        if (Value *v = lookup_ptr(name)) return *v;
        if (name == "namespace")
        {
            return Value::function(
                [](const std::vector<Value> &args,
                   const std::vector<std::pair<std::string, Value>> &kwargs) -> Value {
                    std::vector<std::pair<std::string, Value>> fields;
                    if (!args.empty() && args[0].kind == Value::Kind::Object && args[0].obj)
                        fields = *args[0].obj;
                    for (auto &kv : kwargs) fields.emplace_back(kv.first, kv.second);
                    return Value::object(std::move(fields));
                });
        }
        if (name == "raise_exception")
        {
            return Value::function(
                [this](const std::vector<Value> &args,
                       const std::vector<std::pair<std::string, Value>> &) -> Value {
                    std::string msg;
                    if (!args.empty()) msg = args[0].to_string();
                    fail(msg.empty() ? "chat template raised an exception" : msg);
                    return Value::undefined();
                });
        }
        if (name == "range")
        {
            return Value::function(
                [](const std::vector<Value> &args,
                   const std::vector<std::pair<std::string, Value>> &) -> Value {
                    int64_t a = 0, b = 0, step = 1;
                    if (args.size() == 1) b = args[0].as_int();
                    else if (args.size() >= 2)
                    {
                        a = args[0].as_int();
                        b = args[1].as_int();
                        if (args.size() >= 3) step = args[2].as_int();
                    }
                    std::vector<Value> out;
                    if (step > 0)
                        for (int64_t x = a; x < b; x += step) out.push_back(Value::integer(x));
                    else if (step < 0)
                        for (int64_t x = a; x > b; x += step) out.push_back(Value::integer(x));
                    return Value::array(std::move(out));
                });
        }
        return Value::undefined();
    }

    Value eval(const Expr &e)
    {
        if (auto *l = dynamic_cast<const LitExpr *>(&e)) return l->v;
        if (auto *n = dynamic_cast<const NameExpr *>(&e)) return lookup(n->name);
        if (auto *l = dynamic_cast<const ListExpr *>(&e))
        {
            std::vector<Value> items;
            for (auto &x : l->items) items.push_back(eval(*x));
            return Value::array(std::move(items));
        }
        if (auto *d = dynamic_cast<const DictExpr *>(&e))
        {
            std::vector<std::pair<std::string, Value>> fields;
            for (auto &[k, v] : d->items) fields.emplace_back(eval(*k).to_string(), eval(*v));
            return Value::object(std::move(fields));
        }
        if (auto *a = dynamic_cast<const AttrExpr *>(&e))
        {
            Value obj = eval(*a->obj);
            if (obj.kind == Value::Kind::Object && obj.obj)
            {
                if (const Value *v = obj.find(a->attr)) return *v;
            }
            return Value::undefined();
        }
        if (auto *ix = dynamic_cast<const IndexExpr *>(&e))
        {
            Value obj = eval(*ix->obj);
            Value idx = eval(*ix->index);
            if (obj.kind == Value::Kind::Array && obj.arr)
            {
                int64_t i = idx.as_int();
                if (i < 0) i += (int64_t)obj.arr->size();
                if (i < 0 || (size_t)i >= obj.arr->size()) return Value::undefined();
                return (*obj.arr)[(size_t)i];
            }
            if (obj.kind == Value::Kind::String)
            {
                int64_t i = idx.as_int();
                size_t p = 0;
                std::vector<std::pair<size_t, int>> cps;
                while (p < obj.s.size())
                {
                    size_t st = p;
                    int cp = detail::utf8_cp_at(obj.s, p);
                    cps.emplace_back(st, cp);
                }
                if (i < 0) i += (int64_t)cps.size();
                if (i < 0 || (size_t)i >= cps.size()) return Value::undefined();
                return Value::string(obj.s.substr(cps[(size_t)i].first,
                                                  (size_t)(i + 1 < (int64_t)cps.size()
                                                               ? cps[(size_t)i + 1].first -
                                                                     cps[(size_t)i].first
                                                               : obj.s.size() -
                                                                     cps[(size_t)i].first)));
            }
            if (obj.kind == Value::Kind::Object && obj.obj)
            {
                std::string key = idx.to_string();
                if (const Value *v = obj.find(key)) return *v;
                return Value::undefined();
            }
            return Value::undefined();
        }
        if (auto *sl = dynamic_cast<const SliceExpr *>(&e))
        {
            Value obj = eval(*sl->obj);
            int64_t step = sl->step ? eval(*sl->step).as_int() : 1;
            if (step == 0) fail("slice step cannot be zero");
            auto resolve = [&](const ExprPtr &ex, int64_t def, int64_t len) -> int64_t {
                if (!ex) return def;
                int64_t v = eval(*ex).as_int();
                if (v < 0) v += len;
                return v;
            };
            if (obj.kind == Value::Kind::Array && obj.arr)
            {
                int64_t len = (int64_t)obj.arr->size();
                int64_t start = sl->start ? resolve(sl->start, 0, len)
                               : (step > 0 ? 0 : len - 1);
                int64_t stop = sl->stop ? resolve(sl->stop, len, len) : (step > 0 ? len : -1);
                if (sl->start || sl->stop)
                {
                    // resolve already normalised negatives; clamp defaults
                }
                if (step > 0 && start < 0) start = 0;
                if (step > 0 && stop > len) stop = len;
                std::vector<Value> res;
                for (int64_t i = start; step > 0 ? i < stop : i > stop; i += step)
                {
                    if (i < 0 || i >= len) break;
                    res.push_back((*obj.arr)[(size_t)i]);
                }
                return Value::array(std::move(res));
            }
            if (obj.kind == Value::Kind::String)
            {
                int64_t len = (int64_t)obj.length();
                int64_t start = sl->start ? resolve(sl->start, 0, len)
                               : (step > 0 ? 0 : len - 1);
                int64_t stop = sl->stop ? resolve(sl->stop, len, len) : (step > 0 ? len : -1);
                std::string res;
                size_t p = 0;
                std::vector<std::pair<size_t, size_t>> spans;
                while (p < obj.s.size())
                {
                    size_t st = p;
                    detail::utf8_cp_at(obj.s, p);
                    spans.emplace_back(st, p - st);
                }
                for (int64_t i = start; step > 0 ? i < stop : i > stop; i += step)
                {
                    if (i < 0 || (size_t)i >= spans.size()) break;
                    res.append(obj.s, spans[(size_t)i].first, spans[(size_t)i].second);
                }
                return Value::string(std::move(res));
            }
            return Value::undefined();
        }
        if (auto *u = dynamic_cast<const UnaryExpr *>(&e))
        {
            Value v = eval(*u->operand);
            if (u->op == "not") return Value::boolean(!v.truthy());
            if (u->op == "-")
            {
                if (v.kind == Value::Kind::Int) return Value::integer(-v.i);
                return Value::number(-v.as_double());
            }
            if (u->op == "+")
            {
                if (v.kind == Value::Kind::Int) return v;
                return Value::number(v.as_double());
            }
            fail("unknown unary op " + u->op);
        }
        if (auto *b = dynamic_cast<const BinaryExpr *>(&e))
            return eval_binary(*b);
        if (auto *t = dynamic_cast<const TestExpr *>(&e))
        {
            bool r = eval_test(eval(*t->value), t->test);
            return Value::boolean(t->negated ? !r : r);
        }
        if (auto *t = dynamic_cast<const TernaryExpr *>(&e))
            return eval(*t->cond).truthy() ? eval(*t->then_expr) : eval(*t->else_expr);
        if (auto *c = dynamic_cast<const CallExpr *>(&e))
            return eval_call(*c);
        if (auto *f = dynamic_cast<const FilterExpr *>(&e))
            return eval_filter(*f);
        fail("cannot evaluate expression");
    }

    bool eval_test(const Value &v, const std::string &test)
    {
        if (test == "defined") return v.kind != Value::Kind::Undefined;
        if (test == "undefined") return v.kind == Value::Kind::Undefined;
        if (test == "none") return v.kind == Value::Kind::None;
        if (test == "string") return v.kind == Value::Kind::String;
        if (test == "mapping") return v.kind == Value::Kind::Object;
        if (test == "iterable")
            return v.kind == Value::Kind::Array || v.kind == Value::Kind::Object ||
                   v.kind == Value::Kind::String;
        if (test == "sequence")
            return v.kind == Value::Kind::Array || v.kind == Value::Kind::String;
        if (test == "number") return v.is_number() || v.kind == Value::Kind::Bool;
        if (test == "integer") return v.kind == Value::Kind::Int;
        if (test == "float") return v.kind == Value::Kind::Double;
        if (test == "boolean") return v.kind == Value::Kind::Bool;
        if (test == "true") return v.kind == Value::Kind::Bool && v.b;
        if (test == "false") return v.kind == Value::Kind::Bool && !v.b;
        fail("unsupported test '" + test + "'");
    }

    bool contains(const Value &container, const Value &needle)
    {
        if (container.kind == Value::Kind::String)
            return container.s.find(needle.to_string()) != std::string::npos;
        if (container.kind == Value::Kind::Array && container.arr)
            for (auto &x : *container.arr)
                if (values_equal(x, needle)) return true;
        if (container.kind == Value::Kind::Object && container.obj)
            return container.find(needle.to_string()) != nullptr;
        return false;
    }

    static bool values_equal(const Value &a, const Value &b)
    {
        if (a.is_number() && b.is_number()) return a.as_double() == b.as_double();
        if (a.kind != b.kind) return false;
        switch (a.kind)
        {
        case Value::Kind::Undefined:
        case Value::Kind::None: return true;
        case Value::Kind::Bool: return a.b == b.b;
        case Value::Kind::Int: return a.i == b.i;
        case Value::Kind::Double: return a.d == b.d;
        case Value::Kind::String: return a.s == b.s;
        case Value::Kind::Array:
        case Value::Kind::Object:
        case Value::Kind::Function: return false;
        }
        return false;
    }

    int compare_values(const Value &a, const Value &b)
    {
        if (a.is_number() && b.is_number())
        {
            double x = a.as_double(), y = b.as_double();
            return x < y ? -1 : x > y ? 1 : 0;
        }
        if (a.kind == Value::Kind::String && b.kind == Value::Kind::String)
            return a.s < b.s ? -1 : a.s > b.s ? 1 : 0;
        fail("cannot compare values of different types");
    }

    Value eval_binary(const BinaryExpr &b)
    {
        if (b.op == "or")
        {
            Value l = eval(*b.lhs);
            return l.truthy() ? l : eval(*b.rhs);
        }
        if (b.op == "and")
        {
            Value l = eval(*b.lhs);
            return l.truthy() ? eval(*b.rhs) : l;
        }
        Value l = eval(*b.lhs), r = eval(*b.rhs);
        if (b.op == "~") return Value::string(l.to_string() + r.to_string());
        if (b.op == "==") return Value::boolean(values_equal(l, r));
        if (b.op == "!=") return Value::boolean(!values_equal(l, r));
        if (b.op == "<") return Value::boolean(compare_values(l, r) < 0);
        if (b.op == "<=") return Value::boolean(compare_values(l, r) <= 0);
        if (b.op == ">") return Value::boolean(compare_values(l, r) > 0);
        if (b.op == ">=") return Value::boolean(compare_values(l, r) >= 0);
        if (b.op == "in") return Value::boolean(contains(r, l));
        if (b.op == "not in") return Value::boolean(!contains(r, l));
        if (b.op == "+")
        {
            if (l.kind == Value::Kind::String || r.kind == Value::Kind::String)
                return Value::string(l.to_string() + r.to_string());
            if (l.kind == Value::Kind::Int && r.kind == Value::Kind::Int)
                return Value::integer(l.i + r.i);
            return Value::number(l.as_double() + r.as_double());
        }
        if (b.op == "-")
        {
            if (l.kind == Value::Kind::Int && r.kind == Value::Kind::Int)
                return Value::integer(l.i - r.i);
            return Value::number(l.as_double() - r.as_double());
        }
        if (b.op == "*")
        {
            if (l.kind == Value::Kind::String && r.is_number())
            {
                std::string res;
                for (int64_t k = 0; k < r.as_int(); ++k) res += l.s;
                return Value::string(std::move(res));
            }
            if (l.kind == Value::Kind::Int && r.kind == Value::Kind::Int)
                return Value::integer(l.i * r.i);
            return Value::number(l.as_double() * r.as_double());
        }
        if (b.op == "/") return Value::number(l.as_double() / r.as_double());
        if (b.op == "//")
        {
            double d = std::floor(l.as_double() / r.as_double());
            if (l.kind == Value::Kind::Int && r.kind == Value::Kind::Int)
                return Value::integer((int64_t)d);
            return Value::number(d);
        }
        if (b.op == "%")
        {
            if (l.kind == Value::Kind::Int && r.kind == Value::Kind::Int)
                return Value::integer(l.i % r.i);
            return Value::number(std::fmod(l.as_double(), r.as_double()));
        }
        if (b.op == "**")
        {
            // Python/Jinja keeps int**int an int (2**3 renders as "8", not "8.0").
            if (l.kind == Value::Kind::Int && r.kind == Value::Kind::Int && r.i >= 0)
            {
                int64_t acc = 1;
                for (int64_t k = 0; k < r.i; ++k) acc *= l.i;
                return Value::integer(acc);
            }
            return Value::number(std::pow(l.as_double(), r.as_double()));
        }
        fail("unsupported binary operator '" + b.op + "'");
    }

    // ASCII-only case folding: chat templates only ever case-fold literals and
    // role names, so this avoids dragging in a locale.
    static std::string to_ascii_upper(const std::string &s)
    {
        std::string out = s;
        for (char &c : out)
            if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        return out;
    }
    static std::string to_ascii_lower(const std::string &s)
    {
        std::string out = s;
        for (char &c : out)
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        return out;
    }

    Value eval_filter(const FilterExpr &f)
    {
        Value v = eval(*f.value);
        std::vector<Value> args;
        for (auto &a : f.args) args.push_back(eval(*a));
        for (auto &kv : f.kwargs) args.push_back(eval(*kv.second));
        if (f.name == "trim")
            return Value::string(detail::str_strip_ws(v.to_string(), true, true));
        if (f.name == "length" || f.name == "count") return Value::integer((int64_t)v.length());
        if (f.name == "string") return Value::string(v.to_string());
        if (f.name == "safe") return v;
        if (f.name == "tojson") return Value::string(to_json(v));
        if (f.name == "items")
        {
            std::vector<Value> out;
            if (v.kind == Value::Kind::Object && v.obj)
                for (auto &kv : *v.obj)
                    out.push_back(Value::array({Value::string(kv.first), kv.second}));
            return Value::array(std::move(out));
        }
        if (f.name == "default" || f.name == "d")
            return v.is_undefined() ? (args.empty() ? Value::string("") : args[0]) : v;
        if (f.name == "list")
        {
            if (v.kind == Value::Kind::Array) return v;
            return Value::array({});
        }
        if (f.name == "first")
        {
            if (v.kind == Value::Kind::Array && v.arr && !v.arr->empty()) return v.arr->front();
            return Value::undefined();
        }
        if (f.name == "last")
        {
            if (v.kind == Value::Kind::Array && v.arr && !v.arr->empty()) return v.arr->back();
            return Value::undefined();
        }
        // ---- string / sequence filters used by other models' chat templates ----
        if (f.name == "upper") return Value::string(to_ascii_upper(v.to_string()));
        if (f.name == "lower") return Value::string(to_ascii_lower(v.to_string()));
        if (f.name == "capitalize")
        {
            std::string s = to_ascii_lower(v.to_string());
            if (!s.empty()) s[0] = to_ascii_upper(std::string(1, s[0]))[0];
            return Value::string(std::move(s));
        }
        if (f.name == "replace")
        {
            std::string s = v.to_string();
            if (args.size() >= 2)
            {
                const std::string from = args[0].to_string(), to = args[1].to_string();
                if (!from.empty())
                    for (size_t p = s.find(from); p != std::string::npos;
                         p = s.find(from, p + to.size()))
                        s.replace(p, from.size(), to);
            }
            return Value::string(std::move(s));
        }
        if (f.name == "join")
        {
            const std::string sep = args.empty() ? std::string() : args[0].to_string();
            std::string out;
            if (v.kind == Value::Kind::Array && v.arr)
                for (size_t i = 0; i < v.arr->size(); ++i)
                {
                    if (i) out += sep;
                    out += (*v.arr)[i].to_string();
                }
            return Value::string(std::move(out));
        }
        if (f.name == "reverse")
        {
            if (v.kind == Value::Kind::Array && v.arr)
            {
                std::vector<Value> out(v.arr->rbegin(), v.arr->rend());
                return Value::array(std::move(out));
            }
            const std::string s = v.to_string();
            return Value::string(std::string(s.rbegin(), s.rend()));
        }
        if (f.name == "int") return Value::integer(v.as_int());
        if (f.name == "float") return Value::number(v.as_double());
        if (f.name == "abs") return Value::number(std::fabs(v.as_double()));
        if (f.name == "min" || f.name == "max")
        {
            const bool want_max = f.name == "max";
            std::vector<Value> items;
            if (v.kind == Value::Kind::Array && v.arr) items = *v.arr;
            else items.push_back(v);
            if (items.empty()) return Value::undefined();
            Value best = items[0];
            for (size_t i = 1; i < items.size(); ++i)
            {
                const int c = compare_values(items[i], best);
                if (want_max ? (c > 0) : (c < 0)) best = items[i];
            }
            return best;
        }
        fail("unsupported filter '" + f.name + "'");
    }

    Value call_string_method(const std::string &s, const std::string &method,
                             const std::vector<Value> &args)
    {
        auto arg_str = [&](size_t i, const std::string &def = "") {
            return i < args.size() ? args[i].to_string() : def;
        };
        if (method == "startswith") return Value::boolean(s.rfind(arg_str(0), 0) == 0);
        if (method == "endswith")
        {
            std::string suf = arg_str(0);
            return Value::boolean(s.size() >= suf.size() &&
                                  s.compare(s.size() - suf.size(), suf.size(), suf) == 0);
        }
        if (method == "split")
        {
            std::vector<Value> out;
            if (args.empty())
            {
                // Python whitespace split
                size_t p = 0;
                while (p < s.size())
                {
                    while (p < s.size() && std::isspace((unsigned char)s[p])) ++p;
                    size_t st = p;
                    while (p < s.size() && !std::isspace((unsigned char)s[p])) ++p;
                    if (p > st) out.push_back(Value::string(s.substr(st, p - st)));
                }
                return Value::array(std::move(out));
            }
            std::string sep = args[0].to_string();
            if (sep.empty())
            {
                for (char c : s) out.push_back(Value::string(std::string(1, c)));
                return Value::array(std::move(out));
            }
            size_t start = 0;
            while (true)
            {
                size_t pos = s.find(sep, start);
                if (pos == std::string::npos)
                {
                    out.push_back(Value::string(s.substr(start)));
                    break;
                }
                out.push_back(Value::string(s.substr(start, pos - start)));
                start = pos + sep.size();
            }
            return Value::array(std::move(out));
        }
        if (method == "rstrip" || method == "lstrip" || method == "strip")
        {
            bool l = method != "rstrip", r = method != "lstrip";
            if (args.empty())
                return Value::string(detail::str_strip_ws(s, l, r));
            return Value::string(detail::str_strip_chars(s, args[0].to_string(), l, r));
        }
        if (method == "replace")
        {
            std::string old_s = arg_str(0), new_s = arg_str(1);
            if (old_s.empty()) return Value::string(s);
            std::string res;
            size_t pos = 0;
            while (true)
            {
                size_t p = s.find(old_s, pos);
                if (p == std::string::npos)
                {
                    res += s.substr(pos);
                    break;
                }
                res += s.substr(pos, p - pos);
                res += new_s;
                pos = p + old_s.size();
            }
            return Value::string(std::move(res));
        }
        if (method == "lower")
        {
            std::string r = s;
            for (char &c : r) c = (char)std::tolower((unsigned char)c);
            return Value::string(std::move(r));
        }
        if (method == "upper")
        {
            std::string r = s;
            for (char &c : r) c = (char)std::toupper((unsigned char)c);
            return Value::string(std::move(r));
        }
        if (method == "join")
        {
            if (args.empty() || args[0].kind != Value::Kind::Array || !args[0].arr)
                return Value::string("");
            std::string res;
            for (size_t i = 0; i < args[0].arr->size(); ++i)
            {
                if (i) res += s;
                res += (*args[0].arr)[i].to_string();
            }
            return Value::string(std::move(res));
        }
        fail("unsupported string method '" + method + "'");
    }

    Value eval_call(const CallExpr &c)
    {
        std::vector<Value> args;
        for (auto &a : c.args) args.push_back(eval(*a));
        std::vector<std::pair<std::string, Value>> kwargs;
        for (auto &kv : c.kwargs) kwargs.emplace_back(kv.first, eval(*kv.second));
        if (auto *attr = dynamic_cast<const AttrExpr *>(c.callee.get()))
        {
            Value obj = eval(*attr->obj);
            if (obj.kind == Value::Kind::String)
                return call_string_method(obj.s, attr->attr, args);
            // object field holding a function
            if (obj.kind == Value::Kind::Object && obj.obj)
            {
                if (const Value *v = obj.find(attr->attr))
                    if (v->kind == Value::Kind::Function) return v->fn(args, kwargs);
            }
            fail("cannot call attribute '" + attr->attr + "' on " + type_name(obj));
        }
        Value callee = eval(*c.callee);
        if (callee.kind != Value::Kind::Function) fail("value is not callable");
        return callee.fn(args, kwargs);
    }

    std::string invoke_macro(const MacroNode &m, const std::vector<Value> &args,
                             const std::vector<std::pair<std::string, Value>> &kwargs)
    {
        scopes_.emplace_back();
        size_t nparams = m.params.size();
        for (size_t i = 0; i < nparams; ++i)
        {
            const auto &p = m.params[i];
            Value v;
            bool set = false;
            for (auto &kv : kwargs)
                if (kv.first == p.name)
                {
                    v = kv.second;
                    set = true;
                    break;
                }
            if (!set && i < args.size())
            {
                v = args[i];
                set = true;
            }
            if (!set)
            {
                if (p.def)
                    v = eval(*p.def);
                else
                    v = Value::undefined();
            }
            scopes_.back().vars[p.name] = std::move(v);
        }
        std::string saved = std::move(out_);
        out_.clear();
        exec_nodes(m.body);
        std::string res = std::move(out_);
        out_ = std::move(saved);
        scopes_.pop_back();
        return res;
    }

    void exec_for(const ForNode &f)
    {
        Value it = eval(*f.iter);
        std::vector<Value> items;
        if (it.kind == Value::Kind::Array && it.arr)
            items = *it.arr;
        else if (it.kind == Value::Kind::Object && it.obj)
            for (auto &kv : *it.obj) items.push_back(Value::string(kv.first));
        else if (it.kind == Value::Kind::String)
        {
            size_t p = 0;
            while (p < it.s.size())
            {
                size_t st = p;
                detail::utf8_cp_at(it.s, p);
                items.push_back(Value::string(it.s.substr(st, p - st)));
            }
        }
        else if (it.kind == Value::Kind::Undefined || it.kind == Value::Kind::None)
        {
            // empty iteration
        }
        else
        {
            fail("value of type " + type_name(it) + " is not iterable");
        }

        if (items.empty())
        {
            exec_nodes(f.else_body);
            return;
        }
        const int64_t total = (int64_t)items.size();
        for (int64_t i = 0; i < total; ++i)
        {
            scopes_.emplace_back();
            const Value &item = items[(size_t)i];
            if (f.targets.size() == 1)
            {
                scopes_.back().vars[f.targets[0]] = item;
            }
            else
            {
                if (item.kind != Value::Kind::Array || !item.arr ||
                    item.arr->size() < f.targets.size())
                    fail("not enough values to unpack in for loop");
                for (size_t k = 0; k < f.targets.size(); ++k)
                    scopes_.back().vars[f.targets[k]] = (*item.arr)[k];
            }
            std::vector<std::pair<std::string, Value>> loop_fields;
            loop_fields.emplace_back("index", Value::integer(i + 1));
            loop_fields.emplace_back("index0", Value::integer(i));
            loop_fields.emplace_back("revindex", Value::integer(total - i));
            loop_fields.emplace_back("revindex0", Value::integer(total - i - 1));
            loop_fields.emplace_back("first", Value::boolean(i == 0));
            loop_fields.emplace_back("last", Value::boolean(i == total - 1));
            loop_fields.emplace_back("length", Value::integer(total));
            loop_fields.emplace_back("previtem",
                                     i > 0 ? items[(size_t)(i - 1)] : Value::undefined());
            loop_fields.emplace_back("nextitem", i + 1 < total ? items[(size_t)(i + 1)]
                                                               : Value::undefined());
            scopes_.back().vars["loop"] = Value::object(std::move(loop_fields));
            exec_nodes(f.body);
            scopes_.pop_back();
        }
    }
};

// ============================================================================
// Template facade
// ============================================================================
class Template
{
public:
    struct Options
    {
        bool trim_blocks = true;
        bool lstrip_blocks = true;
        bool keep_trailing_newline = false;
    };

    Template() : prog_(std::make_shared<Program>()) {}
    explicit Template(const std::string &source, Options opt)
    {
        std::string src = source;
        if (!opt.keep_trailing_newline)
        {
            if (!src.empty() && src.back() == '\n') src.pop_back();
            if (!src.empty() && src.back() == '\r') src.pop_back();
        }
        auto toks = detail::lex_template(src, opt.trim_blocks, opt.lstrip_blocks);
        detail::TemplateParser parser(std::move(toks));
        prog_ = parser.parse_program();
    }
    explicit Template(const std::string &source) : Template(source, Options{}) {}

    std::string render(const std::unordered_map<std::string, Value> &vars) const
    {
        Renderer r(*prog_);
        return r.render(vars);
    }

    const Program &program() const { return *prog_; }

private:
    std::shared_ptr<Program> prog_;
};

} // namespace Tape::text::jinja

#endif // __TAPE_TEXT_JINJA_HPP__
