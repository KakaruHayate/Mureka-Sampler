// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
#include <cstdint>
#include <string>
#include <utility>
#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace svs {

const Json Json::kNull;

Json Json::object() { Json j; j.type_ = Type::Object; return j; }
Json Json::array()  { Json j; j.type_ = Type::Array;  return j; }
Json Json::str(const std::string & v) { Json j; j.type_ = Type::String; j.s_ = v; return j; }
Json Json::num(double v) { Json j; j.type_ = Type::Number; j.n_ = v; return j; }
Json Json::boolean(bool v) { Json j; j.type_ = Type::Bool; j.b_ = v; return j; }

bool Json::has(const std::string & k) const {
    return type_ == Type::Object && obj_.count(k) != 0;
}

const Json & Json::operator[](const std::string & k) const {
    if (type_ != Type::Object) return kNull;
    auto it = obj_.find(k);
    return it == obj_.end() ? kNull : it->second;
}

Json & Json::operator[](const std::string & k) {
    if (type_ != Type::Object) { type_ = Type::Object; }
    return obj_[k];
}

void Json::set(const std::string & k, Json v) {
    if (type_ != Type::Object) type_ = Type::Object;
    obj_[k] = std::move(v);
}

size_t Json::size() const {
    if (type_ == Type::Array) return arr_.size();
    if (type_ == Type::Object) return obj_.size();
    return 0;
}

const Json & Json::at(size_t i) const {
    if (type_ != Type::Array || i >= arr_.size()) return kNull;
    return arr_[i];
}

void Json::push(Json v) {
    if (type_ != Type::Array) type_ = Type::Array;
    arr_.push_back(std::move(v));
}

std::string Json::as_string(const std::string & def) const {
    return type_ == Type::String ? s_ : def;
}
double Json::as_number(double def) const {
    return type_ == Type::Number ? n_ : def;
}
int64_t Json::as_int(int64_t def) const {
    return type_ == Type::Number ? static_cast<int64_t>(n_) : def;
}
bool Json::as_bool(bool def) const {
    return type_ == Type::Bool ? b_ : def;
}

bool Json::get_string(const std::string & k, std::string * out) const {
    const Json & v = (*this)[k];
    if (v.type_ != Type::String) return false;
    if (out) *out = v.s_;
    return true;
}
bool Json::get_int(const std::string & k, int64_t * out) const {
    const Json & v = (*this)[k];
    if (v.type_ != Type::Number) return false;
    if (out) *out = static_cast<int64_t>(v.n_);
    return true;
}
bool Json::get_number(const std::string & k, double * out) const {
    const Json & v = (*this)[k];
    if (v.type_ != Type::Number) return false;
    if (out) *out = v.n_;
    return true;
}
bool Json::get_bool(const std::string & k, bool * out) const {
    const Json & v = (*this)[k];
    if (v.type_ != Type::Bool) return false;
    if (out) *out = v.b_;
    return true;
}

namespace {

void escape_into(const std::string & s, std::string & out) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}

std::string number_to_string(double v) {
    if (!std::isfinite(v)) return "null";
    // Integral values print without a trailing .0; everything else keeps enough
    // digits to round-trip a double.
    if (v == std::floor(v) && std::fabs(v) < 1e15) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(v));
        return buf;
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return buf;
}

} // namespace

void Json::dump_to(std::string & out, int indent, int depth) const {
    const bool pretty = indent > 0;
    const auto newline = [&](int d) {
        if (!pretty) return;
        out += '\n';
        out.append(static_cast<size_t>(indent * d), ' ');
    };
    switch (type_) {
        case Type::Null:   out += "null"; break;
        case Type::Bool:   out += b_ ? "true" : "false"; break;
        case Type::Number: out += number_to_string(n_); break;
        case Type::String: escape_into(s_, out); break;
        case Type::Array: {
            out += '[';
            for (size_t i = 0; i < arr_.size(); ++i) {
                if (i) out += ',';
                newline(depth + 1);
                arr_[i].dump_to(out, indent, depth + 1);
            }
            if (!arr_.empty()) newline(depth);
            out += ']';
            break;
        }
        case Type::Object: {
            out += '{';
            bool first = true;
            for (const auto & kv : obj_) {
                if (!first) out += ',';
                first = false;
                newline(depth + 1);
                escape_into(kv.first, out);
                out += pretty ? ": " : ":";
                kv.second.dump_to(out, indent, depth + 1);
            }
            if (!first) newline(depth);
            out += '}';
            break;
        }
    }
}

std::string Json::dump(int indent) const {
    std::string out;
    out.reserve(256);
    dump_to(out, indent, 0);
    return out;
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------
namespace {

struct Parser {
    const std::string & t;
    size_t i = 0;
    std::string err;

    explicit Parser(const std::string & text) : t(text) {}

    void ws() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i;
    }
    bool fail(const std::string & m) {
        if (err.empty()) err = m + " at offset " + std::to_string(i);
        return false;
    }
    bool lit(const char * s) {
        const size_t n = std::strlen(s);
        if (t.compare(i, n, s) != 0) return fail(std::string("expected ") + s);
        i += n;
        return true;
    }

    bool parse_string(std::string & out) {
        if (i >= t.size() || t[i] != '"') return fail("expected string");
        ++i;
        out.clear();
        while (i < t.size()) {
            const char c = t[i++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (i >= t.size()) return fail("truncated escape");
            const char e = t[i++];
            switch (e) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    if (i + 4 > t.size()) return fail("truncated \\u");
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = t[i++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                        else return fail("bad \\u digit");
                    }
                    // UTF-8 encode (surrogate pairs left as-is; not needed here)
                    if (cp < 0x80) {
                        out += static_cast<char>(cp);
                    } else if (cp < 0x800) {
                        out += static_cast<char>(0xC0 | (cp >> 6));
                        out += static_cast<char>(0x80 | (cp & 0x3F));
                    } else {
                        out += static_cast<char>(0xE0 | (cp >> 12));
                        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                        out += static_cast<char>(0x80 | (cp & 0x3F));
                    }
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }

    bool parse_value(Json & out) {
        ws();
        if (i >= t.size()) return fail("unexpected end");
        const char c = t[i];
        if (c == '{') {
            ++i;
            out = Json::object();
            ws();
            if (i < t.size() && t[i] == '}') { ++i; return true; }
            while (true) {
                ws();
                std::string key;
                if (!parse_string(key)) return false;
                ws();
                if (i >= t.size() || t[i] != ':') return fail("expected ':'");
                ++i;
                Json v;
                if (!parse_value(v)) return false;
                out.set(key, std::move(v));
                ws();
                if (i < t.size() && t[i] == ',') { ++i; continue; }
                if (i < t.size() && t[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++i;
            out = Json::array();
            ws();
            if (i < t.size() && t[i] == ']') { ++i; return true; }
            while (true) {
                Json v;
                if (!parse_value(v)) return false;
                out.push(std::move(v));
                ws();
                if (i < t.size() && t[i] == ',') { ++i; continue; }
                if (i < t.size() && t[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            std::string s;
            if (!parse_string(s)) return false;
            out = Json::str(s);
            return true;
        }
        if (c == 't') { if (!lit("true")) return false;  out = Json::boolean(true);  return true; }
        if (c == 'f') { if (!lit("false")) return false; out = Json::boolean(false); return true; }
        if (c == 'n') { if (!lit("null")) return false;  out = Json();                return true; }
        // number
        const size_t start = i;
        if (i < t.size() && (t[i] == '-' || t[i] == '+')) ++i;
        bool digits = false;
        while (i < t.size() && ((t[i] >= '0' && t[i] <= '9') || t[i] == '.' || t[i] == 'e' ||
                                t[i] == 'E' || t[i] == '-' || t[i] == '+')) {
            if (t[i] >= '0' && t[i] <= '9') digits = true;
            ++i;
        }
        if (!digits) return fail("expected value");
        out = Json::num(std::strtod(t.substr(start, i - start).c_str(), nullptr));
        return true;
    }
};

} // namespace

Json Json::parse(const std::string & text, std::string * err) {
    Parser p(text);
    Json v;
    if (!p.parse_value(v)) {
        if (err) *err = p.err;
        return Json();
    }
    p.ws();
    if (p.i != text.size()) {
        if (err) *err = "trailing characters at offset " + std::to_string(p.i);
        return Json();
    }
    if (err) err->clear();
    return v;
}

} // namespace svs
