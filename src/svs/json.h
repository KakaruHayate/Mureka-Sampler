// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2026 Kakaru
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Minimal JSON for the service API. Deliberately small: objects, arrays, strings,
// numbers, bools, null. No dependency, no schema, no reflection -- the API contract
// is JSON-in/JSON-out (docs/API.md) so this is all the plumbing that needs.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace svs {

class Json {
  public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() : type_(Type::Null) {}
    static Json object();
    static Json array();
    static Json str(const std::string & v);
    static Json num(double v);
    static Json boolean(bool v);

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_object() const { return type_ == Type::Object; }
    bool is_array() const { return type_ == Type::Array; }

    // --- object access (never throws; missing keys give a Null Json) ---
    bool has(const std::string & k) const;
    const Json & operator[](const std::string & k) const;
    Json & operator[](const std::string & k);
    void set(const std::string & k, Json v);

    // --- array access ---
    size_t size() const;
    const Json & at(size_t i) const;
    void push(Json v);

    // --- typed reads with defaults; `ok` reports whether the type matched ---
    std::string as_string(const std::string & def = std::string()) const;
    double as_number(double def = 0.0) const;
    int64_t as_int(int64_t def = 0) const;
    bool as_bool(bool def = false) const;

    bool get_string(const std::string & k, std::string * out) const;
    bool get_int(const std::string & k, int64_t * out) const;
    bool get_number(const std::string & k, double * out) const;
    bool get_bool(const std::string & k, bool * out) const;

    // --- serialisation ---
    std::string dump(int indent = 0) const;

    // Parses `text`; on failure returns Null and fills `err`.
    static Json parse(const std::string & text, std::string * err);

  private:
    Type type_ = Type::Null;
    bool b_ = false;
    double n_ = 0.0;
    std::string s_;
    std::vector<Json> arr_;
    std::map<std::string, Json> obj_;
    static const Json kNull;

    void dump_to(std::string & out, int indent, int depth) const;
};

} // namespace svs
