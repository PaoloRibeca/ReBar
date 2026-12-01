/*
    json.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of json.h (moved here from groups/src/strands.cpp).

    This program was designed and developed by the author(s),
    with the assistance of the following AI tool(s):
      2026 Claude (Anthropic).
    The final logic and implementation were reviewed and verified in
    their entirety by the author(s).

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "json.h"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace rebar {
class JsonParser {
 public:
  explicit JsonParser(const std::string &s) : s_(s) {}
  Json parse() {
    Json v = value();
    space();
    if (i_ != s_.size()) fail("trailing text");
    return v;
  }
 private:
  [[noreturn]] void fail(const std::string &what) {
    throw Error("JSON: " + what + " at offset " + std::to_string(i_));
  }
  void space() {
    while (i_ < s_.size() && isspace((unsigned char)s_[i_])) ++i_;
  }
  bool word(const char *w) {
    const size_t n = strlen(w);
    if (s_.compare(i_, n, w) != 0) return false;
    i_ += n;
    return true;
  }
  std::string string() {
    if (s_[i_] != '"') fail("expected a string");
    ++i_;
    std::string out;
    for (;;) {
      if (i_ >= s_.size()) fail("unterminated string");
      const char c = s_[i_++];
      if (c == '"') return out;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i_ >= s_.size()) fail("unterminated string");
      const char e = s_[i_++];
      if (e == 'u') {
        if (i_ + 4 > s_.size()) fail("bad \\u escape");
        const unsigned x = (unsigned)strtoul(s_.substr(i_, 4).c_str(), nullptr, 16);
        i_ += 4;
        if (x < 0x80) out += (char)x;
        else if (x < 0x800) {
          out += (char)(0xC0 | (x >> 6));
          out += (char)(0x80 | (x & 0x3F));
        } else {
          out += (char)(0xE0 | (x >> 12));
          out += (char)(0x80 | ((x >> 6) & 0x3F));
          out += (char)(0x80 | (x & 0x3F));
        }
        continue;
      }
      const char *from = "\"\\/bfnrt", *to = "\"\\/\b\f\n\r\t";
      const char *p = strchr(from, e);
      if (!p || !e) fail("bad escape");
      out += to[p - from];
    }
  }
  Json value() {
    space();
    if (i_ >= s_.size()) fail("unexpected end");
    Json v;
    const char c = s_[i_];
    if (c == '{') {
      v.kind = Json::OBJ;
      ++i_;
      space();
      if (i_ < s_.size() && s_[i_] == '}') {
        ++i_;
        return v;
      }
      for (;;) {
        space();
        std::string k = string();
        space();
        if (i_ >= s_.size() || s_[i_] != ':') fail("expected ':'");
        ++i_;
        v.o.emplace_back(k, value());
        space();
        if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return v; }
        fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      v.kind = Json::ARR;
      ++i_;
      space();
      if (i_ < s_.size() && s_[i_] == ']') {
        ++i_;
        return v;
      }
      for (;;) {
        v.a.push_back(value());
        space();
        if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return v; }
        fail("expected ',' or ']'");
      }
    }
    if (c == '"') {
      v.kind = Json::STR;
      v.s = string();
      return v;
    }
    if (word("true")) { v.kind = Json::BOOL; v.b = true; return v; }
    if (word("false")) { v.kind = Json::BOOL; return v; }
    if (word("null")) return v;
    const size_t st = i_;
    while (i_ < s_.size() && strchr("+-.eE0123456789", s_[i_]) && s_[i_]) ++i_;
    if (i_ == st) fail("unexpected character");
    v.kind = Json::NUM;
    v.s = s_.substr(st, i_ - st);
    return v;
  }
  const std::string &s_;
  size_t i_ = 0;
};
Json json_parse(const std::string &text) { return JsonParser(text).parse(); }

const Json *member(const Json &j, const char *k, const std::string &where) {
  const Json *x = j.kind == Json::OBJ ? j.get(k) : nullptr;
  if (!x) throw Error(where + ": no '" + std::string(k) + "'");
  return x;
}

const std::vector<Json> *array(const Json &j, const std::string &where) {
  if (j.kind != Json::ARR) throw Error(where + ": not a list");
  return &j.a;
}

const std::vector<std::pair<std::string, Json>> *object(const Json &j,
    const std::string &where) {
  if (j.kind != Json::OBJ) throw Error(where + ": not an object");
  return &j.o;
}

const std::string *text(const Json &j, const std::string &where) {
  if (j.kind != Json::STR && j.kind != Json::NUM) throw Error(where + ": not a string");
  return &j.s;
}

bool truth(const Json &j) {
  return j.kind == Json::BOOL ? j.b : j.kind == Json::NUM || j.kind == Json::STR ? !j.s.empty()
      && j.s != "0" : j.kind == Json::ARR ? !j.a.empty() : j.kind == Json::OBJ && !j.o.empty();
}
bool read_file(const std::string &path, std::string &out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}
} // namespace rebar
