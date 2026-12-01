/*
    json.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    A small JSON reader, enough for the theory files, the group files and
    the descriptions of the generator: objects keep the order of their
    keys, numbers their text. Shared by the C++ programs of the theory
    layer and of groups/.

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

#pragma once
#include <string>
#include <utility>
#include <vector>
#include "exact.h"

namespace rebar {
// A JSON value: objects keep the order of their keys (a repeated key: the last one wins).
struct Json {
  enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
  bool b = false;
  // A string, or the text of a number.
  std::string s;
  std::vector<Json> a;
  std::vector<std::pair<std::string, Json>> o;
  const Json *get(const std::string &k) const {
    for (auto it = o.rbegin(); it != o.rend(); ++it)
      if (it->first == k) return &it->second;
    return nullptr;
  }
};
// The value of a JSON text; Error, with the offset, if it is malformed.
Json json_parse(const std::string &text);
// Accessors that throw Error, after where, when the value is not of the kind asked: the member k
// of an object, the elements of a list, the members of an object, a string (or the text of a
// number).
const Json *member(const Json &j, const char *k, const std::string &where);
const std::vector<Json> *array(const Json &j, const std::string &where);
const std::vector<std::pair<std::string, Json>> *object(const Json &j, const std::string &where);
const std::string *text(const Json &j, const std::string &where);
// Python's bool() of a value.
bool truth(const Json &j);
// The contents of a file; false if it cannot be read.
bool read_file(const std::string &path, std::string &out);
} // namespace rebar
