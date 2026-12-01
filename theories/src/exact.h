/*
    exact.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Exact arithmetic shared by the C++ programs of the theory layer and
    of groups/: rationals on 128 bits with overflow detection, Laurent
    polynomials over the rationals in named symbols (i the imaginary
    unit, i^2 = -1), and the expression parser of theories/strands.py
    for their text form.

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
#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rebar {
typedef __int128 i128;

// Internal failures (an overflow, a malformed expression) are thrown as Error and turned into an
// error string by the functions that read their input.
struct Error : std::runtime_error {
  explicit Error(const std::string &s) : std::runtime_error(s) {}
};

// Exact rationals on 128 bits, normalized (q > 0, no common factor); an overflow throws Error.
struct Rat {
  i128 p = 0, q = 1;
};
Rat rat(i128 p, i128 q = 1);
Rat operator+(const Rat &a, const Rat &b);
Rat operator*(const Rat &a, const Rat &b);
Rat operator-(const Rat &a);
inline bool operator==(const Rat &a, const Rat &b) { return a.p == b.p && a.q == b.q; }
inline bool operator!=(const Rat &a, const Rat &b) { return !(a == b); }
std::string i128_str(i128 x);
// As Python prints a Fraction: "p" or "p/q".
std::string rat_str(const Rat &a);
// The 128-bit helpers: the greatest common divisor, and products and sums that throw Error on
// overflow.
i128 gcd128(i128 a, i128 b);
i128 mul128(i128 a, i128 b);
i128 add128(i128 a, i128 b);

// Symbols are interned: an id per name, i (the imaginary unit, IMAG) first. Not thread-safe: every
// symbol is met while the input is read.
const int IMAG = 0;
int symbol_id(const std::string &name);
const std::string &symbol_name(int id);
// A monomial: (symbol id, nonzero exponent) by increasing id, the exponent of i 0 or 1; at most
// MAXSYM symbols, held inline.
static const int MAXSYM = 8;
class Mono {
 public:
  typedef std::pair<int, int> value_type;
  bool empty() const { return n_ == 0; }
  size_t size() const { return n_; }
  const value_type *begin() const { return v_; }
  const value_type *end() const { return v_ + n_; }
  const value_type &operator[](size_t i) const { return v_[i]; }
  void reserve(size_t) {}
  void emplace_back(int id, int e) {
    if (n_ == MAXSYM) throw Error("a monomial of more than " + std::to_string(MAXSYM) + " symbols");
    v_[n_++] = value_type(id, e);
  }
  bool operator<(const Mono &o) const {
    return std::lexicographical_compare(begin(), end(), o.begin(), o.end());
  }
  bool operator==(const Mono &o) const {
    return n_ == o.n_ && std::equal(begin(), end(), o.begin());
  }
 private:
  value_type v_[MAXSYM] = {};
  size_t n_ = 0;
};
// The product of two monomials, the sign of the i^2 it reduces in *sign.
Mono mono_mul(const Mono &a, const Mono &b, int *sign);

// Laurent polynomials over the rationals.
struct Poly {
  std::map<Mono, Rat> t;
  static Poly constant(const Rat &c);
  static Poly symbol(int id, int e = 1);
  bool zero() const { return t.empty(); }
  bool unit() const { return t.size() == 1; }
  bool has_symbols() const;
  // The inverse of a monomial (Error otherwise), integer powers.
  Poly inverse() const;
  Poly pow(int k) const;
  // As theories/strands.py prints a polynomial: by decreasing degree, then symbols by name.
  std::string str() const;
};
Poly operator+(const Poly &a, const Poly &b);
Poly &operator+=(Poly &a, const Poly &b);
Poly operator-(const Poly &a, const Poly &b);
Poly operator-(const Poly &a);
Poly operator*(const Poly &a, const Poly &b);
inline bool operator==(const Poly &a, const Poly &b) { return a.t == b.t; }
// c added to the coefficient of m in t, the term dropped if it vanishes.
void add_term(std::map<Mono, Rat> &t, const Mono &m, const Rat &c);
// The polynomial of an expression: integers, symbols, + - * / ^ (integer exponents, negative
// allowed) and parentheses, a divisor a monomial; a symbol named in constants is replaced by its
// value.
bool parse_poly(const std::string &text, const std::map<std::string, Poly> &constants, Poly &out,
    std::string *err);
} // namespace rebar
