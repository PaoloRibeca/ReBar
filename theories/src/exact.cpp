/*
    exact.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of exact.h: rationals, Laurent polynomials, the
    expression parser (moved here from groups/src/strands.cpp).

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

#include "exact.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace rebar {
// Exact rationals.
i128 gcd128(i128 a, i128 b) {
  if (a < 0) a = -a;
  if (b < 0) b = -b;
  if (!(a >> 64) && !(b >> 64)) {
    uint64_t x = (uint64_t)a, y = (uint64_t)b;
    while (y) {
      const uint64_t t = x % y;
      x = y;
      y = t;
    }
    return x;
  }
  while (b) {
    const i128 t = a % b;
    a = b;
    b = t;
  }
  return a;
}

i128 mul128(i128 a, i128 b) {
  i128 r;
  if (__builtin_mul_overflow(a, b, &r)) throw Error("overflow of a 128-bit rational");
  return r;
}

i128 add128(i128 a, i128 b) {
  i128 r;
  if (__builtin_add_overflow(a, b, &r)) throw Error("overflow of a 128-bit rational");
  return r;
}

Rat rat(i128 p, i128 q) {
  if (q == 0) throw Error("division by zero");
  if (q < 0) { p = -p; q = -q; }
  const i128 g = gcd128(p, q);
  Rat r;
  r.p = g > 1 ? p / g : p;
  r.q = g > 1 ? q / g : q;
  return r;
}

Rat operator+(const Rat &a, const Rat &b) {
  const i128 g = gcd128(a.q, b.q);
  return rat(add128(mul128(a.p, b.q / g), mul128(b.p, a.q / g)), mul128(a.q / g, b.q));
}

Rat operator*(const Rat &a, const Rat &b) {
  const i128 g1 = gcd128(a.p, b.q), g2 = gcd128(b.p, a.q);
  return rat(mul128(a.p / g1, b.p / g2), mul128(a.q / g2, b.q / g1));
}

Rat operator-(const Rat &a) {
  Rat r;
  r.p = -a.p;
  r.q = a.q;
  return r;
}

std::string i128_str(i128 x) {
  if (x == 0) return "0";
  const bool neg = x < 0;
  std::string s;
  while (x) {
    const int d = (int)(x % 10);
    s += char('0' + (d < 0 ? -d : d));
    x /= 10;
  }
  if (neg) s += '-';
  std::reverse(s.begin(), s.end());
  return s;
}

std::string rat_str(const Rat &a) {
  return a.q == 1 ? i128_str(a.p) : i128_str(a.p) + "/" + i128_str(a.q);
}

// Symbols, i first.
static std::vector<std::string> g_symbol_names = {"i"};
static std::map<std::string, int> g_symbol_ids = {{"i", 0}};

int symbol_id(const std::string &name) {
  const auto it = g_symbol_ids.find(name);
  if (it != g_symbol_ids.end()) return it->second;
  const int id = (int)g_symbol_names.size();
  g_symbol_names.push_back(name);
  g_symbol_ids.emplace(name, id);
  return id;
}

const std::string &symbol_name(int id) { return g_symbol_names[id]; }

// Laurent polynomials.
// The exponent of i reduced to 0 or 1, flipping *sign for every i^2.
static int imag_reduce(int e, int *sign) {
  const int r = ((e % 2) + 2) % 2, h = (e - r) / 2;
  if (h % 2) *sign = -*sign;
  return r;
}

Mono mono_mul(const Mono &a, const Mono &b, int *sign) {
  Mono r;
  r.reserve(a.size() + b.size());
  *sign = 1;
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    int id, e;
    if (j == b.size() || (i < a.size() && a[i].first < b[j].first)) {
      id = a[i].first;
      e = a[i++].second;
    } else if (i == a.size() || b[j].first < a[i].first) {
      id = b[j].first;
      e = b[j++].second;
    } else {
      id = a[i].first;
      e = a[i++].second + b[j++].second;
    }
    if (id == IMAG) e = imag_reduce(e, sign);
    if (e) r.emplace_back(id, e);
  }
  return r;
}

void add_term(std::map<Mono, Rat> &t, const Mono &m, const Rat &c) {
  if (!c.p) return;
  const auto it = t.find(m);
  if (it == t.end()) {
    t.emplace(m, c);
    return;
  }
  it->second = it->second + c;
  if (!it->second.p) t.erase(it);
}

Poly Poly::constant(const Rat &c) {
  Poly r;
  if (c.p) r.t.emplace(Mono(), c);
  return r;
}

Poly Poly::symbol(int id, int e) {
  int sign = 1;
  if (id == IMAG) e = imag_reduce(e, &sign);
  Mono m;
  if (e) m.emplace_back(id, e);
  Poly r;
  r.t.emplace(m, rat(sign));
  return r;
}

bool Poly::has_symbols() const {
  for (const auto &x : t)
    if (!x.first.empty()) return true;
  return false;
}

Poly operator+(const Poly &a, const Poly &b) {
  Poly r = a;
  return r += b;
}

Poly &operator+=(Poly &a, const Poly &b) {
  for (const auto &x : b.t) add_term(a.t, x.first, x.second);
  return a;
}

Poly operator-(const Poly &a) {
  Poly r;
  for (const auto &x : a.t) r.t.emplace(x.first, -x.second);
  return r;
}

Poly operator-(const Poly &a, const Poly &b) { return a + (-b); }

Poly operator*(const Poly &a, const Poly &b) {
  Poly r;
  // A constant factor scales the coefficients, in order.
  const bool ca = a.t.size() == 1 && a.t.begin()->first.empty(),
    cb = b.t.size() == 1 && b.t.begin()->first.empty();
  if (ca || cb) {
    const Rat &c = (cb ? b : a).t.begin()->second;
    for (const auto &x : (cb ? a : b).t) r.t.emplace_hint(r.t.end(), x.first, x.second * c);
    return r;
  }
  for (const auto &x : a.t)
    for (const auto &y : b.t) {
      int sign;
      const Mono m = mono_mul(x.first, y.first, &sign);
      const Rat c = x.second * y.second;
      add_term(r.t, m, sign < 0 ? -c : c);
    }
  return r;
}

Poly Poly::inverse() const {
  if (t.size() != 1) throw Error("only a monomial can be inverted, not " + str());
  const auto &x = *t.begin();
  Mono m;
  int sign = 1;
  for (const auto &se : x.first) {
    const int e = se.first == IMAG ? imag_reduce(-se.second, &sign) : -se.second;
    if (e) m.emplace_back(se.first, e);
  }
  const Rat c = rat(x.second.q, x.second.p);
  Poly r;
  r.t.emplace(m, sign < 0 ? -c : c);
  return r;
}

Poly Poly::pow(int k) const {
  if (k < 0) return inverse().pow(-k);
  Poly r = constant(rat(1));
  for (int i = 0; i < k; ++i) r = r * *this;
  return r;
}

std::string Poly::str() const {
  if (t.empty()) return "0";
  // Python's order: by decreasing degree, then by the list of (symbol, -exponent), symbols by name.
  struct Item {
    int deg = 0;
    std::vector<std::pair<std::string, int>> key;
    std::string mono;
    Rat c;
  };
  std::vector<Item> items;
  for (const auto &x : t) {
    Item it;
    for (const auto &se : x.first) {
      it.key.emplace_back(symbol_name(se.first), -se.second);
      it.deg += se.second;
    }
    std::sort(it.key.begin(), it.key.end());
    for (const auto &k : it.key) {
      if (!it.mono.empty()) it.mono += "*";
      it.mono += k.second == -1 ? k.first : k.first + "^" + std::to_string(-k.second);
    }
    it.c = x.second;
    items.push_back(it);
  }
  std::sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
    return a.deg != b.deg ? a.deg > b.deg : a.key < b.key;
  });
  std::string out;
  for (const auto &it : items) {
    const Rat a = it.c.p < 0 ? -it.c : it.c;
    std::string txt;
    if (it.mono.empty()) txt = rat_str(a);
    else if (a.p == 1 && a.q == 1) txt = it.mono;
    else txt = rat_str(a) + "*" + it.mono;
    if (out.empty()) out = (it.c.p < 0 ? "-" : "") + txt;
    else out += (it.c.p < 0 ? " - " : " + ") + txt;
  }
  return out;
}

// The expression parser of theories/strands.py (parse_poly).
class ExprParser {
 public:
  ExprParser(const std::string &text, const std::map<std::string, Poly> &constants)
      : text_(text), constants_(constants) {
    size_t end = text.size(), pos = 0;
    while (end > 0 && isspace((unsigned char)text[end - 1])) --end;
    while (pos < end) {
      while (isspace((unsigned char)text[pos])) ++pos;
      const char c = text[pos];
      size_t q = pos + 1;
      if (isdigit((unsigned char)c))
        while (q < text.size() && isdigit((unsigned char)text[q])) ++q;
      else if (isalpha((unsigned char)c) || c == '_')
        while (q < text.size() && (isalnum((unsigned char)text[q]) || text[q] == '_')) ++q;
      else if (!strchr("-+*/^()", c) || !c)
        throw Error("bad expression '" + text + "' at '" + text.substr(pos) + "'");
      toks_.push_back(text.substr(pos, q - pos));
      pos = q;
    }
  }
  Poly parse() {
    const Poly r = expr();
    if (!peek().empty()) throw Error("trailing '" + peek() + "' in '" + text_ + "'");
    return r;
  }
 private:
  const std::string &peek() const {
    static const std::string none;
    return i_ < toks_.size() ? toks_[i_] : none;
  }
  std::string take() { return i_ < toks_.size() ? toks_[i_++] : std::string(); }
  Poly expr() {
    bool neg = false;
    if (peek() == "+" || peek() == "-") neg = take() == "-";
    Poly r = term();
    if (neg) r = -r;
    while (peek() == "+" || peek() == "-")
      if (take() == "+") r = r + term();
      else r = r - term();
    return r;
  }
  Poly term() {
    Poly r = power();
    while (peek() == "*" || peek() == "/")
      if (take() == "*") r = r * power();
      else r = r * power().inverse();
    return r;
  }
  Poly power() {
    Poly r = atom();
    if (peek() == "^") {
      take();
      int sgn = 1;
      if (peek() == "-") {
        take();
        sgn = -1;
      }
      const std::string t = take();
      if (t.empty() || !isdigit((unsigned char)t[0]) || t.size() > 6)
        throw Error("bad exponent in '" + text_ + "'");
      r = r.pow(sgn * atoi(t.c_str()));
    }
    return r;
  }
  Poly atom() {
    const std::string t = take();
    if (t.empty()) throw Error("unexpected end of '" + text_ + "'");
    if (isdigit((unsigned char)t[0])) {
      i128 x = 0;
      for (char c : t) x = add128(mul128(x, 10), c - '0');
      return Poly::constant(rat(x));
    }
    if (t == "(") {
      const Poly r = expr();
      if (take() != ")") throw Error("missing ')' in '" + text_ + "'");
      return r;
    }
    if (t == "-") return -power();
    if (isalpha((unsigned char)t[0]) || t[0] == '_') {
      const auto it = constants_.find(t);
      return it != constants_.end() ? it->second : Poly::symbol(symbol_id(t));
    }
    throw Error("unexpected '" + t + "' in '" + text_ + "'");
  }
  const std::string &text_;
  const std::map<std::string, Poly> &constants_;
  std::vector<std::string> toks_;
  size_t i_ = 0;
};

bool parse_poly(const std::string &text, const std::map<std::string, Poly> &constants, Poly &out,
    std::string *err) {
  try {
    ExprParser p(text, constants);
    out = p.parse();
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}
} // namespace rebar
