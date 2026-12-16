/*
    backend.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The device interface of the production driver: the backends 'emu' (the
    device program on the host, host compiler), 'emu-nvcc' (the same
    through nvcc's host pass, GPU builds only) and 'cuda'.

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
#include "d3dev.h"
#include <cstddef>
#include <string>

struct D3Hist {
  double n[D3_NH], w2[D3_NH]; // counts and sum of w^2 of |w| (gauge 0) per bin
};

// result of one launch: the chunk accumulators merged in chunk order, histogram, device time
struct D3RunOut {
  D3Acc acc;
  D3Hist hist;
  double dev_seconds;
};

struct D3Backend {
  virtual ~D3Backend() {}
  virtual std::string name() const = 0;
  // the kernel tables (host copies; the backend keeps or uploads them)
  virtual bool init(const D3Tabs &host_tabs, std::string &err) = 0;
  // n samples of one class from index idx0 (Philox key, stream v.comp); subs: the class's subset
  // table in host memory, d3_subs_bytes(v.E) bytes (8-byte aligned)
  virtual bool run(const D3View &v, const void *subs, size_t nbytes, uint64_t key, uint64_t idx0,
      uint64_t n, D3RunOut &out, std::string &err) = 0;
  // per-sample weights of samples 0..n-1 (self-test)
  virtual bool samples(const D3View &v, const void *subs, size_t nbytes, uint64_t key, int n,
      double *w0, double *w1, int *ok, uint32_t *hash, std::string &err) = 0;
  // device description for the logs
  virtual std::string info() const { return ""; }
};

D3Backend *d3_make_emu(int threads); // src/emu.cpp
D3Backend *d3_make_cuda(int device); // cuda/d3cuda.cu (stub without CUDA: nullptr)
D3Backend *d3_make_emu_nvcc(int threads); // cuda/d3cuda.cu (stub without CUDA: nullptr)
