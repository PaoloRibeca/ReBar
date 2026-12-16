/*
    emu_impl.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The emulated device: the device program of d3dev.h run on the host
    block by block (one OpenMP thread = one block, the lanes of a block one
    after the other), with the chunks, lane order and merge tree of the
    CUDA kernel; included by src/emu.cpp (host compiler) and by
    cuda/d3cuda.cu (nvcc's host pass).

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
#include "backend.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// internal linkage: the host-compiled (emu.cpp) and the nvcc-compiled (d3cuda.cu) copies must stay
// distinct
namespace {
struct D3EmuHist {
  D3Hist *h;
  void operator()(int b, double w2) { h->n[b] += 1; h->w2[b] += w2; }
};

class D3EmuBackend : public D3Backend {
 public:
  D3EmuBackend(int threads, const char *nm) : nt_(threads < 1 ? 1 : threads), nm_(nm) {}
  std::string name() const override { return nm_; }
  std::string info() const override { return nm_ + ": " + std::to_string(nt_) + " host thread(s)"; }
  bool init(const D3Tabs &t, std::string &) override { T_ = t; return true; }
  bool run(const D3View &v0, const void *subs, size_t, uint64_t key, uint64_t idx0, uint64_t n,
      D3RunOut &out, std::string &) override {
    D3View v = v0;
    d3_subs_bind(&v, subs);
    const uint64_t nch = (n + D3_CHUNK - 1) / D3_CHUNK;
    std::vector<D3Acc> ch(nch);
    std::vector<D3Hist> hs(nt_);
    memset(hs.data(), 0, sizeof(D3Hist) * hs.size());
    std::atomic<uint64_t> next(0);
    const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nt_)
    {
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      D3EmuHist H{&hs[tid]};
      std::vector<D3Acc> lane(D3_BLOCK);
      for (;;) {
        const uint64_t k = next.fetch_add(1);
        if (k >= nch) break;
        const uint64_t first = idx0 + k * D3_CHUNK, nleft = n - k * D3_CHUNK;
        for (int t = 0; t < D3_BLOCK; ++t) d3_lane(v, T_, key, first, nleft, t, &lane[t], H);
        for (int s = D3_BLOCK / 2; s > 0; s >>= 1)
          for (int t = 0; t < s; ++t) d3_acc_merge(&lane[t], &lane[t + s]);
        ch[k] = lane[0];
      }
    }
    out.dev_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    d3_acc_zero(&out.acc);
    for (uint64_t k = 0; k < nch; ++k) d3_acc_merge(&out.acc, &ch[k]);
    memset(&out.hist, 0, sizeof(D3Hist));
    for (const D3Hist &h : hs)
      for (int b = 0; b < D3_NH; ++b) { out.hist.n[b] += h.n[b]; out.hist.w2[b] += h.w2[b]; }
    return true;
  }
  bool samples(const D3View &v0, const void *subs, size_t, uint64_t key, int n, double *w0,
      double *w1, int *ok, uint32_t *hash, std::string &) override {
    D3View v = v0;
    d3_subs_bind(&v, subs);
    for (int i = 0; i < n; ++i) ok[i] = d3_sample(v, T_, key, (uint64_t)i, &w0[i], &w1[i], &hash[i]);
    return true;
  }
 private:
  int nt_;
  std::string nm_;
  D3Tabs T_;
};
} // namespace
