/*
    d3cuda.cu -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The CUDA backend of the production driver ('cuda') and the emulated
    device compiled by nvcc's host pass ('emu-nvcc').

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

/* One thread = one lane, one block = D3_BLOCK lanes; persistent blocks take chunks from an
   atomic counter (as the integrator's rb_block_run); the kernel tables live in device global
   memory and are read through the read-only path (__ldg); the class (spec and adapted surrogate)
   is copied to shared memory once per block, its 2^E subset table stays in global memory (the
   compact one of d3dev.h, one buffer of 17 * 2^E bytes). */

#include "../src/emu_impl.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#ifndef D3_MINBLOCKS
#define D3_MINBLOCKS 4
#endif
#ifndef D3_MAXCH
#define D3_MAXCH (1u << 20) // chunks per launch (8.6e9 samples); larger runs are split at chunk boundaries
#endif

__constant__ D3Tabs cT;

namespace {
struct D3DevHist {
  unsigned long long *n;
  double *w;
  RB_HD void operator()(int b, double w2) {
#if defined(__CUDA_ARCH__)
    atomicAdd(n + b, 1ull);
    atomicAdd(w + b, w2);
#else
    n[b] += 1;
    w[b] += w2;
#endif
  }
};

__global__ void __launch_bounds__(D3_BLOCK, D3_MINBLOCKS) d3_run_kernel(const D3View *Vg, uint64_t key,
    uint64_t idx0, uint64_t n, uint64_t chunk0, uint64_t nchunks, unsigned long long *counter, D3Acc *out,
    unsigned long long *hn, double *hw) {
  __shared__ D3View V;
  __shared__ D3Acc acc[D3_BLOCK];
  __shared__ unsigned long long hsn[D3_NH];
  __shared__ double hsw[D3_NH];
  __shared__ unsigned long long k;
  const int t = threadIdx.x;
  if (t == 0) V = *Vg;
  for (int b = t; b < D3_NH; b += D3_BLOCK) { hsn[b] = 0; hsw[b] = 0; }
  __syncthreads();
  D3DevHist H{hsn, hsw};
  for (;;) {
    if (t == 0) k = atomicAdd(counter, 1ull);
    __syncthreads();
    const unsigned long long kk = k;
    if (kk >= nchunks) break;
    const uint64_t c = chunk0 + kk; // chunk index within the run
    d3_lane(V, cT, key, idx0 + c * D3_CHUNK, n - c * D3_CHUNK, t, &acc[t], H);
    __syncthreads();
    for (int s = D3_BLOCK / 2; s > 0; s >>= 1) {
      if (t < s) d3_acc_merge(&acc[t], &acc[t + s]);
      __syncthreads();
    }
    if (t == 0) out[kk] = acc[0];
    __syncthreads();
  }
  for (int b = t; b < D3_NH; b += D3_BLOCK)
    if (hsn[b]) { atomicAdd(hn + b, hsn[b]); atomicAdd(hw + b, hsw[b]); }
}

__global__ void d3_samples_kernel(const D3View *Vg, uint64_t key, int n, double *w0, double *w1, int *ok,
    uint32_t *hash) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  ok[i] = d3_sample(*Vg, cT, key, (uint64_t)i, &w0[i], &w1[i], &hash[i]);
}

#define D3CK(x) \
  do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { err = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } \
  } while (0)

template <class T> bool d3_dev_alloc(T *&p, size_t &cap, size_t need, std::string &err) {
  if (need <= cap) return true;
  if (p) cudaFree(p);
  p = nullptr;
  cap = 0;
  D3CK(cudaMalloc((void **)&p, need * sizeof(T)));
  cap = need;
  return true;
}

class D3CudaBackend : public D3Backend {
 public:
  explicit D3CudaBackend(int dev) : dev_(dev) {}
  std::string name() const override { return "cuda"; }
  std::string info() const override { return info_; }
  bool init(const D3Tabs &h, std::string &err) override {
    D3CK(cudaSetDevice(dev_));
    cudaDeviceProp p;
    D3CK(cudaGetDeviceProperties(&p, dev_));
    int nb = 0;
    D3CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, d3_run_kernel, D3_BLOCK, 0));
    if (nb < 1) { err = "occupancy: no block fits on an SM"; return false; }
    cudaFuncAttributes fa;
    D3CK(cudaFuncGetAttributes(&fa, d3_run_kernel));
    grid_ = nb * p.multiProcessorCount;
    char b[512];
    snprintf(b, sizeof b, "cuda: device %d %s, sm_%d%d, %d SMs, %.0f MB, L2 %.0f MB; kernel: %d regs, %zu B local, "
        "%zu B shared, %d blocks/SM of %d (MINBLOCKS %d), grid %d", dev_, p.name, p.major, p.minor,
        p.multiProcessorCount, p.totalGlobalMem / 1048576., p.l2CacheSize / 1048576., fa.numRegs,
        (size_t)fa.localSizeBytes, (size_t)fa.sharedSizeBytes, nb, D3_BLOCK, D3_MINBLOCKS, grid_);
    info_ = b;
    D3Tabs d = h;
    const size_t nt = (size_t)h.nr * h.nr * h.nth;
    double *tl, *tt, *rf, *rfp;
    D3CK(cudaMalloc((void **)&tl, nt * sizeof(double)));
    D3CK(cudaMalloc((void **)&tt, nt * sizeof(double)));
    D3CK(cudaMalloc((void **)&rf, h.radn * sizeof(double)));
    D3CK(cudaMalloc((void **)&rfp, h.radn * sizeof(double)));
    D3CK(cudaMemcpy(tl, h.tl, nt * sizeof(double), cudaMemcpyHostToDevice));
    D3CK(cudaMemcpy(tt, h.tt, nt * sizeof(double), cudaMemcpyHostToDevice));
    D3CK(cudaMemcpy(rf, h.rf, h.radn * sizeof(double), cudaMemcpyHostToDevice));
    D3CK(cudaMemcpy(rfp, h.rfp, h.radn * sizeof(double), cudaMemcpyHostToDevice));
    d.tl = tl;
    d.tt = tt;
    d.rf = rf;
    d.rfp = rfp;
    if (h.lnt > 0) { // the leaf tables
      const size_t nl = (size_t)2 * h.lnt * (h.lim > 0 ? h.ln + 1 : h.ln);
      double *lv;
      D3CK(cudaMalloc((void **)&lv, nl * sizeof(double)));
      D3CK(cudaMemcpy(lv, h.lv, nl * sizeof(double), cudaMemcpyHostToDevice));
      d.lv = lv;
    }
    D3CK(cudaMemcpyToSymbol(cT, &d, sizeof(D3Tabs)));
    D3CK(cudaMalloc((void **)&dv_, sizeof(D3View)));
    D3CK(cudaMalloc((void **)&cnt_, sizeof(unsigned long long)));
    D3CK(cudaMalloc((void **)&hn_, D3_NH * sizeof(unsigned long long)));
    D3CK(cudaMalloc((void **)&hw_, D3_NH * sizeof(double)));
    D3CK(cudaEventCreate(&e0_));
    D3CK(cudaEventCreate(&e1_));
    return true;
  }
  bool upload(const D3View &v0, const void *subs, size_t nbytes, std::string &err) {
    if (nbytes != d3_subs_bytes(v0.E)) { err = "subset table: wrong size"; return false; }
    if (!d3_dev_alloc(ds_, dscap_, (nbytes + 7) / 8, err)) return false;
    D3CK(cudaMemcpy(ds_, subs, nbytes, cudaMemcpyHostToDevice));
    D3View v = v0;
    d3_subs_bind(&v, ds_);
    D3CK(cudaMemcpy(dv_, &v, sizeof(D3View), cudaMemcpyHostToDevice));
    return true;
  }
  bool run(const D3View &v0, const void *subs, size_t nbytes, uint64_t key, uint64_t idx0,
      uint64_t n, D3RunOut &out, std::string &err) override {
    if (!upload(v0, subs, nbytes, err)) return false;
    const uint64_t nch = (n + D3_CHUNK - 1) / D3_CHUNK;
    const uint64_t per = nch < D3_MAXCH ? nch : D3_MAXCH;
    if (!d3_dev_alloc(dout_, docap_, per, err)) return false;
    std::vector<D3Acc> hout(per);
    D3CK(cudaMemset(hn_, 0, D3_NH * sizeof(unsigned long long)));
    D3CK(cudaMemset(hw_, 0, D3_NH * sizeof(double)));
    d3_acc_zero(&out.acc);
    out.dev_seconds = 0;
    for (uint64_t c0 = 0; c0 < nch; c0 += per) {
      const uint64_t m = nch - c0 < per ? nch - c0 : per;
      D3CK(cudaMemset(cnt_, 0, sizeof(unsigned long long)));
      const int grid = (uint64_t)grid_ < m ? grid_ : (int)m;
      D3CK(cudaEventRecord(e0_));
      d3_run_kernel<<<grid, D3_BLOCK>>>(dv_, key, idx0, n, c0, m, cnt_, dout_, hn_, hw_);
      D3CK(cudaGetLastError());
      D3CK(cudaEventRecord(e1_));
      D3CK(cudaEventSynchronize(e1_));
      float ms = 0;
      D3CK(cudaEventElapsedTime(&ms, e0_, e1_));
      out.dev_seconds += ms * 1e-3;
      D3CK(cudaMemcpy(hout.data(), dout_, m * sizeof(D3Acc), cudaMemcpyDeviceToHost));
      for (uint64_t k = 0; k < m; ++k) d3_acc_merge(&out.acc, &hout[k]);
    }
    unsigned long long hn[D3_NH];
    D3CK(cudaMemcpy(hn, hn_, sizeof hn, cudaMemcpyDeviceToHost));
    D3CK(cudaMemcpy(out.hist.w2, hw_, sizeof out.hist.w2, cudaMemcpyDeviceToHost));
    for (int b = 0; b < D3_NH; ++b) out.hist.n[b] = (double)hn[b];
    return true;
  }
  bool samples(const D3View &v0, const void *subs, size_t nbytes, uint64_t key, int n, double *w0,
      double *w1, int *ok, uint32_t *hash, std::string &err) override {
    if (!upload(v0, subs, nbytes, err)) return false;
    double *a, *b;
    int *o;
    uint32_t *h;
    D3CK(cudaMalloc((void **)&a, n * sizeof(double)));
    D3CK(cudaMalloc((void **)&b, n * sizeof(double)));
    D3CK(cudaMalloc((void **)&o, n * sizeof(int)));
    D3CK(cudaMalloc((void **)&h, n * sizeof(uint32_t)));
    d3_samples_kernel<<<(n + 127) / 128, 128>>>(dv_, key, n, a, b, o, h);
    D3CK(cudaGetLastError());
    D3CK(cudaDeviceSynchronize());
    D3CK(cudaMemcpy(w0, a, n * sizeof(double), cudaMemcpyDeviceToHost));
    D3CK(cudaMemcpy(w1, b, n * sizeof(double), cudaMemcpyDeviceToHost));
    D3CK(cudaMemcpy(ok, o, n * sizeof(int), cudaMemcpyDeviceToHost));
    D3CK(cudaMemcpy(hash, h, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    cudaFree(a);
    cudaFree(b);
    cudaFree(o);
    cudaFree(h);
    return true;
  }
 private:
  int dev_, grid_ = 0;
  std::string info_;
  D3View *dv_ = nullptr;
  double *ds_ = nullptr; // the subset table (17 * 2^E bytes, in doubles)
  size_t dscap_ = 0, docap_ = 0;
  D3Acc *dout_ = nullptr;
  unsigned long long *cnt_ = nullptr, *hn_ = nullptr;
  double *hw_ = nullptr;
  cudaEvent_t e0_, e1_;
};
} // namespace

D3Backend *d3_make_cuda(int device) {
  int nd = 0;
  if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= device) return nullptr;
  return new D3CudaBackend(device);
}
D3Backend *d3_make_emu_nvcc(int threads) { return new D3EmuBackend(threads, "emu-nvcc"); }
