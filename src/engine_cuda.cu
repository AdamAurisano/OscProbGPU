///////////////////////////////////////////////////////////////////////////////
//
// CUDA backend.
//
// Design (after CUDAProb3, with the differences discussed in the plan):
//  * grid setup (energies, cosines, earth table) is uploaded once into
//    persistent device buffers; calculate() only launches;
//  * thread mapping: blockIdx.y = cosine row, threads over energies, so all
//    threads of a block share the same layer sequence (no divergence in the
//    segment loop);
//  * results are SoA [nubar][a][b][iC][iE] and copied to pinned host memory
//    lazily on first access;
//  * model parameters (Prepared) are passed by value as a kernel argument,
//    no global __constant__ state, so several propagators can coexist;
//  * several devices: cosine rows are dealt round-robin, as CUDAProb3's
//    CudaPropagator, and gathered on the host.
//
///////////////////////////////////////////////////////////////////////////////

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "opg/models/all.h"
#include "opg/propagator.h"

namespace opg {

  namespace {

    //.........................................................................
    void check(cudaError_t e, const char* what)
    {
      if (e != cudaSuccess)
        throw std::runtime_error(std::string("OscProbGPU CUDA error in ") +
                                 what + ": " + cudaGetErrorString(e));
    }
#define OPG_CUDA(call) check((call), #call)

    /// Owning device buffer.
    template <class T> struct DevBuf {
        T*     ptr = nullptr;
        size_t n   = 0;
        int    dev = 0;

        DevBuf() = default;
        DevBuf(const DevBuf&) = delete;
        DevBuf& operator=(const DevBuf&) = delete;
        ~DevBuf() { release(); }

        void release()
        {
          if (ptr) {
            cudaSetDevice(dev);
            cudaFree(ptr);
          }
          ptr = nullptr;
          n   = 0;
        }
        void resize(int device, size_t count)
        {
          if (count == n && device == dev && ptr) return;
          release();
          dev = device;
          n   = count;
          if (count) OPG_CUDA(cudaMalloc(&ptr, count * sizeof(T)));
        }
        void upload(int device, const T* h, size_t count, cudaStream_t s)
        {
          resize(device, count);
          if (count)
            OPG_CUDA(cudaMemcpyAsync(ptr, h, count * sizeof(T),
                                     cudaMemcpyHostToDevice, s));
        }
    };

    /// Owning host staging buffer: pinned (page-locked) when possible. If the
    /// system cannot lock that much memory (cudaMallocHost fails, e.g. the
    /// multi-GPU full gradient of a large grid on a busy machine), it falls back
    /// to ordinary pageable memory: cudaMemcpyAsync still works on it, only
    /// slower and without overlap, instead of aborting the calculation.
    template <class T> struct PinnedBuf {
        T*     ptr    = nullptr;
        size_t n      = 0;
        bool   pinned = false;

        PinnedBuf() = default;
        PinnedBuf(const PinnedBuf&) = delete;
        PinnedBuf& operator=(const PinnedBuf&) = delete;
        ~PinnedBuf() { release(); }

        void release()
        {
          if (ptr) {
            if (pinned) cudaFreeHost(ptr);
            else std::free(ptr);
          }
          ptr    = nullptr;
          n      = 0;
          pinned = false;
        }
        void resize(size_t count)
        {
          if (count == n && ptr) return;
          release();
          if (!count) return;
          const size_t bytes = count * sizeof(T);
          // OPG_NO_PINNED=1 forces the fallback (to test it).
          static const bool no_pinned = std::getenv("OPG_NO_PINNED") != nullptr;
          if (!no_pinned && cudaMallocHost(&ptr, bytes) == cudaSuccess) {
            pinned = true;
          } else {
            cudaGetLastError();  // allocation errors are not sticky; clear it
            ptr = nullptr;
            constexpr size_t align = 256;
            ptr = static_cast<T*>(std::aligned_alloc(align, (bytes + align - 1) / align * align));
            if (!ptr) throw std::runtime_error("opg: cannot allocate host staging buffer");
          }
          n = count;
        }
    };

    constexpr int kBlockE = 64;  ///< threads per block along energy

    //.........................................................................
    template <class Model, class R>
    __global__ void grid_kernel(const typename Model::Prepared P,
                                const EarthView<R> earth, const R* __restrict__ E,
                                int nE, const R* __restrict__ C, int nC,
                                int nb_first, R* __restrict__ out)
    {
      constexpr int N  = Model::N;
      const int     nb = nb_first + blockIdx.z;
      const int     ie = blockIdx.x * blockDim.x + threadIdx.x;
      if (ie >= nE) return;

      const size_t stride = size_t(nC) * nE;
      R*           base   = out + size_t(nb) * N * N * stride;

      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        auto S = evolve_prem<Model, R>(P, earth, E[ie], C[ic], nb == 1);
        store_model_probs<Model, R>(S, base + size_t(ic) * nE + ie, stride);
      }
    }

    template <class Model, class R>
    __global__ void points_kernel(const typename Model::Prepared P,
                                  const EarthView<R> earth,
                                  const R* __restrict__ E,
                                  const R* __restrict__ C,
                                  const uint8_t* __restrict__ nubar,
                                  const R* __restrict__ extra,
                                  const R* __restrict__ az, size_t n,
                                  size_t stride, R* __restrict__ out)
    {
      constexpr int N = Model::N;
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        R    ex[kMaxExtra];
        auto S = evolve_prem<Model, R>(P, event_earth(earth, az, i), E[i], C[i],
                                       nubar[i] != 0, gather_extra<Model, R>(extra, i, n, ex));
        store_model_probs<Model, R>(S, out + i, stride);
      }
    }

    template <class Model, class R>
    __global__ void path_kernel(const typename Model::Prepared P,
                                const Segment<R>* __restrict__ path, int nseg,
                                const R* __restrict__ E, size_t nE, bool nubar,
                                size_t stride, R* __restrict__ out)
    {
      constexpr int N = Model::N;
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < nE;
           i += size_t(gridDim.x) * blockDim.x) {
        auto S = evolve_path<Model, R>(P, path, nseg, E[i], nubar);
        store_model_probs<Model, R>(S, out + i, stride);
      }
    }

    /// The Gauss-Legendre average of bin (icb, ieb) of one channel's node
    /// grid pc[nCn][nEn].
    template <class R>
    __device__ inline R reduce_bin(const R* __restrict__ pc, size_t nEn,
                                   const R* __restrict__ wE, const R* __restrict__ wC,
                                   const size_t* __restrict__ offC, int nglE, size_t icb,
                                   size_t ieb)
    {
      R acc = 0;
      for (size_t rc = offC[icb]; rc < offC[icb + 1]; rc++) {
        R rowacc = 0;
        for (int i = 0; i < nglE; i++) {
          const size_t ce = ieb * nglE + i;
          rowacc += wE[ce] * pc[rc * nEn + ce];
        }
        acc += wC[rc] * rowacc;
      }
      return acc;
    }

    /// Weighted Gauss-Legendre reduction of a node grid into bin averages.
    /// node: [2][nch_nb][nCn][nEn] (local C nodes), out: [2][nch_nb][nCb][nEb]
    /// (nch_nb = N*N for probabilities, npar*N*N for gradients).
    template <class R, int N>
    __global__ void reduce_bins_kernel(const R* __restrict__ node, size_t nCn,
                                       size_t nEn, const R* __restrict__ wE,
                                       const R* __restrict__ wC,
                                       const size_t* __restrict__ offC, int nglE,
                                       size_t nEb, size_t nCb, int nb_first,
                                       R* __restrict__ out, int nch_nb = N * N)
    {
      const size_t ieb = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
      if (ieb >= nEb) return;
      const int ch = blockIdx.z + nb_first * nch_nb;  // channel incl. nubar
      for (size_t icb = blockIdx.y; icb < nCb; icb += gridDim.y)
        out[(size_t(ch) * nCb + icb) * nEb + ieb] =
            reduce_bin(node + size_t(ch) * nCn * nEn, nEn, wE, wC, offC, nglE, icb, ieb);
    }

    /// reduce_bins_kernel for a batch of points: blockIdx.z = point * nz +
    /// the channel among the computed halves (nz of them); each point's node
    /// and output slabs follow the single-point layouts (2 * nch_nb channels).
    template <class R>
    __global__ void reduce_bins_batch_kernel(const R* __restrict__ node, size_t nCn,
                                             size_t nEn, const R* __restrict__ wE,
                                             const R* __restrict__ wC,
                                             const size_t* __restrict__ offC, int nglE,
                                             size_t nEb, size_t nCb, int nb_first, int nch_nb,
                                             int nz, R* __restrict__ out)
    {
      const size_t ieb = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
      if (ieb >= nEb) return;
      const size_t p     = blockIdx.z / nz;
      const int    ch    = int(blockIdx.z % nz) + nb_first * nch_nb;
      const size_t nchan = 2 * size_t(nch_nb);
      const R*     pn    = node + (p * nchan + ch) * nCn * nEn;
      R*           po    = out + (p * nchan + ch) * nCb * nEb;
      for (size_t icb = blockIdx.y; icb < nCb; icb += gridDim.y)
        po[icb * nEb + ieb] = reduce_bin(pn, nEn, wE, wC, offC, nglE, icb, ieb);
    }

    //.........................................................................
    // Gradient kernels (instantiated only for models with gradient support)
    //.........................................................................

    /// How the dual prepared state of a gradient pass reaches the kernels:
    /// by value (kernel parameter, constant bank) when it fits next to the
    /// value state, otherwise as a pointer to a per-device copy in global
    /// memory (CUDA limits kernel arguments to 4 KB).
    template <class Model> struct GradArg {
        using PD = typename grad_traits<Model>::Prepared;
        static constexpr bool by_pointer =
            sizeof(typename Model::Prepared) + sizeof(PD) > 3500;
        using type = std::conditional_t<by_pointer, const PD*, PD>;
        __device__ static const PD& get(const PD& p) { return p; }
        __device__ static const PD& get(const PD* p) { return *p; }
    };

    /// Block-wide sum of acc[K] (blockDim.x == BS, a power of two); thread 0
    /// writes the result to out[0..K).
    template <class R, int K, int BS>
    __device__ void block_reduce_store(R (&acc)[K], R* __restrict__ out)
    {
      __shared__ R sh[BS][K];
      for (int k = 0; k < K; k++) sh[threadIdx.x][k] = acc[k];
      __syncthreads();
      for (int s = BS / 2; s > 0; s >>= 1) {
        if (int(threadIdx.x) < s)
          for (int k = 0; k < K; k++) sh[threadIdx.x][k] += sh[threadIdx.x + s][k];
        __syncthreads();
      }
      if (threadIdx.x == 0)
        for (int k = 0; k < K; k++) out[k] = sh[0][k];
    }

    template <class Model, class R, int K>
    __global__ void grid_grad_kernel(const typename Model::Prepared         P,
                                     const typename GradArg<Model>::type PDa,
                                     const EarthView<R> earth, const R* __restrict__ E,
                                     int nE, const R* __restrict__ C, int nC,
                                     int nb_first, int npar, int offset, int count,
                                     bool write_probs, R* __restrict__ probs,
                                     R* __restrict__ grad)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N  = Model::N;
      const int     nb = nb_first + blockIdx.z;
      const int     ie = blockIdx.x * blockDim.x + threadIdx.x;
      if (ie >= nE) return;
      const size_t stride = size_t(nC) * nE;
      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        StateOf<Model> S, dS[K];
        evolve_prem_grad<Model, R, K>(P, PD, earth, E[ie], C[ic], nb == 1, S, dS);
        const size_t pt = size_t(ic) * nE + ie;
        if (write_probs) store_model_probs<Model, R>(S, probs + size_t(nb) * N * N * stride + pt, stride);
        store_model_grads<Model, R, K>(S, dS, count,
                             grad + (size_t(nb) * npar + offset) * N * N * stride + pt,
                             stride);
      }
    }

    /// The Earth of point p of a batch: per-point densities and Z/A when
    /// given (rows of earth.nlayers), the shared radii and types.
    template <class R>
    __device__ inline EarthView<R> batch_earth(EarthView<R> earth, const R* dens, const R* zoa,
                                               size_t p)
    {
      if (dens) {
        earth.density = dens + p * earth.nlayers;
        earth.zoa     = zoa + p * earth.nlayers;
      }
      return earth;
    }

    /// grid_kernel for a batch of points: x runs over points x E nodes
    /// (packed, so blocks stay full when nE is small), y over C rows, z over
    /// the halves. Point p writes the single-point node layout at
    /// out + p * 2 N^2 nC nE.
    template <class Model, class R>
    __global__ void grid_batch_kernel(const typename Model::Prepared* __restrict__ P,
                                      const EarthView<R> earth, const R* __restrict__ dens,
                                      const R* __restrict__ zoa, const R* __restrict__ E,
                                      int nE, const R* __restrict__ C, int nC, int nb_first,
                                      size_t npts, R* __restrict__ out)
    {
      constexpr int N = Model::N;
      const size_t  t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
      if (t >= npts * nE) return;
      const size_t       p      = t / nE;
      const int          ie     = int(t % nE);
      const int          nb     = nb_first + blockIdx.z;
      const size_t       stride = size_t(nC) * nE;
      const EarthView<R> e      = batch_earth(earth, dens, zoa, p);
      R* base = out + (p * 2 + nb) * N * N * stride;
      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        auto S = evolve_prem<Model, R>(P[p], e, E[ie], C[ic], nb == 1);
        store_model_probs<Model, R>(S, base + size_t(ic) * nE + ie, stride);
      }
    }

    /// grid_grad_kernel for a batch of points (layout as grid_batch_kernel):
    /// gradient pass c of point p is PD[p * nchunk + c].
    template <class Model, class R, int K>
    __global__ void grid_grad_batch_kernel(
        const typename Model::Prepared* __restrict__ P,
        const typename grad_traits<Model>::Prepared* __restrict__ PD, int nchunk, int c,
        const EarthView<R> earth, const R* __restrict__ dens, const R* __restrict__ zoa,
        const R* __restrict__ E, int nE, const R* __restrict__ C, int nC, int nb_first, int npar,
        int offset, int count, bool write_probs, size_t npts, R* __restrict__ probs,
        R* __restrict__ grad)
    {
      constexpr int N = Model::N;
      const size_t  t = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
      if (t >= npts * nE) return;
      const size_t       p      = t / nE;
      const int          ie     = int(t % nE);
      const int          nb     = nb_first + blockIdx.z;
      const size_t       stride = size_t(nC) * nE;
      const EarthView<R> e      = batch_earth(earth, dens, zoa, p);
      const auto&        pd     = PD[p * nchunk + c];
      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        StateOf<Model> S, dS[K];
        evolve_prem_grad<Model, R, K>(P[p], pd, e, E[ie], C[ic], nb == 1, S, dS);
        const size_t pt = size_t(ic) * nE + ie;
        if (write_probs)
          store_model_probs<Model, R>(S, probs + (p * 2 + nb) * N * N * stride + pt, stride);
        store_model_grads<Model, R, K>(
            S, dS, count, grad + ((p * 2 + nb) * npar + offset) * N * N * stride + pt, stride);
      }
    }

    template <class Model, class R, int K>
    __global__ void grid_wgrad_kernel(const typename Model::Prepared         P,
                                      const typename GradArg<Model>::type PDa,
                                      const EarthView<R> earth, const R* __restrict__ E,
                                      int nE, const R* __restrict__ C, int nC,
                                      int nb_first, const R* __restrict__ w,
                                      R* __restrict__ partial)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N  = Model::N;
      const int     nb = nb_first + blockIdx.z;
      const int     ie = blockIdx.x * blockDim.x + threadIdx.x;
      const size_t  stride = size_t(nC) * nE;
      R             acc[K] = {};
      if (ie < nE) {
        for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
          StateOf<Model> S, dS[K];
          evolve_prem_grad<Model, R, K>(P, PD, earth, E[ie], C[ic], nb == 1, S, dS);
          R a[K];
          contract_model_grads<Model, R, K>(S, dS,
                                  w + size_t(nb) * N * N * stride + size_t(ic) * nE + ie,
                                  stride, a);
          for (int k = 0; k < K; k++) acc[k] += a[k];
        }
      }
      const size_t blk = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      block_reduce_store<R, K, kBlockE>(acc, partial + blk * K);
    }

    /// Weighted gradient over the GL node grid of the bins, with node
    /// weights w_bin(channel, C bin of the row, E bin) * wC[row] * wE[ie]
    /// formed on the fly (w: [2][N][N][nCb_local][nEb]).
    template <class Model, class R, int K>
    __global__ void nodes_wgrad_kernel(const typename Model::Prepared P,
                                       const typename GradArg<Model>::type PDa,
                                       const EarthView<R> earth, const R* __restrict__ E,
                                       int nE, const R* __restrict__ C, int nC,
                                       const R* __restrict__ wE, const R* __restrict__ wC,
                                       const int* __restrict__ binOfRow, int nglE,
                                       int nCb, int nEb, int nb_first,
                                       const R* __restrict__ w, R* __restrict__ partial)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N  = Model::N;
      const int     nb = nb_first + blockIdx.z;
      const int     ie = blockIdx.x * blockDim.x + threadIdx.x;
      R             acc[K] = {};
      if (ie < nE) {
        const int ieb = ie / nglE;
        for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
          StateOf<Model> S, dS[K];
          evolve_prem_grad<Model, R, K>(P, PD, earth, E[ie], C[ic], nb == 1, S, dS);
          const R   f   = wC[ic] * wE[ie];
          const int icb = binOfRow[ic];
          R         wn[N * N];
          for (int ab = 0; ab < N * N; ab++)
            wn[ab] = w[((size_t(nb) * N * N + ab) * nCb + icb) * nEb + ieb] * f;
          R a[K];
          contract_model_grads<Model, R, K>(S, dS, wn, 1, a);
          for (int k = 0; k < K; k++) acc[k] += a[k];
        }
      }
      const size_t blk = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      block_reduce_store<R, K, kBlockE>(acc, partial + blk * K);
    }

    template <class Model, class R, int K>
    __global__ void points_grad_kernel(const typename Model::Prepared         P,
                                       const typename GradArg<Model>::type PDa,
                                       const EarthView<R> earth, const R* __restrict__ E,
                                       const R* __restrict__ C,
                                       const uint8_t* __restrict__ nubar,
                                       const R* __restrict__ extra,
                                  const R* __restrict__ az, size_t n,
                                       int offset, int count, bool write_probs,
                                       R* __restrict__ probs, R* __restrict__ grad)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N = Model::N;
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        StateOf<Model> S, dS[K];
        R ex[kMaxExtra];
        evolve_prem_grad<Model, R, K>(P, PD, event_earth(earth, az, i), E[i], C[i],
                                      nubar[i] != 0, S, dS,
                                      gather_extra<Model, R>(extra, i, n, ex));
        if (write_probs) store_model_probs<Model, R>(S, probs + i, n);
        store_model_grads<Model, R, K>(S, dS, count, grad + size_t(offset) * N * N * n + i, n);
      }
    }

    template <class Model, class R, int K>
    __global__ void points_wgrad_kernel(const typename Model::Prepared         P,
                                        const typename GradArg<Model>::type PDa,
                                        const EarthView<R> earth, const R* __restrict__ E,
                                        const R* __restrict__ C,
                                        const uint8_t* __restrict__ nubar,
                                       const R* __restrict__ extra,
                                  const R* __restrict__ az, size_t n,
                                        const R* __restrict__ w, R* __restrict__ partial)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N      = Model::N;
      R             acc[K] = {};
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        StateOf<Model> S, dS[K];
        R ex[kMaxExtra];
        evolve_prem_grad<Model, R, K>(P, PD, event_earth(earth, az, i), E[i], C[i],
                                      nubar[i] != 0, S, dS,
                                      gather_extra<Model, R>(extra, i, n, ex));
        R a[K];
        contract_model_grads<Model, R, K>(S, dS, w + i, n, a);
        for (int k = 0; k < K; k++) acc[k] += a[k];
      }
      block_reduce_store<R, K, 128>(acc, partial + size_t(blockIdx.x) * K);
    }

    /// Per-event weighted contractions contrib[i][k] (events with bin < 0
    /// are skipped).
    template <class Model, class R, int K>
    __global__ void points_contrib_kernel(const typename Model::Prepared P,
                                          const typename GradArg<Model>::type PDa,
                                          const EarthView<R> earth, const R* __restrict__ E,
                                          const R* __restrict__ C,
                                          const uint8_t* __restrict__ nubar,
                                       const R* __restrict__ extra, const R* __restrict__ az,
                                          const int* __restrict__ bin, size_t n,
                                          const R* __restrict__ w, R* __restrict__ contrib)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N  = Model::N;
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        if (bin[i] < 0) continue;
        StateOf<Model> S, dS[K];
        R ex[kMaxExtra];
        evolve_prem_grad<Model, R, K>(P, PD, event_earth(earth, az, i), E[i], C[i],
                                      nubar[i] != 0, S, dS,
                                      gather_extra<Model, R>(extra, i, n, ex));
        R a[K];
        contract_model_grads<Model, R, K>(S, dS, w + i, n, a);
        for (int k = 0; k < K; k++) contrib[i * K + k] = a[k];
      }
    }

    /// One block per analysis bin: sum contrib over the bin's events
    /// (indices perm[start[b] .. start[b+1])) in a fixed order.
    template <class R, int K>
    __global__ void bin_sum_kernel(const R* __restrict__ contrib,
                                   const int* __restrict__ perm,
                                   const int* __restrict__ start, R* __restrict__ out)
    {
      const int b      = blockIdx.x;
      R         acc[K] = {};
      for (int j = start[b] + threadIdx.x; j < start[b + 1]; j += blockDim.x)
        for (int k = 0; k < K; k++) acc[k] += contrib[size_t(perm[j]) * K + k];
      block_reduce_store<R, K, 128>(acc, out + size_t(b) * K);
    }

    // --- reverse-mode (adjoint) weighted gradients (models with has_adjoint) --
    // Every thread accumulates all npar <= kAdjMaxPar parameters (all
    // gradient chunks at once, chunks[c] in global memory); blocks of
    // kAdjBlockT threads reduce them to partial[blk][kAdjMaxPar]. *err is
    // set if a path exceeds kAdjMaxSeg segments (checked on the host first).
    constexpr int kAdjBlockT = 32;

    template <class Model> struct AdjChunks {
        using GP = typename grad_traits<Model>::Prepared;
        const GP* p;
        __device__ const GP& operator()(int c) const { return p[c]; }
    };

    template <class Model, class R, int K>
    __global__ void grid_wadj_kernel(const typename Model::Prepared P,
                                     const typename grad_traits<Model>::Prepared* chunks,
                                     int npar, const EarthView<R> earth,
                                     const R* __restrict__ E, int nE, const R* __restrict__ C,
                                     int nC, int nb_first, const R* __restrict__ w,
                                     R* __restrict__ partial, int* err)
    {
      constexpr int            N  = Model::N;
      const AdjChunks<Model>   ch{chunks};
      const int                nb = nb_first + blockIdx.z;
      const int                ie = blockIdx.x * blockDim.x + threadIdx.x;
      const size_t             stride = size_t(nC) * nE;
      R                        acc[kAdjMaxPar] = {};
      if (ie < nE) {
        for (int ic = blockIdx.y; ic < nC; ic += gridDim.y)
          if (!adjoint_prem<Model, R, K>(P, ch, npar, earth, E[ie], C[ic], nb == 1,
                                         w + size_t(nb) * N * N * stride + size_t(ic) * nE + ie,
                                         stride, acc))
            *err = 1;
      }
      const size_t blk = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      block_reduce_store<R, kAdjMaxPar, kAdjBlockT>(acc, partial + blk * kAdjMaxPar);
    }

    template <class Model, class R, int K>
    __global__ void nodes_wadj_kernel(const typename Model::Prepared P,
                                      const typename grad_traits<Model>::Prepared* chunks,
                                      int npar, const EarthView<R> earth,
                                      const R* __restrict__ E, int nE, const R* __restrict__ C,
                                      int nC, const R* __restrict__ wE, const R* __restrict__ wC,
                                      const int* __restrict__ binOfRow, int nglE, int nCb,
                                      int nEb, int nb_first, const R* __restrict__ w,
                                      R* __restrict__ partial, int* err)
    {
      constexpr int          N  = Model::N;
      const AdjChunks<Model> ch{chunks};
      const int              nb = nb_first + blockIdx.z;
      const int              ie = blockIdx.x * blockDim.x + threadIdx.x;
      R                      acc[kAdjMaxPar] = {};
      if (ie < nE) {
        const int ieb = ie / nglE;
        for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
          const R   f   = wC[ic] * wE[ie];
          const int icb = binOfRow[ic];
          R         wn[N * N];
          for (int ab = 0; ab < N * N; ab++)
            wn[ab] = w[((size_t(nb) * N * N + ab) * nCb + icb) * nEb + ieb] * f;
          if (!adjoint_prem<Model, R, K>(P, ch, npar, earth, E[ie], C[ic], nb == 1, wn, 1,
                                         acc))
            *err = 1;
        }
      }
      const size_t blk = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      block_reduce_store<R, kAdjMaxPar, kAdjBlockT>(acc, partial + blk * kAdjMaxPar);
    }

    template <class Model, class R, int K>
    __global__ void points_wadj_kernel(const typename Model::Prepared P,
                                       const typename grad_traits<Model>::Prepared* chunks,
                                       int npar, const EarthView<R> earth,
                                       const R* __restrict__ E, const R* __restrict__ C,
                                       const uint8_t* __restrict__ nubar,
                                       const R* __restrict__ extra,
                                  const R* __restrict__ az, size_t n,
                                       const R* __restrict__ w, R* __restrict__ partial,
                                       int* err)
    {
      const AdjChunks<Model> ch{chunks};
      R                      acc[kAdjMaxPar] = {};
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        R ex[kMaxExtra];
        if (!adjoint_prem<Model, R, K>(P, ch, npar, event_earth(earth, az, i), E[i], C[i],
                                       nubar[i] != 0, w + i, n, acc,
                                       gather_extra<Model, R>(extra, i, n, ex)))
          *err = 1;
      }
      block_reduce_store<R, kAdjMaxPar, kAdjBlockT>(acc, partial + size_t(blockIdx.x) * kAdjMaxPar);
    }

    /// Per-event contributions contrib[i][p] (stride npar; bin < 0 skipped).
    template <class Model, class R, int K>
    __global__ void points_adj_contrib_kernel(const typename Model::Prepared P,
                                              const typename grad_traits<Model>::Prepared* chunks,
                                              int npar, const EarthView<R> earth,
                                              const R* __restrict__ E, const R* __restrict__ C,
                                              const uint8_t* __restrict__ nubar,
                                              const R* __restrict__ extra, const R* __restrict__ az,
                                              const int* __restrict__ bin, size_t n,
                                              const R* __restrict__ w, R* __restrict__ contrib,
                                              int* err)
    {
      const AdjChunks<Model> ch{chunks};
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        if (bin[i] < 0) continue;
        R acc[kAdjMaxPar] = {};
        R ex[kMaxExtra];
        if (!adjoint_prem<Model, R, K>(P, ch, npar, event_earth(earth, az, i), E[i], C[i],
                                       nubar[i] != 0, w + i, n, acc,
                                       gather_extra<Model, R>(extra, i, n, ex)))
          *err = 1;
        for (int p = 0; p < npar; p++) contrib[i * npar + p] = acc[p];
      }
    }

    /// One block per analysis bin: sum contrib[i][p] (stride npar) over the
    /// bin's events in a fixed order; out[b][kAdjMaxPar].
    template <class R>
    __global__ void bin_sum_adj_kernel(const R* __restrict__ contrib, int npar,
                                       const int* __restrict__ perm,
                                       const int* __restrict__ start, R* __restrict__ out)
    {
      const int b               = blockIdx.x;
      R         acc[kAdjMaxPar] = {};
      for (int j = start[b] + threadIdx.x; j < start[b + 1]; j += blockDim.x)
        for (int p = 0; p < npar; p++) acc[p] += contrib[size_t(perm[j]) * npar + p];
      block_reduce_store<R, kAdjMaxPar, kAdjBlockT>(acc, out + size_t(b) * kAdjMaxPar);
    }

    template <class Model, class R, int K>
    __global__ void path_grad_kernel(const typename Model::Prepared         P,
                                     const typename GradArg<Model>::type PDa,
                                     const Segment<R>* __restrict__ path, int nseg,
                                     const R* __restrict__ E, size_t nE, bool nubar,
                                     int offset, int count, bool write_probs,
                                     R* __restrict__ probs, R* __restrict__ grad)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N = Model::N;
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < nE;
           i += size_t(gridDim.x) * blockDim.x) {
        StateOf<Model> S, dS[K];
        evolve_path_grad<Model, R, K>(P, PD, path, nseg, E[i], nubar, S, dS);
        if (write_probs) store_model_probs<Model, R>(S, probs + i, nE);
        store_model_grads<Model, R, K>(S, dS, count, grad + size_t(offset) * N * N * nE + i, nE);
      }
    }

    //.........................................................................
    // Analytic bin averages (avg/analytic.h): one thread per sub-bin for the
    // values (per-segment and K-eigenbasis data kept in global memory for
    // the derivatives), one thread per (sub-bin, gradient pass) for the
    // derivatives.
    //.........................................................................

    template <class Model, class R>
    __global__ void analytic_value_kernel(const typename Model::Prepared P,
                                          const Mat<Model::N, R> A,
                                          const AnalyticSubBin* __restrict__ sub, size_t ns,
                                          const Segment<R>* __restrict__ path, int nseg,
                                          bool nubar, R fast_begin, R fast_end, bool want_grad,
                                          R* __restrict__ sp,
                                          analytic::SegData<Model::N, R>* __restrict__ seg,
                                          analytic::KStateOf<Model>* __restrict__ ks)
    {
      constexpr int N = Model::N;
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < ns;
           i += size_t(gridDim.x) * blockDim.x) {
        const AnalyticSubBin       s = sub[i];
        const analytic::AvgFn<R>   fn{R(s.h), R(s.beta), fast_begin, fast_end};
        analytic::subbin<Model>(P, A, path, nseg, nubar, R(s.u0), fn, sp + i * N * N,
                                want_grad, seg + i * nseg, ks[i]);
      }
    }

    template <class Model, class R, int K>
    __global__ void analytic_grad_kernel(const GradPrepared<Model, K>* __restrict__ G,
                                         const int* __restrict__ off,
                                         const int* __restrict__ cnt, int nchunk,
                                         const Mat<Model::N, R>* __restrict__ dA,
                                         const AnalyticSubBin* __restrict__ sub, size_t ns,
                                         const Segment<R>* __restrict__ path, int nseg,
                                         bool nubar,
                                         const analytic::SegData<Model::N, R>* __restrict__ seg,
                                         const analytic::KStateOf<Model>* __restrict__ ks,
                                         int npar, R* __restrict__ sg)
    {
      constexpr int N = Model::N;
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < ns * nchunk;
           t += size_t(gridDim.x) * blockDim.x) {
        const size_t i = t / nchunk;
        const int    c = int(t % nchunk);
        analytic::subbin_grad<Model, K>(G[c], off[c], cnt[c], dA, path, nseg, nubar,
                                        R(sub[i].u0), seg + i * nseg, ks[i],
                                        sg + i * size_t(npar) * N * N);
      }
    }

    /// One-segment paths: values and all gradient passes of the sub-bins of
    /// a cell in one thread (analytic::cell_fused), no per-sub-bin scratch.
    template <class Model, class R, int K>
    __global__ void __launch_bounds__(64)
        analytic_fused_kernel(const typename Model::Prepared P, const Mat<Model::N, R> A,
                              const GradPrepared<Model, K>* __restrict__ G,
                              const int* __restrict__ off, const int* __restrict__ cnt,
                              int nchunk, const Mat<Model::N, R>* __restrict__ dA, int npar,
                              const AnalyticSubBin* __restrict__ sub,
                              const R* __restrict__ uc, const int* __restrict__ cs,
                              size_t ncell, const Segment<R>* __restrict__ path, bool nubar,
                              R fast_begin, R fast_end, unsigned rows, R* __restrict__ sp,
                              R* __restrict__ sg)
    {
      for (size_t k = blockIdx.x * size_t(blockDim.x) + threadIdx.x; k < ncell;
           k += size_t(gridDim.x) * blockDim.x) {
        const analytic::CellView<R> cell{uc[k], sub, cs[k], cs[k + 1] - cs[k], fast_begin,
                                         fast_end};
        analytic::cell_fused<Model, K>(P, A, G, off, cnt, nchunk, dA, npar, path[0], nubar, cell,
                                       rows, sp, nchunk > 0 ? sg : nullptr);
      }
    }

    //.........................................................................
    // Batched analytic averages: points x sub-bins, reduced per point on the
    // device in a fixed order.
    //.........................................................................

    template <class Model, class R, int K>
    __global__ void __launch_bounds__(64) analytic_batch_fused_kernel(
        const typename Model::Prepared* __restrict__ P, const Mat<Model::N, R>* __restrict__ A,
        const GradPrepared<Model, K>* __restrict__ G, const int* __restrict__ off,
        const int* __restrict__ cnt, int nchunk, const Mat<Model::N, R>* __restrict__ dA,
        int npar, const AnalyticSubBin* __restrict__ sub, size_t ns, const R* __restrict__ uc,
        const int* __restrict__ cs, size_t ncell, size_t npts,
        const Segment<R>* __restrict__ path, bool nubar, R fast_begin, R fast_end,
        unsigned rows, R* __restrict__ sp, R* __restrict__ sg)
    {
      constexpr int N = Model::N;
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < npts * ncell;
           t += size_t(gridDim.x) * blockDim.x) {
        const size_t                p = t / ncell, k = t % ncell;
        const analytic::CellView<R> cell{uc[k], sub, cs[k], cs[k + 1] - cs[k], fast_begin,
                                         fast_end};
        analytic::cell_fused<Model, K>(P[p], A[p], G + p * nchunk, off, cnt, nchunk,
                                       dA + p * npar, npar, path[0], nubar, cell, rows,
                                       sp + p * ns * N * N,
                                       nchunk > 0 ? sg + p * ns * size_t(npar) * N * N : nullptr);
      }
    }

    template <class Model, class R>
    __global__ void analytic_batch_value_kernel(
        const typename Model::Prepared* __restrict__ P, const Mat<Model::N, R>* __restrict__ A,
        const AnalyticSubBin* __restrict__ sub, size_t ns, size_t npts,
        const Segment<R>* __restrict__ path, int nseg, bool nubar, R fast_begin, R fast_end,
        bool want_grad, R* __restrict__ sp, analytic::SegData<Model::N, R>* __restrict__ seg,
        analytic::KStateOf<Model>* __restrict__ ks)
    {
      constexpr int N = Model::N;
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < npts * ns;
           t += size_t(gridDim.x) * blockDim.x) {
        const size_t             p = t / ns;
        const AnalyticSubBin     s = sub[t % ns];
        const analytic::AvgFn<R> fn{R(s.h), R(s.beta), fast_begin, fast_end};
        analytic::subbin<Model>(P[p], A[p], path, nseg, nubar, R(s.u0), fn, sp + t * N * N,
                                want_grad, seg + t * nseg, ks[t]);
      }
    }

    template <class Model, class R, int K>
    __global__ void analytic_batch_grad_kernel(
        const GradPrepared<Model, K>* __restrict__ G, const int* __restrict__ off,
        const int* __restrict__ cnt, int nchunk, const Mat<Model::N, R>* __restrict__ dA,
        int npar, const AnalyticSubBin* __restrict__ sub, size_t ns, size_t npts,
        const Segment<R>* __restrict__ path, int nseg, bool nubar,
        const analytic::SegData<Model::N, R>* __restrict__ seg,
        const analytic::KStateOf<Model>* __restrict__ ks, R* __restrict__ sg)
    {
      constexpr int N = Model::N;
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < npts * ns * nchunk;
           t += size_t(gridDim.x) * blockDim.x) {
        const int    c  = int(t % nchunk);
        const size_t pi = t / nchunk, p = pi / ns;
        analytic::subbin_grad<Model, K>(G[p * nchunk + c], off[c], cnt[c], dA + p * npar, path,
                                        nseg, nubar, R(sub[pi % ns].u0), seg + pi * nseg, ks[pi],
                                        sg + pi * size_t(npar) * N * N);
      }
    }

    /// dst[p][q][bin] = invw[bin] * sum over the sub-bins i of bin (in
    /// list order) of w[i] src[p][i][q].
    /// Channels q of initial flavours outside `rows` (q = (.. * N + a) * N + b)
    /// are set to zero.
    template <class R>
    __global__ void analytic_batch_reduce_kernel(const R* __restrict__ src, size_t ns,
                                                 size_t nq, const int* __restrict__ binStart,
                                                 const int* __restrict__ binIdx,
                                                 const R* __restrict__ w,
                                                 const R* __restrict__ invw, size_t nbins,
                                                 size_t npts, int N, unsigned rows,
                                                 R* __restrict__ dst)
    {
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < npts * nq * nbins;
           t += size_t(gridDim.x) * blockDim.x) {
        const size_t bin = t % nbins, q = (t / nbins) % nq, p = t / (nbins * nq);
        if (!analytic::row_on(rows, int((q / N) % N))) {
          dst[t] = 0;
          continue;
        }
        const R*     sp  = src + p * ns * nq + q;
        R            acc = 0;
        for (int k = binStart[bin]; k < binStart[bin + 1]; k++) {
          const int i = binIdx[k];
          acc += w[i] * sp[size_t(i) * nq];
        }
        dst[t] = acc * invw[bin];
      }
    }

    /// Weighted derivatives per (point, cell), one-segment paths:
    /// gs[(p*ncell + k)*npar + q] = sum over the sub-bins i of cell k of
    /// subw[i] sum_ab wts[p][a][b][bin_i] dPbar_ab(i)/dq
    /// (analytic::cell_weighted), subw[i] = w[i] invw[bin_i].
    template <class Model, class R, int K>
    __global__ void __launch_bounds__(64) analytic_batch_weighted_kernel(
        const typename Model::Prepared* __restrict__ P, const Mat<Model::N, R>* __restrict__ A,
        const GradPrepared<Model, K>* __restrict__ G, const int* __restrict__ off,
        const int* __restrict__ cnt, int nchunk, const Mat<Model::N, R>* __restrict__ dA,
        int npar, const AnalyticSubBin* __restrict__ sub, const R* __restrict__ subw,
        const R* __restrict__ uc, const int* __restrict__ cs, size_t ncell, size_t npts,
        const Segment<R>* __restrict__ path, bool nubar, R fast_begin, R fast_end,
        unsigned rows, const R* __restrict__ wts, size_t nbins, R* __restrict__ gs)
    {
      constexpr int N = Model::N;
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < npts * ncell;
           t += size_t(gridDim.x) * blockDim.x) {
        const size_t                p = t / ncell, k = t % ncell;
        const analytic::CellView<R> cell{uc[k], sub, cs[k], cs[k + 1] - cs[k], fast_begin,
                                         fast_end};
        analytic::cell_weighted<Model, K>(P[p], A[p], G + p * nchunk, off, cnt, nchunk,
                                          dA + p * npar, path[0], nubar, cell, rows,
                                          wts + p * N * N * nbins, nbins, subw,
                                          gs + t * size_t(npar));
      }
    }

    /// g[p][q] = sum over i < ns (in order) of gs[p][i][q].
    template <class R>
    __global__ void analytic_batch_wsum_kernel(const R* __restrict__ gs, size_t ns, size_t npar,
                                               size_t npts, R* __restrict__ g)
    {
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < npts * npar;
           t += size_t(gridDim.x) * blockDim.x) {
        const size_t q = t % npar, p = t / npar;
        const R*     src = gs + p * ns * npar + q;
        R            acc = 0;
        for (size_t i = 0; i < ns; i++) acc += src[i * npar];
        g[t] = acc;
      }
    }

    /// g[p][q] = sum over (channel, bin) of w[p][c] dout[p][q][c] (c =
    /// channel * nbins + bin, nc of them), in order.
    template <class R>
    __global__ void analytic_batch_contract_kernel(const R* __restrict__ dout,
                                                   const R* __restrict__ w, size_t nc,
                                                   size_t npar, size_t npts, R* __restrict__ g)
    {
      for (size_t t = blockIdx.x * size_t(blockDim.x) + threadIdx.x; t < npts * npar;
           t += size_t(gridDim.x) * blockDim.x) {
        const size_t p = t / npar;
        const R*     d = dout + t * nc;
        const R*     wp = w + p * nc;
        R            acc = 0;
        for (size_t c = 0; c < nc; c++) acc += wp[c] * d[c];
        g[t] = acc;
      }
    }

    //.........................................................................
    // Production-height averages (avg/prod_height.h). Grid kernels map
    // threads as grid_kernel; dist holds one index per local cosine row, or
    // per (row, energy) with per_point.
    __device__ OPG_INLINE int ph_grid_dist(const int* dist, bool per_point, int ic, int ie,
                                           int nE)
    {
      return per_point ? dist[size_t(ic) * nE + ie] : dist[ic];
    }

    /// Bins whose series a block shares in shared memory.
    constexpr int kPhShared = 48;

    /// With one distribution per row, the block computes the bin series of
    /// row ic once into sh (all threads must call this; returns nullptr if
    /// not shared: per-point distributions, none, or too many bins).
    template <class R>
    __device__ const prodh::BinSeries* ph_row_series(const ProdHeightView<R>& hv,
                                                     const int* dist, bool per_point, int ic,
                                                     const R* C, prodh::BinSeries* sh)
    {
      if (per_point) return nullptr;
      const int d = dist[ic];
      if (d < 0 || !(std::fabs(C[ic]) <= 1) || hv.off[d + 1] - hv.off[d] > kPhShared)
        return nullptr;
      __syncthreads();  // readers of the previous row are done
      prodh::series_table(hv, d, double(C[ic]), sh, int(threadIdx.x), int(blockDim.x));
      __syncthreads();
      return sh;
    }

    template <class Model, class R>
    __global__ void ph_grid_kernel(const typename Model::Prepared P, const EarthView<R> earth,
                                   const ProdHeightView<R> hv, const int* __restrict__ dist,
                                   bool per_point, const R* __restrict__ E, int nE,
                                   const R* __restrict__ C, int nC, int nb_first,
                                   R* __restrict__ out)
    {
      constexpr int N  = Model::N;
      const int     nb = nb_first + blockIdx.z;
      const int     ie = blockIdx.x * blockDim.x + threadIdx.x;
      const size_t  stride = size_t(nC) * nE;
      R*            base   = out + size_t(nb) * N * N * stride;
      __shared__ prodh::BinSeries sh[kPhShared];
      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        const prodh::BinSeries* pre = ph_row_series(hv, dist, per_point, ic, C, sh);
        if (ie < nE)
          prod_height_probs<Model, R>(P, earth, hv, ph_grid_dist(dist, per_point, ic, ie, nE),
                                      E[ie], C[ic], nb == 1, base + size_t(ic) * nE + ie,
                                      stride, pre);
      }
    }

    template <class Model, class R, int K>
    __global__ void ph_grid_grad_kernel(const typename Model::Prepared         P,
                                        const typename GradArg<Model>::type PDa,
                                        const EarthView<R> earth, const ProdHeightView<R> hv,
                                        const int* __restrict__ dist, bool per_point,
                                        const R* __restrict__ E, int nE,
                                        const R* __restrict__ C, int nC, int nb_first,
                                        int npar, int offset, int count, bool write_probs,
                                        R* __restrict__ probs, R* __restrict__ grad)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N  = Model::N;
      const int     nb = nb_first + blockIdx.z;
      const int     ie = blockIdx.x * blockDim.x + threadIdx.x;
      if (ie >= nE) return;
      const size_t stride = size_t(nC) * nE;
      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        const size_t pt = size_t(ic) * nE + ie;
        R            acc[K];
        prod_height_grad<Model, R, K>(
            P, PD, earth, hv, ph_grid_dist(dist, per_point, ic, ie, nE), E[ie], C[ic], nb == 1,
            write_probs ? probs + size_t(nb) * N * N * stride + pt : nullptr,
            grad + (size_t(nb) * npar + offset) * N * N * stride + pt, count, nullptr, stride,
            acc, nullptr, offset);
      }
    }

    template <class Model, class R, int K>
    __global__ void ph_grid_wgrad_kernel(const typename Model::Prepared         P,
                                         const typename GradArg<Model>::type PDa,
                                         const EarthView<R> earth, const ProdHeightView<R> hv,
                                         const int* __restrict__ dist, bool per_point,
                                         const R* __restrict__ E, int nE,
                                         const R* __restrict__ C, int nC, int nb_first,
                                         const R* __restrict__ w, R* __restrict__ partial,
                                         int offset)
    {
      const auto&   PD     = GradArg<Model>::get(PDa);
      constexpr int N      = Model::N;
      const int     nb     = nb_first + blockIdx.z;
      const int     ie     = blockIdx.x * blockDim.x + threadIdx.x;
      const size_t  stride = size_t(nC) * nE;
      R             acc[K] = {};
      __shared__ prodh::BinSeries sh[kPhShared];
      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        const prodh::BinSeries* pre = ph_row_series(hv, dist, per_point, ic, C, sh);
        if (ie >= nE) continue;
        R a[K];
        prod_height_grad<Model, R, K>(
            P, PD, earth, hv, ph_grid_dist(dist, per_point, ic, ie, nE), E[ie], C[ic],
            nb == 1, nullptr, nullptr, 0,
            w + size_t(nb) * N * N * stride + size_t(ic) * nE + ie, stride, a, pre, offset);
        for (int k = 0; k < K; k++) acc[k] += a[k];
      }
      const size_t blk = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      block_reduce_store<R, K, kBlockE>(acc, partial + blk * K);
    }

    template <class Model, class R, int K>
    __global__ void ph_grid_wadj_kernel(const typename Model::Prepared P,
                                        const typename grad_traits<Model>::Prepared* chunks,
                                        int npar, const EarthView<R> earth,
                                        const ProdHeightView<R> hv, const int* __restrict__ dist,
                                        bool per_point, const R* __restrict__ E, int nE,
                                        const R* __restrict__ C, int nC, int nb_first,
                                        const R* __restrict__ w, R* __restrict__ partial,
                                        int* err)
    {
      constexpr int          N  = Model::N;
      const AdjChunks<Model> ch{chunks};
      const int              nb = nb_first + blockIdx.z;
      const int              ie = blockIdx.x * blockDim.x + threadIdx.x;
      const size_t           stride = size_t(nC) * nE;
      R                      acc[kAdjMaxPar] = {};
      __shared__ prodh::BinSeries sh[kPhShared];
      for (int ic = blockIdx.y; ic < nC; ic += gridDim.y) {
        const prodh::BinSeries* pre = ph_row_series(hv, dist, per_point, ic, C, sh);
        if (ie >= nE) continue;
        if (!prod_height_adjoint<Model, R, K>(
                P, ch, npar, earth, hv, ph_grid_dist(dist, per_point, ic, ie, nE), E[ie], C[ic],
                nb == 1, w + size_t(nb) * N * N * stride + size_t(ic) * nE + ie, stride, acc,
                pre))
          *err = 1;
      }
      const size_t blk = (size_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      block_reduce_store<R, kAdjMaxPar, kAdjBlockT>(acc, partial + blk * kAdjMaxPar);
    }

    template <class Model, class R>
    __global__ void ph_points_kernel(const typename Model::Prepared P, const EarthView<R> earth,
                                     const ProdHeightView<R> hv, const R* __restrict__ E,
                                     const R* __restrict__ C, const uint8_t* __restrict__ nubar,
                                     const int* __restrict__ dist, const R* __restrict__ az,
                                     size_t n, R* __restrict__ out)
    {
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x)
        prod_height_probs<Model, R>(P, event_earth(earth, az, i), hv, dist[i], E[i], C[i],
                                    nubar[i] != 0, out + i, n);
    }

    template <class Model, class R, int K>
    __global__ void ph_points_grad_kernel(const typename Model::Prepared         P,
                                          const typename GradArg<Model>::type PDa,
                                          const EarthView<R> earth, const ProdHeightView<R> hv,
                                          const R* __restrict__ E, const R* __restrict__ C,
                                          const uint8_t* __restrict__ nubar,
                                          const int* __restrict__ dist,
                                          const R* __restrict__ az, size_t n, int offset,
                                          int count, bool write_probs, R* __restrict__ probs,
                                          R* __restrict__ grad)
    {
      const auto&   PD = GradArg<Model>::get(PDa);
      constexpr int N  = Model::N;
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        R acc[K];
        prod_height_grad<Model, R, K>(P, PD, event_earth(earth, az, i), hv, dist[i], E[i], C[i],
                                      nubar[i] != 0, write_probs ? probs + i : nullptr,
                                      grad + size_t(offset) * N * N * n + i, count, nullptr, n,
                                      acc, nullptr, offset);
      }
    }

    template <class Model, class R, int K>
    __global__ void ph_points_wgrad_kernel(const typename Model::Prepared         P,
                                           const typename GradArg<Model>::type PDa,
                                           const EarthView<R> earth, const ProdHeightView<R> hv,
                                           const R* __restrict__ E, const R* __restrict__ C,
                                           const uint8_t* __restrict__ nubar,
                                           const int* __restrict__ dist,
                                           const R* __restrict__ az, size_t n,
                                           const R* __restrict__ w, R* __restrict__ partial,
                                           int offset)
    {
      const auto& PD     = GradArg<Model>::get(PDa);
      R           acc[K] = {};
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x) {
        R a[K];
        prod_height_grad<Model, R, K>(P, PD, event_earth(earth, az, i), hv, dist[i], E[i], C[i],
                                      nubar[i] != 0, nullptr, nullptr, 0, w + i, n, a, nullptr, offset);
        for (int k = 0; k < K; k++) acc[k] += a[k];
      }
      block_reduce_store<R, K, 128>(acc, partial + size_t(blockIdx.x) * K);
    }

    template <class Model, class R, int K>
    __global__ void ph_points_wadj_kernel(const typename Model::Prepared P,
                                          const typename grad_traits<Model>::Prepared* chunks,
                                          int npar, const EarthView<R> earth,
                                          const ProdHeightView<R> hv, const R* __restrict__ E,
                                          const R* __restrict__ C,
                                          const uint8_t* __restrict__ nubar,
                                          const int* __restrict__ dist,
                                          const R* __restrict__ az, size_t n,
                                          const R* __restrict__ w, R* __restrict__ partial,
                                          int* err)
    {
      const AdjChunks<Model> ch{chunks};
      R                      acc[kAdjMaxPar] = {};
      for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
           i += size_t(gridDim.x) * blockDim.x)
        if (!prod_height_adjoint<Model, R, K>(P, ch, npar, event_earth(earth, az, i), hv,
                                              dist[i], E[i], C[i], nubar[i] != 0, w + i, n,
                                              acc))
          *err = 1;
      block_reduce_store<R, kAdjMaxPar, kAdjBlockT>(acc,
                                                    partial + size_t(blockIdx.x) * kAdjMaxPar);
    }

    unsigned blocks_for(size_t n, unsigned bs)
    {
      size_t b = (n + bs - 1) / bs;
      return unsigned(std::min<size_t>(std::max<size_t>(b, 1), 65535u * 16));
    }

  } // namespace

  //...........................................................................
  template <class Model> class CudaEngine : public EngineBase<Model> {
    public:
      using typename EngineBase<Model>::R;
      using typename EngineBase<Model>::Prepared;
      static constexpr int N = Model::N;

      explicit CudaEngine(const std::vector<int>& devices)
      {
        int ndev = 0;
        OPG_CUDA(cudaGetDeviceCount(&ndev));
        if (ndev == 0) throw std::runtime_error("OscProbGPU: no CUDA device");
        for (int d : devices) {
          if (d < 0 || d >= ndev)
            throw std::runtime_error("OscProbGPU: invalid CUDA device id " +
                                     std::to_string(d));
          fDev.emplace_back(new Device);
          Device& D = *fDev.back();
          D.id      = d;
          OPG_CUDA(cudaSetDevice(d));
          OPG_CUDA(cudaStreamCreateWithFlags(&D.stream, cudaStreamNonBlocking));
        }
      }

      ~CudaEngine() override
      {
        wait_binned_batch();
        for (auto& D : fDev) {
          cudaSetDevice(D->id);
          cudaStreamSynchronize(D->stream);
          cudaStreamDestroy(D->stream);
        }
      }

      /// calculate_binned_batch may run on a caller's stream and read the
      /// Earth, bin and node buffers: wait for it before changing or freeing them.
      void wait_binned_batch() noexcept
      {
        if (fBn.ev) {
          cudaSetDevice(fBn.dev);
          cudaEventSynchronize(fBn.ev);
        }
      }

      void set_earth(const EarthModel& earth) override
      {
        wait_binned_batch();
        EarthTable<R> t(earth);
        for (auto& Dp : fDev) {
          Device& D = *Dp;
          OPG_CUDA(cudaSetDevice(D.id));
          D.radius.upload(D.id, t.radius.data(), t.radius.size(), D.stream);
          D.density.upload(D.id, t.density.data(), t.density.size(), D.stream);
          D.zoa.upload(D.id, t.zoa.data(), t.zoa.size(), D.stream);
          D.type.upload(D.id, t.type.data(), t.type.size(), D.stream);
          D.earth = EarthView<R>{t.rows(),      t.det_layer, t.det_radius, D.radius.ptr,
                                 D.density.ptr, D.zoa.ptr,   D.type.ptr};
          if (t.binned) {
            // bin geometry (double) and the walker's constants, with device pointers
            D.brout.upload(D.id, t.rout.data(), t.rout.size(), D.stream);
            D.brin.upload(D.id, t.rin.data(), t.rin.size(), D.stream);
            D.blat.upload(D.id, t.lat.data(), t.lat.size(), D.stream);
            D.blon.upload(D.id, t.lon.data(), t.lon.size(), D.stream);
            BinnedGeom g = t.geom;
            g.radius_out = D.brout.ptr;
            g.radius_in  = D.brin.ptr;
            g.latitude   = D.blat.ptr;
            g.longitude  = D.blon.ptr;
            D.bgeom.upload(D.id, &g, 1, D.stream);
            D.earth.binned  = D.bgeom.ptr;
            D.earth.azimuth = t.azimuth;
          }
          else {
            D.brout.release();
            D.brin.release();
            D.blat.release();
            D.blon.release();
            D.bgeom.release();
          }
          OPG_CUDA(cudaStreamSynchronize(D.stream));
        }
        fMaxSeg    = t.max_seg;
        fHaveEarth = true;
      }

      void set_grid(const std::vector<R>& E, const std::vector<R>& cosZ) override
      {
        fNE = E.size();
        fNC = cosZ.size();
        const size_t nd = fDev.size();
        for (size_t k = 0; k < nd; k++) {
          Device& D = *fDev[k];
          Slab&   G = D.grid;
          G.rows.clear();
          for (size_t ic = k; ic < fNC; ic += nd) G.rows.push_back(ic);
          std::vector<R> c;
          for (size_t ic : G.rows) c.push_back(cosZ[ic]);
          OPG_CUDA(cudaSetDevice(D.id));
          G.E.upload(D.id, E.data(), E.size(), D.stream);
          G.C.upload(D.id, c.data(), c.size(), D.stream);
          G.probs.resize(D.id, 2 * N * N * G.rows.size() * fNE);
          G.host.resize(G.probs.n);
          OPG_CUDA(cudaStreamSynchronize(D.stream));
        }
        if (nd > 1) fProbs.resize(2 * N * N * fNC * fNE);
        // (single device: the slab's own pinned buffer is used)
        for (size_t k = 0; k < nd && nd > 1; k++) fDev[k]->grid.host.release();
        fHostValid = false;
      }

      void calculate(const Prepared& P, Flavor which) override
      {
        if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
        const int lo = (int(which) & 1) ? 0 : 1;
        const int hi = (int(which) & 2) ? 1 : 0;
        if (hi < lo) return;
        for (auto& Dp : fDev) {
          Device& D = *Dp;
          OPG_CUDA(cudaSetDevice(D.id));
          launch_grid(D, D.grid, fNE, P, lo, hi);
        }
        fHostValid = false;
      }

      void wait() override
      {
        for (auto& D : fDev) {
          OPG_CUDA(cudaSetDevice(D->id));
          OPG_CUDA(cudaStreamSynchronize(D->stream));
        }
      }

      const R* host_probs() override
      {
        return gather(&Device::grid, fNC, fNE, fProbs, fHostValid);
      }

      const R* device_probs(int k) override
      {
        if (k < 0 || k >= int(fDev.size())) return nullptr;
        return fDev[k]->grid.probs.ptr;
      }

      //.......................................................................
      void set_bins(const BinSpec<R>& B) override
      {
        wait_binned_batch();
        fBins           = B;
        const size_t nd = fDev.size();
        for (size_t k = 0; k < nd; k++) {
          Device& D = *fDev[k];
          // C bins dealt round-robin; all nodes of a bin on the same device
          D.binned.rows.clear();
          D.nodes.rows.clear();
          std::vector<R>      c, wc;
          std::vector<size_t> off = {0};
          for (size_t icb = k; icb < B.nCb; icb += nd) {
            D.binned.rows.push_back(icb);
            for (size_t rc = B.offC[icb]; rc < B.offC[icb + 1]; rc++) {
              D.nodes.rows.push_back(rc);
              c.push_back(B.nodesC[rc]);
              wc.push_back(B.wC[rc]);
            }
            off.push_back(c.size());
          }
          OPG_CUDA(cudaSetDevice(D.id));
          D.nodes.E.upload(D.id, B.nodesE.data(), B.nodesE.size(), D.stream);
          D.nodes.C.upload(D.id, c.data(), c.size(), D.stream);
          D.nodes.probs.resize(D.id, 2 * N * N * c.size() * B.nodesE.size());
          D.wE.upload(D.id, B.wE.data(), B.wE.size(), D.stream);
          D.wC.upload(D.id, wc.data(), wc.size(), D.stream);
          D.offC.upload(D.id, off.data(), off.size(), D.stream);
          D.binned.probs.resize(D.id, 2 * N * N * D.binned.rows.size() * B.nEb);
          D.binned.host.resize(D.binned.probs.n);
          OPG_CUDA(cudaStreamSynchronize(D.stream));
        }
        fBinnedGradValid = false;
        if (nd > 1) fBinned.resize(2 * N * N * B.nCb * B.nEb);
        for (size_t k = 0; k < nd && nd > 1; k++) fDev[k]->binned.host.release();
        fBinnedValid = false;
      }

      void calculate_binned(const Prepared& P, Flavor which) override
      {
        if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
        const int lo = (int(which) & 1) ? 0 : 1;
        const int hi = (int(which) & 2) ? 1 : 0;
        if (hi < lo) return;
        const size_t nEn = fBins.nodesE.size();
        for (auto& Dp : fDev) {
          Device& D = *Dp;
          if (D.binned.rows.empty()) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          launch_grid(D, D.nodes, nEn, P, lo, hi);
          const size_t ncb = D.binned.rows.size();
          dim3 block(64);
          dim3 grid(unsigned((fBins.nEb + 63) / 64),
                    unsigned(std::min<size_t>(ncb, 65535)),
                    unsigned((hi - lo + 1) * N * N));
          reduce_bins_kernel<R, N><<<grid, block, 0, D.stream>>>(
              D.nodes.probs.ptr, D.nodes.C.n, nEn, D.wE.ptr, D.wC.ptr,
              D.offC.ptr, fBins.nglE, fBins.nEb, ncb, lo, D.binned.probs.ptr);
          OPG_CUDA(cudaGetLastError());
        }
        fBinnedValid = false;
      }

      const R* host_binned() override
      {
        return gather(&Device::binned, fBins.nCb, fBins.nEb, fBinned,
                      fBinnedValid);
      }

      const R* device_binned(int k) override
      {
        if (k < 0 || k >= int(fDev.size())) return nullptr;
        return fDev[k]->binned.probs.ptr;
      }

      void prob_points(const Prepared& P, const R* E, const R* cosZ,
                       const uint8_t* nubar, size_t n, R* out,
                       const R* extra = nullptr, const R* az = nullptr) override
      {
        if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
        // Contiguous chunks per device.
        const size_t nd = fDev.size(), chunk = (n + nd - 1) / nd;
        std::vector<size_t> off(nd), cnt(nd);
        for (size_t k = 0; k < nd; k++) {
          off[k] = std::min(n, k * chunk);
          cnt[k] = std::min(n, off[k] + chunk) - off[k];
          Device& D = *fDev[k];
          if (!cnt[k]) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
          D.pC.upload(D.id, cosZ + off[k], cnt[k], D.stream);
          D.pNb.upload(D.id, nubar + off[k], cnt[k], D.stream);
          D.pOut.resize(D.id, N * N * cnt[k]);
          points_kernel<Model, R><<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
              P, D.earth, D.pE.ptr, D.pC.ptr, D.pNb.ptr, xptr(D, extra, off[k], cnt[k], n),
              azptr(D, az, off[k], cnt[k]),
              cnt[k], cnt[k], D.pOut.ptr);
          OPG_CUDA(cudaGetLastError());
        }
        gather_chunks(off, cnt, n, out);
      }

      void prob_path(const Prepared& P, const R* E, size_t nE,
                     const Segment<R>* path, int nseg, bool nubar,
                     R* out) override
      {
        const size_t nd = fDev.size(), chunk = (nE + nd - 1) / nd;
        std::vector<size_t> off(nd), cnt(nd);
        for (size_t k = 0; k < nd; k++) {
          off[k] = std::min(nE, k * chunk);
          cnt[k] = std::min(nE, off[k] + chunk) - off[k];
          Device& D = *fDev[k];
          if (!cnt[k]) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
          D.path.upload(D.id, path, size_t(nseg), D.stream);
          D.pOut.resize(D.id, N * N * cnt[k]);
          path_kernel<Model, R><<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
              P, D.path.ptr, nseg, D.pE.ptr, cnt[k], nubar, cnt[k], D.pOut.ptr);
          OPG_CUDA(cudaGetLastError());
        }
        gather_chunks(off, cnt, nE, out);
      }

      //.......................................................................
      // Gradients
      //.......................................................................
      using typename EngineBase<Model>::Chunks;
      using GT                = grad_traits<Model>;
      static constexpr int GK = GT::K;
      /// Probabilities from the probability-only kernels (see separate_probs).
      static constexpr bool kSepP = separate_probs<Model>::value;

      void calculate_grad(const Prepared& P, const Chunks& chunks, int npar,
                          Flavor which) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          fNpar = npar;
          for (auto& Dp : fDev) {
            Device& D = *Dp;
            Slab&   G = D.grid;
            D.gslab.rows = G.rows;
            if (G.rows.empty() || fNE == 0) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.gslab.probs.resize(D.id, 2 * size_t(npar) * N * N * G.rows.size() * fNE);
            if (fDev.size() == 1) D.gslab.host.resize(D.gslab.probs.n);
            const size_t nrow = G.C.n;
            dim3 block(kBlockE);
            dim3 grid(unsigned((fNE + kBlockE - 1) / kBlockE),
                      unsigned(std::min<size_t>(nrow, 65535)), unsigned(hi - lo + 1));
            if constexpr (kSepP) launch_grid(D, G, fNE, P, lo, hi);
            for (size_t c = 0; c < chunks.size(); c++) {
              grid_grad_kernel<Model, R, GK><<<grid, block, 0, D.stream>>>(
                  P, pd_arg(D, chunks, c), D.earth, G.E.ptr, int(fNE), G.C.ptr, int(nrow), lo,
                  npar, chunks[c].offset, chunks[c].count, c == 0 && !kSepP, G.probs.ptr,
                  D.gslab.probs.ptr);
              OPG_CUDA(cudaGetLastError());
            }
          }
          if (fDev.size() > 1) fGradFull.resize(2 * size_t(npar) * N * N * fNC * fNE);
          fHostValid = false;
          fGradValid = false;
        }
      }

      const R* host_grad() override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          return gather(&Device::gslab, fNC, fNE, fGradFull, fGradValid,
                        2 * size_t(fNpar) * N * N);
        }
      }

      const R* device_grad(int k) override
      {
        if (k < 0 || k >= int(fDev.size())) return nullptr;
        return fDev[k]->gslab.probs.ptr;
      }

      void weighted_grad(const Prepared& P, const Chunks& chunks, int npar,
                         Flavor which, const R* w, R* g) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          for (int p = 0; p < npar; p++) g[p] = 0;
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          const size_t nd = fDev.size(), npt = fNC * fNE;
          // weights for the rows of each device, [2][N][N][nrow][nE], staged
          // in pinned memory and uploaded asynchronously (devices overlap)
          for (size_t k = 0; k < nd; k++) {
            Device& D = *fDev[k];
            Slab&   G = D.grid;
            if (G.rows.empty()) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            const size_t nr = G.rows.size();
            D.wtsHost.resize(2 * N * N * nr * fNE);
            if (nd == 1)
              std::copy(w, w + 2 * N * N * npt, D.wtsHost.ptr);
            else
              for (size_t ch = 0; ch < size_t(2 * N * N); ch++)
                for (size_t r = 0; r < nr; r++)
                  std::copy(w + (ch * fNC + G.rows[r]) * fNE,
                            w + (ch * fNC + G.rows[r] + 1) * fNE,
                            D.wtsHost.ptr + (ch * nr + r) * fNE);
            D.wts.upload(D.id, D.wtsHost.ptr, D.wtsHost.n, D.stream);
          }
          std::vector<const R*> wp(nd);
          for (size_t k = 0; k < nd; k++) wp[k] = fDev[k]->wts.ptr;
          run_grid_wgrad(P, chunks, lo, hi, wp, g);
        }
      }

      void weighted_grad_device(const Prepared& P, const Chunks& chunks, int npar,
                                Flavor which, const std::vector<const R*>& w,
                                R* g) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          if (w.size() != fDev.size())
            throw std::invalid_argument("weighted_gradient_device: need one weight "
                                        "pointer per device");
          check_param_size();
          upload_chunks(chunks);
          for (int p = 0; p < npar; p++) g[p] = 0;
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          run_grid_wgrad(P, chunks, lo, hi, w, g);
        }
      }

      /// Weighted grid gradient with weights w[k] (device k, layout of
      /// device_probs(k)).
      void run_grid_wgrad(const Prepared& P, const Chunks& chunks, int lo, int hi,
                          const std::vector<const R*>& w, R* g)
      {
        if constexpr (GT::enabled) {
          const size_t nd   = fDev.size();
          const int    npar = chunks.empty() ? 0 : chunks.back().offset + chunks.back().count;
          release_partials();  // no stale sums from an earlier call
          if constexpr (has_adjoint_v<Model>)
            if (use_adj(npar)) {
              upload_adj_chunks(chunks);
              for (size_t k = 0; k < nd; k++) {
                Device& D = *fDev[k];
                Slab&   G = D.grid;
                if (G.rows.empty() || fNE == 0) continue;
                OPG_CUDA(cudaSetDevice(D.id));
                const size_t nrow = G.C.n;
                dim3 grid(unsigned((fNE + kAdjBlockT - 1) / kAdjBlockT),
                          unsigned(std::min<size_t>(nrow, 4096)), unsigned(hi - lo + 1));
                const size_t nblk = size_t(grid.x) * grid.y * grid.z;
                D.partial.resize(D.id, nblk * kAdjMaxPar);
                grid_wadj_kernel<Model, R, GK><<<grid, dim3(kAdjBlockT), 0, D.stream>>>(
                    P, D.pd.ptr, npar, D.earth, G.E.ptr, int(fNE), G.C.ptr, int(nrow), lo,
                    w[k], D.partial.ptr, D.adjErr.ptr);
                OPG_CUDA(cudaGetLastError());
              }
              sum_adj_partials(npar, g);
              return;
            }
          for (size_t c = 0; c < chunks.size(); c++) {
            std::vector<dim3> grids(nd);
            for (size_t k = 0; k < nd; k++) {
              Device& D = *fDev[k];
              Slab&   G = D.grid;
              if (G.rows.empty() || fNE == 0) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              const size_t nrow = G.C.n;
              grids[k] = dim3(unsigned((fNE + kBlockE - 1) / kBlockE),
                              unsigned(std::min<size_t>(nrow, 4096)),
                              unsigned(hi - lo + 1));
              const size_t nblk = size_t(grids[k].x) * grids[k].y * grids[k].z;
              D.partial.resize(D.id, nblk * GK);
              grid_wgrad_kernel<Model, R, GK><<<grids[k], dim3(kBlockE), 0, D.stream>>>(
                  P, pd_arg(D, chunks, c), D.earth, G.E.ptr, int(fNE), G.C.ptr, int(nrow),
                  lo, w[k], D.partial.ptr);
              OPG_CUDA(cudaGetLastError());
            }
            sum_partials(chunks[c], g);
          }
        }
      }

      void prob_points_grad(const Prepared& P, const Chunks& chunks, int npar,
                            const R* E, const R* cosZ, const uint8_t* nubar,
                            size_t n, R* outP, R* outG,
                            const R* extra = nullptr, const R* az = nullptr) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          const size_t nd = fDev.size(), chunk = (n + nd - 1) / nd;
          std::vector<size_t> off(nd), cnt(nd);
          for (size_t k = 0; k < nd; k++) {
            off[k] = std::min(n, k * chunk);
            cnt[k] = std::min(n, off[k] + chunk) - off[k];
            Device& D = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
            D.pC.upload(D.id, cosZ + off[k], cnt[k], D.stream);
            D.pNb.upload(D.id, nubar + off[k], cnt[k], D.stream);
            xptr(D, extra, off[k], cnt[k], n);
            azptr(D, az, off[k], cnt[k]);
            D.pOut.resize(D.id, N * N * cnt[k]);
            D.pGrad.resize(D.id, size_t(npar) * N * N * cnt[k]);
            if constexpr (kSepP) {
              points_kernel<Model, R><<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
                  P, D.earth, D.pE.ptr, D.pC.ptr, D.pNb.ptr, D.pX.ptr, D.pAz.ptr, cnt[k], cnt[k],
                  D.pOut.ptr);
              OPG_CUDA(cudaGetLastError());
            }
            for (size_t c = 0; c < chunks.size(); c++) {
              points_grad_kernel<Model, R, GK>
                  <<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
                      P, pd_arg(D, chunks, c), D.earth, D.pE.ptr, D.pC.ptr, D.pNb.ptr,
                      D.pX.ptr, D.pAz.ptr, cnt[k], chunks[c].offset, chunks[c].count, c == 0 && !kSepP,
                      D.pOut.ptr,
                      D.pGrad.ptr);
              OPG_CUDA(cudaGetLastError());
            }
          }
          gather_chunks(off, cnt, n, outP, &Device::pOut, N * N);
          gather_chunks(off, cnt, n, outG, &Device::pGrad, size_t(npar) * N * N);
        }
      }

      void weighted_grad_points(const Prepared& P, const Chunks& chunks, int npar,
                                const R* E, const R* cosZ, const uint8_t* nubar,
                                size_t n, const R* w, R* g,
                                const R* extra = nullptr, const R* az = nullptr) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          for (int p = 0; p < npar; p++) g[p] = 0;
          const size_t nd = fDev.size(), chunk = (n + nd - 1) / nd;
          std::vector<size_t> off(nd), cnt(nd);
          for (size_t k = 0; k < nd; k++) {
            off[k] = std::min(n, k * chunk);
            cnt[k] = std::min(n, off[k] + chunk) - off[k];
            Device& D = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
            D.pC.upload(D.id, cosZ + off[k], cnt[k], D.stream);
            D.pNb.upload(D.id, nubar + off[k], cnt[k], D.stream);
            xptr(D, extra, off[k], cnt[k], n);
            azptr(D, az, off[k], cnt[k]);
            std::vector<R> loc(N * N * cnt[k]);
            for (int ab = 0; ab < N * N; ab++)
              std::copy(w + ab * n + off[k], w + ab * n + off[k] + cnt[k],
                        loc.begin() + ab * cnt[k]);
            D.wts.upload(D.id, loc.data(), loc.size(), D.stream);
            OPG_CUDA(cudaStreamSynchronize(D.stream));
          }
          release_partials();  // no stale sums from an earlier call
          if constexpr (has_adjoint_v<Model>)
            if (use_adj(npar)) {
              upload_adj_chunks(chunks);
              for (size_t k = 0; k < nd; k++) {
                Device& D = *fDev[k];
                if (!cnt[k]) continue;
                OPG_CUDA(cudaSetDevice(D.id));
                const unsigned nblk = std::min(blocks_for(cnt[k], kAdjBlockT), 4096u);
                D.partial.resize(D.id, size_t(nblk) * kAdjMaxPar);
                points_wadj_kernel<Model, R, GK><<<nblk, kAdjBlockT, 0, D.stream>>>(
                    P, D.pd.ptr, npar, D.earth, D.pE.ptr, D.pC.ptr, D.pNb.ptr, D.pX.ptr, D.pAz.ptr,
                    cnt[k], D.wts.ptr, D.partial.ptr, D.adjErr.ptr);
                OPG_CUDA(cudaGetLastError());
              }
              sum_adj_partials(npar, g);
              return;
            }
          for (size_t c = 0; c < chunks.size(); c++) {
            for (size_t k = 0; k < nd; k++) {
              Device& D = *fDev[k];
              if (!cnt[k]) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              const unsigned nblk = std::min(blocks_for(cnt[k], 128), 4096u);
              D.partial.resize(D.id, size_t(nblk) * GK);
              points_wgrad_kernel<Model, R, GK><<<nblk, 128, 0, D.stream>>>(
                  P, pd_arg(D, chunks, c), D.earth, D.pE.ptr, D.pC.ptr, D.pNb.ptr,
                  D.pX.ptr, D.pAz.ptr, cnt[k], D.wts.ptr, D.partial.ptr);
              OPG_CUDA(cudaGetLastError());
            }
            sum_partials(chunks[c], g);
          }
        }
      }

      //.......................................................................
      // Production-height averages
      //.......................................................................
      void set_prod_heights(const ProdHeightTable& t) override
      {
        if constexpr (!supports_prod_height_v<Model>) { this->no_prod_height(); }
        else {
          wait_binned_batch();
          for (auto& Dp : fDev) {
            Device& D = *Dp;
            OPG_CUDA(cudaSetDevice(D.id));
            D.phOff.upload(D.id, t.off.data(), t.off.size(), D.stream);
            D.phLo.upload(D.id, t.lo.data(), t.lo.size(), D.stream);
            D.phHi.upload(D.id, t.hi.data(), t.hi.size(), D.stream);
            D.phProb.upload(D.id, t.prob.data(), t.prob.size(), D.stream);
            D.ph      = t.view<R>();
            D.ph.off  = D.phOff.ptr;
            D.ph.lo   = D.phLo.ptr;
            D.ph.hi   = D.phHi.ptr;
            D.ph.prob = D.phProb.ptr;
            OPG_CUDA(cudaStreamSynchronize(D.stream));
          }
        }
      }

      // The kernels take the view by value: only its host copies change.
      void set_prod_height_scale(double s, int param) override
      {
        if constexpr (!supports_prod_height_v<Model>) { this->no_prod_height(); }
        else {
          for (auto& Dp : fDev) {
            Dp->ph.scale       = s;
            Dp->ph.scale_param = param;
          }
        }
      }

      void set_grid_prod_heights(const std::vector<int>& dist, bool per_point) override
      {
        if constexpr (!supports_prod_height_v<Model>) { this->no_prod_height(); }
        else {
          for (auto& Dp : fDev) {
            Device&          D = *Dp;
            std::vector<int> loc;
            for (size_t ic : D.grid.rows) {
              if (per_point)
                loc.insert(loc.end(), dist.begin() + long(ic * fNE),
                           dist.begin() + long((ic + 1) * fNE));
              else
                loc.push_back(dist[ic]);
            }
            OPG_CUDA(cudaSetDevice(D.id));
            D.phGrid.upload(D.id, loc.data(), loc.size(), D.stream);
            OPG_CUDA(cudaStreamSynchronize(D.stream));
          }
          fPHPerPoint = per_point;
          fPHGridSet  = true;
        }
      }

      void calculate_prod_height(const Prepared& P, const Chunks* chunks, int npar,
                                 Flavor which) override
      {
        if constexpr (!supports_prod_height_v<Model>) { this->no_prod_height(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          if (!chunks) {
            for (auto& Dp : fDev) {
              Device& D = *Dp;
              Slab&   G = D.grid;
              if (G.rows.empty() || fNE == 0) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              dim3 grid(unsigned((fNE + kBlockE - 1) / kBlockE),
                        unsigned(std::min<size_t>(G.C.n, 65535)), unsigned(hi - lo + 1));
              ph_grid_kernel<Model, R><<<grid, dim3(kBlockE), 0, D.stream>>>(
                  P, D.earth, D.ph, D.phGrid.ptr, fPHPerPoint, G.E.ptr, int(fNE), G.C.ptr,
                  int(G.C.n), lo, G.probs.ptr);
              OPG_CUDA(cudaGetLastError());
            }
            fHostValid = false;
            return;
          }
          if constexpr (!GT::enabled) { this->no_grad(); }
          else {
            check_param_size();
            upload_chunks(*chunks);
            fNpar = npar;
            for (auto& Dp : fDev) {
              Device& D = *Dp;
              Slab&   G = D.grid;
              D.gslab.rows = G.rows;
              if (G.rows.empty() || fNE == 0) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              D.gslab.probs.resize(D.id, 2 * size_t(npar) * N * N * G.rows.size() * fNE);
              if (fDev.size() == 1) D.gslab.host.resize(D.gslab.probs.n);
              const size_t nrow = G.C.n;
              dim3 grid(unsigned((fNE + kBlockE - 1) / kBlockE),
                        unsigned(std::min<size_t>(nrow, 65535)), unsigned(hi - lo + 1));
              for (size_t c = 0; c < chunks->size(); c++) {
                ph_grid_grad_kernel<Model, R, GK><<<grid, dim3(kBlockE), 0, D.stream>>>(
                    P, pd_arg(D, *chunks, c), D.earth, D.ph, D.phGrid.ptr, fPHPerPoint,
                    G.E.ptr, int(fNE), G.C.ptr, int(nrow), lo, npar, (*chunks)[c].offset,
                    (*chunks)[c].count, c == 0, G.probs.ptr, D.gslab.probs.ptr);
                OPG_CUDA(cudaGetLastError());
              }
            }
            if (fDev.size() > 1) fGradFull.resize(2 * size_t(npar) * N * N * fNC * fNE);
            fHostValid = false;
            fGradValid = false;
          }
        }
      }

      void weighted_grad_prod_height(const Prepared& P, const Chunks& chunks, int npar,
                                     Flavor which, const R* w, R* g) override
      {
        if constexpr (!supports_prod_height_grad_v<Model>) { this->no_prod_height(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          for (int p = 0; p < npar; p++) g[p] = 0;
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          const size_t nd = fDev.size(), npt = fNC * fNE;
          for (size_t k = 0; k < nd; k++) {
            Device& D = *fDev[k];
            Slab&   G = D.grid;
            if (G.rows.empty()) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            const size_t nr = G.rows.size();
            D.wtsHost.resize(2 * N * N * nr * fNE);
            if (nd == 1)
              std::copy(w, w + 2 * N * N * npt, D.wtsHost.ptr);
            else
              for (size_t ch = 0; ch < size_t(2 * N * N); ch++)
                for (size_t r = 0; r < nr; r++)
                  std::copy(w + (ch * fNC + G.rows[r]) * fNE,
                            w + (ch * fNC + G.rows[r] + 1) * fNE,
                            D.wtsHost.ptr + (ch * nr + r) * fNE);
            D.wts.upload(D.id, D.wtsHost.ptr, D.wtsHost.n, D.stream);
          }
          release_partials();
          if constexpr (supports_prod_height_adjoint_v<Model>)
            if (use_adj(npar)) {
              upload_adj_chunks(chunks);
              for (size_t k = 0; k < nd; k++) {
                Device& D = *fDev[k];
                Slab&   G = D.grid;
                if (G.rows.empty() || fNE == 0) continue;
                OPG_CUDA(cudaSetDevice(D.id));
                const size_t nrow = G.C.n;
                dim3 grid(unsigned((fNE + kAdjBlockT - 1) / kAdjBlockT),
                          unsigned(std::min<size_t>(nrow, 4096)), unsigned(hi - lo + 1));
                D.partial.resize(D.id, size_t(grid.x) * grid.y * grid.z * kAdjMaxPar);
                ph_grid_wadj_kernel<Model, R, GK><<<grid, dim3(kAdjBlockT), 0, D.stream>>>(
                    P, D.pd.ptr, npar, D.earth, D.ph, D.phGrid.ptr, fPHPerPoint, G.E.ptr,
                    int(fNE), G.C.ptr, int(nrow), lo, D.wts.ptr, D.partial.ptr, D.adjErr.ptr);
                OPG_CUDA(cudaGetLastError());
              }
              sum_adj_partials(npar, g);
              return;
            }
          for (size_t c = 0; c < chunks.size(); c++) {
            for (size_t k = 0; k < nd; k++) {
              Device& D = *fDev[k];
              Slab&   G = D.grid;
              if (G.rows.empty() || fNE == 0) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              const size_t nrow = G.C.n;
              dim3 grid(unsigned((fNE + kBlockE - 1) / kBlockE),
                        unsigned(std::min<size_t>(nrow, 4096)), unsigned(hi - lo + 1));
              D.partial.resize(D.id, size_t(grid.x) * grid.y * grid.z * GK);
              ph_grid_wgrad_kernel<Model, R, GK><<<grid, dim3(kBlockE), 0, D.stream>>>(
                  P, pd_arg(D, chunks, c), D.earth, D.ph, D.phGrid.ptr, fPHPerPoint, G.E.ptr,
                  int(fNE), G.C.ptr, int(nrow), lo, D.wts.ptr, D.partial.ptr, chunks[c].offset);
              OPG_CUDA(cudaGetLastError());
            }
            sum_partials(chunks[c], g);
          }
        }
      }

      void prob_points_prod_height(const Prepared& P, const Chunks* chunks, int npar,
                                   const R* E, const R* cosZ, const uint8_t* nubar,
                                   const int* dist, size_t n, R* out, R* outG,
                                   const R* az = nullptr) override
      {
        if constexpr (!supports_prod_height_v<Model>) { this->no_prod_height(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          if (chunks) {
            if constexpr (!GT::enabled) { this->no_grad(); }
            else {
              check_param_size();
              upload_chunks(*chunks);
            }
          }
          const size_t nd = fDev.size(), chunk = (n + nd - 1) / nd;
          std::vector<size_t> off(nd), cnt(nd);
          for (size_t k = 0; k < nd; k++) {
            off[k] = std::min(n, k * chunk);
            cnt[k] = std::min(n, off[k] + chunk) - off[k];
            Device& D = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
            D.pC.upload(D.id, cosZ + off[k], cnt[k], D.stream);
            D.pNb.upload(D.id, nubar + off[k], cnt[k], D.stream);
            D.pDist.upload(D.id, dist + off[k], cnt[k], D.stream);
            azptr(D, az, off[k], cnt[k]);
            D.pOut.resize(D.id, N * N * cnt[k]);
            if (!chunks) {
              ph_points_kernel<Model, R><<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
                  P, D.earth, D.ph, D.pE.ptr, D.pC.ptr, D.pNb.ptr, D.pDist.ptr, D.pAz.ptr,
                  cnt[k], D.pOut.ptr);
              OPG_CUDA(cudaGetLastError());
              continue;
            }
            if constexpr (GT::enabled) {
              D.pGrad.resize(D.id, size_t(npar) * N * N * cnt[k]);
              for (size_t c = 0; c < chunks->size(); c++) {
                ph_points_grad_kernel<Model, R, GK>
                    <<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
                        P, pd_arg(D, *chunks, c), D.earth, D.ph, D.pE.ptr, D.pC.ptr, D.pNb.ptr,
                        D.pDist.ptr, D.pAz.ptr, cnt[k], (*chunks)[c].offset,
                        (*chunks)[c].count, c == 0, D.pOut.ptr, D.pGrad.ptr);
                OPG_CUDA(cudaGetLastError());
              }
            }
          }
          gather_chunks(off, cnt, n, out, &Device::pOut, N * N);
          if (chunks) gather_chunks(off, cnt, n, outG, &Device::pGrad, size_t(npar) * N * N);
        }
      }

      void weighted_grad_points_prod_height(const Prepared& P, const Chunks& chunks, int npar,
                                            const R* E, const R* cosZ, const uint8_t* nubar,
                                            const int* dist, size_t n, const R* w, R* g,
                                            const R* az = nullptr) override
      {
        if constexpr (!supports_prod_height_grad_v<Model>) { this->no_prod_height(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          for (int p = 0; p < npar; p++) g[p] = 0;
          const size_t nd = fDev.size(), chunk = (n + nd - 1) / nd;
          std::vector<size_t> off(nd), cnt(nd);
          for (size_t k = 0; k < nd; k++) {
            off[k] = std::min(n, k * chunk);
            cnt[k] = std::min(n, off[k] + chunk) - off[k];
            Device& D = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
            D.pC.upload(D.id, cosZ + off[k], cnt[k], D.stream);
            D.pNb.upload(D.id, nubar + off[k], cnt[k], D.stream);
            D.pDist.upload(D.id, dist + off[k], cnt[k], D.stream);
            azptr(D, az, off[k], cnt[k]);
            std::vector<R> loc(N * N * cnt[k]);
            for (int ab = 0; ab < N * N; ab++)
              std::copy(w + ab * n + off[k], w + ab * n + off[k] + cnt[k],
                        loc.begin() + ab * cnt[k]);
            D.wts.upload(D.id, loc.data(), loc.size(), D.stream);
            OPG_CUDA(cudaStreamSynchronize(D.stream));
          }
          release_partials();
          if constexpr (supports_prod_height_adjoint_v<Model>)
            if (use_adj(npar)) {
              upload_adj_chunks(chunks);
              for (size_t k = 0; k < nd; k++) {
                Device& D = *fDev[k];
                if (!cnt[k]) continue;
                OPG_CUDA(cudaSetDevice(D.id));
                const unsigned nblk = std::min(blocks_for(cnt[k], kAdjBlockT), 4096u);
                D.partial.resize(D.id, size_t(nblk) * kAdjMaxPar);
                ph_points_wadj_kernel<Model, R, GK><<<nblk, kAdjBlockT, 0, D.stream>>>(
                    P, D.pd.ptr, npar, D.earth, D.ph, D.pE.ptr, D.pC.ptr, D.pNb.ptr,
                    D.pDist.ptr, D.pAz.ptr, cnt[k], D.wts.ptr, D.partial.ptr, D.adjErr.ptr);
                OPG_CUDA(cudaGetLastError());
              }
              sum_adj_partials(npar, g);
              return;
            }
          for (size_t c = 0; c < chunks.size(); c++) {
            for (size_t k = 0; k < nd; k++) {
              Device& D = *fDev[k];
              if (!cnt[k]) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              const unsigned nblk = std::min(blocks_for(cnt[k], 128), 4096u);
              D.partial.resize(D.id, size_t(nblk) * GK);
              ph_points_wgrad_kernel<Model, R, GK><<<nblk, 128, 0, D.stream>>>(
                  P, pd_arg(D, chunks, c), D.earth, D.ph, D.pE.ptr, D.pC.ptr, D.pNb.ptr,
                  D.pDist.ptr, D.pAz.ptr, cnt[k], D.wts.ptr, D.partial.ptr, chunks[c].offset);
              OPG_CUDA(cudaGetLastError());
            }
            sum_partials(chunks[c], g);
          }
        }
      }

      void prob_path_grad(const Prepared& P, const Chunks& chunks, int npar,
                          const R* E, size_t nE, const Segment<R>* path, int nseg,
                          bool nubar, R* outP, R* outG) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          check_param_size();
          upload_chunks(chunks);
          const size_t nd = fDev.size(), chunk = (nE + nd - 1) / nd;
          std::vector<size_t> off(nd), cnt(nd);
          for (size_t k = 0; k < nd; k++) {
            off[k] = std::min(nE, k * chunk);
            cnt[k] = std::min(nE, off[k] + chunk) - off[k];
            Device& D = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
            D.path.upload(D.id, path, size_t(nseg), D.stream);
            D.pOut.resize(D.id, N * N * cnt[k]);
            D.pGrad.resize(D.id, size_t(npar) * N * N * cnt[k]);
            if constexpr (kSepP) {
              path_kernel<Model, R><<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
                  P, D.path.ptr, nseg, D.pE.ptr, cnt[k], nubar, cnt[k], D.pOut.ptr);
              OPG_CUDA(cudaGetLastError());
            }
            for (size_t c = 0; c < chunks.size(); c++) {
              path_grad_kernel<Model, R, GK>
                  <<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
                      P, pd_arg(D, chunks, c), D.path.ptr, nseg, D.pE.ptr, cnt[k], nubar,
                      chunks[c].offset, chunks[c].count, c == 0 && !kSepP, D.pOut.ptr,
                      D.pGrad.ptr);
              OPG_CUDA(cudaGetLastError());
            }
          }
          gather_chunks(off, cnt, nE, outP, &Device::pOut, N * N);
          gather_chunks(off, cnt, nE, outG, &Device::pGrad, size_t(npar) * N * N);
        }
      }

      void calculate_binned_grad(const Prepared& P, const Chunks& chunks, int npar,
                                 Flavor which) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          fNpar            = npar;
          const size_t nEn = fBins.nodesE.size();
          for (auto& Dp : fDev) {
            Device& D = *Dp;
            Slab&   G = D.nodes;
            D.bgslab.rows = D.binned.rows;
            if (D.binned.rows.empty()) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            const size_t nrow = G.C.n, ncb = D.binned.rows.size();
            D.ngrad.resize(D.id, 2 * size_t(npar) * N * N * nrow * nEn);
            D.bgslab.probs.resize(D.id, 2 * size_t(npar) * N * N * ncb * fBins.nEb);
            if (fDev.size() == 1) D.bgslab.host.resize(D.bgslab.probs.n);
            dim3 block(kBlockE);
            dim3 grid(unsigned((nEn + kBlockE - 1) / kBlockE),
                      unsigned(std::min<size_t>(nrow, 65535)), unsigned(hi - lo + 1));
            if constexpr (kSepP) launch_grid(D, G, nEn, P, lo, hi);
            for (size_t c = 0; c < chunks.size(); c++) {
              grid_grad_kernel<Model, R, GK><<<grid, block, 0, D.stream>>>(
                  P, pd_arg(D, chunks, c), D.earth, G.E.ptr, int(nEn), G.C.ptr, int(nrow),
                  lo, npar, chunks[c].offset, chunks[c].count, c == 0 && !kSepP, G.probs.ptr,
                  D.ngrad.ptr);
              OPG_CUDA(cudaGetLastError());
            }
            dim3 rblock(64);
            dim3 rgrid(unsigned((fBins.nEb + 63) / 64), unsigned(std::min<size_t>(ncb, 65535)),
                       unsigned((hi - lo + 1) * N * N));
            reduce_bins_kernel<R, N><<<rgrid, rblock, 0, D.stream>>>(
                G.probs.ptr, nrow, nEn, D.wE.ptr, D.wC.ptr, D.offC.ptr, fBins.nglE,
                fBins.nEb, ncb, lo, D.binned.probs.ptr);
            OPG_CUDA(cudaGetLastError());
            rgrid.z = unsigned((hi - lo + 1) * npar * N * N);
            reduce_bins_kernel<R, N><<<rgrid, rblock, 0, D.stream>>>(
                D.ngrad.ptr, nrow, nEn, D.wE.ptr, D.wC.ptr, D.offC.ptr, fBins.nglE,
                fBins.nEb, ncb, lo, D.bgslab.probs.ptr, npar * N * N);
            OPG_CUDA(cudaGetLastError());
          }
          if (fDev.size() > 1)
            fBinnedGradFull.resize(2 * size_t(npar) * N * N * fBins.nCb * fBins.nEb);
          fBinnedValid     = false;
          fBinnedGradValid = false;
        }
      }

      const R* host_binned_grad() override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          return gather(&Device::bgslab, fBins.nCb, fBins.nEb, fBinnedGradFull,
                        fBinnedGradValid, 2 * size_t(fNpar) * N * N);
        }
      }

      const R* device_binned_grad(int k) override
      {
        if (k < 0 || k >= int(fDev.size())) return nullptr;
        return fDev[k]->bgslab.probs.ptr;
      }

      /// Points are processed in sub-batches whose node scratch stays below
      /// kBnScratch; each point runs the single-point kernels' code on its own
      /// inputs, so results do not depend on the batch. OPG_BN_MAX_POINTS (env)
      /// caps the points per sub-batch further (tests use it to force splits).
      void binned_batch(size_t npts, const Prepared* P, const GradChunk<Model>* G, int nchunk,
                        int npar, const R* dens, const R* zoa, Flavor which, R* out, R* dout,
                        void* stream) override
      {
        if (fDev.size() != 1)
          throw std::logic_error("OscProbGPU: batched bin averages need a propagator on one "
                                 "device");
        if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
        const bool want = nchunk > 0 && npar > 0 && dout != nullptr;
        if (want && !GT::enabled) this->no_grad();
        const int lo = (int(which) & 1) ? 0 : 1;
        const int hi = (int(which) & 2) ? 1 : 0;
        if (hi < lo || npts == 0) return;
        Device&      D  = *fDev[0];
        const int    id = D.id;
        BnBatch&     B  = fBn;
        cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : D.stream;
        OPG_CUDA(cudaSetDevice(id));
        if (!B.ev) {
          OPG_CUDA(cudaEventCreateWithFlags(&B.ev, cudaEventDisableTiming));
          B.dev = id;
        }
        // the pinned staging of the previous call must have been consumed
        OPG_CUDA(cudaEventSynchronize(B.ev));
        const size_t nl = size_t(D.earth.nlayers);
        ensure(B.hP, npts);
        std::copy(P, P + npts, B.hP.ptr);
        if constexpr (GT::enabled)
          if (want) {
            ensure(B.hG, npts * size_t(nchunk));
            for (size_t i = 0; i < npts * size_t(nchunk); i++) B.hG.ptr[i] = G[i].P;
          }
        if (dens) {
          ensure(B.hDens, npts * nl);
          ensure(B.hZoa, npts * nl);
          std::copy(dens, dens + npts * nl, B.hDens.ptr);
          std::copy(zoa, zoa + npts * nl, B.hZoa.ptr);
        }
        const size_t nEn = fBins.nodesE.size(), nrow = D.nodes.C.n, ncb = D.binned.rows.size();
        const size_t nEb = fBins.nEb, nch = size_t(N) * N, nq = want ? size_t(npar) * nch : 0;
        const int    nzP = (hi - lo + 1) * int(nch), nzG = (hi - lo + 1) * int(nq);
        const size_t per_pt = 2 * (nch + nq) * nrow * nEn * sizeof(R);
        size_t       mp = std::max<size_t>(1, std::min(npts, kBnScratch / per_pt));
        mp = std::max<size_t>(1, std::min<size_t>(mp, 65535 / size_t(std::max(nzP, nzG))));
        if (const char* cap = std::getenv("OPG_BN_MAX_POINTS"))
          if (const long c = std::atol(cap); c > 0) mp = std::min(mp, size_t(c));
        ensure(B.P, id, mp);
        ensure(B.node, id, mp * 2 * nch * nrow * nEn);
        if (want) {
          ensure(B.G, id, mp * size_t(nchunk));
          ensure(B.ngrad, id, mp * 2 * nq * nrow * nEn);
        }
        if (dens) {
          ensure(B.dens, id, mp * nl);
          ensure(B.zoa, id, mp * nl);
        }
        for (size_t p0 = 0; p0 < npts; p0 += mp) {
          const size_t n = std::min(mp, npts - p0);
          OPG_CUDA(cudaMemcpyAsync(B.P.ptr, B.hP.ptr + p0, n * sizeof(Prepared),
                                   cudaMemcpyHostToDevice, st));
          if constexpr (GT::enabled)
            if (want)
              OPG_CUDA(cudaMemcpyAsync(B.G.ptr, B.hG.ptr + p0 * size_t(nchunk),
                                       n * size_t(nchunk) * sizeof(*B.G.ptr),
                                       cudaMemcpyHostToDevice, st));
          if (dens) {
            OPG_CUDA(cudaMemcpyAsync(B.dens.ptr, B.hDens.ptr + p0 * nl, n * nl * sizeof(R),
                                     cudaMemcpyHostToDevice, st));
            OPG_CUDA(cudaMemcpyAsync(B.zoa.ptr, B.hZoa.ptr + p0 * nl, n * nl * sizeof(R),
                                     cudaMemcpyHostToDevice, st));
          }
          const R* dd = dens ? B.dens.ptr : nullptr;
          const R* dz = dens ? B.zoa.ptr : nullptr;
          dim3     block(kBlockE);
          dim3     grid(unsigned((n * nEn + kBlockE - 1) / kBlockE),
                        unsigned(std::min<size_t>(nrow, 65535)), unsigned(hi - lo + 1));
          if (!want || kSepP) {
            grid_batch_kernel<Model, R><<<grid, block, 0, st>>>(
                B.P.ptr, D.earth, dd, dz, D.nodes.E.ptr, int(nEn), D.nodes.C.ptr, int(nrow), lo,
                n, B.node.ptr);
            OPG_CUDA(cudaGetLastError());
          }
          if constexpr (GT::enabled)
            if (want)
              for (int c = 0; c < nchunk; c++) {
                grid_grad_batch_kernel<Model, R, GK><<<grid, block, 0, st>>>(
                    B.P.ptr, B.G.ptr, nchunk, c, D.earth, dd, dz, D.nodes.E.ptr, int(nEn),
                    D.nodes.C.ptr, int(nrow), lo, npar, G[c].offset, G[c].count,
                    c == 0 && !kSepP, n, B.node.ptr, B.ngrad.ptr);
                OPG_CUDA(cudaGetLastError());
              }
          dim3 rgrid(unsigned((nEb + 63) / 64), unsigned(std::min<size_t>(ncb, 65535)),
                     unsigned(n * size_t(nzP)));
          reduce_bins_batch_kernel<R><<<rgrid, 64, 0, st>>>(
              B.node.ptr, nrow, nEn, D.wE.ptr, D.wC.ptr, D.offC.ptr, fBins.nglE, nEb, ncb, lo,
              int(nch), nzP, out + p0 * 2 * nch * ncb * nEb);
          OPG_CUDA(cudaGetLastError());
          if (want) {
            rgrid.z = unsigned(n * size_t(nzG));
            reduce_bins_batch_kernel<R><<<rgrid, 64, 0, st>>>(
                B.ngrad.ptr, nrow, nEn, D.wE.ptr, D.wC.ptr, D.offC.ptr, fBins.nglE, nEb, ncb,
                lo, int(nq), nzG, dout + p0 * 2 * nq * ncb * nEb);
            OPG_CUDA(cudaGetLastError());
          }
        }
        OPG_CUDA(cudaEventRecord(B.ev, st));
      }

      void weighted_grad_binned(const Prepared& P, const Chunks& chunks, int npar,
                                Flavor which, const R* w, R* g) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          for (int p = 0; p < npar; p++) g[p] = 0;
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          const size_t nd = fDev.size(), nEn = fBins.nodesE.size();
          const size_t nCb = fBins.nCb, nEb = fBins.nEb;
          // bin weights of each device's C bins, [2][N][N][ncb][nEb]
          for (size_t k = 0; k < nd; k++) {
            Device& D = *fDev[k];
            if (D.binned.rows.empty()) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            const size_t ncb = D.binned.rows.size();
            std::vector<R> wl(2 * N * N * ncb * nEb);
            for (size_t ch = 0; ch < size_t(2 * N * N); ch++)
              for (size_t r = 0; r < ncb; r++)
                std::copy(w + (ch * nCb + D.binned.rows[r]) * nEb,
                          w + (ch * nCb + D.binned.rows[r] + 1) * nEb,
                          wl.begin() + (ch * ncb + r) * nEb);
            D.wts.upload(D.id, wl.data(), wl.size(), D.stream);
            OPG_CUDA(cudaStreamSynchronize(D.stream));
          }
          std::vector<const R*> wp(nd);
          for (size_t k = 0; k < nd; k++) wp[k] = fDev[k]->wts.ptr;
          run_binned_wgrad(P, chunks, lo, hi, wp, g);
        }
      }

      void weighted_grad_binned_device(const Prepared& P, const Chunks& chunks,
                                       int npar, Flavor which,
                                       const std::vector<const R*>& w, R* g) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          if (w.size() != fDev.size())
            throw std::invalid_argument("weighted_gradient_binned_device: need one "
                                        "weight pointer per device");
          check_param_size();
          upload_chunks(chunks);
          for (int p = 0; p < npar; p++) g[p] = 0;
          const int lo = (int(which) & 1) ? 0 : 1;
          const int hi = (int(which) & 2) ? 1 : 0;
          if (hi < lo) return;
          run_binned_wgrad(P, chunks, lo, hi, w, g);
        }
      }

      /// Weighted binned gradient with bin weights w[k] (device k, layout of
      /// device_binned(k)).
      void run_binned_wgrad(const Prepared& P, const Chunks& chunks, int lo, int hi,
                            const std::vector<const R*>& w, R* g)
      {
        if constexpr (GT::enabled) {
          const size_t nd = fDev.size(), nEn = fBins.nodesE.size(), nEb = fBins.nEb;
          // local C bin of each local node row
          for (size_t k = 0; k < nd; k++) {
            Device& D = *fDev[k];
            if (D.binned.rows.empty()) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            std::vector<int> bor;
            for (size_t r = 0; r < D.binned.rows.size(); r++) {
              const size_t icb = D.binned.rows[r];
              for (size_t rc = fBins.offC[icb]; rc < fBins.offC[icb + 1]; rc++)
                bor.push_back(int(r));
            }
            D.binOfRow.upload(D.id, bor.data(), bor.size(), D.stream);
          }
          const int npar = chunks.empty() ? 0 : chunks.back().offset + chunks.back().count;
          release_partials();  // no stale sums from an earlier call
          if constexpr (has_adjoint_v<Model>)
            if (use_adj(npar)) {
              upload_adj_chunks(chunks);
              for (size_t k = 0; k < nd; k++) {
                Device& D = *fDev[k];
                if (D.binned.rows.empty() || nEn == 0) continue;
                OPG_CUDA(cudaSetDevice(D.id));
                const size_t nrow = D.nodes.C.n;
                dim3 grid(unsigned((nEn + kAdjBlockT - 1) / kAdjBlockT),
                          unsigned(std::min<size_t>(nrow, 4096)), unsigned(hi - lo + 1));
                const size_t nblk = size_t(grid.x) * grid.y * grid.z;
                D.partial.resize(D.id, nblk * kAdjMaxPar);
                nodes_wadj_kernel<Model, R, GK><<<grid, dim3(kAdjBlockT), 0, D.stream>>>(
                    P, D.pd.ptr, npar, D.earth, D.nodes.E.ptr, int(nEn), D.nodes.C.ptr,
                    int(nrow), D.wE.ptr, D.wC.ptr, D.binOfRow.ptr, fBins.nglE,
                    int(D.binned.rows.size()), int(nEb), lo, w[k], D.partial.ptr,
                    D.adjErr.ptr);
                OPG_CUDA(cudaGetLastError());
              }
              sum_adj_partials(npar, g);
              return;
            }
          for (size_t c = 0; c < chunks.size(); c++) {
            for (size_t k = 0; k < nd; k++) {
              Device& D = *fDev[k];
              if (D.binned.rows.empty() || nEn == 0) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              const size_t nrow = D.nodes.C.n;
              dim3 grid(unsigned((nEn + kBlockE - 1) / kBlockE),
                        unsigned(std::min<size_t>(nrow, 4096)), unsigned(hi - lo + 1));
              const size_t nblk = size_t(grid.x) * grid.y * grid.z;
              D.partial.resize(D.id, nblk * GK);
              nodes_wgrad_kernel<Model, R, GK><<<grid, dim3(kBlockE), 0, D.stream>>>(
                  P, pd_arg(D, chunks, c), D.earth, D.nodes.E.ptr, int(nEn),
                  D.nodes.C.ptr, int(nrow), D.wE.ptr, D.wC.ptr, D.binOfRow.ptr,
                  fBins.nglE, int(D.binned.rows.size()), int(nEb), lo, w[k],
                  D.partial.ptr);
              OPG_CUDA(cudaGetLastError());
            }
            sum_partials(chunks[c], g);
          }
        }
      }

      void weighted_grad_points_binned(const Prepared& P, const Chunks& chunks,
                                       int npar, const R* E, const R* cosZ,
                                       const uint8_t* nubar, size_t n, const R* w,
                                       const int* bin, int nbins, R* G,
                                       const R* extra = nullptr, const R* az = nullptr) override
      {
        if constexpr (!GT::enabled) { this->no_grad(); }
        else {
          if (!fHaveEarth) throw std::logic_error("CudaEngine: earth not set");
          check_param_size();
          upload_chunks(chunks);
          std::fill(G, G + size_t(nbins) * npar, R(0));
          if (nbins <= 0) return;
          const size_t nd = fDev.size(), chunk = (n + nd - 1) / nd;
          std::vector<size_t> off(nd), cnt(nd);
          for (size_t k = 0; k < nd; k++) {
            off[k] = std::min(n, k * chunk);
            cnt[k] = std::min(n, off[k] + chunk) - off[k];
            Device& D = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.pE.upload(D.id, E + off[k], cnt[k], D.stream);
            D.pC.upload(D.id, cosZ + off[k], cnt[k], D.stream);
            D.pNb.upload(D.id, nubar + off[k], cnt[k], D.stream);
            xptr(D, extra, off[k], cnt[k], n);
            azptr(D, az, off[k], cnt[k]);
            std::vector<R> loc(N * N * cnt[k]);
            for (int ab = 0; ab < N * N; ab++)
              std::copy(w + ab * n + off[k], w + ab * n + off[k] + cnt[k],
                        loc.begin() + ab * cnt[k]);
            D.wts.upload(D.id, loc.data(), loc.size(), D.stream);
            // local bins (out of range -> -1) and events grouped by bin
            std::vector<int> lb(cnt[k]), start(size_t(nbins) + 1, 0), perm;
            for (size_t i = 0; i < cnt[k]; i++) {
              const int b = bin[off[k] + i];
              lb[i]       = (b >= 0 && b < nbins) ? b : -1;
              if (lb[i] >= 0) start[size_t(lb[i]) + 1]++;
            }
            for (int b = 0; b < nbins; b++) start[b + 1] += start[b];
            perm.resize(size_t(start[nbins]));
            std::vector<int> fill(start.begin(), start.end() - 1);
            for (size_t i = 0; i < cnt[k]; i++)
              if (lb[i] >= 0) perm[size_t(fill[lb[i]]++)] = int(i);
            D.pBin.upload(D.id, lb.data(), lb.size(), D.stream);
            D.binStart.upload(D.id, start.data(), start.size(), D.stream);
            D.binPerm.upload(D.id, perm.data(), perm.size(), D.stream);
            D.contrib.resize(D.id, cnt[k] * GK);
            OPG_CUDA(cudaStreamSynchronize(D.stream));
          }
          release_partials();  // no stale sums from an earlier call
          if constexpr (has_adjoint_v<Model>)
            if (use_adj(npar)) {
              upload_adj_chunks(chunks);
              for (size_t k = 0; k < nd; k++) {
                Device& D = *fDev[k];
                if (!cnt[k]) continue;
                OPG_CUDA(cudaSetDevice(D.id));
                D.contrib.resize(D.id, cnt[k] * size_t(npar));
                points_adj_contrib_kernel<Model, R, GK>
                    <<<blocks_for(cnt[k], kAdjBlockT), kAdjBlockT, 0, D.stream>>>(
                        P, D.pd.ptr, npar, D.earth, D.pE.ptr, D.pC.ptr, D.pNb.ptr, D.pX.ptr, D.pAz.ptr,
                        D.pBin.ptr, cnt[k], D.wts.ptr, D.contrib.ptr, D.adjErr.ptr);
                OPG_CUDA(cudaGetLastError());
                D.partial.resize(D.id, size_t(nbins) * kAdjMaxPar);
                if (D.binPerm.n)
                  bin_sum_adj_kernel<R><<<unsigned(nbins), kAdjBlockT, 0, D.stream>>>(
                      D.contrib.ptr, npar, D.binPerm.ptr, D.binStart.ptr, D.partial.ptr);
                else
                  OPG_CUDA(cudaMemsetAsync(D.partial.ptr, 0, D.partial.n * sizeof(R),
                                           D.stream));
                OPG_CUDA(cudaGetLastError());
              }
              for (size_t k = 0; k < nd; k++) {  // fixed order
                Device& D = *fDev[k];
                if (!cnt[k]) continue;
                OPG_CUDA(cudaSetDevice(D.id));
                D.partialHost.resize(D.partial.n);
                OPG_CUDA(cudaMemcpyAsync(D.partialHost.data(), D.partial.ptr,
                                         D.partial.n * sizeof(R), cudaMemcpyDeviceToHost,
                                         D.stream));
                OPG_CUDA(cudaStreamSynchronize(D.stream));
                for (int b = 0; b < nbins; b++)
                  for (int p = 0; p < npar; p++)
                    G[size_t(b) * npar + p] += D.partialHost[size_t(b) * kAdjMaxPar + p];
                D.partial.release();
              }
              check_adj_err();
              return;
            }
          for (size_t c = 0; c < chunks.size(); c++) {
            for (size_t k = 0; k < nd; k++) {
              Device& D = *fDev[k];
              if (!cnt[k]) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              points_contrib_kernel<Model, R, GK>
                  <<<blocks_for(cnt[k], 128), 128, 0, D.stream>>>(
                      P, pd_arg(D, chunks, c), D.earth, D.pE.ptr, D.pC.ptr, D.pNb.ptr,
                      D.pX.ptr, D.pAz.ptr, D.pBin.ptr, cnt[k], D.wts.ptr, D.contrib.ptr);
              OPG_CUDA(cudaGetLastError());
              D.partial.resize(D.id, size_t(nbins) * GK);
              if (D.binPerm.n)
                bin_sum_kernel<R, GK><<<unsigned(nbins), 128, 0, D.stream>>>(
                    D.contrib.ptr, D.binPerm.ptr, D.binStart.ptr, D.partial.ptr);
              else
                OPG_CUDA(cudaMemsetAsync(D.partial.ptr, 0, D.partial.n * sizeof(R),
                                         D.stream));
              OPG_CUDA(cudaGetLastError());
            }
            // add device partials in a fixed order
            const auto& ch = chunks[c];
            for (size_t k = 0; k < nd; k++) {
              Device& D = *fDev[k];
              if (!cnt[k]) continue;
              OPG_CUDA(cudaSetDevice(D.id));
              D.partialHost.resize(D.partial.n);
              OPG_CUDA(cudaMemcpyAsync(D.partialHost.data(), D.partial.ptr,
                                       D.partial.n * sizeof(R), cudaMemcpyDeviceToHost,
                                       D.stream));
              OPG_CUDA(cudaStreamSynchronize(D.stream));
              for (int b = 0; b < nbins; b++)
                for (int kk = 0; kk < ch.count; kk++)
                  G[size_t(b) * npar + ch.offset + kk] += D.partialHost[size_t(b) * GK + kk];
              D.partial.release();  // sum_partials adds every device with partial.n != 0
            }
          }
        }
      }

      //.......................................................................
      // Analytic bin averages
      //.......................................................................
      bool analytic_subbins(const Prepared& P, const Chunks* chunks, int npar,
                            const Mat<N, R>& A, const Mat<N, R>* dA,
                            const AnalyticSubBin* sub, size_t ns, const Segment<R>* path,
                            int nseg, bool nubar, double fast_begin, double fast_end,
                            unsigned rows, const double* uc, const int* cell_start,
                            size_t ncell, R* sp, R* sg) override
      {
        if constexpr (!has_analytic_avg<Model>::value || !std::is_same<R, double>::value) {
          return false;
        }
        else {
          if (chunks && !GT::enabled) this->no_grad();
          const bool   want_grad = chunks != nullptr;
          const size_t nd = fDev.size(), per = (ns + nd - 1) / nd, nch = size_t(N) * N;
          const size_t ng = want_grad ? size_t(npar) * nch : 0;
          std::vector<int> coff, ccnt;
          if constexpr (GT::enabled)
            if (want_grad) {
              fPDHost.resize(chunks->size());
              for (size_t c = 0; c < chunks->size(); c++) {
                fPDHost[c] = (*chunks)[c].P;
                coff.push_back((*chunks)[c].offset);
                ccnt.push_back((*chunks)[c].count);
              }
            }
          // one segment: whole cells per device
          const bool          cells = nseg == 1 && ncell > 0;
          // Fused kernels: one thread per cell. A sandwiched model's
          // single calls (all final flavours, dIni/dFin terms) are faster on
          // the general path unless cells are shared (V100: 0.72 vs 0.9 ms
          // for ~500 sub-bins with 16 gradients); its batches stay fused.
          const bool          fused = cells && (!has_avg_sandwich<Model>::value || ncell < ns);
          const size_t        kper  = cells ? (ncell + nd - 1) / nd : 0;
          std::vector<size_t> off(nd), cnt(nd), c0(nd), c1(nd);
          for (size_t k = 0; k < nd; k++) {
            if (cells) {
              c0[k]  = std::min(ncell, k * kper);
              c1[k]  = std::min(ncell, c0[k] + kper);
              off[k] = size_t(cell_start[c0[k]]);
              cnt[k] = size_t(cell_start[c1[k]]) - off[k];
            }
            else {
              off[k] = std::min(ns, k * per);
              cnt[k] = std::min(ns, off[k] + per) - off[k];
            }
          }
          for (size_t k = 0; k < nd; k++) {
            Device& D  = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            D.anSub.upload(D.id, sub + off[k], cnt[k], D.stream);
            D.path.upload(D.id, path, size_t(nseg), D.stream);
            if (fused) {
              std::vector<R>   lu;
              std::vector<int> lcs;
              if (cells) {
                for (size_t c = c0[k]; c < c1[k]; c++) lu.push_back(R(uc[c]));
                for (size_t c = c0[k]; c <= c1[k]; c++) lcs.push_back(cell_start[c] - int(off[k]));
              }
              else {
                for (size_t i = 0; i < cnt[k]; i++) {
                  lu.push_back(R(sub[off[k] + i].u0));
                  lcs.push_back(int(i));
                }
                lcs.push_back(int(cnt[k]));
              }
              D.anUc.upload(D.id, lu.data(), lu.size(), D.stream);
              D.anCs.upload(D.id, lcs.data(), lcs.size(), D.stream);
              const GradPrepared<Model, GK>* g  = nullptr;
              const int*                     go = nullptr;
              const int*                     gc = nullptr;
              const Mat<N, R>*               da = nullptr;
              R*                             sgd = nullptr;
              int                            nchunk = 0;
              if constexpr (GT::enabled)
                if (want_grad) {
                  nchunk = int(coff.size());
                  D.anDA.upload(D.id, dA, size_t(npar), D.stream);
                  D.anG.upload(D.id, fPDHost.data(), fPDHost.size(), D.stream);
                  D.anOff.upload(D.id, coff.data(), coff.size(), D.stream);
                  D.anCnt.upload(D.id, ccnt.data(), ccnt.size(), D.stream);
                  D.pGrad.resize(D.id, cnt[k] * ng);
                  g   = D.anG.ptr;
                  go  = D.anOff.ptr;
                  gc  = D.anCnt.ptr;
                  da  = D.anDA.ptr;
                  sgd = D.pGrad.ptr;
                }
              D.pOut.resize(D.id, cnt[k] * nch);
              analytic_fused_kernel<Model, R, GK><<<blocks_for(lu.size(), 64), 64, 0, D.stream>>>(
                  P, A, g, go, gc, nchunk, da, npar, D.anSub.ptr, D.anUc.ptr, D.anCs.ptr,
                  lu.size(), D.path.ptr, nubar, R(fast_begin), R(fast_end), rows, D.pOut.ptr,
                  sgd);
              OPG_CUDA(cudaGetLastError());
              continue;
            }
            D.anSeg.resize(D.id, cnt[k] * size_t(nseg));
            D.anKs.resize(D.id, cnt[k]);
            D.pOut.resize(D.id, cnt[k] * nch);
            analytic_value_kernel<Model, R><<<blocks_for(cnt[k], 64), 64, 0, D.stream>>>(
                P, A, D.anSub.ptr, cnt[k], D.path.ptr, nseg, nubar, R(fast_begin),
                R(fast_end), want_grad, D.pOut.ptr, D.anSeg.ptr, D.anKs.ptr);
            OPG_CUDA(cudaGetLastError());
            if constexpr (GT::enabled)
              if (want_grad) {
                const int nchunk = int(chunks->size());
                D.anDA.upload(D.id, dA, size_t(npar), D.stream);
                D.anG.upload(D.id, fPDHost.data(), fPDHost.size(), D.stream);
                D.anOff.upload(D.id, coff.data(), coff.size(), D.stream);
                D.anCnt.upload(D.id, ccnt.data(), ccnt.size(), D.stream);
                D.pGrad.resize(D.id, cnt[k] * ng);
                analytic_grad_kernel<Model, R, GK>
                    <<<blocks_for(cnt[k] * size_t(nchunk), 64), 64, 0, D.stream>>>(
                        D.anG.ptr, D.anOff.ptr, D.anCnt.ptr, nchunk, D.anDA.ptr, D.anSub.ptr,
                        cnt[k], D.path.ptr, nseg, nubar, D.anSeg.ptr, D.anKs.ptr, npar,
                        D.pGrad.ptr);
                OPG_CUDA(cudaGetLastError());
              }
          }
          for (size_t k = 0; k < nd; k++) {
            Device& D = *fDev[k];
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(D.id));
            OPG_CUDA(cudaMemcpyAsync(sp + off[k] * nch, D.pOut.ptr, cnt[k] * nch * sizeof(R),
                                     cudaMemcpyDeviceToHost, D.stream));
            if (want_grad)
              OPG_CUDA(cudaMemcpyAsync(sg + off[k] * ng, D.pGrad.ptr,
                                       cnt[k] * ng * sizeof(R), cudaMemcpyDeviceToHost,
                                       D.stream));
          }
          for (size_t k = 0; k < nd; k++) {
            if (!cnt[k]) continue;
            OPG_CUDA(cudaSetDevice(fDev[k]->id));
            OPG_CUDA(cudaStreamSynchronize(fDev[k]->stream));
          }
          return true;
        }
      }

      //.......................................................................
      // Batched analytic averages
      //.......................................................................
      struct AnBatch {
          int                                           dev = 0;  ///< index into fDev
          size_t                                        ns = 0, nbins = 0, scratch = 0;
          int                                           nseg = 0;
          unsigned                                      rows = 0;  ///< initial flavours
          DevBuf<AnalyticSubBin>                        sub;
          DevBuf<Segment<R>>                            path;
          DevBuf<int>                                   binStart, binIdx;
          DevBuf<R>                                     w, invw;
          DevBuf<Prepared>                              P;
          DevBuf<Mat<N, R>>                             A, dA;
          DevBuf<typename grad_traits<Model>::Prepared> G;
          DevBuf<int>                                   off, cnt;
          DevBuf<analytic::SegData<N, R>>               seg;
          DevBuf<analytic::KStateOf<Model>>                ks;
          DevBuf<R>                                     sp, sg, out, dout;
          DevBuf<R>                                     subw, wts, gs, gout;
          size_t                                        ncell = 0;
          DevBuf<R>                                     cuc;  ///< cell centres
          DevBuf<int>                                   ccs;  ///< cell starts
          PinnedBuf<Prepared>                           hP;
          PinnedBuf<Mat<N, R>>                          hA, hdA;
          PinnedBuf<typename grad_traits<Model>::Prepared> hG;
          cudaEvent_t                                   ev = nullptr;  ///< staging in use
          ~AnBatch()
          {
            if (ev) cudaEventDestroy(ev);
          }
      };

      /// Grow-only device allocation.
      template <class T> static void ensure(DevBuf<T>& b, int id, size_t n)
      {
        if (b.n < n || b.dev != id || !b.ptr) b.resize(id, n);
      }
      template <class T> static void ensure(PinnedBuf<T>& b, size_t n)
      {
        if (b.n < n || !b.ptr) b.resize(n);
      }

      std::shared_ptr<void> analytic_batch_create(int di, const std::vector<AnalyticSubBin>& sub,
                                                  size_t nbins, const std::vector<Segment<R>>& path,
                                                  size_t scratch, unsigned rows,
                                                  const std::vector<double>& uc,
                                                  const std::vector<int>& cell_start) override
      {
        if constexpr (!has_analytic_avg<Model>::value || !std::is_same<R, double>::value) {
          return nullptr;
        }
        else {
          auto    B = std::make_shared<AnBatch>();
          Device& D = *fDev.at(size_t(di));
          B->dev     = di;
          B->ns      = sub.size();
          B->nbins   = nbins;
          B->nseg    = int(path.size());
          B->rows    = rows;
          B->scratch = scratch;
          // per-bin lists of sub-bins (list order) and weights, as the host
          std::vector<int>    start(nbins + 1, 0), idx(sub.size());
          std::vector<double> wsum(nbins, 0.0);
          std::vector<R>      w(sub.size()), invw(nbins);
          for (const auto& s : sub) start[size_t(s.bin) + 1]++;
          for (size_t b = 0; b < nbins; b++) start[b + 1] += start[b];
          std::vector<int> fill(start.begin(), start.end() - 1);
          for (size_t i = 0; i < sub.size(); i++) {
            idx[size_t(fill[size_t(sub[i].bin)]++)] = int(i);
            wsum[size_t(sub[i].bin)] += sub[i].weight;
            w[i] = R(sub[i].weight);
          }
          for (size_t b = 0; b < nbins; b++) invw[b] = wsum[b] > 0 ? R(1 / wsum[b]) : R(1);
          OPG_CUDA(cudaSetDevice(D.id));
          B->sub.upload(D.id, sub.data(), sub.size(), D.stream);
          B->path.upload(D.id, path.data(), path.size(), D.stream);
          B->binStart.upload(D.id, start.data(), start.size(), D.stream);
          B->binIdx.upload(D.id, idx.data(), idx.size(), D.stream);
          B->w.upload(D.id, w.data(), w.size(), D.stream);
          B->invw.upload(D.id, invw.data(), invw.size(), D.stream);
          std::vector<R> subw(sub.size());
          for (size_t i = 0; i < sub.size(); i++) subw[i] = w[i] * invw[size_t(sub[i].bin)];
          B->subw.upload(D.id, subw.data(), subw.size(), D.stream);
          // cells (one segment; else unused)
          std::vector<R>   cu(uc.begin(), uc.end());
          std::vector<int> cs(cell_start);
          if (cu.empty()) {
            for (size_t i = 0; i < sub.size(); i++) {
              cu.push_back(R(sub[i].u0));
              cs.push_back(int(i));
            }
            cs.push_back(int(sub.size()));
          }
          B->ncell = cu.size();
          B->cuc.upload(D.id, cu.data(), cu.size(), D.stream);
          B->ccs.upload(D.id, cs.data(), cs.size(), D.stream);
          OPG_CUDA(cudaEventCreateWithFlags(&B->ev, cudaEventDisableTiming));
          OPG_CUDA(cudaStreamSynchronize(D.stream));
          return B;
        }
      }

      void analytic_batch_run(void* state, bool nubar, double fast_begin, double fast_end,
                              size_t npts, const Prepared* P, const Mat<N, R>* A,
                              const GradChunk<Model>* G, int nchunk, const Mat<N, R>* dA, int npar,
                              R* out, R* dout, void* stream, bool device_out) override
      {
        if constexpr (!has_analytic_avg<Model>::value || !std::is_same<R, double>::value) {
          EngineBase<Model>::analytic_batch_run(state, nubar, fast_begin, fast_end, npts, P, A,
                                                G, nchunk, dA, npar, out, dout, stream,
                                                device_out);
        }
        else {
          AnBatch&     B    = *static_cast<AnBatch*>(state);
          Device&      D    = *fDev.at(size_t(B.dev));
          const int    id   = D.id;
          const bool   want = dout != nullptr && npar > 0;
          if (want && !GT::enabled) this->no_grad();
          cudaStream_t st   = stream ? static_cast<cudaStream_t>(stream) : D.stream;
          const size_t nch = size_t(N) * N, ns = B.ns, nb = B.nbins;
          const size_t nq  = want ? size_t(npar) * nch : 0;
          OPG_CUDA(cudaSetDevice(id));
          // the pinned staging of the previous call must have been consumed
          OPG_CUDA(cudaEventSynchronize(B.ev));
          ensure(B.hP, npts);
          ensure(B.hA, npts);
          std::copy(P, P + npts, B.hP.ptr);
          std::copy(A, A + npts, B.hA.ptr);
          std::vector<int> coff, ccnt;
          if constexpr (GT::enabled)
            if (want) {
              ensure(B.hG, npts * size_t(nchunk));
              ensure(B.hdA, npts * size_t(npar));
              for (size_t i = 0; i < npts * size_t(nchunk); i++) B.hG.ptr[i] = G[i].P;
              std::copy(dA, dA + npts * size_t(npar), B.hdA.ptr);
              for (int c = 0; c < nchunk; c++) {
                coff.push_back(G[c].offset);
                ccnt.push_back(G[c].count);
              }
              B.off.upload(id, coff.data(), coff.size(), st);
              B.cnt.upload(id, ccnt.data(), ccnt.size(), st);
            }
          // points per chunk from the scratch budget
          // (one-segment paths: fused kernel, no per-segment / K scratch)
          const bool   fused = B.nseg == 1;
          const size_t per_pt =
              ns * ((fused ? 0
                           : size_t(B.nseg) * sizeof(analytic::SegData<N, R>) +
                                 sizeof(analytic::KStateOf<Model>)) +
                    (nch + nq) * sizeof(R));
          const size_t mp = std::max<size_t>(1, std::min(npts, B.scratch / std::max<size_t>(per_pt, 1)));
          ensure(B.P, id, mp);
          ensure(B.A, id, mp);
          if (!fused) {
            ensure(B.seg, id, mp * ns * size_t(B.nseg));
            ensure(B.ks, id, mp * ns);
          }
          ensure(B.sp, id, mp * ns * nch);
          if (want) {
            ensure(B.G, id, mp * size_t(nchunk));
            ensure(B.dA, id, mp * size_t(npar));
            ensure(B.sg, id, mp * ns * nq);
          }
          R* o = out;
          R* d = dout;
          if (!device_out) {
            ensure(B.out, id, npts * nch * nb);
            o = B.out.ptr;
            if (want) {
              ensure(B.dout, id, npts * nq * nb);
              d = B.dout.ptr;
            }
          }
          for (size_t p0 = 0; p0 < npts; p0 += mp) {
            const size_t n = std::min(mp, npts - p0);
            OPG_CUDA(cudaMemcpyAsync(B.P.ptr, B.hP.ptr + p0, n * sizeof(Prepared),
                                     cudaMemcpyHostToDevice, st));
            OPG_CUDA(cudaMemcpyAsync(B.A.ptr, B.hA.ptr + p0, n * sizeof(Mat<N, R>),
                                     cudaMemcpyHostToDevice, st));
            if constexpr (GT::enabled)
              if (want) {
                OPG_CUDA(cudaMemcpyAsync(B.G.ptr, B.hG.ptr + p0 * size_t(nchunk),
                                         n * size_t(nchunk) * sizeof(*B.G.ptr),
                                         cudaMemcpyHostToDevice, st));
                OPG_CUDA(cudaMemcpyAsync(B.dA.ptr, B.hdA.ptr + p0 * size_t(npar),
                                         n * size_t(npar) * sizeof(Mat<N, R>),
                                         cudaMemcpyHostToDevice, st));
              }
            if (fused) {
              const GradPrepared<Model, GK>* g = nullptr;
              if constexpr (GT::enabled) g = B.G.ptr;
              analytic_batch_fused_kernel<Model, R, GK>
                  <<<blocks_for(n * B.ncell, 64), 64, 0, st>>>(
                      B.P.ptr, B.A.ptr, g, B.off.ptr, B.cnt.ptr, want ? nchunk : 0, B.dA.ptr,
                      npar, B.sub.ptr, ns, B.cuc.ptr, B.ccs.ptr, B.ncell, n, B.path.ptr, nubar,
                      R(fast_begin), R(fast_end), B.rows, B.sp.ptr, want ? B.sg.ptr : nullptr);
              OPG_CUDA(cudaGetLastError());
            }
            else {
              analytic_batch_value_kernel<Model, R><<<blocks_for(n * ns, 64), 64, 0, st>>>(
                  B.P.ptr, B.A.ptr, B.sub.ptr, ns, n, B.path.ptr, B.nseg, nubar, R(fast_begin),
                  R(fast_end), want, B.sp.ptr, B.seg.ptr, B.ks.ptr);
              OPG_CUDA(cudaGetLastError());
              if constexpr (GT::enabled)
                if (want) {
                  analytic_batch_grad_kernel<Model, R, GK>
                      <<<blocks_for(n * ns * size_t(nchunk), 64), 64, 0, st>>>(
                          B.G.ptr, B.off.ptr, B.cnt.ptr, nchunk, B.dA.ptr, npar, B.sub.ptr, ns,
                          n, B.path.ptr, B.nseg, nubar, B.seg.ptr, B.ks.ptr, B.sg.ptr);
                  OPG_CUDA(cudaGetLastError());
                }
            }
            analytic_batch_reduce_kernel<R><<<blocks_for(n * nch * nb, 128), 128, 0, st>>>(
                B.sp.ptr, ns, nch, B.binStart.ptr, B.binIdx.ptr, B.w.ptr, B.invw.ptr, nb, n, N,
                B.rows, o + p0 * nch * nb);
            OPG_CUDA(cudaGetLastError());
            if (want) {
              analytic_batch_reduce_kernel<R><<<blocks_for(n * nq * nb, 128), 128, 0, st>>>(
                  B.sg.ptr, ns, nq, B.binStart.ptr, B.binIdx.ptr, B.w.ptr, B.invw.ptr, nb, n, N,
                  B.rows, d + p0 * nq * nb);
              OPG_CUDA(cudaGetLastError());
            }
          }
          OPG_CUDA(cudaEventRecord(B.ev, st));
          if (!device_out) {
            OPG_CUDA(cudaMemcpyAsync(out, o, npts * nch * nb * sizeof(R), cudaMemcpyDeviceToHost,
                                     st));
            if (want)
              OPG_CUDA(cudaMemcpyAsync(dout, d, npts * nq * nb * sizeof(R),
                                       cudaMemcpyDeviceToHost, st));
            OPG_CUDA(cudaStreamSynchronize(st));
          }
        }
      }

      void analytic_batch_run_weighted(void* state, bool nubar, double fast_begin,
                                       double fast_end, size_t npts, const Prepared* P,
                                       const Mat<N, R>* A, const GradChunk<Model>* G, int nchunk,
                                       const Mat<N, R>* dA, int npar, const R* wts, R* g,
                                       void* stream, bool device_io) override
      {
        if constexpr (!has_analytic_avg<Model>::value || !std::is_same<R, double>::value ||
                      !GT::enabled) {
          EngineBase<Model>::analytic_batch_run_weighted(state, nubar, fast_begin, fast_end, npts,
                                                         P, A, G, nchunk, dA, npar, wts, g,
                                                         stream, device_io);
        }
        else {
          AnBatch&     B  = *static_cast<AnBatch*>(state);
          Device&      D  = *fDev.at(size_t(B.dev));
          const int    id = D.id;
          cudaStream_t st = stream ? static_cast<cudaStream_t>(stream) : D.stream;
          const size_t nch = size_t(N) * N, ns = B.ns, nb = B.nbins, nq = size_t(npar);
          OPG_CUDA(cudaSetDevice(id));
          const R* w  = wts;
          R*       go = g;
          if (!device_io) {
            ensure(B.wts, id, npts * nch * nb);
            OPG_CUDA(cudaMemcpyAsync(B.wts.ptr, wts, npts * nch * nb * sizeof(R),
                                     cudaMemcpyHostToDevice, st));
            w = B.wts.ptr;
            ensure(B.gout, id, npts * nq);
            go = B.gout.ptr;
          }
          if (B.nseg != 1) {
            // general paths: full derivatives, then the contraction
            ensure(B.out, id, npts * nch * nb);
            ensure(B.dout, id, npts * nq * nch * nb);
            analytic_batch_run(state, nubar, fast_begin, fast_end, npts, P, A, G, nchunk, dA,
                               npar, B.out.ptr, B.dout.ptr, st, true);
            analytic_batch_contract_kernel<R><<<blocks_for(npts * nq, 128), 128, 0, st>>>(
                B.dout.ptr, w, nch * nb, nq, npts, go);
            OPG_CUDA(cudaGetLastError());
          }
          else {
            OPG_CUDA(cudaEventSynchronize(B.ev));
            ensure(B.hP, npts);
            ensure(B.hA, npts);
            ensure(B.hG, npts * size_t(nchunk));
            ensure(B.hdA, npts * nq);
            std::copy(P, P + npts, B.hP.ptr);
            std::copy(A, A + npts, B.hA.ptr);
            for (size_t i = 0; i < npts * size_t(nchunk); i++) B.hG.ptr[i] = G[i].P;
            std::copy(dA, dA + npts * nq, B.hdA.ptr);
            std::vector<int> coff, ccnt;
            for (int c = 0; c < nchunk; c++) {
              coff.push_back(G[c].offset);
              ccnt.push_back(G[c].count);
            }
            B.off.upload(id, coff.data(), coff.size(), st);
            B.cnt.upload(id, ccnt.data(), ccnt.size(), st);
            const size_t per_pt = B.ncell * nq * sizeof(R);
            const size_t mp =
                std::max<size_t>(1, std::min(npts, B.scratch / std::max<size_t>(per_pt, 1)));
            ensure(B.P, id, mp);
            ensure(B.A, id, mp);
            ensure(B.G, id, mp * size_t(nchunk));
            ensure(B.dA, id, mp * nq);
            ensure(B.gs, id, mp * B.ncell * nq);
            for (size_t p0 = 0; p0 < npts; p0 += mp) {
              const size_t n = std::min(mp, npts - p0);
              OPG_CUDA(cudaMemcpyAsync(B.P.ptr, B.hP.ptr + p0, n * sizeof(Prepared),
                                       cudaMemcpyHostToDevice, st));
              OPG_CUDA(cudaMemcpyAsync(B.A.ptr, B.hA.ptr + p0, n * sizeof(Mat<N, R>),
                                       cudaMemcpyHostToDevice, st));
              OPG_CUDA(cudaMemcpyAsync(B.G.ptr, B.hG.ptr + p0 * size_t(nchunk),
                                       n * size_t(nchunk) * sizeof(*B.G.ptr),
                                       cudaMemcpyHostToDevice, st));
              OPG_CUDA(cudaMemcpyAsync(B.dA.ptr, B.hdA.ptr + p0 * nq, n * nq * sizeof(Mat<N, R>),
                                       cudaMemcpyHostToDevice, st));
              analytic_batch_weighted_kernel<Model, R, GK>
                  <<<blocks_for(n * B.ncell, 64), 64, 0, st>>>(
                      B.P.ptr, B.A.ptr, B.G.ptr, B.off.ptr, B.cnt.ptr, nchunk, B.dA.ptr, npar,
                      B.sub.ptr, B.subw.ptr, B.cuc.ptr, B.ccs.ptr, B.ncell, n, B.path.ptr, nubar,
                      R(fast_begin), R(fast_end), B.rows, w + p0 * nch * nb, nb, B.gs.ptr);
              OPG_CUDA(cudaGetLastError());
              analytic_batch_wsum_kernel<R><<<blocks_for(n * nq, 128), 128, 0, st>>>(
                  B.gs.ptr, B.ncell, nq, n, go + p0 * nq);
              OPG_CUDA(cudaGetLastError());
            }
            OPG_CUDA(cudaEventRecord(B.ev, st));
          }
          if (!device_io) {
            OPG_CUDA(cudaMemcpyAsync(g, go, npts * nq * sizeof(R), cudaMemcpyDeviceToHost, st));
            OPG_CUDA(cudaStreamSynchronize(st));
          }
        }
      }

    private:
      /// A (E x cosZ-rows) grid resident on one device.
      struct Slab {
          DevBuf<R>           E, C, probs;
          PinnedBuf<R>        host;
          std::vector<size_t> rows;  ///< global row (cosine or bin) indices
      };

      struct Device {
          int                id     = 0;
          cudaStream_t       stream = nullptr;
          DevBuf<R>          radius, density, zoa;
          DevBuf<int>        type;
          DevBuf<double>     brout, brin, blat, blon;  ///< binned Earth geometry
          DevBuf<BinnedGeom> bgeom;                    ///< binned Earth walker constants
          EarthView<R>       earth{};
          Slab               grid;      ///< plain (E, cosZ) grid
          Slab               nodes;     ///< GL node grid (rows = C nodes)
          Slab               binned;    ///< reduced bins (rows = C bins)
          Slab               gslab;     ///< grid gradients (rows as grid)
          Slab               bgslab;    ///< binned gradients (rows as binned)
          DevBuf<R>          ngrad;     ///< node-grid gradients (binned mode)
          DevBuf<int>        binOfRow;  ///< local C bin of each node row
          DevBuf<int>        pBin, binStart, binPerm;  ///< per-bin event lists
          DevBuf<R>          contrib;   ///< per-event weighted contractions
          DevBuf<R>          pX;        ///< per-event extra inputs [x][cnt]
          DevBuf<R>          pAz;       ///< per-event azimuths (binned Earth)
          DevBuf<int>        adjErr;    ///< adjoint path overflow flag
          DevBuf<R>          wts;       ///< weights for weighted gradients
          DevBuf<typename grad_traits<Model>::Prepared> pd;  ///< dual states (GradArg)
          PinnedBuf<R>       wtsHost;   ///< pinned staging for wts
          DevBuf<R>          partial;   ///< per-block partial sums
          std::vector<R>     partialHost;
          DevBuf<R>          pGrad;     ///< one-shot gradient output
          DevBuf<R>          wE, wC;    ///< GL weights (local C bins)
          DevBuf<size_t>     offC;      ///< node offsets of local C bins
          // one-shot buffers
          DevBuf<R>          pE, pC, pOut;
          DevBuf<uint8_t>    pNb;
          DevBuf<Segment<R>> path;
          std::vector<R>     pHost;
          // analytic averages
          DevBuf<AnalyticSubBin>                         anSub;
          DevBuf<analytic::SegData<N, R>>               anSeg;
          DevBuf<analytic::KStateOf<Model>>                anKs;
          DevBuf<Mat<N, R>>                             anDA;
          DevBuf<typename grad_traits<Model>::Prepared> anG;
          DevBuf<int>                                   anOff, anCnt, anCs;
          DevBuf<R>                                     anUc;  ///< cells (one segment)
          // production heights
          DevBuf<int>        phOff, phGrid, pDist;
          DevBuf<double>     phLo, phHi, phProb;
          ProdHeightView<R>  ph{};
      };

      /// Launch the grid kernel on a slab.
      void launch_grid(Device& D, Slab& G, size_t nE, const Prepared& P,
                       int lo, int hi)
      {
        if (G.rows.empty() || nE == 0) return;
        const size_t nrow = G.C.n;
        dim3 block(kBlockE);
        dim3 grid(unsigned((nE + kBlockE - 1) / kBlockE),
                  unsigned(std::min<size_t>(nrow, 65535)), unsigned(hi - lo + 1));
        grid_kernel<Model, R><<<grid, block, 0, D.stream>>>(
            P, D.earth, G.E.ptr, int(nE), G.C.ptr, int(nrow), lo, G.probs.ptr);
        OPG_CUDA(cudaGetLastError());
      }

      /// Copy each device's slab (selected by member pointer) to the host.
      /// With one device the slab's pinned buffer is the result. With several,
      /// rows were dealt round-robin (row r of device k is global row
      /// k + r*nd), so each channel is one strided 2D copy straight into the
      /// pinned full array full[2*N*N][nrows][ncols].
      const R* gather(Slab Device::*which, size_t nrows, size_t ncols,
                      PinnedBuf<R>& full, bool& valid,
                      size_t nchan = size_t(2 * N * N))
      {
        const size_t nd = fDev.size();
        if (valid) return nd == 1 ? (fDev[0].get()->*which).host.ptr : full.ptr;
        for (size_t k = 0; k < nd; k++) {
          Device& D = *fDev[k];
          Slab&   G = D.*which;
          if (G.probs.n == 0) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          if (nd == 1) {
            OPG_CUDA(cudaMemcpyAsync(G.host.ptr, G.probs.ptr, G.probs.n * sizeof(R),
                                     cudaMemcpyDeviceToHost, D.stream));
            continue;
          }
          const size_t nr = G.rows.size();
          for (size_t ch = 0; ch < nchan; ch++)
            OPG_CUDA(cudaMemcpy2DAsync(
                full.ptr + (ch * nrows + k) * ncols, nd * ncols * sizeof(R),
                G.probs.ptr + ch * nr * ncols, ncols * sizeof(R),
                ncols * sizeof(R), nr, cudaMemcpyDeviceToHost, D.stream));
        }
        for (auto& Dp : fDev) {
          OPG_CUDA(cudaSetDevice(Dp->id));
          OPG_CUDA(cudaStreamSynchronize(Dp->stream));
        }
        valid = true;
        return nd == 1 ? (fDev[0].get()->*which).host.ptr : full.ptr;
      }

      /// Copy per-device [ch][i] chunks (buffer selected by member pointer)
      /// into out[ch][i] (i < n).
      void gather_chunks(const std::vector<size_t>& off,
                         const std::vector<size_t>& cnt, size_t n, R* out,
                         DevBuf<R> Device::*buf = &Device::pOut,
                         size_t nchan = size_t(N * N))
      {
        for (size_t k = 0; k < fDev.size(); k++) {
          Device& D = *fDev[k];
          if (!cnt[k]) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          DevBuf<R>& B = D.*buf;
          D.pHost.resize(B.n);
          OPG_CUDA(cudaMemcpyAsync(D.pHost.data(), B.ptr, B.n * sizeof(R),
                                   cudaMemcpyDeviceToHost, D.stream));
          OPG_CUDA(cudaStreamSynchronize(D.stream));
          for (size_t ch = 0; ch < nchan; ch++)
            std::copy(D.pHost.begin() + ch * cnt[k],
                      D.pHost.begin() + (ch + 1) * cnt[k], out + ch * n + off[k]);
        }
      }

      /// Drop per-block partial sums left by an earlier call (one that threw
      /// before summing, say): sum_partials and sum_adj_partials add every
      /// device whose buffer is allocated, including devices given no work.
      void release_partials()
      {
        for (auto& Dp : fDev) Dp->partial.release();
      }

      /// Add per-block partial sums of one gradient chunk from all devices
      /// to g, in a fixed order (device, block).
      void sum_partials(const GradChunk<Model>& ch, R* g)
      {
        for (auto& Dp : fDev) {
          Device& D = *Dp;
          if (D.partial.n == 0) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          D.partialHost.resize(D.partial.n);
          OPG_CUDA(cudaMemcpyAsync(D.partialHost.data(), D.partial.ptr,
                                   D.partial.n * sizeof(R), cudaMemcpyDeviceToHost,
                                   D.stream));
        }
        for (auto& Dp : fDev) {
          Device& D = *Dp;
          if (D.partial.n == 0) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          OPG_CUDA(cudaStreamSynchronize(D.stream));
          const size_t nblk = D.partial.n / grad_traits<Model>::K;
          for (size_t b = 0; b < nblk; b++)
            for (int k = 0; k < ch.count; k++)
              g[ch.offset + k] += D.partialHost[b * grad_traits<Model>::K + k];
          D.partial.release();  // sized per launch
        }
      }

      /// Upload the extra inputs of events off .. off+cnt (global layout
      /// extra[x * n + i]) to D.pX as [x][cnt]; returns the device pointer,
      /// or nullptr (and D.pX empty) without extras.
      const R* xptr(Device& D, const R* extra, size_t off, size_t cnt, size_t n)
      {
        constexpr int NX = n_extra_v<Model>;
        if (NX == 0 || !extra) {
          D.pX.release();
          return nullptr;
        }
        std::vector<R> loc(size_t(NX) * cnt);
        for (int x = 0; x < NX; x++)
          std::copy(extra + size_t(x) * n + off, extra + size_t(x) * n + off + cnt,
                    loc.begin() + size_t(x) * cnt);
        D.pX.upload(D.id, loc.data(), loc.size(), D.stream);
        OPG_CUDA(cudaStreamSynchronize(D.stream));
        return D.pX.ptr;
      }

      /// Upload the azimuths of events off .. off+cnt to D.pAz; returns the
      /// device pointer, or nullptr (and D.pAz empty) without azimuths.
      const R* azptr(Device& D, const R* az, size_t off, size_t cnt)
      {
        if (!az) {
          D.pAz.release();
          return nullptr;
        }
        D.pAz.upload(D.id, az + off, cnt, D.stream);
        OPG_CUDA(cudaStreamSynchronize(D.stream));
        return D.pAz.ptr;
      }

      /// The value state is a kernel argument (CUDA limit: 4 KB in total);
      /// the dual state too unless GradArg passes it by pointer.
      static void check_param_size()
      {
        static_assert(sizeof(Prepared) < 3500,
                      "Prepared state too large to pass as kernel argument");
      }

      /// Copy the dual states of all gradient passes to every device (only
      /// when they are passed by pointer). The copies are ordered on each
      /// device's stream, after any kernels still using the previous ones.
      /// Whether weighted modes with npar parameters use the adjoint path.
      bool use_adj(int npar) const
      {
        return !fDev.empty() && this->use_adjoint(npar, fMaxSeg);
      }

      /// Upload all gradient chunks to D.pd and clear D.adjErr (adjoint path).
      void upload_adj_chunks(const Chunks& chunks)
      {
        fPDHost.resize(chunks.size());
        for (size_t c = 0; c < chunks.size(); c++) fPDHost[c] = chunks[c].P;
        for (auto& Dp : fDev) {
          OPG_CUDA(cudaSetDevice(Dp->id));
          Dp->pd.upload(Dp->id, fPDHost.data(), fPDHost.size(), Dp->stream);
          Dp->adjErr.resize(Dp->id, 1);
          OPG_CUDA(cudaMemsetAsync(Dp->adjErr.ptr, 0, sizeof(int), Dp->stream));
        }
      }

      /// g[p] += partials (blocks of kAdjMaxPar) of all devices, in a fixed
      /// order; throws if a kernel flagged a path too long for the adjoint.
      void sum_adj_partials(int npar, R* g)
      {
        for (auto& Dp : fDev) {
          Device& D = *Dp;
          if (D.partial.n == 0) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          D.partialHost.resize(D.partial.n);
          OPG_CUDA(cudaMemcpyAsync(D.partialHost.data(), D.partial.ptr,
                                   D.partial.n * sizeof(R), cudaMemcpyDeviceToHost, D.stream));
        }
        for (auto& Dp : fDev) {
          Device& D = *Dp;
          if (D.partial.n == 0) continue;
          OPG_CUDA(cudaSetDevice(D.id));
          OPG_CUDA(cudaStreamSynchronize(D.stream));
          const size_t nblk = D.partial.n / kAdjMaxPar;
          for (size_t b = 0; b < nblk; b++)
            for (int p = 0; p < npar; p++) g[p] += D.partialHost[b * kAdjMaxPar + p];
          D.partial.release();
        }
        check_adj_err();
      }

      void check_adj_err()
      {
        for (auto& Dp : fDev) {
          int err = 0;
          OPG_CUDA(cudaSetDevice(Dp->id));
          if (Dp->adjErr.n)
            OPG_CUDA(cudaMemcpy(&err, Dp->adjErr.ptr, sizeof(int), cudaMemcpyDeviceToHost));
          if (err)
            throw std::runtime_error("CudaEngine: path longer than kAdjMaxSeg segments in "
                                     "the adjoint gradient (use set_adjoint_gradients(false))");
        }
      }

      void upload_chunks(const Chunks& chunks)
      {
        if constexpr (GradArg<Model>::by_pointer) {
          fPDHost.resize(chunks.size());
          for (size_t c = 0; c < chunks.size(); c++) fPDHost[c] = chunks[c].P;
          for (auto& Dp : fDev) {
            OPG_CUDA(cudaSetDevice(Dp->id));
            Dp->pd.upload(Dp->id, fPDHost.data(), fPDHost.size(), Dp->stream);
          }
        }
      }

      /// Kernel argument for gradient pass c on device D (see GradArg).
      static typename GradArg<Model>::type pd_arg(Device& D, const Chunks& chunks,
                                                  size_t c)
      {
        if constexpr (GradArg<Model>::by_pointer) {
          (void)chunks;
          return D.pd.ptr + c;
        }
        else {
          (void)D;
          return chunks[c].P;
        }
      }

      std::vector<std::unique_ptr<Device>> fDev;
      PinnedBuf<R>                         fProbs, fBinned;  ///< multi-GPU results
      PinnedBuf<R>                         fGradFull;        ///< multi-GPU gradients
      PinnedBuf<R>                         fBinnedGradFull;  ///< multi-GPU binned grads
      bool                                 fBinnedGradValid = false;
      std::vector<typename grad_traits<Model>::Prepared> fPDHost;  ///< staging (GradArg)
      int                                  fNpar      = 0;
      bool                                 fGradValid = false;
      BinSpec<R>                           fBins;
      size_t                               fNE = 0, fNC = 0;
      bool                                 fHaveEarth   = false;
      bool                                 fPHGridSet   = false;  ///< grid distributions set
      bool                                 fPHPerPoint  = false;  ///< ... per grid point
      int                                  fMaxSeg      = 0;  ///< bound on path segments
      bool                                 fHostValid   = false;
      bool                                 fBinnedValid = false;

      /// Staging and scratch of binned_batch (the event: staging in use).
      struct BnBatch {
          PinnedBuf<Prepared>                              hP;
          PinnedBuf<typename grad_traits<Model>::Prepared> hG;
          PinnedBuf<R>                                     hDens, hZoa;
          DevBuf<Prepared>                                 P;
          DevBuf<typename grad_traits<Model>::Prepared>    G;
          DevBuf<R>                                        dens, zoa, node, ngrad;
          int                                              dev = -1;
          cudaEvent_t                                      ev  = nullptr;
          ~BnBatch()
          {
            if (ev) {
              cudaSetDevice(dev);
              cudaEventDestroy(ev);
            }
          }
      };
      BnBatch fBn;
      static constexpr size_t kBnScratch = size_t(512) << 20;  ///< node scratch per call (bytes)
  };

  //...........................................................................
  template <class Model>
  std::unique_ptr<EngineBase<Model>> make_cuda_engine(const std::vector<int>& devices)
  {
    return std::unique_ptr<EngineBase<Model>>(new CudaEngine<Model>(devices));
  }

#define OPG_INSTANTIATE(M)                                                    \
  template std::unique_ptr<EngineBase<M>> make_cuda_engine<M>(               \
      const std::vector<int>&);
  OPG_FOR_EACH_MODEL(OPG_INSTANTIATE)
#undef OPG_INSTANTIATE

} // namespace opg
