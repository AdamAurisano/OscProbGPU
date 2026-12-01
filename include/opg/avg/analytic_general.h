///////////////////////////////////////////////////////////////////////////////
/// \file analytic_general.h
///
/// \brief Analytic bin averages (analytic.h) for models with a
///        non-hermitian Hamiltonian affine in 1/E (Decay), with exact
///        parameter derivatives.
///
/// With H(u) = A u + V(seg), u = 1/E, A and H general complex 3x3 matrices,
/// the evolution operator near u0 is, to first order in d = u - u0,
///
///   S(u0 + d) = S0 exp(-i K d),   K = sum_seg T^-1 K_seg T,
///   K_seg = int_0^L exp(iHs) A exp(-iHs) ds,
///
/// with T the evolution before the segment (no longer unitary). With
/// K = W diag(mu) W^-1 (mu complex) and B = S0 W, the average of P(a -> b)
/// over d in [-h, h] with weight 1 + beta d / h is
///
///   Pbar_ab = sum_nm B_bn conj(B_bm) rho_a,nm F(mu_n - conj mu_m),
///   rho_a,nm = Wi_na conj(Wi_ma),   F(z) = j0(zh) - i beta j1(zh),
///
/// F of complex argument (Im z < 0 for decaying states). This is exact in
/// vacuum when A is normal (Decay: the mass and decay matrices share the
/// mixing matrix). Fast pairs are not faded out (F of 3 flavours never
/// reaches fast_begin in practice; F decays as 1/|zh| anyway).
///
/// Validity guard. On paths of several segments K needs T^-1, which
/// amplifies the decayed directions by kappa = max_seg cond(T): beyond
/// ~1e2 the exponential form itself loses accuracy (beyond ~1e7 it is
/// meaningless), whatever the eigendecomposition. Sub-bins with kappa >
/// AnalyticAvgOptions::max_amplification, or whose H or K eigensystem is
/// too ill-conditioned (eig3_general fails, e.g. at an exceptional point),
/// are averaged instead by Gauss-Legendre quadrature in u of the exact
/// probabilities (the model's own step / step_grad), with nodes from the
/// phase spread of the sub-bin. That switch is discontinuous by about the
/// method's own error (<~ tol). Realistic decay rates (alpha_3 <~ 1e-4
/// eV^2) keep kappa < ~50 even on core-crossing paths; one-segment paths
/// never need T^-1.
///
/// Derivatives: non-hermitian Daleckii-Krein formulas, divided differences
/// of g(x) = int_0^L exp(ixs) ds and of F in complex arguments:
///   dK_seg~ = dA~ o g + sum_l (dH~_il A~_lj g[x_ij, x_lj] -
///                              A~_il dH~_lj g[x_il, x_ij]),  x_ij = lam_i - lam_j,
///   dPbar_ab = 2 Re[(dB M_a B^+)_bb + (B dM_a B^+)_bb],
///   M_a = rho_a o F,  dM_a,nm = sum_l dK^_nl rho_a,lm F[z_nm, z_lm],
/// with dK^ = W^-1 dK W, dB = dS0 W, z_nm = mu_n - conj mu_m.
///////////////////////////////////////////////////////////////////////////////

#ifndef OPG_AVG_ANALYTIC_GENERAL_H
#define OPG_AVG_ANALYTIC_GENERAL_H

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include "analytic.h"
#include "../linalg/eig3_general.h"
#include "../physics/eigen_grad_general.h"
#include "../physics/grad.h"
#include "../physics/propagate.h"
#include "gauss_legendre.h"

namespace opg {

  namespace analytic {
    namespace gen {

      template <class R> using C = Complex<R>;

      template <class R> OPG_HD inline C<R> cexp(const C<R>& z)
      {
        using std::exp;
        R s, c;
        sin_cos(z.im, s, c);
        const R m = exp(z.re);
        return C<R>(m * c, m * s);
      }
      /// sin and cos of a complex argument.
      template <class R> OPG_HD inline void csincos(const C<R>& z, C<R>& s, C<R>& c)
      {
        using std::cosh;
        using std::sinh;
        R sx, cx;
        sin_cos(z.re, sx, cx);
        const R ch = cosh(z.im), sh = sinh(z.im);
        s = C<R>(sx * ch, cx * sh);
        c = C<R>(cx * ch, -sx * sh);
      }

      /// Spherical Bessel j0, j1 of a complex argument and j1'.
      template <class R> OPG_HD inline void j01(const C<R>& w, C<R>& j0, C<R>& j1)
      {
        if (abs(w) <= R(1)) {
          // j0 = sum (-1)^k w^2k / (2k+1)!, j1 = sum_{k>=1} (-1)^(k+1) 2k w^(2k-1) / (2k+1)!
          const C<R> w2 = w * w;
          C<R>       t0(R(1), R(0)), t1 = w / R(3);  // k = 0 term of j0, k = 1 of j1
          j0 = t0;
          j1 = t1;
          for (int k = 1; k <= 12; k++) {
            t0 = -t0 * w2 / R((2 * k) * (2 * k + 1));
            j0 += t0;
            // t1_{k+1} / t1_k = -w2 / (2k (2k+3))
            t1 = -t1 * w2 / R((2 * k) * (2 * k + 3));
            j1 += t1;
          }
          return;
        }
        C<R> s, c;
        csincos(w, s, c);
        j0 = s / w;
        j1 = (s - w * c) / (w * w);
      }
      /// j1'(w) = j0 - 2 j1 / w.
      template <class R> OPG_HD inline C<R> dj1(const C<R>& w, const C<R>& j0, const C<R>& j1)
      {
        if (abs(w) <= R(1)) {
          // sum_{k>=1} (-1)^(k+1) 2k (2k-1) w^(2k-2) / (2k+1)!
          const C<R> w2 = w * w;
          C<R>       t(R(1) / R(3), R(0)), acc = t;  // k = 1: 2 / 6
          for (int k = 1; k <= 12; k++) {
            // ratio of terms k+1 / k: -w2 (2k+2)(2k+1) / ((2k)(2k-1)(2k+2)(2k+3))
            t = -t * w2 * R(2 * k + 1) / R((2 * k) * (2 * k - 1) * (2 * k + 3));
            acc += t;
          }
          return acc;
        }
        return j0 - R(2) * j1 / w;
      }

      /// J0(z) = int_0^1 exp(izt) dt and J1(z) = int_0^1 t exp(izt) dt.
      template <class R> OPG_HD inline void jj(const C<R>& z, C<R>& J0, C<R>& J1)
      {
        const C<R> iz(-z.im, z.re);
        if (abs(z) <= R(1)) {
          // J_n = sum_k (iz)^k / (k! (n + k + 1))
          C<R> p(R(1), R(0));
          J0 = C<R>(R(0), R(0));
          J1 = J0;
          for (int k = 0; k <= 24; k++) {
            J0 += p / R(k + 1);
            J1 += p / R(k + 2);
            p = p * iz / R(k + 1);
          }
          return;
        }
        const C<R> e = cexp(iz);
        J0 = (e - R(1)) / iz;
        J1 = (e - J0) / iz;
      }

      /// g(x) = int_0^L exp(ixs) ds of a complex argument, and g'.
      template <class R> struct SegFnC {
          R L;
          OPG_HD C<R> g(const C<R>& x) const
          {
            C<R> J0, J1;
            jj(x * L, J0, J1);
            return J0 * L;
          }
          OPG_HD C<R> dg(const C<R>& x) const
          {
            C<R> J0, J1;
            jj(x * L, J0, J1);
            return C<R>(R(0), L * L) * J1;
          }
      };

      /// F(z) = <(1 + beta d / h) exp(-izd)> over d in [-h, h], complex z, and F'.
      template <class R> struct AvgFnC {
          R h, beta;
          OPG_HD C<R> F(const C<R>& z) const
          {
            C<R> j0, j1;
            j01(z * h, j0, j1);
            return j0 - C<R>(R(0), beta) * j1;
          }
          OPG_HD C<R> dF(const C<R>& z) const
          {
            const C<R> w = z * h;
            C<R>       j0, j1;
            j01(w, j0, j1);
            return (-j1 - C<R>(R(0), beta) * dj1(w, j0, j1)) * h;
          }
      };

      /// Divided difference (f(x) - f(y)) / (x - y) (f'(x) at x = y) of an
      /// entire function with characteristic scale `scale`: directly when
      /// |x - y| scale > 0.1, else int_0^1 f'(y + t (x - y)) dt by 6-node
      /// Gauss-Legendre (exact to ~1e-20 there).
      template <class R, class Fn, class DFn>
      OPG_HD inline C<R> divdiff(const Fn& f, const DFn& df, const C<R>& x, const C<R>& y,
                                 R scale, const C<R>* fx = nullptr, const C<R>* fy = nullptr)
      {
        const C<R> d = x - y;
        if (abs(d) * scale > R(0.1)) return ((fx ? *fx : f(x)) - (fy ? *fy : f(y))) / d;
        // 6-node GL on [0, 1]
        const R t[3] = {R(0.0337652428984239860938492), R(0.169395306766867743169300),
                        R(0.380690406958401545684750)};
        const R w[3] = {R(0.0856622461895851725201480), R(0.180380786524069303784917),
                        R(0.233956967286345523694935)};
        C<R> acc(R(0), R(0));
        for (int i = 0; i < 3; i++) {
          acc += (df(y + d * t[i]) + df(y + d * (R(1) - t[i]))) * w[i];
        }
        return acc;
      }

      template <int N, class R>
      OPG_HD inline Mat<N, R> diag_sandwich(const Mat<N, R>& X, const C<R>* f, const Mat<N, R>& Xi)
      {
        Mat<N, R> Y;
        for (int i = 0; i < N; i++)
          for (int j = 0; j < N; j++) Y(i, j) = X(i, j) * f[j];
        return matmul(Y, Xi);
      }

      /// Frobenius norm.
      template <int N, class R> OPG_HD inline R fro(const Mat<N, R>& M)
      {
        R s = 0;
        for (int i = 0; i < N; i++)
          for (int j = 0; j < N; j++) s += norm(M(i, j));
        using std::sqrt;
        return sqrt(s);
      }

      /// Per-segment data of the value pass, reused by the derivatives.
      template <int N, class R> struct Seg {
          Mat<N, R> X, Xi, At, T, Ti, Kseg, Sseg;
          C<R>      lam[N], gm[N][N], Gam[N][N];
          C<R>      G1[N][N][N], G2[N][N][N];  ///< g[x_ij, x_lj], g[x_il, x_ij] at [i][l][j]
          R         L;
      };

      /// Value-pass results of a sub-bin reused by the derivatives.
      template <int N, class R> struct State {
          Mat<N, R> W, Wi, B, M[N], rho[N];
          C<R>      mu[N];
          C<R>      F1[N][N][N];  ///< F[z_nm, z_lm] at [n][l][m]
      };

      /// Full 3x3 H of a model in this path.
      template <class Model, class P, class Seg_>
      OPG_HD inline auto ham(const P& prep, typename Model::Real E, bool nubar, const Seg_& s)
      {
        return Model::hamiltonian(prep, E, nubar, s);
      }

      /// Average over one sub-bin by the eigen route: out[a*N + b]. Returns
      /// false (nothing usable) if the guard rejects it (see file header);
      /// the caller then uses subbin_quad.
      template <class Model>
      OPG_HD bool subbin(const typename Model::Prepared& P, const Mat<Model::N, typename Model::Real>& A,
                         const Segment<typename Model::Real>* path, int nseg, bool nubar,
                         typename Model::Real u0, typename Model::Real h,
                         typename Model::Real beta, typename Model::Real kappa_max,
                         typename Model::Real* out, bool want_grad,
                         Seg<Model::N, typename Model::Real>* seg, State<Model::N, typename Model::Real>& ks)
      {
        using R         = typename Model::Real;
        constexpr int N = Model::N;
        static_assert(N == 3, "analytic_general: 3 flavours only (eig3_general)");
        const R E0 = R(1) / u0;

        Mat<N, R> T = Mat<N, R>::identity(), Ti = T, K = Mat<N, R>::zero();
        R         kappa = 1;
        for (int s = 0; s < nseg; s++) {
          Seg<N, R>&      d = seg[s];
          const Mat<N, R> H = ham<Model>(P, E0, nubar, path[s]);
          if (!eig3_general<R>(H, d.X, d.Xi, d.lam)) return false;
          d.L = length_in_eV(path[s].length);
          d.At = matmul(d.Xi, matmul(A, d.X));
          const SegFnC<R> g{d.L};
          Mat<N, R>       Kt;
          for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
              d.gm[i][j] = g.g(d.lam[i] - d.lam[j]);
              Kt(i, j)   = d.At(i, j) * d.gm[i][j];
            }
          d.Kseg = matmul(d.X, matmul(Kt, d.Xi));
          C<R> f[N], fi[N];
          for (int i = 0; i < N; i++) {
            f[i]  = cexp(C<R>(d.lam[i].im * d.L, -d.lam[i].re * d.L));  // exp(-i lam L)
            fi[i] = cexp(C<R>(-d.lam[i].im * d.L, d.lam[i].re * d.L));
          }
          d.Sseg = diag_sandwich<N, R>(d.X, f, d.Xi);
          d.T    = T;
          d.Ti   = Ti;
          if (s > 0) {
            kappa = std::max(kappa, fro<N, R>(T) * fro<N, R>(Ti) / R(N));
            add_to(K, matmul(Ti, matmul(d.Kseg, T)));
          }
          else K = d.Kseg;
          T  = matmul(d.Sseg, T);
          Ti = matmul(Ti, diag_sandwich<N, R>(d.X, fi, d.Xi));
          if (want_grad) {
            C<R> ff[N];
            dk_gamma_complex<N, R>(d.lam, d.L, d.Gam, ff);
            auto gf  = [&](const C<R>& x) { return g.g(x); };
            auto dgf = [&](const C<R>& x) { return g.dg(x); };
            for (int i = 0; i < N; i++)
              for (int l = 0; l < N; l++)
                for (int j = 0; j < N; j++) {
                  const C<R> xij = d.lam[i] - d.lam[j], xlj = d.lam[l] - d.lam[j],
                             xil = d.lam[i] - d.lam[l];
                  d.G1[i][l][j] = divdiff<R>(gf, dgf, xij, xlj, d.L, &d.gm[i][j], &d.gm[l][j]);
                  d.G2[i][l][j] = divdiff<R>(gf, dgf, xil, xij, d.L, &d.gm[i][l], &d.gm[i][j]);
                }
          }
        }
        if (!(kappa <= kappa_max)) return false;
        if (!eig3_general<R>(K, ks.W, ks.Wi, ks.mu)) return false;
        ks.B = matmul(T, ks.W);

        const AvgFnC<R> fn{h, beta};
        C<R>            F[N][N];
        for (int n = 0; n < N; n++)
          for (int m = 0; m < N; m++) F[n][m] = fn.F(ks.mu[n] - conj(ks.mu[m]));
        for (int a = 0; a < N; a++) {
          for (int n = 0; n < N; n++)
            for (int m = 0; m < N; m++) {
              ks.rho[a](n, m) = ks.Wi(n, a) * conj(ks.Wi(m, a));
              ks.M[a](n, m)   = ks.rho[a](n, m) * F[n][m];
            }
          for (int b = 0; b < N; b++) {
            R acc = 0;
            for (int n = 0; n < N; n++) {
              C<R> t(0, 0);
              for (int m = 0; m < N; m++) t += ks.M[a](n, m) * conj(ks.B(b, m));
              acc += (ks.B(b, n) * t).re;
            }
            out[a * N + b] = acc;
          }
        }
        if (want_grad) {
          auto Ff  = [&](const C<R>& z) { return fn.F(z); };
          auto dFf = [&](const C<R>& z) { return fn.dF(z); };
          for (int n = 0; n < N; n++)
            for (int l = 0; l < N; l++)
              for (int m = 0; m < N; m++) {
                const C<R> zn = ks.mu[n] - conj(ks.mu[m]), zl = ks.mu[l] - conj(ks.mu[m]);
                ks.F1[n][l][m] = divdiff<R>(Ff, dFf, zn, zl, h, &F[n][m], &F[l][m]);
              }
        }
        return true;
      }

      /// Derivatives of a sub-bin after subbin(..., want_grad = true)
      /// returned true, for one gradient pass G (parameters offset ..
      /// offset + count - 1): dout[(p*N + a)*N + b]; dA[p] = dA/dp.
      template <class Model, int KD>
      OPG_HD void subbin_grad(const GradPrepared<Model, KD>& G, int offset, int count,
                              const Mat<Model::N, typename Model::Real>* dA,
                              const Segment<typename Model::Real>* path, int nseg, bool nubar,
                              typename Model::Real u0,
                              const Seg<Model::N, typename Model::Real>* seg,
                              const State<Model::N, typename Model::Real>& ks,
                              typename Model::Real* dout)
      {
        using R         = typename Model::Real;
        constexpr int N = Model::N;
        const R       E0 = R(1) / u0;
        Mat<N, R>     dT[KD], dK[KD];
        for (int k = 0; k < KD; k++) dT[k] = dK[k] = Mat<N, R>::zero();
        for (int s = 0; s < nseg; s++) {
          const Seg<N, R>& d  = seg[s];
          const auto       HD = ham<Model>(G.P, E0, nubar, seed_segment(G, path[s]));
          for (int k = 0; k < count; k++) {
            const Mat<N, R> dHt = matmul(d.Xi, matmul(dual_full_dir<N, R, KD>(HD, k), d.X));
            const Mat<N, R> dAt = matmul(d.Xi, matmul(dA[offset + k], d.X));
            Mat<N, R>       dSt, dKt;
            for (int i = 0; i < N; i++)
              for (int j = 0; j < N; j++) {
                dSt(i, j)    = d.Gam[i][j] * dHt(i, j);
                C<R> acc = dAt(i, j) * d.gm[i][j];
                for (int l = 0; l < N; l++)
                  acc += dHt(i, l) * d.At(l, j) * d.G1[i][l][j] -
                         d.At(i, l) * dHt(l, j) * d.G2[i][l][j];
                dKt(i, j) = acc;
              }
            const Mat<N, R> dSseg = matmul(d.X, matmul(dSt, d.Xi));
            const Mat<N, R> dKseg = matmul(d.X, matmul(dKt, d.Xi));
            if (s == 0) {  // T = 1, dT = 0
              dK[k] = dKseg;
              dT[k] = dSseg;
              continue;
            }
            // K += Ti K_seg T: dTi K_seg T + Ti dK_seg T + Ti K_seg dT, dTi = -Ti dT Ti
            const Mat<N, R> KT  = matmul(d.Kseg, d.T);
            const Mat<N, R> TiK = matmul(d.Ti, d.Kseg);
            Mat<N, R>       t1  = matmul(d.Ti, matmul(dT[k], matmul(d.Ti, KT)));
            for (int i = 0; i < N; i++)
              for (int j = 0; j < N; j++) t1(i, j) = -t1(i, j);
            add_to(dK[k], t1);
            add_to(dK[k], matmul(d.Ti, matmul(dKseg, d.T)));
            add_to(dK[k], matmul(TiK, dT[k]));
            Mat<N, R> nT = matmul(dSseg, d.T);
            add_to(nT, matmul(d.Sseg, dT[k]));
            dT[k] = nT;
          }
        }
        for (int k = 0; k < count; k++) {
          const Mat<N, R> dKh = matmul(ks.Wi, matmul(dK[k], ks.W));
          const Mat<N, R> dB  = matmul(dT[k], ks.W);
          R*              o   = dout + size_t(offset + k) * N * N;
          for (int a = 0; a < N; a++) {
            Mat<N, R> dM;
            for (int n = 0; n < N; n++)
              for (int m = 0; m < N; m++) {
                C<R> acc(0, 0);
                for (int l = 0; l < N; l++) acc += dKh(n, l) * ks.rho[a](l, m) * ks.F1[n][l][m];
                dM(n, m) = acc;
              }
            for (int b = 0; b < N; b++) {
              R acc = 0;
              for (int n = 0; n < N; n++) {
                C<R> t(0, 0), u(0, 0);
                for (int m = 0; m < N; m++) {
                  t += ks.M[a](n, m) * conj(ks.B(b, m));
                  u += dM(n, m) * conj(ks.B(b, m));
                }
                acc += (dB(b, n) * t).re + (ks.B(b, n) * u).re;
              }
              o[a * N + b] = 2 * acc;
            }
          }
        }
      }

      /// Number of GL nodes for the quadrature fallback of a sub-bin: from
      /// the phase spread h L_tot max|eig(A)| (bounded by the Frobenius
      /// norm), 12 at least, 256 at most.
      template <int N, class R>
      inline int quad_nodes(const Mat<N, R>& A, const Segment<R>* path, int nseg, R h)
      {
        double L = 0;
        for (int s = 0; s < nseg; s++) L += double(length_in_eV(path[s].length));
        const double phi = 2 * double(h) * L * double(fro<N, R>(A));
        return int(std::min(256.0, 12 + std::ceil(phi)));
      }

      /// Fallback: Gauss-Legendre in u over the sub-bin of the exact
      /// probabilities (and, with chunks, their derivatives) with weight
      /// 1 + beta d / h.
      template <class Model>
      void subbin_quad(const typename Model::Prepared& P, const std::vector<GradChunk<Model>>* chunks,
                       int npar, const Mat<Model::N, typename Model::Real>& A,
                       const Segment<typename Model::Real>* path, int nseg, bool nubar,
                       typename Model::Real u0, typename Model::Real h, typename Model::Real beta,
                       typename Model::Real* out, typename Model::Real* dout)
      {
        using R           = typename Model::Real;
        constexpr int N   = Model::N;
        const size_t  nch = size_t(N) * N;
        const int     n   = quad_nodes<N, R>(A, path, nseg, h);
        GaussLegendre gl(n);
        std::vector<double> x, w;
        gl.map(-1.0, 1.0, x, w);
        std::fill(out, out + nch, R(0));
        if (dout) std::fill(dout, dout + size_t(npar) * nch, R(0));
        std::vector<R> p(nch), dp(size_t(npar) * nch);
        for (int i = 0; i < n; i++) {
          const R u  = u0 + R(x[size_t(i)]) * h;
          const R wi = R(0.5 * w[size_t(i)]) * (R(1) + beta * R(x[size_t(i)]));
          const auto S = evolve_path<Model, R>(P, path, nseg, R(1) / u, nubar);
          store_model_probs<Model, R>(S, p.data(), 1);
          for (size_t c = 0; c < nch; c++) out[c] += wi * p[c];
          if constexpr (grad_traits<Model>::enabled) {
            constexpr int KD = grad_traits<Model>::K;
            if (dout && chunks)
              for (const auto& c : *chunks) {
                StateOf<Model> Sv, dS[KD];
                evolve_path_grad<Model, R, KD>(P, c.P, path, nseg, R(1) / u, nubar, Sv, dS);
                store_model_grads<Model, R, KD>(Sv, dS, c.count, dp.data() + size_t(c.offset) * nch,
                                                1);
              }
            if (dout)
              for (size_t q = 0; q < size_t(npar) * nch; q++) dout[q] += wi * dp[q];
          }
        }
      }

    } // namespace gen

    /// The vacuum term A = dH/du = H(E = 1 GeV, vacuum) of a general model
    /// (full matrix) and, with chunks, dA[p].
    template <class Model>
    void vacuum_term_general(const typename Model::Prepared& P, const std::vector<GradChunk<Model>>* chunks,
                             int npar, bool nubar, Mat<Model::N, typename Model::Real>& A,
                             std::vector<Mat<Model::N, typename Model::Real>>& dA)
    {
      using R         = typename Model::Real;
      constexpr int N = Model::N;
      const Segment<R> vac{R(0), R(0), R(0.5), -1};
      A = Model::hamiltonian(P, R(1), nubar, vac);
      dA.assign(size_t(std::max(npar, 0)), Mat<N, R>::zero());
      if constexpr (grad_traits<Model>::enabled) {
        constexpr int KD = grad_traits<Model>::K;
        using D          = Dual<R, KD>;
        if (chunks)
          for (const auto& c : *chunks) {
            const SegmentZ<R, D> vz{R(0), D(R(0)), D(R(0.5)), -1};
            const Mat<N, D>      AD = Model::hamiltonian(c.P.P, R(1), nubar, vz);
            for (int k = 0; k < c.count; k++) dA[c.offset + k] = dual_full_dir<N, R, KD>(AD, k);
          }
      }
      else (void)chunks;
    }

    /// Per-sub-bin results on the host (OpenMP) for a general model:
    /// sp[i][a][b] and, with chunks, sg[i][p][a][b]. Returns the number of
    /// sub-bins that took the quadrature fallback.
    template <class Model>
    size_t subbins_host_general(const typename Model::Prepared& P,
                                const std::vector<GradChunk<Model>>* chunks, int npar,
                                const Mat<Model::N, typename Model::Real>& A,
                                const Mat<Model::N, typename Model::Real>* dA,
                                const std::vector<AnalyticSubBin>& sub,
                                const std::vector<Segment<typename Model::Real>>& path, bool nubar,
                                const AnalyticAvgOptions& opt, typename Model::Real* sp,
                                typename Model::Real* sg)
    {
      using R         = typename Model::Real;
      constexpr int N = Model::N;
      const size_t  ns = sub.size(), nch = size_t(N) * N;
      const size_t  ng = chunks ? size_t(npar) * nch : 0;
      const int     nseg = int(path.size());
      size_t        nquad = 0;
#ifdef _OPENMP
      const int nthr = opt.threads > 0 ? opt.threads : omp_get_max_threads();
#pragma omp parallel num_threads(nthr) reduction(+ : nquad)
#endif
      {
        std::vector<gen::Seg<N, R>> seg(static_cast<size_t>(nseg));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (long i = 0; i < long(ns); i++) {
          const AnalyticSubBin& s = sub[size_t(i)];
          gen::State<N, R>      ks;
          const bool ok = gen::subbin<Model>(P, A, path.data(), nseg, nubar, R(s.u0), R(s.h),
                                             R(s.beta), R(opt.max_amplification),
                                             sp + size_t(i) * nch, chunks != nullptr, seg.data(), ks);
          if (!ok) {
            nquad++;
            gen::subbin_quad<Model>(P, chunks, npar, A, path.data(), nseg, nubar, R(s.u0), R(s.h),
                                    R(s.beta), sp + size_t(i) * nch,
                                    chunks ? sg + size_t(i) * ng : nullptr);
            continue;
          }
          if constexpr (grad_traits<Model>::enabled)
            if (chunks)
              for (const auto& c : *chunks)
                gen::subbin_grad<Model, grad_traits<Model>::K>(c.P, c.offset, c.count, dA,
                                                               path.data(), nseg, nubar, R(s.u0),
                                                               seg.data(), ks, sg + size_t(i) * ng);
        }
      }
      return nquad;
    }

  } // namespace analytic

} // namespace opg

#endif
