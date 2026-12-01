///////////////////////////////////////////////////////////////////////////////
/// \file sidereal_liv.h
///
/// \brief 3-flavour oscillations with direction- and time-dependent Lorentz
///        invariance violation in the minimal SME (OscProb::PMNS_SiderealLIV).
///
/// The real coefficients aT (mass dimension 3, a 3-vector per flavour pair)
/// and cT (dimension 4, a tensor of which XX, YY, XY, XZ, YZ enter) are
/// combined with the neutrino direction N (from the detector colatitude and
/// the zenith and azimuth of arrival) and the local sidereal time T into a
/// real term added to the Hamiltonian (see hamiltonian()). As in OscProb
/// since 7c06b3e (PR #76): the aT and cT terms both carry the GeV -> eV
/// factor, and the Hamiltonian is always diagonalised (the sidereal terms
/// act in vacuum too; no PMNS_Fast vacuum shortcut).
///
/// Direction: for paths through the Earth the zenith is that of the path,
/// zenith = acos(cosZ) (as SetNeutrinoDirection(acos(cosZ) [deg], azimuth)),
/// unless a fixed direction is set with SetNeutrinoDirection(); fixed paths
/// always use the set direction.
///////////////////////////////////////////////////////////////////////////////

#ifndef OPG_MODELS_SIDEREAL_LIV_H
#define OPG_MODELS_SIDEREAL_LIV_H

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hermitian3.h"

namespace opg {

  /// Sidereal LIV parameters with scalar type S (coefficients); geometry and
  /// time are plain numbers (degrees, hours).
  template <class S> struct SiderealLIVParams {
      MixingParamsT<3, S> mix;
      S                   a[3][3][3]    = {};  ///< aT_ij^(coord), GeV
      S                   c[3][3][3][3] = {};  ///< cT_ij^(coord1 coord2)
      double              chi       = 0;     ///< detector colatitude, deg
      double              zenith    = 0;     ///< fixed zenith, deg
      double              azimuth   = 0;     ///< azimuth, deg
      double              time      = 0;     ///< local sidereal time, hours
      bool                fixed_dir = false; ///< zenith fixed (else from path)

      /// As PMNS_SiderealLIV::SetA(flvi, flvj, coord, val).
      void SetA(int i, int j, int coord, double val)
      {
        order(i, j);
        if (coord < 0 || coord > 2) throw std::invalid_argument("SiderealLIV::SetA: coord");
        a[i][j][coord] = S(val);
      }
      /// As PMNS_SiderealLIV::SetC(flvi, flvj, coord1, coord2, val).
      void SetC(int i, int j, int c1, int c2, double val)
      {
        order(i, j);
        if (c1 < 0 || c1 > 2 || c2 < 0 || c2 > 2)
          throw std::invalid_argument("SiderealLIV::SetC: coord");
        c[i][j][c1][c2] = S(val);
      }
      /// As PMNS_SiderealLIV::SetColatitude(chi) (degrees).
      void SetColatitude(double x) { chi = x; }
      /// As PMNS_SiderealLIV::SetColatitude(deg, min, sec) (signed latitude).
      void SetColatitude(double deg, double min, double sec)
      {
        chi = 90.0 - (deg + min / 60.0 + sec / 3600.0);
      }
      /// As PMNS_SiderealLIV::SetNeutrinoDirection(zenith, azimuth) (degrees):
      /// a fixed direction for all paths.
      void SetNeutrinoDirection(double zen, double azi)
      {
        zenith    = zen;
        azimuth   = azi;
        fixed_dir = true;
      }
      /// Azimuth (degrees) with the zenith of each Earth path.
      void SetAzimuth(double azi)
      {
        azimuth   = azi;
        fixed_dir = false;
      }
      /// As PMNS_SiderealLIV::SetTimeHours(hours).
      void SetTimeHours(double h) { time = h; }

    private:
      static void order(int& i, int& j)
      {
        if (i > j) std::swap(i, j);
        if (i < 0 || j > 2) throw std::invalid_argument("SiderealLIV: bad flavours");
      }
  };

  /// Prepared state with scalar type S.
  template <class S> struct SiderealLIVPrepared {
      Hermitian3Common<S> common;
      S                   a[3][3][3];     ///< upper triangle
      S                   c[3][3][5];     ///< XX, YY, XY, XZ, YZ (upper triangle)
      double              chi, azi;       ///< radians
      double              zen;            ///< fixed zenith, radians
      bool                fixed_dir;
      double              sw, cw;         ///< sin, cos(omega_sidereal T)
      double              Nfix[3];        ///< direction of fixed paths (zen, azi)
  };

  /// Amplitudes plus the direction of the path and the sidereal phase.
  template <class R> struct SiderealLIVState {
      Mat<3, R> S;
      R         N[3];
      R         sw, cw;  ///< sin, cos(omega_sidereal T)
  };

  template <class R = double> struct SiderealLIV {
      using Real                        = R;
      static constexpr int         N    = 3;
      static constexpr const char* name = "SiderealLIV";

      static constexpr double kSiderealDayHours = 23.9344696;
      static constexpr double kOmegaSidereal    = 2.0 * M_PI / kSiderealDayHours;

#ifdef OPG_SIDEREAL_LIV_GRAD_CHUNK
      static constexpr int grad_chunk = OPG_SIDEREAL_LIV_GRAD_CHUNK;
#else
      static constexpr int grad_chunk = 2;
#endif

      /// Per-event inputs in event lists: azimuth [deg], local sidereal
      /// time [h] (the zenith comes from the path unless fixed).
      static constexpr int n_extra = 2;

      template <class S> using ParamsT   = SiderealLIVParams<S>;
      using Params                       = SiderealLIVParams<double>;
      template <class S> using PreparedT = SiderealLIVPrepared<S>;
      using Prepared                     = SiderealLIVPrepared<R>;
      using State                        = SiderealLIVState<R>;

      /// mixing, then per flavour pair <ab>: aX_<ab>, aY_<ab>, aZ_<ab>,
      /// cXX_<ab>, cYY_<ab>, cXY_<ab>, cXZ_<ab>, cYZ_<ab> (the coefficients
      /// that enter the Hamiltonian).
      static std::vector<std::string> param_names()
      {
        static const char* fl[3] = {"e", "mu", "tau"};
        static const char* k[8]  = {"aX", "aY", "aZ", "cXX", "cYY", "cXY", "cXZ", "cYZ"};
        auto n = MixingRegistry<3>::names();
        for (int i = 0; i < 3; i++)
          for (int j = i; j < 3; j++)
            for (int q = 0; q < 8; q++)
              n.push_back(std::string(k[q]) + "_" + fl[i] + fl[j]);
        return n;
      }
      template <class S> static S& param_ref(ParamsT<S>& p, int idx)
      {
        static const int cc[5][2] = {{0, 0}, {1, 1}, {0, 1}, {0, 2}, {1, 2}};
        const int nmix = MixingRegistry<3>::count();
        if (idx < nmix) return MixingRegistry<3>::ref(p.mix, idx);
        int k = nmix;
        for (int i = 0; i < 3; i++)
          for (int j = i; j < 3; j++)
            for (int q = 0; q < 8; q++)
              if (k++ == idx)
                return q < 3 ? p.a[i][j][q] : p.c[i][j][cc[q - 3][0]][cc[q - 3][1]];
        throw std::out_of_range("SiderealLIV: bad parameter index");
      }
      template <class S> static ParamsT<S> cast(const Params& p)
      {
        ParamsT<S> q;
        q.mix = cast_mixing<S>(p.mix);
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++)
            for (int x = 0; x < 3; x++) {
              q.a[i][j][x] = S(p.a[i][j][x]);
              for (int y = 0; y < 3; y++) q.c[i][j][x][y] = S(p.c[i][j][x][y]);
            }
        q.chi = p.chi, q.zenith = p.zenith, q.azimuth = p.azimuth, q.time = p.time;
        q.fixed_dir = p.fixed_dir;
        return q;
      }

      template <class S> static PreparedT<S> prepare_generic(const ParamsT<S>& p)
      {
        static const int cc[5][2] = {{0, 0}, {1, 1}, {0, 1}, {0, 2}, {1, 2}};
        PreparedT<S>     out;
        prepare_hermitian3_generic<S>(p.mix, out.common);
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) {
            for (int x = 0; x < 3; x++) out.a[i][j][x] = p.a[i][j][x];
            for (int q = 0; q < 5; q++) out.c[i][j][q] = p.c[i][j][cc[q][0]][cc[q][1]];
          }
        out.chi       = p.chi * M_PI / 180.0;
        out.zen       = p.zenith * M_PI / 180.0;
        out.azi       = p.azimuth * M_PI / 180.0;
        out.fixed_dir = p.fixed_dir;
        out.sw        = std::sin(kOmegaSidereal * p.time);
        out.cw        = std::cos(kOmegaSidereal * p.time);
        fixed_direction(out.chi, out.zen, out.azi, out.Nfix);
        return out;
      }

      static Prepared prepare(const Params& p) { return prepare_generic<R>(cast<R>(p)); }

      /// Direction factors (PMNS_SiderealLIV::SetNeutrinoDirection).
      template <class S>
      OPG_HD OPG_INLINE static void direction(const PreparedT<S>& P, double zen, double azi,
                                              R n[3])
      {
        using std::cos;
        using std::sin;
        const double chi = P.chi;
        n[0] = R(cos(chi) * sin(zen) * cos(azi) + sin(chi) * cos(zen));
        n[1] = R(sin(zen) * sin(azi));
        n[2] = R(-sin(chi) * sin(zen) * cos(azi) + cos(chi) * cos(zen));
      }
      /// direction() before the conversion to R.
      static void fixed_direction(double chi, double zen, double azi, double n[3])
      {
        using std::cos;
        using std::sin;
        n[0] = cos(chi) * sin(zen) * cos(azi) + sin(chi) * cos(zen);
        n[1] = sin(zen) * sin(azi);
        n[2] = -sin(chi) * sin(zen) * cos(azi) + cos(chi) * cos(zen);
      }

      // --- analytic bin averages (avg/analytic.h) -------------------------------
      // A fixed path with the direction and sidereal time of the prepared
      // state (SetNeutrinoDirection, SetTimeHours; per batch point, the
      // point's). H = Hms/2E + V_cc + (aT terms) is affine in 1/E with
      // A = Hms/2; the cT terms grow as E: A = dH/du is then taken at each
      // sub-bin (analytic_vacuum_at; AnalyticAvgOptions::growth, n = 1).
      static constexpr bool analytic_avg             = true;
      static constexpr bool analytic_vacuum_term     = true;
      static constexpr bool analytic_own_hamiltonian = true;
      static constexpr bool analytic_energy_vacuum   = true;

      /// The state of a fixed path (as initial(P, nubar)) for any scalar type.
      template <class S> OPG_HD OPG_INLINE static State fixed_state(const PreparedT<S>& P)
      {
        State st;
        OPG_UNROLL
        for (int i = 0; i < 3; i++) st.N[i] = R(P.Nfix[i]);
        st.sw = R(P.sw);
        st.cw = R(P.cw);
        return st;
      }
      template <class S, class Seg>
      OPG_HD OPG_INLINE static void analytic_hamiltonian(const PreparedT<S>& P, R E, bool nubar,
                                                         const Seg& s, Mat<3, S>& H)
      {
        hamiltonian(P, fixed_state(P), E, nubar, s, H);
      }
      /// The 1/E coefficient of hamiltonian(), E in GeV (upper triangle).
      template <class S, class Seg>
      OPG_HD OPG_INLINE static void analytic_vacuum(const PreparedT<S>& P, bool nubar,
                                                    const Seg&, Mat<3, S>& A)
      {
        const S lv = S(2 * R(constants::kGeV2eV));
        OPG_UNROLL
        for (int i = 0; i < 3; i++)
          OPG_UNROLL
        for (int j = i; j < 3; j++) {
          A(i, j) = P.common.Hms(i, j) / lv;
          if (nubar && j > i) A(i, j) = conj(A(i, j));
        }
      }
      /// dH/du at energy E (GeV), u = 1/E (upper triangle), with the fixed
      /// direction and time: Hms / 2 GeV - E^2 X, the cT terms of
      /// hamiltonian() being E X.
      template <class S, class Seg>
      OPG_HD OPG_INLINE static void analytic_vacuum_at(const PreparedT<S>& P, R E, bool nubar,
                                                       const Seg& seg, Mat<3, S>& A)
      {
        analytic_vacuum(P, nubar, seg, A);
        const State st = fixed_state(P);
        const R     sw = st.sw, cw = st.cw;
        const R     ev = R(constants::kGeV2eV);
        const R     N0 = st.N[0], N1 = st.N[1], N2 = st.N[2];
        const R     f  = -E * E;
        OPG_UNROLL
        for (int i = 0; i < 3; i++)
          OPG_UNROLL
        for (int j = i; j < 3; j++) {
          const S& c00 = P.c[i][j][0];
          const S& c11 = P.c[i][j][1];
          const S& c01 = P.c[i][j][2];
          const S& c02 = P.c[i][j][3];
          const S& c12 = P.c[i][j][4];
          const S  As1 = ev * (R(2) * N1 * N2 * c02 - R(2) * N0 * N2 * c12);
          const S  Ac1 = ev * (R(-2) * N0 * N2 * c02 - R(2) * N1 * N2 * c12);
          const S  Bs1 = ev * (N0 * N1 * (c00 - c11) - (N0 * N0 - N1 * N1) * c01);
          const S  Bc1 =
              ev * (R(-0.5) * (N0 * N0 - N1 * N1) * (c00 - c11) - R(2.0) * N0 * N1 * c01);
          const S X = As1 * sw + Ac1 * cw + Bs1 * R(2) * sw * cw + Bc1 * (cw * cw - sw * sw);
          A(i, j).re += f * X;  // real: unchanged by the conjugation for antineutrinos
        }
      }

      /// The cT terms (~ E, bit 0) if P uses them (values, and with dual
      /// numbers the derivative directions).
      template <class S> static unsigned analytic_growth(const PreparedT<S>& P)
      {
        for (int i = 0; i < 3; i++)
          for (int j = i; j < 3; j++)
            for (int q = 0; q < 5; q++)
              if (!is_exact_zero(P.c[i][j][q])) return 1u;
        return 0u;
      }

      /// Port of PMNS_SiderealLIV::UpdateHam (upper triangle + diagonal), for
      /// any scalar type S of the prepared state and segment type Seg.
      template <class S, class Seg>
      OPG_HD OPG_INLINE static void hamiltonian(const PreparedT<S>& P, const State& st, R E,
                                                bool nubar, const Seg& s, Mat<3, S>& H)
      {
        const S lv = S(2 * R(constants::kGeV2eV) * E);  // 2*E in eV
        const Mat<3, S>& Hms = P.common.Hms;
        OPG_UNROLL
        for (int i = 0; i < 3; i++)
          OPG_UNROLL
        for (int j = i; j < 3; j++) H(i, j) = Hms(i, j) / lv;

        // matter potential (kK2 * sqrt2 * Gf * rho * zoa, in this order)
        S kr2GNe = P.common.vfac;
        kr2GNe *= s.density;
        kr2GNe *= s.zoa;
        if (!nubar)
          H(0, 0).re += kr2GNe;
        else
          H(0, 0).re -= kr2GNe;

        {
          const R sw = st.sw, cw = st.cw;
          const R ev   = R(constants::kGeV2eV);
          const R sign = nubar ? -ev : ev;
          const R N0 = st.N[0], N1 = st.N[1], N2 = st.N[2];
          OPG_UNROLL
          for (int i = 0; i < 3; i++)
            OPG_UNROLL
          for (int j = i; j < 3; j++) {
            const S& a0  = P.a[i][j][0];
            const S& a1  = P.a[i][j][1];
            const S& a2  = P.a[i][j][2];
            const S& c00 = P.c[i][j][0];
            const S& c11 = P.c[i][j][1];
            const S& c01 = P.c[i][j][2];
            const S& c02 = P.c[i][j][3];
            const S& c12 = P.c[i][j][4];

            const S C0  = -sign * a2 * N2;
            const S As0 = sign * (a0 * N1 - a1 * N0);
            const S Ac0 = -sign * (a0 * N0 + a1 * N1);
            // cT terms: CPT-even (no sign flip for antineutrinos)
            const S As1 = ev * (R(2) * N1 * N2 * c02 - R(2) * N0 * N2 * c12);
            const S Ac1 = ev * (R(-2) * N0 * N2 * c02 - R(2) * N1 * N2 * c12);
            const S Bs1 = ev * (N0 * N1 * (c00 - c11) - (N0 * N0 - N1 * N1) * c01);
            const S Bs  = E * Bs1;
            const S Bc1 = ev * (R(-0.5) * (N0 * N0 - N1 * N1) * (c00 - c11) -
                                R(2.0) * N0 * N1 * c01);
            const S Bc  = E * Bc1;
            const S As  = As0 + E * As1;
            const S Ac  = Ac0 + E * Ac1;
            const S liv_term =
                C0 + As * sw + Ac * cw + Bs * R(2) * sw * cw + Bc * (cw * cw - sw * sw);
            H(i, j).re += liv_term;
          }
        }

        // Conjugate Hamiltonian for antineutrinos
        if (nubar) {
          OPG_UNROLL
          for (int i = 0; i < 3; i++)
            OPG_UNROLL
          for (int j = i + 1; j < 3; j++) H(i, j) = conj(H(i, j));
        }
      }

      // --- states --------------------------------------------------------------
      /// Fixed direction (fixed paths).
      OPG_HD OPG_INLINE static State initial(const Prepared& P, bool)
      {
        State st;
        st.S = Mat<3, R>::identity();
        direction(P, P.zen, P.azi, st.N);
        st.sw = R(P.sw);
        st.cw = R(P.cw);
        return st;
      }
      /// Zenith of an Earth path with direction cosZ, unless fixed (as
      /// SetNeutrinoDirection(acos(cosZ) [deg], azimuth)).
      OPG_HD OPG_INLINE static double path_zenith(const Prepared& P, R cosZ)
      {
        using std::acos;
        const double zdeg = acos(double(cosZ)) * 180.0 / M_PI;
        return P.fixed_dir ? P.zen : zdeg * M_PI / 180.0;
      }
      /// Earth path with direction cosZ.
      OPG_HD OPG_INLINE static State initial(const Prepared& P, bool, R cosZ)
      {
        State st;
        st.S = Mat<3, R>::identity();
        direction(P, path_zenith(P, cosZ), P.azi, st.N);
        st.sw = R(P.sw);
        st.cw = R(P.cw);
        return st;
      }
      /// Event with its own azimuth ex[0] [deg] and sidereal time ex[1] [h].
      OPG_HD OPG_INLINE static State initial(const Prepared& P, bool, R cosZ, const R* ex)
      {
        using std::cos;
        using std::sin;
        State st;
        st.S = Mat<3, R>::identity();
        direction(P, path_zenith(P, cosZ), double(ex[0]) * M_PI / 180.0, st.N);
        st.sw = R(sin(kOmegaSidereal * double(ex[1])));
        st.cw = R(cos(kOmegaSidereal * double(ex[1])));
        return st;
      }

      /// Eigensystem of a segment (PMNS_SiderealLIV::SolveHam: always
      /// PMNS_Fast::SolveHamMatter, also in vacuum).
      OPG_HD OPG_INLINE static void eigen(const Prepared& P, const State& st, R E, bool nubar,
                                          const Segment<R>& s, Mat<3, R>& V, R lam[3])
      {
        Mat<3, R> H;
        hamiltonian(P, st, E, nubar, s, H);
        diagonalize3(H, V, lam);
      }

      OPG_HD OPG_INLINE static void step(const Prepared& P, R E, bool nubar,
                                         const Segment<R>& s, State& st)
      {
        Mat<3, R> V;
        R         lam[3];
        eigen(P, st, E, nubar, s, V, lam);
        apply_eigen_step<3, R>(V, lam, length_in_eV(s.length), st.S);
      }

      OPG_HD OPG_INLINE static void finalize(const Prepared&, bool, State&) {}

      template <class Rr>
      OPG_HD OPG_INLINE static void store_probs(const State& st, Rr* out, size_t stride)
      {
        opg::store_probs<3, Rr>(st.S, out, stride);
      }

      // --- gradients ---------------------------------------------------------
      template <int K>
      OPG_HD OPG_INLINE static void initial_grad(const PreparedT<Dual<R, K>>&, bool,
                                                 State (&dS)[K])
      {
        OPG_UNROLL
        for (int k = 0; k < K; k++) {
          dS[k].S = Mat<3, R>::zero();
          dS[k].N[0] = dS[k].N[1] = dS[k].N[2] = R(0);
          dS[k].sw = dS[k].cw = R(0);
        }
      }

      template <int K>
      OPG_HD OPG_INLINE static void step_grad(const Prepared&               P,
                                              const PreparedT<Dual<R, K>>& PD,
                                              R E, bool nubar,
                                              const SegmentZ<R, Dual<R, K>>& sz,
                                              State& st, State (&dS)[K])
      {
        const Segment<R> s{sz.length, sz.density.v, sz.zoa.v, sz.layer};
        Mat<3, R>        V;
        R                lam[3];
        eigen(P, st, E, nubar, s, V, lam);

        Mat<3, Dual<R, K>> HD;
        hamiltonian(PD, st, E, nubar, sz, HD);

        Mat<3, R> dSm[K];
        OPG_UNROLL
        for (int k = 0; k < K; k++) dSm[k] = dS[k].S;
        eigen_step_grad<3, R, K>(V, lam, length_in_eV(s.length), HD, st.S, dSm);
        OPG_UNROLL
        for (int k = 0; k < K; k++) dS[k].S = dSm[k];
      }

      template <int K>
      OPG_HD OPG_INLINE static void finalize_grad(const Prepared&,
                                                  const PreparedT<Dual<R, K>>&, bool,
                                                  State&, State (&)[K])
      {
      }

      template <int K>
      OPG_HD OPG_INLINE static void store_grads(const State& S, const State (&dS)[K],
                                                int count, R* out, size_t stride)
      {
        Mat<3, R> d[K];
        OPG_UNROLL
        for (int k = 0; k < K; k++) d[k] = dS[k].S;
        opg::store_grads<3, R, K>(S.S, d, count, out, stride);
      }

      template <int K>
      OPG_HD OPG_INLINE static void contract_grads(const State& S, const State (&dS)[K],
                                                   const R* w, size_t stride, R (&acc)[K])
      {
        Mat<3, R> d[K];
        OPG_UNROLL
        for (int k = 0; k < K; k++) d[k] = dS[k].S;
        opg::contract_grads<3, R, K>(S.S, d, w, stride, acc);
      }

      // --- reverse mode (physics/adjoint.h) ------------------------------------
      // The hamiltonian depends on the path state (direction, sidereal
      // phase), which the segment cotangent keeps for the contractions.
      static constexpr bool has_adjoint = true;
      struct AdjSeg {
          Mat<3, R> Hb;
          State     st;
      };
      // affine in density and density * Z/A on every segment
      static constexpr bool adj_affine = true;
      OPG_HD OPG_INLINE static const Mat<3, R>& adj_hbar(const AdjSeg& G) { return G.Hb; }
      OPG_HD OPG_INLINE static bool adj_affine_segment(const Segment<R>& s, R& rho)
      {
        rho = s.density;
        return true;
      }
      template <class S>
      OPG_HD OPG_INLINE static void adj_hamiltonian(const PreparedT<S>& P, const State& st,
                                                    R E, bool nubar, S rho, S zoa,
                                                    Mat<3, S>& H)
      {
        const SegmentZ<R, S> s{R(0), rho, zoa, -1};
        hamiltonian(P, st, E, nubar, s, H);
      }
      OPG_HD OPG_INLINE static void adj_final(const Prepared&, bool, const State& S,
                                              const R* w, size_t stride, State& lam)
      {
        lam = S;
        amplitude_adj_final<3, R>(S.S, w, stride, lam.S);
      }
      OPG_HD OPG_INLINE static void adj_step(const Prepared& P, R E, bool nubar,
                                             const Segment<R>& s, const State& S, State& lam,
                                             AdjSeg& G)
      {
        Mat<3, R> V;
        R         l[3];
        eigen(P, S, E, nubar, s, V, l);
        eigen_step_adj<3, R>(V, l, length_in_eV(s.length), S.S, lam.S, G.Hb);
        G.st = S;
      }
      template <int K>
      OPG_HD OPG_INLINE static void adj_contract_step(const PreparedT<Dual<R, K>>& PD, R E,
                                                      bool nubar,
                                                      const SegmentZ<R, Dual<R, K>>& sz,
                                                      const AdjSeg& G, R (&acc)[K])
      {
        Mat<3, Dual<R, K>> HD;
        hamiltonian(PD, G.st, E, nubar, sz, HD);
        contract_hbar<3, R, K>(G.Hb, HD, acc);
      }
      template <int K>
      OPG_HD OPG_INLINE static void adj_contract_initial(const PreparedT<Dual<R, K>>&, bool,
                                                         const State&, R (&)[K])
      {
      }
      template <int K>
      OPG_HD OPG_INLINE static void adj_contract_final(const PreparedT<Dual<R, K>>&, bool,
                                                       const State&, const R*, size_t,
                                                       R (&)[K])
      {
      }
  };

} // namespace opg

#endif
