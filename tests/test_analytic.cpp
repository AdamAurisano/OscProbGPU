// Analytic bin averages (avg/analytic.h, after OscProb's PMNS_Maltoni).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "doctest.h"

#include "maltoni_reference.h"
#include "opg/propagator.h"
#include "variants.h"

namespace antest {

  using Sterile = opg::Sterile<double>;
  using Fast    = opg::Fast<double>;
  using NSI     = opg::NSI<double>;
  using opg::BinVar;
  using opg::EMeasure;
  template <class R> using Path = std::vector<opg::Segment<R>>;

  /// NOvA-like 3+1 point (PISCES validation set).
  inline Sterile::Params nova_sterile(double dm41, double th14, bool io = false)
  {
    Sterile::Params p;
    p.mix.SetAngle(1, 2, 0.5872);
    p.mix.SetAngle(1, 3, 0.1485);
    p.mix.SetAngle(2, 3, 0.8);
    p.mix.SetAngle(1, 4, th14);
    p.mix.SetAngle(2, 4, std::asin(std::sqrt(0.05)));
    p.mix.SetAngle(3, 4, std::asin(std::sqrt(0.1)));
    p.mix.SetDelta(1, 3, 1.0);
    p.mix.SetDelta(1, 4, 0.3);
    p.mix.SetDelta(2, 4, M_PI / 2);
    p.mix.SetDm(2, 7.5e-5);
    p.mix.SetDm(3, io ? -2.45e-3 : 2.5e-3);
    p.mix.SetDm(4, dm41);
    return p;
  }

  /// Weight of the averaging measure as a function of u = 1/E.
  inline double measure_weight(EMeasure m, double u)
  {
    return m == EMeasure::Linear ? 1 / (u * u) : m == EMeasure::Log ? 1 / u : 1.0;
  }

  /// Brute-force averages out[a][b][bin] over 1/E bins [ulo, uhi]: composite
  /// 16-node GL in u with panels of at most dphi = 0.5 rad of the fastest
  /// phase (rate = max |dm^2| L / 2 per unit u).
  template <class Model>
  std::vector<double> brute(opg::Propagator<Model>& prop, const std::vector<double>& ulo,
                            const std::vector<double>& uhi, const Path<double>& path,
                            bool nubar, EMeasure m, double maxdm)
  {
    double L = 0;
    for (auto& s : path) L += s.length;
    const double         rate = maxdm * opg::length_in_eV(L) / (2 * opg::constants::kGeV2eV);
    opg::GaussLegendre   gl(16);
    std::vector<double>  x, w;
    const size_t         nb = ulo.size(), nch = size_t(Model::N) * Model::N;
    std::vector<double>  out(nch * nb);
    for (size_t b = 0; b < nb; b++) {
      const int np = int(std::ceil((uhi[b] - ulo[b]) * rate / 0.5)) + 4;
      std::vector<double> E, W;
      double              wsum = 0;
      for (int k = 0; k < np; k++) {
        gl.map(ulo[b] + (uhi[b] - ulo[b]) * k / np, ulo[b] + (uhi[b] - ulo[b]) * (k + 1) / np,
               x, w);
        for (int i = 0; i < 16; i++) {
          E.push_back(1 / x[i]);
          W.push_back(w[i] * measure_weight(m, x[i]));
          wsum += W.back();
        }
      }
      auto P = prop.prob_path(E, path, nubar);
      for (size_t ch = 0; ch < nch; ch++) {
        double acc = 0;
        for (size_t i = 0; i < E.size(); i++) acc += W[i] * P[ch * E.size() + i];
        out[ch * nb + b] = acc / wsum;
      }
    }
    return out;
  }

  inline double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b)
  {
    REQUIRE(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
  }

  /// NOvA FD true-energy bins (E edges), without the clamped first bin.
  inline std::vector<double> fd_edges()
  {
    std::vector<double> e;
    for (double ie = 1 / 0.3; ie > 1 / 44.7; ie -= 0.02237) e.push_back(1 / ie);
    e.push_back(44.7);
    e.push_back(120);
    return e;
  }

  /// u = 1/E bins of ascending E edges.
  inline void e_to_u(const std::vector<double>& e, std::vector<double>& lo,
                     std::vector<double>& hi)
  {
    lo.clear();
    hi.clear();
    for (size_t b = 0; b + 1 < e.size(); b++) {
      lo.push_back(1 / e[b + 1]);
      hi.push_back(1 / e[b]);
    }
  }

} // namespace antest

using namespace antest;

TEST_CASE("Analytic averages agree with OscProb PMNS_Maltoni on its sub-bins")
{
  // OscProb's AvgProbLoE: n = ceil(3 (dLoE/LoE)^0.8 LoE^0.3) sub-bins uniform
  // in L/E, weights 1 / LoE_k^2 (default precision 1e-4).
  auto run = [](auto& prop, double L, double rho, const double* loe, const double* dloe,
                size_t nb, const double* ref, const char* name) {
    using Prop = std::remove_reference_t<decltype(prop)>;
    constexpr int N = Prop::N;
    std::vector<opg::AnalyticSubBin> sub;
    for (size_t b = 0; b < nb; b++) {
      const int n = int(std::ceil(3 * std::pow(dloe[b] / loe[b], 0.8) * std::pow(loe[b], 0.3)));
      for (int k = 0; k < n; k++) {
        const double c = loe[b] - dloe[b] / 2 + (k + 0.5) * dloe[b] / n;
        sub.push_back({int(b), c / L, dloe[b] / n / (2 * L), 1 / (c * c), 0});
      }
    }
    const Path<double> path{{L, rho, 0.5, 0}};
    double             m = 0;
    for (int nubar = 0; nubar < 2; nubar++) {
      auto P = prop.avg_path_analytic_subbins(sub, nb, path, nubar);
      for (size_t b = 0; b < nb; b++)
        for (int a = 0; a < N; a++)
          for (int c = 0; c < N; c++)
            m = std::max(m, std::fabs(P[(a * N + c) * nb + b] -
                                      ref[((nubar * nb + b) * N + a) * N + c]));
    }
    MESSAGE(std::string(name) << ": max |opg - OscProb Maltoni| = " << m);
    CHECK(m < 1e-12);
  };

  opg::Propagator<Sterile> ps;
  Sterile::Params          sp;
  sp.mix = variants::sterile_phases_mix();
  ps.set_params(sp);
  run(ps, 810, 2.84, maltoni_ref::sterile_fd_loe, maltoni_ref::sterile_fd_dloe, 5,
      maltoni_ref::sterile_fd, "sterile_fd");
  sp.mix = variants::sterile_mix();
  ps.set_params(sp);
  run(ps, 1, 2.84, maltoni_ref::sterile_nd_loe, maltoni_ref::sterile_nd_dloe, 3,
      maltoni_ref::sterile_nd, "sterile_nd");
  opg::Propagator<Fast> pf;
  Fast::Params          fp;
  fp.mix = variants::nominal_mix<3>();
  pf.set_params(fp);
  run(pf, 1300, 2.8, maltoni_ref::fast_1300_loe, maltoni_ref::fast_1300_dloe, 4,
      maltoni_ref::fast_1300, "fast_1300");
}

TEST_CASE("Analytic averages match brute-force GL (NOvA FD and ND, 3+1)")
{
  opg::Propagator<Sterile> prop;
  const auto               fe = fd_edges();
  std::vector<double>      flo, fhi;
  e_to_u(fe, flo, fhi);
  std::vector<double> nde, nlo, nhi;  // ND: 400 log bins in L/E, L = 1 km
  for (int i = 0; i <= 400; i++) nde.push_back(0.005 * std::pow(1000.0, i / 400.0));
  for (int i = 0; i < 400; i++) { nlo.push_back(nde[i]); nhi.push_back(nde[i + 1]); }
  const Path<double> fd{{810, 2.84, 0.5, 0}}, nd{{1, 2.84, 0.5, 0}};
  for (double dm41 : {1e-3, 0.3, 30.0}) {
    for (int nubar = 0; nubar < 2; nubar++) {
      prop.set_params(nova_sterile(dm41, 0.1, nubar));  // IO for antineutrinos
      const double maxdm = std::max(dm41, 2.5e-3);
      auto a = prop.avg_path_analytic(fe, fd, nubar, EMeasure::InvE, BinVar::E);
      auto r = brute(prop, flo, fhi, fd, nubar, EMeasure::InvE, maxdm);
      const double efd = max_abs_diff(a, r);
      a = prop.avg_path_analytic(nde, nd, nubar, EMeasure::InvE, BinVar::LoE);
      r = brute(prop, nlo, nhi, nd, nubar, EMeasure::InvE, maxdm);
      const double end = max_abs_diff(a, r);
      MESSAGE("dm41 = " << dm41 << " nubar = " << nubar << ": FD " << efd << ", ND " << end);
      CHECK(efd < 3e-6);
      CHECK(end < 1e-8);
    }
  }
}

TEST_CASE("Analytic averages: measures, multi-segment paths, vacuum, other models")
{
  const std::vector<double> E{0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 20.0};
  std::vector<double>       lo, hi;
  e_to_u(E, lo, hi);

  SUBCASE("Fast: E, log E and 1/E measures, 3 segments")
  {
    opg::Propagator<Fast> prop;
    Fast::Params          p;
    p.mix = variants::nominal_mix<3>();
    prop.set_params(p);
    const Path<double> path{{1000, 2, 0.5, 0}, {1000, 4, 0.5, 1}, {1000, 2, 0.5, 0}};
    for (auto m : {EMeasure::Linear, EMeasure::Log, EMeasure::InvE})
      for (int nubar = 0; nubar < 2; nubar++) {
        auto   a = prop.avg_path_analytic(E, path, nubar, m);
        double d = max_abs_diff(a, brute(prop, lo, hi, path, nubar, m, 2.6e-3));
        MESSAGE("measure " << int(m) << " nubar " << nubar << ": " << d);
        CHECK(d < 3e-6);
      }
  }
  SUBCASE("NSI on 1300 km")
  {
    opg::Propagator<NSI> prop;
    prop.set_params(variants::nsi());
    const Path<double> path{{1300, 2.8, 0.5, 0}};
    auto   a = prop.avg_path_analytic(E, path, false, EMeasure::Linear);
    double d = max_abs_diff(a, brute(prop, lo, hi, path, false, EMeasure::Linear, 2.6e-3));
    MESSAGE("NSI: " << d);
    CHECK(d < 3e-6);
  }
  SUBCASE("Vacuum: exact with one sub-bin per bin")
  {
    opg::Propagator<Sterile> prop;
    prop.set_params(nova_sterile(1.0, 0.1));
    const Path<double>      path{{810, 0, 0.5, 0}};
    opg::AnalyticAvgOptions opt;
    opt.nsub = 1;
    auto   a = prop.avg_path_analytic(E, path, false, EMeasure::InvE, BinVar::E, opt);
    double d = max_abs_diff(a, brute(prop, lo, hi, path, false, EMeasure::InvE, 1.0));
    MESSAGE("vacuum: " << d);
    CHECK(d < 1e-11);
  }
  SUBCASE("Sub-bins, edges in L/E, threads")
  {
    opg::Propagator<Sterile> prop;
    prop.set_params(nova_sterile(1.0, 0.1));
    const Path<double>  path{{810, 2.84, 0.5, 0}};
    std::vector<double> X;  // the same bins in L/E
    for (size_t i = E.size(); i-- > 0;) X.push_back(810 / E[i]);
    auto a = prop.avg_path_analytic(E, path, false, EMeasure::InvE, BinVar::E);
    auto b = prop.avg_path_analytic(X, path, false, EMeasure::InvE, BinVar::LoE);
    const size_t nb = E.size() - 1;
    double       d  = 0;
    for (size_t ch = 0; ch < 16; ch++)
      for (size_t i = 0; i < nb; i++)
        d = std::max(d, std::fabs(a[ch * nb + i] - b[ch * nb + (nb - 1 - i)]));
    CHECK(d < 1e-14);
    opg::AnalyticAvgOptions one;
    one.threads = 1;
    CHECK(prop.avg_path_analytic(E, path, false, EMeasure::InvE, BinVar::E, one) == a);
    // r = sqrt(1e-6 / (0.01 sum V L)), geometric
    auto sub = opg::Propagator<Sterile>::analytic_subbins(E, path, EMeasure::InvE, BinVar::E);
    CHECK(sub.size() > E.size());
    CHECK_THROWS_AS(prop.avg_path_analytic({1.0, 0.5}, path, false), std::invalid_argument);
  }
}

#ifndef OPG_DISABLE_GRADIENTS
namespace antest {

  template <class Model> struct LongDouble;
  template <template <class> class M, class R> struct LongDouble<M<R>> {
      using type = M<long double>;
  };
  template <> struct LongDouble<opg::Sterile<double, 5>> {
      using type = opg::Sterile<long double, 5>;
  };
  template <> struct LongDouble<opg::Sterile<double, 6>> {
      using type = opg::Sterile<long double, 6>;
  };

  /// dP/dp of the analytic averages vs 4-point central differences in long
  /// double (prepared state built in long double from the shifted
  /// parameters). Steps: 1e-3 for angles and phases, 1e-3 / (1.267 xmax)
  /// for splittings (xmax = largest L/E in the bins). Returns the largest
  /// error relative to max(max |dP/dp|, floor) over parameters. sel: the
  /// parameters (default selection if empty); step: the step of a
  /// parameter (if > 0) instead of the rule above.
  template <class Model>
  double check_grad(const typename Model::Params& p, const std::vector<opg::AnalyticSubBin>& sub,
                    size_t nb, const Path<double>& path, bool nubar, double xmax,
                    const char* label, const std::vector<std::string>& sel = {},
                    const std::function<double(const std::string&)>& step = {},
                    const opg::AnalyticAvgOptions& opt = {})
  {
    using ML = typename LongDouble<Model>::type;
    opg::Propagator<Model> prop;
    prop.set_params(p);
    if (sel.empty()) prop.set_gradient_params();
    else prop.set_gradient_params(sel);
    std::vector<double> P, dP;
    prop.avg_path_analytic_subbins_grad(sub, nb, path, nubar, P, dP, opt);
    CHECK(prop.avg_path_analytic_subbins(sub, nb, path, nubar, opt) == P);

    Path<long double> pl;
    for (auto& s : path) pl.push_back({s.length, s.density, s.zoa, s.layer});
    const auto   all   = Model::param_names();
    const auto   names = prop.gradient_params();
    const size_t n     = size_t(Model::N) * Model::N * nb;
    double       worst = 0;
    for (size_t ip = 0; ip < names.size(); ip++) {
      const int idx = int(std::find(all.begin(), all.end(), names[ip]) - all.begin());
      auto base        = ML::template cast<long double>(p);
      const long double v = ML::template param_ref<long double>(base, idx);
      const bool        dm = names[ip].rfind("dm", 0) == 0;
      const double      hs = step ? step(names[ip]) : 0.0;
      const long double h  = hs > 0 ? hs : dm ? 1e-3 / (1.267 * xmax) : 1e-3;
      auto ev = [&](int s) {
        auto q = base;
        ML::template param_ref<long double>(q, idx) = v + s * h;
        std::vector<long double> o;
        opg::analytic::average<ML>(ML::template prepare_generic<long double>(q), nullptr, 0,
                                   sub, nb, pl, nubar, opt, o, nullptr);
        return o;
      };
      auto   a = ev(-2), b = ev(-1), c = ev(1), d = ev(2);
      double emax = 0, gmax = 0;
      for (size_t i = 0; i < n; i++) {
        const double fd = double((a[i] - 8 * b[i] + 8 * c[i] - d[i]) / (12 * h));
        emax            = std::max(emax, std::fabs(fd - dP[ip * n + i]));
        gmax            = std::max(gmax, std::fabs(fd));
      }
      const double rel = emax / std::max(gmax, dm ? 10.0 : 1e-3);
      worst            = std::max(worst, rel);
      if (rel > 1e-6)
        MESSAGE(std::string(label) << " " << names[ip] << ": max|dP| " << gmax << ", error " << emax);
    }
    MESSAGE(std::string(label) << ": worst relative gradient error " << worst);
    return worst;
  }

} // namespace antest

TEST_CASE("Analytic average gradients match long-double finite differences")
{
  const auto          fe = fd_edges();
  std::vector<double> fsub(fe.begin(), fe.begin() + 30);  // 0.3 .. ~0.6 GeV
  fsub.push_back(5);
  fsub.push_back(44.7);
  fsub.push_back(120);
  const Path<double> fd{{810, 2.84, 0.5, 0}}, nd{{1, 2.84, 0.5, 0}};
  auto fs = opg::Propagator<Sterile>::analytic_subbins(fsub, fd, EMeasure::InvE, BinVar::E);
  std::vector<double> nde;
  for (int i = 0; i <= 40; i++) nde.push_back(0.005 * std::pow(1000.0, i / 40.0));
  auto ns = opg::Propagator<Sterile>::analytic_subbins(nde, nd, EMeasure::InvE, BinVar::LoE);

  for (double dm41 : {1e-3, 2.5e-3, 1.0, 100.0})
    for (double th14 : {0.0, 0.1}) {
      char label[64];
      std::snprintf(label, sizeof label, "FD dm41=%g th14=%g", dm41, th14);
      CHECK(check_grad<Sterile>(nova_sterile(dm41, th14), fs, fsub.size() - 1, fd, false,
                                810 / 0.3, label) < 1e-6);
      std::snprintf(label, sizeof label, "ND dm41=%g th14=%g", dm41, th14);
      CHECK(check_grad<Sterile>(nova_sterile(dm41, th14, true), ns, nde.size() - 1, nd, true,
                                5, label) < 1e-6);
    }

  // Linear-in-E weight (beta != 0), multi-segment path, 3 flavours
  const std::vector<double> E{0.5, 1.0, 2.0, 5.0, 20.0};
  const Path<double> tp{{1000, 2, 0.5, 0}, {1000, 4, 0.5, 1}, {1000, 2, 0.5, 0}};
  auto sub = opg::Propagator<Fast>::analytic_subbins(E, tp, EMeasure::Linear, BinVar::E);
  Fast::Params fp;
  fp.mix = variants::nominal_mix<3>();
  CHECK(check_grad<Fast>(fp, sub, E.size() - 1, tp, false, 3000 / 0.5, "Fast 3 segments") <
        1e-6);
  CHECK(check_grad<NSI>(variants::nsi_phases(), sub, E.size() - 1, tp, true, 3000 / 0.5,
                        "NSI 3 segments") < 1e-6);
}

TEST_CASE("Analytic averages are smooth through the fade-out of fast pairs")
{
  // Clamped FD bin [1e-5, 0.3] GeV (L/E up to 8.1e7 km/GeV): sterile pairs
  // pass through the fade region. Check the dm41 derivative there.
  const Path<double>        fd{{810, 2.84, 0.5, 0}};
  const std::vector<double> e{1e-5, 0.3};
  auto sub = opg::Propagator<Sterile>::analytic_subbins(e, fd, EMeasure::InvE, BinVar::E);
  CHECK(check_grad<Sterile>(nova_sterile(10, 0.1), sub, 1, fd, false, 8.1e7,
                            "clamped bin dm41=10") < 1e-4);
}
#endif

#ifndef OPG_DISABLE_GRADIENTS
TEST_CASE("Analytic average gradients with respect to Earth density and Z/A")
{
  // Two segments of layer types 0 and 1: d/d ln rho_t and d/d zoa_t.
  opg::Propagator<Sterile> prop;
  prop.set_params(nova_sterile(1.0, 0.1));
  prop.set_gradient_params({"th24", "zoa_0", "rho_0", "zoa_1", "rho_1"});
  const Path<double>        path{{400, 2.6, 0.49, 0}, {410, 3.1, 0.5, 1}};
  const std::vector<double> E{0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 20.0};
  const size_t              nb = E.size() - 1, n = 16 * nb;
  std::vector<double>       P, dP;
  prop.avg_path_analytic_grad(E, path, true, P, dP, EMeasure::InvE);
  const auto sub = opg::Propagator<Sterile>::analytic_subbins(E, path, EMeasure::InvE, BinVar::E);
  using ML       = opg::Sterile<long double>;
  const auto pr  = ML::prepare(nova_sterile(1.0, 0.1));
  for (int q = 1; q < 5; q++) {
    const int  layer = (q - 1) / 2;
    const bool rho   = q % 2 == 0;
    auto       ev    = [&](int s) {
      const long double h = 1e-4;
      Path<long double> pl;
      for (auto& g : path) pl.push_back({g.length, g.density, g.zoa, g.layer});
      if (rho) pl[layer].density *= 1 + s * h;  // relative scale (d/d ln rho)
      else pl[layer].zoa += s * h;
      std::vector<long double> o;
      opg::analytic::average<ML>(pr, nullptr, 0, sub, nb, pl, true, opg::AnalyticAvgOptions{},
                                 o, nullptr);
      return o;
    };
    auto   a = ev(-2), b = ev(-1), c = ev(1), d = ev(2);
    double emax = 0, gmax = 0;
    for (size_t i = 0; i < n; i++) {
      const double fd = double((a[i] - 8 * b[i] + 8 * c[i] - d[i]) / (12 * 1e-4L));
      emax            = std::max(emax, std::fabs(fd - dP[q * n + i]));
      gmax            = std::max(gmax, std::fabs(fd));
    }
    MESSAGE(prop.gradient_params()[q] << ": max|dP| " << gmax << ", error " << emax);
    CHECK(emax < 1e-9 * std::max(gmax, 1e-3));
  }
}
#endif

#ifndef OPG_DISABLE_GRADIENTS
TEST_CASE("Batched analytic averages on the host equal per-point calls")
{
  opg::Propagator<Sterile> prop;
  prop.set_gradient_params({"th23", "th24", "th34", "d24", "dm31", "dm41"});
  const Path<double>        fd{{810, 2.84, 0.5, 0}};
  const std::vector<double> E{1e-5, 0.3, 0.5, 1.0, 2.0, 5.0, 44.7};
  std::vector<Sterile::Params> pts;
  for (double dm41 : {1e-3, 0.5, 30.0}) pts.push_back(nova_sterile(dm41, 0.1, dm41 > 1));
  auto b = prop.analytic_batch(E, fd, true, EMeasure::InvE, BinVar::E);
  CHECK_FALSE(b.on_device());
  std::vector<double> out, dout;
  prop.avg_path_analytic_batch(b, pts, out, &dout);
  const size_t nb = E.size() - 1, n = 16 * nb, nq = 6;
  for (size_t p = 0; p < pts.size(); p++) {
    prop.set_params(pts[p]);
    std::vector<double> P, dP;
    prop.avg_path_analytic_grad(E, fd, true, P, dP, EMeasure::InvE, BinVar::E);
    CHECK(std::equal(P.begin(), P.end(), out.begin() + p * n));
    CHECK(std::equal(dP.begin(), dP.end(), dout.begin() + p * nq * n));
  }
  std::vector<double> v;
  prop.avg_path_analytic_batch(b, pts, v);  // values only
  CHECK(v == out);
  double* none = nullptr;  // device output needs a handle on a GPU
  CHECK_THROWS_AS(prop.avg_path_analytic_batch(b, pts, out.data(), none), std::logic_error);
}
#endif

#ifndef OPG_DISABLE_GRADIENTS
namespace antest {
  /// 3+2 / 3+3 on top of the NOvA-like 3+1 point: dm51 (dm61 = 3 dm51),
  /// small mixing of the extra states with phases.
  template <int NF>
  typename opg::Sterile<double, NF>::Params nova_sterile_n(double dm41, double dm51,
                                                           bool io = false)
  {
    const auto                                p4 = nova_sterile(dm41, 0.1, io);
    typename opg::Sterile<double, NF>::Params p;
    for (int i = 0; i < 4; i++) {
      p.mix.dm[i] = p4.mix.dm[i];
      for (int j = 0; j < 4; j++) {
        p.mix.th[i][j]  = p4.mix.th[i][j];
        p.mix.dcp[i][j] = p4.mix.dcp[i][j];
      }
    }
    for (int j = 5; j <= NF; j++) {
      p.mix.SetDm(j, dm51 * (j == 5 ? 1 : 3));
      for (int i = 1; i < j; i++) p.mix.SetAngle(i, j, 0.03 * i + 0.02 * (j - 4));
      for (int i = 1; i + 1 < j; i++) p.mix.SetDelta(i, j, 0.4 * i - 0.7 * (j - 4));
    }
    return p;
  }

  template <int NF> void check_sterile_n_analytic()
  {
    using M = opg::Sterile<double, NF>;
    constexpr int NN = NF * NF;
    opg::Propagator<M> prop;
    const auto         fe = fd_edges();
    std::vector<double> flo, fhi;
    e_to_u(fe, flo, fhi);
    const Path<double> fd{{810, 2.84, 0.5, 0}}, two{{405, 2.84, 0.5, 0}, {405, 2.84, 0.5, 0}};
    const size_t       nb = fe.size() - 1;
    for (double dm : {1e-3, 0.3, 5.0}) {
      for (int nubar = 0; nubar < 2; nubar++) {
        prop.set_params(nova_sterile_n<NF>(dm, 1.3 * dm, nubar));
        auto a = prop.avg_path_analytic(fe, fd, nubar, EMeasure::InvE, BinVar::E);
        const double maxdm = std::max(3 * 1.3 * dm, 2.5e-3);
        const double e = max_abs_diff(a, brute(prop, flo, fhi, fd, nubar, EMeasure::InvE, maxdm));
        MESSAGE("Sterile N = " << NF << " dm41 = " << dm << " nubar = " << nubar
                               << ": analytic vs brute-force GL " << e);
        CHECK(e < 3e-6);
      }
      // gradients: long-double finite differences; fused one-segment path
      // vs the general path; batch vs single calls
      std::vector<double> fsub(fe.begin(), fe.begin() + 30);
      fsub.push_back(5);
      fsub.push_back(44.7);
      auto sub = opg::Propagator<M>::analytic_subbins(fsub, fd, EMeasure::InvE, BinVar::E);
      char label[64];
      std::snprintf(label, sizeof label, "Sterile N = %d, dm41 = %g", NF, dm);
      CHECK(check_grad<M>(nova_sterile_n<NF>(dm, 1.3 * dm), sub, fsub.size() - 1, fd, false,
                          810 / 0.3, label) < 1e-6);

      prop.set_params(nova_sterile_n<NF>(dm, 1.3 * dm));
      prop.set_gradient_params();
      auto sf = opg::Propagator<M>::analytic_subbins(fe, fd, EMeasure::InvE, BinVar::E);
      std::vector<double> P1, dP1, P2, dP2;
      prop.avg_path_analytic_subbins_grad(sf, nb, fd, false, P1, dP1);
      prop.avg_path_analytic_subbins_grad(sf, nb, two, false, P2, dP2);
      double sg = 10;
      for (double v : dP2) sg = std::max(sg, std::fabs(v));
      MESSAGE(label << ": fused vs general P " << max_abs_diff(P1, P2) << ", dP (rel) "
                    << max_abs_diff(dP1, dP2) / sg);
      CHECK(max_abs_diff(P1, P2) < 1e-11);
      CHECK(max_abs_diff(dP1, dP2) / sg < 1e-10);
    }
    prop.set_gradient_params({"th24", "th25", "dm41", "dm51"});
    std::vector<typename M::Params> pts;
    for (double dm : {1e-3, 0.5, 30.0}) pts.push_back(nova_sterile_n<NF>(dm, 2 * dm));
    auto b = prop.analytic_batch(fe, fd, false, EMeasure::InvE, BinVar::E);
    std::vector<double> out, dout;
    prop.avg_path_analytic_batch(b, pts, out, &dout);
    const size_t n = NN * nb;
    for (size_t p = 0; p < pts.size(); p++) {
      prop.set_params(pts[p]);
      std::vector<double> P, dP;
      prop.avg_path_analytic_grad(fe, fd, false, P, dP, EMeasure::InvE, BinVar::E);
      CHECK(std::equal(P.begin(), P.end(), out.begin() + p * n));
      CHECK(std::equal(dP.begin(), dP.end(), dout.begin() + p * 4 * n));
    }
  }
} // namespace antest

TEST_CASE("Analytic averages and gradients for 3+2 and 3+3")
{
  check_sterile_n_analytic<5>();
  check_sterile_n_analytic<6>();
}
#endif

#ifndef OPG_DISABLE_GRADIENTS
TEST_CASE("Analytic averages: fused one-segment path and initial-flavour rows")
{
  // One segment takes the fused path (cell_fused); the same path split in
  // two identical halves takes the general one.
  opg::Propagator<Sterile> prop;
  const Path<double> one{{810, 2.84, 0.5, 0}}, two{{405, 2.84, 0.5, 0}, {405, 2.84, 0.5, 0}};
  const auto         E = fd_edges();
  const size_t       nb = E.size() - 1, n = 16 * nb;
  auto sub = opg::Propagator<Sterile>::analytic_subbins(E, one, EMeasure::InvE, BinVar::E);
  for (double dm41 : {1e-3, 1.0, 100.0})
    for (int nubar = 0; nubar < 2; nubar++) {
      prop.set_params(nova_sterile(dm41, 0.1, nubar));
      std::vector<double> P1, dP1, P2, dP2;
      {
        // more parameters than one block of the fused contraction (FUSED_MAXP)
        auto names = prop.default_gradient_params();
        names.push_back("zoa_0");
        names.push_back("rho_0");
        REQUIRE(names.size() > size_t(opg::analytic::FUSED_MAXP));
        prop.set_gradient_params(names);
        prop.avg_path_analytic_subbins_grad(sub, nb, one, nubar, P1, dP1);
        prop.avg_path_analytic_subbins_grad(sub, nb, two, nubar, P2, dP2);
        double sg = 10;
        for (double v : dP2) sg = std::max(sg, std::fabs(v));
        MESSAGE("dm41 " << dm41 << " nubar " << nubar << ", " << names.size()
                        << " parameters: fused vs general dP (rel) " << max_abs_diff(dP1, dP2) / sg);
        CHECK(max_abs_diff(dP1, dP2) / sg < 1e-10);
      }
      prop.set_gradient_params({"th23", "th24", "th34", "d24", "dm31", "dm41", "zoa_0", "rho_0"});
      prop.avg_path_analytic_subbins_grad(sub, nb, one, nubar, P1, dP1);
      prop.avg_path_analytic_subbins_grad(sub, nb, two, nubar, P2, dP2);
      double sg = 10;  // floor of the gradients (dm in eV^-2)
      for (double v : dP2) sg = std::max(sg, std::fabs(v));
      MESSAGE("dm41 " << dm41 << " nubar " << nubar << ": fused vs general P "
                      << max_abs_diff(P1, P2) << ", dP (rel) " << max_abs_diff(dP1, dP2) / sg);
      CHECK(max_abs_diff(P1, P2) < 1e-11);
      CHECK(max_abs_diff(dP1, dP2) / sg < 1e-10);

      // rows = {e, mu}: those channels unchanged, the others zero, on both paths
      opg::AnalyticAvgOptions r;
      r.rows = 3;
      for (const auto* path : {&one, &two}) {
        std::vector<double> Pr, dPr;
        prop.avg_path_analytic_subbins_grad(sub, nb, *path, nubar, Pr, dPr, r);
        const auto& Pf  = path == &one ? P1 : P2;
        const auto& dPf = path == &one ? dP1 : dP2;
        bool ok = true;
        for (size_t q = 0; q < Pr.size() / nb; q++) {
          const bool on = (q % 16) / 4 < 2;
          for (size_t b = 0; b < nb; b++) {
            const double v = Pr[q * nb + b];
            ok = ok && (on ? v == Pf[q * nb + b] : v == 0);
          }
        }
        for (size_t q = 0; q < dPr.size() / nb; q++) {
          const bool on = (q % 16) / 4 < 2;
          for (size_t b = 0; b < nb; b++) {
            const double v = dPr[q * nb + b];
            ok = ok && (on ? v == dPf[q * nb + b] : v == 0);
          }
        }
        CHECK(ok);
        CHECK(Pr.size() == n);
      }
    }
}

TEST_CASE("Analytic averages: cells (shared expansions) for one-segment paths")
{
  // ND-like: 1 km, 400 narrow L/E bins; cells merge ~10 sub-bins per expansion
  opg::Propagator<Sterile> prop;
  const Path<double>       nd{{1, 2.84, 0.5, 0}}, fd{{810, 2.84, 0.5, 0}};
  std::vector<double>      ne;
  for (int i = 0; i <= 400; i++) ne.push_back(0.005 + i * 4.995 / 400);
  const auto fe = fd_edges();
  prop.set_gradient_params({"th23", "th24", "th34", "d24", "dm31", "dm41", "zoa_0"});
  opg::AnalyticAvgOptions def, cel, fine;
  cel.cells      = true;
  fine.tol       = 1e-12;
  fine.max_width = 0.002;
  for (double dm41 : {0.01, 1.0, 30.0}) {
    prop.set_params(nova_sterile(dm41, 0.1));
    std::vector<double> P, dP, Pc, dPc;
    prop.avg_path_analytic_grad(ne, nd, false, P, dP, EMeasure::InvE, BinVar::LoE, def);
    prop.avg_path_analytic_grad(ne, nd, false, Pc, dPc, EMeasure::InvE, BinVar::LoE, cel);
    const auto Pf = prop.avg_path_analytic(ne, nd, false, EMeasure::InvE, BinVar::LoE, fine);
    double sg = 10;
    for (double v : dP) sg = std::max(sg, std::fabs(v));
    MESSAGE("ND dm41 " << dm41 << ": cells P err " << max_abs_diff(Pc, Pf) << " (default "
                       << max_abs_diff(P, Pf) << "), dP vs default (rel) "
                       << max_abs_diff(dPc, dP) / sg);
    CHECK(max_abs_diff(Pc, Pf) < 1.5e-6);
    CHECK(max_abs_diff(dPc, dP) / sg < 2e-6);

    // FD: the rule's cells are narrower than its sub-bins (one sub-bin each)
    std::vector<double> Q, dQ, Qc, dQc;
    prop.avg_path_analytic_grad(fe, fd, false, Q, dQ, EMeasure::InvE, BinVar::E, def);
    prop.avg_path_analytic_grad(fe, fd, false, Qc, dQc, EMeasure::InvE, BinVar::E, cel);
    CHECK(max_abs_diff(Q, Qc) < 1e-14);
    CHECK(max_abs_diff(dQ, dQc) < 1e-12 * sg);

    // batch handles (host backend) and weighted gradients with cells
    auto b = prop.analytic_batch(ne, nd, false, EMeasure::InvE, BinVar::LoE, cel);
    std::vector<double> bo, bd;
    prop.avg_path_analytic_batch(b, {nova_sterile(dm41, 0.1)}, bo, &bd);
    CHECK(bo == Pc);
    CHECK(bd == dPc);
    std::vector<double> w(bo.size()), g;
    for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37 * double(i));
    prop.avg_path_analytic_batch_weighted(b, {nova_sterile(dm41, 0.1)}, w, g);
    const size_t nc = w.size();
    for (size_t q = 0; q < g.size(); q++) {
      double ref = 0;
      for (size_t c = 0; c < nc; c++) ref += w[c] * bd[q * nc + c];
      CHECK(g[q] == doctest::Approx(ref).epsilon(1e-12));
    }
  }
}
#endif

TEST_CASE("Analytic averages of a sandwiched model (NUNM): brute-force GL and gradients")
{
  using NUNM = opg::NUNM<double>;
  static_assert(opg::has_avg_sandwich<NUNM>::value, "NUNM is sandwiched");
  opg::Propagator<NUNM> prop;
  // DUNE-like FD (one segment) and ND (L/E bins, L = 0.574 km)
  std::vector<double> fe;
  for (int i = 0; i <= 60; i++) fe.push_back(0.5 * std::pow(120.0, i / 60.0));
  std::vector<double> flo, fhi;
  e_to_u(fe, flo, fhi);
  std::vector<double> nde, nlo, nhi;
  for (int i = 0; i <= 200; i++) nde.push_back(0.001 * std::pow(1000.0, i / 200.0));
  for (int i = 0; i < 200; i++) { nlo.push_back(nde[i] / 0.574); nhi.push_back(nde[i + 1] / 0.574); }   // 1/E = (L/E) / L
  const Path<double> fd{{1300, 2.848, 0.5, 0}}, nd{{0.574, 2.848, 0.5, 0}};
  for (int v = 0; v < 3; v++) {
    const NUNM::Params p = v == 0 ? variants::nunm(0) : v == 1 ? variants::nunm_phases() : variants::nunm(1);
    for (int nubar = 0; nubar < 2; nubar++) {
      prop.set_params(p);
      auto a = prop.avg_path_analytic(fe, fd, nubar, EMeasure::Linear, BinVar::E);
      auto r = brute(prop, flo, fhi, fd, nubar, EMeasure::Linear, 2.6e-3);
      const double efd = max_abs_diff(a, r);
      a = prop.avg_path_analytic(nde, nd, nubar, EMeasure::InvE, BinVar::LoE);
      r = brute(prop, nlo, nhi, nd, nubar, EMeasure::InvE, 2.6e-3);
      const double end = max_abs_diff(a, r);
      MESSAGE("NUNM variant " << v << " nubar = " << nubar << ": FD " << efd << ", ND " << end);
      CHECK(efd < 3e-6);
      CHECK(end < 1e-8);
    }
  }
#ifndef OPG_DISABLE_GRADIENTS
  std::vector<double> fsub(fe.begin(), fe.begin() + 20);
  fsub.push_back(120);
  auto fs = opg::Propagator<NUNM>::analytic_subbins(fsub, fd, EMeasure::Linear, BinVar::E);
  std::vector<double> nsb;
  for (int i = 0; i <= 40; i++) nsb.push_back(0.001 * std::pow(1000.0, i / 40.0));
  auto ns = opg::Propagator<NUNM>::analytic_subbins(nsb, nd, EMeasure::InvE, BinVar::LoE);
  CHECK(check_grad<NUNM>(variants::nunm(0), fs, fsub.size() - 1, fd, false, 1300 / 0.5, "NUNM FD") < 1e-6);
  CHECK(check_grad<NUNM>(variants::nunm_phases(), fs, fsub.size() - 1, fd, true, 1300 / 0.5, "NUNM FD phases nubar") < 1e-6);
  CHECK(check_grad<NUNM>(variants::nunm_phases(), ns, nsb.size() - 1, nd, false, 1.0, "NUNM ND phases") < 1e-6);
  const Path<double> tp{{1000, 2, 0.5, 0}, {1000, 4, 0.5, 1}, {1000, 2, 0.5, 0}};
  const std::vector<double> E{0.5, 1.0, 2.0, 5.0, 20.0};
  auto sub = opg::Propagator<NUNM>::analytic_subbins(E, tp, EMeasure::Linear, BinVar::E);
  CHECK(check_grad<NUNM>(variants::nunm(1), sub, E.size() - 1, tp, true, 3000 / 0.5, "NUNM high scale 3 segments") < 1e-6);
#endif
}

#ifndef OPG_DISABLE_GRADIENTS
TEST_CASE("Analytic averages of a sandwiched model (NUNM): fused path, cells, batches")
{
  // One segment takes the fused path with all final flavours (no
  // unitarity); two identical halves take the general one.
  using NUNM = opg::NUNM<double>;
  opg::Propagator<NUNM> prop;
  const Path<double>    one{{1300, 2.848, 0.5, 0}}, two{{650, 2.848, 0.5, 0}, {650, 2.848, 0.5, 0}};
  std::vector<double>   E;
  for (int i = 0; i <= 60; i++) E.push_back(0.5 * std::pow(120.0, i / 60.0));
  const size_t nb = E.size() - 1, n = 9 * nb;
  auto sub = opg::Propagator<NUNM>::analytic_subbins(E, one, EMeasure::Linear, BinVar::E);
  for (int v = 0; v < 3; v++)
    for (int nubar = 0; nubar < 2; nubar++) {
      const NUNM::Params p =
          v == 0 ? variants::nunm(0) : v == 1 ? variants::nunm_phases() : variants::nunm(1);
      prop.set_params(p);
      auto names = prop.default_gradient_params();
      names.push_back("zoa_0");
      names.push_back("rho_0");
      REQUIRE(names.size() > size_t(opg::analytic::FUSED_MAXP));
      prop.set_gradient_params(names);
      std::vector<double> P1, dP1, P2, dP2;
      prop.avg_path_analytic_subbins_grad(sub, nb, one, nubar, P1, dP1);
      prop.avg_path_analytic_subbins_grad(sub, nb, two, nubar, P2, dP2);
      double sg = 1;
      for (double x : dP2) sg = std::max(sg, std::fabs(x));
      MESSAGE("NUNM variant " << v << " nubar " << nubar << ", " << names.size()
                              << " parameters: fused vs general P " << max_abs_diff(P1, P2)
                              << ", dP (rel) " << max_abs_diff(dP1, dP2) / sg);
      CHECK(max_abs_diff(P1, P2) < 1e-11);
      CHECK(max_abs_diff(dP1, dP2) / sg < 1e-10);

      // rows = {e, mu}: those channels unchanged, the others zero
      opg::AnalyticAvgOptions r;
      r.rows = 3;
      std::vector<double> Pr, dPr;
      prop.avg_path_analytic_subbins_grad(sub, nb, one, nubar, Pr, dPr, r);
      bool ok = Pr.size() == n;
      for (size_t q = 0; q < Pr.size() / nb; q++)
        for (size_t b = 0; b < nb; b++)
          ok = ok && ((q % 9) / 3 < 2 ? Pr[q * nb + b] == P1[q * nb + b] : Pr[q * nb + b] == 0);
      for (size_t q = 0; q < dPr.size() / nb; q++)
        for (size_t b = 0; b < nb; b++)
          ok = ok && ((q % 9) / 3 < 2 ? dPr[q * nb + b] == dP1[q * nb + b] : dPr[q * nb + b] == 0);
      CHECK(ok);
    }

  // ND in L/E bins with cells, batch handles and weighted gradients (host)
  const Path<double>  nd{{0.574, 2.848, 0.5, 0}};
  std::vector<double> ne;
  for (int i = 0; i <= 200; i++) ne.push_back(0.001 * std::pow(1000.0, i / 200.0));
  opg::AnalyticAvgOptions cel;
  cel.cells = true;
  prop.set_gradient_params();
  for (int v = 0; v < 3; v++) {  // 2: antineutrinos, complex alpha
    const bool         nb = v == 2;
    const NUNM::Params p  = v != 1 ? variants::nunm_phases() : variants::nunm(1);
    prop.set_params(p);
    std::vector<double> P, dP, Pc, dPc;
    prop.avg_path_analytic_grad(ne, nd, nb, P, dP, EMeasure::InvE, BinVar::LoE);
    prop.avg_path_analytic_grad(ne, nd, nb, Pc, dPc, EMeasure::InvE, BinVar::LoE, cel);
    double sg = 1;
    for (double x : dP) sg = std::max(sg, std::fabs(x));
    MESSAGE("NUNM ND variant " << v << ": cells vs default P " << max_abs_diff(Pc, P)
                               << ", dP (rel) " << max_abs_diff(dPc, dP) / sg);
    CHECK(max_abs_diff(Pc, P) < 1.5e-6);
    CHECK(max_abs_diff(dPc, dP) / sg < 2e-6);
    for (int o = 0; o < 2; o++) {  // with and without cells
      const opg::AnalyticAvgOptions opt = o ? cel : opg::AnalyticAvgOptions{};
      auto b = prop.analytic_batch(ne, nd, nb, EMeasure::InvE, BinVar::LoE, opt);
      std::vector<double> bo, bd;
      prop.avg_path_analytic_batch(b, {p, variants::nunm(0)}, bo, &bd);
      const size_t nc = bo.size() / 2, nq = bd.size() / bo.size();
      CHECK(std::equal(bo.begin(), bo.begin() + long(nc), (o ? Pc : P).begin()));
      CHECK(std::equal(bd.begin(), bd.begin() + long(nq * nc), (o ? dPc : dP).begin()));
      std::vector<double> w(bo.size()), g;
      for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37 * double(i));
      prop.avg_path_analytic_batch_weighted(b, {p, variants::nunm(0)}, w, g);
      REQUIRE(g.size() == 2 * nq);
      for (size_t pt = 0; pt < 2; pt++)
        for (size_t q = 0; q < nq; q++) {
          double ref = 0;
          for (size_t c = 0; c < nc; c++) ref += w[pt * nc + c] * bd[(pt * nq + q) * nc + c];
          CHECK(g[pt * nq + q] == doctest::Approx(ref).epsilon(1e-12));
        }
    }
  }
}
#endif

// ---------------------------------------------------------------------------
// SNSI (A per segment), LIV (aT3 only) and SiderealLIV (aT only, fixed
// direction and time).

namespace antest {

  using SNSI        = opg::SNSI<double>;
  using LIV         = opg::LIV<double>;
  using SiderealLIV = opg::SiderealLIV<double>;

  /// LIV point with only the dimension-3 terms (variants::liv / liv_phases).
  inline LIV::Params liv_a3(bool phases)
  {
    LIV::Params p = phases ? variants::liv_phases() : variants::liv();
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        for (int c = 0; c < 3; c++) {
          if (c > 0) p.aT[i][j][c] = p.aT_ph[i][j][c] = 0;
          p.cT[i][j][c] = p.cT_ph[i][j][c] = 0;
        }
    return p;
  }

  /// SiderealLIV point without the cT terms (variants::sidereal / _fixed).
  inline SiderealLIV::Params sidereal_a(bool fixed)
  {
    SiderealLIV::Params p = fixed ? variants::sidereal_fixed() : variants::sidereal();
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        for (int x = 0; x < 3; x++)
          for (int y = 0; y < 3; y++) p.c[i][j][x][y] = 0;
    return p;
  }

  /// Gradient selection of the new models' tests and finite-difference
  /// steps of their coefficients (aT in GeV: relative to 1e-21).
  inline std::vector<std::string> liv_names()
  {
    return {"th12", "th23", "dm31", "d13", "aT3_ee", "aT3_emu", "aT3_mutau", "aT3_etau",
            "ph_aT3_emu", "ph_aT3_etau"};
  }
  inline std::vector<std::string> sidereal_names()
  {
    return {"th13", "dm31", "aX_ee", "aY_emu", "aZ_etau", "aX_mutau", "aZ_tautau"};
  }
  inline double coef_step(const std::string& n)
  {
    return n.rfind("aT", 0) == 0 || n[0] == 'a' ? 1e-24 : 0.0;
  }

  /// d/d ln rho_t and d/d zoa_t of the analytic averages vs 4-point
  /// long-double central differences (step 1e-4) over the path; returns
  /// the worst error relative to max(max |dP|, 1e-3).
  template <class Model>
  double check_earth_grad(const typename Model::Params& p, const Path<double>& path,
                          const std::vector<double>& E, bool nubar, EMeasure m,
                          const char* label)
  {
    using ML = typename LongDouble<Model>::type;
    opg::Propagator<Model> prop;
    prop.set_params(p);
    std::vector<std::string> names;
    int                      ntype = 0;
    for (auto& s : path) ntype = std::max(ntype, s.layer + 1);
    for (int t = 0; t < ntype; t++) {
      names.push_back("zoa_" + std::to_string(t));
      names.push_back("rho_" + std::to_string(t));
    }
    prop.set_gradient_params(names);
    const size_t        nb = E.size() - 1, n = size_t(Model::N) * Model::N * nb;
    std::vector<double> P, dP;
    prop.avg_path_analytic_grad(E, path, nubar, P, dP, m);
    const auto sub = opg::Propagator<Model>::analytic_subbins(E, path, m, BinVar::E);
    const auto pr  = ML::prepare_generic(ML::template cast<long double>(p));
    double     worst = 0;
    for (size_t q = 0; q < names.size(); q++) {
      const int  layer = int(q / 2);
      const bool rho   = q % 2 == 1;
      auto       ev    = [&](int s) {
        const long double h = 1e-4;
        Path<long double> pl;
        for (auto& g : path) pl.push_back({g.length, g.density, g.zoa, g.layer});
        for (auto& g : pl)
          if (g.layer == layer) {
            if (rho) g.density *= 1 + s * h;
            else g.zoa += s * h;
          }
        std::vector<long double> o;
        opg::analytic::average<ML>(pr, nullptr, 0, sub, nb, pl, nubar,
                                   opg::AnalyticAvgOptions{}, o, nullptr);
        return o;
      };
      auto   a = ev(-2), b = ev(-1), c = ev(1), d = ev(2);
      double emax = 0, gmax = 0;
      for (size_t i = 0; i < n; i++) {
        const double fd = double((a[i] - 8 * b[i] + 8 * c[i] - d[i]) / (12 * 1e-4L));
        emax            = std::max(emax, std::fabs(fd - dP[q * n + i]));
        gmax            = std::max(gmax, std::fabs(fd));
      }
      MESSAGE(std::string(label) << " " << names[q] << ": max|dP| " << gmax << ", error "
                                 << emax);
      worst = std::max(worst, emax / std::max(gmax, 1e-3));
    }
    return worst;
  }

} // namespace antest

TEST_CASE("Analytic averages of SNSI, LIV (aT3) and SiderealLIV (aT): brute-force GL")
{
  static_assert(opg::has_segment_vacuum<SNSI>::value, "SNSI: A per segment");
  static_assert(opg::has_analytic_vacuum<LIV>::value && !opg::has_segment_vacuum<LIV>::value,
                "LIV: one A without the aT terms");
  static_assert(opg::has_analytic_hamiltonian<SiderealLIV>::value, "SiderealLIV: fixed state");
  std::vector<double> fe;
  for (int i = 0; i <= 60; i++) fe.push_back(0.5 * std::pow(120.0, i / 60.0));
  std::vector<double> lo, hi;
  e_to_u(fe, lo, hi);
  const Path<double> one{{1300, 2.848, 0.5, 0}};
  const Path<double> three{{1000, 2, 0.5, 0}, {1000, 4.5, 0.47, 1}, {1000, 2, 0.5, 0}};
  const Path<double> vac{{1300, 0, 0.5, 0}};
  // extra: opt.extra_potential (eV) on one segment / vacuum and on three
  // segments (the default rule only sees the matter potential)
  auto run = [&](auto& prop, const std::string& label, double extra1, double extra3) {
    for (const auto* path : {&one, &three, &vac})
      for (int nubar = 0; nubar < 2; nubar++)
        for (auto m : {EMeasure::Linear, EMeasure::InvE}) {
          if (path == &vac && m == EMeasure::Linear) continue;  // measure-limited in vacuum
          opg::AnalyticAvgOptions opt;
          opt.extra_potential = path == &three ? extra3 : extra1;
          auto   a = prop.avg_path_analytic(fe, *path, nubar, m, BinVar::E, opt);
          double d = max_abs_diff(a, brute(prop, lo, hi, *path, nubar, m, 2.6e-3));
          MESSAGE(label << " " << path->size() << " segment(s) rho " << (*path)[0].density
                        << ", nubar " << nubar << ", measure " << int(m) << ": " << d);
          CHECK(d < 3e-6);
        }
  };
  {
    // the scalar term changes the mass term between segments of different
    // density (large here: |n eps| ~ 0.2 m1)
    opg::Propagator<SNSI> prop;
    prop.set_params(variants::snsi());
    run(prop, "SNSI", 0, 3e-11);
    prop.set_params(variants::snsi_io());
    run(prop, "SNSI IO", 0, 3e-11);
  }
  {
    // aT3 up to 2e-21 GeV = 2e-12 eV, ~20x the matter potential;
    // extra_potential ~ 2x the largest coefficient (SiderealLIV: 4x, the
    // direction factors)
    opg::Propagator<LIV> prop;
    prop.set_params(liv_a3(false));
    run(prop, "LIV aT3", 4e-12, 4e-12);
    prop.set_params(liv_a3(true));
    run(prop, "LIV aT3 phases", 3e-12, 3e-12);
  }
  {
    opg::Propagator<SiderealLIV> prop;
    prop.set_params(sidereal_a(false));
    run(prop, "SiderealLIV", 2.4e-13, 2.4e-13);
    prop.set_params(sidereal_a(true));
    run(prop, "SiderealLIV fixed", 1.2e-12, 1.2e-12);
  }
}

// LIV d >= 4 and SiderealLIV cT: A = dH/du per sub-bin, second order in the
// sub-bin width (also in vacuum), widths from AnalyticAvgOptions::growth
// (bounds ~ the coefficients' sums here; observed 0.1-1.1 tol).
TEST_CASE("Analytic averages of LIV (d >= 4) and SiderealLIV (cT): brute-force GL")
{
  std::vector<double> fe;
  for (int i = 0; i <= 60; i++) fe.push_back(0.5 * std::pow(120.0, i / 60.0));
  std::vector<double> lo, hi;
  e_to_u(fe, lo, hi);
  const Path<double> one{{1300, 2.848, 0.5, 0}};
  const Path<double> three{{1000, 2, 0.5, 0}, {1000, 4.5, 0.47, 1}, {1000, 2, 0.5, 0}};
  const Path<double> vac{{1300, 0, 0.5, 0}};
  auto run = [&](auto& prop, const std::string& label, std::array<double, 5> g, double extra) {
    for (double tol : {1e-6, 1e-8})
      for (const auto* path : {&one, &three, &vac})
        for (int nubar = 0; nubar < 2; nubar++) {
          opg::AnalyticAvgOptions opt;
          opt.tol             = tol;
          opt.growth          = g;
          opt.extra_potential = extra;
          const auto sub = std::decay_t<decltype(prop)>::analytic_subbins(
              fe, *path, EMeasure::InvE, BinVar::E, opt);
          auto   a = prop.avg_path_analytic(fe, *path, nubar, EMeasure::InvE, BinVar::E, opt);
          double d = max_abs_diff(a, brute(prop, lo, hi, *path, nubar, EMeasure::InvE, 6.0));
          MESSAGE(label << " " << path->size() << " seg rho " << (*path)[0].density << " nubar "
                        << nubar << " tol " << tol << ": err " << d << " (" << d / tol
                        << " tol), sub-bins " << sub.size());
          CHECK(d < 2 * tol);
          if (tol < 1e-7) break;  // the tighter tol (cost x10): neutrinos only
        }
  };
  {
    opg::Propagator<LIV> prop;
    prop.set_params(variants::liv());
    run(prop, "LIV", {2e-13, 1e-15, 2e-17, 1e-19, 1e-21}, 4e-12);
    prop.set_params(variants::liv_phases());
    run(prop, "LIV phases", {1.9e-13, 0, 3e-17, 0, 0}, 3e-12);
  }
  {
    opg::Propagator<SiderealLIV> prop;
    prop.set_params(variants::sidereal_fixed());
    run(prop, "SiderealLIV fixed", {4.2e-13, 0, 0, 0, 0}, 1.2e-12);
  }
}

TEST_CASE("Analytic average gradients of LIV (d >= 4) and SiderealLIV (cT)")
{
  std::vector<double> fe;
  for (int i = 0; i <= 20; i++) fe.push_back(0.5 * std::pow(40.0, i / 20.0));
  const Path<double> one{{1300, 2.848, 0.5, 0}};
  const Path<double> three{{1000, 2, 0.5, 0}, {1000, 4.5, 0.47, 1}, {1000, 2, 0.5, 0}};
  // steps: a phase change ~1e-3 at 20 GeV over 1300 km for the terms ~ E^n
  auto step = [](const std::string& n) {
    if (n.rfind("ph_", 0) == 0) return 0.0;
    if (n[0] == 'c' && n[1] != 'T') return 7.5e-27;  // SiderealLIV cXX.. (n = 1)
    if (n.size() > 2 && (n.rfind("aT", 0) == 0 || n.rfind("cT", 0) == 0))
      return 1.5e-25 / std::pow(20.0, n[2] - '3');
    return n[0] == 'a' ? 1e-24 : 0.0;
  };
  const std::vector<std::string> ln{"th23", "dm31", "aT3_emu", "cT4_mumu", "cT4_etau",
                                    "ph_cT4_etau", "cT4_ee", "aT5_mutau", "cT6_tautau",
                                    "aT7_emu", "cT8_mutau"};
  const std::vector<std::string> lp{"th13", "cT4_mutau", "ph_cT4_mutau", "cT4_ee",
                                    "cT6_emu", "ph_cT6_emu", "aT5_ee"};
  const std::vector<std::string> sn{"th13",      "dm31",      "aY_emu",     "cXX_ee",
                                    "cYY_emu",   "cXY_mumu",  "cYZ_mutau", "cXZ_tautau",
                                    "cXX_etau"};
  for (const auto* path : {&one, &three}) {
    const double xmax = (path->size() == 1 ? 1300 : 3000) / 0.5;
    for (auto m : {EMeasure::Linear, EMeasure::InvE}) {
      const size_t nb = fe.size() - 1;
      for (int nubar = 0; nubar < 2; nubar++) {
        opg::AnalyticAvgOptions o;
        o.growth   = {2e-13, 1e-15, 3e-17, 1e-19, 1e-21};
        auto sub   = opg::Propagator<LIV>::analytic_subbins(fe, *path, m, BinVar::E, o);
        CHECK(check_grad<LIV>(variants::liv(), sub, nb, *path, nubar, xmax, "LIV d>=4", ln, step,
                              o) < 1e-6);
        CHECK(check_grad<LIV>(variants::liv_phases(), sub, nb, *path, nubar, xmax,
                              "LIV d>=4 phases", lp, step, o) < 1e-6);
        CHECK(check_grad<SiderealLIV>(variants::sidereal(), sub, nb, *path, nubar, xmax,
                                      "SiderealLIV cT", sn, step, o) < 1e-6);
      }
    }
  }
}

TEST_CASE("Analytic averages: LIV and SiderealLIV without LIV terms equal Fast")
{
  std::vector<double> fe;
  for (int i = 0; i <= 30; i++) fe.push_back(0.5 * std::pow(120.0, i / 30.0));
  const Path<double> path{{1000, 2, 0.5, 0}, {1000, 4.5, 0.47, 1}};
  opg::Propagator<Fast> pf;
  Fast::Params          fp;
  fp.mix = variants::nominal_mix<3>();
  pf.set_params(fp);
  opg::Propagator<LIV>         pl;
  opg::Propagator<SiderealLIV> ps;
  LIV::Params                  lp;
  SiderealLIV::Params          sp;
  lp.mix = sp.mix = fp.mix;
  sp.SetNeutrinoDirection(40, 70);
  pl.set_params(lp);
  ps.set_params(sp);
  for (int nubar = 0; nubar < 2; nubar++) {
    const auto a = pf.avg_path_analytic(fe, path, nubar);
    CHECK(max_abs_diff(a, pl.avg_path_analytic(fe, path, nubar)) < 1e-13);
    CHECK(max_abs_diff(a, ps.avg_path_analytic(fe, path, nubar)) < 1e-13);
  }
}

TEST_CASE("Analytic averages need a bound (options.growth) on LIV terms that grow with E")
{
  const Path<double>        path{{1300, 2.848, 0.5, 0}};
  const std::vector<double> E{0.5, 1.0, 2.0, 5.0};
  {
    opg::Propagator<LIV> prop;
    prop.set_params(liv_a3(false));
    CHECK_NOTHROW(prop.avg_path_analytic(E, path, false));
    for (int k = 0; k < 2; k++) {
      LIV::Params p = liv_a3(false);
      if (k == 0) p.SetcT(1, 1, 4, 1e-30, 0);  // even a tiny cT4
      else p.SetaT(0, 1, 5, 1e-35, 0);
      prop.set_params(p);
      CHECK_THROWS_AS(prop.avg_path_analytic(E, path, false), std::invalid_argument);
      CHECK(prop.avg_path(E, 4, path, false).size() == 9 * 3);  // GL still works
      opg::AnalyticAvgOptions o;  // a bound for the wrong power is not enough
      o.growth[k == 0 ? 1 : 0] = 1e-13;
      CHECK_THROWS_AS(prop.avg_path_analytic(E, path, false, EMeasure::Linear, BinVar::E, o),
                      std::invalid_argument);
      o.growth[k == 0 ? 0 : 1] = 1e-13;
      CHECK_NOTHROW(prop.avg_path_analytic(E, path, false, EMeasure::Linear, BinVar::E, o));
      opg::AnalyticAvgOptions ns;  // or fixed sub-bins
      ns.nsub = 50;
      CHECK_NOTHROW(prop.avg_path_analytic(E, path, false, EMeasure::Linear, BinVar::E, ns));
      // batches: a refused point fails the call (host handle)
      prop.set_params(liv_a3(false));
      auto b = prop.analytic_batch(E, path, false);
      std::vector<double> out;
      CHECK_THROWS_AS(prop.avg_path_analytic_batch(b, {liv_a3(false), p}, out),
                      std::invalid_argument);
    }
#ifndef OPG_DISABLE_GRADIENTS
    // derivatives with respect to d >= 4 coefficients (even at zero)
    std::vector<double> P, dP;
    for (const char* n : {"cT4_mumu", "aT5_emu", "cT8_tautau"}) {
      prop.set_gradient_params({"th23", n});
      CHECK_THROWS_AS(prop.avg_path_analytic_grad(E, path, false, P, dP),
                      std::invalid_argument);
      opg::AnalyticAvgOptions o;
      o.growth = {1e-13, 1e-15, 1e-17, 1e-19, 1e-21};
      CHECK_NOTHROW(prop.avg_path_analytic_grad(E, path, false, P, dP, EMeasure::Linear,
                                                BinVar::E, o));
    }
    prop.set_gradient_params();  // the default selection includes cT4
    CHECK_THROWS_AS(prop.avg_path_analytic_grad(E, path, false, P, dP), std::invalid_argument);
    // a phase of a zero d >= 4 coefficient does not enter (its derivative is 0)
    prop.set_gradient_params({"th23", "ph_cT4_emu"});
    prop.avg_path_analytic_grad(E, path, false, P, dP);
    CHECK(std::all_of(dP.begin() + long(P.size()), dP.end(), [](double v) { return v == 0; }));
#endif
  }
  {
    opg::Propagator<SiderealLIV> prop;
    SiderealLIV::Params          p = sidereal_a(true);
    prop.set_params(p);
    CHECK_NOTHROW(prop.avg_path_analytic(E, path, true));
    p.SetC(0, 1, 0, 2, 1e-30);
    prop.set_params(p);
    CHECK_THROWS_AS(prop.avg_path_analytic(E, path, true), std::invalid_argument);
#ifndef OPG_DISABLE_GRADIENTS
    prop.set_params(sidereal_a(true));
    std::vector<double> P, dP;
    prop.set_gradient_params({"aX_emu", "cXZ_emu"});
    CHECK_THROWS_AS(prop.avg_path_analytic_grad(E, path, false, P, dP), std::invalid_argument);
    opg::AnalyticAvgOptions o;
    o.growth[0] = 1e-13;
    CHECK_NOTHROW(prop.avg_path_analytic_grad(E, path, false, P, dP, EMeasure::Linear,
                                              BinVar::E, o));
#endif
  }
}

#ifndef OPG_DISABLE_GRADIENTS
TEST_CASE("Analytic average gradients of SNSI, LIV and SiderealLIV")
{
  std::vector<double> fe;
  for (int i = 0; i <= 20; i++) fe.push_back(0.5 * std::pow(40.0, i / 20.0));
  const Path<double> one{{1300, 2.848, 0.5, 0}};
  const Path<double> three{{1000, 2, 0.5, 0}, {1000, 4.5, 0.47, 1}, {1000, 2, 0.5, 0}};
  for (const auto* path : {&one, &three}) {
    const double xmax = (path->size() == 1 ? 1300 : 3000) / 0.5;
    for (auto m : {EMeasure::Linear, EMeasure::InvE}) {
      auto sub = opg::Propagator<SNSI>::analytic_subbins(fe, *path, m, BinVar::E);
      const size_t nb = fe.size() - 1;
      for (int nubar = 0; nubar < 2; nubar++) {
        // mlight: not at 0 (snsi_io), where its derivative is one-sided
        std::vector<std::string> sn = SNSI::default_param_names();
        auto snsi_step = [](const std::string& n) {
          return n == "mlight" || n.rfind("eps", 0) == 0 ? 1e-4 : 0.0;
        };
        CHECK(check_grad<SNSI>(variants::snsi_io(), sub, nb, *path, nubar, xmax, "SNSI IO", sn,
                               snsi_step) < 1e-6);
        sn.push_back("mlight");
        CHECK(check_grad<SNSI>(variants::snsi(), sub, nb, *path, nubar, xmax, "SNSI", sn,
                               snsi_step) < 1e-6);
        CHECK(check_grad<LIV>(liv_a3(true), sub, nb, *path, nubar, xmax, "LIV", liv_names(),
                              coef_step) < 1e-6);
        CHECK(check_grad<SiderealLIV>(sidereal_a(false), sub, nb, *path, nubar, xmax,
                                      "SiderealLIV", sidereal_names(), coef_step) < 1e-6);
      }
    }
    // Earth parameters: SNSI's A depends on density and Z/A
    const std::vector<double> E{0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 20.0};
    for (int nubar = 0; nubar < 2; nubar++) {
      CHECK(check_earth_grad<SNSI>(variants::snsi(), *path, E, nubar, EMeasure::InvE, "SNSI") <
            1e-8);
      CHECK(check_earth_grad<SNSI>(variants::snsi_io(), *path, E, nubar, EMeasure::Linear,
                                   "SNSI IO") < 1e-8);
      CHECK(check_earth_grad<LIV>(liv_a3(true), *path, E, nubar, EMeasure::InvE, "LIV") < 1e-8);
      CHECK(check_earth_grad<SiderealLIV>(sidereal_a(true), *path, E, nubar, EMeasure::InvE,
                                          "SiderealLIV") < 1e-8);
    }
  }
}

TEST_CASE("Analytic averages of SNSI, LIV, SiderealLIV: fused path, cells, rows, batches")
{
  std::vector<double> fe;
  for (int i = 0; i <= 60; i++) fe.push_back(0.5 * std::pow(120.0, i / 60.0));
  const Path<double> one{{1300, 2.848, 0.5, 0}}, two{{650, 2.848, 0.5, 0}, {650, 2.848, 0.5, 0}};
  const size_t       nb = fe.size() - 1, n = 9 * nb;
  std::array<double, 5> growth{};  // AnalyticAvgOptions::growth of the next check
  auto check = [&](auto& prop, const auto& p, const auto& p2, std::vector<std::string> names,
                   const char* label) {
    names.push_back("zoa_0");
    names.push_back("rho_0");
    prop.set_params(p);
    prop.set_gradient_params(names);
    opg::AnalyticAvgOptions base;
    base.growth = growth;
    auto sub = std::decay_t<decltype(prop)>::analytic_subbins(fe, one, EMeasure::Linear,
                                                              BinVar::E, base);
    for (int nubar = 0; nubar < 2; nubar++) {
      std::vector<double> P1, dP1, P2, dP2;
      prop.avg_path_analytic_subbins_grad(sub, nb, one, nubar, P1, dP1, base);
      prop.avg_path_analytic_subbins_grad(sub, nb, two, nubar, P2, dP2, base);
      double sg = 1;
      for (double x : dP2) sg = std::max(sg, std::fabs(x));
      MESSAGE(label << " nubar " << nubar << ", " << names.size()
                    << " parameters: fused vs general P " << max_abs_diff(P1, P2)
                    << ", dP (rel) " << max_abs_diff(dP1, dP2) / sg);
      CHECK(max_abs_diff(P1, P2) < 1e-11);
      CHECK(max_abs_diff(dP1, dP2) / sg < 1e-10);

      opg::AnalyticAvgOptions r = base;  // rows = {e, mu}
      r.rows = 3;
      for (const auto* path : {&one, &two}) {
        std::vector<double> Pr, dPr;
        prop.avg_path_analytic_subbins_grad(sub, nb, *path, nubar, Pr, dPr, r);
        const auto& Pf  = path == &one ? P1 : P2;
        const auto& dPf = path == &one ? dP1 : dP2;
        bool        ok  = Pr.size() == n;
        for (size_t q = 0; q < Pr.size() / nb; q++)
          for (size_t b = 0; b < nb; b++)
            ok = ok && ((q % 9) / 3 < 2 ? Pr[q * nb + b] == Pf[q * nb + b] : Pr[q * nb + b] == 0);
        for (size_t q = 0; q < dPr.size() / nb; q++)
          for (size_t b = 0; b < nb; b++)
            ok = ok &&
                 ((q % 9) / 3 < 2 ? dPr[q * nb + b] == dPf[q * nb + b] : dPr[q * nb + b] == 0);
        CHECK(ok);
      }

      // batch handles (host backend): bit-identical to single calls, also
      // with cells; weighted gradients
      for (int o = 0; o < 2; o++) {
        opg::AnalyticAvgOptions opt = base;
        opt.cells                   = o == 1;
        std::vector<double> Ps, dPs, Qs, dQs;
        prop.set_params(p);
        prop.avg_path_analytic_grad(fe, one, nubar, Ps, dPs, EMeasure::Linear, BinVar::E, opt);
        prop.set_params(p2);
        prop.avg_path_analytic_grad(fe, one, nubar, Qs, dQs, EMeasure::Linear, BinVar::E, opt);
        prop.set_params(p);
        auto b = prop.analytic_batch(fe, one, nubar, EMeasure::Linear, BinVar::E, opt);
        std::vector<double> bo, bd;
        prop.avg_path_analytic_batch(b, {p, p2}, bo, &bd);
        const size_t nq = names.size();
        CHECK(std::equal(Ps.begin(), Ps.end(), bo.begin()));
        CHECK(std::equal(Qs.begin(), Qs.end(), bo.begin() + long(n)));
        CHECK(std::equal(dPs.begin(), dPs.end(), bd.begin()));
        CHECK(std::equal(dQs.begin(), dQs.end(), bd.begin() + long(nq * n)));
        std::vector<double> w(bo.size()), g;
        for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37 * double(i));
        prop.avg_path_analytic_batch_weighted(b, {p, p2}, w, g);
        REQUIRE(g.size() == 2 * nq);
        for (size_t pt = 0; pt < 2; pt++)
          for (size_t q = 0; q < nq; q++) {
            double ref = 0;
            for (size_t c = 0; c < n; c++) ref += w[pt * n + c] * bd[(pt * nq + q) * n + c];
            CHECK(g[pt * nq + q] == doctest::Approx(ref).epsilon(1e-12));
          }
      }
    }
  };
  {
    opg::Propagator<SNSI>    prop;
    std::vector<std::string> sn = SNSI::default_param_names();
    sn.push_back("mlight");
    REQUIRE(sn.size() + 2 > size_t(opg::analytic::FUSED_MAXP));
    check(prop, variants::snsi(), variants::snsi_io(), sn, "SNSI");
  }
  {
    opg::Propagator<LIV> prop;
    check(prop, liv_a3(true), liv_a3(false), liv_names(), "LIV");
  }
  {
    // per-point direction and sidereal time (part of the parameters)
    opg::Propagator<SiderealLIV> prop;
    SiderealLIV::Params          p2 = sidereal_a(false);
    p2.SetNeutrinoDirection(100, 20);
    p2.SetTimeHours(13.5);
    check(prop, sidereal_a(true), p2, sidereal_names(), "SiderealLIV");
    // with the cT terms (A per sub-bin)
    SiderealLIV::Params q2 = variants::sidereal();
    q2.SetNeutrinoDirection(100, 20);
    q2.SetTimeHours(13.5);
    std::vector<std::string> names = sidereal_names();
    for (const char* c : {"cXX_ee", "cYZ_mutau"}) names.push_back(c);
    growth = {4.2e-13, 0, 0, 0, 0};
    check(prop, variants::sidereal_fixed(), q2, names, "SiderealLIV cT");
  }
  {
    opg::Propagator<LIV> prop;
    growth = {2e-13, 1e-15, 3e-17, 1e-19, 1e-21};
    check(prop, variants::liv(), variants::liv_phases(),
          {"th23", "dm31", "aT3_emu", "cT4_mumu", "ph_cT4_mutau", "aT5_mutau", "cT6_tautau",
           "cT8_mutau"},
          "LIV d>=4");
  }
}
#endif

//.............................................................................
// Decay: the non-hermitian path (avg/analytic_general.h).

TEST_CASE("Analytic averages of Decay: Fast at alpha = 0, brute-force GL, vacuum, fallback")
{
  using Decay = opg::Decay<double>;
  static_assert(opg::has_analytic_general<Decay>::value, "Decay takes the general path");
  std::vector<double> e;
  for (int i = 0; i <= 30; i++) e.push_back(0.5 * std::pow(20.0, i / 30.0));
  std::vector<double> lo, hi;
  e_to_u(e, lo, hi);
  const Path<double> dune{{1297, 2.85, 0.5, 0}};
  const Path<double> core{{3500, 4.5, 0.5, 0}, {4500, 11.0, 0.47, 1}, {3500, 4.5, 0.5, 0}};

  // alpha = 0: Fast's averages (different eigensolvers, same expansion)
  {
    Decay::Params pd;
    pd.mix = variants::nominal_mix<3>();
    Fast::Params pf;
    pf.mix = variants::nominal_mix<3>();
    opg::Propagator<Decay> d;
    opg::Propagator<Fast>  f;
    d.set_params(pd);
    f.set_params(pf);
    for (const auto* path : {&dune, &core})
      for (int nubar = 0; nubar < 2; nubar++)
        CHECK(max_abs_diff(d.avg_path_analytic(e, *path, nubar), f.avg_path_analytic(e, *path, nubar)) < 1e-13);
  }

  opg::Propagator<Decay> prop;
  opg::Propagator<Fast>  fast;
  Fast::Params           pf;
  pf.mix = variants::nominal_mix<3>();
  fast.set_params(pf);
  for (int v = 0; v < 3; v++) {
    Decay::Params p = v == 0 ? variants::decay() : variants::decay_both();
    if (v == 2) p.SetAlpha3(8e-4);  // strong: the exponential form fails on `core` at low E
    prop.set_params(p);
    for (int nubar = 0; nubar < 2; nubar++) {
      // one segment (DUNE FD): ~ tol
      auto a = prop.avg_path_analytic(e, dune, nubar);
      auto r = brute(prop, lo, hi, dune, nubar, EMeasure::Linear, 2.6e-3);
      const double edune = max_abs_diff(a, r);
      // three segments, core-crossing: as Fast on the same path (the width rule
      // underestimates there for every model), and converging with tol
      opg::AnalyticAvgOptions t8;
      t8.tol = 1e-8;
      a = prop.avg_path_analytic(e, core, nubar, EMeasure::Linear, BinVar::E, t8);
      r = brute(prop, lo, hi, core, nubar, EMeasure::Linear, 2.6e-3);
      const double ecore = max_abs_diff(a, r);
      const double efast = max_abs_diff(fast.avg_path_analytic(e, core, nubar, EMeasure::Linear, BinVar::E, t8),
                                        brute(fast, lo, hi, core, nubar, EMeasure::Linear, 2.6e-3));
      // forced quadrature fallback
      opg::AnalyticAvgOptions q = t8;
      q.max_amplification = 0;
      const double equad = max_abs_diff(prop.avg_path_analytic(e, core, nubar, EMeasure::Linear, BinVar::E, q), r);
      MESSAGE("Decay variant " << v << " nubar " << nubar << ": DUNE " << edune << ", core " << ecore
                               << " (Fast " << efast << "), quadrature " << equad);
      CHECK(edune < 2e-6);
      CHECK(ecore < 1e-6);
      CHECK(ecore < 3 * efast + 1e-8);
      CHECK(equad < ecore + 1e-8);
    }
  }

  // Vacuum, L/E bins with the 1/E measure: exact
  {
    prop.set_params(variants::decay_both());
    const Path<double>  vac{{810, 0.0, 0.5, 0}};
    std::vector<double> le, vlo, vhi;
    for (int i = 0; i <= 40; i++) le.push_back(50 * std::pow(100.0, i / 40.0));  // km/GeV
    for (int i = 0; i < 40; i++) { vlo.push_back(le[i] / 810); vhi.push_back(le[i + 1] / 810); }
    for (int nubar = 0; nubar < 2; nubar++) {
      const double err = max_abs_diff(prop.avg_path_analytic(le, vac, nubar, EMeasure::InvE, BinVar::LoE),
                                      brute(prop, vlo, vhi, vac, nubar, EMeasure::InvE, 2.6e-3));
      MESSAGE("Decay vacuum nubar " << nubar << ": " << err);
      CHECK(err < 1e-12);
    }
  }
}

#ifndef OPG_DISABLE_GRADIENTS
TEST_CASE("Analytic average gradients of Decay (eigen route, fallback, Earth parameters)")
{
  using Decay = opg::Decay<double>;
  using ML    = opg::Decay<long double>;
  std::vector<double> e;
  for (int i = 0; i <= 12; i++) e.push_back(0.5 * std::pow(20.0, i / 12.0));
  const Path<double> dune{{1297, 2.85, 0.5, 0}};
  const Path<double> core{{3500, 4.5, 0.5, 0}, {4500, 11.0, 0.47, 1}, {3500, 4.5, 0.5, 0}};
  auto sd = opg::Propagator<Decay>::analytic_subbins(e, dune, EMeasure::Linear, BinVar::E);
  auto sc = opg::Propagator<Decay>::analytic_subbins(e, core, EMeasure::Linear, BinVar::E);
  // alpha >= 0: steps well below alpha (the default 1e-3 would make it negative).
  // On `core` some sub-bins sit near the switch to the quadrature fallback
  // (kappa ~ max_amplification): a step across it changes the value by ~1e-9,
  // which finite differences see; the switch is disabled here (both routes
  // are checked separately below).
  const auto astep = [](const std::string& n) { return n.rfind("alpha", 0) == 0 ? 1e-7 : 0.0; };
  opg::AnalyticAvgOptions noswitch;
  noswitch.max_amplification = 1e300;
  for (int v = 0; v < 2; v++) {
    const Decay::Params p = v == 0 ? variants::decay() : variants::decay_both();
    for (int nubar = 0; nubar < 2; nubar++) {
      CHECK(check_grad<Decay>(p, sd, e.size() - 1, dune, nubar, 1297 / 0.5, "Decay DUNE", {}, astep) < 1e-6);
      CHECK(check_grad<Decay>(p, sc, e.size() - 1, core, nubar, 11500 / 0.5, "Decay core", {}, astep,
                              noswitch) < 1e-6);
      // the switch itself moves bin averages by far less than tol
      opg::Propagator<Decay> pr;
      pr.set_params(p);
      const double jump = max_abs_diff(pr.avg_path_analytic_subbins(sc, e.size() - 1, core, nubar),
                                       pr.avg_path_analytic_subbins(sc, e.size() - 1, core, nubar, noswitch));
      MESSAGE("Decay core variant " << v << " nubar " << nubar << ": fallback vs eigen route " << jump);
      CHECK(jump < 1e-6);
    }
  }

  // Quadrature fallback (forced) and Earth parameters, against long-double
  // central differences of the same computation.
  opg::Propagator<Decay> prop;
  Decay::Params          p = variants::decay_both();
  prop.set_params(p);
  const std::vector<std::string> sel{"th13", "dm31", "alpha3", "rho_0", "zoa_1", "rho_1"};
  prop.set_gradient_params(sel);
  const size_t nb = e.size() - 1, n = 9 * nb;
  Path<long double> pl;
  for (auto& g : core) pl.push_back({g.length, g.density, g.zoa, g.layer});
  for (double amp : {100.0, 0.0}) {
    opg::AnalyticAvgOptions o;
    o.max_amplification = amp;
    std::vector<double> P, dP;
    prop.avg_path_analytic_subbins_grad(sc, nb, core, false, P, dP, o);
    CHECK(prop.avg_path_analytic_subbins(sc, nb, core, false, o) == P);
    const auto all = ML::param_names();
    for (size_t q = 0; q < sel.size(); q++) {
      const bool        earth = sel[q].rfind("rho_", 0) == 0 || sel[q].rfind("zoa_", 0) == 0;
      const long double h     = sel[q] == "dm31" ? 1e-7L : sel[q] == "alpha3" ? 1e-7L : 1e-4L;
      auto ev = [&](int s) {
        auto base = ML::cast<long double>(p);
        auto path = pl;
        if (!earth) {
          const int idx = int(std::find(all.begin(), all.end(), sel[q]) - all.begin());
          ML::param_ref<long double>(base, idx) += s * h;
        }
        else {
          const int layer = sel[q].back() - '0';
          for (auto& g : path)
            if (g.layer == layer) {
              if (sel[q][0] == 'r') g.density *= 1 + s * h;
              else g.zoa += s * h;
            }
        }
        std::vector<long double> out;
        opg::analytic::average<ML>(ML::prepare_generic<long double>(base), nullptr, 0, sc, nb, path,
                                   false, o, out, nullptr);
        return out;
      };
      auto   a = ev(-2), b = ev(-1), c = ev(1), d = ev(2);
      double emax = 0, gmax = 0;
      for (size_t i = 0; i < n; i++) {
        const double fd = double((a[i] - 8 * b[i] + 8 * c[i] - d[i]) / (12 * h));
        emax            = std::max(emax, std::fabs(fd - dP[q * n + i]));
        gmax            = std::max(gmax, std::fabs(fd));
      }
      MESSAGE("Decay core, max_amplification " << amp << ", " << sel[q] << ": max|dP| " << gmax
                                               << ", error " << emax);
      CHECK(emax < 1e-6 * std::max(gmax, 1e-3));
    }
  }
}
#endif
