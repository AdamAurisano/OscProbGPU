// Analytic bin averages (avg/analytic.h) on the GPU backend: agreement with
// the host computation, single and multi-GPU.

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

#include <cuda_runtime.h>

#include "doctest.h"

#include "opg/propagator.h"
#include "../variants.h"

namespace {
  std::vector<int> devs(const char* var, const char* def)
  {
    const char*       env = std::getenv(var);
    std::stringstream ss(env ? env : def);
    std::string       tok;
    std::vector<int>  d;
    while (std::getline(ss, tok, ','))
      if (!tok.empty()) d.push_back(std::stoi(tok));
    return d;
  }

  opg::Sterile<>::Params nova(double dm41)
  {
    opg::Sterile<>::Params p;
    p.mix = variants::sterile_phases_mix();
    p.mix.SetDm(4, dm41);
    return p;
  }

  /// max |a - b| / max(max |b|, floor) over bins [b0, b1) of out[q][bin]
  double rel_diff(const std::vector<double>& a, const std::vector<double>& b, double floor,
                  size_t nb, size_t b0, size_t b1)
  {
    REQUIRE(a.size() == b.size());
    double m = 0, s = floor;
    for (size_t i = 0; i < a.size(); i++) {
      if (i % nb < b0 || i % nb >= b1) continue;
      m = std::max(m, std::fabs(a[i] - b[i]));
      s = std::max(s, std::fabs(b[i]));
    }
    return m / s;
  }

  /// GPU vs host, all bins; with clamped = true the first bin (L/E up to
  /// 8e7 km/GeV, phases up to ~1e10 rad, where double precision limits
  /// both to ~1e-10 in P) is checked separately with looser tolerances.
  template <class Model>
  void compare(opg::Propagator<Model>& gpu, opg::Propagator<Model>& cpu,
               const std::vector<double>& edges, const std::vector<opg::Segment<double>>& path,
               opg::EMeasure m, opg::BinVar var, const std::string& label, bool clamped = false)
  {
    opg::AnalyticAvgOptions host;
    host.host       = true;
    const size_t nb = edges.size() - 1, b0 = clamped ? 1 : 0;
    for (int nubar = 0; nubar < 2; nubar++) {
      std::vector<double> Pg, dPg, Pc, dPc;
      gpu.avg_path_analytic_grad(edges, path, nubar, Pg, dPg, m, var);
      cpu.avg_path_analytic_grad(edges, path, nubar, Pc, dPc, m, var, host);
      const double ep = rel_diff(Pg, Pc, 1.0, nb, b0, nb);
      const double eg = rel_diff(dPg, dPc, 1.0, nb, b0, nb);
      MESSAGE(label << " nubar " << nubar << ": P " << ep << ", dP (rel) " << eg);
      // round-off of phases up to ~1e6 rad (Sterile, dm41 = 100 eV^2 at the FD)
      // differs between the device and host sin/cos and FMA contraction
      CHECK(ep < 1e-10);
      CHECK(eg < 1e-9);
      if (clamped) {
        const double cp = rel_diff(Pg, Pc, 1.0, nb, 0, 1), cg = rel_diff(dPg, dPc, 1.0, nb, 0, 1);
        MESSAGE(label << " clamped bin: P " << cp << ", dP (rel) " << cg);
        CHECK(cp < 1e-9);
        CHECK(cg < 1e-4);
      }
      // values without gradients equal those with
      CHECK(gpu.avg_path_analytic(edges, path, nubar, m, var) == Pg);
    }
  }
} // namespace

TEST_CASE("GPU analytic averages agree with the host computation")
{
  for (auto d : {devs("OPG_TEST_DEVICES", "0"), devs("OPG_TEST_MULTI_DEVICES", "0,1")}) {
    opg::Propagator<opg::Sterile<>> gs(opg::PremModel(), d), cs;
    for (double dm41 : {1e-3, 1.0, 100.0}) {
      gs.set_params(nova(dm41));
      cs.set_params(nova(dm41));
      gs.set_gradient_params();
      cs.set_gradient_params();
      std::vector<double> fe{1e-5};
      for (double ie = 1 / 0.3; ie > 1 / 44.7; ie -= 0.02237) fe.push_back(1 / ie);
      fe.push_back(44.7);
      fe.push_back(120);
      compare(gs, cs, fe, {{810, 2.84, 0.5, 0}}, opg::EMeasure::InvE, opg::BinVar::E,
              "Sterile FD dm41 = " + std::to_string(dm41), true);
      std::vector<double> ne;
      for (int i = 0; i <= 400; i++) ne.push_back(0.005 * std::pow(1000.0, i / 400.0));
      compare(gs, cs, ne, {{1, 2.84, 0.5, 0}}, opg::EMeasure::InvE, opg::BinVar::LoE,
              "Sterile ND dm41 = " + std::to_string(dm41));
    }
    opg::Propagator<opg::Fast<>> gf(opg::PremModel(), d), cf;
    opg::Fast<>::Params          fp;
    fp.mix = variants::nominal_mix<3>();
    gf.set_params(fp);
    cf.set_params(fp);
    gf.set_gradient_params({"th23", "dm31", "zoa_0", "rho_1"});
    cf.set_gradient_params({"th23", "dm31", "zoa_0", "rho_1"});
    compare(gf, cf, {0.5, 1.0, 2.0, 5.0, 20.0},
            {{1000, 2, 0.5, 0}, {1000, 4, 0.5, 1}, {1000, 2, 0.5, 0}}, opg::EMeasure::Linear,
            opg::BinVar::E, "Fast 3 segments");
    opg::Propagator<opg::NSI<>> gn(opg::PremModel(), d), cn;
    gn.set_params(variants::nsi_phases());
    cn.set_params(variants::nsi_phases());
    gn.set_gradient_params();
    cn.set_gradient_params();
    compare(gn, cn, {0.5, 1.0, 2.0, 5.0, 20.0}, {{1300, 2.8, 0.5, 0}}, opg::EMeasure::Log,
            opg::BinVar::E, "NSI");
    // NUNM (sandwiched amplitude, general sub-bin path also for one segment)
    opg::Propagator<opg::NUNM<>> gu(opg::PremModel(), d), cu;
    for (int scale = 0; scale < 3; scale++) {  // 2: low scale, complex alpha
      const auto p = scale == 2 ? variants::nunm_phases() : variants::nunm(scale);
      gu.set_params(p);
      cu.set_params(p);
      gu.set_gradient_params();
      cu.set_gradient_params();
      std::vector<double> ue;
      for (int i = 0; i <= 60; i++) ue.push_back(0.5 * std::pow(120.0, i / 60.0));
      compare(gu, cu, ue, {{1300, 2.848, 0.5, 0}}, opg::EMeasure::Linear, opg::BinVar::E,
              "NUNM FD scale " + std::to_string(scale));
      compare(gu, cu, {0.5, 1.0, 2.0, 5.0, 20.0},
              {{1000, 2, 0.5, 0}, {1000, 4, 0.5, 1}, {1000, 2, 0.5, 0}}, opg::EMeasure::Linear,
              opg::BinVar::E, "NUNM 3 segments scale " + std::to_string(scale));
    }
  }
}

TEST_CASE("GPU analytic averages for 3+2 and 3+3 agree with the host computation")
{
  auto run = [](auto mix, double scale) {
    using P     = decltype(mix);
    constexpr int NF = sizeof(P{}.dm) / sizeof(double);
    using M     = opg::Sterile<double, NF>;
    typename M::Params p;
    p.mix = mix;
    for (int j = 4; j <= NF; j++) p.mix.SetDm(j, mix.dm[j - 1] * scale);
    for (auto d : {devs("OPG_TEST_DEVICES", "0"), devs("OPG_TEST_MULTI_DEVICES", "0,1")}) {
      if (opg::cuda_device_count() < int(d.size())) continue;
      opg::Propagator<M> g(opg::PremModel(), d), c;
      g.set_params(p);
      c.set_params(p);
      g.set_gradient_params();
      c.set_gradient_params();
      std::vector<double> fe;
      for (double ie = 1 / 0.3; ie > 1 / 44.7; ie -= 0.02237) fe.push_back(1 / ie);
      fe.push_back(44.7);
      const std::string label = "Sterile N = " + std::to_string(NF) + " x" + std::to_string(scale);
      compare(g, c, fe, {{810, 2.84, 0.5, 0}}, opg::EMeasure::InvE, opg::BinVar::E,
              label + " FD");
      compare(g, c, {0.5, 1.0, 2.0, 5.0, 20.0},
              {{1000, 2, 0.5, 0}, {1000, 4, 0.5, 1}, {1000, 2, 0.5, 0}}, opg::EMeasure::Linear,
              opg::BinVar::E, label + " 3 segments");
      // batches equal per-point calls on the same device to round-off
      std::vector<typename M::Params> pts{p, p};
      pts[1].mix.SetDm(4, 0.7);
      g.set_gradient_params({"th24", "dm41", "dm51"});
      auto h = g.analytic_batch(fe, {{810, 2.84, 0.5, 0}}, false, opg::EMeasure::InvE,
                                opg::BinVar::E);
      std::vector<double> out, dout;
      g.avg_path_analytic_batch(h, pts, out, &dout);
      const size_t n = size_t(NF) * NF * (fe.size() - 1);
      double       m = 0;
      for (size_t k = 0; k < pts.size(); k++) {
        g.set_params(pts[k]);
        std::vector<double> A, dA;
        g.avg_path_analytic_grad(fe, {{810, 2.84, 0.5, 0}}, false, A, dA, opg::EMeasure::InvE,
                                 opg::BinVar::E);
        for (size_t i = 0; i < n; i++) m = std::max(m, std::fabs(A[i] - out[k * n + i]));
      }
      MESSAGE(label << ": batch vs single calls " << m);
      CHECK(m < 1e-12);
    }
  };
  run(variants::sterile5_mix(), 1.0);
  run(variants::sterile5_mix(), 30.0);
  run(variants::sterile6_mix(), 1.0);
}

TEST_CASE("GPU batched analytic averages: per-point agreement, bit-identity across batches")
{
  const int dev = devs("OPG_TEST_DEVICES", "0").front();
  using M       = opg::Sterile<>;
  opg::Propagator<M> prop(opg::PremModel(), {dev});
  const std::vector<std::string> q{"th23", "th24", "th34", "d24", "dm31", "dm41"};
  prop.set_gradient_params(q);
  std::vector<M::Params> pts;
  for (double dm41 : {1e-3, 0.02, 0.3, 1.0, 3.0, 30.0, 100.0}) {
    auto p = nova(dm41);
    p.mix.SetAngle(2, 4, 0.1 + 0.3 * std::log10(1e4 * dm41) / 5);
    pts.push_back(p);
  }
  std::vector<double> fe{1e-5};
  for (double ie = 1 / 0.3; ie > 1 / 44.7; ie -= 0.02237) fe.push_back(1 / ie);
  fe.push_back(44.7);
  fe.push_back(120);
  std::vector<double> ne;
  for (int i = 0; i <= 400; i++) ne.push_back(0.005 * std::pow(1000.0, i / 400.0));
  const std::vector<opg::Segment<double>> fd{{810, 2.84, 0.5, 0}}, nd{{1, 2.84, 0.5, 0}};

  for (int cfg = 0; cfg < 4; cfg++) {
    const bool  isfd  = cfg < 2, nubar = cfg % 2;
    const auto& edges = isfd ? fe : ne;
    const auto& path  = isfd ? fd : nd;
    const auto  var   = isfd ? opg::BinVar::E : opg::BinVar::LoE;
    auto b = prop.analytic_batch(edges, path, nubar, opg::EMeasure::InvE, var);
    REQUIRE(b.on_device());
    const size_t nb = b.n_bins(), n = 16 * nb, np = pts.size();

    // device output
    double *dout_d = nullptr, *dd_d = nullptr;
    REQUIRE(cudaSetDevice(dev) == cudaSuccess);
    REQUIRE(cudaMalloc(&dout_d, np * n * sizeof(double)) == cudaSuccess);
    REQUIRE(cudaMalloc(&dd_d, np * q.size() * n * sizeof(double)) == cudaSuccess);
    cudaStream_t st;
    REQUIRE(cudaStreamCreate(&st) == cudaSuccess);
    prop.avg_path_analytic_batch(b, pts, dout_d, dd_d, st);
    REQUIRE(cudaStreamSynchronize(st) == cudaSuccess);
    std::vector<double> out(np * n), dout(np * q.size() * n);
    cudaMemcpy(out.data(), dout_d, out.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(dout.data(), dd_d, dout.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(dout_d);
    cudaFree(dd_d);
    cudaStreamDestroy(st);

    // host output: identical
    std::vector<double> ho, hd;
    prop.avg_path_analytic_batch(b, pts, ho, &hd);
    CHECK(ho == out);
    CHECK(hd == dout);

    // per-point GPU calls (host reduction): round-off of the reduction only
    double ep = 0, eg = 0;
    for (size_t p = 0; p < np; p++) {
      prop.set_params(pts[p]);
      std::vector<double> P, dP;
      prop.avg_path_analytic_grad(edges, path, nubar, P, dP, opg::EMeasure::InvE, var);
      ep = std::max(ep, rel_diff(std::vector<double>(out.begin() + p * n, out.begin() + (p + 1) * n),
                                 P, 1.0, nb, 0, nb));
      eg = std::max(eg, rel_diff(std::vector<double>(dout.begin() + p * q.size() * n,
                                                     dout.begin() + (p + 1) * q.size() * n),
                                 dP, 1.0, nb, 0, nb));
    }
    MESSAGE("config " << cfg << ": batch vs per-point GPU: P " << ep << ", dP (rel) " << eg);
    CHECK(ep < 1e-14);
    CHECK(eg < 1e-13);

    // bit-identity: single points, reversed order, and one point per chunk
    auto one = b;
    opg::AnalyticAvgOptions tiny;
    tiny.batch_scratch_mb = 1e-6;
    auto small = prop.analytic_batch(edges, path, nubar, opg::EMeasure::InvE, var, tiny);
    std::vector<M::Params> rev(pts.rbegin(), pts.rend());
    std::vector<double>    ro, rd, so, sd;
    prop.avg_path_analytic_batch(b, rev, ro, &rd);
    prop.avg_path_analytic_batch(small, pts, so, &sd);
    CHECK(so == out);
    CHECK(sd == dout);
    bool same = true;
    for (size_t p = 0; p < np; p++) {
      std::vector<double> o1, d1;
      prop.avg_path_analytic_batch(one, {pts[p]}, o1, &d1);
      same = same && std::equal(o1.begin(), o1.end(), out.begin() + p * n) &&
             std::equal(d1.begin(), d1.end(), dout.begin() + p * q.size() * n) &&
             std::equal(o1.begin(), o1.end(), ro.begin() + (np - 1 - p) * n) &&
             std::equal(d1.begin(), d1.end(), rd.begin() + (np - 1 - p) * q.size() * n);
    }
    CHECK(same);

    // rows = {e, mu}: those channels bit-identical, the others zero
    opg::AnalyticAvgOptions r;
    r.rows  = 3;
    auto br = prop.analytic_batch(edges, path, nubar, opg::EMeasure::InvE, var, r);
    std::vector<double> rO, rD;
    prop.avg_path_analytic_batch(br, pts, rO, &rD);
    bool rok = rO.size() == out.size() && rD.size() == dout.size();
    for (size_t i = 0; rok && i < rO.size(); i++)
      rok = ((i / nb) % 16) / 4 < 2 ? rO[i] == out[i] : rO[i] == 0;
    for (size_t i = 0; rok && i < rD.size(); i++)
      rok = ((i / nb) % 16) / 4 < 2 ? rD[i] == dout[i] : rD[i] == 0;
    CHECK(rok);
  }
}

TEST_CASE("GPU weighted batched analytic gradients")
{
  const int dev = devs("OPG_TEST_DEVICES", "0").front();
  using M       = opg::Sterile<>;
  opg::Propagator<M> prop(opg::PremModel(), {dev}), cpu;
  const std::vector<std::string> q{"th23", "th24", "th34", "d24", "dm31", "dm41", "zoa_0"};
  prop.set_gradient_params(q);
  cpu.set_gradient_params(q);
  std::vector<M::Params> pts;
  for (double dm41 : {1e-3, 0.02, 0.3, 1.0, 3.0, 30.0, 100.0}) {
    auto p = nova(dm41);
    p.mix.SetAngle(2, 4, 0.1 + 0.3 * std::log10(1e4 * dm41) / 5);
    pts.push_back(p);
  }
  std::vector<double> fe;
  for (int i = 0; i <= 150; i++) fe.push_back(0.1 + i * 119.9 / 150);
  std::vector<double> ne;
  for (int i = 0; i <= 400; i++) ne.push_back(0.005 + i * 4.995 / 400);
  const std::vector<opg::Segment<double>> fd{{810, 2.84, 0.5, 0}}, nd{{1, 2.84, 0.5, 0}},
      fd2{{405, 2.84, 0.5, 0}, {405, 2.84, 0.5, 0}};

  // (path, rows): FD all rows, FD and ND rows {e, mu}, two segments (general
  // path), ND with cells
  for (int cfg = 0; cfg < 5; cfg++) {
    const bool  isnd  = cfg == 2 || cfg == 4;
    const auto& edges = isnd ? ne : fe;
    const auto& path  = cfg == 3 ? fd2 : isnd ? nd : fd;
    const auto  var   = isnd ? opg::BinVar::LoE : opg::BinVar::E;
    opg::AnalyticAvgOptions o;
    o.rows  = cfg == 0 ? 0u : 3u;
    o.cells = cfg == 4;
    for (int nubar = 0; nubar < 2; nubar++) {
      auto b = prop.analytic_batch(edges, path, nubar, opg::EMeasure::InvE, var, o);
      REQUIRE(b.on_device());
      const size_t nb = b.n_bins(), n = 16 * nb, np = pts.size(), nq = q.size();
      std::vector<double> w(np * n);
      for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37 * double(i) + 1.0);

      // reference: full derivatives contracted with w
      std::vector<double> out, dout, ref(np * nq, 0.0), scale(np * nq, 0.0);
      prop.avg_path_analytic_batch(b, pts, out, &dout);
      for (size_t p = 0; p < np; p++)
        for (size_t k = 0; k < nq; k++)
          for (size_t c = 0; c < n; c++) {
            const double t = w[p * n + c] * dout[(p * nq + k) * n + c];
            ref[p * nq + k] += t;
            scale[p * nq + k] += std::fabs(t);
          }

      // device pointers, on a stream
      double *w_d = nullptr, *g_d = nullptr;
      REQUIRE(cudaSetDevice(dev) == cudaSuccess);
      REQUIRE(cudaMalloc(&w_d, w.size() * sizeof(double)) == cudaSuccess);
      REQUIRE(cudaMalloc(&g_d, np * nq * sizeof(double)) == cudaSuccess);
      cudaMemcpy(w_d, w.data(), w.size() * sizeof(double), cudaMemcpyHostToDevice);
      cudaStream_t st;
      REQUIRE(cudaStreamCreate(&st) == cudaSuccess);
      prop.avg_path_analytic_batch_weighted(b, pts, w_d, g_d, st);
      REQUIRE(cudaStreamSynchronize(st) == cudaSuccess);
      std::vector<double> g(np * nq);
      cudaMemcpy(g.data(), g_d, g.size() * sizeof(double), cudaMemcpyDeviceToHost);
      cudaFree(w_d);
      cudaFree(g_d);
      cudaStreamDestroy(st);

      double e = 0;
      for (size_t i = 0; i < g.size(); i++)
        e = std::max(e, std::fabs(g[i] - ref[i]) / std::max(scale[i], 1e-300));
      MESSAGE("config " << cfg << " nubar " << nubar << ": weighted vs contracted (rel) " << e);
      // round-off of a different summation order (tables summed with the
      // weights first); ND sub-bin terms cancel strongly (~1e-11 seen)
      CHECK(e < 1e-9);

      // host vectors: identical; one point at a time: identical
      std::vector<double> gh;
      prop.avg_path_analytic_batch_weighted(b, pts, w, gh);
      CHECK(gh == g);
      bool same = true;
      for (size_t p = 0; p < np; p++) {
        std::vector<double> g1;
        prop.avg_path_analytic_batch_weighted(
            b, {pts[p]}, std::vector<double>(w.begin() + p * n, w.begin() + (p + 1) * n), g1);
        same = same && std::equal(g1.begin(), g1.end(), g.begin() + p * nq);
      }
      CHECK(same);

      // host backend
      if (cfg == 1 || cfg == 4) {
        auto                bc = cpu.analytic_batch(edges, path, nubar, opg::EMeasure::InvE, var, o);
        std::vector<double> gc;
        cpu.avg_path_analytic_batch_weighted(bc, pts, w, gc);
        double ec = 0;
        for (size_t i = 0; i < g.size(); i++)
          ec = std::max(ec, std::fabs(gc[i] - g[i]) / std::max(scale[i], 1e-300));
        MESSAGE("host backend vs GPU (rel) " << ec);
        CHECK(ec < 1e-9);
      }
    }
  }
}

TEST_CASE("GPU batched analytic averages of a sandwiched model (NUNM)")
{
  // fused one-segment kernels with all final flavours, cells, general path
  const int dev = devs("OPG_TEST_DEVICES", "0").front();
  using M       = opg::NUNM<>;
  opg::Propagator<M> prop(opg::PremModel(), {dev}), cpu;
  prop.set_gradient_params();
  cpu.set_gradient_params();
  auto ph1  = variants::nunm_phases();
  ph1.scale = 1;
  {  // refused without the flag: an exception, also from the batch's parallel loop
    auto                b = prop.analytic_batch({0.5, 1, 2}, {{1300, 2.848, 0.5, 0}}, false,
                                                opg::EMeasure::Linear, opg::BinVar::E);
    std::vector<double> bo;
    CHECK_THROWS_AS(prop.avg_path_analytic_batch(b, {ph1, ph1}, bo), std::invalid_argument);
  }
  ph1.allow_high_scale = true;
  const std::vector<M::Params> pts{variants::nunm(0), variants::nunm_phases(), variants::nunm(1),
                                   ph1};
  std::vector<double>          fe, ne;
  for (int i = 0; i <= 60; i++) fe.push_back(0.5 * std::pow(120.0, i / 60.0));
  for (int i = 0; i <= 200; i++) ne.push_back(0.001 * std::pow(1000.0, i / 200.0));
  const std::vector<opg::Segment<double>> fd{{1300, 2.848, 0.5, 0}}, nd{{0.574, 2.848, 0.5, 0}},
      fd2{{650, 2.848, 0.5, 0}, {650, 2.848, 0.5, 0}};
  for (int cfg = 0; cfg < 3; cfg++) {
    const bool  isnd  = cfg == 1;
    const auto& edges = isnd ? ne : fe;
    const auto& path  = cfg == 2 ? fd2 : isnd ? nd : fd;
    const auto  var   = isnd ? opg::BinVar::LoE : opg::BinVar::E;
    const auto  meas  = isnd ? opg::EMeasure::InvE : opg::EMeasure::Linear;
    opg::AnalyticAvgOptions o;
    o.cells = isnd;
    for (int nubar = 0; nubar < 2; nubar++) {
      auto b  = prop.analytic_batch(edges, path, nubar, meas, var, o);
      auto bc = cpu.analytic_batch(edges, path, nubar, meas, var, o);
      REQUIRE(b.on_device());
      std::vector<double> out, dout, co, cd;
      prop.avg_path_analytic_batch(b, pts, out, &dout);
      cpu.avg_path_analytic_batch(bc, pts, co, &cd);
      const size_t n = out.size() / pts.size(), nq = dout.size() / out.size();
      const double ep = rel_diff(out, co, 1.0, n, 0, n), eg = rel_diff(dout, cd, 1.0, n, 0, n);

      std::vector<double> w(out.size()), g, gc, ref(pts.size() * nq, 0.0), sc(ref.size(), 0.0);
      for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37 * double(i) + 1.0);
      prop.avg_path_analytic_batch_weighted(b, pts, w, g);
      cpu.avg_path_analytic_batch_weighted(bc, pts, w, gc);
      for (size_t p = 0; p < pts.size(); p++)
        for (size_t k = 0; k < nq; k++)
          for (size_t c = 0; c < n; c++) {
            const double t = w[p * n + c] * dout[(p * nq + k) * n + c];
            ref[p * nq + k] += t;
            sc[p * nq + k] += std::fabs(t);
          }
      double ew = 0, ec = 0;
      for (size_t i = 0; i < g.size(); i++) {
        ew = std::max(ew, std::fabs(g[i] - ref[i]) / std::max(sc[i], 1e-300));
        ec = std::max(ec, std::fabs(g[i] - gc[i]) / std::max(sc[i], 1e-300));
      }
      MESSAGE("NUNM config " << cfg << " nubar " << nubar << ": GPU vs host P " << ep
                             << ", dP (rel) " << eg << "; weighted vs contracted " << ew
                             << ", vs host " << ec);
      CHECK(ep < 1e-12);
      CHECK(eg < 1e-11);
      CHECK(ew < 1e-9);
      CHECK(ec < 1e-9);
    }
  }
}

namespace {
  /// max over gradient parameters q of max |a - b| / max(max |b|, floor),
  /// each parameter q (blocks of n = N*N*nbins, repeated per point) with its
  /// own scale; parameters q in `group` share the largest scale of the
  /// group (LIV coefficients of one unit: a diagonal aT derivative can be
  /// far smaller than the off-diagonal ones and is then known only to the
  /// group's round-off).
  double rel_diff_q(const std::vector<double>& a, const std::vector<double>& b, size_t n,
                    double floor, const std::vector<bool>& group = {})
  {
    REQUIRE(a.size() == b.size());
    const size_t        nblk = a.size() / n, nq = group.empty() ? nblk : group.size();
    std::vector<double> m(nblk, 0.0), s(nblk, floor);
    double              gs = floor;
    for (size_t k = 0; k < nblk; k++) {
      for (size_t i = k * n; i < (k + 1) * n; i++) {
        m[k] = std::max(m[k], std::fabs(a[i] - b[i]));
        s[k] = std::max(s[k], std::fabs(b[i]));
      }
      if (!group.empty() && group[k % nq]) gs = std::max(gs, s[k]);
    }
    double worst = 0;
    for (size_t k = 0; k < nblk; k++)
      worst = std::max(worst, m[k] / (!group.empty() && group[k % nq] ? gs : s[k]));
    return worst;
  }

  /// SNSI, LIV, SiderealLIV: single calls (GPU vs host), batches (GPU vs
  /// host, GPU batch vs GPU single calls) and weighted batches, for one
  /// segment (fused kernels), one segment with cells and three segments.
  template <class Model>
  void check_new_model(int dev, const std::vector<typename Model::Params>& pts,
                       const std::vector<std::string>& names, double extra,
                       const std::string& label, std::array<double, 5> growth = {})
  {
    opg::Propagator<Model> gpu(opg::PremModel(), {dev}), cpu;
    std::vector<bool>      grp;  // LIV coefficients: aT3_*, aX_* ...
    for (const auto& nm : names) grp.push_back(nm[0] == 'a' || nm[0] == 'c');
    gpu.set_gradient_params(names);
    cpu.set_gradient_params(names);
    std::vector<double> fe, ne;
    for (int i = 0; i <= 60; i++) fe.push_back(0.5 * std::pow(120.0, i / 60.0));
    for (int i = 0; i <= 200; i++) ne.push_back(0.001 * std::pow(1000.0, i / 200.0));
    const std::vector<opg::Segment<double>> fd{{1300, 2.848, 0.5, 0}}, nd{{0.574, 2.848, 0.5, 0}},
        three{{1000, 2, 0.5, 0}, {1000, 4.5, 0.47, 1}, {1000, 2, 0.5, 0}};
    for (int cfg = 0; cfg < 3; cfg++) {
      const bool  isnd  = cfg == 1;
      const auto& edges = isnd ? ne : fe;
      const auto& path  = cfg == 2 ? three : isnd ? nd : fd;
      const auto  var   = isnd ? opg::BinVar::LoE : opg::BinVar::E;
      const auto  meas  = isnd ? opg::EMeasure::InvE : opg::EMeasure::Linear;
      opg::AnalyticAvgOptions o, h;
      o.cells = isnd;
      o.extra_potential = extra;
      o.growth          = growth;
      h      = o;
      h.host = true;
      for (int nubar = 0; nubar < 2; nubar++) {
        const size_t        n = Model::N * Model::N * (edges.size() - 1);
        std::vector<double> Pg, dPg, Pc, dPc;
        gpu.set_params(pts[0]);
        cpu.set_params(pts[0]);
        gpu.avg_path_analytic_grad(edges, path, nubar, Pg, dPg, meas, var, o);
        cpu.avg_path_analytic_grad(edges, path, nubar, Pc, dPc, meas, var, h);
        const double sp = rel_diff_q(Pg, Pc, n, 1.0), sg = rel_diff_q(dPg, dPc, n, 1.0, grp);

        auto b  = gpu.analytic_batch(edges, path, nubar, meas, var, o);
        auto bc = cpu.analytic_batch(edges, path, nubar, meas, var, o);
        REQUIRE(b.on_device());
        std::vector<double> out, dout, co, cd;
        gpu.avg_path_analytic_batch(b, pts, out, &dout);
        cpu.avg_path_analytic_batch(bc, pts, co, &cd);
        const size_t nq = names.size();
        const double ep = rel_diff_q(out, co, n, 1.0), eg = rel_diff_q(dout, cd, n, 1.0, grp);
        // GPU batch point 0 vs the GPU single call
        const std::vector<double> o0(out.begin(), out.begin() + long(n)),
            d0(dout.begin(), dout.begin() + long(nq * n));
        const double bp = rel_diff_q(o0, Pg, n, 1.0), bg = rel_diff_q(d0, dPg, n, 1.0, grp);

        std::vector<double> w(out.size()), g, gc, ref(pts.size() * nq, 0.0), sc(ref.size(), 0.0);
        for (size_t i = 0; i < w.size(); i++) w[i] = std::sin(0.37 * double(i) + 1.0);
        gpu.avg_path_analytic_batch_weighted(b, pts, w, g);
        cpu.avg_path_analytic_batch_weighted(bc, pts, w, gc);
        for (size_t p = 0; p < pts.size(); p++)
          for (size_t k = 0; k < nq; k++)
            for (size_t c = 0; c < n; c++) {
              const double t = w[p * n + c] * dout[(p * nq + k) * n + c];
              ref[p * nq + k] += t;
              sc[p * nq + k] += std::fabs(t);
            }
        double ew = 0, ec = 0;
        size_t qw = 0;
        for (size_t p = 0; p < pts.size(); p++) {
          // scale of the coefficient group of this point; floor: 1e-10 sum |w|
          // (Earth parameters at the near detector: dP ~ 1e-11, second order
          // in V L, from first-order terms that cancel)
          double ws = 0, gs = 1e-300;
          for (size_t c = 0; c < n; c++) ws += std::fabs(w[p * n + c]);
          for (size_t k = 0; k < nq; k++)
            if (grp[k]) gs = std::max(gs, sc[p * nq + k]);
          for (size_t k = 0; k < nq; k++) {
            const size_t i  = p * nq + k;
            const double sk = std::max(grp[k] ? gs : sc[i], 1e-10 * ws);
            const double e1 = std::fabs(g[i] - ref[i]) / sk, e2 = std::fabs(g[i] - gc[i]) / sk;
            if (std::max(e1, e2) > std::max(ew, ec)) qw = k;
            ew = std::max(ew, e1);
            ec = std::max(ec, e2);
          }
        }
        MESSAGE(label << " config " << cfg << " nubar " << nubar << ": single GPU vs host P "
                      << sp << ", dP (rel) " << sg << "; batch GPU vs host P " << ep << ", dP "
                      << eg << "; batch vs single (GPU) P " << bp << ", dP " << bg
                      << "; weighted vs contracted " << ew << ", vs host " << ec << " ("
                      << names[qw] << ")");
        CHECK(sp < 1e-10);
        CHECK(sg < 1e-9);
        CHECK(ep < 1e-10);
        CHECK(eg < 1e-9);
        CHECK(bp < 1e-12);
        CHECK(bg < 1e-11);
        CHECK(ew < 1e-9);
        CHECK(ec < 1e-9);
      }
    }
  }
} // namespace

TEST_CASE("GPU analytic averages of LIV (d >= 4) and SiderealLIV (cT)")
{
  const int dev = devs("OPG_TEST_DEVICES", "0").front();
  check_new_model<opg::LIV<>>(dev, {variants::liv(), variants::liv_phases()},
                              {"th23", "dm31", "aT3_emu", "cT4_mumu", "ph_cT4_mutau",
                               "aT5_mutau", "cT6_tautau", "cT8_mutau", "zoa_0", "rho_0"},
                              4e-12, "LIV d>=4", {2e-13, 1e-15, 3e-17, 1e-19, 1e-21});
  check_new_model<opg::SiderealLIV<>>(dev, {variants::sidereal_fixed(), variants::sidereal()},
                                      {"th23", "dm31", "aX_emu", "cXX_ee", "cYZ_mutau",
                                       "cXY_mumu", "zoa_0", "rho_0"},
                                      1.2e-12, "SiderealLIV cT", {4.2e-13, 0, 0, 0, 0});
}

TEST_CASE("GPU analytic averages of SNSI, LIV (aT3) and SiderealLIV (aT)")
{
  const int dev = devs("OPG_TEST_DEVICES", "0").front();
  {
    auto io = variants::snsi_io();
    io.SetLowestMass(0.01);
    std::vector<std::string> n = opg::SNSI<>::default_param_names();
    n.push_back("mlight");
    n.push_back("zoa_0");
    n.push_back("rho_0");
    check_new_model<opg::SNSI<>>(dev, {variants::snsi(), io}, n, 3e-11, "SNSI");
  }
  {
    std::vector<opg::LIV<>::Params> pts;
    for (auto p : {variants::liv(), variants::liv_phases()}) {
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
          for (int c = 0; c < 3; c++) {
            if (c > 0) p.aT[i][j][c] = p.aT_ph[i][j][c] = 0;
            p.cT[i][j][c] = p.cT_ph[i][j][c] = 0;
          }
      pts.push_back(p);
    }
    check_new_model<opg::LIV<>>(dev, pts,
                                {"th23", "dm31", "d13", "aT3_ee", "aT3_emu", "aT3_mutau",
                                 "ph_aT3_emu", "zoa_0", "rho_0"},
                                4e-12, "LIV");
  }
  {
    std::vector<opg::SiderealLIV<>::Params> pts;
    for (auto p : {variants::sidereal_fixed(), variants::sidereal()}) {
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
          for (int x = 0; x < 3; x++)
            for (int y = 0; y < 3; y++) p.c[i][j][x][y] = 0;
      pts.push_back(p);
    }
    check_new_model<opg::SiderealLIV<>>(dev, pts,
                                        {"th23", "dm31", "aX_emu", "aZ_mutau", "aY_tautau",
                                         "zoa_0", "rho_0"},
                                        1.2e-12, "SiderealLIV");
  }
}
