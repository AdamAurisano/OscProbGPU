///////////////////////////////////////////////////////////////////////////////
/// \file propagator.h
///
/// \brief User-facing batched oscillation calculator.
///
/// Lifecycle (modelled on CUDAProb3's Propagator):
///
///   opg::Propagator<opg::Fast<>> prop(opg::PremModel(), {0});  // GPU 0
///   prop.set_grid(energies, cosines);     // once: upload + preallocate
///   prop.set_params(params);              // per fit iteration (cheap)
///   prop.calculate(opg::Flavor::Both);    // asynchronous launch
///   const double* P = prop.probs();       // waits, copies to host lazily
///   double pmue = prop.prob(1, 0, iC, iE, /*nubar=*/false);
///
/// An empty device list selects the multi-threaded CPU backend, which runs
/// the same physics code and is used to validate the GPU results.
///////////////////////////////////////////////////////////////////////////////

#ifndef OPG_PROPAGATOR_H
#define OPG_PROPAGATOR_H

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <string>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "avg/analytic.h"
#include "avg/gauss_legendre.h"
#include "earth/absorption.h"
#include "engine.h"
#include "engine_cpu.h"
#include "models/all.h"

namespace opg {

#ifdef OPG_HAVE_CUDA
  /// Defined in src/engine_cuda.cu, explicitly instantiated per model.
  template <class Model>
  std::unique_ptr<EngineBase<Model>> make_cuda_engine(const std::vector<int>& devices);
#endif

  namespace detail {
    template <class Model, class = void>
    struct has_default_param_names : std::false_type {};
    template <class Model>
    struct has_default_param_names<Model,
                                   std::void_t<decltype(Model::default_param_names())>>
        : std::true_type {};
  } // namespace detail

  /// Number of CUDA devices visible (0 if built without CUDA).
  int cuda_device_count();

  template <class Model> class Propagator {
    public:
      using R                = typename Model::Real;
      using Params           = typename Model::Params;
      using Prepared         = typename Model::Prepared;
      static constexpr int N = Model::N;

      /// earth: a PremModel or an EarthModelBinned.
      /// devices: CUDA device ids to use; empty = CPU backend.
      /// cpu_threads: OpenMP threads for the CPU backend (0 = default).
      explicit Propagator(const EarthModel& earth = EarthModel(),
                          const std::vector<int>& devices = {},
                          int cpu_threads = 0)
          : fDevices(devices)
      {
        if (devices.empty()) { fEngine.reset(new CpuEngine<Model>(cpu_threads)); }
        else {
#ifdef OPG_HAVE_CUDA
          if constexpr (has_cuda_engine<Model>::value)
            fEngine = make_cuda_engine<Model>(devices);
          else
            throw std::runtime_error(
                "opg::Propagator: this model/precision is not compiled into "
                "the CUDA backend (see OPG_FOR_EACH_MODEL)");
#else
          throw std::runtime_error(
              "opg::Propagator: GPU devices requested but OscProbGPU was "
              "built without CUDA");
#endif
        }
        set_earth(earth);
      }

      bool on_gpu() const { return !fDevices.empty(); }
      const std::vector<int>& devices() const { return fDevices; }

      /// Set the Earth model: a PremModel or an EarthModelBinned (paths at
      /// its azimuth, see set_earth_azimuth; region indices play the role
      /// of layer types for zoa_<t>, rho_<t>).
      void set_earth(const EarthModel& earth)
      {
        const std::vector<int> types = earth.types();
        // Check the selected Earth parameters against the new layer types
        // before changing anything, so a throw leaves the propagator as it was.
        if constexpr (grad_traits<Model>::enabled)
          for (const auto& n : fGradNames) {
            const bool zoa = n.rfind("zoa_", 0) == 0, rho = n.rfind("rho_", 0) == 0;
            if (!zoa && !rho) continue;
            const auto pn = Model::param_names();
            if (std::find(pn.begin(), pn.end(), n) != pn.end()) continue;
            bool found = false;
            for (int t : types) found = found || n.substr(4) == std::to_string(t);
            if (!found)
              throw std::invalid_argument("opg::Propagator::set_earth: selected gradient "
                                          "parameter '" + n + "' has no layer of that type "
                                          "(or region) in the new Earth model");
          }
        // Layer-adapted cosZ nodes sit at the old Earth's grazing cosines.
        const bool rebin = fHaveBins && fBinArgs.rule == CosZRule::LayerAdapted &&
                           earth.GetGrazingCosines() != fEarth.GetGrazingCosines();
        ProdHeightTable ph = fPH;
        if (fHavePH) ph.set_earth(earth);  // throws before anything changes
        fEngine->set_earth(earth);
        if (fHavePH) {
          fEngine->set_prod_heights(ph);
          fPH = ph;
        }
        fEarth    = earth;
        fZoaTypes = types;
        // the meaning of zoa_<type> parameters may have changed
        if (!fGradNames.empty()) set_gradient_params(std::vector<std::string>(fGradNames));
        fChunksValid = false;
        if (rebin) {
          const BinArgs a = fBinArgs;
          set_bins(a.Eedges, a.Cedges, a.nglE, a.nglC, a.measure, a.rule);
        }
      }

      /// The PREM Earth model (throws std::logic_error if the Earth is an
      /// EarthModelBinned; see earth_model()).
      const PremModel& earth() const { return fEarth.prem(); }
      /// The Earth model (PREM or binned).
      const EarthModel& earth_model() const { return fEarth; }
      bool earth_is_binned() const { return fEarth.is_binned(); }

      /// Azimuth (degrees, EarthModelBinned::FillPath convention) of the
      /// paths through a binned Earth for grids, bin averages and event lists
      /// without per-event azimuths (EarthModelBinned::SetAzimuth of the
      /// propagator's copy). Throws std::logic_error for a PREM Earth.
      void set_earth_azimuth(double phi)
      {
        EarthModel e = fEarth;
        e.binned().SetAzimuth(phi);
        set_earth(e);
      }
      double earth_azimuth() const { return fEarth.binned().GetAzimuth(); }

      /// Set the (E, cosZ) grid. E in GeV.
      void set_grid(const std::vector<R>& E, const std::vector<R>& cosZ)
      {
        fProbsValid = fGradValid = false;
        fEngine->set_grid(E, cosZ);
        fNE = E.size();
        fNC = cosZ.size();
        if (fGridDistSet) {
          fGridDistSet = false;
          if (fGridDist.size() == fNC || fGridDist.size() == fNC * fNE)
            set_grid_prod_heights(std::vector<int>(fGridDist));
        }
      }

      /// Set the model parameters (runs Model::prepare on the host).
      void set_params(const Params& p)
      {
        fParams     = p;
        fPrepared   = Model::prepare(p);
        fHaveParams = true;
        fChunksValid = false;
      }

      //.......................................................................
      // Gradients. Off unless parameters are selected with
      // set_gradient_params(); probability-only calls are unaffected.

      /// True if this model supports gradients (and they were compiled in).
      static constexpr bool has_gradients() { return grad_traits<Model>::enabled; }

      /// Whether the weighted gradient modes of this model can use reverse
      /// mode (adjoint): cost independent of the number of parameters.
      static constexpr bool has_adjoint_gradients() { return has_adjoint_v<Model>; }
      /// Use reverse mode for the weighted gradient modes where available
      /// (default true; paths of more than kAdjMaxSeg segments or more than
      /// kAdjMaxPar parameters use forward mode). false: forward mode.
      void set_adjoint_gradients(bool on) { fEngine->set_adjoint(on); }
      bool adjoint_gradients() const { return fEngine->adjoint(); }

      /// Names of the differentiable parameters of this model.
      static std::vector<std::string> parameter_names()
      {
        if constexpr (grad_traits<Model>::enabled) return Model::param_names();
        else return {};
      }

      /// Earth-model parameters: zoa_<type> for each layer type
      /// (PremModel::SetLayerZoA), then rho_<type> for each layer type. The
      /// derivative with respect to zoa_<t> is that of changing the Z/A of
      /// all layers of type t together; rho_<t> is a common relative scale
      /// of the densities of all layers of type t (dP/d ln rho_t, as
      /// PremModel::ScaleLayerDensity). For fixed paths they apply to
      /// segments whose `layer` is t.
      std::vector<std::string> earth_parameter_names() const
      {
        if constexpr (!grad_traits<Model>::enabled) return {};
        std::vector<std::string> n;
        for (int t : fZoaTypes) n.push_back("zoa_" + std::to_string(t));
        for (int t : fZoaTypes) n.push_back("rho_" + std::to_string(t));
        return n;
      }

      /// All parameters set_gradient_params() accepts: parameter_names()
      /// followed by earth_parameter_names() and, for models with
      /// production-height averaging, prod_height_scale (the common scale of
      /// all production heights, see set_prod_height_scale(); it only acts on
      /// the production-height modes, elsewhere its derivative is 0).
      std::vector<std::string> gradient_parameter_names() const
      {
        auto n = parameter_names();
        for (auto& e : earth_parameter_names()) n.push_back(e);
        if constexpr (supports_prod_height_grad_v<Model>) n.push_back("prod_height_scale");
        return n;
      }

      /// The parameters set_gradient_params() selects when called without
      /// arguments: all of parameter_names() except those a model leaves
      /// out by default (Model::default_param_names(), e.g. NSI's fermion
      /// couplings, which are rarely fitted). Earth Z/A parameters are never
      /// selected by default.
      static std::vector<std::string> default_gradient_params()
      {
        if constexpr (!grad_traits<Model>::enabled) return {};
        else if constexpr (detail::has_default_param_names<Model>::value)
          return Model::default_param_names();
        else
          return Model::param_names();
      }

      /// Select the default parameters (see default_gradient_params()).
      void set_gradient_params() { set_gradient_params(default_gradient_params()); }

      /// Select the parameters to differentiate with respect to, by name
      /// (see gradient_parameter_names()). An empty list turns gradients off
      /// and frees the gradient buffers.
      void set_gradient_params(const std::vector<std::string>& names)
      {
        if (!names.empty() && !has_gradients())
          throw std::logic_error("opg::Propagator: gradients are not available "
                                 "for this model (or were disabled at build "
                                 "time)");
        auto all = gradient_parameter_names();
        std::vector<int> idx;
        for (auto& n : names) {
          auto it = std::find(all.begin(), all.end(), n);
          if (it == all.end())
            throw std::invalid_argument("opg::Propagator: unknown gradient "
                                        "parameter '" + n + "'");
          idx.push_back(int(it - all.begin()));
        }
        fGradNames   = names;
        fGradIdx     = idx;
        fChunksValid = false;
        update_prod_height_scale_param();
        fGradValid = fBinnedGradValid = false;  // their layout depends on the selection
        if (names.empty()) fChunks.clear();
      }

      const std::vector<std::string>& gradient_params() const { return fGradNames; }
      size_t n_gradient_params() const { return fGradIdx.size(); }

      /// Launch the grid computation; with gradient = true also compute
      /// dP/dp for the selected parameters (see grad()).
      void calculate(Flavor which, bool gradient)
      {
        if (!gradient) return calculate(which);
        require_params();
        fProbsValid = fGradValid = false;
        fEngine->calculate_grad(fPrepared, chunks(), int(fGradIdx.size()), which);
        fProbsValid = fGradValid = true;
      }

      /// Grid gradients grad[nubar][p][a][b][iC][iE] = dP(a -> b)/dp, with p
      /// in the order given to set_gradient_params(). Waits for completion.
      const R* grad()
      {
        require_result(fGradValid, "grad", "calculate(which, true) since the last "
                                           "set_grid or set_gradient_params");
        return fEngine->host_grad();
      }
      const R* device_grad(int device_index = 0)
      {
        return fEngine->device_grad(device_index);
      }
      R grad(size_t p, int a, int b, size_t iC, size_t iE, bool nubar)
      {
        check_index(p < fGradIdx.size() && a >= 0 && a < N && b >= 0 && b < N && iC < fNC &&
                        iE < fNE,
                    "grad");
        const R* g = grad();
        return g[((((size_t(nubar) * fGradIdx.size() + p) * N + a) * N + b) *
                      fNC + iC) * fNE + iE];
      }

      /// Weighted gradient on the grid: g[p] = sum w * dP/dp over all grid
      /// points and channels, with w[nubar][a][b][iC][iE] (the layout of
      /// probs()). Only the gradient vector is returned; no per-point
      /// derivatives are stored. Typically w = dchi2/dP.
      std::vector<R> weighted_gradient(const std::vector<R>& w,
                                       Flavor which = Flavor::Both)
      {
        require_params();
        if (w.size() != 2 * size_t(N) * N * fNC * fNE)
          throw std::invalid_argument("weighted_gradient: weights must have "
                                      "the layout of probs()");
        std::vector<R> g(fGradIdx.size(), R(0));
        fEngine->weighted_grad(fPrepared, chunks(), int(fGradIdx.size()), which,
                               w.data(), g.data());
        return g;
      }

      /// weighted_gradient() with the weights already on the GPU (e.g.
      /// computed there by the caller), avoiding their upload: w[k] points to
      /// device memory on devices()[k] holding that device's share of the
      /// weights, in the layout of device_probs(k) (with one device: the
      /// layout of probs()). The weights must be ready (computed on, or
      /// synchronised with, the device before the call). GPU backend only.
      std::vector<R> weighted_gradient_device(const std::vector<const R*>& w,
                                              Flavor which = Flavor::Both)
      {
        require_params();
        std::vector<R> g(fGradIdx.size(), R(0));
        fEngine->weighted_grad_device(fPrepared, chunks(), int(fGradIdx.size()), which,
                                      w, g.data());
        return g;
      }

      /// weighted_gradient_binned() with device-resident weights in the
      /// layout of device_binned(k) (see weighted_gradient_device()).
      std::vector<R> weighted_gradient_binned_device(const std::vector<const R*>& w,
                                                     Flavor which = Flavor::Both)
      {
        require_params();
        std::vector<R> g(fGradIdx.size(), R(0));
        fEngine->weighted_grad_binned_device(fPrepared, chunks(), int(fGradIdx.size()),
                                             which, w, g.data());
        return g;
      }

      const Prepared& prepared() const { return fPrepared; }

      /// Launch the grid computation (asynchronous on GPU).
      void calculate(Flavor which = Flavor::Both)
      {
        require_params();
        fProbsValid = false;
        fEngine->calculate(fPrepared, which);
        fProbsValid = true;
      }

      void wait() { fEngine->wait(); }

      /// Host array probs[nubar][a][b][iC][iE]; waits for completion.
      const R* probs()
      {
        require_result(fProbsValid, "probs", "calculate() since the last set_grid");
        return fEngine->host_probs();
      }

      /// Device array (same layout) on the given device index (GPU only).
      const R* device_probs(int device_index = 0)
      {
        return fEngine->device_probs(device_index);
      }

      /// P(a -> b) at grid point (iC, iE).
      R prob(int a, int b, size_t iC, size_t iE, bool nubar)
      {
        check_index(a >= 0 && a < N && b >= 0 && b < N && iC < fNC && iE < fNE, "prob");
        const R* p = probs();
        return p[(((size_t(nubar) * N + a) * N + b) * fNC + iC) * fNE + iE];
      }

      size_t n_energies() const { return fNE; }
      size_t n_cosines() const { return fNC; }

      //.......................................................................
      /// Bin-averaged probabilities on a 2D (E, cosZ) binning.
      ///
      /// E: nglE Gauss-Legendre nodes per bin, uniform in E, log E or 1/E
      /// according to `measure` (InvE is uniform in L/E at fixed baseline,
      /// the analogue of OscProb's AvgProbLoE).
      /// cosZ: uniform average with nglC Gauss-Legendre nodes; with
      /// CosZRule::LayerAdapted (default) the bin is first split at the
      /// layer-grazing cosines of the Earth model and nglC nodes are used on
      /// each piece (see CosZRule).
      void set_bins(const std::vector<double>& Eedges,
                    const std::vector<double>& Cedges, int nglE, int nglC,
                    EMeasure measure = EMeasure::Linear,
                    CosZRule rule    = CosZRule::LayerAdapted)
      {
        if (Eedges.size() < 2 || Cedges.size() < 2)
          throw std::invalid_argument("set_bins: need at least one bin");
        if (nglE < 1 || nglC < 1)
          throw std::invalid_argument("set_bins: GL orders must be >= 1");
        BinSpec<R> B;
        B.nEb  = Eedges.size() - 1;
        B.nCb  = Cedges.size() - 1;
        B.nglE = nglE;
        GaussLegendre       glE(nglE), glC(nglC);
        std::vector<double> x, w;
        for (size_t b = 0; b < B.nEb; b++) {
          double lo = Eedges[b], hi = Eedges[b + 1];
          if (!(hi > lo) || lo <= 0)
            throw std::invalid_argument("set_bins: E edges must be positive "
                                        "and increasing");
          double ulo, uhi;
          switch (measure) {
            case EMeasure::Linear: ulo = lo; uhi = hi; break;
            case EMeasure::Log: ulo = std::log(lo); uhi = std::log(hi); break;
            case EMeasure::InvE: ulo = 1 / hi; uhi = 1 / lo; break;
            default: throw std::invalid_argument("set_bins: bad measure");
          }
          glE.map(ulo, uhi, x, w);
          for (int i = 0; i < nglE; i++) {
            double e = measure == EMeasure::Linear ? x[i]
                       : measure == EMeasure::Log  ? std::exp(x[i])
                                                   : 1 / x[i];
            B.nodesE.push_back(R(e));
            B.wE.push_back(R(w[i] / (uhi - ulo)));
          }
        }

        const std::vector<double> kinks =
            rule == CosZRule::LayerAdapted ? fEarth.GetGrazingCosines()
                                           : std::vector<double>{};
        B.offC.push_back(0);
        for (size_t b = 0; b < B.nCb; b++) {
          double lo = Cedges[b], hi = Cedges[b + 1];
          if (!(hi > lo) || lo < -1 || hi > 1)
            throw std::invalid_argument("set_bins: cosZ edges must be "
                                        "increasing within [-1, 1]");
          std::vector<double> brk = {lo};
          for (double k : kinks)
            if (k > lo && k < hi) brk.push_back(k);
          brk.push_back(hi);
          for (size_t q = 0; q + 1 < brk.size(); q++) {
            double a = brk[q], c = brk[q + 1];
            if (rule == CosZRule::Plain) {
              glC.map(a, c, x, w);
              for (int j = 0; j < nglC; j++) {
                B.nodesC.push_back(R(x[j]));
                B.wC.push_back(R(w[j] / (hi - lo)));
              }
            }
            else {
              // cosZ = a + (c-a)(1 - cos(pi u))/2, u in [0, 1]
              glC.map(0, 1, x, w);
              for (int j = 0; j < nglC; j++) {
                double u   = x[j];
                double cz  = a + (c - a) * 0.5 * (1 - std::cos(M_PI * u));
                double jac = (c - a) * 0.5 * M_PI * std::sin(M_PI * u);
                B.nodesC.push_back(R(cz));
                B.wC.push_back(R(w[j] * jac / (hi - lo)));
              }
            }
          }
          B.offC.push_back(B.nodesC.size());
        }
        fBinnedValid = fBinnedGradValid = false;
        fEngine->set_bins(B);
        fNEb = B.nEb;
        fNCb = B.nCb;
        fBinArgs  = BinArgs{Eedges, Cedges, nglE, nglC, measure, rule};
        fHaveBins = true;
      }

      /// Launch the bin-averaged computation (asynchronous on GPU).
      void calculate_binned(Flavor which = Flavor::Both)
      {
        require_params();
        fBinnedValid = false;
        fEngine->calculate_binned(fPrepared, which);
        fBinnedValid = true;
      }

      /// Launch the bin-averaged computation; with gradient = true also the
      /// bin-averaged derivatives for the selected parameters (see
      /// binned_grad()).
      void calculate_binned(Flavor which, bool gradient)
      {
        if (!gradient) return calculate_binned(which);
        require_params();
        fBinnedValid = fBinnedGradValid = false;
        fEngine->calculate_binned_grad(fPrepared, chunks(), int(fGradIdx.size()), which);
        fBinnedValid = fBinnedGradValid = true;
      }

      /// Bin-averaged gradients grad[nubar][p][a][b][iCb][iEb]; waits.
      const R* binned_grad()
      {
        require_result(fBinnedGradValid, "binned_grad",
                       "calculate_binned(which, true) since the last set_bins or "
                       "set_gradient_params");
        return fEngine->host_binned_grad();
      }
      const R* device_binned_grad(int device_index = 0)
      {
        return fEngine->device_binned_grad(device_index);
      }

      /// Weighted bin-averaged gradient: g[p] = sum w * d(avg P)/dp over all
      /// bins and channels, w in the layout of binned(). Nothing per bin or
      /// node is stored.
      std::vector<R> weighted_gradient_binned(const std::vector<R>& w,
                                              Flavor which = Flavor::Both)
      {
        require_params();
        if (w.size() != 2 * size_t(N) * N * fNCb * fNEb)
          throw std::invalid_argument("weighted_gradient_binned: weights must "
                                      "have the layout of binned()");
        std::vector<R> g(fGradIdx.size(), R(0));
        fEngine->weighted_grad_binned(fPrepared, chunks(), int(fGradIdx.size()), which,
                                      w.data(), g.data());
        return g;
      }

      /// Host array avg[nubar][a][b][iCbin][iEbin]; waits for completion.
      const R* binned()
      {
        require_result(fBinnedValid, "binned", "calculate_binned() since the last set_bins");
        return fEngine->host_binned();
      }

      const R* device_binned(int device_index = 0)
      {
        return fEngine->device_binned(device_index);
      }

      /// Bin-averaged P(a -> b) in bin (iCb, iEb).
      R binned(int a, int b, size_t iCb, size_t iEb, bool nubar)
      {
        check_index(a >= 0 && a < N && b >= 0 && b < N && iCb < fNCb && iEb < fNEb, "binned");
        const R* p = binned();
        return p[(((size_t(nubar) * N + a) * N + b) * fNCb + iCb) * fNEb + iEb];
      }

      size_t n_energy_bins() const { return fNEb; }
      size_t n_cosine_bins() const { return fNCb; }

      //.......................................................................
      // Batched bin averages: many parameter points per launch on one GPU,
      // each with the propagator's Earth or its own layer densities and Z/A.
      // A point's result is that of set_params (and set_earth) followed by
      // calculate_binned for it alone, whatever the batch.

      /// out (device memory of the propagator's GPU): avg[p][nubar][a][b][iCb][iEb]
      /// (binned()'s layout per point); dout (nullptr: values only):
      /// grad[p][nubar][q][a][b][iCb][iEb] for the selected gradient
      /// parameters (binned_grad()'s layout per point). earths: nullptr (all
      /// points use earth()), or one per point with the layers of earth(), of
      /// which only densities and Z/A may differ. Asynchronous on `stream`
      /// (nullptr: the propagator's); the inputs are staged before return.
      /// Halves outside `which` are not written. Needs a propagator on one
      /// device.
      void calculate_binned_batch(const std::vector<Params>& points,
                                  const std::vector<PremModel>* earths, R* out,
                                  R* dout = nullptr, void* stream = nullptr,
                                  Flavor which = Flavor::Both)
      {
        calculate_binned_batch_impl(points, earths, out, dout, stream, which);
      }
      /// As above with per-point binned Earths (the bins, detector and
      /// azimuth of earth_model(); only densities and Z/A may differ).
      void calculate_binned_batch(const std::vector<Params>& points,
                                  const std::vector<EarthModelBinned>* earths, R* out,
                                  R* dout = nullptr, void* stream = nullptr,
                                  Flavor which = Flavor::Both)
      {
        calculate_binned_batch_impl(points, earths, out, dout, stream, which);
      }

      /// The same into host vectors on any backend, one point at a time
      /// through set_params, set_earth and calculate_binned (the reference
      /// for calculate_binned_batch); the parameters and Earth are restored.
      void binned_batch(const std::vector<Params>& points, const std::vector<PremModel>* earths,
                        std::vector<R>& out, std::vector<R>* dout = nullptr)
      {
        binned_batch_impl(points, earths, out, dout);
      }
      void binned_batch(const std::vector<Params>& points,
                        const std::vector<EarthModelBinned>* earths, std::vector<R>& out,
                        std::vector<R>* dout = nullptr)
      {
        binned_batch_impl(points, earths, out, dout);
      }

    private:
      template <class EarthT>
      void calculate_binned_batch_impl(const std::vector<Params>& points,
                                       const std::vector<EarthT>* earths, R* out, R* dout,
                                       void* stream, Flavor which)
      {
        if (!on_gpu())
          throw std::logic_error("calculate_binned_batch: device output needs the CUDA "
                                 "backend (binned_batch: host output on any backend)");
        if (fNCb == 0) throw std::logic_error("calculate_binned_batch: call set_bins first");
        const bool want = dout != nullptr;
        if (want && fGradIdx.empty())
          throw std::logic_error("calculate_binned_batch: gradients requested but no "
                                 "parameters selected (set_gradient_params)");
        const size_t np = points.size();
        if (np == 0) return;
        if (earths && earths->size() != np)
          throw std::invalid_argument("calculate_binned_batch: one Earth per point");
        int nchunk = 0;
        if (want) {
          std::vector<GradChunk<Model>> c0;
          build_chunks(points[0], c0);
          nchunk = int(c0.size());
        }
        std::vector<Prepared>         P(np);
        std::vector<GradChunk<Model>> G(np * size_t(nchunk));
        // an exception (e.g. parameters the model refuses) must not leave the
        // parallel region: keep one and rethrow it after the loop
        std::exception_ptr err;
#pragma omp parallel for schedule(static)
        for (long p = 0; p < long(np); p++) {
          try {
            P[size_t(p)] = Model::prepare(points[size_t(p)]);
            if (want) {
              std::vector<GradChunk<Model>> ch;
              build_chunks(points[size_t(p)], ch);
              std::copy(ch.begin(), ch.end(), G.begin() + long(p) * nchunk);
            }
          }
          catch (...) {
#pragma omp critical(opg_batch_prepare)
            if (!err) err = std::current_exception();
          }
        }
        if (err) std::rethrow_exception(err);
        std::vector<R> dens, zoa;
        if (earths) batch_earth_tables(*earths, dens, zoa);
        fEngine->binned_batch(np, P.data(), G.data(), nchunk, want ? int(fGradIdx.size()) : 0,
                              earths ? dens.data() : nullptr, earths ? zoa.data() : nullptr,
                              which, out, dout, stream);
      }

      template <class EarthT>
      void binned_batch_impl(const std::vector<Params>& points,
                             const std::vector<EarthT>* earths, std::vector<R>& out,
                             std::vector<R>* dout)
      {
        const size_t np = points.size();
        if (earths && earths->size() != np)
          throw std::invalid_argument("binned_batch: one Earth per point");
        const size_t per = 2 * size_t(N) * N * fNCb * fNEb, nq = fGradIdx.size();
        out.assign(np * per, R(0));
        if (dout) dout->assign(np * per * nq, R(0));
        const Params     p0  = fParams;
        const bool       had = fHaveParams;
        const EarthModel e0  = fEarth;
        if (earths) {
          std::vector<R> dens, zoa;
          batch_earth_tables(*earths, dens, zoa);  // the same checks as the device batch
        }
        auto restore = [&] {
          if (earths) set_earth(e0);
          if (had) set_params(p0);
          else fHaveParams = false;
        };
        try {
          for (size_t p = 0; p < np; p++) {
            set_params(points[p]);
            if (earths) set_earth((*earths)[p]);
            calculate_binned(Flavor::Both, dout != nullptr);
            const R* b = binned();
            std::copy(b, b + per, out.begin() + long(p * per));
            if (dout) {
              const R* g = binned_grad();
              std::copy(g, g + per * nq, dout->begin() + long(p * per * nq));
            }
          }
        }
        catch (...) {
          restore();
          throw;
        }
        restore();
      }

    public:
      /// 1D bin averages along E for a fixed path (e.g. long baseline),
      /// using nglE Gauss-Legendre nodes per bin. Returns out[a][b][iEbin].
      std::vector<R> avg_path(const std::vector<double>& Eedges, int nglE,
                              const std::vector<Segment<R>>& path, bool nubar,
                              EMeasure measure = EMeasure::Linear)
      {
        require_params();
        std::vector<R> nodes, wts;
        const size_t   nb = path_nodes(Eedges, nglE, measure, nodes, wts);
        std::vector<R> pn = prob_path(nodes, path, nubar);  // [a][b][node]
        return average_nodes(pn, size_t(N) * N, nb, nglE, wts);
      }

      /// avg_path with gradients: out[a][b][iEbin], dout[p][a][b][iEbin].
      void avg_path_grad(const std::vector<double>& Eedges, int nglE,
                         const std::vector<Segment<R>>& path, bool nubar,
                         std::vector<R>& out, std::vector<R>& dout,
                         EMeasure measure = EMeasure::Linear)
      {
        require_params();
        std::vector<R> nodes, wts, pn, dpn;
        const size_t   nb = path_nodes(Eedges, nglE, measure, nodes, wts);
        prob_path_grad(nodes, path, nubar, pn, dpn);
        out  = average_nodes(pn, size_t(N) * N, nb, nglE, wts);
        dout = average_nodes(dpn, fGradIdx.size() * N * N, nb, nglE, wts);
      }

      //.......................................................................
      // Analytic bin averages for fixed paths (avg/analytic.h; Fast, NSI,
      // NUNM, Sterile, SNSI, LIV aT3, SiderealLIV aT; Decay through
      // avg/analytic_general.h, on the host only): first-order
      // expansion of the evolution operator in 1/E on sub-bins, after
      // OscProb's PMNS_Maltoni; fast oscillations are averaged exactly. Sub-bins are computed on the GPUs with the CUDA
      // backend (double precision; opt.host = true: on the host), else on
      // the host with OpenMP.

      /// Bin averages out[a][b][bin]. edges: ascending, in E (GeV) or in L/E
      /// (km/GeV, L = total path length) according to var; measure: the
      /// averaging weight is uniform in E (Linear), log E (Log) or 1/E, i.e.
      /// L/E (InvE).
      std::vector<R> avg_path_analytic(const std::vector<double>&   edges,
                                       const std::vector<Segment<R>>& path, bool nubar,
                                       EMeasure measure = EMeasure::Linear,
                                       BinVar var = BinVar::E,
                                       const AnalyticAvgOptions& opt = {})
      {
        const auto sub = analytic_subbins(edges, path, measure, var, opt);
        return avg_path_analytic_subbins(sub, edges.size() - 1, path, nubar, opt);
      }

      /// avg_path_analytic with gradients: out[a][b][bin] and
      /// dout[p][a][b][bin] for the parameters of set_gradient_params().
      void avg_path_analytic_grad(const std::vector<double>&   edges,
                                  const std::vector<Segment<R>>& path, bool nubar,
                                  std::vector<R>& out, std::vector<R>& dout,
                                  EMeasure measure = EMeasure::Linear,
                                  BinVar var = BinVar::E,
                                  const AnalyticAvgOptions& opt = {})
      {
        const auto sub = analytic_subbins(edges, path, measure, var, opt);
        avg_path_analytic_subbins_grad(sub, edges.size() - 1, path, nubar, out, dout, opt);
      }

      /// Analytic averages over explicit sub-bins (each uniform in 1/E with
      /// a linear weight, see AnalyticSubBin), normalised per bin by the
      /// sum of the sub-bin weights: out[a][b][bin], bin < nbins. Only
      /// opt.fast_begin, fast_end and threads are used.
      std::vector<R> avg_path_analytic_subbins(const std::vector<AnalyticSubBin>& sub,
                                               size_t nbins,
                                               const std::vector<Segment<R>>& path,
                                               bool nubar, const AnalyticAvgOptions& opt = {})
      {
        require_params();
        std::vector<R> out;
        analytic::average<Model>(fPrepared, nullptr, 0, sub, nbins, path, nubar, opt, out,
                                 nullptr, fEngine.get());
        return out;
      }

      void avg_path_analytic_subbins_grad(const std::vector<AnalyticSubBin>& sub,
                                          size_t nbins, const std::vector<Segment<R>>& path,
                                          bool nubar, std::vector<R>& out,
                                          std::vector<R>& dout,
                                          const AnalyticAvgOptions& opt = {})
      {
        require_params();
        analytic::average<Model>(fPrepared, &chunks(), int(fGradIdx.size()), sub, nbins,
                                 path, nubar, opt, out, &dout, fEngine.get());
      }

      /// The sub-bins avg_path_analytic uses for these edges and path.
      static std::vector<AnalyticSubBin> analytic_subbins(const std::vector<double>& edges,
                                                          const std::vector<Segment<R>>& path,
                                                          EMeasure measure, BinVar var,
                                                          const AnalyticAvgOptions& opt = {})
      {
        if (edges.size() < 2) throw std::invalid_argument("avg_path_analytic: bad binning");
        double Ltot = 0;
        for (const auto& s : path) Ltot += double(s.length);
        if (var == BinVar::LoE && !(Ltot > 0))
          throw std::invalid_argument("avg_path_analytic: L/E edges need a path length > 0");
        std::vector<double> lo, hi;
        for (size_t b = 0; b + 1 < edges.size(); b++) {
          const double e0 = edges[b], e1 = edges[b + 1];
          if (!(e1 > e0) || !(e0 > 0))
            throw std::invalid_argument("avg_path_analytic: edges must be positive and "
                                        "ascending");
          if (var == BinVar::E) { lo.push_back(1 / e1); hi.push_back(1 / e0); }
          else { lo.push_back(e0 / Ltot); hi.push_back(e1 / Ltot); }
        }
        return analytic::make_subbins(lo, hi, measure, analytic::width_rule(path, opt), opt);
      }

      //.......................................................................
      // Batched analytic averages over many parameter points (fixed path and
      // binning). A handle holds the sub-bins and, with the CUDA backend,
      // their device buffers on one device; each call evaluates a list of
      // parameter points with the gradient parameters of
      // set_gradient_params(). Each point's result depends only on its
      // parameters (bit-identical for any batch size and position).

      /// Handle of a batch configuration (sub-bins, path, nu/nubar, device).
      /// For one-segment paths the sub-bins are kept in cell order.
      struct AnalyticBatch {
          std::vector<AnalyticSubBin> sub;
          size_t                      nbins = 0;
          std::vector<Segment<R>>     path;
          bool                        nubar = false;
          AnalyticAvgOptions          opt;
          int                         device = -1;  ///< index into devices(); -1: host
          std::shared_ptr<void>       state;        ///< device buffers (engine)
          size_t n_bins() const { return nbins; }
          bool   on_device() const { return state != nullptr; }
      };

      /// Batch handle for edges/path as avg_path_analytic. With the CUDA
      /// backend (double precision, !opt.host) its buffers live on device
      /// devices()[device].
      AnalyticBatch analytic_batch(const std::vector<double>& edges,
                                   const std::vector<Segment<R>>& path, bool nubar,
                                   EMeasure measure = EMeasure::Linear, BinVar var = BinVar::E,
                                   const AnalyticAvgOptions& opt = {}, int device = 0)
      {
        return analytic_batch(analytic_subbins(edges, path, measure, var, opt),
                              edges.size() - 1, path, nubar, opt, device);
      }

      /// Batch handle for explicit sub-bins (as avg_path_analytic_subbins).
      AnalyticBatch analytic_batch(const std::vector<AnalyticSubBin>& sub, size_t nbins,
                                   const std::vector<Segment<R>>& path, bool nubar,
                                   const AnalyticAvgOptions& opt = {}, int device = 0)
      {
        if (path.empty()) throw std::invalid_argument("analytic_batch: empty path");
        for (const auto& s : sub)
          if (s.bin < 0 || size_t(s.bin) >= nbins || !(s.u0 > 0) || !(s.h >= 0))
            throw std::invalid_argument("analytic_batch: bad sub-bin");
        AnalyticBatch b;
        b.nbins = nbins;
        b.path  = path;
        b.nubar = nubar;
        b.opt   = opt;
        // one segment: sub-bins in cell order (analytic::make_cells)
        std::vector<double> uc;
        std::vector<int>    cs, perm;
        if (path.size() == 1) {
          analytic::make_cells(sub,
                               opt.cells ? analytic::cell_width(path, opt,
                                                                analytic::max_energy(sub))
                                         : 0.0,
                               opt.cell_pieces, perm, uc, cs);
          for (int i : perm) b.sub.push_back(sub[size_t(i)]);
        }
        else b.sub = sub;
        if (on_gpu() && !opt.host) {
          if (device < 0 || size_t(device) >= fDevices.size())
            throw std::invalid_argument("analytic_batch: bad device index");
          b.state = fEngine->analytic_batch_create(device, b.sub, nbins, path,
                                                   size_t(opt.batch_scratch_mb * 1048576.0),
                                                   opt.rows, uc, cs);
          if (b.state) b.device = device;
        }
        return b;
      }

      /// Batched averages into device memory of the handle's device:
      /// out[p][a][b][bin] (points.size() x N x N x nbins) and, if dout is
      /// not null, dout[p][q][a][b][bin] for the parameters of
      /// set_gradient_params(). Asynchronous on `stream` (a cudaStream_t;
      /// nullptr: the propagator's stream for that device): the call
      /// returns after enqueueing; synchronise the stream before reading.
      void avg_path_analytic_batch(const AnalyticBatch& b, const std::vector<Params>& points,
                                   R* out, R* dout, void* stream = nullptr)
      {
        if (!b.on_device())
          throw std::logic_error("avg_path_analytic_batch: device output needs a batch "
                                 "handle on a GPU (CUDA backend, double precision)");
        run_batch(b, points, out, dout, stream, true);
      }

      /// Weighted gradients of batched averages, for objectives f whose
      /// gradient only needs the contraction g[p][q] = sum over (a, b, bin)
      /// of w[p][a][b][bin] dPbar_ab(bin)/dq at point p (w = df/dPbar, in
      /// the layout of out), q over the parameters of set_gradient_params().
      /// Much cheaper than the full derivatives for one-segment paths, at
      /// any number of parameters (the probabilities are not computed:
      /// avg_path_analytic_batch with dout = nullptr gives them). Device
      /// memory of the handle's device, asynchronous on `stream` as
      /// avg_path_analytic_batch. Initial flavours outside the handle's
      /// rows do not contribute.
      void avg_path_analytic_batch_weighted(const AnalyticBatch& b,
                                            const std::vector<Params>& points, const R* w, R* g,
                                            void* stream = nullptr)
      {
        if (!b.on_device())
          throw std::logic_error("avg_path_analytic_batch_weighted: device pointers need a "
                                 "batch handle on a GPU (CUDA backend, double precision)");
        run_batch_weighted(b, points, w, g, stream, true);
      }

      /// As above with host vectors (any backend; blocking): w has
      /// points.size() x N x N x nbins entries, g gets points.size() x
      /// (number of gradient parameters).
      void avg_path_analytic_batch_weighted(const AnalyticBatch& b,
                                            const std::vector<Params>& points,
                                            const std::vector<R>& w, std::vector<R>& g)
      {
        const size_t nq = fGradIdx.size(), nch = size_t(N) * N;
        if (w.size() != points.size() * nch * b.nbins)
          throw std::invalid_argument("avg_path_analytic_batch_weighted: w size");
        g.assign(points.size() * nq, R(0));
        if (b.on_device()) {
          run_batch_weighted(b, points, w.data(), g.data(), nullptr, false);
          return;
        }
        if (fGradIdx.empty())
          throw std::logic_error("avg_path_analytic_batch_weighted: no parameters selected "
                                 "(set_gradient_params)");
        // host: full derivatives, then the contraction
        std::vector<GradChunk<Model>> ch;
        std::vector<R>                o, d;
        const size_t                  nc = nch * b.nbins;
        for (size_t p = 0; p < points.size(); p++) {
          const Prepared P = Model::prepare(points[p]);
          build_chunks(points[p], ch);
          analytic::average<Model>(P, &ch, int(nq), b.sub, b.nbins, b.path, b.nubar, b.opt, o,
                                   &d);
          for (size_t q = 0; q < nq; q++) {
            R acc = 0;
            for (size_t c = 0; c < nc; c++) acc += w[p * nc + c] * d[q * nc + c];
            g[p * nq + q] = acc;
          }
        }
      }

      /// Batched averages into host vectors (any backend): out[p][a][b][bin]
      /// and, with dout, dout[p][q][a][b][bin]. Blocking.
      void avg_path_analytic_batch(const AnalyticBatch& b, const std::vector<Params>& points,
                                   std::vector<R>& out, std::vector<R>* dout = nullptr)
      {
        const size_t nq = dout ? fGradIdx.size() : 0, nch = size_t(N) * N;
        out.assign(points.size() * nch * b.nbins, R(0));
        if (dout) dout->assign(points.size() * nq * nch * b.nbins, R(0));
        if (b.on_device()) {
          run_batch(b, points, out.data(), dout ? dout->data() : nullptr, nullptr, false);
          return;
        }
        // host: one point at a time
        std::vector<GradChunk<Model>> ch;
        std::vector<R>                o, d;
        for (size_t p = 0; p < points.size(); p++) {
          const Prepared P = Model::prepare(points[p]);
          if (dout) build_chunks(points[p], ch);
          analytic::average<Model>(P, dout ? &ch : nullptr, int(nq), b.sub, b.nbins, b.path,
                                   b.nubar, b.opt, o, dout ? &d : nullptr);
          std::copy(o.begin(), o.end(), out.begin() + p * nch * b.nbins);
          if (dout) std::copy(d.begin(), d.end(), dout->begin() + p * nq * nch * b.nbins);
        }
      }

      //.......................................................................
      // Absorption (OscProb::Absorption): flavour- and model-independent
      // attenuation exp(-sigma X / u) along the Earth path, X = column depth.

      /// Column depth sum rho L (g/cm^2) through the Earth model for each
      /// cosine of the zenith angle (binned Earth: at its azimuth).
      std::vector<double> column_depth(const std::vector<double>& cosZ) const
      {
        std::vector<double> x(cosZ.size());
        for (size_t i = 0; i < cosZ.size(); i++)
          x[i] = opg::column_depth(fEarth.FillPath(cosZ[i]));
        return x;
      }

      /// Probability of no absorption, xsec in cm^2 per nucleon, for each
      /// (cosZ[i], xsec[i]); a single xsec applies to all cosines.
      std::vector<double> transmission(const std::vector<double>& cosZ,
                                       const std::vector<double>& xsec) const
      {
        if (xsec.size() != 1 && xsec.size() != cosZ.size())
          throw std::invalid_argument("transmission: xsec must have one value or "
                                      "one per cosine");
        std::vector<double> t(cosZ.size());
        for (size_t i = 0; i < cosZ.size(); i++)
          t[i] = opg::transmission(fEarth.FillPath(cosZ[i]),
                                   xsec.size() == 1 ? xsec[0] : xsec[i]);
        return t;
      }

      /// Number of extra per-event inputs of this model in event lists
      /// (e.g. SiderealLIV: azimuth [deg], local sidereal time [h]).
      static constexpr int n_event_extra() { return n_extra_v<Model>; }

      /// Event list through the Earth model. Returns out[a][b][i]. extra:
      /// optional per-event inputs extra[x * n + i], x < n_event_extra()
      /// (empty: the values set in the parameters). azimuth: optional
      /// per-event azimuths (degrees) of the paths through a binned Earth;
      /// if empty, a model whose extra inputs include an azimuth
      /// (SiderealLIV) uses that one when extra is given, else the paths
      /// use the Earth model's azimuth (set_earth_azimuth). Ignored for PREM.
      std::vector<R> prob_points(const std::vector<R>& E,
                                 const std::vector<R>& cosZ,
                                 const std::vector<uint8_t>& nubar,
                                 const std::vector<R>& extra = {},
                                 const std::vector<R>& azimuth = {})
      {
        require_params();
        check_points(E, cosZ, nubar, extra, azimuth);
        std::vector<R> out(size_t(N) * N * E.size());
        fEngine->prob_points(fPrepared, E.data(), cosZ.data(), nubar.data(),
                             E.size(), out.data(), xdata(extra),
                             event_azimuths(extra, azimuth, E.size()));
        return out;
      }

      /// Event list with gradients: P[a][b][i] and dP[p][a][b][i].
      void prob_points_grad(const std::vector<R>& E, const std::vector<R>& cosZ,
                            const std::vector<uint8_t>& nubar, std::vector<R>& P,
                            std::vector<R>& dP, const std::vector<R>& extra = {},
                            const std::vector<R>& azimuth = {})
      {
        require_params();
        check_points(E, cosZ, nubar, extra, azimuth);
        P.assign(size_t(N) * N * E.size(), R(0));
        dP.assign(fGradIdx.size() * N * N * E.size(), R(0));
        fEngine->prob_points_grad(fPrepared, chunks(), int(fGradIdx.size()),
                                  E.data(), cosZ.data(), nubar.data(), E.size(),
                                  P.data(), dP.data(), xdata(extra),
                                  event_azimuths(extra, azimuth, E.size()));
      }

      /// Weighted gradient over an event list: g[p] = sum_i,ab w[a][b][i]
      /// dP_ab(i)/dp.
      std::vector<R> weighted_gradient_points(const std::vector<R>& E,
                                              const std::vector<R>& cosZ,
                                              const std::vector<uint8_t>& nubar,
                                              const std::vector<R>& w,
                                              const std::vector<R>& extra = {},
                                              const std::vector<R>& azimuth = {})
      {
        require_params();
        check_points(E, cosZ, nubar, extra, azimuth);
        if (w.size() != size_t(N) * N * E.size())
          throw std::invalid_argument("weighted_gradient_points: weights must "
                                      "be [a][b][i]");
        std::vector<R> g(fGradIdx.size(), R(0));
        fEngine->weighted_grad_points(fPrepared, chunks(), int(fGradIdx.size()),
                                      E.data(), cosZ.data(), nubar.data(),
                                      E.size(), w.data(), g.data(), xdata(extra),
                                      event_azimuths(extra, azimuth, E.size()));
        return g;
      }

      /// Per-analysis-bin weighted gradient over an event list:
      /// G[b][p] = sum over events i in bin b (bin[i] in [0, nbins); other
      /// events are ignored) of sum_ab w[a][b][i] dP_ab(i)/dp. Suited to
      /// likelihoods that need dN_b/dp for each analysis bin b.
      std::vector<R> weighted_gradient_points_binned(const std::vector<R>& E,
                                                     const std::vector<R>& cosZ,
                                                     const std::vector<uint8_t>& nubar,
                                                     const std::vector<R>& w,
                                                     const std::vector<int>& bin,
                                                     int nbins,
                                                     const std::vector<R>& extra = {},
                                                     const std::vector<R>& azimuth = {})
      {
        require_params();
        check_points(E, cosZ, nubar, extra, azimuth);
        if (w.size() != size_t(N) * N * E.size() || bin.size() != E.size())
          throw std::invalid_argument("weighted_gradient_points_binned: weights "
                                      "must be [N][N][n] and bins [n]");
        if (nbins < 0) throw std::invalid_argument("weighted_gradient_points_binned: nbins < 0");
        std::vector<R> G(size_t(nbins) * fGradIdx.size(), R(0));
        fEngine->weighted_grad_points_binned(fPrepared, chunks(), int(fGradIdx.size()),
                                             E.data(), cosZ.data(), nubar.data(), E.size(),
                                             w.data(), bin.data(), nbins, G.data(),
                                             xdata(extra),
                                             event_azimuths(extra, azimuth, E.size()));
        return G;
      }

      //.......................................................................
      // Production-height averaging (avg/prod_height.h)
      //.......................................................................

      /// Whether production-height averaging is available for this model.
      static constexpr bool has_prod_height() { return supports_prod_height_v<Model>; }

      /// Production-height distributions: distribution d is a histogram with
      /// bin edges edges[d] (km above the base of the Earth model's top,
      /// atmosphere layer; non-decreasing, >= 0; equal consecutive edges give
      /// a fixed height) and bin probabilities probs[d] (normalised here),
      /// uniform in height within each bin. The averages are exact (see
      /// avg/prod_height.h). Indices d are used by set_grid_prod_heights()
      /// and the event-list modes. The atmosphere (density, Z/A, type) is the
      /// Earth model's top layer, or top depth shell of a binned Earth, which
      /// must be one medium with the detector below it.
      void set_prod_heights(const std::vector<std::vector<double>>& edges,
                            const std::vector<std::vector<double>>& probs)
      {
        if constexpr (!supports_prod_height_v<Model>) EngineBase<Model>::no_prod_height();
        if (edges.size() != probs.size())
          throw std::invalid_argument("set_prod_heights: need as many edge lists as "
                                      "probability lists");
        ProdHeightTable t;
        t.set_earth(fEarth);
        for (size_t d = 0; d < edges.size(); d++) t.add(edges[d], probs[d]);
        t.scale       = fPH.scale;
        t.scale_param = fPH.scale_param;
        fEngine->set_prod_heights(t);
        fPH     = t;
        fHavePH = true;
        if (fGridDistSet)
          for (int d : fGridDist)
            if (d >= fPH.ndist()) fGridDistSet = false;  // stale: set it again
      }

      /// Number of production-height distributions.
      int n_prod_heights() const { return fHavePH ? fPH.ndist() : 0; }

      /// Common scale s of all production heights: every distribution's
      /// heights h become s h (bin edges scaled, probabilities kept; default
      /// 1). Its gradient parameter is prod_height_scale (d/ds). The
      /// atmosphere's medium extends to any height, so scaled heights above
      /// the Earth model's own atmosphere are allowed. s must be > 0.
      void set_prod_height_scale(double s)
      {
        if (!(s > 0) || !std::isfinite(s))
          throw std::invalid_argument("set_prod_height_scale: the scale must be finite and > 0");
        fPH.scale = s;
        if (fHavePH) fEngine->set_prod_height_scale(fPH.scale, fPH.scale_param);
      }
      double prod_height_scale() const { return fPH.scale; }

      /// Path length (km) through the atmosphere for production height h (km
      /// above its base) and direction cosZ, as used by the averages.
      double prod_height_path_length(double cosZ, double h) const
      {
        ProdHeightTable t;
        t.set_earth(fEarth);
        return t.path_length(cosZ, h);
      }

      /// Distribution of each grid point for calculate_prod_height():
      /// dist[iC] (one per cosine) or dist[iC * nE + iE] (one per point);
      /// -1 selects the Earth model's own atmosphere (as calculate()). Kept
      /// across set_grid() calls while its size still fits.
      void set_grid_prod_heights(const std::vector<int>& dist)
      {
        require_prod_heights();
        if (dist.size() != fNC && dist.size() != fNC * fNE)
          throw std::invalid_argument("set_grid_prod_heights: need one index per cosine "
                                      "or per grid point ([iC][iE])");
        check_dist(dist.data(), dist.size());
        const bool per_point = dist.size() != fNC;
        fEngine->set_grid_prod_heights(dist, per_point);
        fGridDist = dist;
        fGridDistSet = true;
      }

      /// Grid probabilities averaged over production heights, into probs()
      /// (and, with gradient = true, grad() for the selected parameters).
      void calculate_prod_height(Flavor which = Flavor::Both, bool gradient = false)
      {
        require_params();
        require_grid_dist();
        fProbsValid = fGradValid = false;
        fEngine->calculate_prod_height(fPrepared, gradient ? &chunks() : nullptr,
                                       int(fGradIdx.size()), which);
        fProbsValid = true;
        fGradValid  = gradient;
      }

      /// weighted_gradient() for the production-height averages.
      std::vector<R> weighted_gradient_prod_height(const std::vector<R>& w,
                                                   Flavor which = Flavor::Both)
      {
        require_params();
        require_grid_dist();
        if (w.size() != 2 * size_t(N) * N * fNC * fNE)
          throw std::invalid_argument("weighted_gradient_prod_height: weights must have "
                                      "the layout of probs()");
        std::vector<R> g(fGradIdx.size(), R(0));
        fEngine->weighted_grad_prod_height(fPrepared, chunks(), int(fGradIdx.size()), which,
                                           w.data(), g.data());
        return g;
      }

      /// Event list averaged over production heights: event i uses
      /// distribution dist[i] (-1: the Earth model's atmosphere). Returns
      /// out[a][b][i]. azimuth as for prob_points().
      std::vector<R> prob_points_prod_height(const std::vector<R>& E, const std::vector<R>& cosZ,
                                             const std::vector<uint8_t>& nubar,
                                             const std::vector<int>& dist,
                                             const std::vector<R>& azimuth = {})
      {
        require_params();
        check_prodh_points(E, cosZ, nubar, dist, azimuth);
        std::vector<R> out(size_t(N) * N * E.size());
        fEngine->prob_points_prod_height(fPrepared, nullptr, 0, E.data(), cosZ.data(),
                                         nubar.data(), dist.data(), E.size(), out.data(),
                                         nullptr, event_azimuths({}, azimuth, E.size()));
        return out;
      }

      /// ... with gradients: P[a][b][i] and dP[p][a][b][i].
      void prob_points_grad_prod_height(const std::vector<R>& E, const std::vector<R>& cosZ,
                                        const std::vector<uint8_t>& nubar,
                                        const std::vector<int>& dist, std::vector<R>& P,
                                        std::vector<R>& dP, const std::vector<R>& azimuth = {})
      {
        require_params();
        check_prodh_points(E, cosZ, nubar, dist, azimuth);
        P.assign(size_t(N) * N * E.size(), R(0));
        dP.assign(fGradIdx.size() * N * N * E.size(), R(0));
        fEngine->prob_points_prod_height(fPrepared, &chunks(), int(fGradIdx.size()), E.data(),
                                         cosZ.data(), nubar.data(), dist.data(), E.size(),
                                         P.data(), dP.data(),
                                         event_azimuths({}, azimuth, E.size()));
      }

      /// Weighted gradient over an event list of production-height averages:
      /// g[p] = sum_i,ab w[a][b][i] dP_ab(i)/dp.
      std::vector<R> weighted_gradient_points_prod_height(const std::vector<R>& E,
                                                          const std::vector<R>& cosZ,
                                                          const std::vector<uint8_t>& nubar,
                                                          const std::vector<int>& dist,
                                                          const std::vector<R>& w,
                                                          const std::vector<R>& azimuth = {})
      {
        require_params();
        check_prodh_points(E, cosZ, nubar, dist, azimuth);
        if (w.size() != size_t(N) * N * E.size())
          throw std::invalid_argument("weighted_gradient_points_prod_height: weights must "
                                      "be [a][b][i]");
        std::vector<R> g(fGradIdx.size(), R(0));
        fEngine->weighted_grad_points_prod_height(fPrepared, chunks(), int(fGradIdx.size()),
                                                  E.data(), cosZ.data(), nubar.data(),
                                                  dist.data(), E.size(), w.data(), g.data(),
                                                  event_azimuths({}, azimuth, E.size()));
        return g;
      }

      /// Fixed path with gradients: P[a][b][iE] and dP[p][a][b][iE].
      void prob_path_grad(const std::vector<R>& E, const std::vector<Segment<R>>& path,
                          bool nubar, std::vector<R>& P, std::vector<R>& dP)
      {
        require_params();
        P.assign(size_t(N) * N * E.size(), R(0));
        dP.assign(fGradIdx.size() * N * N * E.size(), R(0));
        fEngine->prob_path_grad(fPrepared, chunks(), int(fGradIdx.size()),
                                E.data(), E.size(), path.data(), int(path.size()),
                                nubar, P.data(), dP.data());
      }

      /// Fixed baseline through explicit segments. Returns out[a][b][iE].
      std::vector<R> prob_path(const std::vector<R>& E,
                               const std::vector<Segment<R>>& path, bool nubar)
      {
        require_params();
        std::vector<R> out(size_t(N) * N * E.size());
        fEngine->prob_path(fPrepared, E.data(), E.size(), path.data(),
                           int(path.size()), nubar, out.data());
        return out;
      }

    private:
      /// Prepare the points on the host (OpenMP) and run a batch on the device.
      void run_batch(const AnalyticBatch& b, const std::vector<Params>& points, R* out, R* dout,
                     void* stream, bool device_out)
      {
        const bool want = dout != nullptr;
        if (want && fGradIdx.empty())
          throw std::logic_error("avg_path_analytic_batch: gradients requested but no "
                                 "parameters selected (set_gradient_params)");
        const size_t np = points.size();
        if (np == 0) return;
        const int    npar = want ? int(fGradIdx.size()) : 0;
        int          nchunk = 0;
        if (want) {
          std::vector<GradChunk<Model>> c0;
          build_chunks(points[0], c0);
          nchunk = int(c0.size());
        }
        std::vector<Prepared>         P;
        std::vector<Mat<N, R>>        A, dA;
        std::vector<GradChunk<Model>> G;
        prepare_batch(b, points, want, nchunk, P, A, G, dA);
        fEngine->analytic_batch_run(b.state.get(), b.nubar, b.opt.fast_begin, b.opt.fast_end, np,
                                    P.data(), A.data(), G.data(), nchunk, dA.data(), npar, out,
                                    dout, stream, device_out);
      }

      void run_batch_weighted(const AnalyticBatch& b, const std::vector<Params>& points,
                              const R* w, R* g, void* stream, bool device_io)
      {
        if (fGradIdx.empty())
          throw std::logic_error("avg_path_analytic_batch_weighted: no parameters selected "
                                 "(set_gradient_params)");
        const size_t np = points.size();
        if (np == 0) return;
        std::vector<GradChunk<Model>> c0;
        build_chunks(points[0], c0);
        const int                     nchunk = int(c0.size());
        std::vector<Prepared>         P;
        std::vector<Mat<N, R>>        A, dA;
        std::vector<GradChunk<Model>> G;
        prepare_batch(b, points, true, nchunk, P, A, G, dA);
        fEngine->analytic_batch_run_weighted(b.state.get(), b.nubar, b.opt.fast_begin,
                                             b.opt.fast_end, np, P.data(), A.data(), G.data(),
                                             nchunk, dA.data(), int(fGradIdx.size()), w, g,
                                             stream, device_io);
      }

      /// Prepared states, vacuum terms and (with want) gradient passes and
      /// dA of each point of a batch.
      void prepare_batch(const AnalyticBatch& b, const std::vector<Params>& points, bool want,
                         int nchunk, std::vector<Prepared>& P, std::vector<Mat<N, R>>& A,
                         std::vector<GradChunk<Model>>& G, std::vector<Mat<N, R>>& dA) const
      {
        const size_t np   = points.size();
        const int    npar = want ? int(fGradIdx.size()) : 0;
        P.resize(np);
        A.resize(np);
        dA.resize(np * size_t(npar));
        G.resize(np * size_t(nchunk));
        std::exception_ptr err;  // as in calculate_binned_batch_impl
#pragma omp parallel for schedule(static)
        for (long p = 0; p < long(np); p++) {
          try {
            std::vector<GradChunk<Model>> ch;
            std::vector<Mat<N, R>>        da;
            P[p] = Model::prepare(points[p]);
            if (want) build_chunks(points[p], ch);
            if constexpr (has_analytic_general<Model>::value)  // device batches: never on a GPU
              analytic::vacuum_term_general<Model>(P[p], want ? &ch : nullptr, npar, b.nubar, A[p], da);
            else
              analytic::vacuum_term<Model>(P[p], want ? &ch : nullptr, npar, b.nubar, A[p], da);
            for (int c = 0; c < nchunk; c++) G[size_t(p) * nchunk + c] = ch[c];
            for (int q = 0; q < npar; q++) dA[size_t(p) * npar + q] = da[q];
          }
          catch (...) {
#pragma omp critical(opg_batch_prepare)
            if (!err) err = std::current_exception();
          }
        }
        if (err) std::rethrow_exception(err);
        for (size_t p = 0; p < np; p++)  // e.g. LIV terms growing with E
          analytic::check_supported<Model>(P[p], G.data() + p * size_t(nchunk), size_t(nchunk),
                                          b.opt);
      }

      /// Position of prod_height_scale among the selected gradient
      /// parameters into the production-height table (and the engine).
      void update_prod_height_scale_param()
      {
        if constexpr (supports_prod_height_grad_v<Model>) {
          const int sidx = int(gradient_parameter_names().size()) - 1;
          int       pos  = -1;
          for (size_t k = 0; k < fGradIdx.size(); k++)
            if (fGradIdx[k] == sidx) pos = int(k);
          if (pos != fPH.scale_param) {
            fPH.scale_param = pos;
            if (fHavePH) fEngine->set_prod_height_scale(fPH.scale, fPH.scale_param);
          }
        }
      }

      void require_prod_heights() const
      {
        if constexpr (!supports_prod_height_v<Model>) EngineBase<Model>::no_prod_height();
        if (!fHavePH)
          throw std::logic_error("opg::Propagator: call set_prod_heights() first");
      }

      void require_grid_dist() const
      {
        require_prod_heights();
        if (!fGridDistSet)
          throw std::logic_error("opg::Propagator: call set_grid_prod_heights() for the "
                                 "current grid first");
      }

      void check_dist(const int* d, size_t n) const
      {
        for (size_t i = 0; i < n; i++)
          if (d[i] < -1 || d[i] >= fPH.ndist())
            throw std::out_of_range("production heights: distribution index out of range");
      }

      void check_prodh_points(const std::vector<R>& E, const std::vector<R>& C,
                              const std::vector<uint8_t>& nb, const std::vector<int>& dist,
                              const std::vector<R>& azimuth) const
      {
        require_prod_heights();
        check_points(E, C, nb, {}, azimuth);
        if (dist.size() != E.size())
          throw std::invalid_argument("prob_points_prod_height: need one distribution index "
                                      "per event");
        check_dist(dist.data(), dist.size());
      }

      static void check_points(const std::vector<R>& E, const std::vector<R>& C,
                               const std::vector<uint8_t>& nb,
                               const std::vector<R>& extra = {},
                               const std::vector<R>& azimuth = {})
      {
        if (E.size() != C.size() || E.size() != nb.size())
          throw std::invalid_argument("prob_points: size mismatch");
        if (!extra.empty() && extra.size() != size_t(n_extra_v<Model>) * E.size())
          throw std::invalid_argument("prob_points: extra must hold n_event_extra() "
                                      "values per event ([x][i])");
        if (!azimuth.empty() && azimuth.size() != E.size())
          throw std::invalid_argument("prob_points: azimuth must have one value per event");
      }

      /// Per-event azimuths of the paths through a binned Earth (nullptr:
      /// the Earth model's). Never taken from a model's own per-event inputs
      /// (SiderealLIV's azimuth follows another convention). PREM: nullptr.
      const R* event_azimuths(const std::vector<R>& extra, const std::vector<R>& azimuth,
                              size_t n) const
      {
        (void)extra, (void)n;
        if (!fEarth.is_binned() || azimuth.empty()) return nullptr;
        return azimuth.data();
      }

      /// Gradient passes for the selected parameters (cached until the
      /// parameters or the selection change).
      const std::vector<GradChunk<Model>>& chunks()
      {
        if (fGradIdx.empty())
          throw std::logic_error("opg::Propagator: no gradient parameters "
                                 "selected (set_gradient_params)");
        if (!fChunksValid) {
          build_chunks(fParams, fChunks);
          fChunksValid = true;
        }
        return fChunks;
      }

      /// Layer (or bin) densities and Z/A of per-point Earths, dens[p][l]
      /// and zoa[p][l]; each must have the geometry of earth_model() (radii,
      /// types, detector position; binned: bins, detector and azimuth), only
      /// densities and Z/A may differ.
      template <class EarthT>
      void batch_earth_tables(const std::vector<EarthT>& earths, std::vector<R>& dens,
                              std::vector<R>& zoa) const
      {
        const EarthTable<R> base(fEarth);
        const size_t        nl = size_t(base.rows());
        dens.resize(earths.size() * nl);
        zoa.resize(earths.size() * nl);
        for (size_t p = 0; p < earths.size(); p++) {
          const EarthTable<R> t{EarthModel(earths[p])};
          if (!t.same_geometry(base))
            throw std::invalid_argument("batched bin averages: a point's Earth must have the "
                                        "layers of earth() (only densities and Z/A may differ)");
          std::copy(t.density.begin(), t.density.end(), dens.begin() + long(p * nl));
          std::copy(t.zoa.begin(), t.zoa.end(), zoa.begin() + long(p * nl));
        }
      }

      /// The gradient passes of the selected parameters at parameters p.
      void build_chunks(const Params& p, std::vector<GradChunk<Model>>& out) const
      {
        out.clear();
        if constexpr (grad_traits<Model>::enabled) {
          constexpr int K = grad_traits<Model>::K;
          using D         = Dual<R, K>;
          const int nmodel = int(parameter_names().size());
          for (size_t off = 0; off < fGradIdx.size(); off += K) {
            auto pd  = Model::template cast<D>(p);
            int  cnt = int(std::min<size_t>(K, fGradIdx.size() - off));
            GradChunk<Model> c;
            const int ntypes = int(fZoaTypes.size());
            for (int k = 0; k < K; k++) c.P.zoa_type[k] = c.P.rho_type[k] = -1;
            for (int k = 0; k < cnt; k++) {
              const int idx = fGradIdx[off + k];
              if (idx < nmodel)
                Model::template param_ref<D>(pd, idx).d[k] += R(1);
              else if (idx < nmodel + ntypes)
                c.P.zoa_type[k] = fZoaTypes[idx - nmodel];
              else if (idx < nmodel + 2 * ntypes)
                c.P.rho_type[k] = fZoaTypes[idx - nmodel - ntypes];
              // else: prod_height_scale (no dual seed; the production-height
              // code adds its derivative, see ProdHeightView::scale_param)
            }
            c.P.P    = Model::template prepare_generic<D>(pd);
            c.offset = int(off);
            c.count  = cnt;
            out.push_back(c);
          }
        }
        else {
          (void)p;
        }
      }

      /// Gauss-Legendre nodes and normalised weights for 1D E bins.
      static size_t path_nodes(const std::vector<double>& Eedges, int nglE,
                               EMeasure measure, std::vector<R>& nodes,
                               std::vector<R>& wts)
      {
        if (Eedges.size() < 2 || nglE < 1)
          throw std::invalid_argument("avg_path: bad binning");
        const size_t        nb = Eedges.size() - 1;
        GaussLegendre       gl(nglE);
        std::vector<double> x, w;
        nodes.clear();
        wts.clear();
        for (size_t b = 0; b < nb; b++) {
          double lo = Eedges[b], hi = Eedges[b + 1], ulo, uhi;
          if (!(hi > lo) || lo <= 0)
            throw std::invalid_argument("avg_path: bad E edges");
          if (measure == EMeasure::Linear) { ulo = lo; uhi = hi; }
          else if (measure == EMeasure::Log) { ulo = std::log(lo); uhi = std::log(hi); }
          else { ulo = 1 / hi; uhi = 1 / lo; }
          gl.map(ulo, uhi, x, w);
          for (int i = 0; i < nglE; i++) {
            nodes.push_back(R(measure == EMeasure::Linear ? x[i]
                              : measure == EMeasure::Log  ? std::exp(x[i])
                                                          : 1 / x[i]));
            wts.push_back(R(w[i] / (uhi - ulo)));
          }
        }
        return nb;
      }

      /// out[ch][b] = sum_i wts[b nglE + i] in[ch][b nglE + i]
      static std::vector<R> average_nodes(const std::vector<R>& in, size_t nch,
                                          size_t nb, int nglE, const std::vector<R>& wts)
      {
        const size_t   nn = nb * size_t(nglE);
        std::vector<R> out(nch * nb, R(0));
        for (size_t ch = 0; ch < nch; ch++)
          for (size_t b = 0; b < nb; b++) {
            R acc = 0;
            for (int i = 0; i < nglE; i++)
              acc += wts[b * nglE + i] * in[ch * nn + b * nglE + i];
            out[ch * nb + b] = acc;
          }
        return out;
      }

      static const R* xdata(const std::vector<R>& extra)
      {
        return extra.empty() ? nullptr : extra.data();
      }

      static void require_result(bool valid, const char* what, const char* need)
      {
        if (!valid)
          throw std::logic_error(std::string("opg::Propagator::") + what + ": no result; call " +
                                 need);
      }

      static void check_index(bool ok, const char* what)
      {
        if (!ok)
          throw std::out_of_range(std::string("opg::Propagator::") + what +
                                  ": index out of range");
      }

      void require_params() const
      {
        if (!fHaveParams)
          throw std::logic_error("opg::Propagator: call set_params() first");
      }

      std::vector<int>                    fDevices;
      EarthModel                          fEarth;
      std::unique_ptr<EngineBase<Model>>  fEngine;
      Prepared                            fPrepared{};
      Params                              fParams{};
      std::vector<std::string>            fGradNames;
      std::vector<int>                    fGradIdx;
      std::vector<int>                    fZoaTypes;  ///< layer types / regions (zoa_<t>)
      std::vector<GradChunk<Model>>       fChunks;
      bool                                fChunksValid = false;
      bool                                fHaveParams = false;
      size_t                              fNE = 0, fNC = 0;
      size_t                              fNEb = 0, fNCb = 0;
      /// set_bins arguments, to rebuild layer-adapted nodes on set_earth
      struct BinArgs {
        std::vector<double> Eedges, Cedges;
        int                 nglE = 0, nglC = 0;
        EMeasure            measure = EMeasure::Linear;
        CosZRule            rule    = CosZRule::LayerAdapted;
      };
      BinArgs                             fBinArgs;
      bool                                fHaveBins = false;
      /// Which host results match the current grid, bins and gradient
      /// selection (the getters throw otherwise rather than read past them).
      bool fProbsValid = false, fGradValid = false;
      /// production heights
      ProdHeightTable  fPH;
      bool             fHavePH = false;
      std::vector<int> fGridDist;
      bool             fGridDistSet = false;
      bool fBinnedValid = false, fBinnedGradValid = false;
  };

} // namespace opg

#endif
