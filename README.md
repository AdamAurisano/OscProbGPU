# OscProbGPU

[![CI](https://github.com/AdamAurisano/OscProbGPU/actions/workflows/ci.yml/badge.svg)](https://github.com/AdamAurisano/OscProbGPU/actions/workflows/ci.yml)

A CUDA port of selected [OscProb](https://github.com/joaoabcoelho/OscProb)
neutrino oscillation calculators, with a batched C++ API and Python bindings.

| OscProbGPU model | OscProb class            | Physics                                   |
|------------------|--------------------------|-------------------------------------------|
| `opg::Fast`      | `PMNS_Fast`              | standard 3-flavour, matter                |
| `opg::NSI`       | `PMNS_NSI`               | vector non-standard interactions          |
| `opg::NUNM`      | `PMNS_NUNM` (scale 0)    | non-unitary mixing                        |
| `opg::Sterile`   | `PMNS_Sterile(n)`        | 3+1 sterile neutrino; 3+2, 3+3 as `Sterile5`, `Sterile6` |
| `opg::Decay`     | `PMNS_Decay`             | invisible decay (non-hermitian H)         |
| `opg::LIV`       | `PMNS_LIV`               | Lorentz invariance violation (SME, d = 3..8) |
| `opg::SNSI`      | `PMNS_SNSI`              | scalar non-standard interactions          |
| `opg::Deco`      | `PMNS_Deco`              | decoherence (density matrices)            |
| `opg::SiderealLIV` | `PMNS_SiderealLIV`     | direction/sidereal-time dependent SME LIV |
| `opg::OQS`       | `PMNS_OQS`               | open quantum system (Gell-Mann basis dissipator) |

Every model runs on the GPU (one or more devices) or on a multi-threaded CPU
backend that executes the *same* `__host__ __device__` physics code. Results
are validated point by point against the original OscProb (see
[Validation](#validation)).

## Quick start

### Python

```python
import numpy as np
import oscprobgpu as opg

p = opg.Fast(devices=[0])                   # devices=[] -> CPU backend
p.set_angle(2, 3, np.arcsin(np.sqrt(0.451)))  # OscProb-style setters (1-based)
p.set_delta(1, 3, np.radians(232))
p.set_dm(3, 2.507e-3)

# Oscillogram: upload the grid once, then recompute cheaply
p.set_grid(np.geomspace(1, 100, 1000), np.linspace(-1, 0, 1000))
p.calculate()                               # asynchronous launch
P = p.probs()                               # P[nubar, a, b, iC, iE] = P(a -> b)

# Bin averages (2D Gauss-Legendre in E and cos zenith)
p.set_bins(np.geomspace(1, 100, 41), np.linspace(-1, 0, 21),
           n_gl_energy=8, n_gl_cosine=8, measure="log")
p.calculate_binned()
A = p.binned()                              # A[nubar, a, b, iCbin, iEbin]

# Event lists and fixed baselines
pts = p.prob_points(E, cosZ, nubar.astype(np.uint8))      # [a, b, i]
lbl = p.prob_path(E, np.array([[1285.0, 2.84, 0.5]]))     # [a, b, iE]
avg = p.avg_path(edges, 8, np.array([[1285.0, 2.84, 0.5]]))
```

Model-specific setters: `NSI.set_eps(i, j, value, phase)`,
`NSI.set_ferm_coup(e, u, d)`, `NUNM(scale=0)`, `NUNM.set_alpha(i, j, value,
phase)`, `NUNM.set_frac_vnc(f)`, `Decay.set_alpha2/3(a)`,
`LIV.set_aT(i, j, dim, value, phase)` (dim 3, 5, 7), `LIV.set_cT(i, j, dim,
value, phase)` (dim 4, 6, 8), `SNSI.set_eps(i, j, value, phase)` (MeV⁻²),
`SNSI.set_ferm_coup(e, u, d)`, `SNSI.set_lowest_mass(m)` (eV),
`Deco.set_gamma(j, value)` (Γ_j1 in GeV), `Deco.set_gamma32(value)`,
`Deco.set_deco_angle(theta)`, `Deco.set_power(n)`,
`SiderealLIV.set_a(i, j, coord, v)`, `set_c(i, j, c1, c2, v)`,
`set_colatitude(chi)` / `set_latitude(deg, min, sec)`,
`set_neutrino_direction(zenith, azimuth)` (fixed direction; set the latitude
first), `set_azimuth(azimuth)` (Earth paths then use their own zenith,
arccos cos θ_z), `set_time_hours(t)`, `OQS.set_deco_element(i, value)`
(|a_i|, i = 1..8), `OQS.set_deco_angle(i, j, theta)`, `OQS.set_power(n)`.
Sterile neutrinos as OscProb's `PMNS_Sterile(n)`: `opg.Sterile(nus=n)` with
n = 4 (default, 3+1), 5 or 6 returns a `Sterile`, `Sterile5` or `Sterile6`
(separate compiled classes with the same methods; `n_flavours` gives N, and
`set_angle`/`set_delta`/`set_dm` take indices up to N).
All models start
from OscProb's PDG defaults (`set_std_pars()`). See `python/examples/`:
`oscillogram.py`, `lbl_spectrum.py`, and `gradient_fit.py` (a binned
atmospheric likelihood fit with exact Jacobians from `binned_grad()`,
optionally including the outer-core Z/A). Gradients: see
[Gradients](#gradients).

### C++

```cpp
#include "opg/propagator.h"

opg::Fast<>::Params par;
opg::set_std_pars(par.mix);
par.mix.SetAngle(2, 3, std::asin(std::sqrt(0.451)));

opg::Propagator<opg::Fast<>> prop(opg::PremModel(), /*devices=*/{0});
prop.set_grid(energies, cosines);   // once
prop.set_params(par);               // per fit iteration (host-side prepare)
prop.calculate(opg::Flavor::Both);  // asynchronous
const double* P = prop.probs();     // probs[nubar][a][b][iC][iE]
double pmue = prop.prob(1, 0, iC, iE, /*nubar=*/false);
```

Sterile models: `opg::Sterile<R, N>` has N flavours (`opg::Sterile<>` is
3+1); the library compiles N = 4, 5, 6 for the GPU (aliases
`opg::Sterile5<>`, `opg::Sterile6<>`), and the CPU backend takes any N.

Link against the `OscProbGPU::oscprobgpu` CMake target. Precision is a
template parameter (`opg::Fast<float>` is compiled for the GPU for
exploration; double is the default and recommended).

## Build

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70   # CUDA auto-detected
cmake -S . -B build -DOPG_ENABLE_CUDA=OFF           # CPU only
cmake -S . -B build -DOPG_ENABLE_PYTHON=ON          # + Python module
cmake --build build -j8
scripts/fetch_test_data.sh                           # reference data for the tests
ctest --test-dir build                               # labels: cpu, gpu, python
```

GitHub Actions (`.github/workflows/ci.yml`) runs the CPU and Python tests, the
OscProb-bitwise build against OscProb's own eigensolver sources, and an
installed wheel on every push; the CUDA tests run on GPU machines by hand.

Requirements: CMake ≥ 3.18, C++17, optionally CUDA ≥ 11 (tested with 11.8 on
V100) and Python ≥ 3.8 with numpy. nanobind (BSD) and doctest (MIT) are
vendored in `third_party/`. With the module built, use
`PYTHONPATH=build/python`, or install the package with pip
(scikit-build-core; CUDA is used when `nvcc` is found):

```sh
pip install ".[test]"
pip install . --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=70
OPG_TEST_DATA_DIR=$PWD/tests/data pytest python/tests
```

The pip build has been tested with the CPU backend (Python 3.12, numpy 2.5);
the CUDA module is tested through the CMake build.

`PremModel()` without a file name loads `prem_default.txt` (and
`EarthModelBinned()` loads `earth_binned_default.txt`) from
`$OPG_DATA_DIR` when that is set, else from the source tree's `data/` (CMake
builds compile that path in). Wheels ship the Earth model tables in
`oscprobgpu/data` and point `OPG_DATA_DIR` there on import, so an installed
package does not depend on the source tree.

On pre-Ampere GPUs with old drivers (no PTX JIT), set
`CMAKE_CUDA_ARCHITECTURES` to the exact SM of the card.

| CMake option          | Default | Meaning |
|-----------------------|---------|---------|
| `OPG_ENABLE_CUDA`     | auto    | build the CUDA backend |
| `OPG_ENABLE_PYTHON`   | OFF     | build the `oscprobgpu` Python module |
| `OPG_ENABLE_TESTS`    | ON      | build the test suites |
| `OPG_ENABLE_GRADIENTS`| ON      | compile the gradient code paths |
| `OPG_OSCPROB_BITWISE` | OFF     | call the 3x3 eigensolver exactly as OscProb (bit-identical on CPU, ~2x slower) |
| `OPG_OSCPROB_DIR`     | `../OscProb` | original sources, used only by tests (bitwise eigensolver check) |

## Design

* **Single-source physics.** Header-only `OPG_HD` functions on fixed-size
  `Mat<N, Real>` over a small POD `Complex<Real>`; the CPU backend (OpenMP) and
  the CUDA backend run the same code.
* **Lifecycle** (after CUDAProb3): grids and Earth tables are uploaded once into
  persistent device buffers; `calculate()` only launches; results stay on the
  device and are copied to pinned host memory on first access. Device pointers
  are available (`device_probs()`) for GPU-side consumers.
* **Parameters by value.** `Model::prepare()` builds everything that depends
  only on the parameters (e.g. `Hms = U diag(dm) U^†`, by a verbatim port of
  `PMNS_Base::BuildHms`) on the host; the resulting POD is passed by value as a
  kernel argument. There is no global device state, so several propagators can
  coexist. There is no eigensystem cache.
* **Thread mapping.** Block rows over cos zenith, threads over energy, so all
  threads of a warp walk the same layer sequence. All flavours are propagated
  together as the columns of an N x N evolution matrix.
* **Earth model.** `opg::PremModel` reproduces OscProb's `PremModel` (same
  tables, detector-layer insertion, `FillPath`), and `opg::EarthModelBinned`
  OscProb's 3D `EarthModelBinned` (see [Binned 3D Earth](#binned-3d-earth)).
  Paths are generated on the fly on the device from the layer or bin table;
  one path walker serves both models, switched at run time, so the kernels are
  compiled once.
* **Multi-GPU.** cos-zenith rows (or bins) are dealt round-robin across devices
  and gathered with strided copies into a pinned buffer. When the system cannot
  lock that much host memory (the full gradient of a large grid needs
  2·npar·N²·nC·nE values: ~8.6 GB for LIV on 1000x1000), host buffers fall back
  to ordinary pageable memory: slower copies instead of an abort
  (`OPG_NO_PINNED=1` forces the fallback, for testing).

Result layouts are structure-of-arrays:
`probs[nubar][a][b][iC][iE]`, `binned[nubar][a][b][iCbin][iEbin]`,
`prob_points -> [a][b][i]`, `prob_path -> [a][b][iE]`, with `P(a -> b)` and
flavour indices 0 = e, 1 = μ, 2 = τ, 3.. = s.

### Numerical methods

| Model | Per-segment evolution |
|-------|-----------------------|
| Fast, NSI, NUNM, SNSI, LIV | `eigh3`: analytic (trigonometric Cardano eigenvalues, eigenvectors from row cross products) on the matrix scaled to O(1), Jacobi for near-degenerate matrices; with `OPG_OSCPROB_BITWISE`, Kopp's `zheevh3` ported bit-exactly. Vacuum (ρ < 1e-6) uses the analytic PMNS eigensystem as OscProb (not for LIV, whose terms persist in vacuum) |
| Sterile (NxN, N = 4, 5, 6) | cyclic complex Jacobi with Numerical Recipes' stable update, fully unrolled (register-resident for N = 4) |
| Decay | `exp(-iHL)` by scaling and squaring with Padé degree 3–13 and Eigen's thresholds (Higham 2005), LU with partial pivoting |

### Bin averaging

`set_bins()` averages over each (E, cos zenith) bin with a tensor-product
Gauss–Legendre rule:

* **Energy:** `n_gl_energy` nodes per bin, uniform in E (`linear`), log E
  (`log`) or 1/E (`invE`, uniform in L/E at fixed baseline — the analogue of
  OscProb's `AvgProbLoE`). Converges exponentially once the nodes resolve the
  oscillation phase across the bin (rule of thumb: ≥ 3 nodes per period).
* **cos zenith:** with plain GL the convergence stalls at ~1e-3, because the
  path length in each Earth layer behaves like √(cosZ − c_k) at the cosines
  c_k where trajectories graze a layer boundary (42 such points for the
  default PREM). The default `cosz_rule="layer"` splits every bin at those
  cosines and applies GL in u with cosZ = a + (b − a)(1 − cos πu)/2 on each
  piece, which restores exponential convergence. Use ≥ 6 nodes per piece.

Measured on the reference bins (`tests/test_averaging.cpp`), error vs order:

| nodes | E only | cosZ plain | cosZ layer-adapted |
|------:|-------:|-----------:|-------------------:|
| 4     | 2.9e-2 | 9.3e-4     | 2.3e-3 |
| 8     | 4.4e-3 | 1.0e-3     | 1.6e-6 |
| 12    | 6.9e-6 | 2.4e-4     | 3.1e-10 |
| 16    | 1.1e-9 | 8.1e-4     | 3.1e-14 |

(The E column is dominated by a 1–1.5 GeV core-crossing bin spanning ~2
oscillation periods.) `avg_path()` provides 1D averages for fixed baselines.

**Batched parameter points** (fits, samplers): a coarse grid fills a GPU
poorly, one launch per parameter point (40 x 20 bins with 1 x 5 nodes is
8000 paths, 200 blocks of 64 threads). `calculate_binned_batch()` evaluates
many points per launch, with the E nodes of all points packed into the
blocks, and each point may have its own Earth (layer or bin densities and
Z/A, e.g. for fitted Earth parameters; `PremModel`s, or `EarthModelBinned`s
with the propagator's bins, detector and azimuth):

```cpp
prop.set_bins(E_edges, cosZ_edges, 1, 5);           // as for calculate_binned()
prop.set_gradient_params({"th23", "dm31"});
std::vector<opg::PremModel> earths = ...;          // optional, one per point
// out[p][nubar][a][b][iCb][iEb], dout[p][nubar][q][a][b][iCb][iEb] in device memory
prop.calculate_binned_batch(points, &earths, out_dev, dout_dev, stream);
```

A point's result is bit-identical to `set_params()` (and `set_earth()`)
followed by `calculate_binned()` for it alone, whatever the batch; the
per-point Earths must have the layers of `earth()` (only densities and Z/A
may differ). One device per propagator; points are processed in sub-batches
whose node scratch stays below 512 MB. `binned_batch()` gives the same into
host vectors on any backend, one point at a time. On a V100 (Fast, 40 x 20
bins at 1 x 5 nodes, with gradients, batches of about 25 points) this is
0.25 ms per point, against 1.39 ms with one point per call.

In Python a list of points is the model's current parameters with some
model parameters replaced (names from `parameter_names`, values one row per
point):

```python
vals = np.array([[0.70, 2.45e-3], [0.80, 2.50e-3]])       # th23, dm31 per point
A, dA = p.binned_batch(["th23", "dm31"], vals, earths=None, gradient=True)
# A[p, nubar, a, b, iCb, iEb], dA[p, nubar, q, a, b, iCb, iEb]
out = opg.cuda_empty(A.shape)                            # or CuPy / PyTorch arrays
p.calculate_binned_batch(["th23", "dm31"], vals, out, earths=earths)  # one launch
p.wait(); A = out.get()
```

### Analytic averages (fixed paths)

`avg_path_analytic()` and `avg_path_analytic_grad()` (Fast, NSI, NUNM, Sterile of any N,
SNSI, LIV with aT⁽³⁾ only, SiderealLIV with aT only; `include/opg/avg/analytic.h`; Decay
through `include/opg/avg/analytic_general.h`, see below) average P(a → b) over bins of E or L/E for a
fixed path without resolving the oscillations, after OscProb's
`PMNS_Maltoni` (arXiv:2308.00037). To first order in u = 1/E around a
sub-bin centre, S(u₀ + δ) = S(u₀) exp(−iKδ) with K = Σ_seg T† ∫₀^L e^{iHs} (dH/du)
e^{−iHs} ds T, so in the eigenbasis of K each pair of terms is damped by
sinc((μₙ − μₘ)h). This is exact in vacuum however many periods fit in a bin;
in matter the error is second order in the sub-bin width. Bins are split
into geometric sub-bins (u_hi/u_lo = 1 + r) with r set by the binning, the
path and `tol` only (never by the oscillation parameters), so the averages
are smooth in the parameters:

```cpp
opg::Propagator<opg::Sterile<>> prop;              // CPU (OpenMP), or GPUs with {devices}
prop.set_params(par);
prop.set_gradient_params();                          // th12 ... dm41
std::vector<opg::Segment<double>> fd{{810, 2.84, 0.5, 0}};
std::vector<double> P, dP;                           // P[a][b][bin], dP[p][a][b][bin]
prop.avg_path_analytic_grad(E_edges, fd, /*nubar=*/false, P, dP,
                            opg::EMeasure::InvE,     // uniform in L/E (or Linear, Log)
                            opg::BinVar::E);         // edges in E (or LoE, km/GeV)
```

* NUNM's amplitude is Fin S Ini (α S α† with fixed α), not unitary: its
  one-segment kernels compute all final flavours instead of taking the last
  one from unitarity, and add the dIni/dFin gradient terms; cells and batch
  handles (`analytic_batch`, weighted batches) work as for the unitary
  models. On the GPU its single calls without cells take the general
  sub-bin path, faster there with gradients (V100, 16 gradients, ~500
  sub-bins: 0.72 vs 0.9 ms per call), so they agree with batches to
  round-off (~1e-12) rather than bit for bit. V100 batches, 1024 points,
  16 gradients: FD 93 ms, ND 82 ms per handle (weighted: ~70 ms).
* SNSI, LIV, SiderealLIV: the method needs H = A/E + V on each segment
  (hermitian). SNSI's scalar term enters the mass matrix, so its
  A = (M + n_f ε)²/2 depends on the segment's density and Z/A; it is
  evaluated per segment, with its derivatives (model parameters and the
  Earth `zoa_<t>`/`rho_<t>`). LIV's aT⁽³⁾ and SiderealLIV's aT terms are
  E-independent and go into V. The other LIV terms grow as E^(d−3) (cT⁽⁴⁾,
  aT⁽⁵⁾, …, cT⁽⁸⁾; SiderealLIV's cT as E); see the next item. SiderealLIV
  uses the direction and sidereal time of the
  prepared parameters (`SetNeutrinoDirection`, `SetTimeHours`), as its fixed
  paths do; in C++ batches each point carries its own (they are part of
  `Params`); Python batch points set coefficients by name and take the
  direction and time from the propagator.
* LIV terms that grow with E (dimension d ≥ 4, SiderealLIV cT) make H not
  affine in 1/E. They enter through A = dH/du taken at each sub-bin, so the
  expansion is second order in the sub-bin width, **also in vacuum** (no
  longer exact there). The caller bounds them in
  `AnalyticAvgOptions::growth` (eV at 1 GeV for the terms ∝ Eⁿ, n = 1…5,
  i.e. d = n + 3: e.g. `growth[0]` ≥ Σ |cT⁽⁴⁾| · 4/3 · 10⁹ over the matrix
  elements; SiderealLIV cT: n = 1, times its direction factors ≤ 2), and the
  width rule adds (0.005 + n(n+1)/12) gₙ Eⁿ L at the highest energy of each
  bin, so sub-bins narrow with E and never depend on the parameters. A
  point (or a gradient selection, e.g. LIV's default with cT⁽⁴⁾, even at
  zero) that uses a power without a bound is refused with
  `std::invalid_argument` (Python: `ValueError`), unless `nsub` > 0; batches
  check every point. (A phase of a zero coefficient may be selected without
  a bound: its derivative is exactly zero.) Test cases (61 log bins
  0.5–120 GeV, the three paths below, all LIV dimensions 3–8 at once with
  cT⁽⁴⁾ ~ 10⁻²² and bounds ≈ the coefficient sums; SiderealLIV cT ~ 10⁻²³):
  0.1–1.1 × tol against converged GL, linear in tol (1e-6 and 1e-8), in
  matter and vacuum. Large coefficients cost sub-bins: ~10⁴ for those 60
  bins at tol 1e-6 (cT⁽⁴⁾ E ~ 100 V at 120 GeV). Gradients (every d,
  phases, a zero coefficient, mixing) agree with long-double finite
  differences to ≤ 7e-8 relative; the fused one-segment path, cells, rows
  and batches work as for aT⁽³⁾ (batches bit-identical to single calls).
* The width rule below counts only the matter potential. E-independent LIV
  terms act like a potential in vacuum too, and SNSI's mass term changes
  between segments of different density; set `extra_potential` (eV, added to
  V in the rule) to their size, or lower `tol`, else the error grows by the
  ratio of that size to V. Test cases (61 log bins 0.5–120 GeV, 1300 km at
  2.848 g/cm³, 3 × 1000 km at 2/4.5/2 g/cm³, and 1300 km of vacuum;
  converged GL reference): LIV with aT⁽³⁾ up to 2·10⁻²¹ GeV (~20 V) at the
  default rule 1e-5 (one segment), 3e-5 (three), 4e-4 (vacuum, where the
  rule takes `max_width`), with `extra_potential` = 2 max |aT| (4·10⁻¹² eV)
  ≤ 2.5e-6; SiderealLIV (aT ≤ 3·10⁻²² GeV, `extra_potential` 4 max |aT|)
  ≤ 1.9e-6; SNSI (OscProb's test points, |n_f ε| ~ 0.2 m₁): one segment at
  the default rule ≤ 2e-6, three segments 1.2e-4, ≤ 1e-6 with
  `extra_potential` = 3·10⁻¹¹ eV. Gradients agree with long-double finite
  differences to ≤ 5e-8 relative (Earth parameters ≤ 1e-12).
  Large density contrasts between segments also exceed the rule, for every
  model: on a core-crossing path of three segments (3500 km at 4.5, 4500 km at
  11, 3500 km at 4.5 g/cm³; 0.5–10 GeV) Fast and Decay both reach ~2e-5 at the
  default tol, decreasing in proportion to tol (2e-7 at tol 1e-8).
* Decay: H = (Hms − i·Hd)/2E + V is not hermitian, so it takes a separate
  path (`analytic_general.h`, host only for now): K = Σ_seg T⁻¹ K_seg T is
  diagonalised as W diag(μ) W⁻¹ with complex μ, and pairs are averaged with
  F(μₙ − μₘ*) = j₀(zh) − iβ j₁(zh) of complex argument. Hms and Hd share the
  mixing matrix, so it stays exact in vacuum. On paths of several segments
  T⁻¹ amplifies decayed states by κ = max cond(T); beyond κ ~ 10² the
  exponential form itself loses accuracy, so such sub-bins (and any whose
  eigensystem is too ill-conditioned, e.g. at an exceptional point) are
  averaged instead by Gauss–Legendre quadrature of the exact probabilities
  (`AnalyticAvgOptions::max_amplification`, default 100). The switch moves
  bin averages by less than tol (4e-7 at α₃ = 2·10⁻⁴ eV² on the core path
  above); one-segment paths never need it, and realistic decay rates keep
  κ small. At α = 0 it reproduces Fast's averages to 4e-15. DUNE FD
  (1297 km, 0.5–10 GeV, α₃ up to 8·10⁻⁴ eV²): ≤ 7e-7 at the default tol;
  vacuum with the 1/E measure: 2e-14. Gradients (model parameters and
  Earth `zoa_<t>`/`rho_<t>`, both routes) agree with long-double finite
  differences to ≤ 3e-8 relative. Batch handles work on the host.
* Measures: uniform in E (`Linear`, the default as for `avg_path`), log E or
  1/E (`InvE`, uniform in L/E); the measure's weight enters each sub-bin
  exactly to first order.
* `AnalyticAvgOptions`: `tol` (default 1e-6; sub-bin width
  r = √(tol / (0.005 Σ V L)), V the matter potential at Z/A = 1 plus
  `extra_potential` (default 0), capped at `max_width` = 0.1; the observed
  error is ≈ 0.5–1 × tol and the cost grows as 1/√tol), `growth` (bounds
  on terms ∝ Eⁿ, see above; Python: assign the whole list), `nsub` (fixed
  sub-bins uniform in 1/E instead), `threads` (OpenMP),
  `max_amplification` (Decay, see above).
  `avg_path_analytic_subbins()` takes explicit sub-bins (e.g. OscProb's).
* Pairs whose phase sweeps more than 10⁶ rad across a sub-bin fade out
  smoothly (C² in log of the sweep) and are dropped beyond 10⁷ rad (their
  average is below 10⁻⁶ and their phases are not resolved in double
  precision), so fully fast pairs reach the incoherent limit smoothly, e.g.
  in a bin reaching L/E ~ 10⁸ km/GeV.
* Gradients are exact derivatives of the computed averages (forward mode
  through both eigen-decompositions, written with divided differences of
  smooth functions, so they stay accurate at degenerate eigenvalues), for
  the model parameters and the Earth `zoa_<t>`/`rho_<t>`. The sub-bins depend
  on the path's densities: when fitting a density scale, fix them with
  `analytic_subbins()` at the nominal path and `avg_path_analytic_subbins*()`.
* Validation (`tests/test_analytic.cpp`, `tests/validate_analytic.cpp`): with
  OscProb's own sub-bins it reproduces `PMNS_Maltoni::AvgProbLoE` to 8e-14;
  NOvA-like 3+1 configurations are in the table below.

NOvA-like 3+1 (FD: 810 km, ND: 1 km, ρ = 2.84 g/cm³), max |ΔP̄| over all 16
channels and bins, ν and ν̄, both orderings, θ₁₄ ∈ {0, 0.1}, against a
converged reference uniform in L/E (FD: 150 bins, 148 of them uniform in 1/E
between 0.3 and 44.7 GeV, plus the bin [10⁻⁵, 0.3] GeV reaching L/E =
8.1·10⁷ km/GeV; ND: 400 log bins in L/E ∈ [0.005, 5] km/GeV):

| Δm²₄₁ (eV²) | FD, tol 1e-6 | FD clamped bin | ND | FD, tol 1e-8 | FD, GL 5 nodes | FD, GL 20 nodes |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 9.6e-7 | 3.2e-9 | 7e-15 | 1.0e-8 | 2e-15 | 1e-15 |
| 0.1   | 8.6e-7 | 3.4e-9 | 1.8e-10 | 1.2e-8 | 4.3e-7 | 2e-14 |
| 1     | 6.2e-7 | 3.4e-9 | 1.9e-9 | 6.8e-9 | 0.18 | 4.9e-8 |
| 3–100 | 6.2e-7 | 3.4e-9 | 1.9e-9 | 6.8e-9 | 0.06–0.23 | 0.06–0.14 |

(GL: `avg_path` with nodes uniform in 1/E, excluding the clamped bin.)
Gradients agree with 4-point long-double finite differences to ≤ 1e-9
relative (≤ 3e-4 in the clamped bin at Δm²₄₁ = 100 eV², where the tiny
Δm² steps the finite differences need there are limited by round-off).
Time per call (16 channels; 151 FD bins → 1163 sub-bins, 400 ND bins → 400),
one thread / 14 threads of an Intel Core Ultra 5 225H: FD 8.2 / 0.8 ms,
with 12 gradients 32 / 2.9 ms; ND 2.1 / 0.43 ms, with gradients 9.9 / 1.5 ms
(FD at tol 1e-8: 54 / 5.6 ms, with gradients 242 / 25 ms). With the CUDA
backend the sub-bins run on the GPUs (the per-bin reduction stays on the
host, in a fixed order; `AnalyticAvgOptions::host` forces the host): on one
V100 FD 0.30 ms, with gradients 1.8 ms; ND 0.18 / 1.3 ms; FD at tol 1e-8:
1.2 / 8.7 ms. One-segment paths (as here) compute the value and all
gradients of a sub-bin in one pass (one GPU thread) without per-sub-bin
scratch; longer paths use one thread per sub-bin for the values and one per
sub-bin and gradient pass for the derivatives. `AnalyticAvgOptions::rows`
restricts the computation to some initial flavours (bit mask, e.g. 3 = e
and μ); the other rows are returned as zero. GPU and host
agree to ≤ 1e-10 in P̄ (phases up to 10⁶ rad at Δm²₄₁ = 100 eV²; ~1e-13 at
Δm²₄₁ ≤ 1 eV²) and 1e-9 relative in dP̄; in the clamped bin, where phases
reach 10¹⁰ rad, to 5e-11 and 1e-6.

**Batched parameter points** (fits, scans): a handle fixes the path,
binning and ν/ν̄ once; each call evaluates a list of parameter points, with
the gradient parameters of `set_gradient_params()`:

```cpp
auto fdnu = prop.analytic_batch(E_edges, fd, /*nubar=*/false,
                                opg::EMeasure::InvE, opg::BinVar::E,
                                /*opt=*/{}, /*device index=*/0);
// out[p][a][b][bin], dout[p][q][a][b][bin] in device memory of that GPU,
// asynchronous on a cudaStream_t (nullptr: the propagator's stream)
prop.avg_path_analytic_batch(fdnu, points, out_dev, dout_dev, stream);
// or into host vectors (any backend; on the CPU one point at a time)
prop.avg_path_analytic_batch(fdnu, points, out, &dout);
```

Each point's result depends only on its parameters: bit-identical for any
batch size, order and internal chunking (points are processed in chunks
whose per-(point, sub-bin) scratch stays below
`AnalyticAvgOptions::batch_scratch_mb`, 1 GB by default). Per-point
preparation runs on the host (OpenMP); each call needs exclusive use of its
handle; separate handles may run concurrently on different streams. V100,
6 gradients, host output: FD 151 bins 0.19 ms per point (values only
0.018 ms), ND 400 bins 0.15 ms (0.018 ms, dominated by the transfer of the
16-channel gradients to the host). A NOvA-like 3+1 fit (FD 150 E bins over
[0.1, 120] GeV, 541 sub-bins; ND 400 L/E bins, 430; `rows` = 3 (e, μ),
device output, 1024 points per call, `opg_bench_analytic_batch`): kernel
time with 6 gradients FD 36 ms, ND 30 ms per call (values only 5 / 4 ms).
Batch and per-point GPU results agree to
round-off of the reduction (tests: ≤ 1e-14).

**Weighted gradients.** A fit whose gradient is a contraction of the
derivatives, g = Σ w · dP̄/dθ with w = ∂f/∂P̄ (e.g. a likelihood through
templates), can ask for g directly:

```cpp
prop.avg_path_analytic_batch(fdnu, points, out_dev, nullptr, stream);   // P only
// ... w[p][a][b][bin] = df/dP from the fit (device memory, layout of out) ...
prop.avg_path_analytic_batch_weighted(fdnu, points, w_dev, g_dev, stream); // g[p][q]
```

For one-segment paths the per-channel tables are summed with the weights,
so each parameter costs one derivative of K and S and a dot product
(multi-segment paths contract the full derivatives). Host-vector overloads
exist for any backend. V100, 1024 points, `rows` = 3, per call with host
preparation: FD 30 ms with 6 gradients (full derivatives 44 ms), ND 26 ms
(37 ms); 1 gradient: 17 / 15 ms.

**Cells** (`AnalyticAvgOptions::cells`, one-segment paths): sub-bins share
one expansion over cells of relative width half the uncapped tol rule
(≤ `cell_pieces` sub-bins each), each sub-bin averaged with its offset from
the cell centre. Where bins are much narrower than the rule needs (a 1 km
near detector: 430 sub-bins → ~40 expansions) this cuts the work per
expansion point; errors stay ≈ tol (ND: ≤ 7e-7 at tol 1e-6). On the CPU, ND
values 4x and 6 gradients 1.6x faster; on the GPU only the values gain (ND
4.9 → 2.9 ms per 1024 points): the per-sub-bin tables dominate the
gradients there. Off by default.

**Python** (`Fast`, `NSI`, `NUNM`, `Sterile`, `Sterile5`, `Sterile6`, `SNSI`, `LIV`,
`SiderealLIV`): the same calls, with points
given as for `binned_batch` (names and one row of values per point) and the
options as an `AnalyticAvgOptions` object:

```python
p = opg.Sterile(devices=[0])
fd = np.array([[810.0, 2.84, 0.5]])                      # path rows: L, rho, Z/A
A = p.avg_path_analytic(E_edges, fd, nubar=False, measure="invE", var="E")
p.set_gradient_params(["th24", "dm41"])
A, dA = p.avg_path_analytic_grad(E_edges, fd, measure="invE")   # A[a, b, bin], dA[q, a, b, bin]
sub = opg.Sterile.analytic_subbins(E_edges, fd, "invE")         # rows bin, u0, h, weight, beta
opt = opg.AnalyticAvgOptions(); opt.rows = 3                     # e and mu only
h = p.analytic_batch(E_edges, fd, nubar=False, measure="invE", options=opt)
A, dA = p.avg_path_analytic_batch(h, ["th24", "dm41"], vals, gradient=True)  # host arrays
g = p.avg_path_analytic_batch_weighted(h, ["th24", "dm41"], vals, w)         # g[p, q]
p.avg_path_analytic_batch_device(h, ["th24", "dm41"], vals, out_dev, dout_dev)  # CUDA arrays
p.avg_path_analytic_batch_weighted(h, ["th24", "dm41"], vals, w_dev, g_dev)
```

`avg_path_analytic_subbins(_grad)` and `analytic_batch_subbins` take
explicit sub-bins. Device outputs are CUDA arrays (DLPack: `opg.cuda_empty`,
CuPy, PyTorch); the device calls are asynchronous on `stream` (an integer
`cudaStream_t`, 0: the propagator's), so call `p.wait()` or synchronise the
stream before reading. All long calls release the GIL: other Python threads
run meanwhile (use one propagator from one thread at a time).

## Binned 3D Earth

`opg::EarthModelBinned` ports OscProb's `EarthModelBinned` (Rebekah Pestes): an
Earth of depth x latitude x longitude bins, each with a density, a Z/A and a
region index, and a detector at a radius, latitude and longitude. Paths then
depend on the azimuth as well as the cosine of the zenith angle. The table
format, `SetDetPos(radius, lat, lon)`, `SetRegionZoA`, `GetRegionZoA`,
`ScaleRegionDensity` and `FillPath(cosT, phi)` follow OscProb; the path
segments are bit-identical to OscProb's on the CPU. The default table
(`data/earth_binned_default.txt`, from OscProb) is PREM in 44 depth bins x 3
latitudes x 4 longitudes, with the detector at 6368 km on the equator at
longitude 0.

```python
e = opg.EarthModelBinned()                  # or EarthModelBinned("my_table.txt")
e.set_det_pos(6368, 42.4, 13.5)             # radius (km), latitude, longitude (deg)
e.set_region_zoa(2, 0.47)                   # Z/A of all bins of region 2
p = opg.Fast(earth=e, devices=[0])
p.set_earth_azimuth(250)                    # azimuth of grid / bin-average paths (deg)
p.set_grid(E, cosZ); p.calculate()
P = p.prob_points(E_ev, cosZ_ev, nubar_ev, azimuth=az_ev)   # one azimuth per event
seg = e.fill_path(-0.5, 250)                # (length, density, zoa, region) rows
```

```cpp
opg::EarthModelBinned e;                    // data/earth_binned_default.txt
e.SetDetPos(6368, 42.4, 13.5);
e.SetAzimuth(250);                          // or prop.set_earth_azimuth(250)
opg::Propagator<opg::Fast<>> prop(e, {0});
auto P = prop.prob_points(E, cosZ, nubar, /*extra=*/{}, /*azimuth=*/az);
```

* **Azimuth.** As in `FillPath(cosT, phi)`: degrees from North of the direction
  from the detector to where the neutrino enters the Earth. Grids and bin
  averages use one azimuth, stored with the model (`EarthModelBinned::SetAzimuth`,
  or `set_earth_azimuth` on the propagator's copy; default 0). Event lists
  take an optional azimuth per event (`azimuth`); without it, the Earth
  model's azimuth is used. A model's own per-event inputs are never used for
  the path: SiderealLIV's `extra[0]` is the azimuth of its direction in
  OscProb's `SetNeutrinoDirection` convention, which need not match
  `FillPath`'s, so pass the path azimuth as `azimuth` as well. PREM ignores
  azimuths.
* **Regions** play the role of PREM's layer types: `earth_parameter_names`
  are `zoa_<i>` and `rho_<i>` for each region index i (Z/A of the region, and
  dP/d ln of a common density scale, as `ScaleRegionDensity`), in all
  gradient modes including reverse mode.
* **Bin averages.** The layer-adapted cos-zenith rule splits bins at the
  cosines grazing the depth-bin boundaries below the detector (and at
  cosZ = 0); latitude and longitude boundaries are not used (they move with
  the azimuth), so lateral density steps leave kinks that converge more
  slowly in the number of nodes. For the reference tables the convergence is
  that of PREM.
* **Analytic averages** (`avg_path_analytic*`) work on explicit paths: pass
  `fill_path(cosT, phi)` / `FillPath(cosT, phi)`.
* **Performance.** The walker computes latitude and longitude crossings with
  trigonometric functions, so a binned path costs more than a PREM path of
  the same number of segments, and crossings add segments (up to 88 in the
  reference cases). PREM propagation is unaffected by the switch (see
  [Performance](#performance)).
  On the GPU the segment lengths differ from the CPU's in the last bits
  (device `sin`, `asin`, `atan2`); probabilities agree with the CPU to ~3e-14
  and with OscProb to 1.5e-13 (CPU 1.5e-13, and **0** with
  `OPG_OSCPROB_BITWISE`; Fast, NSI, SiderealLIV).

## Production-height averaging

Atmospheric neutrinos are produced over a range of heights (tens of km, with
a distribution that depends on energy and direction, e.g. Honda's tables).
OscProbGPU averages the probabilities over a production-height distribution
**exactly, in one propagation per point**, with gradients.

**Method** (`include/opg/avg/prod_height.h`). The atmosphere is the Earth
model's top layer (PREM: 0.001 g/cm³ from 6371 km up), a single segment of
constant matter whose length L is the only thing the height changes; the rest
of the path (and so its evolution `Rest`, including the model's final
rotation) does not depend on it. With the atmosphere's Hamiltonian
H = V diag(λ) V†, the amplitude for a fixed height is
S(L) = Rest · V diag(e^{−iλL}) V† · I₀ (I₀ the model's initial state), so

  ⟨P(a → b)⟩ = Σ_jk A_bj B_ja conj(A_bk B_ka) φ(λ_j − λ_k),
  A = Rest V, B = V† I₀, φ(ω) = ⟨e^{−iωL}⟩,

i.e. the initial density matrix decoheres in the atmosphere's eigenbasis by
the characteristic function φ of the path-length distribution and is then
propagated through the Earth. Matter in the atmosphere is kept (the averaged
segment is not assumed to be vacuum), so the result is exact for the model's
own atmosphere.

**Height distributions** are histograms, uniform in height within each bin
(a bin of zero width is a fixed height), with heights in km above the base of
the atmosphere (PREM: above 6371 km; the default PREM atmosphere is 15 km
thick, i.e. the plain calculators use a fixed height of 15 km). The path
length is L(h) = √((r_s + h)² − r_d² sin²θ) − √(r_s² − r_d² sin²θ) (r_s the
atmosphere's base, r_d ≤ r_s the detector radius), so a bin uniform in h is
not uniform in L: its density in L is dh/dL = g(L)/Δh with
g = (L + c)/√((L + c)² + r_d² sin²θ). g is analytic with singularities at
least r_s ≈ 6371 km from the bin's range, and is replaced on each bin by its
degree-11 Legendre interpolant at 12 Gauss–Legendre nodes (error below
(hw / 2r_s)¹², hw the half width of the bin in L: < 1e-15 for ranges up to
~1000 km of path, i.e. ~80 km of height at the horizon; coefficients below
1e-18 of the bin's weight are dropped). The oscillating factor is integrated
exactly against that polynomial,

  ∫₋₁¹ P_k(t) e^{−iθt} dt = 2 (−i)^k j_k(θ)

(spherical Bessel functions; Filon-type quadrature), so there is no error
growing with the phase ωL and no sampling in height. Each bin is normalised
by the integral of its interpolant, so φ(0) = 1 exactly.

**Gradients.** dH (the model's Hamiltonian in dual numbers, so Earth Z/A and
density parameters of the atmosphere's layer type are included) enters
through the two-sided Daleckii–Krein formula for
F(H)ρ = Σ_jk φ(λ_j − λ_k) P_j ρ P_k, with divided differences
[φ(λ_j − λ_k) − φ(λ_l − λ_k)]/(λ_j − λ_l) and φ′ = ⟨−iL e^{−iωL}⟩ (from the
same Bessel functions as φ); very close arguments
(|λ_j − λ_l| L_max < 2e-3) use ⟨−iL sinc(dL) e^{−iμL}⟩ with the sinc series
on Legendre series of g Lᵖ. The rest of the path is
differentiated by the models' own forward (`step_grad`) or reverse
(`adj_step`) code; the weighted modes use reverse mode where the model has it.

**Models:** Fast, NSI, NUNM (its non-unitary initial state and final rotation
are part of I₀ and Rest), LIV, SNSI and Sterile (3+1, 3+2, 3+3), i.e. the
hermitian models whose state is the amplitude matrix. The rest throw
`std::logic_error` (`has_prod_height()` is false): Decay (non-hermitian),
Deco and OQS (density matrices with dissipation), SiderealLIV (its
Hamiltonian depends on the per-path state). **Earth models:** PREM and
`EarthModelBinned`; the atmosphere must be one medium (PREM's top layer, or
the binned table's top depth shell with one density, Z/A and region in all
its bins), its layer type must not occur below it, and the detector must be
below it.

```python
p = opg.Fast(devices=[0])                     # any Earth model
edges = [np.array([0, 5, 10, 15, 20, 30, 50]),        # km above the atmosphere's base
         np.array([15.0, 15.0])]                      # a fixed height
probs = [np.array([.05, .2, .3, .25, .15, .05]), np.array([1.0])]
p.set_prod_heights(edges, probs)              # distribution d = 0, 1, ...
# grid: one distribution per cosine, or per (cosine, energy); -1 = the plain calculation
p.set_grid(E, cosZ)
p.set_grid_prod_heights(dist)                 # shape (nC,) or (nC, nE)
p.calculate_prod_height()                     # -> p.probs(), as calculate()
p.calculate_prod_height(gradient=True)        # -> p.grad()
g = p.weighted_gradient_prod_height(w)        # w shaped as probs()
# event lists: one distribution index per event (int32 or int64)
P = p.prob_points_prod_height(E_ev, cosZ_ev, nubar_ev, dist_ev)    # azimuth= for binned
P, dP = p.prob_points_grad_prod_height(E_ev, cosZ_ev, nubar_ev, dist_ev)
g = p.weighted_gradient_points_prod_height(E_ev, cosZ_ev, nubar_ev, dist_ev, w_ev)
L = p.prod_height_path_length(-0.1, 20.0)     # km of atmosphere for h = 20 km
```

In C++ the same calls are `Propagator::set_prod_heights(edges, probs)`,
`set_grid_prod_heights(dist)`, `calculate_prod_height(which, gradient)`,
`weighted_gradient_prod_height(w)`, `prob_points_prod_height(E, cosZ, nubar,
dist, azimuth)`, `prob_points_grad_prod_height(...)` and
`weighted_gradient_points_prod_height(...)`. A shared table of distributions
with an index per point is the natural form for Honda-style tables (one
histogram per (E, cosZ) table cell): PISCES- or NuTauOsc-style event lists
pass the index of the cell of each event. The plain calculators are
untouched: index −1 runs exactly the plain per-point code.

**Height scale.** `set_prod_height_scale(s)` (Python and C++; default 1)
scales every height of every distribution, h → s·h (bin edges scaled,
probabilities kept), e.g. for the uncertainty of the atmosphere's density
profile, common to all parents; changing it re-uploads nothing (cheap in a
fit loop). Its gradient parameter `prod_height_scale` is
listed in `gradient_parameter_names` and selected like the Earth parameters
(never by default); it acts in all production-height modes (grid and event
lists, stored and weighted gradients, forward and reverse mode, CPU and GPU,
PREM and binned Earth) and has derivative 0 elsewhere. Only φ depends on s:
for a bin uniform on [s a, s b] with probability p,

  dφ_bin/ds = p (b e(s b) − a e(s a)) / (s (b − a)) − φ_bin / s,  e(h) = e^{−iωL(h)}

(closed form; a fixed height h gives −iω h L′(s h) e(s h) p), and
d⟨P_ab⟩/ds = Σ_jk A_bj B_ja conj(A_bk B_ka) dφ(λ_j − λ_k)/ds. Scaled
heights may exceed the Earth model's own atmosphere: the atmosphere's medium
is taken to extend to any height. Separate scales per flavour (or parent) are
possible with separate calls, one table per flavour, each with its own
scale; for a shared scale the gradients of the calls add up. Validation
(s = 1.3, all eight models, PREM and binned, CPU and GPU): exact vs brute
force with scaled heights ≤ 3.6e-14, d/ds vs central finite differences ≤
3e-7 (3+2, 3+3; 3ν ≤ 2e-8, the FD noise), forward vs reverse mode equal to
round-off.

Not covered: the GL bin averages (`set_bins`), the analytic averages and the
batched modes (average over heights first per event or grid point, or ask).

**Compiler note (GPU).** The production-height gradient kernels, above all
with the binned Earth, have exposed optimiser bugs in nvcc: 11.8 (sm_70)
gave live local arrays and the binned walker's state the same local-memory
slots, and 13.0 (sm_75) produced wrong results or out-of-bounds local reads
for some inlining choices. The code works around both (non-inlined walk and
table functions, walker output kept in its state; see `docs/ROADMAP.md`).
After changing `include/opg/avg/prod_height.h`, the binned walker or the
nvcc version, re-run the GPU production-height tests on every architecture
you use; the CPU results are the reference.

**Validation** (`tests/test_prod_height.cpp`, `tests/gpu/test_prod_height_gpu.cpp`,
`python/tests/test_prod_height.py`; five distributions including a Honda-like
9-bin histogram to 70 km, one bin [0, 80] km, a fixed height and a mixture;
cosZ from −1 through the horizon (−0.01, 0, 0.02) to 1; 0.3–60 GeV; ν and ν̄):

| Check | Result |
|-------|--------|
| exact vs brute force (Gauss–Legendre in h, pieces of ≤ 15 rad of phase, fixed-height paths), PREM and binned Earth | ≤ 1.3e-14 (3ν models), ≤ 3.3e-14 (3+2, 3+3 with phases ~1e4 rad; GPU against the CPU reference 1.4e-12) |
| fixed height (15 km) vs the plain calculator | ≤ 2.5e-14 (3ν), ≤ 9.7e-13 (3+2, 3+3: round-off in L times the phase) |
| index −1 vs the plain calculator | bit-identical (CPU), ≤ 1e-12 (GPU, other kernels) |
| Σ_b P(a → b) − 1 | ≤ 6e-14 |
| gradients vs long-double finite differences (all model parameters) | ≤ 3e-10 (Sterile), 3e-9 (LIV, at the FD noise of cT4), others ≤ 6e-11 |
| Earth Z/A and density (atmosphere, outer core, mantle) vs FD | ≤ 6e-7 (double FD) |
| reverse vs forward mode (events, grid) | ≤ 1.8e-12 |
| GPU (GTX 1650 Ti) vs CPU: P, dP (relative), weighted gradients (both modes); grid and event lists, PREM and binned | 3ν: ≤ 2.6e-14, 1.9e-14, 4.5e-14; 3+N: ≤ 1.4e-12, 7.4e-13, 7e-13 (phases ~1e4 rad); the GPU suite repeats all checks above |

**Performance** (`opg_bench_prod_height`; 1000 x 1000 grid over cosZ ∈ [−1, 1],
ν and ν̄, one histogram on [0, 60] km per cosine row; time relative to the
plain calculation of the same grid):

| | 1 bin | 5 bins | 20 bins |
|---|---:|---:|---:|
| Fast, probabilities (GTX 1650 Ti; plain 0.71 s) | 1.10x | 1.40x | 2.47x |
| Fast, weighted gradient, 6 parameters, reverse mode (plain 3.17 s) | 1.12x | 1.36x | 2.28x |
| Sterile 3+1, probabilities (plain 2.86 s) | 1.04x | 1.18x | 1.73x |
| Sterile 3+1, weighted gradient, 12 parameters (plain 16.6 s) | 1.04x | 1.11x | 1.39x |
| Fast, probabilities, CPU 1 thread (100 x 100) | 1.11x | 1.30x | 2.01x |
| Fast, weighted gradient, CPU 1 thread | 1.08x | 1.20x | 1.66x |

The cost is the propagation plus, per height bin, one set of spherical
Bessel functions per pair of eigenvalues (3 for 3 flavours, 6 for 3+1); with
one distribution per cosine row the bins' Legendre series are computed once
per row (per block in shared memory on the GPU), with a distribution per
point or per event once per point. The plain modes are unchanged: on the GPU
their results are bit-identical to before the feature (Fast and Sterile:
grid, gradients, weighted gradients in both modes, event lists) and their
timings within 1%.


## Absorption

`OscProb::Absorption` is available as flavour- and model-independent
transmission factors (bit-identical to `Absorption::Trans`):

```python
e = opg.PremModel()
T = e.transmission(cosZ, xsec)          # P(no interaction); xsec in cm^2/nucleon
X = e.column_depth(cosZ)                 # sum rho L in g/cm^2: T = exp(-X xsec / u)
T = opg.path_transmission(path, xsec)    # fixed path
```

C++: `opg::transmission(path, xsec)`, `opg::column_depth(path)`
(`opg/earth/absorption.h`), `Propagator::transmission(cosZ, xsec)` and
`column_depth(cosZ)`.

## Gradients

Exact derivatives dP/dp with respect to the model parameters, on CPU and GPU.
**Status:** available for all ten models, for grids, event lists, fixed paths and bin averages, with respect to
the model parameters and the Earth model's Z/A per layer type (see
[docs/ROADMAP.md](docs/ROADMAP.md) for what is next). Parameters
(`parameter_names`):

| Model | Parameters |
|-------|------------|
| Fast    | `th12 th13 th23 d13 dm21 dm31` |
| NSI     | mixing, `eps_ee eps_emu eps_etau eps_mumu eps_mutau eps_tautau` (magnitudes as in `set_eps`), `ph_emu ph_etau ph_mutau`, `coup_e coup_u coup_d` |
| NUNM    | mixing, `alpha_ee alpha_mue alpha_taue alpha_mumu alpha_taumu alpha_tautau` (values as in `set_alpha`, diagonal = 1 + value), `ph_mue ph_taue ph_taumu`, `frac_vnc` |
| Sterile | `th12 th13 th23 th14 th24 th34 d13 d14 d24 dm21 dm31 dm41`; for N flavours the angles `th<ij>` (i < j), phases `d<ij>` (i + 1 < j), each ordered by j then i, then `dm<j>1` (Sterile5: 20, Sterile6: 30) |
| Decay   | mixing, `alpha2 alpha3` (eV²; at α = 0 the derivative is the one-sided one from α > 0) |
| LIV     | mixing, `aT<d>_<ab>` / `cT<d>_<ab>` magnitudes and `ph_aT<d>_<ab>` / `ph_cT<d>_<ab>` phases for d = 3..8 (60 in total; default: mixing, aT3, cT4) |
| SNSI    | NSI's, plus `mlight` (lightest mass, eV; one-sided at 0); default as NSI |
| SiderealLIV | mixing and, per flavour pair `<ab>`, `aX aY aZ cXX cYY cXY cXZ cYZ` (`aX_emu`, ...) |
| Deco    | mixing, `gamma21 gamma31` (GeV), `deco_angle`, `deco_power` (default: all but `deco_power`). Where the Γ₃₂ square-root argument vanishes (e.g. Γ₂₁ = 0) its derivative is taken as 0, so gradients stay finite at Γ = 0 |
| OQS     | mixing, `a1` .. `a8`, the angles `ang<i><j>` (1 ≤ i < j ≤ 8, e.g. `ang38`), `power` (default: mixing and `a1` .. `a8`). The 8x8 exponential is differentiated in dual arithmetic through the Padé approximant |

Earth parameters (`earth_parameter_names`, per propagator), for each layer
type t of the Earth model (region index of an `EarthModelBinned`): `zoa_<t>`,
the Z/A of all layers of that type
(`PremModel::SetLayerZoA`, `EarthModelBinned::SetRegionZoA`), and `rho_<t>`, a common relative scale of the
densities of all layers of that type: the gradient is dP/d ln ρ_t, i.e. the
change per unit fractional change of those densities (`PremModel::ScaleLayerDensity`
applies such a scale), so a 2% density uncertainty on layer type t enters a
fit as 0.02 × dP/d(rho_t). For fixed paths they apply to segments with
`layer == t`. `gradient_parameter_names` lists model and Earth parameters.

`set_gradient_params()` without arguments selects `default_gradient_params`:
all parameters except NSI's fermion couplings `coup_e coup_u coup_d`, which
are rarely fitted and must be named explicitly (as must the Earth Z/A
parameters). Phases are differentiated at
fixed magnitude, so derivatives are well defined
at zero couplings. In the NUNM high-scale scenario the derivatives include the
row normalisation of α.

Gradients are **off unless requested**: probability-only calls run the same
code as before and are unaffected, and gradient buffers are only allocated when
gradients are computed. `-DOPG_ENABLE_GRADIENTS=OFF` compiles them out.

```python
p = opg.Fast(devices=[0])
print(opg.Fast.parameter_names)   # ['th12', 'th13', 'th23', 'd13', 'dm21', 'dm31']
p.set_gradient_params(["th23", "dm31", "d13"])   # [] turns gradients off;
                                                 # no argument: defaults
p.set_grid(E, cosZ)

p.calculate_gradient()            # probabilities + gradients
P, G = p.probs(), p.grad()        # G[nubar, p, a, b, iC, iE] = dP(a->b)/dp

# Weighted mode: only sum(w * dP/dp) is formed on the device
g = p.weighted_gradient(w)        # w has the shape of probs(); g[p]
                                  # w may be a CUDA array (CuPy, PyTorch, ...)
                                  # on the propagator's GPU: no upload
d = p.device_probs()              # zero-copy DeviceArray of the GPU results:
                                  # waits for pending work when handed out;
                                  # stale (RuntimeError on use, d.valid False)
                                  # after set_grid/set_bins/set_earth

P, dP = p.prob_points_grad(E_ev, cosZ_ev, nubar_ev)   # dP[p, a, b, i]
g     = p.weighted_gradient_points(E_ev, cosZ_ev, nubar_ev, w_ev)
P, dP = p.prob_path_grad(E, path)                     # fixed baseline

# Bin averages (same Gauss-Legendre nodes and weights as binned())
p.set_bins(E_edges, cosZ_edges, 4, 4)
p.calculate_binned_gradient()
A, GA = p.binned(), p.binned_grad()   # GA[nubar, p, a, b, iCbin, iEbin]
g = p.weighted_gradient_binned(w_bins)               # w_bins: shape of binned()
A, dA = p.avg_path_grad(E_edges, 5, path)            # 1D averages, fixed path

# One gradient vector per analysis bin (e.g. dN_b/dp for a Poisson likelihood)
G = p.weighted_gradient_points_binned(E_ev, cosZ_ev, nubar_ev, w_ev, bin_ev, nbins)

p.set_gradient_params(["dm31", "zoa_0", "zoa_1"])   # inner/outer core Z/A
```

C++: `set_gradient_params()`, `calculate(Flavor, /*gradient=*/true)`, `grad()`,
`weighted_gradient()`, `prob_points_grad()`, `weighted_gradient_points()`,
`weighted_gradient_points_binned()`, `prob_path_grad()`,
`calculate_binned(Flavor, true)`, `binned_grad()`, `weighted_gradient_binned()`,
`avg_path_grad()`, `earth_parameter_names()`, and
`weighted_gradient_device()` / `weighted_gradient_binned_device()` (weights in
GPU memory, one pointer per device in the layout of `device_probs(k)` /
`device_binned(k)`) on `opg::Propagator`.

**Weighted mode.** A fit needs the gradient of a scalar such as χ², not every
dP/dp: dχ²/dp = Σ w · dP/dp with w = ∂χ²/∂P (e.g. flux × cross-section ×
exposure × ∂χ²/∂N for the bin of each point). Pass w, get one number per
parameter. For a 10⁶-point grid this avoids storing and copying
2 × N_par × 9 × 10⁶ derivatives (864 MB for 6 parameters). The sums are formed
in a fixed order, so results are reproducible run to run.

**Method.** Parameter dependence enters through the host-side prepared state,
which is computed with forward-mode dual numbers (`opg::Dual`); the value parts
are bit-identical to the plain computation. On each segment the value
eigensystem is the usual one, and the derivative of U = exp(−iHL) follows from
the Daleckii–Krein formula dU = V[(V†dH V) ∘ Γ]V†, with divided differences
Γ evaluated stably for any eigenvalue separation. Derivatives are therefore
exact (no step sizes) and well behaved at zero mixing angles and near
degeneracies. For Decay (non-hermitian H) the values come from the Padé
exponential as in the probability-only code, and the derivative from the same
formula with the complex eigensystem H = X diag(λ) X⁻¹ (cubic roots refined by
Newton steps, eigenvectors from cross products). Each segment checks that
X diag(e^{−iλL}) X⁻¹ reproduces the Padé operator to 1e-11; otherwise
(degenerate or ill-conditioned eigenvectors) it falls back to differentiating
the Padé exponential in dual arithmetic. Over 1.2M PREM segments of the test
parameter sets the fallback never triggered.

**Reverse mode (OQS).** For OQS the weighted modes (`weighted_gradient`,
`weighted_gradient_binned`, `weighted_gradient_points(_binned)`, and the
device-resident variants) run in reverse mode: a forward pass with
checkpoints every 16 segments, then a backward pass whose segment cotangent
G = L(Mᵀ, Σₐ λₐRₐᵀ) (adjoint Fréchet derivative of the 8x8 exponential, one
dual exponential per segment) is contracted with ∂M/∂p for every parameter.
The cost no longer grows with the number of parameters (43 parameters on a
500 x 500 grid, V100: 1.6 s instead of 49 s; CPU 10x). It agrees with forward
mode to ~1e-13 and is used for paths up to 256 segments and up to 96
parameters (else forward mode); `set_adjoint_gradients(false)` (Python:
`p.adjoint_gradients = False`) forces forward mode.

**Reverse mode (hermitian models).** Fast, NSI, NUNM, Sterile, LIV, SNSI and
SiderealLIV use the same reverse-mode weighted gradients (NUNM adds its
initial state α† and final rotation α). The backward step
is shared: from the segment's eigensystem it gives the cotangent H̄ of the
hamiltonian (the adjoint of the eigen-decomposition derivative), and the
parameters are obtained by contracting H̄ with ∂H/∂p. Where the hamiltonian
is affine in the segment's density and density · Z/A (Fast, NSI, NUNM, LIV,
SiderealLIV), the cotangents are first summed over the path into
Σ H̄, Σ ρH̄ and Σ ρ(Z/A)H̄, so the model parameters are contracted once per
point instead of once per segment. Sterile contracts per segment: the sums
lose about a digit at Δm²41 ~ 1 eV² for ~12% speed. Agreement with forward
mode is ≤ 5e-13 (Sterile ≤ 3.2e-12).

Parameters are processed in
passes of K directions (K = 2; K = 1 for Sterile and Deco, whose kernels
would otherwise spill registers; K = 8 for Decay, whose passes share the value
exponential and the eigensystem).

**Validation** (`tests/test_gradients.cpp`, `tests/gpu/test_gradients_gpu.cpp`,
`python/tests/test_gradients.py`): against 6-point central differences
computed entirely in long double, for every parameter of every model, the
maximum error relative to the largest derivative of each parameter is
≤ 1e-11 for generic parameters and ≤ 2.4e-10 at degenerate points (θ13 = 0,
θ12 = 0, α = 0, zero sterile mixing) and for Sterile at Δm²41 = 1.3 eV², where
the long-double reference itself is limited by phases of ~1e5 rad (PREM event
lists, test path and vacuum, ν and ν̄; GPU and CPU; test points include zero
NSI couplings and phases at π, unitary α in both NUNM scenarios, and
Δm²41 ≈ Δm²31). Probabilities are bit-identical with gradients on or off; GPU
and CPU gradients agree to 1e-13; grid, event-list and weighted modes are
consistent; multi-GPU results equal single-GPU results.

**Cost** (1000 × 1000 grid, ν and ν̄, all parameters, one V100, relative to
a probability-only evaluation of the same model; two GPUs halve the times;
`opg_bench ... grad*`, measured with `eigh3` on 2026-11-28):

| Model | Parameters | P + full gradients | Weighted mode | per parameter |
|-------|-----------:|-------------------:|--------------:|--------------:|
| Fast    | 6  | 9.7x (0.28 s)  | 8.2x (0.24 s; 11x forward) | 1.6 |
| NSI     | 18 | 31x (0.92 s)   | 9.7x (0.29 s; 32x forward) | 1.7 |
| NUNM    | 16 | 28x (0.91 s)   | 10x (0.33 s; 30x forward) | 1.8 |
| Sterile | 12 | 19x (3.1 s)    | 11x (1.8 s; 19x forward) | 1.6 |
| Decay   | 8  | 17x (1.18 s)   | 18x (1.23 s)   | 2.2 |
| LIV     | 60 | 107x (3.8 s)   | 15x (0.51 s; 109x forward) | 1.8 |
| SNSI    | 19 | 38x (1.2 s)    | 26x (0.81 s; 41x forward) | 2.0 |
| SiderealLIV | 54 | 87x (3.3 s) | 12x (0.44 s; 89x forward) | 1.6 |
| Deco    | 10 | 34x (2.0 s)    | 41x (2.4 s)    | 3.4 |
| OQS     | 43 | 352x (179 s)   | 13x (reverse mode; 358x forward) | 8.2 (weighted: 0.3) |

The weighted times include uploading the weights. On the CPU the factors are
9x, 28x, 28x, 17x and 6x for Fast, NSI, NUNM, Sterile and Decay. This is about 1.5–2 probability evaluations per
parameter: comparable to central finite differences (2 per parameter), but
exact. Deco (3.4) and OQS (8.2; 3.3 on the CPU) are the exceptions: Deco
carries three density matrices and their derivatives; OQS differentiates an
8x8 matrix exponential per segment in dual arithmetic, whose GPU kernels spill
~17 KB of registers. The weighted modes of OQS and the hermitian models use
reverse mode (see above), whose cost grows only weakly with the number of
parameters: ~13 probability evaluations in total for all 43 OQS parameters,
~15 for all 60 LIV parameters. Decay and Deco use forward mode.

## Validation

The tests compare against reference data from the original OscProb: point
`ProbMatrix` values (cache disabled), mass matrices, PREM paths, brute-force bin
averages and `AvgProb` values (≈ 39 MB, not committed). Download it into
`tests/data/` with

```sh
scripts/fetch_test_data.sh          # release asset testdata-v4, checked against tests/data/SHA256SUMS
```

or regenerate it with `reference/make_reference.sh`, which builds OscProb
(needs ROOT; the published data is from OscProb v2.4.0-6-g7c06b3e, which only changed
SiderealLIV since v2.4.0-5-g5f2d719) and runs
`reference/dump_reference.cxx`. Parameter sets follow `OscProb/test/Utils.h`
plus variants with complex phases.

Maximum |ΔP| against OscProb (all channels, ν and ν̄; test path, vacuum and a
101 x 120 PREM grid). The **0** entries need the toolchain the reference data
was made with (GCC 13, glibc 2.39, x86-64 without FMA): OscProb's Kopp path
goes through libgcc's complex division and libm, whose last bits vary between
versions. Host code is always built with `-ffp-contract=off`, so FMA-capable
targets (`-march=x86-64-v3`, or compilers defaulting to it) do not change the
results.

| Model | CPU | GPU (V100) | Notes |
|-------|-----|------------|-------|
| Fast, NSI, NUNM (scale 0) | 1.8e-13 (**0** with `OPG_OSCPROB_BITWISE`) | 1.8e-13 | |
| NUNM (scale 1) | 8.4e-14 | 8.4e-14 | see note below |
| Sterile 3+1 | 1.1e-11 | 9.6e-12 | dominated by round-off amplified by phases ~1e4 rad at Δm²₄₁ = 1.3 eV²; against a long-double calculation ours is 3–4x closer than OscProb in 3 of 4 test cases and comparable in the 4th |
| Sterile 3+2, 3+3 | 9.7e-12, 1.4e-11 | 9.9e-12, 1.4e-11 | as 3+1 (Δm² up to 1.3 and 1.7 eV², complex phases); against long double 3.1e-12 and 4.5e-12 |
| Decay | 1.1e-14 | 1.6e-14 | |
| LIV | 7.7e-13 (**0** with `OPG_OSCPROB_BITWISE`) | 1.2e-12 | test values with large LIV phases (aT ~ 1e-21 GeV over the Earth) |
| SNSI | 3.3e-13 (**0** with `OPG_OSCPROB_BITWISE`) | 5.8e-13 | the default build drops the common m₁²/2E term before squaring (more accurate than OscProb's form) |
| Deco | 1.4e-13 (**0** with `OPG_OSCPROB_BITWISE`) | 1.4e-13 | |
| SiderealLIV | 2.3e-13 (**0** with `OPG_OSCPROB_BITWISE`) | 3.2e-13 | as OscProb since 7c06b3e (PR #76): the cT terms carry the GeV → eV factor of the aT terms, and the sidereal terms act in vacuum too |
| OQS | 2.9e-15 | 4.3e-14 | the 8x8 exponential follows Eigen's MatrixExponential (same Padé degrees and scaling), with a different summation order |

Both columns were measured with `eigh3` (2026-11-28; the GPU column also
passes on a GTX 1650 Ti); both are dominated by OscProb's own round-off.

Other checks: `eigh3` has an eigen-residual below 3e-13 relative on random,
degenerate and near-degenerate matrices (1e-14 on atmospheric Hamiltonians);
the ported Kopp eigensolver is bit-identical to OscProb's `MatrixDecomp`; `Hms` and the Decay effective mass matrix are bit-identical;
PREM paths are bit-identical, and so are `EarthModelBinned` paths (1200 cases:
two tables, four detector positions including the pole and one 371 km deep,
25 cosines, 6 azimuths); `expm` agrees with Eigen to 1e-15; multi-GPU
results are bit-identical to single-GPU; bin averages agree with a 400²
brute-force midpoint average to 1.5e-6 and with OscProb's `AvgProb` to 4e-4
(within its 1e-4-target approximation).

## Differences from OscProb

* **No eigensystem cache.** On the GPU recomputation is cheaper. (OscProb's
  cache also rescales cached eigenvalues by E_cached/E, which differs from a
  fresh computation at the ulp level.)
* **Own 3x3 eigensolver.** OscProb calls Kopp's `zheevh3` on the raw
  Hamiltonian in eV (~1e-12); its error test, designed for O(1) matrices,
  then *always* takes the iterative QL fallback. We use `eigh3`
  (`include/opg/linalg/eigh3.h`), an analytic solver on H scaled to O(1) with
  a Jacobi fallback near degeneracy: ~40x more accurate than the rescaled
  `zheevh3` on atmospheric Hamiltonians (eigen-residual 1e-14 against 4e-13)
  and BSD-licensed; P agrees with OscProb to ~1e-13.
  `OPG_OSCPROB_BITWISE=ON` restores OscProb's exact call to the Kopp port.
  On the GPU, eigh3's analytic path uses products nvcc cannot fuse into FMAs
  (`__dmul_rn`), so different kernels round it the same way. The Jacobi
  fallback (shared with Sterile and the analytic averages) is left unchanged,
  so for near-degenerate matrices, mostly in matter above ~10 TeV, the
  bit-identity between GPU code paths (gradients on or off, points or bins)
  is not guaranteed there (differences at the rounding level).
* **NUNM high-scale normalisation** is applied once when parameters are set.
  OscProb normalises α inside `PropagatePath`, after the initial state has
  already been rotated by the *unnormalised* α, so the first call on a fresh
  `PMNS_NUNM(1)` object differs from subsequent calls (and α is renormalised
  at each segment). The reference values are taken after a warm-up call.
* **NUNM antineutrinos:** N → N* for antineutrinos, so α is conjugated along
  with U, and V changes sign. OscProb (7c06b3e) conjugates U and flips V but
  leaves α as it is, which breaks CPT in vacuum, P(ν̄_a→ν̄_b) = P(ν_b→ν_a),
  whenever a phase of α is non-zero. Results are identical for real α and for
  neutrinos; OscProb's antineutrinos equal ours with the α phases reversed
  (this is how the reference data are compared).
* **NUNM high scale (scale 1) is disabled.** OscProb's matter term
  α⁻¹V(α†)⁻¹ does not reproduce the evolution with a decoupled heavy state,
  which gives α†Vα at both scales, and normalising the rows of α first removes
  the diagonal α from the matter effect. `allow_high_scale` accepts it, for
  comparisons with OscProb only.
* **Sterile** uses a Jacobi eigensolver instead of Eigen's QR, and **Decay** a
  port of Eigen's matrix exponential algorithm, so results agree to round-off
  rather than bit for bit.
* **Averaging:** `set_bins()`/`avg_path()` use the Gauss–Legendre scheme
  above. Maltoni's expansion (OscProb's default for Fast and Sterile) is
  available for fixed paths as `avg_path_analytic()`, with sub-bins chosen
  from the binning rather than OscProb's `GetSamplePointsAvgClass`, gradients,
  and fading of fully fast pairs. With OscProb's sub-bins it agrees with
  `AvgProbLoE` to 8e-14. (OscProb returns NaN from the first `AvgProbLoE` call
  after `SetPath`; later calls are fine.)
* Earth models: `PremModel` and `EarthModelBinned`. `EarthModelBinned` throws
  on malformed tables instead of printing an error and clearing the model,
  stores a default azimuth (`SetAzimuth`), and stops a path that would leave
  the table (OscProb would read outside it).

## Performance

Grid of 1000 x 1000 (E, cosZ) points for ν and ν̄ (2·10⁶ points), PREM 44
layers, cosZ ∈ [−1, 0], double precision unless noted. `bench/oscillogram`
and `reference/bench_oscprob.cxx`.

| Model | OscProb, 1 thread¹ (cache on) | OscProbGPU CPU, 1 thread¹ | 1 x V100 | 2 x V100 | 1 V100 vs OscProb |
|-------|------:|------:|------:|------:|------:|
| Fast    | 5.0e4 /s | 9.6e4 /s | 7.3e7 /s | 1.3e8 /s | ~1500x |
| Fast (float) | — | — | 1.7e8 /s | 2.8e8 /s | |
| NSI     | 5.0e4 /s | 9.5e4 /s | 7.1e7 /s | 1.2e8 /s | ~1400x |
| NUNM    | 4.9e4 /s | 9.0e4 /s | 6.5e7 /s | 1.2e8 /s | ~1300x |
| Sterile | 3.2e4 /s | 1.9e4 /s | 1.2e7 /s | 2.3e7 /s | ~380x |
| Decay   | 1.4e4 /s | 6.8e4 /s | 2.9e7 /s | 5.9e7 /s | ~2100x |
| LIV     | | | 5.8e7 /s | | |
| SNSI    | | | 6.7e7 /s | | |
| SiderealLIV | | | 5.3e7 /s | | |
| Deco    | | | 3.4e7 /s | | |
| OQS     | | | 4.2e6 /s | | |

¹ Intel Core Ultra 5 225H (a different machine from the GPU host), so the last
column is indicative. GPU times exclude the one-off set-up (context creation,
uploads) and the device-to-host copy of the 144 MB result (~12 ms).

The V100 numbers were measured on 2026-11-28 with `eigh3`, the default
eigensolver since 2026-10-27 (see
[Differences from OscProb](#differences-from-oscprob)), on a shared server
(other jobs on the other GPUs; expect a few % of noise). Against the
rescaled Kopp `zheevh3` it replaced, `eigh3` is 0–14% slower in the 3x3
hermitian models on a V100, about 20% on a GTX 1650 Ti, and about 12%
slower end to end in a CPU fit. `OPG_OSCPROB_BITWISE=ON` restores the Kopp
solver.

Through the default `EarthModelBinned` (azimuth 30°, same grid, GTX 1650 Ti,
`OPG_BENCH_EARTH=binned opg_bench`): Fast 1.37 s against 1.31 s through PREM
(+4%), Sterile 6.07 s against 5.83 s (+4%), weighted gradient +7%, bin
averages +4%, event-list gradients +6–13%; `Fast<float>` 0.093 s against
0.052 s (the walker always runs in double). Adding the binned walker left
PREM within the noise (same card, interleaved runs before/after: Fast double
+0.0–0.8%, float +1.2–1.6%, NSI 0%, Sterile +0.3%, gradients +0.2%, bin
averages and event lists 0%).

Binned: 40 x 20 bins with 8 nodes per direction (and per layer piece):
6.5 ms per evaluation on 1 V100, 3.9 ms on 2 (4.3 s single-thread CPU).

Gradients (Fast, 6 parameters, 1 V100; 2 V100 in brackets; `opg_bench ... grad*`):

| Mode | Probabilities | + gradients | Weighted |
|------|------:|------:|------:|
| Grid 1000 x 1000, ν and ν̄ | 29 ms (15) | 0.28 s (0.14; 9.7x) | 0.24 s (0.17) |
| Binned 40 x 20, 8 GL nodes | 6.4 ms (4.0) | 62 ms (39) | 42 ms (29) |
| Event list, 10⁶ events | 0.11 s (0.11) | — | 0.57 s (0.34); per analysis bin (800 bins) 0.42 s (0.29) |

Event-list times include uploading the events. With weights already on the
GPU (`weighted_gradient_device`, or CUDA arrays from Python) the grid weighted
gradient takes 0.21 s on 1 V100 (0.12 s on 2) instead of 0.24 s (0.17 s). Other models: see
[Gradients](#gradients). The `gradient_fit.py` example (1200 bins, 4 GL nodes
per direction, 4 parameters including the outer-core Z/A) converges in 6
Levenberg–Marquardt iterations in 0.06 s on one V100.

## Repository layout

```
include/opg/core      Complex, Mat/Vec, constants, macros
include/opg/linalg    eigh3, Jacobi, expm, general 3x3 eigensystem; kopp/ (zheevh3, LGPL, bitwise mode only)
include/opg/physics   mixing (BuildHms port), propagation, gradients
include/opg/models    fast, nsi, nunm, sterile, decay, liv, snsi, deco, sidereal_liv, oqs
                      (hermitian3: shared 3x3 hermitian machinery)
include/opg/earth     PremModel, EarthModelBinned, on-device path walkers
include/opg/avg       Gauss-Legendre, analytic (Maltoni) averages, production-height averages
include/opg/propagator.h, engine*.h   user API and CPU backend
src/                  CUDA backend
python/               nanobind module, tests, examples
docs/ROADMAP.md       status and plans
reference/            OscProb reference generator and benchmark
tests/                doctest suites (cpu, gpu) and reference data
```

The headers under `include/opg` include each other by relative path, so a
single header such as `opg/earth/prem.h` can be used from a copy or submodule
without adding `include/` to the include path.

## Credits and licensing

OscProbGPU is a reimplementation of **[OscProb](https://github.com/joaoabcoelho/OscProb)** by
Joao Coelho and the OscProb contributors. Its models, parameter conventions, Earth model and validation
reference all follow OscProb, and much of the physics code is a direct port. If you use OscProbGPU in a
publication, please cite it as given in `CITATION.cff` and also cite OscProb through its Zenodo record
([![DOI](https://zenodo.org/badge/91241668.svg)](https://zenodo.org/badge/latestdoi/91241668)).

- **OscProb** (MIT, Copyright (c) 2017 Joao Coelho): the portions derived from it remain subject to its
  license as well, reproduced in `LICENSE-OscProb`. The Earth model tables in `data/` come from OscProb
  (`PremTables/` and, for the binned 3D model of Rebekah Pestes, `EarthTables/earth_binned_default.txt`),
  which builds them from the Preliminary Reference Earth Model (A. M. Dziewonski and D. L. Anderson,
  Phys. Earth Planet. Inter. 25 (1981) 297).
- **The 3x3 Hermitian eigensolver** in `include/opg/linalg/kopp/` is ported from Joachim Kopp's code
  (Copyright (C) 2006 Joachim Kopp; J. Kopp, Int. J. Mod. Phys. C 19 (2008) 523, arXiv:physics/0610206),
  as included in OscProb. It remains under the **GNU LGPL v2.1 or later** (`include/opg/linalg/kopp/COPYING`),
  not the BSD terms. It is compiled only with `OPG_OSCPROB_BITWISE` (bit-for-bit OscProb reproduction); the
  default build uses `eigh3` and contains no LGPL code.
- **Vendored third-party code** in `third_party/`: nanobind (BSD-3-Clause, Copyright (c) 2022 Wenzel Jakob) and
  doctest (MIT, Copyright (c) 2016-2023 Viktor Kirilov), each under its own license.
- The source code is licensed under the **BSD 3-Clause License** (`LICENSE`), Copyright (c) 2026,
  University of Cincinnati.
- The documentation (this README and `docs/`) is licensed under **CC BY 4.0** (`LICENSE-docs`).
