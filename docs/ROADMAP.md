# Roadmap

Status as of 2026-11-26: ten models (Fast, NSI, NUNM, Sterile 3+N, Decay,
LIV, SNSI, Deco, SiderealLIV, OQS) validated against OscProb on CPU and GPU;
GL and analytic bin averages, batched over parameter points; exact
averages over the production height of atmospheric neutrinos; multi-GPU;
Python bindings. Exact gradients for every model (forward mode, and reverse
mode for the weighted modes of the hermitian models and OQS), including bin
averages, Earth Z/A and density and per-analysis-bin weighted modes, with
tests, an example fit (`python/examples/gradient_fit.py`) and benchmarks.
The 3x3 hermitian eigensolver is our own `eigh3` (Kopp's LGPL `zheevh3`
only in the `OPG_OSCPROB_BITWISE` mode).

The phases below record the design history (2026-10-02 onwards).

## Gradient phases (all done)

Design (shared by all models; reuse it for new ones):

* Parameters/prepared state are templated on the scalar type at namespace
  scope (`FastParams<S>`, `FastPrepared<S>`); the model aliases
  `ParamsT<S>`/`PreparedT<S>` and provides `param_names()`, `param_ref<S>()`,
  `cast<S>()`, `prepare_generic<S>()`, `grad_chunk`, and the K-templated
  `initial_grad`, `step_grad`, `finalize_grad` (see `include/opg/models/fast.h`).
  `grad_traits<Model>` (`include/opg/physics/grad.h`) detects support; engines
  and `Propagator` need no per-model changes.
* Hermitian models: value eigensystem as usual, derivative via
  `eigen_step_grad` (Daleckii–Krein, `include/opg/physics/eigen_grad.h`), with
  dH from evaluating the model's `hamiltonian()` in `Dual` arithmetic.
* Anything that skips work for exact zeros must use `is_exact_zero()` (checks
  derivative seeds too), or derivatives at zero angles/couplings are lost.
* Value parts must stay bit-identical (tests check probabilities with gradients
  on == off).
* Validation: `tests/gradients.h` (long-double 6-point central differences,
  step 1e-4 for angles/phases/couplings and min(1e-5·|dm|, 3e-8 eV²) for
  splittings; metric = max error / max(max|ref|, floor) per parameter, floor
  1e-3, or 10 eV⁻² for splittings). New models: add a `param_points<Model>()`
  specialisation and instantiate the templated checks.
* Dual prepared states larger than the CUDA kernel-argument budget are passed
  by pointer automatically (`GradArg` in `src/engine_cuda.cu`).

### G3 — NSI, NUNM, Sterile (done)
Parameters: NSI 18 (mixing, `eps_<ab>`, `ph_<ab>`, `coup_<f>`), NUNM 16
(mixing, `alpha_<ab>`, `ph_<ab>`, `frac_vnc`), Sterile 12 (`MixingRegistry<4>`).
ε and α are stored as (magnitude, phase); NSI and NUNM scale 0 remain
bit-identical to OscProb under `OPG_OSCPROB_BITWISE`. NUNM's dual state goes to
the kernels by pointer (4 KB limit). `grad_chunk`: NSI/NUNM K = 2, Sterile
K = 1 (K = 2 spills ~5 KB on V100).

### G4 — Decay (done)
`expm` is generic over the scalar type (degree, squarings and pivots from the
values); a long-double `ExpmTraits` (Padé 13, norm ≤ 1) serves the FD
reference. `step_grad` keeps the plain `expm` for values (bit-identical) and
takes derivatives from Daleckii–Krein with the complex eigensystem of H
(`eig3_general.h`, `eigen_grad_general.h`), checked per segment by
reconstructing U; on failure it falls back to the dual `expm`
(`pade_step_grad`, not inlined on the GPU). Parameters: mixing + `alpha2`,
`alpha3` (8), tested at α = 0 and at a degenerate point (fallback). Cost on
V100: 17x a probability evaluation with K = 8 (dual-expm only: 44x).

### G5 — Binned / Earth (done)
* `calculate_binned(which, true)` / `binned_grad()`: node-grid gradients
  reduced with the GL weights; `weighted_gradient_binned()` forms node weights
  w_bin·wC·wE on the fly (nothing stored); `avg_path_grad()`.
* `zoa_<type>` parameters: model Hamiltonians take a segment whose Z/A may be
  dual (`SegmentZ`); each gradient pass (`GradPrepared`) records which
  direction seeds which layer type. Not in the defaults.
* `weighted_gradient_points_binned()`: G[bin][p] for event lists, summed per
  bin in a fixed order (per-event contractions, then one block per bin).

### G6 — Python, docs, benchmarks (done)
Python tests for every model (grid, event list, weighted, binned, default
selection), `gradient_fit.py` (binned likelihood fit with exact Jacobians,
optional core Z/A), `opg_bench` modes `grad_binned` and `grad_points`, README.

## Other improvements
* Done: weighted modes accept device-resident weights
  (`weighted_gradient_device`, `weighted_gradient_binned_device`; Python:
  CUDA arrays via DLPack, `device_probs()`/`device_binned()` views); saves the
  144 MB upload (1000 x 1000 grid: 0.29 → 0.26 s on 1 V100, 0.17 → 0.13 s on 2).
* Done: `pip install .` tested (CPU backend, Python 3.12, numpy 2.5; CUDA via
  pip untested: no pip on the GPU host).
* Investigated, no change: Decay probability kernels spill ≤ 300 bytes; their
  cost is the Padé exponential itself. Exponentials from the complex
  eigensystem (with Padé fallback) were less accurate near degeneracies
  (5e-9 vs 1e-11 in the gradient tests, 1e-13 vs 1e-14 against OscProb) and
  1.8x slower on the CPU, so Decay keeps Padé for values.
* Done: `tests/data` (OscProb references, ~52 MB) published as release
  assets (testdata-v1; testdata-v2 adds OQS; testdata-v3 regenerates
  SiderealLIV with OscProb 7c06b3e; testdata-v4 adds EarthModelBinned and
  PMNS_Sterile(5), (6)); `scripts/fetch_test_data.sh`
  (default testdata-v4) checks them against
  `tests/data/SHA256SUMS`. A new data version needs a new tag and manifest.
* Done (2026-10-27): analytic 3x3 hermitian eigensolver `eigh3`
  (`include/opg/linalg/eigh3.h`, BSD) replaces the rescaled Kopp `zheevh3`
  by default: residual ~1e-14 against 4e-13 (and 1e-3 on some generic
  random matrices), ~20% slower on a GTX 1650 Ti, 0–14% on a V100. Its
  products are unfusable on the device (`__dmul_rn`/`__fmul_rn`): with
  ordinary products nvcc contracted the a*b - c*d differences into FMAs
  differently per kernel and broke the bit identity of probabilities with
  and without gradients. Any new inlined kernel with differences of
  products needs the same treatment. Open: its Jacobi fallback (reached
  above ~10–20 TeV in matter) is not protected that way.
* Done (2026-10-24): licensing. BSD 3-Clause code, CC BY 4.0 docs; OscProb
  credited (MIT, `LICENSE-OscProb`); the Kopp port (LGPL) is compiled only
  in the bitwise mode.
* Done (2026-11-24): fixes from a code review. Stale per-device partial sums
  after `weighted_gradient_points_binned` on several GPUs; `eigh3` returned
  the identity for an all-NaN matrix; the CPU binned gradient zeroed the
  other half (ν/ν̄) on every call; result getters (`probs`, `grad`,
  `binned`, `binned_grad`, scalar accessors) now throw instead of reading
  missing or stale results (segfaults from Python); `set_earth` is atomic
  when it throws and rebuilds layer-adapted cosZ nodes when the grazing
  cosines change; `binned_batch` restores the state when it throws;
  `calculate_binned_batch` on a caller's stream is waited for before
  `set_earth`/`set_bins`/destruction; the adjoint no longer reads an
  unwritten checkpoint on zero-segment paths; wheels ship the Earth tables
  (`OPG_DATA_DIR`) instead of compiling in the source path.

## More OscProb calculators
* Done: LIV (`PMNS_LIV`, SME d = 3..8) and SNSI (`PMNS_SNSI`), bit-identical to
  OscProb with `OPG_OSCPROB_BITWISE`, with gradients (Z/A, binned, weighted).
* Done: absorption (`transmission`, `column_depth`; bit-identical to
  Absorption::Trans). Possible extension: apply σ(E) tables on the device
  (needed inside bin averages, where T varies across a bin).
* Done: Deco (`PMNS_Deco`): models may define their own state type
  (`State`, `store_probs`, `store_grads`, `contract_grads`); Deco propagates
  three density matrices, bit-identical to OscProb with
  `OPG_OSCPROB_BITWISE`; gradients from first-order perturbation theory of
  the eigensystem in dual arithmetic.
* Done: SiderealLIV (`PMNS_SiderealLIV`): per-path direction in a custom
  state (Earth paths: zenith from cosZ unless a fixed direction is set),
  bit-identical to OscProb with `OPG_OSCPROB_BITWISE`, with gradients.
  Follows OscProb 7c06b3e (PR #76, 2026-10): the cT terms carry the GeV -> eV
  factor of the aT terms, and the Hamiltonian is diagonalised in vacuum too
  (before, as OscProb 5f2d719, cT was ~1e9 too small and the sidereal terms
  were dropped in vacuum). Reference data testdata-v3.
* Done (51e2387, 481803c):
  - Deco gradients from an analytic eigenbasis formula instead of dual
    arithmetic, K = 1 (done; V100 2.8 s vs 3.7 s before for 10 params on
    1000 x 1000, 5.4 P-evals/param, was 7.0). Deco sets separate_probs: in
    gradient mode the GPU engine takes the probabilities from the
    probability-only kernels, because the Deco gradient kernels (K = 1 and
    K = 2 alike) contract multiply-adds differently and broke the
    bit-identity of P with gradients on vs off (+1 P-eval per call).
  - Per-event extra inputs for event lists (Model::n_extra; engines and
    Propagator take extra[x * n + i]); SiderealLIV takes azimuth [deg] and
    sidereal time [h] per event; Python extra=None arguments and
    n_event_extra. Done and tested on CPU, GPU and Python (tests/extras.h:
    bit-identical to per-propagator settings on CPU, ~1e-14 on GPU from the
    device sin/cos).
* Done: OQS (`PMNS_OQS`): Gell-Mann 9-vectors per initial flavour, real 8x8
  exponential per segment (`opg::expm` now also takes real `RMat`); OscProb
  references `oqs` (OscProb's test values) and `oqs_full` (all dissipator
  terms, power 1, IO); 2.9e-15 CPU, 4.3e-14 GPU. Gradients: dual Padé, K = 1,
  separate_probs; mixing, a1..a8 (default), 28 angles, power. V100: P-only
  4.1e6 /s (stack 5 KB), gradients 8.8 P-evals/param (stack 17 KB).
* Done: OQS GPU speed. Tried and dropped: Padé 13 with fewer live matrices
  and squarings applied to the vectors (no gain: an 8x8 product per thread
  cannot stay in 255 registers), and 8 lanes per point with warp shuffles
  (microbenchmark: <= 1.3x, 15x slower when groups in a warp diverge).
  Adopted: reverse-mode weighted gradients (physics/adjoint.h; models opt in
  with has_adjoint and adj_* hooks; engines use it for <= 256 segments and
  <= 96 parameters; Propagator::set_adjoint_gradients). V100, 43 params:
  13 P-evals in total instead of 378 (30x); CPU 10x; agrees with forward mode
  to ~1e-13. Candidates: other models (LIV with 60 params, Sterile, Decay).
* Done: Earth density derivatives per layer type, rho_<t> (after the
  zoa_<t>): a common relative scale of the densities of all layers of type t
  (dP/d ln rho_t; PremModel::ScaleLayerDensity). SegmentZ carries a dual
  density as well as Z/A; seed_segment seeds d(rho) = rho. All models, all
  gradient modes (incl. OQS reverse mode); vs long-double FD <= 3.3e-11.
* Done: shared reverse mode for the hermitian models (eigen_step_adj,
  hermitian3_adj_step, OPG_HERMITIAN3_ADJOINT): Fast, NSI, LIV, SNSI,
  SiderealLIV, Sterile. Affine models (H = H0 + rho H1 + rho zoa H2: Fast,
  NSI, LIV, SiderealLIV) sum the segment cotangents and contract the model
  parameters once per point; Sterile does not (a digit lost at dm41 ~ 1 eV^2
  for ~12%). V100 1000 x 1000 weighted, reverse vs forward: Fast 0.28/0.33 s,
  NSI 0.28/0.90, Sterile 2.0/3.2, LIV 0.59/3.6, SNSI 0.87/1.2, SiderealLIV
  0.49/3.0. Agrees with forward mode to <= 5e-13 (Sterile 3.2e-12).
* Done: NUNM reverse mode (OPG_HERMITIAN3_ADJOINT_STEPS plus NUNM's
  adj_final / adj_contract_initial / adj_contract_final for alpha^dag and
  alpha), affine, both scales. V100 1000 x 1000, 16 params: 0.31 s reverse
  vs 0.90 s forward; agrees with forward mode to <= 2e-12.
* Done (2026-11-25): EarthModelBinned (OscProb's 3D Earth of depth x
  latitude x longitude bins with region indices; detector at radius,
  latitude, longitude; paths depend on cosZ and azimuth), CPU and GPU, with
  zoa_<i>/rho_<i> per region. Port of FillPath and its helpers as an OPG_HD
  generator (earth/binned_walk.h), bit-identical segments on the CPU (1200
  reference paths). One set of kernels: EarthView carries an optional
  BinnedGeom pointer and for_each_segment switches at run time in a single
  loop with one call of the functor (no doubled inlining of the model step,
  no templating of Propagator/engines on the Earth type); the generator
  functions are __noinline__ on the device so its state stays in local
  memory, not in registers across the step. Azimuth: one per propagator for
  grids and bin averages (EarthModelBinned::SetAzimuth /
  Propagator::set_earth_azimuth), optional per event in event lists (never
  taken from a model's extras: SiderealLIV's azimuth convention differs). Layer-adapted cosZ nodes use the depth-shell
  grazing cosines (and cosZ = 0); lateral boundaries are ignored. Per-point
  binned Earths in binned_batch/calculate_binned_batch; analytic averages
  through explicit paths (FillPath). Reference data: tag "binned" of
  dump_reference (testdata-v4). PREM unchanged within noise on a GTX 1650 Ti
  (<= 1.6%); the binned Earth costs ~4-7% more than PREM per grid point.
* Done (2026-11-25): Sterile with N flavours (OscProb `PMNS_Sterile(n)`):
  `Sterile<R, NF = 4>`, so `Sterile<>` stays 3+1 bit for bit; the CUDA
  engine and Python build N = 4, 5, 6 (`Sterile5`, `Sterile6`;
  `opg.Sterile(nus=n)`), the CPU backend any N. Parameters from
  `MixingRegistry<N>` (20 for 3+2, 30 for 3+3). Everything else (Jacobi,
  analytic averages, forward and reverse gradients) was already generic in
  N; `grad_chunk` stays 1. OscProb references `sterile5`, `sterile6`
  (testdata-v4): CPU 9.7e-12 / 1.4e-11, gradients vs long-double FD <= 3.7e-9
  relative (the FD reference's own noise, ~1e-11 absolute, at phases ~1e4
  rad; long-double forward-mode gradients show the same deviation), adjoint
  vs forward <= 2e-11. Cost on a GTX 1650 Ti (nvcc 13, sm_75): the full
  engine compile grows from 30 to 45 min (single-model engines: 3+1 4.6 min,
  3+2 4.5, 3+3 8.3); the probability kernels spill for N > 4 (grid kernel
  spill stores 0 / 940 / 2984 bytes for N = 4 / 5 / 6, gradients 1.7 / 5.0 /
  11 KB, analytic gradient kernels 4.1 / 12 / 28 KB). GTX 1650 Ti, 500 x 500
  grid relative to 3+1: probabilities 1.35x / 1.8x the time, weighted
  gradients (all parameters, reverse mode) 1.9x / 3.8x. Not timed on a V100.
* Done (2026-11-26): exact averages over the production height of
  atmospheric neutrinos (`avg/prod_height.h`; README "Production-height
  averaging"). The atmosphere is one constant-matter segment (the Earth
  model's top layer, matter kept) whose length is the only h dependence:
  <P_ab> = sum_jk A_bj B_ja conj(A_bk B_ka) phi(lam_j - lam_k), A = Rest V,
  B = V^dag I0, phi the characteristic function of L. Height histograms
  (uniform in h per bin, zero-width bins = fixed heights); per bin dh/dL is
  interpolated at 12 GL nodes in L (analytic, singularities >= r_s away:
  < 1e-15) and integrated exactly against exp(-i w L) via spherical Bessel
  functions, so no phase-dependent error. Gradients: two-sided
  Daleckii-Krein with divided differences of phi (sinc series when close),
  forward and reverse mode; model hooks seg_eigen / seg_hamiltonian_dual /
  adj_final_cot / adj_contract_final_cot (hermitian3 macro, NUNM, Sterile).
  Models: Fast, NSI, NUNM, LIV, SNSI, Sterile 3+N; Decay, Deco, OQS,
  SiderealLIV refused. PREM and binned Earth (top shell must be one
  medium). API: a table of distributions + an index per grid row, grid point
  or event (-1 = plain code); grid, event-list, gradient and weighted modes,
  CPU and GPU, Python. Bin series shared per row (CPU) / per block in shared
  memory (GPU) when a row has one distribution. Validation: brute-force GL
  in h over fixed-height paths <= 1e-14 (3+2, 3+3: 3.3e-14 at phases ~1e4
  rad), fixed height vs plain <= 2.3e-14 (3+N: 9.6e-13), gradients vs
  long-double FD <= 3e-10 (LIV 3e-9, FD noise), reverse vs forward <=
  1.8e-12; GPU (GTX 1650 Ti) vs CPU <= 2.6e-14 (3+N 1.4e-12). Cost on the
  GTX 1650 Ti, 1000 x 1000 grid, 20 height bins: probabilities 2.5x (Fast),
  1.7x (3+1) the plain grid, weighted gradients (reverse) 2.3x, 1.4x; 1
  bin 1.1x. Plain modes bit-identical to b641d98 on the GPU and within
  1% in time. nvcc 13.0 (-O3, sm_75) miscompiled some inlining choices
  (wrong phi tables, LIV reverse mode, Sterile grid gradients; right with -G
  and on the host, sanitizers clean): phi tables, prod_height_adjoint and
  its backward pass are noinline on the device, prod_height_grad inline;
  re-run the GPU tests after touching that.
  Added 2026-11-26 (NuTauOsc): a common height scale s (h -> s h for all
  distributions; set_prod_height_scale) with the gradient parameter
  prod_height_scale in all production-height modes; dphi/ds per bin in
  closed form from the bin's end points. V100 (nvcc 11.8, sm_70) fix: the
  compiler gave locals of the binned walker (the out-parameter len, then
  the walker state) the local-memory slots of the live reverse-mode
  checkpoints; binned_walk_next now returns the segment in the walk state,
  and the reverse-mode walks run in functions of their own with their
  arrays in the caller's memory. nvcc 13.0 (sm_75) needed the same for the
  forward mode (out-of-bounds local reads of the walker state in
  binned_walk_init, LIV grid gradients): the forward-mode rest walk is
  prodh::grad_rest_forward, not inlined, and phi_grad_tables takes the
  dphi/ds table by reference with a flag rather than a nullable pointer.
  Not done: GL bin averages (set_bins), analytic averages and batched modes
  with production heights; possible speed-up of the gradient tables (one
  Bessel evaluation per bin, pair and k for close eigenvalues).
* LIV, SNSI, SiderealLIV keep grad_chunk K = 2 (V100: best or within 5% of
  K = 1, 3); Deco uses K = 1 (2.7 s vs 3.3 s at K = 2). Rejected for Deco:
  __noinline__ value helpers shared by step() and step_grad() (bit-identical,
  but P-only 1.3-2.2x slower).
* Done (requested for the PISCES NOvA 3+1 fitter): analytic bin averages for
  fixed paths after PMNS_Maltoni (`avg/analytic.h`,
  `Propagator::avg_path_analytic[_grad]`, `avg_path_analytic_subbins[_grad]`):
  first-order expansion of S in 1/E, K matrix per segment from the
  eigensystem of H, sinc damping in the eigenbasis of K, linear weight for
  E / log E measures; geometric sub-bins from the binning, the path's
  sum(V L) and `tol` (parameter-independent, so averages are smooth); C2
  fade-out of pairs sweeping > 1e6 rad per sub-bin. Exact forward-mode
  gradients (model, zoa_<t>, rho_<t>) via divided differences (no
  eigenvector derivatives). Fast, NSI, Sterile (`Model::analytic_avg`).
  Host only (OpenMP). Matches OscProb's AvgProbLoE to 8e-14 on its
  sub-bins; NOvA FD/ND accuracy ~1e-6 at tol = 1e-6 (~1e-8 at 1e-8),
  gradients ~1e-8..1e-13 vs long-double FD (`tests/validate_analytic.cpp`).
* Done: CUDA version of the analytic averages (EngineBase::analytic_subbins;
  value kernel per sub-bin with per-segment/K data in global memory,
  gradient kernel per sub-bin x pass, sub-bins split over devices, host
  reduction). V100: FD 151 bins 0.45 ms, + 12 gradients 3.5 ms.
* Done: batched parameter points (PISCES Phase 4): `analytic_batch` handles
  (sub-bins, path, per-bin lists on one device) and
  `avg_path_analytic_batch` (device output on a stream, or host output;
  host fallback on the CPU backend); kernels over points x sub-bins
  (x gradient passes), per-point fixed-order device reduction; chunks of
  points under a scratch budget; bit-identical per point for any batch.
  V100: FD 0.39 ms per point with 6 gradients, ND 0.20 ms.
* Done: faster analytic averages for one-segment paths (PISCES: NOvA FD/ND,
  `analytic::subbin_fused`): value and all gradient passes of a sub-bin in
  one thread with no per-segment/K scratch in global memory; K diagonalised
  in the eigenbasis of H; derivatives contracted through
  parameter-independent per-channel tables; divided differences reuse the
  cached F/g values; J_n by one series plus downward recurrence;
  dH/dp = u dA/dp for model parameters of models with static matter terms
  (`Model::analytic_static_matter`: Fast, Sterile).
  `AnalyticAvgOptions::rows` (initial-flavour bit mask; other rows zero).
  Agrees with the general path to ~1e-15 (P) and ~3e-14 (dP, relative).
  Multi-segment paths keep the two-kernel scheme. Tried: reverse mode per
  output channel (no per-channel tables, but more flops: no faster).
* Done (PISCES fitter profile): faster one-segment gradients. Per
  parameter block (`FUSED_MAXP` = 8) dK and dS once, then one register-
  blocked contraction with the channel tables; the last final flavour from
  unitarity (sum_b Pbar_ab = F(0) = 1). V100 kernel, 1024 points, 6
  gradients, rows = 3: FD 48.7 -> 36 ms, ND 38.7 -> 30 ms. Profiling: ~30
  ms of the old kernel were the per-channel tables re-read per parameter
  from spilled local memory; special functions (J_n now a
  constant-coefficient Horner series), occupancy (fewer registers: slower)
  and Richardson extrapolation over sub-bin widths (no gain at tol 1e-6:
  ~150 one-sub-bin bins) were minor or no help.
* Done: weighted gradients of batches (`avg_path_analytic_batch_weighted`,
  g = sum w dPbar/dtheta, device or host memory): channel tables summed
  with the weights, ~1 dK/dS + dot product per parameter. V100 FD 30 ms,
  ND 26 ms per 1024 points with 6 gradients (with host preparation).
* Done: cells for one-segment paths (`AnalyticAvgOptions::cells`): sub-bins
  share expansions (AvgFn shift c, product-rule divided differences);
  width = half the uncapped rule (pieces off-centre: ~3x the mean d^2).
  ND 430 -> ~40 expansions at <= 7e-7. CPU: values 4x, gradients 1.6x;
  GPU: values 1.7x, gradients slower (per-piece F1/tables dominate; uneven
  pieces per cell in a warp). Possible: cheaper shifted F1 (phases of
  mu_n c / 2 instead of two sincos per entry), balanced cells.
* Done (NuTauOsc non-unitarity fits): NUNM analytic averages with exact
  gradients. `Model::avg_sandwich(P, nubar, Ini, Fin)` (`has_avg_sandwich`): the
  amplitude Fin S Ini with fixed alpha, alpha^dag; B = Fin S0 W, rho_a from
  Ini^dag W, extra dFin S0 W and d rho o F gradient terms.
* Done: non-unitary fused one-segment path (cell_fused/cell_weighted generic
  over has_avg_sandwich: W = Ini^dag W0, B = Fin B0, all N final rows,
  dB = Fin dB0 + dFin B0, initial-state term 2 Re sum_n conj(dW_an) B_bn Y_n).
  NUNM batches, weighted batches and cells use the fused kernels; GPU single
  calls without cells stay on the general path (one thread per cell is too
  few threads there: two- and three-stage fused variants, chunk groups per
  thread all measured 0.85-1.0 ms vs 0.72 ms, V100, 16 grads, ~500 sub-bins).
  The same holds for Sterile single calls (fused ~1.4 ms vs general ~1.07 ms
  with 12 grads), kept fused for bit identity with batches (PISCES).
* Done (2026-11-26): analytic averages for SNSI, LIV (aT^(3) only) and
  SiderealLIV (aT only). Model hooks in `avg/analytic.h`: own 1/E
  coefficient A (`analytic_vacuum_term`: LIV/SiderealLIV, A = Hms/2
  without the constant aT terms), A per segment (`analytic_segment_vacuum`:
  SNSI, A = (M + n_f eps)^2/2 evaluated per segment from the dual prepared
  state and seeded segment, so dA covers model and Earth parameters; no new
  per-segment storage), own Hamiltonian (`analytic_own_hamiltonian`:
  SiderealLIV with the fixed-path direction and sidereal time of the
  prepared state, per point in C++ batches) and refusals
  (`analytic_restricted`: a point with LIV d >= 4 / SiderealLIV cT nonzero,
  or a gradient direction that moves one, throws std::invalid_argument
  pointing to the GL averages; checked for single calls and every batch
  point). Existing models' code paths unchanged (if constexpr). New option
  `extra_potential` (eV) adds non-matter terms to the width rule, which
  otherwise sees only matter: LIV with aT^(3) ~ 20 V errs 1e-5 (one
  segment), 4e-4 (vacuum) at the default rule, <= 2.5e-6 with
  extra_potential = 2 max |aT|; SNSI on three segments of different density
  1.2e-4 (the mass term changes between segments), <= 1e-6 with 3e-11 eV;
  one segment <= 2e-6 at the default rule. Gradients vs long-double FD
  <= 5e-8 relative (Earth parameters ~1e-13). GPU (GTX 1650 Ti) vs host:
  P <= 4e-15, dP <= 4e-13 relative (LIV coefficients on the scale of their
  group: a diagonal aT derivative at a 0.6 km detector is ~1e-6 of the
  off-diagonal ones and known only to their round-off); GPU batches vs
  single calls <= 4e-16. GTX 1650 Ti CUDA build (nvcc 13,
  sm_75, other builds running): engine library 2536 -> 2746 s (+8%); one-
  model engines 42-53 -> 138-148 s each for SNSI, LIV, SiderealLIV.
  Not done: d >= 4 / cT terms (done 2026-12-01, see below), per-point direction
  and time in Python batches, an automatic width rule for the new terms.
  Decay (non-hermitian), Deco/OQS (density matrices, Gamma E^n): hard, a new
  method.
* Done (2026-11-30, host): analytic averages for Decay
  (`avg/analytic_general.h`, trait `Model::analytic_general`, dispatched
  from `analytic::average`; the hermitian code is unchanged). H = A u + V
  with A = (Hms - i Hd)/2 normal, so exact in vacuum. K = sum T^-1 K_seg T
  (eig3_general of each segment's H), K = W diag(mu) W^-1 with complex mu,
  pairs averaged with F(mu_n - conj mu_m) = j0(zh) - i beta j1(zh) of complex
  argument; g and F divided differences directly or by 6-node GL of the
  derivative (|dz| scale <= 0.1). Gradients: non-hermitian Daleckii-Krein
  through both eigensystems (dT^-1 = -T^-1 dT T^-1). Guard: on paths of
  several segments T^-1 amplifies decayed states by kappa = max cond(T); the
  exponential form fails beyond kappa ~ 1e2-1e3 (prototype: errors at
  baseline below 1e2, 1e-2 at 1e4, meaningless beyond 1e7, whatever the
  eigensolver), so sub-bins with kappa > `max_amplification` (100) or a
  failed eig3_general (exceptional points) take Gauss-Legendre quadrature
  of the exact P (evolve_path / evolve_path_grad; 12 + 2 h L ||A||_F nodes).
  The switch is a jump of ~1e-9 in a bin average (finite differences see
  it; tests check FD with the switch off and the jump < tol). Single-
  segment exceptional point (DUNE, alpha3 = 7.67e-4, 11.96 GeV): plain
  second order. Tests: Fast at alpha = 0 (4e-15), DUNE FD <= 7e-7, vacuum
  (1/E measure) 2e-14, core-crossing three segments as Fast, fallback vs
  brute 1e-15, gradients <= 3e-8 (both routes, Earth parameters).
  Not done: a device kernel (CUDA backends compute Decay averages on the
  host; batch handles stay on the host), cells for one segment.
  Found on the way, all models: the width rule underestimates on paths with
  large density contrasts (core crossing: ~20 tol, linear in tol).
* Done (2026-12-01): analytic averages for LIV d >= 4 and SiderealLIV cT (CPU,
  GPU, batches). Trait `Model::analytic_energy_vacuum`: A = dH/du at each
  sub-bin from `Model::analytic_vacuum_at(P, E, nubar, seg, A)`, through the
  same per-segment hooks as SNSI (`has_local_vacuum`: subbin, subbin_grad,
  fused_state, chunk_dA), so the device kernels and batches need no change;
  dA for the coefficients comes from the dual prepared state. Not exact in
  vacuum any more (second order in the sub-bin width; accepted by Adam). New
  option `growth[5]` (bounds in eV at 1 GeV on terms ~ E^n) enters the width
  rule per bin at its highest energy, (0.005 + n(n+1)/12) g_n E^n L (the
  curvature term n(n+1)/24 counted twice after measurement: 1.4 tol -> 1.1);
  cells use the binning's highest energy. Replaces the refusals
  (`analytic_restricted`/`analytic_unsupported` removed from LIV and
  SiderealLIV): a point or gradient direction using a power without a bound
  throws, unless nsub > 0. Errors 0.1-1.1 tol, linear in tol; gradients
  <= 7e-8 vs long-double FD.
* Possible: host preparation of batches (~5-10 us per point: dual-number
  prepared states and dA per parameter) on the device.
* Done (2026-10-28, for PISCES): batched fixed-node GL,
  `calculate_binned_batch` (device output, per-point Earths, sub-batches
  below 512 MB of node scratch, one device) and `binned_batch` (host, any
  backend, the reference). V100, Fast, 40 x 20 bins at 1 x 5 nodes with
  gradients: 1.39 -> 0.25 ms per point.
* Done (2026-11-25): Python bindings for the analytic averages
  (`avg_path_analytic*`, `analytic_subbins`, `AnalyticAvgOptions`), their
  batch API (`analytic_batch*`, `avg_path_analytic_batch`,
  `_device`, `_weighted`) and the binned batch (`binned_batch`,
  `calculate_binned_batch`); points as parameter names plus one row of
  values each; CUDA outputs through DLPack (`cuda_empty` without CuPy).
  Long calls release the GIL; `DeviceArray` views raise once
  `set_grid`/`set_bins`/`set_earth` may have freed their buffer and wait
  for the propagator before being handed out. Models with E-dependent
  matter terms are out of scope for the analytic averages (the expansion
  needs H affine in 1/E).
* Not planned: PMNS_Avg (obsolete), PMNS_Iter (approximate solver for Fast).

## Working notes
* Local: `cmake -S . -B build -DOPG_ENABLE_CUDA=OFF -DOPG_ENABLE_PYTHON=ON`;
  references: `reference/make_reference.sh ../OscProb` (needs ROOT; set
  `ROOTSYS`/`PATH`/`LD_LIBRARY_PATH` by hand if `thisroot.sh` misbehaves).
* GPU host: `REMOTE_HOST=<host> REMOTE_DIR=<dir> scripts/remote_sync.sh`, then
  build with `CMAKE_CUDA_ARCHITECTURES` set to the card's SM and a CMake ≥ 3.18.
