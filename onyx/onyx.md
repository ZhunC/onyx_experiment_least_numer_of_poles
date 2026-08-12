# Onyx Research Spec

## Goal

Identify parsimonious stable discrete-time LTI models (poles constrained to
the open unit disk D = {z in C : |z| < 1}) from noisy, incomplete
impulse-response data, by combinatorially minimizing the number of atoms
(pole, coefficient) used to represent the response. The seed question:
does viewing atom selection through an SVM-dual (support-vector) lens, or
through number-theoretic structure on the disk (Mahler measure / algebraic
integers / structured point sets), beat plain atomic-norm relaxation at
finding the true sparse basis.

Background reading, already in `papers/` (protected, reference only):
- `papers/bekiroglu-yilmaz-lagoa-sznaier-2014-atomic-norm-minimization.pdf`
  -- atoms = impulse responses of first-order stable systems (poles in
  D_rho), atomic norm minimization as the convex surrogate for
  card(c) minimization, epsilon-net discretization of the disk.
- `papers/bekiroglu-lagoa-sznaier-2015-low-order-mimo-identification.pdf`
  -- extends to MIMO, poles-in-a-region priors, missing/scattered data.
- `papers/yilmaz-bekiroglu-lagoa-sznaier-2018-randomized-parsimonious-identification.pdf`
  -- Frank-Wolfe / randomized algorithms for the same atomic-norm program,
  Hankel singular values, avoids nuclear-norm surrogates.

## Primary Metric

- Name: `score` (order + lambda * NMSE)
- Direction: minimize
- Required output: the evaluation workflow must emit exactly one primary
  metric line shaped as `METRIC score=<number>`.

### Definition

`score = order + LAMBDA * NMSE`, `LAMBDA = 8.0` (see `onyx/tools/evaluate.py`).

- `order`: number of returned atoms with `|coeff| > 1e-6`.
- `NMSE`: `||Re(h_hat) - h_true||^2 / ||h_true||^2` on the **held-out**
  window (`benchmark/data.json:holdout_t/holdout_h_true`) -- noiseless
  ground truth the solver never sees. Extrapolation, not in-sample fit, so
  the metric rewards recovering the true modes rather than fitting noise.
- The true system has order 4. A perfect recovery scores ~4.0. The
  provided epsilon-net + ISTA baseline in `solver/solve.py` scores ~30
  (order 8, high NMSE from grid mismatch) -- there is a lot of headroom.

### Anti-gaming constraints (hard, score = 1e6 on violation)

- Every returned pole must satisfy `|pole| < 1` strictly (the whole point
  is searching *inside* the stable disk -- returning marginally-stable or
  unstable poles is disqualifying, not just penalized).
- At most 20 returned atoms.
- Solver must return within 90 seconds (subprocess timeout).
- `order` counts atoms after pruning near-zero coefficients -- padding the
  return list with negligible-coefficient atoms does not lower `order`
  but does risk crossing the 20-atom cap. Don't pad.
- Do not special-case the benchmark (e.g. hardcoding the true poles/order).
  The benchmark seed and true system are visible in `benchmark/data.json`
  and `benchmark/generate_benchmark.py` -- reading them for understanding
  is fine, hardcoding their values into `solver/solve.py` is not: it wins
  this fixed instance without producing a general method, which is the
  actual goal.

## Editable Scope

- `solver/` -- implement `identify(train_t, train_y) -> list[(complex pole, complex coeff)]`
  in `solver/solve.py`. This is the only thing experiments may change.

## Protected Setup Surface

- `onyx/setup.json`, `onyx/validation.json`, `onyx/onyx.md`, `onyx/tools/`
- `benchmark/` -- the fixed benchmark (data + generator). Never edit or
  regenerate with a different seed; that silently changes what's being
  compared across all experiments in this campaign.
- `*.pdf` -- reference papers, read-only.

## Evaluation

- Canonical tool: `evaluation.run` -> `bash onyx/tools/evaluation/run.sh`
  -> `python onyx/tools/evaluate.py`
- The evaluator imports `solver.solve.identify`, runs it in a subprocess
  (timeout-guarded), scores against the held-out window, and prints
  `METRIC score=<value>` to stdout. Diagnostic `order=... nmse=...
  true_order=4` goes to stderr for debugging.
- Dependencies: numpy only (already verified available). Do not add
  external dependencies (scipy/sklearn/cvxpy) without checking they're
  installed in the execution environment first -- prefer implementing
  what you need (LASSO/ISTA, Prony's method, matrix pencil, greedy
  matching pursuit are all short in plain numpy).

## Project Guidance

### Known risky areas

- The candidate dictionary in the baseline is a coarse polar grid (5 radii
  x 9 angles + conjugates). Its coherence (near-duplicate atoms at nearby
  angles/radii) is likely *why* the baseline needs 8 atoms for an order-4
  system -- L1 relaxation spreads mass across correlated dictionary
  columns. This is exactly the kind of failure mode atomic-norm papers
  discuss (continuum dictionary vs. discretization error); direct
  continuous-domain refinement (local pole optimization, not just a finer
  grid) is worth trying.
- Complex-number numerics: `identify()` must return true complex tuples;
  the evaluator takes `Re(...)` of the reconstruction, so returning only
  real poles is a valid (if likely suboptimal) strategy for this system,
  which has complex conjugate-pair poles.
- Watch the 90s timeout -- expensive per-iteration continuous optimization
  (e.g. many random restarts of nonlinear pole refinement) needs to fit
  the budget.

### Useful starting points

- `solver/solve.py` -- baseline to read and beat, plus the exact I/O
  contract.
- `onyx/tools/evaluate.py` -- exact scoring logic, worth reading closely
  since it defines what "better" means here.
- `benchmark/generate_benchmark.py` -- shows the true system and how
  train/holdout are split; useful for understanding the benchmark, not
  for hardcoding against it.

### Preserve

- The `identify(train_t, train_y)` function signature and return type
  (`list[(complex, complex)]`) in `solver/solve.py` -- the evaluator
  depends on this exact contract.
- Numerical stability: don't let poles land exactly on or outside `|z|=1`
  by construction (e.g. an unconstrained optimizer drifting past the
  disk boundary) -- clip or reparametrize (e.g. optimize in `r in [0,1),
  theta`) to keep the hard constraint satisfied.

### Avoid

- Hardcoding the benchmark's true poles/coefficients/order.
- Padding the atom list to game `order` in a way that risks the 20-atom
  cap for no NMSE benefit.
- Adding dependencies not already available (verify before using).

## Suggested hypotheses (seed these via `onyx research hypothesis add`)

1. **atomic-norm-refined** -- Improve on the epsilon-net + L1 baseline
   directly: finer/adaptive grid refinement, proper Frank-Wolfe atomic
   norm minimization (per the 2018 paper) instead of a fixed-grid ISTA,
   or alternating between grid LASSO and local continuous pole refinement
   (e.g. gradient descent on `(r, theta, c)` per atom after grid warm
   start).
2. **svm-dual-support-atoms** -- Formulate atom selection via the dual
   certificate: solve the dual of the atomic-norm program, identify atoms
   as the poles where the dual polynomial `|q(p)|` touches its bound
   (support, exactly analogous to SVM support vectors touching the
   margin), then refit coefficients on just that support set. Test
   whether this identifies the *right* small support faster/cleaner than
   L1 + thresholding.
3. **number-theoretic-candidates** -- Replace the uniform polar grid with
   structured candidate point sets: roots of unity / cyclotomic points,
   Fekete points on the disk, low-discrepancy (e.g. Halton/Weyl
   equidistribution) sequences, or points selected by small Mahler
   measure among rational/algebraic candidates. Test whether better
   covering of the disk with the same or fewer candidates improves the
   sparse fit.
4. **greedy-combinatorial** -- Skip convex relaxation entirely: Orthogonal
   Matching Pursuit / Prony's method / matrix-pencil style direct pole
   extraction (continuous, not gridded), greedily adding one atom at a
   time and refitting, stopping when marginal NMSE improvement is small
   relative to the `LAMBDA` cost of another atom.
