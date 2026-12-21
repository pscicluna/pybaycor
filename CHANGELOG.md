# Changelog

All notable changes to pybaycor are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.4.0] - unreleased

### Added

- `BayesianCorrelation.sample_posterior_predictive()` simulates replicated data sets
  from the posterior, in the units of the data, for posterior predictive checks
  ([#10](https://github.com/pscicluna/pybaycor/issues/10)). It draws new true values
  from the posterior of `mu`, `cov` and `nu`, applies the measurement model of each
  entry (two-piece Normal noise, with the inferred error-scale factors), compares the
  simulated values of censored entries with their limits, and keeps missing entries
  missing. It works for every model structure, because it does not depend on how the
  likelihood is expressed in the PyMC model. The result is an `xarray.DataTree` with
  `posterior_predictive` and `observed_data` groups, which hold all variables in one
  `(point, feature)` array with `NaN` for missing entries (`observed_data` holds the
  input as it is recorded for the comparison: a one-sided limit by its limit, an
  interval by the midpoint of its bounds), and a `censoring` group with the masks of
  censored entries and the kind of censoring of each. The variables
  `posterior_chain` and `posterior_draw` are always present and record which
  posterior draw each replicated data set was simulated from, which with `draws=`
  cannot be read from its labels. It is not meant to be passed to the
  `arviz.plot_ppc_*` functions as it is, because they would pool the variables into
  one distribution.
- `prob_outside_rope`, the posterior probability `P(|rho - ref_val| > rope)` that a
  correlation is larger in size than a threshold: as a function, as
  `BayesianCorrelation.prob_outside_rope(i, j, rope=...)`, and as the column
  `prob_outside_rope` of `correlation_summary(rope=...)`. There is no default
  threshold, and the column is absent unless `rope` is given. `rope` is the
  half-width of a closed region centred on `ref_val`; values that are not positive
  finite numbers, or that cover every correlation, raise `ValueError`.
- The model page describes the four measures of significance side by side, and what
  each depends on.

### Changed

- The simulation of synthetic data sets in `null_pvalue()` moved to an internal module
  that `sample_posterior_predictive()` shares. The results of `null_pvalue()` are
  the same as in 0.3.2, including for a given `random_seed`. The simulator now raises
  a `ValueError` for a non-finite mean, scale or covariance, for a `nu` that is not
  finite and positive and for error-scale factors that are not finite and positive
  (a diverged or failed fit), instead of returning `NaN` data.
- `CorrelationData` warns when an interval-censored entry is given a value outside
  its bounds. The value is still accepted, because the model uses only the bounds.
- **The Bayes factor is estimated differently, so reported `bf10` values change**
  ([#25](https://github.com/pscicluna/pybaycor/issues/25)). The quantity is the same
  Savage-Dickey ratio; what changes is the estimate of the posterior density at the
  null value, which is now made on the Fisher scale `z = atanh(rho)`.
  - Where the null value is in the bulk of the posterior, a kernel density estimate
    of `z` is used. Values change by a few per cent for posteriors of moderate width,
    and by a factor of two or more for wide posteriors with the null value close to
    -1 or 1, where the old estimate was biased by the boundary.
  - **Where too few draws lie near the null value, `bf10` is now `nan`**, and the new
    column `bf10_lower` of `correlation_summary()` gives a lower bound instead: the
    largest Bayes factor that the draws support. `bf10_lower` is `nan` in the rows
    where `bf10` is an estimate, so no row has both. Old values of `bf10` there were
    dominated by noise, often `inf`; the bounds are finite and limited by the number
    of draws, to ten to a hundred or so for 4000 draws. Every strongly detected
    correlation is in this case. **Code that selects or sorts on the `bf10` column
    behaves differently for them**: `tab[tab.bf10 > 10]` now leaves the strongest
    pairs out, where it used to keep them, and sorting on `bf10` puts them last,
    where they used to come first. Select with
    `(tab.bf10 > 10) | (tab.bf10_lower > 10)` and sort on `log10_bf10_extrapolated`.
  - The new column `log10_bf10_extrapolated` of `correlation_summary()` is the
    base-10 logarithm of a point value for ranking pairs: of `bf10` where that is an
    estimate, of an extrapolation with a Normal tail on the Fisher scale where there
    is only a bound, and `nan` where nothing can be extrapolated. It overstates the
    evidence for realistic posteriors (by 0.1 to 0.3 dex at four standard deviations
    of `atanh(rho)`, 0.5 to 1 at five to six and a half, 2 at seven and a half and
    more beyond). Quote `bf10`, or `bf10_lower` as "at least".
  - `bayes_factor()` and `BayesianCorrelation.bayes_factor()` return the estimate,
    and **the lower bound, with a `BayesFactorWarning` that says it is one, where
    there is no estimate**. Comparisons with a threshold stay safe: a bound above
    the threshold means a Bayes factor above it (at a confidence level of 97.5%),
    as the far larger values returned by pybaycor 0.3 did. The value is no longer
    `inf` or in the millions for a strong correlation, but ten to a hundred or so
    for 4000 draws, and must be quoted as "at least". With `details=True` they
    return the estimate, the lower bound, the logarithm of the extrapolated value and
    the number of draws around the null value, without the warning. The extrapolated
    value is an order of magnitude at best and overstates the evidence for real
    posteriors; see the model page.
  - `bayes_factor(..., ess=...)` takes the effective sample size, which
    `correlation_summary()` and `BayesianCorrelation.bayes_factor()` supply from
    ArviZ, so that autocorrelated chains give a weaker bound. Without it the draws
    are counted as independent and the bound is not guaranteed for autocorrelated
    draws. `bayes_factor()` warns when the effective sample size is too small for an
    estimate at any null value, and `correlation_summary()` does so once for the
    table.
  - These warnings are of the new class `pybaycor.BayesFactorWarning`, a
    `UserWarning`, so that they can be filtered, and are attributed to the line that
    called pybaycor.
  - `bayes_factor(..., method="kde")`, `BayesianCorrelation.bayes_factor(method="kde")`
    and `correlation_summary(bf_method="kde")` give the previous estimator.
- `bayes_factor` raises `ValueError` for a `ref_val` outside `(-1, 1)`; it used to
  return 0, `nan` or `inf` depending on the samples. It also raises `ValueError` for
  samples that contain `nan` and for an `ess` that is not a positive finite number,
  and returns `nan` for samples that are all equal, whichever the method.


## [0.3.2] - 2026-12-20

### Fixed

- **Asymmetric uncertainties were applied to the wrong sides**
  ([#35](https://github.com/pscicluna/pybaycor/issues/35)). For a quoted
  `x (+sigma_upper, -sigma_lower)` the model allowed the true value to lie about
  `sigma_lower` above and `sigma_upper` below the measurement, the mirror image of what
  was quoted. The true value now lies about `sigma_lower` below to `sigma_upper` above
  it. **Results change for every fit with `sigma_lower != sigma_upper`** (including
  censored entries with asymmetric uncertainties, and `null_pvalue()` for such fits).
  Versions 0.3.0rc1, 0.3.0 and 0.3.1 are affected, and fits made with them and
  asymmetric uncertainties should be repeated; 0.2.x is not affected, because it had no
  asymmetric uncertainties. The change shows mainly in `mu` and in the inferred true
  values (`vals`, `inferred_values()`), which shift by up to about
  `1.6 * (sigma_upper - sigma_lower)` per affected variable; the correlation usually
  changes less. Fits with symmetric uncertainties, or none, are unchanged. The
  convention is now stated in the documentation.

## [0.3.1] - 2026-12-10

Documentation and housekeeping; the model and the results of default fits are unchanged.

### Added

- A documentation page on the statistical model (`docs/model.md`): the population
  model (with a diagram of its structure), the observation channels, the priors, and
  the significance measures. The diagram is drawn from a description in
  `scripts/model_diagram.py` at every documentation build, and the test suite checks
  that description against the models `build_model` produces. This was
  the last item outstanding under the documentation issue
  ([#3](https://github.com/pscicluna/pybaycor/issues/3)).

### Changed

- The example notebook and the documentation introduce the Bayes factor as a ratio of
  marginal likelihoods before deriving the Savage-Dickey density ratio from it
  ([#23](https://github.com/pscicluna/pybaycor/issues/23)).
- `ROADMAP.md` now reflects the 0.3.0 release and assigns every open issue to a planned
  release; the model description moved to the documentation.
- The warning about weakly identified variable pairs points at the calling code, also
  when the data are passed through `BayesianCorrelation`, and `null_pvalue()` no longer
  repeats it for every simulated data set
  ([#18](https://github.com/pscicluna/pybaycor/issues/18)).
- The axis rugs that mark missing coordinates in `plot_data` are larger and drawn
  inwards from the axis, so they are no longer cut in half by the edge of the panel
  ([#18](https://github.com/pscicluna/pybaycor/issues/18)).
- README: the "Missing data" section follows "Censored data", which it refers to.
- `CorrelationData` warns about data points in which every variable is missing: they
  carry no information and only add parameters. `plot_data` no longer draws their
  inferred values ([#18](https://github.com/pscicluna/pybaycor/issues/18)).
- `plot_data`: a row whose known coordinate is censored and whose other coordinate is
  missing is drawn on the axis as an open caret pointing towards the allowed values,
  or as a dashed segment for an interval, instead of a plain tick. The legend entries
  for these marks are "one coordinate missing" and "limit, other coordinate missing",
  which read correctly in every panel of a multi-panel figure
  ([#18](https://github.com/pscicluna/pybaycor/issues/18)).
- The slow MCMC recovery tests and the JAX and nutpie back-end tests run in CI on pull
  requests that change the package or the tests, weekly, and on demand
  (`.github/workflows/slow-tests.yml`); before, they only ran locally.

### Fixed

- With `standardize=False`, sampling starts at the centre and spread of the data
  instead of at means of 0 and scales of order 1. For data far from zero the old
  starting point had a log-density of about -1e10
  ([#18](https://github.com/pscicluna/pybaycor/issues/18)). The default, standardised
  fits are unaffected.

## [0.3.0] - 2026-10-21

A ground-up modernisation. See [ROADMAP.md](https://github.com/pscicluna/pybaycor/blob/main/ROADMAP.md)
for the analysis and the plan.

### Changed (breaking)

- Requires Python ≥ 3.12 and PyMC ≥ 6.1 / PyTensor 3 / ArviZ ≥ 1.1 instead of
  PyMC3 3.10 / ArviZ 0.11 ([#7](https://github.com/pscicluna/pybaycor/issues/7)).
- `fit()` returns an `xarray.DataTree` (ArviZ 1 replaced `InferenceData`); the
  `steps=` argument is deprecated in favour of `draws=`.
- Summary tables use ArviZ 1 defaults (89% equal-tailed intervals) and label the
  correlation entries by variable name, e.g. `chol_corr[x, y]` instead of
  `chol_corr[0, 1]`. Pass `names=` to choose the labels.
- Data are standardised internally before fitting and the default priors are
  expressed in standardised units; `mu`, `chol_stds`, `cov` and `vals` are reported
  in data units. The old `mu_prior`/`sigma_prior` arguments still work (with a
  deprecation warning) and imply fitting in raw units.
- Plotting functions return the matplotlib figure, never call `plt.show()` unless
  asked, and save with `savefig` (the old code called the non-existent `plt.save`).
- The package version is derived from git tags at build time (`hatch-vcs`); a
  tagged commit `vX.Y.Z` builds as `X.Y.Z`, later commits as `X.Y.(Z+1).devN+g<hash>`.
  `CITATION.cff` names the latest release, or the release being prepared
  (`scripts/sync_citation.py`; CI fails if it falls behind the latest tag).
- `seaborn` is no longer a dependency.
- The module `pybaycor.pybaycor` is deprecated; import from `pybaycor`.
- All constructor arguments after `data` (after `sigma` for the hierarchical classes)
  are keyword-only; positional calls such as `BayesianCorrelation(None, x, y)` raise
  `TypeError` and must become `BayesianCorrelation(x=x, y=y)`.
- A 1-D `sigma` always means one value per variable; when `n_points == n_dim` a 2-D
  array is required to avoid ambiguity.

### Added

- An example notebook, `examples/dustpedia_dust_scaling.ipynb`, that analyses dust
  scaling relations of nearby DustPedia galaxies step by step, from a 2-D fit without
  uncertainties to a 5-D fit with uncertainties, upper limits and missing data, and
  demonstrates the significance tests. The `examples` pixi environment runs it
  (`pixi run -e examples examples`), and the documentation shows it with its saved
  outputs (MyST-NB, not re-executed).
- A single `BayesianCorrelation` class covering every model: `robust=True` selects
  the multivariate Student-t; `sigma=` adds measurement uncertainties to any subset of
  entries (variables with and without uncertainties, and points with and without
  uncertainties, can be mixed); heteroscedastic (per-point) uncertainties; asymmetric
  uncertainties via the explicit `sigma_lower=`/`sigma_upper=` pair
  ([#5](https://github.com/pscicluna/pybaycor/issues/5)); `x_err`/`y_err` for the
  `x=`/`y=` form; per-variable `priors["mu"]`/`priors["sigma"]`.
- Censored data: upper limits, lower limits and interval censoring, specified per
  entry with `censoring=` flags or `lower=`/`upper=` bound arrays, with or without
  measurement uncertainty on the censored entries.
- Fully missing (`NaN`) data entries are treated as latent values under a
  missing-at-random assumption; imputed values appear in `vals` / `inferred_values()`.
  `CorrelationData` exposes `is_missing`/`n_missing`, rejects entirely missing
  variables, warns when variable pairs have fewer than three jointly present entries,
  and `plot_data` marks missing coordinates on axes
  ([#9](https://github.com/pscicluna/pybaycor/issues/9)).
- `error_scale=True` infers a per-variable correction factor for the quoted
  uncertainties.
- `CorrelationData` container with validation and `describe()`.
- Inference back-ends: NUTS via `pymc`, `nutpie`, `numpyro` or `blackjax`
  (`nuts_sampler=`; blackjax is experimental until PyMC's wrapper is fixed
  upstream), plus `method="advi"`, `"fullrank_advi"`, `"smc"`, `"pathfinder"`
  (approximate; less accurate for models with many latent values) and `"map"`.
- `correlation_summary()` with per-pair posterior mean, median, credible interval,
  probability of a positive correlation and Savage-Dickey Bayes factor;
  `bayes_factor()`, `correlation()` sample access, `inferred_values()`,
  `null_pvalue()` (parametric bootstrap, [#6](https://github.com/pscicluna/pybaycor/issues/6)).
- Plotting for any number of variables: data with error bars, censoring arrows,
  inferred values and posterior ellipses; corner plots of the correlation
  coefficients; trace plots ([#4](https://github.com/pscicluna/pybaycor/issues/4)).
- Test suite (unit and integration, [#1](https://github.com/pscicluna/pybaycor/issues/1),
  [#2](https://github.com/pscicluna/pybaycor/issues/2)), Sphinx documentation
  ([#3](https://github.com/pscicluna/pybaycor/issues/3)) published on Read the Docs
  (<https://pybaycor.readthedocs.io/>, one version per release), built with warnings
  as errors and with the docstring examples run as doctests, `pyproject.toml` with
  hatchling, pixi environments and lock file, ruff, pre-commit and GitHub Actions CI.

- Release workflow: pushing a `vX.Y.Z` tag builds and checks the sdist and wheel,
  tests the wheel in a plain `pip` environment, publishes to PyPI through trusted
  publishing and creates the GitHub Release for Zenodo; pre-release tags
  (`vX.Y.ZrcN`) publish to TestPyPI as a dry run. The steps are in `RELEASING.md`
  ([#11](https://github.com/pscicluna/pybaycor/issues/11)).

### Fixed

- `np.int`, swapped `isinstance` arguments, `fig.add_gridSpec`, wrong axes in the
  posterior-mean computation for more than two variables, `summary` used before
  assignment, and the corner plot silently dropping pairs in more than two dimensions.

## [0.2.0] - 2021-03

- Hierarchical (uncertain-data) models, plotting for 2-D data, PyPI release.
