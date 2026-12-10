# Changelog

All notable changes to pybaycor are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.4.0] - unreleased

### Changed

- Missing entries of rows whose other entries are all exact and uncensored are
  integrated out of the model analytically instead of being sampled as one latent
  parameter each ([#12](https://github.com/pscicluna/pybaycor/issues/12), first step).
  Such a row contributes the marginal density of its observed entries, a multivariate
  Normal or, with `robust=True`, a multivariate Student-t with the same `nu`; rows are
  grouped by missingness pattern into observed variables `obs_marginal_<pattern>`.
  The posterior is unchanged. Rows that contain an uncertain or censored entry keep
  their latent values, including those of their missing entries, and so does every row
  of a data set without any exact entry (`info.case == "latent"`, unchanged).
  **This changes the variables of the trace, which matters to code that reads them:**
  - Exact data with missing entries give a model without per-point parameters:
    `info.case` is `"marginal"` (it was `"augmented"`) and the trace has no
    `theta_free`.
  - In mixed data (`"augmented"`), `theta_free` no longer has entries for the missing
    values of rows that are otherwise exact, nor for rows in which every variable is
    missing, so it is shorter and its positions shift.
  - The names and the number of the observed variables depend on the data: one
    `obs_marginal_<pattern>` per missingness pattern, with dimensions
    `point_<pattern>` (the indices of its rows in the data) and `feature_<pattern>`
    (the names of its observed variables). In the `"marginal"` case the complete rows
    are `obs_marginal_11...1`; there is no `obs_z` with dimensions `(point, feature)`.

  `vals`, `mu`, `chol_stds`, `chol_corr`, `cov` and `nu` keep their names, dimensions
  and meaning. `marginalise_missing=False` restores the model of 0.3.
- `vals` and `inferred_values()` still report the missing values. For the integrated-out
  entries, `fit_model()` (and therefore `fit()`) adds one draw per posterior sample from
  the conditional distribution of the missing entries given the observed ones (Normal,
  or Student-t with `nu + n_observed` degrees of freedom), which has the same
  distribution as sampling them; `method="map"` stores the conditional mean. The draws
  use a random stream of their own derived from `random_seed`, so a fit with a fixed
  integer seed is reproducible. If the draws fail (for instance when `var_names`
  leaves `mu` or `cov` out of the trace), the fit is returned with a warning instead
  of being lost.
- `posterior["vals"].attrs["integrated_out_values"]` records whether those entries are
  `"conditional_draw"` or `"conditional_mean"`. A model from `build_model` that is
  sampled with PyMC directly, not with `fit_model`, holds unmarked conditional means,
  whose posterior spread is too small; `plot_data`, `inferred_values()` and
  `data_summary()` then draw the values for the call and warn.
- The model has one observed variable per missingness pattern, and compiling it
  takes time in proportion: 3 to 4.5 minutes in CI for 8 variables with 51 patterns,
  against seconds with `marginalise_missing=False`. `build_model` warns when there are
  more than 30 patterns.
- `describe()` reports how many missing values are integrated out and no longer counts
  them as latent values; `CorrelationData.n_latent` is documented as the number of
  entries without a fixed true value, of which the integrated-out ones are not sampled.
- A row in which every variable is missing no longer adds parameters, except in data
  without any exact entry, whose model is unchanged. The warning about such rows no
  longer says that they always add parameters.

### Added

- `marginalise_missing=` on `BayesianCorrelation` and `build_model` (default `True`);
  `False` gives the latent formulation of 0.3 for comparison.
- `pybaycor.impute_missing()`, which fills the integrated-out entries of `vals` in a
  posterior, and `ModelInfo.marginalise_missing` / `ModelInfo.n_marginalised`.
- `fit_model(..., impute=False)` skips the draws of the integrated-out values.

## [0.3.2] - unreleased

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
