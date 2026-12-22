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
- `marginalise_missing=` on `BayesianCorrelation` and `build_model`: `"auto"` (the
  default), `True` or `False`; `False` gives the latent formulation of 0.3.
  `ModelInfo.marginalise_missing`, `ModelInfo.n_marginalised` and
  `ModelInfo.n_patterns` describe the model that was built, and
  `pybaycor.model.MAX_AUTO_PATTERNS` is the threshold of `"auto"`.
- `pybaycor.impute_missing(idata)`, which fills the integrated-out entries of `vals`
  in a posterior. It needs only the trace (the mask in `constant_data`, the observed
  entries in `vals` and the parameters), so it works for a trace of a copied, pickled
  or `pymc.do`/`pymc.observe`-transformed model and for a trace read from a file. A
  trace in which the missing values were sampled, such as one of pybaycor 0.3, is left
  unchanged. The mask also records whether the model was robust, so a robust trace
  from which `nu` and `nu_minus_one` were dropped raises an error and is not filled in
  as if it were Normal, and a `ModelInfo` that contradicts the trace (a Normal
  description with a robust trace, or the reverse) raises as well. `cov` is rebuilt
  from `chol_stds` and `chol_corr` when the trace lacks it, and `nu` from
  `nu_minus_one`. The mask is matched to `vals` by the `point` and `feature` labels,
  and the second axis of `cov` (`feature2`) is put in the order of the first, so a
  posterior whose points or variables were reordered on its own, or of which only
  some points were kept, is filled in at the right entries and with the right
  covariances. A posterior that holds only some of the variables is refused with an
  error that says why (the conditional distribution needs every observed variable of
  the row) whenever that can be recognised: with the mask, with the data and the
  `ModelInfo`, or when only one axis of `cov` was subset. Without the mask, a
  posterior in which both axes of `cov` were subset together cannot be told from a
  complete fit of fewer variables and is filled in as one; pass the data and the
  `ModelInfo` for a trace that has lost its `constant_data`. Labels along only one of
  `feature` and `feature2` give a warning that the two axes of `cov` are paired by
  position. Also refused are labels that cannot be matched, a mask with values other
  than 0, 1 and 2, a mask that records a Normal model next to a posterior that has
  `nu`, and a mask that does not cover the entries of `vals` that are `NaN` in every
  sample (one replaced with `pymc.set_data`). A replaced mask that marks observed
  entries does not make the fit overwrite them: the draws after the fit fail with a
  warning, and `impute_missing` follows the data and the `ModelInfo` when given.
  Their mask is matched to `vals` by its coordinate labels; data that disagree with
  the stored mask in any other way are refused, so observed values are never
  replaced. A filled and an unfilled trace put together are filled also without
  `constant_data` (in the samples that are empty only).
  A trace that has a value for every integrated-out entry in every sample is left
  unchanged, with a message, so that a second call does not silently replace the
  draws (nor replace them by means with `draw=False`) and sampled values are not
  overwritten when a trace of pybaycor 0.3 is passed with the data and the
  `ModelInfo` of a model that integrates them out; `impute_missing(idata,
  force=True)` fills it again. A trace in which some integrated-out entries are
  still `NaN` is not treated as filled. A result that is not finite is an error and
  is not stored.
- `fit_model(..., impute=False)` skips the draws of the integrated-out values and
  leaves them `NaN`.
- `BayesianCorrelation.marginalise_missing`, a read-only property that says which
  formulation the model uses (it reads `info.marginalise_missing`). Assigning to it
  raises `AttributeError`: the formulation is fixed when the object is created.

### Changed

- The simulation of synthetic data sets in `null_pvalue()` moved to an internal module
  that `sample_posterior_predictive()` shares. The results of `null_pvalue()` are
  the same as in 0.3.2, including for a given `random_seed`. The simulator now raises
  a `ValueError` for a non-finite mean, scale or covariance, for a `nu` that is not
  finite and positive and for error-scale factors that are not finite and positive
  (a diverged or failed fit), instead of returning `NaN` data.
- `CorrelationData` warns when an interval-censored entry is given a value outside
  its bounds. The value is still accepted, because the model uses only the bounds.
- Missing entries of rows whose other entries are all exact and uncensored are, by
  default, integrated out of the model analytically instead of being sampled as one
  latent parameter each, when those rows have at most 10 distinct patterns of missing
  entries ([#12](https://github.com/pscicluna/pybaycor/issues/12), first step).
  Such a row contributes the marginal density of its observed entries, a multivariate
  Normal or, with `robust=True`, a multivariate Student-t with the same `nu`; rows are
  grouped by missingness pattern into observed variables `obs_marginal_<pattern>`.
  The posterior is unchanged (but see the point estimates and variational
  approximations below). Rows that contain an uncertain or censored entry keep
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
    are one more such variable, `obs_marginal_11...1` (so 10 patterns give 11 observed
    variables); there is no `obs_z` with dimensions `(point, feature)`.
  - The model has the constant data `integrated_out` (dimensions `point`, `feature`),
    the mask of the integrated-out entries, and every trace carries it in its
    `constant_data` group. Its value for an integrated-out entry is 1 in a Normal
    model and 2 in a robust one, 0 elsewhere.

  `vals`, `mu`, `chol_stds`, `chol_corr`, `cov` and `nu` keep their names, dimensions
  and meaning.
- **The two formulations have the same posterior, but not the same point estimate or
  variational approximation.** Methods that sample the posterior exactly (NUTS, SMC)
  give the same results with either formulation, up to Monte Carlo error.
  `method="map"` does not: when the missing values are sampled it maximises the joint
  density of the parameters and the missing values, and when they are integrated out
  it maximises the marginal density of the parameters, and the two maxima differ (the
  joint mode gives a smaller covariance). `"advi"`, `"fullrank_advi"` and
  `"pathfinder"` approximate posteriors over different sets of parameters and differ
  as well. The estimates of 0.3 for data with missing entries are those of
  `marginalise_missing=False`. With `"auto"`, a data set that crosses the threshold of
  10 patterns changes formulation, and with it the numbers of these methods, including
  the statistics of `null_pvalue(method="map")`.
- **Which formulation is used depends on the data.** The model has one observed
  variable per missingness pattern, and the time to compile it grows in proportion:
  in CI, compiling the log-density and its gradient took about 7 to 12 s for 3
  patterns, 16 to 21 s for 10, 38 s for 20 and 2.5 to 4.5 minutes for 50 (8 variables),
  against 3 to 6 s when the missing values are sampled.
  With the default, `marginalise_missing="auto"`, data whose otherwise exact rows have
  more than 10 distinct patterns therefore keep the model of 0.3, in which every
  missing value is sampled, and a message says so. `marginalise_missing=True` and
  `False` force either formulation (`True` warns above 10 patterns), and
  `info.marginalise_missing` and `info.n_patterns` record what was used. Adding a data
  point with a new pattern can move a data set across the threshold: the posterior
  does not change; the layout of the trace does, and so do point estimates and
  variational approximations (see above). A formulation whose cost does not
  grow with the number of patterns is planned
  ([#41](https://github.com/pscicluna/pybaycor/issues/41)).
- `vals` and `inferred_values()` still report the missing values. For the integrated-out
  entries, `fit_model()` (and therefore `fit()`) adds one draw per posterior sample from
  the conditional distribution of the missing entries given the observed ones (Normal,
  or Student-t with `nu + n_observed` degrees of freedom), which has the same
  distribution as sampling them; `method="map"` stores the conditional mean. The draws
  use a random stream of their own derived from `random_seed`, so a fit with a fixed
  integer seed is reproducible. They are computed in units of each draw's population
  standard deviations, so variables whose scales differ by many orders of magnitude
  do not lose precision.
- The integrated-out entries are not part of the PyMC model: `vals` as the model
  computes it is `NaN` for them. A model from `build_model` that is sampled with PyMC
  directly, not with `fit_model`, therefore has `NaN` there, not a number that could
  be mistaken for an inferred value, until `pybaycor.impute_missing(idata)` is called;
  `plot_data`, `inferred_values()` and `data_summary()` draw the values for the call
  and warn; the three show the same draws for one trace, whatever `random_seed` the
  plot is given, and unrelated noise for different traces (the seed of these draws
  contains a checksum of the posterior draws of `mu`, and does not depend on the
  order of `chain` and `draw`). A trace with a single sample (`method="map"` with
  `impute=False`) gets the conditional means, not one random draw. A trace filled
  with conditional means on purpose (`impute_missing(idata, draw=False)`) is read as
  it is, without a warning, and its missing values have zero spread in
  `inferred_values()`. `posterior["vals"].attrs["integrated_out_values"]` records what those
  entries hold: `"conditional_draw"` or `"conditional_mean"` when they are filled, and
  `"not_imputed"` (after `fit_model(..., impute=False)`) or `"failed"` (the draws were
  attempted after the fit and failed) while they are `NaN`. A trace sampled with PyMC
  directly cannot be marked: it has no such attribute and is read like
  `"not_imputed"`.
- If the draws cannot be made after a fit, because the trace lacks what they need
  (`var_names` left `mu` or `cov` out, or `vals` came back without its `point` and
  `feature` dimensions) or because of a numerical failure, the fit is returned with a
  warning, with `NaN` for those entries, instead of being lost. Any other error in the
  imputation is raised.
- `method="pathfinder"` works with integrated-out entries and is tested in CI with
  `pymc-extras` 0.15. When no value of the model is latent, `vals` depends on no
  parameter, which the vectorised post-processing of `pymc-extras` cannot put into
  the trace (`ValueError: In variable vals, there are more dims (4) given than
  existing ones (2)`), so `fit_model` asks Pathfinder to transform its draws one at a
  time for such a model (`vectorize_postprocessing=False`; pass the argument to
  override it). The same is done for any model with a quantity that depends on no
  parameter, such as the identity correlation matrix of `independent=True` (the null
  model of `null_pvalue()`). A missing value that is integrated out gets an exact draw from its
  conditional distribution for each of Pathfinder's draws of the parameters, so its
  spread is not narrowed by the approximation, as it is when the value is sampled
  (a posterior standard deviation of 0.38 where the exact value is 0.60, in the
  test with one missing entry).
- `describe()` reports how many missing values are integrated out and no longer counts
  them as latent values; `CorrelationData.n_latent` is documented as the number of
  entries without a fixed true value, of which the integrated-out ones are not sampled.
- A row in which every variable is missing no longer adds parameters when missing
  values are integrated out. The warning about such rows no longer says that they
  always add parameters.

### Known issues

- `fit(method="smc")` fails for the Normal model (`robust=False`) on data that mix
  exact and uncertain entries, with an error from PyMC's SMC kernel about a matrix
  that is not positive definite
  ([#40](https://github.com/pscicluna/pybaycor/issues/40)). It fails in the same way
  whether missing entries are integrated out or sampled; whether 0.3 is affected has
  not been checked. Use `robust=True` or NUTS for such data.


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
