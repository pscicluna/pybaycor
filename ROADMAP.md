# pybaycor roadmap

This document is the development plan for pybaycor. It records where the package
started, what the 0.3.0 modernisation delivered, and what is planned next, with every
open issue assigned a place in the plan.

**Status (December 2026).** The modernisation described in sections 1 to 3 is complete
and was released as 0.3.0 (PyPI, Read the Docs, Zenodo DOI
[10.5281/zenodo.23523929](https://doi.org/10.5281/zenodo.23523929)); 0.3.1 followed
with documentation and housekeeping, and 0.3.2 with a correction to asymmetric
uncertainties. Section 5 lists the remaining work by release.

## 1. Where the package stood (v0.2.0)

* One 750-line module (`pybaycor/pybaycor.py`) with four classes that duplicate
  nearly all of their code (`BayesianCorrelation`, `RobustBayesianCorrelation`,
  `HierarchicalBayesianCorrelation`, `HierarchicalRobustBayesianCorrelation`).
* Pinned to `pymc3==3.10.0` and `arviz==0.11.0`. PyMC3 is unmaintained, does not
  install on current Python, and cannot use JAX/numba/GPU backends. This is
  [issue #7](https://github.com/pscicluna/pybaycor/issues/7).
* No tests ([#1](https://github.com/pscicluna/pybaycor/issues/1),
  [#2](https://github.com/pscicluna/pybaycor/issues/2)), no docs beyond README
  ([#3](https://github.com/pscicluna/pybaycor/issues/3)), no linting, no CI,
  `setup.py` with a duplicated `xarray` requirement and no lock file.
* Latent bugs: `plt.save` (should be `savefig`), `np.int`, `isinstance(int, self.ndim)`
  (arguments swapped), `fig.add_gridSpec`, `plot_corner` coordinate selection
  that silently drops pairs in more than two dimensions, `mu_post = ...mean(axis=(i, j))`
  averaging over the wrong axes, `self.summary` used before assignment, and
  `plot_trace` silently continuing when the model is unfitted.
* Priors in absolute units (`Normal(0, 1000)`, `HalfCauchy(200)`) that are only
  weakly informative for data of order 1–100 and make sampling slow or unstable for
  data on other scales.
* Uncertainties had to be given for every entry of every variable, so a feature
  without measurement error could not be mixed with one that has it; censored
  (upper/lower-limit) data could not be used at all.

## 2. Target architecture

```
pybaycor/
  __init__.py        public API and version
  data.py            CorrelationData: validation, censoring spec, partial sigma, standardisation
  model.py           build_model(): PyMC 6 model factory (Gaussian / Student-t, latent values,
                     censoring, asymmetric errors, error scaling)
  inference.py       fit(): dispatch to NUTS backends, VI, SMC, Pathfinder, MAP
  stats.py           pairwise correlation summaries, Savage-Dickey Bayes factors, direction probs
  plotting.py        trace, data/ellipse and corner plots for any dimensionality
  correlation.py     BayesianCorrelation user class + backwards-compatible subclasses
  pybaycor.py        deprecated shim re-exporting the old names
tests/               pytest unit + (marked) integration tests
docs/                Sphinx + MyST + AutoAPI
examples/            worked example notebook and its data
scripts/             release helpers (changelog extraction, CITATION.cff sync) and the
                     description of the model diagram in the documentation
pyproject.toml       hatchling build, ruff, pytest, mypy and pixi configuration
pixi.lock            reproducible multi-platform environments
.github/workflows/   lint, test matrix (py3.12/3.13 × linux/macos), docs build; release;
                     slow tests
```

### 2.1 Dependency and environment management (pixi)

* `pyproject.toml` is the single manifest: PEP 621 metadata, optional extras
  (`jax`, `nutpie`, `blackjax`, `extras`, `dev`, `docs`, `all`), and the
  `[tool.pixi]` workspace with conda-forge channels, features and environments
  (`default`, `dev`, `jax`, `full`, `docs`, `py312`, `py313`) and tasks
  (`test`, `test-all`, `test-cov`, `lint`, `fmt`, `typecheck`, `docs`).
* `pixi.lock` pins every environment for linux-64, osx-64, osx-arm64 and win-64.
* `pip install pybaycor[jax]` remains supported for users who do not use pixi.

### 2.2 Code quality

* `ruff` for linting (pyflakes, pycodestyle, isort, pyupgrade, bugbear, numpy,
  pydocstyle/numpy convention) and formatting; `mypy` in permissive mode.
* `pre-commit` hooks for ruff and the standard hygiene hooks.
* GitHub Actions CI with a `lint` job, a `test` matrix and a `docs` build.
* `pytest` with markers: fast unit tests always run; `slow` MCMC recovery tests,
  `jax` and `nutpie` backend tests are opt-in, and run in a separate workflow.

### 2.3 Documentation

* Numpy-style docstrings on every public object, rendered by `sphinx-autoapi`.
* MyST pages: installation, usage, the statistical model, the example notebook,
  roadmap (this file), changelog.
* README rewritten around the unified API with migration notes.
* CI builds the site with warnings as errors and runs the docstring examples as
  doctests; Read the Docs publishes it (<https://pybaycor.readthedocs.io/>) from the locked pixi `docs`
  environment, with `latest` following `main` and one version per release tag.

## 3. Statistical model and inference

The model, its observation channels (exact, uncertain, asymmetric, censored and
missing entries), the priors, the inference back-ends and the significance measures
are described in the documentation:
<https://pybaycor.readthedocs.io/en/latest/model.html> (`docs/model.md`).

In brief: the true values follow a multivariate Normal or Student-t whose correlation
matrix has an LKJ prior; each entry of the data is then, independently, exact, a
Normal or two-piece Normal measurement, a censoring statement, or missing at random.
Data are standardised internally, and `fit()` dispatches to NUTS (`pymc`, `nutpie`,
`numpyro`), variational inference, SMC, Pathfinder or MAP.

## 4. Issues closed by 0.3.0

| Issue | Delivered |
| --- | --- |
| [#1](https://github.com/pscicluna/pybaycor/issues/1) unit tests | `tests/test_data.py`, `tests/test_model.py`, `tests/test_stats.py`, `tests/test_api.py` |
| [#2](https://github.com/pscicluna/pybaycor/issues/2) integration tests | `tests/test_inference.py` recovery tests (marked `slow`), including censoring, partial uncertainty and missing data |
| [#4](https://github.com/pscicluna/pybaycor/issues/4) plotting | `plotting.py` rewritten: any dimensionality, error bars, censoring arrows, posterior ellipses, corner plots of the correlation coefficients, every function returns the figure and accepts `ax` |
| [#5](https://github.com/pscicluna/pybaycor/issues/5) asymmetric errors | two-piece Normal observation channel (`sigma_lower=`/`sigma_upper=`) |
| [#6](https://github.com/pscicluna/pybaycor/issues/6) p-values | `correlation_summary()` reports $P(\rho>0)$ and the Savage-Dickey Bayes factor for $\rho_{ij}=0$; `null_pvalue()` provides the parametric-bootstrap p-value from the issue |
| [#7](https://github.com/pscicluna/pybaycor/issues/7) PyMC3 → modern stack | PyMC ≥ 6.1 / PyTensor 3 / ArviZ ≥ 1.1 with JAX and nutpie back-ends |
| [#9](https://github.com/pscicluna/pybaycor/issues/9) missing data | unbounded `NaN` entries are latent (missing at random), with pairwise identifiability warnings and inferred values in `vals` / `inferred_values()` |

## 5. Remaining work

Every open issue is listed here, under the release it is planned for. The GitHub
milestones `0.4.0` and `0.5.0` hold the same issues, with one exception: #12 spans
both releases and is in the `0.5.0` milestone, where it will be closed. The `0.3.2`
milestone is closed; `0.3.1` stays open only for #23, which is waiting to be closed.
The items under "Later" and "Waiting on upstream" have no milestone. Issues
opened before this document was reorganised refer to "section 6, item N" and to
"section 3.1" of the earlier version: those items are the entries below, and the old
section 3 is now the [model page](https://pybaycor.readthedocs.io/en/latest/model.html).

### 0.3.2: bug fix (released 2026-12-20)

* **Asymmetric uncertainties** ([#35](https://github.com/pscicluna/pybaycor/issues/35)):
  `sigma_lower` and `sigma_upper` were applied to the wrong sides of the measurement.
  Results change for fits with asymmetric uncertainties only.

### 0.3.1: documentation and housekeeping

No change to the model or to the results of default fits.

* **Documentation** ([#3](https://github.com/pscicluna/pybaycor/issues/3)): docstrings,
  the Sphinx site and a worked example shipped with 0.3.0; the model page
  (`docs/model.md`) completes the issue.
* **Bayes factor explanation** ([#23](https://github.com/pscicluna/pybaycor/issues/23)):
  the example notebook and the model page now introduce the Bayes factor as a ratio of
  marginal likelihoods before deriving the Savage-Dickey form. Whether another measure
  should be offered alongside it is part of the 0.4.0 work below.
* **Review follow-ups** ([#18](https://github.com/pscicluna/pybaycor/issues/18)): the
  documentation, warning, plotting and test items from the review of the missing-data
  feature, including warnings for data points with nothing observed, distinct marks
  for rows that are both censored and missing, and starting values for fits in raw
  units. The two larger ideas recorded there (a strict `missing="raise"` mode and
  integrating missing entries out analytically) are not planned for 0.3.1; the second
  belongs to #12.
* **Slow tests in CI**: the `slow` MCMC recovery tests and the JAX and nutpie back-end
  tests, which the per-push CI skips, run on pull requests that change the package or
  the tests, weekly, and on demand (`.github/workflows/slow-tests.yml`, Linux only).
* **Publishing** ([#11](https://github.com/pscicluna/pybaycor/issues/11)): trusted
  publishing to PyPI, the Zenodo DOI and Read the Docs are in place (see
  `RELEASING.md`). The conda-forge feedstock that remains is listed under "Waiting on
  upstream".

### 0.4.0: model checking and performance (released 2026-12-22)

* **Posterior predictive checks** ([#10](https://github.com/pscicluna/pybaycor/issues/10)):
  `sample_posterior_predictive()` and `plot_ppc()`. Replicated data are simulated
  through the same measurement model as the input, with code shared with
  `null_pvalue()`, and are censored again against the limits of the data; optional
  detection and saturation limits let that follow what the real survey would have
  done. (`null_pvalue()` itself keeps the censored entries of the input fixed.) The
  PIT values are computed by pybaycor, with ties from censored entries broken at
  random. `calibration=` says how the p-value of the uniformity check is obtained:
  uncalibrated by default (`"none"`, too large with a fitted posterior and without a
  stated level), from replicated data sets of single posterior draws
  (`"single_draw"`, a stated level without a further fit, valid when the parameters
  come from the prior and approximately so for weak priors), or from replicated data
  sets fitted anew (`"refit"`, slow, and accounting for the fit). The pairwise overlay
  in `plot_data` that the issue also asks for is not part of this work: it is
  [#54](https://github.com/pscicluna/pybaycor/issues/54), planned for 0.5.0.
* **Measures of the evidence for a correlation**
  ([#25](https://github.com/pscicluna/pybaycor/issues/25), raised in [#23](https://github.com/pscicluna/pybaycor/issues/23)): the Savage-Dickey Bayes factor is noisy when zero is
  far in the tail of the posterior, and it depends directly on the prior density at
  zero. Decided: the summary always reports the probability of the sign; the
  probability that the correlation exceeds a threshold in size,
  $P(|\rho| > \delta)$, is available for a threshold the user chooses (there is no
  default, because the size that matters depends on the field); and the Bayes factor
  stays, estimated on the Fisher $z$ scale, with the previous estimator still
  available. Where the draws do not reach zero the Bayes factor is reported as a
  lower bound, not as a number. A comparison by LOO is not part of this release (see
  "Later").
* **Missing entries integrated out** ([#12](https://github.com/pscicluna/pybaycor/issues/12), first step): missing entries of rows
  that are otherwise exact are integrated out analytically instead of being sampled.
  The model has one term per missingness pattern and its compilation time grows with
  their number, so the formulation is chosen automatically from the number of
  patterns; the trace records which entries were integrated out.
* **`null_pvalue()`** ([#37](https://github.com/pscicluna/pybaycor/issues/37)): the simulated data use the error scale inferred by
  the null fit, and the method passes fit options (`target_accept=`, `vi_iterations=`
  and the options of the PyMC functions) to all its fits. It remains conditional on
  the observed censoring pattern, which is documented.

### 0.5.0: marginal likelihood

* **One batched term** ([#41](https://github.com/pscicluna/pybaycor/issues/41)): replace the one-term-per-pattern construction by a
  single batched term whose cost does not grow with the number of missingness
  patterns.
* **Uncertain Gaussian rows** ([#12](https://github.com/pscicluna/pybaycor/issues/12), second step): for uncensored rows with
  symmetric uncertainties in the Normal model the latent values can be integrated out,
  $x_i \sim \mathcal N(\mu, \Sigma + \mathrm{diag}(\sigma_i^2))$, which removes the
  per-entry parameters for large `n_points`. It needs a covariance per row, the same
  machinery as the batched term. The robust model keeps its latent values, because a
  Student-t population with Normal noise has no closed form.
* **Pairwise overlay of replicated data** ([#54](https://github.com/pscicluna/pybaycor/issues/54)): an option of `plot_data()`
  that draws replicated data sets from `sample_posterior_predictive()` on each
  pairwise panel, to check the joint structure that the per-variable checks of
  `plot_ppc()` do not see. Left over from #10.

### Later

* **Location-scale extension** ([#8](https://github.com/pscicluna/pybaycor/issues/8)):
  allow $\boldsymbol\Sigma$ (or the error scale) to depend on a covariate, for data
  whose intrinsic scatter is genuinely heteroscedastic. This changes the question
  being asked, so it will be an opt-in `scale_model=` option.
* **LOO comparison** ([#43](https://github.com/pscicluna/pybaycor/issues/43)): comparing the models with and without correlation by
  their out-of-sample predictions. It is a weak test of a correlation (about half the
  classical z-score), needs a second fit and a pointwise likelihood that PyMC cannot
  provide for most pybaycor models, so it is considered as a predictive check only,
  after the batched term.
* **Bayes factor from the learned harmonic mean estimator** ([#47](https://github.com/pscicluna/pybaycor/issues/47)): an optional
  cross-check of the Bayes factor from the evidences of the correlated and
  independent fits, using the `harmonic` package. It suits models with few
  parameters, so it follows the 0.5.0 work on the marginal likelihood.
* **Censored entries without an uncertainty** ([#42](https://github.com/pscicluna/pybaycor/issues/42)): their limit is applied to
  the true value, not to the measurement. From 0.4.0 the data object warns; whether
  the model should do more is open.
* **Detection limits in `from_xy()` and `plot_data()`** ([#44](https://github.com/pscicluna/pybaycor/issues/44)).
* **Strict mode for missing data** ([#29](https://github.com/pscicluna/pybaycor/issues/29)): `missing="raise"`.
* **SMC for the Normal model on mixed data** ([#40](https://github.com/pscicluna/pybaycor/issues/40)): fails inside PyMC's SMC
  kernel on data mixing exact and uncertain entries; documented as unsupported, with
  `robust=True` or NUTS as the alternatives.

### Waiting on upstream

* **conda-forge** ([#11](https://github.com/pscicluna/pybaycor/issues/11)): a feedstock and the matching installation
  instructions wait on conda-forge's review of the recipe
  ([conda-forge/staged-recipes#36077](https://github.com/conda-forge/staged-recipes/pull/36077)).
* **Blackjax** ([#13](https://github.com/pscicluna/pybaycor/issues/13)): PyMC 6.3's
  blackjax wrapper is broken against released blackjax versions (it forwards a
  `progress_bar` keyword that the NUTS kernel rejects, and its chain-mapping code fails
  on current JAX). `pybaycor.inference` works around the first problem and turns the
  second into a descriptive error that points at `numpyro` and `nutpie`. The first
  problem is reported upstream as
  [pymc-devs/pymc#8367](https://github.com/pymc-devs/pymc/issues/8367), with a fix
  proposed in [pymc-devs/pymc#8373](https://github.com/pymc-devs/pymc/pull/8373) that
  was not yet merged as of PyMC 6.5.1. Re-test when a release contains it, then drop
  the workaround.
