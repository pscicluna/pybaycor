# pybaycor roadmap

This document is the development plan for pybaycor. It records where the package
started, what the 0.3.0 modernisation delivered, and what is planned next, with every
open issue assigned a place in the plan.

**Status (December 2026).** The modernisation described in sections 1 to 3 is complete
and was released as 0.3.0 (PyPI, Read the Docs, Zenodo DOI
[10.5281/zenodo.23523929](https://doi.org/10.5281/zenodo.23523929)); 0.3.1 followed
with documentation and housekeeping. Section 5 lists the remaining work by release.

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

Every open issue is listed here once, under the release it is planned for. The
GitHub milestones `0.3.1`, `0.3.2` and `0.4.0` hold the same issues; the items under "Later"
and "Waiting on upstream" have no milestone. Issues
opened before this document was reorganised refer to "section 6, item N" and to
"section 3.1" of the earlier version: those items are the entries below, and the old
section 3 is now the [model page](https://pybaycor.readthedocs.io/en/latest/model.html).

### 0.3.2: bug fix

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
  `RELEASING.md`). What remains is a conda-forge feedstock and the matching
  installation instructions; these wait on conda-forge's review of the recipe and
  follow the 0.3.1 release.

### 0.4.0: model checking and performance

* **Posterior predictive checks** ([#10](https://github.com/pscicluna/pybaycor/issues/10)):
  `sample_posterior_predictive()` and `plot_ppc()`, simulating replicated data through
  the same measurement model as the input. Implemented: both methods work for every
  model structure, and `plot_ppc()` compares each variable with its replicates
  through ArviZ's `plot_ppc_dist` and `plot_ppc_pit`. The simulation of the values
  (population draw and measurement noise) is shared with `null_pvalue()`, but the
  treatment of censored entries is not: `null_pvalue()` copies the censored entries
  of the real data into its simulated data sets, whereas
  `sample_posterior_predictive()` compares the simulated values with the limits.
  Whether the p-value should do the same is undecided, because it would change its
  results. Entries that were measured in the input have no known limit by default
  and are then never censored in a replicated data set, so the distribution panels
  of `plot_ppc()` are not a valid check for variables with censored entries (the PIT
  check is). Implemented as the remedy: optional `detection_limit=` and
  `saturation_limit=` inputs, which do not enter the likelihood and let the
  simulation censor any entry, so that the censoring pattern of a replicated data
  set is drawn from the model. Still open from the issue: an overlay of replicated
  data in the pairwise panels of `plot_data`, which would check the joint
  distribution rather than the marginals.
* **Censoring in the data simulated by `null_pvalue()`**
  ([#37](https://github.com/pscicluna/pybaycor/issues/37)): `null_pvalue()` copies
  the censored entries of the real data into every simulated data set and does not
  use `detection_limit=`/`saturation_limit=`. Changing that would change its results.
* **Model comparison beyond Savage-Dickey**
  ([#25](https://github.com/pscicluna/pybaycor/issues/25), raised in
  [#23](https://github.com/pscicluna/pybaycor/issues/23)): the Savage-Dickey Bayes
  factor is noisy when zero is far in the tail of the posterior, and it depends
  directly on the prior density at zero. pybaycor will offer an alternative measure of
  the evidence for a correlation. Which one is still open: candidates are predictive
  measures such as LOO or WAIC, a less noisy estimate of the marginal likelihoods, or
  an interval-based measure. LOO and WAIC need a pointwise log-likelihood per data
  point, which pybaycor does not store at present. To be established: for which model
  cases PyMC can compute it directly (rows that enter through a potential have no
  observed variable to attach it to), and, where there are latent true values, whether
  the likelihood should be conditional on them or marginalised over them, which give
  different answers. This overlaps with #10, so the two are designed together.
* **Marginalised likelihood** ([#12](https://github.com/pscicluna/pybaycor/issues/12)):
  for Gaussian, uncensored rows with symmetric uncertainties the latent values can be
  integrated out, $x_i \sim \mathcal N(\mu, \Sigma + \mathrm{diag}(\sigma_i^2))$, which
  removes the per-entry parameters for large `n_points`. Missing entries can be
  integrated out in the same way, row by row (see the discussion in the issue and the
  deferred idea in #18).

### Later

* **Location-scale extension** ([#8](https://github.com/pscicluna/pybaycor/issues/8)):
  allow $\boldsymbol\Sigma$ (or the error scale) to depend on a covariate, for data
  whose intrinsic scatter is genuinely heteroscedastic. This changes the question
  being asked, so it will be an opt-in `scale_model=` option.

### Waiting on upstream

* **Blackjax** ([#13](https://github.com/pscicluna/pybaycor/issues/13)): PyMC 6.3's
  blackjax wrapper is broken against released blackjax versions (it forwards a
  `progress_bar` keyword that the NUTS kernel rejects, and its chain-mapping code fails
  on current JAX). `pybaycor.inference` works around the first problem and turns the
  second into a descriptive error that points at `numpyro` and `nutpie`. The first
  problem is reported upstream as
  [pymc-devs/pymc#8367](https://github.com/pymc-devs/pymc/issues/8367), with a fix
  proposed in [pymc-devs/pymc#8373](https://github.com/pymc-devs/pymc/pull/8373) that
  was not yet merged as of PyMC 6.4.0. Re-test when a release contains it, then drop
  the workaround.
