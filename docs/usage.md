# Usage

## One class, one model

Everything goes through {py:class}`pybaycor.BayesianCorrelation`. The inputs decide
which parts of the model are switched on:

| Input | Effect |
| --- | --- |
| `data` only | classic correlation on exact data |
| `NaN` in `data` without a censoring bound | missing at random; inferred as a latent value (not appropriate for non-detections) |
| `sigma=` | measurement uncertainties; `0`/`NaN` entries stay exact |
| `sigma_lower=`, `sigma_upper=` | asymmetric (two-piece Normal) uncertainties, as in a quoted `x (+sigma_upper, -sigma_lower)`: the true value is taken to lie about `sigma_lower` below to `sigma_upper` above the measurement; exclusive with `sigma` |
| `censoring=` or `lower=`/`upper=` | per-entry censoring (upper limit, lower limit, interval) |
| `robust=True` | multivariate Student-t instead of Normal |
| `error_scale=True` | per-variable rescaling of the quoted uncertainties |
| `priors=` | override hyper-parameters (`pybaycor.DEFAULT_PRIORS`) |

```python
import pybaycor as pbc

# data: (n_points, 3) array; sigma and censoring: arrays of the same shape
bc = pbc.BayesianCorrelation(
    data, sigma=sigma, censoring=censoring, robust=True, names=["log L", "log M", "z"]
)
print(bc.describe())
```

`describe()` lists how many entries of each variable are missing, uncertain, asymmetric or
censored, and which model structure will be used.

## Fitting

```python
idata = bc.fit(draws=1000, tune=1000, chains=4, random_seed=1)
```

NUTS is the default; it runs through `nutpie` when that is installed (`pybaycor[nutpie]`)
and PyMC's own sampler otherwise. Pick one explicitly with `nuts_sampler=`.

The result is an `xarray.DataTree` (also stored as `bc.trace`). Trace variables:

| Variable | Dims | Meaning |
| --- | --- | --- |
| `mu` | `feature` | mean of each variable |
| `chol_stds` | `feature` | standard deviation of each variable |
| `chol_corr` | `feature, feature2` | the correlation matrix |
| `cov` | `feature, feature2` | covariance matrix |
| `nu` | | Student-t degrees of freedom (`robust=True`) |
| `error_scale` | `feature` | uncertainty scale factors (`error_scale=True`) |
| `vals` | `point, feature` | inferred true values (including imputed missing-at-random entries, if present) |

The posterior also holds the internal parameters the sampler works with (`mu_z`,
`chol_z`, `nu_minus_one`, `theta_z`, `theta_free`, ...), in standardised units; use the
variables above instead.

Other algorithms: `method="smc"`, `"fullrank_advi"`, `"advi"` (mean-field; it
under-estimates correlations, so use it only for exploration), `"pathfinder"` (needs
`pybaycor[extras]`) and `"map"`. The NUTS back-end `"numpyro"` runs through JAX and
uses a GPU or TPU when the installed `jaxlib` supports one. `"blackjax"` is wired up
but currently fails because of an upstream PyMC incompatibility
([#13](https://github.com/pscicluna/pybaycor/issues/13)); pybaycor then raises an
error pointing to `numpyro` and `nutpie`.

## Summaries

```python
bc.summarise()  # ArviZ summary of the population parameters
bc.correlation_summary()  # per pair: mean, median, sd, interval, P(rho>0), BF10 (three columns)
bc.correlation(0, 1)  # posterior samples of one coefficient
bc.correlation_summary(rope=0.1)  # adds P(|rho| > 0.1), the threshold being your choice
bc.prob_outside_rope(0, 1, rope=0.1)  # the same probability for one pair
bc.bayes_factor(
    0, 1
)  # Savage-Dickey BF10 against rho = 0 (a lower bound, with a warning, if strong)
bc.bayes_factor(0, 1, details=True)  # estimate, lower bound and log10 extrapolated value
bc.inferred_values()  # posterior mean and sd of the true values
bc.null_pvalue(0, 1, n_sim=100)  # parametric-bootstrap p-value (slow)
bc.sample_posterior_predictive()  # replicated data sets, see below
```

How these measures of significance are defined, and how to read them, is explained in
[the model page](model.md). In short: `prob_positive` says whether the sign is
established; `prob_outside_rope` says whether the correlation is larger than a size
you consider negligible, and has no default threshold; `bf10` compares the model with
one in which the correlation is exactly zero, and depends directly on the prior
(`eta` and the number of variables).

The Bayes factor is estimated on the Fisher z scale since 0.4.0, and takes three
columns:

| Column | Holds | Where |
| --- | --- | --- |
| `bf10` | an estimate of the Bayes factor | rows with enough draws near zero; `nan` elsewhere |
| `bf10_lower` | a lower bound on it: read "at least this" | the other rows; `nan` where `bf10` is an estimate |
| `log10_bf10_extrapolated` | $\log_{10}$ of a point value, for ranking | every row (`nan` if nothing can be extrapolated) |

Where too few posterior draws lie near zero to estimate the density there, which is
the case for any strongly detected correlation, there is no estimate: `bf10` is `nan`
and `bf10_lower` gives the largest Bayes factor that the draws support. The bound is
limited by the number of draws (ten to a hundred or so for 4000), so it does not
rank strong correlations. A row never has both an estimate and a bound, so
`tab[tab.bf10 > 10]` leaves out the strongest pairs: select with
`(tab.bf10 > 10) | (tab.bf10_lower > 10)`.

The column `log10_bf10_extrapolated` is there for ranking. In a row with an estimate
it is `log10(bf10)`. In a row with a bound it continues the posterior beyond its
draws with a Normal tail on the Fisher scale: an order-of-magnitude figure that
overstates the evidence for realistic posteriors, by 0.1 to 0.3 dex with zero four
standard deviations of $\operatorname{atanh}\rho$ from the posterior, 0.5 to 1 dex at
five to six and a half, 2 dex at seven and a half and more beyond, and that scatters
by 0.4 to 1.2 dex between runs of 1000 draws. It is `nan`
where nothing can be extrapolated (fewer than 400 draws or a second mode beyond zero,
and no draw near zero). **Quote `bf10`, or `bf10_lower` as "at least"; use
`log10_bf10_extrapolated` to order strong correlations.**

`bc.bayes_factor(0, 1, details=True)` returns the same three values for one pair; see
[the model page](model.md). Without `details` it returns one number: the estimate,
or where there is none the lower bound, with a `pybaycor.BayesFactorWarning` that
says so. A threshold that the bound passes is passed by the Bayes factor, so
`bc.bayes_factor(0, 1) > 10` can be relied on; the bound itself depends on the number
of draws and must be quoted as "at least". Only "greater than" decisions are safe in
this way: with few effective draws the bound can be below 1, so a small value that
comes with the warning is not evidence for the null.
`bc.bayes_factor(0, 1, method="kde")` and `bc.correlation_summary(bf_method="kde")`
give the estimator of earlier versions.

`correlation_summary()` has one row per pair, indexed by `"name_i~name_j"`. Its
interval follows ArviZ's defaults (`rcParams["stats.ci_prob"]` and
`rcParams["stats.ci_kind"]`, an 89% equal-tailed interval in ArviZ 1), as does
`summarise()`; pass e.g. `correlation_summary(ci_prob=0.95, ci_kind="hdi")` for
another interval.

## Plots

```python
bc.plot_data(n_ellipses=30, plotfile="data.png")
bc.plot_corner(plotfile="corner.png")
bc.plot_trace(plotfile="trace.png")
```

All plotting methods return the matplotlib figure and accept `show=True`.

## Posterior predictive checks

A posterior predictive check asks whether data simulated from the fitted model look
like the data that were fitted. `sample_posterior_predictive()` simulates replicated
data sets in the units of the data:

```python
ppc = bc.sample_posterior_predictive(draws=200, random_seed=1)
ppc["posterior_predictive"]["obs"]  # dims: chain, draw, point, feature
ppc["observed_data"][
    "obs"
]  # the input as recorded (a limit for a one-sided limit); dims: point, feature
```

Without `draws` there is one replicated data set per posterior draw, which for a
default fit of a large data set is a large array (4000 draws of 1000 points in 5
variables take about 200 MB) and takes correspondingly long. A few hundred replicated
data sets are enough for most checks.

With `draws=`, the posterior draws are picked at random and the replicated data sets
are numbered from 0, so their `draw` labels say nothing about the trace: arithmetic
between `ppc["posterior_predictive"]["obs"]` and a variable of `bc.trace` would align
on those labels and pair each replicated data set with the wrong parameters, without
an error. The variables `posterior_chain` and `posterior_draw` record the position of
the draw that each replicated data set was simulated from:

```python
pp = ppc["posterior_predictive"]
mu_used = (
    bc.trace["posterior"]["mu"]
    .isel(chain=pp["posterior_chain"].variable, draw=pp["posterior_draw"].variable)
    .drop_vars(["chain", "draw"], errors="ignore")
)
# dims: chain, draw, feature, in the order of pp["obs"]
```

The two variables are always present (with `draws=None` they number the draws in
order). They are positions for `isel`, in the trace as it is when the replicated data
are drawn. `drop_vars` removes the labels of the trace that the selection carries along
as two-dimensional coordinates, which `sel` cannot use.

Each replicated data set uses one posterior draw of `mu`, `cov` and, where present,
`nu` and `error_scale`. New true values are drawn for every data point from the
multivariate Normal or Student-t, and each entry then goes through the measurement
model of the corresponding entry of the input:

| Entry of the input | Entry of a replicated data set |
| --- | --- |
| exact | the new true value |
| uncertain | the new true value plus two-piece Normal noise with the quoted uncertainties (times the error-scale factor, if inferred) |
| upper or lower limit | simulated as above, then compared with the limit of that entry: beyond the limit (below an upper limit, above a lower limit) it is censored again and recorded as the limit; otherwise it is a measurement with the simulated value |
| interval | simulated as above, then compared with the two bounds: between them it is censored again and recorded as the midpoint of the two bounds, where `plot_data()` also places it; otherwise it is a measurement with the simulated value |
| missing | missing (`NaN`) |

The result is a new `xarray.DataTree`; the trace is not changed. The simulation is
the same for every model structure, because it does not depend on how the likelihood
is written in the PyMC model. The groups have the names ArviZ uses, but the tree is
not meant for `arviz.plot_ppc_dist` and its relatives as it is: they would pool all
variables, whatever their units, into one distribution, and they do not accept the
`NaN` of missing entries.

Three points to keep in mind:

* The replicated data are new data points from the population, not new measurements
  of the inferred true values `vals`. The check therefore covers the population model
  and the measurement model together.
* A censored entry is recorded by one number, in `observed_data` and in the
  replicated data alike, so the two are compared like for like: an upper or a lower
  limit by its limit (also where the input stores another value for the entry, such
  as a value of 5 given with `upper=3`), an interval by the midpoint of its bounds,
  whatever value the input stores for it. The group
  `censoring` holds the masks: `ppc["censoring"]["predictive"]` for the replicated
  data sets and
  `ppc["censoring"]["observed"]` for the input, and the kind of censoring of each
  entry in `predictive_kind` and `observed_kind` (`0` not censored, `-1` upper limit,
  `1` lower limit, `2` interval). With `recensor=False` the censored
  entries keep their simulated values instead, which shows what the model predicts
  behind the limits.
* Only entries that are censored in the input have a known limit, so only those can
  be censored in a replicated data set; an entry that was measured stays a
  measurement, whatever its simulated value. The input therefore has the largest
  number of censored entries that a replicated data set can have, and **the number
  of censored entries is not a valid check**: it will always look extreme. For the
  same reason, where many entries are censored the replicated data contain somewhat
  more values above upper limits (and below lower limits) than the input does. A
  check that is free of this effect would need the limit that applied to every entry,
  including the measured ones, which the input does not contain.

## Censoring conventions

* `censoring` flags: `0`/`"observed"`, `-1`/`"upper"` (the quoted value is an upper
  limit, i.e. the true value is below it), `1`/`"lower"` (lower limit), `2`/`"interval"`
  (bounds given through `lower=`/`upper=`). A boolean array is read as a mask of upper
  limits.
* `lower`/`upper` arrays: `NaN` or `±inf` means unbounded; any finite bound makes the
  entry censored. Both finite gives interval censoring.
* A censored entry may also have `sigma > 0`, in which case the limit is treated as
  the outcome of a noisy measurement; with `sigma == 0` the true value is constrained
  to the allowed range exactly.

## Standardisation and priors

By default the data are standardised per variable (median and 1.4826 × MAD of the
observed, uncensored entries) and the priors below act in those units:

```python
pbc.DEFAULT_PRIORS
# {'mu': (0.0, 5.0), 'sigma': 2.5, 'eta': 2.0, 'nu_rate': 0.0344... (= 1/29), 'error_scale_sd': 0.5}
```

`eta` is the LKJ shape (`1` = uniform over correlation matrices, larger values shrink
towards zero correlation). Pass `standardize=False` to fit in raw units, in which
case the priors should be adapted to the scale of the data.
