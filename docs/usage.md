# Usage

## One class, one model

Everything goes through {py:class}`pybaycor.BayesianCorrelation`. The inputs decide
which parts of the model are switched on:

| Input | Effect |
| --- | --- |
| `data` only | classic correlation on exact data |
| `NaN` in `data` without a censoring bound | missing at random; imputed from the other variables of the point (not appropriate for non-detections) |
| `sigma=` | measurement uncertainties; `0`/`NaN` entries stay exact |
| `sigma_lower=`, `sigma_upper=` | asymmetric (two-piece Normal) uncertainties, as in a quoted `x (+sigma_upper, -sigma_lower)`: the true value is taken to lie about `sigma_lower` below to `sigma_upper` above the measurement; exclusive with `sigma` |
| `censoring=` or `lower=`/`upper=` | per-entry censoring (upper limit, lower limit, interval) |
| `detection_limit=`, `saturation_limit=` | optional: the thresholds beyond which a measurement would have been reported as a limit; used by the posterior predictive checks only, the fit does not change |
| `limits_apply_to_true_value=True` | optional: states that limits given without an uncertainty are limits on the true values, not on noisy measurements (see [detection limits](#detection-limits)); the fit does not change |
| `robust=True` | multivariate Student-t instead of Normal |
| `error_scale=True` | per-variable rescaling of the quoted uncertainties |
| `priors=` | override hyper-parameters (`pybaycor.DEFAULT_PRIORS`) |
| `marginalise_missing=` | how the missing entries of otherwise exact rows are handled: `True` integrates them out, `False` samples them as latent values (same posterior, more parameters), and `"auto"` (the default) integrates them out when those rows have at most 10 distinct missingness patterns |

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

Missing entries of rows whose other entries are exact and not censored are by
default not sampled when those rows have at most 10 distinct patterns of missing
entries: they are integrated out of the model, and `fit()` fills them into `vals`
afterwards with one draw per posterior sample from their conditional distribution
given the observed entries of the row (the conditional mean for `method="map"`).
With more patterns the model would take long to compile, so the missing entries are
sampled as latent values, as in pybaycor 0.3, and a message says so;
`marginalise_missing=True` or `False` chooses either way without regard to the number
of patterns, and `bc.marginalise_missing` (read-only) says which was used. The
posterior is the same, so NUTS and SMC give the same results either way; the MAP
estimate and the variational approximations (`"advi"`, `"fullrank_advi"`,
`"pathfinder"`) are not the same in the two formulations, so pass `True` or `False`
if those numbers must not depend on the number of patterns (see
[the model page](model.md#missing-data-and-non-detections)).

The functional interface fills the values in too: `pybaycor.fit_model(model)` draws
them for any model from `pybaycor.build_model`, including a copy of it. If you sample
such a model with PyMC directly, the integrated-out entries of `vals` are `NaN`; call
`pybaycor.impute_missing(idata)` afterwards. It needs only the trace, which carries the
mask of those entries as `idata["constant_data"]["integrated_out"]`, so it also works
on a trace read from a file. The attribute
`idata["posterior"]["vals"].attrs["integrated_out_values"]` says what those entries
hold: `"conditional_draw"`, `"conditional_mean"`, or, while they are still `NaN`,
`"not_imputed"` (after `impute=False`) or `"failed"` (the draws were attempted after
the fit and failed; a warning said why). A trace sampled with PyMC directly has no
such attribute and is treated as `"not_imputed"`. `impute_missing` leaves a trace that
is already filled as it is unless called with `force=True`. Fill a trace before
selecting variables from its posterior: the conditional distribution of a missing
entry needs every observed variable of the row, so a posterior with only some of the
variables is refused. See
[the model page](model.md#missing-data-and-non-detections).

Other algorithms: `method="smc"`, `"fullrank_advi"`, `"advi"` (mean-field; it
under-estimates correlations, so use it only for exploration), `"pathfinder"` (needs
`pybaycor[extras]`) and `"map"`. Sequential Monte Carlo fails for the Normal model on
data that mix exact and uncertain entries
([#40](https://github.com/pscicluna/pybaycor/issues/40)); use `robust=True` or NUTS
there. The NUTS back-end `"numpyro"` runs through JAX and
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
bc.plot_ppc(plotfile="ppc.png")  # posterior predictive check, see below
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
| measured, with a known `detection_limit` or `saturation_limit` | simulated as above, then compared with the thresholds: below the detection limit it is an upper limit, above the saturation limit a lower limit, recorded at the threshold |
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
  data sets and `ppc["censoring"]["observed"]` for the input, and the kind of
  censoring of each entry in `predictive_kind` and `observed_kind` (`0` not censored,
  `-1` upper limit, `1` lower limit, `2` interval). With `recensor=False`
  every entry keeps its simulated value instead, which shows what the model predicts
  behind the limits.
* Unless told otherwise (next section), only the entries that are censored in the
  input have a known limit, so only those can be censored in a replicated data set;
  an entry that was measured stays a measurement, whatever its simulated value. The
  input then has the largest number of censored entries that a replicated data set
  can have, and **the number of censored entries is not a valid check**: it will
  always look extreme. For the same reason the replicated data contain more values
  above upper limits (and below lower limits) than the input does.

### Detection limits

A check that is free of this effect needs the limit that applied to every entry,
including the measured ones: the value below which a measurement of that entry would
have been reported as an upper limit. Give it with `detection_limit=`, and the
counterpart for lower limits (the value above which a measurement would have been
reported as a lower limit) with `saturation_limit=`:

```python
# One detection limit for the whole second variable; the first has none.
bc = pbc.BayesianCorrelation(data, sigma=sigma, censoring=censoring, detection_limit=[np.nan, 0.5])
```

Both accept a scalar, one value per variable, or an `(n_points, n_dim)` array, as
`sigma` does; `NaN` means unknown. The rules are:

* An upper limit is its own detection limit, and a lower limit its own saturation
  limit. If a different finite value is given for such an entry, a warning says so
  and the entry's own limit is used; give `NaN` for the censored entries to say
  nothing about them.
* A measured value below its detection limit (or above its saturation limit)
  contradicts the threshold and is an error, as is a detection limit that is not
  below the saturation limit of the same entry. A value that equals its threshold
  up to rounding is accepted, so `detection_limit=3 * 0.1` does not reject a value
  of `0.3`.
* The thresholds of interval-censored entries are not used.

Two limitations:

* **The threshold at which an entry is censored and the limit quoted for it are taken
  to be the same number.** A survey that detects above 5 sigma and quotes 3 sigma
  upper limits for the rest cannot be expressed: its upper limits are their own
  detection limits (3 sigma), whatever is given for them, while its measured entries
  use the threshold you give (5 sigma). A replicated value of such a censored entry
  between the two is then recorded as a measurement, which the survey could not have
  produced ([#44](https://github.com/pscicluna/pybaycor/issues/44)).
* **A limit without an uncertainty is a limit on the true value.** Limits are often
  tabulated as bare numbers. If other entries of the variable have uncertainties
  (measured values, or other limits) and a limit has none, the limit is applied to
  the true value of its entry, in the model and in the replicated data: the true
  value is taken to lie beyond the limit. Whether that is right depends on how the
  limit came about, which the data do not say.

  * If the entry was censored on a noisy measurement, its true value may lie on
    either side of the limit, and the entry needs the uncertainty that applied to
    that measurement (`sigma` at the censored entries). Without it the true values
    of these entries are confined beyond their limits, and the replicated data hold
    fewer censored entries than the input (34.0% against 36.2%, in the trial
    reported in [#42](https://github.com/pscicluna/pybaycor/issues/42) with as much
    noise as intrinsic scatter).
  * If the limit is one on the true value (a physical bound, or a limit whose own
    error is negligible), the model is right as it is. Say so with
    `limits_apply_to_true_value=` (one flag per variable, e.g. `[False, True]`, so
    that it is said only of the variables it holds for; or `True` for all of them).
    Data made with `CorrelationData.from_xy()`, which does not take the argument,
    take it as the attribute of that name, set before they are passed on.

  Until one of the two is done, `CorrelationData` warns about such variables,
  `bc.data.limits_without_uncertainty` is `True` for them (a boolean array with one
  entry per variable, also stored as
  `ppc["censoring"]["limits_without_uncertainty"]`), `thresholds_known` is `False`
  for them, and `plot_ppc()` warns that its checks of them may not be valid. With
  `limits_apply_to_true_value=True` there is no warning, the two flags are as for
  any other variable, and the checks are treated as valid. The fit is the same in
  all three cases. Interval-censored entries without an uncertainty are treated in
  the same way.

The thresholds are taken as fixed numbers per entry, independent of the entry's true
value. Each replicated data set draws a new true value for an entry and keeps the
entry's thresholds and uncertainties, as it keeps its place in the data set. A
threshold that depends on the value itself is not described by this.

**The thresholds do not change the model or the fit.** With a known limit for every
censored entry, the likelihood of censored data is the one the model already uses:
the density of each measurement, and for each censored entry the probability of lying
beyond its limit. The thresholds of the measured entries do not appear in it. What
they change is the simulation of replicated data sets: any entry whose simulated
measurement falls beyond its threshold becomes censored and is recorded at the
threshold. The censoring pattern of a replicated data set is then drawn from the
model like the values, so that for a variable whose censoring can be reproduced
(every measured entry has the threshold on the side of the variable's limits, no
entry is interval-censored, and no limit lacks its measurement uncertainty unless
it was declared a limit on the true value)

* **the number of censored entries is a valid check**, e.g.
  `ppc["censoring"]["predictive"].sum("point")` against
  `ppc["censoring"]["observed"].sum("point")`;
* the distribution panels of `plot_ppc()` are valid: for a correct model the
  replicated data sets have the same peak at the limit as the input.

The mask `ppc["censoring"]["predictive"]` says that an entry is censored, not which
kind of limit it hit. With both thresholds, an entry that is an upper limit in the
input can come back as a lower limit (recorded at its saturation limit), and the
count above pools upper and lower limits. To count one kind, use
`ppc["censoring"]["predictive_kind"]` (`-1` upper limit, `1` lower limit), e.g.
`(ppc["censoring"]["predictive_kind"] == -1).sum("point")` against
`(ppc["censoring"]["observed_kind"] == -1).sum("point")`. The thresholds themselves
are stored as `ppc["censoring"]["detection_limit"]` and
`ppc["censoring"]["saturation_limit"]`.

`bc.data.thresholds_known` says for which variables this holds (also stored as
`ppc["censoring"]["thresholds_known"]`). It is `False` for a variable with upper
limits and a measured entry without `detection_limit` (lower limits:
`saturation_limit`), for a variable with interval-censored entries, since nothing
says when a measurement becomes an interval, and for a variable with limits that
lack a measurement uncertainty that other entries of the variable have, unless they
were declared to be limits on the true values. `bc.describe()` counts the measured
entries with a known threshold and the limits without uncertainty (including
interval-censored entries), and says for each censored variable whether its
censoring can be reproduced.

A measured value that equals its threshold up to rounding is accepted. `bc.data.values`
keeps the number that was given, so the fit is the same with and without the
thresholds; the check records the entry at its threshold
(`ppc["observed_data"]["obs"]`), so that it is tied with the replicates that are
censored there rather than lying beyond all of them. "Up to rounding" means a
relative difference of at most 1e-9, or that neither number is further from 0 than a
few units of rounding at the typical magnitude of the variable (2e-15 times the
median of its absolute measured values, in double precision). The second allowance
is the one that applies at and next to 0, where a relative one is void: a logarithm
computed as `9.6e-17` equals a limit of 0 in a variable whose values are of order
one. For a variable whose data, limits or thresholds are `float32` arrays or
columns, both allowances are those of single precision (a relative 1e-6); `float16`
counts as `float32`, and a threshold given as one `float32` number applies to every
variable, its precision with it.
Single-precision data that were converted on the way (`np.column_stack` with a
double-precision array, `x=` and `y=`) are recognised by their values, which are
all exactly `float32` numbers: such a value also equals a threshold if the two are
the same number in single precision (within about one unit of its rounding, a
relative 6e-8, which also holds for integers and halves), so `0.7` read from a
`float32` file equals a threshold typed as `0.7`. The precision is that of the variable, so single-precision
numbers in one variable do not widen the allowance of another, and neither does a
large number in the variable, such as a placeholder for "no limit". A value that differs from its threshold by more is not rounding: below
its detection limit or above its saturation limit it is an error, and on the other
side it is simply a measurement, recorded as it is. The same rule decides whether a
threshold given for a censored entry differs from its limit.

`null_pvalue()` does not use the thresholds: its synthetic data sets keep the
censoring pattern of the input (see the [model page](model.md)).

### Plotting the check

`plot_ppc()` simulates replicated data sets and compares them with the input, one
panel per variable:

```python
bc.plot_ppc(random_seed=1)  # distribution of each variable: replicated vs. input
bc.plot_ppc("ecdf", var_names=["log L"])  # as empirical distribution functions
bc.plot_ppc("pit", random_seed=1)  # probability integral transform
```

* By default each panel overlays the distribution of one variable in 50 replicated
  data sets (change with `num_samples=`) and in the input. `kind` selects the
  representation: `"kde"`, `"hist"`, `"ecdf"` or `"dot"`. The default is ArviZ's
  `"auto"`: an empirical distribution function for a variable with fewer than 100
  entries and a kernel density estimate otherwise. For a variable **without censored
  entries**, the input looks like one more replicated data set if the model describes
  the data.
* For a variable **with censored entries** the distribution panel is a valid check
  only if the [detection limits](#detection-limits) of its measured entries are
  known; otherwise `plot_ppc()` warns. Without them, an entry that was measured in
  the input is replicated freely, also beyond the limits, whereas the censored
  entries of the input sit at their limits. Even for a correct model the input then
  has a peak at the limits that the replicated data sets lack, and they have a tail
  beyond the limits that the input cannot have. Give the detection limits, or use the
  PIT check for such variables.
* `"pit"` computes, for every entry, the position of the observed value among its
  replicated values (the probability integral transform). If the input and the
  replicated data sets come from the same distribution, the PIT values are uniform
  between 0 and 1, also for variables with censored entries; the panel shows the
  difference between their empirical distribution and the uniform one, which should
  stay close to zero, and is annotated with a p-value (see below for what it means).

pybaycor computes the PIT values itself. For an entry with `n_rep` replicated values,
of which `below` are smaller than the observed value and `ties` are equal to it, the
PIT is `(below + u * (ties + 1)) / (n_rep + 1)` with `u` a random number between 0
and 1: the rank of the observed value among itself and its replicates, with ties
broken at random. The ties are those of censored entries, which are recorded at
their limit in the input and in every replicated data set where they are censored
again. The values contain random numbers, so pass `random_seed=` for a reproducible
figure. ArviZ's own `plot_ppc_pit` is not used: it replaces the PIT values in the
tails by a smoothed estimate, which undoes the random tie-breaking and makes its test
reject a correct model when a few per cent of a variable's entries are censored.

#### What the p-value of the PIT check means

The PIT values are exactly uniform only when the input is exchangeable with its
replicates. In an ordinary posterior predictive simulation it is not: every
replicated data set comes from another draw of a posterior that was fitted to the
input. The input then lies closer to the middle of its replicates than a new data set
would, the PIT values are more evenly spread than uniform numbers, and they are not
independent of one another. A test that takes them for independent uniform numbers
rejects a correct model too seldom, and a wrong one too seldom as well.
`calibration=` chooses what the p-value in the panel is, and the panel says which
was used:

| `calibration` | p-value | cost | what it is |
|---|---|---|---|
| `"none"` (default) | ArviZ's test of uniformity as it is (median over 10 tie-breaking draws); the panel says "uncalibrated" | fastest | too large for a fitted posterior, so it errs on the side of not rejecting; no stated level |
| `"single_draw"` | all replicated data sets are simulated from **one** posterior draw, with which the input is exchangeable if the model is correct and its parameters come from the prior; the statistic of the input is ranked among those of 99 of them, each treated as the data. Repeated for 9 posterior draws and combined by 1.8 times the median of the 9 p-values | a few seconds per variable; no further fit | a valid p-value (at most `a` with probability at most `a`) under that condition, and approximately for priors that are weak next to the data; conservative because of the factor |
| `"refit"` | rank of the statistic among those of 49 data sets replicated from the posterior, each fitted anew and compared with replicates from its own fit | 49 complete fits | accounts for the fit; the only option with much power against mild misfits |

`"single_draw"` and `"refit"` simulate from the fit, so they are options of
`bc.plot_ppc()` only; `pybaycor.plotting.plot_ppc()`, which has nothing but the
tree, offers `"none"`. The panel always shows the PIT values of the input among the
replicated data sets of `ppc`; the calibration changes the p-value, and the panel
gives the number of draws or refits behind it. `n_calibration=` changes the number of
reference data sets and `calibration_draws=` the number of posterior draws of
`"single_draw"`. The smallest p-value that can be shown is `1 / (n_calibration + 1)`
for `"refit"` and for `"single_draw"` with `calibration_draws=1`, and 1.8 times that
for the nine draws of `"single_draw"` (0.018 by default). If it is above 0.05 the
check cannot reject at that level, and a warning says so: fewer than 19 refits, or
fewer than 35 reference data sets for nine draws.

```python
bc.plot_ppc("pit", random_seed=1)  # ArviZ's p-value, uncalibrated
bc.plot_ppc("pit", random_seed=1, calibration="single_draw")  # valid, no further fit
bc.plot_ppc(  # also accounts for the fit; slow (49 fits)
    "pit",
    random_seed=1,
    calibration="refit",
    n_calibration=49,
    refit_kwargs={"draws": 500, "tune": 500, "chains": 2},
)
```

Why one posterior draw: if the parameters that generated the data were drawn from
the prior, they and a draw from the posterior given the data have the same joint
distribution with the data. So if the model is correct, the input is distributed
like the data sets replicated from that one draw, and its rank among them is
uniform. Two conditions are attached to this.

* The parameters must come from the prior. For the fixed parameters of a real data
  set the statement is an approximation: good when the prior is weak next to the
  data, and worse the more the two disagree. A prior in conflict with the data makes
  the p-value of one draw too small too often: in a Normal model of 10 points with a
  standard Normal prior of the mean, a true mean of 0, 2 and 3 gave rejections at
  0.05 in 4.7%, 6.9% and 9.5% of 1500 data sets. The priors of pybaycor are set in
  standardised units by default, which keeps them weak next to the data, but this
  has not been measured with them.
* The draw must be one from the posterior. A variational approximation
  (`method="advi"`, `"fullrank_advi"`, `"pathfinder"`) is usually narrower than the
  posterior, and `plot_ppc()` warns when `"single_draw"` is used with such a fit.

The p-value of one draw also depends on which draw was picked (for one data set from
the model it ranged from 0.10 to 0.95 over 30 seeds), so several draws are combined.
The median of `n` p-values, their `k`-th smallest, times `n / k` is a valid p-value
whenever each of them is, whatever the dependence between them (Rüger 1978): the
factor is 1.8 for the nine draws of the default and 2 for an even number. It is the
price of the combination, and it also absorbs a moderate excess of small p-values
of the single draws. (Against a factor of 2 it lowers the p-value shown, but with 39
or 99 reference data sets, whose p-values are multiples of 1/40 or 1/100, it rejects
at 0.05 in exactly the same cases; the rejections in the table below are the same
with either.) With `calibration_draws=1` the p-value of the single draw is
shown as it is: more powerful, but different for every seed, so fix the seed before
looking, and without that margin.

Measured in simulations without a sampler (one variable with a Normal model and the
exact posterior of its mean and scatter in place of a fit; rejections at 0.05):

| data | `"none"` | `"single_draw"` | one draw | `"refit"` |
|---|---|---|---|---|
| from the model (2880 data sets: none, 10%, 40%, 80% censored; 40 and 200 points; 60 and 200 replicated data sets) | 0% | 0% | 4.6% | 7.9% of 240 (see below) |
| Student-t, 3 degrees of freedom | 92% | 88% | 91% | 100% |
| Student-t, 5 degrees of freedom | 20% | 14% | 37% | 81% |
| lognormal (sigma 0.5) | 100% | 100% | 100% | |
| 5% outliers of five times the scatter | 89% | 85% | 89% | |
| replicated data with 1.25 times the scatter | 100% | 94% | 86% | |

(The rows below the first have 300 points, 200 replicated data sets and 180 data sets
each; `"single_draw"` used 39 reference data sets per draw, "one draw" is
`calibration_draws=1`, and `"refit"` used 39 refits in 90 data sets. The level of
`"refit"` is from 240 data sets of 50 points with 100 replicated data sets: 19
rejections where 12 are expected, with a standard deviation of 3.4. The level of one
draw was 4.7%, 5.7%, 3.9% and 4.2% at the four fractions of censored entries, each
with an error of 0.8%.) The slow test suite repeats these simulations with fewer
trials (`tests/test_pit_calibration.py`).

Three things follow. First, `"single_draw"` gives the p-value a stated level,
under the conditions above, at the cost of a little power: it rejected somewhat
less often than `"none"` in every case but one. That is why `"none"` remains the
default. Second, neither of them has
much power against moderately heavy tails (Student-t with 5 degrees of freedom
above), which is the case `robust=True` is for: a small p-value is evidence against
the model, but a large one is weak evidence for it. Do not read a large p-value as
showing that `robust=True` is unnecessary; use `calibration="refit"`, or compare the
two fits. Third, each panel has a p-value of its own and nothing is corrected for
there being several: with `k` variables, compare the smallest with `0.05 / k` to
test the model as a whole.

For a variable with censored entries `"single_draw"` is conservative even under
those conditions. Only the entries that are censored in the input can be censored in a
replicated data set, so the input is tied with its replicates in every such entry
and a replicated data set in some of them, and the random numbers of tied entries
are spread evenly. That makes the PIT values of the input more regular than those of
the replicated data sets it is ranked among, and the p-value larger.

`calibration="refit"` is a parametric bootstrap: the reference data sets come from
the posterior, not from the unknown truth, so it is exact to the extent that the
distribution of the statistic does not depend on the parameters (it does not in the
Normal example above), and up to the Monte Carlo error of the fits. A replicated data
set whose censored entries are those of the input reuses one compiled model; one in
which an entry that is censored in the input came out as a measurement needs a model
of its own, which is compiled for it, so the cost is highest for data whose limits
lie within the distribution. The refits use the settings of the original fit unless
`refit_kwargs=` overrides them; give them no fewer draws than the original fit, or
`plot_ppc()` warns that the reference is not treated like the input. It also warns
when refits had divergent transitions or an R-hat above 1.05; their statistics are
used all the same. If a refit fails, a `pybaycor.PitRefitError` says how many were
completed and carries their statistics, which a second call can reuse:

```python
try:
    bc.plot_ppc("pit", ppc=ppc, random_seed=1, calibration="refit")
except pbc.PitRefitError as err:
    print(err.completed)  # refits that were completed
    bc.plot_ppc(  # fits only the remaining ones
        "pit",
        ppc=ppc,
        random_seed=1,
        calibration="refit",
        refit_reference=err,  # or err.reference
        refit_kwargs={"target_accept": 0.95},
    )
```

The statistics record what they were computed for (`err.reference.fingerprint`: the
data, the model, the number of replicated data sets, `method`, the method of the
fits, and an integer `random_seed`), and a call that differs in any of these refuses
them, because statistics of other data or settings are not a reference for this
check. A plain `dict` of statistics is accepted with a warning. Lowering
`n_calibration` to the number of completed refits, to use them as they are, leaves
out the data set whose fit failed, and with it the kind of data set that makes the
fit fail, so that reference is a selected one.

How much the p-value depends on the seed depends on what is random. With a given
`ppc` only the tie-breaking numbers are, and the uncalibrated p-value hardly moves:
over 30 seeds for one data set from the model (300 points, 500 replicated data sets)
it stayed between 0.460 and 0.463 without censoring and between 0.466 and 0.469 with
40% of the entries censored, because the random numbers of the tied entries of a
variable are spread evenly over the unit interval. When the replicated data sets are
simulated anew for every call, as they are without `ppc=`, it ranged from 0.445 to
0.483 and from 0.409 to 0.475. For data that the model does not fit, the statistic
is sensitive to a few entries in the tails and both ranges are wider: 0.060 to 0.115
and 0.013 to 0.178 for a data set from a Student-t distribution with 5 degrees of
freedom. The p-value of `"single_draw"` is simulated anew whatever `ppc` is given: it
ranged from 0.66 to 1 and from 0.24 to 1 for the two data sets from the model, and
from 0.06 to 0.33 for the Student-t one. Fix `random_seed` before looking at the
result, and do not choose among seeds.

`plot_ppc()` warns when the entries of a variable are tied with more than half of
their replicates on average (censored in the input and again in most replicated data
sets): the PIT value of an entry is a random number within that share of the unit
interval, so the check says little, and the warning gives the share. The check loses
its power gradually as the share grows; the warning marks where most of it is gone,
not a threshold below which all is well.

`coverage=True` of ArviZ's `plot_ecdf_pit` is not supported for the PIT check: it
would draw folded PIT values, of which the p-value shown is not the test.
`visuals={"p_value_text": False}` leaves the p-value out, and a dict of matplotlib
text properties there styles it.

The distribution panels are drawn by ArviZ's `plot_ppc_dist` and the PIT panels by
its `plot_ecdf_pit`, which receive any further keyword arguments. Missing entries are
left out, and a censored entry is recorded by one number in the input and in the
replicated data alike, as described above. To reuse one simulation for several
figures, pass it in: `bc.plot_ppc("pit", ppc=ppc)`.

Without `draws=`, `plot_ppc()` simulates as many replicated data sets as it draws for
the distributions (50, or `num_samples`) and 500 for the PIT check, each from a
posterior draw picked at random. This also holds for a fit with a single draw
(`method="map"`): the data sets are then all simulated from the point estimate, so
they show the scatter of the data but not the uncertainty of the parameters. The PIT
check warns below 100 replicated data sets: a PIT value is resolved in steps of about
one over their number, which blurs the curve and costs the check its power.
`calibration="single_draw"` needs draws from the posterior: it is refused for a fit
with a single one (`method="map"`) and warns for a variational approximation.

For the PIT check, `method=` chooses ArviZ's test of uniformity (`"pot_c"` by default,
`"prit_c"` or `"piet_c"`). `method="envelope"` fails inside ArviZ (arviz-plots 1.3) and
is rejected, and so are `sample_dims=` and `coords=` (and, for the PIT check, `group=`
and `filter_vars=`), because the variables reach ArviZ one by one under internal
names. With more variables than ArviZ's `rcParams["plot.max_subplots"]` (40
unless changed), choose some with `var_names=`.

Both checks look at one variable at a time. They test the marginal distributions and
the measurement model, not the correlation itself. Heavy tails that `robust=True`
would absorb are among the things the PIT check can show, but without
`calibration="refit"` it has little power against mild ones (see the table above).

## Censoring conventions

* `censoring` flags: `0`/`"observed"`, `-1`/`"upper"` (the quoted value is an upper
  limit, i.e. the true value is below it), `1`/`"lower"` (lower limit), `2`/`"interval"`
  (bounds given through `lower=`/`upper=`). A boolean array is read as a mask of upper
  limits.
* `lower`/`upper` arrays: `NaN` or `±inf` means unbounded; any finite bound makes the
  entry censored. Both finite gives interval censoring.
* A censored entry may also have `sigma > 0`, in which case the limit is treated as
  the outcome of a noisy measurement; with `sigma == 0` the true value is constrained
  to the allowed range exactly. If other entries of the variable have an uncertainty,
  a limit with `sigma == 0` raises a warning, because a limit that was set on a noisy
  measurement needs its uncertainty: give it, or pass
  `limits_apply_to_true_value=True` to state that the limits are limits on the true
  values (see [detection limits](#detection-limits)).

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
