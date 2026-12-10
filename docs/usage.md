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
| `detection_limit=`, `saturation_limit=` | optional: the thresholds beyond which a measurement would have been reported as a limit; used by the posterior predictive checks only, the fit does not change |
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
bc.correlation_summary()  # per pair: mean, median, sd, interval, P(rho>0), BF10
bc.correlation(0, 1)  # posterior samples of one coefficient
bc.bayes_factor(0, 1)  # Savage-Dickey BF10 against rho = 0
bc.inferred_values()  # posterior mean and sd of the true values
bc.null_pvalue(0, 1, n_sim=100)  # parametric-bootstrap p-value (slow)
bc.sample_posterior_predictive()  # replicated data sets, see below
```

How the Bayes factor and the p-value are defined, and how to read them, is explained in
[the model page](model.md).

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
variables take about 180 MB) and takes correspondingly long. A few hundred replicated
data sets are enough for most checks.

Each replicated data set uses one posterior draw of `mu`, `cov` and, where present,
`nu` and `error_scale`. New true values are drawn for every data point from the
multivariate Normal or Student-t, and each entry then goes through the measurement
model of the corresponding entry of the input:

| Entry of the input | Entry of a replicated data set |
| --- | --- |
| exact | the new true value |
| uncertain | the new true value plus two-piece Normal noise with the quoted uncertainties (times the error-scale factor, if inferred) |
| upper or lower limit | simulated as above, then compared with the limit of that entry: beyond the limit (below an upper limit, above a lower limit) it is censored again and recorded as the limit; otherwise it is a measurement with the simulated value |
| interval | simulated as above, then compared with the two bounds: between them it is censored again and recorded as the value the input stores for the entry (the value given with it or, when none was given, its upper bound); otherwise it is a measurement with the simulated value |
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
  as a value of 5 given with `upper=3`), an interval by the stored value. The group
  `censoring` holds the masks: `ppc["censoring"]["predictive"]` for the replicated
  data sets and `ppc["censoring"]["observed"]` for the input. With `recensor=False`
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
  below the saturation limit of the same entry.
* The thresholds of interval-censored entries are not used.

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
model like the values, so that for a variable whose measured entries all have the
relevant threshold

* **the number of censored entries is a valid check**, e.g.
  `ppc["censoring"]["predictive"].sum("point")` against
  `ppc["censoring"]["observed"].sum("point")`;
* the distribution panels of `plot_ppc()` are valid: for a correct model the
  replicated data sets have the same peak at the limit as the input.

The mask `ppc["censoring"]["predictive"]` says that an entry is censored, not which
kind of limit it hit. With both thresholds, an entry that is an upper limit in the
input can come back as a lower limit (recorded at its saturation limit), and the
count above pools upper and lower limits. To count one kind, compare the recorded
values with the thresholds, which are stored as `ppc["censoring"]["detection_limit"]`
and `ppc["censoring"]["saturation_limit"]`.

`bc.data.thresholds_known` says for which variables this holds (also stored as
`ppc["censoring"]["thresholds_known"]`), and `bc.describe()` counts the measured
entries with a known threshold. `null_pvalue()` does not use the thresholds
([#37](https://github.com/pscicluna/pybaycor/issues/37)).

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
* `"pit"` computes, for every entry, the fraction of replicated values that lie below
  the observed one (the probability integral transform). Replicated values equal to
  the observed one, which occur for censored entries recorded at their limit, count
  with a random weight between 0 and 1, and ArviZ smooths the values in the tails.
  For a model that describes the data the PIT values are uniform between 0 and 1,
  also for variables with censored entries; the panel shows the difference between
  their empirical distribution and the uniform one, which should stay close to zero,
  and ArviZ annotates it with the p-value of a test of uniformity.

The panels are drawn by ArviZ's `plot_ppc_dist` and `plot_ppc_pit`, which receive any
further keyword arguments. Missing entries are left out, and a censored entry is
recorded by one number in the input and in the replicated data alike, as described
above. To reuse one simulation for several figures, pass it in:
`bc.plot_ppc("pit", ppc=ppc)`.

Without `draws=`, `plot_ppc()` simulates as many replicated data sets as it draws for
the distributions (50, or `num_samples`) and 500 for the PIT check, each from a
posterior draw picked at random. This also holds for a fit with a single draw
(`method="map"`): the data sets are then all simulated from the point estimate, so
they show the scatter of the data but not the uncertainty of the parameters. The PIT
check warns below 100 replicated data sets: a PIT value is known in steps of one over
their number, and with a few tens of them ArviZ's test of uniformity rejects a
correct model.

ArviZ's `coverage=True` option of the PIT check is not recommended here. It replaces
each PIT value `p` by `2 * abs(p - 0.5)`; an entry with exactly half of an even
number of replicated values below it then gets exactly zero, and the test of
uniformity, which assumes continuous values, reports `p=0.00` for a correct model.
`method="envelope"` fails inside ArviZ (arviz-plots 1.3) and is rejected, and so are
`sample_dims=` and `coords=`, because the variables reach ArviZ one by one under
internal names. With more variables than ArviZ's `rcParams["plot.max_subplots"]` (40
unless changed), choose some with `var_names=`.

Both checks look at one variable at a time. They test the marginal distributions and
the measurement model (for example, whether the Normal population should be replaced
by `robust=True`), not the correlation itself.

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
