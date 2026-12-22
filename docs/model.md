# The statistical model

This page describes the model that pybaycor fits, how each kind of input enters it,
and how the significance measures are defined. The [usage guide](usage.md) shows how
to switch each part on.

## The model at a glance

:::{figure} _generated/model_dag.svg
:alt: Plate diagram of the pybaycor model. The means, scales, correlation matrix and, optionally, the Student-t degrees of freedom are parents of the true values of each data point. The true values, the quoted uncertainties, the censoring limits and, optionally, an error-scale factor are parents of the data.
:width: 95%

The model as a directed graph. Open circles are inferred, the shaded circle is the
data, squares are known inputs, and dashed parts exist only when the named option is
switched on. Everything inside the box is repeated for each data point $i$, and each
quantity there has one entry per variable. The distributions shown are the default
priors, in standardised units. An entry that is exact and not censored has
$\theta_{ij} = x_{ij}$, so it adds no parameter. Neither, by default, does a missing
entry of a data point whose other entries are all exact and not censored: it is
integrated out (see [below](#missing-data-and-non-detections)).
:::

The sections below describe each part of the graph.

## Population model

All classes share one model family. For observation $i$ and variable $j$ the *true*
value $\theta_{ij}$ follows a multivariate Normal, or, with `robust=True`, a
multivariate Student-t with $\nu \sim 1 + \mathrm{Exponential}(1/29)$ degrees of
freedom:

$$\boldsymbol\theta_i \sim \mathcal{MVN}(\boldsymbol\mu, \boldsymbol\Sigma), \qquad
\boldsymbol\Sigma = \mathrm{diag}(\boldsymbol s)\, \mathbf R\, \mathrm{diag}(\boldsymbol s),
\qquad \mathbf R \sim \mathrm{LKJ}(\eta = 2).$$

The correlation matrix $\mathbf R$ (`chol_corr` in the trace) is the quantity of
interest. The Student-t version down-weights outliers, which would otherwise pull the
correlation towards zero or towards $\pm 1$.

## Observation channels

Each entry of the data is observed through one of the following channels, chosen
independently per entry from the inputs `sigma`, `sigma_lower`/`sigma_upper`,
`censoring`, `lower` and `upper`:

| Entry type | Input | Treatment |
| --- | --- | --- |
| missing (at random), other entries of the row exact and not censored | `NaN` in the data without censoring bounds | by default integrated out analytically (no latent parameter): the row contributes the marginal density of its observed entries, and the missing value is drawn from its conditional distribution after the fit. With more than 10 distinct missingness patterns, or `marginalise_missing=False`: a latent true value, as in the next row |
| missing (at random), any other row | `NaN` in the data without censoring bounds | latent true value inferred from the joint model |
| exact, observed | `sigma == 0` or `NaN`, not censored | $\theta_{ij} = x_{ij}$ fixed (no latent parameter) |
| uncertain, observed | `sigma_ij > 0` | $x_{ij} \sim \mathcal N(\theta_{ij}, \sigma_{ij})$ |
| uncertain, asymmetric | `sigma_lower=`, `sigma_upper=` | two-piece Normal: as a function of $\theta_{ij}$ the likelihood has scale $\sigma^-_{ij}$ below $x_{ij}$ and $\sigma^+_{ij}$ above it (see below) |
| uncertain, censored | limit and `sigma_ij > 0` | $P(x < U) = \Phi\big((U-\theta_{ij})/\sigma_{ij}\big)$, and the lower-limit and interval analogues |
| exact, censored | limit and `sigma == 0` | $\theta_{ij}$ sampled as a latent parameter constrained to the censoring interval (data augmentation) |

Because the treatment is chosen per entry, a data set can freely mix variables with
and without uncertainties, points with and without uncertainties within a variable,
point-dependent (heteroscedastic) uncertainties, missing entries, and arbitrary
censoring: upper limits, lower limits or intervals, with different limits for every
point and every variable.

The optional inputs `detection_limit` and `saturation_limit` (the thresholds beyond
which a measurement of an entry would have been reported as a limit) are not part of
the model. With a known limit for every censored entry, the likelihood of censored
data is the product of the densities of the measurements and of the probabilities
that the censored entries lie beyond their limits, which is the table above; the
thresholds of the measured entries do not enter it. They are used only to simulate
replicated data sets for
[posterior predictive checks](usage.md#detection-limits).

The last row of the table means that a limit without an uncertainty constrains the
true value itself. That is the right model for a limit on the true value, and the
wrong one for a limit that was set on a noisy measurement, whose true value may lie
on either side of the limit; such an entry needs its uncertainty (the row above).
The data do not say which case applies, so pybaycor warns when a variable has
uncertainties for some entries and limits without one, until the limits are given
their uncertainty or declared with `limits_apply_to_true_value=True`
([#42](https://github.com/pscicluna/pybaycor/issues/42)). The argument is a
statement about the data and does not change the model.

Asymmetric uncertainties are read as a quoted value is. For $x^{+\sigma^+}_{-\sigma^-}$,
for example $10^{+3}_{-1}$, the true value plausibly lies between about $x - \sigma^-$
and $x + \sigma^+$: as a function of $\theta$ the likelihood is a Normal with scale
$\sigma^-$ for $\theta < x$ and $\sigma^+$ for $\theta > x$. Written as a distribution
of the measurement given the true value, the sides swap: the measurement scatters below
$\theta$ with scale $\sigma^+$ and above it with scale $\sigma^-$,

$$
p(x \mid \theta) = \frac{2}{\sigma^- + \sigma^+}\,
\phi\!\left(\frac{x - \theta}{s}\right), \qquad
s = \begin{cases}\sigma^+ & x < \theta \\ \sigma^- & x \ge \theta.\end{cases}
$$

As a function of $\theta$ the piecewise form is continuous and so is its first
derivative, but the second derivative of its logarithm jumps at $\theta = x$, from
$-1/(\sigma^-)^2$ to $-1/(\sigma^+)^2$. The same distribution gives the probabilities
of censored entries with asymmetric uncertainties.

This reading is a convention: pybaycor takes the quoted value $x$ as the mode of the
likelihood in $\theta$, with $\sigma^-$ and $\sigma^+$ its widths below and above $x$.
Asymmetric uncertainties can also be meant the other way round, as the scatter of the
measurement about the true value ($\sigma^-$ for measurements that fall below
$\theta$, $\sigma^+$ for those above). If yours are of that kind, pass them swapped:
`sigma_lower=` the scatter above the true value and `sigma_upper=` the scatter below it.

Simulated data, in posterior predictive checks and in `null_pvalue()`, are drawn from
$p(x \mid \theta)$ as written above, so they are consistent with the model that was
fitted. In that distribution, as in any model that adds the noise to the true value,
the measurements are skewed the opposite way to the likelihood in $\theta$: for
$\sigma^+ > \sigma^-$ they scatter further below the true value than above it. Real
measurements whose errors are multiplicative (roughly lognormal), quoted in linear
units with the longer error bar upwards, are skewed towards high values instead, the
same way as their likelihood. For a measured entry the inference does not depend on this, because it uses the
likelihood only as a function of $\theta$. For a censored entry with asymmetric
uncertainties it does: the probability that the measurement falls beyond the limit
is computed from $p(x \mid \theta)$, so the direction of its skew enters the fit. A posterior predictive check of such a
variable can, however, show a difference in skewness between the input and the
replicated data that says nothing against the population model.

Exact and uncensored entries are compiled into the model as constants. The classical
case without uncertainties therefore has no per-point parameters, and the case where
every entry is uncertain reproduces the hierarchical model of Matzke et al. (2017).
Where some entries of a row are fixed and others are latent (uncertain or censored),
the joint density is evaluated through a `pm.Potential`; the latent parameters carry a proper pseudo-prior
that the potential cancels exactly, so prior-predictive sampling and SMC still work
(with one exception for SMC, noted under [inference](#inference)).

### Missing data and non-detections

A `NaN` without censoring bounds is treated as *missing at random*: whether the entry
is missing must not depend on its unobserved value. Its true value is then inferred
from the other variables of the same point through the joint model. A non-detection
is not missing at random, because it is missing *because* the value is small. Give it
an upper limit instead; leaving it as `NaN` can bias the correlation.

**Rows that are otherwise exact.** Split the true values of data point $i$ into the
observed entries $O$ and the missing entries $M$. If every observed entry is exact and
not censored, the missing entries can be integrated out of the model in closed form,
because the marginal distribution of a sub-vector of a multivariate Normal is the
multivariate Normal of the corresponding sub-vector of $\boldsymbol\mu$ and sub-matrix
of $\boldsymbol\Sigma$:

$$\boldsymbol x_{i,O} \sim \mathcal{MVN}(\boldsymbol\mu_O, \boldsymbol\Sigma_{OO}).$$

The same holds for the multivariate Student-t of `robust=True`, with the same $\nu$.
pybaycor then samples no parameter for these missing entries. The rows are
grouped by their pattern of missing entries, and each group is one observed variable
`obs_marginal_<pattern>` of the PyMC model (`1` for an observed variable, `0` for a
missing one; with three variables, `obs_marginal_101` holds the rows in which only the
second is missing). In data without uncertain or censored entries the complete rows
are one more such variable, `obs_marginal_11...1`. A row in which every variable is
missing contributes nothing.
Each of these variables has its own dimensions, `point_<pattern>` and
`feature_<pattern>`, whose coordinates are the indices of its rows in the data and the
names of its observed variables, so the observed data in the trace (and a pointwise
log-likelihood) can be mapped back to the data points.

The number of these variables is the number of distinct patterns, at most
$2^d - 1$ for $d$ variables, and each needs its own factorisation of a sub-matrix of
$\boldsymbol\Sigma$. The size of the model and the time to compile it therefore grow
with the number of patterns, not with the number of rows that share a pattern.
Measured on a CI machine, for the log-density and its gradient including the first
call:

| Patterns | Integrated out | Missing values sampled |
| --- | --- | --- |
| 3 | 7 s (4 variables), 12 s (8 variables) | 3 to 4 s |
| 7 | 13 s, 14 s | 4 s |
| 10 | 16 s, 21 s | 6 s |
| 20 | 38 s (8 variables) | 4 s |
| 50 | 158 s (8 variables; 165 to 267 s in five earlier runs) | 4 s |

These are single measurements, and a fit compiles more than these two functions, so
they show the scaling and not what `fit()` will take. Once compiled, both formulations
evaluate quickly (200 gradients of the 50-pattern model took 0.1 s).

For this reason `marginalise_missing="auto"`, the default, integrates the missing
entries out only when these rows have at most 10 distinct patterns (rows in which
nothing is observed are not counted), which keeps the compilation at about 20 s. With
more patterns it samples the missing values as latent parameters, as described under
"Other rows" below, and says so in a message. `marginalise_missing=True` integrates
out whatever the number of patterns, with a warning above 10, and `False` never does.
The choice changes the variables of the trace (`obs_marginal_*` or `theta_free`) but
not the posterior: methods that sample it exactly (NUTS, SMC) report the same `vals`
and other quantities either way, up to Monte Carlo error. A formulation with a
single term for all patterns, whose cost does not grow with their number, is planned
([#41](https://github.com/pscicluna/pybaycor/issues/41)).

Point estimates and variational approximations do depend on the choice.
`method="map"` maximises the posterior density over the parameters it is given: with
the missing values sampled, that is the joint density of
$(\boldsymbol\mu, \boldsymbol\Sigma, \nu)$ and the missing values, whose maximum
favours a smaller covariance (each row with missing entries contributes an extra
factor $|\mathbf C|^{-1/2}$, with $\mathbf C$ as below); with them integrated out, it
is the marginal density of the parameters alone. `"advi"`, `"fullrank_advi"` and
`"pathfinder"` likewise approximate posteriors over different sets of parameters.
With `"auto"`, a data set that gains an eleventh pattern therefore changes the numbers
these methods report, and the statistics of `null_pvalue(method="map")` with them;
pass `True` or `False` if they must not depend on the number of patterns.

The missing values are still reported in `vals` and by `inferred_values()`. After the
fit, each posterior draw of $(\boldsymbol\mu, \boldsymbol\Sigma, \nu)$ is completed
by one draw of $\boldsymbol x_{i,M}$ from its conditional distribution given
$\boldsymbol x_{i,O}$. With

$$\boldsymbol m = \boldsymbol\mu_M + \boldsymbol\Sigma_{MO} \boldsymbol\Sigma_{OO}^{-1}
(\boldsymbol x_{i,O} - \boldsymbol\mu_O), \qquad
\mathbf C = \boldsymbol\Sigma_{MM} - \boldsymbol\Sigma_{MO} \boldsymbol\Sigma_{OO}^{-1}
\boldsymbol\Sigma_{OM},$$

that distribution is $\mathcal{MVN}(\boldsymbol m, \mathbf C)$ for the Normal model.
For the Student-t model it is a multivariate Student-t with $\nu + |O|$ degrees of
freedom, location $\boldsymbol m$ and scale matrix
$\mathbf C\,(\nu + \delta)/(\nu + |O|)$, where
$\delta = (\boldsymbol x_{i,O} - \boldsymbol\mu_O)^{\mathsf T} \boldsymbol\Sigma_{OO}^{-1}
(\boldsymbol x_{i,O} - \boldsymbol\mu_O)$ is the squared Mahalanobis distance of the
observed entries: the missing part of an outlying row is more uncertain. These draws
have exactly the posterior distribution that sampling the missing values as
parameters gives, so the mean and standard deviation of `vals` keep their meaning.
The computation is done on the correlation matrix, in units of each draw's population
standard deviations, so that it does not lose precision when the variables are on
very different scales.

The integrated-out entries are not part of the PyMC model. The model records which
they are in the constant data `integrated_out` (dimensions `point` and `feature`; for
an integrated-out entry 1 in a Normal model and 2 in a robust one, 0 elsewhere), which
every sampler stores in the `constant_data` group of
the trace, and the variable `vals` of the model is `NaN` for them: a number there could
be mistaken for an inferred value. `pybaycor.impute_missing(idata)` fills them with the
draws above. It reads the mask, the observed entries (from `vals`) and the parameters
from the trace and needs nothing else, so it works for a copy of the model, for a model
changed with `pymc.do` or `pymc.observe`, and for a trace read from a file. The mask
is matched to `vals` by the labels of `point` and `feature`, and the second axis of
`cov` (`feature2`) is put in the order of the first, so a posterior group whose points
or variables were reordered on its own, or of which only some points were kept, is
filled in at the right entries and with the right covariances. A posterior that holds
only some of the *variables* cannot be filled in, because the conditional distribution
of a missing entry depends on every observed variable of its row: fill the trace
first and select afterwards. `impute_missing` raises an error in that case whenever
it can recognise it: with the mask or with the data and the `ModelInfo`, which say how
many variables there are, and without them when only one of the two axes of `cov` was
subset. A posterior without the mask in which both axes of `cov` were subset together
looks like a complete fit of fewer variables and is filled in as one, with other
(wrong) values, so pass the data and the `ModelInfo` for a trace that has lost its
`constant_data`. If only one of `feature` and `feature2` has labels, the two axes of
`cov` are paired by position, with a warning. An error is also raised when
the labels of the mask and of `vals` cannot be matched. If the trace lacks `cov` it is
rebuilt from `chol_stds` and `chol_corr`, and `nu` from `nu_minus_one`. Because the
mask records the kind of model, a robust trace from which both `nu` and
`nu_minus_one` were dropped is refused too, not filled in as if it were Normal, and
so is a `ModelInfo` passed with a trace of the other kind of model, and a mask that
records a Normal model next to a posterior that has `nu`.
The mask is a record: the model does not read it, and it should not be replaced with
`pymc.set_data`. A replaced mask is noticed when it no longer covers the entries of
`vals` that are `NaN` in every sample, and, after a fit, when it marks entries that
hold a value (those are observed values, which must not be replaced by draws). In
both cases the draws after the fit fail with a warning and nothing is overwritten;
`impute_missing` then needs the data and the `ModelInfo`. Their mask is matched to
`vals` by the labels of its coordinates, like the stored one, and followed only in
those two cases: where the stored mask leaves empty entries unmarked, or where it also
marks entries that hold the same value in every sample. Data and a stored mask that
disagree in any other way are refused (`ValueError`), since following either could
overwrite observed values or leave integrated-out ones empty. A mask with values other
than 0, 1 and 2 is refused.
`pybaycor.fit_model` (which `BayesianCorrelation.fit` uses) calls it after every fit of
a model that has the mask, whichever algorithm ran; a point estimate (`method="map"`)
gets the conditional mean $\boldsymbol m$. What the entries hold is recorded in the
attribute `integrated_out_values` of `vals`, which survives writing the trace to a
NetCDF file:

| Value | The integrated-out entries of `vals` |
| --- | --- |
| `"conditional_draw"` | one draw per posterior sample |
| `"conditional_mean"` | the conditional mean (point estimates, and `impute_missing(draw=False)`) |
| `"not_imputed"` | `NaN`: the fit was made with `impute=False` |
| `"failed"` | `NaN`: the draws were attempted after the fit and failed (a warning said why) |
| no attribute | `NaN` if the trace has the mask (it was sampled with PyMC directly, which cannot mark it; read like `"not_imputed"`); sampled values otherwise |

`impute_missing` fills a trace in which integrated-out entries are still `NaN`,
whatever its state, including a filled and an unfilled trace put together, whose
empty samples are drawn while the draws it already holds are kept (also
without `constant_data`: the entries are then `NaN` in some samples only, are filled
in those samples only, and the warning of that fallback says so). One that has a value for every integrated-out entry in every
sample it leaves unchanged, with a message, unless it is called with `force=True`; so
a second call does not silently replace the draws, and sampled values (a trace of
pybaycor 0.3 passed together with the data and the `ModelInfo` of a model that
integrates the entries out) are not overwritten either. A result that is not finite,
because a posterior sample has a non-finite mean or covariance, is an error and is
not stored.

Only a model that is sampled by calling PyMC directly (`pymc.sample`), or fitted with
`fit_model(..., impute=False)`, is left with the `NaN`: `plot_data`,
`inferred_values()` and `data_summary()` then draw the values themselves and warn, and
`pybaycor.impute_missing(idata)` stores them. The three use one random stream that is
fixed for the trace (its seed contains a checksum of the posterior draws of `mu`), so
they show the same draws for one trace, whatever the seed of the plot, and unrelated
noise for two different traces, whatever the order of `chain` and `draw` in them. A
trace with a single sample (`method="map"` with `impute=False`) gets the conditional
means, not one random draw, as `fit_model` would have stored. A trace that was filled
with conditional means on purpose (`impute_missing(idata, draw=False)`) is read as it
is, without a warning: its missing values then have no posterior spread, and the
standard deviation that `inferred_values()` returns for them is zero. If the draws cannot be made after a
fit, because the trace lacks what they need (`var_names` left `mu` out, say, or `vals`
has other dimensions than expected) or because of a numerical failure, the fit is
returned with a warning and the entries stay `NaN`. A trace in which the missing values
were sampled, such as one made with pybaycor 0.3, has neither the mask nor `NaN` and is
read as it is.

`method="pathfinder"` works with integrated-out entries and is tested in the
project's CI with `pymc-extras` 0.15. When no value of the model is latent, `vals`
depends on no parameter, and the vectorised post-processing of `pymc-extras` cannot
put such a variable into the trace (it fails with `ValueError: In variable vals,
there are more dims (4) given than existing ones (2)`); `fit_model` therefore asks
Pathfinder to transform its draws one at a time for such a model
(`vectorize_postprocessing=False`, which a caller can override), with the same
result. The same holds for any quantity of the model that depends on no parameter:
the correlation matrix of a model built with `independent=True` (the identity; this
is the null model of `null_pvalue()`), and quantities whose inputs were fixed with
`pymc.observe` or `pymc.do`. The two formulations differ in what Pathfinder approximates. A missing value
that is sampled is one more parameter of the approximation, which tends to be too
narrow for it: for one missing entry in 100 points with a correlation of 0.8, its
posterior standard deviation came out at 0.38 where the exact value is 0.60. A
missing value that is integrated out is not approximated: each of Pathfinder's draws
of the parameters gets an exact draw from the conditional distribution, so its spread
is the conditional one (the CI test requires it to be within 0.75 to 1.3 of the
residual standard deviation, against 0.3 to 1.3 for the sampled value), and only the
uncertainty of the parameters themselves is approximate.

**Other rows.** If a row also contains an uncertain or censored entry, its true values
are latent parameters anyway, and its missing entries are sampled with them. The same
holds for a data set without any exact entry, which keeps the classic hierarchical
structure (`theta_z`) for all its rows.
`marginalise_missing=False` samples every missing entry as a latent value, as pybaycor
0.3 did, and so does the default when there are more than 10 patterns. The posterior is
the same either way; integrating out leaves fewer parameters to sample.
`ModelInfo.marginalise_missing` (`bc.info.marginalise_missing`) records which
formulation a model uses and `ModelInfo.n_patterns` the number of patterns counted.

### Measurement uncertainties

* Measurement uncertainties are point-dependent by construction: `sigma` has shape
  `(n_points, n_dim)`, and a scalar or `(n_dim,)` input is broadcast.
* `error_scale=True` adds a per-variable multiplicative factor $f_j$ on the quoted
  uncertainties ($\sigma_{ij} \to f_j \sigma_{ij}$) with a log-normal prior, to absorb
  error bars that are globally under- or over-estimated. It is identifiable only when
  the quoted uncertainties vary from point to point.
* An additive per-variable "intrinsic scatter" term is not offered: in a pure
  correlation model it is exactly degenerate with the diagonal of $\boldsymbol\Sigma$.
  Scatter that depends on a covariate (a location-scale model) asks a different
  question and is planned as a separate extension
  ([#8](https://github.com/pscicluna/pybaycor/issues/8)).

## Standardisation and priors

The data are standardised internally (per-variable robust location and scale, from
the observed, uncensored values). The model is fitted in standardised units with
scale-free, weakly informative priors, $\mu_j \sim \mathcal N(0, 5)$ and
$s_j \sim \mathrm{HalfCauchy}(2.5)$, and the reported quantities (`mu`, `chol_stds`,
`cov`, `vals`) are transformed back to the units of the data. Correlations are
invariant under this transformation. `standardize=False` with a `priors` dictionary
fits in raw units instead.

Under an $\mathrm{LKJ}(\eta)$ prior on an $n \times n$ correlation matrix, each
coefficient has the marginal prior $(\rho + 1)/2 \sim \mathrm{Beta}(a, a)$ with
$a = \eta - 1 + n/2$ (Lewandowski, Kurowicka & Joe 2009). The prior on a single
coefficient therefore narrows around zero as variables are added, even at fixed
$\eta$. This matters for the Bayes factor below.

## Inference

`fit()` exposes several algorithms through its `method` and `nuts_sampler` arguments:

| `method` | Back-end | Notes |
| --- | --- | --- |
| `"nuts"` (default) | `nuts_sampler="pymc"`, `"nutpie"`, `"numpyro"`, `"blackjax"` | `nutpie` is the default when installed; `numpyro` runs through JAX on CPU, GPU or TPU; `blackjax` is experimental ([#13](https://github.com/pscicluna/pybaycor/issues/13)) |
| `"advi"`, `"fullrank_advi"` | PyMC variational inference | fast approximations; mean-field ADVI under-estimates correlations |
| `"smc"` | sequential Monte Carlo | useful for multimodal posteriors; fails for the Normal model on data that mix exact and uncertain entries ([#40](https://github.com/pscicluna/pybaycor/issues/40)): use `robust=True` or NUTS there |
| `"pathfinder"` | `pymc-extras` | fast quasi-Newton variational approximation; needs the `extras` extra |
| `"map"` | optimisation | point estimate for quick checks |

## Is a correlation significant?

pybaycor offers four measures. They answer different questions:

| Measure | Question | Cost | Depends on |
| --- | --- | --- | --- |
| `prob_positive` | Is the sign of the correlation established? | none | the posterior only |
| `prob_outside_rope` | Is the correlation large enough to matter? | none | the posterior and a threshold you choose |
| `bf10` | Do the data favour a correlation over exactly none? | none | the posterior, and directly on the prior; only a lower bound (`bf10_lower`) when zero is far in the tail |
| `null_pvalue()` | How often would uncorrelated data look like this? | `n_sim` fits | the fitted null model |

The first two are read directly from the posterior draws and are stable. They are the
ones to quote when the question is whether a correlation exists and how large it is.
The Bayes factor answers a sharper question, at the price of a direct dependence on
the prior.

### Posterior probability of the sign

`prob_positive` in `correlation_summary()` is $P(\rho > 0 \mid \text{data})$. A value
near 0 or 1 means that the sign of the correlation is well established. It does not
compare against the hypothesis of *no* correlation: a point value $\rho = 0$ has zero
posterior probability under a continuous prior. The larger of the value and its
complement is known as the probability of direction (Makowski et al. 2019).

### Posterior probability of a correlation that matters

A correlation of exactly zero is rarely a physical possibility; the practical question
is usually whether the correlation is large enough to matter. Choose the smallest
size $\delta$ that would, and ask for the posterior probability that the correlation
exceeds it in either direction,

$$P(|\rho| > \delta \mid \text{data}),$$

with `correlation_summary(rope=delta)` (column `prob_outside_rope`) or
`prob_outside_rope(i, j, rope=delta)`. The interval $[-\delta, \delta]$ is known as a
region of practical equivalence, or ROPE (Kruschke 2018). The probability is the
fraction of posterior draws outside it, a draw exactly at $\pm\delta$ counting as
inside: there is no density to estimate and no second model to fit, and it is as well
determined as any other posterior probability. Kruschke's own decision rule compares
the ROPE with a 95 per cent highest-density interval; the fraction of the whole
posterior, used here, is the form described by Makowski et al. (2019), who report
its complement (the share *inside* the region). `rope` is the half-width $\delta$ of
a region centred on `ref_val`; ArviZ's plotting functions take their `rope` argument
as a pair `(low, high)` instead.

* **The threshold is yours to choose and to state.** There is no default. What counts
  as a negligible correlation depends on the field and on the use the result is put
  to; a value such as 0.05 or 0.1 that is conventional in one field carries no
  authority in another. A result reads "P(|ρ| > 0.1) = 0.97".
* **It can support the absence of a correlation.** A value near zero says that the
  correlation is very probably smaller than $\delta$, which a wide posterior cannot
  give.
* **It depends on the prior only as the posterior does.** With informative data the
  choice of `eta` hardly changes it, in contrast to the Bayes factor below.
* **It is not a comparison of models.** It measures the size of the correlation under
  the one model that was fitted.

### Bayes factor

The Bayes factor compares two models: $H_1$, in which $\rho$ is free with its LKJ
prior, and $H_0$, the same model with $\rho = 0$. It is the ratio of the probabilities
that the two models assigned to the data, their marginal likelihoods:

$$\mathrm{BF}_{10} = \frac{p(\text{data} \mid H_1)}{p(\text{data} \mid H_0)},
\qquad
\frac{P(H_1 \mid \text{data})}{P(H_0 \mid \text{data})}
= \mathrm{BF}_{10} \, \frac{P(H_1)}{P(H_0)}.$$

Values above 1 favour a correlation; values below 1 favour $\rho = 0$, so, unlike a
p-value, a Bayes factor can provide evidence *for* the null.

Evaluating the two marginal likelihoods directly would need a dedicated and expensive
computation for each model. pybaycor avoids this with the **Savage-Dickey density
ratio** (Dickey 1971; Wagenmakers et al. 2010), which applies because $H_0$ is
*nested* in $H_1$: it is $H_1$ with $\rho$ fixed at zero. Writing $\psi$ for all the
other parameters, the marginal likelihood of $H_0$ is

$$p(\text{data} \mid H_0) = \int p(\text{data} \mid \rho = 0, \psi)\, p(\psi \mid H_0)\, \mathrm d\psi
= p(\text{data} \mid \rho = 0, H_1),$$

where the second equality holds when the prior on $\psi$ under $H_0$ is the prior
under $H_1$ conditioned on $\rho = 0$. Bayes' theorem for $\rho$ within $H_1$ gives

$$p(\text{data} \mid \rho = 0, H_1)
= \frac{p(\rho = 0 \mid \text{data}, H_1)\; p(\text{data} \mid H_1)}{p(\rho = 0 \mid H_1)},$$

and dividing $p(\text{data} \mid H_1)$ by this leaves

$$\mathrm{BF}_{10} = \frac{p(\rho = 0 \mid H_1)}{p(\rho = 0 \mid \text{data}, H_1)},$$

the prior density at zero divided by the posterior density at zero. This is the same
Bayes factor, not an approximation to it: if the data make $\rho = 0$ ten times less
plausible than it was beforehand, they favour $H_1$ by a factor of ten. It needs only
the fit of $H_1$.

In practice:

* **The null model.** The $H_0$ being tested is defined by the conditioning above:
  one coefficient is zero and every other parameter, including the other correlations,
  keeps the prior it has under $H_1$ given $\rho = 0$.
* **Numerical noise, and lower bounds.** The prior density is exact (the Beta marginal
  above). The posterior density at zero has to be estimated from the posterior draws,
  and few of them fall near zero when it is far in the tail, which is exactly where
  $\mathrm{BF}_{10}$ is large. pybaycor works on the Fisher scale
  $z = \operatorname{atanh}\rho$, on which the posterior is unbounded and closer to
  Normal, and converts the density back with the Jacobian $1/(1-\rho^2)$, so the
  quantity is unchanged. What it reports depends on how many draws lie around zero:
  * **An estimate**, in the column `bf10`, where the equivalent of ten independent
    draws lie within a kernel width of zero (five to ten for chains of fewer than 400
    effective draws). It is a Gaussian kernel density estimate of $z$. With 4000
    independent draws this covers a null value out to just short of three standard
    deviations. With zero in the body of the posterior it is good to a few per cent.
    Towards the limit it is biased towards a *smaller* Bayes factor, because the
    samples that still give an estimate there are the ones that happen to hold more
    draws near zero. The bias has no fixed size: it grows as the share of samples
    that still give an estimate falls. For a Normal posterior of $z$ and 4000 draws
    it was 0.04 dex with zero 2.8 standard deviations out (where 99 per cent of
    samples give an estimate), 0.07 dex at 2.9 (82 per cent), 0.14 dex at 3.0 (44 per
    cent) and 0.24 dex at 3.1 (10 per cent). For 400 draws it was 0.05 dex at 2.0
    standard deviations (98 per cent), 0.15 dex at 2.3 (48 per cent) and 0.29 dex at
    2.5 (6 per cent), and for 20 draws 0.19 dex at 1.5 (25 per cent).
  * **A lower bound**, in the column `bf10_lower`, where fewer do. The draws then
    cannot say what the density at zero is, only that it is small, and `bf10` is
    `nan`. `bf10_lower` is the largest value the draws support: the density is taken
    to be no higher at zero than its average over the stretch from zero to the tenth
    nearest (effective) draw on one side, and that average is bounded by the share of
    draws in the stretch, at the upper 97.5 per cent confidence limit. Read it as "at
    least this".

  The two columns are never both filled in: a row has an estimate or a bound, and the
  other is `nan`. They are separate because they are different quantities. Just
  beyond the limit the bound is about half the estimate just before it, so in a
  single column a Bayes factor would appear to fall as the evidence grows.
  `bayes_factor(details=True)` returns both, as `bf10` and `bf10_lower`. Without
  `details` it returns a single number: the estimate, or the bound where there is no
  estimate, with a `BayesFactorWarning` that says it is a bound. A single number is
  mostly compared with a threshold, and a threshold that the bound passes is passed
  by the Bayes factor. It is still not an estimate: do not rank correlations by it
  or quote it without "at least".

  The bound makes one assumption: that the density at zero is no higher than its
  average over that stretch. That holds where the density rises or stays level from
  zero towards the draws: in a tail, and in the gap between two modes. On a density
  that is level next to zero, the worst case that satisfies the assumption, the true
  Bayes factor was below the bound in 0.3 to 1.7 per cent of 2000 samples (2.5 per
  cent for the stretch alone, as its confidence level says; the second limit
  described below lowers the rate). In tests on distributions with a known density (Normal,
  Student-t, skewed and two-mode shapes, exact posteriors of a correlation, and
  autocorrelated chains given their effective sample size) the true Bayes factor was
  never below it. A second mode does not break it, whichever side of zero it is on,
  but makes it less informative: a null value in the gap between two modes gets a
  bound that only says the gap is empty.

  The assumption fails where zero sits on a peak of its own that is narrower than
  the stretch: a small second mode at zero. To guard against that, when draws lie
  within reach of the kernel at zero the bound on the density is never smaller than
  those draws allow: the kernel estimate there, raised to the upper 97.5 per cent
  limit for the number of draws $n$ it rests on (the Gamma quantile of shape $n+1$,
  the exact limit for a count in a fixed window). What this covers depends on the
  width of the peak compared with the kernel, whose bandwidth is the spread of the
  draws times $N^{-1/5}$ (0.019 in $z$ for 4000 draws of a posterior with a standard
  deviation of 0.1):
  * **a peak at least as wide as the kernel that holds draws is covered.** With 0.1
    to 0.2 per cent of 4000 draws (4 to 8 of them) in a mode at zero as wide as the
    kernel, the bound was wrong in 3 to 5 per cent of samples, and in 0.5 per cent
    for a mode two and a half times as wide (without the guard: in 94 to 100 per
    cent). The rate rises again, to 10 per cent at 0.3 per cent of the draws, as the
    mode comes to hold nearly enough draws for an estimate, and to 16 per cent at
    0.05 per cent of the draws, where one sample in seven holds no draw of the mode;
  * **a peak narrower than the kernel is not**, even when it holds draws, because the
    kernel smooths it down: with a mode half as wide as the kernel the bound was
    wrong in 70 per cent of samples, and for a quarter of the width in all of them,
    by 0.3 dex in the median. Posteriors of a correlation do not have such features,
    but the bound cannot rule them out;
  * **a peak that holds no draws cannot be seen at all.**

  The same guard covers a sample with so few effective draws (below 30 or so) that
  no estimate is possible even at the mode of the posterior; `bayes_factor()` and
  `correlation_summary()` warn in that case.

  The bound is only as good as the count of draws. `correlation_summary()` and
  `BayesianCorrelation.bayes_factor()` use the effective sample size (the smaller of
  ArviZ's bulk and tail values), so autocorrelated chains give a weaker bound. The
  function `bayes_factor()` takes it as `ess=`. **Without it the draws are counted
  as independent, and for autocorrelated draws the bound is then not guaranteed**:
  for a single chain with autocorrelation 0.95 the values given as bounds two
  standard deviations out were wrong in most samples.

  The price is that a bound is limited by the number of draws, not by the data. It
  is about the prior density times $N d / 17$, where $N$ is the number of effective
  draws and $d$ the distance in $z$ from zero to the tenth nearest of them. For
  4000 independent draws, two variables and the default prior, the median bound was
  9 with zero three standard deviations out, 31 at four, 58 at five, 84 at six and
  137 at eight, however strong the evidence. A posterior six standard deviations
  from zero, for which the Bayes factor is of order $10^7$, is reported as "at least
  80" or so.
  More draws raise it roughly in proportion.

  **The extrapolated value.** The column `log10_bf10_extrapolated` of
  `correlation_summary()`, and
  `bayes_factor(details=True).log10_bf10_extrapolated`, give a point value for every
  pair, as a base-10 logarithm: the value itself overflows a floating-point number
  once zero is some 38 standard deviations from the draws, and the logarithm is what
  one ranks by. Where `bf10` is an estimate it is $\log_{10}$ of the same number.
  Where there is only a bound it continues the distribution of $z$ beyond its draws
  with a Normal tail, fitted to two quantiles on the side facing zero and blended
  with the kernel estimate where a few draws exist. The estimate or the bound is the
  number to quote; the extrapolated value is for putting strong correlations in
  order. It is an order of magnitude at best:
  * for $z$ that really is Normal it is unbiased, with a scatter at 4000 draws of
    0.2 dex at four standard deviations and 0.5 dex at six. With fewer draws the
    scatter is much larger: 0.6 dex at four and 1.4 dex at six standard deviations
    with 400 draws, and 0.7 to 1.2 dex for exact posteriors of a correlation with
    400 to 1000 draws;
  * **for posteriors of a correlation it overstates the evidence**, because their
    tail towards zero is heavier than Normal. Against the exact posterior for
    bivariate Normal data, with 4000 draws, it was too high by 0.1 to 0.3 dex with
    zero about four standard deviations out, 0.5 to 1 dex at five to six and a half,
    2 dex at seven and a half, 4.7 dex at nine and 9 dex at sixteen, and the error
    grows without limit beyond. The distance here is the mean of the posterior of
    $z$ over its standard deviation. In standard deviations of $\rho$ itself the same
    posteriors are 5 to 40 from zero, because the posterior of $\rho$ narrows as it
    approaches 1;
  * for Student-t tails and mixtures of scales with a few draws near zero it was
    too high by a factor of up to five, with a scatter of up to 0.9 dex. With few
    draws it is worse: for a Student-t with three degrees of freedom and zero at
    eight scales it was too high by 3 dex with 400 draws, 1 dex with 1000 and 0.2
    dex with 4000. Far beyond the draws of such a tail (zero at 12 to 15 scales) it
    was too high by ten orders of magnitude;
  * for a posterior pressed against $\pm 1$, with a long tail towards zero, it errs
    the other way, and was too *low* by two orders of magnitude in one test;
  * it never claims less than the bound and needs 400 draws: the column has a step
    between 399 and 400 draws. It is not fitted when more than a small share of draws
    lie beyond zero (as with a second mode there). It is `nan` when nothing can be
    fitted and no draw is near zero, which for a heavy tail happened in one sample in
    seven.

  Comparing chains does not reveal these errors. Chains that agree on an
  extrapolated value share the assumed shape of the tail, so their agreement measures
  its noise and not its bias.

  With the default method, no column holds `inf`: `bf10` is a finite estimate or
  `nan`, `bf10_lower` is finite, and the extrapolated value is a logarithm.

  **Selecting and sorting.** Because `bf10` is `nan` for every strongly detected
  correlation, `tab[tab.bf10 > 10]` leaves those pairs out and sorting on `bf10` puts
  them last. Select with `(tab.bf10 > 10) | (tab.bf10_lower > 10)` and sort on
  `log10_bf10_extrapolated`.

  **Warnings.** Both functions raise `pybaycor.BayesFactorWarning`, a `UserWarning`,
  so it can be filtered by class.
  `bayes_factor(method="kde")` and `correlation_summary(bf_method="kde")` give the
  estimator of pybaycor 0.3, a kernel density estimate on $\rho$ itself, which
  never gives a bound (`bf10_lower` is `nan`) and returns `inf` when its estimate of
  the density at zero is numerically zero. The two methods agree to a few
  per cent when zero is in the bulk of a posterior of moderate width. They differ by
  a factor of two or more for a wide posterior with the null value close to $\pm 1$,
  where the old estimate is biased by the boundary, and by orders of magnitude in the
  tail, where the old estimate is noise.
* **Dependence on the prior.** A Bayes factor compares the *priors'* predictions, so
  it changes with `eta` and with the number of variables, through the prior density
  at zero. A wider prior on $\rho$ gives more support to $\rho = 0$. State the prior
  when quoting a Bayes factor. No estimator removes this dependence; if it is
  unwelcome, quote the probabilities above.

### Parametric-bootstrap p-value

`null_pvalue()` gives a frequentist-style check in which the prior density at zero
does not appear explicitly. The model is refitted with *all* correlations fixed at
zero (independent variables), synthetic data sets with the same size, uncertainties,
censoring and missing pattern are drawn from that fit, and each is refitted with the
full model. With $k$ of the $n_\mathrm{sim}$ simulated data sets giving a posterior
mean (or median) of $|\rho|$ at least as large as the observed one, the p-value is
$(k + 1)/(n_\mathrm{sim} + 1)$. It costs `n_sim` complete fits.

Each synthetic data set is drawn from one draw of the null posterior, with the
measurement noise of that draw: the quoted uncertainties, multiplied by the
error-scale factors where the model infers them. The test is conditional on the
censoring pattern. Every synthetic data set keeps the censored entries of the input
with their limits, and its measured entries stay measurements whatever their simulated
values; `detection_limit=` and `saturation_limit=` are not used. This keeps the model
structure fixed, so that one compiled model serves all the fits. The p-value thus
says how unusual the observed correlation is among data sets that are censored in the
same entries. The effect of this on heavily censored data has not been measured.

Two points to keep in mind when comparing it with the Bayes factor:

* **A different null for more than two variables.** The Bayes factor tests one
  coefficient against zero and leaves the other correlations free. The p-value tests
  the chosen pair against a null in which no variables are correlated at all. For two
  variables the two nulls coincide.
* **The priors still matter.** The test statistic is a posterior summary, so it
  depends on the priors of the full model, although much less directly than the Bayes
  factor does.

## References

* Dickey J. M. 1971, Ann. Math. Statist., 42, 204
* Kruschke J. K. 2018, Adv. Methods Pract. Psychol. Sci., 1, 270
* Lewandowski D., Kurowicka D. & Joe H. 2009, J. Multivariate Anal., 100, 1989
* Makowski D., Ben-Shachar M. S., Chen S. H. A. & Lüdecke D. 2019, Front. Psychol., 10, 2767
* Matzke D. et al. 2017, Collabra: Psychology, 3, 25
* Wagenmakers E.-J. et al. 2010, Cognitive Psychology, 60, 158
