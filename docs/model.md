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
$\theta_{ij} = x_{ij}$, so it adds no parameter.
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
| missing (at random) | `NaN` in the data without censoring bounds | latent true value inferred from the joint model; non-detections must instead be marked as censored |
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
Where some entries of a row are fixed and others are latent, the joint density is
evaluated through a `pm.Potential`; the latent parameters carry a proper pseudo-prior
that the potential cancels exactly, so prior-predictive sampling and SMC still work.

### Missing data and non-detections

A `NaN` without censoring bounds is treated as *missing at random*: whether the entry
is missing must not depend on its unobserved value. Its true value is then inferred
from the other variables of the same point through the joint model. A non-detection
is not missing at random, because it is missing *because* the value is small. Give it
an upper limit instead; leaving it as `NaN` can bias the correlation.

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
| `"smc"` | sequential Monte Carlo | useful for multimodal posteriors |
| `"pathfinder"` | `pymc-extras` | fast quasi-Newton variational approximation; needs the `extras` extra |
| `"map"` | optimisation | point estimate for quick checks |

## Is a correlation significant?

pybaycor offers three measures. They answer different questions.

### Posterior probability of the sign

`prob_positive` in `correlation_summary()` is $P(\rho > 0 \mid \text{data})$. A value
near 0 or 1 means that the sign of the correlation is well established. It does not
compare against the hypothesis of *no* correlation: a point value $\rho = 0$ has zero
posterior probability under a continuous prior.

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
* **Numerical noise.** The prior density is exact (the Beta marginal above). The
  posterior density at zero is a Gaussian kernel density estimate from the posterior
  samples. It is accurate when zero lies in the bulk of the posterior and becomes
  noisy when zero is far in the tail, where few samples fall; this is exactly where
  $\mathrm{BF}_{10}$ is large. Report large values to one significant figure, and
  treat anything beyond about 100 simply as decisive. More draws help. A value of
  `inf` means that the estimated posterior density at zero is numerically zero.
* **Dependence on the prior.** A Bayes factor compares the *priors'* predictions, so
  it changes with `eta` and with the number of variables, through the prior density
  at zero. A wider prior on $\rho$ gives more support to $\rho = 0$. State the prior
  when quoting a Bayes factor.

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
* Lewandowski D., Kurowicka D. & Joe H. 2009, J. Multivariate Anal., 100, 1989
* Matzke D. et al. 2017, Collabra: Psychology, 3, 25
* Wagenmakers E.-J. et al. 2010, Cognitive Psychology, 60, 158
