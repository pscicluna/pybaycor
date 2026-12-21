"""Posterior summaries of correlation coefficients.

Functions here operate on the ``posterior`` group of an :class:`xarray.DataTree` as
produced by :func:`~pybaycor.inference.fit_model`, extracting the correlation matrix
``chol_corr`` and summarising each off-diagonal element.
"""

from __future__ import annotations

import warnings
from itertools import combinations
from numbers import Real
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

__all__ = [
    "BayesFactorDetails",
    "bayes_factor",
    "correlation_samples",
    "correlation_summary",
    "lkj_marginal_density",
    "prob_outside_rope",
]

# The Fisher z estimate of a density is a kernel estimate where at least this many
# effective draws (weighted by the kernel) lie around the point: its relative error is
# then below about 0.27 (the variance of a Gaussian kernel estimate is 0.71 / n_local).
# Below it no estimate of the Bayes factor is given, only a lower bound. Samples of
# fewer than 40 times this many effective draws use proportionally fewer, down to
# ``_MIN_LOCAL_DRAWS_FLOOR``.
_MIN_LOCAL_DRAWS = 10.0
_MIN_LOCAL_DRAWS_FLOOR = 5.0
# The bound on the density is the upper limit of a one-sided interval of this level
# for the probability mass next to the point.
_BOUND_LEVEL = 0.975
# The Normal extrapolation into a tail is fitted to two quantiles of the sample on the
# side of the point: an outer one at a tail probability between 0.02 and 0.1 (at least
# ``_TAIL_OUTER_DRAWS`` draws beyond it) and this inner one. It needs at least
# ``_MIN_DRAWS_NORMAL_TAIL`` draws, because the quantiles of a smaller sample are too
# noisy, and at most the fraction ``_TAIL_BEYOND`` of the outer tail probability may lie
# beyond the point: more means that the point is not far into the tail, or that a
# second mode lies beyond it, which the outer quantile would then be drawn into.
_TAIL_OUTER_DRAWS = 20.0
_TAIL_INNER = 0.25
_TAIL_BEYOND = 0.1
_MIN_DRAWS_NORMAL_TAIL = 400


class BayesFactorDetails(NamedTuple):
    """Result of :func:`bayes_factor` with ``details=True``.

    At most one of ``bf10`` and ``bf10_lower`` is a number: the draws support either an
    estimate of the Bayes factor or a lower bound on it, and the other field is ``nan``.

    Attributes
    ----------
    bf10 : float
        The estimate of the Bayes factor. ``nan`` where too few draws lie around the
        null value for an estimate of the posterior density there.
    bf10_lower : float
        A lower bound on the Bayes factor where ``bf10`` is ``nan`` for that reason:
        read it as "at least". ``nan`` where ``bf10`` is an estimate, so that the two
        cannot be mistaken for each other, and always with ``method="kde"``.
    log10_bf10_extrapolated : float
        The base-10 logarithm of a point value: of ``bf10`` where that is an estimate,
        and otherwise of the value obtained by extrapolating the posterior of
        ``atanh(rho)`` into its tail with a Normal shape. The latter is an order of
        magnitude at best: for real posteriors of a correlation it overstates the
        evidence. Where no Normal can be fitted it comes from the kernel estimate if at
        least one draw lies around the null value, and is ``nan`` if none does.
    n_local : float
        The number of effective draws around the null value, weighted by the kernel
        (``nan`` with ``method="kde"``).
    """

    bf10: float
    bf10_lower: float
    log10_bf10_extrapolated: float
    n_local: float


def _posterior(idata: xr.DataTree | xr.Dataset) -> xr.Dataset:
    if isinstance(idata, xr.DataTree):
        return idata["posterior"].to_dataset()
    return idata


def correlation_samples(idata: xr.DataTree | xr.Dataset, i: int, j: int) -> np.ndarray:
    """Return the flattened posterior samples of the correlation between ``i`` and ``j``."""
    post = _posterior(idata)
    da = post["chol_corr"]
    sample_dims = [dd for dd in ("chain", "draw") if dd in da.dims]
    other = [dd for dd in da.dims if dd not in sample_dims]
    return da.isel({other[0]: i, other[1]: j}).stack(sample=sample_dims).to_numpy().ravel()


def _effective_draws(post: xr.Dataset, i: int, j: int) -> float | None:
    """Effective sample size of a correlation coefficient, or None if it is not defined.

    The smaller of ArviZ's bulk and tail effective sample sizes. It needs the chains
    of the posterior, so it is None without ``chain`` and ``draw`` dimensions, with
    too few draws, or for draws that do not vary.
    """
    import arviz as az

    da = post["chol_corr"]
    if not {"chain", "draw"} <= set(da.dims) or da.sizes["draw"] < 4:
        return None
    other = [dd for dd in da.dims if dd not in ("chain", "draw")]
    da = da.isel({other[0]: i, other[1]: j})
    try:
        ess = min(float(az.ess(da, method=m)) for m in ("bulk", "tail"))
    except (ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError):
        return None
    return ess if np.isfinite(ess) and ess > 0.0 else None


def lkj_marginal_density(r: Any, eta: float, n_dim: int) -> np.ndarray:
    """Prior density of a single correlation coefficient under an LKJ(``eta``) prior.

    For a ``n_dim`` x ``n_dim`` correlation matrix with an LKJ prior of shape ``eta``,
    each off-diagonal element has the marginal distribution
    ``(r + 1) / 2 ~ Beta(a, a)`` with ``a = eta - 1 + n_dim / 2`` (Lewandowski,
    Kurowicka & Joe 2009).

    Parameters
    ----------
    r : array_like
        Correlation values in ``(-1, 1)``.
    eta : float
        LKJ shape parameter.
    n_dim : int
        Dimension of the correlation matrix.

    Returns
    -------
    ndarray
        The prior density at each ``r``.

    Examples
    --------
    For a 2 x 2 matrix, ``eta = 1`` gives a uniform prior on ``(-1, 1)``, while larger
    ``eta`` favours values near zero:

    >>> from pybaycor.stats import lkj_marginal_density
    >>> lkj_marginal_density([-0.5, 0.0, 0.5], eta=1.0, n_dim=2)
    array([0.5, 0.5, 0.5])
    >>> lkj_marginal_density([-0.5, 0.0, 0.5], eta=2.0, n_dim=2)
    array([0.5625, 0.75  , 0.5625])
    """
    a = eta - 1.0 + n_dim / 2.0
    r = np.asarray(r, dtype=float)
    return 0.5 * sps.beta(a, a).pdf(0.5 * (r + 1.0))


def _check_samples(samples: Any) -> np.ndarray:
    samples = np.asarray(samples, dtype=float).ravel()
    if np.isnan(samples).any():
        raise ValueError("samples contain NaN")
    return samples


def _bandwidth(x: np.ndarray) -> float:
    """Scott's bandwidth with a robust scale, so that a few extreme draws do not widen it."""
    scale = float(np.std(x, ddof=1))
    q25, q75 = np.quantile(x, [0.25, 0.75])
    robust = float(q75 - q25) / 1.349
    if robust > 0.0:
        scale = min(scale, robust)
    return scale * x.size ** (-0.2)


def _kernel_density(x: np.ndarray, x0: float) -> tuple[float, float]:
    """Gaussian kernel density estimate at ``x0`` and the kernel-weighted draw count."""
    width = _bandwidth(x)
    if not width > 0.0:
        return float("nan"), float("nan")
    with np.errstate(under="ignore"):
        n_local = float(np.exp(-0.5 * ((x - x0) / width) ** 2).sum())
    return n_local / (x.size * width * np.sqrt(2.0 * np.pi)), n_local


def _density_bound(z: np.ndarray, z0: float, n_bound: float, efficiency: float) -> float:
    """Upper bound on the density at ``z0`` from the draws next to it.

    If the density at ``z0`` is no larger than its average over a stretch on one side of
    it, it is at most the probability mass of the stretch divided by its length. The
    stretch is the one that reaches the ``k``-th nearest draw on that side, with ``k``
    the number of draws that makes ``n_bound`` effective ones, and its mass is taken at
    the upper limit of a one-sided interval. When both sides hold ``k`` draws the larger
    of the two bounds is returned. Draws equal to ``z0`` count on both sides, at
    distance zero; if the stretch has no length the bound is infinite.
    """
    below = z0 - z[z <= z0]
    above = z[z >= z0] - z0
    k = int(np.ceil(n_bound / efficiency))
    k = max(min(k, max(below.size, above.size)), 1)
    n_eff = k * efficiency
    # A probability mass: at most 1, which a small sample can otherwise exceed.
    mass = min(float(sps.gamma.ppf(_BOUND_LEVEL, n_eff)) * (k / n_eff) / z.size, 1.0)
    length = min(float(np.partition(d, k - 1)[k - 1]) for d in (below, above) if d.size >= k)
    return mass / length if length > 0.0 else float("inf")


def _local_bound(dens: float, n_local: float) -> float:
    """Upper limit on the density from the kernel estimate ``dens`` and its draw count.

    The kernel estimate rests on ``n_local`` effective draws. Treated as a count, the
    upper limit of a one-sided interval for its expectation is larger by the factor
    returned here: 3.7 for one draw, 2.2 for four, 1.7 for ten. With no draws around the
    point there is nothing to limit, and the result is zero.
    """
    if not (dens > 0.0 and n_local > 1e-3):
        return 0.0
    return dens * float(sps.gamma.ppf(_BOUND_LEVEL, n_local)) / n_local


def _normal_tail_logpdf(z: np.ndarray, z0: float) -> float:
    """Log-density at ``z0`` of a Normal fitted to the tail of ``z`` on the side of ``z0``.

    The Normal is the one whose quantiles at two tail probabilities equal those of the
    sample. Only the side of the sample that faces ``z0`` is used, so that skewness or
    a second mode on the far side does not distort the extrapolation. Returns ``nan``
    when no such Normal can be fitted: with too few draws, or when more than a small
    share of the outer tail probability lies beyond ``z0`` (``z0`` is not far enough
    into the tail, or a second mode beyond it holds draws).
    """
    if z.size < _MIN_DRAWS_NORMAL_TAIL:
        return float("nan")
    if z0 > np.median(z):  # work in the lower tail
        z, z0 = -z, -z0
    p_outer = float(np.clip(_TAIL_OUTER_DRAWS / z.size, 0.02, 0.1))
    if float(np.mean(z <= z0)) > _TAIL_BEYOND * p_outer:
        return float("nan")
    q_outer, q_inner = np.quantile(z, [p_outer, _TAIL_INNER])
    a_outer, a_inner = sps.norm.ppf([p_outer, _TAIL_INNER])
    sd = float((q_inner - q_outer) / (a_inner - a_outer))
    if not sd > 0.0:
        return float("nan")
    return float(sps.norm(q_inner - a_inner * sd, sd).logpdf(z0))


def _draws_needed(n_eff: float) -> float:
    """Effective draws needed around a point for a kernel estimate of the density there."""
    return float(np.clip(n_eff / 40.0, _MIN_LOCAL_DRAWS_FLOOR, _MIN_LOCAL_DRAWS))


def _draws_at_mode(n_eff: float, n: int) -> float:
    """Effective draws around the mode of a Normal sample, weighted by the kernel.

    The kernel of width ``h = sd * n**-0.2`` holds the share ``h / sqrt(sd**2 + h**2)``
    of the draws at the mode.
    """
    h = float(n) ** -0.2
    return n_eff * h / float(np.sqrt(1.0 + h * h))


def _fisher_density(
    samples: np.ndarray, ref_val: float, ess: float | None = None
) -> tuple[float, float, float, float]:
    """Log-density of the correlation at ``ref_val``, estimated on the Fisher z scale.

    Returns the logarithms of the estimate of the density (``nan`` if too few draws lie
    around the point), of the upper bound on it (``nan`` if there is an estimate) and of
    the extrapolated density, and the effective number of draws around the point.
    """
    nan = float("nan")
    edge = 1.0 - 1e-15
    z = np.arctanh(np.clip(samples, -edge, edge))
    z0 = float(np.arctanh(ref_val))
    # d(atanh rho)/d(rho) = 1 / (1 - rho^2) turns the density of z into that of rho.
    log_jacobian = -float(np.log1p(-(ref_val**2)))
    dens, n_local = _kernel_density(z, z0)
    if not np.isfinite(dens):
        return nan, nan, nan, nan
    efficiency = 1.0 if ess is None else float(np.clip(ess / z.size, 1.0 / z.size, 1.0))
    n_eff = z.size * efficiency
    n_local *= efficiency
    n_needed = _draws_needed(n_eff)
    if n_local >= n_needed:
        log_dens = float(np.log(dens)) + log_jacobian
        return log_dens, nan, log_dens, n_local
    # Too few draws lie around the point for a kernel estimate, which there is mostly
    # noise. What the draws do support is an upper bound on the density: the one from
    # the draws on one side of the point, which assumes that the density has no peak
    # at the point, and never less than the draws around the point themselves allow,
    # which covers a peak that holds a few draws.
    bound = max(_density_bound(z, z0, n_needed, efficiency), _local_bound(dens, n_local))
    log_bound = float(np.log(bound)) if np.isfinite(bound) else float("inf")
    # The extrapolation: a Normal tail, blended with the kernel estimate in proportion
    # to the draws that are there, and never far below a kernel estimate that rests on
    # a few draws (a tail heavier than Normal): a factor exp(-2 / n_local) below it, which
    # is 0.14 for a single draw and 0.67 for five. Where no Normal can be fitted, the
    # kernel estimate stands in if it rests on at least one draw; otherwise there is
    # nothing to extrapolate from. All in logarithms: the Normal tail underflows a
    # float beyond some 38 standard deviations.
    log_kernel = float(np.log(dens)) if dens > 0.0 else -float("inf")
    log_ext = log_kernel if n_local >= 1.0 else nan
    log_normal = _normal_tail_logpdf(z, z0)
    if not np.isnan(log_normal):
        weight = n_local / n_needed
        log_ext = (1.0 - weight) * log_normal
        if weight > 0.0 and dens > 0.0:
            log_ext += weight * log_kernel
            log_ext = max(log_ext, log_kernel - 2.0 / n_local)
    if log_ext > log_bound:
        log_ext = log_bound
    return nan, log_bound + log_jacobian, log_ext + log_jacobian, n_local


def bayes_factor(
    samples: np.ndarray,
    *,
    eta: float,
    n_dim: int,
    ref_val: float = 0.0,
    method: str = "fisher",
    ess: float | None = None,
    details: bool = False,
) -> float | BayesFactorDetails:
    """Savage-Dickey Bayes factor ``BF10`` against ``rho = ref_val``.

    The Savage-Dickey density ratio compares the prior and posterior densities at the
    point null: ``BF01 = p(rho = ref | data) / p(rho = ref)``, so that ``BF10 = 1/BF01``.
    Values above 1 favour a non-zero correlation. The prior density is exact; the
    posterior density is estimated from the samples.

    Parameters
    ----------
    samples : ndarray
        Posterior samples of the correlation coefficient.
    eta, n_dim : float, int
        Hyper-parameters defining the LKJ prior (see :func:`lkj_marginal_density`).
    ref_val : float
        The null value, inside ``(-1, 1)``.
    method : {"fisher", "kde"}
        How the posterior density at ``ref_val`` is estimated.

        ``"fisher"`` (default) works on ``z = atanh(rho)``, whose posterior is not
        bounded and is closer to Normal. Where draws lie around the null value, the
        density of ``z`` is a Gaussian kernel density estimate, converted to the
        density of ``rho`` with the factor ``1 / (1 - ref_val**2)``, so the quantity
        estimated is the same as for ``"kde"``. Where fewer than 10 effective draws
        (weighted by the kernel; 5 to 10 in samples of fewer than 400 effective draws)
        lie around the null value, no estimate of the density is possible. The result
        is then ``nan``, and ``details=True`` gives a **lower bound** on the Bayes
        factor instead (see Notes).

        ``"kde"`` is a Gaussian kernel density estimate on the draws of ``rho``, the
        only estimator up to pybaycor 0.3. It loses accuracy when the posterior
        approaches ``±1``, and when the null value is in the tail it returns noise,
        typically an enormous or infinite value, without saying so.
    ess : float, optional
        Effective sample size of ``samples``, for draws that are autocorrelated
        (``"fisher"`` only): a positive number; values above ``samples.size`` count as
        ``samples.size``. The number of draws around the null value is scaled by
        ``ess / samples.size``. By default the draws are taken as independent. For
        draws from MCMC, pass it: without it too many draws are counted, an estimate
        can be given where only a bound is supported, and the lower bound is not
        guaranteed.
    details : bool
        Return a :class:`BayesFactorDetails` with the estimate, the lower bound, the
        logarithm of the extrapolated point value, and the number of effective draws
        around the null value.

    Returns
    -------
    float or BayesFactorDetails
        The estimate of ``BF10``. It is ``nan`` where the draws do not support an
        estimate: with fewer than 10 samples, samples that are all equal, or
        (``"fisher"``) too few draws around the null value. In the last case a
        ``UserWarning`` gives the lower bound, which the plain return value never is:
        a bound returned as a bare number would be read as an estimate. Use
        ``details=True`` to get the bound as ``bf10_lower``, without the warning.
        ``"kde"`` returns ``inf`` if its estimate of the posterior density is
        numerically zero; ``"fisher"`` does not return ``inf``.

    Raises
    ------
    ValueError
        If ``samples`` contain NaN, ``ref_val`` is outside ``(-1, 1)``, ``method``
        is unknown, or ``ess`` is not a positive finite number.

    Warns
    -----
    UserWarning
        If the plain return value is ``nan`` because only a lower bound is supported
        (not with ``details=True``); and if the sample holds so few effective draws
        that there would not be enough around any null value, even at the mode of the
        posterior.

    Notes
    -----
    **The lower bound.** A null value in the tail of the posterior has few or no draws
    around it. The draws then say only that the density there is small, not how small.
    If the posterior density at the null value is no larger than its average over the
    stretch from there to the ``k``-th nearest draw on one side, it is at most the
    probability mass of that stretch divided by its length. ``k`` is the number of
    draws that makes 10 effective ones (down to 5 in samples below 400 effective
    draws), and the mass is taken at the upper limit of a one-sided 97.5% interval.
    When ``k`` draws lie on both sides of the null value, the weaker of the two bounds
    is used. The bound on the density is also never smaller than the draws around the
    null value themselves allow: the kernel estimate there, raised to the upper limit
    of a one-sided 97.5% interval for the number of draws it rests on. The prior
    density divided by the bound on the density is ``bf10_lower``.

    The assumption holds where the density rises or stays level from the null value
    towards the draws: in a tail, or between two modes. It fails where the null value
    sits on a peak narrower than the stretch: a small second mode at the null value, or
    the main mode of a sample with so few effective draws that even there an estimate
    is not possible. A peak that holds a few draws is covered by the second limit; one
    that holds none cannot be seen at all. The bound also relies on ``ess`` for
    autocorrelated draws.

    The bound says how much evidence the draws can support, not how much there is. It
    is about ``prior density * N * d / 17``, with ``N`` the number of effective draws
    and ``d`` the distance in ``z`` from the null value to the tenth nearest effective
    draw: some tens for a few thousand draws, whatever the true Bayes factor. With more
    draws it rises, until draws reach the null value and an estimate takes its place.
    The lower bound just beyond that point is about half the estimates just before it:
    the two are different quantities, which is why they are reported separately.

    **Accuracy of the estimate.** With the null value in the body of the posterior the
    estimate is accurate to a few per cent. Just before the bound takes over it is
    biased towards a **smaller** Bayes factor, because the samples that still give an
    estimate there are the ones that happen to hold more draws near the null value: by
    0.1 to 0.4 dex with 400 to 4000 draws, and up to 0.6 dex with 10 to 100.

    **The extrapolated value** (``details=True``) continues the posterior of
    ``atanh(rho)`` into its tail with a Normal shape, fitted to two quantiles of the
    draws on the side of the null value. It is given as ``log10`` of the Bayes factor,
    which stays finite however far the null value is from the draws. It is accurate for
    a posterior that is Normal on that scale. The posterior of a real correlation
    decays more slowly towards zero than a Normal, so the extrapolation underestimates
    the density and **overstates the Bayes factor**: by about 0.2 dex with the null
    value 4 standard deviations out, an order of magnitude at 6, two at 7 and more
    beyond, with no upper limit. A posterior pressed against ``±1`` errs the
    other way. Its scatter between samples is 0.7 to 1.2 dex with 400 to 1000 draws.
    Quote it as an order of magnitude at best. It needs 400 draws, and is not fitted
    when more than a small share of the draws lie beyond the null value (a second mode
    there, or a null value that is not far into the tail). The kernel estimate stands
    in then if at least one draw lies around the null value; otherwise the extrapolated
    value is ``nan``. Chains that agree on an extrapolated value do not confirm it: its
    error is in the assumed shape, which they share.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import bayes_factor
    >>> rng = np.random.default_rng(0)
    >>> bayes_factor(rng.normal(0.25, 0.1, size=2000), eta=2.0, n_dim=2) > 2
    True
    >>> bayes_factor(rng.normal(0.0, 0.1, size=2000), eta=2.0, n_dim=2) < 1
    True

    With zero six standard deviations from the draws there is no estimate. 2000 draws
    show that the Bayes factor is at least about 30. The extrapolated value is far
    larger, and uncertain by orders of magnitude:

    >>> res = bayes_factor(rng.normal(0.6, 0.1, size=2000), eta=2.0, n_dim=2, details=True)
    >>> bool(np.isnan(res.bf10)), 10 < res.bf10_lower < 100, res.log10_bf10_extrapolated > 4
    (True, True, True)
    """
    if method not in ("fisher", "kde"):
        raise ValueError(f"method must be 'fisher' or 'kde', got {method!r}")
    ref_val = float(ref_val)
    if not -1.0 < ref_val < 1.0:
        raise ValueError(f"ref_val must lie inside (-1, 1), got {ref_val}")
    if ess is not None:
        if isinstance(ess, bool | np.bool_) or not isinstance(ess, Real):
            raise ValueError(f"ess must be a positive number or None, got {ess!r}")
        ess = float(ess)
        if not (np.isfinite(ess) and ess > 0.0):
            raise ValueError(f"ess must be a positive finite number or None, got {ess}")
    samples = _check_samples(samples)
    nan = float("nan")

    def result(
        bf10: float, lower: float = nan, log10_extra: float | None = None, n: float = nan
    ) -> float | BayesFactorDetails:
        if not details:
            if np.isnan(bf10) and not np.isnan(lower):
                warnings.warn(
                    f"Too few posterior draws lie around ref_val={ref_val:g} to estimate "
                    f"the Bayes factor; returning nan. The draws show that it is at least "
                    f"{lower:.3g}: call with details=True for this lower bound.",
                    UserWarning,
                    stacklevel=3,
                )
            return bf10
        if log10_extra is None:
            with np.errstate(divide="ignore"):
                log10_extra = float(np.log10(bf10)) if bf10 >= 0.0 else nan
        return BayesFactorDetails(float(bf10), float(lower), float(log10_extra), float(n))

    if samples.size < 10 or np.ptp(samples) == 0.0:
        return result(nan)
    prior = float(lkj_marginal_density(ref_val, eta, n_dim))

    if method == "kde":
        try:
            post = float(sps.gaussian_kde(samples).evaluate([ref_val])[0])
        except np.linalg.LinAlgError:  # degenerate posterior
            return result(nan)
        if not np.isfinite(post):
            return result(nan)
        return result(float(prior / post) if post > 0 else float("inf"))
    log_dens, log_bound, log_ext, n_local = _fisher_density(samples, ref_val, ess)
    if np.isnan(n_local):
        return result(nan)
    with np.errstate(divide="ignore"):
        log_prior = float(np.log(prior))
    log10_extra = (log_prior - log_ext) / float(np.log(10.0))
    if not np.isnan(log_dens):
        return result(float(np.exp(log_prior - log_dens)), nan, log10_extra, n_local)
    n_eff = samples.size if ess is None else min(ess, samples.size)
    if _draws_at_mode(n_eff, samples.size) < _draws_needed(n_eff):
        warnings.warn(
            f"The sample holds about {n_eff:.0f} effective draws, too few to estimate a "
            "Bayes factor for any null value, even at the mode of the posterior.",
            UserWarning,
            stacklevel=2,
        )
    return result(nan, float(np.exp(log_prior - log_bound)), log10_extra, n_local)


def _check_rope(rope: Any, ref_val: Any) -> tuple[float, float]:
    for name, value in (("rope", rope), ("ref_val", ref_val)):
        if isinstance(value, bool | np.bool_) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a number, got {value!r}")
    rope, ref_val = float(rope), float(ref_val)
    if not -1.0 <= ref_val <= 1.0:
        raise ValueError(f"ref_val must lie in [-1, 1], got {ref_val}")
    if not (np.isfinite(rope) and rope > 0.0):
        raise ValueError(f"rope must be a positive number, got {rope}")
    if rope >= 1.0 + abs(ref_val):
        raise ValueError(
            f"rope={rope} around ref_val={ref_val} holds every correlation in [-1, 1]; "
            "it must be smaller than 1 + |ref_val|"
        )
    return rope, ref_val


def prob_outside_rope(samples: np.ndarray, rope: float, *, ref_val: float = 0.0) -> float:
    """Posterior probability that a correlation differs from ``ref_val`` by more than ``rope``.

    ``P(|rho - ref_val| > rope | data)``, the fraction of the samples outside the
    closed interval ``[ref_val - rope, ref_val + rope]``, a "region of practical
    equivalence" (Kruschke 2018). It is one minus the share of the whole posterior
    inside that region (Makowski et al. 2019). It answers whether the
    correlation is large enough to matter, where ``rope`` is the smallest size that
    does: a choice that depends on the application and should be stated with the
    result. Unlike the Bayes factor it needs no density estimate, and the prior enters
    only through the posterior.

    Parameters
    ----------
    samples : ndarray
        Posterior samples of the correlation coefficient.
    rope : float
        Half-width of the interval: positive, and smaller than ``1 + |ref_val|``, beyond
        which the interval holds every possible correlation.
    ref_val : float
        Centre of the interval, in ``[-1, 1]``.

    Returns
    -------
    float
        The probability; ``nan`` for an empty sample.

    Raises
    ------
    ValueError
        If ``rope`` or ``ref_val`` is not a number in the range above, or ``samples``
        contain NaN.

    References
    ----------
    Kruschke, J. K. (2018), Advances in Methods and Practices in Psychological Science
    1, 270. Makowski, D., Ben-Shachar, M. S., Chen, S. H. A. & Lüdecke, D. (2019),
    Frontiers in Psychology 10, 2767.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import prob_outside_rope
    >>> prob_outside_rope(np.array([-0.3, 0.05, 0.2, 0.4]), 0.1)
    0.75
    """
    rope, ref_val = _check_rope(rope, ref_val)
    samples = _check_samples(samples)
    if samples.size == 0:
        return float("nan")
    return float(np.mean(np.abs(samples - ref_val) > rope))


def correlation_summary(
    idata: xr.DataTree | xr.Dataset,
    *,
    names: list[str] | None = None,
    eta: float = 2.0,
    ci_prob: float | None = None,
    ci_kind: str | None = None,
    ref_val: float = 0.0,
    rope: float | None = None,
    bf_method: str = "fisher",
) -> pd.DataFrame:
    """Tidy per-pair summary of the posterior correlation coefficients.

    Parameters
    ----------
    idata : xarray.DataTree or xarray.Dataset
        Posterior containing ``chol_corr``.
    names : list of str, optional
        Variable names (defaults to the coordinate values of the first non-sample dimension
        of ``chol_corr``, i.e. ``feature`` for pybaycor posteriors).
    eta : float
        LKJ shape used in the prior, needed for the Bayes factor.
    ci_prob : float, optional
        Probability mass of the credible interval. Defaults to ArviZ's
        ``rcParams["stats.ci_prob"]`` (0.89 in ArviZ 1), the same default that
        :func:`arviz.summary` uses, so both tables report the same interval.
    ci_kind : {"hdi", "eti"}, optional
        Highest-density or equal-tailed interval; defaults to
        ``rcParams["stats.ci_kind"]`` ("eti" in ArviZ 1).
    ref_val : float
        Null value for ``prob_positive``, the Bayes factor and the centre of ``rope``.
    rope : float, optional
        Half-width of a "region of practical equivalence" around ``ref_val``. When
        given, the table gains the column ``prob_outside_rope``, the posterior
        probability ``P(|rho - ref_val| > rope)`` (see :func:`prob_outside_rope`).
        There is no default: the smallest correlation that matters depends on the
        application.
    bf_method : {"fisher", "kde"}
        Estimator of the posterior density in the Bayes factor, the ``method`` of
        :func:`bayes_factor`.

    Returns
    -------
    pandas.DataFrame
        One row per pair ``(i, j)`` with ``i < j`` and columns ``mean``, ``median``,
        ``sd``, the interval bounds, ``prob_positive`` (``P(rho > ref_val)``; a value
        near 0 or 1 means the sign is well determined), ``prob_outside_rope`` if
        ``rope`` is given, ``bf10``, ``bf10_lower``, ``log10_bf10_extrapolated`` and
        the raw indices ``i``, ``j``.

        ``bf10`` is the Savage-Dickey Bayes factor for ``rho != ref_val`` where the
        draws support an estimate of it, and ``nan`` where they do not: where too few
        draws lie around ``ref_val`` to estimate the posterior density there, as for
        any strongly detected correlation.

        ``bf10_lower`` is a lower bound on the Bayes factor in exactly those rows, and
        ``nan`` in the rows where ``bf10`` is an estimate: read it as "at least". The
        bound is limited by the number of draws and not by the evidence: it is some
        tens for a few thousand draws, however strong the correlation (see
        :func:`bayes_factor`). With ``bf_method="fisher"`` the number of draws is the
        effective sample size (the smaller of ArviZ's bulk and tail values) when the
        posterior has chains. ``bf_method="kde"`` gives no bounds: ``bf10_lower`` is
        ``nan`` throughout and ``bf10`` can be ``inf``.

        ``log10_bf10_extrapolated`` is a point value for every row, as a base-10
        logarithm, for ranking pairs. In a row with an estimate it is ``log10(bf10)``.
        In a row with a bound it continues the posterior of ``atanh(rho)`` beyond its
        draws with a Normal tail. That is an order-of-magnitude figure which overstates
        the evidence for realistic posteriors: by about 0.2 dex with ``ref_val`` four
        standard deviations from the posterior, 1 at six, 2 at seven and more beyond;
        and it scatters by 0.7 to 1.2 dex between samples of 400 to 1000 draws. Quote
        ``bf10``, or ``bf10_lower`` as "at least"; use ``log10_bf10_extrapolated`` to
        order strong correlations. It is never below ``log10(bf10_lower)``, and is
        ``nan`` in a row for which nothing can be extrapolated: no draw lies near
        ``ref_val`` and no Normal tail can be fitted (fewer than 400 draws, or a second
        mode beyond ``ref_val``).

    Examples
    --------
    A posterior is normally produced by :meth:`~pybaycor.BayesianCorrelation.fit`; here a
    stand-in with correlation samples around 0.6 is built by hand:

    >>> import numpy as np, xarray as xr
    >>> from pybaycor import correlation_summary
    >>> rng = np.random.default_rng(0)
    >>> corr = np.ones((2, 500, 2, 2))  # (chain, draw, feature, feature2)
    >>> corr[..., 0, 1] = corr[..., 1, 0] = rng.normal(0.6, 0.05, size=(2, 500))
    >>> post = xr.Dataset(
    ...     {"chol_corr": (("chain", "draw", "feature", "feature2"), corr)},
    ...     coords={"feature": ["x", "y"], "feature2": ["x", "y"]},
    ... )
    >>> tab = correlation_summary(post, ci_prob=0.9, ci_kind="eti")
    >>> list(tab.columns)  # doctest: +NORMALIZE_WHITESPACE
    ['i', 'j', 'mean', 'median', 'sd', 'eti_5%', 'eti_95%', 'prob_positive', 'bf10',
     'bf10_lower', 'log10_bf10_extrapolated']
    >>> round(float(tab.loc["x~y", "mean"]), 1), float(tab.loc["x~y", "prob_positive"])
    (0.6, 1.0)

    No draw is anywhere near zero, so there is no estimate of the Bayes factor, only a
    lower bound:

    >>> bool(np.isnan(tab.loc["x~y", "bf10"])), bool(tab.loc["x~y", "bf10_lower"] > 10)
    (True, True)

    The extrapolated value is the order of magnitude, and errs upwards:

    >>> bool(tab.loc["x~y", "log10_bf10_extrapolated"] > 4)
    True

    The probability that the correlation is larger in size than 0.5:

    >>> tab = correlation_summary(post, rope=0.5)
    >>> float(tab.loc["x~y", "prob_outside_rope"]) > 0.95
    True
    """
    import arviz as az

    if ci_prob is None:
        ci_prob = float(az.rcParams["stats.ci_prob"])
    if ci_kind is None:
        ci_kind = str(az.rcParams["stats.ci_kind"])
    if rope is not None:
        _check_rope(rope, ref_val)  # before any work
    post = _posterior(idata)
    corr = post["chol_corr"]
    sample_dims = [dd for dd in ("chain", "draw") if dd in corr.dims]
    n_dim = corr.shape[-1]
    if names is None:
        var_dim = next(dd for dd in corr.dims if dd not in sample_dims)
        names = [str(v) for v in corr[var_dim].to_numpy()] if var_dim in corr.coords else None
    if names is None:
        names = [f"x{j}" for j in range(n_dim)]

    rows = []
    lo_label = f"{ci_kind}_{100 * (1 - ci_prob) / 2:g}%"
    hi_label = f"{ci_kind}_{100 * (1 + ci_prob) / 2:g}%"
    for i, j in combinations(range(n_dim), 2):
        s_ij = correlation_samples(post, i, j)
        da = xr.DataArray(s_ij.reshape(1, -1), dims=("chain", "draw"))
        if ci_kind == "hdi":
            interval = az.hdi(da, prob=ci_prob)
        elif ci_kind == "eti":
            interval = az.eti(da, prob=ci_prob)
        else:
            raise ValueError("ci_kind must be 'hdi' or 'eti'")
        interval = np.asarray(interval).ravel()
        row = {
            "pair": f"{names[i]}~{names[j]}",
            "i": i,
            "j": j,
            "mean": float(np.mean(s_ij)),
            "median": float(np.median(s_ij)),
            "sd": float(np.std(s_ij, ddof=1)) if s_ij.size > 1 else 0.0,
            lo_label: float(interval[0]),
            hi_label: float(interval[1]),
            "prob_positive": float(np.mean(s_ij > ref_val)),
        }
        if rope is not None:
            row["prob_outside_rope"] = prob_outside_rope(s_ij, rope, ref_val=ref_val)
        bf = bayes_factor(
            s_ij,
            eta=eta,
            n_dim=n_dim,
            ref_val=ref_val,
            method=bf_method,
            ess=_effective_draws(post, i, j) if bf_method == "fisher" else None,
            details=True,
        )
        row["bf10"] = bf.bf10
        row["bf10_lower"] = bf.bf10_lower
        row["log10_bf10_extrapolated"] = bf.log10_bf10_extrapolated
        rows.append(row)
    return pd.DataFrame(rows).set_index("pair")
