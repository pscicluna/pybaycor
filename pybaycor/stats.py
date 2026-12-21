"""Posterior summaries of correlation coefficients.

Functions here operate on the ``posterior`` group of an :class:`xarray.DataTree` as
produced by :func:`~pybaycor.inference.fit_model`, extracting the correlation matrix
``chol_corr`` and summarising each off-diagonal element.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

__all__ = [
    "bayes_factor",
    "correlation_samples",
    "correlation_summary",
    "lkj_marginal_density",
    "prob_outside_rope",
]

# The Fisher z estimate of a density uses the kernel estimate alone when at least this
# many draws (weighted by the kernel) lie around the point, and blends in a Normal fit
# below it.
_MIN_LOCAL_DRAWS = 20.0
# A Normal fit stands in for the kernel estimate only in a tail of the sample: at most
# this fraction of the draws may lie beyond the point.
_TAIL_FRACTION = 0.1
# The Normal tail is fitted to two quantiles of the sample on the side of the point: an
# outer one at a tail probability between 0.02 and 0.1 (at least ``_MIN_LOCAL_DRAWS``
# draws beyond it) and this inner one.
_TAIL_INNER = 0.25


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


def _kde_density(x: np.ndarray, x0: float) -> tuple[float, float]:
    """Gaussian kernel density estimate at ``x0`` and the kernel-weighted draw count."""
    kde = sps.gaussian_kde(x)
    dens = float(kde.evaluate([x0])[0])
    width = float(np.sqrt(kde.covariance[0, 0]))
    return dens, dens * x.size * width * np.sqrt(2.0 * np.pi)


def _normal_tail_logpdf(z: np.ndarray, z0: float) -> float:
    """Log-density at ``z0`` of a Normal fitted to the tail of ``z`` on the side of ``z0``.

    The Normal is the one whose quantiles at two tail probabilities equal those of the
    sample. Only the side of the sample that faces ``z0`` is used, so that skewness or
    a second mode on the far side does not distort the extrapolation.
    """
    if z0 > np.median(z):  # work in the lower tail
        z, z0 = -z, -z0
    p_outer = float(np.clip(_MIN_LOCAL_DRAWS / z.size, 0.02, 0.1))
    q_outer, q_inner = np.quantile(z, [p_outer, _TAIL_INNER])
    a_outer, a_inner = sps.norm.ppf([p_outer, _TAIL_INNER])
    sd = float((q_inner - q_outer) / (a_inner - a_outer))
    if not sd > 0.0:
        return float("nan")
    return float(sps.norm(q_inner - a_inner * sd, sd).logpdf(z0))


def _fisher_density(samples: np.ndarray, ref_val: float) -> float:
    """Density of the correlation at ``ref_val``, estimated on the Fisher z scale."""
    edge = 1.0 - 1e-15
    z = np.arctanh(np.clip(samples, -edge, edge))
    z0 = float(np.arctanh(ref_val))
    dens, n_local = _kde_density(z, z0)
    beyond = min(float(np.mean(z < z0)), float(np.mean(z > z0)))
    if n_local < _MIN_LOCAL_DRAWS and beyond < _TAIL_FRACTION:
        # Few draws fall near the point and it lies in a tail: a kernel estimate there
        # is mostly noise. The posterior of atanh(rho) is close to Normal, so a Normal
        # tail is blended in, with full weight once no draws are near.
        log_normal = _normal_tail_logpdf(z, z0)
        if np.isfinite(log_normal) or log_normal == -np.inf:
            weight = n_local / _MIN_LOCAL_DRAWS
            log_dens = (1.0 - weight) * log_normal
            if weight > 0.0:
                log_dens += weight * np.log(dens)
            with np.errstate(under="ignore"):
                dens = float(np.exp(log_dens))
    # d(atanh rho)/d(rho) = 1 / (1 - rho^2) turns the density of z into that of rho.
    return dens / (1.0 - ref_val**2)


def bayes_factor(
    samples: np.ndarray,
    *,
    eta: float,
    n_dim: int,
    ref_val: float = 0.0,
    method: str = "fisher",
) -> float:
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

        ``"fisher"`` (default) works on ``z = atanh(rho)``, whose posterior is close to
        Normal and is not bounded. Where draws lie around the null value, the density
        of ``z`` is a Gaussian kernel density estimate. Where the null value is in a
        tail of the sample with few draws near it, a Normal tail is blended in, and
        takes over completely when no draws are near. That Normal is fitted to two
        quantiles of ``z`` on the side of the null value.
        The result is converted to the density of ``rho`` with the factor
        ``1 / (1 - ref_val**2)``, so the quantity estimated is the same as for
        ``"kde"``.

        ``"kde"`` is a Gaussian kernel density estimate on the draws of ``rho``, the
        only estimator up to pybaycor 0.3. It loses accuracy when the posterior
        approaches ``±1`` and is dominated by noise when the null value is in the tail.

    Returns
    -------
    float
        ``BF10``; ``nan`` if there are fewer than 10 samples or the density estimate
        fails; ``inf`` if the estimated posterior density is numerically zero.

    Notes
    -----
    With ``"fisher"``, a Bayes factor for a null value far in the tail is an
    extrapolation with a Normal shape. It is far less noisy than a kernel estimate
    there, but it is only as good as the Normal approximation to the posterior of
    ``atanh(rho)`` on that side: read such values as an order of magnitude. The
    Normal tail is not used when more than a tenth of the draws lie beyond the null
    value, for instance between the modes of a bimodal posterior; the kernel estimate
    there is as unreliable as it is for ``"kde"``.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import bayes_factor
    >>> rng = np.random.default_rng(0)
    >>> bayes_factor(rng.normal(0.6, 0.1, size=2000), eta=2.0, n_dim=2) > 100
    True
    >>> bayes_factor(rng.normal(0.0, 0.1, size=2000), eta=2.0, n_dim=2) < 1
    True
    """
    if method not in ("fisher", "kde"):
        raise ValueError(f"method must be 'fisher' or 'kde', got {method!r}")
    ref_val = float(ref_val)
    if not -1.0 < ref_val < 1.0:
        raise ValueError(f"ref_val must lie inside (-1, 1), got {ref_val}")
    samples = np.asarray(samples, dtype=float).ravel()
    if samples.size < 10:
        return float("nan")
    prior = float(lkj_marginal_density(ref_val, eta, n_dim))
    try:
        if method == "kde":
            post = float(sps.gaussian_kde(samples).evaluate([ref_val])[0])
        else:
            post = _fisher_density(samples, ref_val)
    except np.linalg.LinAlgError:  # degenerate posterior (e.g. MAP)
        return float("nan")
    if not np.isfinite(post):
        return float("nan")
    if post <= 0:
        return float("inf")
    return prior / post


def prob_outside_rope(samples: np.ndarray, rope: float, *, ref_val: float = 0.0) -> float:
    """Posterior probability that a correlation differs from ``ref_val`` by more than ``rope``.

    ``P(|rho - ref_val| > rope | data)``, the fraction of the samples outside the
    interval ``ref_val ± rope`` (a "region of practical equivalence"; Kruschke 2018).
    It answers whether the correlation is large enough to matter, where ``rope`` is the
    smallest size that does: a choice that depends on the application and should be
    stated with the result. Unlike the Bayes factor it needs no density estimate, and
    the prior enters only through the posterior.

    Parameters
    ----------
    samples : ndarray
        Posterior samples of the correlation coefficient.
    rope : float
        Half-width of the interval, positive.
    ref_val : float
        Centre of the interval.

    Returns
    -------
    float
        The probability; ``nan`` for an empty sample.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import prob_outside_rope
    >>> prob_outside_rope(np.array([-0.3, 0.05, 0.2, 0.4]), 0.1)
    0.75
    """
    rope = float(rope)
    if not (np.isfinite(rope) and rope > 0.0):
        raise ValueError(f"rope must be a positive number, got {rope}")
    samples = np.asarray(samples, dtype=float).ravel()
    if samples.size == 0:
        return float("nan")
    return float(np.mean(np.abs(samples - float(ref_val)) > rope))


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
        ``rope`` is given, ``bf10`` (Savage-Dickey Bayes factor for ``rho != ref_val``)
        and the raw indices ``i``, ``j``.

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
    >>> list(tab.columns)
    ['i', 'j', 'mean', 'median', 'sd', 'eti_5%', 'eti_95%', 'prob_positive', 'bf10']
    >>> round(float(tab.loc["x~y", "mean"]), 1), float(tab.loc["x~y", "prob_positive"])
    (0.6, 1.0)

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
        prob_outside_rope(np.zeros(1), rope)  # validate before any work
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
        row["bf10"] = bayes_factor(s_ij, eta=eta, n_dim=n_dim, ref_val=ref_val, method=bf_method)
        rows.append(row)
    return pd.DataFrame(rows).set_index("pair")
