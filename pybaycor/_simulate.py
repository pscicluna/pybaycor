"""Simulation of replicated data sets from the parameters of the population model.

The functions here draw a data set with the same shape, measurement uncertainties,
censoring pattern and missing pattern as an existing
:class:`~pybaycor.data.CorrelationData`, given one set of population parameters
(typically one posterior draw). They use NumPy only, so they do not depend on how the
likelihood is expressed in the PyMC model.

The module is internal. Its user-facing consumers are
:meth:`pybaycor.BayesianCorrelation.sample_posterior_predictive`, which simulates from
the posterior of the full model and compares the simulated values of censored entries
with their limits (:func:`apply_pattern`), and
:meth:`pybaycor.BayesianCorrelation.null_pvalue`, which simulates under independence
and keeps the censored entries of the real data as they are (:func:`simulate_data`).
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .data import INTERVAL, LOWER_LIMIT, UPPER_LIMIT, CorrelationData

__all__ = [
    "apply_pattern",
    "recorded_values",
    "replicated_data",
    "simulate_data",
    "simulate_values",
]


def _cholesky(cov: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return a square root ``L`` of ``cov``, with ``L @ L.T == cov``.

    The Cholesky factor is used where it exists. A matrix that is not numerically
    positive definite (a correlation very close to ±1) falls back to an
    eigendecomposition with the eigenvalues clipped at zero.

    Raises
    ------
    ValueError
        If ``cov`` is not symmetric, has a negative variance, or has an eigenvalue
        that is negative beyond rounding error (``1e-8`` of the largest one), so
        that it is not a covariance matrix.
    """
    scale = float(np.abs(cov).max()) if cov.size else 0.0
    if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-12 * scale):
        raise ValueError("cov must be symmetric")
    if (np.diagonal(cov) < 0).any():
        raise ValueError("cov must not have a negative variance")
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
        if evals.min() < -1e-8 * max(float(np.abs(evals).max()), 1e-300):
            raise ValueError(
                "cov must be positive semi-definite; its smallest eigenvalue is "
                f"{float(evals.min())!r}"
            ) from None
        return evecs * np.sqrt(np.clip(evals, 0.0, None))


def simulate_values(
    data: CorrelationData,
    mu: ArrayLike,
    rng: np.random.Generator,
    *,
    stds: ArrayLike | None = None,
    cov: ArrayLike | None = None,
    nu: float | None = None,
    error_scale: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Draw a measured value for every entry of a data set, ignoring its censoring.

    True values are drawn from the population model (multivariate Normal, or
    multivariate Student-t when ``nu`` is given) and perturbed by the measurement noise
    of each entry: the two-piece Normal of the model, which for a quoted
    ``x (+sigma_upper, -sigma_lower)`` puts the measurement below the true value with
    probability ``sigma_upper / (sigma_lower + sigma_upper)`` and scale
    ``data.sigma_upper``, and above it with scale ``data.sigma_lower``. This is a Normal
    for symmetric uncertainties and no noise at all for exact entries. With
    ``error_scale`` the scales of variable ``j`` are multiplied by ``error_scale[j]``
    first.

    Parameters
    ----------
    data : CorrelationData
        The data set whose shape and measurement uncertainties are reproduced.
    mu : array_like of shape (n_dim,)
        Population mean, in data units.
    rng : numpy.random.Generator
        Source of randomness.
    stds : array_like of shape (n_dim,), optional
        Population standard deviations of *independent* variables (a diagonal
        covariance matrix). Give exactly one of ``stds`` and ``cov``.
    cov : array_like of shape (n_dim, n_dim), optional
        Population covariance matrix (the scale matrix of the Student-t when ``nu`` is
        given), in data units.
    nu : float, optional
        Degrees of freedom of the multivariate Student-t. ``None`` means Normal.
    error_scale : array_like of shape (n_dim,), optional
        Per-variable multiplicative factors on the quoted uncertainties (the
        ``error_scale`` parameter of the model). ``None`` uses the uncertainties as
        quoted.

    Returns
    -------
    ndarray of shape (n_points, n_dim)
        Simulated measurements. Every entry has a finite value, including those that
        are censored or missing in ``data``; see :func:`apply_pattern`.

    Raises
    ------
    ValueError
        If not exactly one of ``stds`` and ``cov`` is given; if ``mu``, ``stds`` or
        ``cov`` has the wrong shape or a non-finite entry; if ``stds`` has a negative
        entry; if ``cov`` is not symmetric and positive semi-definite (up to
        rounding error); if ``nu`` is not a finite positive number; or if
        ``error_scale`` has the wrong shape or an entry that is not finite and
        positive. The parameters are checked before any random number is drawn.

    Notes
    -----
    The random numbers are consumed in a fixed order: the standard Normal deviates of
    the true values, the chi-square deviates of the Student-t (only when ``nu`` is
    given), the uniform deviates that pick the side of the two-piece noise, and the
    Normal deviates of the noise.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import CorrelationData
    >>> from pybaycor._simulate import simulate_values
    >>> cd = CorrelationData(np.zeros((5, 2)), sigma=[0.1, 0.0])
    >>> rng = np.random.default_rng(1)
    >>> sim = simulate_values(cd, [0.0, 10.0], rng, cov=[[1.0, 0.5], [0.5, 1.0]])
    >>> sim.shape
    (5, 2)
    """
    if (stds is None) == (cov is None):
        raise ValueError("Give exactly one of stds and cov")
    n, k = data.shape
    mu = np.asarray(mu, dtype=float)
    if mu.shape != (k,):
        raise ValueError(f"mu must have shape ({k},); got {mu.shape}")
    # A non-finite parameter (a diverged or failed fit) would otherwise give a data
    # set of NaN or inf without any error. mu and stds enter by plain arithmetic. For
    # a covariance matrix with NaN the Cholesky factorisation fails and the
    # eigendecomposition that _cholesky() falls back to returns NaN; an infinite
    # variance passes the factorisation. rng.chisquare(nan) returns NaN. A negative
    # error-scale factor would flip the sides of the measurement noise.
    if not np.isfinite(mu).all():
        raise ValueError("mu must be finite")
    if nu is not None and not (np.ndim(nu) == 0 and np.isfinite(nu) and nu > 0):
        raise ValueError(f"nu must be a finite positive number; got {nu!r}")
    s_lo, s_hi = data.sigma_lower, data.sigma_upper
    if error_scale is not None:
        factor = np.asarray(error_scale, dtype=float)
        if factor.shape != (k,):
            raise ValueError(f"error_scale must have shape ({k},); got {factor.shape}")
        if not (np.isfinite(factor) & (factor > 0)).all():
            raise ValueError("error_scale must be finite and positive")
        s_lo, s_hi = s_lo * factor, s_hi * factor
    if stds is not None:
        stds = np.asarray(stds, dtype=float)
        if stds.shape != (k,):
            raise ValueError(f"stds must have shape ({k},); got {stds.shape}")
        if not np.isfinite(stds).all():
            raise ValueError("stds must be finite")
        if (stds < 0).any():
            raise ValueError("stds must not be negative")
        true = rng.normal(size=(n, k)) * stds + mu
    else:
        cov = np.asarray(cov, dtype=float)
        if cov.shape != (k, k):
            raise ValueError(f"cov must have shape ({k}, {k}); got {cov.shape}")
        if not np.isfinite(cov).all():
            raise ValueError("cov must be finite")
        # Factorised before any draw, so that an invalid matrix leaves rng untouched.
        chol = _cholesky(cov)
        true = rng.normal(size=(n, k)) @ chol.T + mu
    if nu is not None:
        # A multivariate Student-t is a Normal whose deviation from the mean is scaled,
        # per point, by sqrt(nu / chi2_nu).
        w = np.sqrt(nu / rng.chisquare(nu, size=(n, 1)))
        true = mu + (true - mu) * w
    # Two-piece Normal measurement noise (reduces to Normal for symmetric errors).
    # As in the model, the measurement scatters below the true value with the
    # scale sigma_upper and above it with sigma_lower.
    below = rng.uniform(size=(n, k)) < s_hi / np.maximum(s_lo + s_hi, 1e-300)
    noise = np.abs(rng.normal(size=(n, k)))
    return true + np.where(below, -noise * s_hi, noise * s_lo)


def recorded_values(data: CorrelationData) -> NDArray[np.float64]:
    """Return the values of ``data`` as a posterior predictive check records them.

    A measured entry has its value and a missing entry is ``NaN``. A measured value
    that equals its ``detection_limit`` or ``saturation_limit`` up to rounding (see
    :class:`~pybaycor.data.CorrelationData`) is recorded as that threshold, while
    ``data.values`` keeps the number that was given. A censored entry is recorded by
    one number, the same in the input and in a replicated data set:

    * an upper limit by its limit ``data.upper`` and a lower limit by its limit
      ``data.lower``. This is not always the stored value ``data.values``: an entry
      given as the value 5 with an explicit ``upper=3`` stores 5 and is recorded as 3;
    * an interval-censored entry by the midpoint of its two bounds, whatever value the
      input stores for it (its upper bound when no value was given, its lower bound for
      a lower limit given with an explicit ``upper=``, or any value given with it).
      :func:`~pybaycor.plotting.plot_data` places such entries at the same point.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import CorrelationData
    >>> from pybaycor._simulate import recorded_values
    >>> values = np.array([[0.0, 5.0], [1.0, 0.1], [2.0, np.nan], [3.0, 1.0]])
    >>> lower = [[np.nan, np.nan], [np.nan, -0.5], [np.nan, -0.7], [np.nan, np.nan]]
    >>> upper = [[np.nan, 3.0], [np.nan, 0.5], [np.nan, 0.5], [np.nan, np.nan]]
    >>> cd = CorrelationData(values, lower=lower, upper=upper)
    >>> recorded_values(cd)[:, 1]
    array([ 3. ,  0. , -0.1,  1. ])
    """
    out = data.values.copy()
    # A measurement that equals one of its thresholds up to rounding is recorded at
    # the threshold, where the replicates that are censored at it are recorded.
    at_detection, at_saturation = data._at_threshold == -1, data._at_threshold == 1
    out[at_detection] = data.detection_limit[at_detection]
    out[at_saturation] = data.saturation_limit[at_saturation]
    up, lo, iv = data.is_upper_limit, data.is_lower_limit, data.is_interval
    out[up] = data.upper[up]
    out[lo] = data.lower[lo]
    out[iv] = 0.5 * (data.lower[iv] + data.upper[iv])
    return out


def apply_pattern(
    data: CorrelationData, sim: ArrayLike, *, recensor: bool = True, return_kind: bool = False
) -> (
    tuple[NDArray[np.float64], NDArray[np.bool_]]
    | tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.int8]]
):
    """Give simulated measurements the censoring and missing pattern of ``data``.

    An entry that is censored in ``data`` has known limits, so its simulated
    measurement is compared with them. If it falls inside the censoring interval
    (below an upper limit, above a lower limit, between the two bounds of an interval)
    it would again have been reported as censored, and it is recorded as
    :func:`recorded_values` records the censored entries of ``data``: an upper or a
    lower limit by its limit, an interval by the midpoint of its bounds. Otherwise it
    would have been reported as a measurement and keeps its simulated value.

    An entry that is measured in ``data`` is treated in the same way where its
    thresholds are known: a simulated measurement below ``data.detection_limit`` becomes
    an upper limit and one above ``data.saturation_limit`` a lower limit, each recorded
    at the threshold. (For the censored entries of ``data`` these thresholds are their
    own limits, so this is one rule.) Where a threshold is unknown (``NaN``) the entry
    cannot be censored on that side and keeps its simulated value. Missing entries
    become ``NaN``.

    Parameters
    ----------
    data : CorrelationData
        The data set whose pattern is applied.
    sim : array_like of shape (n_points, n_dim)
        Simulated measurements, e.g. from :func:`simulate_values`.
    recensor : bool, default True
        Compare the simulated measurements with the limits and thresholds of ``data``.
        With ``False`` every entry keeps its simulated value and only the missing
        pattern is applied.
    return_kind : bool, default False
        Also return the kind of censoring of every entry.

    Returns
    -------
    values : ndarray of shape (n_points, n_dim)
        The simulated data set.
    censored : ndarray of bool, shape (n_points, n_dim)
        Which entries of ``values`` are censored (all ``False`` without ``recensor``).
    kind : ndarray of int8, shape (n_points, n_dim)
        Only with ``return_kind``: the kind of censoring of each entry, in the codes of
        :attr:`CorrelationData.censoring <pybaycor.data.CorrelationData>` (0 not
        censored, -1 upper limit, 1 lower limit, 2 interval). This need not be the
        kind the entry has in ``data``: with both thresholds known, an upper limit of
        ``data`` whose simulated measurement lies above its saturation limit is a
        lower limit in the simulated data set, and a measured entry can be censored
        on either side.

    Examples
    --------
    The second variable has an upper limit of 1.0 in its last two entries. A simulated
    0.4 is below the limit and is recorded as the limit; a simulated 1.7 is a detection:

    >>> import numpy as np
    >>> from pybaycor import CorrelationData
    >>> from pybaycor._simulate import apply_pattern
    >>> values = np.array([[0.0, 0.5], [1.0, np.nan], [2.0, 1.0], [3.0, 1.0]])
    >>> censoring = [[0, 0], [0, 0], [0, -1], [0, -1]]
    >>> cd = CorrelationData(values, censoring=censoring)
    >>> sim = np.array([[0.1, 0.6], [1.1, 0.9], [2.1, 0.4], [3.1, 1.7]])
    >>> rep, censored = apply_pattern(cd, sim)
    >>> rep
    array([[0.1, 0.6],
           [1.1, nan],
           [2.1, 1. ],
           [3.1, 1.7]])
    >>> censored[:, 1]
    array([False, False,  True, False])

    With a detection limit of 0.5 for the measured entries of the second variable, any
    of its entries can be censored:

    >>> limit = np.where(np.array(censoring) == -1, np.nan, [np.nan, 0.5])
    >>> cd = CorrelationData(values, censoring=censoring, detection_limit=limit)
    >>> cd.detection_limit[:, 1]  # an upper limit is its own detection limit
    array([0.5, 0.5, 1. , 1. ])
    >>> sim = np.array([[0.1, 0.3], [1.1, 0.9], [2.1, 0.4], [3.1, 1.7]])
    >>> rep, censored = apply_pattern(cd, sim)
    >>> rep[:, 1]
    array([0.5, nan, 1. , 1.7])
    >>> censored[:, 1]
    array([ True, False,  True, False])
    """
    sim = np.asarray(sim, dtype=float)
    if sim.shape != data.shape:
        raise ValueError(f"sim must have shape {data.shape}; got {sim.shape}")
    if recensor:
        interval = data.is_interval & (sim > data.lower) & (sim < data.upper)
        # The thresholds of upper and lower limits are their own limits, those of
        # intervals are NaN, and a comparison with an unknown (NaN) threshold is False.
        low = sim < data.detection_limit
        high = sim > data.saturation_limit
        censored = (interval | low | high) & ~data.is_missing
        sim = np.where(interval, recorded_values(data), sim)
        sim = np.where(low, data.detection_limit, sim)
        sim = np.where(high, data.saturation_limit, sim)
        # At most one of the three holds for an entry: the thresholds of an interval
        # are NaN, and a detection limit lies below the saturation limit.
        kind = np.select([interval, low, high], [INTERVAL, UPPER_LIMIT, LOWER_LIMIT], 0)
        kind = np.where(censored, kind, 0).astype(np.int8)
    else:
        censored = np.zeros(data.shape, dtype=bool)
        kind = np.zeros(data.shape, dtype=np.int8)
    values = np.where(data.is_missing, np.nan, sim)
    if return_kind:
        return values, censored, kind
    return values, censored


def replicated_data(data: CorrelationData, values: ArrayLike, kind: ArrayLike) -> CorrelationData:
    """Return a replicated data set from :func:`apply_pattern` as a data set to fit.

    ``values`` and ``kind`` are a replicated data set and the kind of censoring of its
    entries, as :func:`apply_pattern` returns them with ``recensor=True``. An upper or
    a lower limit of the replicated data set has the limit it is recorded at (the
    limit of that entry in ``data``, or its threshold if the entry is measured there),
    and an interval the bounds of that entry in ``data``; any other entry is a
    measurement, with the quoted uncertainties of the entry. Missing entries stay
    missing, and the thresholds of ``data`` are kept, so that replicates of the
    result are censored by the same rule. Unlike :func:`simulate_data`, the result
    need not have the censoring pattern of ``data``.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import CorrelationData
    >>> from pybaycor._simulate import apply_pattern, replicated_data
    >>> cd = CorrelationData(
    ...     [[0.0, 1.0], [2.0, 1.0], [3.0, 0.5]], censoring=[[0, -1], [0, -1], [0, 0]]
    ... )
    >>> sim = np.array([[0.1, 0.4], [2.1, 1.7], [2.9, 0.6]])
    >>> rep = replicated_data(cd, *apply_pattern(cd, sim, return_kind=True)[::2])
    >>> rep.censoring[:, 1]
    array([-1,  0,  0])
    >>> rep.values[:, 1]
    array([1. , 1.7, 0.6])
    """
    values = np.asarray(values, dtype=float)
    kind = np.asarray(kind)
    if values.shape != data.shape or kind.shape != data.shape:
        raise ValueError(f"values and kind must have shape {data.shape}")
    interval = kind == 2
    lower = np.where(kind == 1, values, np.where(interval, data.lower, np.nan))
    upper = np.where(kind == -1, values, np.where(interval, data.upper, np.nan))
    with warnings.catch_warnings():
        for pattern in (
            ".*weakly identified",
            ".*every variable missing",
            ".*outside its bounds",
            # The input raised this already where it applies: a replicated data set
            # has the uncertainties of the input, and its censored entries are among
            # those that can be censored in the input.
            "Limits without a measurement uncertainty",
        ):
            warnings.filterwarnings("ignore", message=pattern, category=UserWarning)
        return CorrelationData(
            np.where(kind != 0, np.nan, values),
            sigma_lower=data.sigma_lower,
            sigma_upper=data.sigma_upper,
            lower=lower,
            upper=upper,
            names=data.names,
            detection_limit=data.detection_limit,
            saturation_limit=data.saturation_limit,
            limits_apply_to_true_value=data.limits_apply_to_true_value,
        )


def simulate_data(
    data: CorrelationData,
    mu: ArrayLike,
    rng: np.random.Generator,
    *,
    stds: ArrayLike | None = None,
    cov: ArrayLike | None = None,
    nu: float | None = None,
    error_scale: ArrayLike | None = None,
) -> CorrelationData:
    """Simulate a data set with the uncertainties, censoring and missing pattern of ``data``.

    The values of the observed entries are drawn with :func:`simulate_values`. Censored
    entries are not simulated: they keep the stored value and the limits of ``data``.
    Missing entries stay missing (``NaN``). The result therefore differs from ``data``
    only in the values of its observed entries, which is what
    :func:`~pybaycor.model.set_model_values` requires.

    The thresholds ``data.detection_limit`` and ``data.saturation_limit`` are not used
    and not passed on: the simulated measurements are not compared with them, so they
    may lie beyond them.

    Parameters
    ----------
    data : CorrelationData
        The data set whose pattern is reproduced.
    mu : array_like of shape (n_dim,)
        Population mean, in data units.
    rng : numpy.random.Generator
        Source of randomness.
    stds, cov, nu
        The population scale and, optionally, the Student-t degrees of freedom; see
        :func:`simulate_values`.
    error_scale : array_like of shape (n_dim,), optional
        Factors on the measurement uncertainties of each variable, as the
        ``error_scale`` parameter of the model infers them. The noise is drawn with
        the scaled uncertainties; the simulated data set quotes the uncertainties of
        ``data``, unscaled, as a real data set with misjudged uncertainties does.

    Returns
    -------
    CorrelationData
        The simulated data set.

    Raises
    ------
    ValueError
        For invalid or non-finite parameters; see :func:`simulate_values`.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import CorrelationData
    >>> from pybaycor._simulate import simulate_data
    >>> values = np.array([[0.1, 1.0], [0.4, np.nan], [-0.3, 0.2], [1.2, 0.8]])
    >>> censoring = [[0, 0], [0, 0], [0, "upper"], [0, 0]]
    >>> cd = CorrelationData(values, sigma=0.1, censoring=censoring)
    >>> sim = simulate_data(cd, [0.0, 0.0], np.random.default_rng(2), stds=[1.0, 1.0])
    >>> bool(sim.values[2, 1] == 0.2), bool(np.isnan(sim.values[1, 1]))
    (True, True)
    >>> bool(np.array_equal(sim.censoring, cd.censoring))
    True
    """
    sim = simulate_values(data, mu, rng, stds=stds, cov=cov, nu=nu, error_scale=error_scale)
    # Keep the censoring pattern of the real data set...
    sim = np.where(data.is_censored, data.values, sim)
    # ...and its missing pattern.
    sim = np.where(data.is_missing, np.nan, sim)
    with warnings.catch_warnings():
        # The real data already raised the warnings about its missing pattern; do not
        # repeat them for every simulated data set.
        for pattern in (
            ".*weakly identified",
            ".*every variable missing",
            ".*outside its bounds",
            "Limits without a measurement uncertainty",
        ):
            warnings.filterwarnings("ignore", message=pattern, category=UserWarning)
        return CorrelationData(
            sim,
            sigma_lower=data.sigma_lower,
            sigma_upper=data.sigma_upper,
            lower=np.where(np.isfinite(data.lower), data.lower, np.nan),
            upper=np.where(np.isfinite(data.upper), data.upper, np.nan),
            names=data.names,
            limits_apply_to_true_value=data.limits_apply_to_true_value,
        )
