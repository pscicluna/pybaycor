"""PyMC model factory for Bayesian correlation inference.

The single entry point, :func:`build_model`, turns a :class:`~pybaycor.data.CorrelationData`
into a :class:`pymc.Model`. The same function serves every use case of the package:

* no uncertainties (the classic "Bayesian First Aid" correlation),
* measurement uncertainties on every entry (the hierarchical model of Matzke et al. 2017),
* any mixture of exact and uncertain entries, symmetric or asymmetric errors,
* arbitrary per-entry censoring (upper limits, lower limits, intervals),
* Gaussian or (robust) multivariate Student-t likelihood,
* an optional per-variable rescaling of the quoted uncertainties.

Variables stored in the trace
-----------------------------
``mu``
    Mean of each variable, in data units (``dims=("feature",)``).
``chol_stds``
    Standard deviation of each variable, in data units.
``chol_corr``
    The correlation matrix (``dims=("feature", "feature2")``); the quantity of interest.
``cov``
    The covariance matrix in data units.
``nu``
    Degrees of freedom of the Student-t (robust models only).
``error_scale``
    Multiplicative factor on the quoted uncertainties (only with ``error_scale=True``).
``vals``
    The inferred *true* values of every entry in data units
    (``dims=("point", "feature")``; only when the model has latent values). This
    includes the filled-in values of missing (``NaN``) entries, which are inferred
    under a missing-at-random assumption.

Missing entries
---------------
The missing entries of a row whose other entries are all exact and uncensored need no
parameter: the row contributes the marginal density of its observed entries, which
is again a multivariate Normal (or Student-t with the same ``nu``) over the observed
sub-vector. Such rows are grouped by missingness pattern into the observed variables
``obs_marginal_<pattern>`` (``1`` = observed, ``0`` = missing, one digit per variable).
In the model graph ``vals`` then holds the conditional *mean* of each integrated-out
entry given the observed entries of its row; :func:`impute_missing` replaces these by
draws from the conditional distribution after sampling, which is what
:meth:`pybaycor.BayesianCorrelation.fit` stores. ``marginalise_missing=False`` samples
every missing entry as a latent value instead.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.dist_math import normal_lccdf, normal_lcdf

from .data import CorrelationData, Standardisation

__all__ = [
    "DEFAULT_PRIORS",
    "MARGINAL_PREFIX",
    "ModelInfo",
    "build_model",
    "impute_missing",
    "set_model_values",
]

#: Prefix of the observed variables that hold the rows whose missing entries are
#: integrated out; the suffix is the missingness pattern (``1`` = observed).
MARGINAL_PREFIX = "obs_marginal_"

#: Default hyper-parameters, expressed in *standardised* units (see
#: :class:`~pybaycor.data.Standardisation`). Keys:
#:
#: ``mu``: ``(mean, sd)`` of the Normal prior on each variable's mean; each may be a
#: scalar or have one entry per variable;
#: ``sigma``: scale ``beta`` of the half-Cauchy prior on each variable's standard
#: deviation (scalar or one entry per variable);
#: ``eta``: shape of the LKJ prior on the correlation matrix (``eta > 1`` shrinks towards
#: zero correlation, ``eta = 1`` is uniform over correlation matrices);
#: ``nu_rate``: rate of the shifted-exponential prior on the Student-t degrees of freedom,
#: ``nu = 1 + Exponential(nu_rate)`` (mean ``1 + 1/nu_rate``);
#: ``error_scale_sd``: standard deviation of the log-normal prior on the error-scale factor.
DEFAULT_PRIORS: dict[str, Any] = {
    "mu": (0.0, 5.0),
    "sigma": 2.5,
    "eta": 2.0,
    "nu_rate": 1.0 / 29.0,
    "error_scale_sd": 0.5,
}

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))


@dataclass
class ModelInfo:
    """Book-keeping about how a model was built.

    Attributes
    ----------
    transform : Standardisation
        The affine transform applied to the data before fitting.
    robust : bool
        Whether the multivariate Student-t likelihood was used.
    error_scale : bool
        Whether the per-variable error-scale factors are in the model.
    case : {"observed", "marginal", "latent", "augmented"}
        ``"observed"``: no latent values (all entries exact and uncensored);
        ``"marginal"``: exact, uncensored data with missing entries, all of which are
        integrated out, so that no latent value is sampled;
        ``"latent"``: every entry has a latent true value (classic hierarchical model);
        ``"augmented"``: a mixture of fixed and latent entries, joined through a potential.
    summary_vars : list of str
        Trace variables that :meth:`~pybaycor.BayesianCorrelation.summarise` reports.
    priors : dict
        The hyper-parameters actually used.
    pattern : dict or None
        For models built with ``mutable_values=True``: the uncertainties, censoring
        and missing-entry pattern of the original data (in data units), which any
        replacement data must match.
    marginalise_missing : bool
        Whether the missing entries of otherwise exact, uncensored rows are integrated
        out analytically instead of being sampled.
    n_marginalised : int
        The number of missing entries that are integrated out.
    """

    transform: Standardisation
    robust: bool
    error_scale: bool
    case: str
    summary_vars: list[str] = field(default_factory=list)
    priors: dict[str, Any] = field(default_factory=dict)
    n_points: int = 0
    n_dim: int = 0
    names: list[str] = field(default_factory=list)
    independent: bool = False
    mutable_values: bool = False
    pattern: dict[str, np.ndarray] | None = None
    marginalise_missing: bool = False
    n_marginalised: int = 0

    @property
    def has_latent(self) -> bool:
        """Whether the trace contains the inferred true values ``vals``."""
        return self.case != "observed"


# --------------------------------------------------------------------------- densities
def twopiece_logp(x: Any, mu: Any, s_lo: Any, s_hi: Any) -> Any:
    """Log-density of the two-piece ("split") Normal with scales ``s_lo`` below ``mu``.

    The density is continuous at ``mu`` and integrates to one:
    ``f(x) = 2 / (s_lo + s_hi) * phi((x - mu) / s)`` with ``s = s_lo`` for ``x < mu`` and
    ``s = s_hi`` otherwise. It reduces to the Normal when ``s_lo == s_hi``.

    Examples
    --------
    The arguments may be numbers or PyTensor variables; ``.eval()`` computes the result:

    >>> import numpy as np
    >>> from scipy import stats
    >>> from pybaycor.model import twopiece_logp
    >>> bool(np.isclose(twopiece_logp(0.3, 0.0, 1.0, 1.0).eval(), stats.norm.logpdf(0.3)))
    True
    """
    s = pt.switch(pt.lt(x, mu), s_lo, s_hi)
    z = (x - mu) / s
    return pt.log(2.0) - pt.log(s_lo + s_hi) - 0.5 * z**2 - np.log(_SQRT_2PI)


def twopiece_logcdf(x: Any, mu: Any, s_lo: Any, s_hi: Any) -> Any:
    """Log of ``P(X <= x)`` for the two-piece Normal (see :func:`twopiece_logp`)."""
    w_lo = 2.0 * s_lo / (s_lo + s_hi)
    w_hi = 2.0 * s_hi / (s_lo + s_hi)
    below = pt.log(w_lo) + normal_lcdf(mu, s_lo, x)
    above = pt.log1p(-w_hi * pt.exp(normal_lccdf(mu, s_hi, x)))
    return pt.switch(pt.lt(x, mu), below, above)


def twopiece_logsf(x: Any, mu: Any, s_lo: Any, s_hi: Any) -> Any:
    """Log of ``P(X > x)`` for the two-piece Normal (see :func:`twopiece_logp`)."""
    w_lo = 2.0 * s_lo / (s_lo + s_hi)
    w_hi = 2.0 * s_hi / (s_lo + s_hi)
    below = pt.log1p(-w_lo * pt.exp(normal_lcdf(mu, s_lo, x)))
    above = pt.log(w_hi) + normal_lccdf(mu, s_hi, x)
    return pt.switch(pt.lt(x, mu), below, above)


def _prior_array(key: str, value: Any, n_dim: int, positive: bool) -> np.ndarray:
    """Validate a scalar-or-per-variable hyper-parameter and return it as an array."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim > 1 or (arr.ndim == 1 and arr.size != n_dim):
        raise ValueError(
            f"priors[{key!r}] must be a scalar or have one entry per variable ({n_dim}); "
            f"got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"priors[{key!r}] must be finite")
    if positive and np.any(arr <= 0):
        raise ValueError(f"priors[{key!r}] must be strictly positive")
    return arr


def _validate_priors(hp: dict[str, Any], n_dim: int) -> dict[str, Any]:
    """Check the hyper-parameters and normalise them to arrays/floats."""
    try:
        mu_mean, mu_sd = hp["mu"]
    except (TypeError, ValueError) as err:
        raise ValueError("priors['mu'] must be a (mean, sd) pair") from err
    out = dict(hp)
    out["mu"] = (
        _prior_array("mu (mean)", mu_mean, n_dim, positive=False),
        _prior_array("mu (sd)", mu_sd, n_dim, positive=True),
    )
    out["sigma"] = _prior_array("sigma", hp["sigma"], n_dim, positive=True)
    for key in ("eta", "nu_rate", "error_scale_sd"):
        val = np.asarray(hp[key], dtype=float)
        if val.ndim != 0 or not np.isfinite(val) or val <= 0:
            raise ValueError(f"priors[{key!r}] must be a positive finite scalar")
        out[key] = float(val)
    return out


def _marginal_rows(data: CorrelationData, marginalise_missing: bool) -> np.ndarray:
    """Mask of the rows whose missing entries are integrated out analytically.

    These are the rows with at least one missing entry whose other entries are all
    exact and uncensored (including rows with every entry missing).
    """
    if not marginalise_missing:
        return np.zeros(data.n_points, dtype=bool)
    plain = data.is_missing | data.is_fixed
    return plain.all(axis=1) & data.is_missing.any(axis=1)


def _pattern_groups(present: np.ndarray, rows: np.ndarray) -> list[tuple[np.ndarray, ...]]:
    """Group ``rows`` by which of their entries are ``present``.

    Returns one ``(rows, observed columns, missing columns)`` triple of index arrays
    per distinct pattern, in a fixed (sorted) order.
    """
    if rows.size == 0:
        return []
    patterns, inverse = np.unique(present[rows], axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    return [
        (rows[inverse == k], np.nonzero(pattern)[0], np.nonzero(~pattern)[0])
        for k, pattern in enumerate(patterns)
    ]


def _free_mask(z: CorrelationData, marginal: np.ndarray) -> np.ndarray:
    """Mask of the latent entries that are sampled as unbounded free parameters."""
    return z.is_latent & ~(z.is_exact & z.is_censored) & ~marginal[:, None]


def _value_arrays(z: CorrelationData, marginal: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return the data-dependent arrays of the model graph, in standardised units.

    These are the only arrays that change between data sets with the same
    uncertainty/censoring pattern, so they are the ones :func:`set_model_values` can
    replace when the model was built with ``mutable_values=True``. ``marginal`` is the
    mask of rows from :func:`_marginal_rows` (default: none).
    """
    if marginal is None:
        marginal = np.zeros(z.n_points, dtype=bool)
    free = _free_mask(z, marginal)
    unc = z.is_uncertain
    sym_obs = unc & z.is_observed & ~z.is_asymmetric
    asym_obs = unc & z.is_observed & z.is_asymmetric
    return {
        "values_z": z.values,
        "fixed_values_z": np.where(z.is_latent, 0.0, z.values),
        "free_init_z": _initial_latent(z)[np.nonzero(free)],
        "obs_values_z": z.values[np.nonzero(sym_obs)],
        "asym_values_z": z.values[np.nonzero(asym_obs)],
    }


_PATTERN_KEYS = ("sigma_lower", "sigma_upper", "censoring", "lower", "upper", "is_missing")


def _data_pattern(data: CorrelationData) -> dict[str, np.ndarray]:
    return {key: np.array(getattr(data, key), copy=True) for key in _PATTERN_KEYS}


def set_model_values(model: pm.Model, info: ModelInfo, data: CorrelationData) -> None:
    """Replace the observed values of a model built with ``mutable_values=True``.

    Only the *values* of the data may differ from those the model was built from: the
    uncertainties and the censoring (flags and limits) are compiled into the graph, so
    ``data`` must have identical ``sigma_lower``, ``sigma_upper``, ``censoring``,
    ``lower``, ``upper`` and ``is_missing`` arrays. A mismatch raises ``ValueError``.
    Used to refit many simulated data sets without rebuilding and recompiling the model.
    """
    if not info.mutable_values or info.pattern is None:
        raise ValueError("The model was not built with mutable_values=True")
    if data.shape != (info.n_points, info.n_dim):
        raise ValueError("The new data must have the same shape as the original data")
    for key in _PATTERN_KEYS:
        if not np.array_equal(getattr(data, key), info.pattern[key], equal_nan=True):
            raise ValueError(
                f"The new data's {key} differs from the data the model was built from; "
                "only the values may change between calls to set_model_values"
            )
    arrays = _value_arrays(
        data.standardised(info.transform), _marginal_rows(data, info.marginalise_missing)
    )
    pm.set_data({k: v for k, v in arrays.items() if k in model.named_vars}, model=model)


def impute_missing(
    idata: Any,
    data: CorrelationData,
    info: ModelInfo,
    *,
    random_seed: int | np.random.Generator | None = None,
    draw: bool = True,
) -> Any:
    r"""Fill the integrated-out missing entries of ``vals`` in a fitted posterior.

    When missing entries are integrated out (``marginalise_missing=True``), they are not
    parameters, and ``vals`` as computed by the model holds only their conditional mean
    given the observed entries of the same row. This function replaces them, for every
    posterior draw of ``mu``, ``cov`` (and ``nu``), by one draw from the conditional
    distribution of the missing entries :math:`x_M` given the observed ones
    :math:`x_O`. Together with the draw of the parameters this is a draw from the joint
    posterior, exactly as if the missing entries had been sampled as latent values, so
    the posterior mean and standard deviation of ``vals`` keep their meaning.

    With :math:`m = \mu_M + \Sigma_{MO} \Sigma_{OO}^{-1} (x_O - \mu_O)` and
    :math:`C = \Sigma_{MM} - \Sigma_{MO} \Sigma_{OO}^{-1} \Sigma_{OM}`, the
    conditional distribution is :math:`\mathcal N(m, C)` for the Normal model. For the
    Student-t model it is a multivariate Student-t with :math:`\nu + |O|` degrees of
    freedom, location :math:`m` and scale matrix
    :math:`C\,(\nu + \delta) / (\nu + |O|)`, where
    :math:`\delta = (x_O - \mu_O)^T \Sigma_{OO}^{-1} (x_O - \mu_O)`: the more
    outlying the observed part of a row, the wider the distribution of its missing
    part. A row with nothing observed is drawn from the population distribution.

    Parameters
    ----------
    idata : xarray.DataTree
        The fit, with ``mu``, ``cov``, ``vals`` (and ``nu`` for robust models) in its
        ``posterior`` group. It is modified in place.
    data : CorrelationData
        The data the model was built from, in their original units.
    info : ModelInfo
        The second return value of :func:`build_model`.
    random_seed : int or numpy.random.Generator, optional
        Seed for the conditional draws.
    draw : bool, default True
        With ``False`` the conditional mean :math:`m` is stored instead of a draw (used
        for point estimates such as ``method="map"``).

    Returns
    -------
    xarray.DataTree
        ``idata``; unchanged if no missing entry was integrated out.
    """
    marginal = _marginal_rows(data, info.marginalise_missing)
    if not marginal.any() or "vals" not in idata["posterior"]:
        return idata
    post = idata["posterior"]
    d = data.n_dim
    sample_dims = [dd for dd in post["mu"].dims if dd != "feature"]
    shape = tuple(post["mu"].sizes[dd] for dd in sample_dims)
    mu = post["mu"].transpose(*sample_dims, "feature").to_numpy().reshape(-1, d)
    cov = post["cov"].transpose(*sample_dims, "feature", "feature2").to_numpy().reshape(-1, d, d)
    nu = None
    if info.robust:
        nu = post["nu"].transpose(*sample_dims).to_numpy().reshape(-1)
    template = post["vals"].transpose(*sample_dims, "point", "feature")
    vals = np.array(template.to_numpy(), dtype=float).reshape(-1, data.n_points, d)
    rng = np.random.default_rng(random_seed)
    n_samples = mu.shape[0]

    for rows, obs, mis in _pattern_groups(~data.is_missing, np.nonzero(marginal)[0]):
        n_obs, shape_out = obs.size, (n_samples, rows.size, mis.size)
        cov_mm = cov[:, mis[:, None], mis[None, :]]
        if n_obs:
            cov_oo = cov[:, obs[:, None], obs[None, :]]
            cov_om = cov[:, obs[:, None], mis[None, :]]
            resid = data.values[rows[:, None], obs[None, :]][None] - mu[:, None, obs]
            mean = mu[:, None, mis] + resid @ np.linalg.solve(cov_oo, cov_om)
            cond_cov = cov_mm - np.swapaxes(cov_om, -1, -2) @ np.linalg.solve(cov_oo, cov_om)
            # Mahalanobis distance of the observed part of each row.
            solved = np.linalg.solve(cov_oo, np.swapaxes(resid, -1, -2))
            delta = np.sum(resid * np.swapaxes(solved, -1, -2), axis=-1)
        else:
            mean = np.broadcast_to(mu[:, None, :], shape_out)
            cond_cov = cov_mm
            delta = np.zeros(shape_out[:2])
        if draw:
            chol = np.linalg.cholesky(0.5 * (cond_cov + np.swapaxes(cond_cov, -1, -2)))
            noise = rng.normal(size=shape_out) @ np.swapaxes(chol, -1, -2)
            if nu is not None:
                dof = nu[:, None] + n_obs
                mixing = rng.chisquare(np.broadcast_to(dof, shape_out[:2]))
                noise = noise * np.sqrt((nu[:, None] + delta) / mixing)[..., None]
            mean = mean + noise
        vals[:, rows[:, None], mis[None, :]] = mean

    filled = template.copy(data=vals.reshape(*shape, data.n_points, d))
    idata["posterior"]["vals"] = filled.transpose(*post["vals"].dims)
    return idata


def _initial_latent(data: CorrelationData) -> np.ndarray:
    """Sensible starting values for latent true values in the data's current units."""
    centre = Standardisation.from_data(data).loc
    init = np.where(data.is_missing, centre, data.values)
    up, lo, iv = data.is_upper_limit, data.is_lower_limit, data.is_interval
    init[up] = data.upper[up] - 0.5
    init[lo] = data.lower[lo] + 0.5
    init[iv] = 0.5 * (data.lower[iv] + data.upper[iv])
    return init


# --------------------------------------------------------------------------- builder
def build_model(
    data: CorrelationData,
    *,
    robust: bool = False,
    priors: dict[str, Any] | None = None,
    error_scale: bool = False,
    standardize: bool = True,
    transform: Standardisation | None = None,
    independent: bool = False,
    mutable_values: bool = False,
    marginalise_missing: bool = True,
) -> tuple[pm.Model, ModelInfo]:
    """Build the PyMC model for ``data``.

    Parameters
    ----------
    data : CorrelationData
        The data set, in its original units.
    robust : bool, default False
        Use a multivariate Student-t distribution for the true values instead of a
        multivariate Normal. The degrees of freedom ``nu`` get a ``1 + Exponential``
        prior and are inferred; small ``nu`` means the data contain outliers.
    priors : dict, optional
        Overrides for :data:`DEFAULT_PRIORS`. Values are interpreted in standardised
        units when ``standardize=True`` and in data units otherwise.
    error_scale : bool, default False
        Infer a multiplicative factor ``error_scale[j]`` on the quoted uncertainties of
        each variable (log-normal prior centred on 1). This can absorb globally under-
        or over-estimated error bars, but it is only identifiable when the quoted
        uncertainties of a variable differ between points; with constant uncertainties
        it is degenerate with the variable's standard deviation.
    standardize : bool, default True
        Fit in per-variable standardised coordinates (robust location and scale from
        the observed data). This makes the default priors scale-free and improves
        sampling geometry. Correlations are invariant; ``mu``, ``chol_stds``, ``cov`` and
        ``vals`` are reported in the original units either way.
    transform : Standardisation, optional
        Use this transform instead of the one derived from the data.
    independent : bool, default False
        Fix the correlation matrix to the identity (the null model of no correlation).
        Used by :meth:`~pybaycor.BayesianCorrelation.null_pvalue` to simulate data under
        the null hypothesis.
    mutable_values : bool, default False
        Store the observed values in :func:`pymc.Data` containers so that
        :func:`set_model_values` can swap in another data set with the same
        uncertainty and censoring pattern without rebuilding the model.
    marginalise_missing : bool, default True
        Integrate out, analytically, the missing entries of every row whose other
        entries are all exact and uncensored: such a row contributes the marginal
        density of its observed entries (a multivariate Normal, or a multivariate
        Student-t with the same ``nu``), and its missing entries are not parameters.
        ``vals`` then holds the conditional mean of those entries given the observed
        ones; :func:`impute_missing` turns them into posterior draws after sampling.
        Rows that contain an uncertain or censored entry always keep latent values.
        With ``False`` every missing entry is sampled as a latent value; the posterior
        is the same, but the model has one more parameter per missing entry.

    Returns
    -------
    model : pymc.Model
        The model, ready for sampling.
    info : ModelInfo
        How the model was built.

    Examples
    --------
    Exact, uncensored data need no latent true values:

    >>> import numpy as np
    >>> from pybaycor import CorrelationData, build_model
    >>> rng = np.random.default_rng(0)
    >>> data = CorrelationData(rng.normal(size=(20, 2)))
    >>> model, info = build_model(data)
    >>> info.case, [rv.name for rv in model.free_RVs]
    ('observed', ['mu_z', 'chol_z'])

    Uncertainties on one variable and an upper limit on the other add latent values:

    >>> data = CorrelationData.from_xy(
    ...     [1.0, 2.0, 3.0, 4.0], [2.1, 3.9, 6.2, 8.1], y_err=0.2, x_censoring=[0, 0, 0, "upper"]
    ... )
    >>> model, info = build_model(data)
    >>> info.case, info.has_latent
    ('augmented', True)

    Missing entries of otherwise exact rows are integrated out, so they add no
    parameters either; the rows are grouped by which variables they observe:

    >>> values = rng.normal(size=(20, 2))
    >>> values[:3, 1] = np.nan
    >>> model, info = build_model(CorrelationData(values))
    >>> info.case, info.n_marginalised, [rv.name for rv in model.free_RVs]
    ('marginal', 3, ['mu_z', 'chol_z'])
    >>> sorted(rv.name for rv in model.observed_RVs)
    ['obs_marginal_10', 'obs_marginal_11']
    """
    hp = dict(DEFAULT_PRIORS)
    if priors:
        unknown = set(priors) - set(DEFAULT_PRIORS)
        if unknown:
            raise ValueError(
                f"Unknown prior keys {sorted(unknown)}; valid: {sorted(DEFAULT_PRIORS)}"
            )
        hp.update(priors)

    n, d = data.shape
    hp = _validate_priors(hp, d)
    if error_scale and not data.has_uncertainties:
        warnings.warn(
            "error_scale=True has no effect because the data have no uncertainties; "
            "the error-scale factors are not added to the model",
            UserWarning,
            stacklevel=2,
        )
        error_scale = False
    if transform is None:
        transform = Standardisation.from_data(data) if standardize else Standardisation.identity(d)
    z = data.standardised(transform)
    loc = pt.as_tensor(transform.loc)
    scale = pt.as_tensor(transform.scale)
    scale_outer = np.outer(transform.scale, transform.scale)

    exact_censored = data.is_exact & data.is_censored
    marginal = _marginal_rows(data, marginalise_missing)
    if not data.is_latent.any():
        case = "observed"
    elif marginal.any() and not data.is_latent[~marginal].any():
        # Exact data with missing entries, all integrated out: nothing is sampled per
        # point.
        case = "marginal"
    elif data.is_latent.all() and not exact_censored.any() and not marginal.any():
        case = "latent"
    else:
        # Mixed fixed/latent entries, or exact censored entries that need the bounded
        # reparameterisation below.
        case = "augmented"

    coords = {
        "point": np.arange(n),
        "feature": list(data.names),
        "feature2": list(data.names),
    }
    summary_vars = ["mu", "chol_stds", "chol_corr"]
    values = _value_arrays(z, marginal)

    def value_tensor(name: str) -> Any:
        """Return the named data array, as a :func:`pymc.Data` container when mutable."""
        return pm.Data(name, values[name]) if mutable_values else values[name]

    # In standardised units the default starting point (means 0, scales of order 1) is
    # already close to the data. In raw units it can be many orders of magnitude away,
    # which gives the sampler a hopeless starting density, so start at the centre and
    # spread of the data instead.
    init_mu = init_stds = init_chol = None
    if not standardize:
        raw = Standardisation.from_data(z)
        init_mu, init_stds = raw.loc, raw.scale
        init_chol = np.diag(raw.scale)[np.tril_indices(d)]  # packed, zero correlation

    with pm.Model(coords=coords) as model:
        # ---- population-level parameters (standardised units) -------------------
        mu_mean, mu_sd = hp["mu"]
        mu_z = pm.Normal("mu_z", mu=mu_mean, sigma=mu_sd, dims="feature", initval=init_mu)
        if independent:
            stds_z = pm.HalfCauchy("stds_z", beta=hp["sigma"], dims="feature", initval=init_stds)
            chol = pt.diag(stds_z)
            corr = pt.eye(d)
        else:
            chol, corr, stds_z = pm.LKJCholeskyCov(
                "chol_z",
                n=d,
                eta=float(hp["eta"]),
                sd_dist=pm.HalfCauchy.dist(beta=hp["sigma"], shape=(d,)),
                compute_corr=True,
                store_in_trace=False,
                initval=init_chol,
            )
        cov_z = chol.dot(chol.T)

        # Public, data-unit versions of everything.
        pm.Deterministic("mu", mu_z * scale + loc, dims="feature")
        pm.Deterministic("chol_stds", stds_z * scale, dims="feature")
        pm.Deterministic("chol_corr", corr, dims=("feature", "feature2"))
        pm.Deterministic("cov", cov_z * scale_outer, dims=("feature", "feature2"))

        nu = None
        if robust:
            nu_minus_one = pm.Exponential("nu_minus_one", lam=float(hp["nu_rate"]))
            nu = pm.Deterministic("nu", nu_minus_one + 1.0)
            summary_vars.append("nu")

        def mv_dist(shape: tuple[int, ...]) -> Any:
            if robust:
                return pm.MvStudentT.dist(nu=nu, mu=mu_z, chol=chol, shape=shape)
            return pm.MvNormal.dist(mu=mu_z, chol=chol, shape=shape)

        # ---- the true values ------------------------------------------------------
        if case == "observed":
            kwargs = {"nu": nu} if robust else {}
            cls = pm.MvStudentT if robust else pm.MvNormal
            cls(
                "obs_z",
                mu=mu_z,
                chol=chol,
                observed=value_tensor("values_z"),
                dims=("point", "feature"),
                **kwargs,
            )
            info = ModelInfo(
                transform,
                robust,
                False,
                case,
                summary_vars,
                hp,
                n,
                d,
                list(data.names),
                independent,
                mutable_values=mutable_values,
                pattern=_data_pattern(data) if mutable_values else None,
                marginalise_missing=marginalise_missing,
            )
            return model, info

        init = _initial_latent(z)
        if case == "latent":
            # Every entry is latent: a proper multivariate RV per point.
            theta = (
                pm.MvStudentT(
                    "theta_z", nu=nu, mu=mu_z, chol=chol, dims=("point", "feature"), initval=init
                )
                if robust
                else pm.MvNormal(
                    "theta_z", mu=mu_z, chol=chol, dims=("point", "feature"), initval=init
                )
            )
        else:
            fixed = pt.as_tensor(value_tensor("fixed_values_z"))
            theta = fixed

        if case == "augmented":
            # Mixture of fixed and latent entries. The latent entries get a proper
            # "pseudo-prior" (so prior sampling and SMC work) whose density is subtracted
            # again inside the potential, leaving exactly the multivariate density on the
            # assembled rows. Entries that are exact *and* censored are reparameterised
            # so that they always respect their censoring bounds.
            extra_logp = []

            free = _free_mask(z, marginal)
            if free.any():
                idx = np.nonzero(free)
                col_scale = Standardisation.from_data(z).scale
                pseudo_sd = np.where(
                    z.is_missing[idx], col_scale[idx[1]], np.maximum(z.sigma[idx], 1e-3)
                )
                raw = pm.Normal(
                    "theta_free",
                    mu=value_tensor("free_init_z"),
                    sigma=pseudo_sd,
                    shape=int(free.sum()),
                    initval=init[idx],
                )
                theta = pt.set_subtensor(theta[idx], raw)
                extra_logp.append(-pm.logp(raw, raw).sum())

            bounded = z.is_latent & z.is_exact & z.is_censored
            for kind, mask in (
                ("upper", bounded & z.is_upper_limit),
                ("lower", bounded & z.is_lower_limit),
                ("interval", bounded & z.is_interval),
            ):
                if not mask.any():
                    continue
                idx = np.nonzero(mask)
                raw = pm.Normal(f"theta_{kind}_raw", mu=0.0, sigma=1.0, shape=int(mask.sum()))
                extra_logp.append(-pm.logp(raw, raw).sum())
                if kind == "upper":
                    val = z.upper[idx] - pt.exp(raw)
                    jac = raw
                elif kind == "lower":
                    val = z.lower[idx] + pt.exp(raw)
                    jac = raw
                else:
                    width = z.upper[idx] - z.lower[idx]
                    val = z.lower[idx] + width * pt.sigmoid(raw)
                    jac = pt.log(width) - pt.softplus(-raw) - pt.softplus(raw)
                theta = pt.set_subtensor(theta[idx], val)
                extra_logp.append(jac.sum())

            # The rows whose missing entries are integrated out enter below instead.
            keep = np.nonzero(~marginal)[0]
            rows_theta = theta[keep] if marginal.any() else theta
            pm.Potential(
                "latent_logp",
                pm.logp(mv_dist((keep.size, d)), rows_theta).sum() + pt.sum(pt.stack(extra_logp)),
            )

        # ``theta`` enters the densities; ``reported`` is what ``vals`` shows. They differ
        # in the integrated-out entries, which ``theta`` does not have.
        reported = theta
        if marginal.any():
            # Rows whose missing entries are integrated out: one observed variable per
            # missingness pattern, holding the marginal density of the observed
            # entries. When nothing else is latent, the complete rows are simply the
            # pattern without missing entries.
            direct = np.ones(n, dtype=bool) if case == "marginal" else marginal
            for rows, obs, mis in _pattern_groups(~z.is_missing, np.nonzero(direct)[0]):
                if obs.size == 0:
                    # Nothing observed: no density, and the expected value is the mean.
                    reported = pt.set_subtensor(reported[rows], mu_z)
                    continue
                x_obs = fixed[rows[:, None], obs[None, :]]
                mu_obs = mu_z[obs]
                if mis.size == 0:
                    params = {"chol": chol}
                else:
                    cov_obs = cov_z[obs[:, None], obs[None, :]]
                    params = {"scale" if robust else "cov": cov_obs}
                if robust:
                    params["nu"] = nu
                pattern = "".join("0" if j in mis else "1" for j in range(d))
                (pm.MvStudentT if robust else pm.MvNormal)(
                    f"{MARGINAL_PREFIX}{pattern}", mu=mu_obs, observed=x_obs, **params
                )
                if mis.size:
                    # E[x_M | x_O] = mu_M + Sigma_MO Sigma_OO^-1 (x_O - mu_O), for the
                    # Normal and for the Student-t alike.
                    gain = pt.linalg.solve(cov_obs, cov_z[obs[:, None], mis[None, :]])
                    expected = mu_z[mis] + (x_obs - mu_obs).dot(gain)
                    reported = pt.set_subtensor(reported[rows[:, None], mis[None, :]], expected)

        pm.Deterministic("vals", reported * scale + loc, dims=("point", "feature"))

        # ---- error scaling ---------------------------------------------------------
        if error_scale:
            f = pm.LogNormal(
                "error_scale", mu=0.0, sigma=float(hp["error_scale_sd"]), dims="feature"
            )
            summary_vars.append("error_scale")

        def scaled(s: np.ndarray, cols: np.ndarray) -> Any:
            return s * f[cols] if error_scale else pt.as_tensor(s)

        # ---- observation channels for uncertain entries ---------------------------
        unc = z.is_uncertain
        sym_obs = unc & z.is_observed & ~z.is_asymmetric
        if sym_obs.any():
            idx = np.nonzero(sym_obs)
            pm.Normal(
                "obs_z",
                mu=theta[idx],
                sigma=scaled(z.sigma[idx], idx[1]),
                observed=value_tensor("obs_values_z"),
            )

        def measurement_scales(idx: tuple[Any, ...]) -> tuple[Any, Any]:
            # Scales of the measurement below and above the true value. A quoted
            # x (+sigma_upper, -sigma_lower) says the true value may lie up to about
            # sigma_upper above x, i.e. the measurement up to sigma_upper *below* the
            # true value: the two uncertainties swap sides when the distribution is
            # written for the measurement given the true value.
            return (
                scaled(z.sigma_upper[idx], idx[1]),
                scaled(z.sigma_lower[idx], idx[1]),
            )

        asym_obs = unc & z.is_observed & z.is_asymmetric
        if asym_obs.any():
            idx = np.nonzero(asym_obs)
            pm.Potential(
                "obs_asym_logp",
                twopiece_logp(
                    value_tensor("asym_values_z"),
                    theta[idx],
                    *measurement_scales(idx),
                ).sum(),
            )

        up = unc & z.is_upper_limit
        if up.any():
            idx = np.nonzero(up)
            pm.Potential(
                "obs_upper_logp",
                twopiece_logcdf(
                    z.upper[idx],
                    theta[idx],
                    *measurement_scales(idx),
                ).sum(),
            )

        lo = unc & z.is_lower_limit
        if lo.any():
            idx = np.nonzero(lo)
            pm.Potential(
                "obs_lower_logp",
                twopiece_logsf(
                    z.lower[idx],
                    theta[idx],
                    *measurement_scales(idx),
                ).sum(),
            )

        iv = unc & z.is_interval
        if iv.any():
            idx = np.nonzero(iv)
            s_below, s_above = measurement_scales(idx)
            lcdf_hi = twopiece_logcdf(z.upper[idx], theta[idx], s_below, s_above)
            lcdf_lo = twopiece_logcdf(z.lower[idx], theta[idx], s_below, s_above)
            pm.Potential("obs_interval_logp", pm.math.logdiffexp(lcdf_hi, lcdf_lo).sum())

    info = ModelInfo(
        transform,
        robust,
        error_scale,
        case,
        summary_vars,
        hp,
        n,
        d,
        list(data.names),
        independent,
        mutable_values=mutable_values,
        pattern=_data_pattern(data) if mutable_values else None,
        marginalise_missing=marginalise_missing,
        n_marginalised=int(data.is_missing[marginal].sum()),
    )
    return model, info
