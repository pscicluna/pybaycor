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
Each of these variables has its own dimensions, ``point_<pattern>`` (the indices of its
rows in the data) and ``feature_<pattern>`` (the names of the observed variables), so
that the observed data and a pointwise log-likelihood can be mapped back to the rows.

The number of ``obs_marginal_*`` variables is the number of distinct missingness
patterns among the integrated-out rows, at most ``2**n_dim - 1``. Each has its own
factorisation of a sub-matrix of the covariance, so the size of the model graph and the
time to compile it grow with the number of patterns (and not with the number of rows
that share a pattern). By default (``marginalise_missing="auto"``) the entries are
therefore integrated out only when there are at most :data:`MAX_AUTO_PATTERNS`
patterns; otherwise, and with ``marginalise_missing=False``, every missing entry is
sampled as a latent value, as in pybaycor 0.3. ``ModelInfo.marginalise_missing`` says
which of the two a model uses. See ``marginalise_missing`` in :func:`build_model`.

The integrated-out entries are not part of the model graph. The model records which
they are in the constant data ``integrated_out`` (:data:`INTEGRATED_OUT_MASK`,
``dims=("point", "feature")``; for an integrated-out entry 1 in a Normal model and 2
in a robust one, 0 elsewhere), which every sampler
stores in the ``constant_data`` group of the trace, and ``vals`` as computed by the
model is ``NaN`` there. :func:`impute_missing` fills them in after sampling, with one
draw per posterior sample from the conditional distribution of the missing entries
given the observed ones. It needs only the trace. :func:`pybaycor.fit_model` (and
therefore :meth:`pybaycor.BayesianCorrelation.fit`) calls it, so its result has no
``NaN``; a trace sampled by calling PyMC directly has them until
:func:`impute_missing` is called. The attribute
``posterior["vals"].attrs["integrated_out_values"]`` (:data:`IMPUTATION_ATTR`) records
what those entries hold: ``"conditional_draw"`` or, for a point estimate,
``"conditional_mean"``; ``"not_imputed"`` or ``"failed"`` while they are still ``NaN``
after a fit with ``impute=False`` or a failed attempt. A trace sampled with PyMC
directly has no such attribute.

The two formulations have the same posterior, so methods that sample it exactly give
the same results. A MAP estimate and a variational approximation are not the same in
both: see ``marginalise_missing`` in :func:`build_model`.
"""

from __future__ import annotations

import os
import warnings
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import xarray as xr
from pymc.distributions.dist_math import normal_lccdf, normal_lcdf

from .data import CorrelationData, Standardisation

__all__ = [
    "DEFAULT_PRIORS",
    "IMPUTATION_ATTR",
    "INTEGRATED_OUT_MASK",
    "MARGINAL_PREFIX",
    "MAX_AUTO_PATTERNS",
    "ModelInfo",
    "build_model",
    "impute_missing",
    "set_model_values",
]

#: Prefix of the observed variables that hold the rows whose missing entries are
#: integrated out; the suffix is the missingness pattern (``1`` = observed).
MARGINAL_PREFIX = "obs_marginal_"

#: Name of the constant data (``dims=("point", "feature")``) that mark the missing
#: entries that are integrated out: 0 for an entry that is not, and for one that is, 1
#: in a Normal model and 2 in a robust (Student-t) model, so that the trace also records
#: which conditional distribution its missing values have. It is part of every model
#: that integrates entries out and is stored in the ``constant_data`` group of its
#: traces, which is what lets :func:`impute_missing` work from a trace alone. It is a
#: record only: the model graph does not read it, so replacing it with
#: :func:`pymc.set_data` changes what the traces say, not the model.
INTEGRATED_OUT_MASK = "integrated_out"
_NORMAL_CODE = 1
_ROBUST_CODE = 2
# Internal code of an entry of a boolean mask (as stored by a development version of
# this module): integrated out, by a model whose family the mask does not record.
_ANY_CODE = -1

#: Name of the attribute of ``posterior["vals"]`` that says what the integrated-out
#: entries hold: ``"conditional_draw"`` (one draw per posterior sample from the
#: conditional distribution of the missing entries), ``"conditional_mean"`` (its mean;
#: used for point estimates), ``"not_imputed"`` (:func:`pybaycor.fit_model` was called
#: with ``impute=False``) or ``"failed"`` (the draws were attempted after the fit and
#: failed). With the last two the entries are ``NaN``, as the model computed them. So
#: they are in a trace without the attribute that has the mask
#: (:data:`INTEGRATED_OUT_MASK`): one sampled with PyMC directly, which nothing can
#: mark; it is read like ``"not_imputed"``.
IMPUTATION_ATTR = "integrated_out_values"
_DRAW, _MEAN = "conditional_draw", "conditional_mean"
_NOT_IMPUTED = "not_imputed"
_FAILED = "failed"

# The errors that count as a numerical failure of the conditional draws: they are
# reported as a warning and leave the fit intact. Anything else is a programming error
# and propagates.
_IMPUTATION_ERRORS = (ValueError, np.linalg.LinAlgError, MemoryError)
# First words of the seed of the draws made on the fly by the functions that read an
# unfilled trace; the rest identifies the trace (see _report_seed).
_REPORT_STREAM = (0x70796263, 0x76616C73)
# Relative tolerance within which the entries of 'vals' that the model did not sample
# count as equal between posterior samples.
_SAME_RTOL = 1e-12
_PACKAGE_DIR = os.path.dirname(__file__) + os.sep

#: With ``marginalise_missing="auto"`` (the default) the missing entries of otherwise
#: exact rows are integrated out when those rows have at most this many distinct
#: missingness patterns, and sampled as latent values otherwise: every pattern adds an
#: observed variable to the model, and the time to compile it grows in proportion (see
#: :func:`build_model`).
MAX_AUTO_PATTERNS = 10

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
        ``"latent"``: every entry has a latent true value (classic hierarchical model;
        no entry is exact, and missing entries are sampled with their rows);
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
        out analytically instead of being sampled. This is the formulation the model
        uses: with ``marginalise_missing="auto"`` in :func:`build_model` it is the
        choice that was made for the data.
    n_marginalised : int
        The number of missing entries that are integrated out. The number of latent
        values the model samples is ``CorrelationData.n_latent - n_marginalised``.
    n_patterns : int
        The number of distinct missingness patterns among the rows whose missing
        entries can be integrated out (rows with nothing observed not counted), whether
        or not they are: the number that ``marginalise_missing="auto"`` compares with
        :data:`MAX_AUTO_PATTERNS`.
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
    n_patterns: int = 0

    @property
    def has_latent(self) -> bool:
        """Whether the trace contains the inferred true values ``vals``."""
        return self.case != "observed"


# --------------------------------------------------------------------------- densities
def twopiece_logp(x: Any, mu: Any, s_below: Any, s_above: Any) -> Any:
    """Log-density of the two-piece ("split") Normal of ``x`` around the location ``mu``.

    ``s_below`` is the scale where ``x`` is below ``mu`` and ``s_above`` the scale where
    ``x`` is above it. The density is continuous at ``mu`` and integrates to one:
    ``f(x) = 2 / (s_below + s_above) * phi((x - mu) / s)`` with ``s = s_below`` for
    ``x < mu`` and ``s = s_above`` otherwise, so the probability of ``x < mu`` is
    ``s_below / (s_below + s_above)``. It reduces to the Normal when the scales are equal.

    The names refer to the argument ``x`` of the density, not to a quoted uncertainty.
    In the model ``x`` is the measurement and ``mu`` the true value, and a quoted
    ``x (+sigma_upper, -sigma_lower)`` has ``s_below = sigma_upper`` and
    ``s_above = sigma_lower``.

    Examples
    --------
    The arguments may be numbers or PyTensor variables; ``.eval()`` computes the result:

    >>> import numpy as np
    >>> from scipy import stats
    >>> from pybaycor.model import twopiece_logp
    >>> bool(np.isclose(twopiece_logp(0.3, 0.0, 1.0, 1.0).eval(), stats.norm.logpdf(0.3)))
    True
    """
    s = pt.switch(pt.lt(x, mu), s_below, s_above)
    z = (x - mu) / s
    return pt.log(2.0) - pt.log(s_below + s_above) - 0.5 * z**2 - np.log(_SQRT_2PI)


def twopiece_logcdf(x: Any, mu: Any, s_below: Any, s_above: Any) -> Any:
    """Log of ``P(X <= x)`` for the two-piece Normal (see :func:`twopiece_logp`).

    ``s_below`` and ``s_above`` are the scales where ``X`` is below and above ``mu``.
    """
    w_below = 2.0 * s_below / (s_below + s_above)
    w_above = 2.0 * s_above / (s_below + s_above)
    below = pt.log(w_below) + normal_lcdf(mu, s_below, x)
    above = pt.log1p(-w_above * pt.exp(normal_lccdf(mu, s_above, x)))
    return pt.switch(pt.lt(x, mu), below, above)


def twopiece_logsf(x: Any, mu: Any, s_below: Any, s_above: Any) -> Any:
    """Log of ``P(X > x)`` for the two-piece Normal (see :func:`twopiece_logp`).

    ``s_below`` and ``s_above`` are the scales where ``X`` is below and above ``mu``.
    """
    w_below = 2.0 * s_below / (s_below + s_above)
    w_above = 2.0 * s_above / (s_below + s_above)
    below = pt.log1p(-w_below * pt.exp(normal_lcdf(mu, s_below, x)))
    above = pt.log(w_above) + normal_lccdf(mu, s_above, x)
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
    exact and uncensored (including rows with every entry missing). The exception is a
    data set in which every entry is uncertain or missing: it keeps the classic
    hierarchical structure (case ``"latent"``, one multivariate ``theta_z`` per point),
    in which a row with every entry missing is sampled from the population
    distribution like any other row.
    """
    none = np.zeros(data.n_points, dtype=bool)
    if not marginalise_missing:
        return none
    if data.is_latent.all() and not (data.is_exact & data.is_censored).any():
        return none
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


def _resolve_marginalise(data: CorrelationData, setting: Any) -> tuple[bool, int]:
    """Turn the ``marginalise_missing`` argument into the formulation to use.

    Returns ``(marginalise, n_patterns)``, where ``n_patterns`` is the number of
    distinct missingness patterns, with something observed, among the rows whose
    missing entries can be integrated out. ``"auto"`` integrates out when there are at
    most :data:`MAX_AUTO_PATTERNS` of them, and says so when it does not.
    """
    if isinstance(setting, str):
        if setting != "auto":
            raise ValueError(f"marginalise_missing must be True, False or 'auto'; got {setting!r}")
    elif not isinstance(setting, (bool, np.bool_)):
        raise TypeError(f"marginalise_missing must be True, False or 'auto'; got {setting!r}")
    eligible = _marginal_rows(data, True)
    groups = _pattern_groups(~data.is_missing, np.nonzero(eligible)[0])
    n_patterns = sum(1 for _, obs, _ in groups if obs.size)
    if isinstance(setting, str):
        if n_patterns <= MAX_AUTO_PATTERNS:
            return True, n_patterns
        warnings.warn(
            f"The rows with missing entries have {n_patterns} distinct patterns of missing "
            f"entries, more than {MAX_AUTO_PATTERNS}, so the missing values are sampled as "
            "latent values and not integrated out (the posterior is the same). "
            "marginalise_missing=False chooses this without the message; "
            "marginalise_missing=True integrates them out, which samples fewer parameters "
            "but takes about 2 to 5 seconds per pattern to compile.",
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        return False, n_patterns
    if setting and n_patterns > MAX_AUTO_PATTERNS:
        warnings.warn(
            f"The rows whose missing entries are integrated out have {n_patterns} "
            "distinct patterns of missing entries, and the model has one observed "
            "variable for each. Compiling it takes time in proportion (about 2 to 5 "
            "seconds per pattern, minutes for about 50 patterns of 8 variables); once "
            "compiled it is fast. marginalise_missing=False gives a model that compiles in "
            "seconds but samples one parameter per missing entry.",
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
    return bool(setting), n_patterns


def _integrated_out(data: CorrelationData, info: ModelInfo) -> np.ndarray:
    """Mask of the entries of ``data`` that the model of ``info`` integrates out."""
    return _marginal_rows(data, info.marginalise_missing)[:, None] & data.is_missing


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


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a^-1 b`` for stacks of symmetric matrices ``a``, also when one is singular.

    A posterior draw with an exactly singular covariance of the observed entries makes
    :func:`numpy.linalg.solve` raise for the whole stack; the pseudo-inverse is used
    instead in that case.
    """
    try:
        return np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(a, hermitian=True) @ b


def _sample_view(vals: xr.DataArray) -> tuple[xr.DataArray, list[str]]:
    """``vals`` with its dimensions in the order (sample dimensions, point, feature)."""
    sample_dims = [str(dd) for dd in vals.dims if dd not in ("point", "feature")]
    return vals.transpose(*sample_dims, "point", "feature"), sample_dims


def _check_dims(array: Any, name: str, dims: tuple[str, ...]) -> None:
    """Raise ``ValueError`` if a trace variable lacks one of the dimensions it needs."""
    absent = [dd for dd in dims if dd not in array.dims]
    if absent:
        raise ValueError(
            f"{name} in the trace has the dimensions {tuple(map(str, array.dims))}; it needs "
            f"{list(dims)} for the integrated-out missing values to be filled in"
        )


def _label_kind(labels: np.ndarray) -> str:
    """Name the type of coordinate labels, for error messages."""
    kind = np.asarray(labels).dtype.kind
    if kind in "iu":
        return "integers"
    if kind in "US":
        return "strings"
    return f"of type {np.asarray(labels).dtype}"


def _aligned_mask(
    mask: xr.DataArray, vals: xr.DataArray | None, name: str, short: str
) -> np.ndarray:
    """``mask`` (dims ``point``, ``feature``) in the order of the coordinates of ``vals``.

    Wherever both carry a ``point`` or ``feature`` coordinate the mask is selected by
    label, so that a posterior whose points or variables were reordered on its own, or
    of which only some points were kept, is paired with the right entries; otherwise
    the two are paired by position. ``ValueError`` if the labels do not match one to
    one, or if ``vals`` holds only some of the variables.
    """
    if vals is not None:
        for dim in ("point", "feature"):
            if dim not in vals.dims or dim not in vals.coords or dim not in mask.coords:
                continue
            want, have = vals[dim].to_numpy(), mask[dim].to_numpy()
            if want.shape == have.shape and np.array_equal(want, have):
                continue
            unique = np.unique(have).size == have.size and np.unique(want).size == want.size
            if not unique or not np.isin(want, have).all():
                kinds = _label_kind(want), _label_kind(have)
                types = (
                    f" (the labels of 'vals' are {kinds[0]}, those of {short} are {kinds[1]})"
                    if kinds[0] != kinds[1]
                    else ""
                )
                raise ValueError(
                    f"The '{dim}' labels of 'vals' in the posterior and of {name} differ and "
                    f"cannot be matched one to one{types}, so the integrated-out entries "
                    "cannot be identified. Select or reorder the whole trace, not the "
                    "posterior group alone"
                )
            if dim == "feature" and want.size != have.size:
                raise ValueError(
                    f"'vals' in the posterior has {want.size} of the {have.size} variables "
                    f"of {name}. The integrated-out missing values cannot be filled in for "
                    "a subset of the variables, because their conditional distribution "
                    "depends on every observed variable of the row: fill the whole trace "
                    "first, then select"
                )
            mask = mask.sel({dim: want})
    return np.asarray(mask.transpose("point", "feature").to_numpy())


def _trace_mask(idata: Any, vals: xr.DataArray | None = None) -> np.ndarray | None:
    """Return the codes of the integrated-out entries stored in the trace, or ``None``.

    The result has shape ``(n_points, n_dim)`` and is 0 where an entry was not
    integrated out; see :data:`INTEGRATED_OUT_MASK` for the other values (a boolean
    mask gives -1: integrated out, family not recorded). With ``vals``, the stored mask
    is put in the order of the ``point`` and ``feature`` coordinates of ``vals``
    wherever both carry such a coordinate, so that a posterior whose points or
    variables were reordered on its own, or of which only some points were kept, is
    still paired with the right entries. Without coordinates the two are paired by
    position.

    ``ValueError`` if the stored values are not 0, 1 or 2, if the labels of the two do
    not agree, or if ``vals`` holds only some of the variables: the conditional
    distribution of a missing entry depends on every observed variable of its row.
    """
    try:
        stored = idata["constant_data"][INTEGRATED_OUT_MASK]
    except (KeyError, TypeError):
        return None
    name = f"constant_data['{INTEGRATED_OUT_MASK}']"
    _check_dims(stored, name, ("point", "feature"))
    values = _aligned_mask(stored, vals, name, "the mask")
    if values.dtype == bool:
        return np.where(values, _ANY_CODE, 0)
    allowed = (0, _NORMAL_CODE, _ROBUST_CODE)
    if values.dtype.kind not in "iuf" or not np.isin(values, allowed).all():
        raise ValueError(
            f"{name} must hold 0 (not integrated out), {_NORMAL_CODE} (Normal model) or "
            f"{_ROBUST_CODE} (robust model); it has other values, so the integrated-out "
            "entries cannot be identified. Pass data and info for a trace whose mask was "
            "replaced"
        )
    return values.astype(int)


def _square(array: xr.DataArray, name: str) -> xr.DataArray:
    """``array`` with its ``feature2`` axis in the order of its ``feature`` axis.

    Selecting or reordering ``feature`` in a posterior leaves ``feature2`` as it was,
    and pairing the two axes of a covariance by position would then use the wrong
    elements. ``ValueError`` if the two axes do not hold the same variables. If only
    one of the two axes has labels they are paired by position, with a warning.
    """
    _check_dims(array, name, ("feature", "feature2"))
    labelled = "feature" in array.coords and "feature2" in array.coords
    if not labelled and ("feature" in array.coords or "feature2" in array.coords):
        # One of the two axes lost its labels, so whether they are in the same order
        # cannot be checked.
        warnings.warn(
            f"{name} in the posterior has labels along only one of 'feature' and "
            "'feature2'; its two axes are paired by position. If the variables of the "
            "posterior were reordered, the values filled in are wrong: fill the trace "
            "before reordering it.",
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
    first = array["feature"].to_numpy() if labelled else None
    second = array["feature2"].to_numpy() if labelled else None
    if array.sizes["feature"] != array.sizes["feature2"] or (
        labelled and set(first.tolist()) != set(second.tolist())
    ):
        raise ValueError(
            f"{name} in the posterior has {array.sizes['feature']} variables along 'feature' "
            f"and {array.sizes['feature2']} along 'feature2', or different ones: the "
            "posterior was subset along one of the two. The integrated-out missing "
            "values need the covariance of all the variables: fill the whole trace "
            "first, then select"
        )
    if labelled and not np.array_equal(first, second):
        if np.unique(first).size != first.size:
            raise ValueError(
                "The 'feature' labels of the posterior are not unique, so the two axes of "
                f"{name} cannot be matched"
            )
        array = array.sel(feature2=first)
    return array


def _aligned_parameters(post: Any, robust: bool) -> tuple[Any, Any, Any]:
    """``mu``, ``cov`` and ``nu`` (``None`` unless ``robust``) of a posterior group.

    ``cov`` is rebuilt from ``chol_stds`` and ``chol_corr`` if the trace lacks it, and
    ``nu`` from ``nu_minus_one``. The second axis of ``cov`` is put in the order of the
    first, which ``mu`` and ``vals`` share (see :func:`_square`). ``ValueError`` if a
    variable is absent or the two axes do not hold the same variables.
    """
    absent = []
    cov = nu = None
    if "mu" not in post:
        absent.append("mu")
    if "cov" in post:
        cov = _square(post["cov"], "'cov'")
    elif "chol_stds" in post and "chol_corr" in post:
        _check_dims(post["chol_stds"], "'chol_stds'", ("feature",))
        corr = _square(post["chol_corr"], "'chol_corr'")
        stds = post["chol_stds"]
        other = stds.rename(feature="feature2")
        if "feature2" in corr.coords and "feature2" in other.coords:
            other = other.assign_coords(feature2=corr["feature2"].to_numpy())
        cov = corr * stds * other
    else:
        absent.append("cov")
    if robust:
        if "nu" in post:
            nu = post["nu"]
        elif "nu_minus_one" in post:
            nu = post["nu_minus_one"] + 1.0
        else:
            absent.append("nu")
    if absent:
        required = ["mu", "cov", "vals"] + (["nu"] if robust else [])
        raise ValueError(
            "Drawing the integrated-out missing values needs the posterior variables "
            f"{required} (or 'chol_stds' and 'chol_corr' in place of 'cov', "
            f"'nu_minus_one' in place of 'nu'); the trace lacks {absent}"
        )
    _check_dims(post["mu"], "'mu'", ("feature",))
    return post["mu"], cov, nu


def _conditional_values(
    post: Any,
    mask: np.ndarray,
    *,
    robust: bool,
    rng: np.random.Generator,
    draw: bool,
) -> xr.DataArray:
    """``post["vals"]`` with its integrated-out entries drawn (or set to their mean).

    ``post`` is the posterior group (a dataset or a tree node) and ``mask`` marks the
    integrated-out entries (``(n_points, n_dim)``). The observed entries of their rows
    are read from ``vals``, in which they are the same for every sample. Nothing is
    modified; the returned array has the dimensions and coordinates of ``post["vals"]``
    and carries :data:`IMPUTATION_ATTR`.
    """
    if "vals" not in post:
        raise ValueError("The posterior has no 'vals' to fill in")
    original = post["vals"]
    _check_dims(original, "'vals'", ("point", "feature"))
    mu_da, cov_da, nu_da = _aligned_parameters(post, robust)
    n, d = original.sizes["point"], original.sizes["feature"]
    mask = np.asarray(mask) != 0
    if mask.shape != (n, d):
        raise ValueError(
            f"The mask of integrated-out entries has shape {mask.shape}, but 'vals' in the "
            f"trace has {n} points and {d} variables"
        )
    # Everything is brought to the order (sample dimensions, point, feature), with the
    # sample dimensions sorted by name, so that the parameters and the values of one
    # posterior draw are paired, and one seed gives the same values, whatever the
    # order of the dimensions in the trace.
    sample_dims = sorted(str(dd) for dd in mu_da.dims if dd != "feature")
    shape = tuple(mu_da.sizes[dd] for dd in sample_dims)
    if cov_da.sizes["feature"] != d or mu_da.sizes["feature"] != d:
        raise ValueError(
            f"'vals' in the trace has {d} variables, but 'mu' has {mu_da.sizes['feature']} "
            f"and 'cov' {cov_da.sizes['feature']}"
        )
    mu = mu_da.transpose(*sample_dims, "feature").to_numpy().reshape(-1, d)
    cov = cov_da.transpose(*sample_dims, "feature", "feature2").to_numpy().reshape(-1, d, d)
    nu = None
    if nu_da is not None:
        nu = nu_da.transpose(*sample_dims).to_numpy().reshape(-1)
    template = original.transpose(*sample_dims, "point", "feature")
    vals = np.array(template.to_numpy(), dtype=float).reshape(-1, n, d)
    n_samples = mu.shape[0]
    # The observed entries of a row with integrated-out entries are exact, hence equal
    # in every sample.
    values = vals[0].copy()
    # The linear algebra is done in units of each draw's population standard
    # deviations, on the correlation matrix, and the result is scaled back. In data
    # units the symmetric eigendecomposition below has an absolute error of the order
    # of the largest variance times the machine precision, which wipes out the
    # variance of a variable whose scale is 1e8 times smaller than another's.
    sd = np.sqrt(np.clip(np.diagonal(cov, axis1=-2, axis2=-1), 0.0, None))
    sd = np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
    corr = cov / (sd[:, :, None] * sd[:, None, :])

    for rows, obs, mis in _pattern_groups(~mask, np.nonzero(mask.any(axis=1))[0]):
        n_obs, shape_out = obs.size, (n_samples, rows.size, mis.size)
        corr_mm = corr[:, mis[:, None], mis[None, :]]
        if n_obs:
            corr_oo = corr[:, obs[:, None], obs[None, :]]
            corr_om = corr[:, obs[:, None], mis[None, :]]
            x_obs = values[rows[:, None], obs[None, :]]
            if not np.all(np.isfinite(x_obs)):
                raise ValueError(
                    "'vals' in the trace is not finite at observed entries of the rows whose "
                    "missing entries were integrated out, so their conditional distribution "
                    "cannot be formed"
                )
            resid = (x_obs[None] - mu[:, None, obs]) / sd[:, None, obs]
            gain = _solve(corr_oo, corr_om)
            mean = resid @ gain
            cond = corr_mm - np.swapaxes(corr_om, -1, -2) @ gain
            # Mahalanobis distance of the observed part of each row.
            solved = _solve(corr_oo, np.swapaxes(resid, -1, -2))
            delta = np.sum(resid * np.swapaxes(solved, -1, -2), axis=-1)
        else:
            mean = np.zeros(shape_out)
            cond = corr_mm
            delta = np.zeros(shape_out[:2])
        if draw:
            # A square root from the symmetric eigendecomposition, with the eigenvalues
            # clipped at zero: unlike a Cholesky factorisation it exists when a posterior
            # draw has a (numerically) singular conditional covariance, for which
            # rounding can make the smallest eigenvalue slightly negative. The matrix is
            # first brought to unit diagonal, for the reason given above: a missing
            # entry that the observed ones determine almost exactly has a conditional
            # variance far below that of the others.
            cond = 0.5 * (cond + np.swapaxes(cond, -1, -2))
            width = np.sqrt(np.clip(np.diagonal(cond, axis1=-2, axis2=-1), 0.0, None))
            unit = np.where(width > 0, width, 1.0)
            eigval, eigvec = np.linalg.eigh(cond / (unit[:, :, None] * unit[:, None, :]))
            root = eigvec * np.sqrt(np.clip(eigval, 0.0, None))[:, None, :]
            root = root * width[:, :, None]
            noise = rng.normal(size=shape_out) @ np.swapaxes(root, -1, -2)
            if nu is not None:
                dof = nu[:, None] + n_obs
                mixing = rng.chisquare(np.broadcast_to(dof, shape_out[:2]))
                noise = noise * np.sqrt((nu[:, None] + delta) / mixing)[..., None]
            mean = mean + noise
        vals[:, rows[:, None], mis[None, :]] = mu[:, None, mis] + mean * sd[:, None, mis]

    bad = ~np.isfinite(vals[:, mask])
    if bad.any():
        # Not a result to store and mark as filled: a posterior sample with a
        # non-finite mean, covariance or degrees of freedom gives it.
        raise ValueError(
            f"{int(bad.any(axis=1).sum())} of the {n_samples} posterior samples give "
            "non-finite values for the integrated-out missing entries ('mu', 'cov' or "
            "'nu' is not finite there)"
        )
    filled = template.copy(data=vals.reshape(*shape, n, d)).transpose(*original.dims)
    filled.attrs[IMPUTATION_ATTR] = _DRAW if draw else _MEAN
    return filled


def _impute(
    idata: Any,
    data: CorrelationData | None = None,
    info: ModelInfo | None = None,
    *,
    rng: np.random.Generator,
    draw: bool,
    robust: bool | None = None,
    force: bool = True,
) -> Any:
    """Implement :func:`impute_missing`; ``robust`` overrides what is inferred."""
    post = idata["posterior"]
    if "vals" not in post:
        return idata
    if (data is None) != (info is None):
        raise TypeError("Pass both data and info, or neither")
    _check_dims(post["vals"], "'vals'", ("point", "feature"))
    codes = _trace_mask(idata, post["vals"])
    has_nu = "nu" in post or "nu_minus_one" in post
    view, sample_dims = _sample_view(post["vals"])
    array = view.to_numpy()
    array = array.reshape(-1, *array.shape[len(sample_dims) :])
    # The entries the model left empty: NaN in every sample.
    is_nan = np.isnan(array)
    empty = is_nan.all(axis=0) & bool(array.shape[0])
    given = None
    if data is not None and info is not None:
        if data.shape != (info.n_points, info.n_dim):
            raise ValueError(
                f"The data have shape {data.shape}, but the model was built from data of "
                f"shape {(info.n_points, info.n_dim)}"
            )
        # In the order of the model (points 0, 1, ...; the variables of the data), put
        # in the order of the trace like the stored mask, so that the two can be
        # compared entry by entry.
        given_da = xr.DataArray(
            _integrated_out(data, info),
            dims=("point", "feature"),
            coords={"point": np.arange(info.n_points), "feature": list(data.names)},
        )
        given = _aligned_mask(given_da, post["vals"], "the data", "the data")
    # Entries with a value in every sample that is the same in every sample: observed
    # values (or the conditional means of a single-sample trace).
    constant = ~is_nan.any(axis=0) & bool(array.shape[0])
    if array.shape[0]:
        constant &= np.isclose(array, array[:1], rtol=_SAME_RTOL, atol=0.0).all(axis=0)
    stored_robust = None
    mask = None
    from_data = False
    if codes is not None:
        mask = codes != 0
        if (codes == _ROBUST_CODE).any():
            stored_robust = True
        elif (codes == _NORMAL_CODE).any():
            stored_robust = False
        if mask.shape == empty.shape and (empty & ~mask).any():
            # The stored mask does not cover the entries the model left empty: it is
            # not the one the model was built with (pymc.set_data can replace it; it
            # is a record that the graph does not read).
            if given is None:
                raise ValueError(
                    f"constant_data['{INTEGRATED_OUT_MASK}'] marks {int(mask.sum())} "
                    f"entries, but {int((empty & ~mask).sum())} other entries of 'vals' are "
                    "NaN in every sample: the mask is not that of the model the trace "
                    "comes from (was it replaced with pymc.set_data?). Pass data and info "
                    "to identify the integrated-out entries"
                )
            mask, stored_robust = None, None
        elif given is not None and mask.shape == given.shape and not np.array_equal(mask, given):
            # The data and the description of the model say other entries were
            # integrated out than the trace does. The one case in which they are to be
            # followed is a stored mask that also marks observed values (it was replaced
            # with pymc.set_data, and the fit refused to fill the trace): every entry
            # the data mark is marked in the trace as well, and every other entry the
            # trace marks holds the same value in every sample. Anything else is data
            # that are not those of the fit, and following either could replace
            # observed values or leave integrated-out ones empty.
            extra = mask & ~given
            if (given & ~mask).any() or not constant[extra].all():
                raise ValueError(
                    f"The data and info mark {int(given.sum())} entries as integrated out "
                    f"and constant_data['{INTEGRATED_OUT_MASK}'] of the trace marks "
                    f"{int(mask.sum())}; they disagree on {int((given != mask).sum())} "
                    "entries, so the data or the description of the model are not those "
                    "of the fit the trace comes from. Pass the data and info of that fit, "
                    "or neither"
                )
            mask, stored_robust = None, None
    if mask is None and given is not None:
        mask = given
        from_data = True
    if from_data and mask.shape == empty.shape:
        # The data and info alone say which entries were integrated out. They must
        # cover the entries the model left empty; and in a trace that still has empty
        # entries to fill (unless force=True), every entry they mark must be empty in
        # some sample: one with a value in every sample is an observed or sampled
        # value, not to be replaced.
        uncovered = int((empty & ~mask).sum())
        held = int((mask & ~is_nan.any(axis=0)).sum())
        if uncovered:
            raise ValueError(
                f"The data and info do not describe the trace: {uncovered} entries of "
                "'vals' that are NaN in every sample are not integrated out according to "
                "them. Pass the data and info of the fit the trace comes from"
            )
        if held and not force and is_nan[:, mask].any():
            raise ValueError(
                f"The data and info do not describe the trace: {held} of the entries they "
                "mark as integrated out hold a value in every sample, while others are "
                "still empty. Pass the data and info of the fit the trace comes from, or "
                "force=True to replace every entry they mark"
            )
    if info is not None and (mask is None or mask.any()):
        # The description of the model must not contradict what the trace says.
        said = stored_robust if stored_robust is not None else (True if has_nu else None)
        if said is not None and said != bool(info.robust):
            family = {True: "robust (Student-t)", False: "Normal"}
            source = (
                f"constant_data['{INTEGRATED_OUT_MASK}'] records"
                if stored_robust is not None
                else "its posterior has 'nu', which implies"
            )
            raise ValueError(
                f"info describes a {family[bool(info.robust)]} model, but the trace comes "
                f"from another one: {source} a {family[said]} model. Pass the data and "
                "info of the model that was fitted"
            )
    if stored_robust is False and has_nu and mask is not None and mask.any():
        # The same contradiction within the trace. (A boolean mask, which records no
        # family, takes it from the presence of nu.)
        raise ValueError(
            f"constant_data['{INTEGRATED_OUT_MASK}'] records a Normal model (its entries "
            f"are {_NORMAL_CODE}), but the posterior has 'nu', which implies a robust "
            "(Student-t) one: the mask or the posterior is not that of the model that was "
            "fitted. Remove the group constant_data and pass data and info to say which "
            "it is"
        )
    # Without force only the empty samples of an entry are filled, and the values it
    # holds in the others are kept: in a filled and an unfilled trace put together
    # those are conditional draws already, each paired with the parameters of its own
    # sample.
    keep_values = not force
    if mask is None:
        # A trace that was stripped of its constant data: the entries the model left
        # empty are still recognisable, as the ones that are NaN in every sample. In a
        # trace put together from a filled and an unfilled one they are NaN in some
        # samples only, so those are taken as well (and filled in those samples only,
        # see above). Such an entry could also be a sampled value that the sampler
        # failed on in some draws, in a row whose other entries are exact; its NaN
        # draws then get conditional draws that ignore any censoring of the entry, but
        # its other draws are kept. The check below tells them from rows that were
        # sampled.
        mask = is_nan.any(axis=0)
        if not mask.any():
            return idata
        partial = int((mask & ~empty).sum())
        # The other entries of such rows are exact, hence the same in every sample (up
        # to rounding, if the trace went through a format or a transformation that
        # does not keep every bit). If they vary, the row was sampled and its NaN is
        # something else (a latent value that the sampler failed on, say): filling it
        # in would treat sampled values as observed ones.
        rows = mask.any(axis=1)
        rest = array[:, rows][:, ~mask[rows]]
        if rest.size and not np.isclose(rest, rest[:1], rtol=_SAME_RTOL, atol=0.0).all():
            raise ValueError(
                "The trace has no constant_data['integrated_out'], and the rows in which "
                "'vals' is NaN have other entries that vary between samples, so they are "
                "not rows whose missing entries were integrated out. Pass data and info "
                "if they are"
            )
        warnings.warn(
            "The trace has no constant_data['integrated_out']: the "
            f"{int(mask.sum())} entries of 'vals' that are NaN in every sample "
            + (
                f"({partial} of them in some samples only, which are filled in those samples only) "
                if partial
                else ""
            )
            + "are taken to be the integrated-out missing values, with the conditional "
            f"distribution of the {'Student-t' if has_nu else 'Normal'} model (the "
            f"posterior has {'' if has_nu else 'no '}'nu'), and the posterior is taken to "
            "hold every variable of the model. Pass data and info to say otherwise.",
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
    if mask.shape != array.shape[1:]:
        raise ValueError(
            f"The mask of integrated-out entries has shape {mask.shape}, but 'vals' in the "
            f"trace has {array.shape[1]} points and {array.shape[2]} variables"
        )
    if not mask.any():
        return idata
    held = post["vals"].attrs.get(IMPUTATION_ATTR)
    if not force and not np.isnan(array[:, mask]).any():
        # Nothing is left to fill in. (The NaN are looked for whatever the mark says: a
        # trace put together from a filled and an unfilled one carries the mark of the
        # first.) Without a mark the values were sampled, as in a trace of pybaycor
        # 0.3 or of marginalise_missing=False, or the mark was lost.
        what = {
            _DRAW: "already holds draws from the conditional distribution of",
            _MEAN: "already holds the means of the conditional distribution of",
        }.get(str(held), "has a value in every sample (sampled, or filled in before) for")
        warnings.warn(
            f"'vals' {what} the integrated-out missing values; the trace is left "
            "unchanged. Pass force=True to replace them.",
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        return idata
    if robust is None:
        # In order: the model description, the family recorded with the mask, and
        # failing both whether the posterior has the degrees of freedom.
        robust = info.robust if info is not None else bool(stored_robust or has_nu)
    filled = _conditional_values(post, mask, robust=robust, rng=rng, draw=draw)
    if keep_values:
        original = post["vals"]
        kept = original.where(original.notnull(), filled.transpose(*original.dims))
        kept.attrs = dict(filled.attrs)
        filled = kept
    # The bare variable is stored: the result has the dimensions of the array it
    # replaces, and assigning its coordinates as well is deprecated by xarray for a
    # posterior that was stacked (a "sample" MultiIndex).
    idata["posterior"]["vals"] = filled.variable
    return idata


def impute_missing(
    idata: Any,
    data: CorrelationData | None = None,
    info: ModelInfo | None = None,
    *,
    random_seed: Any = None,
    draw: bool = True,
    force: bool = False,
) -> Any:
    r"""Fill the integrated-out missing entries of ``vals`` in a fitted posterior.

    When missing entries are integrated out (see ``marginalise_missing`` in
    :func:`build_model`), they are not parameters, and ``vals`` as computed by the model
    is ``NaN`` for them. This function fills them in, for every posterior draw of
    ``mu``, ``cov`` (and ``nu``), with one draw from the conditional distribution of the
    missing entries :math:`x_M` given the observed ones :math:`x_O`. Together with the
    draw of the parameters this is a draw from the joint posterior, exactly as if the
    missing entries had been sampled as latent values, so the posterior mean and
    standard deviation of ``vals`` keep their meaning.

    :func:`pybaycor.fit_model` and :meth:`pybaycor.BayesianCorrelation.fit` call this
    function themselves. It is needed by hand only for a model from
    :func:`build_model` that was sampled by calling PyMC directly (``pymc.sample``),
    after ``fit_model(..., impute=False)``, or when the automatic call reported that it
    failed.

    Everything it needs is in the trace: the model stores the mask of integrated-out
    entries as the constant data ``integrated_out``, which PyMC's samplers put into the
    ``constant_data`` group, and the observed entries of those rows are read from
    ``vals``. The trace may therefore come from a copy of the model, from
    ``pymc.observe`` or ``pymc.do``, from another session or from a file. ``cov`` is
    rebuilt from ``chol_stds`` and ``chol_corr`` if the trace lacks it, and ``nu``
    from ``nu_minus_one``. A trace without the mask and without ``NaN`` in ``vals``,
    such as one made by pybaycor 0.3 (which sampled every missing value), is returned
    unchanged.

    With :math:`m = \mu_M + \Sigma_{MO} \Sigma_{OO}^{-1} (x_O - \mu_O)` and
    :math:`C = \Sigma_{MM} - \Sigma_{MO} \Sigma_{OO}^{-1} \Sigma_{OM}`, the
    conditional distribution is :math:`\mathcal N(m, C)` for the Normal model. For the
    Student-t model it is a multivariate Student-t with :math:`\nu + |O|` degrees of
    freedom, location :math:`m` and scale matrix
    :math:`C\,(\nu + \delta) / (\nu + |O|)`, where
    :math:`\delta = (x_O - \mu_O)^T \Sigma_{OO}^{-1} (x_O - \mu_O)`: the more
    outlying the observed part of a row, the wider the distribution of its missing
    part. A row with nothing observed is drawn from the population distribution.

    The mask also says which model the trace comes from (its value is 2 for the
    entries of a robust model), and the Student-t form is used when it says so, or,
    for a trace without the mask or with a boolean one, when the posterior contains
    ``nu`` (or ``nu_minus_one``). A trace of a robust model from which ``var_names``
    removed both therefore raises ``ValueError`` and is not filled in as if the model
    were Normal, and so does a mask that records a Normal model (the value 1) next to
    a posterior that has ``nu``: the two contradict each other. Only a trace that has
    lost both the mask and every trace of ``nu`` cannot be told from a Normal one; pass
    ``data`` and
    ``info`` for it. ``info`` must agree with the trace: if ``info.robust`` contradicts
    the family recorded in the mask, or (without a recorded family) the presence of
    ``nu`` in the posterior, ``ValueError`` is raised and nothing is filled in.

    The mask is matched to ``vals`` by the labels of the ``point`` and ``feature``
    coordinates where both have them (by position otherwise), and the second axis of
    ``cov`` (``feature2``) is put in the order of the first. A posterior group whose
    points or variables were reordered on its own, or of which only some points were
    kept, is therefore filled in at the right entries and with the right covariances.
    A posterior that holds only some of the variables cannot be filled in: the
    conditional distribution of a missing entry depends on every observed variable of
    its row. Fill the trace first and select afterwards. Such a posterior is refused
    (``ValueError``) whenever it can be recognised: with the mask or with ``data`` and
    ``info``, which say how many variables there are, and without them if only one of
    the two axes of ``cov`` was subset. A posterior without the mask in which both axes
    of ``cov`` were subset together looks like a complete fit of fewer variables and
    is filled in as one, which gives other (wrong) values; pass ``data`` and ``info``
    for a trace without ``constant_data``. If only one of ``feature`` and ``feature2``
    has labels, the two axes of ``cov`` are paired by position, with a warning.
    ``ValueError`` also if the labels cannot be matched, if the mask holds values other
    than 0, 1 and 2, or if it does not cover the entries of ``vals`` that are ``NaN``
    in every sample (a mask replaced with ``pymc.set_data``) and ``data`` and ``info``
    are not given. For a trace without the mask and without ``data`` and ``info``, the
    entries of ``vals`` that are ``NaN`` in every sample (or in some samples, as in a
    filled and an unfilled trace put together) are taken to be the integrated-out
    ones, with a warning, provided the other entries of their rows do not vary between
    samples (to a relative precision of 1e-12). An entry that is ``NaN`` in some
    samples only is filled in those samples only, as below. (Should it be a sampled
    value that the sampler failed on in some draws, those draws get conditional draws
    that ignore any censoring of the entry; its other draws are kept.)

    The result is marked: ``idata["posterior"]["vals"].attrs["integrated_out_values"]``
    is ``"conditional_draw"`` (or ``"conditional_mean"`` with ``draw=False``); see
    :data:`IMPUTATION_ATTR` for the values that :func:`pybaycor.fit_model` gives to a
    trace it did not fill. The functions of this package keep the mark, and it
    survives indexing, stacking and transposing the array and a NetCDF round trip of
    the trace. Beyond that it is an ordinary xarray attribute and is not a reliable
    record of what a derived array holds: whether arithmetic and reductions keep or
    drop attributes depends on the xarray version and its ``keep_attrs`` option, and
    ``xarray.concat`` gives the result the attributes of its first argument.

    A trace that is already filled is left as it is, with a message, so that calling
    this function twice does not silently replace draws (or replace draws by means
    with ``draw=False``); ``force=True`` fills it again. "Already filled" means that
    no integrated-out entry is ``NaN`` in any sample, whatever the mark says: a trace
    without the mark whose entries all have values (one in which the missing values
    were sampled, passed with the ``data`` and ``info`` of a model that integrates
    them out, or one that lost the mark) is left as it is in the same way. A trace in
    which some integrated-out entries are still ``NaN``, such as a filled and an
    unfilled trace put together, is not "already filled": its empty samples are drawn,
    and the values its entries hold in the other samples are kept (with
    ``force=True`` every integrated-out entry is drawn again). A result that is not
    finite (a posterior sample with a non-finite ``mu``, ``cov`` or ``nu``) is not
    stored: ``ValueError``.

    Parameters
    ----------
    idata : xarray.DataTree
        The fit, with ``mu``, ``cov``, ``vals`` (and ``nu`` for robust models) in its
        ``posterior`` group. It is modified in place.
    data : CorrelationData, optional
        The data the model was built from, in their original units. Together with
        ``info`` it says which entries were integrated out; that is matched to ``vals``
        by the labels of its coordinates, like the mask (the model labels the points
        0, 1, ... and the variables by their names). It is used for a trace that lacks
        the mask in its ``constant_data`` group, and in place of a mask that is not
        that of the model: one that does not cover the empty entries of ``vals``, or
        one that also marks entries holding the same value in every sample (observed
        values, marked by a mask replaced with ``pymc.set_data``). Data and a mask
        that disagree in any other way raise ``ValueError``: the data are not those of
        the fit, and following either could replace observed values or leave
        integrated-out ones empty. So do data that leave an entry unmarked which is
        ``NaN`` in every sample, or (without ``force``) mark an entry that holds a
        value in every sample while others are still empty.
    info : ModelInfo, optional
        The second return value of :func:`build_model`; see ``data``.
    random_seed : int, sequence of int or numpy.random.Generator, optional
        Seed for the conditional draws (anything :func:`numpy.random.default_rng`
        accepts).
    draw : bool, default True
        With ``False`` the conditional mean :math:`m` is stored instead of a draw (used
        for point estimates such as ``method="map"``).
    force : bool, default False
        Fill the entries again when the trace already holds a value for all of them
        in every sample. Without it such a trace is returned unchanged, with a
        ``UserWarning``.

    Returns
    -------
    xarray.DataTree
        ``idata``; unchanged if no missing entry was integrated out or the posterior
        has no ``vals``.

    Raises
    ------
    ValueError
        If the posterior has ``vals`` but lacks ``mu``, ``cov`` or (robust models)
        ``nu`` and what they can be rebuilt from, for instance after sampling with a
        ``var_names`` that leaves them out; if ``vals``, ``mu``, ``cov`` or the mask
        lack the dimensions they need; if the labels of the mask and of ``vals``
        cannot be matched, or the posterior holds a subset of the variables; if the
        mask has invalid values or does not cover the empty entries; if ``info``
        contradicts the trace, or the mask records a Normal model and the posterior
        has ``nu``; or if the result is not finite.

    Examples
    --------
    The conditional mean of a missing entry, for one "posterior draw" written by hand.
    A trace from a sampler has the ``constant_data`` group already:

    >>> import numpy as np, xarray as xr
    >>> from pybaycor import impute_missing
    >>> values = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, np.nan], [-1.0, -2.0]])
    >>> posterior = xr.Dataset(
    ...     {
    ...         "mu": (("chain", "draw", "feature"), [[[0.0, 0.0]]]),
    ...         "cov": (("chain", "draw", "feature", "feature2"), [[[[1.0, 0.5], [0.5, 1.0]]]]),
    ...         "vals": (("chain", "draw", "point", "feature"), [[values]]),
    ...     }
    ... )
    >>> constant = xr.Dataset({"integrated_out": (("point", "feature"), np.isnan(values))})
    >>> idata = xr.DataTree.from_dict({"posterior": posterior, "constant_data": constant})
    >>> idata = impute_missing(idata, draw=False)
    >>> float(idata["posterior"]["vals"].isel(point=2, feature=1).squeeze())
    1.0
    >>> idata["posterior"]["vals"].attrs["integrated_out_values"]
    'conditional_mean'
    """
    rng = np.random.default_rng(random_seed)
    return _impute(idata, data, info, rng=rng, draw=draw, force=bool(force))


def _mark_vals(idata: Any, mark: str) -> None:
    """Set :data:`IMPUTATION_ATTR` of ``vals`` in the posterior of ``idata``."""
    try:
        if "vals" not in idata["posterior"]:
            return
    except (KeyError, TypeError):
        return
    marked = idata["posterior"]["vals"].copy(deep=False)
    marked.attrs = {**marked.attrs, IMPUTATION_ATTR: mark}
    idata["posterior"]["vals"] = marked.variable


def _model_mask(model: pm.Model) -> np.ndarray:
    """Return the codes of the entries that ``model`` integrates out (0 for the others)."""
    var = model[INTEGRATED_OUT_MASK]
    value = var.get_value() if hasattr(var, "get_value") else var.eval()
    return np.asarray(value)


def _empty_entries(idata: Any) -> np.ndarray | None:
    """Return the entries of ``vals`` that are ``NaN`` in every sample, as ``(point, feature)``.

    ``None`` if the posterior has no ``vals`` with those dimensions.
    """
    try:
        vals = idata["posterior"]["vals"]
    except (KeyError, TypeError):
        return None
    if "point" not in vals.dims or "feature" not in vals.dims:
        return None
    view, sample_dims = _sample_view(vals)
    array = view.to_numpy()
    array = array.reshape(-1, *array.shape[len(sample_dims) :])
    return np.isnan(array).all(axis=0) & bool(array.shape[0])


def _check_fresh_mask(idata: Any) -> None:
    """``ValueError`` if the stored mask marks entries of a fresh trace that hold values.

    Straight after a fit, every integrated-out entry of ``vals`` is ``NaN`` in every
    sample. A mask that marks an entry with a value is therefore not the one the model
    was built with (``pymc.set_data`` can replace it), and filling that entry in would
    overwrite an observed value.
    """
    empty = _empty_entries(idata)
    if empty is None:
        return
    codes = _trace_mask(idata, idata["posterior"]["vals"])
    if codes is None or codes.shape != empty.shape:
        return
    extra = (codes != 0) & ~empty
    if extra.any():
        raise ValueError(
            f"constant_data['{INTEGRATED_OUT_MASK}'] marks {int(extra.sum())} entries of "
            "'vals' that hold a value: the mask is not that of the model the trace comes "
            "from (was it replaced with pymc.set_data?), and filling them in would "
            "overwrite observed values. Pass data and info to pybaycor.impute_missing to "
            "identify the integrated-out entries"
        )


def _store_mask(idata: Any, model: pm.Model) -> None:
    """Make sure the trace of ``model`` carries the mask of integrated-out entries.

    PyMC's samplers store the constant data of the model; a posterior assembled by hand
    (the MAP estimate) or by a function that does not is completed here.
    """
    try:
        present = INTEGRATED_OUT_MASK in idata["constant_data"]
    except (KeyError, TypeError):
        present = False
    if present:
        return
    mask = xr.DataArray(
        _model_mask(model).astype("int32"),
        dims=("point", "feature"),
        coords={
            "point": np.asarray(model.coords["point"]),
            "feature": list(model.coords["feature"]),
        },
    )
    try:
        idata["constant_data"][INTEGRATED_OUT_MASK] = mask
    except KeyError:
        idata["constant_data"] = xr.DataTree(mask.to_dataset(name=INTEGRATED_OUT_MASK))


def _needs_imputation(post: Any, data: CorrelationData, info: ModelInfo) -> bool:
    """Whether integrated-out entries of ``post["vals"]`` are still ``NaN``.

    That is the case when the trace did not go through :func:`pybaycor.fit_model` or
    :func:`impute_missing`. The mark of the trace is not consulted: it is an attribute,
    and a trace put together from several (``xarray.concat``) carries that of its first
    part. A trace filled with conditional means (``impute_missing(draw=False)``) was
    filled on purpose and needs nothing, and neither does one whose missing values were
    sampled (pybaycor 0.3, or ``marginalise_missing=False``).
    """
    if not info.n_marginalised or "vals" not in post:
        return False
    vals = post["vals"]
    if "point" not in vals.dims or "feature" not in vals.dims:
        return False
    view, _ = _sample_view(vals)
    mask = _integrated_out(data, info)
    if view.shape[-2:] != mask.shape:
        return False
    return bool(np.isnan(view.to_numpy()[..., mask]).any())


def _report_seed(post: Any) -> list[int]:
    """Seed of the draws that the readers of an unfilled trace make on the fly.

    It is fixed for a trace, so that repeated calls agree and the table
    (``inferred_values``, ``data_summary``) and the plot (``plot_data``) show the same
    values, and it differs between traces (it contains a checksum of the posterior
    draws of ``mu``), so that two unrelated traces do not get the same noise. The
    sample dimensions are taken in the order of their names, so the order in which the
    trace has them does not matter.
    """
    words = [*_REPORT_STREAM]
    if "mu" in post and "feature" in post["mu"].dims:
        mu = post["mu"]
        sample_dims = sorted(str(dd) for dd in mu.dims if dd != "feature")
        flat = np.ascontiguousarray(mu.transpose(*sample_dims, "feature").to_numpy(), dtype=float)
        words += [zlib.crc32(flat.tobytes()), flat.size]
    return words


def _reported_vals(post: Any, data: CorrelationData, info: ModelInfo) -> xr.DataArray:
    """``post["vals"]`` as the package reports it: with values for integrated-out entries.

    If some are still ``NaN`` (see :func:`_needs_imputation`), they are drawn here,
    without modifying the trace, and a warning says so. The draws use a random stream
    that is fixed for the trace (:func:`_report_seed`). A trace with a single sample
    is a point estimate (``method="map"``), for which a single random draw would be
    reported as if it were the estimate: it gets the conditional means, which is what
    :func:`pybaycor.fit_model` stores for such a fit.
    """
    vals = post["vals"]
    if not _needs_imputation(post, data, info):
        return vals
    n_samples = int(np.prod([vals.sizes[dd] for dd in vals.dims if dd not in ("point", "feature")]))
    single = n_samples == 1
    mark = vals.attrs.get(IMPUTATION_ATTR)
    hint = (
        "call pybaycor.impute_missing(idata, draw=False) to store the means of their "
        "conditional distribution in the trace"
        if single
        else "call pybaycor.impute_missing(idata) to store draws from their conditional "
        "distribution in the trace"
    )
    reason = {
        _FAILED: "drawing them failed after the fit",
        _NOT_IMPUTED: "the model was fitted with impute=False",
    }.get(
        str(mark),
        "it was not sampled with pybaycor.fit_model, or some of the values are still NaN",
    )
    try:
        drawn = _conditional_values(
            post,
            _integrated_out(data, info),
            robust=info.robust,
            rng=np.random.default_rng(_report_seed(post)),
            draw=not single,
        )
    except _IMPUTATION_ERRORS as err:
        warnings.warn(
            f"The trace has no posterior draws of the {info.n_marginalised} missing values "
            f"that were integrated out, and they could not be drawn here ({err}); 'vals' is "
            "reported as it is in the trace for them. Once the cause is removed, " + hint,
            UserWarning,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        return vals
    done = (
        "The trace has a single sample, so their conditional means are used for this call"
        if single
        else "They were drawn for this call only"
    )
    warnings.warn(
        f"The trace has no posterior draws of the {info.n_marginalised} missing values that "
        f"were integrated out ({reason}). {done}; " + hint,
        UserWarning,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    return drawn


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
    marginalise_missing: bool | str = "auto",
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
    marginalise_missing : bool or "auto", default "auto"
        Whether to integrate out, analytically, the missing entries of every row whose
        other entries are all exact and uncensored. Such a row then contributes the
        marginal density of its observed entries (a multivariate Normal, or a
        multivariate Student-t with the same ``nu``), and its missing entries are not
        parameters. With ``False`` every missing entry is sampled as a latent value, as
        in pybaycor 0.3; the posterior is the same, but the model has one more
        parameter per missing entry. (The same posterior means the same results from
        NUTS and SMC. A MAP estimate is the mode of the joint density of parameters and
        missing values in one formulation and of the marginal density of the parameters
        in the other, and the two differ, as do variational approximations.)
        Rows that contain an uncertain or censored entry
        always keep latent values, and so does every row of a data set without any
        exact entry (case ``"latent"``).

        Integrating out gives the model one observed variable per distinct missingness
        pattern of those rows (at most ``2**n_dim - 1``; in data without uncertain or
        censored entries the complete rows are one more), each with its own
        factorisation of a sub-matrix of the covariance, and the time to compile the
        model grows with the number of patterns, not with the number of rows.
        ``"auto"`` therefore integrates out when there are at most
        :data:`MAX_AUTO_PATTERNS` patterns and samples the missing entries otherwise,
        with a message. ``True`` and ``False`` force either; ``True`` warns above that
        number. ``info.marginalise_missing`` says which formulation the model uses, and
        ``info.n_patterns`` how many patterns were counted.

        Measured on a CI machine, compiling the log-density and its gradient
        (including the first call) took about 7 to 12 s for 3 patterns, 13 s for 7,
        16 to 21 s for 10, 38 s for 20 and 2.5 to 4.5 minutes for 50 (data in 4 and in
        8 variables; the 50 patterns in 8 variables), against 3 to 6 s for the latent
        formulation whatever the number of patterns. Once compiled, both are fast.

        The integrated-out entries are ``NaN`` in ``vals`` as the model computes it,
        and the model stores which they are in the constant data ``integrated_out``
        (1 for such an entry in a Normal model, 2 in a robust one, 0 otherwise; a
        record for the traces, which the model itself does not read).
        :func:`impute_missing` fills them with posterior draws after sampling, from the
        trace alone, and :func:`pybaycor.fit_model` calls it.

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

    Each group keeps the indices of its rows and the names of its observed variables:

    >>> model.named_vars_to_dims["obs_marginal_10"]
    ('point_10', 'feature_10')
    >>> [int(i) for i in model.coords["point_10"]], list(model.coords["feature_10"])
    ([0, 1, 2], ['x0'])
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
    marginalise_missing, n_patterns = _resolve_marginalise(data, marginalise_missing)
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
                n_patterns=n_patterns,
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

        vals = theta * scale + loc
        if marginal.any():
            # Rows whose missing entries are integrated out: one observed variable per
            # missingness pattern, holding the marginal density of the observed
            # entries. When nothing else is latent, the complete rows are simply the
            # pattern without missing entries.
            direct = np.ones(n, dtype=bool) if case == "marginal" else marginal
            for rows, obs, mis in _pattern_groups(~z.is_missing, np.nonzero(direct)[0]):
                if obs.size == 0:
                    continue  # nothing observed: no density
                if mis.size == 0:
                    params = {"chol": chol}
                else:
                    params = {"scale" if robust else "cov": cov_z[obs[:, None], obs[None, :]]}
                if robust:
                    params["nu"] = nu
                pattern = "".join("0" if j in mis else "1" for j in range(d))
                # The group's own dimensions keep the link to the data: the indices of
                # its rows and the names of its observed variables.
                group_dims = (f"point_{pattern}", f"feature_{pattern}")
                model.add_coord(group_dims[0], rows)
                model.add_coord(group_dims[1], [data.names[j] for j in obs])
                (pm.MvStudentT if robust else pm.MvNormal)(
                    f"{MARGINAL_PREFIX}{pattern}",
                    mu=mu_z[obs],
                    observed=fixed[rows[:, None], obs[None, :]],
                    dims=group_dims,
                    **params,
                )
            # The integrated-out entries are not in the graph: they are NaN in ``vals``,
            # which cannot be mistaken for an inferred value, until impute_missing
            # fills them in. Their mask (with the likelihood family as its value) is
            # also registered as constant data, so that it is stored with every trace
            # of the model and impute_missing can work from the trace alone. The graph
            # uses the mask as a true constant, not the registered data, so that
            # ``pm.set_data`` cannot make ``vals`` show a number for such an entry.
            integrated_out = marginal[:, None] & data.is_missing
            pm.Data(
                INTEGRATED_OUT_MASK,
                (integrated_out * (_ROBUST_CODE if robust else _NORMAL_CODE)).astype("int32"),
                dims=("point", "feature"),
            )
            vals = pt.switch(pt.constant(integrated_out), np.nan, vals)

        pm.Deterministic("vals", vals, dims=("point", "feature"))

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
            # (s_below, s_above): the scales of the measurement where it lies below and
            # above the true value. A quoted x (+sigma_upper, -sigma_lower) says the
            # true value may lie up to about sigma_upper above x, i.e. the measurement
            # up to sigma_upper *below* the true value: the two uncertainties swap
            # sides when the distribution is written for the measurement given the true
            # value.
            return (
                scaled(z.sigma_upper[idx], idx[1]),
                scaled(z.sigma_lower[idx], idx[1]),
            )

        asym_obs = unc & z.is_observed & z.is_asymmetric
        if asym_obs.any():
            idx = np.nonzero(asym_obs)
            s_below, s_above = measurement_scales(idx)
            pm.Potential(
                "obs_asym_logp",
                twopiece_logp(
                    value_tensor("asym_values_z"), theta[idx], s_below=s_below, s_above=s_above
                ).sum(),
            )

        up = unc & z.is_upper_limit
        if up.any():
            idx = np.nonzero(up)
            s_below, s_above = measurement_scales(idx)
            pm.Potential(
                "obs_upper_logp",
                twopiece_logcdf(z.upper[idx], theta[idx], s_below=s_below, s_above=s_above).sum(),
            )

        lo = unc & z.is_lower_limit
        if lo.any():
            idx = np.nonzero(lo)
            s_below, s_above = measurement_scales(idx)
            pm.Potential(
                "obs_lower_logp",
                twopiece_logsf(z.lower[idx], theta[idx], s_below=s_below, s_above=s_above).sum(),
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
        n_patterns=n_patterns,
    )
    return model, info
