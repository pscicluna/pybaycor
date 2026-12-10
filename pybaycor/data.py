"""Input validation and representation of (possibly uncertain, censored) multivariate data.

The :class:`CorrelationData` container normalises the many ways a user can describe
a data set into a single canonical form that the model builder consumes:

* ``values``: ``(n_points, n_dim)`` observed values (``NaN`` for fully missing
  entries; censored entries may use ``NaN`` with explicit limits),
* ``sigma_lower`` / ``sigma_upper``: ``(n_points, n_dim)`` measurement uncertainties
  below and above the value, as in a quoted ``x (+sigma_upper, -sigma_lower)`` (equal
  for symmetric errors; ``0`` means *exact*),
* ``lower`` / ``upper``: ``(n_points, n_dim)`` censoring bounds (``-inf``/``+inf`` when
  unbounded),
* ``detection_limit`` / ``saturation_limit``: ``(n_points, n_dim)`` optional thresholds
  beyond which a measurement of the entry would have been reported as a limit (``NaN``
  when unknown). They describe how the data were taken, are used when replicated data
  sets are simulated, and do not enter the likelihood.

Each entry is classified as exact, uncertain or missing, and non-missing entries
may be observed or censored (upper limit, lower limit or interval).
"""

from __future__ import annotations

import itertools
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["CorrelationData", "Standardisation"]

# Integer codes used in the canonical ``censoring`` array.
OBSERVED = 0
UPPER_LIMIT = -1  # true value <= quoted value (left-censored)
LOWER_LIMIT = 1  # true value >= quoted value (right-censored)
INTERVAL = 2  # lower <= true value <= upper

_CENSORING_CODES = (OBSERVED, UPPER_LIMIT, LOWER_LIMIT, INTERVAL)

# Textual spellings of the flags (lower-case, stripped). Numbers are parsed separately.
_CENSORING_ALIASES: dict[str, int] = {
    "none": OBSERVED,
    "observed": OBSERVED,
    "obs": OBSERVED,
    "detected": OBSERVED,
    "false": OBSERVED,
    "nan": OBSERVED,
    "upper": UPPER_LIMIT,
    "upper_limit": UPPER_LIMIT,
    "upperlimit": UPPER_LIMIT,
    "left": UPPER_LIMIT,
    "<": UPPER_LIMIT,
    "true": UPPER_LIMIT,
    "lower": LOWER_LIMIT,
    "lower_limit": LOWER_LIMIT,
    "lowerlimit": LOWER_LIMIT,
    "right": LOWER_LIMIT,
    ">": LOWER_LIMIT,
    "interval": INTERVAL,
}


def _as_2d(name: str, arr: ArrayLike, shape: tuple[int, int] | None = None) -> NDArray[np.float64]:
    """Convert ``arr`` to a float ``(n_points, n_dim)`` array, broadcasting if allowed."""
    out = np.asarray(arr, dtype=float)
    if shape is not None:
        if out.ndim == 0:
            out = np.full(shape, float(out))
        elif out.ndim == 1:
            # A 1-D array always means one value per variable. When n_points == n_dim
            # that reading is indistinguishable from one value per point, so insist on
            # an explicit 2-D array in that case.
            if shape[0] == shape[1]:
                raise ValueError(
                    f"{name} is 1-D but data has as many points as variables ({shape}); "
                    "pass a 2-D (n_points, n_dim) array to make the meaning explicit"
                )
            if out.shape[0] != shape[1]:
                raise ValueError(
                    f"{name} has length {out.shape[0]} but should have one entry per "
                    f"variable ({shape[1]}) or shape {shape}"
                )
            out = np.broadcast_to(out[None, :], shape).copy()
        elif out.shape != shape:
            raise ValueError(f"{name} has shape {out.shape} but data has shape {shape}")
    elif out.ndim != 2:
        raise ValueError(f"{name} must be a 2-D (n_points, n_dim) array; got ndim={out.ndim}")
    return np.array(out, dtype=float, copy=True)


def _censoring_code(text: str) -> int | None:
    """Return the code for one normalised flag spelling, or ``None`` if unrecognised."""
    if text in _CENSORING_ALIASES:
        return _CENSORING_ALIASES[text]
    try:
        value = float(text)
    except ValueError:
        return None
    if np.isnan(value):
        return OBSERVED
    if value.is_integer() and int(value) in _CENSORING_CODES:
        return int(value)
    return None


def _parse_censoring(censoring: ArrayLike, shape: tuple[int, int]) -> NDArray[np.int_]:
    """Map user-facing censoring flags onto the canonical integer codes.

    Boolean and integer arrays are validated directly. Anything else (strings, floats,
    mixed object arrays) is normalised to lower-case text and only the distinct
    spellings are looked up, so the cost does not grow with the number of entries.
    """
    raw = np.asarray(censoring)
    if raw.ndim == 0:
        raw = np.full(shape, raw.item())
    if raw.shape != shape:
        raise ValueError(f"censoring has shape {raw.shape} but data has shape {shape}")

    if raw.dtype.kind == "b":
        # A boolean mask is interpreted as "this value is an upper limit".
        return np.where(raw, UPPER_LIMIT, OBSERVED).astype(int)
    if raw.dtype.kind in "iu":
        out = raw.astype(int)
        bad = ~np.isin(out, _CENSORING_CODES)
        if bad.any():
            idx = tuple(int(i) for i in np.argwhere(bad)[0])
            raise ValueError(_bad_flag_message(raw[idx], idx))
        return out

    text = np.char.lower(np.char.strip(raw.astype(str)))
    uniq, inverse = np.unique(text, return_inverse=True)
    codes = np.empty(uniq.shape, dtype=int)
    for k, spelling in enumerate(uniq):
        code = _censoring_code(str(spelling))
        if code is None:
            idx = tuple(int(i) for i in np.argwhere(text == spelling)[0])
            raise ValueError(_bad_flag_message(raw[idx], idx))
        codes[k] = code
    return codes[inverse].reshape(shape)


def _bad_flag_message(value: Any, idx: tuple[int, ...]) -> str:
    value = value.item() if hasattr(value, "item") else value
    return (
        f"Unrecognised censoring flag {value!r} at {idx}; use 0/'observed', "
        "-1/'upper' (value is an upper limit), 1/'lower' (value is a lower limit) "
        "or 2/'interval' (with lower= and upper= bounds)."
    )


@dataclass(frozen=True, eq=False)
class Standardisation:
    """Per-variable affine transform ``z = (x - loc) / scale`` applied before fitting.

    Attributes
    ----------
    loc : ndarray of shape (n_dim,)
        Location subtracted from each variable.
    scale : ndarray of shape (n_dim,)
        Scale each variable is divided by (strictly positive).

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import Standardisation
    >>> t = Standardisation(loc=np.array([1.0, 10.0]), scale=np.array([2.0, 5.0]))
    >>> x = np.array([[3.0, 20.0], [1.0, 5.0]])
    >>> t.forward(x)
    array([[ 1.,  2.],
           [ 0., -1.]])
    >>> np.allclose(t.inverse(t.forward(x)), x)
    True
    """

    loc: NDArray[np.float64]
    scale: NDArray[np.float64]

    @classmethod
    def identity(cls, n_dim: int) -> Standardisation:
        """Return the transform that leaves the data untouched."""
        return cls(np.zeros(n_dim), np.ones(n_dim))

    @classmethod
    def from_data(cls, data: CorrelationData) -> Standardisation:
        """Robust location/scale from the observed, uncensored entries of ``data``.

        The location is the median and the scale is ``1.4826 * MAD`` (falling back to
        the standard deviation, then to the typical uncertainty or censoring limit, then
        to 1) so that outliers do not dominate the standardisation.

        Examples
        --------
        >>> import numpy as np
        >>> from pybaycor import CorrelationData, Standardisation
        >>> cd = CorrelationData(np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [10.0, 40.0]]))
        >>> t = Standardisation.from_data(cd)
        >>> t.loc  # the median, unaffected by the outlying 10.0
        array([ 2.5, 25. ])
        """
        loc = np.zeros(data.n_dim)
        scale = np.ones(data.n_dim)
        for j in range(data.n_dim):
            good = data.is_observed[:, j] & np.isfinite(data.values[:, j])
            vals = data.values[good, j]
            if vals.size == 0:
                # Only censored entries: centre on the limits instead.
                lim = np.where(np.isfinite(data.upper[:, j]), data.upper[:, j], data.lower[:, j])
                vals = lim[np.isfinite(lim)]
            if vals.size == 0:
                continue
            loc[j] = float(np.median(vals))
            s = 1.4826 * float(np.median(np.abs(vals - loc[j])))
            if not np.isfinite(s) or s <= 0:
                s = float(np.std(vals)) if vals.size > 1 else 0.0
            if not np.isfinite(s) or s <= 0:
                unc = data.sigma_upper[good, j]
                s = float(np.median(unc[unc > 0])) if np.any(unc > 0) else 0.0
            scale[j] = s if s > 0 else 1.0
        return cls(loc, scale)

    def forward(self, x: ArrayLike) -> NDArray[np.float64]:
        """Map data-space values of shape ``(..., n_dim)`` to standardised space."""
        return (np.asarray(x, dtype=float) - self.loc) / self.scale

    def inverse(self, z: ArrayLike) -> NDArray[np.float64]:
        """Map standardised values of shape ``(..., n_dim)`` back to data space."""
        return np.asarray(z, dtype=float) * self.scale + self.loc


_MIN_PAIRED = 3


@dataclass(eq=False)
class CorrelationData:
    """Canonical container for a multivariate data set with uncertainties and censoring.

    Parameters
    ----------
    data : array_like of shape (n_points, n_dim)
        Observed values. ``NaN`` without a censoring bound means a fully missing
        entry. For a censored entry this is the limit (for one-sided censoring)
        or may be ``NaN`` (when ``lower``/``upper`` give the bounds).
    sigma : array_like, optional
        Symmetric measurement uncertainties. May be a scalar, an ``(n_dim,)`` vector
        (one value per variable), or an ``(n_points, n_dim)`` array. ``0`` or ``NaN``
        marks an entry as *exact* (no measurement error), so variables with and without
        uncertainties can be mixed freely, as can points with and without uncertainties
        within a variable. Uncertainties are ignored for missing entries.
        When ``n_points == n_dim`` a 1-D input is ambiguous and a 2-D
        array is required.
    sigma_lower, sigma_upper : array_like, optional
        Asymmetric uncertainties below and above the value, as in a quoted
        ``x (+sigma_upper, -sigma_lower)``: the true value is taken to lie about
        ``sigma_lower`` below to ``sigma_upper`` above the measurement (two-piece
        Normal errors). Same shape rules as ``sigma``. Both must be given together and
        cannot be combined with ``sigma``.
    censoring : array_like, optional
        Per-entry censoring flags with the same shape as ``data`` (or a scalar applied
        to everything). Each flag is one of ``0``/``"observed"``; ``-1``/``"upper"``
        (the quoted value is an *upper limit*: the true value lies below it);
        ``1``/``"lower"`` (the quoted value is a *lower limit*); or ``2``/``"interval"``
        (the true value lies between ``lower`` and ``upper``). A boolean array is read
        as a mask of upper limits.
    lower, upper : array_like, optional
        Explicit censoring bounds, same shape as ``data``; ``NaN`` or ``±inf`` means
        unbounded. Any entry with a finite bound here is treated as censored, which is
        the most general way of specifying arbitrary per-point, per-variable censoring.
    names : sequence of str, optional
        Variable names, used for labelling. Defaults to ``x0, x1, ...``.
    detection_limit : array_like, optional
        For each entry, the value below which a measurement would have been reported
        as an upper limit (at that value) instead of as a measurement. Same shape rules
        as ``sigma``: a scalar, one value per variable, or an ``(n_points, n_dim)``
        array; ``NaN`` means unknown. See the Notes.
    saturation_limit : array_like, optional
        The counterpart for lower limits: the value above which a measurement would
        have been reported as a lower limit (at that value). Same rules.

    Attributes
    ----------
    values, sigma_lower, sigma_upper, lower, upper : ndarray of shape (n_points, n_dim)
        Canonical arrays described in the module docstring.
    censoring : ndarray of int, shape (n_points, n_dim)
        ``0`` observed, ``-1`` upper limit, ``1`` lower limit, ``2`` interval.
    detection_limit, saturation_limit : ndarray of shape (n_points, n_dim)
        The thresholds after the rules in the Notes were applied; ``NaN`` where
        unknown.

    Notes
    -----
    ``detection_limit`` and ``saturation_limit`` do not change the model or the fit:
    with a known limit for every censored entry, the likelihood of censored data is
    the one the model already uses (the density of a measurement, and the probability
    of lying beyond its limit for a censored entry). They say how the data were taken,
    which is what a simulation of replicated data sets needs to know in order to
    censor entries that happen to be measurements in the input; see
    :meth:`pybaycor.BayesianCorrelation.sample_posterior_predictive`.

    The thresholds are completed and checked as follows:

    * an upper limit is its own detection limit and a lower limit its own saturation
      limit, whatever was given for them. If a finite threshold was given for such an
      entry and differs from its limit, a ``UserWarning`` says so and the entry's own
      limit is used; pass ``NaN`` for the censored entries to say nothing about them;
    * a measured value below its detection limit, or above its saturation limit,
      contradicts the threshold and raises a ``ValueError``;
    * where both thresholds of an entry are known, the detection limit must be below
      the saturation limit (``ValueError`` otherwise);
    * the thresholds of interval-censored entries are not used and are set to ``NaN``.

    A threshold is a fixed number that belongs to its entry, like the entry's
    uncertainty, and is taken to be independent of the entry's true value. A replicated
    data set draws a new true value for the entry and compares the new measurement
    with the same threshold. A threshold that depends on the value itself (a limit set
    by a signal-to-noise ratio whose noise grows with the signal, for example) is not
    described by this.

    Examples
    --------
    >>> import numpy as np
    >>> from pybaycor import CorrelationData
    >>> x = np.array([[1.0, 2.0], [2.0, 3.5], [0.5, 1.0]])
    >>> sig = np.array([[0.1, 0.0], [0.1, 0.0], [0.1, 0.0]])  # second variable exact
    >>> cd = CorrelationData(x, sigma=sig, censoring=[[0, 0], [0, 0], [-1, 0]])
    >>> cd.n_censored, cd.n_exact
    (1, 3)
    """

    values: NDArray[np.float64]
    sigma_lower: NDArray[np.float64] = field(repr=False)
    sigma_upper: NDArray[np.float64] = field(repr=False)
    lower: NDArray[np.float64] = field(repr=False)
    upper: NDArray[np.float64] = field(repr=False)
    censoring: NDArray[np.int_] = field(repr=False)
    detection_limit: NDArray[np.float64] = field(repr=False)
    saturation_limit: NDArray[np.float64] = field(repr=False)
    names: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ construction
    def __init__(
        self,
        data: ArrayLike,
        sigma: ArrayLike | None = None,
        censoring: ArrayLike | None = None,
        lower: ArrayLike | None = None,
        upper: ArrayLike | None = None,
        names: list[str] | None = None,
        *,
        sigma_lower: ArrayLike | None = None,
        sigma_upper: ArrayLike | None = None,
        detection_limit: ArrayLike | None = None,
        saturation_limit: ArrayLike | None = None,
    ) -> None:
        values = np.asarray(data, dtype=float)
        if values.ndim == 1:
            raise ValueError(
                "data must be a 2-D (n_points, n_dim) array; for two 1-D arrays use "
                "np.column_stack((x, y)) or the x=/y= arguments of BayesianCorrelation"
            )
        if values.ndim != 2:
            raise ValueError(f"data must be 2-D (n_points, n_dim); got ndim={values.ndim}")
        n, d = values.shape
        if d < 2:
            raise ValueError("At least two variables are needed to infer a correlation")
        if n < 3:
            raise ValueError("At least three data points are needed to infer a correlation")
        values = values.copy()

        # --- uncertainties -------------------------------------------------------
        asymmetric = sigma_lower is not None or sigma_upper is not None
        if asymmetric and (sigma_lower is None or sigma_upper is None):
            raise ValueError("sigma_lower and sigma_upper must be given together")
        if asymmetric and sigma is not None:
            raise ValueError("Give either sigma (symmetric) or sigma_lower/sigma_upper, not both")
        if asymmetric:
            s_lo = _as_2d("sigma_lower", sigma_lower, (n, d))
            s_hi = _as_2d("sigma_upper", sigma_upper, (n, d))
        elif sigma is None:
            s_lo = np.zeros((n, d))
            s_hi = np.zeros((n, d))
        else:
            s_lo = _as_2d("sigma", sigma, (n, d))
            s_hi = s_lo.copy()
        # --- censoring -----------------------------------------------------------
        cens = (
            np.full((n, d), OBSERVED, dtype=int)
            if censoring is None
            else _parse_censoring(censoring, (n, d))
        )
        lo = np.full((n, d), -np.inf) if lower is None else _as_2d("lower", lower, (n, d))
        hi = np.full((n, d), np.inf) if upper is None else _as_2d("upper", upper, (n, d))
        lo[np.isnan(lo)] = -np.inf
        hi[np.isnan(hi)] = np.inf

        # Flags -> bounds.
        is_up = cens == UPPER_LIMIT
        is_lo = cens == LOWER_LIMIT
        is_iv = cens == INTERVAL
        if np.any(~np.isfinite(values[is_up | is_lo])):
            raise ValueError("Entries flagged as upper/lower limits must have a finite value")
        hi = np.where(is_up, np.minimum(hi, values), hi)
        lo = np.where(is_lo, np.maximum(lo, values), lo)
        if np.any(is_iv & ~(np.isfinite(lo) & np.isfinite(hi))):
            raise ValueError("Interval-censored entries need finite lower= and upper= bounds")

        # Bounds -> flags (an explicit finite bound always implies censoring).
        has_lo = np.isfinite(lo)
        has_hi = np.isfinite(hi)
        cens = np.where(has_lo & has_hi, INTERVAL, cens)
        cens = np.where(has_hi & ~has_lo, UPPER_LIMIT, cens)
        cens = np.where(has_lo & ~has_hi, LOWER_LIMIT, cens)
        if np.any(lo >= hi):
            raise ValueError("Censoring bounds must satisfy lower < upper")

        # A NaN without censoring bounds has no observation channel.
        observed = cens == OBSERVED
        missing = observed & np.isnan(values)
        if np.any(np.isinf(values[observed])):
            raise ValueError("data contains inf for an entry that is not censored")
        for name, s in (("sigma_lower", s_lo), ("sigma_upper", s_hi)):
            s[np.isnan(s)] = 0.0
            if np.any(s < 0):
                raise ValueError(f"{name} must be non-negative (0 or NaN means exact)")
            if np.any(~np.isfinite(s)):
                raise ValueError(f"{name} must be finite")
        s_lo[missing] = 0.0
        s_hi[missing] = 0.0
        mixed = (s_lo == 0) != (s_hi == 0)
        if np.any(mixed):
            raise ValueError(
                "Asymmetric uncertainties must be either both zero (exact) or both positive"
            )

        # For censored entries without a point value, record the limit for plotting.
        no_point = ~observed & ~np.isfinite(values)
        values = np.where(no_point & has_hi, hi, values)
        values = np.where(no_point & has_lo & ~has_hi, lo, values)

        self.values = values
        self.sigma_lower = s_lo
        self.sigma_upper = s_hi
        self.lower = lo
        self.upper = hi
        self.censoring = cens.astype(int)
        if names is None:
            self.names = [f"x{j}" for j in range(d)]
        else:
            self.names = [str(v) for v in names]
            if len(self.names) != d:
                raise ValueError(f"names has {len(self.names)} entries but data has {d} variables")
        self.detection_limit, self.saturation_limit = self._thresholds(
            detection_limit, saturation_limit
        )
        present = ~missing
        for j, name in enumerate(self.names):
            if not present[:, j].any():
                raise ValueError(f"Variable {name} has no non-missing entries")
        for a, b in itertools.combinations(range(d), 2):
            paired = int((present[:, a] & present[:, b]).sum())
            if paired < _MIN_PAIRED:
                warnings.warn(
                    f"Variables {self.names[a]} and {self.names[b]} are both present in only "
                    f"{paired} points; their correlation is weakly identified "
                    "(missing at random assumed)",
                    UserWarning,
                    # Attribute the warning to the caller's code, also when the data
                    # arrive through BayesianCorrelation.
                    skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
                )
        n_empty = int((~present).all(axis=1).sum())
        if n_empty:
            warnings.warn(
                f"{n_empty} data point(s) have every variable missing; they carry no "
                "information and only add parameters to the model, so consider removing "
                "them",
                UserWarning,
                skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
            )

    def _thresholds(
        self, detection_limit: ArrayLike | None, saturation_limit: ArrayLike | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Complete and check the thresholds; see the Notes of the class."""
        shape = self.values.shape
        given = {
            "detection_limit": (detection_limit, self.censoring == UPPER_LIMIT, self.upper),
            "saturation_limit": (saturation_limit, self.censoring == LOWER_LIMIT, self.lower),
        }
        out = {}
        for name, (threshold, own, limit) in given.items():
            arr = np.full(shape, np.nan) if threshold is None else _as_2d(name, threshold, shape)
            if np.isinf(arr).any():
                raise ValueError(f"{name} must be finite; use NaN where it is unknown")
            differs = own & np.isfinite(arr) & ~np.isclose(arr, limit, rtol=1e-9, atol=0.0)
            if differs.any():
                kind = "upper" if name == "detection_limit" else "lower"
                idx = tuple(int(i) for i in np.argwhere(differs)[0])
                warnings.warn(
                    f"{name} differs from the limit of {int(differs.sum())} {kind} "
                    f"limit(s) (first at {idx}: {arr[idx]:g} against a limit of "
                    f"{limit[idx]:g}); a censored entry is censored at its own limit, which "
                    f"is used instead. Pass NaN in {name} for the censored entries to "
                    "avoid this warning",
                    UserWarning,
                    skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
                )
            arr = np.where(own, limit, arr)
            arr[self.censoring == INTERVAL] = np.nan
            out[name] = arr
        detection, saturation = out["detection_limit"], out["saturation_limit"]
        conflict = detection >= saturation
        if conflict.any():
            idx = tuple(int(i) for i in np.argwhere(conflict)[0])
            count = int(conflict.sum())
            where = f"entry {idx}" + (f" and {count - 1} more" if count > 1 else "")
            low, high = detection[idx], saturation[idx]
            if self.censoring[idx] == LOWER_LIMIT:
                raise ValueError(
                    f"detection_limit ({low:g}) is not below the lower limit of {where} "
                    f"({high:g}): a lower limit is its own saturation limit, and the "
                    "detection limit of an entry must be below its saturation limit. Pass "
                    "NaN in detection_limit for such entries, or correct it"
                )
            if self.censoring[idx] == UPPER_LIMIT:
                raise ValueError(
                    f"saturation_limit ({high:g}) is not above the upper limit of {where} "
                    f"({low:g}): an upper limit is its own detection limit, and the "
                    "saturation limit of an entry must be above its detection limit. Pass "
                    "NaN in saturation_limit for such entries, or correct it"
                )
            raise ValueError(
                f"detection_limit must be below saturation_limit; at {where} they are "
                f"{low:g} and {high:g}"
            )
        measured = self.is_observed
        for name, beyond, word in (
            ("detection_limit", measured & (self.values < detection), "below"),
            ("saturation_limit", measured & (self.values > saturation), "above"),
        ):
            if beyond.any():
                idx = tuple(int(i) for i in np.argwhere(beyond)[0])
                raise ValueError(
                    f"{int(beyond.sum())} measured value(s) lie {word} their {name} (first "
                    f"at {idx}: {self.values[idx]:g} against {out[name][idx]:g}); such a "
                    "measurement would have been reported as a limit, so mark the entry "
                    f"as censored or correct its {name}"
                )
        return detection, saturation

    def __getattr__(self, name: str) -> Any:
        # Reached only when the normal lookup fails. An object made by pybaycor < 0.4
        # (unpickled, for example) has no thresholds: treat them as unknown, which for
        # the censored entries means their own limits.
        if name in ("detection_limit", "saturation_limit") and "values" in self.__dict__:
            detection, saturation = self._thresholds(None, None)
            self.__dict__.setdefault("detection_limit", detection)
            self.__dict__.setdefault("saturation_limit", saturation)
            return self.__dict__[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    # ------------------------------------------------------------------ properties
    @property
    def n_points(self) -> int:
        """Number of observations."""
        return int(self.values.shape[0])

    @property
    def n_dim(self) -> int:
        """Number of variables."""
        return int(self.values.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        """``(n_points, n_dim)``."""
        return (self.n_points, self.n_dim)

    @property
    def sigma(self) -> NDArray[np.float64]:
        """Symmetric uncertainty (mean of the lower and upper scales)."""
        return 0.5 * (self.sigma_lower + self.sigma_upper)

    @property
    def is_asymmetric(self) -> NDArray[np.bool_]:
        """Mask of entries whose lower and upper uncertainties differ."""
        return self.sigma_lower != self.sigma_upper

    @property
    def is_exact(self) -> NDArray[np.bool_]:
        """Mask of non-missing entries without measurement uncertainty."""
        return (self.sigma_lower == 0) & (self.sigma_upper == 0) & ~self.is_missing

    @property
    def is_uncertain(self) -> NDArray[np.bool_]:
        """Mask of non-missing entries with measurement uncertainty."""
        return ((self.sigma_lower > 0) | (self.sigma_upper > 0)) & ~self.is_missing

    @property
    def is_missing(self) -> NDArray[np.bool_]:
        """Mask of entries with no observation or censoring information."""
        return (self.censoring == OBSERVED) & np.isnan(self.values)

    @property
    def is_censored(self) -> NDArray[np.bool_]:
        """Mask of censored entries (any kind)."""
        return self.censoring != OBSERVED

    @property
    def is_observed(self) -> NDArray[np.bool_]:
        """Mask of observed, uncensored entries."""
        return (self.censoring == OBSERVED) & ~self.is_missing

    @property
    def is_upper_limit(self) -> NDArray[np.bool_]:
        """Mask of entries that are upper limits (true value below the quoted value)."""
        return self.censoring == UPPER_LIMIT

    @property
    def is_lower_limit(self) -> NDArray[np.bool_]:
        """Mask of entries that are lower limits (true value above the quoted value)."""
        return self.censoring == LOWER_LIMIT

    @property
    def is_interval(self) -> NDArray[np.bool_]:
        """Mask of interval-censored entries."""
        return self.censoring == INTERVAL

    @property
    def is_fixed(self) -> NDArray[np.bool_]:
        """Mask of entries that need no latent parameter (exact and observed)."""
        return self.is_exact & self.is_observed

    @property
    def is_latent(self) -> NDArray[np.bool_]:
        """Mask of entries whose true value is a parameter of the model."""
        return ~self.is_fixed

    @property
    def n_exact(self) -> int:
        """Number of exact entries."""
        return int(self.is_exact.sum())

    @property
    def n_missing(self) -> int:
        """Number of entries with no observation."""
        return int(self.is_missing.sum())

    @property
    def n_censored(self) -> int:
        """Number of censored entries."""
        return int(self.is_censored.sum())

    @property
    def n_latent(self) -> int:
        """Number of latent true values the model must sample."""
        return int(self.is_latent.sum())

    @property
    def has_uncertainties(self) -> bool:
        """Whether any entry carries a measurement uncertainty."""
        return bool(self.is_uncertain.any())

    @property
    def has_censoring(self) -> bool:
        """Whether any entry is censored."""
        return bool(self.is_censored.any())

    @property
    def thresholds_known(self) -> NDArray[np.bool_]:
        """Per variable: whether a replicated data set can reproduce its censoring.

        ``True`` for a variable without censored entries. For a variable with upper
        limits, every measured entry needs a known ``detection_limit``; with lower
        limits, a known ``saturation_limit``. A variable with interval-censored
        entries is ``False``: nothing says when a measurement becomes an interval.
        Where this is ``True``, the censored entries of a replicated data set are
        drawn from the model like everything else, and the distribution of the
        variable in the input can be compared with its distribution in replicated
        data sets.

        Examples
        --------
        >>> import numpy as np
        >>> from pybaycor import CorrelationData
        >>> x = np.array([[1.0, 2.0], [2.0, 3.5], [0.5, 1.0], [1.5, 1.0]])
        >>> censoring = [[0, 0], [0, 0], [0, "upper"], [0, "upper"]]
        >>> CorrelationData(x, censoring=censoring).thresholds_known
        array([ True, False])
        >>> cd = CorrelationData(x, censoring=censoring, detection_limit=[np.nan, 1.0])
        >>> cd.thresholds_known
        array([ True,  True])
        """
        measured = self.is_observed
        no_detection = measured & ~np.isfinite(self.detection_limit)
        no_saturation = measured & ~np.isfinite(self.saturation_limit)
        unknown = (
            (self.is_upper_limit.any(axis=0) & no_detection.any(axis=0))
            | (self.is_lower_limit.any(axis=0) & no_saturation.any(axis=0))
            | self.is_interval.any(axis=0)
        )
        return ~unknown

    # ------------------------------------------------------------------ helpers
    def describe(self) -> str:
        """Return a short human-readable description of the data set.

        Examples
        --------
        >>> import numpy as np
        >>> from pybaycor import CorrelationData
        >>> x = np.array([[1.0, 2.0], [2.0, 3.5], [0.5, 1.0]])
        >>> cd = CorrelationData(x, sigma=[0.1, 0.0], censoring=[[0, 0], [0, 0], ["upper", 0]])
        >>> print(cd.describe())
        CorrelationData: 3 points x 2 variables
          x0: 3 uncertain, 1 upper limits
          x1: 0 uncertain
        """
        lines = [f"CorrelationData: {self.n_points} points x {self.n_dim} variables"]
        for j, name in enumerate(self.names):
            unc = int(self.is_uncertain[:, j].sum())
            asym = int(self.is_asymmetric[:, j].sum())
            up = int(self.is_upper_limit[:, j].sum())
            lo = int(self.is_lower_limit[:, j].sum())
            iv = int(self.is_interval[:, j].sum())
            bits = [f"{unc} uncertain"]
            missing_count = int(self.is_missing[:, j].sum())
            if missing_count:
                bits.append(f"{missing_count} missing")
            if asym:
                bits.append(f"{asym} asymmetric")
            if up:
                bits.append(f"{up} upper limits")
            if lo:
                bits.append(f"{lo} lower limits")
            if iv:
                bits.append(f"{iv} interval-censored")
            measured = self.is_observed[:, j]
            for label, threshold in (
                ("detection", self.detection_limit),
                ("saturation", self.saturation_limit),
            ):
                known = int((measured & np.isfinite(threshold[:, j])).sum())
                if known:
                    bits.append(
                        f"{label} limit known for {known} of {int(measured.sum())} measured"
                    )
            lines.append(f"  {name}: " + ", ".join(bits))
        return "\n".join(lines)

    def standardised(self, transform: Standardisation) -> CorrelationData:
        """Return a copy of the data expressed in the standardised coordinates."""
        new = CorrelationData.__new__(CorrelationData)
        new.values = transform.forward(self.values)
        new.sigma_lower = self.sigma_lower / transform.scale
        new.sigma_upper = self.sigma_upper / transform.scale
        new.lower = transform.forward(self.lower)
        new.upper = transform.forward(self.upper)
        new.censoring = self.censoring.copy()
        new.names = list(self.names)
        new.detection_limit = transform.forward(self.detection_limit)
        new.saturation_limit = transform.forward(self.saturation_limit)
        return new

    @classmethod
    def from_xy(
        cls,
        x: ArrayLike,
        y: ArrayLike,
        *,
        x_err: ArrayLike | None = None,
        y_err: ArrayLike | None = None,
        x_err_lower: ArrayLike | None = None,
        x_err_upper: ArrayLike | None = None,
        y_err_lower: ArrayLike | None = None,
        y_err_upper: ArrayLike | None = None,
        x_censoring: ArrayLike | None = None,
        y_censoring: ArrayLike | None = None,
        names: list[str] | None = None,
    ) -> CorrelationData:
        """Build a two-variable data set from separate ``x`` and ``y`` arrays.

        Parameters
        ----------
        x, y : array_like of shape (n_points,)
            The two variables.
        x_err, y_err : array_like, optional
            Symmetric uncertainties on ``x`` and ``y``; scalar or ``(n_points,)``.
            ``None`` means exact.
        x_err_lower, x_err_upper, y_err_lower, y_err_upper : array_like, optional
            Asymmetric uncertainties below and above the value of ``x`` and of ``y``, as
            in a quoted ``x (+x_err_upper, -x_err_lower)``: the true value is taken to
            lie about ``x_err_lower`` below to ``x_err_upper`` above the measurement
            (two-piece Normal errors). Scalar or ``(n_points,)``. Lower and upper must
            be given together for a variable and cannot be combined with that
            variable's symmetric ``*_err``.
        x_censoring, y_censoring : array_like, optional
            Per-point censoring flags (see :class:`CorrelationData`).
        names : list of str, optional
            Variable names; defaults to ``["x", "y"]``.

        Returns
        -------
        CorrelationData
            The data set, with shape ``(n_points, 2)``.

        Examples
        --------
        >>> from pybaycor import CorrelationData
        >>> cd = CorrelationData.from_xy(
        ...     [1.0, 2.0, 3.0, 4.0],
        ...     [2.1, 3.9, 6.2, 8.1],
        ...     y_err=0.2,
        ...     x_censoring=[0, 0, 0, "upper"],
        ...     names=["mass", "lum"],
        ... )
        >>> cd.shape, cd.names
        ((4, 2), ['mass', 'lum'])
        >>> cd.n_censored, int(cd.is_uncertain.sum())
        (1, 4)
        """
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        if x.shape != y.shape:
            raise ValueError("x and y must have the same length")
        n = x.size
        values = np.column_stack((x, y))

        def _col(
            label: str, err: Any, err_lo: Any, err_hi: Any
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            if (err_lo is None) != (err_hi is None):
                raise ValueError(f"{label}_err_lower and {label}_err_upper must be given together")
            if err_lo is not None and err is not None:
                raise ValueError(
                    f"Give either {label}_err or {label}_err_lower/{label}_err_upper, not both"
                )
            if err_lo is not None:
                return (
                    np.broadcast_to(np.asarray(err_lo, float), (n,)).copy(),
                    np.broadcast_to(np.asarray(err_hi, float), (n,)).copy(),
                )
            if err is None:
                z = np.zeros(n)
                return z, z.copy()
            e = np.broadcast_to(np.asarray(err, float), (n,)).copy()
            return e, e.copy()

        xl, xu = _col("x", x_err, x_err_lower, x_err_upper)
        yl, yu = _col("y", y_err, y_err_lower, y_err_upper)
        sigma_lower = np.column_stack((xl, yl))
        sigma_upper = np.column_stack((xu, yu))
        censoring = None
        if x_censoring is not None or y_censoring is not None:
            xc = (
                np.zeros(n, dtype=object)
                if x_censoring is None
                else np.asarray(x_censoring, object)
            )
            yc = (
                np.zeros(n, dtype=object)
                if y_censoring is None
                else np.asarray(y_censoring, object)
            )
            censoring = np.column_stack((np.broadcast_to(xc, (n,)), np.broadcast_to(yc, (n,))))
        return cls(
            values,
            sigma_lower=sigma_lower,
            sigma_upper=sigma_upper,
            censoring=censoring,
            names=names or ["x", "y"],
        )
