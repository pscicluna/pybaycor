"""User-facing classes for Bayesian correlation inference.

:class:`BayesianCorrelation` is the single entry point. The other classes exist for
backwards compatibility with pybaycor ≤ 0.2 and only pre-set its options.
"""

from __future__ import annotations

import dataclasses
import hashlib
import operator
import os
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike

from ._simulate import (
    apply_pattern,
    recorded_values,
    replicated_data,
    simulate_data,
    simulate_values,
)
from .data import CorrelationData, Standardisation
from .inference import Method, NutsSampler, fit_model
from .model import (
    ModelInfo,
    _needs_imputation,
    _reported_vals,
    build_model,
    set_model_values,
)
from .stats import (
    BayesFactorDetails,
    _effective_draws,
    _posterior,
    bayes_factor,
    correlation_samples,
    correlation_summary,
    prob_outside_rope,
)

__all__ = [
    "BayesianCorrelation",
    "HierarchicalBayesianCorrelation",
    "HierarchicalRobustBayesianCorrelation",
    "PitRefitError",
    "RefitReference",
    "RobustBayesianCorrelation",
]


#: R-hat above which a refit of ``calibration="refit"`` counts as not converged. The
#: refits are short, so this is looser than the 1.01 asked of a fit to report.
_REFIT_RHAT = 1.05


class PitRefitError(RuntimeError):
    """A fit of ``calibration="refit"`` in :meth:`BayesianCorrelation.plot_ppc` failed.

    The error that stopped the fit is its ``__cause__``.

    Attributes
    ----------
    completed : int
        Number of refits that were completed before the failure.
    reference : RefitReference
        The test statistics of the completed refits, one array per data variable: a
        ``dict`` that also records what the statistics were computed for
        (``fingerprint``). Pass it, or the error itself, as ``refit_reference=`` to
        :meth:`BayesianCorrelation.plot_ppc` to fit only the remaining ones.
    """

    def __init__(self, message: str, completed: int, reference: dict[str, np.ndarray]) -> None:
        super().__init__(message)
        self.completed = completed
        self.reference = reference

    def __reduce__(self) -> tuple[Any, ...]:
        # Keep the statistics when the error is pickled, for instance to be passed
        # back from a worker process: the default reduction stores the message only.
        return (type(self), (str(self), self.completed, self.reference))


class RefitReference(dict):  # type: ignore[type-arg]
    """Test statistics of completed refits, with a record of what they belong to.

    A ``dict`` of one array of statistics per data variable, as
    :attr:`PitRefitError.reference` holds it.

    Attributes
    ----------
    fingerprint : dict of str to object
        What the statistics were computed for: a digest of the data (with their
        detection and saturation thresholds and ``limits_apply_to_true_value``), the number of
        replicated data sets, the ``method`` of the test, the settings of the model,
        the method of the fits, and the ``random_seed`` if it was an integer
        (``None`` otherwise). :meth:`BayesianCorrelation.plot_ppc` compares it with
        the call in which the statistics are reused.
    """

    def __init__(self, statistics: Mapping[str, Any], fingerprint: Mapping[str, Any]) -> None:
        super().__init__(statistics)
        self.fingerprint = dict(fingerprint)

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (dict(self), self.fingerprint))


def _settings_digest(value: Any) -> str:
    """Return a digest of model settings that depends on their values only.

    Arrays enter with their dtype, shape and bytes, numbers as floats, mappings in
    sorted order and dataclasses field by field, so that the digest does not depend
    on NumPy's print options or on how a version of NumPy writes a scalar.
    """
    digest = hashlib.sha256()

    def feed(item: Any) -> None:
        if item is None or isinstance(item, (bool, np.bool_)):
            digest.update(repr(None if item is None else bool(item)).encode())
        elif isinstance(item, (int, float, np.integer, np.floating)):
            digest.update(b"n" + np.float64(item).tobytes())
        elif isinstance(item, str):
            digest.update(b"s" + item.encode())
        elif isinstance(item, np.ndarray):
            digest.update(f"a{item.dtype.str}{item.shape}".encode())
            digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, Mapping):
            digest.update(b"{")
            for key in sorted(item, key=str):
                feed(str(key))
                feed(item[key])
            digest.update(b"}")
        elif isinstance(item, (list, tuple)):
            digest.update(b"[")
            for element in item:
                feed(element)
            digest.update(b"]")
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            digest.update(f"d{type(item).__name__}".encode())
            feed({f.name: getattr(item, f.name) for f in dataclasses.fields(item)})
        else:
            digest.update(f"o{type(item).__name__}:{item!r}".encode())

    feed(value)
    return digest.hexdigest()


def _fit_problems(idata: xr.DataTree) -> tuple[bool, float]:
    """Return whether a fit had divergent transitions, and its largest R-hat.

    The R-hat is that of ``mu`` and ``cov`` and is ``nan`` where it is not defined
    (a single chain, very few draws, a method without chains).
    """
    diverging = False
    try:
        diverging = bool(np.any(idata["sample_stats"]["diverging"].to_numpy()))
    except (KeyError, AttributeError):
        pass
    rhat = float("nan")
    try:
        import arviz as az

        post = idata["posterior"].to_dataset()
        if post.sizes.get("chain", 1) >= 2 and post.sizes.get("draw", 1) >= 4:
            # Constant elements (a fixed parameter) have no R-hat; NumPy would warn
            # about the division.
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                values = az.rhat(post[["mu", "cov"]])
            finite = [
                float(np.nanmax(v.to_numpy()))
                for v in values.data_vars.values()
                if np.isfinite(v.to_numpy()).any()
            ]
            if finite:
                rhat = max(finite)
    except Exception:  # a diagnostic only: never fail the check for it
        pass
    return diverging, rhat


def _predictive_tree(
    data: CorrelationData,
    post: xr.Dataset,
    draws: int | None,
    rng: np.random.Generator,
    recensor: bool,
    sample: int | None = None,
) -> xr.DataTree:
    """Simulate replicated data sets of ``data`` from the posterior ``post``.

    The work of :meth:`BayesianCorrelation.sample_posterior_predictive`, which
    documents the result; ``draws`` is ``None`` or a positive integer. With
    ``sample``, the position of a posterior draw in the order of the stacked chains,
    all ``draws`` replicated data sets are simulated from that one draw.
    """
    sample_dims = [dd for dd in ("chain", "draw") if dd in post["mu"].dims]

    def stacked(name: str, *dims: str) -> np.ndarray:
        # A posterior with neither dimension (a hand-made trace of one point
        # estimate) is a single sample.
        var = post[name]
        var = var.stack(sample=sample_dims) if sample_dims else var.expand_dims("sample")
        return var.transpose("sample", *dims).to_numpy()

    mu_s = stacked("mu", "feature")
    cov_s = stacked("cov", "feature", "feature2")
    nu_s = stacked("nu") if "nu" in post else None
    scale_s = stacked("error_scale", "feature") if "error_scale" in post else None
    n_samp = mu_s.shape[0]

    # The stacked sample index runs over the draws within each chain, so its
    # position along the two dimensions of the posterior is (index // n_draw,
    # index % n_draw). A dimension that the posterior does not have (after
    # ``isel(chain=0)``, say, which leaves ``chain`` as a scalar coordinate) has
    # the single position 0.
    n_draw_post = int(post.sizes["draw"]) if "draw" in sample_dims else 1
    if sample is not None:
        assert draws is not None
        index = np.full(draws, int(sample))
        chain = np.arange(1)
        draw = np.arange(draws)
    elif draws is None:
        index = np.arange(n_samp)
        chain = post["chain"].to_numpy() if "chain" in sample_dims else np.arange(1)
        draw = post["draw"].to_numpy() if "draw" in sample_dims else np.arange(1)
    else:
        index = rng.choice(n_samp, size=draws, replace=draws > n_samp)
        chain = np.arange(1)
        draw = np.arange(draws)

    d = data
    values = np.empty((index.size, *d.shape))
    censored = np.empty((index.size, *d.shape), dtype=bool)
    kind = np.empty((index.size, *d.shape), dtype=np.int8)
    for s, idx in enumerate(index):
        sim = simulate_values(
            d,
            mu_s[idx],
            rng,
            cov=cov_s[idx],
            nu=None if nu_s is None else float(nu_s[idx]),
            error_scale=None if scale_s is None else scale_s[idx],
        )
        values[s], censored[s], kind[s] = apply_pattern(d, sim, recensor=recensor, return_kind=True)

    shape = (chain.size, draw.size, *d.shape)
    point = {"point": np.arange(d.n_points), "feature": list(d.names)}
    sample = {"chain": chain, "draw": draw, **point}
    predictive_dims = ("chain", "draw", "point", "feature")
    return xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset(
                {
                    "obs": (predictive_dims, values.reshape(shape)),
                    "posterior_chain": (
                        ("chain", "draw"),
                        (index // n_draw_post).reshape(shape[:2]),
                    ),
                    "posterior_draw": (
                        ("chain", "draw"),
                        (index % n_draw_post).reshape(shape[:2]),
                    ),
                },
                coords=sample,
            ),
            "observed_data": xr.Dataset(
                {"obs": (("point", "feature"), recorded_values(d))}, coords=point
            ),
            "censoring": xr.Dataset(
                {
                    "predictive": (predictive_dims, censored.reshape(shape)),
                    "observed": (("point", "feature"), d.is_censored.copy()),
                    "predictive_kind": (predictive_dims, kind.reshape(shape)),
                    "observed_kind": (
                        ("point", "feature"),
                        np.where(d.is_censored, d.censoring, 0).astype(np.int8),
                    ),
                    "detection_limit": (("point", "feature"), d.detection_limit.copy()),
                    "saturation_limit": (("point", "feature"), d.saturation_limit.copy()),
                    "thresholds_known": (("feature",), d.thresholds_known),
                    "limits_without_uncertainty": (
                        ("feature",),
                        d.limits_without_uncertainty,
                    ),
                },
                coords=sample,
                # plot_ppc reads this to tell recensor=False from "no entry was
                # censored again by chance".
                attrs={"recensor": int(bool(recensor))},
            ),
        }
    )


class BayesianCorrelation:
    """Infer the correlation matrix of a multivariate data set.

    The true values of the data are modelled with a multivariate Normal or, with
    ``robust=True``, a multivariate Student-t distribution whose correlation matrix has
    an LKJ prior. Each entry of the data set may be exact or carry a (possibly
    asymmetric) measurement uncertainty, and may be observed or censored (upper limit,
    lower limit or interval), independently of every other entry. See
    :class:`~pybaycor.data.CorrelationData` for the input conventions and
    :func:`~pybaycor.model.build_model` for the model.

    Parameters
    ----------
    data : array_like of shape (n_points, n_dim), optional
        The data. Either ``data`` or both ``x`` and ``y`` must be given.
    x, y : array_like of shape (n_points,), optional
        Convenience inputs for two-variable data sets.
    sigma : array_like, optional
        Symmetric measurement uncertainties: scalar, ``(n_dim,)`` (one per variable),
        or ``(n_points, n_dim)``. ``0``/``NaN`` entries are exact. Omit for data without
        measurement errors.
    sigma_lower, sigma_upper : array_like, optional
        Asymmetric uncertainties below and above each value, as in a quoted
        ``x (+sigma_upper, -sigma_lower)``: the true value is taken to lie about
        ``sigma_lower`` below to ``sigma_upper`` above the measurement (two-piece
        Normal errors). Same shape rules as ``sigma``; give both, and not ``sigma``.
    x_err, y_err : array_like, optional
        With ``x``/``y``: symmetric uncertainties per axis (scalar or ``(n_points,)``).
        For asymmetric per-axis errors build the data with
        :meth:`CorrelationData.from_xy` and pass the result as ``data``.
    censoring : array_like, optional
        Per-entry censoring flags: ``0``/``"observed"``, ``-1``/``"upper"`` (value is an
        upper limit), ``1``/``"lower"`` (value is a lower limit), ``2``/``"interval"``.
        A boolean array marks upper limits.
    lower, upper : array_like of shape (n_points, n_dim), optional
        Explicit censoring bounds (``NaN``/``±inf`` = unbounded); any finite bound makes
        the entry censored.
    detection_limit, saturation_limit : array_like, optional
        For each entry, the value below which a measurement would have been reported
        as an upper limit, and the value above which it would have been reported as a
        lower limit: a scalar, one value per variable, or ``(n_points, n_dim)``;
        ``NaN`` = unknown. They do not change the model or the fit. They are used by
        :meth:`sample_posterior_predictive`, where they let any entry of a replicated
        data set be censored; see :class:`~pybaycor.data.CorrelationData`.
    limits_apply_to_true_value : bool or sequence of bool, optional
        State that limits given without a measurement uncertainty, in a variable whose
        other entries have one, are limits on the true values (for all variables, or
        per variable). The model reads such limits in that way in any case; with the
        statement there is no warning about them and the posterior predictive checks
        of the variable are not flagged. See
        :class:`~pybaycor.data.CorrelationData`.
    robust : bool, default False
        Use the multivariate Student-t likelihood (recommended in the presence of
        outliers); adds the ``nu`` parameter.
    names : sequence of str, optional
        Variable names used in summaries and plots.
    priors : dict, optional
        Hyper-parameter overrides, see :data:`~pybaycor.model.DEFAULT_PRIORS`.
    error_scale : bool, default False
        Infer a per-variable multiplicative correction to the quoted uncertainties.
    standardize : bool, default True
        Fit in standardised coordinates (recommended).
    marginalise_missing : bool or "auto", default "auto"
        Whether to integrate out the missing entries of rows whose other entries are
        all exact and uncensored, instead of sampling one latent value for each. The
        posterior is the same; the imputed values in ``vals`` are then drawn after the
        fit (see :func:`~pybaycor.model.impute_missing`). ``False`` gives the latent
        formulation of pybaycor 0.3. ``"auto"`` integrates out when those rows have at
        most :data:`~pybaycor.model.MAX_AUTO_PATTERNS` distinct missingness patterns,
        because the time to compile the model grows with their number, and uses the
        latent formulation, with a message, otherwise; the read-only attribute
        ``marginalise_missing`` of the object (``info.marginalise_missing``) says which
        was chosen. "The same posterior" means the same results from NUTS and SMC; the
        MAP estimate and the variational approximations differ between the two
        formulations. Data without any exact entry are not affected.
    ndim : int, optional
        Deprecated; the number of variables is taken from the data.
    mu_prior, sigma_prior : optional
        Deprecated pybaycor ≤ 0.2 prior specification: ``[mean, sd]`` (or a ``(2, n_dim)``
        array of per-variable means and sds) for the Normal prior on ``mu``, and
        ``beta`` (scalar or one per variable) for the half-Cauchy prior on the standard
        deviations, in data units. Giving either disables standardisation.

    Attributes
    ----------
    data : CorrelationData
        The validated data.
    model : pymc.Model
        The PyMC model.
    info : ModelInfo
        How the model was built.
    trace : xarray.DataTree or None
        The posterior, once :meth:`fit` has run (``idata`` is an alias).
    summary : pandas.DataFrame or None
        The last summary table produced.

    Examples
    --------
    >>> import numpy as np, pybaycor as pbc
    >>> rng = np.random.default_rng(0)
    >>> data = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=50)
    >>> bc = pbc.BayesianCorrelation(data, robust=True)
    >>> bc
    <BayesianCorrelation robust Student-t, 50 points x 2 variables, observed model, not fitted>
    >>> print(bc.describe())
    CorrelationData: 50 points x 2 variables
      x0: 0 uncertain
      x1: 0 uncertain
    Model: observed, 0 latent values, robust (Student-t), standardised

    Fitting runs the sampler, which takes a while:

    >>> idata = bc.fit(draws=500, tune=500)  # doctest: +SKIP
    >>> bc.correlation_summary()  # doctest: +SKIP
    """

    def __init__(
        self,
        data: ArrayLike | None = None,
        *,
        x: ArrayLike | None = None,
        y: ArrayLike | None = None,
        sigma: ArrayLike | None = None,
        sigma_lower: ArrayLike | None = None,
        sigma_upper: ArrayLike | None = None,
        x_err: ArrayLike | None = None,
        y_err: ArrayLike | None = None,
        censoring: ArrayLike | None = None,
        lower: ArrayLike | None = None,
        upper: ArrayLike | None = None,
        detection_limit: ArrayLike | None = None,
        saturation_limit: ArrayLike | None = None,
        limits_apply_to_true_value: bool | ArrayLike | None = None,
        robust: bool = False,
        names: list[str] | None = None,
        priors: dict[str, Any] | None = None,
        error_scale: bool = False,
        standardize: bool = True,
        marginalise_missing: bool | str = "auto",
        ndim: int | None = None,
        mu_prior: ArrayLike | None = None,
        sigma_prior: float | ArrayLike | None = None,
    ) -> None:
        if isinstance(data, CorrelationData):
            extras = {
                "x": x,
                "y": y,
                "sigma": sigma,
                "sigma_lower": sigma_lower,
                "sigma_upper": sigma_upper,
                "x_err": x_err,
                "y_err": y_err,
                "censoring": censoring,
                "lower": lower,
                "upper": upper,
                "detection_limit": detection_limit,
                "saturation_limit": saturation_limit,
                "limits_apply_to_true_value": limits_apply_to_true_value,
                "names": names,
            }
            given = [k for k, v in extras.items() if v is not None]
            if "limits_apply_to_true_value" in given:
                # Saying of the data what they already say of themselves (the default
                # written out, for instance) changes nothing and is accepted.
                try:
                    same = np.array_equal(
                        np.broadcast_to(np.asarray(limits_apply_to_true_value), (data.n_dim,)),
                        data.limits_apply_to_true_value,
                    )
                except ValueError:
                    same = False
                if same:
                    given.remove("limits_apply_to_true_value")
            if given:
                raise ValueError(
                    "data is already a CorrelationData, so these arguments would be ignored: "
                    f"{given}; build the CorrelationData with them instead"
                )
            cdata = data
        else:
            if data is None:
                if x is None or y is None:
                    raise ValueError("Either data must be given as input, or both x and y")
                x = np.asarray(x, float).ravel()
                y = np.asarray(y, float).ravel()
                if x.shape != y.shape:
                    raise ValueError("x and y must have the same length")
                data = np.column_stack((x, y))
                if names is None:
                    names = ["x", "y"]
                if x_err is not None or y_err is not None:
                    if sigma is not None or sigma_lower is not None or sigma_upper is not None:
                        raise ValueError("Give either x_err/y_err or sigma, not both")
                    n = x.size
                    xe = np.asarray(0.0 if x_err is None else x_err, float)
                    ye = np.asarray(0.0 if y_err is None else y_err, float)
                    sigma = np.column_stack((np.broadcast_to(xe, (n,)), np.broadcast_to(ye, (n,))))
            elif x is not None or y is not None or x_err is not None or y_err is not None:
                raise ValueError("x/y/x_err/y_err cannot be combined with data")
            if ndim is not None:
                arr = np.asarray(data)
                if arr.ndim != 2 or arr.shape[1] != ndim:
                    raise ValueError("Data must have the same number of features and ndim")
            cdata = CorrelationData(
                data,
                sigma=sigma,
                sigma_lower=sigma_lower,
                sigma_upper=sigma_upper,
                censoring=censoring,
                lower=lower,
                upper=upper,
                names=names,
                detection_limit=detection_limit,
                saturation_limit=saturation_limit,
                limits_apply_to_true_value=(
                    False if limits_apply_to_true_value is None else limits_apply_to_true_value
                ),
            )

        priors = dict(priors or {})
        if mu_prior is not None or sigma_prior is not None:
            warnings.warn(
                "mu_prior/sigma_prior are deprecated; use priors={'mu': (mean, sd), "
                "'sigma': beta}. They are interpreted in data units, so standardize=False "
                "is implied.",
                DeprecationWarning,
                stacklevel=2,
            )
            standardize = False
            if mu_prior is not None:
                mp = np.asarray(mu_prior, dtype=float)
                if mp.shape == (2,):
                    priors.setdefault("mu", (float(mp[0]), float(mp[1])))
                elif mp.ndim == 2 and mp.shape[0] == 2 and mp.shape[1] == cdata.n_dim:
                    priors.setdefault("mu", (mp[0], mp[1]))
                else:
                    raise ValueError(
                        "mu_prior must be [mean, sd] or a (2, n_dim) array of per-variable "
                        f"means and sds; got shape {mp.shape}"
                    )
            if sigma_prior is not None:
                sp = np.asarray(sigma_prior, dtype=float)
                if sp.size == 1:
                    priors.setdefault("sigma", float(sp.ravel()[0]))
                elif sp.shape == (cdata.n_dim,):
                    priors.setdefault("sigma", sp)
                else:
                    raise ValueError(
                        "sigma_prior must be a scalar or have one entry per variable; "
                        f"got shape {sp.shape}"
                    )

        self.data: CorrelationData = cdata
        self.robust = bool(robust)
        self.error_scale = bool(error_scale)
        self.standardize = bool(standardize)
        self.priors = priors
        self.model, self.info = build_model(
            cdata,
            robust=self.robust,
            priors=priors,
            error_scale=self.error_scale,
            standardize=self.standardize,
            marginalise_missing=marginalise_missing,
        )
        # build_model drops the error-scale factors when there are no uncertainties,
        # and settles marginalise_missing="auto"; later models of the same data (in
        # null_pvalue) follow that choice.
        self.error_scale = self.info.error_scale
        self.trace: xr.DataTree | None = None
        self.summary: pd.DataFrame | None = None
        self.approx: Any = None
        self.fit_kwargs: dict[str, Any] = {}
        self.fitted = False

    # ------------------------------------------------------------------ properties
    @property
    def ndim(self) -> int:
        """Number of variables."""
        return self.data.n_dim

    @property
    def npoints(self) -> int:
        """Number of data points."""
        return self.data.n_points

    @property
    def names(self) -> list[str]:
        """Variable names."""
        return list(self.data.names)

    @property
    def idata(self) -> xr.DataTree | None:
        """Alias of :attr:`trace`."""
        return self.trace

    @property
    def transform(self) -> Standardisation:
        """The standardisation applied before fitting."""
        return self.info.transform

    @property
    def marginalise_missing(self) -> bool:
        """Whether the model integrates the missing entries of exact rows out.

        This is the formulation the model was built with (``info.marginalise_missing``):
        with ``marginalise_missing="auto"`` it is the choice that was made for the data.
        It cannot be assigned.
        """
        return bool(self.info.marginalise_missing)

    @marginalise_missing.setter
    def marginalise_missing(self, value: Any) -> None:
        raise AttributeError(
            "marginalise_missing is read-only: it describes the model this object was "
            "built with. Create a new BayesianCorrelation(..., marginalise_missing=...) "
            "to use the other formulation"
        )

    def __repr__(self) -> str:
        kind = "robust Student-t" if self.robust else "Gaussian"
        state = "fitted" if self.fitted else "not fitted"
        return (
            f"<BayesianCorrelation {kind}, {self.npoints} points x {self.ndim} variables, "
            f"{self.info.case} model, {state}>"
        )

    def describe(self) -> str:
        """Return a description of the data and model configuration."""
        extras = []
        if self.robust:
            extras.append("robust (Student-t)")
        if self.error_scale:
            extras.append("error-scale factors")
        if self.standardize:
            extras.append("standardised")
        n_marginalised = self.info.n_marginalised
        if n_marginalised:
            extras.insert(0, f"{n_marginalised} missing values integrated out")
        return (
            self.data.describe()
            + f"\nModel: {self.info.case}, {self.data.n_latent - n_marginalised} latent values"
            + (", " + ", ".join(extras) if extras else "")
        )

    # ------------------------------------------------------------------ inference
    def fit(
        self,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 4,
        *,
        method: Method = "nuts",
        nuts_sampler: NutsSampler | None = None,
        target_accept: float = 0.9,
        random_seed: int | np.random.Generator | None = None,
        progressbar: bool = True,
        summarise: bool = False,
        steps: int | None = None,
        **kwargs: Any,
    ) -> xr.DataTree | tuple[xr.DataTree, pd.DataFrame]:
        """Run inference and store the posterior in :attr:`trace`.

        Parameters
        ----------
        draws : int, default 1000
            Posterior draws per chain. Missing values that the model integrates out are
            drawn after the fit, one per posterior draw, and stored in ``vals``.
        tune : int, default 1000
            Warm-up iterations per chain (NUTS).
        chains : int, default 4
            Number of chains.
        method : {"nuts", "advi", "fullrank_advi", "smc", "pathfinder", "map"}
            Inference algorithm; see :mod:`pybaycor.inference`.
        nuts_sampler : {"pymc", "nutpie", "numpyro", "blackjax"}, optional
            NUTS implementation (``nutpie`` if installed, else ``pymc``). The JAX samplers
            use whatever accelerator ``jax`` is configured for.
        target_accept : float, default 0.9
            NUTS acceptance target.
        random_seed : int or Generator, optional
            Seed. The same integer gives the same posterior, including the values drawn
            for integrated-out missing entries, which use a random stream of their own
            derived from the seed.
        progressbar : bool, default True
            Show progress.
        summarise : bool, default False
            Also print and return the summary table.
        steps : int, optional
            Deprecated alias of ``draws``.
        **kwargs
            Passed to the PyMC sampler.

        Returns
        -------
        xarray.DataTree, or (DataTree, DataFrame) if ``summarise`` is True
        """
        if steps is not None:
            warnings.warn("steps= is deprecated, use draws=", DeprecationWarning, stacklevel=2)
            draws = int(steps)
        # fit_model also draws the missing values that were integrated out (the
        # conditional mean for a point estimate). If that fails in a handled way it warns
        # and returns the fit, so a sampling run is not lost to the imputation.
        trace, approx = fit_model(
            self.model,
            method=method,
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler=nuts_sampler,
            target_accept=target_accept,
            random_seed=random_seed,
            progressbar=progressbar,
            **kwargs,
        )
        self.trace, self.approx = trace, approx
        self.fit_kwargs = {
            "draws": draws,
            "tune": tune,
            "chains": chains,
            "method": method,
            "nuts_sampler": nuts_sampler,
            "target_accept": target_accept,
        }
        self.fitted = True
        self.summary = None
        if summarise:
            summary = self.summarise()
            return self.trace, summary
        return self.trace

    def _require_fit(self) -> xr.DataTree:
        if self.trace is None:
            raise RuntimeError("Please run fit() before using the results")
        return self.trace

    # ------------------------------------------------------------------ summaries
    def summarise(
        self,
        var_names: list[str] | None = None,
        *,
        printout: bool = True,
        round_to: int | str = 3,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Tabulate the posterior of the population parameters.

        Parameters
        ----------
        var_names : list of str, optional
            Variables to include; defaults to ``mu``, ``chol_stds``, ``chol_corr`` and,
            where present, ``nu`` and ``error_scale``.
        printout : bool, default True
            Print the table.
        round_to : int or "auto"
            Decimal places.
        **kwargs
            Passed to :func:`arviz.summary` (e.g. ``ci_prob``, ``ci_kind``).

        Returns
        -------
        pandas.DataFrame
        """
        import arviz as az

        idata = self._require_fit()
        if var_names is None:
            var_names = list(self.info.summary_vars)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # single-draw / single-chain
            summary = az.summary(idata, var_names=var_names, round_to=round_to, **kwargs)
        self.summary = summary
        if printout:
            print(summary)
        return summary

    summarize = summarise

    def data_summary(self, printout: bool = True, **kwargs: Any) -> pd.DataFrame:
        """Tabulate the inferred true values ``vals`` (latent models only).

        If the trace lacks posterior draws of missing values that were integrated out
        (it was not sampled with :func:`pybaycor.fit_model`, or the draws failed, so
        that they are ``NaN``), their values are drawn from the conditional distribution
        for this call, with a warning. These draws use a seed that is fixed for the
        trace, so repeated calls give the same table; the trace is not modified
        (:func:`pybaycor.impute_missing` stores draws in it).
        """
        import arviz as az

        idata = self._require_fit()
        if not self.info.has_latent:
            raise ValueError("This model has no latent values: every entry is exact and observed")
        if _needs_imputation(idata["posterior"], self.data, self.info):
            # A trace without draws of the integrated-out values (see
            # _reported_vals): summarise draws of them instead.
            vals = _reported_vals(idata["posterior"], self.data, self.info)
            idata = xr.DataTree.from_dict({"posterior": vals.to_dataset(name="vals")})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            summary = az.summary(idata, var_names=["vals"], **kwargs)
        if printout:
            print(summary)
        return summary

    def correlation_summary(self, **kwargs: Any) -> pd.DataFrame:
        """Per-pair posterior summary of the correlation coefficients.

        See :func:`pybaycor.stats.correlation_summary`; includes the posterior
        probability of a positive correlation and the Savage-Dickey Bayes factor
        against zero correlation. ``rope=0.1`` adds the posterior probability that
        the correlation is larger in size than 0.1, and ``bf_method="kde"`` selects
        the density estimator of pybaycor 0.3 for the Bayes factor. The column
        ``bf10`` is an estimate of the Bayes factor, and ``nan`` where the draws do not
        reach the null value. In those rows ``bf10_lower`` is a lower bound instead:
        the draws show that the Bayes factor is at least that large, not how large it
        is. ``log10_bf10_extrapolated`` is a point value for ranking pairs, as a
        base-10 logarithm: of ``bf10`` where that is an estimate, and of an
        order-of-magnitude extrapolation that overstates the evidence elsewhere.
        Quote ``bf10``, or ``bf10_lower`` as "at least".
        """
        idata = self._require_fit()
        kwargs.setdefault("eta", float(self.info.priors["eta"]))
        kwargs.setdefault("names", self.names)
        return correlation_summary(idata, **kwargs)

    def correlation(self, i: int = 0, j: int = 1) -> np.ndarray:
        """Posterior samples of the correlation between variables ``i`` and ``j``."""
        return correlation_samples(self._require_fit(), i, j)

    def bayes_factor(
        self,
        i: int = 0,
        j: int = 1,
        ref_val: float = 0.0,
        *,
        method: str = "fisher",
        details: bool = False,
    ) -> float | BayesFactorDetails:
        """Savage-Dickey Bayes factor ``BF10`` for ``corr[i, j] != ref_val``.

        ``method`` selects the estimator of the posterior density, see
        :func:`pybaycor.stats.bayes_factor`. With the default, ``"fisher"``, too few
        draws lie around ``ref_val`` to estimate the posterior density there for every
        clearly detected correlation. The draws then support only a **lower bound**
        on the Bayes factor, and that bound is the value returned, with a
        :class:`~pybaycor.BayesFactorWarning` that says so: the Bayes factor is at
        least that large (at a confidence level of 97.5%), so a threshold that the
        value passes is passed, but the value depends on the number of draws and does
        not rank correlations. Only such "greater than" decisions are safe: with few
        effective draws the bound can be below 1, so a small value returned with the
        warning is not evidence for the null. ``details=True`` returns a
        :class:`~pybaycor.stats.BayesFactorDetails` with the estimate (``bf10``), the
        lower bound (``bf10_lower``; one of the two is ``nan``) and the logarithm of an
        extrapolated point value, an order of magnitude at best. The number of draws
        is the effective sample size of the coefficient, as in
        :meth:`correlation_summary`.
        """
        idata = self._require_fit()
        return bayes_factor(
            correlation_samples(idata, i, j),
            eta=float(self.info.priors["eta"]),
            n_dim=self.ndim,
            ref_val=ref_val,
            method=method,
            ess=_effective_draws(_posterior(idata), i, j) if method == "fisher" else None,
            details=details,
        )

    def prob_outside_rope(
        self, i: int = 0, j: int = 1, *, rope: float, ref_val: float = 0.0
    ) -> float:
        """Posterior probability ``P(|corr[i, j] - ref_val| > rope)``.

        The probability that the correlation is larger in size than ``rope``, the
        smallest correlation that matters in the application; see
        :func:`pybaycor.stats.prob_outside_rope`.
        """
        return prob_outside_rope(self.correlation(i, j), rope, ref_val=ref_val)

    def inferred_values(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and standard deviation of the true values (latent models).

        If the trace lacks posterior draws of missing values that were integrated out
        (it was not sampled with :func:`pybaycor.fit_model`, or the draws failed, so
        that they are ``NaN``), their values are drawn from the conditional distribution
        for this call, with a warning. These draws use a seed that is fixed for the
        trace, so repeated calls return the same numbers; the trace is not modified
        (:func:`pybaycor.impute_missing` stores draws in it). A trace with a single
        sample (a point estimate) gets their conditional means instead of one draw.

        A trace whose integrated-out values were filled with
        ``impute_missing(idata, draw=False)`` holds conditional means, not draws. It is
        read as it is, without a message, and the standard deviation returned for
        those values is zero: it does not measure their uncertainty.

        Returns
        -------
        mean, sd : ndarray of shape (n_points, n_dim)
        """
        idata = self._require_fit()
        if not self.info.has_latent:
            return self.data.values.copy(), np.zeros(self.data.shape)
        vals = _reported_vals(idata["posterior"], self.data, self.info)
        dims = [dd for dd in ("chain", "draw") if dd in vals.dims]
        return vals.mean(dims).to_numpy(), vals.std(dims).to_numpy()

    # ------------------------------------------------------------------ model checking
    def sample_posterior_predictive(
        self,
        draws: int | None = None,
        *,
        random_seed: int | np.random.Generator | None = None,
        recensor: bool = True,
    ) -> xr.DataTree:
        """Simulate replicated data sets from the posterior, in the units of the data.

        Each replicated data set is drawn from one posterior draw of the population
        parameters (``mu``, ``cov`` and, where present, ``nu`` and ``error_scale``):
        new true values for every data point from the multivariate Normal or
        Student-t, then the measurement model of the input, entry by entry. The
        simulation does not use the PyMC model, so it works in the same way for every
        model structure (``info.case``), including the entries whose likelihood is a
        potential.

        Entry by entry, a replicated data set is built as follows:

        * an exact entry is the new true value;
        * an uncertain entry is the new true value plus two-piece Normal noise with
          the entry's quoted uncertainties (times the error-scale factor, if inferred);
        * an entry that is censored in the input is simulated in the same way and then
          compared with the limits of that entry. Inside the censoring interval it is
          censored again; outside, it is a measurement and keeps the simulated value;
        * an entry that is measured in the input is censored in a replicated data set
          if its simulated measurement falls below its ``detection_limit`` (an upper
          limit, recorded at that threshold) or above its ``saturation_limit`` (a
          lower limit). Where the threshold is unknown, which is the default, it has
          no limit to compare with and is never censored;
        * an entry that is missing in the input is missing (``NaN``).

        The thresholds are taken as fixed for each entry and independent of its true
        value: every replicated data set draws a new true value for the entry and
        keeps the entry's thresholds and uncertainties.

        With the thresholds of the measured entries (see
        :class:`~pybaycor.data.CorrelationData`), the censoring pattern of a
        replicated data set is drawn from the model like the values: the number of
        censored entries and the distribution of the values on either side of the
        limits can then be compared with the input. Without them, only the entries
        that are censored in the input can be censored, and those comparisons are not
        valid (see the Notes).

        A censored entry is recorded by one number, in the replicated data sets and in
        the ``observed_data`` group alike, so that the two are compared like for like:
        an upper limit by its limit (``data.upper``) and a lower limit by its limit
        (``data.lower``), also where the input stores another value for the entry (a
        value of 5 given with ``upper=3`` is recorded as 3). An interval-censored entry
        has two limits; it is recorded by the midpoint of its bounds, which is also
        where :meth:`plot_data` places it, whatever value the input stores for it.

        Parameters
        ----------
        draws : int, optional
            Number of replicated data sets. By default there is one per posterior
            draw, with the ``chain`` and ``draw`` coordinates of the posterior; see
            the Notes for what that costs. Otherwise that many posterior draws are
            picked at random (with replacement only when ``draws`` exceeds the number
            available, as for a MAP fit) and the result has a single chain.
        random_seed : int or numpy.random.Generator, optional
            Seed, or a generator to draw from.
        recensor : bool, default True
            Compare the censored entries with their limits, as described above. With
            ``False`` they keep their simulated values, which shows what the model
            predicts behind the limits; such values are not comparable with the
            stored limits of the input.

        Returns
        -------
        xarray.DataTree
            A new tree (the trace is not modified) with three groups:

            * ``posterior_predictive``: the variable ``obs`` with dims
              ``(chain, draw, point, feature)``, the replicated data sets, and the
              integer variables ``posterior_chain`` and ``posterior_draw`` with dims
              ``(chain, draw)``: the positions, along the ``chain`` and ``draw``
              dimensions of the posterior, of the draw each replicated data set was
              simulated from (see the Notes);
            * ``observed_data``: the variable ``obs`` with dims ``(point, feature)``,
              the input as it is recorded for the comparison. This is the value of a
              measured entry, the number described above for a censored entry (the
              limit of an upper or a lower limit, not the value stored with it) and
              ``NaN`` for a missing entry;
            * ``censoring``: boolean masks of the censored entries, ``predictive``
              with dims ``(chain, draw, point, feature)`` for the replicated data sets
              and ``observed`` with dims ``(point, feature)`` for the input; the kind
              of censoring of each entry, ``predictive_kind`` and ``observed_kind``
              with the same dims, as ``int8`` in the codes of
              :attr:`CorrelationData.censoring <pybaycor.data.CorrelationData>`
              (0 not censored, -1 upper limit, 1 lower limit, 2 interval). Code 0
              covers measured and missing entries alike; a missing entry is the one
              whose ``obs`` is ``NaN``. With ``recensor=False`` no replicated entry is
              censored, so ``predictive`` is all ``False`` and ``predictive_kind``
              all 0, while the ``observed`` pair still describes the input. The
              group also holds the
              thresholds used, ``detection_limit`` and ``saturation_limit`` with dims
              ``(point, feature)`` (``NaN`` = unknown; the own limit of an upper or
              lower limit); and, with dim ``feature``, ``thresholds_known``, whether
              the censoring of each variable could be reproduced
              (:attr:`CorrelationData.thresholds_known
              <pybaycor.data.CorrelationData.thresholds_known>`), and
              ``limits_without_uncertainty``, whether the variable has censored
              entries that lack the measurement uncertainty of its other entries and
              were not declared to be limits on the true values
              (:attr:`CorrelationData.limits_without_uncertainty
              <pybaycor.data.CorrelationData.limits_without_uncertainty>`). With both
              thresholds, an entry that is an upper limit in the input can come back
              as a lower limit (recorded at its saturation limit); the mask
              ``predictive`` pools both kinds and ``predictive_kind`` tells them
              apart.

            The groups have the names ArviZ uses, but the tree is not meant to be
            passed to the ``arviz.plot_ppc_*`` functions as it is: they would pool
            all variables, whatever their units, into one distribution, and they do
            not accept the ``NaN`` of missing entries. :meth:`plot_ppc` splits the
            variables, drops the missing entries and calls those functions.

        Raises
        ------
        ValueError
            If ``draws`` is not a positive integer (a Python or NumPy integer, or a
            zero-dimensional integer array; not a bool, a float or a string), or if a
            posterior draw has non-finite population parameters.

        Notes
        -----
        The replicated data sets are new data points from the population, not new
        measurements of the inferred true values ``vals``. They check the population
        model and the measurement model together.

        With ``draws=``, the ``chain`` and ``draw`` coordinates of the result number
        the replicated data sets and say nothing about the posterior: the replicated
        data set labelled ``draw=3`` was not simulated from draw 3 of the trace, and
        arithmetic between the two aligns on those labels without an error. Use
        ``posterior_chain`` and ``posterior_draw`` to pair them. They are positions,
        for ``isel``, and are passed without their own coordinates (``.variable``),
        which would otherwise conflict with those of the posterior::

            pp = ppc["posterior_predictive"]
            mu_used = (
                bc.trace["posterior"]["mu"]
                .isel(chain=pp["posterior_chain"].variable, draw=pp["posterior_draw"].variable)
                .drop_vars(["chain", "draw"], errors="ignore")
            )
            # dims (chain, draw, feature), in the order of pp["obs"]

        The selection keeps the ``chain`` and ``draw`` labels of the trace as
        two-dimensional coordinates, which cannot be used with ``sel``;
        ``drop_vars`` removes them. With ``draws=None`` the two variables number the
        draws of the posterior in order. They are positions in the trace as it is
        when this method is called.

        The result holds one float, one boolean and one ``int8`` per entry of every
        replicated data set, that is ``10 * n_rep * n_points * n_dim`` bytes: about
        200 MB for the 4000 draws of a default fit of 1000 points in 5 variables. The time grows in
        proportion as well (one pass over the data per replicated data set). A few
        hundred replicated data sets are enough for most checks, so pass ``draws``
        for large data sets or long chains.

        Without ``detection_limit``/``saturation_limit`` for the measured entries,
        only the entries that are censored in the input can be censored in a
        replicated data set, so the input has the largest possible number of censored
        entries. That number is then not a valid check, and the replicated data
        contain more values beyond the limits than the input does. Both become
        valid checks for a variable whose censoring a replicated data set can
        reproduce (:attr:`CorrelationData.thresholds_known
        <pybaycor.data.CorrelationData.thresholds_known>`): every measured entry
        has the threshold on the side of the variable's limits (``detection_limit``
        for upper limits, ``saturation_limit`` for lower limits), no entry is
        interval-censored, and no limit lacks the measurement uncertainty that
        other entries of the variable have (unless such limits were declared to
        apply to the true values, ``limits_apply_to_true_value``).

        Examples
        --------
        >>> import numpy as np, pybaycor as pbc
        >>> rng = np.random.default_rng(0)
        >>> data = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=50)
        >>> bc = pbc.BayesianCorrelation(data)
        >>> idata = bc.fit(draws=500, tune=500)  # doctest: +SKIP
        >>> ppc = bc.sample_posterior_predictive(draws=200, random_seed=1)  # doctest: +SKIP
        >>> ppc["posterior_predictive"]["obs"].shape  # doctest: +SKIP
        (1, 200, 50, 2)
        """
        post = self._require_fit()["posterior"].to_dataset()
        if draws is not None:
            # Anything that is an integer by operator.index, which leaves out floats
            # (int(1.9) would silently give 1) and strings. bool is a subclass of int
            # and is left out explicitly.
            given = draws
            try:
                if isinstance(draws, (bool, np.bool_)):
                    raise TypeError
                draws = operator.index(draws)
            except TypeError:
                raise ValueError(f"draws must be a positive integer; got {given!r}") from None
            if draws < 1:
                raise ValueError(f"draws must be a positive integer; got {given!r}")
        return _predictive_tree(
            self.data, post, draws, np.random.default_rng(random_seed), recensor
        )

    # ------------------------------------------------------------------ p-values
    def null_pvalue(
        self,
        i: int = 0,
        j: int = 1,
        *,
        n_sim: int = 50,
        statistic: str = "mean",
        random_seed: int | np.random.Generator | None = None,
        draws: int = 300,
        tune: int = 300,
        chains: int = 2,
        method: Method = "nuts",
        nuts_sampler: NutsSampler | None = None,
        target_accept: float = 0.9,
        vi_iterations: int = 30_000,
        progressbar: bool = False,
        return_null_distribution: bool = False,
        **fit_kwargs: Any,
    ) -> float | tuple[float, np.ndarray]:
        """Parametric-bootstrap p-value for the correlation between ``i`` and ``j``.

        The procedure follows issue #6: the model is refitted with the correlation
        fixed at zero, synthetic data sets with the same size, uncertainties and
        censoring pattern are drawn from that null posterior, each is refitted with the
        full model, and the p-value is the fraction of simulations whose summary
        statistic of ``|rho|`` is at least as large as the one observed.

        This is expensive (``n_sim`` complete fits). The Bayes factor and posterior
        probability in :meth:`correlation_summary` are cheaper alternatives.

        Each synthetic data set is drawn from one draw of the null posterior: true
        values from independent variables with its ``mu``, scales and, for a robust
        model, ``nu``, and measurement noise from the quoted uncertainties of each
        entry, times its ``error_scale`` factors when the model infers them
        (``error_scale=True``). The synthetic data sets quote the uncertainties of the
        input, so their fits infer the factors again.

        The test is conditional on the censoring and missing pattern of the data:
        every synthetic data set has the censored entries of the input, with their
        limits, and its measured entries are never censored, whatever their
        simulated values and whatever ``detection_limit`` or ``saturation_limit``
        the data have. This keeps the structure of the model fixed, so one compiled
        model serves all the fits. The p-value therefore answers how unusual the
        observed correlation is among data sets censored in the same entries. How
        much that matters for heavily censored data has not been measured.

        Parameters
        ----------
        i, j : int
            The pair of variables.
        n_sim : int
            Number of simulated data sets.
        statistic : {"mean", "median"}
            Posterior statistic of ``|rho|`` to compare.
        random_seed : int or numpy.random.Generator, optional
            Seed, or a generator to draw from.
        draws, tune, chains, method, nuts_sampler, target_accept, vi_iterations, progressbar
            Settings for the fit of the null model and the fits of the simulated data
            sets, as in :func:`~pybaycor.inference.fit_model`.
        return_null_distribution : bool
            Also return the simulated statistics.
        **fit_kwargs
            Passed to every one of those fits, and from there to the underlying PyMC
            function, as with :meth:`fit`: for example ``parallel=False`` for
            ``method="pathfinder"``, or ``cores=1`` for NUTS.

        Returns
        -------
        float, or (float, ndarray)
        """
        self._require_fit()
        if "impute" in fit_kwargs:
            raise TypeError(
                "null_pvalue() does not take impute=: its fits use only the population "
                "parameters, so they never draw the integrated-out missing values."
            )
        fit_settings = dict(
            method=method,
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler=nuts_sampler,
            target_accept=target_accept,
            vi_iterations=vi_iterations,
            progressbar=progressbar,
            impute=False,  # only the population parameters are used
            **fit_kwargs,
        )
        rng = np.random.default_rng(random_seed)
        stat_fn = {"mean": np.mean, "median": np.median}[statistic]
        observed = float(stat_fn(np.abs(self.correlation(i, j))))

        with warnings.catch_warnings():
            # Already raised when the model of this object was built.
            warnings.filterwarnings("ignore", message=".*distinct patterns", category=UserWarning)
            null_model, _ = build_model(
                self.data,
                robust=self.robust,
                priors=self.priors,
                error_scale=self.error_scale,
                standardize=self.standardize,
                transform=self.info.transform,
                independent=True,
                marginalise_missing=self.info.marginalise_missing,
            )
        null_idata, _ = fit_model(null_model, random_seed=int(rng.integers(2**31)), **fit_settings)
        post = null_idata["posterior"]
        sample_dims = [dd for dd in ("chain", "draw") if dd in post["mu"].dims]
        mu_s = post["mu"].stack(sample=sample_dims).transpose("sample", ...).to_numpy()
        sd_s = post["chol_stds"].stack(sample=sample_dims).transpose("sample", ...).to_numpy()
        nu_s = post["nu"].stack(sample=sample_dims).to_numpy() if "nu" in post else None
        # The factors on the quoted uncertainties that the null model inferred. Without
        # them the synthetic data would have the quoted noise, not the noise of the
        # model they are said to be drawn from.
        scale_s = (
            post["error_scale"].stack(sample=sample_dims).transpose("sample", ...).to_numpy()
            if "error_scale" in post
            else None
        )
        n_samp = mu_s.shape[0]

        stats = np.empty(n_sim)
        sim_model: Any = None
        sim_info: ModelInfo | None = None
        for s in range(n_sim):
            idx = int(rng.integers(n_samp))
            # Independent variables (the null), with the measurement noise, censoring
            # pattern and missing pattern of the real data set.
            sim_data = simulate_data(
                self.data,
                mu_s[idx],
                rng,
                stds=sd_s[idx],
                nu=None if nu_s is None else nu_s[idx],
                error_scale=None if scale_s is None else scale_s[idx],
            )
            if sim_model is None:
                # The simulated data sets share the uncertainty and censoring pattern of
                # the real data, so one model with mutable values serves all of them.
                with warnings.catch_warnings():
                    # Already raised when the model of this object was built.
                    warnings.filterwarnings(
                        "ignore", message=".*distinct patterns", category=UserWarning
                    )
                    sim_model, sim_info = build_model(
                        sim_data,
                        robust=self.robust,
                        priors=self.priors,
                        error_scale=self.error_scale,
                        standardize=self.standardize,
                        transform=self.info.transform,
                        mutable_values=True,
                        marginalise_missing=self.info.marginalise_missing,
                    )
            else:
                set_model_values(sim_model, sim_info, sim_data)
            sim_idata, _ = fit_model(
                sim_model, random_seed=int(rng.integers(2**31)), **fit_settings
            )
            stats[s] = stat_fn(np.abs(correlation_samples(sim_idata, i, j)))
        pvalue = float((np.sum(stats >= observed) + 1) / (n_sim + 1))
        if return_null_distribution:
            return pvalue, stats
        return pvalue

    # ------------------------------------------------------------------ plotting
    def plot_trace(
        self,
        plotfile: str | None = None,
        show: bool = False,
        var_names: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Trace and marginal plots of the population parameters.

        Parameters
        ----------
        plotfile : str, optional
            Save the figure to this file.
        show : bool, default False
            Call :func:`matplotlib.pyplot.show`.
        var_names : list of str, optional
            Trace variables to show; defaults to ``mu``, ``chol_corr`` and, where present,
            ``nu`` and ``error_scale``.
        **kwargs
            Passed to :func:`pybaycor.plotting.plot_trace`.
        """
        from . import plotting

        if var_names is None:
            var_names = [v for v in self.info.summary_vars if v != "chol_stds"]
        return plotting.plot_trace(
            self._require_fit(), var_names=var_names, plotfile=plotfile, show=show, **kwargs
        )

    def plot_data(
        self,
        plot_input: bool = True,
        plot_fitted: bool = True,
        plotfile: str | None = None,
        show: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Scatter plots of every pair of variables with the inferred 95% ellipse.

        Uncertain points carry error bars, censored points are drawn as arrows, and for
        latent models the inferred true values can be overlaid.

        Parameters
        ----------
        plot_input : bool, default True
            Draw the input data.
        plot_fitted : bool, default True
            Draw the inferred true values (latent models only).
        plotfile : str, optional
            Save the figure to this file.
        show : bool, default False
            Call :func:`matplotlib.pyplot.show`.
        **kwargs
            Passed to :func:`pybaycor.plotting.plot_data`.
        """
        from . import plotting

        return plotting.plot_data(
            self.data,
            self._require_fit(),
            self.info,
            plot_input=plot_input,
            plot_fitted=plot_fitted,
            plotfile=plotfile,
            show=show,
            **kwargs,
        )

    def plot_corner(
        self,
        point_estimate: str = "mean",
        plotfile: str | None = None,
        show: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Corner plot of the correlation coefficients (and ``nu`` for robust models).

        Parameters
        ----------
        point_estimate : {"mean", "median", "mode"}
            Point estimate to mark.
        plotfile : str, optional
            Save the figure to this file.
        show : bool, default False
            Call :func:`matplotlib.pyplot.show`.
        **kwargs
            Passed to :func:`pybaycor.plotting.plot_corner`.
        """
        from . import plotting

        return plotting.plot_corner(
            self._require_fit(),
            self.info,
            point_estimate=point_estimate,
            plotfile=plotfile,
            show=show,
            **kwargs,
        )

    def _check_ppc(self, ppc: xr.DataTree) -> None:
        """Raise if ``ppc`` was not simulated for the data of this object."""
        try:
            obs = ppc["observed_data"]["obs"]
            given = obs.transpose("point", "feature").to_numpy()
            names = [str(v) for v in obs["feature"].to_numpy()]
        except (KeyError, ValueError, AttributeError, TypeError):
            return  # not a predictive tree: plotting.plot_ppc says what is missing
        expected = recorded_values(self.data)
        if (
            given.shape != expected.shape
            or names != [str(v) for v in self.data.names]
            or not np.array_equal(given, expected, equal_nan=True)
        ):
            raise ValueError(
                "ppc was not simulated for the data of this object: its observed_data "
                f"group ({given.shape[0]} points of {names}) does not hold the values "
                f"that a check of this BayesianCorrelation records ({self.npoints} points "
                f"of {list(self.names)}). Pass the result of this object's "
                "sample_posterior_predictive(), or use pybaycor.plotting.plot_ppc for a "
                "tree from elsewhere."
            )

    @staticmethod
    def _ppc_n_rep(ppc: xr.DataTree, calibration: str) -> int:
        """Return the number of replicated data sets of ``ppc``; refuse ``recensor=False``."""
        flags = ppc["censoring"].to_dataset() if "censoring" in ppc.children else None
        if flags is not None and flags.attrs.get("recensor") == 0:
            raise ValueError(
                f"calibration={calibration!r} replicates the data with their censoring, "
                "so it needs a ppc made with the default recensor=True"
            )
        predictive = ppc["posterior_predictive"]["obs"]
        return int(
            np.prod([predictive.sizes[dd] for dd in ("chain", "draw") if dd in predictive.dims])
        )

    def _pit_single_draw(
        self,
        n_rep: int,
        n_draws: int,
        n_reference: int,
        rng: np.random.Generator,
        method: str,
    ) -> tuple[dict[str, float], int]:
        """Return the p-values of ``calibration="single_draw"`` and the number of draws used.

        For each of ``n_draws`` posterior draws (all of them if the fit has fewer),
        ``n_rep`` data sets are replicated from that one draw, and the statistic of
        the PIT check of the input against them is ranked among those of
        ``n_reference`` of the replicated data sets, each treated as the data in turn.
        The p-values of the draws are combined by their median times ``n / k``
        (:func:`pybaycor.plotting._combined_p_value`), per variable.
        """
        from . import plotting

        post = self._require_fit()["posterior"].to_dataset()
        sizes = [post["mu"].sizes[dd] for dd in ("chain", "draw") if dd in post["mu"].dims]
        n_samp = int(np.prod(sizes)) if sizes else 1
        if n_samp < 2:
            raise ValueError(
                "calibration='single_draw' needs draws from the posterior, but this fit "
                "holds a single point estimate (method='map'); use calibration='none'"
            )
        picks = rng.choice(n_samp, size=min(n_draws, n_samp), replace=False)
        p_values: dict[str, list[float]] = {}
        # A generator of its own for every draw, so that a draw gives the same result
        # however many are used.
        for pick, child in zip(picks, rng.spawn(picks.size), strict=True):
            tree = _predictive_tree(self.data, post, n_rep, child, True, sample=int(pick))
            results = plotting._ppc_pit_results(tree, child, method, n_reference=n_reference)
            for name, result in results.items():
                p_values.setdefault(name, []).append(result.p_value)
        combined = {name: plotting._combined_p_value(ps) for name, ps in p_values.items()}
        return combined, int(picks.size)

    def _refit_fingerprint(
        self,
        n_rep: int,
        method: str,
        build: Mapping[str, Any],
        settings: Mapping[str, Any],
        seed: int | None,
    ) -> dict[str, Any]:
        """Return what the statistics of refits belong to, for :class:`RefitReference`."""
        d = self.data
        digest = hashlib.sha256()
        arrays = (
            recorded_values(d),
            d.sigma_lower,
            d.sigma_upper,
            d.censoring,
            d.lower,
            d.upper,
            # The thresholds decide how the replicated data sets of the refits are
            # censored, and the declaration of bare limits how they are simulated.
            # Data pickled before these existed have none.
            getattr(d, "detection_limit", np.full(d.shape, np.nan)),
            getattr(d, "saturation_limit", np.full(d.shape, np.nan)),
            getattr(d, "limits_apply_to_true_value", np.zeros(d.shape[1], dtype=bool)),
        )
        for array in arrays:
            digest.update(np.ascontiguousarray(np.asarray(array, dtype=float)).tobytes())
        digest.update(repr([str(v) for v in d.names]).encode())
        return {
            "data": digest.hexdigest(),
            "number of replicated data sets": int(n_rep),
            "method": str(method),
            "model settings": _settings_digest(build),
            "fit method": str(settings.get("method", "nuts")),
            "random_seed": seed,
        }

    def _pit_refit_reference(
        self,
        n_rep: int,
        n_reference: int,
        rng: np.random.Generator,
        method: str,
        refit_kwargs: dict[str, Any] | None,
        given: Any = None,
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Return the PIT test statistics of refits, the reference of ``calibration="refit"``.

        ``n_reference`` data sets are replicated from the posterior, one posterior draw
        each, with the censored entries of the input compared with their limits. The
        model is fitted to each, ``n_rep`` replicated data sets are simulated from that
        fit, and the statistic of the PIT check is computed as it is for the input.
        Returns one array of ``n_reference`` statistics per variable of the data.

        ``given`` holds the statistics of refits that were completed in an earlier
        call (:attr:`PitRefitError.reference`); only the remaining ones are fitted.
        Every refit has a random generator of its own, the child of ``rng`` at its
        index, so the remaining refits are the ones the earlier call would have made.
        ``seed`` is the ``random_seed`` of the call if it is an integer; it is part
        of the fingerprint of the statistics, which ``given`` must match.
        """
        from . import plotting

        names = [str(v) for v in self.data.names]
        reference: dict[str, list[float]] = {name: [] for name in names}
        settings = {**self.fit_kwargs, "progressbar": False, **(refit_kwargs or {})}
        build = {
            "robust": self.robust,
            "priors": self.priors,
            "error_scale": self.error_scale,
            "standardize": self.standardize,
            "transform": self.info.transform,
        }
        fingerprint = self._refit_fingerprint(n_rep, method, build, settings, seed)
        skip = (os.path.dirname(__file__) + os.sep,)
        if isinstance(given, PitRefitError):
            given = given.reference
        if given is not None:
            earlier = getattr(given, "fingerprint", None)
            if earlier is None:
                warnings.warn(
                    "refit_reference is a plain mapping, so it cannot be checked that "
                    "its statistics were computed for these data, this model, this "
                    "number of replicated data sets and this method; pass the "
                    "PitRefitError of the earlier call, or its reference attribute, "
                    "to have that checked.",
                    UserWarning,
                    skip_file_prefixes=skip,
                )
            else:
                differing = [
                    key
                    for key, value in fingerprint.items()
                    if earlier.get(key) != value
                    and not (key == "random_seed" and None in (value, earlier.get(key)))
                ]
                if differing:
                    raise ValueError(
                        "refit_reference holds statistics of refits that were made for "
                        f"something else: {', '.join(differing)} differ"
                        f"{'s' if len(differing) == 1 else ''} from the call that "
                        "computed them. Statistics of other data, another model, another "
                        "number of replicated data sets or another method are not a "
                        "reference for this check; repeat the call without "
                        "refit_reference=, or with the settings of the earlier call."
                    )
            try:
                reference = {
                    name: [float(v) for v in np.asarray(given[name], dtype=float).ravel()]
                    for name in names
                }
            except (KeyError, TypeError, ValueError, IndexError):
                raise ValueError(
                    "refit_reference must map the name of every data variable "
                    f"({names}) to the statistics of the completed refits, as the "
                    "reference attribute of a PitRefitError does"
                ) from None
            lengths = {len(v) for v in reference.values()}
            if len(lengths) != 1 or not all(np.isfinite(v).all() for v in reference.values()):
                raise ValueError(
                    "refit_reference must hold the same number of finite statistics "
                    "for every data variable"
                )
        done = len(reference[names[0]])
        post = self._require_fit()["posterior"].to_dataset()
        sizes = [post["mu"].sizes[dd] for dd in ("chain", "draw") if dd in post["mu"].dims]
        n_post = int(np.prod(sizes)) if sizes else 1
        d = self.data
        shared_model: Any = None
        shared_info: ModelInfo | None = None
        divergent = unconverged = 0
        fewest: int | None = None
        for k, child in enumerate(rng.spawn(max(n_reference, done))):
            if k < done:
                continue
            try:
                one = _predictive_tree(d, post, 1, child, True)
                rep_data = replicated_data(
                    d,
                    one["posterior_predictive"]["obs"].to_numpy()[0, 0],
                    one["censoring"]["predictive_kind"].to_numpy()[0, 0],
                )
                if np.array_equal(rep_data.censoring, d.censoring):
                    # The censored entries are those of the input, at the same limits:
                    # one model with mutable values serves every such data set.
                    if shared_model is None:
                        shared_model, shared_info = build_model(
                            rep_data, mutable_values=True, **build
                        )
                    else:
                        set_model_values(shared_model, shared_info, rep_data)
                    model = shared_model
                else:
                    model, _ = build_model(rep_data, **build)
                idata, _ = fit_model(model, random_seed=int(child.integers(2**31)), **settings)
                refit_post = idata["posterior"].to_dataset()
                tree = _predictive_tree(rep_data, refit_post, n_rep, child, True)
                results = plotting._ppc_pit_results(tree, child, method)
            except Exception as err:
                completed = RefitReference(
                    {name: np.asarray(values) for name, values in reference.items()},
                    fingerprint,
                )
                raise PitRefitError(
                    f"Refit {k + 1} of {n_reference} for calibration='refit' failed "
                    f"({type(err).__name__}: {err}); {k} had been completed. Their "
                    "statistics are in the reference attribute of this error: pass it "
                    "(or the error) as refit_reference= with the same random_seed (and "
                    "ppc=, if one was given) to fit only the remaining ones, after "
                    "changing refit_kwargs= if the fit itself failed. Lowering "
                    "n_calibration to use them as they are leaves out the data set whose "
                    "fit failed, and with it the kind of data set that makes the fit "
                    "fail, so the reference is then a selected one.",
                    completed=k,
                    reference=completed,
                ) from err
            for name in names:
                reference[name].append(results[name].statistic)
            has_divergences, rhat = _fit_problems(idata)
            divergent += has_divergences
            unconverged += rhat > _REFIT_RHAT
            size = int(
                np.prod(
                    [refit_post.sizes[dd] for dd in ("chain", "draw") if dd in refit_post.sizes]
                )
            )
            fewest = size if fewest is None else min(fewest, size)
        if divergent or unconverged:
            warnings.warn(
                f"Of the {n_reference - done} refits of calibration='refit', {divergent} "
                f"had divergent transitions and {unconverged} had an R-hat above "
                f"{_REFIT_RHAT} for mu or cov. Their statistics are part of the reference "
                "all the same, so the p-value may be off; give the refits more draws or "
                "a higher target_accept through refit_kwargs=.",
                UserWarning,
                skip_file_prefixes=skip,
            )
        if fewest is not None and fewest < min(n_rep, n_post):
            warnings.warn(
                f"The refits of calibration='refit' have {fewest} posterior draws each, "
                f"fewer than the {n_rep} replicated data sets that are simulated from "
                f"each of them and fewer than the {n_post} draws of the fit of the input: "
                "their replicated data sets use posterior draws more than once, which "
                "the input's do not, so the input and the reference are not treated "
                "alike. Give the refits at least as many draws (refit_kwargs=), or "
                "fewer replicated data sets (draws=).",
                UserWarning,
                skip_file_prefixes=skip,
            )
        return {name: np.asarray(values) for name, values in reference.items()}

    def plot_ppc(
        self,
        kind: str | None = None,
        *,
        var_names: Sequence[str] | str | None = None,
        draws: int | None = None,
        random_seed: int | np.random.Generator | None = None,
        ppc: xr.DataTree | None = None,
        calibration: str | None = None,
        n_calibration: int | None = None,
        calibration_draws: int | None = None,
        refit_kwargs: dict[str, Any] | None = None,
        refit_reference: Mapping[str, ArrayLike] | None = None,
        plotfile: str | None = None,
        show: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Posterior predictive check of each variable.

        Compares replicated data sets from :meth:`sample_posterior_predictive` with
        the input, one panel per variable: by default the distribution of each
        variable in a number of replicated data sets and in the input, and with
        ``kind="pit"`` the uniformity of the probability integral transform (PIT).
        Missing entries are left out. A censored entry is recorded by one number, in
        the input and in the replicated data alike (a limit for upper and lower
        limits, the midpoint of the bounds for an interval).

        The distribution panels are not a valid check for a variable with censored
        entries whose measured entries have no known ``detection_limit`` (or
        ``saturation_limit``, for lower limits), and a warning says so: only the
        entries that are censored in the input can then be censored in a replicated
        data set, so for a correct model the input has a peak at the limits that the
        replicated data sets lack. Where the censoring of a variable can be
        reproduced (:attr:`CorrelationData.thresholds_known
        <pybaycor.data.CorrelationData.thresholds_known>`: the threshold of every
        measured entry is given, no entry is interval-censored and no limit lacks
        a measurement uncertainty that other entries have, unless it was declared a
        limit on the true value), the panels are a valid check and nothing is
        warned. The PIT check is not affected by missing thresholds: it compares
        every entry with its own replicates, pybaycor computes the PIT values itself,
        and a censored entry, which is tied with the replicates that are censored
        again, gets a random position among them. What the p-value of the PIT check
        means depends on ``calibration`` (see :func:`pybaycor.plotting.plot_ppc`).
        A variable with limits that lack the measurement uncertainty of its other
        entries, and were not declared to be limits on the true values
        (``limits_apply_to_true_value``), gets a warning of its own: if those entries
        were censored on noisy measurements, neither check is valid for it.

        Parameters
        ----------
        kind : {"kde", "hist", "ecdf", "dot", "auto", "pit"}, optional
            ``"pit"`` draws the PIT check. The others draw the distributions, as
            kernel density estimates, histograms, empirical distribution functions or
            quantile dot plots; ``"auto"`` leaves the choice to ArviZ (an empirical
            distribution function for fewer than 100 entries, a kernel density
            estimate otherwise), and so does omitting ``kind`` unless ArviZ's
            ``rcParams["plot.density_kind"]`` was changed. Upper and lower case are
            not distinguished.
        var_names : str or list of str, optional
            Names of the data variables to show; all of them by default.
        draws : int, optional
            Number of replicated data sets to simulate. By default this is the number
            that is drawn for the distributions (``num_samples``, 50 unless given)
            and 500 for the PIT check. Each uses a posterior draw picked at random;
            posterior draws are used more than once only if the fit has fewer than
            that (a single one for ``method="map"``), and for the distributions of a
            fit with between 2 and ``num_samples`` draws there is one replicated data
            set per draw instead.
        random_seed : int or numpy.random.Generator, optional
            Seed of the simulation, of the calibration (its simulations and refits)
            and of the random numbers in the PIT values (which break the ties of
            censored entries).
        ppc : xarray.DataTree, optional
            Replicated data sets from an earlier call of
            :meth:`sample_posterior_predictive` of this object, to use instead of
            simulating new ones; ``draws`` is then ignored and ``random_seed`` does not
            seed that simulation. A tree whose ``observed_data`` group does not hold
            the data of this object is rejected.
        calibration : {"none", "single_draw", "refit"}, optional
            For the PIT check: how the p-value in each panel is obtained; see
            :func:`pybaycor.plotting.plot_ppc` for what each accounts for and how
            they compare.

            * ``"none"`` (the default) shows the p-value of ArviZ's test of
              uniformity without calibration. With a fitted posterior it is too
              large, so the check errs on the side of not rejecting.
            * ``"single_draw"`` compares the input with replicated data sets that all
              come from one draw of the posterior, and ranks the test statistic of
              the input among those of ``n_calibration`` of these replicated data
              sets. The input and these data sets are exchangeable if the model is
              correct and its parameters were drawn from the prior, and nearly so
              for priors that are weak next to the data. This is repeated for
              ``calibration_draws`` posterior draws and the p-values are combined by
              their median times ``n / k`` (1.8 for nine draws). No further fit; a
              few seconds per variable. It needs draws from the posterior itself: a
              variational approximation (``method="advi"``, ``"fullrank_advi"`` or
              ``"pathfinder"``) is not covered by the argument, and a warning says
              so. The warning knows the method only from :meth:`fit`; for a trace
              attached in another way it is not given.
            * ``"refit"`` ranks the statistic among those of ``n_calibration`` data
              sets replicated from the posterior, each fitted anew and compared with
              replicates from its own fit, so that the reference includes the effect
              of fitting. This is slow: ``n_calibration`` complete fits, each
              followed by as many replicated data sets as the check of the input
              uses. A replicated data set whose censored entries are those of the
              input reuses one compiled model; any other (an entry that is censored
              in the input may come out as a measurement) needs a model of its own,
              which is built and compiled for it.

            The panel always shows the PIT values of the input among the replicated
            data sets of ``ppc``; the calibration changes the p-value only.
        n_calibration : int, optional
            Number of reference data sets: for ``"single_draw"`` 99 replicated data
            sets per posterior draw (all of them if there are fewer), for ``"refit"``
            49 refits. The smallest p-value that can be shown is
            ``1 / (n_calibration + 1)`` for ``"refit"`` and for ``"single_draw"``
            with ``calibration_draws=1``, and that times the factor of the
            combination for ``"single_draw"`` otherwise (1.8 for nine draws, so
            0.018 by default). A warning is given if it is above 0.05, so that the
            check could not reject at that level: for ``"refit"`` with fewer than 19
            refits, for ``"single_draw"`` with fewer than 35 reference data sets
            for nine draws (39 for an even number of draws).
        calibration_draws : int, optional
            Number of posterior draws of ``calibration="single_draw"``, 9 by default
            (all the draws of the fit if it has fewer). Each costs as many replicated
            data sets as the check of the input uses. With 1, the p-value of the one
            draw is shown as it is, without a factor: more powerful, but it differs
            from draw to draw, so fix ``random_seed`` before looking at it. It is a
            valid p-value under the condition given for ``"single_draw"`` above, and
            can reject a correct model too often when the prior is in conflict with
            the data, which the combination of several draws absorbs in part.
        refit_kwargs : dict, optional
            Settings of the fits of ``calibration="refit"``, which override those of
            the fit of the input (``draws``, ``tune``, ``chains``, ``method``,
            ``nuts_sampler``, ``target_accept``), e.g. ``{"draws": 300, "tune":
            300, "chains": 2}``. Other entries are passed to the sampler; the fit
            of the input does not record those it was given, so repeat them here.
            ``random_seed`` is not accepted: every refit has a seed of its own,
            derived from ``random_seed`` above. The refits should use the method of
            the original fit, and no fewer draws, so that the input and the
            reference are treated alike: the replicated data sets of a refit use its
            posterior draws more than once if it has fewer draws than there are
            replicated data sets, and a warning says so when the fit of the input
            has more.
        refit_reference : PitRefitError or RefitReference, optional
            Test statistics of refits completed in an earlier call that failed: the
            :class:`~pybaycor.PitRefitError` it raised, or its ``reference``
            attribute. Only the remaining ``n_calibration - len`` refits are fitted.
            With the same ``random_seed`` and the same ``ppc`` these are the refits
            the earlier call had still to make. The statistics are only meaningful
            for the same data, model, number of replicated data sets, ``method``
            and method of the fits; they carry a record of these, and of an integer
            ``random_seed``, and are rejected if this call differs in any of them.
            A different integer ``random_seed`` is refused; a ``random_seed`` of
            ``None`` in either call is not compared. Settings of the sampler
            (``draws``, ``tune``, ``chains``, ``target_accept`` and the like) may
            change for the retry and are not compared. A plain mapping of names to
            statistics is accepted with a warning, because it cannot be checked.
        plotfile : str, optional
            Save the figure to this file.
        show : bool, default False
            Call :func:`matplotlib.pyplot.show`.
        **kwargs
            Passed to :func:`pybaycor.plotting.plot_ppc`, e.g. ``num_samples`` for
            the distributions.

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        PitRefitError
            If a fit of ``calibration="refit"`` fails. The message says how many
            refits were completed, and the error carries their statistics
            (``reference``) for ``refit_reference=``.
        ValueError
            For a ``ppc`` that was not simulated for the data of this object,
            ``calibration="single_draw"`` on a fit with a single posterior sample
            (``method="map"``), ``calibration="single_draw"`` or ``"refit"`` with a
            ``ppc`` made with ``recensor=False``, ``random_seed`` in
            ``refit_kwargs``, a ``refit_reference`` that was computed for other data
            or settings, an option given with a calibration it does not apply to,
            and everything :func:`pybaycor.plotting.plot_ppc` rejects.

        Warns
        -----
        UserWarning
            With ``calibration="refit"``, if refits had divergent transitions or an
            R-hat above 1.05 (their statistics are used all the same), and if the
            refits have fewer posterior draws than replicated data sets are simulated
            from each while the fit of the input does not; if ``refit_reference`` is
            a plain mapping. With ``calibration="single_draw"``, for a fit by a
            variational approximation. With either, if the smallest p-value that
            can be shown is above 0.05. See also
            :func:`pybaycor.plotting.plot_ppc`.

        See Also
        --------
        pybaycor.plotting.plot_ppc : The errors and warnings, and a note on the PIT.

        Examples
        --------
        >>> import numpy as np, pybaycor as pbc
        >>> rng = np.random.default_rng(0)
        >>> data = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=50)
        >>> bc = pbc.BayesianCorrelation(data)
        >>> idata = bc.fit(draws=500, tune=500)  # doctest: +SKIP
        >>> fig = bc.plot_ppc(random_seed=1)  # doctest: +SKIP
        >>> fig = bc.plot_ppc("pit", random_seed=1)  # doctest: +SKIP
        >>> fig = bc.plot_ppc(  # doctest: +SKIP
        ...     "pit", random_seed=1, calibration="single_draw"
        ... )
        """
        from . import plotting

        post = self._require_fit()["posterior"]
        # Fail on a wrong kind or num_samples before simulating anything.
        kind, num_samples = plotting._ppc_options(kind, kwargs)
        calibration, n_calibration = plotting._ppc_calibration(kind, calibration, n_calibration)
        for option, value, mode in (
            ("refit_kwargs", refit_kwargs, "refit"),
            ("refit_reference", refit_reference, "refit"),
            ("calibration_draws", calibration_draws, "single_draw"),
        ):
            if value is not None and calibration != mode:
                raise ValueError(f"{option}= applies to calibration={mode!r} only")
        if calibration_draws is None:
            calibration_draws = plotting.PPC_PIT_SINGLE_DRAWS
        elif (
            isinstance(calibration_draws, bool)
            or not isinstance(calibration_draws, (int, np.integer))
            or calibration_draws < 1
        ):
            raise ValueError(
                f"calibration_draws must be a positive integer; got {calibration_draws!r}"
            )
        if refit_kwargs is not None:
            if not isinstance(refit_kwargs, Mapping):
                raise ValueError(f"refit_kwargs must be a dict; got {refit_kwargs!r}")
            if "random_seed" in refit_kwargs:
                raise ValueError(
                    "refit_kwargs cannot hold random_seed: every refit gets a seed of its "
                    "own, derived from the random_seed= of plot_ppc; pass the seed there"
                )
        # One generator for the simulation, the calibration and then the PIT values. For
        # an integer seed the simulation is the one sample_posterior_predictive() gives
        # with it.
        rng = np.random.default_rng(random_seed)
        if ppc is None:
            if draws is None:
                if num_samples is None:  # the PIT check
                    draws = plotting.PPC_PIT_DRAWS
                else:
                    sizes = [post.sizes[dd] for dd in ("chain", "draw") if dd in post.sizes]
                    n_post = int(np.prod(sizes))
                    # No more than is drawn. A point estimate is replicated num_samples
                    # times, instead of giving a single faint curve.
                    draws = num_samples if n_post == 1 else min(num_samples, n_post)
            ppc = self.sample_posterior_predictive(draws=draws, random_seed=rng)
        else:
            self._check_ppc(ppc)
        calibrated = None
        if calibration in ("single_draw", "refit"):
            assert n_calibration is not None
            n_rep = self._ppc_n_rep(ppc, calibration)
            method = kwargs.get("method") or "pot_c"
            # A generator that is seeded from the stream of rng, which leaves the
            # children of rng, and with them the PIT values drawn in the panels, the
            # same as without calibration.
            own = np.random.default_rng(int(rng.integers(2**63)))
            skip = (os.path.dirname(__file__) + os.sep,)
            if calibration == "single_draw":
                approximate = self.fit_kwargs.get("method")
                if approximate in ("advi", "fullrank_advi", "pathfinder"):
                    warnings.warn(
                        "calibration='single_draw' rests on draws from the posterior, "
                        f"and method={approximate!r} draws from an approximation of it, "
                        "which is usually too narrow: the p-value is then not a "
                        "calibrated one and tends to be too small.",
                        UserWarning,
                        skip_file_prefixes=skip,
                    )
                p_values, used = self._pit_single_draw(
                    n_rep, int(calibration_draws), n_calibration, own, method
                )
                calibrated = plotting._PitCalibration(
                    p_values=p_values, detail=f"{used} draw{'s' if used != 1 else ''}"
                )
                n_ref = min(n_calibration, n_rep)
                floor = plotting._combination_factor(used) / (n_ref + 1)
                reason = (
                    f"{n_ref} reference data sets for each of {used} posterior "
                    f"draw{'s' if used != 1 else ''}"
                )
            else:
                seed = (
                    int(random_seed)
                    if isinstance(random_seed, (int, np.integer))
                    and not isinstance(random_seed, bool)
                    else None
                )
                reference = self._pit_refit_reference(
                    n_rep, n_calibration, own, method, refit_kwargs, refit_reference, seed
                )
                used = len(next(iter(reference.values())))
                floor = 1 / (used + 1)
                reason = f"{used} refit{'s' if used != 1 else ''}"
            if floor > 0.05 * (1 + 1e-9):
                warnings.warn(
                    f"With {reason}, the p-value of calibration={calibration!r} cannot "
                    f"be smaller than {floor:.3g}, so the check cannot reject at 0.05; "
                    "raise n_calibration (and, for 'single_draw', the number of "
                    "replicated data sets, draws=, if it is the smaller).",
                    UserWarning,
                    skip_file_prefixes=skip,
                )
            if calibration == "refit":
                calibrated = plotting._PitCalibration(
                    reference=reference, detail=f"{used} refit{'s' if used != 1 else ''}"
                )
        return plotting._plot_ppc(
            ppc,
            kind,
            var_names=var_names,
            random_seed=rng,
            calibration=calibration,
            calibrated=calibrated,
            plotfile=plotfile,
            show=show,
            **kwargs,
        )


class RobustBayesianCorrelation(BayesianCorrelation):
    """:class:`BayesianCorrelation` with ``robust=True`` (multivariate Student-t).

    Kept for backwards compatibility; all arguments are forwarded.
    """

    def __init__(self, data: ArrayLike | None = None, **kwargs: Any) -> None:
        kwargs["robust"] = True
        super().__init__(data, **kwargs)


class HierarchicalBayesianCorrelation(BayesianCorrelation):
    """:class:`BayesianCorrelation` for data with measurement uncertainties.

    Kept for backwards compatibility: ``sigma`` is required. The same model is
    obtained from :class:`BayesianCorrelation` by passing ``sigma``.
    """

    def __init__(self, data: ArrayLike, sigma: ArrayLike, **kwargs: Any) -> None:
        asym = kwargs.get("sigma_lower") is not None and kwargs.get("sigma_upper") is not None
        if sigma is None and not asym:
            raise ValueError(
                "sigma is required for the hierarchical models (or give sigma_lower and "
                "sigma_upper for asymmetric uncertainties)"
            )
        for s in (sigma, kwargs.get("sigma_lower"), kwargs.get("sigma_upper")):
            if s is not None and np.any(np.asarray(s, dtype=float) <= 0):
                raise ValueError("Uncertainties must be positive real numbers!")
        super().__init__(data, sigma=sigma, **kwargs)


class HierarchicalRobustBayesianCorrelation(HierarchicalBayesianCorrelation):
    """:class:`HierarchicalBayesianCorrelation` with ``robust=True``."""

    def __init__(self, data: ArrayLike, sigma: ArrayLike, **kwargs: Any) -> None:
        kwargs["robust"] = True
        super().__init__(data, sigma, **kwargs)
