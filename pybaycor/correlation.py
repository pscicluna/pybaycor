"""User-facing classes for Bayesian correlation inference.

:class:`BayesianCorrelation` is the single entry point. The other classes exist for
backwards compatibility with pybaycor ≤ 0.2 and only pre-set its options.
"""

from __future__ import annotations

import operator
import warnings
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
from .model import ModelInfo, build_model, set_model_values
from .stats import bayes_factor, correlation_samples, correlation_summary

__all__ = [
    "BayesianCorrelation",
    "HierarchicalBayesianCorrelation",
    "HierarchicalRobustBayesianCorrelation",
    "RobustBayesianCorrelation",
]


def _predictive_tree(
    data: CorrelationData,
    post: xr.Dataset,
    draws: int | None,
    rng: np.random.Generator,
    recensor: bool,
) -> xr.DataTree:
    """Simulate replicated data sets of ``data`` from the posterior ``post``.

    The work of :meth:`BayesianCorrelation.sample_posterior_predictive`, which
    documents the result; ``draws`` is ``None`` or a positive integer.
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
    if draws is None:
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
        robust: bool = False,
        names: list[str] | None = None,
        priors: dict[str, Any] | None = None,
        error_scale: bool = False,
        standardize: bool = True,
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
                "names": names,
            }
            given = [k for k, v in extras.items() if v is not None]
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
        )
        # build_model drops the error-scale factors when there are no uncertainties.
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
        return (
            self.data.describe()
            + f"\nModel: {self.info.case}, {self.data.n_latent} latent values"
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
            Posterior draws per chain.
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
            Seed.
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
        self.trace, self.approx = fit_model(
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
        """Tabulate the inferred true values ``vals`` (latent models only)."""
        import arviz as az

        idata = self._require_fit()
        if not self.info.has_latent:
            raise ValueError("This model has no latent values: every entry is exact and observed")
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
        against zero correlation.
        """
        idata = self._require_fit()
        kwargs.setdefault("eta", float(self.info.priors["eta"]))
        kwargs.setdefault("names", self.names)
        return correlation_summary(idata, **kwargs)

    def correlation(self, i: int = 0, j: int = 1) -> np.ndarray:
        """Posterior samples of the correlation between variables ``i`` and ``j``."""
        return correlation_samples(self._require_fit(), i, j)

    def bayes_factor(self, i: int = 0, j: int = 1, ref_val: float = 0.0) -> float:
        """Savage-Dickey Bayes factor ``BF10`` for ``corr[i, j] != ref_val``."""
        return bayes_factor(
            self.correlation(i, j),
            eta=float(self.info.priors["eta"]),
            n_dim=self.ndim,
            ref_val=ref_val,
        )

    def inferred_values(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and standard deviation of the true values (latent models).

        Returns
        -------
        mean, sd : ndarray of shape (n_points, n_dim)
        """
        idata = self._require_fit()
        if not self.info.has_latent:
            return self.data.values.copy(), np.zeros(self.data.shape)
        vals = idata["posterior"]["vals"]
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
          censored again; outside, it is a measurement and keeps the simulated value.
          Entries that are measured in the input have no known limit and are never
          censored;
        * an entry that is missing in the input is missing (``NaN``).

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
              and ``observed`` with dims ``(point, feature)`` for the input; and the
              kind of censoring of each entry, ``predictive_kind`` and
              ``observed_kind`` with the same dims, as ``int8`` in the codes of
              :attr:`CorrelationData.censoring <pybaycor.data.CorrelationData>`
              (0 not censored, -1 upper limit, 1 lower limit, 2 interval). Code 0
              covers measured and missing entries alike; a missing entry is the one
              whose ``obs`` is ``NaN``. With ``recensor=False`` no replicated entry is
              censored, so ``predictive`` is all ``False`` and ``predictive_kind``
              all 0, while the ``observed`` pair still describes the input.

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

        Because only the entries that are censored in the input can be censored in a
        replicated data set, the input has the largest possible number of censored
        entries. That number is therefore not a valid check, and with many censored
        entries the replicated data contain somewhat more values beyond the limits
        than the input does.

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
        progressbar: bool = False,
        return_null_distribution: bool = False,
    ) -> float | tuple[float, np.ndarray]:
        """Parametric-bootstrap p-value for the correlation between ``i`` and ``j``.

        The procedure follows issue #6: the model is refitted with the correlation
        fixed at zero, synthetic data sets with the same size, uncertainties and
        censoring pattern are drawn from that null posterior, each is refitted with the
        full model, and the p-value is the fraction of simulations whose summary
        statistic of ``|rho|`` is at least as large as the one observed.

        This is expensive (``n_sim`` complete fits). The Bayes factor and posterior
        probability in :meth:`correlation_summary` are cheaper alternatives.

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
        draws, tune, chains, method, nuts_sampler, progressbar
            Settings for the fits of the simulated data sets.
        return_null_distribution : bool
            Also return the simulated statistics.

        Returns
        -------
        float, or (float, ndarray)
        """
        self._require_fit()
        rng = np.random.default_rng(random_seed)
        stat_fn = {"mean": np.mean, "median": np.median}[statistic]
        observed = float(stat_fn(np.abs(self.correlation(i, j))))

        null_model, _ = build_model(
            self.data,
            robust=self.robust,
            priors=self.priors,
            error_scale=self.error_scale,
            standardize=self.standardize,
            transform=self.info.transform,
            independent=True,
        )
        null_idata, _ = fit_model(
            null_model,
            method=method,
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler=nuts_sampler,
            random_seed=int(rng.integers(2**31)),
            progressbar=progressbar,
        )
        post = null_idata["posterior"]
        sample_dims = [dd for dd in ("chain", "draw") if dd in post["mu"].dims]
        mu_s = post["mu"].stack(sample=sample_dims).transpose("sample", ...).to_numpy()
        sd_s = post["chol_stds"].stack(sample=sample_dims).transpose("sample", ...).to_numpy()
        nu_s = post["nu"].stack(sample=sample_dims).to_numpy() if "nu" in post else None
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
            )
            if sim_model is None:
                # The simulated data sets share the uncertainty and censoring pattern of
                # the real data, so one model with mutable values serves all of them.
                sim_model, sim_info = build_model(
                    sim_data,
                    robust=self.robust,
                    priors=self.priors,
                    error_scale=self.error_scale,
                    standardize=self.standardize,
                    transform=self.info.transform,
                    mutable_values=True,
                )
            else:
                set_model_values(sim_model, sim_info, sim_data)
            sim_idata, _ = fit_model(
                sim_model,
                method=method,
                draws=draws,
                tune=tune,
                chains=chains,
                nuts_sampler=nuts_sampler,
                random_seed=int(rng.integers(2**31)),
                progressbar=progressbar,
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

    def _pit_refit_reference(
        self,
        ppc: xr.DataTree,
        var_names: Any,
        n_reference: int,
        rng: np.random.Generator,
        method: str,
        refit_kwargs: dict[str, Any] | None,
    ) -> dict[str, np.ndarray]:
        """Return the PIT test statistics of refits, the reference of ``calibration="refit"``.

        ``n_reference`` data sets are replicated from the posterior, one posterior draw
        each, with the censored entries of the input compared with their limits. The
        model is fitted to each, as many replicated data sets as ``ppc`` holds are
        simulated from that fit, and the statistic of the PIT check is computed as it
        is for the input. Returns one array of ``n_reference`` statistics per variable.
        """
        from . import plotting

        flags = ppc["censoring"].to_dataset() if "censoring" in ppc.children else None
        if flags is not None and flags.attrs.get("recensor") == 0:
            raise ValueError(
                "calibration='refit' replicates the data with their censoring, so it "
                "needs a ppc made with the default recensor=True"
            )
        predictive = ppc["posterior_predictive"]["obs"]
        n_rep = int(
            np.prod([predictive.sizes[dd] for dd in ("chain", "draw") if dd in predictive.dims])
        )
        post = self._require_fit()["posterior"].to_dataset()
        settings = {**self.fit_kwargs, "progressbar": False, **(refit_kwargs or {})}
        build = {
            "robust": self.robust,
            "priors": self.priors,
            "error_scale": self.error_scale,
            "standardize": self.standardize,
            "transform": self.info.transform,
        }
        d = self.data
        shared_model: Any = None
        shared_info: ModelInfo | None = None
        reference: dict[str, list[float]] = {}
        for _ in range(n_reference):
            one = _predictive_tree(d, post, 1, rng, True)
            rep_data = replicated_data(
                d,
                one["posterior_predictive"]["obs"].to_numpy()[0, 0],
                one["censoring"]["predictive_kind"].to_numpy()[0, 0],
            )
            if np.array_equal(rep_data.censoring, d.censoring):
                # The censored entries are those of the input, at the same limits: one
                # model with mutable values serves every such data set.
                if shared_model is None:
                    shared_model, shared_info = build_model(rep_data, mutable_values=True, **build)
                else:
                    set_model_values(shared_model, shared_info, rep_data)
                model = shared_model
            else:
                model, _ = build_model(rep_data, **build)
            idata, _ = fit_model(model, random_seed=int(rng.integers(2**31)), **settings)
            tree = _predictive_tree(rep_data, idata["posterior"].to_dataset(), n_rep, rng, True)
            statistics = plotting._ppc_pit_statistics(tree, var_names, rng, method)
            for name, value in statistics.items():
                reference.setdefault(name, []).append(value)
        return {name: np.asarray(values) for name, values in reference.items()}

    def plot_ppc(
        self,
        kind: str | None = None,
        *,
        var_names: list[str] | None = None,
        draws: int | None = None,
        random_seed: int | np.random.Generator | None = None,
        ppc: xr.DataTree | None = None,
        calibration: str | None = None,
        n_calibration: int | None = None,
        refit_kwargs: dict[str, Any] | None = None,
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
        entries, and a warning says so: only the entries that are censored in the
        input can be censored in a replicated data set, so for a correct model the
        input has a peak at the limits that the replicated data sets lack. The PIT
        check is not affected by this: it compares every entry with its own
        replicates, pybaycor computes the PIT values itself, and a censored entry,
        which is tied with the replicates that are censored again, gets a random
        position among them. What the p-value of the PIT check means depends on
        ``calibration`` (see :func:`pybaycor.plotting.plot_ppc`).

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
            Seed of the simulation, of the refits of ``calibration="refit"`` and of
            the random numbers in the PIT values (which break the ties of censored
            entries).
        ppc : xarray.DataTree, optional
            Replicated data sets from an earlier call of
            :meth:`sample_posterior_predictive`, to use instead of simulating new
            ones; ``draws`` is then ignored and ``random_seed`` does not seed a
            simulation.
        calibration : {"simulation", "refit", "none"}, optional
            For the PIT check: how the p-value in each panel is obtained; see
            :func:`pybaycor.plotting.plot_ppc` for what each accounts for.

            * ``"simulation"`` (the default) ranks the test statistic of the input
              among those of replicated data sets treated as data. No further fit;
              exact for replicated data from the true parameters, and erring on the
              side of not rejecting for a fitted posterior.
            * ``"refit"`` ranks it among the statistics of ``n_calibration`` data sets
              replicated from the posterior, each fitted anew and compared with
              replicates from its own fit, so that the reference includes the effect
              of fitting. This is slow: ``n_calibration`` complete fits, each
              followed by as many replicated data sets as the check of the input
              uses. A replicated data set whose censored entries are those of the
              input reuses one compiled model; any other (an entry that is censored
              in the input may come out as a measurement) needs a model of its own,
              which is built and compiled for it.
            * ``"none"`` shows the p-value of ArviZ's test of uniformity without
              calibration.
        n_calibration : int, optional
            Number of reference data sets: 199 replicated data sets by default for
            ``"simulation"``, 49 refits for ``"refit"``. The smallest p-value that
            can be shown is ``1 / (n_calibration + 1)``.
        refit_kwargs : dict, optional
            Settings of the fits of ``calibration="refit"``, which override those of
            the fit of the input (``draws``, ``tune``, ``chains``, ``method``,
            ``nuts_sampler``, ``target_accept``), e.g. ``{"draws": 300, "tune":
            300, "chains": 2}``. Other entries are passed to the sampler; the fit
            of the input does not record those it was given, so repeat them here.
            The refits should use the method of the original fit, and no fewer
            draws, so that the input and the reference are treated alike.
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
        """
        from . import plotting

        post = self._require_fit()["posterior"]
        # Fail on a wrong kind or num_samples before simulating anything.
        kind, num_samples = plotting._ppc_options(kind, kwargs)
        calibration, n_calibration = plotting._ppc_calibration(kind, calibration, n_calibration)
        if refit_kwargs is not None and calibration != "refit":
            raise ValueError("refit_kwargs= applies to calibration='refit' only")
        # One generator for the simulation, the refits and then the PIT values. For an
        # integer seed the simulation is the one sample_posterior_predictive() gives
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
        if calibration == "refit":
            assert n_calibration is not None
            kwargs["_reference"] = self._pit_refit_reference(
                ppc, var_names, n_calibration, rng, kwargs.get("method") or "pot_c", refit_kwargs
            )
        return plotting.plot_ppc(
            ppc,
            kind,
            var_names=var_names,
            random_seed=rng,
            calibration=calibration,
            n_calibration=n_calibration,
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
