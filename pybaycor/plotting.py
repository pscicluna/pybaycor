"""Plotting helpers for :class:`~pybaycor.BayesianCorrelation`.

Four public functions are provided, each returning a :class:`matplotlib.figure.Figure`:

* :func:`plot_trace`: trace and marginal plots of the population parameters,
* :func:`plot_data`: scatter plots of every pair of variables with the input data (error
  bars, censoring arrows), the inferred true values and the posterior density ellipse,
* :func:`plot_corner`: a corner (pair) plot of the correlation coefficients,
* :func:`plot_ppc`: posterior predictive checks of each variable.

The ArviZ-based functions use the ArviZ 1.x plotting API (``arviz_plots``), whose plotting
functions return a ``PlotCollection``/``PlotMatrix`` rather than matplotlib axes; the
figure is extracted from that object with :func:`_figure_from`.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from .data import CorrelationData
from .model import ModelInfo

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["plot_corner", "plot_data", "plot_ppc", "plot_trace"]

_SAMPLE_DIMS = ("chain", "draw")


# --------------------------------------------------------------------------- helpers
def _posterior(idata: Any) -> xr.Dataset:
    """Return the posterior group of ``idata`` as an :class:`xarray.Dataset`."""
    if isinstance(idata, xr.Dataset):
        return idata
    if isinstance(idata, xr.DataTree):
        node = idata["posterior"] if "posterior" in idata.children else idata
        return node.to_dataset()
    if hasattr(idata, "posterior"):  # legacy arviz.InferenceData
        return idata.posterior
    raise TypeError("idata must be an xarray.DataTree with a 'posterior' group")


def _sample_dims(da: xr.DataArray) -> list[str]:
    """Return the sample dimensions (``chain``/``draw``) present in ``da``."""
    return [d for d in _SAMPLE_DIMS if d in da.dims]


def _feature_names(post: xr.Dataset, info: ModelInfo | None = None) -> list[str]:
    """Variable names, from ``info`` if available, else from the ``feature`` coordinate."""
    if info is not None and info.names:
        return list(info.names)
    if "feature" in post.coords:
        return [str(v) for v in post["feature"].to_numpy()]
    return [f"x{j}" for j in range(post.sizes.get("feature", 0))]


def _pair_dataset(post: xr.Dataset, names: Sequence[str], fmt: str) -> xr.Dataset:
    """One scalar variable per off-diagonal (``i < j``) element of ``chol_corr``.

    The variable for the pair ``(i, j)`` is named ``fmt.format(a=names[i], b=names[j])``
    and has only the sample dimensions.
    """
    corr = post["chol_corr"]
    n = corr.sizes["feature"]
    out = {}
    for i in range(n):
        for j in range(i + 1, n):
            da = corr.isel(feature=i, feature2=j, drop=True)
            out[fmt.format(a=names[i], b=names[j])] = da
    return xr.Dataset(out)


def _figure_from(pc: Any) -> Figure:
    """Extract the matplotlib figure from an ArviZ ``PlotCollection``/``PlotMatrix``.

    Falls back to the figure of the first axes for the legacy array-of-axes return type.
    """
    import matplotlib.pyplot as plt

    viz = getattr(pc, "viz", None)
    if viz is not None:
        try:
            fig = viz["figure"].item()
            if fig is not None:
                return fig
        except (KeyError, AttributeError, ValueError):
            pass
        try:  # older layouts stored the figure as an attribute of a child node
            for child in viz.children.values():
                if "figure" in child.data_vars:
                    return child["figure"].item()
        except AttributeError:
            pass
    axes = np.asarray(pc, dtype=object).ravel()
    for ax in axes:
        if hasattr(ax, "figure"):
            return ax.figure
    return plt.gcf()


def _finish(fig: Figure, plotfile: str | None, show: bool) -> Figure:
    """Save and/or show ``fig`` and return it."""
    if plotfile:
        fig.savefig(plotfile, bbox_inches="tight")
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return fig


# --------------------------------------------------------------------------- trace plot
def plot_trace(
    idata: Any,
    var_names: Sequence[str] | None = None,
    *,
    plotfile: str | None = None,
    show: bool = False,
    **kwargs: Any,
) -> Figure:
    """Trace and marginal-density plots of the population parameters.

    The correlation matrix ``chol_corr`` is expanded into one scalar variable per pair
    of variables (``corr[a~b]`` for the strictly upper-triangular elements) so that the
    constant diagonal and the duplicated lower triangle are not plotted; per-variable
    vectors such as ``mu`` are likewise expanded into one row per variable (``mu[a]``).

    Parameters
    ----------
    idata : xarray.DataTree
        The posterior, as returned by :meth:`~pybaycor.BayesianCorrelation.fit`.
    var_names : sequence of str, optional
        Trace variables to plot. Defaults to ``mu``, ``chol_corr`` and, for robust
        models, ``nu``.
    plotfile : str, optional
        Save the figure to this path.
    show : bool, default False
        Call :func:`matplotlib.pyplot.show`.
    **kwargs
        Passed to :func:`arviz.plot_trace_dist` (or :func:`arviz.plot_trace`).

    Returns
    -------
    matplotlib.figure.Figure
    """
    import arviz as az

    post = _posterior(idata)
    if var_names is None:
        var_names = ["mu", "chol_corr"] + (["nu"] if "nu" in post else [])

    names = _feature_names(post)
    pieces: dict[str, xr.DataArray] = {}
    for var in var_names:
        if var == "chol_corr":
            pieces.update(_pair_dataset(post, names, "corr[{a}~{b}]").data_vars)
        elif var not in post:
            raise KeyError(f"Variable {var!r} is not in the posterior")
        elif "feature" in post[var].dims and post[var].ndim == len(_sample_dims(post[var])) + 1:
            # One labelled row per variable instead of overlaid, unlabelled colours.
            for k, name in enumerate(names):
                pieces[f"{var}[{name}]"] = post[var].isel(feature=k, drop=True)
        else:
            pieces[var] = post[var]
    ds = xr.Dataset(pieces)

    kwargs.setdefault("backend", "matplotlib")
    plotter = getattr(az, "plot_trace_dist", None)
    if plotter is None:  # pragma: no cover - older ArviZ
        plotter = az.plot_trace
    pc = plotter(ds, **kwargs)
    return _finish(_figure_from(pc), plotfile, show)


# --------------------------------------------------------------------------- data plot
def _ellipse_params(
    mu: NDArray[np.float64], cov: NDArray[np.float64], prob: float
) -> tuple[tuple[float, float], float, float, float]:
    """Centre, width, height and angle (degrees) of the ``prob`` ellipse of a 2-D Gaussian."""
    from scipy.stats import chi2

    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, 0.0, None)
    angle = float(np.degrees(np.arctan2(*eigvecs[:, 0][::-1])))
    semi = np.sqrt(chi2.ppf(prob, 2) * eigvals)
    return (float(mu[0]), float(mu[1])), 2.0 * float(semi[0]), 2.0 * float(semi[1]), angle


def _plot_positions(data: CorrelationData, col: int) -> NDArray[np.float64]:
    """Return the plotting position of each entry of variable ``col``.

    Interval-censored entries, whose stored value is the upper bound, are placed at the
    midpoint of their interval.
    """
    pos = data.values[:, col].copy()
    iv = data.is_interval[:, col]
    pos[iv] = 0.5 * (data.lower[iv, col] + data.upper[iv, col])
    return pos


def _arrow_length_points(ax: Axes, frac: float = 0.05) -> float:
    """Length of a censoring arrow: ``frac`` of the axes width, in points (at least 12)."""
    fig = ax.figure
    width_in = ax.get_position().width * fig.get_figwidth()
    return max(12.0, frac * width_in * 72.0)


def _draw_censoring(
    ax: Axes,
    data: CorrelationData,
    i: int,
    j: int,
    color: str,
) -> None:
    """Arrows for one-sided limits and capped segments for interval-censored entries."""
    x = _plot_positions(data, i)
    y = _plot_positions(data, j)
    length = _arrow_length_points(ax)
    visible = ~data.is_missing[:, i] & ~data.is_missing[:, j]
    arrow = {"arrowstyle": "<-", "color": color, "lw": 1.0, "shrinkA": 0, "shrinkB": 0}
    # (axis index, mask, offset direction in points)
    specs = (
        (data.is_upper_limit[:, i], (-length, 0.0)),  # x upper limit: point left
        (data.is_lower_limit[:, i], (length, 0.0)),  # x lower limit: point right
        (data.is_upper_limit[:, j], (0.0, -length)),  # y upper limit: point down
        (data.is_lower_limit[:, j], (0.0, length)),  # y lower limit: point up
    )
    for mask, offset in specs:
        for k in np.nonzero(mask & visible)[0]:
            ax.annotate(
                "",
                xy=(x[k], y[k]),
                xycoords="data",
                xytext=offset,
                textcoords="offset points",
                arrowprops=arrow,
                annotation_clip=False,
            )
    for axis, mask in ((0, data.is_interval[:, i]), (1, data.is_interval[:, j])):
        idx = np.nonzero(mask & visible)[0]
        if idx.size == 0:
            continue
        col = i if axis == 0 else j
        lo = data.lower[idx, col]
        hi = data.upper[idx, col]
        mid = 0.5 * (lo + hi)
        err = np.vstack((mid - lo, hi - mid))
        if axis == 0:
            cont = ax.errorbar(mid, y[idx], xerr=err, fmt="none", ecolor=color, capsize=3, lw=1)
        else:
            cont = ax.errorbar(x[idx], mid, yerr=err, fmt="none", ecolor=color, capsize=3, lw=1)
        for line in cont[2]:
            line.set_linestyle("--")


@dataclass
class _PosteriorSummary:
    """Posterior quantities needed by every panel of :func:`plot_data`, computed once."""

    mu: NDArray[np.float64]  # posterior mean of mu, (n_dim,)
    cov: NDArray[np.float64]  # posterior mean of cov, (n_dim, n_dim)
    vals_mean: NDArray[np.float64] | None  # posterior mean of vals, (n_points, n_dim)
    vals_sd: NDArray[np.float64] | None
    mu_draws: NDArray[np.float64] | None  # (n_draws, n_dim) subset for the extra ellipses
    cov_draws: NDArray[np.float64] | None

    @classmethod
    def from_posterior(
        cls, post: xr.Dataset, *, with_vals: bool, n_ellipses: int, rng: np.random.Generator
    ) -> _PosteriorSummary:
        sdims = _sample_dims(post["mu"])
        mu = post["mu"].mean(sdims).to_numpy()
        cov = post["cov"].mean(sdims).to_numpy()
        vals_mean = vals_sd = None
        if with_vals and "vals" in post:
            vals_mean = post["vals"].mean(sdims).to_numpy()
            vals_sd = post["vals"].std(sdims).to_numpy()
        mu_draws = cov_draws = None
        if n_ellipses > 0:
            mu_s = post["mu"].stack(sample=sdims).transpose("sample", ...)
            cov_s = post["cov"].stack(sample=sdims).transpose("sample", ...)
            n_samples = mu_s.sizes["sample"]
            picks = np.sort(rng.choice(n_samples, size=min(n_ellipses, n_samples), replace=False))
            mu_draws = mu_s.isel(sample=picks).to_numpy()
            cov_draws = cov_s.isel(sample=picks).to_numpy()
        return cls(mu, cov, vals_mean, vals_sd, mu_draws, cov_draws)


# Markers of the axis rugs: (plain tick, upper limit, lower limit), all drawn inwards.
_RUG_ON_X = (2, 4, 5)  # TICKUP, CARETLEFT, CARETRIGHT: the x coordinate is known
_RUG_ON_Y = (1, 7, 6)  # TICKRIGHT, CARETDOWN, CARETUP: the y coordinate is known
_RUG_LABEL = "one coordinate missing"
_RUG_CENSORED_LABEL = "limit, other coordinate missing"
_RUG_INSET = 0.03  # axes fraction at which the marks for censored entries sit


def _draw_missing_rugs(ax: Axes, data: CorrelationData, i: int, j: int, color: str) -> None:
    """Mark rows with exactly one of the two coordinates missing on the axes.

    A row whose ``y`` is missing is marked on the x axis at its ``x`` value, and vice
    versa. If the known coordinate is observed the mark is a tick; if it is a limit it is
    an open caret pointing towards the allowed values; if it is interval-censored it is a
    dashed segment spanning the interval.
    """
    labelled: set[str] = set()

    def draw(on_x: bool, along: Any, across: float, label: str, **kw: Any) -> None:
        along = np.asarray(along, dtype=float)
        fixed = np.full(along.shape, across)
        transform = ax.get_xaxis_transform() if on_x else ax.get_yaxis_transform()
        # One legend entry per kind of mark, however many artists draw it.
        kw["label"] = "_nolegend_" if label in labelled else label
        labelled.add(label)
        ax.plot(
            *((along, fixed) if on_x else (fixed, along)), transform=transform, color=color, **kw
        )

    for known, other, on_x in ((i, j, True), (j, i, False)):
        rows = data.is_missing[:, other] & ~data.is_missing[:, known]
        if not rows.any():
            continue
        pos = _plot_positions(data, known)
        tick, caret_upper, caret_lower = _RUG_ON_X if on_x else _RUG_ON_Y
        plain = rows & ~data.is_censored[:, known]
        if plain.any():
            draw(on_x, pos[plain], 0.0, _RUG_LABEL, marker=tick, markersize=8, linestyle="none")
        for mask, marker in (
            (rows & data.is_upper_limit[:, known], caret_upper),
            (rows & data.is_lower_limit[:, known], caret_lower),
        ):
            if mask.any():
                draw(
                    on_x,
                    pos[mask],
                    _RUG_INSET,
                    _RUG_CENSORED_LABEL,
                    marker=marker,
                    markersize=7,
                    markerfacecolor="none",
                    linestyle="none",
                )
        for k in np.nonzero(rows & data.is_interval[:, known])[0]:
            span = [data.lower[k, known], data.upper[k, known]]
            draw(on_x, span, _RUG_INSET, _RUG_CENSORED_LABEL, linestyle="--", lw=1.0)


def _draw_panel(
    ax: Axes,
    data: CorrelationData,
    summ: _PosteriorSummary,
    info: ModelInfo,
    i: int,
    j: int,
    *,
    plot_input: bool,
    plot_fitted: bool,
    prob: float,
    color_input: str,
    color_fitted: str,
    scatter_kwargs: dict[str, Any],
) -> None:
    """Draw the pair (x = variable ``i``, y = variable ``j``) into ``ax``."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Ellipse

    x = _plot_positions(data, i)
    y = _plot_positions(data, j)

    visible = ~data.is_missing[:, i] & ~data.is_missing[:, j]
    if plot_input:
        censored = data.is_censored[:, i] | data.is_censored[:, j]
        # User keyword arguments override the defaults, including the colour, which
        # then also applies to the error bars and censoring marks.
        kw = {"s": 22, "zorder": 3, "color": color_input, **scatter_kwargs}
        color_input = kw["color"]
        if np.any(~censored & visible):
            ax.scatter(x[~censored & visible], y[~censored & visible], label="data", **kw)
        if np.any(censored & visible):
            kw_open = dict(kw)
            edge = kw_open.pop("color")
            kw_open.setdefault("facecolors", "none")
            kw_open.setdefault("edgecolors", edge)
            ax.scatter(
                x[censored & visible], y[censored & visible], label="censored (limit)", **kw_open
            )
        unc = (data.is_uncertain[:, i] | data.is_uncertain[:, j]) & visible
        if np.any(unc):
            xerr = np.vstack((data.sigma_lower[unc, i], data.sigma_upper[unc, i]))
            yerr = np.vstack((data.sigma_lower[unc, j], data.sigma_upper[unc, j]))
            ax.errorbar(
                x[unc],
                y[unc],
                xerr=xerr,
                yerr=yerr,
                fmt="none",
                ecolor=color_input,
                elinewidth=0.8,
                alpha=0.7,
                zorder=2,
            )
        if data.has_censoring:
            _draw_censoring(ax, data, i, j, color_input)
        _draw_missing_rugs(ax, data, i, j, color_input)

    if plot_fitted and info.has_latent and summ.vals_mean is not None:
        mean = summ.vals_mean
        sd = summ.vals_sd
        # Rows with every variable missing only reproduce the population distribution.
        latent = (data.is_latent[:, i] | data.is_latent[:, j]) & ~data.is_missing.all(axis=1)
        if np.any(latent):
            mx, my = mean[latent, i], mean[latent, j]
            connectors = latent & visible
            if plot_input and np.any(connectors):
                segs = np.stack(
                    [
                        np.column_stack((x[connectors], y[connectors])),
                        np.column_stack((mean[connectors, i], mean[connectors, j])),
                    ],
                    axis=1,
                )
                ax.add_collection(
                    LineCollection(segs, colors="0.6", linewidths=0.6, alpha=0.8, zorder=1)
                )
            ax.errorbar(
                mx,
                my,
                xerr=sd[latent, i],
                yerr=sd[latent, j],
                fmt="o",
                ms=3.5,
                color=color_fitted,
                ecolor=color_fitted,
                elinewidth=0.8,
                alpha=0.6,
                zorder=4,
                label="inferred true values",
            )

    # Posterior-mean density ellipse (+ optional draws to show its uncertainty).
    sel = [i, j]
    centre, width, height, angle = _ellipse_params(summ.mu[sel], summ.cov[np.ix_(sel, sel)], prob)
    if summ.mu_draws is not None and summ.cov_draws is not None:
        for mu_k, cov_k in zip(summ.mu_draws, summ.cov_draws, strict=True):
            c, w, h, a = _ellipse_params(mu_k[sel], cov_k[np.ix_(sel, sel)], prob)
            ax.add_patch(
                Ellipse(c, w, h, angle=a, fill=False, ec=color_fitted, lw=0.5, alpha=0.3, zorder=0)
            )
    label = f"{prob:.0%} region (Gaussian approx.)" if info.robust else f"{prob:.0%} density region"
    ax.add_patch(
        Ellipse(
            centre,
            width,
            height,
            angle=angle,
            fc=color_fitted,
            ec=color_fitted,
            alpha=0.25,
            lw=1.5,
            zorder=0,
            label=label,
        )
    )
    ax.autoscale_view()
    ax.margins(0.08)


def plot_data(
    data: CorrelationData,
    idata: Any,
    info: ModelInfo,
    *,
    plot_input: bool = True,
    plot_fitted: bool = True,
    prob: float = 0.95,
    n_ellipses: int = 0,
    axes: Axes | NDArray[Any] | None = None,
    plotfile: str | None = None,
    show: bool = False,
    color_input: str = "C0",
    color_fitted: str = "C1",
    random_seed: int | None = 0,
    **kwargs: Any,
) -> Figure:
    """Scatter plots of every pair of variables with the fitted density ellipse.

    For two variables a single panel is drawn; for more, a lower-triangular grid where
    the panel in row ``r`` and column ``c`` (``c <= r``) shows variable ``c`` on the x axis
    against variable ``r + 1`` on the y axis.

    In every panel the input data are drawn as points with (asymmetric) error bars for
    uncertain entries; censored entries are drawn as open markers with an arrow pointing
    in the direction of the allowed values (down for a *y* upper limit, up for a lower
    limit, left/right for *x*) or, for interval censoring, a dashed segment spanning the
    interval. Rows with one of the two coordinates missing appear as marks on the axis of
    the known coordinate: ticks, or open carets and dashed segments if that coordinate is
    censored. Rows with every variable missing are not drawn.
    For latent models the posterior mean and standard deviation of the inferred
    true values are overlaid; connectors are drawn only for complete input pairs. The
    ellipse containing probability ``prob`` of the fitted Gaussian with the posterior
    mean ``mu`` and ``cov`` is shaded; for robust (Student-t) models this is the
    corresponding region of a Gaussian with the fitted scale matrix.

    Parameters
    ----------
    data : CorrelationData
        The input data.
    idata : xarray.DataTree
        The posterior from :meth:`~pybaycor.BayesianCorrelation.fit`.
    info : ModelInfo
        How the model was built.
    plot_input : bool, default True
        Draw the input data.
    plot_fitted : bool, default True
        Draw the inferred true values (latent models only).
    prob : float, default 0.95
        Probability content of the ellipse.
    n_ellipses : int, default 0
        Also draw this many thin ellipses from random posterior draws to visualise the
        uncertainty of the fitted distribution.
    axes : matplotlib.axes.Axes or array of Axes, optional
        Draw into these axes: a single ``Axes`` for two variables, or an array of shape
        ``(n_dim - 1, n_dim - 1)`` for more. A new figure is created when omitted.
    plotfile : str, optional
        Save the figure to this path.
    show : bool, default False
        Call :func:`matplotlib.pyplot.show`.
    color_input, color_fitted : str
        Colours of the input data and of the inferred values/ellipse. A ``color=`` entry
        in ``kwargs`` overrides ``color_input`` for the input points.
    random_seed : int, optional
        Seed for the choice of posterior draws when ``n_ellipses > 0``.
    **kwargs
        Passed to :meth:`matplotlib.axes.Axes.scatter` for the input data.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    post = _posterior(idata)
    n_dim = data.n_dim
    names = list(data.names)
    rng = np.random.default_rng(random_seed)
    summ = _PosteriorSummary.from_posterior(
        post, with_vals=plot_fitted and info.has_latent, n_ellipses=n_ellipses, rng=rng
    )
    common = {
        "plot_input": plot_input,
        "plot_fitted": plot_fitted,
        "prob": prob,
        "color_input": color_input,
        "color_fitted": color_fitted,
        "scatter_kwargs": kwargs,
    }

    if n_dim == 2:
        if axes is None:
            fig, ax = plt.subplots(figsize=(5.5, 4.8), layout="constrained")
        else:
            ax = np.asarray(axes, dtype=object).ravel()[0]
            fig = ax.figure
        _draw_panel(ax, data, summ, info, 0, 1, **common)
        ax.set_xlabel(names[0])
        ax.set_ylabel(names[1])
        ax.legend(loc="best", fontsize="small")
        return _finish(fig, plotfile, show)

    m = n_dim - 1
    if axes is None:
        fig, grid = plt.subplots(
            m,
            m,
            figsize=(3.2 * m + 1, 3.0 * m + 1),
            sharex="col",
            sharey="row",
            layout="constrained",
            squeeze=False,
        )
    else:
        grid = np.asarray(axes, dtype=object).reshape(m, m)
        fig = grid[0, 0].figure
    for r in range(m):
        for c in range(m):
            ax = grid[r, c]
            if c > r:
                ax.set_axis_off()
                continue
            _draw_panel(ax, data, summ, info, c, r + 1, **common)
            if r == m - 1:
                ax.set_xlabel(names[c])
            if c == 0:
                ax.set_ylabel(names[r + 1])
    # One legend entry per distinct label, collected over all panels (a given kind of
    # entry, e.g. a censored point, may only occur in some of them).
    entries: dict[str, Any] = {}
    for ax in grid[np.tril_indices(m)]:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(label, handle)
    if entries:
        grid[0, m - 1].legend(
            entries.values(), entries.keys(), loc="center", fontsize="small", frameon=False
        )
    return _finish(fig, plotfile, show)


# --------------------------------------------------------------------------- corner plot
def plot_corner(
    idata: Any,
    info: ModelInfo,
    *,
    point_estimate: str = "mean",
    plotfile: str | None = None,
    show: bool = False,
    **kwargs: Any,
) -> Figure:
    """Corner (pair) plot of the correlation coefficients.

    The off-diagonal elements of the correlation matrix (``i < j``, named
    ``"{names[i]}~{names[j]}"``) are plotted against each other with their marginal
    densities on the diagonal, together with ``nu`` for robust models and the
    ``error_scale`` factors when present. With a single coefficient (two variables, no
    extra parameters) only its marginal density is drawn.

    Parameters
    ----------
    idata : xarray.DataTree
        The posterior from :meth:`~pybaycor.BayesianCorrelation.fit`.
    info : ModelInfo
        How the model was built (used for the variable names and the model options).
    point_estimate : {"mean", "median", "mode"}, default "mean"
        Point estimate marked on the marginal densities.
    plotfile : str, optional
        Save the figure to this path.
    show : bool, default False
        Call :func:`matplotlib.pyplot.show`.
    **kwargs
        Passed to :func:`arviz.plot_pair` (or :func:`arviz.plot_dist` for a single
        variable), e.g. ``marginal_kind="hist"`` or ``visuals={"contour": True}``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import arviz as az
    from arviz_base import rc_context

    post = _posterior(idata)
    names = _feature_names(post, info)
    pieces = dict(_pair_dataset(post, names, "{a}~{b}").data_vars)
    if info.robust and "nu" in post:
        pieces["nu"] = post["nu"]
    if info.error_scale and "error_scale" in post:
        es = post["error_scale"]
        for k, name in enumerate(names):
            pieces[f"error_scale[{name}]"] = es.isel(feature=k, drop=True)
    ds = xr.Dataset(pieces)

    kwargs.setdefault("backend", "matplotlib")
    n_vars = len(ds.data_vars)
    rc = {
        "stats.point_estimate": point_estimate,
        # ArviZ caps the number of subplots; a corner plot needs n_vars**2 of them.
        "plot.max_subplots": max(int(az.rcParams["plot.max_subplots"]), n_vars * n_vars),
    }
    with rc_context(rc):
        if n_vars == 1:
            kwargs.setdefault("point_estimate", point_estimate)
            pc = az.plot_dist(ds, **kwargs)
        else:
            kwargs.setdefault("marginal", True)
            kwargs.setdefault("triangle", "lower")
            visuals = dict(kwargs.pop("visuals", None) or {})
            try:
                pc = az.plot_pair(ds, visuals={"point_estimate": True, **visuals}, **kwargs)
            except (TypeError, ValueError, KeyError):  # marker unsupported by this ArviZ
                pc = az.plot_pair(ds, visuals=visuals or None, **kwargs)
    return _finish(_figure_from(pc), plotfile, show)


# --------------------------------------------------------------------------- predictive check
_PPC_DIST_KINDS = ("kde", "hist", "ecdf", "dot", "auto")
_PPC_KINDS = (*_PPC_DIST_KINDS, "pit")

#: Number of replicated data sets drawn in a distribution panel unless ``num_samples``
#: says otherwise (the default of :func:`arviz.plot_ppc_dist`).
PPC_NUM_SAMPLES = 50
#: Number of replicated data sets :meth:`pybaycor.BayesianCorrelation.plot_ppc` simulates
#: for the PIT check unless ``draws`` says otherwise.
PPC_PIT_DRAWS = 500
#: Below this number of replicated data sets the PIT check warns. The PIT of an entry is
#: its rank among its replicates, so it is resolved in steps of ``1 / (n_rep + 1)``.
#: The randomised PIT that pybaycor computes is uniform for a correct model whatever
#: the number of replicates, so few replicates do not make the test reject; they blur
#: the PIT values and cost the check its power. 100 keeps the steps at 0.01.
PPC_PIT_MIN_DRAWS = 100

_GID_OBSERVED = "pybaycor-ppc-observed"
_GID_REPLICATE = "pybaycor-ppc-replicate"


def _ppc_options(kind: Any, kwargs: dict[str, Any]) -> tuple[str | None, int | None]:
    """Validate ``kind`` and the keyword arguments that depend on it.

    Returns the normalised kind (lower case, ``None`` for ArviZ's default) and, for the
    distribution kinds, the number of replicated data sets to draw.
    """
    if kind is not None:
        key = kind.strip().lower() if isinstance(kind, str) else kind
        if key not in _PPC_KINDS:
            raise ValueError(
                f"Unknown kind {kind!r}; use 'kde', 'hist', 'ecdf', 'dot' or 'auto' for the "
                "distribution of each variable, or 'pit' for the PIT check"
            )
        kind = key
    # None is ArviZ's way of asking for its default backend; the figure returned here
    # is a matplotlib one whatever that default is.
    backend = kwargs.get("backend")
    if backend is not None and backend != "matplotlib":
        raise ValueError(f"plot_ppc returns a matplotlib figure; backend={backend!r} is not usable")
    # The variables are split and renamed before ArviZ sees them, so options that
    # refer to dimensions or coordinates would have to use internal names.
    for option, instead in (
        ("sample_dims", "the replicated data sets always span the chain and draw dimensions"),
        ("coords", "choose the variables with var_names="),
    ):
        if kwargs.get(option) is not None:
            raise ValueError(
                f"{option}= is not supported by plot_ppc: the variables are passed to "
                f"ArviZ one by one under internal names; {instead}"
            )
        kwargs.pop(option, None)
    if kind == "pit":
        if "num_samples" in kwargs:
            raise ValueError(
                "num_samples applies to the distribution kinds only; the PIT check uses "
                "every replicated data set (choose their number with draws=)"
            )
        # The PIT values are computed here and handed to ArviZ under a group of their
        # own, so the options that select a group or its variables do not apply.
        for option in ("group", "filter_vars"):
            if kwargs.get(option) is not None:
                raise ValueError(
                    f"{option}= is not supported by the PIT check of plot_ppc; choose the "
                    "variables with var_names="
                )
            kwargs.pop(option, None)
        method = kwargs.get("method")
        if isinstance(method, str):
            # ArviZ knows its methods in lower case only.
            key = method.strip().lower()
            if key == "envelope":
                raise ValueError(
                    f"method={method!r} is not supported with the installed ArviZ (it "
                    "raises a TypeError inside arviz-plots 1.3); omit method= for ArviZ's "
                    "default"
                )
            kwargs["method"] = key
        return kind, None
    num_samples = kwargs.get("num_samples", PPC_NUM_SAMPLES)
    if (
        isinstance(num_samples, bool)
        or not isinstance(num_samples, (int, np.integer))
        or num_samples < 1
    ):
        raise ValueError(f"num_samples must be a positive integer; got {num_samples!r}")
    return kind, int(num_samples)


def _ppc_per_variable(
    ppc: xr.DataTree, var_names: Sequence[str] | str | None
) -> tuple[xr.DataTree, dict[str, str], list[int]]:
    """Split the ``obs`` array of a predictive tree into one variable per data variable.

    ArviZ draws one panel per variable and cannot handle ``NaN``, so every selected
    column of ``obs`` becomes a variable of its own in which the missing entries are
    dropped. The variables and their point dimensions get internal names
    (``__pybaycor_var_<k>__`` and ``__pybaycor_point_<k>__`` for column ``k``), because a
    data variable may have any name, including the names of dimensions that xarray and
    ArviZ use (``point``, ``chain``, ``draw``, ``sample``).

    Returns the tree for ArviZ, the mapping from the internal names to the names of the
    data variables (in the order of the panels), and the selected column indices.
    """
    for group in ("posterior_predictive", "observed_data"):
        if group not in ppc.children or "obs" not in ppc[group].data_vars:
            raise ValueError(
                f"ppc has no '{group}/obs' variable; pass the result of "
                "BayesianCorrelation.sample_posterior_predictive()"
            )
    predictive = ppc["posterior_predictive"]["obs"]
    observed = ppc["observed_data"]["obs"]
    names = [str(v) for v in observed["feature"].to_numpy()]
    duplicated = sorted({v for v in names if names.count(v) > 1})
    if duplicated:
        raise ValueError(
            f"The variable names are not unique ({duplicated} occur more than once), so "
            "the panels could not be told apart; give the data distinct names="
        )
    if var_names is None:
        selected = names
    else:
        selected = [str(v) for v in ([var_names] if isinstance(var_names, str) else var_names)]
        if not selected:
            raise ValueError("var_names is empty; omit it to show every variable")
        unknown = [v for v in selected if v not in names]
        if unknown:
            raise KeyError(f"Unknown variable(s) {unknown}; the data variables are {names}")
        repeated = sorted({v for v in selected if selected.count(v) > 1})
        if repeated:
            raise ValueError(f"var_names lists {repeated} more than once")

    labels: dict[str, str] = {}
    pred_vars: dict[str, xr.DataArray] = {}
    obs_vars: dict[str, xr.DataArray] = {}
    columns = [names.index(name) for name in selected]
    for k, name in zip(columns, selected, strict=True):
        obs = observed.isel(feature=k, drop=True)
        pred = predictive.isel(feature=k, drop=True)
        present = np.isfinite(obs.to_numpy())
        dim = f"__pybaycor_point_{k}__"
        key = f"__pybaycor_var_{k}__"
        obs_vars[key] = obs.isel(point=present).rename(point=dim)
        pred_vars[key] = pred.isel(point=present).rename(point=dim)
        labels[key] = name
    tree = xr.DataTree.from_dict(
        {"posterior_predictive": xr.Dataset(pred_vars), "observed_data": xr.Dataset(obs_vars)}
    )
    return tree, labels, columns


def _ppc_pit_values(tree: xr.DataTree, rng: np.random.Generator) -> xr.Dataset:
    """Return the randomised PIT value of every entry of a per-variable predictive tree.

    For an entry with the observed value ``y`` and ``n_rep`` replicated values, of which
    ``below`` are smaller than ``y`` and ``ties`` are equal to it, the PIT is ::

        (below + u * (ties + 1)) / (n_rep + 1)

    with ``u`` uniform between 0 and 1. This is the rank of ``y`` among the
    ``n_rep + 1`` values (itself and its replicates), with ties broken at random and the
    rank spread evenly over its step. If ``y`` and its replicates are exchangeable, which
    is what a correct model means here, the rank is equally likely to be any of the
    ``n_rep + 1`` positions, so the PIT is exactly uniform between 0 and 1, for any
    number of replicates and any number of ties, and never exactly 0 or 1.

    Ties are what a censored entry produces: it is recorded at its limit in the input
    and in every replicated data set in which it is censored again.

    The plain fraction ``(below + u * ties) / n_rep`` is not used, because it is exactly
    0 or 1 for an entry that lies beyond all of its replicates, which happens for about
    ``2 * n_points / n_rep`` entries of a correct model, and the tests of uniformity of
    arviz-stats 1.3 then report ``p = 0``. Nor is the PIT of
    :func:`arviz.plot_ppc_pit`, which replaces the values in the tails by a smoothed
    estimate and thereby undoes the random tie-breaking for the censored entries of a
    variable with few of them.

    The variables are processed in the order of ``tree``, one uniform deviate per entry.
    """
    out: dict[str, xr.DataArray] = {}
    for key, obs in tree["observed_data"].data_vars.items():
        pred = tree["posterior_predictive"][key]
        sample_dims = [d for d in _SAMPLE_DIMS if d in pred.dims]
        rep = pred.transpose(*sample_dims, *obs.dims).to_numpy()
        rep = rep.reshape(-1, *obs.shape)
        y = obs.to_numpy()
        below = (rep < y).sum(axis=0)
        ties = (rep == y).sum(axis=0)
        pit = (below + rng.uniform(size=y.shape) * (ties + 1)) / (rep.shape[0] + 1)
        out[str(key)] = xr.DataArray(pit, dims=obs.dims, coords=obs.coords)
    return xr.Dataset(out)


def _flags_of_variable(flags: xr.DataArray, name: str, column: int) -> NDArray[np.bool_]:
    """Return the censoring flags of one data variable.

    The variable is selected along the ``feature`` dimension, by its name where the
    dimension has coordinate labels and by its position otherwise, so the order of the
    dimensions and of the variables in the ``censoring`` group does not matter.
    """
    if "feature" not in flags.dims:
        raise ValueError(
            f"The '{flags.name}' variable of the censoring group of ppc has no 'feature' "
            f"dimension (its dimensions are {flags.dims})"
        )
    if "feature" in flags.coords:
        present = [str(v) for v in flags["feature"].to_numpy()]
        if present.count(name) != 1:
            raise ValueError(
                f"The censoring group of ppc has {present.count(name)} entries for the "
                f"variable {name!r}; its variables are {present}"
            )
        column = present.index(name)
    elif column >= flags.sizes["feature"]:
        raise ValueError(
            f"The censoring group of ppc has {flags.sizes['feature']} variables, fewer "
            "than the data"
        )
    return np.asarray(flags.isel(feature=column).to_numpy(), dtype=bool)


def _ppc_censoring_warnings(
    ppc: xr.DataTree, names: Sequence[str], columns: Sequence[int], pit: bool
) -> None:
    """Warn where the plotted comparison is not valid because of censored entries."""
    if "censoring" not in ppc.children:
        return
    flags = ppc["censoring"].to_dataset()
    if "observed" not in flags.data_vars:
        return
    plotted = list(zip(names, columns, strict=True))
    affected = [
        name
        for name, column in plotted
        if _flags_of_variable(flags["observed"], name, column).any()
    ]
    if not affected:
        return
    # Attribute the warnings to the caller's code, also when the call comes through
    # BayesianCorrelation.plot_ppc.
    skip = (os.path.dirname(__file__) + os.sep,)
    recensor = flags.attrs.get("recensor")
    if recensor is not None and not recensor:
        warnings.warn(
            f"ppc was simulated with recensor=False, but {affected} have censored entries "
            "in the input: the replicated data hold simulated measurements where the "
            "input holds limits, so the two are not comparable. Use the default "
            "recensor=True for plot_ppc.",
            UserWarning,
            skip_file_prefixes=skip,
        )
        return
    if recensor is None and "predictive" in flags.data_vars:
        # A tree without the attribute. The masks are the only evidence, and they do not
        # settle it: with few replicated data sets, or limits far in the tail of the
        # model, no replicate is censored although recensor=True was used. So this is a
        # hint, and the checks below still apply.
        never = [
            name
            for name, column in plotted
            if name in affected and not _flags_of_variable(flags["predictive"], name, column).any()
        ]
        if never:
            warnings.warn(
                f"ppc may have been simulated with recensor=False: {never} have censored "
                "entries in the input, but none of their replicated entries is censored. "
                "If so, the replicated data hold simulated measurements where the input "
                "holds limits, and the two are not comparable; use the default "
                "recensor=True for plot_ppc. (With recensor=True this happens only when "
                "the limits lie far in the tail of the fitted model or there are very "
                "few replicated data sets.)",
                UserWarning,
                skip_file_prefixes=skip,
            )
    if pit:
        return
    warnings.warn(
        f"{affected} have censored entries. Only the entries that are censored in the "
        "input can be censored in a replicated data set; the measured ones are replicated "
        "freely, also beyond the limits. For a correct model the input therefore shows a "
        "peak at the limits that the replicated data sets lack, and they show a tail "
        "beyond the limits that the input cannot have: the distribution panels of these "
        "variables are not a valid check. kind='pit' remains valid.",
        UserWarning,
        skip_file_prefixes=skip,
    )


def _legend_proxy(artist: Any, label: str) -> Any:
    """Return a legend handle with the colour and the opacity of ``artist``.

    ``artist`` is a line or a set of dots as drawn in a panel.
    """
    from matplotlib.lines import Line2D

    try:
        alpha = artist.get_alpha()
    except AttributeError:
        alpha = None
    if alpha is not None and np.ndim(alpha) != 0:  # one value per dot
        alpha = float(np.mean(alpha))
    if isinstance(artist, Line2D):
        return Line2D([], [], color=artist.get_color(), alpha=alpha, label=label)
    try:
        color = np.atleast_2d(artist.get_facecolor())[0][:3]
    except (AttributeError, IndexError):
        color = "C0"
    return Line2D([], [], color=color, marker="o", linestyle="none", alpha=alpha, label=label)


def _label_ppc_panels(
    pc: Any, labels: dict[str, str], distributions: bool, titles: bool = True
) -> None:
    """Title the panels with the names of the data variables; label and explain the curves.

    ``titles=False`` leaves the panels without a title (``visuals={"title": False}``).
    A PIT panel, whose x axis is labelled by ArviZ ("PIT"), then carries the name of
    its variable in that label instead, where the label is drawn.
    """
    viz = pc.viz
    legend_done = False
    for key, name in labels.items():
        ax = viz["plot"][key].item()
        if titles:
            ax.set_title(name)
        if not distributions:
            label = ax.get_xlabel()
            if not titles and label:
                ax.set_xlabel(f"{label} of {name}")
            continue
        ax.set_xlabel(name)
        try:
            observed = viz["observed_dist"][key].item()
            replicates = list(np.ravel(viz["predictive_dist"][key].to_numpy()))
        except (KeyError, ValueError):  # a visual switched off through visuals=
            continue
        observed.set_gid(_GID_OBSERVED)
        for artist in replicates:
            artist.set_gid(_GID_REPLICATE)
        if not legend_done and replicates:
            n_rep = len(replicates)
            handles = [
                _legend_proxy(observed, "input data"),
                _legend_proxy(
                    replicates[0], f"replicated data ({n_rep} set{'s' if n_rep != 1 else ''})"
                ),
            ]
            ax.legend(handles=handles, loc="best", fontsize="small", frameon=False)
            legend_done = True


def plot_ppc(
    ppc: xr.DataTree,
    kind: str | None = None,
    *,
    var_names: Sequence[str] | str | None = None,
    random_seed: int | np.random.Generator | None = None,
    plotfile: str | None = None,
    show: bool = False,
    **kwargs: Any,
) -> Figure:
    """Posterior predictive check of each variable, one panel per variable.

    The replicated data sets from
    :meth:`~pybaycor.BayesianCorrelation.sample_posterior_predictive` are compared with
    the input data, variable by variable. Two kinds of check are available:

    * the distribution of each variable over the data points, for a number of
      replicated data sets and for the input (:func:`arviz.plot_ppc_dist`). For a
      variable without censored entries, the input should look like one more
      replicated data set;
    * ``kind="pit"``: for every entry, the position of the observed value among its
      replicated values (the probability integral transform, PIT). For a model that
      describes the data the PIT values are uniformly distributed, and the panel shows
      the difference between their empirical distribution and the uniform one, with
      the result of a test of uniformity. pybaycor computes the PIT values itself (see
      the Notes) and ArviZ draws and tests them (:func:`arviz.plot_ecdf_pit`).

    Missing entries are left out. A censored entry is recorded by one number, in the
    input and in the replicated data alike (a limit for upper and lower limits, the
    midpoint of the bounds for an interval); see
    :meth:`~pybaycor.BayesianCorrelation.sample_posterior_predictive`.

    Parameters
    ----------
    ppc : xarray.DataTree
        The result of :meth:`~pybaycor.BayesianCorrelation.sample_posterior_predictive`.
    kind : {"kde", "hist", "ecdf", "dot", "auto", "pit"}, optional
        ``"pit"`` draws the PIT check. The others draw the distributions, as kernel
        density estimates, histograms, empirical distribution functions or quantile dot
        plots; ``"auto"`` leaves the choice to ArviZ, which draws an empirical
        distribution function for a variable with fewer than 100 entries and a kernel
        density estimate otherwise. The default is ArviZ's
        ``rcParams["plot.density_kind"]``, which is ``"auto"`` unless changed. Upper and
        lower case are not distinguished.
    var_names : str or sequence of str, optional
        Names of the data variables to show; all of them by default.
    random_seed : int or numpy.random.Generator, optional
        Seed, or a generator to draw from, of the random numbers in the PIT values
        (see the Notes). Without it the PIT panels differ slightly from call to call.
        The distribution kinds do not use it.
    plotfile : str, optional
        Save the figure to this path.
    show : bool, default False
        Call :func:`matplotlib.pyplot.show`.
    **kwargs
        Passed to :func:`arviz.plot_ppc_dist` or, for the PIT check,
        :func:`arviz.plot_ecdf_pit`. For the distributions, ``num_samples`` is the
        number of replicated data sets drawn (50 by default, and at most the number in
        ``ppc``); it is not accepted for the PIT check, which uses all of them. For
        the PIT check, ``method`` chooses ArviZ's test of uniformity (``"pot_c"`` by
        default, ``"prit_c"`` or ``"piet_c"``; upper and lower case are not
        distinguished). ``visuals={"title": False}`` leaves the panels without titles;
        a PIT panel then names its variable in the label of its x axis.
        ``backend`` may be omitted, ``None`` or ``"matplotlib"``; the figure is a
        matplotlib one in each case. ``sample_dims`` and ``coords``, and for the PIT
        check ``group`` and ``filter_vars``, are not supported, because the variables
        are passed to ArviZ one by one under internal names.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        For an unknown ``kind``, variable names that are not unique, an empty
        ``var_names``, an invalid ``num_samples``, ``num_samples`` or
        ``method="envelope"`` (in any case), ``group=`` or ``filter_vars=`` with the
        PIT check, ``sample_dims=`` or ``coords=``, a backend other than matplotlib,
        more variables than ArviZ's ``rcParams["plot.max_subplots"]`` allows panels
        (choose some with
        ``var_names=``), a PIT check of fewer than two replicated data sets,
        ``kind="dot"`` for variables with different numbers of non-missing entries, and
        a ``censoring`` group that does not hold the plotted variables.
    KeyError
        For a name in ``var_names`` that is not a data variable.

    Warns
    -----
    UserWarning
        * A distribution kind is used for a variable with censored entries. Only the
          entries that are censored in the input can be censored in a replicated data
          set, so the input has a peak at the limits that the replicates lack, also for
          a correct model. The PIT check is not affected: a censored entry is tied
          with the replicates that are censored again, and the ties are broken at
          random.
        * ``ppc`` was made with ``recensor=False`` and the input has censored entries.
          For a tree that does not record how it was made, the warning says that it may
          have been, when no replicated entry of a variable with censored input entries
          is censored.
        * The PIT check has fewer than 100 replicated data sets: the PIT values are then
          resolved in steps of about 0.01 or more, which blurs the curve and costs the
          check its power. The test stays valid.

    Notes
    -----
    Both checks look at one variable at a time, so they test the marginal distributions
    and the measurement model, not the correlation itself.

    The PIT of an entry with the observed value ``y`` and ``n_rep`` replicated values,
    of which ``below`` are smaller than ``y`` and ``ties`` are equal to it, is ::

        (below + u * (ties + 1)) / (n_rep + 1)

    with ``u`` a random number between 0 and 1 (``random_seed``). This is the rank of
    ``y`` among itself and its replicates, with ties broken at random. For a model that
    describes the data, ``y`` is equally likely to take any rank, so the PIT values are
    uniform whatever the number of replicated data sets and the number of ties, and
    none is exactly 0 or 1. The ties are those of censored entries: an entry that is
    censored in the input is recorded at its limit, and so is each of its replicates
    that is censored again. An upper limit of which 6% of the replicates are censored
    again gets a PIT value drawn uniformly between 0 and about 0.06, which is the range
    that such entries fill for a correct model.

    The panels are annotated by ArviZ with the p-value of its test of uniformity.
    :func:`arviz.plot_ppc_pit` is not used, because its PIT values are not valid for
    censored data: it replaces the values in the tails by a smoothed estimate, which
    gives the censored entries of a variable nearly the same value when fewer than
    about ``3 / sqrt(n_rep)`` of their replicates are censored (13% for 500), and the
    test then rejects a correct model.

    The validity of the PIT check for a censored entry rests on the limit of the entry
    being known whether or not the entry was detected, which is the case for the
    entries that are censored in the input. It also assumes that the limit applies to
    the measured value in the way the model says, see
    :meth:`~pybaycor.BayesianCorrelation.sample_posterior_predictive`.
    """
    import arviz as az

    kind, num_samples = _ppc_options(kind, kwargs)
    tree, labels, columns = _ppc_per_variable(ppc, var_names)
    max_panels = az.rcParams["plot.max_subplots"]
    if max_panels is not None and len(labels) > max_panels:
        raise ValueError(
            f"plot_ppc draws one panel per variable, and {len(labels)} variables are more "
            f"than ArviZ allows panels (rcParams['plot.max_subplots'] = {max_panels}). "
            "Choose some of them with var_names=, or raise the limit with "
            "arviz.rc_context."
        )
    visuals = kwargs.get("visuals")
    titles = not (isinstance(visuals, Mapping) and visuals.get("title") is False)
    predictive = tree["posterior_predictive"].to_dataset()
    n_rep = int(np.prod([predictive.sizes[d] for d in _SAMPLE_DIMS if d in predictive.sizes]))
    kwargs["backend"] = "matplotlib"
    rng = np.random.default_rng(random_seed)
    skip = (os.path.dirname(__file__) + os.sep,)
    if kind == "pit":
        if n_rep < 2:
            raise ValueError(
                f"The PIT check needs many replicated data sets but ppc holds only {n_rep}. "
                'Simulate more: bc.plot_ppc("pit", draws=500), or '
                "ppc = bc.sample_posterior_predictive(draws=500) before passing ppc="
            )
        if n_rep < PPC_PIT_MIN_DRAWS:
            warnings.warn(
                f"The PIT check uses only {n_rep} replicated data sets, so the PIT values "
                f"are resolved in steps of {1 / (n_rep + 1):.2g} and the check has little "
                f"power below about {PPC_PIT_MIN_DRAWS}. Simulate more: "
                'bc.plot_ppc("pit", draws=500), or '
                "ppc = bc.sample_posterior_predictive(draws=500) before passing ppc=",
                UserWarning,
                skip_file_prefixes=skip,
            )
        _ppc_censoring_warnings(ppc, list(labels.values()), columns, pit=True)
        pit = _ppc_pit_values(tree, rng)
        # The defaults of arviz.plot_ppc_pit for the y axis, which plot_ecdf_pit would
        # otherwise leave without a label.
        pit_visuals = dict(visuals) if isinstance(visuals, Mapping) else {}
        pit_visuals.setdefault("ylabel", {})
        pit_visuals.setdefault("remove_axis", False)
        kwargs["visuals"] = pit_visuals
        pc = az.plot_ecdf_pit(
            xr.DataTree.from_dict({"ecdf_pit": pit}),
            group="ecdf_pit",
            sample_dims=list(pit.dims),
            **kwargs,
        )
    else:
        sizes = {name: tree["observed_data"][key].size for key, name in labels.items()}
        if kind == "dot" and len(set(sizes.values())) > 1:
            raise ValueError(
                "kind='dot' needs the same number of non-missing entries in every panel "
                f"(an ArviZ limitation), but the variables have {sizes}; draw them one "
                "at a time with var_names=, or use another kind"
            )
        _ppc_censoring_warnings(ppc, list(labels.values()), columns, pit=False)
        assert num_samples is not None
        # ArviZ warns when asked for more replicated data sets than there are.
        kwargs["num_samples"] = min(num_samples, n_rep)
        pc = az.plot_ppc_dist(tree, kind=kind, **kwargs)
    _label_ppc_panels(pc, labels, distributions=kind != "pit", titles=titles)
    return _finish(_figure_from(pc), plotfile, show)
