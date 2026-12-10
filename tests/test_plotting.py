"""Rendering tests for the multi-variable plotting paths (3 variables, robust, error scale)."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest
from matplotlib.collections import LineCollection

from conftest import make_gaussian_data_3d
from pybaycor import BayesianCorrelation

matplotlib.use("Agg")

import matplotlib.pyplot as plt


@pytest.fixture(scope="module")
def fitted_3d():
    data, _ = make_gaussian_data_3d(30, seed=4)
    sig = np.zeros(data.shape)
    sig[:, 0] = np.linspace(0.1, 0.4, 30)  # uncertain first variable, exact others
    cens = np.zeros(data.shape, dtype=int)
    cens[:3, 2] = -1  # three upper limits on the third variable
    bc = BayesianCorrelation(
        data, sigma=sig, censoring=cens, robust=True, error_scale=True, names=["a", "b", "c"]
    )
    bc.fit(
        draws=60,
        tune=60,
        chains=1,
        nuts_sampler="pymc",
        progressbar=False,
        compute_convergence_checks=False,
        random_seed=4,
    )
    return bc


def test_plot_corner_pair_grid(fitted_3d):
    fig = fitted_3d.plot_corner()
    # 3 coefficients + nu + 3 error scales -> a 7x7 lower-triangular pair grid.
    assert len(fig.axes) >= 7
    plt.close(fig)
    fig = fitted_3d.plot_corner(point_estimate="median", marginal_kind="hist")
    plt.close(fig)


def test_plot_data_grid_and_legend(fitted_3d):
    fig = fitted_3d.plot_data(n_ellipses=3)
    axes = np.asarray(fig.axes)
    assert axes.size == 4  # (n_dim - 1) ** 2 panels
    legends = [ax.get_legend() for ax in axes if ax.get_legend() is not None]
    assert len(legends) == 1
    labels = {t.get_text() for t in legends[0].get_texts()}
    assert {"data", "censored (limit)", "inferred true values"} <= labels
    assert any("Gaussian approx" in lab for lab in labels)
    plt.close(fig)


def test_plot_data_into_user_axes(fitted_3d):
    fig, grid = plt.subplots(2, 2)
    out = fitted_3d.plot_data(axes=grid, plot_fitted=False)
    assert out is fig
    assert grid[0, 0].get_xlabel() == "" and grid[1, 0].get_xlabel() == "a"
    plt.close(fig)


def test_plot_data_colour_applies_to_error_bars_and_arrows(fitted_3d):
    fig = fitted_3d.plot_data(color="red", plot_fitted=False)
    ax = fig.axes[0]  # panel (0, 0): a vs b, with error bars on a
    lines = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert lines, "error bars expected"
    assert np.allclose(lines[0].get_color()[0][:3], [1.0, 0.0, 0.0])
    arrows = [a for a in fig.axes[2].get_children() if type(a).__name__ == "Annotation"]
    assert arrows and all(
        np.allclose(a.arrow_patch.get_edgecolor()[:3], [1.0, 0.0, 0.0]) for a in arrows
    )
    plt.close(fig)


# Only two rows have both coordinates, which triggers the identifiability warning.
@pytest.mark.filterwarnings("ignore:.*weakly identified:UserWarning")
def test_missing_coordinates_have_axis_rugs():
    from pybaycor import CorrelationData, Standardisation
    from pybaycor.model import ModelInfo
    from pybaycor.plotting import _draw_panel, _PosteriorSummary

    values = np.array([[np.nan, 0.5], [0.6, np.nan], [1.0, 1.2], [1.5, 1.0]])
    sigma = np.zeros(values.shape)
    sigma[2, 0] = 0.1
    data = CorrelationData(values, sigma=sigma)
    summary = _PosteriorSummary(
        mu=np.zeros(2),
        cov=np.eye(2),
        vals_mean=np.nan_to_num(values),
        vals_sd=np.zeros_like(values),
        mu_draws=None,
        cov_draws=None,
    )
    info = ModelInfo(
        transform=Standardisation.identity(2), robust=False, error_scale=False, case="augmented"
    )
    fig, ax = plt.subplots()
    _draw_panel(
        ax,
        data,
        summary,
        info,
        0,
        1,
        plot_input=True,
        plot_fitted=True,
        prob=0.95,
        color_input="black",
        color_fitted="blue",
        scatter_kwargs={},
    )
    # Tick markers that point into the panel, so the edge of the axes does not cut them:
    # TICKRIGHT (1) on the y axis where x is missing, TICKUP (2) on the x axis where y is.
    rugs = {line.get_marker(): line for line in ax.lines}
    assert {1, 2} <= set(rugs)
    assert rugs[1].get_clip_on() and rugs[2].get_clip_on()
    # One legend entry for both, with a label that does not depend on the panel.
    labels = [line.get_label() for line in ax.lines]
    assert labels.count("one coordinate missing") == 1
    for collection in ax.collections:
        if isinstance(collection, LineCollection):
            assert all(np.isfinite(segment).all() for segment in collection.get_segments())
    plt.close(fig)


@pytest.mark.filterwarnings("ignore:.*weakly identified:UserWarning")
@pytest.mark.filterwarnings("ignore:.*every variable missing:UserWarning")
def test_censored_or_empty_rows_with_missing_coordinates():
    from pybaycor import CorrelationData, Standardisation
    from pybaycor.model import ModelInfo
    from pybaycor.plotting import _draw_panel, _PosteriorSummary

    nan = np.nan
    values = np.array(
        [
            [1.0, 1.2],
            [1.5, 1.0],
            [nan, 0.5],  # x missing, y observed: tick on the y axis
            [nan, nan],  # x an upper limit, y missing: caret on the x axis
            [nan, nan],  # x missing, y interval-censored: dashed segment on the y axis
            [nan, nan],  # nothing observed: not drawn at all
        ]
    )
    lower = np.full(values.shape, nan)
    upper = np.full(values.shape, nan)
    upper[3, 0] = 0.8
    lower[4, 1], upper[4, 1] = 0.2, 0.9
    data = CorrelationData(values, lower=lower, upper=upper)
    assert data.is_missing.all(axis=1).sum() == 1
    summary = _PosteriorSummary(
        mu=np.zeros(2),
        cov=np.eye(2),
        vals_mean=np.nan_to_num(values),
        vals_sd=np.full(values.shape, 0.1),
        mu_draws=None,
        cov_draws=None,
    )
    info = ModelInfo(
        transform=Standardisation.identity(2), robust=False, error_scale=False, case="augmented"
    )
    fig, ax = plt.subplots()
    _draw_panel(
        ax,
        data,
        summary,
        info,
        0,
        1,
        plot_input=True,
        plot_fitted=True,
        prob=0.95,
        color_input="black",
        color_fitted="blue",
        scatter_kwargs={},
    )
    markers = [line.get_marker() for line in ax.lines]
    assert 1 in markers  # TICKRIGHT: the plain rug
    assert 4 in markers  # CARETLEFT: an upper limit on x, true value to the left
    dashed = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert len(dashed) == 1
    np.testing.assert_allclose(dashed[0].get_ydata(), [0.2, 0.9])
    labels = [line.get_label() for line in ax.lines]
    assert labels.count("one coordinate missing") == 1
    assert labels.count("limit, other coordinate missing") == 1
    # The inferred values of rows 2, 3 and 4 are overlaid; the empty row 5 is not.
    (inferred,) = [c for c in ax.containers if c.get_label() == "inferred true values"]
    assert len(inferred.lines[0].get_xdata()) == 3
    plt.close(fig)


def test_plot_trace_rows(fitted_3d):
    fig = fitted_3d.plot_trace()
    # mu[a..c], corr[a~b], corr[a~c], corr[b~c], nu, error_scale[a..c] -> 10 rows x 2
    assert len(fig.axes) == 20
    plt.close(fig)


# ------------------------------------------------------------ posterior predictive
@pytest.fixture(scope="module")
def ppc_3d(fitted_3d):
    return fitted_3d.sample_posterior_predictive(random_seed=5)


def panel_titles(fig):
    return [ax.get_title() for ax in fig.axes if ax.get_title()]


def test_sample_posterior_predictive_from_nuts_fit(fitted_3d, ppc_3d):
    rep = ppc_3d["posterior_predictive"]["obs"]
    assert rep.shape == (1, 60, 30, 3)  # one replicated data set per posterior draw
    post = fitted_3d.trace["posterior"]
    np.testing.assert_array_equal(rep["draw"].values, post["draw"].values)
    assert np.isfinite(rep.values).all()
    censored = ppc_3d["censoring"]["predictive"].values
    assert not censored[..., 3:, :].any() and not censored[..., :2].any()
    # The three exact upper limits are censored again in some replicates only.
    assert 0 < censored[..., :3, 2].mean() < 1


def test_plot_ppc_distributions(fitted_3d, ppc_3d):
    fig = fitted_3d.plot_ppc(random_seed=5)
    assert panel_titles(fig) == ["a", "b", "c"]
    plt.close(fig)
    fig = fitted_3d.plot_ppc("ecdf", ppc=ppc_3d, var_names=["a", "c"], num_samples=10)
    assert panel_titles(fig) == ["a", "c"]
    plt.close(fig)
    fig = fitted_3d.plot_ppc(kind="hist", ppc=ppc_3d, var_names="b")
    assert panel_titles(fig) == ["b"]
    plt.close(fig)


def test_plot_ppc_pit(fitted_3d, ppc_3d, tmp_path):
    out = tmp_path / "pit.png"
    fig = fitted_3d.plot_ppc("pit", ppc=ppc_3d, plotfile=str(out))
    assert panel_titles(fig) == ["a", "b", "c"]
    assert out.exists() and out.stat().st_size > 0
    plt.close(fig)
    fig = fitted_3d.plot_ppc("pit", ppc=ppc_3d, coverage=True, var_names=["c"])
    assert panel_titles(fig) == ["c"]
    plt.close(fig)


def test_plot_ppc_drops_missing_entries():
    from pybaycor.plotting import _ppc_per_variable, plot_ppc

    rng = np.random.default_rng(8)
    data = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], size=25)
    data[[2, 7, 9], 1] = np.nan
    bc = BayesianCorrelation(data, sigma=[0.2, 0.0], names=["u", "v"])
    bc.fit(method="map", progressbar=False)
    ppc = bc.sample_posterior_predictive(draws=30, random_seed=8)

    split = _ppc_per_variable(ppc, None)
    predictive = split["posterior_predictive"]
    observed = split["observed_data"]
    assert predictive["u"].dims == ("chain", "draw", "point")
    assert predictive["v"].dims == ("chain", "draw", "point_v")
    assert observed["u"].shape == (25,) and observed["v"].shape == (22,)
    assert predictive["v"].shape == (1, 30, 22)
    assert np.isfinite(predictive["v"].values).all() and np.isfinite(observed["v"].values).all()
    np.testing.assert_array_equal(observed["v"].values, data[np.isfinite(data[:, 1]), 1])

    for kind in (None, "pit"):
        fig = plot_ppc(ppc, kind)
        assert panel_titles(fig) == ["u", "v"]
        plt.close(fig)

    # A MAP fit has a single draw: the distributions can be drawn, the PIT cannot.
    fig = bc.plot_ppc(random_seed=8)
    assert panel_titles(fig) == ["u", "v"]
    plt.close(fig)
    with pytest.raises(ValueError, match="PIT check needs many replicated data sets"):
        bc.plot_ppc("pit")
    fig = bc.plot_ppc("pit", draws=40, random_seed=8)
    plt.close(fig)


def test_plot_ppc_rejects_bad_input(fitted_3d, ppc_3d):
    import xarray as xr

    from pybaycor.plotting import plot_ppc

    with pytest.raises(KeyError, match="Unknown variable"):
        fitted_3d.plot_ppc(ppc=ppc_3d, var_names=["a", "nope"])
    with pytest.raises(ValueError, match="posterior_predictive/obs"):
        plot_ppc(xr.DataTree.from_dict({"observed_data": ppc_3d["observed_data"].to_dataset()}))
    only_predictive = {"posterior_predictive": ppc_3d["posterior_predictive"].to_dataset()}
    with pytest.raises(ValueError, match="observed_data/obs"):
        plot_ppc(xr.DataTree.from_dict(only_predictive))
    # The trace of a fit is not a predictive tree.
    with pytest.raises(ValueError, match="sample_posterior_predictive"):
        plot_ppc(fitted_3d.trace)


def test_plot_ppc_requires_fit():
    data, _ = make_gaussian_data_3d(10, seed=1)
    with pytest.raises(RuntimeError, match="run fit\\(\\)"):
        BayesianCorrelation(data).plot_ppc()
