"""Rendering tests for the multi-variable plotting paths (3 variables, robust, error scale)."""

from __future__ import annotations

import pickle
import re
import warnings

import matplotlib
import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import LineCollection

from conftest import make_gaussian_data_3d, posterior_tree, unfitted
from pybaycor import BayesianCorrelation
from pybaycor.plotting import _GID_OBSERVED as GID_OBSERVED
from pybaycor.plotting import _GID_PVALUE as GID_PVALUE
from pybaycor.plotting import _GID_REPLICATE as GID_REPLICATE
from pybaycor.plotting import (
    _combination_factor,
    _combined_p_value,
    _pit_ranks,
    _pit_statistic,
    _ppc_generators,
    _ppc_per_variable,
    _ppc_pit_test,
    _tie_uniforms,
    plot_ppc,
)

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
# Most tests below draw from synthetic arrays or from a posterior written directly
# (conftest.posterior_tree), so they need no fit.
THIS_FILE = __file__


def synthetic_ppc(
    n_rep=60,
    n=40,
    names=("a", "b"),
    *,
    seed=0,
    shift=0.0,
    missing=None,
    censored=None,
    recensor=True,
    limit=-0.5,
):
    """A tree like the result of ``sample_posterior_predictive``, from standard Normals.

    ``missing`` and ``censored`` map a column index to the rows that are missing or
    upper limits (at ``limit``) in the input. With ``recensor`` the replicates of the
    censored entries are censored whenever they fall below the limit.
    """
    rng = np.random.default_rng(seed)
    k = len(names)
    rep = rng.normal(size=(1, n_rep, n, k))
    obs = rng.normal(size=(n, k)) + shift
    obs_flags = np.zeros((n, k), dtype=bool)
    rep_flags = np.zeros(rep.shape, dtype=bool)
    for col, rows in (censored or {}).items():
        obs_flags[rows, col] = True
        obs[rows, col] = limit
        if recensor:
            below = np.zeros(rep.shape, dtype=bool)
            below[..., rows, col] = rep[..., rows, col] < limit
            rep_flags |= below
            rep[below] = limit
    for col, rows in (missing or {}).items():
        obs[rows, col] = np.nan
        rep[..., rows, col] = np.nan
    point = {"point": np.arange(n), "feature": list(names)}
    sample = {"chain": [0], "draw": np.arange(n_rep), **point}
    dims = ("chain", "draw", "point", "feature")
    return xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset({"obs": (dims, rep)}, coords=sample),
            "observed_data": xr.Dataset({"obs": (dims[2:], obs)}, coords=point),
            "censoring": xr.Dataset(
                {"predictive": (dims, rep_flags), "observed": (dims[2:], obs_flags)},
                coords=sample,
                attrs={"recensor": int(recensor)},
            ),
        }
    )


def panels(fig):
    """The panels of a figure, in order (axes with a title)."""
    return [ax for ax in fig.axes if ax.get_title()]


def panel_titles(fig):
    return [ax.get_title() for ax in panels(fig)]


def artists(ax, gid):
    return [a for a in ax.get_children() if a.get_gid() == gid]


def x_values(artist):
    """The x coordinates an artist is drawn at (a line or a collection of dots)."""
    if hasattr(artist, "get_xdata"):
        return np.asarray(artist.get_xdata(), dtype=float)
    return np.asarray(artist.get_offsets(), dtype=float)[:, 0]


def curve_data(fig):
    """The coordinates of every replicate and input curve of a figure."""
    out = []
    for ax in panels(fig):
        for gid in (GID_REPLICATE, GID_OBSERVED):
            out.extend(np.asarray(line.get_xydata()) for line in artists(ax, gid))
    return out


def ppc_warnings(record):
    """The warnings pybaycor raises about a predictive check, among those recorded."""
    keys = ("censored entries", "recensor=False", "replicated data sets")
    return [w for w in record if any(key in str(w.message) for key in keys)]


def without_recensor_attribute(ppc, censoring=None):
    """A copy of a predictive tree whose censoring group does not say how it was made."""
    flags = ppc["censoring"].to_dataset() if censoring is None else censoring
    flags = flags.copy()
    flags.attrs.clear()
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    return xr.DataTree.from_dict({**groups, "censoring": flags})


def unfitted_gaussian(n_chain=1, n_draw=1, *, n=30, names=("a", "b"), **kwargs):
    """A model of standard Normal data whose posterior is written directly (no fit)."""
    data = np.random.default_rng(3).normal(size=(n, len(names)))
    k = len(names)
    trace = posterior_tree(np.zeros(k), np.eye(k), n_chain=n_chain, n_draw=n_draw)
    return unfitted(data, trace, names=list(names), **kwargs)


class SimulationSpy:
    """Record the calls of ``sample_posterior_predictive`` and pass them on."""

    def __init__(self, monkeypatch):
        self.calls = []
        original = BayesianCorrelation.sample_posterior_predictive
        spy = self

        def wrapper(bc, *args, **kwargs):
            spy.calls.append(kwargs)
            return original(bc, *args, **kwargs)

        monkeypatch.setattr(BayesianCorrelation, "sample_posterior_predictive", wrapper)


@pytest.mark.parametrize("kind", [None, "kde", "hist", "ecdf", "dot", "auto", "KDE", " Ecdf "])
def test_plot_ppc_distribution_panels(kind):
    ppc = synthetic_ppc(names=("log M", "log L"))
    fig = plot_ppc(ppc, kind, num_samples=7)
    axes = panels(fig)
    assert [ax.get_title() for ax in axes] == ["log M", "log L"]
    assert [ax.get_xlabel() for ax in axes] == ["log M", "log L"]
    for ax in axes:
        assert len(artists(ax, GID_REPLICATE)) == 7
        assert len(artists(ax, GID_OBSERVED)) == 1
    # One legend, in the first panel, tells the input from the replicated data.
    legends = [ax.get_legend() for ax in axes]
    assert legends[0] is not None and legends[1] is None
    assert [t.get_text() for t in legends[0].get_texts()] == [
        "input data",
        "replicated data (7 sets)",
    ]
    plt.close(fig)


def test_plot_ppc_number_of_replicates():
    ppc = synthetic_ppc(n_rep=60)
    fig = plot_ppc(ppc)
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 50  # the default of ArviZ
    plt.close(fig)
    # More than there are: all of them, without the warning ArviZ would raise.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, num_samples=200)
    assert not [w for w in record if "num_samples" in str(w.message)]
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 60
    plt.close(fig)
    one = synthetic_ppc(n_rep=1)
    fig = plot_ppc(one)
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 1
    assert panels(fig)[0].get_legend().get_texts()[1].get_text() == "replicated data (1 set)"
    plt.close(fig)


@pytest.mark.parametrize("kind", ["ecdf", "kde", "dot"])
def test_plot_ppc_does_not_swap_input_and_replicates(kind):
    ppc = synthetic_ppc(shift=100.0)  # the input lies far from every replicate
    fig = plot_ppc(ppc, kind, num_samples=5)
    for ax in panels(fig):
        (observed,) = artists(ax, GID_OBSERVED)
        assert np.nanmin(x_values(observed)) > 50.0
        for replicate in artists(ax, GID_REPLICATE):
            assert np.nanmax(x_values(replicate)) < 50.0
    plt.close(fig)


def test_plot_ppc_pit_panels(tmp_path):
    ppc = synthetic_ppc(n_rep=120, names=("a", "b", "c"))
    out = tmp_path / "pit.png"
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, "pit", plotfile=str(out))
    assert not ppc_warnings(record)
    assert out.exists() and out.stat().st_size > 0
    axes = panels(fig)
    assert [ax.get_title() for ax in axes] == ["a", "b", "c"]
    assert all(ax.get_xlabel() == "PIT" for ax in axes)
    assert all(ax.get_legend() is None for ax in axes)
    for ax in axes:
        # Each panel carries one p-value, pybaycor's, and says how it was obtained;
        # ArviZ's own annotation (uncalibrated, one tie-breaking draw) is left out.
        (text,) = [t.get_text() for t in ax.texts if t.get_text().strip()]
        assert [t.get_text() for t in artists(ax, GID_PVALUE)] == [text]
        match = re.fullmatch(r"p=([0-9.]+) \(uncalibrated\)", text)
        assert match and 0.0 <= float(match.group(1)) <= 1.0
        # The curve itself: the PIT values lie between 0 and 1.
        assert ax.lines
        x = np.concatenate([np.asarray(line.get_xdata(), dtype=float) for line in ax.lines])
        assert np.nanmin(x) >= -1e-9 and np.nanmax(x) <= 1.0 + 1e-9
    plt.close(fig)
    fig = plot_ppc(ppc, "PIT", var_names="b", calibration=" None ")
    assert panel_titles(fig) == ["b"]
    assert [t.get_text()[-14:] for t in panels(fig)[0].texts] == ["(uncalibrated)"]
    plt.close(fig)
    fig = plot_ppc(ppc, "pit", visuals={"p_value_text": False})
    assert not any(t.get_text().strip() for ax in panels(fig) for t in ax.texts)
    plt.close(fig)
    # A dict styles the p-value; its text and its id stay pybaycor's.
    style = {"color": "red", "x": 0.5, "ha": "center", "s": "mine", "gid": "mine"}
    fig = plot_ppc(ppc, "pit", random_seed=1, visuals={"p_value_text": style})
    plain = plot_ppc(ppc, "pit", random_seed=1, visuals={"p_value_text": True})
    for ax, other in zip(panels(fig), panels(plain), strict=True):
        (text,) = artists(ax, GID_PVALUE)
        (default,) = artists(other, GID_PVALUE)
        assert text.get_text() == default.get_text() and text.get_text().startswith("p=")
        assert text.get_color() == "red" and text.get_position()[0] == 0.5
        assert text.get_ha() == "center" and default.get_ha() == "left"
        assert default.get_position() == (0.02, 0.97)
    plt.close(fig)
    plt.close(plain)
    for bad in ("large", 3):
        with pytest.raises(ValueError, match=r"p_value_text.*must be False"):
            plot_ppc(ppc, "pit", visuals={"p_value_text": bad})
    # ArviZ would draw folded values, of which the p-value shown is not the test.
    with pytest.raises(ValueError, match="coverage=True is not supported by the PIT check"):
        plot_ppc(ppc, "pit", coverage=True)
    plt.close(plot_ppc(ppc, "pit", coverage=False))


def test_plot_ppc_pit_needs_enough_replicates():
    with pytest.raises(ValueError, match="holds only 1") as err:
        plot_ppc(synthetic_ppc(n_rep=1), "pit")
    # The message names the remedy for both ways of calling.
    assert 'bc.plot_ppc("pit", draws=500)' in str(err.value)
    assert "sample_posterior_predictive(draws=500)" in str(err.value)
    with pytest.warns(UserWarning, match="only 60 replicated data sets") as record:
        fig = plot_ppc(synthetic_ppc(n_rep=60), "pit")
    plt.close(fig)
    (warning,) = ppc_warnings(record)
    assert 'bc.plot_ppc("pit", draws=500)' in str(warning.message)
    assert "sample_posterior_predictive(draws=500)" in str(warning.message)
    assert "steps of 0.016" in str(warning.message)
    assert warning.filename == THIS_FILE


def test_plot_ppc_rejects_options_that_do_not_apply():
    ppc = synthetic_ppc(n_rep=120)
    with pytest.raises(ValueError, match="num_samples applies to the distribution kinds"):
        plot_ppc(ppc, "pit", num_samples=10)
    for method in ("envelope", "Envelope", " ENVELOPE "):
        with pytest.raises(ValueError, match="is not supported with the installed ArviZ") as err:
            plot_ppc(ppc, "pit", method=method)
        assert repr(method) in str(err.value)
        assert "prit_c" not in str(err.value)
    for option, value in (("sample_dims", ["draw"]), ("coords", {"point": [0, 1]})):
        for kind in (None, "pit"):
            with pytest.raises(ValueError, match=f"{option}= is not supported by plot_ppc"):
                plot_ppc(ppc, kind, **{option: value})
    # The PIT values reach ArviZ in a group of their own.
    for option, value in (("group", "prior_predictive"), ("filter_vars", "like")):
        with pytest.raises(ValueError, match=f"{option}= is not supported by the PIT check"):
            plot_ppc(ppc, "pit", **{option: value})
        fig = plot_ppc(ppc, "pit", **{option: None})
        plt.close(fig)
    with pytest.raises(ValueError, match=r"Unknown kind 'violin'.*'kde'.*'pit'"):
        plot_ppc(ppc, "violin")
    with pytest.raises(ValueError, match="Unknown kind 3"):
        plot_ppc(ppc, 3)
    for bad in (0, -1, 2.5, True, "10"):
        with pytest.raises(ValueError, match="num_samples must be a positive integer"):
            plot_ppc(ppc, num_samples=bad)
    with pytest.raises(ValueError, match="backend='bokeh'"):
        plot_ppc(ppc, backend="bokeh")
    # The calibration of the PIT check.
    # The mode that ranked the input among one replicate per posterior draw is gone.
    for unknown in ("exact", "simulation"):
        with pytest.raises(
            ValueError, match=rf"Unknown calibration '{unknown}'.*'none', 'single_draw'"
        ):
            plot_ppc(ppc, "pit", calibration=unknown)
    for option in ({"calibration": "none"}, {"n_calibration": 50}):
        with pytest.raises(ValueError, match="applies to the PIT check"):
            plot_ppc(ppc, "ecdf", **option)
    for bad in (0, -3, 2.5, True, "50"):
        with pytest.raises(ValueError, match="n_calibration must be a positive integer"):
            plot_ppc(ppc, "pit", calibration="refit", n_calibration=bad)
    for options in ({"calibration": "none"}, {}):
        with pytest.raises(ValueError, match="does not apply to calibration='none'"):
            plot_ppc(ppc, "pit", n_calibration=10, **options)
    # Both calibrations simulate from the fit, which a tree alone does not allow.
    for calibration in ("refit", "single_draw", "Single-Draw", " single draw "):
        with pytest.raises(ValueError, match="plot_ppc method of the BayesianCorrelation"):
            plot_ppc(ppc, "pit", calibration=calibration)
    # The reference statistics are not an argument of the public function.
    import inspect

    assert not [name for name in inspect.signature(plot_ppc).parameters if name.startswith("_")]
    with pytest.raises(ValueError, match="method='nonsense' is not supported by the PIT check"):
        plot_ppc(ppc, "pit", method="nonsense")


def test_plot_ppc_rejects_options_before_warning():
    # A tree that raises two warnings when drawn; an invalid option is reported first.
    ppc = synthetic_ppc(n_rep=60, censored={1: [0, 1, 2]}, recensor=False)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="is not supported with the installed ArviZ"):
            plot_ppc(ppc, "pit", method="Envelope")
        with pytest.raises(ValueError, match="coords= is not supported"):
            plot_ppc(ppc, coords={"point": [0]})
    assert not record


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize("backend", [None, "matplotlib"])
def test_plot_ppc_accepts_the_default_backend(kind, backend):
    # None is how ArviZ spells "the default backend"; so are None for the two options
    # that are otherwise rejected.
    ppc = synthetic_ppc(n_rep=120)
    fig = plot_ppc(ppc, kind, backend=backend, coords=None, sample_dims=None)
    assert panel_titles(fig) == ["a", "b"]
    plt.close(fig)


def test_plot_ppc_too_many_variables():
    import arviz as az

    names = tuple(f"v{i}" for i in range(5))
    ppc = synthetic_ppc(n_rep=120, n=10, names=names)
    with az.rc_context(rc={"plot.max_subplots": 4}):
        for kind in (None, "pit"):
            with pytest.raises(ValueError, match=r"5 variables are more than.*var_names="):
                plot_ppc(ppc, kind)
        fig = plot_ppc(ppc, var_names=names[:4])
        assert panel_titles(fig) == list(names[:4])
        plt.close(fig)
    with az.rc_context(rc={"plot.max_subplots": None}):
        fig = plot_ppc(ppc)
        assert panel_titles(fig) == list(names)
        plt.close(fig)


@pytest.mark.parametrize("kind", ["ecdf", "pit"])
def test_plot_ppc_without_titles(kind):
    ppc = synthetic_ppc(n_rep=120)
    fig = plot_ppc(ppc, kind, visuals={"title": False})
    assert not panel_titles(fig)
    drawn = [ax for ax in fig.axes if ax.lines]
    assert len(drawn) == 2
    # The x label still names the variable.
    expected = ["a", "b"] if kind == "ecdf" else ["PIT of a", "PIT of b"]
    assert [ax.get_xlabel() for ax in drawn] == expected
    plt.close(fig)
    if kind == "pit":
        # Without the x label as well, nothing is added.
        fig = plot_ppc(ppc, kind, visuals={"title": False, "xlabel": False})
        assert not any(ax.get_xlabel() for ax in fig.axes)
        plt.close(fig)
        # With the titles, the label is ArviZ's.
        fig = plot_ppc(ppc, kind)
        assert all(ax.get_xlabel() == "PIT" for ax in panels(fig))
        plt.close(fig)


@pytest.mark.parametrize("kind", ["ecdf", "kde"])
def test_plot_ppc_legend_shows_the_curves_as_drawn(kind):
    ppc = synthetic_ppc()
    for visuals, expected in ((None, None), ({"predictive_dist": {"alpha": 0.8}}, 0.8)):
        kwargs = {} if visuals is None else {"visuals": visuals}
        fig = plot_ppc(ppc, kind, num_samples=5, **kwargs)
        ax = panels(fig)[0]
        (observed,) = artists(ax, GID_OBSERVED)
        replicate = artists(ax, GID_REPLICATE)[0]
        input_handle, replicate_handle = ax.get_legend().legend_handles
        assert replicate_handle.get_alpha() == replicate.get_alpha()
        assert input_handle.get_alpha() == observed.get_alpha()
        if expected is not None:
            assert replicate_handle.get_alpha() == pytest.approx(expected)
        from matplotlib.colors import to_rgba

        assert to_rgba(replicate_handle.get_color()) == to_rgba(replicate.get_color())
        assert to_rgba(input_handle.get_color()) == to_rgba(observed.get_color())
        plt.close(fig)


def test_plot_ppc_var_names():
    ppc = synthetic_ppc(names=("a", "b", "c"))
    fig = plot_ppc(ppc, var_names=["c", "a"])
    assert panel_titles(fig) == ["c", "a"]
    plt.close(fig)
    fig = plot_ppc(ppc, "hist", var_names="b")
    assert panel_titles(fig) == ["b"]
    plt.close(fig)
    with pytest.raises(ValueError, match="var_names is empty"):
        plot_ppc(ppc, var_names=[])
    with pytest.raises(KeyError, match="Unknown variable"):
        plot_ppc(ppc, var_names=["a", "nope"])
    with pytest.raises(ValueError, match="more than once"):
        plot_ppc(ppc, var_names=["a", "a"])


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize(
    ("names", "missing"),
    [
        (("point", "sample", "chain", "draw"), None),
        (("point", "feature"), {0: [1, 2]}),
        (("a", "point_a"), {0: [1, 2]}),
        (("__pybaycor_var_1__", "obs"), {1: [0]}),
    ],
)
def test_plot_ppc_names_do_not_collide_with_internal_names(kind, names, missing):
    ppc = synthetic_ppc(n_rep=120, names=names, missing=missing)
    fig = plot_ppc(ppc, kind)
    assert panel_titles(fig) == list(names)
    plt.close(fig)


def test_plot_ppc_rejects_duplicate_names():
    ppc = synthetic_ppc(names=("a", "a", "b"))
    with pytest.raises(ValueError, match=r"not unique.*'a'"):
        plot_ppc(ppc)
    with pytest.raises(ValueError, match="not unique"):
        plot_ppc(ppc, "pit", var_names=["b"])


def test_plot_ppc_drops_missing_entries():
    ppc = synthetic_ppc(n_rep=30, n=25, names=("u", "v"), missing={1: [2, 7, 9]})
    tree, labels, columns = _ppc_per_variable(ppc, None)
    assert list(labels.values()) == ["u", "v"] and columns == [0, 1]
    key_u, key_v = labels
    predictive = tree["posterior_predictive"]
    observed = tree["observed_data"]
    assert observed[key_u].shape == (25,) and observed[key_v].shape == (22,)
    assert predictive[key_u].shape == (1, 30, 25) and predictive[key_v].shape == (1, 30, 22)
    assert predictive[key_u].dims[:2] == ("chain", "draw")
    assert predictive[key_u].dims[2] != predictive[key_v].dims[2]
    assert np.isfinite(predictive[key_v].values).all() and np.isfinite(observed[key_v].values).all()
    full = ppc["observed_data"]["obs"].values
    np.testing.assert_array_equal(observed[key_v].values, full[np.isfinite(full[:, 1]), 1])
    kept = np.isfinite(full[:, 1])
    np.testing.assert_array_equal(
        predictive[key_v].values, ppc["posterior_predictive"]["obs"].values[..., kept, 1]
    )
    for kind in (None, "ecdf"):
        fig = plot_ppc(ppc, kind)
        assert panel_titles(fig) == ["u", "v"]
        plt.close(fig)
    # ArviZ cannot draw dot plots of variables with different numbers of entries.
    with pytest.raises(ValueError, match="kind='dot' needs the same number"):
        plot_ppc(ppc, "dot")
    fig = plot_ppc(ppc, "dot", var_names="v")
    assert panel_titles(fig) == ["v"]
    plt.close(fig)


def test_plot_ppc_warns_about_censored_variables():
    ppc = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={2: [0, 1, 2, 3]})
    with pytest.warns(UserWarning, match=r"\['c'\] have censored entries.*kind='pit'") as record:
        fig = plot_ppc(ppc)
    plt.close(fig)
    (warning,) = ppc_warnings(record)
    assert warning.filename == THIS_FILE  # attributed to the caller
    # Neither the panels of the other variables nor the PIT check are affected.
    for kwargs in ({"var_names": ["a", "b"]}, {"kind": "pit"}, {"kind": "pit", "var_names": "c"}):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fig = plot_ppc(ppc, **kwargs)
        assert not ppc_warnings(record), kwargs
        plt.close(fig)


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize("with_attribute", [True, False])
def test_plot_ppc_warns_about_trees_without_recensoring(kind, with_attribute):
    ppc = synthetic_ppc(n_rep=120, censored={1: [0, 1, 2, 3]}, recensor=False)
    if not with_attribute:  # e.g. a tree written by hand: the masks are the evidence
        ppc = without_recensor_attribute(ppc)
    with pytest.warns(UserWarning, match="recensor=False") as record:
        fig = plot_ppc(ppc, kind)
    plt.close(fig)
    messages = [str(w.message) for w in ppc_warnings(record)]
    if with_attribute:
        # The tree says how it was made.
        assert len(messages) == 1 and "was simulated with recensor=False" in messages[0]
    else:
        # The masks only suggest it, so the message says "may", and the warning about
        # the distribution panels of censored variables is raised as well.
        assert "may have been simulated with recensor=False" in messages[0]
        assert "['b']" in messages[0]
        assert len(messages) == (1 if kind == "pit" else 2)
        if kind != "pit":
            assert "['b'] have censored entries" in messages[1]
    # Without censored entries in the input, or in the panels shown, there is no issue.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, kind, var_names="a")
        plt.close(fig)
        fig = plot_ppc(synthetic_ppc(n_rep=120, recensor=False), kind)
        plt.close(fig)
    assert not ppc_warnings(record)


@pytest.mark.parametrize("kind", [None, "pit"])
def test_plot_ppc_recensor_hint_can_be_a_false_alarm(kind):
    # Re-censored, but the one limit of 'b' lies 8 standard deviations below the mean
    # and there are few replicated data sets, so no replicate is censored.
    ppc = synthetic_ppc(n_rep=5 if kind is None else 120, censored={1: [0]}, limit=-8.0)
    assert not ppc["censoring"]["predictive"].values.any()
    ppc = without_recensor_attribute(ppc)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(ppc, kind)
    plt.close(fig)
    messages = [str(w.message) for w in ppc_warnings(record)]
    assert "may have been simulated with recensor=False" in messages[0]
    assert "was simulated" not in messages[0]
    # The hint does not replace the warning about the distribution panels.
    if kind is None:
        assert len(messages) == 2 and "['b'] have censored entries" in messages[1]
    else:
        assert len(messages) == 1
    assert all(w.filename == THIS_FILE for w in ppc_warnings(record))


def test_plot_ppc_recensor_hint_looks_at_the_plotted_variables_only():
    # 'b' and 'c' both have upper limits in the input. The replicates of 'b' are
    # censored at times, those of 'c' never.
    ppc = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={1: [0, 1, 2], 2: [0, 1]})
    flags = ppc["censoring"].to_dataset()
    assert flags["predictive"].sel(feature="b").values.any()
    predictive = flags["predictive"].copy(deep=True)
    predictive.loc[{"feature": "c"}] = False
    ppc = without_recensor_attribute(ppc, flags.assign(predictive=predictive))
    for var_names, hinted in ((["a", "b"], None), (["c"], "['c']"), (None, "['c']")):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fig = plot_ppc(ppc, "pit", var_names=var_names)
        plt.close(fig)
        messages = [str(w.message) for w in ppc_warnings(record)]
        if hinted is None:
            assert not messages
        else:
            assert len(messages) == 1 and f"recensor=False: {hinted} have" in messages[0]


@pytest.mark.parametrize("with_labels", [True, False])
def test_plot_ppc_reads_the_censoring_flags_by_variable(with_labels):
    # Only 'c' (the last of three variables) has censored entries. There are more
    # points than variables, so a positional reading of a transposed mask would take
    # points for variables.
    ppc = synthetic_ppc(n_rep=120, n=12, names=("a", "b", "c"), censored={2: [0, 1, 2, 3]})
    flags = ppc["censoring"].to_dataset()
    transposed = flags.transpose("feature", "point", "draw", "chain")
    assert transposed["observed"].dims == ("feature", "point")
    variants = [transposed]
    if with_labels:  # the variables in another order as well
        variants.append(transposed.isel(feature=[2, 0, 1]))
        variants.append(flags.isel(feature=[1, 2, 0]))
    else:
        variants = [v.drop_vars("feature") for v in variants]
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    for variant in variants:
        tree = xr.DataTree.from_dict({**groups, "censoring": variant})
        with pytest.warns(UserWarning, match=r"\['c'\] have censored entries"):
            fig = plot_ppc(tree)
        plt.close(fig)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fig = plot_ppc(tree, var_names=["a", "b"])
        plt.close(fig)
        assert not ppc_warnings(record)


def test_plot_ppc_rejects_a_censoring_group_of_other_variables():
    ppc = synthetic_ppc(n_rep=120, names=("a", "b"), censored={1: [0, 1]})
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    flags = ppc["censoring"].to_dataset()
    renamed = flags.assign_coords(feature=["a", "z"])
    with pytest.raises(ValueError, match="0 entries for the variable 'b'"):
        plot_ppc(xr.DataTree.from_dict({**groups, "censoring": renamed}))
    no_feature = flags.rename(feature="column")
    with pytest.raises(ValueError, match="no 'feature' dimension"):
        plot_ppc(xr.DataTree.from_dict({**groups, "censoring": no_feature}))


def bare_limits_model(bare=True, detection=True, n=40, **options):
    """Standard Normal data with six upper limits in ``b``, as an unfitted model.

    The measured entries of both variables have an uncertainty; with ``bare`` the
    limits of ``b`` have none. With ``detection`` the limit is also given as the
    detection limit of the measured entries of ``b``. ``options`` are further
    arguments of ``BayesianCorrelation``.
    """
    data = np.random.default_rng(8).normal(size=(n, 2))
    data[:, 1] = np.abs(data[:, 1]) - 0.3
    censoring = np.zeros((n, 2), dtype=int)
    censoring[:6, 1] = -1
    data[:6, 1] = -0.3
    sigma = np.full((n, 2), 0.3)
    if bare:
        sigma[:6, 1] = 0.0
    kwargs = {"detection_limit": [np.nan, -0.3], **options} if detection else options
    trace = posterior_tree([0.0, 0.0], np.eye(2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return unfitted(data, trace, sigma=sigma, censoring=censoring, names=["a", "b"], **kwargs)


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize("detection", [True, False])
def test_plot_ppc_warns_about_limits_without_uncertainty(kind, detection):
    # The tree comes from sample_posterior_predictive(), so its flags are those a
    # user gets: a variable with bare limits never counts as one whose thresholds
    # are known.
    bc = bare_limits_model(detection=detection)
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1)
    flags = ppc["censoring"]
    assert list(flags["limits_without_uncertainty"].values) == [False, True]
    assert list(flags["thresholds_known"].values) == [True, False]
    with pytest.warns(UserWarning, match=r"\['b'\] have limits without a measurement") as record:
        fig = plot_ppc(ppc, kind, random_seed=1)
    plt.close(fig)
    # One warning for the variable, for both kinds of check: the one about unknown
    # thresholds would point to the wrong remedy.
    (warning,) = ppc_warnings(record)
    message = str(warning.message)
    assert "nor the PIT check" in message and "issues/42" in message
    # Conditional on how the entries were censored, with both remedies.
    assert "If the entries were in fact censored on noisy measurements" in message
    assert "limits_apply_to_true_value (one flag per variable, or True for all)" in message
    # More or fewer censored entries, depending on where the limits lie.
    assert "a different number of censored entries" in message and "too few" not in message
    assert not [w for w in record if "detection limits" in str(w.message)]
    assert warning.filename == THIS_FILE
    # Only for plotted variables.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plt.close(plot_ppc(ppc, kind, var_names="a", random_seed=1))
    assert not ppc_warnings(record)
    # The flags are read by name, whatever their order.
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    reordered = flags.to_dataset().isel(feature=[1, 0])
    with pytest.warns(UserWarning, match=r"\['b'\] have limits without a measurement") as record:
        fig = plot_ppc(
            xr.DataTree.from_dict({**groups, "censoring": reordered}), kind, random_seed=1
        )
    plt.close(fig)
    assert len(ppc_warnings(record)) == 1


@pytest.mark.parametrize("kind", [None, "pit"])
@pytest.mark.parametrize("detection", [True, False])
def test_plot_ppc_accepts_limits_declared_to_apply_to_the_true_value(kind, detection):
    # The data of the test above with the statement that the bare limits are limits
    # on the true values: nothing is said about them, and the variable is treated
    # like one whose limits have their uncertainty.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        bc = unfitted(
            bare_limits_model(detection=detection).data.values,
            posterior_tree([0.0, 0.0], np.eye(2)),
            sigma=bare_limits_model(detection=detection).data.sigma,
            censoring=bare_limits_model(detection=detection).data.censoring,
            names=["a", "b"],
            limits_apply_to_true_value=[False, True],
            **({"detection_limit": [np.nan, -0.3]} if detection else {}),
        )
    assert not [w for w in record if "Limits without" in str(w.message)]
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1)
    flags = ppc["censoring"]
    assert list(flags["limits_without_uncertainty"].values) == [False, False]
    assert list(flags["thresholds_known"].values) == [True, detection]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plt.close(plot_ppc(ppc, kind, random_seed=1))
    messages = [str(w.message) for w in ppc_warnings(record)]
    assert not [m for m in messages if "limits without a measurement" in m]
    # Without the detection limit the distribution panels are flagged, as they are
    # for any variable whose censoring cannot be reproduced.
    assert len(messages) == (0 if detection or kind == "pit" else 1)


@pytest.mark.parametrize("kind", [None, "pit"])
def test_plot_ppc_says_nothing_about_limits_that_have_their_uncertainty(kind):
    # The same data with the uncertainty of the limits: with the detection limit
    # nothing is warned, and without it only the distribution panels are flagged.
    ppc = bare_limits_model(bare=False).sample_posterior_predictive(draws=120, random_seed=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plt.close(plot_ppc(ppc, kind, random_seed=1))
    assert not ppc_warnings(record)
    bc = bare_limits_model(bare=False, detection=False)
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plt.close(plot_ppc(ppc, kind, random_seed=1))
    messages = [str(w.message) for w in ppc_warnings(record)]
    assert len(messages) == (0 if kind == "pit" else 1)
    assert all(
        "detection limits" in m and "limits without a measurement" not in m for m in messages
    )
    # A tree without the variables (made before they existed) says nothing of them.
    base = synthetic_ppc(n_rep=120, names=("a", "b"), censored={1: [0, 1]})
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        plt.close(plot_ppc(base, "pit"))
    assert not ppc_warnings(record)


def test_value_at_its_threshold_is_tied_with_the_replicates_censored_there():
    # 0.3 is typed for the value and 3 * 0.1 computed for the threshold, which is
    # larger by a rounding error. The entry is accepted as a measurement and
    # recorded at the threshold, where its censored replicates are recorded, so the
    # PIT counts them as ties instead of placing the input below all its replicates.
    # The value itself, which the model is fitted to, stays as it was given.
    n = 30
    data = np.random.default_rng(9).normal(size=(n, 2))
    data[:, 0] = 0.3 + np.abs(data[:, 0])
    data[0, 0] = 0.3
    threshold = 3 * 0.1
    assert threshold > 0.3
    trace = posterior_tree([0.5, 0.0], np.eye(2))
    bc = unfitted(
        data, trace, sigma=[0.1, 0.0], detection_limit=[threshold, np.nan], names=["a", "b"]
    )
    assert bc.data.values[0, 0] == 0.3
    ppc = bc.sample_posterior_predictive(draws=200, random_seed=3)
    observed = float(ppc["observed_data"]["obs"].values[0, 0])
    rep = ppc["posterior_predictive"]["obs"].values[0, :, 0, 0]
    censored = ppc["censoring"]["predictive"].values[0, :, 0, 0]
    assert observed == threshold and 20 < censored.sum() < 180
    assert (rep[censored] == threshold).all() and (rep[~censored] > threshold).all()
    tree, labels, columns = _ppc_per_variable(ppc, "a")
    (key,) = labels
    obs, y, replicates = (
        tree["observed_data"][key],
        tree["observed_data"][key].values,
        tree["posterior_predictive"][key].values.reshape(200, -1),
    )
    below, ties = _pit_ranks(np.concatenate([y[None], replicates]))
    assert below[0, 0] == 0 and ties[0, 0] == censored.sum()
    pit, _ = _ppc_pit_test(tree, _ppc_generators(4, labels, columns, 2))
    assert 0 < float(pit[key].values[0]) < (censored.sum() + 1) / 201
    assert obs.dims == pit[key].dims


def test_plot_ppc_refit_calibration_keeps_the_thresholds(monkeypatch):
    # With a detection limit any entry of b can be censored in a replicated data set,
    # so the data sets to refit have censoring patterns of their own, limits at the
    # threshold, and the thresholds of the input for their own replicates.
    bc = bare_limits_model(bare=False)
    spy = RefitSpy(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plt.close(
            bc.plot_ppc("pit", draws=120, random_seed=2, calibration="refit", n_calibration=3)
        )
    assert len(spy.fits) == 3 and len(spy.builds) == 3
    for rep_data, _ in spy.builds:
        limits = rep_data.is_upper_limit[:, 1]
        assert limits.any() and not np.array_equal(limits, bc.data.is_upper_limit[:, 1])
        assert (rep_data.upper[limits, 1] == -0.3).all()
        assert (rep_data.values[~limits, 1] >= -0.3).all()
        np.testing.assert_array_equal(rep_data.detection_limit[:, 1], np.full(40, -0.3))
        assert rep_data.thresholds_known.all()


def test_plot_ppc_does_not_warn_where_the_thresholds_are_known():
    def with_known(ppc, known):
        flags = ppc["censoring"].to_dataset().assign(thresholds_known=(("feature",), known))
        groups = {
            name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")
        }
        return xr.DataTree.from_dict({**groups, "censoring": flags})

    base = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={1: [0, 1], 2: [0, 1, 2, 3]})
    # Censored variables b and c; the thresholds are known for c only.
    ppc = with_known(base, [True, False, True])
    with pytest.warns(UserWarning, match=r"\['b'\] have censored entries.*detection_limit="):
        fig = plot_ppc(ppc)
    plt.close(fig)
    for kwargs in ({"var_names": ["a", "c"]}, {"var_names": "c"}, {"kind": "pit"}):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            fig = plot_ppc(ppc, **kwargs)
        assert not ppc_warnings(record), kwargs
        plt.close(fig)
    # Known for every variable: nothing to warn about.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = plot_ppc(with_known(base, [True, True, True]))
    assert not ppc_warnings(record)
    plt.close(fig)
    # The flags are read by variable name: a censoring group that lists the variables
    # in another order says the same.
    reordered = ppc["censoring"].to_dataset().isel(feature=[2, 0, 1])
    assert list(reordered["thresholds_known"].values) == [True, True, False]
    groups = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    tree = xr.DataTree.from_dict({**groups, "censoring": reordered})
    with pytest.warns(UserWarning, match=r"\['b'\] have censored entries") as record:
        fig = plot_ppc(tree)
    plt.close(fig)
    assert len(ppc_warnings(record)) == 1
    # recensor=False is still not comparable, whatever is known.
    free = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={2: [0, 1]}, recensor=False)
    with pytest.warns(UserWarning, match="recensor=False"):
        fig = plot_ppc(with_known(free, [True, True, True]))
    plt.close(fig)


def censored_model(detection_limit=None):
    """An unfitted model of data with a common detection limit of -0.5 on ``b``."""
    n = 60
    data = np.random.default_rng(6).normal(size=(n, 2))
    below = data[:, 1] < -0.5
    data[below, 1] = -0.5
    censoring = np.zeros((n, 2), dtype=int)
    censoring[below, 1] = -1
    trace = posterior_tree([0.0, 0.0], np.eye(2))
    return unfitted(
        data, trace, censoring=censoring, detection_limit=detection_limit, names=["a", "b"]
    )


def test_plot_ppc_method_with_detection_limits():
    bc = censored_model(detection_limit=[np.nan, -0.5])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = bc.plot_ppc("ecdf", random_seed=1)
    assert not ppc_warnings(record)
    # Replicates and input share the limit as their smallest value in the censored panel.
    ax = panels(fig)[1]
    assert ax.get_title() == "b"
    (observed,) = artists(ax, GID_OBSERVED)
    assert x_values(observed).min() == -0.5
    assert all(x_values(a).min() == -0.5 for a in artists(ax, GID_REPLICATE))
    plt.close(fig)
    # Without the threshold the same call warns, and replicates reach below the limit.
    bc = censored_model()
    with pytest.warns(UserWarning, match=r"\['b'\] have censored entries"):
        fig = bc.plot_ppc("ecdf", random_seed=1)
    assert any(x_values(a).min() < -0.5 for a in artists(panels(fig)[1], GID_REPLICATE))
    plt.close(fig)
    # A threshold that is unknown for some measured entries is not enough.
    limit = np.full((60, 2), np.nan)
    limit[:30, 1] = -0.5
    with pytest.warns(UserWarning, match=r"\['b'\] have censored entries"):
        fig = censored_model(detection_limit=limit).plot_ppc(random_seed=1)
    plt.close(fig)


def test_plot_ppc_rejects_other_trees():
    ppc = synthetic_ppc()
    with pytest.raises(ValueError, match="posterior_predictive/obs"):
        plot_ppc(xr.DataTree.from_dict({"observed_data": ppc["observed_data"].to_dataset()}))
    only_predictive = {"posterior_predictive": ppc["posterior_predictive"].to_dataset()}
    with pytest.raises(ValueError, match="observed_data/obs"):
        plot_ppc(xr.DataTree.from_dict(only_predictive))
    # The trace of a fit is not a predictive tree.
    with pytest.raises(ValueError, match="sample_posterior_predictive"):
        plot_ppc(posterior_tree([0.0, 0.0], np.eye(2)))
    # A tree without the censoring group is drawn without the checks that need it.
    bare = {name: ppc[name].to_dataset() for name in ("posterior_predictive", "observed_data")}
    fig = plot_ppc(xr.DataTree.from_dict(bare))
    assert panel_titles(fig) == ["a", "b"]
    plt.close(fig)


# -- the method --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("n_chain", "n_draw", "kwargs", "expected"),
    [
        (1, 1, {}, 50),  # a point estimate: as many as are drawn
        (1, 1, {"num_samples": 7}, 7),
        (1, 1, {"kind": "pit"}, 500),
        (2, 10, {}, 20),  # fewer posterior draws than curves: one data set per draw
        (2, 10, {"kind": "pit"}, 500),
        (4, 100, {}, 50),  # not one per posterior draw
        (4, 100, {"kind": "ecdf", "num_samples": 12}, 12),
        (4, 100, {"draws": 30}, 30),
        (4, 100, {"kind": "pit", "draws": 150}, 150),
    ],
)
def test_plot_ppc_default_number_of_simulations(monkeypatch, n_chain, n_draw, kwargs, expected):
    bc = unfitted_gaussian(n_chain, n_draw)
    spy = SimulationSpy(monkeypatch)
    fig = bc.plot_ppc(random_seed=1, **kwargs)
    assert [call["draws"] for call in spy.calls] == [expected]
    if kwargs.get("kind") != "pit":
        drawn = min(expected, kwargs.get("num_samples", 50))
        assert len(artists(panels(fig)[0], GID_REPLICATE)) == drawn
    plt.close(fig)


def test_plot_ppc_uses_a_given_simulation(monkeypatch):
    bc = unfitted_gaussian()
    ppc = bc.sample_posterior_predictive(draws=8, random_seed=1)
    spy = SimulationSpy(monkeypatch)
    fig = bc.plot_ppc("ecdf", ppc=ppc, draws=300, random_seed=2)
    assert not spy.calls  # nothing was simulated
    ax = panels(fig)[0]
    assert len(artists(ax, GID_REPLICATE)) == 8
    # The curves are those of the given data sets: an ECDF spans the values of its
    # set. Compared to a relative 1e-6, in case the curve is not drawn at the exact
    # values.
    rep = ppc["posterior_predictive"]["obs"].values[0, :, :, 0]
    spans = sorted(
        (float(np.nanmin(x_values(a))), float(np.nanmax(x_values(a))))
        for a in artists(ax, GID_REPLICATE)
    )
    expected = sorted(zip(rep.min(axis=1).tolist(), rep.max(axis=1).tolist(), strict=True))
    np.testing.assert_allclose(spans, expected, rtol=1e-6, atol=1e-9)
    # Data sets simulated with another seed span other values.
    other = bc.sample_posterior_predictive(draws=8, random_seed=2)
    other = other["posterior_predictive"]["obs"].values[0, :, :, 0]
    assert not np.allclose(spans, sorted(zip(other.min(axis=1), other.max(axis=1), strict=True)))
    plt.close(fig)


def test_plot_ppc_seed_is_reproducible():
    bc = unfitted_gaussian(2, 50)
    figures = [bc.plot_ppc("ecdf", random_seed=seed, num_samples=6) for seed in (1, 1, 2)]
    first, again, other = (curve_data(fig) for fig in figures)
    assert len(first) == 2 * (6 + 1)
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(first, other, strict=True))
    for fig in figures:
        plt.close(fig)


def test_plot_ppc_without_a_seed_differs_between_calls():
    bc = unfitted_gaussian(2, 50)
    figures = [bc.plot_ppc("ecdf", num_samples=6) for _ in range(2)]
    first, second = (curve_data(fig) for fig in figures)
    assert len(first) == len(second) == 2 * (6 + 1)
    # The input curve is the same; the replicated data sets are new each time.
    assert any(not np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    for fig in figures:
        plt.close(fig)


# -- the PIT values -----------------------------------------------------------------
def per_variable_tree(obs, rep):
    """A tree as ``_ppc_per_variable`` returns it, for one variable ``v``."""
    n_rep, n = rep.shape
    coords = {"p": np.arange(n)}
    return xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset(
                {"v": (("chain", "draw", "p"), rep[None])},
                coords={"chain": [0], "draw": np.arange(n_rep), **coords},
            ),
            "observed_data": xr.Dataset({"v": (("p",), obs)}, coords=coords),
        }
    )


def pit_result(obs, rep, rng, **kwargs):
    """The PIT values and the result of the test for one variable ``v``."""
    pit, results = _ppc_pit_test(per_variable_tree(obs, rep), {"v": rng}, **kwargs)
    return pit["v"], results["v"]


def test_ppc_pit_values_are_randomised_ranks():
    # Five entries with 9 replicates each: (below, ties) = (0, 0), (9, 0), (4, 0),
    # (0, 3) for an upper limit censored again in 3 replicates, and (2, 7).
    rep = np.zeros((9, 5))
    rep[:, 0] = np.arange(1, 10)
    rep[:, 1] = -np.arange(1, 10)
    rep[:, 2] = [-4, -3, -2, -1, 1, 2, 3, 4, 5]
    rep[:, 3] = [0, 0, 0, 1, 2, 3, 4, 5, 6]
    rep[:, 4] = [-2, -1, 0, 0, 0, 0, 0, 0, 0]
    obs = np.zeros(5)
    below = np.array([0, 9, 4, 0, 2])
    ties = np.array([0, 0, 0, 3, 7])
    ranks = _pit_ranks(np.concatenate([obs[None], rep]))
    np.testing.assert_array_equal(ranks[0][0], below)
    np.testing.assert_array_equal(ranks[1][0], ties)
    pit, result = pit_result(obs, rep, np.random.default_rng(11))
    assert pit.dims == ("p",)
    u = _tie_uniforms(np.random.default_rng(11), (ties > 0)[None])[0]
    np.testing.assert_allclose(pit.values, (below + u * (ties + 1)) / 10)
    # Each value lies strictly inside the step of its rank, never at 0 or 1.
    lower, upper = below / 10, (below + ties + 1) / 10
    assert ((pit.values > lower) & (pit.values < upper)).all()
    # Without calibration the p-value is the statistic, and nothing is a reference.
    assert result.p_value == result.statistic and result.n_reference == 0
    # Two of the five entries are tied with replicates, with 3 and with 7 of the 9.
    assert result.tied == pytest.approx((3 + 7) / 9 / 5)
    # The order of the sample dimensions does not matter.
    tree = per_variable_tree(obs, rep)
    swapped = xr.DataTree.from_dict(
        {
            "posterior_predictive": tree["posterior_predictive"]
            .to_dataset()
            .transpose("p", "draw", "chain"),
            "observed_data": tree["observed_data"].to_dataset(),
        }
    )
    again, _ = _ppc_pit_test(swapped, {"v": np.random.default_rng(11)})
    np.testing.assert_allclose(again["v"].values, pit.values)


def test_tie_breaking_numbers_are_uniform_and_spread_over_the_ties():
    rng = np.random.default_rng(13)
    tied = np.random.default_rng(14).uniform(size=(3000, 8)) < 0.4
    tied[0] = True
    tied[1] = False
    u = _tie_uniforms(rng, tied)
    assert u.shape == tied.shape and u.min() > 0.0 and u.max() < 1.0
    # Each number is uniform (mean and variance within 5 standard errors), for the
    # tied and for the untied entries...
    for part in (u[tied], u[~tied]):
        assert abs(part.mean() - 0.5) < 5 * 0.289 / np.sqrt(part.size)
        assert abs(part.var() - 1 / 12) < 5 * 0.0745 / np.sqrt(part.size)
    # ...and the m tied entries of a data set take one number from each of the m equal
    # parts of the unit interval, as do the untied ones.
    for row in range(40):
        for group in (tied[row], ~tied[row]):
            m = int(group.sum())
            np.testing.assert_array_equal(
                np.sort(np.floor(u[row, group] * m)).astype(int), np.arange(m)
            )


def test_ppc_pit_values_are_uniform_for_any_number_of_replicates():
    # Exchangeable input and replicates, with very few replicates and with ties
    # (values rounded to one decimal): the mean and variance of a uniform variable,
    # within 5 standard errors (sd of the mean 0.289 / sqrt(n), of the variance
    # 0.0745 / sqrt(n)).
    rng = np.random.default_rng(12)
    n = 20000
    for n_rep in (1, 3, 20):
        values = np.round(rng.normal(size=(n_rep + 1, n)), 1)
        ranks = _pit_ranks(values)
        _, first = _pit_statistic(ranks[0][:1], ranks[1][:1], n_rep + 1, rng, "pot_c", n_draws=1)
        pit = first[0]
        assert pit.min() > 0.0 and pit.max() < 1.0
        assert abs(pit.mean() - 0.5) < 5 * 0.289 / np.sqrt(n)
        assert abs(pit.var() - 1 / 12) < 5 * 0.0745 / np.sqrt(n)
        # ...and of its folded form, which ArviZ's coverage=True uses.
        folded = 2 * np.abs(pit - 0.5)
        assert abs(folded.mean() - 0.5) < 5 * 0.289 / np.sqrt(n)


def test_pit_statistic_is_the_median_of_arviz_p_values():
    from arviz_stats.base import array_stats

    rng = np.random.default_rng(15)
    values = np.round(rng.normal(size=(61, 80)), 1)  # rounded, so with ties
    below, ties = _pit_ranks(values)
    statistic, first = _pit_statistic(below[:3], ties[:3], 61, np.random.default_rng(3), "prit_c")
    again = np.random.default_rng(3)
    p_values = []
    for _ in range(10):
        pit = (below[:3] + _tie_uniforms(again, ties[:3] > 0) * (ties[:3] + 1)) / 61
        p_values.append(np.asarray(array_stats.uniformity_test(pit, axis=-1, method="prit_c")[0]))
    np.testing.assert_allclose(statistic, np.median(p_values, axis=0))
    assert first.shape == (3, 80)


def test_pit_statistic_is_ranked_among_reference_statistics():
    rng = np.random.default_rng(16)
    obs, rep = rng.normal(size=60), rng.normal(size=(150, 60))
    _, plain = pit_result(obs, rep, np.random.default_rng(1))
    assert plain.n_reference == 0 and plain.p_value == plain.statistic
    # Replicated data sets treated as data in turn: all 150 when 199 are asked for.
    _, result = pit_result(obs, rep, np.random.default_rng(1), n_reference=199)
    assert result.n_reference == 150
    # The statistic of the input is the uncalibrated p-value (other random numbers).
    assert abs(result.statistic - plain.statistic) < 0.05
    assert result.p_value * 151 == pytest.approx(round(result.p_value * 151))
    assert 1 / 151 <= result.p_value <= 1.0
    _, fewer = pit_result(obs, rep, np.random.default_rng(1), n_reference=30)
    assert fewer.n_reference == 30
    # An input far from its replicates has the most extreme statistic of all.
    _, shifted = pit_result(obs + 3.0, rep, np.random.default_rng(1), n_reference=199)
    assert shifted.p_value == pytest.approx(1 / 151)
    # A reference supplied by the caller (the refits) is ranked in the same way.
    given = {"v": [0.0, plain.statistic, 0.9, 1.0]}
    _, refit = pit_result(obs, rep, np.random.default_rng(1), reference=given)
    assert refit.p_value == pytest.approx(3 / 5) and refit.n_reference == 4
    with pytest.raises(ValueError, match="statistics of the refits do not include 'v'"):
        pit_result(obs, rep, rng, reference={"w": [0.5]})


def test_p_values_are_combined_by_their_median_times_n_over_k():
    # The k-th smallest of n, with k = (n + 1) // 2 (the lower of the two middle
    # values for an even number), times n / k, and never more than 1.
    assert [_combination_factor(n) for n in (1, 2, 3, 4, 5, 9)] == pytest.approx(
        [1, 2, 1.5, 2, 5 / 3, 1.8]
    )
    assert _combined_p_value([0.3]) == 0.3  # one p-value needs no correction
    assert _combined_p_value([0.3, 0.3]) == pytest.approx(0.6)
    assert _combined_p_value([0.04, 0.01, 0.2]) == pytest.approx(0.06)
    assert _combined_p_value([0.4, 0.01, 0.02, 0.03]) == pytest.approx(0.04)
    assert _combined_p_value([0.9, 0.6, 0.7]) == 1.0
    assert _combined_p_value(np.full(9, 0.01)) == pytest.approx(0.018)
    with pytest.raises(ValueError, match="no p-values"):
        _combined_p_value([])
    # The factor cannot be smaller. Nine p-values of which, with probability 0.05,
    # five chosen at random are uniform below 0.05 * 5 / 9 and the others above it,
    # and which otherwise are all uniform above that value: each of them is uniform,
    # and the combination is at most 0.05 with probability 0.05 exactly.
    rng = np.random.default_rng(30)
    cut, small = 0.05 * 5 / 9, 0
    first = []
    for _ in range(20000):
        p = rng.uniform(cut, 1, size=9)
        if rng.uniform() < 0.05:
            p[rng.permutation(9)[:5]] = rng.uniform(0, cut, size=5)
        first.append(p[0])
        small += _combined_p_value(p) <= 0.05
    assert abs(np.mean(np.asarray(first) <= cut) - cut) < 4 * np.sqrt(cut / 20000)
    assert abs(small / 20000 - 0.05) < 4 * np.sqrt(0.05 * 0.95 / 20000)
    # Valid under any dependence: with identical p-values, the worst case for a
    # median, and with independent ones, the result is at most a with probability
    # at most a. (Deterministic: the p-values are an exact grid of 1000 values.)
    grid = (np.arange(1000) + 1) / 1000
    assert np.mean([_combined_p_value([p] * 9) <= 0.05 for p in grid]) <= 0.05
    rng = np.random.default_rng(31)
    independent = [_combined_p_value(rng.permutation(grid)[:9]) for _ in range(2000)]
    assert np.mean(np.asarray(independent) <= 0.05) <= 0.05


def test_plot_ppc_pit_hands_its_own_values_to_arviz(monkeypatch):
    import arviz as az

    ppc = synthetic_ppc(n_rep=120, names=("a", "b"), censored={1: [0, 1, 2, 3]}, missing={0: [5]})
    seen = {}
    original = az.plot_ecdf_pit

    def spy(tree, **kwargs):
        seen["tree"], seen["kwargs"] = tree, kwargs
        return original(tree, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("arviz.plot_ppc_pit computes its own, smoothed PIT values")

    monkeypatch.setattr(az, "plot_ecdf_pit", spy)
    monkeypatch.setattr(az, "plot_ppc_pit", forbidden)
    fig = plot_ppc(ppc, "pit", random_seed=7, method=" POT_C ")
    plt.close(fig)
    assert seen["kwargs"]["group"] == "ecdf_pit"
    assert seen["kwargs"]["method"] == "pot_c"  # normalised for ArviZ
    assert seen["kwargs"]["visuals"]["p_value_text"] is False  # pybaycor writes its own
    given = seen["tree"]["ecdf_pit"].to_dataset()
    tree, labels, columns = _ppc_per_variable(ppc, None)
    expected, _ = _ppc_pit_test(tree, _ppc_generators(7, labels, columns, 2))
    assert list(given.data_vars) == list(labels)
    for key in labels:
        np.testing.assert_array_equal(given[key].values, expected[key].values)
        assert ((given[key].values > 0) & (given[key].values < 1)).all()
    assert given[next(iter(labels))].size == 39  # the missing entry is left out
    # The four censored entries of "b" are tied with the replicates censored again,
    # so their PIT values lie below the censored fraction of those replicates.
    key_b = list(labels)[1]
    tied = (ppc["posterior_predictive"]["obs"].values[0, :, :4, 1] == -0.5).sum(axis=0)
    assert (tied > 0).all()
    assert (given[key_b].values[:4] < (tied + 1) / 121).all()
    for method in ("prit_c", "PIET_C"):
        fig = plot_ppc(ppc, "pit", method=method)
        assert seen["kwargs"]["method"] == method.lower()
        plt.close(fig)


def pit_panels(ppc, **kwargs):
    """The curves and the p-value text of each panel of a PIT check."""
    fig = plot_ppc(ppc, "pit", **kwargs)
    out = {
        ax.get_title(): (
            [np.asarray(line.get_xydata()) for line in ax.lines],
            [t.get_text() for t in artists(ax, GID_PVALUE)],
        )
        for ax in panels(fig)
    }
    plt.close(fig)
    return out


def same_panel(first, second):
    return first[1] == second[1] and all(
        np.array_equal(a, b) for a, b in zip(first[0], second[0], strict=True)
    )


def test_plot_ppc_pit_seed_is_reproducible(monkeypatch):
    import arviz as az

    ppc = synthetic_ppc(n_rep=120, censored={1: [0, 1, 2, 3, 4, 5]})
    seen = []
    original = az.plot_ecdf_pit

    def spy(tree, **kwargs):
        seen.append(tree["ecdf_pit"].to_dataset())
        return original(tree, **kwargs)

    monkeypatch.setattr(az, "plot_ecdf_pit", spy)

    def values(**kwargs):
        # The PIT values handed to ArviZ and the p-value texts. (The curves are
        # drawn on a grid and can coincide for different random numbers.)
        shown = pit_panels(ppc, **kwargs)
        return seen[-1], [shown[name][1] for name in ("a", "b")]

    first, again, other, unseeded = (
        values(random_seed=1),
        values(random_seed=1),
        values(random_seed=2),
        values(),
    )
    assert first[0].equals(again[0]) and first[1] == again[1]
    assert not first[0].equals(other[0]) and not first[0].equals(unseeded[0])
    # A generator is drawn from, so two calls with one generator differ.
    rng = np.random.default_rng(1)
    from_generator, next_call = values(random_seed=rng), values(random_seed=rng)
    assert first[0].equals(from_generator[0]) and first[1] == from_generator[1]
    assert not first[0].equals(next_call[0])


def test_plot_ppc_pit_of_a_variable_does_not_depend_on_the_others():
    # Every variable has a generator of its own, taken by its column in the data.
    ppc = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={2: [0, 1, 2, 3]})
    together = pit_panels(ppc, random_seed=4)
    for names in ("c", ["c", "a"], ["b"]):
        alone = pit_panels(ppc, random_seed=4, var_names=names)
        for name in alone:
            assert same_panel(alone[name], together[name])
    # ...and the variables do not share their random numbers: two columns with the
    # same values get different PIT values.
    twins = synthetic_ppc(n_rep=120, names=("a", "b", "c"), censored={2: [0, 1, 2, 3]})
    for group in ("observed_data", "posterior_predictive"):
        array = twins[group]["obs"].values
        array[..., 1] = array[..., 2]
    tree, labels, columns = _ppc_per_variable(twins, ["b", "c"])
    pit, _ = _ppc_pit_test(tree, _ppc_generators(4, labels, columns, 3))
    key_b, key_c = labels
    assert not np.array_equal(pit[key_b].values, pit[key_c].values)
    # With one generator for both they would be equal.
    shared = np.random.default_rng(4)
    one, _ = _ppc_pit_test(tree, {key_b: shared, key_c: np.random.default_rng(4)})
    np.testing.assert_array_equal(one[key_b].values, one[key_c].values)


def test_plot_ppc_pit_rejects_replicates_that_are_not_numbers():
    ppc = synthetic_ppc(n_rep=120)
    ppc["posterior_predictive"]["obs"].values[0, 7, 3, 1] = np.nan
    assert np.isfinite(ppc["observed_data"]["obs"].values[3, 1])
    with pytest.raises(ValueError, match="non-finite values where the input has a value"):
        plot_ppc(ppc, "pit")


def test_plot_ppc_pit_warns_when_most_entries_are_tied_with_their_replicates():
    # Every entry of "a" is an upper limit far above the data, so it is censored in
    # the input and in nearly every replicated data set: its PIT values are random
    # numbers whatever the model.
    n = 40
    vague = synthetic_ppc(n_rep=120, n=n, censored={0: list(range(n))}, limit=4.0)
    with pytest.warns(UserWarning, match=r"says little about \['a'\]") as record:
        fig = plot_ppc(vague, "pit", random_seed=1)
    plt.close(fig)
    (warning,) = [w for w in record if "says little" in str(w.message)]
    assert warning.filename == THIS_FILE
    assert "no evidence for the model" in str(warning.message)
    # Half of the entries, or entries that are seldom censored again, do not warn.
    for rows, limit in ((list(range(n // 2)), 4.0), (list(range(n)), -1.0)):
        ppc = synthetic_ppc(n_rep=120, n=n, censored={0: rows}, limit=limit)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            plt.close(plot_ppc(ppc, "pit", random_seed=1))
        assert not [w for w in record if "says little" in str(w.message)]


def test_plot_ppc_method_seeds_the_simulation_and_the_pit(monkeypatch):
    import arviz as az

    bc = unfitted_gaussian(2, 50)
    seen = []
    original = az.plot_ecdf_pit

    def spy(tree, **kwargs):
        seen.append(tree["ecdf_pit"].to_dataset())
        return original(tree, **kwargs)

    monkeypatch.setattr(az, "plot_ecdf_pit", spy)
    for seed in (3, 3, 4):
        plt.close(bc.plot_ppc("pit", draws=120, random_seed=seed))
    assert seen[0].equals(seen[1]) and not seen[0].equals(seen[2])
    # The simulation is the one sample_posterior_predictive() gives with the seed,
    # and with a given simulation the seed still fixes the PIT values.
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=3)
    tree, labels, columns = _ppc_per_variable(ppc, None)
    rng = np.random.default_rng(3)
    bc.sample_posterior_predictive(draws=120, random_seed=rng)  # advance past the simulation
    assert seen[0].equals(_ppc_pit_test(tree, _ppc_generators(rng, labels, columns, 2))[0])
    for seed in (5, 5, 6):
        plt.close(bc.plot_ppc("pit", ppc=ppc, random_seed=seed))
    assert seen[3].equals(seen[4]) and not seen[3].equals(seen[5])
    assert seen[3].equals(_ppc_pit_test(tree, _ppc_generators(5, labels, columns, 2))[0])


# -- calibration by refitting ------------------------------------------------------
class RefitSpy:
    """Stand in for the fits of ``calibration="refit"`` and record how they were made."""

    def __init__(self, monkeypatch):
        import pybaycor.correlation as module

        self.fits, self.builds, self.updates = [], [], []
        build, update = module.build_model, module.set_model_values
        spy = self

        def fit_model(model, **kwargs):
            spy.fits.append((model, kwargs))
            return posterior_tree([0.0, 0.0], np.eye(2), n_draw=40), None

        def build_model(data, **kwargs):
            spy.builds.append((data, kwargs))
            return build(data, **kwargs)

        def set_model_values(model, info, data):
            spy.updates.append(data)
            return update(model, info, data)

        monkeypatch.setattr(module, "fit_model", fit_model)
        monkeypatch.setattr(module, "build_model", build_model)
        monkeypatch.setattr(module, "set_model_values", set_model_values)


def censored_unfitted(limit, n=30):
    """Standard Normal data whose first five entries of ``b`` are upper limits."""
    data = np.random.default_rng(5).normal(size=(n, 2))
    censoring = np.zeros((n, 2), dtype=int)
    censoring[:5, 1] = -1
    data[:5, 1] = limit
    trace = posterior_tree([0.0, 0.0], np.eye(2), n_draw=60)
    return unfitted(data, trace, censoring=censoring, names=["a", "b"])


def test_plot_ppc_refit_calibration_fits_replicated_data_sets(monkeypatch):
    # Limits far above the data: every replicate of a censored entry is censored
    # again, so the replicated data sets have the censoring of the input and one
    # model with mutable values serves them all.
    bc = censored_unfitted(limit=8.0)
    bc.fit_kwargs = {"draws": 200, "tune": 150, "chains": 2, "method": "nuts"}
    spy = RefitSpy(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        shown = pit_panels_of(
            bc,
            draws=120,
            random_seed=2,
            calibration="refit",
            n_calibration=5,
            refit_kwargs={"draws": 50},
        )
    assert len(spy.fits) == 5
    assert len(spy.builds) == 1 and spy.builds[0][1]["mutable_values"] is True
    assert len(spy.updates) == 4
    assert len({id(model) for model, _ in spy.fits}) == 1
    for _, kwargs in spy.fits:
        # The settings of the original fit, overridden by refit_kwargs, without a bar.
        assert (kwargs["draws"], kwargs["tune"], kwargs["chains"]) == (50, 150, 2)
        assert kwargs["method"] == "nuts" and kwargs["progressbar"] is False
        assert isinstance(kwargs["random_seed"], int)
    assert len({kwargs["random_seed"] for _, kwargs in spy.fits}) == 5
    # The data sets fitted are replicates: new values, the pattern of the input.
    fitted = [spy.builds[0][0], *spy.updates]
    for rep_data in fitted:
        np.testing.assert_array_equal(rep_data.censoring, bc.data.censoring)
        assert not np.array_equal(rep_data.values[5:], bc.data.values[5:])
    assert not np.array_equal(fitted[0].values[5:], fitted[1].values[5:])
    for name in ("a", "b"):
        (text,) = shown[name][1]
        match = re.fullmatch(r"p=([0-9.]+) \(calibrated by refitting, 5 refits\)", text)
        # Five reference data sets: the p-value is a multiple of 1/6.
        assert match and min(abs(float(match.group(1)) - k / 6) for k in range(1, 7)) < 0.006
    # The same seed gives the same refits and the same panels.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        again = pit_panels_of(
            bc,
            draws=120,
            random_seed=2,
            calibration="refit",
            n_calibration=5,
            refit_kwargs={"draws": 50},
        )
    assert [kwargs["random_seed"] for _, kwargs in spy.fits[5:]] == [
        kwargs["random_seed"] for _, kwargs in spy.fits[:5]
    ]
    for name in ("a", "b"):
        assert same_panel(shown[name], again[name])


def pit_panels_of(bc, **kwargs):
    fig = bc.plot_ppc("pit", **kwargs)
    out = {
        ax.get_title(): (
            [np.asarray(line.get_xydata()) for line in ax.lines],
            [t.get_text() for t in artists(ax, GID_PVALUE)],
        )
        for ax in panels(fig)
    }
    plt.close(fig)
    return out


def test_plot_ppc_refit_calibration_builds_a_model_for_a_new_censoring(monkeypatch):
    # Limits far below the data: the replicates of the censored entries are never
    # censored again, so a replicated data set has measurements where the input has
    # limits and needs a model of its own.
    bc = censored_unfitted(limit=-8.0)
    spy = RefitSpy(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plt.close(
            bc.plot_ppc("pit", draws=120, random_seed=2, calibration="refit", n_calibration=3)
        )
    assert len(spy.fits) == 3 and len(spy.builds) == 3 and not spy.updates
    assert len({id(model) for model, _ in spy.fits}) == 3
    for rep_data, kwargs in spy.builds:
        assert not rep_data.is_censored.any()
        assert np.isfinite(rep_data.values).all()
        assert not kwargs.get("mutable_values")
        # The model of the input: its priors and its standardisation.
        assert kwargs["transform"] is bc.info.transform and kwargs["robust"] is False


def test_plot_ppc_refit_calibration_options():
    bc = censored_unfitted(limit=0.0)
    with pytest.raises(ValueError, match="refit_kwargs= applies to calibration='refit' only"):
        bc.plot_ppc("pit", refit_kwargs={"draws": 100})
    with pytest.raises(ValueError, match="calibration= applies to the PIT check"):
        bc.plot_ppc(calibration="refit")
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1, recensor=False)
    for calibration in ("refit", "single_draw"):
        with pytest.raises(ValueError, match="needs a ppc made with the default recensor=True"):
            bc.plot_ppc("pit", ppc=ppc, calibration=calibration, n_calibration=2)
    # The seed of the refits is that of plot_ppc, not an entry of refit_kwargs.
    with pytest.raises(ValueError, match="refit_kwargs cannot hold random_seed"):
        bc.plot_ppc("pit", calibration="refit", refit_kwargs={"random_seed": 3})
    with pytest.raises(ValueError, match="refit_kwargs must be a dict"):
        bc.plot_ppc("pit", calibration="refit", refit_kwargs=[("draws", 100)])
    for option, value in (("refit_reference", {"a": [0.5], "b": [0.5]}), ("calibration_draws", 5)):
        with pytest.raises(ValueError, match=f"{option}= applies to calibration="):
            bc.plot_ppc("pit", **{option: value})
    for bad in (0, -2, 2.5, True, "9"):
        with pytest.raises(ValueError, match="calibration_draws must be a positive integer"):
            bc.plot_ppc("pit", calibration="single_draw", calibration_draws=bad)
    good = bc.sample_posterior_predictive(draws=120, random_seed=1)
    for given, message in (
        ({"a": [0.5]}, "must map the name of every data variable"),
        ([0.5, 0.2], "must map the name of every data variable"),
        ({"a": [0.5], "b": [0.5, 0.2]}, "same number of finite statistics"),
        ({"a": [0.5], "b": [np.nan]}, "same number of finite statistics"),
    ):
        with pytest.raises(ValueError, match=message):
            bc.plot_ppc("pit", ppc=good, calibration="refit", refit_reference=given)


def test_plot_ppc_method_rejects_a_ppc_of_other_data():
    bc = censored_unfitted(limit=0.0)
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1)
    plt.close(bc.plot_ppc("pit", ppc=ppc))
    shifted = unfitted(
        bc.data.values + 1.0,
        bc.trace,
        censoring=bc.data.censoring,
        names=["a", "b"],
    )
    renamed = unfitted(bc.data.values, bc.trace, censoring=bc.data.censoring, names=["a", "c"])
    shorter = unfitted(bc.data.values[:20], bc.trace, names=["a", "b"])
    for other in (shifted, renamed, shorter):
        foreign = other.sample_posterior_predictive(draws=120, random_seed=1)
        for options in ({}, {"kind": "pit"}, {"kind": "pit", "calibration": "single_draw"}):
            with pytest.raises(ValueError, match="ppc was not simulated for the data of this"):
                bc.plot_ppc(ppc=foreign, **options)
        # The function, which has no data to compare with, draws any tree.
        plt.close(plot_ppc(foreign, "pit"))


# -- calibration on single posterior draws -----------------------------------------
def varying_posterior(n_draw=60):
    """A posterior whose draws differ, so that the data replicated from each do."""
    trace = posterior_tree([0.0, 0.0], np.eye(2), n_draw=n_draw)
    trace["posterior"]["mu"].values[0, :, 0] = 0.05 * np.arange(n_draw)
    return trace


class SingleDrawSpy:
    """Record the simulations and the tests of ``calibration="single_draw"``."""

    def __init__(self, monkeypatch):
        import pybaycor.correlation as module
        import pybaycor.plotting as plotting

        self.simulations, self.results = [], []
        simulate, test = module._predictive_tree, plotting._ppc_pit_results
        spy = self

        def predictive_tree(data, post, draws, rng, recensor, sample=None):
            tree = simulate(data, post, draws, rng, recensor, sample=sample)
            spy.simulations.append((draws, sample, tree))
            return tree

        def pit_results(tree, random_seed, method="pot_c", n_reference=0):
            results = test(tree, random_seed, method, n_reference=n_reference)
            spy.results.append((n_reference, method, results))
            return results

        monkeypatch.setattr(module, "_predictive_tree", predictive_tree)
        monkeypatch.setattr(plotting, "_ppc_pit_results", pit_results)


def test_plot_ppc_single_draw_calibration(monkeypatch):
    bc = censored_unfitted(limit=0.0)
    bc.trace = varying_posterior()
    spy = SingleDrawSpy(monkeypatch)
    options = {"draws": 120, "random_seed": 2, "calibration": "single_draw"}
    shown = pit_panels_of(bc, calibration_draws=5, n_calibration=19, method="prit_c", **options)
    # The simulation for the panels, from 120 posterior draws, then 120 replicated
    # data sets from each of five different posterior draws.
    (draws, sample, main), *single = spy.simulations
    assert (draws, sample) == (120, None) and len(single) == 5
    assert len(np.unique(main["posterior_predictive"]["posterior_draw"].values)) > 30
    picked = [sample for _, sample, _ in single]
    assert len(set(picked)) == 5 and all(0 <= sample < 60 for sample in picked)
    for draws, sample, tree in single:
        assert draws == 120
        np.testing.assert_array_equal(tree["posterior_predictive"]["posterior_draw"].values, sample)
        # ...of this object's data, censored as the input is.
        np.testing.assert_array_equal(
            tree["observed_data"]["obs"].values, main["observed_data"]["obs"].values
        )
        assert tree["censoring"].attrs["recensor"] == 1
    assert [(n, method) for n, method, _ in spy.results] == [(19, "prit_c")] * 5
    for name in ("a", "b"):
        per_draw = [results[name].p_value for _, _, results in spy.results]
        # Ranks among 19 replicated data sets of the same draw...
        assert all(abs(p * 20 - round(p * 20)) < 1e-9 and p >= 1 / 20 for p in per_draw)
        assert all(results[name].n_reference == 19 for _, _, results in spy.results)
        # ...combined by their median, the third smallest of five, times 5 / 3.
        (text,) = shown[name][1]
        match = re.fullmatch(r"p=([0-9.]+) \(single-draw calibration, 5 draws\)", text)
        assert match
        assert float(match.group(1)) == pytest.approx(min(1, 5 / 3 * sorted(per_draw)[2]), abs=6e-3)
    # The same seed gives the same p-values; another seed, other posterior draws.
    again = pit_panels_of(bc, calibration_draws=5, n_calibration=19, method="prit_c", **options)
    assert [sample for _, sample, _ in spy.simulations[7:]] == picked
    assert all(same_panel(shown[name], again[name]) for name in ("a", "b"))
    spy.simulations.clear()
    pit_panels_of(bc, calibration_draws=5, n_calibration=19, **{**options, "random_seed": 3})
    assert [sample for _, sample, _ in spy.simulations[1:]] != picked
    # The panels show the PIT values of the input among the replicated data sets of
    # ppc, whatever the calibration: the curves are those of calibration="none".
    plain = pit_panels_of(bc, draws=120, random_seed=2, method="prit_c")
    for name in ("a", "b"):
        assert all(
            np.array_equal(a, b) for a, b in zip(plain[name][0], shown[name][0], strict=True)
        )
        assert plain[name][1][0].endswith("(uncalibrated)")
    # A variable has the same p-value whichever variables are shown.
    alone = pit_panels_of(
        bc, calibration_draws=5, n_calibration=19, method="prit_c", var_names="b", **options
    )
    assert list(alone) == ["b"] and same_panel(alone["b"], shown["b"])


def test_plot_ppc_single_draw_calibration_defaults_and_limits(monkeypatch):
    bc = censored_unfitted(limit=0.0)
    bc.trace = varying_posterior()
    spy = SingleDrawSpy(monkeypatch)
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1)
    spy.simulations.clear()
    shown = pit_panels_of(bc, ppc=ppc, random_seed=2, calibration="Single-Draw")
    # Nine posterior draws, each with as many replicated data sets as ppc holds and
    # 99 of them as the reference.
    assert [(draws, sample is not None) for draws, sample, _ in spy.simulations] == [
        (120, True)
    ] * 9
    assert [n for n, _, _ in spy.results] == [99] * 9
    assert all(text[0].endswith("(single-draw calibration, 9 draws)") for _, text in shown.values())
    # A fit with fewer posterior draws uses them all, once each, and says how many.
    bc.trace = varying_posterior(n_draw=4)
    spy.simulations.clear()
    few = pit_panels_of(bc, draws=120, random_seed=2, calibration="single_draw")
    assert sorted(sample for _, sample, _ in spy.simulations[1:]) == [0, 1, 2, 3]
    assert all(text[0].endswith("(single-draw calibration, 4 draws)") for _, text in few.values())
    # A point estimate is not a draw from the posterior.
    bc.trace = posterior_tree([0.0, 0.0], np.eye(2))
    with pytest.raises(ValueError, match="holds a single point estimate"):
        bc.plot_ppc("pit", draws=120, calibration="single_draw")


def test_plot_ppc_single_draw_calibration_with_one_draw(monkeypatch):
    bc = censored_unfitted(limit=0.0)
    bc.trace = varying_posterior()
    spy = SingleDrawSpy(monkeypatch)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        shown = pit_panels_of(
            bc, draws=120, random_seed=2, calibration="single_draw", calibration_draws=1
        )
    # 1 / 100 can be shown, so there is nothing to warn about.
    assert not [w for w in record if "cannot reject" in str(w.message)]
    assert len(spy.simulations) == 2 and len(spy.results) == 1
    for name in ("a", "b"):
        # The p-value of the one draw as it is, a rank among 99, without a factor.
        p_value = spy.results[0][2][name].p_value
        assert abs(p_value * 100 - round(p_value * 100)) < 1e-9
        (text,) = shown[name][1]
        match = re.fullmatch(r"p=([0-9.]+) \(single-draw calibration, 1 draw\)", text)
        assert match and float(match.group(1)) == pytest.approx(p_value, abs=6e-3)


def test_plot_ppc_calibration_warns_when_it_cannot_reject(monkeypatch):
    bc = censored_unfitted(limit=0.0)
    bc.trace = varying_posterior()
    options = {"draws": 120, "random_seed": 2, "calibration": "single_draw"}
    # Five draws: 5 / 3 of a rank among 19 is at least 0.083.
    with pytest.warns(UserWarning, match="cannot reject at 0.05") as record:
        plt.close(bc.plot_ppc("pit", calibration_draws=5, n_calibration=19, **options))
    (warning,) = [w for w in record if "cannot reject" in str(w.message)]
    assert "19 reference data sets for each of 5 posterior draws" in str(warning.message)
    assert "cannot be smaller than 0.0833" in str(warning.message)
    assert warning.filename == THIS_FILE
    # The number of replicated data sets limits that of the reference data sets.
    with pytest.warns(UserWarning, match="30 reference data sets for each of 9"):
        plt.close(bc.plot_ppc("pit", **{**options, "draws": 30}))
    # Nine draws can reject with 35 reference data sets (1.8 / 36), one with 19.
    for settings in (
        {"n_calibration": 35},
        {"n_calibration": 19, "calibration_draws": 1},
        {},
    ):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            plt.close(bc.plot_ppc("pit", **options, **settings))
        assert not [w for w in record if "cannot reject" in str(w.message)]
    # Fewer than 19 refits cannot either.
    RefitSpy(monkeypatch)
    with pytest.warns(UserWarning, match="With 5 refits, the p-value .* 0.167"):
        plt.close(bc.plot_ppc("pit", draws=40, random_seed=2, calibration="refit", n_calibration=5))


def test_plot_ppc_single_draw_warns_for_an_approximate_posterior():
    bc = censored_unfitted(limit=0.0)
    bc.trace = varying_posterior()
    options = {"draws": 120, "random_seed": 2, "calibration": "single_draw"}
    for method in ("advi", "fullrank_advi", "pathfinder"):
        bc.fit_kwargs = {"method": method}
        with pytest.warns(UserWarning, match="draws from an approximation") as record:
            plt.close(bc.plot_ppc("pit", calibration_draws=1, **options))
        (warning,) = [w for w in record if "approximation" in str(w.message)]
        assert repr(method) in str(warning.message) and warning.filename == THIS_FILE
    for method in ("nuts", "smc"):
        bc.fit_kwargs = {"method": method}
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            plt.close(bc.plot_ppc("pit", calibration_draws=1, **options))
        assert not [w for w in record if "approximation" in str(w.message)]


def test_reference_data_sets_are_ranked_among_all_the_others(monkeypatch):
    # Every row, the input and each reference data set, is ranked among all the
    # other rows: a reference data set among the input and the other replicated
    # data sets, not among the replicated data sets alone.
    import pybaycor.plotting as plotting

    rng = np.random.default_rng(41)
    obs, rep = rng.normal(size=25), rng.normal(size=(12, 25))
    rep[3] = obs + 1e-3  # just above the input in every entry
    seen = {}
    statistic = plotting._pit_statistic

    def spy(below, ties, n, *args, **kwargs):
        seen.update(below=below.copy(), ties=ties.copy(), n=n)
        return statistic(below, ties, n, *args, **kwargs)

    monkeypatch.setattr(plotting, "_pit_statistic", spy)
    pit_result(obs, rep, np.random.default_rng(1), n_reference=12)
    stacked = np.concatenate([obs[None], rep])
    assert seen["n"] == 13 and seen["below"].shape == (13, 25)
    for row in range(13):
        others = np.delete(stacked, row, axis=0)
        np.testing.assert_array_equal(seen["below"][row], (others < stacked[row]).sum(axis=0))
        np.testing.assert_array_equal(seen["ties"][row], (others == stacked[row]).sum(axis=0))
    # Left out, the input would not count for the data set that is just above it.
    np.testing.assert_array_equal(seen["below"][4], (rep < rep[3]).sum(axis=0) + 1)


# -- failures and diagnostics of the refits ----------------------------------------
def test_plot_ppc_refit_failure_keeps_the_completed_refits(monkeypatch):
    import pybaycor.correlation as module
    from pybaycor import PitRefitError

    bc = censored_unfitted(limit=8.0)
    spy = RefitSpy(monkeypatch)
    working = module.fit_model

    def failing(model, **kwargs):
        if len(spy.fits) == 2:
            raise RuntimeError("the sampler broke")
        return working(model, **kwargs)

    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1)
    options = {"ppc": ppc, "random_seed": 2, "calibration": "refit", "n_calibration": 5}
    monkeypatch.setattr(module, "fit_model", failing)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(PitRefitError) as err:
            bc.plot_ppc("pit", **options)
    message = str(err.value)
    assert "Refit 3 of 5" in message and "RuntimeError: the sampler broke" in message
    assert "2 had been completed" in message and "refit_reference=" in message
    assert isinstance(err.value.__cause__, RuntimeError) and err.value.completed == 2
    assert set(err.value.reference) == {"a", "b"}
    assert all(np.shape(values) == (2,) for values in err.value.reference.values())
    assert "leaves out the data set whose fit failed" in message
    # The statistics say what they were computed for.
    fingerprint = err.value.reference.fingerprint
    assert fingerprint["number of replicated data sets"] == 120
    assert fingerprint["method"] == "pot_c" and fingerprint["random_seed"] == 2
    assert pickle.loads(pickle.dumps(err.value.reference)).fingerprint == fingerprint
    # The retry fits the three that were left, with the seeds they would have had...
    monkeypatch.setattr(module, "fit_model", working)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        retried = pit_panels_of(bc, refit_reference=err.value.reference, **options)
        assert len(spy.fits) == 2 + 3
        whole = pit_panels_of(bc, **options)
    seeds = [kwargs["random_seed"] for _, kwargs in spy.fits]
    assert seeds[2:5] == seeds[7:10] and seeds[:2] == seeds[5:7]
    # ...and gives the panels of a run that was not interrupted.
    for name in ("a", "b"):
        assert same_panel(retried[name], whole[name])
        assert retried[name][1][0].endswith("(calibrated by refitting, 5 refits)")
    # Statistics for all the refits asked for: nothing is fitted.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig = bc.plot_ppc(
            "pit", **{**options, "n_calibration": 2}, refit_reference=err.value.reference
        )
    assert len(spy.fits) == 10
    (text,) = [t.get_text() for t in artists(panels(fig)[0], GID_PVALUE)]
    assert text.endswith("(calibrated by refitting, 2 refits)")
    plt.close(fig)
    # A variable has the same p-value whichever variables are shown.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        alone = pit_panels_of(bc, var_names="b", **options)
    assert list(alone) == ["b"] and same_panel(alone["b"], whole["b"])
    # The error itself is accepted in place of its reference attribute.
    fits = len(spy.fits)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        by_error = pit_panels_of(bc, refit_reference=err.value, **options)
    assert len(spy.fits) == fits + 3 and same_panel(by_error["a"], whole["a"])
    # Statistics of another call are refused: other data under the same names...
    fits = len(spy.fits)
    other = censored_unfitted(limit=7.0)
    other_ppc = other.sample_posterior_predictive(draws=120, random_seed=1)
    with pytest.raises(ValueError, match="made for something else: data differs"):
        other.plot_ppc("pit", **{**options, "ppc": other_ppc}, refit_reference=err.value)
    # ...another number of replicated data sets, test, seed, model or kind of fit.
    fewer = bc.sample_posterior_predictive(draws=60, random_seed=1)
    for changed, what in (
        ({"ppc": fewer}, "number of replicated data sets differs"),
        ({"method": "prit_c"}, "method differs"),
        ({"random_seed": 3}, "random_seed differs"),
        ({"refit_kwargs": {"method": "advi"}}, "fit method differs"),
        ({"ppc": fewer, "method": "prit_c"}, "replicated data sets, method differ from"),
    ):
        with pytest.raises(ValueError, match=what):
            bc.plot_ppc("pit", **{**options, **changed}, refit_reference=err.value.reference)
    robust = censored_unfitted(limit=8.0)
    robust.robust = True
    with pytest.raises(ValueError, match="model settings differs"):
        robust.plot_ppc("pit", **options, refit_reference=err.value.reference)
    assert len(spy.fits) == fits
    # A seed that is not an integer is not compared, and other settings of the
    # fits may be changed for the retry.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plt.close(
            bc.plot_ppc(
                "pit",
                **{**options, "random_seed": np.random.default_rng(2)},
                refit_kwargs={"draws": 50},
                refit_reference=err.value.reference,
            )
        )
    # A plain mapping cannot be checked, and says so.
    with pytest.warns(UserWarning, match="plain mapping, so it cannot be checked") as record:
        plain = pit_panels_of(bc, refit_reference=dict(err.value.reference), **options)
    (warning,) = [w for w in record if "plain mapping" in str(w.message)]
    assert warning.filename == THIS_FILE and same_panel(plain["a"], whole["a"])


def test_refit_fingerprint_depends_on_values_only():
    from types import SimpleNamespace

    from pybaycor import CorrelationData, PitRefitError, RefitReference
    from pybaycor.correlation import _settings_digest

    def fingerprint(data, **build):
        owner = SimpleNamespace(data=data)
        settings = {"robust": False, "priors": {"eta": 2.0}, **build}
        return BayesianCorrelation._refit_fingerprint(owner, 100, "pot_c", settings, {}, 1)

    rng = np.random.default_rng(0)
    values = rng.normal(size=(20, 2))
    # Asymmetric uncertainties are part of the data: the same mean uncertainty with
    # other halves is another model.
    symmetric = CorrelationData(values, sigma=np.full((20, 2), 2.0))
    asymmetric = CorrelationData(
        values, sigma_lower=np.full((20, 2), 1.0), sigma_upper=np.full((20, 2), 3.0)
    )
    assert fingerprint(symmetric)["data"] != fingerprint(asymmetric)["data"]
    assert fingerprint(symmetric) == fingerprint(CorrelationData(values, sigma=2.0))
    # So are the thresholds, which decide how the replicated data are censored, and
    # the declaration of limits on the true value.
    limited = {"sigma": np.full((20, 2), 0.5)}
    assert values.min() > -3.0 and values.max() < 4.0
    prints = {
        fingerprint(CorrelationData(values, **limited))["data"],
        fingerprint(CorrelationData(values, detection_limit=[np.nan, -3.0], **limited))["data"],
        fingerprint(CorrelationData(values, detection_limit=[np.nan, -4.0], **limited))["data"],
        fingerprint(CorrelationData(values, saturation_limit=[np.nan, 4.0], **limited))["data"],
    }
    assert len(prints) == 4
    censoring = np.zeros((20, 2), dtype=int)
    censoring[0, 1] = -1
    bare = {"censoring": censoring, "sigma": np.where(censoring != 0, 0.0, 0.5)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        undeclared = CorrelationData(values, **bare)
    declared = CorrelationData(values, limits_apply_to_true_value=[False, True], **bare)
    assert fingerprint(undeclared)["data"] != fingerprint(declared)["data"]
    # Model settings enter by value, not by how NumPy prints them.
    build = {"scale": np.array([1.0 / 3.0, 2.0 / 7.0]), "eta": np.float64(2.0)}
    before = _settings_digest(build)
    with np.printoptions(precision=2):
        assert _settings_digest(build) == before
    assert _settings_digest({"eta": 2.0, "scale": build["scale"].copy()}) == before
    assert _settings_digest({**build, "eta": 2.5}) != before
    assert _settings_digest({**build, "scale": build["scale"][::-1]}) != before
    # The error keeps its statistics when it is pickled, e.g. by a worker process.
    reference = RefitReference({"a": np.array([0.1, 0.2])}, {"data": "x", "random_seed": 1})
    error = PitRefitError("Refit 3 of 5 failed", 2, reference)
    copy = pickle.loads(pickle.dumps(error))
    assert isinstance(copy, PitRefitError) and str(copy) == str(error)
    assert copy.completed == 2 and copy.reference.fingerprint == reference.fingerprint
    np.testing.assert_array_equal(copy.reference["a"], reference["a"])


def test_plot_ppc_refit_calibration_reports_fits_that_did_not_converge(monkeypatch):
    import pybaycor.correlation as module

    bc = censored_unfitted(limit=8.0)
    count = iter(range(100))

    def fit_model(model, **kwargs):
        # Two chains of 60 draws, as many as the fit of the input has; every other
        # fit has a divergent transition and the third has chains that disagree.
        k = next(count)
        tree = posterior_tree([0.0, 0.0], np.eye(2), n_chain=2, n_draw=60)
        mu = tree["posterior"]["mu"].values
        mu += np.random.default_rng(k).normal(scale=0.01, size=mu.shape)
        if k == 2:
            mu[1] += 5.0
        diverging = np.zeros((2, 60), dtype=bool)
        diverging[0, 3] = k % 2 == 0
        tree["sample_stats"] = xr.Dataset(
            {"diverging": (("chain", "draw"), diverging)},
            coords={"chain": [0, 1], "draw": np.arange(60)},
        )
        return tree, None

    monkeypatch.setattr(module, "fit_model", fit_model)
    ppc = bc.sample_posterior_predictive(draws=50, random_seed=1)
    with pytest.warns(UserWarning) as record:
        fig = bc.plot_ppc("pit", ppc=ppc, random_seed=2, calibration="refit", n_calibration=5)
    plt.close(fig)
    (warning,) = [w for w in record if "refits of calibration='refit'" in str(w.message)]
    assert "Of the 5 refits" in str(warning.message)
    assert "3 had divergent transitions and 1 had an R-hat above 1.05" in str(warning.message)
    assert warning.filename == THIS_FILE
    assert not [w for w in record if "posterior draws each" in str(w.message)]


def test_plot_ppc_refit_calibration_warns_about_fewer_draws_than_the_input(monkeypatch):
    # The stand-in fits have 40 draws; the fit of the input has 60, and 120
    # replicated data sets are simulated from each fit.
    bc = censored_unfitted(limit=8.0)
    RefitSpy(monkeypatch)
    with pytest.warns(UserWarning, match="have 40 posterior draws each") as record:
        fig = bc.plot_ppc("pit", draws=120, random_seed=2, calibration="refit", n_calibration=2)
    plt.close(fig)
    (warning,) = [w for w in record if "posterior draws each" in str(w.message)]
    assert "fewer than the 120 replicated data sets" in str(warning.message)
    assert "fewer than the 60 draws of the fit of the input" in str(warning.message)
    assert warning.filename == THIS_FILE
    # No more replicated data sets than the refits have draws: nothing to report.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = bc.plot_ppc("pit", draws=40, random_seed=2, calibration="refit", n_calibration=2)
    plt.close(fig)
    assert not [w for w in record if "posterior draws each" in str(w.message)]


def test_plot_ppc_validates_before_simulating(monkeypatch):
    bc = unfitted_gaussian()
    spy = SimulationSpy(monkeypatch)
    with pytest.raises(ValueError, match="Unknown kind"):
        bc.plot_ppc("violin")
    with pytest.raises(ValueError, match="num_samples must be a positive integer"):
        bc.plot_ppc(num_samples=0)
    with pytest.raises(ValueError, match="num_samples applies to the distribution kinds"):
        bc.plot_ppc("pit", num_samples=5)
    with pytest.raises(ValueError, match="is not supported with the installed ArviZ"):
        bc.plot_ppc("pit", method="ENVELOPE")
    with pytest.raises(ValueError, match="sample_dims= is not supported"):
        bc.plot_ppc(sample_dims=["draw"])
    assert not spy.calls


def test_plot_ppc_method_warns_from_the_callers_file():
    n = 30
    data = np.random.default_rng(5).normal(size=(n, 2))
    censoring = np.zeros((n, 2), dtype=int)
    censoring[:5, 1] = -1
    trace = posterior_tree([0.0, 0.0], np.eye(2))
    bc = unfitted(data, trace, censoring=censoring, names=["a", "b"])
    with pytest.warns(UserWarning, match=r"\['b'\] have censored entries") as record:
        fig = bc.plot_ppc(random_seed=1)
    plt.close(fig)
    (warning,) = ppc_warnings(record)
    assert warning.filename == THIS_FILE
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        fig = bc.plot_ppc("pit", random_seed=1)
    assert not ppc_warnings(record)  # 500 replicated data sets by default
    plt.close(fig)
    ppc = bc.sample_posterior_predictive(draws=120, random_seed=1, recensor=False)
    with pytest.warns(UserWarning, match="recensor=False"):
        fig = bc.plot_ppc("pit", ppc=ppc)
    plt.close(fig)


def test_plot_ppc_on_a_nuts_fit(fitted_3d, tmp_path):
    out = tmp_path / "ppc.png"
    # The third variable has upper limits, so its distribution panel is flagged.
    with pytest.warns(UserWarning, match=r"\['c'\] have censored entries"):
        fig = fitted_3d.plot_ppc(random_seed=5, plotfile=str(out))
    assert panel_titles(fig) == ["a", "b", "c"]
    assert out.exists() and out.stat().st_size > 0
    assert len(artists(panels(fig)[0], GID_REPLICATE)) == 50
    plt.close(fig)
    fig = fitted_3d.plot_ppc("pit", random_seed=5)
    assert panel_titles(fig) == ["a", "b", "c"]
    plt.close(fig)


@pytest.mark.slow
def test_plot_ppc_refit_calibration_on_a_nuts_fit(fitted_3d, monkeypatch):
    # Four fits of replicated data sets, with the sampler of the original fit. The
    # three upper limits lie within the data, so a replicated data set may keep the
    # censoring of the input (one shared model, whose values are replaced) or not (a
    # model of its own).
    import pybaycor.correlation as module

    fitted, built = [], []
    fit, build, update = module.fit_model, module.build_model, module.set_model_values

    def fit_model(model, **kwargs):
        idata, approx = fit(model, **kwargs)
        fitted.append((built[-1], idata))
        return idata, approx

    def build_model(data, **kwargs):
        built.append(data)
        return build(data, **kwargs)

    def set_model_values(model, info, data):
        built.append(data)
        return update(model, info, data)

    monkeypatch.setattr(module, "fit_model", fit_model)
    monkeypatch.setattr(module, "build_model", build_model)
    monkeypatch.setattr(module, "set_model_values", set_model_values)
    fig = fitted_3d.plot_ppc(
        "pit",
        draws=60,
        random_seed=6,
        calibration="refit",
        n_calibration=4,
        refit_kwargs={"compute_convergence_checks": False},
    )
    assert panel_titles(fig) == ["a", "b", "c"]
    for ax in panels(fig):
        (text,) = [t.get_text() for t in artists(ax, GID_PVALUE)]
        match = re.fullmatch(r"p=([0-9.]+) \(calibrated by refitting, 4 refits\)", text)
        assert match and float(match.group(1)) in (0.2, 0.4, 0.6, 0.8, 1.0)
    plt.close(fig)
    # Each fit is a fit of the replicated data set it was made for, not of the input
    # or of another replicate (as it would be if the values of the shared model were
    # not replaced). The first variable has uncertainties of 0.1 to 0.4 on a scatter
    # of 1, so the inferred true values of its 30 points follow the values that were
    # fitted, point by point, and are unrelated to those of any other data set (two
    # independent data sets of 30 points have a correlation of 0 +- 0.18).
    assert len(fitted) == 4
    data_sets = [fitted_3d.data, *(rep_data for rep_data, _ in fitted)]
    for k, (_, idata) in enumerate(fitted, start=1):
        vals = idata["posterior"]["vals"]
        inferred = vals.mean([d for d in ("chain", "draw") if d in vals.dims])
        inferred = inferred.transpose("point", "feature").to_numpy()[:, 0]
        match = [float(np.corrcoef(inferred, d.values[:, 0])[0, 1]) for d in data_sets]
        assert match[k] > 0.9, match
        assert all(r < 0.7 for i, r in enumerate(match) if i != k), match


def test_plot_ppc_requires_fit():
    data, _ = make_gaussian_data_3d(10, seed=1)
    with pytest.raises(RuntimeError, match="run fit\\(\\)"):
        BayesianCorrelation(data).plot_ppc()
